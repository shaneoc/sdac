//! Full-`npu_top` Verilator co-simulation (doc §9): the emitted
//! SystemVerilog is compiled to C++ (`verilator --cc --exe --build`) and run
//! against a closed-loop off-chip model (`tb_npu.cpp`) — the RTL version of
//! the `Harness` flow. This is the behavioral gate for array sizes the Rust
//! CycleSim covers only impractically (doc §9: large PE arrays are the
//! RTL's domain).
//!
//! For a 32x64 reference model the test: lowers/plans/schedules, computes
//! the golden run (every tensor's final values), stages them into the
//! expected off-chip state, emits the RTL, lints it (`-Wall` at this
//! geometry), builds the co-sim binary, runs the program to `halt`, and
//! compares the final off-chip state bit for bit (beat-padded tails of
//! narrow region rows are masked — they hold on-chip residue, not
//! architectural state).
//!
//! The test harness is strict: when any required tool (Verilator, a C++
//! compiler, or `make`) is not on `PATH` the test **fails** with
//! install/opt-out instructions, unless `SDAC_ALLOW_NO_VERILATOR` is set
//! to a non-empty value other than `0` (which skips with a notice). The
//! `sdac` binary itself stays lenient.

use std::path::{Path, PathBuf};
use std::process::Command;

use sdac_arch::top::{TOP, build_npu};
use sdac_compiler::{Domain, Program, build_plan, fill_ext, golden_run_all, lower, schedule};
use sdac_hdl::Context;
use sdac_hdl::sv::emit_sv;
use sdac_ir::microcode::UopKind;
use sdac_ir::model::ModelFile;
use sdac_ir::{HwConfig, ModelGraph, Precision};

/// Cycle cap for the co-sim run (far beyond the schedules' estimates; a
/// program that does not halt is a bug, not a slow test).
const CAP_CYCLES: u64 = 50_000_000;

/// True when the operator has opted the RTL gates out:
/// `SDAC_ALLOW_NO_VERILATOR` is set to a non-empty value that is not `0`
/// (an empty value or `0` does **not** opt out — the gates stay strict by
/// default).
fn rtl_opted_out() -> bool {
    std::env::var("SDAC_ALLOW_NO_VERILATOR").is_ok_and(|v| !v.is_empty() && v != "0")
}

/// True when `name` resolves to an executable on `PATH`.
fn on_path(name: &str) -> bool {
    std::env::var_os("PATH")
        .is_some_and(|paths| std::env::split_paths(&paths).any(|dir| dir.join(name).is_file()))
}

/// Probe the full co-sim toolchain: Verilator, a C++ compiler, and `make`
/// (`verilator --build` shells out to make). Strict by default: names the
/// missing tool and fails with install/opt-out instructions. Returns
/// `false` when the operator opted out (skip the co-sim).
fn probe_toolchain() -> bool {
    let mut missing = Vec::new();
    if !on_path("verilator") {
        missing.push("verilator (https://verilator.org)");
    }
    let cxx = std::env::var_os("CXX").and_then(|c| c.to_str().map(str::to_string));
    let cxx_ok = cxx
        .as_deref()
        .is_some_and(|c| on_path(c) || Path::new(c).is_file());
    if !cxx_ok && !on_path("g++") && !on_path("clang++") {
        missing.push("a C++ compiler (g++ or clang++ on PATH, or set CXX)");
    }
    if !on_path("make") {
        missing.push("make (verilator --build drives make)");
    }
    if missing.is_empty() {
        return true;
    }
    let what = missing.join(", ");
    if rtl_opted_out() {
        eprintln!("co-sim toolchain incomplete ({what}); skipping (SDAC_ALLOW_NO_VERILATOR set)");
        return false;
    }
    panic!(
        "the full-NPU Verilator co-simulation gate cannot run; missing from PATH: {what}.\n\
         Install the missing tools and retry, or set\n\
         SDAC_ALLOW_NO_VERILATOR=1 to skip the RTL gate tests."
    );
}

/// The test-scale co-sim config (32x32, 1+1+4 KiB, 64-bit bus): a real
/// 1024-PE array (far beyond the Rust-simmed 8x8 fixtures) at a size the
/// compiled C++ co-sim executes in reasonable time.
fn cosim_cfg(precision: Precision, model: &str) -> HwConfig {
    HwConfig {
        model: model.into(),
        tech: "sky130_small".into(),
        pe_rows: 32,
        pe_cols: 32,
        precision,
        weight_sram_kb: 1,
        act_sram_kb: 1,
        acc_sram_kb: 4,
        dma_bus_bits: 64,
        vector_lanes: 32,
        fifo_depth: 32,
        spare_pe_cols: 4,
        spare_sram_rows: 382,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        dse: Default::default(),
    }
}

fn repo_file(name: &str) -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(name)
}

fn load_model(file: &str) -> ModelGraph {
    let text =
        std::fs::read_to_string(repo_file(file)).unwrap_or_else(|e| panic!("reading {file}: {e}"));
    ModelFile::from_toml(&text)
        .unwrap_or_else(|e| panic!("{file} does not parse/validate: {e}"))
        .get(None)
        .expect("has a model")
        .clone()
}

/// The expected final off-chip state + the byte-compare mask.
///
/// Only the regions the schedule actually stores (`DmaStore` uops) change
/// off-chip state; a stored region's final content is its tensor's golden
/// values (a region's final bytes are the last slice stored into it, and
/// every tile/store of a region lands the corresponding slice of the
/// tensor's final data). Every other byte — read-only input/weight
/// staging, never-stored staged regions, and the whole buffer outside the
/// regions — must remain exactly as filled (a spurious store anywhere
/// fails the gate). Bytes that sit inside a stored region's row span but
/// carry no element (beat-padded tails of narrow rows) hold on-chip
/// residue, not architectural state, so they are masked out of the
/// compare.
fn expected_ext(
    ext_init: &[u8],
    p: &Program,
    plan: &sdac_compiler::TensorPlan,
    c: &HwConfig,
    all: &[Option<Vec<i32>>],
    sched_uops: &[sdac_ir::microcode::MicroOp],
) -> (Vec<u8>, Vec<u8>) {
    // A region is stored when any `DmaStore` targets an address inside its
    // span: strip/row stores address `elem_off` offsets, not just the base.
    let stored_addrs: Vec<u32> = sched_uops
        .iter()
        .filter(|u| u.kind == UopKind::DmaStore)
        .map(|u| u.ext_addr)
        .collect();
    let mut ext = ext_init.to_vec();
    let mut data_off = vec![false; ext.len()];
    let mut spanned = vec![false; ext.len()];
    for r in &plan.regions {
        let end = r.ext_addr as u64 + r.size() as u64;
        let is_stored = stored_addrs
            .iter()
            .any(|a| *a as u64 >= r.ext_addr as u64 && (*a as u64) < end);
        if !is_stored {
            continue; // never stored: must remain exactly as filled
        }
        let dom = p.tensor(r.tensor).expect("region tensor exists").domain;
        let vals = all[r.tensor as usize].as_ref().unwrap_or_else(|| {
            panic!(
                "stored region tensor {} not produced by the golden run",
                r.tensor
            )
        });
        for rr in 0..r.rows {
            for cc in 0..r.cols {
                let off = r.elem_off(c, rr, cc) as usize;
                let v = vals[rr as usize * r.cols as usize + cc as usize];
                match dom {
                    Domain::C => {
                        ext[off..off + 4].copy_from_slice(&v.to_le_bytes());
                        data_off[off..off + 4].fill(true);
                    }
                    Domain::A8 => {
                        ext[off] = v as i8 as u8;
                        data_off[off] = true;
                    }
                    Domain::W => panic!("a weight region is never stored"),
                }
            }
        }
        let end = ((r.ext_addr as usize) + (r.rows as usize) * (r.stride as usize)).min(ext.len());
        for flag in &mut spanned[(r.ext_addr as usize)..end] {
            *flag = true;
        }
    }
    let mask: Vec<u8> = (0..ext.len())
        .map(|i| if data_off[i] || !spanned[i] { 1 } else { 0 })
        .collect();
    (ext, mask)
}

/// The 8x8 config the Rust CycleSim e2e tests run (doc §9 sim-scale):
/// the same geometry whose RTL behavior is already bit-exact-validated by
/// the harness — the fast co-sim gate.
fn cosim_cfg8(model: &str) -> HwConfig {
    HwConfig {
        model: model.into(),
        tech: "t".into(),
        pe_rows: 8,
        pe_cols: 8,
        precision: Precision::Int8,
        weight_sram_kb: 1,
        act_sram_kb: 1,
        acc_sram_kb: 1,
        dma_bus_bits: 64,
        vector_lanes: 8,
        fifo_depth: 16,
        spare_pe_cols: 1,
        spare_sram_rows: 1,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        dse: Default::default(),
    }
}

/// The 16x16 config the GDN head-loop e2e runs (plan Phase 5d-4 — the
/// geometry gate holds: d_h = 8 beat-aligned, d = 16 <= pe_cols): the RTL
/// co-sim of the TWO-loop frame shape (the nested head + time frames, the
/// stepping weight W-loads, the iteration-invariant mask-0xf A-loads, the
/// resident pass-B accumulator) — none of which the 8x8/32x32 co-sims
/// reach (their GDNs fall back to the unrolled per-head form).
fn cosim_cfg16(model: &str) -> HwConfig {
    HwConfig {
        model: model.into(),
        tech: "t".into(),
        pe_rows: 16,
        pe_cols: 16,
        precision: Precision::Int8,
        weight_sram_kb: 1,
        act_sram_kb: 1,
        acc_sram_kb: 1,
        dma_bus_bits: 64,
        vector_lanes: 16,
        fifo_depth: 16,
        spare_pe_cols: 1,
        spare_sram_rows: 1,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        dse: Default::default(),
    }
}

/// The full pre-norm block the Rust e2e gate runs on 8x8 (residual save,
/// GQA attention with partial RoPE, residual add, SwiGLU FFN + output
/// projection, second residual add).
fn pre_norm_block() -> ModelGraph {
    use sdac_ir::model::LayerSpec;
    ModelGraph {
        name: "pre_norm_block".into(),
        max_seq_len: None,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers: vec![
            LayerSpec::ResidualSave { slot: 0 },
            LayerSpec::RmsNorm { m: 8, n: 8 },
            LayerSpec::FusedAttention {
                m: 8,
                d: 8,
                heads: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: Some(2),
                rope_dim: Some(2),
            },
            LayerSpec::ResidualAdd { slot: 0 },
            LayerSpec::ResidualSave { slot: 1 },
            LayerSpec::RmsNorm { m: 8, n: 8 },
            LayerSpec::SwiGLU {
                m: 8,
                n: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
            LayerSpec::MatMul {
                m: 8,
                n: 8,
                k: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
            LayerSpec::ResidualAdd { slot: 1 },
        ],
    }
}

fn cosim_graph(tag: &str, graph: &ModelGraph, cfg: &HwConfig) {
    let t0 = std::time::Instant::now();
    let p = lower(graph, cfg).expect("lowers");
    let plan = build_plan(&p, cfg).expect("plans");
    let sched = schedule(&p, &plan, cfg).expect("schedules");

    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut ext = vec![0u8; ext_len];
    fill_ext(&mut ext, &p, &plan).expect("fills");
    let all = golden_run_all(&p, &plan, &mut ext, 0).expect("golden");
    let (expect, mask) = expected_ext(&ext, &p, &plan, cfg, &all, &sched.uops);

    let t_plan = t0.elapsed();

    // Emit the RTL.
    let work = std::env::temp_dir().join(format!("sdac_cosim_npu_{tag}_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&work);
    std::fs::create_dir_all(&work).expect("create workdir");
    let sv_dir = work.join("sv");
    let mut ctx = Context::new();
    build_npu(&mut ctx, cfg, sched.uops.len() as u32).expect("build_npu");
    ctx.check().expect("check");
    let files = emit_sv(&ctx, &sv_dir).expect("emit sv");

    // Stage the testbench + data files.
    let tb_src = Path::new(env!("CARGO_MANIFEST_DIR")).join("../sdac-arch/cosim/tb_npu.cpp");
    std::fs::copy(&tb_src, work.join("tb_npu.cpp")).expect("copy tb");
    std::fs::write(
        work.join("meta.txt"),
        format!(
            "bus_bytes=8\next_len={ext_len}\nuop_count={}\nmain_pc={}\ncap={CAP_CYCLES}\n",
            sched.uops.len(),
            sched.subroutines[1].start_pc
        ),
    )
    .expect("write meta");
    let mut uops = Vec::with_capacity(sched.uops.len() * 24);
    for uop in &sched.uops {
        for w in uop.to_words() {
            uops.extend_from_slice(&w.to_le_bytes());
        }
    }
    std::fs::write(work.join("uops.bin"), &uops).expect("write uops");
    std::fs::write(work.join("ext_init.bin"), &ext).expect("write ext_init");
    std::fs::write(work.join("ext_expect.bin"), &expect).expect("write ext_expect");
    std::fs::write(work.join("mask.bin"), &mask).expect("write mask");
    let t_emit = t0.elapsed();

    // Stage 1: the -Wall lint gate at this geometry (lint_top covers 8x8).
    let mut cmd = Command::new("verilator");
    cmd.arg("--lint-only")
        .arg("-Wall")
        .arg("--sv")
        .arg("--top-module")
        .arg(TOP);
    for f in &files {
        cmd.arg(f);
    }
    let out = cmd.output().expect("run verilator lint");
    assert!(
        out.status.success(),
        "verilator --lint-only failed on {TOP} (32x32)\n--- stdout ---\n{}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let t_lint = t0.elapsed();

    // Stage 2: the co-simulation build (C++; tb_npu.cpp is the main).
    // Build-time tuning for the large generated C++: verilated.mk compiles
    // the generated code with `OPT_FAST = -Os` by default; `-O1` compiles
    // ~3x faster for a slightly slower simulation (measured on the 32x32
    // llama co-sim: build 169 s -> 61 s, run 8.1 s -> 9.6 s — the run phase
    // is small next to the build). GNU make treats MAKEFLAGS assignments as
    // command-line variables, which override the makefile's default.
    let obj = work.join("obj");
    let mut cmd = Command::new("verilator");
    cmd.arg("--cc")
        .arg("--exe")
        .arg("--build")
        .arg("-O2")
        .arg("--top-module")
        .arg(TOP)
        .arg("-Mdir")
        .arg(obj.display().to_string());
    for f in &files {
        cmd.arg(f);
    }
    cmd.arg(work.join("tb_npu.cpp").display().to_string());
    cmd.env("MAKEFLAGS", "OPT_FAST=-O1");
    let out = cmd.output().expect("run verilator build");
    assert!(
        out.status.success(),
        "verilator co-sim build failed\n--- stdout ---\n{}\n--- stderr ---\n{}",
        String::from_utf8_lossy(&out.stdout),
        String::from_utf8_lossy(&out.stderr)
    );
    let t_build = t0.elapsed();

    // Stage 3: run the co-simulation to halt.
    let bin = obj.join(format!("V{TOP}"));
    let out = Command::new(&bin)
        .arg(&work)
        .output()
        .unwrap_or_else(|e| panic!("running {bin:?}: {e}"));
    let stdout = String::from_utf8_lossy(&out.stdout).into_owned();
    let stderr = String::from_utf8_lossy(&out.stderr).into_owned();
    if !out.status.success() {
        eprintln!(
            "co-sim {tag}: leaving workdir {} for inspection",
            work.display()
        );
        panic!(
            "co-sim binary failed ({tag}): {}\n--- stdout ---\n{}--- stderr ---\n{}",
            out.status, stdout, stderr
        );
    }
    assert!(
        stdout.contains("COSIM BIT-EXACT"),
        "co-sim {tag}: no BIT-EXACT line\n{stdout}\n{stderr}"
    );
    let t_run = t0.elapsed();
    println!("{stdout}");
    eprintln!(
        "co-sim {tag} timing: plan+golden={:.1}s emit+stage={:.1}s lint={:.1}s \
         build={:.1}s run={:.1}s",
        t_plan.as_secs_f64(),
        (t_emit - t_plan).as_secs_f64(),
        (t_lint - t_emit).as_secs_f64(),
        (t_build - t_lint).as_secs_f64(),
        (t_run - t_build).as_secs_f64()
    );
    let _ = std::fs::remove_dir_all(&work);
}

/// Co-sim a repo model file at the 32x32 co-sim config.
fn cosim_model(file: &str, tag: &str, precision: Precision) {
    if !probe_toolchain() {
        return; // toolchain incomplete + opted out: skip the co-sim
    }
    let graph = load_model(file);
    let cfg = cosim_cfg(precision, &graph.name);
    cosim_graph(tag, &graph, &cfg);
}

/// Co-sim a model graph on an explicit config.
fn cosim_cfgd(tag: &str, graph: &ModelGraph, cfg: &HwConfig) {
    if !probe_toolchain() {
        return; // toolchain incomplete + opted out: skip the co-sim
    }
    cosim_graph(tag, graph, cfg);
}

/// Fast gate: the pre-norm block (GQA + partial RoPE + residuals + SwiGLU)
/// on the 8x8 geometry — the same model+config the Rust e2e gate runs, now
/// through the emitted RTL.
#[test]
fn cosim_pre_norm_block_8x8_bit_exact() {
    let g = pre_norm_block();
    cosim_cfgd("block8", &g, &cosim_cfg8(&g.name));
}

/// The 32x64 llama reference model on the 32x32 config: a 1024-PE array the
/// Rust CycleSim covers only impractically (doc §9).
#[test]
fn cosim_llama_block_bit_exact() {
    cosim_model("model_llama_block.toml", "llama", Precision::Int8);
}

/// The 32x64 Qwen3.8-style hybrid reference model (GQA attention + partial
/// RoPE, then a Gated DeltaNet sub-layer instead of the FFN) on the 32x32
/// config — the first co-sim of a `PrimOp::Loop` frame (the per-head GDN
/// recurrence, doc §5.2) and of the vec-pipe row-offset launch latching
/// (the Sub's stream operand is co-located above the loop-live state).
#[test]
fn cosim_qwen38_hybrid_block_bit_exact() {
    cosim_model("model_qwen38_hybrid_block.toml", "hybrid", Precision::Int8);
}

/// The GDN head-loop lowering (plan Phase 5d-4) through the emitted RTL on
/// the 16x16 geometry — the gate holds (d_h = 8 beat-aligned, d = 16 <=
/// pe_cols), so the schedule is the TWO-loop form: the nested head + time
/// frames (LOOP_DEPTH 2), the stepping weight W-loads riding the head frame,
/// the iteration-invariant mask-0xf `x` / state zero A-loads, and the
/// resident pass-B accumulator (the C-load zero-init + the SRAM RMW-add).
/// None of these reach the 8x8/32x32 co-sims (their GDNs fall back to the
/// unrolled per-head form), so this is the RTL validation of the new frame
/// shapes — the same model+config the Rust e2e gate (`e2e_gdn_head_loops_
/// bit_exact`) runs, now through the Verilator RTL.
#[test]
fn cosim_gdn_head_loops_16x16_bit_exact() {
    use sdac_ir::model::LayerSpec;
    let g = ModelGraph {
        name: "gdn_loops".into(),
        max_seq_len: None,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers: vec![LayerSpec::GatedDeltaNet {
            m: 8,
            d: 16,
            heads: 2,
            weight: Precision::Int8,
            act: Precision::Int8,
        }],
    };
    cosim_cfgd("gdn16", &g, &cosim_cfg16(&g.name));
}

/// The 32x32 config for the nested-geometry attention co-sim (plan Phase
/// 6d): the looped attention's projections' k = d = 32 single k-tile needs
/// `w_depth >= 32` — the 1 KiB W-SRAM gives `w_depth = 2048·8/(36·8) = 28`
/// (`cosim_cfg`), so the W-SRAM doubles to 2 KiB (`w_depth = 56`). The
/// 1 KiB act-SRAM's `a_depth = 32` holds the d = 32 operands and the 4 KiB
/// acc-SRAM's `c_depth = 32` holds the S/O C rows.
fn cosim_cfg_nested32(model: &str) -> HwConfig {
    HwConfig {
        model: model.into(),
        tech: "t".into(),
        pe_rows: 32,
        pe_cols: 32,
        precision: Precision::Int8,
        weight_sram_kb: 2,
        act_sram_kb: 1,
        acc_sram_kb: 4,
        dma_bus_bits: 64,
        vector_lanes: 32,
        fifo_depth: 32,
        spare_pe_cols: 4,
        spare_sram_rows: 382,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        dse: Default::default(),
    }
}

/// The nested-geometry attention head loops (plan Phase 6d) through the
/// emitted RTL on the 32x32 geometry: m=8, d=32, heads=4, kv_heads=2,
/// rope=8 — the TRUE nesting (g = 2): the FRAMED A1 group loop (count = 2)
/// with the nested A2 head-in-group loop (count = 2) + the count = 4 pass-B
/// loop, the multi-frame Q W-load (riding BOTH stepping frames — the
/// golden's `b_off_extra` = a1·g·d_h + a2·d_h), the g = 2 ktr8/v8 pitch
/// composition at the shared R = max(m, d) = 32 pitch, and the looped
/// RoPE. None of the existing co-sims reach it: the 8x8/32x32 model co-sims'
/// attentions fall back to the unrolled form (d > pe_cols or the beat gate —
/// the llama block's d = 64 > 32), the 16x16 geometry cannot hold d >= 32,
/// and the schedule census tests run MHA (g = 1 inlines A2). The Single
/// cache mode keeps the co-sim off the cached flow's A-bank-bound decode
/// (the looped decode's `max_seq >= g·d = 64` exceeds this geometry's
/// `a_depth = 32`); the cached looped flow's RTL validation is the 16x16
/// e2e (g = 1) + this test's nesting.
#[test]
fn cosim_attention_head_loops_32x32_bit_exact() {
    use sdac_compiler::PrimOp;
    use sdac_ir::model::LayerSpec;
    let g = ModelGraph {
        name: "attn_loops".into(),
        max_seq_len: None,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers: vec![LayerSpec::FusedAttention {
            m: 8,
            d: 32,
            heads: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: Some(2),
            rope_dim: Some(8),
        }],
    };
    let cfg = cosim_cfg_nested32(&g.name);
    // Structural pre-check: the co-sim must validate the NESTED loop form
    // (a gate regression would silently fall back to the unrolled per-head
    // expansion and still co-sim bit-exact). The nesting: A1 (count =
    // kv_heads = 2, the framed group loop, weight_off_step = g·d_h) carries
    // the nested A2 (count = g = 2, weight_off_step = d_h, the 7-op
    // per-head chain with RoPE); pass B is its own top-level loop (count =
    // heads = 4, the single resident-accumulator matmul).
    let p = lower(&g, &cfg).expect("lowers");
    let top: Vec<&PrimOp> = p
        .ops()
        .iter()
        .filter(|op| matches!(op, PrimOp::Loop { .. }))
        .collect();
    assert_eq!(top.len(), 2, "the A1 + pass-B top-level loops: {top:?}");
    let (a1, b) = match (&top[0], &top[1]) {
        (
            PrimOp::Loop {
                count: c1,
                weight_off_step: s1,
                body: b1,
                ..
            },
            PrimOp::Loop {
                count: c2,
                weight_off_step: s2,
                body: b2,
                ..
            },
        ) => {
            assert_eq!((*c1, *s1), (2, 16), "A1: count = kv_heads, step = g·d_h");
            assert_eq!((*c2, *s2), (4, 8), "B: count = heads, step = d_h");
            (b1, b2)
        }
        _ => unreachable!(),
    };
    let a2 = a1
        .iter()
        .find_map(|op| match op {
            PrimOp::Loop {
                count,
                weight_off_step,
                body,
                ..
            } if *count == 2 && *weight_off_step == 8 => Some(body),
            _ => None,
        })
        .expect("A1 carries the nested A2 head-in-group loop");
    assert_eq!(a2.len(), 7, "the 7-op per-head chain (Q..O8, RoPE inline)");
    match &b[0] {
        PrimOp::MatMul(mm) => assert!(!mm.zero_acc, "Y accumulates across head iterations"),
        _ => panic!("pass B's body must be the single matmul"),
    }
    cosim_cfgd("attn32", &g, &cfg);
}

/// The looped Flash Attention (plan Phase 7b) through the emitted RTL on the
/// 8x8 geometry — the FIRST co-sim of the tiled online-softmax path: the head
/// loop (count = heads = 8, the packed q8g/o8g/ktr8g/v8g streams) wraps the
/// four per-query-tile KV loops (count = n_kv = 4, the resident O accumulator
/// carrying the per-row state across the `FlashSoftmax` uops) + the per-tile
/// `FlashNormalize`, and Loop B (7b-2) rolls the pass-B head matmuls into one
/// top-level wide-C RMW frame. None of the existing co-sims reach it: the flash
/// path needs `m > min(pe_rows, pe_cols)` and `d > pe_cols`, and the 8x8/32x32
/// model co-sims' attentions all take the fast path (their `m` is not > the
/// array min, or `d <= pe_cols`). This is the RTL validation of the flash frame
/// shapes — the same model+config the Rust e2e gate
/// (`e2e_flash_attention_bit_exact`) runs, now through the Verilator RTL.
#[test]
fn cosim_flash_attention_8x8_bit_exact() {
    use sdac_compiler::PrimOp;
    use sdac_ir::microcode::VecKind;
    use sdac_ir::model::LayerSpec;
    let g = ModelGraph {
        name: "flash_loops".into(),
        max_seq_len: None,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers: vec![LayerSpec::FusedAttention {
            m: 32,
            d: 64,
            heads: 8,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: None,
            rope_dim: None,
        }],
    };
    let cfg = cosim_cfg8(&g.name);
    // Structural pre-check: the co-sim must validate the LOOPED flash (a gate
    // regression would silently fall back to the unrolled per-head expansion
    // and still co-sim bit-exact). The shape: the head loop (count = heads) +
    // Loop B (count = heads, the single wide-C RMW matmul) are the top-level
    // loops; the head body carries the four per-query-tile KV loops (each the
    // S mm + FlashSoftmax + resident O mm) + four FlashNormalize.
    let p = lower(&g, &cfg).expect("lowers");
    let top: Vec<&PrimOp> = p
        .ops()
        .iter()
        .filter(|op| matches!(op, PrimOp::Loop { .. }))
        .collect();
    assert_eq!(
        top.len(),
        2,
        "the head loop + Loop B are the top-level loops: {top:?}"
    );
    let (head_body, b_body) = match (&top[0], &top[1]) {
        (
            PrimOp::Loop {
                count: c1,
                streams: s1,
                body: b1,
                ..
            },
            PrimOp::Loop {
                count: c2,
                body: b2,
                ..
            },
        ) => {
            assert_eq!(*c1, 8, "the head loop runs over the heads");
            assert_eq!(
                s1.len(),
                4,
                "the packed q8g/o8g/ktr8g/v8g streams step the head frame"
            );
            assert_eq!(*c2, 8, "Loop B runs over the heads");
            (b1, b2)
        }
        _ => unreachable!(),
    };
    let kv_loops: Vec<&PrimOp> = head_body
        .iter()
        .filter(|b| matches!(b, PrimOp::Loop { .. }))
        .collect();
    assert_eq!(kv_loops.len(), 4, "one KV loop per query tile");
    assert_eq!(
        head_body
            .iter()
            .filter(|b| matches!(b, PrimOp::Vec(v) if v.kind == VecKind::FlashNormalize))
            .count(),
        4,
        "one FlashNormalize per query tile"
    );
    for kv in kv_loops {
        if let PrimOp::Loop { count, body, .. } = kv {
            assert_eq!(*count, 4, "the KV loop runs over the KV tiles");
            assert_eq!(
                body.iter()
                    .filter(|b| matches!(b, PrimOp::MatMul(_)))
                    .count(),
                2,
                "the KV body is the S mm + the resident O mm"
            );
            assert!(
                matches!(&body[2], PrimOp::MatMul(mm) if !mm.zero_acc),
                "the O mm is the resident accumulator"
            );
        }
    }
    match &b_body[0] {
        PrimOp::MatMul(mm) => {
            assert!(
                !mm.zero_acc,
                "Loop B's Y accumulates across head iterations"
            )
        }
        _ => panic!("Loop B's body must be the single wide-C RMW matmul"),
    }
    cosim_cfgd("flash8", &g, &cfg);
}

/// The looped Flash Attention under GQA + partial RoPE through the emitted
/// RTL on the 8x8 geometry — the DEEPEST looped frame nesting the compiler
/// emits (LOOP_DEPTH 4's rationale, doc §4.4): the group loop (count =
/// kv_heads = 2) frames the head-in-group loop (count = g = 4), each wrapping
/// the four per-query-tile KV loops (depth 3), with the per-group K^T re-pack
/// chain (RoPE at the KV tile's position base) shared by the group's query
/// heads. The MHA flash co-sim above only reaches depth 2 (g = 1 merges the
/// group level into the head loop) and carries no RoPE; this is the RTL
/// validation of the depth-3 stacking + the flash RoPE — the same model+config
/// the Rust e2e gate (`e2e_flash_attention_gqa_rope_bit_exact`) runs.
#[test]
fn cosim_flash_attention_gqa_rope_8x8_bit_exact() {
    use sdac_compiler::PrimOp;
    use sdac_ir::microcode::VecKind;
    use sdac_ir::model::LayerSpec;
    let g = ModelGraph {
        name: "flash_gqa_loops".into(),
        max_seq_len: None,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers: vec![LayerSpec::FusedAttention {
            m: 32,
            d: 64,
            heads: 8,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: Some(2),
            rope_dim: Some(4),
        }],
    };
    let cfg = cosim_cfg8(&g.name);
    // Structural pre-check: the group loop (count = kv_heads) + Loop B are the
    // top-level loops; the group body is the head-in-group loop (count = g),
    // whose body carries the four KV loops + four FlashNormalize; Loop B is the
    // single wide-C RMW matmul. (A gate regression to the unrolled form would
    // still co-sim bit-exact, so the form is pinned here.)
    let p = lower(&g, &cfg).expect("lowers");
    let top: Vec<&PrimOp> = p
        .ops()
        .iter()
        .filter(|op| matches!(op, PrimOp::Loop { .. }))
        .collect();
    assert_eq!(
        top.len(),
        2,
        "the group loop + Loop B are the top-level loops: {top:?}"
    );
    // top[0] = the group loop (count = kv_heads), top[1] = Loop B.
    let (group_body, b_body) = match (&top[0], &top[1]) {
        (
            PrimOp::Loop {
                count: cg,
                streams: sg,
                body: bg,
                ..
            },
            PrimOp::Loop {
                count: cb,
                streams: sb,
                body: bb,
                ..
            },
        ) => {
            assert_eq!(*cg, 2, "the group loop runs over the KV groups");
            assert_eq!(sg.len(), 4, "the packed group + q8g/o8g streams");
            assert_eq!(bg.len(), 1, "the group body is the head-in-group loop");
            assert_eq!(*cb, 8, "Loop B runs over the heads");
            assert_eq!(sb.len(), 1, "Loop B streams the packed o8g");
            (bg, bb)
        }
        _ => unreachable!(),
    };
    // The head-in-group loop is the group body's single op (count = g).
    let head_body = match &group_body[0] {
        PrimOp::Loop {
            count,
            streams,
            body,
            ..
        } => {
            assert_eq!(*count, 4, "the head loop runs over the g heads");
            assert_eq!(
                streams.len(),
                2,
                "only the packed q8g/o8g ride the head frame (Decision 7)"
            );
            body
        }
        _ => unreachable!(),
    };
    let kv_loops: Vec<&PrimOp> = head_body
        .iter()
        .filter(|b| matches!(b, PrimOp::Loop { .. }))
        .collect();
    assert_eq!(kv_loops.len(), 4, "one KV loop per query tile");
    assert_eq!(
        head_body
            .iter()
            .filter(|b| matches!(b, PrimOp::Vec(v) if v.kind == VecKind::FlashNormalize))
            .count(),
        4,
        "one FlashNormalize per query tile"
    );
    for kv in kv_loops {
        if let PrimOp::Loop { count, body, .. } = kv {
            assert_eq!(*count, 4, "the KV loop runs over the KV tiles");
            assert!(
                matches!(&body[2], PrimOp::MatMul(mm) if !mm.zero_acc),
                "the O mm is the resident accumulator"
            );
        }
    }
    match &b_body[0] {
        PrimOp::MatMul(mm) => {
            assert!(
                !mm.zero_acc,
                "Loop B's Y accumulates across head iterations"
            )
        }
        _ => panic!("Loop B's body must be the single wide-C RMW matmul"),
    }
    cosim_cfgd("flashgqa8", &g, &cfg);
}
