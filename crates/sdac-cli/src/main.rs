//! `sdac` — the command-line interface (doc §7).
//!
//! ```text
//! sdac design --model <model.toml|model.gguf> --tech <tech.toml> --out <hw_config.toml>
//!             [--model-name NAME] [--seq-len N] [--pe-rows N] [--pe-cols N]
//!             [--weight-sram-kb N] [--act-sram-kb N] [--acc-sram-kb N]
//!             [--dma-bus-bits N] [--spare-sram-rows N]
//!     # DSE (optionally pinned, doc §6) -> hw_config.toml + <out>.report.{json,md}
//! sdac generate --config <hw_config.toml> --out-dir <build_rtl/> [--uops N]
//!     # builds the NPU DAG, emits *.sv + arch_summary.md (+ verilator lint gate)
//! sdac compile --model <model.toml|model.gguf> --config <hw_config.toml>
//!              --out <model.sdac-bin> [--model-name NAME] [--seq-len N]
//!              [--max-seq-len N]
//!     # graph + config -> Bundle (plan + uops + staged image) -> one artifact
//!     # (.gguf: the requantized tensor weights are staged into the image)
//!     # (--max-seq-len: cached prefill + decode lowering; .toml prefill_len =
//!     #  the model's m, --seq-len must not conflict)
//! sdac serve --bundle <model.sdac-bin> [--backend auto|jit|interp] [--cap N]
//!     # line-oriented JSON requests on stdin -> {"output": [...], "cycles": N}
//!     # on stdout; each request is one cold boot (MBIST + harvest + run)
//! sdac verify --bundle <model.sdac-bin> [--backend ...] [--cap N]   (hidden)
//!     # run the bundle on the NPU harness, bit-exact vs the golden model
//! ```

use std::io::{BufRead, Write};
use std::path::{Path, PathBuf};
use std::process::Command;

use anyhow::{Context, Result, bail, ensure};
use clap::{Parser, Subcommand};
use sdac_arch::{Harness, SimStats};
use sdac_compiler::bundle::Bundle;
use sdac_compiler::{est_cycles, golden_run, uop_rom_report};
use sdac_dse::explore;
use sdac_hdl::sim::SimBackend;
use sdac_ir::model::{ModelFile, ModelGraph};
use sdac_ir::{GgufFile, HwConfig, HwConstraints, TechSpec};

#[derive(Parser)]
#[command(
    name = "sdac",
    about = "workload- and PDK-driven AI-accelerator ASIC generator + cycle-accurate simulator"
)]
struct Cli {
    #[command(subcommand)]
    cmd: Cmd,
}

#[derive(Subcommand)]
enum Cmd {
    /// Design-space exploration: sweep the candidate grid (optionally with
    /// pinned constraints) and write the selected config + JSON/Markdown
    /// reports.
    Design {
        /// Model file (model.toml or model.gguf)
        #[arg(long)]
        model: PathBuf,
        /// Technology file (tech.toml)
        #[arg(long)]
        tech: PathBuf,
        /// Output path for hw_config.toml (reports go to <out>.report.*)
        #[arg(long)]
        out: PathBuf,
        /// Model name within a multi-model .toml file (default: the first;
        /// not used for .gguf models)
        #[arg(long)]
        model_name: Option<String>,
        /// Token rows (m) of every block layer for a .gguf model (default 128)
        #[arg(long, default_value_t = 128u32)]
        seq_len: u32,
        /// Pin the systolic array rows (DSE constraint, doc §6)
        #[arg(long)]
        pe_rows: Option<u32>,
        /// Pin the systolic array columns (DSE constraint, doc §6)
        #[arg(long)]
        pe_cols: Option<u32>,
        /// Pin the weight scratchpad in KiB (DSE constraint, doc §6)
        #[arg(long)]
        weight_sram_kb: Option<u32>,
        /// Pin the activation scratchpad in KiB (DSE constraint, doc §6)
        #[arg(long)]
        act_sram_kb: Option<u32>,
        /// Pin the accumulator scratchpad in KiB (DSE constraint, doc §6)
        #[arg(long)]
        acc_sram_kb: Option<u32>,
        /// Pin the off-chip DMA bus width in bits (DSE constraint, doc §6)
        #[arg(long)]
        dma_bus_bits: Option<u32>,
        /// Pin the yield-hardening SRAM spare rows (overrides the derived
        /// default; DSE constraint, doc §6)
        #[arg(long)]
        spare_sram_rows: Option<u32>,
    },
    /// Emit the RTL for a config (DSE-free): *.sv + arch_summary.md, with
    /// the verilator lint gate when Verilator is on PATH.
    Generate {
        /// hw_config.toml
        #[arg(long)]
        config: PathBuf,
        /// Output directory for the emitted *.sv + arch_summary.md
        #[arg(long)]
        out_dir: PathBuf,
        /// Uop ROM depth for the emitted top (default 256)
        #[arg(long, default_value_t = 256u32)]
        uops: u32,
    },
    /// Compile a model + config into a self-contained .sdac-bin bundle
    /// (doc §5.4): the plan, the uop stream, and the staged off-chip image.
    Compile {
        /// Model file (model.toml or model.gguf)
        #[arg(long)]
        model: PathBuf,
        /// hw_config.toml (the resolved design)
        #[arg(long)]
        config: PathBuf,
        /// Output path for the bundle
        #[arg(long)]
        out: PathBuf,
        /// Model name within a multi-model .toml file (default: the first;
        /// not used for .gguf models)
        #[arg(long)]
        model_name: Option<String>,
        /// Token rows (m) of every block layer for a .gguf model — the
        /// prefill length (default 128). For a .toml model the prefill length
        /// is the model's own m; passing --seq-len with a conflicting value is
        /// an error.
        #[arg(long)]
        seq_len: Option<u32>,
        /// Context window: provision the KV caches / decode attention for this
        /// many token positions and lower to a cached prefill + decode program
        /// (overrides the model's `max_seq_len`; omit for single-pass lowering)
        #[arg(long)]
        max_seq_len: Option<u32>,
    },
    /// Serve a compiled bundle: line-oriented JSON requests on stdin,
    /// responses on stdout. Each request is one cold boot (MBIST self-test,
    /// harvest, run), so the loop is a reference server, not a throughput
    /// one.
    Serve {
        /// The .sdac-bin bundle
        #[arg(long)]
        bundle: PathBuf,
        /// Cycle-sim backend: auto | jit | interp (default: $SDAC_SIM_BACKEND, else auto)
        #[arg(long)]
        backend: Option<String>,
        /// Simulation cycle cap per request (default 20M)
        #[arg(long, default_value_t = 20_000_000u64)]
        cap: u64,
    },
    /// Verify a bundle: run it on the NPU harness and check the output
    /// bit-exact against the golden model (mismatch = hard error).
    #[command(hide = true)]
    Verify {
        /// The .sdac-bin bundle
        #[arg(long)]
        bundle: PathBuf,
        /// Cycle-sim backend: auto | jit | interp (default: $SDAC_SIM_BACKEND, else auto)
        #[arg(long)]
        backend: Option<String>,
        /// Simulation cycle cap (default 20M)
        #[arg(long, default_value_t = 20_000_000u64)]
        cap: u64,
    },
}

fn main() -> Result<()> {
    match Cli::parse().cmd {
        Cmd::Design {
            model,
            tech,
            out,
            model_name,
            seq_len,
            pe_rows,
            pe_cols,
            weight_sram_kb,
            act_sram_kb,
            acc_sram_kb,
            dma_bus_bits,
            spare_sram_rows,
        } => cmd_design(
            &model,
            &tech,
            &out,
            model_name.as_deref(),
            seq_len,
            HwConstraints {
                pe_rows,
                pe_cols,
                weight_sram_kb,
                act_sram_kb,
                acc_sram_kb,
                dma_bus_bits,
                spare_sram_rows,
            },
        ),
        Cmd::Generate {
            config,
            out_dir,
            uops,
        } => cmd_generate(&config, &out_dir, uops),
        Cmd::Compile {
            model,
            config,
            out,
            model_name,
            seq_len,
            max_seq_len,
        } => cmd_compile(
            &model,
            &config,
            &out,
            model_name.as_deref(),
            seq_len,
            max_seq_len,
        ),
        Cmd::Serve {
            bundle,
            backend,
            cap,
        } => cmd_serve(&bundle, backend.as_deref(), cap),
        Cmd::Verify {
            bundle,
            backend,
            cap,
        } => cmd_verify(&bundle, backend.as_deref(), cap),
    }
}

// ---- shared loading --------------------------------------------------------

fn load_tech(path: &Path) -> Result<TechSpec> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading tech file {}", path.display()))?;
    toml::from_str(&text).with_context(|| format!("parsing tech file {}", path.display()))
}

fn load_model_graph(path: &Path, name: Option<&str>) -> Result<ModelGraph> {
    let text = std::fs::read_to_string(path)
        .with_context(|| format!("reading model file {}", path.display()))?;
    let file = ModelFile::from_toml(&text)
        .with_context(|| format!("parsing model file {}", path.display()))?;
    Ok(file.get(name)?.clone())
}

/// Load a model graph: `.gguf` files go through the GGUF reader (the graph
/// is extracted from the metadata at `seq_len` token rows, and the parsed
/// file is returned for weight staging at compile time), everything else
/// is a `.toml` model file. Returns the graph and the parsed GGUF (when
/// the model came from one).
fn load_graph(
    path: &Path,
    name: Option<&str>,
    seq_len: u32,
) -> Result<(ModelGraph, Option<GgufFile>)> {
    let is_gguf = path
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    if is_gguf {
        if let Some(n) = name {
            bail!(
                "--model-name `{n}` does not apply to GGUF models (a .gguf file carries one model)"
            );
        }
        let f = GgufFile::from_path(path)
            .with_context(|| format!("reading GGUF file {}", path.display()))?;
        let graph = f
            .extract_model_graph(seq_len)
            .with_context(|| format!("extracting the model graph from {}", path.display()))?;
        Ok((graph, Some(f)))
    } else {
        Ok((load_model_graph(path, name)?, None))
    }
}

/// `<out>.report.<ext>` alongside `out` (hw_config.toml -> hw_config.report.json).
fn report_path(out: &Path, ext: &str) -> PathBuf {
    let file = out
        .file_name()
        .map(|f| f.to_os_string())
        .unwrap_or_default();
    let stem = file
        .to_str()
        .map(|s| match s.rfind('.') {
            Some(i) => s[..i].to_string(),
            None => s.to_string(),
        })
        .unwrap_or_else(|| "report".into());
    out.with_file_name(format!("{stem}.report.{ext}"))
}

/// The model-source suffix for summaries (` (gguf, seq_len 128)`).
fn source_note(gguf: bool, seq_len: u32) -> String {
    if gguf {
        format!(" (gguf, seq_len {seq_len})")
    } else {
        String::new()
    }
}

// ---- design -----------------------------------------------------------------

fn cmd_design(
    model: &Path,
    tech: &Path,
    out: &Path,
    name: Option<&str>,
    seq_len: u32,
    pins: HwConstraints,
) -> Result<()> {
    let (graph, gguf) = load_graph(model, name, seq_len)?;
    let t: TechSpec = load_tech(tech)?;
    let report = explore(&graph, &t, if pins.is_empty() { None } else { Some(&pins) })
        .with_context(|| format!("DSE for model `{}`", graph.name))?;

    if let Some(parent) = out.parent() {
        std::fs::create_dir_all(parent).ok();
    }
    std::fs::write(out, report.selected.config.to_toml()?)
        .with_context(|| format!("writing {}", out.display()))?;
    let jpath = report_path(out, "json");
    std::fs::write(&jpath, report.to_json()?)
        .with_context(|| format!("writing {}", jpath.display()))?;
    let mpath = report_path(out, "md");
    let md = report.to_markdown();
    std::fs::write(&mpath, md).with_context(|| format!("writing {}", mpath.display()))?;

    let c = &report.selected.config;
    let pin_note = if pins.is_empty() {
        String::new()
    } else {
        format!(", pinned: {}", pins.describe())
    };
    println!(
        "DSE `{}`{} on `{}`{pin_note}: selected {}x{} PEs, {}+{}+{} KiB SRAM, {}-bit bus",
        graph.name,
        source_note(gguf.is_some(), seq_len),
        t.name,
        c.pe_rows,
        c.pe_cols,
        c.weight_sram_kb,
        c.act_sram_kb,
        c.acc_sram_kb,
        c.dma_bus_bits
    );
    println!(
        "  cycles={}  area={:.3} mm²  TOPS={:.4}  TOPS/W={:.2}  ({} of {} candidates feasible)",
        report.selected.total_cycles,
        c.dse.area_mm2,
        report.tops,
        report.tops_per_w,
        report.candidates_feasible,
        report.candidates_total
    );
    println!(
        "  wrote {}, {}, {}",
        out.display(),
        jpath.display(),
        mpath.display()
    );
    Ok(())
}

// ---- generate ----------------------------------------------------------------

fn cmd_generate(config: &Path, out_dir: &Path, uops: u32) -> Result<()> {
    let text = std::fs::read_to_string(config)
        .with_context(|| format!("reading config {}", config.display()))?;
    let cfg = HwConfig::from_toml(&text)
        .with_context(|| format!("parsing config {}", config.display()))?;

    std::fs::create_dir_all(out_dir).with_context(|| format!("creating {}", out_dir.display()))?;

    let mut ctx = sdac_hdl::Context::new();
    sdac_arch::build_npu(&mut ctx, &cfg, uops).context("building the NPU DAG")?;
    ctx.check().context("checking the NPU DAG")?;
    let files = sdac_hdl::sv::emit_sv(&ctx, out_dir).context("emitting SystemVerilog")?;

    let summary = arch_summary(&cfg, uops, &files);
    let spath = out_dir.join("arch_summary.md");
    std::fs::write(&spath, summary).with_context(|| format!("writing {}", spath.display()))?;

    // Optional lint gate (skipped with a notice when Verilator is absent).
    match Command::new("verilator").arg("--version").output() {
        Ok(o) if o.status.success() => {
            let lint = Command::new("verilator")
                .args(["--lint-only", "-Wall", "--sv"])
                .args(&files)
                .output()
                .context("running verilator")?;
            if !lint.status.success() {
                eprintln!("{}", String::from_utf8_lossy(&lint.stderr));
                bail!("verilator --lint-only -Wall --sv failed on the emitted RTL");
            }
            println!("  verilator --lint-only -Wall --sv: clean");
        }
        _ => eprintln!("verilator not found on PATH; skipping the lint gate"),
    }

    println!(
        "generate `{}`: {}x{} PEs, {}+{}+{} KiB SRAM, {}-bit bus, {}-uop ROM -> {} .sv files in {}",
        cfg.model,
        cfg.pe_rows,
        cfg.pe_cols,
        cfg.weight_sram_kb,
        cfg.act_sram_kb,
        cfg.acc_sram_kb,
        cfg.dma_bus_bits,
        uops,
        files.len(),
        out_dir.display()
    );
    Ok(())
}

/// The human-readable summary next to the emitted RTL.
fn arch_summary(cfg: &HwConfig, uops: u32, files: &[std::path::PathBuf]) -> String {
    let mut s = String::new();
    s.push_str(&format!(
        "# sdac architecture summary — `{}`\n\n",
        cfg.model
    ));
    s.push_str(&format!("- tech: `{}`\n", cfg.tech));
    s.push_str(&format!(
        "- PE array: {}x{} Int{} ({} physical columns with {} spares)\n",
        cfg.pe_rows,
        cfg.pe_cols,
        cfg.precision.name(),
        cfg.phys_cols(),
        cfg.spare_pe_cols
    ));
    s.push_str(&format!(
        "- SRAM: {} + {} + {} KiB (W/A/C), slice depths {} / {} / {}\n",
        cfg.weight_sram_kb,
        cfg.act_sram_kb,
        cfg.acc_sram_kb,
        cfg.w_slice_depth(),
        cfg.a_slice_depth(),
        cfg.c_slice_depth()
    ));
    s.push_str(&format!(
        "- DMA bus: {} bits; vector pipe: {} lanes; FIFO depth: {}\n",
        cfg.dma_bus_bits, cfg.vector_lanes, cfg.fifo_depth
    ));
    s.push_str(&format!("- uop ROM: {} entries x 192 bits\n\n", uops));
    s.push_str("Emitted files:\n\n");
    for f in files {
        s.push_str(&format!(
            "- `{}`\n",
            f.file_name().unwrap_or_default().to_string_lossy()
        ));
    }
    s
}

// ---- compile ------------------------------------------------------------------

fn cmd_compile(
    model: &Path,
    config: &Path,
    out: &Path,
    name: Option<&str>,
    seq_len: Option<u32>,
    max_seq_len: Option<u32>,
) -> Result<()> {
    let is_gguf = model
        .extension()
        .and_then(|e| e.to_str())
        .is_some_and(|e| e.eq_ignore_ascii_case("gguf"));
    // `.gguf`: --seq-len is the prefill-length knob (default 128) and stamps
    // the graph's m. `.toml`: the graph carries its own m (load_graph ignores
    // seq_len), so pass a placeholder.
    let seq_len_eff = seq_len.unwrap_or(128);
    let (mut graph, gguf) = load_graph(model, name, seq_len_eff)?;

    // Decision 10: for a `.toml` model the prefill length is the model's own
    // m; --seq-len with a conflicting value is an error (it is the .gguf
    // knob, not a .toml override).
    if !is_gguf {
        if let Some(n) = seq_len {
            let m = graph.input_shape().0;
            ensure!(
                n == m,
                "--seq-len {n} conflicts with the model `{}` prefill length \
                 m = {m} (for a .toml model --seq-len is not used; it is the \
                 .gguf prefill-length knob)",
                graph.name
            );
        }
    }

    // `--max-seq-len` overrides the graph's declared context window: it sizes
    // the KV caches and switches the lowering to the cached prefill + decode
    // program (Decision 7). `Bundle::compile` dispatches on the graph, and the
    // bundle stores this graph, so load-time recomputation matches.
    if let Some(msl) = max_seq_len {
        graph.max_seq_len = Some(msl);
    }

    let text = std::fs::read_to_string(config)
        .with_context(|| format!("reading config {}", config.display()))?;
    let cfg = HwConfig::from_toml(&text)
        .with_context(|| format!("parsing config {}", config.display()))?;

    // GGUF models stage their requantized tensors into the image; `.toml`
    // models keep the seeded golden-consistent staging (doc §5.4).
    let (bundle, report) = match &gguf {
        Some(g) => {
            let (b, r) = Bundle::compile_gguf(&cfg, &graph, g)
                .with_context(|| format!("compiling `{}` for the config", graph.name))?;
            (b, Some(r))
        }
        None => (
            Bundle::compile(&cfg, &graph)
                .with_context(|| format!("compiling `{}` for the config", graph.name))?,
            None,
        ),
    };
    bundle.to_file(out)?;

    let out_t = bundle.program.tensor(bundle.program.output())?;
    let cached_note = match graph.max_seq_len {
        Some(msl) => format!(" (cached prefill + decode, max_seq_len {msl})"),
        None => String::new(),
    };
    println!(
        "compile `{}`{}{}: {}, {}-byte off-chip image, output {}x{} -> {}",
        graph.name,
        source_note(gguf.is_some(), seq_len_eff),
        cached_note,
        uop_rom_report(bundle.uops.len(), &bundle.subroutines),
        bundle.ext_image.len(),
        out_t.rows,
        out_t.cols,
        out.display()
    );
    if let Some(r) = &report {
        println!(
            "  staged {}/{} weight tensors from the GGUF",
            r.staged, r.total
        );
        if !r.fallbacks.is_empty() {
            println!("  kept seeded draws for: {}", r.fallbacks.join(", "));
        }
    }
    Ok(())
}

// ---- serve / verify -------------------------------------------------------------

/// The requested cycle-sim backend: the `--backend` flag wins, otherwise
/// `SDAC_SIM_BACKEND` (unset = auto).
fn resolve_backend(flag: Option<&str>) -> Result<SimBackend> {
    match flag {
        Some("auto") => Ok(SimBackend::Auto),
        Some("jit") => Ok(SimBackend::Jit),
        Some("interp") => Ok(SimBackend::Interp),
        Some(other) => bail!("invalid --backend `{other}` (expected auto, jit, or interp)"),
        None => SimBackend::from_env(),
    }
}

/// One cold-boot run of a bundle: a fresh harness, the staged image (with
/// the input region overwritten by `input` when given), the uop program,
/// and a run to halt. Returns the output tensor values, the sim stats, and
/// the cycle-sim backend that actually ran (the JIT falls back silently to
/// the interpreter under `Auto`).
fn run_bundle(
    bundle: &Bundle,
    backend: SimBackend,
    cap: u64,
    input: Option<&[u8]>,
) -> Result<(Vec<i32>, SimStats, &'static str)> {
    let mut h = Harness::new_with_backend(
        &bundle.cfg,
        bundle.uops.len() as u32,
        bundle.ext_image.len(),
        backend,
    )
    .context("building the NPU harness")?;
    let actual_backend = h.backend_name();
    h.ext.copy_from_slice(&bundle.ext_image);
    if let Some(vals) = input {
        stage_input(&mut h, bundle, vals)?;
    }
    h.load_program(&bundle.uops)
        .context("boot-loading the uop ROM")?;
    h.run_single_pass(0, bundle.subroutines[1].start_pc, cap)
        .context("simulation did not halt")?;
    let stats = h.stats().context("reading sim stats")?;
    let out = read_output(&h, &bundle.program, &bundle.plan)?;
    Ok((out, stats, actual_backend))
}

/// Overwrite the input region with `vals` (rows*cols i8 bytes, row-major —
/// the same addressing [`sdac_compiler::fill_ext`] stages it at).
fn stage_input(h: &mut Harness, bundle: &Bundle, vals: &[u8]) -> Result<()> {
    let in_t = bundle.program.tensor(bundle.program.input())?;
    let region = bundle
        .plan
        .region(bundle.program.input())
        .ok_or_else(|| anyhow::anyhow!("plan has no input region"))?;
    let n = (in_t.rows * in_t.cols) as usize;
    ensure!(
        vals.len() == n,
        "input has {} values, expected {} (the input tensor's {}x{})",
        vals.len(),
        n,
        in_t.rows,
        in_t.cols
    );
    for r in 0..in_t.rows {
        for c in 0..in_t.cols {
            let off = region.ext_addr as usize + r as usize * region.stride as usize + c as usize;
            h.ext[off] = vals[r as usize * in_t.cols as usize + c as usize];
        }
    }
    Ok(())
}

/// Read the model output back from the off-chip memory (the same readback
/// the bit-exact check uses).
fn read_output(
    h: &Harness,
    program: &sdac_compiler::program::Program,
    plan: &sdac_compiler::plan::TensorPlan,
) -> Result<Vec<i32>> {
    let out = program.output();
    let tensor = &program.tensors[out as usize];
    let (m, n) = (tensor.rows, tensor.cols);
    let region = plan
        .region(out)
        .ok_or_else(|| anyhow::anyhow!("output tensor {out} has no off-chip region"))?;
    let mut got = vec![0i32; (m * n) as usize];
    for i in 0..m {
        for j in 0..n {
            let pos = region.ext_addr + i * region.stride;
            let v = match region.layout {
                sdac_compiler::plan::RegionLayout::CSlot => h.ext_word(pos + j * 4) as i32,
                sdac_compiler::plan::RegionLayout::ASlot
                | sdac_compiler::plan::RegionLayout::Dense => {
                    let byte = h.ext.get(pos as usize + j as usize).copied().unwrap_or(0);
                    byte as i8 as i32
                }
                sdac_compiler::plan::RegionLayout::HeadSliced { .. } => {
                    bail!("the model output cannot be a HeadSliced region")
                }
            };
            got[i as usize * n as usize + j as usize] = v;
        }
    }
    Ok(got)
}

/// Compare the read-back output against the golden values bit-for-bit
/// (doc §7: mismatch = hard error at the first diverging element).
fn compare_output(got: &[i32], golden: &[i32], cols: u32) -> Result<()> {
    ensure!(
        got.len() == golden.len(),
        "output length {} != golden length {}",
        got.len(),
        golden.len()
    );
    for (i, (g, w)) in got.iter().zip(golden.iter()).enumerate() {
        if g != w {
            bail!(
                "output mismatch at element {} (row {}, col {}): hw={} golden={}",
                i,
                i as u32 / cols,
                i as u32 % cols,
                g,
                w
            );
        }
    }
    Ok(())
}

fn cmd_serve(bundle_path: &Path, backend_flag: Option<&str>, cap: u64) -> Result<()> {
    let bundle = Bundle::from_file(bundle_path)?;
    let backend = resolve_backend(backend_flag)?;
    let in_t = bundle.program.tensor(bundle.program.input())?;
    let out_t = bundle.program.tensor(bundle.program.output())?;

    eprintln!(
        "serve `{}`: {}x{} PEs, {} uops, input {}x{}, output {}x{} — ready (backend: {})",
        bundle.graph.name,
        bundle.cfg.pe_rows,
        bundle.cfg.pe_cols,
        bundle.uops.len(),
        in_t.rows,
        in_t.cols,
        out_t.rows,
        out_t.cols,
        backend.name(),
    );

    let stdin = std::io::stdin();
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    for (i, line) in stdin.lock().lines().enumerate() {
        let line = line.context("reading stdin")?;
        if line.trim().is_empty() {
            continue;
        }
        let result = handle_request(&bundle, backend, cap, &line);
        match result {
            Ok((output, cycles, actual)) => {
                let json = serde_json::json!({ "output": output, "cycles": cycles });
                writeln!(out, "{json}")?;
                eprintln!(
                    "serve: request {} -> {cycles} cycles (backend: {actual})",
                    i + 1
                );
            }
            Err(e) => {
                let json = serde_json::json!({ "error": e.to_string() });
                writeln!(out, "{json}")?;
                eprintln!("serve: request {} failed: {e}", i + 1);
            }
        }
        out.flush()?;
    }
    Ok(())
}

/// One serve request: a JSON object with an optional `input` array of i8
/// values (rows*cols, row-major; absent = the bundle's embeddings). Runs
/// the bundle once and returns the output values + the cycle count. The
/// input length is validated against the input tensor's shape in
/// [`stage_input`].
fn handle_request(
    bundle: &Bundle,
    backend: SimBackend,
    cap: u64,
    line: &str,
) -> Result<(Vec<i32>, u64, &'static str)> {
    let req: serde_json::Value = serde_json::from_str(line).context("parsing the request JSON")?;
    let input: Option<Vec<u8>> = match req.get("input") {
        None | Some(serde_json::Value::Null) => None,
        Some(serde_json::Value::Array(items)) => {
            let mut v = Vec::with_capacity(items.len());
            for (i, it) in items.iter().enumerate() {
                let n = it
                    .as_i64()
                    .with_context(|| format!("input[{i}] is not an integer"))?;
                ensure!(
                    (-128..=127).contains(&n),
                    "input[{i}] = {n} is out of i8 range"
                );
                v.push(n as i8 as u8);
            }
            Some(v)
        }
        Some(other) => bail!("`input` must be an array of integers, got {other}"),
    };
    let (output, stats, actual) = run_bundle(bundle, backend, cap, input.as_deref())?;
    Ok((output, stats.cycles, actual))
}

fn cmd_verify(bundle_path: &Path, backend_flag: Option<&str>, cap: u64) -> Result<()> {
    let bundle = Bundle::from_file(bundle_path)?;
    let backend = resolve_backend(backend_flag)?;

    // The golden reference: the image-backed golden reads the bundle's
    // staged image (the seeded draws, or the staged GGUF weights).
    let mut img = bundle.ext_image.clone();
    let golden = golden_run(&bundle.program, &bundle.plan, &mut img, 0)?;

    let t0 = std::time::Instant::now();
    let (got, stats, actual) = run_bundle(&bundle, backend, cap, None)?;
    let sim_secs = t0.elapsed().as_secs_f64();

    // Bit-exact output check (hard error at the first divergence).
    let out_t = bundle.program.tensor(bundle.program.output())?;
    compare_output(&got, &golden, out_t.cols)?;

    println!(
        "verify `{}`: BIT-EXACT vs golden ({} elements)",
        bundle.graph.name,
        golden.len()
    );
    println!(
        "  uop ROM: {}",
        uop_rom_report(bundle.uops.len(), &bundle.subroutines)
    );
    let dse_label = if bundle.cfg.dse.total_cycles > 0 {
        format!("DSE prediction {}, ", bundle.cfg.dse.total_cycles)
    } else {
        String::new()
    };
    println!(
        "  total cycles: {}   ({dse_label}compiler est {})",
        stats.cycles,
        est_cycles(&bundle.uops, &bundle.cfg)
    );
    let sim_cps = if sim_secs > 0.0 {
        stats.cycles as f64 / sim_secs
    } else {
        f64::INFINITY
    };
    println!(
        "  sim speed: {:.0} cycles/s   ({:.2} s wall, backend: {})",
        sim_cps, sim_secs, actual
    );
    let util = 100.0 * stats.array_cycles as f64 / stats.cycles.max(1) as f64;
    println!(
        "  array utilization: {:.1}%   ({} array cycles)",
        util, stats.array_cycles
    );
    println!(
        "  dma bytes: {}   sram accesses: {}   effective MACs: {}",
        stats.dma_bytes, stats.sram_accesses, stats.macs
    );
    Ok(())
}
