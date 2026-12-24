//! Schedule-only coverage for the repo's 32x64 reference models
//! (`model_llama_block.toml`: GQA + partial RoPE + residuals + SwiGLU,
//! `model_bitnet_block.toml`: Ternary + Relu2FFN + residuals, and
//! `model_qwen38_hybrid_block.toml`: GQA + partial RoPE + a Gated DeltaNet
//! sub-layer + residuals).
//!
//! These shapes are too slow for the Rust CycleSim as a routine CI gate
//! (doc §9: full-size simulation is deep verification, not a gate); the
//! per-op bit-exactness is carried by the small-scale e2e tests in
//! `e2e.rs`. This file is the fast CI check that the reference model *files*
//! themselves parse, lower, plan, and schedule legally — on both the
//! test-scale 32x32 config and the DSE-selected 64x64 config.

use sdac_compiler::{build_plan, lower, schedule};
use sdac_ir::model::ModelFile;
use sdac_ir::{HwConfig, Precision};

fn repo_file(name: &str) -> std::path::PathBuf {
    std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(name)
}

/// The test-scale config (doc §9 sim-scale convention): small enough for the
/// MBIST self-test sweep to stay short, legal for the reference models
/// (pe_rows/pe_cols >= 32 is the attention floor; c_depth = 32 = m keeps the
/// live head C regions bank-wide).
fn test_scale(precision: Precision, model: &str) -> HwConfig {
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

/// The config the DSE selects for both reference models (64x64, 16+16+16
/// KiB, 64-bit bus).
fn dse_scale(precision: Precision, model: &str) -> HwConfig {
    HwConfig {
        model: model.into(),
        tech: "sky130_small".into(),
        pe_rows: 64,
        pe_cols: 64,
        precision,
        weight_sram_kb: 16,
        act_sram_kb: 16,
        acc_sram_kb: 16,
        dma_bus_bits: 64,
        vector_lanes: 64,
        fifo_depth: 64,
        spare_pe_cols: 8,
        spare_sram_rows: 4603,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        dse: Default::default(),
    }
}

/// Parse the model file and assert it lowers, plans, and schedules on the
/// given config, with the model output staged off-chip.
fn schedule_on(graph: &sdac_ir::ModelGraph, cfg: &HwConfig, label: &str) {
    let file = format!("model `{}`", graph.name);
    let p = lower(graph, cfg).unwrap_or_else(|e| panic!("{file} does not lower: {e}"));
    let plan =
        build_plan(&p, cfg).unwrap_or_else(|e| panic!("{file} on {label}: plan failed: {e}"));
    let sched = schedule(&p, &plan, cfg)
        .unwrap_or_else(|e| panic!("{file} on {label}: schedule failed: {e}"));
    assert!(!sched.uops.is_empty(), "{file} on {label}: no uops");
    assert!(sched.est_cycles > 0, "{file} on {label}: est_cycles is 0");
    plan.region(p.output())
        .expect("{file} on {label}: model output is staged off-chip");
}

fn schedule_both(file: &str, precision: Precision) {
    let graph = load(file);
    for (label, cfg) in [
        ("test-scale 32x32", test_scale(precision, &graph.name)),
        ("dse-scale 64x64", dse_scale(precision, &graph.name)),
    ] {
        schedule_on(&graph, &cfg, label);
    }
}

fn load(file: &str) -> sdac_ir::ModelGraph {
    let text =
        std::fs::read_to_string(repo_file(file)).unwrap_or_else(|e| panic!("reading {file}: {e}"));
    ModelFile::from_toml(&text)
        .unwrap_or_else(|e| panic!("{file} does not parse/validate: {e}"))
        .get(None)
        .expect("has a model")
        .clone()
}

#[test]
fn llama_block_schedules() {
    schedule_both("model_llama_block.toml", Precision::Int8);
}

#[test]
fn bitnet_block_schedules() {
    schedule_both("model_bitnet_block.toml", Precision::Ternary);
}

/// The Gated DeltaNet hybrid: the loop-state A-bank co-location (2·d_h = 32
/// array rows) is exactly at the test-scale A-bank array-row budget, so this
/// is the placement gate the full RTL co-sim (cosim_npu) exercises only
/// impractically fast.
#[test]
fn qwen38_hybrid_block_schedules() {
    schedule_both("model_qwen38_hybrid_block.toml", Precision::Int8);
}

/// The head-loop geometry gates (plan Phases 5d-4 + 6a) on the reference
/// model: the hybrid's `GatedDeltaNet{m=32, d=64, heads=4}` and
/// `FusedAttention{m=32, d=64, heads=4, kv_heads=2, rope_dim=8}` BOTH take
/// the **unrolled per-head fallback** at the test-scale 32x32 (d = 64 >
/// pe_cols = 32 — the pass-B Y width is not single-column-tile) and the
/// **looped forms** at the DSE-scale 64x64 (every gate condition holds).
/// The top-level loop census discriminates the two paths:
/// - 32x32: 4 time loops (count = m = 32, one per GDN head; the attention
///   is unrolled — no loops), no head loop;
/// - 64x64: FOUR top-level loops — the attention's A1 group loop
///   (count = kv_heads = 2; its body carries the nested A2 head-in-group
///   loop, count = g = 2) + the attention's pass-B loop (count = heads =
///   4, the single resident-accumulator matmul) + the GDN's loop 1 (count
///   = heads = 4; its body carries the nested time loop, count = m = 32,
///   the 11-op recurrence body) + the GDN's loop 2 (count = heads = 4,
///   the resident accumulator). Both layers are O(1) ops regardless of
///   `heads` (the uop-ROM invariant).
#[test]
fn qwen38_gdn_head_loops_gate() {
    use sdac_compiler::PrimOp;
    let graph = load("model_qwen38_hybrid_block.toml");
    fn top_loops(p: &sdac_compiler::Program) -> Vec<(u32, &Vec<PrimOp>)> {
        p.ops()
            .iter()
            .filter_map(|op| match op {
                PrimOp::Loop { count, body, .. } => Some((*count, body)),
                _ => None,
            })
            .collect()
    }
    // 32x32: the gates fail (d = 64 > pe_cols = 32) — both layers' unrolled
    // per-head fallbacks: the GDN's 4 time loops (count = m = 32), the
    // attention's head list is loop-free.
    let p32 = lower(&graph, &test_scale(Precision::Int8, &graph.name)).expect("lowers");
    let loops32 = top_loops(&p32);
    assert_eq!(
        loops32.len(),
        4,
        "the 4 per-head time loops, no head loop: {loops32:?}"
    );
    assert!(
        loops32.iter().all(|(c, _)| *c == 32),
        "every loop is a time loop (count = m = 32): {loops32:?}"
    );
    // 64x64: the gates hold — both layers' looped forms.
    let p64 = lower(&graph, &dse_scale(Precision::Int8, &graph.name)).expect("lowers");
    let loops64 = top_loops(&p64);
    assert_eq!(
        loops64.len(),
        4,
        "attention A1 + attention B + GDN loop 1 + GDN loop 2: {loops64:?}"
    );
    let counts: Vec<u32> = loops64.iter().map(|(c, _)| *c).collect();
    assert_eq!(
        counts,
        vec![2, 4, 4, 4],
        "A1 count = kv_heads = 2; the rest count = heads = 4: {loops64:?}"
    );
    // The attention's A1 loop: the body carries the nested A2 head-in-group
    // loop (count = g = 2, the 7-op per-head chain) among the K/V chain.
    let a2: Vec<&Vec<PrimOp>> = loops64[0]
        .1
        .iter()
        .filter_map(|op| match op {
            PrimOp::Loop { count, body, .. } if *count == 2 => Some(body),
            _ => None,
        })
        .collect();
    assert_eq!(a2.len(), 1, "A1 carries the nested A2 loop");
    assert_eq!(a2[0].len(), 7, "the 7-op per-head chain (Q..O8)");
    // The attention's pass-B loop: the single resident-accumulator matmul.
    assert_eq!(loops64[1].1.len(), 1, "attention B's body is one matmul");
    match &loops64[1].1[0] {
        PrimOp::MatMul(mm) => assert!(!mm.zero_acc, "Y accumulates across head iterations"),
        _ => panic!("attention B's body must be the pass-B matmul"),
    }
    // The GDN's loop 1: the body carries the nested time loop (count = m =
    // 32, the 11-op recurrence body) among the projections + the k-hat
    // chain + the write-backs.
    let nested: Vec<&Vec<PrimOp>> = loops64[2]
        .1
        .iter()
        .filter_map(|op| match op {
            PrimOp::Loop { count, body, .. } if *count == 32 => Some(body),
            _ => None,
        })
        .collect();
    assert_eq!(nested.len(), 1, "GDN loop 1 carries the nested time loop");
    assert_eq!(nested[0].len(), 11, "the 11-op recurrence body");
    // The GDN's loop 2: pass B alone — the single resident-accumulator matmul.
    assert_eq!(loops64[3].1.len(), 1, "GDN loop 2's body is one matmul");
    match &loops64[3].1[0] {
        PrimOp::MatMul(mm) => assert!(!mm.zero_acc, "Y accumulates across head iterations"),
        _ => panic!("GDN loop 2's body must be the pass-B matmul"),
    }
}
