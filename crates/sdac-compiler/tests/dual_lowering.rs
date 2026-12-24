//! Dual-lowering bit-exactness (plan Phase 8): the **looped** (hardware
//! `Loop` frame) lowering and the **unrolled** (per-head op list) lowering
//! must compute bit-identical results for the same model. The looped form is
//! the O(number-of-graph-layers) uop-ROM encoding of the same computation —
//! not a different model — so the two forms must agree value for value.
//!
//! # Methodology: two controls isolate the lowering form
//!
//! 1. **Same-config beat flip.** The looped gates gate on the off-chip beat
//!    (`d_h % beat == 0`, and `b_c % beat == 0` for the flash path), where
//!    `beat = dma_bus_bits / 8`. The array geometry (`pe_rows`/`pe_cols`),
//!    the tile sizes (`b_r`/`b_c` — derived from the array + slice depths,
//!    never the bus), and the lane count are all beat-independent, and the
//!    beat-padded strides are value-preserving (a padded store row reads its
//!    values back identically). So flipping `dma_bus_bits` switches the
//!    lowering form while leaving *everything the computation touches*
//!    identical — the divergence it exposes is purely the form.
//!
//! 2. **Weight unification.** The seeded weight draw is keyed by the
//!    *flattened consumer op index* (`XorShift64::weight_seed(seed, op_index)`,
//!    doc §5.1's "one seeded draw per layer/op"): the looped form stages a
//!    block set as ONE consumer op stepping `count` blocks (chunks of one draw
//!    stream), the unrolled form as `count` consumer ops each drawing one
//!    block (distinct streams). The same logical weight block therefore gets
//!    different *values* in the two forms. This is a test-fixture artifact —
//!    real weights come from GGUF staging, which is form-invariant (the draw
//!    is only the `.toml`-path seed) — so these tests unify: they stage both
//!    images with `fill_ext`, then copy the staged input + weight region bytes
//!    (matched by tensor *name*) from one image into the other, so both forms
//!    compute on identical weights.
//!
//! After unification, any residual output difference is a genuine lowering
//! bug (a wrong block step, frame delta, or reset), which is exactly what this
//! test is here to catch.
//!
//! These are golden-only (no CycleSim): a pair runs in well under a second, so
//! the full equivalence sweep is a cheap CI gate.

use anyhow::{Context, Result, ensure};
use sdac_compiler::{
    Domain, PrimOp, Program, RegionLayout, TensorPlan, build_plan, ext_len, fill_ext, golden_run,
    lower,
};
use sdac_ir::microcode::VecKind;
use sdac_ir::model::{LayerSpec, ModelFile};
use sdac_ir::{HwConfig, ModelGraph, Precision};
use std::collections::HashMap;
use std::path::Path;

/// A config of the given array shape + bus width + scratchpad sizes. The
/// SRAM sizes set the slice depths (which bound the tile sizes); the bus
/// width sets the beat (the form-flip knob). `vector_lanes = pe_cols` and the
/// spare columns/rows mirror the DSE-scale / test-scale reference configs.
fn cfg(pe_rows: u32, pe_cols: u32, dma_bus_bits: u32, w_kb: u32, a_kb: u32, c_kb: u32) -> HwConfig {
    HwConfig {
        model: "dual-lowering".into(),
        tech: "t".into(),
        pe_rows,
        pe_cols,
        precision: Precision::Int8,
        weight_sram_kb: w_kb,
        act_sram_kb: a_kb,
        acc_sram_kb: c_kb,
        dma_bus_bits,
        vector_lanes: pe_cols,
        fifo_depth: 64,
        spare_pe_cols: 8,
        spare_sram_rows: 4603,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        dse: Default::default(),
    }
}

fn graph(layers: Vec<LayerSpec>) -> ModelGraph {
    ModelGraph {
        name: "dual-lowering".into(),
        max_seq_len: None,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers,
    }
}

fn attn(m: u32, d: u32, heads: u32, kv: Option<u32>, rope: Option<u32>) -> LayerSpec {
    LayerSpec::FusedAttention {
        m,
        d,
        heads,
        weight: Precision::Int8,
        act: Precision::Int8,
        kv_heads: kv,
        rope_dim: rope,
    }
}

fn gdn(m: u32, d: u32, heads: u32) -> LayerSpec {
    LayerSpec::GatedDeltaNet {
        m,
        d,
        heads,
        weight: Precision::Int8,
        act: Precision::Int8,
    }
}

/// The form marker: the number of top-level `Loop` ops that **step the weight
/// offset** (`weight_off_step != 0`). A weight-stepping hardware frame is the
/// looped lowering's signature — it folds the per-head/per-group weight walk
/// into the frame delta, which is what makes the op count O(layers). The
/// unrolled form has none: it reads each head's weight block through an
/// explicit `b_off` and (for the recurrent GDN) only wraps the per-step body
/// in `weight_off_step == 0` step loops, which do not count here.
fn weight_loop_count(p: &Program) -> usize {
    p.subroutines
        .iter()
        .flat_map(|sub| sub.ops.iter())
        .filter(|op| matches!(op, PrimOp::Loop { weight_off_step: w, .. } if *w != 0))
        .count()
}

/// The ids of every tensor `fill_ext` stages off-chip: the subroutine inputs
/// and every W-domain matmul B operand / `Conv1D` weight input. Loop bodies
/// are walked recursively. (Non-W matmul operands — the flash path's `ktr8g`
/// / `v8g` activation streams — are computed, not staged, so they are
/// excluded; `fill_ext` stages only inputs and W-domain weights.)
fn staged_ids(p: &Program) -> Vec<u32> {
    let mut ids: Vec<u32> = Vec::new();
    fn walk(p: &Program, ops: &[PrimOp], ids: &mut Vec<u32>) {
        for op in ops {
            match op {
                PrimOp::MatMul(mm) => {
                    if p.tensor(mm.b)
                        .map(|t| t.domain == Domain::W)
                        .unwrap_or(false)
                    {
                        ids.push(mm.b);
                    }
                }
                PrimOp::Vec(v) if matches!(v.kind, VecKind::Conv1D) => {
                    if p.tensor(v.in2)
                        .map(|t| t.domain == Domain::W)
                        .unwrap_or(false)
                    {
                        ids.push(v.in2);
                    }
                }
                PrimOp::Loop { body, .. } => walk(p, body, ids),
                _ => {}
            }
        }
    }
    for sub in &p.subroutines {
        ids.push(sub.input);
        walk(p, &sub.ops, &mut ids);
    }
    ids
}

/// Copy the staged input + weight region bytes from `src` into `dst`, matched
/// by tensor name, so both programs compute on identical off-chip data.
///
/// A `HeadSliced` weight region is copied **block by block**: the two forms
/// may index the same logical blocks at different `off_step` scales and
/// pitches (the looped K/V consumer steps the weight by the group frame's
/// `g·d_h`, the unrolled one by `d_h`), but block *index* `t` is the same
/// logical block (group `t` / head `t`) in both. Dense regions (inputs, plain
/// weights) are copied whole. Only the block *data* (`rows · stride` bytes) is
/// copied — the inter-block pitch padding stays zero in both.
fn unify_staged(
    p_src: &Program,
    plan_src: &TensorPlan,
    ext_src: &[u8],
    p_dst: &Program,
    plan_dst: &TensorPlan,
    ext_dst: &mut [u8],
) -> Result<()> {
    let dst_by_name: HashMap<&str, u32> = p_dst
        .tensors
        .iter()
        .enumerate()
        .map(|(i, t)| (t.name.as_str(), i as u32))
        .collect();
    for &src_id in &staged_ids(p_src) {
        let src_t = p_src.tensor(src_id)?;
        let dst_id = *dst_by_name.get(src_t.name.as_str()).with_context(|| {
            format!("staged tensor `{}` missing from the other form", src_t.name)
        })?;
        let (sr, dr) = match (plan_src.region(src_id), plan_dst.region(dst_id)) {
            (Some(sr), Some(dr)) => (sr, dr),
            // A staged tensor with no region in one form — nothing to copy.
            _ => continue,
        };
        match (sr.layout, dr.layout) {
            (
                RegionLayout::HeadSliced {
                    heads: h1,
                    block_rows: br1,
                    block_cols: bc1,
                    off_step: os1,
                    ..
                },
                RegionLayout::HeadSliced {
                    heads: h2,
                    block_rows: br2,
                    block_cols: bc2,
                    off_step: os2,
                    ..
                },
            ) => {
                ensure!(
                    h1 == h2 && br1 == br2 && bc1 == bc2 && sr.stride == dr.stride,
                    "HeadSliced block shape mismatch for `{}`: {:?} vs {:?}",
                    src_t.name,
                    sr.layout,
                    dr.layout
                );
                // One block's packed bytes: block_rows · packed_row_bytes(block_cols).
                let block_bytes = (sr.rows * sr.stride) as usize;
                for t in 0..h1 {
                    let s = sr.block_addr(t * os1) as usize;
                    let d = dr.block_addr(t * os2) as usize;
                    ext_dst[d..d + block_bytes].copy_from_slice(&ext_src[s..s + block_bytes]);
                }
            }
            (RegionLayout::Dense, RegionLayout::Dense) => {
                ensure!(
                    sr.rows == dr.rows && sr.cols == dr.cols && sr.stride == dr.stride,
                    "Dense region mismatch for `{}`: {:?} vs {:?}",
                    src_t.name,
                    sr,
                    dr
                );
                let size = (sr.rows * sr.stride) as usize;
                let s = sr.ext_addr as usize;
                let d = dr.ext_addr as usize;
                ext_dst[d..d + size].copy_from_slice(&ext_src[s..s + size]);
            }
            _ => unreachable!(
                "layout kind mismatch for `{}`: {:?} vs {:?}",
                src_t.name, sr.layout, dr.layout
            ),
        }
    }
    Ok(())
}

/// Lower + stage + unify + run the SAME model on two configs that take
/// different lowering forms. Returns `(out_a, out_b, loops_a, loops_b)`.
///
/// `cfg_a` is expected to take the looped form and `cfg_b` the unrolled one
/// (the caller's form markers are asserted by [`golden_pair_forms_differ`]).
fn golden_pair(
    gph: &ModelGraph,
    cfg_a: &HwConfig,
    cfg_b: &HwConfig,
) -> Result<(Vec<i32>, Vec<i32>, usize, usize)> {
    let pa = lower(gph, cfg_a).context("lowering form A")?;
    let pb = lower(gph, cfg_b).context("lowering form B")?;
    let plan_a = build_plan(&pa, cfg_a)?;
    let plan_b = build_plan(&pb, cfg_b)?;

    // Stage both images with their own seeded draws, then unify the staged
    // inputs + weights (the draws are op-index-keyed, hence form-dependent).
    let mut ext_a = vec![0u8; ext_len(&plan_a)];
    fill_ext(&mut ext_a, &pa, &plan_a)?;
    let mut ext_b = vec![0u8; ext_len(&plan_b)];
    fill_ext(&mut ext_b, &pb, &plan_b)?;
    unify_staged(&pa, &plan_a, &ext_a, &pb, &plan_b, &mut ext_b)?;

    let out_a = golden_run(&pa, &plan_a, &mut ext_a, 0).context("golden run A")?;
    let out_b = golden_run(&pb, &plan_b, &mut ext_b, 0).context("golden run B")?;
    Ok((out_a, out_b, weight_loop_count(&pa), weight_loop_count(&pb)))
}

/// The core assertion: the two forms agree bit-for-bit, and the form markers
/// confirm A is the looped lowering (has a weight-stepping frame) and B the
/// unrolled one (has none), so a gate that silently stopped flipping the form
/// cannot make this test vacuous.
fn assert_dual_lowering(
    tag: &str,
    gph: &ModelGraph,
    cfg_a: &HwConfig,
    cfg_b: &HwConfig,
) -> Result<()> {
    let (out_a, out_b, loops_a, loops_b) = golden_pair(gph, cfg_a, cfg_b)?;
    ensure!(
        loops_a > 0 && loops_b == 0,
        "{tag}: expected looped form A (weight-stepping frames > 0) and \
         unrolled form B (none), got loops_a={loops_a} loops_b={loops_b}"
    );
    ensure!(
        out_a == out_b,
        "{tag}: looped vs unrolled golden outputs differ"
    );
    Ok(())
}

// ---------------------------------------------------------------------------
// Fast-path attention: the head-loop / group-loop / Loop-B frames.
// ---------------------------------------------------------------------------

/// MHA on the 64x64 DSE-scale array: `d_h = 8`, beat8 takes the looped head
/// loops, beat16 misses the `d_h % beat` gate (unrolled per-head). Same
/// array, same tiles — only the form differs.
#[test]
fn dual_lowering_fast_path_mha() -> Result<()> {
    let gph = graph(vec![attn(32, 64, 8, None, None)]);
    assert_dual_lowering(
        "fast-path MHA",
        &gph,
        &cfg(64, 64, 64, 16, 16, 16),
        &cfg(64, 64, 128, 16, 16, 16),
    )
}

/// GQA + partial RoPE (the llama/Qwen attention shape) on the 64x64 array:
/// `d_h = 8`, `kv_heads = 2` (group frame), `rope_dim = 8`. Beat8 loops,
/// beat16 unrolls.
#[test]
fn dual_lowering_fast_path_gqa_rope() -> Result<()> {
    let gph = graph(vec![attn(32, 64, 8, Some(2), Some(8))]);
    assert_dual_lowering(
        "fast-path GQA+RoPE",
        &gph,
        &cfg(64, 64, 64, 16, 16, 16),
        &cfg(64, 64, 128, 16, 16, 16),
    )
}

// ---------------------------------------------------------------------------
// Flash Attention: the tiled online-softmax path (d > pe_cols).
// ---------------------------------------------------------------------------

/// Flash on the 8x8 array: `d = 64 > pe_cols`, `d_h = 8`, `b_r = b_c = 8`.
/// Beat8 satisfies `b_c % beat` + `d_h % beat` (looped); beat16 misses both
/// (unrolled). Same array, same tiles.
#[test]
fn dual_lowering_flash() -> Result<()> {
    let gph = graph(vec![attn(32, 64, 8, None, None)]);
    assert_dual_lowering(
        "flash",
        &gph,
        &cfg(8, 8, 64, 1, 1, 1),
        &cfg(8, 8, 128, 1, 1, 1),
    )
}

// ---------------------------------------------------------------------------
// Gated DeltaNet: the recurrent head-loop path.
// ---------------------------------------------------------------------------

/// GDN on the 64x64 array: `d_h = 8`, `Single` cache mode. Beat8 takes the
/// looped head loops, beat16 misses the `d_h % beat` gate (unrolled).
#[test]
fn dual_lowering_gdn() -> Result<()> {
    let gph = graph(vec![gdn(32, 64, 8)]);
    assert_dual_lowering(
        "GDN",
        &gph,
        &cfg(64, 64, 64, 16, 16, 16),
        &cfg(64, 64, 128, 16, 16, 16),
    )
}

// ---------------------------------------------------------------------------
// The repo's reference models (full blocks: RmsNorm + attention + SwiGLU +
// residuals, and the Qwen-style hybrid with a Gated DeltaNet sub-layer).
//
// Their attention is `d_h = 16` (heads = 4, d = 64), so the unrolled side of
// the flip needs a beat that does not divide 16 — `dma_bus_bits = 256`
// (beat 32). Same 64x64 DSE-scale array on both sides; only the form differs.
// ---------------------------------------------------------------------------

fn repo_file(name: &str) -> std::path::PathBuf {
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

/// The DSE-scale 64x64 config at two bus widths: beat8 (looped) vs beat32
/// (unrolled, `16 % 32 != 0`).
fn dse_pair() -> (HwConfig, HwConfig) {
    (cfg(64, 64, 64, 16, 16, 16), cfg(64, 64, 256, 16, 16, 16))
}

#[test]
fn dual_lowering_transformer_block() -> Result<()> {
    let gph = load_model("model_transformer_block.toml");
    let (a, b) = dse_pair();
    assert_dual_lowering("transformer_block", &gph, &a, &b)
}

#[test]
fn dual_lowering_llama_block() -> Result<()> {
    let gph = load_model("model_llama_block.toml");
    let (a, b) = dse_pair();
    assert_dual_lowering("llama_block", &gph, &a, &b)
}

#[test]
fn dual_lowering_qwen38_hybrid_block() -> Result<()> {
    let gph = load_model("model_qwen38_hybrid_block.toml");
    let (a, b) = dse_pair();
    assert_dual_lowering("qwen38_hybrid_block", &gph, &a, &b)
}
