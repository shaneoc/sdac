//! Scheduler regression: the transformer-block program (RmsNorm +
//! FusedAttention{32,64,4h} + SwiGLU + output projection + RmsNorm) on a
//! SINGLE-tile config (pe_rows = 64 >= m = 32, so every matmul is one tile).
//! The attention takes the looped fast path (plan Phase 6a) — the uop count
//! is O(1) in heads.
//!
//! The multi-tile 8x8 e2e config never hit this: with m_t < m the A operand
//! is always A-loaded per tile, and the B re-pack source had been A-stored
//! while still strictly `alive`. Single-tile matmuls can take their A operand
//! directly from the bank and evict a bank that holds the B re-pack source
//! whose LAST use is the current op itself (`last_use == i`). `evict_a`
//! therefore treats `last_use >= i` as live (the op's remaining operands may
//! still read the tenant); before that, the schedule failed with
//! "A8 tensor ... is not staged off-chip and not in a bank" at the last
//! attention head's S matmul (op 51, ktr81_3).

use sdac_compiler::{build_plan, lower, schedule};
use sdac_ir::microcode::UopKind;
use sdac_ir::model::{LayerSpec, ModelGraph};
use sdac_ir::{HwConfig, Precision};

/// The DSE-selected shape for the block model (doc §6 grid point 64x64,
/// minimum SRAM, 64-bit bus): single-tile for every matmul in the model.
fn single_tile_cfg() -> HwConfig {
    HwConfig {
        model: "sched-regress".into(),
        tech: "t".into(),
        pe_rows: 64,
        pe_cols: 64,
        precision: Precision::Int8,
        weight_sram_kb: 16,
        act_sram_kb: 16,
        acc_sram_kb: 16,
        dma_bus_bits: 64,
        vector_lanes: 64,
        fifo_depth: 64,
        spare_pe_cols: 8,
        spare_sram_rows: 18940,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        dse: Default::default(),
    }
}

fn block_model() -> ModelGraph {
    let p = Precision::Int8;
    ModelGraph {
        name: "block_regress".into(),
        max_seq_len: None,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers: vec![
            LayerSpec::RmsNorm { m: 32, n: 64 },
            LayerSpec::FusedAttention {
                m: 32,
                d: 64,
                heads: 4,
                weight: p,
                act: p,
                kv_heads: None,
                rope_dim: None,
            },
            LayerSpec::SwiGLU {
                m: 32,
                n: 32,
                weight: p,
                act: p,
            },
            LayerSpec::MatMul {
                m: 32,
                n: 64,
                k: 32,
                weight: p,
                act: p,
            },
            LayerSpec::RmsNorm { m: 32, n: 64 },
        ],
    }
}

#[test]
fn block_model_schedules_single_tile() {
    let cfg = single_tile_cfg();
    let g = block_model();
    let p = lower(&g, &cfg).expect("lowers");
    let plan = build_plan(&p, &cfg).expect("plans");
    let s = schedule(&p, &plan, &cfg).expect("schedules (single-tile, evict_a regression)");

    // The attention (m=32, d=64, heads=4, MHA) takes the LOOPED fast path
    // (plan Phase 6a — the gate holds: d_h = 16 beat-aligned, m | g·R·d_h,
    // every matmul single-tile): 9 ComputeTile uops, O(1) in heads —
    // A1 body's K/V projections (2) + the inlined A2's Q/S/O (3) + the
    // pass-B resident-accumulator Y (1) + the SwiGLU gate/up/down (3).
    // (The unrolled form was 27: 4 heads x 5 + 4 output projections + 3.)
    let comps = s
        .uops
        .iter()
        .filter(|u| u.kind == UopKind::ComputeTile)
        .count();
    assert_eq!(comps, 9, "the looped attention + SwiGLU computes");
    // Every compute is a full m = 32 rows (no tiling on 64 rows).
    assert!(
        s.uops
            .iter()
            .filter(|u| u.kind == UopKind::ComputeTile)
            .all(|u| u.m_t == 32)
    );
    assert!(s.est_cycles > 0);
}
