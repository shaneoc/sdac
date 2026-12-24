//! End-to-end cross-check (doc §9.3): the compiler's uop schedule, executed
//! on the full-NPU cycle-accurate harness, must stage the same off-chip
//! output regions as the golden interpreter — bit for bit.
//!
//! The config mirrors the scheduler unit tests: 8x8 Int8, 1 KiB
//! scratchpads (short MBIST), 64-bit bus (A-slot 8 bytes, so A->W re-packs
//! fit), 8 lanes.

use anyhow::Result;
use sdac_arch::harness::Harness;
use sdac_compiler::{
    Domain, MatMul, NO_TENSOR, PrimOp, Program, StreamSpec, Tensor, TensorPlan, VecOp, build_plan,
    fill_ext, golden_run_all, golden_run_all_sub, golden_run_seeded, golden_run_sub, lower,
    lower_cached, schedule,
};
use sdac_hdl::word::Word;
use sdac_ir::microcode::{
    BANK_A0, DMA_PACK_INT4, DMA_PACK_TERNARY, FLAG_EXT_STEP_AUX, FLAG_KV_MASK, UopKind,
    VEC_FLAG_RESET, VecKind,
};
use sdac_ir::model::LayerSpec;
use sdac_ir::rng::XorShift64;
use sdac_ir::{HwConfig, ModelGraph, Precision};

/// 8x8 Int8, 1 KiB scratchpads, 64-bit bus, 8 lanes.
fn cfg() -> HwConfig {
    cfg_shape(8, 8)
}

/// 16x16 Int8, 1 KiB scratchpads, 64-bit bus, 16 lanes.
fn cfg16() -> HwConfig {
    cfg_shape(16, 16)
}

fn cfg_shape(pe_rows: u32, pe_cols: u32) -> HwConfig {
    HwConfig {
        model: "compiler-e2e".into(),
        tech: "t".into(),
        pe_rows,
        pe_cols,
        precision: Precision::Int8,
        weight_sram_kb: 1,
        act_sram_kb: 1,
        acc_sram_kb: 1,
        dma_bus_bits: 64,
        vector_lanes: pe_cols,
        fifo_depth: 16,
        spare_pe_cols: 1,
        spare_sram_rows: 1,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        dse: Default::default(),
    }
}

fn graph(layers: Vec<LayerSpec>) -> ModelGraph {
    ModelGraph {
        name: "e2e".into(),
        max_seq_len: None,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers,
    }
}

fn mm(m: u32, n: u32, k: u32) -> LayerSpec {
    LayerSpec::MatMul {
        m,
        n,
        k,
        weight: Precision::Int8,
        act: Precision::Int8,
    }
}

fn program_of(layers: Vec<LayerSpec>) -> (Program, TensorPlan) {
    let p = lower(&graph(layers), &cfg()).expect("lowers");
    let plan = build_plan(&p, &cfg()).expect("plans");
    (p, plan)
}

/// Build, schedule, and run the model on the harness to `halt`.
fn run_model(layers: Vec<LayerSpec>) -> Result<(Harness, Program, sdac_compiler::Schedule)> {
    run_model_with(layers, cfg())
}

/// `run_model` on an explicit config (the 16x16 wide-matmul tests).
fn run_model_with(
    layers: Vec<LayerSpec>,
    c: HwConfig,
) -> Result<(Harness, Program, sdac_compiler::Schedule)> {
    let p = lower(&graph(layers), &c)?;
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(&c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, &p, &plan)?;
    h.load_program(&sched.uops)?;
    h.run_single_pass(0, sched.subroutines[1].start_pc, 1_000_000)?;
    Ok((h, p, sched))
}

/// Assert the off-chip region of `p.output()` matches the golden values.
/// C-domain outputs are i32 words (c-slot row pitch, beat-aligned per
/// n-strip slots when n > pe_cols); A8 outputs are i8 bytes (a-slot row
/// pitch, first `cols` bytes per row). [`Region::elem_off`] resolves both.
fn check_output(h: &Harness, p: &Program, c: &HwConfig, golden: &[i32]) -> Result<()> {
    let plan = build_plan(p, c).expect("plans");
    let region = plan
        .region(p.output())
        .expect("the output is staged off-chip");
    let out = p.tensor(p.output())?;
    let mut idx = 0usize;
    for r in 0..out.rows {
        for cc in 0..out.cols {
            let off = region.elem_off(c, r, cc) as usize;
            let got = match out.domain {
                Domain::C => {
                    i32::from_le_bytes([h.ext[off], h.ext[off + 1], h.ext[off + 2], h.ext[off + 3]])
                }
                Domain::A8 => h.ext[off] as i8 as i32,
                Domain::W => panic!("weight output"),
            };
            assert_eq!(got, golden[idx], "output[{r}][{cc}]");
            idx += 1;
        }
    }
    Ok(())
}

#[test]
fn e2e_single_matmul_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 8)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

#[test]
fn e2e_two_layer_matmul_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 8), mm(8, 8, 8)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

#[test]
fn e2e_matmul_rmsnorm_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 8), LayerSpec::RmsNorm { m: 8, n: 8 }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// L2Norm on 8x8 (doc §2.2/§4.3): the RmsNorm two-pass structure with the
/// constant 2^40 COMPUTE dividend and the ss floor 1; in place on the C
/// bank, bit-exact vs the golden.
#[test]
fn e2e_matmul_l2norm_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 8), LayerSpec::L2Norm { m: 8, n: 8 }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide L2Norm on 8x8 (doc §4.3/§5.2): the 8x32 C output (n = 32 >
/// pe_cols = 8) is staged in a CSlot region and each row runs the same
/// multi-strip protocol as the wide RmsNorm (RESET, 4 x C-load+ACCUM,
/// COMPUTE, 4 x C-load+APPLY+C-store); the body rolls into one hardware
/// loop over the 8 rows — bit-exact vs the golden.
#[test]
fn e2e_wide_l2norm_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![mm(8, 32, 8), LayerSpec::L2Norm { m: 8, n: 32 }])?;
    assert!(
        s.uops
            .iter()
            .any(|u| u.kind == UopKind::LoopBegin && u.len == 8),
        "the wide L2Norm per-row body should roll into one 8-trip loop"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide RmsNorm on 8x8 (doc §4.3/§5.2): the 8x32 C output (n = 32 >
/// pe_cols = 8) is staged in a CSlot region and each row runs the
/// multi-strip protocol (RESET, 2 x C-load+ACCUM, COMPUTE, 2 x
/// C-load+APPLY+C-store; the row scalar is held in pipe registers across
/// the strip uops). Every DMA in the per-row body steps by the region
/// stride per row, so the body rolls into one hardware loop over the 8
/// rows — bit-exact vs the golden.
#[test]
fn e2e_wide_rmsnorm_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![mm(8, 32, 8), LayerSpec::RmsNorm { m: 8, n: 32 }])?;
    assert!(
        s.uops
            .iter()
            .any(|u| u.kind == UopKind::LoopBegin && u.len == 8),
        "the wide RmsNorm per-row body should roll into one 8-trip loop"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide RmsNorm with more strips: n = 128 is 16 strips of 8 words on the
/// 8-lane pipe (16 C-loads + 16 C-stores per row), still one hardware loop
/// over the 8 rows.
#[test]
fn e2e_wide_rmsnorm_deep_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 128, 8), LayerSpec::RmsNorm { m: 8, n: 128 }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide Softmax on 8x8: the 8x32 C output is staged (CSlot) and each row
/// runs the 5-phase protocol (RESET, 2 x C-load+ACCUM, 2 x C-load+ACCUM_SE,
/// COMPUTE, 2 x C-load+APPLY+A-store) into the 8x32 A8 region. The C-slot
/// row pitch (128 B) and the A-slot row pitch (32 B) differ, so the per-row
/// body does not roll and the schedule stays fully unrolled.
#[test]
fn e2e_wide_softmax_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![mm(8, 32, 8), LayerSpec::Softmax { m: 8, n: 32 }])?;
    assert!(
        !s.uops.iter().any(|u| u.kind == UopKind::LoopBegin),
        "disagreed C/A strides must not roll the wide Softmax body"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

#[test]
fn e2e_swiglu_bit_exact() -> Result<()> {
    // n=4: the gate/up matmuls reduce over k=2n=8 (fits pe_rows=8).
    let (h, p, _s) = run_model(vec![LayerSpec::SwiGLU {
        m: 8,
        n: 4,
        weight: Precision::Int8,
        act: Precision::Int8,
    }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

#[test]
fn e2e_attention_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![LayerSpec::FusedAttention {
        m: 8,
        d: 8,
        heads: 2,
        weight: Precision::Int8,
        act: Precision::Int8,
        kv_heads: None,
        rope_dim: None,
    }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

#[test]
fn e2e_gdn_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![LayerSpec::GatedDeltaNet {
        m: 8,
        d: 8,
        heads: 2,
        weight: Precision::Int8,
        act: Precision::Int8,
    }])?;
    // One hardware loop frame per head over the 8 steps; the frame's
    // per-iteration delta is the stream region's byte pitch.
    let lbs: Vec<usize> = (0..s.uops.len())
        .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
        .collect();
    assert_eq!(lbs.len(), 2, "one loop frame per head");
    for &lb in &lbs {
        assert_eq!(s.uops[lb].len, 8, "the loop runs over the m steps");
        assert_eq!(
            s.uops[lb].ext_addr, 8,
            "delta = beat_pad(d_h) on a 64-bit bus"
        );
    }
    // The rolled body: 5 DMAs + 3 computes + 8 vector ops = 16 uops.
    let le = s
        .uops
        .iter()
        .position(|u| u.kind == UopKind::LoopEnd)
        .expect("the loop frame closes");
    let body = &s.uops[lbs[0] + 1..le];
    assert_eq!(
        (
            body.iter().filter(|u| u.kind == UopKind::DmaLoad).count(),
            body.iter().filter(|u| u.kind == UopKind::DmaStore).count(),
            body.iter()
                .filter(|u| u.kind == UopKind::ComputeTile)
                .count(),
            body.iter().filter(|u| u.kind == UopKind::VecPost).count(),
        ),
        (4, 1, 3, 8),
        "the rolled GDN body is 5 DMAs + 3 computes + 8 vec uops: {body:?}"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// The GDN head-loop lowering on 16x16 (plan Phase 5d-4 — the geometry
/// gate holds: d_h = 8 beat-aligned, d = 16 <= pe_cols): the TWO-loop
/// structure (head frame over pass A + the nested time frame, pass-B head
/// frame with the resident accumulator) runs bit-exact on the harness vs
/// the golden — the packed streams, the stepping weight blocks, the
/// iteration-invariant `x` / state zero A-loads, and the O(1)-in-heads
/// schedule all agree with the value model.
#[test]
fn e2e_gdn_head_loops_bit_exact() -> Result<()> {
    let (h, p, s) = run_model_with(
        vec![LayerSpec::GatedDeltaNet {
            m: 8,
            d: 16,
            heads: 2,
            weight: Precision::Int8,
            act: Precision::Int8,
        }],
        cfg16(),
    )?;
    // Three frames in emission order: head (count = heads, delta = the
    // packed-stream step B = R·d_h = 128), time (count = m, delta =
    // beat_pad(d_h) = 8), pass-B head (count = heads, delta = B).
    let lbs: Vec<usize> = (0..s.uops.len())
        .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
        .collect();
    assert_eq!(lbs.len(), 3, "head + time + pass-B head frames");
    let frames: Vec<(u32, u32)> = lbs
        .iter()
        .map(|&i| (s.uops[i].len, s.uops[i].ext_addr))
        .collect();
    assert_eq!(frames, vec![(2, 128), (8, 8), (2, 128)]);
    let golden = golden_run_seeded(&p, &cfg16())?;
    check_output(&h, &p, &cfg16(), &golden)
}

/// The looped attention fast path on 16x16 (plan Phase 6a — the geometry
/// gate holds: d_h = 8 beat-aligned, d = 16 <= pe_cols): GQA (heads=2,
/// kv_heads=1, g=2) with the partial RoPE — the group loop inlines at
/// count = 1, the head-in-group frame (count = 2, delta = R·d_h) and the
/// pass-B frame (resident accumulator) run bit-exact on the harness vs
/// the golden: the packed o8/v8/ktr8 streams, the two-level weight
/// stepping, the body Softmax/RoPE/Transpose arms, and the O(1)-in-heads
/// schedule all agree with the value model.
///
/// The TRUE nesting (kv_heads >= 2 — every level pushes a frame) needs
/// d_h >= 8 at >= 4 heads, i.e. d >= 32 > pe_cols = 16: a 32x32 geometry.
/// The 32x32/1024-PE array is the size the Rust CycleSim covers only
/// impractically (doc §9 — the cosim suite's home), so the nested
/// geometry's hardware validation lands in the 6d co-sim (the emitted
/// RTL through Verilator); the scheduler test
/// (`attention_head_loops_schedule`) covers the 3-frame census and the
/// golden test (`attention_head_loops_match_naive`) the nesting
/// semantics.
#[test]
fn e2e_attention_head_loops_bit_exact() -> Result<()> {
    let (h, p, s) = run_model_with(
        vec![LayerSpec::FusedAttention {
            m: 8,
            d: 16,
            heads: 2,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: Some(1),
            rope_dim: Some(8),
        }],
        cfg16(),
    )?;
    // Two frames in emission order: the head-in-group loop (count = g = 2,
    // delta = R·d_h = 128) + pass B (count = heads = 2, delta = 128). The
    // group loop inlines (kv_heads = 1 — no frame).
    let lbs: Vec<usize> = (0..s.uops.len())
        .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
        .collect();
    assert_eq!(lbs.len(), 2, "A2 + pass-B frames (A1 inlines)");
    let frames: Vec<(u32, u32)> = lbs
        .iter()
        .map(|&i| (s.uops[i].len, s.uops[i].ext_addr))
        .collect();
    assert_eq!(frames, vec![(2, 128), (2, 128)]);
    let golden = golden_run_seeded(&p, &cfg16())?;
    check_output(&h, &p, &cfg16(), &golden)
}

/// Wide attention on 8x8 (doc §5.1 pass B): d=16 > pe_cols=8, so the Y
/// output (8x16) stages its two (m,n) strips in a CSlot region. Each head
/// runs its own (8, 16, k=4) Y matmul: head 0 computes the strips and
/// C-stores them; heads 1..3 C-load the running-sum strip before
/// accumulating and C-store it back (the new RTL C-load path, doc §4.2).
/// The final ScaleShift strip-schedules the 8x16 A8 output.
#[test]
fn e2e_wide_attention_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![LayerSpec::FusedAttention {
        m: 8,
        d: 16,
        heads: 4,
        weight: Precision::Int8,
        act: Precision::Int8,
        kv_heads: None,
        rope_dim: None,
    }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Two-layer wide: the first matmul's 8x16 output is a *live* wide C
/// (CSlot region, per-strip C-store), quantized by the strip-scheduled
/// ScaleShift into an 8x16 A8 region; the second matmul reduces over it
/// (k=16 = two k-tiles of 8, strided A sub-tile loads).
#[test]
fn e2e_wide_two_layer_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 16, 8), mm(8, 8, 16)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide SwiGLU on 8x8: the gate/up matmuls (8, 16, k=32) n/k-tile
/// (2 n-tiles x 4 k-tiles each) and the SwiGLU pipe strip-schedules its
/// 8x16 A8 output (2 strips of 8 columns).
#[test]
fn e2e_wide_swiglu_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![LayerSpec::SwiGLU {
        m: 8,
        n: 16,
        weight: Precision::Int8,
        act: Precision::Int8,
    }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Wide matmul on 8x8: m=16 (2 m-tiles), n=32 (4 n-tiles), k=16 (2
/// k-tiles) — exercises all three tile axes, the per-strip C-store into
/// the beat-aligned CSlot slots (bus=64: a full n-strip is 32 words = 128
/// bytes, several beats, and the slots are beat-aligned), and the strided
/// A/W sub-tile loads (doc §4.2/§5.2).
#[test]
fn e2e_wide_matmul_3d_tiled_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(16, 32, 16)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Ragged 3D tiling: no dimension is a multiple of a tile size (m = 8+6,
/// n = 8+8+4, k = 8+5 on the 8x8 array) — the exact-last-tile path on all
/// three axes at once.
#[test]
fn e2e_ragged_matmul_3d_tiled_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(14, 20, 13)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// The same 3D tiling on a 16x16 array: m=32 (2 m-tiles), n=33
/// (16+16+1 n-tiles), k=17 (the 1 KiB acc SRAM's C depth of 16 caps k_t,
/// so k = 16+1 k-tiles). Deep verification: the 16x16 cycle-sim DAG costs
/// ~3x per cycle vs 8x8 (~12 s in debug) — the most expensive default-gate
/// test, but well inside CI budget.
#[test]
fn e2e_wide_matmul_16x16_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model_with(vec![mm(32, 33, 17)], cfg16())?;
    let golden = golden_run_seeded(&p, &cfg16())?;
    check_output(&h, &p, &cfg16(), &golden)
}

/// K deeper than the array: k=20 k-tiles as 8+8+4 on the 8x8 array (the
/// C bank accumulates across the k-tiles of every (m, n) strip).
#[test]
fn e2e_deep_k_matmul_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 20)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Deep-k two-layer matmul on the 8x8 array: the first matmul reduces over
/// k=264 (33 k-tiles accumulating in the C bank), and the second consumes
/// its A8 output — the quantizing ScaleShift needs `shift_to_bits(264, 8)
/// = 16`, beyond the old 4-bit shift field's 15. Together this is the
/// deep-d execution path (k > pe_rows) the 5-bit shift field and the
/// C-bank zero-acc/accum rule exist for.
#[test]
fn e2e_deep_k_264_two_layer_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![mm(8, 8, 264), mm(8, 8, 8)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// A stuck-at-0 physical column (bit `i * phys_cols + 3`) is found by the
/// boot self-test, remapped by the harvest (the schedule emits both), and
/// the matmul is still bit-exact (doc §9.3).
#[test]
fn e2e_defect_injection_harvest_still_exact() -> Result<()> {
    let p = lower(&graph(vec![mm(8, 8, 8)]), &cfg())?;
    let c = cfg();
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(&c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, &p, &plan)?;

    let pcols = c.phys_cols();
    let mut inj = Word::new(c.pe_rows * pcols);
    for i in 0..c.pe_rows {
        inj.set_bit(i * pcols + 3, 1);
    }
    h.set_defect_inj(&inj)?;

    h.load_program(&sched.uops)?;
    h.run_single_pass(0, sched.subroutines[1].start_pc, 1_000_000)?;
    assert_eq!(h.output("selftest_fail")?.as_u64(), 0, "no fatal fault");
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

fn attn(m: u32, d: u32, heads: u32, kv_heads: Option<u32>, rope_dim: Option<u32>) -> LayerSpec {
    LayerSpec::FusedAttention {
        m,
        d,
        heads,
        weight: Precision::Int8,
        act: Precision::Int8,
        kv_heads,
        rope_dim,
    }
}

/// GQA on 8x8 (doc §5.1): d = 8, heads = 4, kv_heads = 2 — the K/V
/// projections run once per KV group (kv_d = 4 columns) and each query
/// head h reads group h / 2. d_h = 2 keeps the per-head QK^T / PV at
/// k = 2. Bit-exact vs the golden.
#[test]
fn e2e_gqa_attention_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![attn(8, 8, 4, Some(2), None)])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Flash Attention on 8x8 (doc §2.2/§5.1): m = 32 > min(pe_rows, pe_cols)
/// = 8 and d = 64 > pe_cols, so the tiled online-softmax path runs (the
/// m×m S/P matrices are never materialized): query tiles of B_r rows, KV
/// tiles of B_c cols, the pipe's per-row state register file carrying
/// (m_i, l_i) across the per-row `FlashSoftmax` uops, and `FlashNormalize`
/// dividing the query tile's O_acc by l_i. d_h = 8 = lanes keeps the O_acc
/// row within one C-bank row. The full-NPU harness must match the golden
/// bit for bit.
#[test]
fn e2e_flash_attention_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![attn(32, 64, 8, None, None)])?;
    // The looped flash structure (plan Phase 7b): the head loop wraps the
    // query x KV tile loops, and Loop B (7b-2) rolls the pass-B head
    // matmuls into one top-level wide-C RMW loop. MHA (g = 1) merges the
    // group level into the head loop — one frame, count = heads = 8, delta
    // = R*d_h = 512 (the packed q8g/o8g/ktr8g/v8g streams all step R = 64
    // rows at pitch 8); each query tile's KV loop (count = n_kv = 4, delta
    // = d_h*b_c = 64) frames inside its head-loop body. 6 frames total
    // (head + 4 KV + Loop B); the flash resident one-shot's RESET uop
    // precedes each KV frame.
    let top_loops: Vec<&PrimOp> = p
        .subroutines
        .iter()
        .flat_map(|sub| sub.ops.iter())
        .filter(|op| matches!(op, PrimOp::Loop { .. }))
        .collect();
    assert_eq!(
        top_loops.len(),
        2,
        "the head loop + Loop B are the top-level loops"
    );
    match top_loops[0] {
        PrimOp::Loop {
            count,
            streams,
            body,
            ..
        } => {
            assert_eq!(*count, 8, "the head loop runs over the heads");
            assert_eq!(
                streams.len(),
                4,
                "the packed q8g/o8g/ktr8g/v8g streams step the head frame"
            );
            assert_eq!(
                body.len(),
                8,
                "the head body is the per-tile KV loops + FlashNormalize"
            );
            let kv_loops: Vec<&PrimOp> = body
                .iter()
                .filter(|b| matches!(b, PrimOp::Loop { .. }))
                .collect();
            assert_eq!(kv_loops.len(), 4, "one KV loop per query tile");
            let fn_count = body
                .iter()
                .filter(|b| matches!(b, PrimOp::Vec(v) if v.kind == VecKind::FlashNormalize))
                .count();
            assert_eq!(fn_count, 4, "one FlashNormalize per query tile");
            for op in kv_loops {
                if let PrimOp::Loop {
                    count,
                    streams,
                    body,
                    ..
                } = op
                {
                    assert_eq!(*count, 4, "the loop runs over the KV tiles");
                    assert_eq!(streams.len(), 2, "the packed ktr8/v8 group streams");
                    assert_eq!(
                        body.iter()
                            .filter_map(|b| match b {
                                PrimOp::MatMul(mm) => Some(mm),
                                PrimOp::Vec(v) if v.kind == VecKind::FlashSoftmax => None,
                                _ => None,
                            })
                            .count(),
                        2,
                        "the body is S mm + FlashSoftmax + resident O mm"
                    );
                    assert!(
                        matches!(&body[2], PrimOp::MatMul(mm) if !mm.zero_acc),
                        "the O mm is the resident accumulator"
                    );
                }
            }
        }
        _ => unreachable!("filtered above"),
    }
    // Loop B (plan Phase 7b-2): the pass-B head loop — count = heads, the
    // packed o8g stream at row_advance R, Wo stepping d_h; the body is the
    // single wide-C RMW resident matmul (zero_acc = false).
    match top_loops[1] {
        PrimOp::Loop {
            count,
            streams,
            weight_off_step,
            body,
            ..
        } => {
            assert_eq!(*count, 8, "Loop B runs over the heads");
            assert_eq!(streams.len(), 1, "Loop B streams the packed o8g");
            assert_eq!(
                streams[0].row_advance, 64,
                "o8g advances R = 64 rows per head"
            );
            assert_eq!(*weight_off_step, 8, "Wo steps d_h rows per head");
            assert_eq!(body.len(), 1, "Loop B's body is the single RMW matmul");
            match &body[0] {
                PrimOp::MatMul(mm) => {
                    assert!(
                        !mm.zero_acc,
                        "the RMW matmul accumulates into the resident y"
                    );
                    assert_eq!((mm.m, mm.n, mm.k), (32, 64, 8), "Y += o8g_h * Wo[:, h]");
                    assert_eq!(
                        (mm.a_off, mm.b_off, mm.c_off),
                        (0, 0, 0),
                        "the frames carry the head offsets"
                    );
                }
                _ => unreachable!("filtered above"),
            }
        }
        _ => unreachable!("filtered above"),
    }
    let lbs: Vec<usize> = (0..s.uops.len())
        .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
        .collect();
    assert_eq!(lbs.len(), 6, "one frame per loop (head + 4 KV + Loop B)");
    assert_eq!(s.uops[lbs[0]].len, 8, "the head loop runs over the heads");
    assert_eq!(s.uops[lbs[0]].ext_addr, 512, "delta = R*d_h");
    for &lb in &lbs[1..5] {
        assert_eq!(s.uops[lb].len, 4, "the KV loop runs over the KV tiles");
        assert_eq!(s.uops[lb].ext_addr, 64, "delta = d_h*b_c");
        let prev = s.uops[lb - 1];
        assert_eq!(
            (prev.kind, prev.flags & VEC_FLAG_RESET),
            (UopKind::VecPost, VEC_FLAG_RESET),
            "the one-shot RESET uop precedes the KV frame"
        );
    }
    assert_eq!(s.uops[lbs[5]].len, 8, "Loop B runs over the heads");
    assert_eq!(s.uops[lbs[5]].ext_addr, 512, "Loop B delta = R*d_h");
    // The rolled Loop B body: 4 per-m-tile A-loads + 32 strips x (C-load +
    // W-load + RMW compute + C-store) = 68 loads + 32 stores + 32 computes.
    let le_b = lbs[5]
        + s.uops[lbs[5]..]
            .iter()
            .position(|u| u.kind == UopKind::LoopEnd)
            .expect("the Loop B frame closes");
    let body_b = &s.uops[lbs[5] + 1..le_b];
    assert_eq!(
        (
            body_b.iter().filter(|u| u.kind == UopKind::DmaLoad).count(),
            body_b
                .iter()
                .filter(|u| u.kind == UopKind::DmaStore)
                .count(),
            body_b
                .iter()
                .filter(|u| u.kind == UopKind::ComputeTile)
                .count(),
        ),
        (68, 32, 32),
        "the Loop B body is 4 A-loads + 32x (C-load + W-load + compute + \
         C-store)"
    );
    // The rolled KV body (the first KV frame): the q8g A-load + 2 stream
    // W-loads + 2 computes (S, O) + b_r = 8 per-row FlashSoftmax uops.
    let le = lbs[1]
        + s.uops[lbs[1]..]
            .iter()
            .position(|u| u.kind == UopKind::LoopEnd)
            .expect("the loop frame closes");
    let body = &s.uops[lbs[1] + 1..le];
    assert_eq!(
        (
            body.iter().filter(|u| u.kind == UopKind::DmaLoad).count(),
            body.iter().filter(|u| u.kind == UopKind::DmaStore).count(),
            body.iter()
                .filter(|u| u.kind == UopKind::ComputeTile)
                .count(),
            body.iter().filter(|u| u.kind == UopKind::VecPost).count(),
        ),
        (3, 0, 2, 8),
        "the rolled flash body is the q8g A-load + 2 W-loads + 2 computes \
         + 8 FS row uops"
    );
    // The residual census (plan 7b-3): the top-level op composition pins
    // the unrolled projections' residual — the KV chain (kv_heads*n_kv*9
    // ops/tile: K mm + SS + Extend + Transpose + SS + ktr8g slice-store +
    // V mm + SS + v8g slice-store) + the Q chain (heads*n_q*3 ops/tile:
    // Q mm + SS + q8g slice-store) + the head loop + Loop B + the final
    // SS. The looped part (head loop, KV loops, Loop B) is O(1) in
    // heads/n_q/n_kv; the exact uop count is the ROM tripwire — any
    // growth beyond the documented residual fails here.
    let top_ops: Vec<&PrimOp> = p
        .subroutines
        .iter()
        .flat_map(|sub| sub.ops.iter())
        .collect();
    assert_eq!(
        top_ops.len(),
        8 * 4 * 9 + 8 * 4 * 3 + 3,
        "the top-level ops are the unrolled KV + Q chains + the two loops + the final SS"
    );
    assert_eq!(
        s.uops.len(),
        2856,
        "the total uop count (the ROM tripwire: the looped part is          O(1) in heads; the residual is the unrolled projections)"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Flash Attention with GQA (2 KV heads per 8 query heads) and partial
/// RoPE (rope_dim = 4 of d_h = 8) on 8x8 — the per-group K^T re-pack chain
/// (RoPE at the KV tile's position base) shared by the group's query heads,
/// and the flash row state across the tile-major uop stream. Bit-exact vs
/// the golden.
#[test]
fn e2e_flash_attention_gqa_rope_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![attn(32, 64, 8, Some(2), Some(4))])?;
    // The looped flash path (plan Phase 7b) is active under GQA + partial
    // RoPE too: the group loop (count = kv_heads = 2, delta = g*R*d_h =
    // 2048 — blk_k = blk_v = 256 rows at the packed regions' pitches)
    // frames the head-in-group loop (count = g = 4, delta = R*d_h = 512 —
    // the packed q8g/o8g only; the KV regions never ride the head frame,
    // Decision 7), each wrapping the per-tile KV loops (count = 4, delta =
    // d_h*b_c = 64); Loop B (7b-2) rolls the pass-B head matmuls into one
    // top-level wide-C RMW loop. 7 frames (group + head + 4 KV + Loop B);
    // the RESET uop precedes each KV frame.
    let top_loops: Vec<&PrimOp> = p
        .subroutines
        .iter()
        .flat_map(|sub| sub.ops.iter())
        .filter(|op| matches!(op, PrimOp::Loop { .. }))
        .collect();
    assert_eq!(
        top_loops.len(),
        2,
        "the group loop + Loop B are the top-level loops"
    );
    match top_loops[0] {
        PrimOp::Loop {
            count,
            streams,
            body,
            ..
        } => {
            assert_eq!(*count, 2, "the group loop runs over the KV groups");
            assert_eq!(streams.len(), 4, "the packed group + q8g/o8g streams");
            assert_eq!(body.len(), 1, "the group body is the head loop");
            match &body[0] {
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
                    assert_eq!(
                        body.iter()
                            .filter(|b| matches!(b, PrimOp::Loop { .. }))
                            .count(),
                        4,
                        "one KV loop per query tile"
                    );
                    assert_eq!(
                        body.iter()
                            .filter(|b| {
                                matches!(b, PrimOp::Vec(v)
                                    if v.kind == VecKind::FlashNormalize)
                            })
                            .count(),
                        4,
                        "one FlashNormalize per query tile"
                    );
                }
                _ => unreachable!("filtered above"),
            }
        }
        _ => unreachable!("filtered above"),
    }
    // Loop B (plan Phase 7b-2): the pass-B head loop — top-level, after the
    // head loop's frame has closed (a nested second frame over o8g would
    // double-step it). The body is the single wide-C RMW resident matmul.
    match top_loops[1] {
        PrimOp::Loop {
            count,
            streams,
            weight_off_step,
            body,
            ..
        } => {
            assert_eq!(*count, 8, "Loop B runs over the heads");
            assert_eq!(streams.len(), 1, "Loop B streams the packed o8g");
            assert_eq!(
                streams[0].row_advance, 64,
                "o8g advances R = 64 rows per head"
            );
            assert_eq!(*weight_off_step, 8, "Wo steps d_h rows per head");
            assert_eq!(body.len(), 1, "Loop B's body is the single RMW matmul");
            match &body[0] {
                PrimOp::MatMul(mm) => {
                    assert!(
                        !mm.zero_acc,
                        "the RMW matmul accumulates into the resident y"
                    );
                    assert_eq!((mm.m, mm.n, mm.k), (32, 64, 8), "Y += o8g_h * Wo[:, h]");
                }
                _ => unreachable!("filtered above"),
            }
        }
        _ => unreachable!("filtered above"),
    }
    let lbs: Vec<usize> = (0..s.uops.len())
        .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
        .collect();
    assert_eq!(
        lbs.len(),
        7,
        "one frame per loop (group + head + 4 KV + Loop B)"
    );
    assert_eq!(s.uops[lbs[0]].len, 2, "the group loop runs over the groups");
    assert_eq!(s.uops[lbs[0]].ext_addr, 2048, "delta = g*R*d_h");
    assert_eq!(s.uops[lbs[1]].len, 4, "the head loop runs over g heads");
    assert_eq!(s.uops[lbs[1]].ext_addr, 512, "delta = R*d_h");
    for &lb in &lbs[2..6] {
        assert_eq!(s.uops[lb].len, 4, "the KV loop runs over the KV tiles");
        assert_eq!(s.uops[lb].ext_addr, 64, "delta = d_h*b_c");
        let prev = s.uops[lb - 1];
        assert_eq!(
            (prev.kind, prev.flags & VEC_FLAG_RESET),
            (UopKind::VecPost, VEC_FLAG_RESET),
            "the one-shot RESET uop precedes the KV frame"
        );
    }
    assert_eq!(s.uops[lbs[6]].len, 8, "Loop B runs over the heads");
    assert_eq!(s.uops[lbs[6]].ext_addr, 512, "Loop B delta = R*d_h");
    // The residual census (plan 7b-3): the KV chain carries RoPE (10
    // ops/tile) and the Q chain carries RoPE (4 ops/tile) under partial
    // RoPE (rope_dim = 4); the looped part stays O(1) in heads.
    let top_ops: Vec<&PrimOp> = p
        .subroutines
        .iter()
        .flat_map(|sub| sub.ops.iter())
        .collect();
    assert_eq!(
        top_ops.len(),
        2 * 4 * 10 + 8 * 4 * 4 + 3,
        "the top-level ops are the unrolled KV + Q chains + the two loops + the final SS"
    );
    assert_eq!(
        s.uops.len(),
        1578,
        "the total uop count (the ROM tripwire: the looped part is          O(1) in heads; the residual is the unrolled projections)"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Squared-ReLU FFN with Ternary weights (BitNet-style, doc §2.2):
/// H = relu2(X·W_up) in place on C, Y = H·W_down, k = 8 (single k-tile).
#[test]
fn e2e_relu2ffn_ternary_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![LayerSpec::Relu2FFN {
        m: 8,
        n: 8,
        k: 8,
        weight: Precision::Ternary,
        act: Precision::Int8,
    }])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Native packed Ternary MatMul (doc §4.2): the off-chip W region stores
/// 4 trits/byte (the W loads carry `DMA_PACK_TERNARY`), and the DMA
/// unpacker sign-extends each crumb into the array's weight slices. Both
/// ragged row widths are covered: n=5 (2 packed bytes/row, the top 6 bits
/// of the last byte zero-filled padding) and n=13 (4 packed bytes/row, 6
/// padding trits, n-tiled 8+5 on the 8x8 array). Bit-exact vs the golden.
#[test]
fn e2e_packed_ternary_matmul_bit_exact() -> Result<()> {
    for n in [5u32, 13] {
        let (h, p, s) = run_model(vec![LayerSpec::MatMul {
            m: 8,
            n,
            k: 8,
            weight: Precision::Ternary,
            act: Precision::Int8,
        }])?;
        let w_loads: Vec<_> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::DmaLoad && u.dst < BANK_A0)
            .collect();
        assert!(!w_loads.is_empty(), "ternary W loads exist");
        for u in &w_loads {
            assert_eq!(
                u.flags, DMA_PACK_TERNARY,
                "the W load carries the ternary packing mode"
            );
        }
        let golden = golden_run_seeded(&p, &cfg())?;
        check_output(&h, &p, &cfg(), &golden)?;
    }
    Ok(())
}

/// Native packed Int4 MatMul (doc §4.2): 2 weights/byte (the W loads carry
/// `DMA_PACK_INT4`), sign-extended nibbles. Odd n=5 exercises the ragged
/// row (3 packed bytes, the last nibble zero-filled padding). Bit-exact vs
/// the golden.
#[test]
fn e2e_packed_int4_matmul_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![LayerSpec::MatMul {
        m: 8,
        n: 5,
        k: 8,
        weight: Precision::Int4,
        act: Precision::Int8,
    }])?;
    let w_loads: Vec<_> = s
        .uops
        .iter()
        .filter(|u| u.kind == UopKind::DmaLoad && u.dst < BANK_A0)
        .collect();
    assert!(!w_loads.is_empty(), "int4 W loads exist");
    for u in &w_loads {
        assert_eq!(
            u.flags, DMA_PACK_INT4,
            "the W load carries the int4 packing mode"
        );
    }
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Mixed-precision graph on the Int8 array (doc §4.2): an Int8 MatMul, an
/// Int4 MatMul, and a Ternary Relu2FFN chained — each layer's W loads
/// carry their own packing mode (flags 0/1/2), the A8 activations stay in
/// the byte domain, and the whole chain is bit-exact vs the golden. This
/// is the path a quantized transformer block takes: the 2x/4x DMA
/// bandwidth savings of the sub-byte layers on a wider array.
#[test]
fn e2e_mixed_precision_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![
        LayerSpec::MatMul {
            m: 8,
            n: 8,
            k: 8,
            weight: Precision::Int8,
            act: Precision::Int8,
        },
        LayerSpec::MatMul {
            m: 8,
            n: 8,
            k: 8,
            weight: Precision::Int4,
            act: Precision::Int8,
        },
        LayerSpec::Relu2FFN {
            m: 8,
            n: 8,
            k: 8,
            weight: Precision::Ternary,
            act: Precision::Int8,
        },
    ])?;
    let flags: Vec<u8> = s
        .uops
        .iter()
        .filter(|u| u.kind == UopKind::DmaLoad && u.dst < BANK_A0)
        .map(|u| u.flags)
        .collect();
    assert!(flags.contains(&0), "the Int8 W load is the raw byte stream");
    assert!(flags.contains(&DMA_PACK_INT4), "the Int4 W load is packed");
    assert!(
        flags.contains(&DMA_PACK_TERNARY),
        "the Ternary W load is packed"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Standalone RoPE on 8x8 (doc §2.2/§4.3): d = 8, heads = 2 (d_h = 4).
/// The first layer rotates the full head (rope_dim = 4) at pos = row;
/// the second is Qwen-style partial RoPE (rope_dim = 2) with a position
/// offset of 3, so each head's trailing pair passes through untouched.
/// Each RoPE layer lowers to ONE head loop (a column stream stepping the
/// per-head (m, d_h) blocks — plan Phase 4), so the quantizing ScaleShift
/// after the matmul plus the two looped in-place A-bank rotations must
/// stay bit-exact vs the golden.
#[test]
fn e2e_rope_standalone_full_and_partial_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![
        mm(8, 8, 8),
        LayerSpec::RoPE {
            m: 8,
            d: 8,
            heads: 2,
            rope_dim: 4,
            pos_offset: 0,
        },
        LayerSpec::RoPE {
            m: 8,
            d: 8,
            heads: 2,
            rope_dim: 2,
            pos_offset: 3,
        },
    ])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// A hand-built W-stepping head loop (plan Phase 5c — the GDN head loop's
/// body shape, minimally): the loop streams `x` (row_advance 4 -> frame
/// step 32) and its body matmul reads the (4 x 8) weight `w` in (2 x 8)
/// row blocks at `b_off + t·2` — the region's block pitch is the frame
/// step (32 > the natural 16, so the blocks are padded). The resident
/// state `s` accumulates the streamed row per iteration (Add, in place —
/// its A-load rides the frame at the same delta as the stepping W-load:
/// one frame, one delta), and the quantized product writes back to `y`.
///
/// The harness run must match the golden bit for bit: the packed W-load
/// unpacks the stepped head block (block `t` at the padded `block_addr`),
/// and the frame steps both the stream A-load and the W-load by the pitch.
#[test]
fn e2e_w_stepping_head_loop_bit_exact() -> Result<()> {
    let c = cfg();
    let p = wstep_head_loop_program();
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(&c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, &p, &plan)?;
    h.load_program(&sched.uops)?;
    h.run_single_pass(0, sched.subroutines[1].start_pc, 1_000_000)?;
    let golden = golden_run_seeded(&p, &c)?;
    check_output(&h, &p, &c, &golden)
}

/// The W-stepping head loop the e2e test runs (mirrors the scheduler
/// unit test's program): `x` (5 x 8, the model input) streams at
/// row_advance 4; `w` (4 x 8) is read in (2 x 8) row blocks stepping
/// `weight_off_step` 2; `s` (1 x 8) is the zero-initialized loop state;
/// `y` (1 x 8) is the output.
fn wstep_head_loop_program() -> Program {
    let tensors = vec![
        Tensor::new(0, "x", 5, 8, 8, Domain::A8),
        Tensor::new(1, "w", 4, 8, 8, Domain::W),
        Tensor::new(2, "s", 1, 8, 8, Domain::A8),
        Tensor::new(3, "c", 1, 8, 32, Domain::C),
        Tensor::new(4, "y", 1, 8, 8, Domain::A8),
    ];
    let body = vec![
        PrimOp::Vec(VecOp {
            kind: VecKind::Add,
            in1: 0,
            in2: 2,
            out: 2,
            m: 1,
            n: 8,
            off1: 0,
            off2: 0,
            off_out: 0,
            shift: 0,
            in1_bits: 8,
            in2_bits: 8,
            out_bits: 8,
            pos: 0,
            kv_mask: false,
        }),
        PrimOp::MatMul(MatMul {
            a: 2,
            b: 1,
            c: 3,
            m: 1,
            n: 8,
            k: 2,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight: Precision::Int8,
            zero_acc: true,
        }),
        PrimOp::Vec(VecOp {
            kind: VecKind::ScaleShift,
            in1: 3,
            in2: NO_TENSOR,
            out: 4,
            m: 1,
            n: 8,
            off1: 0,
            off2: 0,
            off_out: 0,
            shift: sdac_ir::fp::shift_to_bits(32, 8) as u8,
            in1_bits: 32,
            in2_bits: 0,
            out_bits: 8,
            pos: 0,
            kv_mask: false,
        }),
    ];
    let loop_op = PrimOp::Loop {
        count: 2,
        streams: vec![StreamSpec {
            tensor: 0,
            row_advance: 4,
            col_advance: 0,
        }],
        weight_off_step: 2,
        body,
    };
    Program::single("wstep-loop-e2e", 7, tensors, vec![loop_op], 0, 4)
}

/// A hand-built nested loop with loop *state* (plan Phase 5d-1 — the GDN
/// head loop's state shape, minimally): a head-like outer loop (count 2,
/// streams `x`/`y` at `row_advance 2`) wrapping a time-like inner loop
/// (count 2, streams `x`/`y` at `row_advance 1`) whose body accumulates the
/// streamed `x` row into the unproduced state `s` (in place), extends `s` to
/// C, and writes the quantized value back to `y`.
///
/// The harness run must match the golden bit for bit: the inner state `s`
/// re-zeros at every outer iteration (the scheduler's one-shot zero A-load
/// emits into the outer body and carries `DMA_FRAME_STEP_NONE` — a
/// fixed-region address that must not step with the frame), so each head
/// re-accumulates from zero. The golden mirrors the reset via the shared
/// state scan; without it the golden would persist `s` across heads and the
/// two would diverge from head 1 on.
#[test]
fn e2e_nested_loop_state_reset_bit_exact() -> Result<()> {
    let c = cfg();
    let p = nested_state_program();
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(&c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, &p, &plan)?;
    h.load_program(&sched.uops)?;
    h.run_single_pass(0, sched.subroutines[1].start_pc, 1_000_000)?;
    let golden = golden_run_seeded(&p, &c)?;
    check_output(&h, &p, &c, &golden)
}

/// A resident-accumulator loop (plan Phase 5d-2 — the GDN pass-B `Y`
/// shape, minimally): a time-like loop (count 4, streams `x`/`y` at
/// `row_advance 1`) whose body accumulates the streamed `x` row into the
/// state `s` (in place), multiplies `s` by the static weight `w` onto the
/// **resident accumulator** `acc` (`zero_acc = false`), and writes the
/// quantized running sum back to `y`.
///
/// The harness run must match the golden bit for bit: `acc`'s C tenant is
/// zero-initialized by the pre-frame C-load one-shot (the plan forces its
/// CSlot image) and then carries across iterations — the compute's
/// `zero_acc = false` flag makes the C bank's RMW-add branch accumulate
/// instead of overwrite. The golden's carrying contract (doc §5.1) is the
/// reference; a per-iteration reset (the fresh-C zero-accumulation) would
/// quantize only the current row's product and diverge from head 1 on.
#[test]
fn e2e_resident_accumulator_bit_exact() -> Result<()> {
    let c = cfg();
    let p = resident_acc_program();
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(&c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, &p, &plan)?;
    h.load_program(&sched.uops)?;
    h.run_single_pass(0, sched.subroutines[1].start_pc, 1_000_000)?;
    let golden = golden_run_seeded(&p, &c)?;
    check_output(&h, &p, &c, &golden)
}

/// The resident-accumulator program the e2e test runs (mirrors the
/// scheduler unit test's `resident_acc_program`): `x` (4 x 8, the model
/// input) streams one row per iteration into the state `s` (1 x 8,
/// accumulated in place); `acc` (1 x 8, C) is the resident accumulator the
/// matmul `acc += s · w` carries across iterations; `w` (8 x 8) is the
/// static weight; `y` (4 x 8, the output) gets the quantized running sum.
fn resident_acc_program() -> Program {
    let tensors = vec![
        Tensor::new(0, "x", 4, 8, 8, Domain::A8),
        Tensor::new(1, "s", 1, 8, 8, Domain::A8),
        Tensor::new(2, "acc", 1, 8, 32, Domain::C),
        Tensor::new(3, "w", 8, 8, 8, Domain::W),
        Tensor::new(4, "y", 4, 8, 8, Domain::A8),
    ];
    let body = vec![
        // s += x (in place)
        PrimOp::Vec(VecOp {
            kind: VecKind::Add,
            in1: 0,
            in2: 1,
            out: 1,
            m: 1,
            n: 8,
            off1: 0,
            off2: 0,
            off_out: 0,
            shift: 0,
            in1_bits: 8,
            in2_bits: 8,
            out_bits: 8,
            pos: 0,
            kv_mask: false,
        }),
        // acc += s · w (resident accumulator)
        PrimOp::MatMul(MatMul {
            a: 1,
            b: 3,
            c: 2,
            m: 1,
            n: 8,
            k: 8,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight: Precision::Int8,
            zero_acc: false,
        }),
        // y = quantize(acc) (stream write-back)
        PrimOp::Vec(VecOp {
            kind: VecKind::ScaleShift,
            in1: 2,
            in2: NO_TENSOR,
            out: 4,
            m: 1,
            n: 8,
            off1: 0,
            off2: 0,
            off_out: 0,
            shift: sdac_ir::fp::shift_to_bits(32, 8) as u8,
            in1_bits: 32,
            in2_bits: 0,
            out_bits: 8,
            pos: 0,
            kv_mask: false,
        }),
    ];
    let loop_op = PrimOp::Loop {
        count: 4,
        streams: vec![
            StreamSpec {
                tensor: 0,
                row_advance: 1,
                col_advance: 0,
            },
            StreamSpec {
                tensor: 4,
                row_advance: 1,
                col_advance: 0,
            },
        ],
        weight_off_step: 0,
        body,
    };
    // x (0) is the model input (staged); y (4) is the output.
    Program::single("resident-acc-e2e", 7, tensors, vec![loop_op], 0, 4)
}

/// A whole-block stream loop (plan Phase 5d-3 — the head-like loop shape,
/// minimally): a head-like loop (count 2, streams `x`/`o` at `row_advance
/// 2`) whose body matmul reads the streamed `x` as a whole (2 x 8) block —
/// a stream A, in-frame A-load (`k` = the region width) — and whose
/// ScaleShift writes the quantized product back to `o` as a whole (2 x 8)
/// block (one A-store, `n` = the region width).
///
/// The harness run must match the golden bit for bit: the A-load and the
/// A-store ride the frame at its uniform delta (row_advance · stride = 16),
/// and the golden's row base (row_advance · cols) agrees — the region is
/// beat-aligned (cols == stride, the whole-block rule).
#[test]
fn e2e_whole_block_stream_loop_bit_exact() -> Result<()> {
    let c = cfg();
    let p = whole_block_program();
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(&c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, &p, &plan)?;
    h.load_program(&sched.uops)?;
    h.run_single_pass(0, sched.subroutines[1].start_pc, 1_000_000)?;
    let golden = golden_run_seeded(&p, &c)?;
    check_output(&h, &p, &c, &golden)
}

/// The whole-block program the e2e test runs (mirrors the scheduler unit
/// test's `whole_block_program`): `x` (4 x 8, the model input) streams
/// whole (2 x 8) blocks at `row_advance 2`; `w` (8 x 8) is the static
/// weight; `c` (2 x 8, C) is the fresh body output; `o` (4 x 8, the
/// output) receives the quantized blocks via whole-block write-back.
fn whole_block_program() -> Program {
    let tensors = vec![
        Tensor::new(0, "x", 4, 8, 8, Domain::A8),
        Tensor::new(1, "w", 8, 8, 8, Domain::W),
        Tensor::new(2, "c", 2, 8, 32, Domain::C),
        Tensor::new(3, "o", 4, 8, 8, Domain::A8),
    ];
    let body = vec![
        // c = x_block · w (stream A: the in-frame A-load of the (2, 8)
        // block)
        PrimOp::MatMul(MatMul {
            a: 0,
            b: 1,
            c: 2,
            m: 2,
            n: 8,
            k: 8,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight: Precision::Int8,
            zero_acc: true,
        }),
        // o_block = quantize(c) (the whole-block write-back)
        PrimOp::Vec(VecOp {
            kind: VecKind::ScaleShift,
            in1: 2,
            in2: NO_TENSOR,
            out: 3,
            m: 2,
            n: 8,
            off1: 0,
            off2: 0,
            off_out: 0,
            shift: sdac_ir::fp::shift_to_bits(32, 8) as u8,
            in1_bits: 32,
            in2_bits: 0,
            out_bits: 8,
            pos: 0,
            kv_mask: false,
        }),
    ];
    let loop_op = PrimOp::Loop {
        count: 2,
        streams: vec![
            StreamSpec {
                tensor: 0,
                row_advance: 2,
                col_advance: 0,
            },
            StreamSpec {
                tensor: 3,
                row_advance: 2,
                col_advance: 0,
            },
        ],
        weight_off_step: 0,
        body,
    };
    // x (0) is the model input (staged); o (3) is the output.
    Program::single("whole-block-e2e", 7, tensors, vec![loop_op], 0, 3)
}

/// The nested-state program the e2e test runs (mirrors the scheduler unit
/// test's `nested_state_program`): `x` (4 x 8, the model input) and `y`
/// (4 x 8, the output) stream at both levels; `s` (1 x 8) is the inner
/// loop's unproduced (zero-initialized) state; `c` (1 x 8) is the body
/// intermediate. Each inner iteration adds one `x` row to `s` and writes the
/// quantized `s` back to a `y` row; each outer iteration re-zeros `s`.
fn nested_state_program() -> Program {
    let tensors = vec![
        Tensor::new(0, "x", 4, 8, 8, Domain::A8),
        Tensor::new(1, "s", 1, 8, 8, Domain::A8),
        Tensor::new(2, "c", 1, 8, 32, Domain::C),
        Tensor::new(3, "y", 4, 8, 8, Domain::A8),
    ];
    let add = |in1: u32, in2: u32, out: u32| {
        PrimOp::Vec(VecOp {
            kind: VecKind::Add,
            in1,
            in2,
            out,
            m: 1,
            n: 8,
            off1: 0,
            off2: 0,
            off_out: 0,
            shift: 0,
            in1_bits: 8,
            in2_bits: 8,
            out_bits: 8,
            pos: 0,
            kv_mask: false,
        })
    };
    let inner = PrimOp::Loop {
        count: 2,
        streams: vec![
            StreamSpec {
                tensor: 0,
                row_advance: 1,
                col_advance: 0,
            },
            StreamSpec {
                tensor: 3,
                row_advance: 1,
                col_advance: 0,
            },
        ],
        weight_off_step: 0,
        body: vec![
            add(0, 1, 1), // s += x (in place)
            PrimOp::Vec(VecOp {
                // c = extend(s)
                kind: VecKind::Extend,
                in1: 1,
                in2: NO_TENSOR,
                out: 2,
                m: 1,
                n: 8,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: 0,
                in1_bits: 8,
                in2_bits: 0,
                out_bits: 32,
                pos: 0,
                kv_mask: false,
            }),
            PrimOp::Vec(VecOp {
                // y = quantize(c) (stream write-back)
                kind: VecKind::ScaleShift,
                in1: 2,
                in2: NO_TENSOR,
                out: 3,
                m: 1,
                n: 8,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: sdac_ir::fp::shift_to_bits(32, 8) as u8,
                in1_bits: 32,
                in2_bits: 0,
                out_bits: 8,
                pos: 0,
                kv_mask: false,
            }),
        ],
    };
    let outer = PrimOp::Loop {
        count: 2,
        streams: vec![
            StreamSpec {
                tensor: 0,
                row_advance: 2,
                col_advance: 0,
            },
            StreamSpec {
                tensor: 3,
                row_advance: 2,
                col_advance: 0,
            },
        ],
        weight_off_step: 0,
        body: vec![inner],
    };
    // x (0) is the model input (staged); y (3) is the output.
    Program::single("nested-state-e2e", 7, tensors, vec![outer], 0, 3)
}

/// Residual skip on 8x8: save the first matmul's quantized output to slot
/// 0, run a second matmul, and fold the slot back in with the in-bank
/// element-wise Add (`cur = clamp8(cur + saved)`); the saved A-bank
/// tenant must survive across the whole second matmul's schedule.
#[test]
fn e2e_residual_add_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![
        mm(8, 8, 8),
        LayerSpec::ResidualSave { slot: 0 },
        mm(8, 8, 8),
        LayerSpec::ResidualAdd { slot: 0 },
    ])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// A full pre-norm transformer block on 8x8 (doc §9.3): RmsNorm ->
/// GQA attention (heads = 4, kv_heads = 2, full RoPE at d_h = 2) with a
/// residual skip, then RmsNorm -> SwiGLU FFN (8x4) -> output projection
/// (8x8x4) with a second residual skip. The two saved slots exercise
/// A-bank liveness across the attention and FFN schedules, and the
/// whole block must come out bit-exact vs the golden.
#[test]
fn e2e_pre_norm_block_gqa_rope_residual_bit_exact() -> Result<()> {
    let (h, p, _s) = run_model(vec![
        LayerSpec::ResidualSave { slot: 0 },
        LayerSpec::RmsNorm { m: 8, n: 8 },
        attn(8, 8, 4, Some(2), Some(2)),
        LayerSpec::ResidualAdd { slot: 0 },
        LayerSpec::ResidualSave { slot: 1 },
        LayerSpec::RmsNorm { m: 8, n: 8 },
        LayerSpec::SwiGLU {
            m: 8,
            n: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
        },
        mm(8, 8, 4),
        LayerSpec::ResidualAdd { slot: 1 },
    ])?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// A-bank tenant co-location with row offsets (doc §5.2): residual saves
/// of the first two quantized matmul outputs (`t2` -> slot 0, `t4` ->
/// slot 1) keep both A-bank tenants live across the third matmul, so the
/// third quantizing ScaleShift co-locates its `t6` output above `t4` in
/// A0 (row 8 on the 8-row pitch). The residual Add of slot 0 then reads
/// `t6` at `row_off_a = 8`, and the following matmul (A-operand `t6` at
/// row 8) evicts only its row-0 window — A-storing the *live* `t4` below
/// it while `t6` stays resident and is itself A-stored from row 8 before
/// the A-load re-reads it. The whole block must stay bit-exact vs the
/// golden.
#[test]
fn e2e_residual_colocation_rowoff_bit_exact() -> Result<()> {
    let (h, p, s) = run_model(vec![
        mm(8, 8, 8),
        LayerSpec::ResidualSave { slot: 0 },
        mm(8, 8, 8),
        LayerSpec::ResidualSave { slot: 1 },
        mm(8, 8, 8),
        LayerSpec::ResidualSave { slot: 2 },
        LayerSpec::ResidualAdd { slot: 0 },
        mm(8, 8, 8),
        LayerSpec::ResidualAdd { slot: 1 },
        LayerSpec::ResidualAdd { slot: 2 },
    ])?;
    // The co-located tenant is addressed by a non-zero A row offset: both
    // the in-bank Adds (dst bank) and the lazy A-store of the co-located
    // tenant carry it.
    assert!(
        s.uops.iter().any(|u| {
            u.kind == UopKind::VecPost
                && u.vec_op == sdac_ir::microcode::VecKind::Add as u8
                && u.row_off_a > 0
        }),
        "an in-bank Add must read the co-located tenant at a non-zero row offset"
    );
    assert!(
        s.uops
            .iter()
            .any(|u| u.kind == UopKind::DmaStore && u.row_off_a > 0),
        "the lazy A-store must read the co-located tenant at a non-zero row offset"
    );
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Hand-built `Program` substrate (the Sub/Scale/Conv1D primitives have
/// no `LayerSpec` — they are internal ops): x (8x8 A8 input) -> mm (8x8
/// W) -> c0 (C) -> SS -> x8 (A8) -> Extend -> x8c (C).
fn stream_base() -> (Vec<Tensor>, Vec<PrimOp>) {
    let ss = PrimOp::Vec(VecOp {
        kind: VecKind::ScaleShift,
        in1: 2,
        in2: NO_TENSOR,
        out: 3,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: sdac_ir::fp::shift_to_bits(8, 8) as u8,
        in1_bits: 32,
        in2_bits: 0,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    });
    let extend = PrimOp::Vec(VecOp {
        kind: VecKind::Extend,
        in1: 3,
        in2: NO_TENSOR,
        out: 4,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: 0,
        in1_bits: 8,
        in2_bits: 0,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    });
    (
        vec![
            Tensor {
                id: 0,
                name: "x".into(),
                rows: 8,
                cols: 8,
                bits: 8,
                domain: Domain::A8,
                persistent: false,
            },
            Tensor {
                id: 1,
                name: "w".into(),
                rows: 8,
                cols: 8,
                bits: 8,
                domain: Domain::W,
                persistent: false,
            },
            Tensor {
                id: 2,
                name: "c0".into(),
                rows: 8,
                cols: 8,
                bits: 32,
                domain: Domain::C,
                persistent: false,
            },
            Tensor {
                id: 3,
                name: "x8".into(),
                rows: 8,
                cols: 8,
                bits: 8,
                domain: Domain::A8,
                persistent: false,
            },
            Tensor {
                id: 4,
                name: "x8c".into(),
                rows: 8,
                cols: 8,
                bits: 8,
                domain: Domain::C,
                persistent: false,
            },
        ],
        vec![
            PrimOp::MatMul(MatMul {
                a: 0,
                b: 1,
                c: 2,
                m: 8,
                n: 8,
                k: 8,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight: Precision::Int8,
                zero_acc: true,
            }),
            ss,
            extend,
        ],
    )
}

/// Build a schedule for a hand-built `Program` and run it on the harness
/// to `halt`.
fn run_program(p: &Program, c: &HwConfig) -> Result<(Harness, sdac_compiler::Schedule)> {
    let plan = build_plan(p, c)?;
    let sched = schedule(p, &plan, c)?;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, p, &plan)?;
    h.load_program(&sched.uops)?;
    h.run_single_pass(0, sched.subroutines[1].start_pc, 1_000_000)?;
    Ok((h, sched))
}

/// Sub (doc §2.2/§4.3): two quantized streams (x8, y8) in two A banks,
/// `y8 = clamp8(x8 - y8)` in place on y8 — the exact Add mirror,
/// bit-exact vs the golden.
#[test]
fn e2e_sub_bit_exact() -> Result<()> {
    let (mut tensors, mut ops) = stream_base();
    tensors.extend([
        Tensor {
            id: 5,
            name: "w2".into(),
            rows: 8,
            cols: 8,
            bits: 8,
            domain: Domain::W,
            persistent: false,
        },
        Tensor {
            id: 6,
            name: "c1".into(),
            rows: 8,
            cols: 8,
            bits: 32,
            domain: Domain::C,
            persistent: false,
        },
        Tensor {
            id: 7,
            name: "y8".into(),
            rows: 8,
            cols: 8,
            bits: 8,
            domain: Domain::A8,
            persistent: false,
        },
    ]);
    ops.push(PrimOp::MatMul(MatMul {
        a: 3,
        b: 5,
        c: 6,
        m: 8,
        n: 8,
        k: 8,
        a_off: 0,
        b_off: 0,
        c_off: 0,
        weight: Precision::Int8,
        zero_acc: true,
    }));
    ops.push(PrimOp::Vec(VecOp {
        kind: VecKind::ScaleShift,
        in1: 6,
        in2: NO_TENSOR,
        out: 7,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: sdac_ir::fp::shift_to_bits(8, 8) as u8,
        in1_bits: 32,
        in2_bits: 0,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    }));
    ops.push(PrimOp::Vec(VecOp {
        kind: VecKind::Sub,
        in1: 3,
        in2: 7,
        out: 7,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: 0,
        in1_bits: 8,
        in2_bits: 8,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    }));
    let p = Program::single("e2e-sub", 7, tensors, ops, 0, 7);
    let (h, _s) = run_program(&p, &cfg())?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Scale (doc §2.2/§4.3): in place on the Int8-in-C stream, factor
/// u = 200 (~1.5625x, exercises the Int8 clamp); the factor rides
/// `scale_u` with the uop's `shift` slot reserved-zero.
#[test]
fn e2e_scale_bit_exact() -> Result<()> {
    let (tensors, mut ops) = stream_base();
    ops.push(PrimOp::Vec(VecOp {
        kind: VecKind::Scale,
        in1: 4,
        in2: NO_TENSOR,
        out: 4,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: 200,
        in1_bits: 8,
        in2_bits: 0,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    }));
    let p = Program::single("e2e-scale", 7, tensors, ops, 0, 4);
    let (h, s) = run_program(&p, &cfg())?;
    // The factor rides scale_u; the shift slot stays 0.
    let sc = s
        .uops
        .iter()
        .find(|u| u.kind == UopKind::VecPost && u.vec_op == VecKind::Scale as u8)
        .expect("the Scale uop");
    assert_eq!(sc.scale_u, 200);
    assert_eq!(sc.shift, 0);
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Conv1D K=4, cross-bank (doc §2.2/§4.3): the 4x8 Int8 weight rows
/// (a W tensor) A-load into the bank mirrored on the x bank, the V_WL
/// preamble captures the taps, and the pipe sweeps the 8 rows depthwise
/// causal (zero-padded below row 0) into a second C bank.
#[test]
fn e2e_conv1d_bit_exact() -> Result<()> {
    let (mut tensors, mut ops) = stream_base();
    tensors.extend([
        Tensor {
            id: 5,
            name: "wcv".into(),
            rows: 4,
            cols: 8,
            bits: 8,
            domain: Domain::W,
            persistent: false,
        },
        Tensor {
            id: 6,
            name: "yc".into(),
            rows: 8,
            cols: 8,
            bits: 8,
            domain: Domain::C,
            persistent: false,
        },
    ]);
    ops.push(PrimOp::Vec(VecOp {
        kind: VecKind::Conv1D,
        in1: 4,
        in2: 5,
        out: 6,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: 4,
        in1_bits: 8,
        in2_bits: 8,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    }));
    let p = Program::single("e2e-conv1d", 7, tensors, ops, 0, 6);
    let (h, _s) = run_program(&p, &cfg())?;
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Conv1D K=1 in place: the output is the x stream itself — the C read
/// latches each row before the previous row's C write, so in place is
/// legal for every K.
#[test]
fn e2e_conv1d_k1_inplace_bit_exact() -> Result<()> {
    let (mut tensors, mut ops) = stream_base();
    tensors.push(Tensor {
        id: 5,
        name: "wcv".into(),
        rows: 1,
        cols: 8,
        bits: 8,
        domain: Domain::W,
        persistent: false,
    });
    ops.push(PrimOp::Vec(VecOp {
        kind: VecKind::Conv1D,
        in1: 4,
        in2: 5,
        out: 4,
        m: 8,
        n: 8,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: 1,
        in1_bits: 8,
        in2_bits: 8,
        out_bits: 8,
        pos: 0,
        kv_mask: false,
    }));
    let p = Program::single("e2e-conv1d-k1", 7, tensors, ops, 0, 4);
    let (h, s) = run_program(&p, &cfg())?;
    let cv = s
        .uops
        .iter()
        .find(|u| u.kind == UopKind::VecPost && u.vec_op == VecKind::Conv1D as u8)
        .expect("the Conv1D uop");
    assert_eq!(cv.src, cv.dst, "K=1 in place on the x bank");
    let golden = golden_run_seeded(&p, &cfg())?;
    check_output(&h, &p, &cfg(), &golden)
}

/// Guards the `fill_ext` / `golden_run` input convention against drift: the
/// staged input bytes are exactly the seeded Int8 draws, row-major.
#[test]
fn e2e_input_draw_matches_golden_convention() {
    let (p, plan) = program_of(vec![mm(8, 8, 8)]);
    let mut ext = vec![0u8; plan.total_bytes as usize];
    fill_ext(&mut ext, &p, &plan).expect("fills");
    let region = plan.region(p.input()).expect("input region");
    let mut rng = XorShift64::new(p.seed);
    for r in 0..8u32 {
        for c in 0..8u32 {
            let v = rng.int8();
            let off = region.ext_addr as usize + r as usize * 8 + c as usize;
            assert_eq!((ext[off] as i8) as i32, v, "input[{r}][{c}]");
        }
    }
}

// ---- stateful KV-cache prefill + decode (doc §5.1) ------------------------
//
// One `Harness`, one uop ROM `[boot, prefill, decode]`: boot (MBIST
// self-test + harvest) runs once, then `prefill` ingests the prompt
// (m = prefill_len) at pos_offset 0, then `decode` is re-entered once per
// step at the step's pos_offset — **no `rst_n` toggle between calls** (the
// `colinv` / MBIST calibration and the off-chip `ext` survive, so the
// persistent KV caches / GDN state carry across the runs). Every step is
// checked bit-exact against the golden interpreter's `run_sub` at the same
// pos_offset against the same staged image.

/// The cached test model: a FusedAttention sub-layer followed by a
/// GatedDeltaNet sub-layer, `m` token rows, `d` wide, `heads` heads.
/// `max_seq_len = Some(max_seq)` turns on the cached lowering (every
/// FusedAttention gets a KV cache, every GatedDeltaNet a persistent state —
/// Decision 9).
fn cached_graph(
    m: u32,
    d: u32,
    heads: u32,
    max_seq: u32,
    kv_heads: Option<u32>,
    rope_dim: Option<u32>,
) -> ModelGraph {
    ModelGraph {
        name: "e2e-cached".into(),
        max_seq_len: Some(max_seq),
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers: vec![
            LayerSpec::FusedAttention {
                m,
                d,
                heads,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads,
                rope_dim,
            },
            LayerSpec::GatedDeltaNet {
                m,
                d,
                heads,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
        ],
    }
}

/// Read a tensor's off-chip region back into row-major i32 values (the
/// readback `check_output` uses, generalized to any staged tensor — a
/// subroutine's input or output, not just `Program::output`).
fn read_tensor(h: &Harness, plan: &TensorPlan, c: &HwConfig, p: &Program, t: u32) -> Vec<i32> {
    let tensor = p.tensor(t).expect("tensor");
    let region = plan.region(t).expect("region");
    let mut out = vec![0i32; (tensor.rows * tensor.cols) as usize];
    for r in 0..tensor.rows {
        for cc in 0..tensor.cols {
            let off = region.elem_off(c, r, cc) as usize;
            out[(r * tensor.cols + cc) as usize] = match tensor.domain {
                Domain::C => {
                    i32::from_le_bytes([h.ext[off], h.ext[off + 1], h.ext[off + 2], h.ext[off + 3]])
                }
                Domain::A8 => h.ext[off] as i8 as i32,
                Domain::W => panic!("weight tensor {t} read back as output"),
            };
        }
    }
    out
}

/// The cached flow on the harness: boot once, prefill at pos_offset 0, then
/// `decode` re-entered once per step at pos_offset = prefill_len .. max_seq-1.
/// Returns the harness output for prefill and each decode step (row-major).
fn run_cached(
    p: &Program,
    plan: &TensorPlan,
    sched: &sdac_compiler::Schedule,
    c: &HwConfig,
    prefill_len: u32,
    max_seq: u32,
) -> Result<(Harness, Vec<Vec<i32>>)> {
    let boot_pc = sched.subroutines[0].start_pc;
    let prefill_pc = sched.subroutines[1].start_pc;
    let decode_pc = sched.subroutines[2].start_pc;
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut h = Harness::new(c, sched.uops.len() as u32, ext_len)?;
    fill_ext(&mut h.ext, p, plan)?;
    h.load_program(&sched.uops)?;

    let mut outputs = Vec::new();
    // Boot: MBIST self-test + harvest (HALT).
    h.start_at(boot_pc, 0)?;
    h.run_to_halt(2_000_000)?;
    // Prefill at pos_offset 0.
    h.start_at(prefill_pc, 0)?;
    h.run_to_halt(2_000_000)?;
    outputs.push(read_tensor(&h, plan, c, p, p.subroutines[0].output));
    // Decode steps at the step's pos_offset.
    for t in prefill_len..max_seq {
        h.start_at(decode_pc, t)?;
        h.run_to_halt(2_000_000)?;
        outputs.push(read_tensor(&h, plan, c, p, p.subroutines[1].output));
    }
    Ok((h, outputs))
}

/// The cached flow on the golden: the same staged image, `run_sub` per
/// subroutine run in the same order. Returns the golden outputs.
fn golden_cached(
    p: &Program,
    plan: &TensorPlan,
    prefill_len: u32,
    max_seq: u32,
) -> Result<Vec<Vec<i32>>> {
    let ext_len = ((plan.total_bytes as usize) + 63) & !63;
    let mut ext = vec![0u8; ext_len];
    fill_ext(&mut ext, p, plan)?;
    let mut outputs = Vec::new();
    outputs.push(golden_run_sub(p, plan, &mut ext, 0, 0)?);
    for t in prefill_len..max_seq {
        outputs.push(golden_run_sub(p, plan, &mut ext, 1, t)?);
    }
    Ok(outputs)
}

/// The stateful KV-cache flow, bit-exact: prefill + every decode step on the
/// harness matches the golden `run_sub` at the same pos_offset, against one
/// staged image and one `[boot, prefill, decode]` ROM (no reset between).
#[test]
fn e2e_cached_prefill_decode_bit_exact() -> Result<()> {
    let c = cfg();
    let (prefill_len, max_seq) = (4u32, 8u32);
    let g = cached_graph(prefill_len, 8, 2, max_seq, None, None);
    let p = lower_cached(&g, &c, prefill_len, max_seq)?;
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;
    assert_eq!(sched.subroutines.len(), 3, "boot + prefill + decode");

    let (_h, hw) = run_cached(&p, &plan, &sched, &c, prefill_len, max_seq)?;
    let golden = golden_cached(&p, &plan, prefill_len, max_seq)?;
    assert_eq!(hw.len(), golden.len(), "one prefill + one output per step");
    assert_eq!(hw[0], golden[0], "prefill output");
    for (i, t) in (prefill_len..max_seq).enumerate() {
        assert_eq!(hw[i + 1], golden[i + 1], "decode output at pos_offset {t}");
    }
    Ok(())
}

/// The same flow with grouped-query attention and partial RoPE (the decode
/// K^T re-pack reads the GQA group cache; RoPE's position rides the runtime
/// `pos_offset` port): still bit-exact vs the golden.
#[test]
fn e2e_cached_gqa_rope_bit_exact() -> Result<()> {
    let c = cfg();
    let (prefill_len, max_seq) = (4u32, 8u32);
    // d=8, heads=2, kv_heads=1 (one KV group), rope_dim=4 (partial, even,
    // <= d_h = 4).
    let g = cached_graph(prefill_len, 8, 2, max_seq, Some(1), Some(4));
    let p = lower_cached(&g, &c, prefill_len, max_seq)?;
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;

    let (_h, hw) = run_cached(&p, &plan, &sched, &c, prefill_len, max_seq)?;
    let golden = golden_cached(&p, &plan, prefill_len, max_seq)?;
    assert_eq!(hw[0], golden[0], "prefill output");
    for (i, t) in (prefill_len..max_seq).enumerate() {
        assert_eq!(hw[i + 1], golden[i + 1], "decode output at pos_offset {t}");
    }
    Ok(())
}

/// The looped cached prefill (Phase 6b): m=8, d=16, heads=2, kv_heads=2 on
/// 16x16 passes the attention head-loop gate (d <= pe_cols, d_h = 8
/// beat-aligned, m | g*R*d_h = 8 | 128), so the prefill attention lowers to
/// the O(1) head loops with the looped CacheWrites. kv_heads=2 (g=1: the
/// A1 group loop is FRAMED, count=2 — the nesting the kv_heads=1 test
/// inlines) exercises the aux-step store end to end: the group loop's frame
/// steps the cache write window by `max_seq * stride` bytes per iteration
/// (the uop's `len` under FLAG_EXT_STEP_AUX), and the decode read-back reads
/// each group's stacked window (rows kv_h*max_seq..). Since Phase 6c the
/// same geometry also passes the DECODE head-loop gate, so the decode pass
/// is looped too (its two aux stores + the masked Softmax are asserted by
/// [`e2e_cached_looped_decode_bit_exact`]); this test still pins the
/// prefill-side structure. Still bit-exact vs the golden. (A g >= 2 looped
/// GQA needs d_h % 8 == 0 with heads >= 4, so d >= 32 — the 32x32 cosim's
/// geometry, Phase 6d.)
#[test]
fn e2e_cached_looped_prefill_bit_exact() -> Result<()> {
    let c = cfg16();
    // prefill_len doubles as the prefill pass's m (the cached flow's
    // m_override), so it must be beat-aligned for the head-loop gate: 8.
    let (prefill_len, max_seq) = (8u32, 16u32);
    let g = cached_graph(8, 16, 2, max_seq, Some(2), Some(8));
    let p = lower_cached(&g, &c, prefill_len, max_seq)?;
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;

    // Structural: the looped prefill emits two aux-step stores (the K + V
    // cache writes of the one attention layer) and the looped decode emits
    // its own two (same geometry — Phase 6c rolls the decode path too), so
    // the ROM holds four aux-step stores, each stepping the stacked cache
    // window by max_seq rows per group-loop iteration (the prefill's stores
    // write m rows, the decode's m = 1, but the per-iteration STEP is the
    // same group pitch). The GDN layer's state writes stay top-level (its
    // loops are Single-only).
    let kc_id = p
        .tensors
        .iter()
        .position(|t| t.name == "kc0")
        .expect("kc0 tensor");
    let vc_id = p
        .tensors
        .iter()
        .position(|t| t.name == "vc0")
        .expect("vc0 tensor");
    let kc_stride = plan.region(kc_id as u32).expect("kc0 region").stride;
    let vc_stride = plan.region(vc_id as u32).expect("vc0 region").stride;
    let aux: Vec<&sdac_ir::microcode::MicroOp> = sched
        .uops
        .iter()
        .filter(|u| u.kind == UopKind::DmaStore && u.flags & FLAG_EXT_STEP_AUX != 0)
        .collect();
    assert_eq!(
        aux.len(),
        4,
        "the looped prefill's + decode's K + V aux-step stores"
    );
    assert!(
        aux.iter().all(|u| u.len == max_seq * kc_stride)
            && aux.iter().all(|u| u.len == max_seq * vc_stride),
        "the aux step is the group pitch (max_seq * stride) per iteration"
    );

    let (_h, hw) = run_cached(&p, &plan, &sched, &c, prefill_len, max_seq)?;
    let golden = golden_cached(&p, &plan, prefill_len, max_seq)?;
    assert_eq!(hw[0], golden[0], "prefill output");
    for (i, t) in (prefill_len..max_seq).enumerate() {
        assert_eq!(hw[i + 1], golden[i + 1], "decode output at pos_offset {t}");
    }
    Ok(())
}

/// The looped decode (Phase 6c): the same geometry as the looped prefill
/// test (m=8, d=16, heads=2, kv_heads=2, max_seq=16 on 16x16) also passes
/// the DECODE head-loop gate (max_seq % g == 0, max_seq >= g·d, d_h and
/// max_seq beat-aligned, the depth floors hold), so the decode pass rolls
/// into the O(1) A1/A2/pass-B head loops — the uop ROM no longer grows with
/// heads/KV-groups on the decode side either. Structural asserts scoped to
/// the decode subroutine's uop range (`Schedule.uops` spans
/// `[boot, prefill, decode]` contiguously):
/// - two aux-step cache stores (the K + V cache writes; each steps the
///   stacked cache window by max_seq rows per group iteration — the decode
///   stores ride the runtime pos_offset via FLAG_KV_POS), and
/// - exactly one masked Softmax (FLAG_KV_MASK — the unpopulated cache tail
///   drops out; bit 5 kind-aliases the DMA frame-mask bits, so the filter
///   is by kind).
///
/// Then the full flow: prefill + 8 decode steps, bit-exact vs the golden.
#[test]
fn e2e_cached_looped_decode_bit_exact() -> Result<()> {
    let c = cfg16();
    let (prefill_len, max_seq) = (8u32, 16u32);
    let g = cached_graph(8, 16, 2, max_seq, Some(2), Some(8));
    let p = lower_cached(&g, &c, prefill_len, max_seq)?;
    let plan = build_plan(&p, &c)?;
    let sched = schedule(&p, &plan, &c)?;

    // Scope the structural asserts to the decode subroutine's uops.
    let dec = sched
        .subroutines
        .iter()
        .find(|s| s.name == "decode")
        .expect("decode subroutine");
    let body = &sched.uops[dec.start_pc as usize..(dec.start_pc + dec.len) as usize];

    let kc_id = p
        .tensors
        .iter()
        .position(|t| t.name == "kc0")
        .expect("kc0 tensor");
    let vc_id = p
        .tensors
        .iter()
        .position(|t| t.name == "vc0")
        .expect("vc0 tensor");
    let kc_stride = plan.region(kc_id as u32).expect("kc0 region").stride;
    let vc_stride = plan.region(vc_id as u32).expect("vc0 region").stride;

    // The decode's K + V cache writes: aux-step stores stepping the stacked
    // cache window by max_seq rows per group iteration (m = 1 row each).
    let aux: Vec<&sdac_ir::microcode::MicroOp> = body
        .iter()
        .filter(|u| u.kind == UopKind::DmaStore && u.flags & FLAG_EXT_STEP_AUX != 0)
        .collect();
    assert_eq!(aux.len(), 2, "the looped decode's K + V aux-step stores");
    assert!(
        aux.iter().all(|u| u.len == max_seq * kc_stride)
            && aux.iter().all(|u| u.len == max_seq * vc_stride),
        "the aux step is the group pitch (max_seq * stride) per iteration"
    );

    // The per-head Softmax carries the decode KV bound: exactly one uop in
    // the decode segment (the one attention layer's A2 body).
    let masked = body
        .iter()
        .filter(|u| u.kind == UopKind::VecPost && u.flags & FLAG_KV_MASK != 0)
        .count();
    assert_eq!(masked, 1, "the looped decode's masked Softmax");

    let (_h, hw) = run_cached(&p, &plan, &sched, &c, prefill_len, max_seq)?;
    let golden = golden_cached(&p, &plan, prefill_len, max_seq)?;
    assert_eq!(hw[0], golden[0], "prefill output");
    for (i, t) in (prefill_len..max_seq).enumerate() {
        assert_eq!(hw[i + 1], golden[i + 1], "decode output at pos_offset {t}");
    }
    Ok(())
}

// ---- parity vs the dense single-pass reference (Decision 8) ---------------
//
// The cached flow reuses the prompt's K/V and the GDN state instead of
// recomputing them, so its decode row `t` must equal what one dense
// `(t+1)`-token forward pass produces for the same token at position `t`
// (the decode softmax masks the unpopulated cache tail, renormalizing over the
// `t+1` surviving columns — exactly the columns the dense pass has). GDN is a
// causal recurrence, so its rows are bit-exact; the fused attention quantizes
// its per-head output with the decode subroutine's fixed `max_seq` shift, which
// is why the attention bound is a few LSB rather than zero.
//
// The dense reference is a SEPARATELY lowered single-pass program, so it would
// draw DIFFERENT weights (the weight draw is seeded by the flattened op index,
// and the cached program's `CacheWrite` ops shift those indices). The reference
// image therefore reuses the cached program's staged weight blocks (copied by
// name) and its token sequence (the prefill rows then the decode token), so the
// only difference is the dense recompute itself.

/// The golden data map: every tensor's final values (row-major i32), indexed
/// by tensor id (`None` for a tensor the run did not produce).
type DataMap = Vec<Option<Vec<i32>>>;

/// The dense single-pass reference's output: lower `layers` with
/// `max_seq_len = None`, stage the reference image, and return the dense
/// output's flat row-major values (see [`dense_reference_full`] for the full
/// staging contract).
fn dense_reference(
    cached_p: &Program,
    cached_plan: &TensorPlan,
    cached_ext: &[u8],
    layers: Vec<LayerSpec>,
    c: &HwConfig,
    prefill_len: u32,
    t: u32,
) -> Result<Vec<i32>> {
    Ok(dense_reference_full(cached_p, cached_plan, cached_ext, layers, c, prefill_len, t)?.0)
}

/// The dense single-pass reference: lower `layers` (a single layer at the
/// reference's own `m`) with `max_seq_len = None`, stage its image with the
/// cached program's weight blocks (copied by name) and the cached flow's token
/// sequence (prefill rows `0..prefill_len`, then the decode token at rows
/// `prefill_len..=t`), and run the golden at pos_offset 0. Returns the dense
/// output's flat row-major values, the full data map (every produced tensor's
/// final values, indexed by tensor id — the GDN state `s` is written in place
/// by the loop body, so it holds the final evolved state), and the dense
/// program (so callers can resolve tensor ids by name).
fn dense_reference_full(
    cached_p: &Program,
    cached_plan: &TensorPlan,
    cached_ext: &[u8],
    layers: Vec<LayerSpec>,
    c: &HwConfig,
    prefill_len: u32,
    t: u32,
) -> Result<(Vec<i32>, DataMap, Program)> {
    let g = ModelGraph {
        name: "parity".into(),
        max_seq_len: None,
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers,
    };
    let p = lower(&g, c)?;
    let plan = build_plan(&p, c)?;
    let mut ext = vec![0u8; ((plan.total_bytes as usize) + 63) & !63];

    // Weights: the cached program's packed blocks, by name (a fresh fill_ext
    // would draw different ones — the op-index seed shifted).
    for dst_t in &p.tensors {
        if dst_t.domain != Domain::W {
            continue;
        }
        let src_t = cached_p
            .tensors
            .iter()
            .find(|x| x.domain == Domain::W && x.name == dst_t.name)
            .unwrap_or_else(|| panic!("the cached program has no weight `{}`", dst_t.name));
        let src_r = cached_plan.region(src_t.id).expect("cached weight region");
        let dst_r = plan.region(dst_t.id).expect("dense weight region");
        assert_eq!(
            src_r.size(),
            dst_r.size(),
            "weight `{}` region size differs between the cached and dense programs",
            dst_t.name
        );
        for i in 0..dst_r.size() {
            ext[(dst_r.ext_addr + i) as usize] = cached_ext[(src_r.ext_addr + i) as usize];
        }
    }

    // Input: the cached flow's token sequence (prefill rows then the decode
    // token repeated).
    let src_pre = cached_p.subroutines[0].input;
    let src_dec = cached_p.subroutines[1].input;
    let dst_in = p.subroutines[0].input;
    let pre_r = cached_plan
        .region(src_pre)
        .expect("cached prefill input region");
    let dec_r = cached_plan
        .region(src_dec)
        .expect("cached decode input region");
    let in_r = plan.region(dst_in).expect("dense input region");
    let in_cols = p.tensor(dst_in)?.cols;
    for r in 0..=t {
        for col in 0..in_cols {
            let byte = if r < prefill_len {
                cached_ext[(pre_r.ext_addr + r * pre_r.stride + col) as usize]
            } else {
                cached_ext[(dec_r.ext_addr + col) as usize]
            };
            ext[(in_r.ext_addr + r * in_r.stride + col) as usize] = byte;
        }
    }

    let data = golden_run_all(&p, &plan, &mut ext, 0)?;
    let out = data[p.subroutines[0].output as usize]
        .clone()
        .ok_or_else(|| anyhow::anyhow!("dense output tensor not produced"))?;
    Ok((out, data, p))
}

/// GDN parity (Decision 8): the cached prefill + decode output rows AND the
/// final persisted state are bit-exact vs one dense `max_seq`-token pass (GDN
/// is a causal recurrence, so every row and the evolved state match).
#[test]
fn e2e_cached_gdn_parity_dense_bit_exact() -> Result<()> {
    let c = cfg();
    let (prefill_len, max_seq, d) = (4u32, 8u32, 8u32);
    let gdn = |m: u32| LayerSpec::GatedDeltaNet {
        m,
        d,
        heads: 2,
        weight: Precision::Int8,
        act: Precision::Int8,
    };

    // The cached flow on the golden (one staged image, prefill + decode steps).
    let cached_g = ModelGraph {
        name: "gdn-parity".into(),
        max_seq_len: Some(max_seq),
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers: vec![gdn(prefill_len)],
    };
    let cached_p = lower_cached(&cached_g, &c, prefill_len, max_seq)?;
    let cached_plan = build_plan(&cached_p, &c)?;
    let mut cached_ext = vec![0u8; ((cached_plan.total_bytes as usize) + 63) & !63];
    fill_ext(&mut cached_ext, &cached_p, &cached_plan)?;
    let mut cached_rows: Vec<Vec<i32>> = vec![golden_run_sub(
        &cached_p,
        &cached_plan,
        &mut cached_ext,
        0,
        0,
    )?];
    // The last decode step also returns the full data map, so the final
    // persisted GDN state can be read (Decision 8).
    let mut cached_final_data: Option<DataMap> = None;
    for t in prefill_len..max_seq {
        if t == max_seq - 1 {
            let data = golden_run_all_sub(&cached_p, &cached_plan, &mut cached_ext, 1, t)?;
            cached_rows.push(
                data[cached_p.subroutines[1].output as usize]
                    .clone()
                    .expect("decode output"),
            );
            cached_final_data = Some(data);
        } else {
            cached_rows.push(golden_run_sub(
                &cached_p,
                &cached_plan,
                &mut cached_ext,
                1,
                t,
            )?);
        }
    }

    // The dense m = max_seq reference (every row + the final state).
    let (dense, dense_data, dense_p) = dense_reference_full(
        &cached_p,
        &cached_plan,
        &cached_ext,
        vec![gdn(max_seq)],
        &c,
        prefill_len,
        max_seq - 1,
    )?;
    let dense_rows: Vec<Vec<i32>> = dense.chunks(d as usize).map(|r| r.to_vec()).collect();

    // The cached prefill (prefill_len rows) + the decode rows == the dense rows.
    let mut cached_flat: Vec<Vec<i32>> = Vec::new();
    for row in &cached_rows {
        cached_flat.extend(row.chunks(d as usize).map(|r| r.to_vec()));
    }
    assert_eq!(
        cached_flat.len(),
        max_seq as usize,
        "one row per token position"
    );
    for (i, (got, want)) in cached_flat.iter().zip(dense_rows.iter()).enumerate() {
        assert_eq!(got, want, "GDN parity at token position {i}");
    }

    // The final persisted GDN state matches one dense pass (Decision 8): the
    // state the cached flow carries after the last decode step equals the
    // state the dense m = max_seq pass evolves to. The cached program's
    // persistent tensors are the GDN states (the test model is GDN-only); match
    // them by name into the dense program and compare the loop's final state.
    let cached_final_data = cached_final_data.expect("the last decode step ran");
    let state_tensors: Vec<&Tensor> = cached_p.tensors.iter().filter(|t| t.persistent).collect();
    assert!(
        !state_tensors.is_empty(),
        "the cached program has GDN state tensors"
    );
    let mut any_nonzero = false;
    for ct in state_tensors {
        let dt = dense_p
            .tensors
            .iter()
            .find(|t| t.name == ct.name)
            .unwrap_or_else(|| panic!("the dense program has no tensor `{}`", ct.name));
        let cv = cached_final_data[ct.id as usize]
            .as_ref()
            .unwrap_or_else(|| panic!("cached state `{}` not produced", ct.name));
        let dv = dense_data[dt.id as usize]
            .as_ref()
            .unwrap_or_else(|| panic!("dense state `{}` not produced", ct.name));
        assert_eq!(cv, dv, "GDN final state `{}` parity", ct.name);
        any_nonzero |= cv.iter().any(|&v| v != 0);
    }
    assert!(
        any_nonzero,
        "the final GDN state evolved (the parity check is not vacuous)"
    );
    Ok(())
}

/// FusedAttention parity (Decision 8): the cached decode row at each step is
/// within 4 LSB of the same token's row in the dense `(t+1)`-token pass (the
/// decode softmax masks the unpopulated cache tail; the per-head output uses
/// the decode subroutine's fixed `max_seq` quantization shift).
#[test]
fn e2e_cached_attention_parity_dense_le4lsb() -> Result<()> {
    let c = cfg();
    let (prefill_len, max_seq, d) = (4u32, 8u32, 8u32);
    let attn = |m: u32| LayerSpec::FusedAttention {
        m,
        d,
        heads: 2,
        weight: Precision::Int8,
        act: Precision::Int8,
        kv_heads: None,
        rope_dim: None,
    };

    let cached_g = ModelGraph {
        name: "attn-parity".into(),
        max_seq_len: Some(max_seq),
        rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
        seed: 7,
        layers: vec![attn(prefill_len)],
    };
    let cached_p = lower_cached(&cached_g, &c, prefill_len, max_seq)?;
    let cached_plan = build_plan(&cached_p, &c)?;
    let mut cached_ext = vec![0u8; ((cached_plan.total_bytes as usize) + 63) & !63];
    fill_ext(&mut cached_ext, &cached_p, &cached_plan)?;
    // Prefill first (it populates the cache the decode steps read).
    golden_run_sub(&cached_p, &cached_plan, &mut cached_ext, 0, 0)?;

    for t in prefill_len..max_seq {
        let cached_d = golden_run_sub(&cached_p, &cached_plan, &mut cached_ext, 1, t)?;
        // The dense (t+1)-token reference; row t is the token at position t.
        let dense = dense_reference(
            &cached_p,
            &cached_plan,
            &cached_ext,
            vec![attn(t + 1)],
            &c,
            prefill_len,
            t,
        )?;
        let dense_row_t = &dense[(t * d) as usize..((t + 1) * d) as usize];
        for (j, (g, w)) in cached_d.iter().zip(dense_row_t.iter()).enumerate() {
            let diff = (g - w).abs();
            assert!(
                diff <= 4,
                "attention parity at pos_offset {t} col {j}: cached={g} dense={w} \
                 (diff {diff} > 4 LSB)"
            );
        }
    }
    Ok(())
}
