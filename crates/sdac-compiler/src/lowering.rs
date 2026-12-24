//! Lowering: `ModelGraph -> Program` (doc §5.1).
//!
//! The Program is the single semantic source: the golden interpreter, the
//! off-chip plan, and the uop scheduler all walk the same op list, so they
//! cannot disagree about the dataflow. The scheduler adds only *placement*
//! (bank choice, DMA, A-store evictions); every op in the Program —
//! including the pure data-movement ops (Extend, ScaleShift) — is emitted
//! as a uop 1:1.
//!
//! Lowering choices, driven by the hardware dataflow (doc §4/§5.1):
//!
//! - matmuls are exact (i64 accumulation -> i32); the quantization to the
//!   Int8 activation domain is an explicit following `ScaleShift` with the
//!   producer's `shift_to_bits(k, 8)`;
//! - **SwiGLU has no Int16 matmul output**: the gate accumulator stays
//!   Int32-in-C and rescales into the Q10.2 Int16 domain inside the SiLU
//!   lane by the canonical exponent (`silu16_scaled`, in place);
//! - **RmsNorm/L2Norm read the Int8 value of the C word** (low byte, sign
//!   extended), so their input is an Int8-in-C region: an `Extend` of the
//!   A8 tensor, or `ScaleShift` + `Extend` after a matmul. The ops are
//!   in-place safe (row latched before the write) and lower that way;
//! - **Softmax reads the full Int32 C row and writes Int8 bytes to the A
//!   bank** (no pre-scale: softmax is shift-invariant); the standalone
//!   layer uses `shift = 14`, attention the temperature formula
//!   `fp::smx_shift` (doc §2.2);
//! - **SwiGLU up operand**: the `SwiGLU` uop reads the gate from the src C
//!   bank and the *up* from the dst A bank, overwriting it in place — so
//!   the op's `out` is its `in2` tensor;
//! - **FusedAttention lowers to per-head weight-sliced projections**
//!   (bit-identical to full QKV + column slicing) in two passes: pass A
//!   (per head: Q/K/V projections, the K^T re-pack chain, S, Softmax, O)
//!   runs with no live Y, then pass B (per head: `Y += O8_h·Wo[:,h]`,
//!   (m, d, k=d_h)) accumulates into one C tensor — 3D-tiled, with the
//!   scheduler C-load/C-store-stripping the running sum between heads when
//!   d > pe_cols. The final `ScaleShift` quantizes Y (strip-scheduled when
//!   wide). The K^T re-pack transposes the *quantized* K8
//!   (`Extend` -> `Transpose` -> `ScaleShift(0)`); the scheduler A-stores
//!   the result and W-loads it as the S operand (A->W re-pack).

use anyhow::{Result, bail, ensure};

use sdac_ir::fp;
use sdac_ir::microcode::VecKind;
use sdac_ir::model::{LayerSpec, packed_row_bytes};
use sdac_ir::rng::XorShift64;
use sdac_ir::tiling::{attention_fast_path, attention_tiles, matmul_tiles};
use sdac_ir::{HwConfig, ModelGraph, Precision};

use crate::program::{
    CacheWrite, Domain, MatMul, NO_TENSOR, PrimOp, Program, StreamSpec, Subroutine, Tensor, VecOp,
};

impl Tensor {
    /// Register a tensor; ids are assigned 0..n in creation order.
    fn intern(
        tensors: &mut Vec<Tensor>,
        name: &str,
        rows: u32,
        cols: u32,
        bits: u32,
        domain: Domain,
    ) -> u32 {
        let id = tensors.len() as u32;
        tensors.push(Tensor::new(id, name, rows, cols, bits, domain));
        id
    }
}

/// The cache / persistent-state handling of one lowering pass (doc §5.1).
///
/// `Single` is the plain one-pass [`lower`]; `Prefill` / `Decode` are the two
/// subroutines [`lower_cached`] emits. When a `max_seq_len` is set, every
/// `FusedAttention` gets a KV cache and every `GatedDeltaNet` a persistent
/// state automatically (no per-layer opt-in — Decision 9): prefill writes the
/// projected K/V into the cache (and the GDN state persists after its loop),
/// decode writes the new token's K/V row and attends over the cache.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CacheMode {
    /// The single-pass `lower()`: no KV caches, no persistent state.
    Single,
    /// The `lower_cached` prefill pass (`m = prefill_len`): `FusedAttention`
    /// creates the persistent KV caches and `CacheWrite`s the projected K/V
    /// (at `pos_offset = 0`); `GatedDeltaNet` persists its state.
    Prefill { max_seq: u32 },
    /// The `lower_cached` decode pass (`m = 1`): `FusedAttention` writes the
    /// new K/V row (at the runtime `pos_offset`) and attends over the cache
    /// with the KV mask; `GatedDeltaNet` reads/persists its state.
    Decode { max_seq: u32 },
}

/// Intern a weight tensor by name, **reusing** an existing `W` tensor with
/// the same name when one is present (doc §5.1, the weight-seed invariant).
///
/// A cached program's `prefill` and `decode` subroutines lower the same
/// layers and must reference the **same** weight tensor ids: `fill_ext` draws
/// each `(tensor, b_off)` block once, keyed by its first consumer, so sharing
/// the ids is what makes both subroutines read the same weight bytes. The
/// single-pass `lower()` creates each weight name once (names are unique per
/// layer/role), so this is behaviour-identical there.
fn intern_weight(tensors: &mut Vec<Tensor>, name: &str, rows: u32, cols: u32) -> u32 {
    if let Some(pos) = tensors
        .iter()
        .position(|t| t.domain == Domain::W && t.name == name)
    {
        return tensors[pos].id;
    }
    Tensor::intern(tensors, name, rows, cols, 8, Domain::W)
}

/// Intern a persistent KV-cache / GDN-state tensor by name, **reusing** an
/// existing persistent tensor with the same name: the cached program's
/// prefill and decode subroutines share one cache/state region per layer
/// (the prefill pass creates it, the decode pass finds it — the same id means
/// one region in the plan's persistent front block, carried across the
/// subroutine runs in one `ext` image). Both passes see the same
/// `max_seq` / `d_h`, so the shapes always agree.
fn intern_persistent(tensors: &mut Vec<Tensor>, name: &str, rows: u32, cols: u32) -> u32 {
    if let Some(pos) = tensors.iter().position(|t| t.persistent && t.name == name) {
        let t = &tensors[pos];
        debug_assert_eq!(
            (t.rows, t.cols),
            (rows, cols),
            "persistent tensor `{name}` re-interned with a different shape"
        );
        return t.id;
    }
    let id = Tensor::intern(tensors, name, rows, cols, 8, Domain::A8);
    tensors[id as usize].persistent = true;
    id
}

/// Lower one model graph to a `Program` for the target geometry `cfg`.
///
/// The lowering is cfg-dependent only for `FusedAttention`: the sequence
/// length `m` rides the single-block fast path when it fits the array
/// (`m <= min(pe_rows, pe_cols)`) and the Flash Attention tiling
/// (query/KV tiles, doc §2.2/§5.1) otherwise. Every other layer lowers
/// identically for any cfg.
/// The RoPE-base invariant: the golden rotates at `graph.rope_freq_base`
/// (through the lowered program) while the hardware's FREQ ROM is built
/// from `cfg.rope_freq_base` — the two must agree or golden != RTL. The
/// design flow copies the graph's base into every candidate config; this
/// check turns a hand-mixed model/config pair into a compile error instead
/// of a silent divergence.
fn check_rope_base(graph: &ModelGraph, cfg: &HwConfig) -> Result<()> {
    ensure!(
        graph.rope_freq_base == cfg.rope_freq_base,
        "model `{}`: the graph's rope_freq_base ({}) does not match the \
         config's ({}) — the design's config must come from the same model",
        graph.name,
        graph.rope_freq_base,
        cfg.rope_freq_base
    );
    Ok(())
}

pub fn lower(graph: &ModelGraph, cfg: &HwConfig) -> Result<Program> {
    check_rope_base(graph, cfg)?;
    let (m_in, k_in) = graph.input_shape();
    if m_in == 0 || k_in == 0 {
        bail!("model `{}` has an empty input shape", graph.name);
    }
    let mut tensors: Vec<Tensor> = Vec::new();
    let input = Tensor::intern(&mut tensors, "x_in", m_in, k_in, 8, Domain::A8);
    let (tensors, ops, output) = lower_layer_sequence(
        tensors,
        Vec::new(),
        graph,
        cfg,
        None,
        CacheMode::Single,
        input,
    )?;
    if ops.is_empty() {
        bail!("model `{}` lowered to an empty program", graph.name);
    }
    let mut program = Program::single(&graph.name, graph.seed, tensors, ops, input, output);
    program.rope_freq_base = graph.rope_freq_base;
    Ok(program)
}

/// Lower one model graph's layer sequence as a single lowering pass: the
/// flat op list + tensor table both [`lower`] (the single-pass program) and
/// [`lower_cached`] (the prefill and decode subroutines of one shared tensor
/// table) are built from. The vectors are taken and returned **by value** so
/// a cached program can run the pass twice over one tensor table (the second
/// pass interns into the first pass's table).
///
/// `m_override` shadows every layer's `m` field with the pass's sequence
/// length (`Some(prefill_len)` / `Some(1)` for the cached passes; `None` for
/// the single pass, which carries the model's own `m`). `cache_mode` drives
/// the `FusedAttention` / `GatedDeltaNet` KV-cache and persistent-state
/// lowering (the other layers ignore it). Returns `(tensors, ops, output)`.
fn lower_layer_sequence(
    mut tensors: Vec<Tensor>,
    mut ops: Vec<PrimOp>,
    graph: &ModelGraph,
    cfg: &HwConfig,
    m_override: Option<u32>,
    cache_mode: CacheMode,
    input: u32,
) -> Result<(Vec<Tensor>, Vec<PrimOp>, u32)> {
    let mut cur = input;
    // The k of the matmul that produced `cur` (for the quantization shift
    // when `cur` is an Int32 C region); `None` for non-matmul producers.
    let mut cur_k: Option<u32> = None;
    // Residual slots -> the (A8) tensor saved at the ResidualSave layer.
    let mut slots: std::collections::BTreeMap<u32, u32> = std::collections::BTreeMap::new();

    for (li, layer) in graph.layers.iter().enumerate() {
        let (next, next_k) = match layer {
            LayerSpec::MatMul {
                m,
                n,
                k,
                weight,
                act: _,
            } => {
                let m = m_override.unwrap_or(*m);
                let a = ensure_a8(&mut tensors, &mut ops, cur, cur_k, &format!("a{li}"))?;
                let w = intern_weight(&mut tensors, &format!("w{li}"), *k, *n);
                let c = Tensor::intern(&mut tensors, &format!("c{li}"), m, *n, 32, Domain::C);
                ops.push(PrimOp::MatMul(MatMul {
                    a,
                    b: w,
                    c,
                    m,
                    n: *n,
                    k: *k,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: *weight,
                    zero_acc: true,
                }));
                (c, Some(*k))
            }
            LayerSpec::RmsNorm { m, n } => {
                let m = m_override.unwrap_or(*m);
                let in1 = ensure_int8_c(&mut tensors, &mut ops, cur, cur_k, &format!("rnin{li}"))?;
                // In-place: the normalized row overwrites the input row in
                // the same C region (the pipe latches the row first).
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::RmsNorm,
                    in1,
                    out: in1,
                    m,
                    n: *n,
                    shift: 0,
                    in1_bits: 8,
                    out_bits: 8,
                })));
                (in1, None)
            }
            LayerSpec::RmsNormW { m, n, weight: _ } => {
                let m = m_override.unwrap_or(*m);
                let in1 = ensure_int8_c(&mut tensors, &mut ops, cur, cur_k, &format!("rnin{li}"))?;
                // The RMS norm in place on the C bank (Int8 -> Int8)...
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::RmsNorm,
                    in1,
                    out: in1,
                    m,
                    n: *n,
                    shift: 0,
                    in1_bits: 8,
                    out_bits: 8,
                })));
                // ...then the learned per-channel scale, a Conv1D(K=1) pass
                // (`y[m][c] = clamp8(w[0][c] * x[m][c])`) with the `1 x n`
                // Int8 weight preloaded into the A bank, in place on the same
                // C region (the weight is applied to the activations, so the
                // norm weight never touches a matmul's packed weights).
                let w = intern_weight(&mut tensors, &format!("wn{li}"), 1, *n);
                ops.push(PrimOp::Vec(VecOp {
                    kind: VecKind::Conv1D,
                    in1,
                    in2: w,
                    out: in1,
                    m,
                    n: *n,
                    off1: 0,
                    off2: 0,
                    off_out: 0,
                    shift: 1, // K = 1: a pure per-column scale
                    in1_bits: 8,
                    in2_bits: 8,
                    out_bits: 8,
                    pos: 0,
                    kv_mask: false,
                }));
                (in1, None)
            }
            LayerSpec::L2Norm { m, n } => {
                let m = m_override.unwrap_or(*m);
                let in1 = ensure_int8_c(&mut tensors, &mut ops, cur, cur_k, &format!("l2in{li}"))?;
                // In place: the normalized row overwrites the input row in
                // the same C region (the pipe latches the row first).
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::L2Norm,
                    in1,
                    out: in1,
                    m,
                    n: *n,
                    shift: 0,
                    in1_bits: 8,
                    out_bits: 8,
                })));
                (in1, None)
            }
            LayerSpec::Softmax { m, n } => {
                let m = m_override.unwrap_or(*m);
                let in1 = ensure_full_c(&mut tensors, &mut ops, cur, &format!("smxin{li}"))?;
                let out = Tensor::intern(&mut tensors, &format!("sm{li}"), m, *n, 8, Domain::A8);
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::Softmax,
                    in1,
                    out,
                    m,
                    n: *n,
                    shift: 14,
                    in1_bits: 32,
                    out_bits: 8,
                })));
                (out, None)
            }
            LayerSpec::SwiGLU {
                m,
                n,
                weight,
                act: _,
            } => {
                let m = m_override.unwrap_or(*m);
                let a = ensure_a8(&mut tensors, &mut ops, cur, cur_k, &format!("a{li}"))?;
                let k2 = 2 * n;
                let wg = intern_weight(&mut tensors, &format!("wg{li}"), k2, *n);
                let wu = intern_weight(&mut tensors, &format!("wu{li}"), k2, *n);
                let g32 = Tensor::intern(&mut tensors, &format!("g32{li}"), m, *n, 32, Domain::C);
                let u32 = Tensor::intern(&mut tensors, &format!("u32{li}"), m, *n, 32, Domain::C);
                let u8 = Tensor::intern(&mut tensors, &format!("y{li}"), m, *n, 8, Domain::A8);
                // The canonical gate/up calibration (doc §2.2): the gate
                // accumulator rescales into the SiLU Int16 domain by the
                // uop's signed exponent; the up accumulator quantizes to a
                // statistical u8 target rms.
                let gate_a = fp::shift_to_silu(k2, *weight);
                let up_shift =
                    fp::shift_to_bits_stat(k2, fp::STAT_ACT_RMS, *weight, fp::STAT_TARGET_U8);
                ops.push(PrimOp::MatMul(MatMul {
                    a,
                    b: wg,
                    c: g32,
                    m,
                    n: *n,
                    k: k2,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: *weight,
                    zero_acc: true,
                }));
                // In-place SiLU on the Int32-in-C gate region: the lane's
                // input rescale (the signed exponent in the u8 `shift`
                // field, two's complement) brings the accumulator into the
                // SiLU domain before the LUT.
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::Silu,
                    in1: g32,
                    out: g32,
                    m,
                    n: *n,
                    shift: u32::from(gate_a as u8),
                    in1_bits: 32,
                    out_bits: 32,
                })));
                ops.push(PrimOp::MatMul(MatMul {
                    a,
                    b: wu,
                    c: u32,
                    m,
                    n: *n,
                    k: k2,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: *weight,
                    zero_acc: true,
                }));
                ops.push(PrimOp::Vec(scale_shift_op(u32, u8, m, *n, up_shift)));
                // SwiGLU: the gate (the SiLU output, Int16 domain in the
                // C region) from the src C bank, the up from the dst A bank
                // (u8); the output overwrites u8 in place.
                let swi = vec_op(VecOpSpec {
                    kind: VecKind::SwiGLU,
                    in1: g32,
                    out: u8,
                    m,
                    n: *n,
                    shift: 0,
                    in1_bits: 32,
                    out_bits: 8,
                });
                ops.push(PrimOp::Vec(VecOp {
                    in2: u8,
                    in2_bits: 8,
                    ..swi
                }));
                (u8, None)
            }
            LayerSpec::FusedAttention {
                m,
                d,
                heads,
                weight,
                act: _,
                kv_heads,
                rope_dim,
            } => lower_attention(
                &mut tensors,
                &mut ops,
                li,
                cur,
                cur_k,
                cfg,
                cache_mode,
                AttnLayer {
                    m: m_override.unwrap_or(*m),
                    d: *d,
                    heads: *heads,
                    weight: *weight,
                    kv_heads: *kv_heads,
                    rope_dim: *rope_dim,
                },
            )?,
            LayerSpec::GatedDeltaNet {
                m,
                d,
                heads,
                weight,
                act: _,
            } => lower_gdn(
                &mut tensors,
                &mut ops,
                li,
                cur,
                cur_k,
                graph.seed,
                cache_mode,
                cfg,
                GdnLayer {
                    m: m_override.unwrap_or(*m),
                    d: *d,
                    heads: *heads,
                    weight: *weight,
                },
            )?,
            LayerSpec::Relu2FFN {
                m,
                n,
                k,
                weight,
                act: _,
            } => {
                let m = m_override.unwrap_or(*m);
                let a = ensure_a8(&mut tensors, &mut ops, cur, cur_k, &format!("a{li}"))?;
                let wu = intern_weight(&mut tensors, &format!("wu{li}"), *k, *n);
                let wd = intern_weight(&mut tensors, &format!("wd{li}"), *n, *k);
                let h32 = Tensor::intern(&mut tensors, &format!("h32{li}"), m, *n, 32, Domain::C);
                let h8 = Tensor::intern(&mut tensors, &format!("h8{li}"), m, *n, 8, Domain::A8);
                let h8c = Tensor::intern(&mut tensors, &format!("h8c{li}"), m, *n, 8, Domain::C);
                let h8d = Tensor::intern(&mut tensors, &format!("h8d{li}"), m, *n, 8, Domain::A8);
                let y32 = Tensor::intern(&mut tensors, &format!("y32{li}"), m, *k, 32, Domain::C);
                let y8 = Tensor::intern(&mut tensors, &format!("y8{li}"), m, *k, 8, Domain::A8);
                // H = X·W_up (m×n×k), quantized to Int8...
                ops.push(PrimOp::MatMul(MatMul {
                    a,
                    b: wu,
                    c: h32,
                    m,
                    n: *n,
                    k: *k,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: *weight,
                    zero_acc: true,
                }));
                ops.push(PrimOp::Vec(scale_shift_op(
                    h32,
                    h8,
                    m,
                    *n,
                    fp::shift_to_bits(*k, 8),
                )));
                // ...moved to the C bank (Int8-in-C) and squared in place:
                // relu2 clamps x² >> 7 back to the Int8 range (shift 7:
                // 127² = 16129 < 2^14).
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::Extend,
                    in1: h8,
                    out: h8c,
                    m,
                    n: *n,
                    shift: 0,
                    in1_bits: 8,
                    out_bits: 8,
                })));
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::Relu2,
                    in1: h8c,
                    out: h8c,
                    m,
                    n: *n,
                    shift: 7,
                    in1_bits: 8,
                    out_bits: 8,
                })));
                // Y = H·W_down (m×k×n), quantized to the Int8 output.
                ops.push(PrimOp::Vec(scale_shift_op(h8c, h8d, m, *n, 0)));
                ops.push(PrimOp::MatMul(MatMul {
                    a: h8d,
                    b: wd,
                    c: y32,
                    m,
                    n: *k,
                    k: *n,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: *weight,
                    zero_acc: true,
                }));
                ops.push(PrimOp::Vec(scale_shift_op(
                    y32,
                    y8,
                    m,
                    *k,
                    fp::shift_to_bits(*n, 8),
                )));
                (y8, Some(*n))
            }
            LayerSpec::BitNetFFN {
                m,
                d,
                ffn,
                weight,
                act: _,
                sub_norm,
            } => {
                let m = m_override.unwrap_or(*m);
                let a = ensure_a8(&mut tensors, &mut ops, cur, cur_k, &format!("a{li}"))?;
                let wg = intern_weight(&mut tensors, &format!("wg{li}"), *d, *ffn);
                let wu = intern_weight(&mut tensors, &format!("wu{li}"), *d, *ffn);
                let wd = intern_weight(&mut tensors, &format!("wd{li}"), *ffn, *d);
                let g32 = Tensor::intern(&mut tensors, &format!("g32{li}"), m, *ffn, 32, Domain::C);
                let up32 =
                    Tensor::intern(&mut tensors, &format!("u32{li}"), m, *ffn, 32, Domain::C);
                // The SwiGLU product (the hidden), quantized to Int8 in A.
                let h8 = Tensor::intern(&mut tensors, &format!("h8{li}"), m, *ffn, 8, Domain::A8);
                let y32 = Tensor::intern(&mut tensors, &format!("y32{li}"), m, *d, 32, Domain::C);
                let y8 = Tensor::intern(&mut tensors, &format!("y8{li}"), m, *d, 8, Domain::A8);
                // The canonical gate/up/down calibration (doc §2.2): the
                // gate accumulator rescales into the SiLU Int16 domain by
                // the uop's signed exponent; the up accumulator quantizes
                // to a statistical u8 target rms; the down accumulator (the
                // hidden's rms, sub-norm path included) quantizes to a
                // statistical y8 target rms.
                let gate_a = fp::shift_to_silu(*d, *weight);
                let up_shift =
                    fp::shift_to_bits_stat(*d, fp::STAT_ACT_RMS, *weight, fp::STAT_TARGET_U8);
                let hidden_rms = if *sub_norm {
                    fp::SUBNORM_HIDDEN_RMS
                } else {
                    fp::RAW_HIDDEN_RMS
                };
                let down_shift =
                    fp::shift_to_bits_stat(*ffn, hidden_rms, *weight, fp::STAT_TARGET_Y8);
                // The gate/up chain is the SwiGLU layer's 5 ops: G32 = A·Wg,
                // SiLU in place (the lane's input rescale brings the
                // accumulator into the SiLU domain), U32 = A·Wu, quantize,
                // SwiGLU(g32, h8) overwriting h8.
                ops.push(PrimOp::MatMul(MatMul {
                    a,
                    b: wg,
                    c: g32,
                    m,
                    n: *ffn,
                    k: *d,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: *weight,
                    zero_acc: true,
                }));
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::Silu,
                    in1: g32,
                    out: g32,
                    m,
                    n: *ffn,
                    shift: u32::from(gate_a as u8),
                    in1_bits: 32,
                    out_bits: 32,
                })));
                ops.push(PrimOp::MatMul(MatMul {
                    a,
                    b: wu,
                    c: up32,
                    m,
                    n: *ffn,
                    k: *d,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: *weight,
                    zero_acc: true,
                }));
                ops.push(PrimOp::Vec(scale_shift_op(up32, h8, m, *ffn, up_shift)));
                // SwiGLU: the gate (the SiLU output, Int16 domain in the
                // C region) from the src C bank, the up from the dst A bank
                // (h8); the output overwrites h8 in place.
                let swi = vec_op(VecOpSpec {
                    kind: VecKind::SwiGLU,
                    in1: g32,
                    out: h8,
                    m,
                    n: *ffn,
                    shift: 0,
                    in1_bits: 32,
                    out_bits: 8,
                });
                ops.push(PrimOp::Vec(VecOp {
                    in2: h8,
                    in2_bits: 8,
                    ..swi
                }));
                // The optional ffn_sub_norm between the hidden and the down
                // projection: RMS norm + the learned per-channel scale (the
                // `1 x ffn` raw-Int8 Conv1D(K=1) weight `ws{li}`) in place on
                // an Int8-in-C region, then back to the A bank for the down
                // matmul.
                let down_in = if *sub_norm {
                    let h8c =
                        Tensor::intern(&mut tensors, &format!("h8c{li}"), m, *ffn, 8, Domain::C);
                    ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                        kind: VecKind::Extend,
                        in1: h8,
                        out: h8c,
                        m,
                        n: *ffn,
                        shift: 0,
                        in1_bits: 8,
                        out_bits: 8,
                    })));
                    ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                        kind: VecKind::RmsNorm,
                        in1: h8c,
                        out: h8c,
                        m,
                        n: *ffn,
                        shift: 0,
                        in1_bits: 8,
                        out_bits: 8,
                    })));
                    let ws = intern_weight(&mut tensors, &format!("ws{li}"), 1, *ffn);
                    ops.push(PrimOp::Vec(VecOp {
                        kind: VecKind::Conv1D,
                        in1: h8c,
                        in2: ws,
                        out: h8c,
                        m,
                        n: *ffn,
                        off1: 0,
                        off2: 0,
                        off_out: 0,
                        shift: 1, // K = 1: a pure per-column scale
                        in1_bits: 8,
                        in2_bits: 8,
                        out_bits: 8,
                        pos: 0,
                        kv_mask: false,
                    }));
                    let h8d =
                        Tensor::intern(&mut tensors, &format!("h8d{li}"), m, *ffn, 8, Domain::A8);
                    ops.push(PrimOp::Vec(scale_shift_op(h8c, h8d, m, *ffn, 0)));
                    h8d
                } else {
                    h8
                };
                // Y = down_in·W_down (m×d×ffn), quantized to the Int8 output.
                ops.push(PrimOp::MatMul(MatMul {
                    a: down_in,
                    b: wd,
                    c: y32,
                    m,
                    n: *d,
                    k: *ffn,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: *weight,
                    zero_acc: true,
                }));
                ops.push(PrimOp::Vec(scale_shift_op(y32, y8, m, *d, down_shift)));
                (y8, Some(*ffn))
            }
            LayerSpec::RoPE {
                m,
                d,
                heads,
                rope_dim,
                pos_offset,
            } => {
                let m = m_override.unwrap_or(*m);
                let a = ensure_a8(&mut tensors, &mut ops, cur, cur_k, &format!("ax{li}"))?;
                let d_h = *d / *heads;
                // One head loop over the shared (m, d) A8 tensor: a
                // column stream (`col_advance = d_h`) steps the body's
                // (m, d_h) in-place RoPE across the heads' column blocks,
                // so the layer's uop count is O(1) in the head count (one
                // 3-uop body + 2 frame uops, regardless of `heads`). The
                // column offset rides the frame stepping (`off1 = off_out =
                // 0` — the body runs at the iteration-0 column 0 and the
                // frame adds `iter · d_h`); the rotation position is
                // `row + pos_offset` (the pipe adds the row index), which
                // is iteration-invariant across heads.
                ops.push(PrimOp::Loop {
                    count: *heads,
                    streams: vec![StreamSpec {
                        tensor: a,
                        row_advance: 0,
                        col_advance: d_h,
                    }],
                    weight_off_step: 0,
                    body: vec![PrimOp::Vec(VecOp {
                        kind: VecKind::RoPE,
                        in1: a,
                        in2: a,
                        out: a,
                        m,
                        n: d_h,
                        off1: 0,
                        off2: *rope_dim,
                        off_out: 0,
                        shift: 0,
                        in1_bits: 8,
                        in2_bits: 8,
                        out_bits: 8,
                        pos: *pos_offset,
                        kv_mask: false,
                    })],
                });
                (a, None)
            }
            LayerSpec::ResidualSave { slot } => {
                // The saved activation is `cur`, pinned to the A-bank
                // domain (a shift-0 move when it is already Int8-in-C, a
                // quantizing ScaleShift when it is Int32). Liveness is the
                // scheduler's job (lazy A-stores keep the region alive).
                let saved = ensure_a8(&mut tensors, &mut ops, cur, cur_k, &format!("rs{li}"))?;
                if slots.insert(*slot, saved).is_some() {
                    bail!(
                        "model `{}`: residual slot {slot} saved twice (layer {li})",
                        graph.name
                    );
                }
                (saved, None)
            }
            LayerSpec::ResidualAdd { slot } => {
                let saved = slots.remove(slot).ok_or_else(|| {
                    anyhow::anyhow!(
                        "model `{}`: ResidualAdd of unsaved slot {slot} (layer {li})",
                        graph.name
                    )
                })?;
                let cur_a = ensure_a8(&mut tensors, &mut ops, cur, cur_k, &format!("ra{li}"))?;
                let t = &tensors[cur_a as usize];
                ops.push(PrimOp::Vec(VecOp {
                    kind: VecKind::Add,
                    in1: saved,
                    in2: cur_a,
                    out: cur_a,
                    m: t.rows,
                    n: t.cols,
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
                (cur_a, None)
            }
        };
        cur = next;
        cur_k = next_k;
    }

    if let Some((slot, t)) = slots.first_key_value() {
        bail!(
            "model `{}`: residual slot {slot} was saved but never added (tensor {t})",
            graph.name
        );
    }
    Ok((tensors, ops, cur))
}

/// Lower one model graph to a **cached** `Program`: a `prefill` subroutine
/// (the prompt, `m = prefill_len`, compute-bound) and a `decode` subroutine
/// (one autoregressive step, `m = 1`, memory-bound) over **one shared tensor
/// table**, so the two subroutines reference the same weight ids (the
/// weight-seed invariant) and the same persistent KV-cache / GDN-state
/// regions (doc §5.1). When the graph sets `max_seq_len`, every
/// `FusedAttention` gets a KV cache and every `GatedDeltaNet` a persistent
/// state automatically (Decision 9 — no per-layer opt-in).
///
/// The harness enters `prefill` once at `pos_offset = 0`, then `decode` once
/// per step at the step's `pos_offset` (`prefill_len`, `prefill_len + 1`,
/// ...), all against one `ext` image whose persistent front block carries the
/// cache across the runs.
///
/// # Geometry
///
/// - `max_seq <= pe_cols`: the decode softmax is single-block (the `FLAG_KV_MASK`
///   bound is uop-local, exact only when the row window starts at global column
///   0); a wider context needs the deferred `FLAG_LOOP_KV_TILES` loop-bounding.
/// - `prefill_len <= min(pe_rows, pe_cols)`: the prefill rides the
///   single-block fast path (the flash + KV-cache combination is not lowered
///   yet — `lower_attention` bails with a clear message).
/// - `1 <= prefill_len <= max_seq`.
pub fn lower_cached(
    graph: &ModelGraph,
    cfg: &HwConfig,
    prefill_len: u32,
    max_seq: u32,
) -> Result<Program> {
    check_rope_base(graph, cfg)?;
    let (m_in, k_in) = graph.input_shape();
    if m_in == 0 || k_in == 0 {
        bail!("model `{}` has an empty input shape", graph.name);
    }
    if max_seq == 0 || max_seq > cfg.pe_cols {
        bail!(
            "model `{}`: cached decode needs max_seq_len in 1..=pe_cols ({}) — got {max_seq}; \
             a wider context needs the deferred FLAG_LOOP_KV_TILES loop-bounding",
            graph.name,
            cfg.pe_cols
        );
    }
    let fast = cfg.pe_rows.min(cfg.pe_cols);
    if prefill_len == 0 || prefill_len > fast {
        bail!(
            "model `{}`: cached prefill needs prefill_len in 1..={} (the single-block \
             attention fast path) — got {prefill_len}; the flash + KV-cache combination \
             is not lowered yet",
            graph.name,
            fast,
        );
    }
    if prefill_len > max_seq {
        bail!(
            "model `{}`: prefill_len ({prefill_len}) exceeds max_seq_len ({max_seq})",
            graph.name
        );
    }

    // The prefill pass over a fresh table; the decode pass interns into the
    // table the prefill pass returned (the shared weights / caches / states).
    let mut tensors: Vec<Tensor> = Vec::new();
    let prefill_input = Tensor::intern(&mut tensors, "x_prefill", prefill_len, k_in, 8, Domain::A8);
    let (mut tensors, prefill_ops, prefill_out) = lower_layer_sequence(
        tensors,
        Vec::new(),
        graph,
        cfg,
        Some(prefill_len),
        CacheMode::Prefill { max_seq },
        prefill_input,
    )?;
    let decode_input = Tensor::intern(&mut tensors, "x_decode", 1, k_in, 8, Domain::A8);
    let (tensors, decode_ops, decode_out) = lower_layer_sequence(
        tensors,
        Vec::new(),
        graph,
        cfg,
        Some(1),
        CacheMode::Decode { max_seq },
        decode_input,
    )?;
    if prefill_ops.is_empty() && decode_ops.is_empty() {
        bail!("model `{}` lowered to an empty program", graph.name);
    }
    Ok(Program {
        model: graph.name.clone(),
        seed: graph.seed,
        rope_freq_base: graph.rope_freq_base,
        tensors,
        subroutines: vec![
            Subroutine {
                name: "prefill".into(),
                ops: prefill_ops,
                input: prefill_input,
                output: prefill_out,
            },
            Subroutine {
                name: "decode".into(),
                ops: decode_ops,
                input: decode_input,
                output: decode_out,
            },
        ],
    })
}

/// Dispatch the lowering for a graph: the single-pass [`lower`] when the graph
/// declares no `max_seq_len`, the cached [`lower_cached`] (prefill + decode)
/// when it does (Decision 7). `prefill_len` is the graph's inherent `m`
/// (`input_shape().0`): a `.toml` model's own `m`, or a `.gguf` model's
/// `--seq-len`-stamped `m`. The dispatch is a pure function of `(graph, cfg)`,
/// so the bundle's load-time recomputation derives the same program the
/// compile-time path lowered.
pub fn lower_dispatch(graph: &ModelGraph, cfg: &HwConfig) -> Result<Program> {
    match graph.max_seq_len {
        None => lower(graph, cfg),
        Some(max_seq) => {
            let prefill_len = graph.input_shape().0;
            lower_cached(graph, cfg, prefill_len, max_seq)
        }
    }
}

// ---- domain-insertion helpers -------------------------------------------

/// A one-input vec op with an explicit `out` tensor. `in2`, the offsets,
/// and `in2_bits` take the defaults (`NO_TENSOR`, 0, 0).
struct VecOpSpec {
    kind: VecKind,
    in1: u32,
    out: u32,
    m: u32,
    n: u32,
    shift: u32,
    in1_bits: u32,
    out_bits: u32,
}

fn vec_op(s: VecOpSpec) -> VecOp {
    VecOp {
        kind: s.kind,
        in1: s.in1,
        in2: NO_TENSOR,
        out: s.out,
        m: s.m,
        n: s.n,
        off1: 0,
        off2: 0,
        off_out: 0,
        shift: s.shift as u8,
        in1_bits: s.in1_bits,
        in2_bits: 0,
        out_bits: s.out_bits,
        pos: 0,
        kv_mask: false,
    }
}

fn scale_shift_op(in1: u32, out: u32, m: u32, n: u32, shift: u32) -> VecOp {
    vec_op(VecOpSpec {
        kind: VecKind::ScaleShift,
        in1,
        out,
        m,
        n,
        shift,
        in1_bits: 32,
        out_bits: 8,
    })
}

/// In-place RoPE over one head's (m, d_h) A8 region at column `off` of
/// its tensor: `off2` carries `rope_dim`, `pos` the position offset (the
/// flash path's per-tile Q/K projections carry the tile's row/position
/// base; the fast path carries 0).
fn rope_op(t: u32, m: u32, d_h: u32, rope_dim: u32, off: u32, pos: u32) -> VecOp {
    VecOp {
        kind: VecKind::RoPE,
        in1: t,
        in2: t,
        out: t,
        m,
        n: d_h,
        off1: off,
        off2: rope_dim,
        off_out: off,
        shift: 0,
        in1_bits: 8,
        in2_bits: 8,
        out_bits: 8,
        pos,
        kv_mask: false,
    }
}

/// `cur` must be an Int8 A-bank tensor (matmul A operand / SwiGLU input /
/// attention X). Insert `ScaleShift` (quantize) when `cur` is a C region;
/// A8 producers pass through.
fn ensure_a8(
    tensors: &mut Vec<Tensor>,
    ops: &mut Vec<PrimOp>,
    cur: u32,
    cur_k: Option<u32>,
    tag: &str,
) -> Result<u32> {
    let t = &tensors[cur as usize];
    let (rows, cols, bits) = (t.rows, t.cols, t.bits);
    match (t.domain, bits) {
        (Domain::A8, _) => Ok(cur),
        (Domain::C, 32) => {
            let k = cur_k.ok_or_else(|| {
                anyhow::anyhow!("tensor `{tag}`: Int32 C region without a matmul producer")
            })?;
            let a8 = Tensor::intern(tensors, tag, rows, cols, 8, Domain::A8);
            ops.push(PrimOp::Vec(scale_shift_op(
                cur,
                a8,
                rows,
                cols,
                fp::shift_to_bits(k, 8),
            )));
            Ok(a8)
        }
        (Domain::C, 8) => {
            // Int8-in-C region: a shift-0 ScaleShift is the Int8 clamp, the
            // identity for in-range values (moves the value to the A bank).
            let a8 = Tensor::intern(tensors, tag, rows, cols, 8, Domain::A8);
            ops.push(PrimOp::Vec(scale_shift_op(cur, a8, rows, cols, 0)));
            Ok(a8)
        }
        (Domain::W, _) => bail!("tensor `{tag}`: weight tensors cannot feed a compute op"),
        (Domain::C, b) => bail!("tensor `{tag}`: unexpected C width {b} bits feeding a compute op"),
    }
}

/// `cur` must be an Int8-in-C region (RmsNorm/L2Norm read the Int8 value of
/// the C word). Insert `Extend` (A8 producers) or `ScaleShift` + `Extend`
/// (Int32 C producers); Int8-in-C passes through.
fn ensure_int8_c(
    tensors: &mut Vec<Tensor>,
    ops: &mut Vec<PrimOp>,
    cur: u32,
    cur_k: Option<u32>,
    tag: &str,
) -> Result<u32> {
    let t = &tensors[cur as usize];
    let (rows, cols, bits) = (t.rows, t.cols, t.bits);
    match (t.domain, bits) {
        (Domain::C, 8) => Ok(cur),
        (Domain::A8, _) => {
            let c = Tensor::intern(tensors, tag, rows, cols, 8, Domain::C);
            ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                kind: VecKind::Extend,
                in1: cur,
                out: c,
                m: rows,
                n: cols,
                shift: 0,
                in1_bits: 8,
                out_bits: 8,
            })));
            Ok(c)
        }
        (Domain::C, 32) => {
            let k = cur_k.ok_or_else(|| {
                anyhow::anyhow!("tensor `{tag}`: Int32 C region without a matmul producer")
            })?;
            let a8 = Tensor::intern(tensors, &format!("{tag}_q"), rows, cols, 8, Domain::A8);
            ops.push(PrimOp::Vec(scale_shift_op(
                cur,
                a8,
                rows,
                cols,
                fp::shift_to_bits(k, 8),
            )));
            let c = Tensor::intern(tensors, tag, rows, cols, 8, Domain::C);
            ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                kind: VecKind::Extend,
                in1: a8,
                out: c,
                m: rows,
                n: cols,
                shift: 0,
                in1_bits: 8,
                out_bits: 8,
            })));
            Ok(c)
        }
        (Domain::W, _) => bail!("tensor `{tag}`: weight tensors cannot feed a compute op"),
        (Domain::C, b) => {
            bail!(
                "tensor `{tag}`: RmsNorm/L2Norm needs an Int8-in-C region, got a {b}-bit C region"
            )
        }
    }
}

/// `cur` must be a full-width C region (Softmax reads the Int32 row). C
/// producers (Int32 or Int8-in-C) pass through — the C word holds the true
/// value either way; A8 producers get an `Extend`.
fn ensure_full_c(
    tensors: &mut Vec<Tensor>,
    ops: &mut Vec<PrimOp>,
    cur: u32,
    tag: &str,
) -> Result<u32> {
    let t = &tensors[cur as usize];
    let (rows, cols, bits) = (t.rows, t.cols, t.bits);
    match t.domain {
        Domain::C => Ok(cur),
        Domain::A8 => {
            let c = Tensor::intern(tensors, tag, rows, cols, bits, Domain::C);
            ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                kind: VecKind::Extend,
                in1: cur,
                out: c,
                m: rows,
                n: cols,
                shift: 0,
                in1_bits: bits,
                out_bits: bits,
            })));
            Ok(c)
        }
        Domain::W => bail!("tensor `{tag}`: weight tensors cannot feed a compute op"),
    }
}

// ---- attention ------------------------------------------------------------

/// The canonical attention shift triple (doc §2.2), shared by every
/// attention lowering form (the flash paths receive the triple as
/// parameters):
///
/// - `qkv_shift`: the Q/K/V projections quantize to a statistical Int8
///   target rms ([`fp::shift_to_bits_stat`] — the precision-aware
///   calibration; the worst-case [`fp::shift_to_bits`] over-shifts a k-deep
///   accumulator by ~an order of magnitude and lands Q8/K8 at rms 0.7-5,
///   starving the softmax into a uniform row);
/// - `smx_shift`: the temperature formula ([`fp::smx_shift`]) — under the
///   structural convention the lowering passes the convention's scales
///   (1.0: scale-1 integers, the qkv calibration equalizing the Q8/K8/V8
///   rms), which collapses the formula to its sharpness-floor clamp at
///   every supported head dimension. The per-tensor true scales ride the
///   extraction-time scale plumbing (the lowering sees no tensor data);
/// - `o_shift`: the O accumulator quantizes to the residual-add domain by
///   the peak-regime estimate ([`fp::O_PEAK_ACC_RMS`] — the row-max P8 =
///   127 clamp ceiling times the qkv-calibrated V8 rms; depth-independent,
///   so decode's `k = max_seq` O matmul shares it).
pub(crate) fn attention_shifts(d: u32, d_h: u32, weight: Precision) -> (u32, u32, u32) {
    (
        fp::shift_to_bits_stat(d, fp::STAT_ACT_RMS, weight, fp::STAT_TARGET_QKV),
        fp::smx_shift(d_h, 1.0, 1.0),
        fp::shift_to_bits_acc(fp::O_PEAK_ACC_RMS, fp::STAT_TARGET_Y8),
    )
}

/// FusedAttention{m,d,heads,kv_heads?,rope_dim?} -> per-head weight-
/// sliced projections (doc §5.1). Pass A per head (no live Y): Q, K (+
/// K^T re-pack chain), V, S, Softmax, O. With GQA (`kv_heads < heads`)
/// the K/V projections run once per KV group `kv_h = h / (heads/kv_heads)`
/// (at the group's first head) and are shared by the group's `g` query
/// heads; without GQA this is exactly the per-head sequence. With RoPE
/// (`rope_dim` set), each Q8_h and each group's K8 is rotated in place
/// right after its quantization (position = row, offset 0). Pass B per
/// head: `Y += O8_h·Wo[:,h]` into one shared C tensor (m, d, k=d_h) —
/// 3D-tiled; when d > pe_cols the scheduler C-load/C-store-strips the
/// running sum between heads. Final `ScaleShift` quantizes Y to the A8
/// output (strip-scheduled when wide).
/// The FusedAttention layer fields (bundled so `lower_attention` stays
/// under the argument limit).
struct AttnLayer {
    m: u32,
    d: u32,
    heads: u32,
    weight: Precision,
    kv_heads: Option<u32>,
    rope_dim: Option<u32>,
}

#[allow(clippy::too_many_arguments)] // tensors/ops/li/x/cur_k/cfg/cache_mode/attn
fn lower_attention(
    tensors: &mut Vec<Tensor>,
    ops: &mut Vec<PrimOp>,
    li: usize,
    x: u32,
    cur_k: Option<u32>,
    cfg: &HwConfig,
    cache_mode: CacheMode,
    attn: AttnLayer,
) -> Result<(u32, Option<u32>)> {
    let AttnLayer {
        m,
        d,
        heads,
        weight,
        kv_heads,
        rope_dim,
    } = attn;
    if d % heads != 0 {
        bail!("FusedAttention: d={d} must be divisible by heads={heads}");
    }
    let x = ensure_a8(tensors, ops, x, cur_k, &format!("ax{li}"))?;
    let d_h = d / heads;
    let kv_heads = kv_heads.unwrap_or(heads);
    let g = heads / kv_heads; // query heads per KV group
    let kv_d = kv_heads * d_h;
    let wq = intern_weight(tensors, &format!("wq{li}"), d, d);
    let wk = intern_weight(tensors, &format!("wk{li}"), d, kv_d);
    let wv = intern_weight(tensors, &format!("wv{li}"), d, kv_d);
    let wo = intern_weight(tensors, &format!("wo{li}"), d, d);
    let y = Tensor::intern(tensors, &format!("y{li}"), m, d, 32, Domain::C);
    let (qkv_shift, smx_shift, o_shift) = attention_shifts(d, d_h, weight);

    // Per-head tensor table (ids captured for pass B).
    let mut o8_by_head: Vec<u32> = Vec::new();
    if let CacheMode::Decode { max_seq } = cache_mode {
        // The looped decode (plan Phase 6c) vs the unrolled per-head op
        // list: [`lower_attention_head_loops`] rolls the same A1 (group) /
        // A2 (head-in-group) / pass-B nesting as the looped prefill — the
        // cache window (kc/vc) and the K^T re-pack (ktr8) ride A1 as
        // READ-ONLY streams, the per-head chain carries the masked
        // Softmax — O(1) ops per layer regardless of `heads`/`kv_heads`
        // (the uop-ROM invariant). The gate (all forced by the single
        // per-frame delta and the weight regions' pitch shared across the
        // two cached subroutines):
        // - `max_seq % g == 0` — the head-block pitch P = max_seq/g
        //   integral;
        // - `max_seq >= g * d` — the weight-pitch floor `P·d_h >= d·d_h`
        //   (the wq/wo block pitch must EQUAL the frame delta AND cover the
        //   natural packed block — no ISA escape: the aux step is
        //   store-only);
        // - `d_h % beat == 0` / `max_seq % beat == 0` — the stream regions'
        //   strides beat-aligned (cols == stride: the frame step
        //   `ra·stride` and the golden's row base `ra·cols` agree);
        // - the depth floors: the kc A-load / p8 rows + the projections'
        //   operands (a_depth), the O mm's `k = max_seq` single k-tile
        //   (w_depth), the Transpose's C depth + the S width (c_depth /
        //   pe_cols);
        // - the RoPE single-strip: `rd <= d_h` and `d_h <= pe_rows`.
        // A miss keeps the unrolled form below (Decision 3 fallback).
        let beat = cfg.dma_bus_bits / 8;
        let looped = max_seq % g == 0
            && max_seq >= g * d
            && d_h % beat == 0
            && max_seq % beat == 0
            && d <= cfg.pe_cols
            && max_seq <= cfg.pe_cols
            && d <= cfg
                .pe_rows
                .min(cfg.a_slice_depth())
                .min(cfg.w_slice_depth())
            && d_h
                <= cfg
                    .pe_rows
                    .min(cfg.a_slice_depth())
                    .min(cfg.w_slice_depth())
            && d_h <= cfg.c_slice_depth()
            && max_seq
                <= cfg
                    .a_slice_depth()
                    .min(cfg.w_slice_depth())
                    .min(cfg.c_slice_depth())
            && rope_dim.is_none_or(|rd| rd <= d_h && d_h <= cfg.pe_rows);
        if looped {
            return lower_attention_head_loops(
                tensors, ops, li, x, cur_k, weight, m, d, heads, kv_heads, rope_dim, cache_mode,
            );
        }
        // Autoregressive decode (m == 1): the new token attends over the
        // persistent KV cache. The per-KV-group caches (kc/vc) were created
        // by the prefill pass ([`intern_persistent`] finds them); the new
        // token's rotated K / V are written at cache row `pos_offset` (the
        // runtime port, via `FLAG_KV_POS`), then the K^T re-pack chain reads
        // the whole cache back (its `Extend` A-loads the persistent region).
        // The softmax carries `FLAG_KV_MASK` — columns >= pos_offset + 1 (the
        // unpopulated cache tail) drop out; the bound is exact because the
        // decode row window starts at global column 0 (single-block, so
        // `lower_cached` validates `max_seq <= pe_cols`). The O accumulator's
        // shift is the depth-independent peak estimate (the row-max P8 = 127
        // dominates regardless of the unpopulated column count), so the
        // decode shares the fast path's `o_shift`.
        let mut ktr8_by_group: Vec<u32> = Vec::new();
        let mut vc_by_group: Vec<u32> = Vec::new();
        for h in 0..heads {
            let tag = format!("{li}_{h}");
            let kv_h = h / g;
            let q32 = Tensor::intern(tensors, &format!("q32{tag}"), 1, d_h, 32, Domain::C);
            let q8 = Tensor::intern(tensors, &format!("q8{tag}"), 1, d_h, 8, Domain::A8);
            let s = Tensor::intern(tensors, &format!("s{tag}"), 1, max_seq, 32, Domain::C);
            let p8 = Tensor::intern(tensors, &format!("p8{tag}"), 1, max_seq, 8, Domain::A8);
            let o32 = Tensor::intern(tensors, &format!("o32{tag}"), 1, d_h, 32, Domain::C);
            let o8 = Tensor::intern(tensors, &format!("o8{tag}"), 1, d_h, 8, Domain::A8);

            // Q_h = X·Wq[:,h]  (1, d_h, k=d; b is head h's Wq block).
            ops.push(PrimOp::MatMul(MatMul {
                a: x,
                b: wq,
                c: q32,
                m: 1,
                n: d_h,
                k: d,
                a_off: 0,
                b_off: h * d_h,
                c_off: 0,
                weight,
                zero_acc: true,
            }));
            ops.push(PrimOp::Vec(scale_shift_op(q32, q8, 1, d_h, qkv_shift)));
            if let Some(rd) = rope_dim {
                // pos = 0: the runtime pos_offset port supplies the position
                // (the cache's K rows carry their own baked-in positions).
                ops.push(PrimOp::Vec(rope_op(q8, 1, d_h, rd, 0, 0)));
            }

            // The group's K/V, projected once at the group's first head.
            if h % g == 0 {
                let gtag = format!("{li}_{kv_h}");
                let k32 = Tensor::intern(tensors, &format!("k32{gtag}"), 1, d_h, 32, Domain::C);
                let k8 = Tensor::intern(tensors, &format!("k8{gtag}"), 1, d_h, 8, Domain::A8);
                let v32 = Tensor::intern(tensors, &format!("v32{gtag}"), 1, d_h, 32, Domain::C);
                let v8 = Tensor::intern(tensors, &format!("v8{gtag}"), 1, d_h, 8, Domain::A8);
                ops.push(PrimOp::MatMul(MatMul {
                    a: x,
                    b: wk,
                    c: k32,
                    m: 1,
                    n: d_h,
                    k: d,
                    a_off: 0,
                    b_off: kv_h * d_h,
                    c_off: 0,
                    weight,
                    zero_acc: true,
                }));
                ops.push(PrimOp::Vec(scale_shift_op(k32, k8, 1, d_h, qkv_shift)));
                if let Some(rd) = rope_dim {
                    ops.push(PrimOp::Vec(rope_op(k8, 1, d_h, rd, 0, 0)));
                }
                // The new token's rotated K lands at the STACKED cache's
                // group-t window (rows t*max_seq..), row pos_offset. The
                // write rides k8's bank tenant, so it must happen before the
                // V projection's row-0 A-load (which would evict k8).
                let kc = intern_persistent(tensors, &format!("kc{li}"), kv_heads * max_seq, d_h);
                ops.push(PrimOp::CacheWrite(CacheWrite {
                    src: k8,
                    dst: kc,
                    m: 1,
                    row_off: kv_h * max_seq,
                    iter_step: 0,
                    kv_pos: true,
                }));
                ops.push(PrimOp::MatMul(MatMul {
                    a: x,
                    b: wv,
                    c: v32,
                    m: 1,
                    n: d_h,
                    k: d,
                    a_off: 0,
                    b_off: kv_h * d_h,
                    c_off: 0,
                    weight,
                    zero_acc: true,
                }));
                ops.push(PrimOp::Vec(scale_shift_op(v32, v8, 1, d_h, qkv_shift)));
                // The new token's V lands at the STACKED cache's group-t
                // window, row pos_offset.
                let vc = intern_persistent(tensors, &format!("vc{li}"), kv_heads * max_seq, d_h);
                ops.push(PrimOp::CacheWrite(CacheWrite {
                    src: v8,
                    dst: vc,
                    m: 1,
                    row_off: kv_h * max_seq,
                    iter_step: 0,
                    kv_pos: true,
                }));
                // K^T re-pack chain over the cache: the Extend A-loads the
                // group's row window of kc (the persistent region, the new
                // row included — `pos` carries the window the scheduler folds
                // into the A-load's off-chip address) and the chain produces
                // ktr8 (d_h, max_seq) for S's B re-pack.
                let k8c =
                    Tensor::intern(tensors, &format!("k8c{gtag}"), max_seq, d_h, 8, Domain::C);
                let ktr =
                    Tensor::intern(tensors, &format!("ktr{gtag}"), d_h, max_seq, 8, Domain::C);
                let ktr8 =
                    Tensor::intern(tensors, &format!("ktr8{gtag}"), d_h, max_seq, 8, Domain::A8);
                ops.push(PrimOp::Vec(VecOp {
                    kind: VecKind::Extend,
                    in1: kc,
                    in2: NO_TENSOR,
                    out: k8c,
                    m: max_seq,
                    n: d_h,
                    off1: 0,
                    off2: 0,
                    off_out: 0,
                    shift: 0,
                    in1_bits: 8,
                    in2_bits: 0,
                    out_bits: 8,
                    pos: kv_h * max_seq,
                    kv_mask: false,
                }));
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::Transpose,
                    in1: k8c,
                    out: ktr,
                    m: max_seq,
                    n: d_h,
                    shift: 0,
                    in1_bits: 8,
                    out_bits: 8,
                })));
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::ScaleShift,
                    in1: ktr,
                    out: ktr8,
                    m: d_h,
                    n: max_seq,
                    shift: 0,
                    in1_bits: 8,
                    out_bits: 8,
                })));
                ktr8_by_group.push(ktr8);
                vc_by_group.push(vc);
            }
            let ktr8 = ktr8_by_group[kv_h as usize];
            let vc = vc_by_group[kv_h as usize];

            // S_h = Q8_h·K_cache^T  (1, max_seq, k=d_h; B is the A->W re-pack
            // of the group's ktr8).
            ops.push(PrimOp::MatMul(MatMul {
                a: q8,
                b: ktr8,
                c: s,
                m: 1,
                n: max_seq,
                k: d_h,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight,
                zero_acc: true,
            }));
            // Softmax with the KV mask: the unpopulated cache tail
            // (columns >= pos_offset + 1) drops out (FLAG_KV_MASK).
            ops.push(PrimOp::Vec(VecOp {
                kind: VecKind::Softmax,
                in1: s,
                in2: NO_TENSOR,
                out: p8,
                m: 1,
                n: max_seq,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: smx_shift as u8,
                in1_bits: 32,
                in2_bits: 0,
                out_bits: 8,
                pos: 0,
                kv_mask: true,
            }));
            // O_h = P8_h·V_cache  (1, d_h, k=max_seq; B is the A->W re-pack of
            // the group's row window of the STACKED V cache — `b_off` carries
            // the window the scheduler folds into the re-pack W-load's base
            // address; the masked P8 tail contributes 0).
            ops.push(PrimOp::MatMul(MatMul {
                a: p8,
                b: vc,
                c: o32,
                m: 1,
                n: d_h,
                k: max_seq,
                a_off: 0,
                b_off: kv_h * max_seq,
                c_off: 0,
                weight,
                zero_acc: true,
            }));
            ops.push(PrimOp::Vec(scale_shift_op(o32, o8, 1, d_h, o_shift)));
            o8_by_head.push(o8);
        }
    } else if attention_fast_path(m, cfg) {
        // The head-loop fast path (plan Phase 6a/6b) vs the unrolled per-head
        // op list: [`lower_attention_head_loops`] emits O(1) ops per layer
        // regardless of `heads`/`kv_heads` (the uop-ROM invariant), but it
        // needs the packed streams beat-aligned, the ktr8 group pitch
        // integral, and every body matmul single-tile:
        // - `Single` or `Prefill` cache mode (the prefill path's looped
        //   CacheWrite body op, the aux-step store into the stacked cache;
        //   the DECODE path has its own gate above — plan Phase 6c — and a
        //   miss there keeps the unrolled decode with its per-head cache
        //   writes);
        // - `d <= pe_cols` — Loop B's C width (Y, d wide) + the projections'
        //   n-tiles;
        // - `d_h % beat == 0` / `m % beat == 0` — the packed streams'
        //   strides are beat-aligned (cols == stride: the frame step
        //   `ra·stride` and the golden's row base `ra·cols` agree);
        // - the ktr8 group pitch integral: `m | g·R·d_h` for Single
        //   (K_rows = g·R·d_h/m, the A1 frame's one delta is the streams'
        //   common step g·R·d_h); `m | max_seq·d_h` for Prefill (the P
        //   packing's K_rows = max_seq·d_h/m — see below);
        // - every body matmul single-tile: the projections'/S mm's k = d /
        //   d_h and the O mm's k = m are single k-tiles (`k_t`), every M
        //   depth m is a single m-tile (`m_t`);
        // - the RoPE single-strip: rd <= d_h (the op's n) and d_h <=
        //   pe_rows (the rotation pairs index the A row).
        // A miss keeps the unrolled form below — bit-identical to the
        // pre-loop schedules.
        let beat = cfg.dma_bus_bits / 8;
        let r_gate = m.max(d);
        // The cached passes pack the head streams at the shared pitch
        // `P = max_seq / g` (not `max(m, d)`) — the plan's weight block
        // pitch is one number for both cached subroutines, and the decode's
        // A1 delta is forced to `max_seq * d_h` by the stacked cache window
        // (the A1 delta is `g * pitch`). So the prefill gate adds: the
        // divisibility, the weight-pitch floor `P >= d`, the prefill's m-row
        // `o8` blocks fitting P rows, and the ktr8 group pitch integrality
        // at the P packing (`k_rows = max_seq·d_h/m`).
        let (k_num, cached_extra) = match cache_mode {
            CacheMode::Prefill { max_seq } => (
                max_seq * d_h,
                max_seq % g == 0 && max_seq >= g * d && m <= max_seq / g,
            ),
            _ => (g * r_gate * d_h, true),
        };
        let looped = matches!(cache_mode, CacheMode::Single | CacheMode::Prefill { .. })
            && cached_extra
            && d <= cfg.pe_cols
            && d_h % beat == 0
            && m % beat == 0
            && k_num % m == 0
            && d <= cfg
                .pe_rows
                .min(cfg.a_slice_depth())
                .min(cfg.w_slice_depth())
            && d_h
                <= cfg
                    .pe_rows
                    .min(cfg.a_slice_depth())
                    .min(cfg.w_slice_depth())
            && m <= cfg
                .pe_rows
                .min(cfg.a_slice_depth())
                .min(cfg.c_slice_depth())
            && m <= cfg.a_slice_depth().min(cfg.w_slice_depth())
            && rope_dim.is_none_or(|rd| rd <= d_h && d_h <= cfg.pe_rows);
        if looped {
            return lower_attention_head_loops(
                tensors, ops, li, x, cur_k, weight, m, d, heads, kv_heads, rope_dim, cache_mode,
            );
        }
        // Single-block fast path: the whole m×m attention in one pass per
        // head (bit-identical to the pre-flash schedule). Per-KV-group K/V
        // ids (created at the group's first head).
        let mut ktr8_by_group: Vec<u32> = Vec::new();
        let mut v8_by_group: Vec<u32> = Vec::new();
        for h in 0..heads {
            let tag = format!("{li}_{h}");
            let q32 = Tensor::intern(tensors, &format!("q32{tag}"), m, d_h, 32, Domain::C);
            let q8 = Tensor::intern(tensors, &format!("q8{tag}"), m, d_h, 8, Domain::A8);
            let kv_h = h / g;
            let s = Tensor::intern(tensors, &format!("s{tag}"), m, m, 32, Domain::C);
            let p8 = Tensor::intern(tensors, &format!("p8{tag}"), m, m, 8, Domain::A8);
            let o32 = Tensor::intern(tensors, &format!("o32{tag}"), m, d_h, 32, Domain::C);
            let o8 = Tensor::intern(tensors, &format!("o8{tag}"), m, d_h, 8, Domain::A8);

            // Q_h = X·Wq[:,h]  (m, d_h, k=d; b is head h's Wq block)
            ops.push(PrimOp::MatMul(MatMul {
                a: x,
                b: wq,
                c: q32,
                m,
                n: d_h,
                k: d,
                a_off: 0,
                b_off: h * d_h,
                c_off: 0,
                weight,
                zero_acc: true,
            }));
            ops.push(PrimOp::Vec(scale_shift_op(q32, q8, m, d_h, qkv_shift)));
            if let Some(rd) = rope_dim {
                ops.push(PrimOp::Vec(rope_op(q8, m, d_h, rd, 0, 0)));
            }

            // K/V for this head's KV group: projected once per group (at the
            // group's first head) and shared by the group's `g` query heads.
            // KV tensors are tagged by group index; with kv_heads == heads
            // this is the legacy per-head layout (kv_h == h).
            let (ktr8, v8) = if h % g == 0 {
                let gtag = format!("{li}_{kv_h}");
                let k32 = Tensor::intern(tensors, &format!("k32{gtag}"), m, d_h, 32, Domain::C);
                let k8 = Tensor::intern(tensors, &format!("k8{gtag}"), m, d_h, 8, Domain::A8);
                let k8c = Tensor::intern(tensors, &format!("k8c{gtag}"), m, d_h, 8, Domain::C);
                let ktr = Tensor::intern(tensors, &format!("ktr{gtag}"), d_h, m, 8, Domain::C);
                let ktr8 = Tensor::intern(tensors, &format!("ktr8{gtag}"), d_h, m, 8, Domain::A8);
                let v32 = Tensor::intern(tensors, &format!("v32{gtag}"), m, d_h, 32, Domain::C);
                let v8 = Tensor::intern(tensors, &format!("v8{gtag}"), m, d_h, 8, Domain::A8);
                // K_{kv_h} = X·Wk[:,kv_h], then the K^T re-pack chain on the
                // *quantized* K8 (transpose the Int8 values, not the Int32
                // K32): Extend (A->C), Transpose (C->C), ScaleShift(0)
                // (C->A). The scheduler A-stores ktr8 and W-loads it as S's
                // B operand.
                ops.push(PrimOp::MatMul(MatMul {
                    a: x,
                    b: wk,
                    c: k32,
                    m,
                    n: d_h,
                    k: d,
                    a_off: 0,
                    b_off: kv_h * d_h,
                    c_off: 0,
                    weight,
                    zero_acc: true,
                }));
                ops.push(PrimOp::Vec(scale_shift_op(k32, k8, m, d_h, qkv_shift)));
                if let Some(rd) = rope_dim {
                    ops.push(PrimOp::Vec(rope_op(k8, m, d_h, rd, 0, 0)));
                }
                // Cached prefill: the rotated K lands in the STACKED cache's
                // group-t window at row 0 (the prefill pass runs at
                // pos_offset = 0).
                if let CacheMode::Prefill { max_seq } = cache_mode {
                    let kc =
                        intern_persistent(tensors, &format!("kc{li}"), kv_heads * max_seq, d_h);
                    ops.push(PrimOp::CacheWrite(CacheWrite {
                        src: k8,
                        dst: kc,
                        m,
                        row_off: kv_h * max_seq,
                        iter_step: 0,
                        kv_pos: true,
                    }));
                }
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::Extend,
                    in1: k8,
                    out: k8c,
                    m,
                    n: d_h,
                    shift: 0,
                    in1_bits: 8,
                    out_bits: 8,
                })));
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::Transpose,
                    in1: k8c,
                    out: ktr,
                    m,
                    n: d_h,
                    shift: 0,
                    in1_bits: 8,
                    out_bits: 8,
                })));
                ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                    kind: VecKind::ScaleShift,
                    in1: ktr,
                    out: ktr8,
                    m: d_h,
                    n: m,
                    shift: 0,
                    in1_bits: 8,
                    out_bits: 8,
                })));
                // V_{kv_h} = X·Wv[:,kv_h]
                ops.push(PrimOp::MatMul(MatMul {
                    a: x,
                    b: wv,
                    c: v32,
                    m,
                    n: d_h,
                    k: d,
                    a_off: 0,
                    b_off: kv_h * d_h,
                    c_off: 0,
                    weight,
                    zero_acc: true,
                }));
                ops.push(PrimOp::Vec(scale_shift_op(v32, v8, m, d_h, qkv_shift)));
                // Cached prefill: the V lands in the STACKED cache's group-t
                // window at row 0.
                if let CacheMode::Prefill { max_seq } = cache_mode {
                    let vc =
                        intern_persistent(tensors, &format!("vc{li}"), kv_heads * max_seq, d_h);
                    ops.push(PrimOp::CacheWrite(CacheWrite {
                        src: v8,
                        dst: vc,
                        m,
                        row_off: kv_h * max_seq,
                        iter_step: 0,
                        kv_pos: true,
                    }));
                }
                (ktr8, v8)
            } else {
                let ktr8 = ktr8_by_group[kv_h as usize];
                let v8 = v8_by_group[kv_h as usize];
                (ktr8, v8)
            };

            // S_h = Q8_h·K8_{kv_h}^T  (m, m, k=d_h; B is the A->W re-pack of
            // the group's ktr8)
            ops.push(PrimOp::MatMul(MatMul {
                a: q8,
                b: ktr8,
                c: s,
                m,
                n: m,
                k: d_h,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight,
                zero_acc: true,
            }));
            // Softmax reads the Int32 S row directly (shift-invariant) and
            // writes Int8 bytes to the A bank: P8 feeds O as the A operand.
            ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                kind: VecKind::Softmax,
                in1: s,
                out: p8,
                m,
                n: m,
                shift: smx_shift,
                in1_bits: 32,
                out_bits: 8,
            })));

            // O_h = P8_h·V8_{kv_h}  (m, d_h, k=m; B is the A->W re-pack of the
            // group's v8)
            ops.push(PrimOp::MatMul(MatMul {
                a: p8,
                b: v8,
                c: o32,
                m,
                n: d_h,
                k: m,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight,
                zero_acc: true,
            }));
            ops.push(PrimOp::Vec(scale_shift_op(o32, o8, m, d_h, o_shift)));
            o8_by_head.push(o8);
            if h % g == 0 {
                ktr8_by_group.push(ktr8);
                v8_by_group.push(v8);
            }
        }
    } else {
        // Flash Attention (doc §2.2/§5.1): m > min(pe_rows, pe_cols) — the
        // m×m S/P matrices are never materialized. Query tiles of B_r rows,
        // KV tiles of B_c cols ([`attention_tiles`]). Per KV group: the
        // per-tile K^T re-pack chain and the V projections (each an `a_off`
        // row window into X). Per query tile: the Q projection (row window),
        // then per KV tile the S_ij matmul, the `FlashSoftmax` (online
        // softmax: the pipe's row state (m_i, l_i) across the per-row uops,
        // the P8 tile out, the O_acc tile rescaled in place on the opposite
        // C bank) and the accumulating O matmul; `FlashNormalize` divides
        // the query tile's O_acc by l_i and quantizes it into the head's
        // single (m, d_h) o8 tensor at the tile's row base.
        if let CacheMode::Prefill { .. } = cache_mode {
            bail!(
                "cached prefill: FusedAttention at layer {li} needs m = prefill_len \
                 <= min(pe_rows, pe_cols) = {} (the single-block fast path); the \
                 flash + KV-cache combination is not lowered yet",
                cfg.pe_rows.min(cfg.pe_cols)
            );
        }
        let (b_r, b_c) = attention_tiles(m, cfg);
        let n_q = m.div_ceil(b_r);
        let n_kv = m.div_ceil(b_c);
        // The looped flash gate (plan Phase 7a/7b): the query x KV tile
        // loops become hardware loops when the tiles are exact (`m`
        // divisible by B_r/B_c — the body shape is uniform), the packed
        // group regions are beat-aligned (cols == stride: the frame step
        // `row_advance*stride` and the golden's row base
        // `row_advance*cols` agree), both body matmuls are single-tile (the
        // body emits one compute per matmul — no k-tiling), and the packed
        // KV blocks are integral (blk_k = g*R*d_h/b_c — the head block row
        // count R = max(m, d), the 6a padding trick; the group frame's byte
        // delta g*R*d_h must divide evenly over the ktr8g pitch b_c). A
        // miss keeps the unrolled form below (Decision 3 fallback).
        let beat = cfg.dma_bus_bits / 8;
        let r_pad = m.max(d);
        let single_tile = |dims: (u32, u32, u32)| {
            matmul_tiles(dims.0, dims.1, dims.2, cfg)
                .map(|t| t.m_tiles == 1 && t.n_tiles == 1 && t.k_tiles == 1)
                .unwrap_or(false)
        };
        let looped = m % b_r == 0
            && m % b_c == 0
            && b_c % beat == 0
            && d_h % beat == 0
            && d_h < 256
            && (g * r_pad * d_h) % b_c == 0
            && single_tile((b_r, b_c, d_h))
            && single_tile((b_r, d_h, b_c));
        if looped {
            let y8 = lower_attention_flash_loops(
                tensors, ops, li, x, weight, wq, wk, wv, m, d, heads, kv_heads, g, rope_dim, b_r,
                b_c, n_q, n_kv, qkv_shift, smx_shift, o_shift, wo, y,
            )?;
            return Ok((y8, None));
        } else {
            let mut ktr8_by_group: Vec<Vec<u32>> = Vec::new();
            let mut v8_by_group: Vec<Vec<u32>> = Vec::new();
            for h in 0..heads {
                let tag = format!("{li}_{h}");
                let kv_h = h / g;
                let o8 = Tensor::intern(tensors, &format!("o8{tag}"), m, d_h, 8, Domain::A8);

                // The group's KV tiles: K^T re-pack + V projections (once per
                // group, shared by the group's `g` query heads).
                if h % g == 0 {
                    let mut ktr8_tiles: Vec<u32> = Vec::with_capacity(n_kv as usize);
                    let mut v8_tiles: Vec<u32> = Vec::with_capacity(n_kv as usize);
                    for c in 0..n_kv {
                        let ctag = format!("{li}_{kv_h}_{c}");
                        let c_base = c * b_c;
                        let bc = (m - c_base).min(b_c);
                        // K_{kv_h} tile: X rows [c_base, c_base + bc) through
                        // the projection, then the K^T re-pack chain on the
                        // *quantized* K8 (RoPE at the tile's position base,
                        // Extend, Transpose, ScaleShift(0)) — the same chain
                        // the fast path runs over the whole m.
                        let k32 =
                            Tensor::intern(tensors, &format!("k32{ctag}"), bc, d_h, 32, Domain::C);
                        let k8 =
                            Tensor::intern(tensors, &format!("k8{ctag}"), bc, d_h, 8, Domain::A8);
                        let k8c =
                            Tensor::intern(tensors, &format!("k8c{ctag}"), bc, d_h, 8, Domain::C);
                        let ktr =
                            Tensor::intern(tensors, &format!("ktr{ctag}"), d_h, bc, 8, Domain::C);
                        let ktr8 =
                            Tensor::intern(tensors, &format!("ktr8{ctag}"), d_h, bc, 8, Domain::A8);
                        ops.push(PrimOp::MatMul(MatMul {
                            a: x,
                            b: wk,
                            c: k32,
                            m: bc,
                            n: d_h,
                            k: d,
                            a_off: c_base,
                            b_off: kv_h * d_h,
                            c_off: 0,
                            weight,
                            zero_acc: true,
                        }));
                        ops.push(PrimOp::Vec(scale_shift_op(k32, k8, bc, d_h, qkv_shift)));
                        if let Some(rd) = rope_dim {
                            ops.push(PrimOp::Vec(rope_op(k8, bc, d_h, rd, 0, c_base)));
                        }
                        ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                            kind: VecKind::Extend,
                            in1: k8,
                            out: k8c,
                            m: bc,
                            n: d_h,
                            shift: 0,
                            in1_bits: 8,
                            out_bits: 8,
                        })));
                        ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                            kind: VecKind::Transpose,
                            in1: k8c,
                            out: ktr,
                            m: bc,
                            n: d_h,
                            shift: 0,
                            in1_bits: 8,
                            out_bits: 8,
                        })));
                        ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                            kind: VecKind::ScaleShift,
                            in1: ktr,
                            out: ktr8,
                            m: d_h,
                            n: bc,
                            shift: 0,
                            in1_bits: 8,
                            out_bits: 8,
                        })));
                        // V_{kv_h} tile: X rows [c_base, c_base + bc).
                        let v32 =
                            Tensor::intern(tensors, &format!("v32{ctag}"), bc, d_h, 32, Domain::C);
                        let v8 =
                            Tensor::intern(tensors, &format!("v8{ctag}"), bc, d_h, 8, Domain::A8);
                        ops.push(PrimOp::MatMul(MatMul {
                            a: x,
                            b: wv,
                            c: v32,
                            m: bc,
                            n: d_h,
                            k: d,
                            a_off: c_base,
                            b_off: kv_h * d_h,
                            c_off: 0,
                            weight,
                            zero_acc: true,
                        }));
                        ops.push(PrimOp::Vec(scale_shift_op(v32, v8, bc, d_h, qkv_shift)));
                        ktr8_tiles.push(ktr8);
                        v8_tiles.push(v8);
                    }
                    ktr8_by_group.push(ktr8_tiles);
                    v8_by_group.push(v8_tiles);
                }

                // The query tiles: Q projection, the KV-tile loop, then the
                // FlashNormalize into the head's o8 at the tile's row base.
                for r in 0..n_q {
                    let r_base = r * b_r;
                    let br = (m - r_base).min(b_r);
                    let q32 =
                        Tensor::intern(tensors, &format!("q32{tag}_{r}"), br, d_h, 32, Domain::C);
                    let q8 =
                        Tensor::intern(tensors, &format!("q8{tag}_{r}"), br, d_h, 8, Domain::A8);
                    // Q_h tile = X[r_base..]·Wq[:,h]  (br, d_h, k=d).
                    ops.push(PrimOp::MatMul(MatMul {
                        a: x,
                        b: wq,
                        c: q32,
                        m: br,
                        n: d_h,
                        k: d,
                        a_off: r_base,
                        b_off: h * d_h,
                        c_off: 0,
                        weight,
                        zero_acc: true,
                    }));
                    ops.push(PrimOp::Vec(scale_shift_op(q32, q8, br, d_h, qkv_shift)));
                    if let Some(rd) = rope_dim {
                        ops.push(PrimOp::Vec(rope_op(q8, br, d_h, rd, 0, r_base)));
                    }
                    // The query tile's O_acc accumulator (no producer: the
                    // first FlashSoftmax registers it and the golden starts its
                    // row state at (i32::MIN, 0) — the first tile's alpha = 0
                    // zeroes the untouched accumulator bank on top of that).
                    let o_acc =
                        Tensor::intern(tensors, &format!("oacc{tag}_{r}"), br, d_h, 32, Domain::C);
                    for c in 0..n_kv {
                        let c_base = c * b_c;
                        let bc = (m - c_base).min(b_c);
                        let s = Tensor::intern(
                            tensors,
                            &format!("s{tag}_{r}_{c}"),
                            br,
                            bc,
                            32,
                            Domain::C,
                        );
                        let p8 = Tensor::intern(
                            tensors,
                            &format!("p8{tag}_{r}_{c}"),
                            br,
                            bc,
                            8,
                            Domain::A8,
                        );
                        // S_ij tile = Q8_tile·K^T8_tile  (br, bc, k=d_h; B is
                        // the A->W re-pack of the group's KV-tile K^T8).
                        ops.push(PrimOp::MatMul(MatMul {
                            a: q8,
                            b: ktr8_by_group[kv_h as usize][c as usize],
                            c: s,
                            m: br,
                            n: bc,
                            k: d_h,
                            a_off: 0,
                            b_off: 0,
                            c_off: 0,
                            weight,
                            zero_acc: true,
                        }));
                        // Online softmax over the KV tiles: the row state
                        // (m_i, l_i) rides the pipe across the per-row uops
                        // (the RESET uop the scheduler emits for the first KV
                        // tile clears it); P8 quantizes the tile's scores, the
                        // O_acc tile is rescaled in place.
                        ops.push(PrimOp::Vec(VecOp {
                            kind: VecKind::FlashSoftmax,
                            in1: s,
                            in2: o_acc,
                            out: p8,
                            m: br,
                            n: bc,
                            off1: 0,
                            off2: 0,
                            off_out: 0,
                            shift: smx_shift as u8,
                            in1_bits: 32,
                            in2_bits: 32,
                            out_bits: 8,
                            pos: 0,
                            kv_mask: false,
                        }));
                        // O_acc += P8_tile·V8_tile  (br, d_h, k=bc; B is the
                        // A->W re-pack of the group's KV-tile V8): the C bank
                        // accumulator across the KV tiles.
                        ops.push(PrimOp::MatMul(MatMul {
                            a: p8,
                            b: v8_by_group[kv_h as usize][c as usize],
                            c: o_acc,
                            m: br,
                            n: d_h,
                            k: bc,
                            a_off: 0,
                            b_off: 0,
                            c_off: 0,
                            weight,
                            zero_acc: true,
                        }));
                    }
                    // FlashNormalize: q = recip32(2^32, l_i); the o8 rows
                    // [r_base, r_base + br) = clamp8(((O_acc·q)>>16 + 64) >>
                    // (7 + o_shift)) — the fast path's O ScaleShift domain.
                    ops.push(PrimOp::Vec(VecOp {
                        kind: VecKind::FlashNormalize,
                        in1: o_acc,
                        in2: NO_TENSOR,
                        out: o8,
                        m: br,
                        n: d_h,
                        off1: 0,
                        off2: 0,
                        off_out: 0,
                        shift: o_shift as u8,
                        in1_bits: 32,
                        in2_bits: 0,
                        out_bits: 8,
                        pos: r_base,
                        kv_mask: false,
                    }));
                }
                o8_by_head.push(o8);
            }
        }
    }

    // Pass B: Y = sum_h O8_h·Wo[:,h]  (m, d, k=d_h), accumulated in one C
    // tensor. Each head's matmul is 3D-tiled (n over d, k=d_h is a single
    // k-tile); for a wide Y (d > pe_cols) the scheduler C-loads the running
    // sum per (m, n) strip before head h>0 accumulates onto it and
    // C-stores the result (doc §5.2). Runs after every O8_h is staged
    // off-chip by the scheduler.
    for (h, o8) in o8_by_head.iter().enumerate() {
        ops.push(PrimOp::MatMul(MatMul {
            a: *o8,
            b: wo,
            c: y,
            m,
            n: d,
            k: d_h,
            a_off: 0,
            b_off: (h as u32) * d_h,
            c_off: 0,
            weight,
            zero_acc: true,
        }));
    }

    // Final quantization of the accumulated Y (Int32 -> Int8 output): the
    // qkv shift reuse — both are k=d accumulator shifts, and the O
    // accumulator's residual-domain level (~STAT_TARGET_Y8) sits within a
    // factor of two of the qkv calibration's input-rms assumption
    // (STAT_ACT_RMS), so the reuse lands y8 within ~±1 shift of its own
    // calibration target (the residual-add domain; the golden
    // float-reference test pins it live).
    let y8 = Tensor::intern(tensors, &format!("y8{li}"), m, d, 8, Domain::A8);
    ops.push(PrimOp::Vec(scale_shift_op(y, y8, m, d, qkv_shift)));
    Ok((y8, None))
}

/// The looped flash attention lowering (plan Phase 7b) — the query x KV
/// tile loops become hardware loops and the head loop wraps them, so the
/// per-layer uop count is O(1) in heads/n_q/n_kv (the uop-ROM invariant):
///
/// - Per KV group: the UNROLLED K/V chain (RoPE `pos` is a per-tile static
///   constant — the ISA blocker; K^T re-pack + V projection per KV tile,
///   each an `a_off` row window into X) slice-stores every tile into the
///   packed group regions `ktr8g` (kv_heads*blk_k, b_c — group grp's tile c
///   at rows [grp*blk_k + c*d_h, +d_h)) / `v8g` (kv_heads*blk_v, d_h — group
///   grp's tile c at rows [grp*blk_v + c*b_c, +b_c)) with a `kv_pos = false`
///   CacheWrite (the plain region store at the static `row_off`). The
///   per-group block row counts blk_k = g*R*d_h/b_c / blk_v = g*R make the
///   group frame's byte delta g*R*d_h uniform across the ktr8g/v8g/q8g/o8g
///   streams (delta coherence; the gate keeps blk_k integral). Residual:
///   kv_heads*n_kv*~9 ops.
/// - Per head x query tile: the Q projection runs first (unrolled, static
///   RoPE `pos`), its quantized tile slice-stored into the packed q8g region
///   (head h's tile r at rows [h*R + r*b_r, +b_r)). Residual: heads*n_q*~4
///   ops.
/// - The head loop (count = heads; MHA merges the group level — count =
///   heads, delta = R*d_h; GQA nests a count = g head loop, delta = R*d_h,
///   inside a count = kv_heads group loop, delta = g*R*d_h): steps the
///   packed q8g/o8g streams R rows per head (R = max(m, d) — the 6a padding
///   trick; the head blocks' live window is [h*R, h*R + m), dead rows pad
///   m -> R). Its body is [per query tile: **Loop KV** (count = n_kv;
///   streams = the packed group regions at `row_advance` d_h / b_c — the
///   frame's single byte delta is the equal product d_h*b_c for both; the
///   q8g A-load rides the enclosing head frame and reads the tile's row
///   window via `a_off`) + `FlashNormalize` (the o8g write-back at the
///   static `pos` row window, riding the head frame)]. The scheduler's
///   one-shot registers the O_acc tenant on the score bank's opposite and
///   emits the RESET uop before the frame (the flash resident variant — no
///   zero C-load: the first tile's alpha = 0 rescale zeroes the bank; the
///   per-visit freshness comes from the recurrence itself — RESET clears the
///   pipe's row state and the previous visit's FN dropped the golden's).
/// - Pass B (plan Phase 7b-2) — **Loop B** (count = heads, delta = R*d_h,
///   stream = o8g at `row_advance` R, `weight_off_step` = d_h): the body is
///   the single wide-C RMW resident matmul `Y += o8g_h · Wo[:, h]`
///   (`zero_acc = false`, n = d > pe_cols) — the per-(m, n)-tile strip
///   C-load / RMW-add / C-store pattern over the zero-staged y region (the
///   top-level `c_accum` off-chip RMW, per iteration; no one-shot). The Wo
///   HeadSliced pitch must equal the frame delta: the plan pads it to
///   `max(R*d_h, d_h*prb(d, weight))`, so the gate requires
///   `prb(d, weight) <= R` (a miss keeps the unrolled per-head Y matmuls,
///   reading o8g at the static `a_off = h*R`).
///
/// The gate (exact tiles, beat-aligned regions, single-tile body matmuls,
/// integral blk_k) lives at the call site; a miss keeps the unrolled form.
#[allow(clippy::too_many_arguments)] // tensors/ops/li/x/weight/w*/dims/shifts
fn lower_attention_flash_loops(
    tensors: &mut Vec<Tensor>,
    ops: &mut Vec<PrimOp>,
    li: usize,
    x: u32,
    weight: Precision,
    wq: u32,
    wk: u32,
    wv: u32,
    m: u32,
    d: u32,
    heads: u32,
    kv_heads: u32,
    g: u32,
    rope_dim: Option<u32>,
    b_r: u32,
    b_c: u32,
    n_q: u32,
    n_kv: u32,
    qkv_shift: u32,
    smx_shift: u32,
    o_shift: u32,
    wo: u32,
    y: u32,
) -> Result<u32> {
    let d_h = d / heads;
    // The per-head block row count (plan Phase 7b — the 6a padding trick):
    // R = max(m, d), so the head/group frame delta R*d_h also matches the
    // Loop B Wo pitch R*d_h (7b-2); the q8g/o8g rows pad m -> R with dead
    // rows (the head block's live window is [h*R, h*R + m)).
    let r_pad = m.max(d);
    // The per-group block row counts: the group frame's byte delta is the
    // uniform g*r_pad*d_h across all four streams — blk_k*b_c =
    // blk_v*d_h = g*r_pad*d_h (delta coherence; the gate keeps blk_k
    // integral).
    let blk_k = g * r_pad * d_h / b_c;
    let blk_v = g * r_pad;

    // ---- the packed q8/o8 head-block regions --------------------------------
    let q8g = Tensor::intern(
        tensors,
        &format!("q8g{li}"),
        heads * r_pad,
        d_h,
        8,
        Domain::A8,
    );
    let o8g = Tensor::intern(
        tensors,
        &format!("o8g{li}"),
        heads * r_pad,
        d_h,
        8,
        Domain::A8,
    );

    // ---- the packed KV group regions + the unrolled K/V chain -------------
    // One region per KV stream: group grp's block sits at rows
    // [grp*blk_k, (grp+1)*blk_k) (ktr8g) / [grp*blk_v, (grp+1)*blk_v)
    // (v8g) — the group loop frames the tensor at `row_advance` blk_k/blk_v
    // (the head loop never streams it — Decision 7: the per-group tensors
    // address non-linearly in a flat head index when g > 1).
    let ktr8g = Tensor::intern(
        tensors,
        &format!("ktr8g{li}"),
        kv_heads * blk_k,
        b_c,
        8,
        Domain::A8,
    );
    let v8g = Tensor::intern(
        tensors,
        &format!("v8g{li}"),
        kv_heads * blk_v,
        d_h,
        8,
        Domain::A8,
    );
    for kv_h in 0..kv_heads {
        for c in 0..n_kv {
            let ctag = format!("{li}_{kv_h}_{c}");
            let c_base = c * b_c;
            // K_{kv_h} tile: the same chain the unrolled path runs per tile
            // (the K projection over X's row window, the quantize, RoPE at
            // the tile's static position base, the K^T re-pack).
            let k32 = Tensor::intern(tensors, &format!("k32{ctag}"), b_c, d_h, 32, Domain::C);
            let k8 = Tensor::intern(tensors, &format!("k8{ctag}"), b_c, d_h, 8, Domain::A8);
            let k8c = Tensor::intern(tensors, &format!("k8c{ctag}"), b_c, d_h, 8, Domain::C);
            let ktr = Tensor::intern(tensors, &format!("ktr{ctag}"), d_h, b_c, 8, Domain::C);
            let ktr8 = Tensor::intern(tensors, &format!("ktr8{ctag}"), d_h, b_c, 8, Domain::A8);
            ops.push(PrimOp::MatMul(MatMul {
                a: x,
                b: wk,
                c: k32,
                m: b_c,
                n: d_h,
                k: d,
                a_off: c_base,
                b_off: kv_h * d_h,
                c_off: 0,
                weight,
                zero_acc: true,
            }));
            ops.push(PrimOp::Vec(scale_shift_op(k32, k8, b_c, d_h, qkv_shift)));
            if let Some(rd) = rope_dim {
                ops.push(PrimOp::Vec(rope_op(k8, b_c, d_h, rd, 0, c_base)));
            }
            ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                kind: VecKind::Extend,
                in1: k8,
                out: k8c,
                m: b_c,
                n: d_h,
                shift: 0,
                in1_bits: 8,
                out_bits: 8,
            })));
            ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                kind: VecKind::Transpose,
                in1: k8c,
                out: ktr,
                m: b_c,
                n: d_h,
                shift: 0,
                in1_bits: 8,
                out_bits: 8,
            })));
            ops.push(PrimOp::Vec(vec_op(VecOpSpec {
                kind: VecKind::ScaleShift,
                in1: ktr,
                out: ktr8,
                m: d_h,
                n: b_c,
                shift: 0,
                in1_bits: 8,
                out_bits: 8,
            })));
            // The tile's slice-store into the packed group region: the
            // plain region store (`kv_pos = false` — no runtime position
            // shift; the chain completes before the KV frame reads the
            // region). Tile c of group kv_h lands at the group block's
            // tile-c window.
            ops.push(PrimOp::CacheWrite(CacheWrite {
                src: ktr8,
                dst: ktr8g,
                m: d_h,
                row_off: kv_h * blk_k + c * d_h,
                iter_step: 0,
                kv_pos: false,
            }));
            // V_{kv_h} tile: X rows [c_base, c_base + b_c).
            let v32 = Tensor::intern(tensors, &format!("v32{ctag}"), b_c, d_h, 32, Domain::C);
            let v8 = Tensor::intern(tensors, &format!("v8{ctag}"), b_c, d_h, 8, Domain::A8);
            ops.push(PrimOp::MatMul(MatMul {
                a: x,
                b: wv,
                c: v32,
                m: b_c,
                n: d_h,
                k: d,
                a_off: c_base,
                b_off: kv_h * d_h,
                c_off: 0,
                weight,
                zero_acc: true,
            }));
            ops.push(PrimOp::Vec(scale_shift_op(v32, v8, b_c, d_h, qkv_shift)));
            ops.push(PrimOp::CacheWrite(CacheWrite {
                src: v8,
                dst: v8g,
                m: b_c,
                row_off: kv_h * blk_v + c * b_c,
                iter_step: 0,
                kv_pos: false,
            }));
        }
    }

    // ---- the unrolled Q chain: per head x query tile ------------------------
    // (RoPE `pos` is a per-tile static constant — the ISA blocker; the
    // quantized tile slice-stores into the packed q8g region at the head
    // block's tile-r window.)
    for h in 0..heads {
        let tag = format!("{li}_{h}");
        for r in 0..n_q {
            let r_base = r * b_r;
            let q32 = Tensor::intern(tensors, &format!("q32{tag}_{r}"), b_r, d_h, 32, Domain::C);
            let q8 = Tensor::intern(tensors, &format!("q8{tag}_{r}"), b_r, d_h, 8, Domain::A8);
            // Q_h tile = X[r_base..] * Wq[:, h]  (b_r, d_h, k=d).
            ops.push(PrimOp::MatMul(MatMul {
                a: x,
                b: wq,
                c: q32,
                m: b_r,
                n: d_h,
                k: d,
                a_off: r_base,
                b_off: h * d_h,
                c_off: 0,
                weight,
                zero_acc: true,
            }));
            ops.push(PrimOp::Vec(scale_shift_op(q32, q8, b_r, d_h, qkv_shift)));
            if let Some(rd) = rope_dim {
                ops.push(PrimOp::Vec(rope_op(q8, b_r, d_h, rd, 0, r_base)));
            }
            // The tile's slice-store into the packed q8g region: head h's
            // block sits at rows [h*r_pad, (h+1)*r_pad), tile r at the
            // tile-r window within it.
            ops.push(PrimOp::CacheWrite(CacheWrite {
                src: q8,
                dst: q8g,
                m: b_r,
                row_off: h * r_pad + r_base,
                iter_step: 0,
                kv_pos: false,
            }));
        }
    }

    // ---- the head loop's body: per query tile, the KV loop + FN -------------
    // The per-r flash intermediates are shared across the head visits (the
    // per-visit freshness is the flash recurrence's own: the one-shot RESET
    // clears the pipe's row state at every (re-)entry and the first tile's
    // alpha = 0 rescale zeroes the accumulator bank; the previous visit's
    // FN dropped the golden's row state).
    let mut head_body: Vec<PrimOp> = Vec::with_capacity(2 * n_q as usize);
    for r in 0..n_q {
        let s = Tensor::intern(tensors, &format!("s{li}_{r}"), b_r, b_c, 32, Domain::C);
        let p8 = Tensor::intern(tensors, &format!("p8{li}_{r}"), b_r, b_c, 8, Domain::A8);
        // The query tile's O_acc accumulator (no producer: the one-shot
        // RESET registers its tenant + the golden starts its row state at
        // (i32::MIN, 0)).
        let o_acc = Tensor::intern(tensors, &format!("oacc{li}_{r}"), b_r, d_h, 32, Domain::C);
        head_body.push(PrimOp::Loop {
            count: n_kv,
            streams: vec![
                StreamSpec {
                    tensor: ktr8g,
                    row_advance: d_h,
                    col_advance: 0,
                },
                StreamSpec {
                    tensor: v8g,
                    row_advance: b_c,
                    col_advance: 0,
                },
            ],
            weight_off_step: 0,
            body: vec![
                // S tile = Q8_tile * K^T8_tile (b_r, b_c, k=d_h): the A
                // operand is the packed q8g — the enclosing head frame steps
                // it a head block per iteration, `a_off` is the tile's row
                // window within the block; B is the group's packed ktr8
                // region, frame-stepped at the tile's row base.
                PrimOp::MatMul(MatMul {
                    a: q8g,
                    b: ktr8g,
                    c: s,
                    m: b_r,
                    n: b_c,
                    k: d_h,
                    a_off: r * b_r,
                    b_off: 0,
                    c_off: 0,
                    weight,
                    zero_acc: true,
                }),
                // The online-softmax recurrence over the KV tiles: the row
                // state (m_i, l_i) rides the pipe across the per-row uops
                // (the RESET uop the one-shot emits before the frame clears
                // it); P8 quantizes the tile's scores, the O_acc tile is
                // rescaled in place on the opposite C bank.
                PrimOp::Vec(VecOp {
                    kind: VecKind::FlashSoftmax,
                    in1: s,
                    in2: o_acc,
                    out: p8,
                    m: b_r,
                    n: b_c,
                    off1: 0,
                    off2: 0,
                    off_out: 0,
                    shift: smx_shift as u8,
                    in1_bits: 32,
                    in2_bits: 32,
                    out_bits: 8,
                    pos: 0,
                    kv_mask: false,
                }),
                // O_acc += P8_tile * V8_tile (b_r, d_h, k=b_c; the resident
                // accumulator — `zero_acc = false`: the C bank's RMW-add
                // carries the running sum across the KV iterations).
                PrimOp::MatMul(MatMul {
                    a: p8,
                    b: v8g,
                    c: o_acc,
                    m: b_r,
                    n: d_h,
                    k: b_c,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight,
                    zero_acc: false,
                }),
            ],
        });
        // FlashNormalize: q = recip32(2^32, l_i); the o8g rows
        // [pos, pos + b_r) = clamp8(((O_acc*q)>>16 + 64) >> (7 + o_shift))
        // — the fast path's O ScaleShift domain. The out is the packed o8g
        // stream: the per-tile write-back rides the head frame at the head
        // block's static `pos` window.
        head_body.push(PrimOp::Vec(VecOp {
            kind: VecKind::FlashNormalize,
            in1: o_acc,
            in2: NO_TENSOR,
            out: o8g,
            m: b_r,
            n: d_h,
            off1: 0,
            off2: 0,
            off_out: 0,
            shift: o_shift as u8,
            in1_bits: 32,
            in2_bits: 0,
            out_bits: 8,
            pos: r * b_r,
            kv_mask: false,
        }));
    }

    // ---- the head loop (+ the group loop for GQA) ----------------------------
    if g == 1 {
        // MHA: every head owns its KV block — the group level merges into
        // the head loop (one frame, count = heads, delta = r_pad*d_h; all
        // four streams step the same byte delta: q8g/o8g r_pad*d_h,
        // ktr8g blk_k*b_c = r_pad*d_h, v8g blk_v*d_h = r_pad*d_h).
        ops.push(PrimOp::Loop {
            count: heads,
            streams: vec![
                StreamSpec {
                    tensor: q8g,
                    row_advance: r_pad,
                    col_advance: 0,
                },
                StreamSpec {
                    tensor: o8g,
                    row_advance: r_pad,
                    col_advance: 0,
                },
                StreamSpec {
                    tensor: ktr8g,
                    row_advance: blk_k,
                    col_advance: 0,
                },
                StreamSpec {
                    tensor: v8g,
                    row_advance: blk_v,
                    col_advance: 0,
                },
            ],
            weight_off_step: 0,
            body: head_body,
        });
    } else {
        // GQA: the group loop frames the packed KV regions (blk_k/blk_v rows
        // per group — delta g*r_pad*d_h, shared with the group blocks of
        // q8g/o8g) and the head-in-group loop frames the packed q8g/o8g
        // (r_pad rows per head — delta r_pad*d_h). The KV regions never ride
        // the head frame (Decision 7 — they address non-linearly in a flat
        // head index when g > 1).
        ops.push(PrimOp::Loop {
            count: kv_heads,
            streams: vec![
                StreamSpec {
                    tensor: q8g,
                    row_advance: g * r_pad,
                    col_advance: 0,
                },
                StreamSpec {
                    tensor: o8g,
                    row_advance: g * r_pad,
                    col_advance: 0,
                },
                StreamSpec {
                    tensor: ktr8g,
                    row_advance: blk_k,
                    col_advance: 0,
                },
                StreamSpec {
                    tensor: v8g,
                    row_advance: blk_v,
                    col_advance: 0,
                },
            ],
            weight_off_step: 0,
            body: vec![PrimOp::Loop {
                count: g,
                streams: vec![
                    StreamSpec {
                        tensor: q8g,
                        row_advance: r_pad,
                        col_advance: 0,
                    },
                    StreamSpec {
                        tensor: o8g,
                        row_advance: r_pad,
                        col_advance: 0,
                    },
                ],
                weight_off_step: 0,
                body: head_body,
            }],
        });
    }

    // ---- pass B (7b-2: Loop B — the Y-strip RMW body) -----------------------
    // Y += o8g_h · Wo[:, h]  (m, d, k=d_h) per head, as ONE top-level loop
    // (the 6a Loop-B pattern; the head loop's frame is long closed — a
    // nested second frame over o8g would double-step it). The body is the
    // wide-C RMW resident matmul (plan Phase 7b-2): n = d > pe_cols, so the
    // C bank cannot hold a region row-wide — the scheduler's strip pattern
    // C-loads the running-sum strip per (m, n) tile, RMW-adds the head's
    // contribution, and C-stores it back (the top-level `c_accum` off-chip
    // RMW, per iteration). The y region is zero-staged at bundle build:
    // iteration 0's C-loads read zeros (the golden reads the unproduced
    // `data[y]` as zero — element-wise identical). Wo's HeadSliced pitch
    // must equal the frame delta R*d_h: the plan pads it to
    // `max(R*d_h, d_h*prb(d, weight))` — the gate below. A miss keeps the
    // unrolled per-head Y matmuls (the 7b-1 form).
    if packed_row_bytes(d, weight) <= r_pad {
        ops.push(PrimOp::Loop {
            count: heads,
            streams: vec![StreamSpec {
                tensor: o8g,
                row_advance: r_pad,
                col_advance: 0,
            }],
            weight_off_step: d_h,
            body: vec![PrimOp::MatMul(MatMul {
                a: o8g,
                b: wo,
                c: y,
                m,
                n: d,
                k: d_h,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight,
                zero_acc: false,
            })],
        });
    } else {
        // The unrolled fallback: Y += o8g_h · Wo[:, h] per head,
        // accumulated in one C tensor (the top-level `c_accum` pattern) —
        // the A operand reads the head's packed o8g block at the static
        // `a_off = h*r_pad` (the live window is m rows; the R-padding's
        // dead rows are never read).
        for h in 0..heads {
            ops.push(PrimOp::MatMul(MatMul {
                a: o8g,
                b: wo,
                c: y,
                m,
                n: d,
                k: d_h,
                a_off: h * r_pad,
                b_off: h * d_h,
                c_off: 0,
                weight,
                zero_acc: true,
            }));
        }
    }

    // Final quantization of the accumulated Y (Int32 -> Int8 output): the
    // qkv shift reuse — both are k=d accumulator shifts, and the O
    // accumulator's residual-domain level (~STAT_TARGET_Y8) sits within a
    // factor of two of the qkv calibration's input-rms assumption
    // (STAT_ACT_RMS), so the reuse lands y8 within ~±1 shift of its own
    // calibration target (the residual-add domain; the golden
    // float-reference test pins it live).
    let y8 = Tensor::intern(tensors, &format!("y8{li}"), m, d, 8, Domain::A8);
    ops.push(PrimOp::Vec(scale_shift_op(y, y8, m, d, qkv_shift)));
    Ok(y8)
}

/// The looped single-block fast path (plan Phase 6a): the per-head op list
/// rolls into TWO nested loops + the pass-B loop — O(1) ops per layer
/// regardless of `heads`/`kv_heads` (the uop-ROM invariant).
///
/// - **Loop A1** (the GROUP loop, count = kv_heads): the per-group K/V chain
///   (K mm, SS, RoPE, then — cached — the aux-step CacheWrite into the
///   stacked K cache, then Extend, Transpose, SS -> `ktr8`; V mm, then
///   — cached — the V quantize and its aux-step CacheWrite, or for decode
///   the v8 quantize the store rides directly; then SS -> `v8`) + the
///   nested Loop A2. `weight_off_step = g·d_h` steps the K/V weight blocks
///   (the group's first head's slice — the block set `{kv_h·g·d_h}` gives
///   the region's `off_step`).
/// - **Loop A2** (the head-in-group loop, count = g): the per-head chain
///   (Q mm, SS, RoPE, S mm, Softmax, O mm, SS -> `o8` write-back).
///   `weight_off_step = d_h` steps the Q weight blocks; the Q mm's W-load
///   rides BOTH frames (the golden's `b_off_extra` = a1·g·d_h + a2·d_h =
///   head_id·d_h — the head's block). `g = 1` (MHA) inlines: a count = 1
///   level pushes no frame, the group level IS the head level. The decode's
///   Softmax carries `kv_mask` (the unpopulated-cache-tail bound) and the
///   O mm reads the group's V-cache window instead of `v8`.
/// - **Loop B** (pass B alone, top-level, count = heads): the single
///   resident-accumulator matmul `Y += o8_h·Wo[:,h]` (`zero_acc = false`,
///   the pre-frame zero C-load) — a nested resident accumulator is
///   unsupported (the zero C-load cannot run once per program at a nested
///   level), so pass B is its OWN top-level loop (the GDN loop-2 pattern).
///   The final `y8` SS stays top-level after it.
///
/// The packed streams ride the frame deltas at the pass's common pitch X:
/// `max(m, d)` for Single (the GDN's R), `P = max_seq / g` for the cached
/// passes (the weight regions' pitch is shared across the two subroutines —
/// see the `cache_max_seq` note below). Head `h = a1·g + a2` owns region
/// rows `[h·X, h·X + m)` of `o8` (heads·X, d_h) — A1 steps it by g·X (ra =
/// g·X) and A2 by X (ra = X), so the hardware's `Σ iter_f·delta_f` and the
/// golden's row base agree (`delta = ra·stride`, `stride = cols` under the
/// beat gates). `v8` (heads·X, d_h) is A1-only (ra = g·X — the group's V at
/// rows `[kv_h·g·X, ...)`; A2's O mm reads it through the inherited A1 base
/// — the g heads of a group share the V); the DECODE's `v8` is a (1, d_h)
/// BODY-INTERNAL tensor instead (its O mm reads the V cache). `ktr8` is
/// (kv_heads·K_rows, m) for Single/Prefill — A1-only (ra = K_rows =
/// g·X·d_h/m; the A1 frame's ONE delta is the streams' common step
/// g·X·d_h, so K_rows·m = g·X·d_h; the gate requires `m | g·X·d_h`) — but
/// (kv_heads·d_h, max_seq) for decode (ra = d_h: the A1 write-back stores
/// the re-packed cache window, the step d_h·max_seq = the A1 delta; the
/// A2 S mm reads the group's d_h whole region rows as its B). The cached
/// passes additionally stream the stacked K/V caches (`kc`/`vc`,
/// kv_heads·max_seq rows) A1-only as READ-ONLY row streams (ra = max_seq —
/// the group window; decode's A1 delta is max_seq·d_h). The S/O mm B-loads
/// read the ktr8/v8/vc blocks as whole region rows (the stream-B
/// whole-rows form) and ride A1 only (A2 is not their stream's level —
/// `classify_dma` excludes it).
///
/// The per-head/per-group intermediates (q32/q8/s/p8/o32/k32/k8/k8c/ktr/
/// v32) are SHARED single tensors (O(1), not O(heads)): the body rewrites
/// them every iteration; they are dead at the loop level (the 5d-4
/// dead-tenant discipline — no one-shot eviction uops inside the frames).
/// The RoPE ops are the DMA-free body-internal form (the operand is the
/// SS-placed resident A tenant — the pipe rotates it in place at its row
/// offset). The pass-A A operand `x` rides the plain-read in-body A-load
/// (re-loaded per iteration — the body clobbers its row-0 window).
#[allow(clippy::too_many_arguments)] // tensors/ops/li/x/cur_k/weight/cache_mode + the layer dims
fn lower_attention_head_loops(
    tensors: &mut Vec<Tensor>,
    ops: &mut Vec<PrimOp>,
    li: usize,
    x: u32,
    cur_k: Option<u32>,
    weight: Precision,
    m: u32,
    d: u32,
    heads: u32,
    kv_heads: u32,
    rope_dim: Option<u32>,
    cache_mode: CacheMode,
) -> Result<(u32, Option<u32>)> {
    let x = ensure_a8(tensors, ops, x, cur_k, &format!("ax{li}"))?;
    let d_h = d / heads;
    let g = heads / kv_heads;
    // The common stream pitch: `max(m, d)` for the Single pass (the GDN's R:
    // head blocks of `o8`/`v8` are disjoint, R >= m). The cached passes pack
    // the head streams at `P = max_seq / g` instead: the plan's weight block
    // pitch is ONE number for both subroutines (the Q/K/V W-loads ride the
    // shared frames at it), and the decode's A1 frame delta is forced to
    // `max_seq * d_h` by the stacked cache window (the kc/vc streams step
    // `max_seq` rows per group iteration) — the A1 delta is `g * pitch`, so
    // the cached pitch is P. The gate guarantees the divisibility, the
    // weight-pitch floor `P >= d`, and the prefill's m-row `o8` blocks
    // fitting P rows.
    let cache_max_seq = match cache_mode {
        CacheMode::Prefill { max_seq } | CacheMode::Decode { max_seq } => Some(max_seq),
        CacheMode::Single => None,
    };
    let r = match cache_max_seq {
        Some(max_seq) => max_seq / g,
        None => m.max(d),
    };
    let decode = matches!(cache_mode, CacheMode::Decode { .. });
    let wq = intern_weight(tensors, &format!("wq{li}"), d, d);
    let wk = intern_weight(tensors, &format!("wk{li}"), d, kv_heads * d_h);
    let wv = intern_weight(tensors, &format!("wv{li}"), d, kv_heads * d_h);
    let wo = intern_weight(tensors, &format!("wo{li}"), d, d);
    let y = Tensor::intern(tensors, &format!("y{li}"), m, d, 32, Domain::C);
    let (qkv_shift, smx_shift, o_shift) = attention_shifts(d, d_h, weight);

    // The decode pass's cache streams: the stacked K/V caches (created by the
    // prefill pass — `intern_persistent` finds them) ride A1 as READ-ONLY row
    // streams (ra = max_seq: the group window). The prefill pass's aux-step
    // CacheWrites write the same two tensors.
    let (kc, vc) = match cache_mode {
        CacheMode::Prefill { max_seq } | CacheMode::Decode { max_seq } => (
            intern_persistent(tensors, &format!("kc{li}"), kv_heads * max_seq, d_h),
            intern_persistent(tensors, &format!("vc{li}"), kv_heads * max_seq, d_h),
        ),
        CacheMode::Single => (NO_TENSOR, NO_TENSOR),
    };

    // The K^T re-pack shapes: the Single/Prefill passes re-pack the fresh K8
    // (m rows); decode re-packs the cache window (max_seq rows) — the
    // k8c/ktr/ktr8 chain the unrolled decode's, shared across the groups.
    // Decode's ktr8 is (kv_heads·d_h, max_seq): the A1 write-back stores
    // d_h rows per group iteration at the ra = d_h base (the step
    // d_h·max_seq = the A1 delta), and the A2 S mm reads the group's d_h
    // whole region rows as its B.
    let k_rows = (g * r * d_h) / m; // the gate: m | g·R·d_h (Single/Prefill)
    let (k8c_rows, ktr_cols, ktr8_rows, ktr8_cols, s_cols) = match cache_mode {
        CacheMode::Decode { max_seq } => (max_seq, max_seq, kv_heads * d_h, max_seq, max_seq),
        _ => (m, m, kv_heads * k_rows, m, m),
    };

    // The packed streams: `o8` (heads·R, d_h) rides A1 (ra = g·R) + A2
    // (ra = R) + Loop B (ra = R); `v8` A1-only — a (heads·R, d_h) stream for
    // Single/Prefill (ra = g·R; the O mm reads the group's m whole region
    // rows), but a (1, d_h) BODY-INTERNAL tensor for decode (its O mm reads
    // the V cache, not v8 — the SS quantize keeps a full tenant the aux-step
    // CacheWrite rides).
    let o8 = Tensor::intern(tensors, &format!("o8{li}"), heads * r, d_h, 8, Domain::A8);
    let v8 = Tensor::intern(
        tensors,
        &format!("v8{li}"),
        if decode { 1 } else { heads * r },
        d_h,
        8,
        Domain::A8,
    );
    let ktr8 = Tensor::intern(
        tensors,
        &format!("ktr8{li}"),
        ktr8_rows,
        ktr8_cols,
        8,
        Domain::A8,
    );

    // The shared per-head/per-group intermediates (O(1) tensors).
    let q32 = Tensor::intern(tensors, &format!("q32{li}"), m, d_h, 32, Domain::C);
    let q8 = Tensor::intern(tensors, &format!("q8{li}"), m, d_h, 8, Domain::A8);
    let s = Tensor::intern(tensors, &format!("s{li}"), m, s_cols, 32, Domain::C);
    let p8 = Tensor::intern(tensors, &format!("p8{li}"), m, s_cols, 8, Domain::A8);
    let o32 = Tensor::intern(tensors, &format!("o32{li}"), m, d_h, 32, Domain::C);
    let k32 = Tensor::intern(tensors, &format!("k32{li}"), m, d_h, 32, Domain::C);
    let k8 = Tensor::intern(tensors, &format!("k8{li}"), m, d_h, 8, Domain::A8);
    let k8c = Tensor::intern(tensors, &format!("k8c{li}"), k8c_rows, d_h, 8, Domain::C);
    let ktr = Tensor::intern(tensors, &format!("ktr{li}"), d_h, ktr_cols, 8, Domain::C);
    let v32 = Tensor::intern(tensors, &format!("v32{li}"), m, d_h, 32, Domain::C);

    let proj = |b: u32, c: u32| {
        PrimOp::MatMul(MatMul {
            a: x,
            b,
            c,
            m,
            n: d_h,
            k: d,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight,
            zero_acc: true,
        })
    };

    // ---- Loop A2: the per-head chain ---------------------------------------
    // b_off = 0 on the Q mm: the frames carry the head's Wq block (the
    // golden's b_off_extra = a1·g·d_h + a2·d_h).
    let mut a2_body = vec![
        proj(wq, q32),
        PrimOp::Vec(scale_shift_op(q32, q8, m, d_h, qkv_shift)),
    ];
    if let Some(rd) = rope_dim {
        // The body-internal RoPE: q8's resident A tenant, rotated in place
        // (no DMAs, no one-shots — frame-safe at any nesting depth).
        a2_body.push(PrimOp::Vec(rope_op(q8, m, d_h, rd, 0, 0)));
    }
    a2_body.extend_from_slice(&[
        // S_h = Q8_h·ktr8 (m, s_cols, k=d_h; B = the group's ktr8 block —
        // d_h whole region rows at the inherited A1 base). Decode: the
        // cache re-pack (s_cols = max_seq columns).
        PrimOp::MatMul(MatMul {
            a: q8,
            b: ktr8,
            c: s,
            m,
            n: s_cols,
            k: d_h,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight,
            zero_acc: true,
        }),
        // Softmax reads the Int32 S row directly (shift-invariant) and
        // writes Int8 bytes to the A bank (the single-strip form). Decode:
        // `kv_mask` — the unpopulated cache tail (columns >= pos_offset + m)
        // drops out (FLAG_KV_MASK; the bound is exact because the decode row
        // window starts at global column 0).
        PrimOp::Vec(VecOp {
            kind: VecKind::Softmax,
            in1: s,
            in2: NO_TENSOR,
            out: p8,
            m,
            n: s_cols,
            off1: 0,
            off2: 0,
            off_out: 0,
            shift: smx_shift as u8,
            in1_bits: 32,
            in2_bits: 0,
            out_bits: 8,
            pos: 0,
            kv_mask: decode,
        }),
        // O_h = P8_h·(v8 | vc) (m, d_h, k=s_cols; B = the group's v8 block
        // (Single/Prefill — m whole region rows at the inherited A1 base) or
        // the group's V-cache window (decode — max_seq whole region rows of
        // the stacked vc at the A1 base; the masked P8 tail contributes 0)).
        PrimOp::MatMul(MatMul {
            a: p8,
            b: if decode { vc } else { v8 },
            c: o32,
            m,
            n: d_h,
            k: s_cols,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight,
            zero_acc: true,
        }),
        // The o8 stream write-back: head h = a1·g + a2 lands at region row
        // (a1·g + a2)·R (the two frames' row advances compose).
        PrimOp::Vec(scale_shift_op(o32, o8, m, d_h, o_shift)),
    ]);

    // ---- Loop A1: the per-group K/V chain + the nested head loop -----------
    let mut a1_body = vec![
        proj(wk, k32),
        PrimOp::Vec(scale_shift_op(k32, k8, m, d_h, qkv_shift)),
    ];
    if let Some(rd) = rope_dim {
        a1_body.push(PrimOp::Vec(rope_op(k8, m, d_h, rd, 0, 0)));
    }
    // Cached prefill/decode (Phase 6b/6c): the group's rotated K lands in
    // the STACKED cache (kc{li}, kv_heads*max_seq rows) at the loop
    // iteration t's window - the aux-step CacheWrite (iter_step = max_seq
    // rows = the group pitch; decode's store additionally rides the runtime
    // pos_offset via FLAG_KV_POS). The store rides k8's full bank tenant
    // (right after the RoPE, nothing in between evicts it).
    if let CacheMode::Prefill { max_seq } | CacheMode::Decode { max_seq } = cache_mode {
        a1_body.push(PrimOp::CacheWrite(CacheWrite {
            src: k8,
            dst: kc,
            m,
            row_off: 0,
            iter_step: max_seq,
            kv_pos: true,
        }));
    }
    a1_body.extend_from_slice(&[
        // The K^T re-pack chain (the unrolled path's chain verbatim): Extend
        // (A->C), Transpose (C->C, the two C banks), ScaleShift(0) (C->A,
        // the ktr8 stream write-back at the A1 base). The prefill Extend
        // reads the fresh k8 tenant (m rows); the decode Extend A-loads the
        // cache's group window (kc's max_seq rows at the A1 base — the
        // new row included: the CacheWrite above committed it).
        PrimOp::Vec(vec_op(VecOpSpec {
            kind: VecKind::Extend,
            in1: if decode { kc } else { k8 },
            out: k8c,
            m: k8c_rows,
            n: d_h,
            shift: 0,
            in1_bits: 8,
            out_bits: 8,
        })),
        PrimOp::Vec(vec_op(VecOpSpec {
            kind: VecKind::Transpose,
            in1: k8c,
            out: ktr,
            m: k8c_rows,
            n: d_h,
            shift: 0,
            in1_bits: 8,
            out_bits: 8,
        })),
        PrimOp::Vec(vec_op(VecOpSpec {
            kind: VecKind::ScaleShift,
            in1: ktr,
            out: ktr8,
            m: d_h,
            n: ktr_cols,
            shift: 0,
            in1_bits: 8,
            out_bits: 8,
        })),
        // V_{kv_h} = X·Wv[:,kv_h] (the cached V write + the v8 handling
        // follow the re-pack chain, below).
        proj(wv, v32),
    ]);
    if let CacheMode::Prefill { max_seq } | CacheMode::Decode { max_seq } = cache_mode {
        if decode {
            // The decode V write: v8 is NOT a stream (the O mm reads the V
            // cache), so the SS quantize keeps a FULL bank tenant the
            // aux-step store rides directly — no one-shot needed.
            a1_body.push(PrimOp::Vec(scale_shift_op(v32, v8, m, d_h, qkv_shift)));
            a1_body.push(PrimOp::CacheWrite(CacheWrite {
                src: v8,
                dst: vc,
                m,
                row_off: 0,
                iter_step: max_seq,
                kv_pos: true,
            }));
        } else {
            // Cached V write: the one-shot quantize (v8o) feeds the aux-step
            // store into the stacked cache's iteration-t window. The v8
            // stream write-back below re-quantizes v32 into v8 (the O
            // matmul's B reads v8's region, and a stream write-back drops
            // its bank tenant, so the cache store needs its own A8 source).
            let v8o = Tensor::intern(tensors, &format!("v8o{li}"), m, d_h, 8, Domain::A8);
            a1_body.push(PrimOp::Vec(scale_shift_op(v32, v8o, m, d_h, qkv_shift)));
            a1_body.push(PrimOp::CacheWrite(CacheWrite {
                src: v8o,
                dst: vc,
                m,
                row_off: 0,
                iter_step: max_seq,
                kv_pos: true,
            }));
        }
    }
    if !decode {
        // The v8 stream write-back at the A1 base (the group's V at rows
        // [kv_h*g*R, ...)) — Single/Prefill only (decode's v8 is the
        // body-internal quantize source above).
        a1_body.push(PrimOp::Vec(scale_shift_op(v32, v8, m, d_h, qkv_shift)));
    }
    a1_body.push(PrimOp::Loop {
        count: g,
        streams: vec![StreamSpec {
            tensor: o8,
            row_advance: r,
            col_advance: 0,
        }],
        weight_off_step: d_h,
        body: a2_body,
    });
    let a1_streams = match cache_mode {
        CacheMode::Decode { max_seq } => vec![
            // The stacked K/V caches: READ-ONLY A1 streams (the group
            // window — ra = max_seq rows per group iteration; the decode's
            // A1 delta is max_seq·d_h).
            StreamSpec {
                tensor: kc,
                row_advance: max_seq,
                col_advance: 0,
            },
            StreamSpec {
                tensor: vc,
                row_advance: max_seq,
                col_advance: 0,
            },
            // The cache re-pack: the A1 write-back stores d_h rows per
            // group iteration at the ra = d_h base (the step
            // d_h·max_seq = the A1 delta), the A2 S mm reads the group's
            // d_h whole region rows as its B.
            StreamSpec {
                tensor: ktr8,
                row_advance: d_h,
                col_advance: 0,
            },
            StreamSpec {
                tensor: o8,
                row_advance: g * r,
                col_advance: 0,
            },
        ],
        _ => vec![
            StreamSpec {
                tensor: o8,
                row_advance: g * r,
                col_advance: 0,
            },
            StreamSpec {
                tensor: v8,
                row_advance: g * r,
                col_advance: 0,
            },
            StreamSpec {
                tensor: ktr8,
                row_advance: k_rows,
                col_advance: 0,
            },
        ],
    };
    ops.push(PrimOp::Loop {
        count: kv_heads,
        streams: a1_streams,
        weight_off_step: g * d_h,
        body: a1_body,
    });

    // ---- Loop B: pass B — Y += o8_h · Wo[:, h] ------------------------------
    // The resident accumulator Y (zero_acc = false): the pre-frame zero
    // C-load one-shot zero-initializes its C tenant, the body matmul's SRAM
    // RMW-add accumulates across the head iterations (the golden's carrying
    // contract). Single-matmul body (the 5d-2 constraint). b_off = 0: the
    // stepping frame carries the head's Wo block.
    ops.push(PrimOp::Loop {
        count: heads,
        streams: vec![StreamSpec {
            tensor: o8,
            row_advance: r,
            col_advance: 0,
        }],
        weight_off_step: d_h,
        body: vec![PrimOp::MatMul(MatMul {
            a: o8,
            b: wo,
            c: y,
            m,
            n: d,
            k: d_h,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight,
            zero_acc: false,
        })],
    });

    // Final quantization of the accumulated Y (Int32 -> Int8 output): the
    // qkv shift reuse — both are k=d accumulator shifts, and the O
    // accumulator's residual-domain level (~STAT_TARGET_Y8) sits within a
    // factor of two of the qkv calibration's input-rms assumption
    // (STAT_ACT_RMS), so the reuse lands y8 within ~±1 shift of its own
    // calibration target (the residual-add domain; the golden
    // float-reference test pins it live).
    let y8 = Tensor::intern(tensors, &format!("y8{li}"), m, d, 8, Domain::A8);
    ops.push(PrimOp::Vec(scale_shift_op(y, y8, m, d, qkv_shift)));
    Ok((y8, None))
}

// ---- gated delta net ------------------------------------------------------

/// GatedDeltaNet{m,d,heads} -> per-head weight-sliced Q/K/V projections +
/// the per-step recurrence loop (doc §5.1). Per head `h`, with
/// `d_h = d/heads`:
///
/// - `Q_h/K_h/V_h = X·W{q,k,v}[:,h]` (m, d_h, k=d), each quantized by a
///   `ScaleShift` (`shift_to_bits(d, 8)`);
/// - `k̂ = L2norm(k)`: `Extend` k8 -> k8c (Int8-in-C), `L2Norm` in place,
///   `ScaleShift(0)` k8c -> k8n (the doc §5.1 "norm the quantized Int8"
///   convention);
/// - a `PrimOp::Loop` over the `m` steps with the stream tensors
///   q8/k8n/v8/o8 (iteration row `t` is the step's row of each (m, d_h)
///   region) and the d_h x d_h state `S` (zero-initialized: an unproduced
///   body read). The body, per step:
///   `p32 = S·k̂` (d_h,1,d_h); `p8 = SS(p32, shift_to_bits(d_h,8))`;
///   `p8 ← v8 − p8` (that is −e, in place); `corr32 = p8·k̂ᵀ` (d_h,d_h,1);
///   `corr8 = SS(corr32, shift_to_bits(1,8))`; `S ← S + corr8` (the delta
///   update `S ← S − e·k̂ᵀ`, in place); `S_C = Extend(S)`;
///   `S_C ← scale8(S_C, u)` (the gated decay, `u = (g8 + 128) & 0x7F < 128`
///   from the layer's one seeded Int8 draw); `S = SS(S_C, 0)`;
///   `o32 = S·q` (d_h,1,d_h); `o8[t] = SS(o32, shift_to_bits(d_h,8))` (the
///   stream write-back);
/// - pass B per head: `Y += o8_h·Wo[:,h]` (m, d, k=d_h) into one shared C
///   tensor (3D-tiled; the scheduler C-load/C-store-strips the running sum
///   between heads when d > pe_cols). The final `ScaleShift` quantizes Y
///   to the A8 output.
///
/// The per-head form above is the **unrolled fallback**. Behind the
/// geometry gate in [`lower_gdn`] (plan Phase 5d-4 — `Single` cache mode,
/// `d_h % beat == 0`, every projection / recurrence matmul single-tile),
/// [`lower_gdn_head_loops`] emits the **head-loop** form instead: TWO head
/// loops (pass A + the nested time loop; pass B alone with the resident
/// accumulator) — O(1) ops per layer regardless of `heads` (doc §5.1).
struct GdnLayer {
    m: u32,
    d: u32,
    heads: u32,
    weight: Precision,
}

#[allow(clippy::too_many_arguments)] // tensors/ops/li/x/cur_k/seed/cache_mode/gdn
fn lower_gdn(
    tensors: &mut Vec<Tensor>,
    ops: &mut Vec<PrimOp>,
    li: usize,
    x: u32,
    cur_k: Option<u32>,
    seed: u64,
    cache_mode: CacheMode,
    cfg: &HwConfig,
    gdn: GdnLayer,
) -> Result<(u32, Option<u32>)> {
    let GdnLayer {
        m,
        d,
        heads,
        weight,
    } = gdn;
    if d % heads != 0 {
        bail!("GatedDeltaNet: d={d} must be divisible by heads={heads}");
    }
    let d_h = d / heads;
    // The head-loop lowering (plan Phase 5d-4) vs the unrolled per-head op
    // list: the looped path emits O(1) ops per layer regardless of `heads`
    // (the uop-ROM invariant) but needs every projection / recurrence matmul
    // to be a single body tile and the packed streams beat-aligned:
    // - `Single` cache mode only — a cached GDN's per-head persistent states
    //   don't fit one shared loop state (the unrolled fallback keeps them);
    // - `d_h % beat == 0` — the packed stream's stride == cols, so the frame
    //   step (`row_advance * stride`) and the golden's row base
    //   (`row_advance * cols`) agree (the stream-A / whole-block rules);
    // - `d <= pe_cols` — the pass-B matmul's C output (Y, d wide) and the
    //   stream width are single-column-tile;
    // - `d <= min(pe_rows, a_depth, w_depth)` — the pass-A matmul's
    //   reduction depth k = d is a single k-tile;
    // - `m <= min(pe_rows, a_depth, c_depth)` — the pass-A matmul's M depth.
    let beat = cfg.dma_bus_bits / 8;
    let looped = matches!(cache_mode, CacheMode::Single)
        && d_h % beat == 0
        && d <= cfg.pe_cols
        && d <= cfg
            .pe_rows
            .min(cfg.a_slice_depth())
            .min(cfg.w_slice_depth())
        && m <= cfg
            .pe_rows
            .min(cfg.a_slice_depth())
            .min(cfg.c_slice_depth());
    if looped {
        return lower_gdn_head_loops(tensors, ops, li, x, cur_k, seed, weight, m, d, heads, d_h);
    }
    let x = ensure_a8(tensors, ops, x, cur_k, &format!("ax{li}"))?;
    let wq = intern_weight(tensors, &format!("wq{li}"), d, d);
    let wk = intern_weight(tensors, &format!("wk{li}"), d, d);
    let wv = intern_weight(tensors, &format!("wv{li}"), d, d);
    let wo = intern_weight(tensors, &format!("wo{li}"), d, d);
    let y = Tensor::intern(tensors, &format!("y{li}"), m, d, 32, Domain::C);
    let proj_shift = fp::shift_to_bits(d, 8);
    let body_shift = fp::shift_to_bits(d_h, 8);
    // One seeded Int8 draw per layer (doc §5.1): the decay gate
    // u = (g8 + 128) & 0x7F lies in [0, 127] (a strict contraction). The
    // salt 2^32 + li can never coincide with a flattened matmul op index,
    // so the draw is independent of every weight draw.
    let g8 = XorShift64::new(XorShift64::weight_seed(
        seed,
        (1u64 << 32).wrapping_add(li as u64),
    ))
    .int8();
    let u = ((g8 + 128) & 0x7F) as u8;

    let mut o8_by_head: Vec<u32> = Vec::new();
    for h in 0..heads {
        let tag = format!("{li}_{h}");
        let q32 = Tensor::intern(tensors, &format!("q32{tag}"), m, d_h, 32, Domain::C);
        let q8 = Tensor::intern(tensors, &format!("q8{tag}"), m, d_h, 8, Domain::A8);
        let k32 = Tensor::intern(tensors, &format!("k32{tag}"), m, d_h, 32, Domain::C);
        let k8 = Tensor::intern(tensors, &format!("k8{tag}"), m, d_h, 8, Domain::A8);
        let k8c = Tensor::intern(tensors, &format!("k8c{tag}"), m, d_h, 8, Domain::C);
        let k8n = Tensor::intern(tensors, &format!("k8n{tag}"), m, d_h, 8, Domain::A8);
        let v32 = Tensor::intern(tensors, &format!("v32{tag}"), m, d_h, 32, Domain::C);
        let v8 = Tensor::intern(tensors, &format!("v8{tag}"), m, d_h, 8, Domain::A8);
        // Per-step body tensors: the d_h x d_h state S and the body-only
        // intermediates (never staged). The single-pass state is unproduced
        // (the zero state); a cached program's state is a persistent region
        // shared by the prefill and decode subroutines (the prefill pass
        // creates it, the decode pass finds it — the scheduler A-loads it
        // before the loop and A-stores it after, so the state carries across
        // runs in one `ext` image).
        let s = if matches!(cache_mode, CacheMode::Single) {
            Tensor::intern(tensors, &format!("s{tag}"), d_h, d_h, 8, Domain::A8)
        } else {
            intern_persistent(tensors, &format!("s{tag}"), d_h, d_h)
        };
        let o8 = Tensor::intern(tensors, &format!("o8{tag}"), m, d_h, 8, Domain::A8);
        let p32 = Tensor::intern(tensors, &format!("p32{tag}"), d_h, 1, 32, Domain::C);
        let p8 = Tensor::intern(tensors, &format!("p8{tag}"), d_h, 1, 8, Domain::A8);
        let corr32 = Tensor::intern(tensors, &format!("corr32{tag}"), d_h, d_h, 32, Domain::C);
        let corr8 = Tensor::intern(tensors, &format!("corr8{tag}"), d_h, d_h, 8, Domain::A8);
        let sc = Tensor::intern(tensors, &format!("sc{tag}"), d_h, d_h, 32, Domain::C);
        let o32 = Tensor::intern(tensors, &format!("o32{tag}"), d_h, 1, 32, Domain::C);

        // Q_h / K_h (+ the L2-normalized k̂) / V_h projections.
        ops.push(PrimOp::MatMul(MatMul {
            a: x,
            b: wq,
            c: q32,
            m,
            n: d_h,
            k: d,
            a_off: 0,
            b_off: h * d_h,
            c_off: 0,
            weight,
            zero_acc: true,
        }));
        ops.push(PrimOp::Vec(scale_shift_op(q32, q8, m, d_h, proj_shift)));
        ops.push(PrimOp::MatMul(MatMul {
            a: x,
            b: wk,
            c: k32,
            m,
            n: d_h,
            k: d,
            a_off: 0,
            b_off: h * d_h,
            c_off: 0,
            weight,
            zero_acc: true,
        }));
        ops.push(PrimOp::Vec(scale_shift_op(k32, k8, m, d_h, proj_shift)));
        // k̂ on the quantized Int8 values (doc §5.1): Int8-in-C, in place.
        ops.push(PrimOp::Vec(vec_op(VecOpSpec {
            kind: VecKind::Extend,
            in1: k8,
            out: k8c,
            m,
            n: d_h,
            shift: 0,
            in1_bits: 8,
            out_bits: 8,
        })));
        ops.push(PrimOp::Vec(vec_op(VecOpSpec {
            kind: VecKind::L2Norm,
            in1: k8c,
            out: k8c,
            m,
            n: d_h,
            shift: 0,
            in1_bits: 8,
            out_bits: 8,
        })));
        ops.push(PrimOp::Vec(scale_shift_op(k8c, k8n, m, d_h, 0)));
        ops.push(PrimOp::MatMul(MatMul {
            a: x,
            b: wv,
            c: v32,
            m,
            n: d_h,
            k: d,
            a_off: 0,
            b_off: h * d_h,
            c_off: 0,
            weight,
            zero_acc: true,
        }));
        ops.push(PrimOp::Vec(scale_shift_op(v32, v8, m, d_h, proj_shift)));

        // The per-step recurrence: one hardware loop over the m steps. The
        // body matmuls' C outputs are fresh every iteration (the
        // zero-accumulation contract, doc §5.1); S carries across.
        let bmm = |a: u32, b: u32, c: u32, n: u32, k: u32| {
            PrimOp::MatMul(MatMul {
                a,
                b,
                c,
                m: d_h,
                n,
                k,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight,
                zero_acc: true,
            })
        };
        let body = vec![
            bmm(s, k8n, p32, 1, d_h), // p = S·k̂
            PrimOp::Vec(scale_shift_op(p32, p8, d_h, 1, body_shift)),
            PrimOp::Vec(VecOp {
                kind: VecKind::Sub,
                in1: v8,
                in2: p8,
                out: p8,
                m: d_h,
                n: 1,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: 0,
                in1_bits: 8,
                in2_bits: 8,
                out_bits: 8,
                pos: 0,
                kv_mask: false,
            }), // p8 ← v − p = −e, in place
            bmm(p8, k8n, corr32, d_h, 1), // e′·k̂ᵀ (rank 1)
            PrimOp::Vec(scale_shift_op(
                corr32,
                corr8,
                d_h,
                d_h,
                fp::shift_to_bits(1, 8),
            )),
            PrimOp::Vec(VecOp {
                kind: VecKind::Add,
                in1: corr8,
                in2: s,
                out: s,
                m: d_h,
                n: d_h,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: 0,
                in1_bits: 8,
                in2_bits: 8,
                out_bits: 8,
                pos: 0,
                kv_mask: false,
            }), // S ← S − e·k̂ᵀ (the delta update), in place
            PrimOp::Vec(vec_op(VecOpSpec {
                kind: VecKind::Extend,
                in1: s,
                out: sc,
                m: d_h,
                n: d_h,
                shift: 0,
                in1_bits: 8,
                out_bits: 8,
            })),
            PrimOp::Vec(vec_op(VecOpSpec {
                kind: VecKind::Scale,
                in1: sc,
                out: sc,
                m: d_h,
                n: d_h,
                shift: u as u32,
                in1_bits: 32,
                out_bits: 32,
            })), // S ← S ⊙ (u/128), the gated decay, in place
            PrimOp::Vec(scale_shift_op(sc, s, d_h, d_h, 0)),
            bmm(s, q8, o32, 1, d_h), // o = S·q
            PrimOp::Vec(scale_shift_op(o32, o8, d_h, 1, body_shift)), // o8[t] = o (stream)
        ];
        ops.push(PrimOp::Loop {
            count: m,
            // The time recurrence steps one row per iteration of each
            // stream (the flat `row_advance = 1` contract); the body
            // matmuls read stream B (no W-domain block to step).
            streams: [q8, k8n, v8, o8]
                .into_iter()
                .map(|tensor| StreamSpec {
                    tensor,
                    row_advance: 1,
                    col_advance: 0,
                })
                .collect(),
            weight_off_step: 0,
            body,
        });
        o8_by_head.push(o8);
    }

    // Pass B: Y = sum_h o8_h·Wo[:,h]  (m, d, k=d_h), accumulated in one C
    // tensor — the same protocol as FusedAttention pass B (the o8 regions
    // are staged off-chip by the loop's per-iteration A-stores).
    for (h, o8) in o8_by_head.iter().enumerate() {
        ops.push(PrimOp::MatMul(MatMul {
            a: *o8,
            b: wo,
            c: y,
            m,
            n: d,
            k: d_h,
            a_off: 0,
            b_off: (h as u32) * d_h,
            c_off: 0,
            weight,
            zero_acc: true,
        }));
    }
    let y8 = Tensor::intern(tensors, &format!("y8{li}"), m, d, 8, Domain::A8);
    ops.push(PrimOp::Vec(scale_shift_op(y, y8, m, d, proj_shift)));
    Ok((y8, None))
}

/// The GDN head-loop lowering (plan Phase 5d-4) — the geometry-gated fast
/// path of [`lower_gdn`]: TWO head loops wrap the whole layer, so the op
/// count is O(1) in `heads` (the uop-ROM invariant):
///
/// - **loop 1** (count = heads; streams = the packed `q8`/`k8n`/`v8`/`o8`
///   at `row_advance = R`, `weight_off_step = d_h`) carries pass A — the
///   per-head q/k/v projections with their stepping W-loads (`b_off = 0`:
///   the frame steps the head block, the golden accumulates `h·d_h` into
///   `b_off_extra`) — the whole-block stream write-backs, and the nested
///   time Loop (the existing 11-op recurrence body over the `m` steps, the
///   packed streams at `row_advance = 1` riding both frames: row base
///   `h·R + t`). The per-head state `S` is ONE shared tensor: the nested
///   level's one-shot zero A-load re-zeros it per head iteration (plan
///   Phase 5d-1), mirroring the unrolled per-head states' zero start.
/// - **loop 2** (count = heads; stream = the packed `o8` at `row_advance
///   = R`, `weight_off_step = d_h`) carries pass B alone — the single
///   matmul `Y += o8_h · Wo[:, h]` with the resident accumulator `Y`
///   (`zero_acc = false`, the pre-frame zero C-load one-shot): the
///   single-matmul body keeps the resident accumulator's C tenant from
///   being clobbered (the 5d-2 constraint), which is why pass A lives in
///   loop 1 instead.
///
/// The packed streams are `(heads·R, d_h)` with `R = max(m, d)`: head `h`
/// owns region rows `[h·R, h·R + m)`. `R ≥ d` pitches the stepping weight
/// regions to the frame delta `B = R·d_h` (the plan's HeadSliced pitch =
/// `beat_pad(max(B, natural))` = `B` under the gate `d_h % beat == 0`), so
/// the W-load step and the stream step agree (frame uniformity); `R ≥ m`
/// keeps the head blocks disjoint. The pass-A A operand `x` rides the
/// one-shot staging + in-body iteration-invariant A-load (the scheduler's
/// plain-read path): the time loop clobbers its row-0 window every head
/// iteration, so it re-loads per head.
#[allow(clippy::too_many_arguments)] // tensors/ops/li/x/cur_k/seed/weight + the layer dims
fn lower_gdn_head_loops(
    tensors: &mut Vec<Tensor>,
    ops: &mut Vec<PrimOp>,
    li: usize,
    x: u32,
    cur_k: Option<u32>,
    seed: u64,
    weight: Precision,
    m: u32,
    d: u32,
    heads: u32,
    d_h: u32,
) -> Result<(u32, Option<u32>)> {
    let x = ensure_a8(tensors, ops, x, cur_k, &format!("ax{li}"))?;
    let wq = intern_weight(tensors, &format!("wq{li}"), d, d);
    let wk = intern_weight(tensors, &format!("wk{li}"), d, d);
    let wv = intern_weight(tensors, &format!("wv{li}"), d, d);
    let wo = intern_weight(tensors, &format!("wo{li}"), d, d);
    let y = Tensor::intern(tensors, &format!("y{li}"), m, d, 32, Domain::C);
    let proj_shift = fp::shift_to_bits(d, 8);
    let body_shift = fp::shift_to_bits(d_h, 8);
    // One seeded Int8 draw per layer (doc §5.1) — identical to the unrolled
    // path (same seed salt), so the decay gate `u` matches bit-for-bit.
    let g8 = XorShift64::new(XorShift64::weight_seed(
        seed,
        (1u64 << 32).wrapping_add(li as u64),
    ))
    .int8();
    let u = ((g8 + 128) & 0x7F) as u8;

    // The packed head streams: (heads·R, d_h), head h at rows [h·R, h·R+m).
    let row_advance = m.max(d);
    let stream_rows = heads * row_advance;
    let q8 = Tensor::intern(tensors, &format!("q8{li}"), stream_rows, d_h, 8, Domain::A8);
    let k8n = Tensor::intern(
        tensors,
        &format!("k8n{li}"),
        stream_rows,
        d_h,
        8,
        Domain::A8,
    );
    let v8 = Tensor::intern(tensors, &format!("v8{li}"), stream_rows, d_h, 8, Domain::A8);
    let o8 = Tensor::intern(tensors, &format!("o8{li}"), stream_rows, d_h, 8, Domain::A8);

    // The shared per-head intermediates (O(1) tensors, not O(heads)): the
    // pass-A C outputs (fresh every head iteration — zero-accumulated) and
    // the time loop's state + body tensors.
    let q32 = Tensor::intern(tensors, &format!("q32{li}"), m, d_h, 32, Domain::C);
    let k32 = Tensor::intern(tensors, &format!("k32{li}"), m, d_h, 32, Domain::C);
    let k8 = Tensor::intern(tensors, &format!("k8{li}"), m, d_h, 8, Domain::A8);
    let k8c = Tensor::intern(tensors, &format!("k8c{li}"), m, d_h, 8, Domain::C);
    let v32 = Tensor::intern(tensors, &format!("v32{li}"), m, d_h, 32, Domain::C);
    let s = Tensor::intern(tensors, &format!("s{li}"), d_h, d_h, 8, Domain::A8);
    let p32 = Tensor::intern(tensors, &format!("p32{li}"), d_h, 1, 32, Domain::C);
    let p8 = Tensor::intern(tensors, &format!("p8{li}"), d_h, 1, 8, Domain::A8);
    let corr32 = Tensor::intern(tensors, &format!("corr32{li}"), d_h, d_h, 32, Domain::C);
    let corr8 = Tensor::intern(tensors, &format!("corr8{li}"), d_h, d_h, 8, Domain::A8);
    let sc = Tensor::intern(tensors, &format!("sc{li}"), d_h, d_h, 32, Domain::C);
    let o32 = Tensor::intern(tensors, &format!("o32{li}"), d_h, 1, 32, Domain::C);

    // ---- loop 1: pass A + the nested time loop ----------------------------
    // The per-head projections (b_off = 0: the stepping frame carries the
    // head's weight block — the golden adds h·d_h via b_off_extra).
    let proj = |b: u32, c: u32| {
        PrimOp::MatMul(MatMul {
            a: x,
            b,
            c,
            m,
            n: d_h,
            k: d,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight,
            zero_acc: true,
        })
    };
    // The time recurrence body — the unrolled path's 11 ops verbatim, over
    // the packed streams (row base h·R + t rides both frames).
    let bmm = |a: u32, b: u32, c: u32, n: u32, k: u32| {
        PrimOp::MatMul(MatMul {
            a,
            b,
            c,
            m: d_h,
            n,
            k,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight,
            zero_acc: true,
        })
    };
    let time_body = vec![
        bmm(s, k8n, p32, 1, d_h), // p = S·k̂
        PrimOp::Vec(scale_shift_op(p32, p8, d_h, 1, body_shift)),
        PrimOp::Vec(VecOp {
            kind: VecKind::Sub,
            in1: v8,
            in2: p8,
            out: p8,
            m: d_h,
            n: 1,
            off1: 0,
            off2: 0,
            off_out: 0,
            shift: 0,
            in1_bits: 8,
            in2_bits: 8,
            out_bits: 8,
            pos: 0,
            kv_mask: false,
        }), // p8 ← v − p = −e, in place
        bmm(p8, k8n, corr32, d_h, 1), // e′·k̂ᵀ (rank 1)
        PrimOp::Vec(scale_shift_op(
            corr32,
            corr8,
            d_h,
            d_h,
            fp::shift_to_bits(1, 8),
        )),
        PrimOp::Vec(VecOp {
            kind: VecKind::Add,
            in1: corr8,
            in2: s,
            out: s,
            m: d_h,
            n: d_h,
            off1: 0,
            off2: 0,
            off_out: 0,
            shift: 0,
            in1_bits: 8,
            in2_bits: 8,
            out_bits: 8,
            pos: 0,
            kv_mask: false,
        }), // S ← S − e·k̂ᵀ (the delta update), in place
        PrimOp::Vec(vec_op(VecOpSpec {
            kind: VecKind::Extend,
            in1: s,
            out: sc,
            m: d_h,
            n: d_h,
            shift: 0,
            in1_bits: 8,
            out_bits: 8,
        })),
        PrimOp::Vec(vec_op(VecOpSpec {
            kind: VecKind::Scale,
            in1: sc,
            out: sc,
            m: d_h,
            n: d_h,
            shift: u as u32,
            in1_bits: 32,
            out_bits: 32,
        })), // S ← S ⊙ (u/128), the gated decay, in place
        PrimOp::Vec(scale_shift_op(sc, s, d_h, d_h, 0)),
        bmm(s, q8, o32, 1, d_h),                                  // o = S·q
        PrimOp::Vec(scale_shift_op(o32, o8, d_h, 1, body_shift)), // o8[t] = o (stream)
    ];
    let body = vec![
        proj(wq, q32),
        PrimOp::Vec(scale_shift_op(q32, q8, m, d_h, proj_shift)),
        proj(wk, k32),
        PrimOp::Vec(scale_shift_op(k32, k8, m, d_h, proj_shift)),
        // k̂ on the quantized Int8 values (doc §5.1): Int8-in-C, in place.
        PrimOp::Vec(vec_op(VecOpSpec {
            kind: VecKind::Extend,
            in1: k8,
            out: k8c,
            m,
            n: d_h,
            shift: 0,
            in1_bits: 8,
            out_bits: 8,
        })),
        PrimOp::Vec(vec_op(VecOpSpec {
            kind: VecKind::L2Norm,
            in1: k8c,
            out: k8c,
            m,
            n: d_h,
            shift: 0,
            in1_bits: 8,
            out_bits: 8,
        })),
        PrimOp::Vec(scale_shift_op(k8c, k8n, m, d_h, 0)),
        proj(wv, v32),
        PrimOp::Vec(scale_shift_op(v32, v8, m, d_h, proj_shift)),
        // The per-step recurrence (the nested time loop).
        PrimOp::Loop {
            count: m,
            streams: [q8, k8n, v8, o8]
                .into_iter()
                .map(|tensor| StreamSpec {
                    tensor,
                    row_advance: 1,
                    col_advance: 0,
                })
                .collect(),
            weight_off_step: 0,
            body: time_body,
        },
    ];
    ops.push(PrimOp::Loop {
        count: heads,
        streams: [q8, k8n, v8, o8]
            .into_iter()
            .map(|tensor| StreamSpec {
                tensor,
                row_advance,
                col_advance: 0,
            })
            .collect(),
        weight_off_step: d_h,
        body,
    });

    // ---- loop 2: pass B — Y += o8_h · Wo[:, h] -----------------------------
    // The resident accumulator Y (zero_acc = false): the pre-frame zero
    // C-load one-shot zero-initializes its C tenant, the body matmul's SRAM
    // RMW-add accumulates across the head iterations (the golden's carrying
    // contract, doc §5.1). Single-matmul body (the 5d-2 constraint — pass A
    // lives in loop 1 so it cannot clobber Y's C tenant). b_off = 0: the
    // stepping frame carries the head's Wo block.
    ops.push(PrimOp::Loop {
        count: heads,
        streams: vec![StreamSpec {
            tensor: o8,
            row_advance,
            col_advance: 0,
        }],
        weight_off_step: d_h,
        body: vec![PrimOp::MatMul(MatMul {
            a: o8,
            b: wo,
            c: y,
            m,
            n: d,
            k: d_h,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight,
            zero_acc: false,
        })],
    });

    let y8 = Tensor::intern(tensors, &format!("y8{li}"), m, d, 8, Domain::A8);
    ops.push(PrimOp::Vec(scale_shift_op(y, y8, m, d, proj_shift)));
    Ok((y8, None))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn graph(layers: Vec<LayerSpec>) -> ModelGraph {
        ModelGraph {
            name: "t".into(),
            max_seq_len: None,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            seed: 7,
            layers,
        }
    }

    /// The 8x8 Int8 test geometry (the compiler e2e config).
    fn cfg() -> HwConfig {
        HwConfig {
            model: "lowering-test".into(),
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

    fn int8_mm(m: u32, n: u32, k: u32) -> LayerSpec {
        LayerSpec::MatMul {
            m,
            n,
            k,
            weight: Precision::Int8,
            act: Precision::Int8,
        }
    }

    fn vec_kind(p: &Program, idx: usize) -> VecKind {
        match p.ops()[idx] {
            PrimOp::Vec(v) => v.kind,
            _ => panic!("op {idx} is not a vec op"),
        }
    }

    #[test]
    fn matmul_lowering() {
        let p = lower(&graph(vec![int8_mm(32, 16, 8)]), &cfg()).expect("lowers");
        assert_eq!(p.ops().len(), 1);
        assert_eq!(p.tensors.len(), 3); // x_in, w0, c0
        match p.ops()[0] {
            PrimOp::MatMul(mm) => {
                assert_eq!((mm.m, mm.n, mm.k), (32, 16, 8));
                assert_eq!(mm.weight, Precision::Int8);
            }
            _ => panic!("expected matmul"),
        }
        assert_eq!(p.input(), 0);
        assert_eq!(p.output(), 2);
    }

    /// The RoPE-base invariant: the lowered program carries the graph's
    /// base (the golden rotates at it) and the config must carry the same
    /// one (the FREQ ROM is built from it) — a hand-mixed model/config
    /// pair is a compile error, not a silent golden != RTL divergence.
    #[test]
    fn lower_rejects_mismatched_rope_base() {
        let g = graph(vec![int8_mm(32, 16, 8)]);
        assert_eq!(g.rope_freq_base, sdac_ir::fp::ROPE_THETA_BASE);
        // The matching pair lowers, and the program carries the base.
        let p = lower(&g, &cfg()).expect("lowers");
        assert_eq!(p.rope_freq_base, g.rope_freq_base);
        // A config from another model's design (different base) bails.
        let mut cfg2 = cfg();
        cfg2.rope_freq_base = 500_000.0;
        let err = lower(&g, &cfg2).expect_err("mismatched base");
        assert!(
            err.to_string().contains("rope_freq_base"),
            "error names the field: {err}"
        );
        // The cached path enforces the same invariant.
        let mut g_cached = g.clone();
        g_cached.max_seq_len = Some(8);
        g_cached.rope_freq_base = 500_000.0;
        let err = lower_cached(&g_cached, &cfg(), 8, 8).expect_err("mismatched base");
        assert!(err.to_string().contains("rope_freq_base"));
        // ... and the matching cached pair lowers with the base carried.
        let p = lower_cached(&g_cached, &cfg2, 8, 8).expect("lowers");
        assert_eq!(p.rope_freq_base, 500_000.0);
    }

    /// Standalone RoPE lowers to ONE head loop (a column stream), not an
    /// unrolled per-head op list — the O(layers) uop-ROM invariant at the
    /// lowering level: one `PrimOp::Loop` op per layer regardless of
    /// `heads`, stepping `col_advance = d_h` columns per iteration over the
    /// (m, d) A8 tensor. The body is one in-place RoPE at the iteration-0
    /// column 0 (`off1 = off_out = 0` — the column offset rides the frame
    /// stepping); the position is `row + pos_offset`.
    #[test]
    fn rope_lowers_to_head_loop() {
        for &heads in &[1, 2, 4] {
            let d_h = 8 / heads;
            let p = lower(
                &graph(vec![LayerSpec::RoPE {
                    m: 8,
                    d: 8,
                    heads,
                    rope_dim: 2,
                    pos_offset: 3,
                }]),
                &cfg(),
            )
            .expect("lowers");
            assert_eq!(
                p.ops().len(),
                1,
                "heads={heads}: one loop op, not {heads} unrolled RoPE ops"
            );
            match &p.ops()[0] {
                PrimOp::Loop {
                    count,
                    streams,
                    weight_off_step,
                    body,
                } => {
                    assert_eq!(*count, heads);
                    assert_eq!(*weight_off_step, 0);
                    assert_eq!(streams.len(), 1);
                    assert_eq!(streams[0].row_advance, 0);
                    assert_eq!(streams[0].col_advance, d_h);
                    assert_eq!(body.len(), 1);
                    match &body[0] {
                        PrimOp::Vec(v) => {
                            assert_eq!(v.kind, VecKind::RoPE);
                            assert_eq!(v.in1, v.in2);
                            assert_eq!(v.out, v.in1);
                            assert_eq!((v.m, v.n), (8, d_h));
                            assert_eq!((v.off1, v.off_out), (0, 0));
                            assert_eq!(v.off2, 2);
                            assert_eq!(v.pos, 3);
                        }
                        _ => panic!("expected the RoPE body op"),
                    }
                }
                _ => panic!("expected a loop"),
            }
        }
    }

    /// The head loop's uop count is constant in the head count (the O(layers)
    /// invariant at the schedule level): heads=2 and heads=4 emit the same
    /// uops (one frame + one 3-uop body), only the frame delta (the column
    /// step `col_advance = d_h`) differs.
    #[test]
    fn rope_head_loop_uop_count_constant() {
        let scheduled = |heads: u32| {
            let p = lower(
                &graph(vec![LayerSpec::RoPE {
                    m: 8,
                    d: 8,
                    heads,
                    rope_dim: 2,
                    pos_offset: 0,
                }]),
                &cfg(),
            )
            .expect("lowers");
            let plan = crate::plan::build_plan(&p, &cfg()).expect("plan");
            let s = crate::scheduler::schedule(&p, &plan, &cfg()).expect("schedule");
            let delta = s
                .uops
                .iter()
                .find(|u| u.kind == sdac_ir::microcode::UopKind::LoopBegin)
                .map(|u| u.ext_addr)
                .expect("a frame");
            (s.uops.len(), delta)
        };
        let (n2, d2) = scheduled(2);
        let (n4, d4) = scheduled(4);
        assert_eq!(n2, n4, "the uop count is constant in the head count");
        assert_eq!(d2, 4, "heads=2: delta = col_advance = d_h");
        assert_eq!(d4, 2, "heads=4: delta = col_advance = d_h");
    }

    #[test]
    fn two_matmul_inserts_quantization() {
        let p = lower(&graph(vec![int8_mm(8, 8, 8), int8_mm(8, 8, 8)]), &cfg()).expect("lowers");
        // mm, SS(quantize), mm
        assert_eq!(p.ops().len(), 3);
        match p.ops()[1] {
            PrimOp::Vec(v) => {
                assert_eq!(v.kind, VecKind::ScaleShift);
                // shift_to_bits(8, 8): range 8*16129 = 129032 -> 18 bits -> 10
                assert_eq!(v.shift, 10);
            }
            _ => panic!("expected scale_shift"),
        }
    }

    /// The SwiGLU lowering: the gate accumulator stays Int32-in-C and
    /// rescales into the SiLU domain inside the SiLU lane (the signed
    /// exponent on the uop's `scale_u` slot) — 5 ops: G32(mm),
    /// SiLU(in-place), U32(mm), SS->u8, SwiGLU. No Int16 intermediate
    /// tensor.
    #[test]
    fn swiglu_lowering_calibrated_gate_chain() {
        let p = lower(
            &graph(vec![LayerSpec::SwiGLU {
                m: 16,
                n: 8,
                weight: Precision::Int8,
                act: Precision::Int8,
            }]),
            &cfg(),
        )
        .expect("lowers");
        assert_eq!(p.ops().len(), 5);
        // The calibrated shifts (k = 2n = 16): the gate rescales into the
        // SiLU domain by the signed exponent; the up quantizes to the
        // statistical u8 target.
        let gate_a = fp::shift_to_silu(16, Precision::Int8);
        let up_shift =
            fp::shift_to_bits_stat(16, fp::STAT_ACT_RMS, Precision::Int8, fp::STAT_TARGET_U8);
        assert_eq!(gate_a, -2);
        assert_eq!(up_shift, 8);
        // The SiLU op is in place on the Int32-in-C gate region, carrying
        // the exponent (two's complement) in its shift field.
        match p.ops()[1] {
            PrimOp::Vec(v) => {
                assert_eq!(v.kind, VecKind::Silu);
                assert_eq!(v.in1, v.out, "SiLU is in place");
                assert_eq!(v.in1_bits, 32, "the gate enters SiLU as Int32-in-C");
                assert_eq!(v.shift, gate_a as u8, "the exponent rides shift");
                let in1 = &p.tensors[v.in1 as usize];
                assert_eq!(in1.bits, 32);
                assert_eq!(in1.domain, Domain::C);
            }
            _ => panic!("expected silu at op 1"),
        }
        // The up projection quantizes with the calibrated shift.
        match p.ops()[3] {
            PrimOp::Vec(v) => {
                assert_eq!(v.kind, VecKind::ScaleShift);
                assert_eq!(v.shift, up_shift as u8);
            }
            _ => panic!("expected scale_shift at op 3"),
        }
        // SwiGLU: gate from C (the SiLU output region), up + output from A
        // (u8, in place).
        match p.ops()[4] {
            PrimOp::Vec(v) => {
                assert_eq!(v.kind, VecKind::SwiGLU);
                assert_eq!(v.in2, v.out, "SwiGLU overwrites its up operand");
                assert_eq!(v.in2_bits, 8);
                let in1 = &p.tensors[v.in1 as usize];
                let in2 = &p.tensors[v.in2 as usize];
                assert_eq!(in1.domain, Domain::C);
                assert_eq!(in2.domain, Domain::A8);
            }
            _ => panic!("expected swiglu at op 4"),
        }
        assert!(
            !p.tensors.iter().any(|t| t.bits == 16),
            "no Int16 intermediate tensor"
        );
    }

    /// `BitNetFFN` (sub_norm) lowers to the SwiGLU layer's 5-op chain (the
    /// gate rescales inside the SiLU lane), then the ffn_sub_norm (Extend
    /// to Int8-in-C, in-place RmsNorm, in-place `Conv1D(K=1)` with the
    /// `1 x ffn` raw-Int8 weight `ws{li}`, shift-0 ScaleShift back to A),
    /// then the down matmul + its calibrated quantizing ScaleShift:
    /// 11 ops.
    #[test]
    fn bitnet_ffn_lowering_with_sub_norm() {
        let p = lower(
            &graph(vec![LayerSpec::BitNetFFN {
                m: 8,
                d: 8,
                ffn: 8,
                weight: Precision::Int8,
                act: Precision::Int8,
                sub_norm: true,
            }]),
            &cfg(),
        )
        .expect("lowers");
        assert_eq!(p.ops().len(), 11);
        // The gate/up chain (the SwiGLU layer's ops): SiLU in place at op
        // 1 (the lane's input rescale), the up SS at op 3, SwiGLU at op 4.
        assert_eq!(vec_kind(&p, 1), VecKind::Silu);
        assert_eq!(vec_kind(&p, 3), VecKind::ScaleShift);
        match p.ops()[4] {
            PrimOp::Vec(v) => {
                assert_eq!(v.kind, VecKind::SwiGLU);
                assert_eq!(v.in2, v.out, "SwiGLU overwrites its up operand");
                assert_eq!(v.in2_bits, 8);
                assert_eq!(p.tensors[v.in1 as usize].bits, 32, "gate is Int32-in-C");
            }
            _ => panic!("expected swiglu at op 4"),
        }
        // The sub-norm chain: Extend (A8 -> C8), RmsNorm + Conv1D in place
        // on the same C region, ScaleShift(0) back to A.
        assert_eq!(vec_kind(&p, 5), VecKind::Extend);
        match p.ops()[6] {
            PrimOp::Vec(v) => {
                assert_eq!(v.kind, VecKind::RmsNorm);
                assert_eq!(v.in1, v.out, "RmsNorm is in place");
            }
            _ => panic!("expected rmsnorm at op 6"),
        }
        let conv = match p.ops()[7] {
            PrimOp::Vec(v) => v,
            _ => panic!("expected conv1d at op 7"),
        };
        assert_eq!(conv.kind, VecKind::Conv1D);
        assert_eq!(conv.in1, conv.out, "Conv1D is in place");
        assert_eq!(conv.shift, 1, "K = 1: a pure per-column scale");
        let ws = &p.tensors[conv.in2 as usize];
        assert_eq!(ws.domain, Domain::W);
        assert_eq!((ws.rows, ws.cols), (1, 8), "the sub-norm weight is 1 x ffn");
        assert_eq!(ws.bits, 8, "the Conv1D weight path is raw Int8");
        assert_eq!(
            ws.name, "ws0",
            "the sub-norm weight is interned as ws{{li}}"
        );
        match p.ops()[8] {
            PrimOp::Vec(v) => {
                assert_eq!(v.kind, VecKind::ScaleShift);
                assert_eq!(v.shift, 0, "the shift-0 ScaleShift is the Int8 clamp");
            }
            _ => panic!("expected scale_shift at op 8"),
        }
        // The three matmuls: gate (n = ffn, k = d), up (n = ffn, k = d),
        // down (n = d, k = ffn — it reduces over the hidden).
        let mms: Vec<(u32, u32, u32)> = p
            .ops()
            .iter()
            .filter_map(|op| match op {
                PrimOp::MatMul(mm) => Some((mm.n, mm.k, mm.b)),
                _ => None,
            })
            .collect();
        assert_eq!(
            mms,
            vec![(8, 8, 1), (8, 8, 2), (8, 8, 3)],
            "gate/up (n=ffn, k=d) then down (n=d, k=ffn)"
        );
        // The final ScaleShift produces the output (the sub-norm tensors are
        // interned after y8, so the output is not the last tensor).
        let y8 = p.output();
        match p.ops()[10] {
            PrimOp::Vec(v) => assert_eq!(v.out, y8, "the final SS produces the output"),
            _ => panic!("expected scale_shift at op 10"),
        }
    }

    /// Without the sub-norm the down matmul reads the SwiGLU product
    /// (Int8-in-A) directly: 7 ops, no RmsNorm/Conv1D, and no `ws{li}`
    /// weight tensor.
    #[test]
    fn bitnet_ffn_lowering_no_sub_norm() {
        let p = lower(
            &graph(vec![LayerSpec::BitNetFFN {
                m: 8,
                d: 8,
                ffn: 8,
                weight: Precision::Int8,
                act: Precision::Int8,
                sub_norm: false,
            }]),
            &cfg(),
        )
        .expect("lowers");
        assert_eq!(p.ops().len(), 7);
        assert!(
            !p.ops().iter().any(|op| matches!(
                op,
                PrimOp::Vec(v) if v.kind == VecKind::RmsNorm || v.kind == VecKind::Conv1D
            )),
            "no sub-norm ops"
        );
        assert!(
            !p.tensors.iter().any(|t| t.name == "ws0"),
            "no sub-norm weight tensor"
        );
        // The down matmul (op 5) reads the SwiGLU output (the op-4 out, the
        // up operand overwritten in place).
        let swi_out = match p.ops()[4] {
            PrimOp::Vec(v) => v.out,
            _ => panic!("expected swiglu at op 4"),
        };
        match p.ops()[5] {
            PrimOp::MatMul(mm) => {
                assert_eq!(mm.a, swi_out, "the down matmul reads the SwiGLU product");
                assert_eq!((mm.n, mm.k), (8, 8), "down: n = d, k = ffn");
            }
            _ => panic!("expected matmul at op 5"),
        }
        // The output is the last tensor (nothing is interned after y8).
        assert_eq!(p.output(), p.tensors.len() as u32 - 1);
    }

    #[test]
    fn attention_lowering_shape() {
        let p = lower(
            &graph(vec![LayerSpec::FusedAttention {
                m: 8,
                d: 8,
                heads: 2,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: None,
                rope_dim: None,
            }]),
            &cfg(),
        )
        .expect("lowers");
        // Per-head pass A: Q(mm,ss) K(mm,ss,ext,tr,ss) V(mm,ss) S(mm)
        // SMX O(mm,ss) = 13 ops. Pass B: Y(mm) = 1 op per head.
        // Total: 2*(13+1) + final SS = 29 ops.
        assert_eq!(p.ops().len(), 29);
        // Tensors: x_in + 4 weights + y + 13 per head + y8.
        assert_eq!(p.tensors.len(), 1 + 4 + 1 + 2 * 13 + 1);
        assert_eq!(p.output(), p.tensors.len() as u32 - 1);
        // Head 0 pass A = ops 0..12, head 1 pass A = ops 13..25, pass B
        // (the per-head Y matmuls) = ops 26,27, final SS = op 28. Both Y
        // matmuls write the y C tensor (id 5: after x_in=0 and the four
        // weights), are d-wide, and reduce over d_h.
        for (idx, b_off) in [(26u32, 0u32), (27, 4)] {
            let mm = match p.ops()[idx as usize] {
                PrimOp::MatMul(mm) => mm,
                _ => panic!("expected matmul at op {idx}"),
            };
            assert_eq!(mm.c, 5, "y tensor id");
            assert_eq!(mm.n, 8, "Y is d-wide");
            assert_eq!(mm.k, 4, "Y reduces over d_h");
            assert_eq!(mm.b_off, b_off, "Y selects head's Wo block");
        }
        // The final SS reads y and produces the A8 output.
        let final_ss = match p.ops()[28] {
            PrimOp::Vec(v) => v,
            _ => panic!("expected final scale_shift at op 28"),
        };
        assert_eq!(final_ss.in1, 5);
        assert_eq!(final_ss.out, p.output());
        // Softmax outputs land in the A bank domain.
        let smx = p
            .ops()
            .iter()
            .find_map(|op| match op {
                PrimOp::Vec(v) if v.kind == VecKind::Softmax => Some(*v),
                _ => None,
            })
            .expect("softmax present");
        assert_eq!(p.tensors[smx.out as usize].domain, Domain::A8);
    }

    #[test]
    fn rmsnorm_after_matmul_inserts_extend() {
        let p = lower(
            &graph(vec![int8_mm(8, 8, 8), LayerSpec::RmsNorm { m: 8, n: 8 }]),
            &cfg(),
        )
        .expect("lowers");
        // mm, SS(quantize), Extend, RmsNorm
        assert_eq!(p.ops().len(), 4);
        assert_eq!(vec_kind(&p, 2), VecKind::Extend);
        match p.ops()[3] {
            PrimOp::Vec(v) => {
                assert_eq!(v.kind, VecKind::RmsNorm);
                assert_eq!(v.in1, v.out, "RmsNorm is in place");
            }
            _ => panic!(),
        }
        assert_eq!(p.output(), p.tensors.len() as u32 - 1);
    }

    #[test]
    fn rmsnorm_on_input_extends_directly() {
        let p = lower(&graph(vec![LayerSpec::RmsNorm { m: 8, n: 8 }]), &cfg()).expect("lowers");
        // Extend(input -> C), RmsNorm(in place)
        assert_eq!(p.ops().len(), 2);
        assert_eq!(vec_kind(&p, 0), VecKind::Extend);
        match p.ops()[0] {
            PrimOp::Vec(v) => assert_eq!(v.in1, 0, "input is the Extend source"),
            _ => panic!(),
        }
    }

    /// `RmsNormW` lowers to the plain `RmsNorm` pass plus a `Conv1D(K=1)`
    /// per-channel scale carrying a `1 x n` raw-Int8 weight tensor. On an
    /// A8 input the Extend comes first: Extend, RmsNorm, Conv1D.
    #[test]
    fn rmsnormw_on_input_extends_then_norm_then_conv1d() {
        let p = lower(
            &graph(vec![LayerSpec::RmsNormW {
                m: 8,
                n: 8,
                weight: Precision::Int8,
            }]),
            &cfg(),
        )
        .expect("lowers");
        assert_eq!(p.ops().len(), 3, "Extend, RmsNorm, Conv1D");
        assert_eq!(vec_kind(&p, 0), VecKind::Extend);
        assert_eq!(vec_kind(&p, 1), VecKind::RmsNorm);
        assert_eq!(vec_kind(&p, 2), VecKind::Conv1D);
        // The Extend produces the C region that the norm + scale act on.
        let c = match p.ops()[0] {
            PrimOp::Vec(v) => v.out,
            _ => panic!(),
        };
        match p.ops()[1] {
            PrimOp::Vec(v) => {
                assert_eq!(v.in1, c);
                assert_eq!(v.out, c, "RmsNorm is in place");
            }
            _ => panic!(),
        }
        // The Conv1D is in place on the same C region, K = 1, and its weight
        // is the interned `1 x n` Int8 W tensor.
        let conv = match p.ops()[2] {
            PrimOp::Vec(v) => v,
            _ => panic!(),
        };
        assert_eq!(conv.in1, c, "Conv1D reads the normalized C region");
        assert_eq!(conv.out, c, "Conv1D is in place");
        assert_eq!(conv.shift, 1, "K = 1: a pure per-column scale");
        let w = &p.tensors[conv.in2 as usize];
        assert_eq!(w.domain, Domain::W);
        assert_eq!((w.rows, w.cols), (1, 8), "the norm weight is 1 x n");
        assert_eq!(w.bits, 8, "the Conv1D weight path is raw Int8");
        assert_eq!(w.name, "wn0", "the norm weight is interned as wn{{li}}");
        // The output is the normalized+scaled C region (the weight tensor is
        // interned after it, so the output is not the last tensor).
        assert_eq!(p.output(), c);
    }

    /// After an Int32-C matmul, `RmsNormW` adds the quantize + Extend +
    /// RmsNorm + Conv1D ops on top of the matmul: mm, SS, Extend, RmsNorm,
    /// Conv1D.
    #[test]
    fn rmsnormw_after_matmul_inserts_extend_and_conv1d() {
        let p = lower(
            &graph(vec![
                int8_mm(8, 8, 8),
                LayerSpec::RmsNormW {
                    m: 8,
                    n: 8,
                    weight: Precision::Int8,
                },
            ]),
            &cfg(),
        )
        .expect("lowers");
        assert_eq!(p.ops().len(), 5, "mm, SS, Extend, RmsNorm, Conv1D");
        assert_eq!(vec_kind(&p, 2), VecKind::Extend);
        assert_eq!(vec_kind(&p, 3), VecKind::RmsNorm);
        assert_eq!(vec_kind(&p, 4), VecKind::Conv1D);
        // The output is the C region the Extend produced (the weight tensor
        // `wn1` is interned after it, so the output is not the last tensor).
        let c = match p.ops()[2] {
            PrimOp::Vec(v) => v.out,
            _ => panic!(),
        };
        assert_eq!(p.output(), c);
    }

    /// Golden value test: the lowered `RmsNormW` program computes, per row,
    /// `y = clamp8(w * rmsnorm(x))` — the RMS norm followed by the learned
    /// per-channel scale (the `Conv1D(K=1)` pass). The reference composes the
    /// same tested primitives the golden interpreter uses (`rmsnorm_row` per
    /// row, then `conv1d` K=1) over the seeded input and the staged weight
    /// draw, so an axis swap, a wrong op order, or a broken in-place alias
    /// would mismatch.
    #[test]
    fn rmsnormw_golden_value() {
        let m = 8u32;
        let n = 8u32;
        let p = lower(
            &graph(vec![LayerSpec::RmsNormW {
                m,
                n,
                weight: Precision::Int8,
            }]),
            &cfg(),
        )
        .expect("lowers");
        let got = crate::golden::run_seeded(&p, &cfg()).expect("golden run");

        // Reference: seeded input -> per-row RMS norm -> per-column scale.
        let x = crate::golden::input_values(&p).expect("input values");
        let normed: Vec<i32> = x.chunks(n as usize).flat_map(fp::rmsnorm_row).collect();
        // The Conv1D weight (1 x n), drawn from the seed of its consumer op —
        // the same draw `fill_ext` stages into the image (the golden reads
        // those bytes back for the K=1 multiply).
        let conv_idx = p
            .ops()
            .iter()
            .position(|op| matches!(op, PrimOp::Vec(v) if v.kind == VecKind::Conv1D))
            .expect("a Conv1D op");
        let w = crate::golden::weight_draw(&p, conv_idx, 1, n, Precision::Int8);
        let expected = fp::conv1d(&normed, m, n, &w, 1);

        assert_eq!(got.len(), expected.len());
        for (i, (g, e)) in got.iter().zip(expected.iter()).enumerate() {
            assert_eq!(g, e, "output[{i}]");
        }
    }

    #[test]
    fn l2norm_after_matmul_inserts_extend() {
        let p = lower(
            &graph(vec![int8_mm(8, 8, 8), LayerSpec::L2Norm { m: 8, n: 8 }]),
            &cfg(),
        )
        .expect("lowers");
        // mm, SS(quantize), Extend, L2Norm
        assert_eq!(p.ops().len(), 4);
        assert_eq!(vec_kind(&p, 2), VecKind::Extend);
        match p.ops()[3] {
            PrimOp::Vec(v) => {
                assert_eq!(v.kind, VecKind::L2Norm);
                assert_eq!(v.in1, v.out, "L2Norm is in place");
            }
            _ => panic!(),
        }
        assert_eq!(p.output(), p.tensors.len() as u32 - 1);
    }

    #[test]
    fn l2norm_on_input_extends_directly() {
        let p = lower(&graph(vec![LayerSpec::L2Norm { m: 8, n: 8 }]), &cfg()).expect("lowers");
        // Extend(input -> C), L2Norm(in place)
        assert_eq!(p.ops().len(), 2);
        assert_eq!(vec_kind(&p, 0), VecKind::Extend);
        match p.ops()[0] {
            PrimOp::Vec(v) => assert_eq!(v.in1, 0, "input is the Extend source"),
            _ => panic!(),
        }
    }

    #[test]
    fn softmax_after_matmul_no_pre_scale() {
        let p = lower(
            &graph(vec![int8_mm(8, 8, 8), LayerSpec::Softmax { m: 8, n: 8 }]),
            &cfg(),
        )
        .expect("lowers");
        // mm, SS(quantize)? — no: Softmax reads the Int32 C row directly,
        // so the layer lowers to mm, Softmax (C->A).
        assert_eq!(p.ops().len(), 2);
        match p.ops()[1] {
            PrimOp::Vec(v) => {
                assert_eq!(v.kind, VecKind::Softmax);
                assert_eq!(v.in1, 2, "reads the matmul's C tensor");
                assert_eq!(v.shift, 14);
                assert_eq!(p.tensors[v.out as usize].domain, Domain::A8);
            }
            _ => panic!(),
        }
    }

    #[test]
    fn matmul_after_softmax_quantizes_from_c8() {
        // Softmax output (A8) feeding a matmul passes through ensure_a8
        // unchanged (no redundant movement).
        let p = lower(
            &graph(vec![
                int8_mm(8, 8, 8),
                LayerSpec::Softmax { m: 8, n: 8 },
                int8_mm(8, 8, 8),
            ]),
            &cfg(),
        )
        .expect("lowers");
        // mm, SMX, mm
        assert_eq!(p.ops().len(), 3);
        match p.ops()[2] {
            PrimOp::MatMul(mm) => {
                assert_eq!(mm.a, p.tensors[3].id, "A operand is the softmax A8 output");
                assert_eq!(p.tensors[mm.a as usize].domain, Domain::A8);
            }
            _ => panic!(),
        }
    }

    // ---- cached (prefill + decode) lowering ------------------------------

    fn attn_gdn_graph(m: u32) -> ModelGraph {
        graph(vec![
            LayerSpec::FusedAttention {
                m,
                d: 8,
                heads: 2,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: None,
                rope_dim: None,
            },
            LayerSpec::GatedDeltaNet {
                m,
                d: 8,
                heads: 2,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
        ])
    }

    #[test]
    fn lower_cached_structure_and_schedule() {
        let p = lower_cached(&attn_gdn_graph(4), &cfg(), 4, 8).expect("lower_cached");
        // Two subroutines: prefill (m = 4) then decode (m = 1).
        assert_eq!(p.subroutines.len(), 2);
        assert_eq!(p.subroutines[0].name, "prefill");
        assert_eq!(p.subroutines[1].name, "decode");
        // The shared tensor table holds the persistent KV caches + GDN states
        // exactly once (prefill creates them, decode finds them).
        let persistent: Vec<&Tensor> = p.tensors.iter().filter(|t| t.persistent).collect();
        assert!(
            persistent.len() >= 4,
            "expected the K/V caches + GDN states, got {} persistent",
            persistent.len()
        );
        assert!(persistent.iter().all(|t| t.domain == Domain::A8));
        // Weights are shared between the two subroutines (one id each).
        let wq: Vec<&Tensor> = p.tensors.iter().filter(|t| t.name == "wq0").collect();
        assert_eq!(wq.len(), 1, "the attention Q weight is interned once");

        // The persistent regions live in the plan's contiguous front block.
        let plan = crate::plan::build_plan(&p, &cfg()).expect("plan");
        for t in &persistent {
            let r = plan.region(t.id).expect("persistent region");
            assert!(
                r.ext_addr >= plan.state_block_base
                    && r.ext_addr + r.size() <= plan.state_block_end,
                "persistent `{}` is outside the state block",
                t.name
            );
        }
        // The scheduler accepts the decode dataflow (the cache Extend A-load,
        // the V-cache B re-pack, the kv_mask softmax, the GDN state flush).
        let sched = crate::scheduler::schedule(&p, &plan, &cfg()).expect("schedule");
        assert!(!sched.uops.is_empty());
        assert_eq!(sched.subroutines.len(), 3, "boot + prefill + decode");
    }

    #[test]
    fn lower_cached_golden_prefill_decode() {
        let p = lower_cached(&attn_gdn_graph(4), &cfg(), 4, 8).expect("lower_cached");
        let plan = crate::plan::build_plan(&p, &cfg()).expect("plan");
        let mut ext = vec![0u8; crate::bundle::ext_len(&plan)];
        crate::golden::fill_ext(&mut ext, &p, &plan).expect("fill_ext");

        // Prefill at pos_offset 0: the prompt's K/V land in the caches and the
        // GDN state persists.
        let pre = crate::golden::run_sub(&p, &plan, &mut ext, 0, 0).expect("prefill");
        assert_eq!(pre.len(), (4 * 8) as usize);
        let state = &ext[plan.state_block_base as usize..plan.state_block_end as usize];
        assert!(
            state.iter().any(|&b| b != 0),
            "prefill wrote the KV caches / GDN state"
        );
        let state_after_prefill = state.to_vec();

        // Decode step 1 at pos_offset 4: attends over the cache, writes the new
        // token's K/V row, advances the GDN state. Output is (1 row x 8 cols).
        let d1 = crate::golden::run_sub(&p, &plan, &mut ext, 1, 4).expect("decode 1");
        assert_eq!(d1.len(), 8);
        let state_after_d1 = &ext[plan.state_block_base as usize..plan.state_block_end as usize];
        assert_ne!(
            state_after_prefill, state_after_d1,
            "the decode step wrote the cache / advanced the GDN state"
        );

        // Decode step 2 at pos_offset 5 (the cache carries from step 1).
        let d2 = crate::golden::run_sub(&p, &plan, &mut ext, 1, 5).expect("decode 2");
        assert_eq!(d2.len(), 8);
    }

    #[test]
    fn lower_cached_validation() {
        let g = attn_gdn_graph(4);
        // max_seq > pe_cols (8): the decode softmax would not be single-block.
        assert!(lower_cached(&g, &cfg(), 4, 9).is_err());
        // prefill_len > min(pe_rows, pe_cols) (8): the flash + cache path is
        // not lowered.
        assert!(lower_cached(&g, &cfg(), 9, 16).is_err());
        // prefill_len > max_seq.
        assert!(lower_cached(&g, &cfg(), 6, 4).is_err());
        // max_seq = 0.
        assert!(lower_cached(&g, &cfg(), 1, 0).is_err());
        // The boundary geometry (prefill_len = max_seq = pe_cols) is accepted.
        assert!(lower_cached(&g, &cfg(), 8, 8).is_ok());
    }
}
