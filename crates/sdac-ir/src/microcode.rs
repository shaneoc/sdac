//! Microcode word encoding (192 bits = 6 × u32, little-endian words).
//!
//! Layout (fields packed from bit 0 of each word):
//!
//! ```text
//! w0: op(8) | dst(8) | src(8) | flags(8)
//! w1: k_t(16) | k_off(16)      # kind-aliased (see below)
//! w2: m_off(16) | n_off(16)    # kind-aliased (see below)
//! w3: m_t(8) | n_t(8) | vec_op(4) | shift(5) | rsvd(7)
//! w4: len(32)            # bytes for DMA ops; trip count for LOOP_BEGIN
//! w5: ext_addr(32)       # offchip address (DMA ops; 4-byte-aligned for
//!                        # every op but a W-bank load — its packed sub-byte
//!                        # stream is byte-granular);
//!                        # per-iteration byte delta for LOOP_BEGIN;
//!                        # kind-aliased (see below)
//! ```
//!
//! The compiler emits these words; the `npu_top` uop sequencer consumes them.
//! For `VEC_POST`, `m_off`/`n_off` carry the region shape (m, n). For
//! `DmaLoad`, `flags[1:0]` carry the source off-chip packing mode (see the
//! `DMA_PACK_*` constants); every other op keeps `flags` as documented per
//! kind.
//!
//! Row-offset fields (bank-tenant co-location; doc §5.2): a bank may hold
//! several live tenants in disjoint row ranges. The on-chip address of a
//! row-tenant is `row counter + row offset`; the uop carries the offset for
//! the bank family it touches, kind-aliased over slots that are otherwise
//! unused by that kind:
//!
//! - DMA ops: the row offset lives in the `w1[0:16]` (`k_t`) slot and applies
//!   to the DMA's bank family (`row_off_a` / `row_off_c` / `row_off_w`;
//!   `w1[16:32]` still carries the off-chip row `stride`).
//! - `COMPUTE_TILE`: `row_off_c` lives in the `w2[0:16]` (`m_off`) slot —
//!   the C drain writes/reads rows `counter + row_off_c` (`m_off` is always
//!   0 for compute; matmuls start at C row 0).
//! - `VEC_POST` (non-RoPE): `row_off_a` in `w1[0:16]` (dst A bank),
//!   `row_off_asrc` in `w1[16:32]` (src A bank), `row_off_c` in
//!   `w5[0:16]` (C banks; `w5[23:16]` carries the `Scale` factor `u` —
//!   0 for every other op; `w5[31:24]` carries `ext_addr` for
//!   `FlashSoftmax` — the O_acc accumulator width `d_h` riding the
//!   pipe's `vec_pos` input, the rescale write masks its slices < d_h —
//!   and must be 0 for every other op).
//! - `VEC_POST` RoPE keeps its legacy `k_t`/`k_off`/`ext_addr` uses (FREQ
//!   class / rope_dim / pos_offset) and forces all row offsets to 0.
//!
//! All offsets are 0 by default, so pre-existing schedules encode
//! bit-identically.
//!
//! `LOOP_BEGIN` (op 8) pushes a loop frame: `len` is the trip count and
//! `ext_addr` is the per-iteration byte delta applied to the `ext_addr` of
//! every DMA uop launched while the frame is active (so the loop body can
//! sweep a row of a strided off-chip region). `LOOP_END` (op 9) closes the
//! innermost open frame; when its trip count has been exhausted the PC
//! back-jumps to `start − 1`. The sequencer supports up to 4 nested frames
//! (`LOOP_DEPTH`). Each DMA uop carries a 4-bit per-frame stepping-exclude
//! mask in `flags[7:4]` (see [`DMA_FRAME_MASK_BITS`]): bit f = 1 excludes
//! frame f from this uop's address stepping, so a body can mix DMAs that
//! ride different frame combinations (and iteration-invariant DMAs).

use anyhow::{Result, bail};

pub const UOP_WORDS: usize = 6;
pub const UOP_BITS: u32 = (UOP_WORDS as u32) * 32;

/// Bank ids (double-buffered pairs): W0 W1 A0 A1 C0 C1.
pub const BANK_W0: u8 = 0;
pub const BANK_W1: u8 = 1;
pub const BANK_A0: u8 = 2;
pub const BANK_A1: u8 = 3;
pub const BANK_C0: u8 = 4;
pub const BANK_C1: u8 = 5;
pub const BANK_COUNT: u8 = 6;

/// `DmaLoad` packing-mode flags (`flags[1:0]`): the source off-chip element
/// packing of a W-bank load. The DMA unpacker sign-extends each packed
/// element from its source width to the array's `weight_bits` before writing
/// the W slices, so a mixed-precision model keeps its 2x/4x DMA bandwidth
/// savings on a wider array. `0` is the raw Int8 byte stream — every
/// pre-existing A-load, C-load, and Int8 W-load (and every store) keeps
/// `flags = 0`.
///
/// - `0` = Int8 / raw bytes (1 element/byte),
/// - `1` = Int4 packed (2 weights/byte, sign-extended nibbles),
/// - `2` = Ternary packed (4 trits/byte: `0b00` = 0, `0b01` = +1,
///   `0b11` = -1).
pub const DMA_PACK_INT8: u8 = 0;
pub const DMA_PACK_INT4: u8 = 1;
pub const DMA_PACK_TERNARY: u8 = 2;

/// `DmaStore` positional flag (`flags[0]`): at launch the sequencer adds
/// `pos_offset * stride` to the uop's off-chip `ext_addr`, so a `1 x d_h`
/// K_new/V_new store lands at cache row `pos_offset` of the persistent KV
/// cache instead of row 0. Only legal on a `DmaStore` (a store's `flags` are
/// otherwise 0); `Schedule::verify` rejects it on any other kind. This bit
/// is kind-distinct from the `DmaLoad` packing mode (`flags[1:0]`), which a
/// store never carries — the two never share an op. Additive: every
/// pre-existing store keeps `flags = 0` (flag clear) and encodes unchanged.
pub const FLAG_KV_POS: u8 = 1 << 0;

/// `DmaStore` aux-step flag (`flags[1]`, store-only): the store carries its
/// OWN per-iteration byte step in its `len` field instead of riding the
/// enclosing loop frame's latched delta (`lb_delta[f]`, set from
/// `LOOP_BEGIN`'s `ext_addr`).
///
/// A looped `CacheWrite` advances the cache group pitch per head-loop
/// iteration, which is independent of the stream pitch the frame latches — so
/// the store muxes in its own step. Only legal on a `DmaStore` (a load never
/// sets it; the W-load packing-mode and A/C-load flag checks reject it). The
/// per-frame address term becomes `iter_f * len` for such a store (still
/// gated by the per-frame stepping-exclude mask, `flags[7:4]`). This bit is
/// kind-distinct from `FLAG_KV_POS` (`flags[0]`) and the frame mask
/// (`flags[7:4]`); additive: every pre-existing store keeps `flags[1] = 0`
/// and encodes unchanged.
pub const FLAG_EXT_STEP_AUX: u8 = 1 << 1;

/// Per-frame stepping-exclude mask of a DMA uop (`flags[7:4]`, DMA ops
/// only): while nested loop frames are active, a DMA's off-chip pointer
/// advances by `Σ_{f active, mask[f] == 0} iter_f · delta_f` — bit f of
/// the mask **excludes** frame f from this uop's stepping.
///
/// The mask is an EXCLUDE encoding on purpose: `0` (every pre-existing
/// DMA uop) keeps every active frame's contribution — bit-identical to
/// the unconditional `Σ iter_f · delta_f` the frames first shipped
/// with — while `0b1111` ([`DMA_FRAME_STEP_NONE`]) makes the uop
/// iteration-invariant (its address rides neither frame). An include
/// encoding could not express "no frame contributes". Inactive frames
/// hold `iter = 0`, so mask bits for frames that were never pushed
/// contribute 0 regardless.
///
/// `Schedule::verify` accepts any mask value on a `DmaLoad`/`DmaStore`
/// and rejects the bits on every other kind — except `VecPost`, which
/// kind-aliases bits [5:4] (the wide-strip mode bits + `FLAG_KV_MASK`,
/// validated per kind; bits [7:6] stay rejected there). A uop has
/// exactly one kind, so the aliasing is unambiguous.
pub const DMA_FRAME_MASK_SHIFT: u32 = 4;
/// The frame-mask bit field (`flags[7:4]`).
pub const DMA_FRAME_MASK_BITS: u8 = 0xf0;
/// Exclude every frame: the uop's off-chip address never advances inside
/// a loop body (iteration-invariant DMAs — e.g. a `CacheWrite` store
/// whose address rides the runtime `pos_offset`, not a frame).
pub const DMA_FRAME_STEP_NONE: u8 = DMA_FRAME_MASK_BITS;

/// The source element width (bits) of a `DmaLoad` packing-mode flag:
/// `8 >> flags` for the legal flags `0..=2` (the frame-mask bits
/// `flags[7:4]` are masked off before the call).
pub fn dma_pack_bits(flags: u8) -> Result<u32> {
    match flags {
        DMA_PACK_INT8 => Ok(8),
        DMA_PACK_INT4 => Ok(4),
        DMA_PACK_TERNARY => Ok(2),
        other => bail!("invalid DmaLoad packing mode {other} (flags must be 0..=2)"),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum UopKind {
    DmaLoad = 0,
    DmaStore = 1,
    ComputeTile = 2,
    VecPost = 3,
    SelfTest = 4,
    Harvest = 5,
    Nop = 6,
    Halt = 7,
    /// Push a hardware loop frame: `len` = trip count, `ext_addr` =
    /// per-iteration byte delta for the DMAs launched inside the frame
    /// that do not exclude it (see [`DMA_FRAME_MASK_BITS`]).
    LoopBegin = 8,
    /// Close the innermost open loop frame.
    LoopEnd = 9,
}

/// Maximum nesting depth of [`UopKind::LoopBegin`] frames in `uop_seq`.
/// 4 covers the deepest lowering a ModelGraph layer needs: GQA flash
/// attention nests group × head-in-group × query-tile × KV-tile.
pub const LOOP_DEPTH: u32 = 4;

impl UopKind {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(UopKind::DmaLoad),
            1 => Ok(UopKind::DmaStore),
            2 => Ok(UopKind::ComputeTile),
            3 => Ok(UopKind::VecPost),
            4 => Ok(UopKind::SelfTest),
            5 => Ok(UopKind::Harvest),
            6 => Ok(UopKind::Nop),
            7 => Ok(UopKind::Halt),
            8 => Ok(UopKind::LoopBegin),
            9 => Ok(UopKind::LoopEnd),
            other => bail!("invalid uop kind {other}"),
        }
    }
}

/// Vector-post op selectors (4 bits).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VecKind {
    ScaleShift = 0,
    /// SiLU, in place on the C bank (`src == dst`): the Int16-domain LUT
    /// math (see `ir::fp::silu16`). The `scale_u` field carries the signed
    /// input rescale exponent `a` (two's complement, −31..=+8): the lane
    /// computes `silu16(clamp16(scale(clamp_to(x, 23), a)))` (see
    /// `ir::fp::silu16_scaled`); `a = 0` is the legacy plain SiLU.
    Silu = 1,
    RmsNorm = 2,
    Softmax = 3,
    Transpose = 4,
    SwiGLU = 5,
    /// Sign-extend an A-bank region (Int8) into a C-bank region (Int32).
    /// Pure data movement (no math); `src` is the A bank, `dst` the C bank.
    Extend = 6,
    /// Squared ReLU, in place on the C bank (`src == dst`): the Int8 value
    /// of the C word is squared, shifted (round-half-up via `shift`), and
    /// clamped to Int8 (see `ir::fp::relu2`).
    Relu2 = 7,
    /// Rotary position embedding, in place on the A bank (`src == dst`):
    /// each pair of adjacent bytes (2i, 2i+1) with 2i < `rope_dim` is
    /// rotated by the position-dependent angle (see `ir::fp::rope_row`);
    /// bytes at index >= `rope_dim` pass through unchanged. ONE (m, n)
    /// strip only (no m/n strips): the pipe's pair index is the lane's
    /// A-row column and its position the A-row row, so the region must
    /// fit one A strip (n <= pe_rows, m <= a_depth — `vec_fit`). The op's
    /// `k_t`/`k_off`/`ext_addr` fields carry `log2(n / 2)` (the FREQ ROM
    /// class; n == the head dimension d_h), `rope_dim`, and `pos_offset`
    /// respectively (all are free for VEC_POST).
    RoPE = 8,
    /// Element-wise Int8 add, in place on the destination A bank
    /// (`out == in2`): `y8 = clamp8(in1 + in2)` with `in1` read from the
    /// `src` A bank and `in2` from the `dst` A bank (two distinct banks,
    /// the SwiGLU two-bank pattern with an A source).
    Add = 9,
    /// Row-wise L2 norm, in place on the C bank (`src == dst`), Int8 in /
    /// Int8 out (see `ir::fp::l2norm_row`): `ss = max(Σx², 1)`,
    /// `r = isqrt(2^40 / ss)`, `y = clamp8(x·r >> 20)`. Same two-pass
    /// (sum-of-squares, then scale) structure and wide-strip flag protocol
    /// as `RmsNorm`, but the COMPUTE dividend is the constant `2^40` (no
    /// `n` factor) and the `ss` floor is 1 (not `n`).
    L2Norm = 10,
    /// Element-wise Int8 subtract, in place on the destination A bank
    /// (`out == in2`): `y8 = clamp8(in1 − in2)` with `in1` read from the
    /// `src` A bank and `in2` from the `dst` A bank (the exact `Add`
    /// mirror; see `ir::fp::sub8`).
    Sub = 11,
    /// Element-wise Int8 scale, in place on the C bank (`src == dst`):
    /// `y8 = clamp8(x8 · u >> 7)` with `u` the unsigned 8-bit factor in
    /// the uop's `w5[23:16]` slot (`scale_u`; value `u/128` in [0, 2)) —
    /// arithmetic (toward −∞) shift, see `ir::fp::scale8`. `shift` is 0.
    Scale = 12,
    /// Depthwise causal 1-D convolution over the m (row) axis, Int8 in /
    /// Int8 out (see `ir::fp::conv1d`): `y[m][c] = clamp8(Σ_{j<K}
    /// w[j][c]·x[m−j][c])` zero-padded below row 0, `K = shift` in 1..=4
    /// (the pipe holds K−1 delay rows). `x` is a C region (`src` C bank,
    /// the uop's `row_off_c` applies to both reads and writes), the output
    /// a C region (`dst` C bank), and the `K×n` Int8 weight rows are
    /// preloaded into the A bank mirrored on the `src` C bank (C0↔A0,
    /// C1↔A1) before the first row is produced. In place (`src == dst`)
    /// is legal for every `K`: the pipe latches the next row's x before
    /// the previous row's y write, and the per-column delay rows hold the
    /// pre-write values.
    Conv1D = 13,
    /// One KV tile of the Flash Attention online-softmax recurrence (doc
    /// §2.2/§5.1, see `ir::fp::flash_attn_block`), one query row per uop
    /// (`m = 1`, the scheduler emits B_r of them per tile; the row state
    /// `(m_i, l_i)` lives in the pipe's `v_mx`/`v_se` registers across the
    /// uops — `flags = 0` holds it, [`VEC_FLAG_RESET`] on the first uop of
    /// a query block clears it to `m_i = i32::MIN` / `l_i = 0`):
    /// - reads the score row `S_ij` (Int32) from the `src` C bank at
    ///   `row_off_c` (the `n`-wide row, `n = B_c`),
    /// - updates the row state: `m_new = max(m_i, max_c S)`,
    ///   `alpha = EXP_LUT[clamp((m_new − m_i) >> shift, 0, 255)]` (`shift`
    ///   = the softmax temperature `smx_shift`); the row sum becomes
    ///   `l_i = ((l_i·alpha) >> 11) + Σ_c P8[c]`, where each tile's
    ///   weights are `P8[c] = min(EXP_LUT[clamp((m_new − S[c]) >> shift,
    ///   0, 255)] >> 4, 127)`,
    /// - writes the `P8` row (Int8) to the `dst` A bank at `row_off_a`,
    /// - rescales the running output accumulator `O_acc` **in place on the
    ///   opposite C bank** (`src ^ 1`, the dual-C-bank pattern): the
    ///   `ext_addr` field (the pipe's `vec_pos` input, free for non-RoPE
    ///   VEC_POST) carries the accumulator's row width `d_h` (the S/P8
    ///   width is `n`), each word is `(sext64(O_acc)·zext64(alpha)) >>
    ///   11` (64-bit lane math; the first tile's `alpha` is 0, which
    ///   zeroes the untouched accumulator). The accumulating `P8·V` matmul
    ///   follows.
    ///
    /// The `O_acc` matmul's C drain must target `src ^ 1` (the scheduler
    /// pins it), so the rescale and the accumulation meet in one bank.
    FlashSoftmax = 14,
    /// The Flash Attention normalization (doc §2.2/§5.1, see
    /// `ir::fp::FlashAttnState::normalize`), one query row per uop (`m = 1`):
    /// reads the accumulator row `O_acc` (Int32, width `n = d_h`) from the
    /// `src` C bank at `row_off_c`, runs the pipe's 33-step reciprocal
    /// division `q = recip32(2^32, l_i)` on the held `l_i` (the softmax
    /// divider path), and writes `y = clamp8(((sext64(O_acc)·zext64(q)) >>
    /// 16 + 64) >> (7 + shift))` (Int8) to the `dst` A bank at `row_off_a`.
    /// `shift` carries `o_shift` — the fast path's O `ScaleShift` (the
    /// depth-independent peak-regime estimate `shift_to_bits_acc(
    /// O_PEAK_ACC_RMS, STAT_TARGET_Y8)`), so the flash `o8` lands in the
    /// same fixed-point domain (see the `fp` module note). The row state is
    /// untouched (the next query block's first `FlashSoftmax` carries the
    /// RESET).
    FlashNormalize = 15,
}

impl VecKind {
    pub fn from_u8(v: u8) -> Result<Self> {
        match v {
            0 => Ok(VecKind::ScaleShift),
            1 => Ok(VecKind::Silu),
            2 => Ok(VecKind::RmsNorm),
            3 => Ok(VecKind::Softmax),
            4 => Ok(VecKind::Transpose),
            5 => Ok(VecKind::SwiGLU),
            6 => Ok(VecKind::Extend),
            7 => Ok(VecKind::Relu2),
            8 => Ok(VecKind::RoPE),
            9 => Ok(VecKind::Add),
            10 => Ok(VecKind::L2Norm),
            11 => Ok(VecKind::Sub),
            12 => Ok(VecKind::Scale),
            13 => Ok(VecKind::Conv1D),
            14 => Ok(VecKind::FlashSoftmax),
            15 => Ok(VecKind::FlashNormalize),
            other => bail!("invalid vec op {other}"),
        }
    }
}

/// COMPUTE_TILE flag bits.
pub const FLAG_ZERO_ACC: u8 = 1 << 0;

/// `VEC_POST` wide-strip mode flags (one-hot; only legal on `RmsNorm` /
/// `L2Norm` / `Softmax` regions wider than `pe_cols`). `0` is the legacy
/// single-shot mode (the whole region processed by one uop, `n <= pe_cols`).
///
/// A wide row is processed per-row (`m = 1` uops) with the scalar row state
/// held in pipe registers across strip uops:
/// - `RESET`: clear the row accumulators (no data read);
/// - `ACCUM`: pass 1 — `ss += Σx²` (RmsNorm/L2Norm) or `mx = max(mx, x)`
///   (Softmax);
/// - `ACCUM_SE`: pass 2 — `se += Σexp(mx − x)` (Softmax);
/// - `COMPUTE`: run the shared divider (plus isqrt for RmsNorm/L2Norm)
///   once, producing the row scale `r` (RmsNorm/L2Norm) or `q` (Softmax);
/// - `APPLY`: scale and store the strip using the held scalar.
///
/// The per-row order is `RESET → [C-load + ACCUM]×strips → COMPUTE →
/// [C-load + (ACCUM_SE)]* → [C-load + APPLY + store]×strips`.
pub const VEC_FLAG_RESET: u8 = 1 << 0;
pub const VEC_FLAG_ACCUM: u8 = 1 << 1;
pub const VEC_FLAG_ACCUM_SE: u8 = 1 << 2;
pub const VEC_FLAG_COMPUTE: u8 = 1 << 3;
pub const VEC_FLAG_APPLY: u8 = 1 << 4;

/// `Softmax` / `FlashSoftmax` KV-mask flag (`flags[5]`, above the wide-strip
/// `VEC_FLAG_*` modes in `flags[4:0]`): while the pipe sweeps the score row's
/// columns, force `score = i32::MIN` for every column `col_idx >= pos_offset
/// + m` (m = the uop's query-row count) before the max/sum/exp step, so the
/// unpopulated tail of a fixed-width decode KV cache gets ~0 attention weight
/// and drops out of the softmax. `i32::MIN` is the pipe's existing
/// "ignore this entry" sentinel (the `VEC_FLAG_RESET` state). Only the
/// attention score softmaxes set this (the decode subroutine); the standalone
/// `Softmax { m, n }` layer and prefill never do, so masking is flag-gated
/// (never unconditional) and every pre-existing VEC uop keeps the bit clear.
/// Legal on `Softmax` and `FlashSoftmax` only.
pub const FLAG_KV_MASK: u8 = 1 << 5;

/// Restoring-division steps of the vector pipe's 54-bit divider (the
/// RmsNorm dividend `n·2^40`, the L2Norm dividend `2^40` and the Softmax
/// dividend `(2^32 + se/2)·2^21` all fit 54 bits for `n < 2^14` /
/// `se < 2^33`).
pub const VEC_DIV_STEPS: u32 = 54;
/// Integer-sqrt steps of the vector pipe (32-bit result, seeded from 2^62).
pub const VEC_ISQ_STEPS: u32 = 32;
/// Softmax-only divider width: `q = floor((2^32 + se/2)/se) <= 2^32`, so the
/// quotient needs 33 bits (RmsNorm's `n·2^40 / ss` needs all 54).
pub const VEC_SMX_DIV_STEPS: u32 = 33;

/// One microcode word (192 bits = 6 little-endian u32 words).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MicroOp {
    pub kind: UopKind,
    /// Destination bank (LOAD dst, COMPUTE dst, VEC dst).
    pub dst: u8,
    /// Source bank (STORE src, VEC up/gate-in2).
    pub src: u8,
    /// Flags (e.g. [`FLAG_ZERO_ACC`]).
    pub flags: u8,
    /// K-tile depth.
    pub k_t: u16,
    /// K offset (element index) within the operand tensors (COMPUTE_TILE).
    pub k_off: u16,
    /// Off-chip row pitch in bytes (DMA ops only). `0` for non-DMA uops; for
    /// a DMA uop it shares the `k_off` bit slot (`w1[16:32]`) — the two are
    /// mutually exclusive by op kind, so only one is ever meaningful.
    pub stride: u16,
    /// M offset (element index).
    pub m_off: u16,
    /// N offset (element index).
    pub n_off: u16,
    /// M-tile size (rows).
    pub m_t: u8,
    /// N-tile size (cols).
    pub n_t: u8,
    /// Vector-post op selector (4 bits).
    pub vec_op: u8,
    /// Shift parameter (ScaleShift / Softmax), 5 bits (0..=31). Carries the
    /// `Conv1D` tap count `K` (1..=4) on that op.
    pub shift: u8,
    /// `Scale` factor `u` (unsigned 8-bit, value `u/128` in [0, 2)) or the
    /// `Silu` input rescale exponent (signed two's complement, −31..=+8);
    /// 0 for every other op (rides `w5[23:16]` on non-RoPE VEC_POST).
    pub scale_u: u8,
    /// Byte length (DMA ops) or trip count (LOOP_BEGIN).
    pub len: u32,
    /// Offchip byte address (4-byte aligned; DMA ops) or per-iteration byte
    /// delta (LOOP_BEGIN).
    pub ext_addr: u32,
    /// A-bank row offset (VEC dst A bank; the A bank of a DMA A op).
    pub row_off_a: u16,
    /// A-bank row offset of the *src* A bank (VEC non-RoPE only; the Add
    /// `in1` read, the Extend/Scale A read).
    pub row_off_asrc: u16,
    /// C-bank row offset (COMPUTE_TILE drain; VEC C banks; DMA C ops).
    pub row_off_c: u16,
    /// W-bank row offset (DMA W loads; the per-head tap loads).
    pub row_off_w: u16,
}

impl MicroOp {
    // ---- constructors ----

    pub fn dma_load(dst: u8, ext_addr: u32, len: u32) -> Self {
        MicroOp {
            kind: UopKind::DmaLoad,
            dst,
            ..Self::nop()
        }
        .with_ext(ext_addr, len)
    }

    pub fn dma_store(src: u8, ext_addr: u32, len: u32) -> Self {
        MicroOp {
            kind: UopKind::DmaStore,
            src,
            ..Self::nop()
        }
        .with_ext(ext_addr, len)
    }

    /// DMA load with an explicit transfer shape: `rows` rows of `cols`
    /// columns each (bytes for A/W loads, 32-bit words for C stores), with an
    /// off-chip row pitch `stride` in bytes. `stride == cols` is the
    /// contiguous (row-major) case; a larger `stride` reads a sub-tile of a
    /// wider off-chip region. The hardware derives the byte remainder from
    /// `rows * cols`; `len` is set to that product for bookkeeping.
    pub fn dma_load_shape(dst: u8, ext_addr: u32, rows: u16, cols: u16, stride: u16) -> Self {
        MicroOp {
            kind: UopKind::DmaLoad,
            dst,
            m_off: rows,
            n_off: cols,
            stride,
            len: u32::from(rows) * u32::from(cols),
            ..Self::nop()
        }
        .with_ext(ext_addr, u32::from(rows) * u32::from(cols))
    }

    /// [`Self::dma_load_shape`] with an explicit source packing mode (the
    /// W-bank sub-byte loads; see the `DMA_PACK_*` constants). `cols` stays
    /// the *logical* element count: the hardware derives the per-row byte
    /// count `ceil(cols * pack_bits / 8)` from the mode, and `stride` is the
    /// region's packed row pitch in bytes.
    pub fn dma_load_shape_packed(
        dst: u8,
        ext_addr: u32,
        rows: u16,
        cols: u16,
        stride: u16,
        pack: u8,
    ) -> Self {
        MicroOp {
            flags: pack,
            ..Self::dma_load_shape(dst, ext_addr, rows, cols, stride)
        }
    }

    /// DMA store with an explicit transfer shape (see [`Self::dma_load_shape`]).
    /// `cols` is in elements (32-bit words for C stores, bytes for A stores);
    /// `stride` is the off-chip row pitch in bytes.
    pub fn dma_store_shape(src: u8, ext_addr: u32, rows: u16, cols: u16, stride: u16) -> Self {
        MicroOp {
            kind: UopKind::DmaStore,
            src,
            m_off: rows,
            n_off: cols,
            stride,
            len: u32::from(rows) * u32::from(cols),
            ..Self::nop()
        }
        .with_ext(ext_addr, u32::from(rows) * u32::from(cols))
    }

    fn with_ext(mut self, ext_addr: u32, len: u32) -> Self {
        self.ext_addr = ext_addr;
        self.len = len;
        self
    }

    /// Set the A-bank row offset (VEC dst A bank; DMA A ops).
    pub fn with_row_off_a(mut self, v: u16) -> Self {
        self.row_off_a = v;
        self
    }

    /// Set the src-A-bank row offset (VEC non-RoPE only).
    pub fn with_row_off_asrc(mut self, v: u16) -> Self {
        self.row_off_asrc = v;
        self
    }

    /// Set the C-bank row offset (COMPUTE_TILE drain; VEC C banks; DMA C ops).
    pub fn with_row_off_c(mut self, v: u16) -> Self {
        self.row_off_c = v;
        self
    }

    /// Set the W-bank row offset (DMA W loads).
    pub fn with_row_off_w(mut self, v: u16) -> Self {
        self.row_off_w = v;
        self
    }

    /// Set the `Scale` factor `u` (legal only on `VecKind::Scale` uops).
    pub fn with_scale_u(mut self, v: u8) -> Self {
        self.scale_u = v;
        self
    }

    /// Set the per-frame stepping-exclude mask (`flags[7:4]`; DMA ops
    /// only — see [`DMA_FRAME_MASK_BITS`]). `mask` bit f = 1 excludes
    /// frame f from this uop's off-chip address stepping inside loop
    /// frames; `0` (the default) keeps every active frame's contribution.
    pub fn with_frame_mask(mut self, mask: u8) -> Self {
        self.flags = (self.flags & !DMA_FRAME_MASK_BITS) | ((mask & 0xf) << DMA_FRAME_MASK_SHIFT);
        self
    }

    /// The per-frame stepping-exclude mask (`flags[7:4]`, DMA ops only).
    pub fn frame_mask(&self) -> u8 {
        (self.flags & DMA_FRAME_MASK_BITS) >> DMA_FRAME_MASK_SHIFT
    }

    /// The bank family a DMA op targets (0 = W, 1 = A, 2 = C).
    fn dma_family(&self) -> u8 {
        let bank = match self.kind {
            UopKind::DmaLoad => self.dst,
            UopKind::DmaStore => self.src,
            _ => 0,
        };
        bank / 2
    }

    #[allow(clippy::too_many_arguments)] // one field per uop bit-field; builder-style is clearer
    pub fn compute(
        dst: u8,
        zero_acc: bool,
        row_off_c: u16,
        n_off: u16,
        k_off: u16,
        m_t: u8,
        n_t: u8,
        k_t: u16,
    ) -> Self {
        MicroOp {
            kind: UopKind::ComputeTile,
            dst,
            flags: if zero_acc { FLAG_ZERO_ACC } else { 0 },
            k_t,
            k_off,
            n_off,
            m_t,
            n_t,
            row_off_c,
            ..Self::nop()
        }
    }

    /// Legacy single-shot `VEC_POST` (mode 0; the whole region in one uop).
    pub fn vec_post(dst: u8, src: u8, op: VecKind, shift: u8, m: u16, n: u16) -> Self {
        Self::vec_post_mode(dst, src, op, 0, shift, m, n)
    }

    pub fn self_test() -> Self {
        MicroOp {
            kind: UopKind::SelfTest,
            ..Self::nop()
        }
    }

    pub fn harvest() -> Self {
        MicroOp {
            kind: UopKind::Harvest,
            ..Self::nop()
        }
    }

    pub fn nop() -> Self {
        MicroOp {
            kind: UopKind::Nop,
            dst: 0,
            src: 0,
            flags: 0,
            k_t: 0,
            k_off: 0,
            stride: 0,
            m_off: 0,
            n_off: 0,
            m_t: 0,
            n_t: 0,
            vec_op: 0,
            shift: 0,
            scale_u: 0,
            len: 0,
            ext_addr: 0,
            row_off_a: 0,
            row_off_asrc: 0,
            row_off_c: 0,
            row_off_w: 0,
        }
    }

    pub fn halt() -> Self {
        MicroOp {
            kind: UopKind::Halt,
            ..Self::nop()
        }
    }

    /// Push a loop frame: `count` iterations of the following uops until a
    /// matching [`Self::loop_end`]. `delta` is added to the `ext_addr` of
    /// every DMA uop launched inside the active frame, once per iteration,
    /// so a body sweeping a row/strip of a strided region advances its
    /// off-chip pointer automatically. A DMA whose
    /// [`DMA_FRAME_MASK_BITS`](DMA_FRAME_MASK_BITS) mask excludes the
    /// frame (or every frame) skips its contribution; the remaining
    /// active frames' deltas are summed.
    pub fn loop_begin(count: u32, delta: u32) -> Self {
        MicroOp {
            kind: UopKind::LoopBegin,
            len: count,
            ext_addr: delta,
            ..Self::nop()
        }
    }

    /// Close the innermost open loop frame (see [`Self::loop_begin`]).
    pub fn loop_end() -> Self {
        MicroOp {
            kind: UopKind::LoopEnd,
            ..Self::nop()
        }
    }

    /// `VEC_POST` with an explicit mode flag (wide-strip protocol; see the
    /// `VEC_FLAG_*` constants). `mode == 0` is the legacy single-shot op.
    pub fn vec_post_mode(
        dst: u8,
        src: u8,
        op: VecKind,
        mode: u8,
        shift: u8,
        m: u16,
        n: u16,
    ) -> Self {
        MicroOp {
            kind: UopKind::VecPost,
            dst,
            src,
            flags: mode,
            m_off: m,
            n_off: n,
            vec_op: op as u8,
            shift,
            ..Self::nop()
        }
    }

    /// The bank(s) this uop touches, for scheduler conflict checking.
    pub fn banks(&self) -> [u8; 2] {
        match self.kind {
            UopKind::DmaLoad => [self.dst, self.dst],
            UopKind::DmaStore => [self.src, self.src],
            UopKind::ComputeTile => [self.dst, self.dst],
            UopKind::VecPost => [self.dst, self.src],
            _ => [0, 0],
        }
    }

    // ---- encoding ----

    /// The VEC_POST op is RoPE (its `k_t`/`k_off`/`ext_addr` slots carry the
    /// FREQ class / rope_dim / pos_offset; row offsets are forced to 0).
    fn is_rope_vec(&self) -> bool {
        self.kind == UopKind::VecPost && self.vec_op == VecKind::RoPE as u8
    }

    /// Encode to 6 little-endian u32 words. Kind-aliased slots: `w1[16:32]`
    /// carries `k_off` for COMPUTE_TILE and the DMA row `stride` for the DMA
    /// ops; the row offsets ride the kind-free slots (see the crate-level
    /// layout note). Pre-existing schedules (all row offsets 0) encode
    /// bit-identically.
    pub fn to_words(&self) -> [u32; UOP_WORDS] {
        let (w1_lo, w1_hi) = match self.kind {
            UopKind::DmaLoad | UopKind::DmaStore => {
                let off = match self.dma_family() {
                    0 => self.row_off_w,
                    1 => self.row_off_a,
                    _ => self.row_off_c,
                };
                (u32::from(off), u32::from(self.stride))
            }
            UopKind::VecPost if !self.is_rope_vec() => {
                (u32::from(self.row_off_a), u32::from(self.row_off_asrc))
            }
            _ => (u32::from(self.k_t), u32::from(self.k_off)),
        };
        // `w2[0:16]` is the C row offset for COMPUTE_TILE (compute `m_off`
        // is always 0: matmuls start at C row 0).
        let w2_lo = match self.kind {
            UopKind::ComputeTile => u32::from(self.row_off_c),
            _ => u32::from(self.m_off),
        };
        // `w5[0:16]` is the C row offset for non-RoPE VEC_POST;
        // `w5[23:16]` carries the `Scale` factor `u` (0 for every other
        // op); `w5[31:24]` carries `ext_addr` for `FlashSoftmax` (the
        // accumulator width d_h riding the pipe's `vec_pos` input — 0 for
        // every other non-RoPE op, so pre-flash schedules encode
        // bit-identically). `ext_addr` elsewhere.
        let w5 = match self.kind {
            UopKind::VecPost if !self.is_rope_vec() => {
                u32::from(self.row_off_c) | (u32::from(self.scale_u) << 16) | (self.ext_addr << 24)
            }
            _ => self.ext_addr,
        };
        [
            (self.kind as u32)
                | (u32::from(self.dst) << 8)
                | (u32::from(self.src) << 16)
                | (u32::from(self.flags) << 24),
            w1_lo | (w1_hi << 16),
            w2_lo | (u32::from(self.n_off) << 16),
            u32::from(self.m_t)
                | (u32::from(self.n_t) << 8)
                | (u32::from(self.vec_op) << 16)
                | (u32::from(self.shift) << 20),
            self.len,
            w5,
        ]
    }

    /// Decode 6 little-endian u32 words into a `MicroOp`.
    pub fn from_words(w: [u32; UOP_WORDS]) -> Result<Self> {
        let kind = UopKind::from_u8((w[0] & 0xff) as u8)?;
        let dst = (w[0] >> 8) as u8;
        let src = (w[0] >> 16) as u8;
        let flags = (w[0] >> 24) as u8;
        let w1_lo = w[1] as u16;
        let w1_hi = (w[1] >> 16) as u16;
        let w2_lo = w[2] as u16;
        let vec_op = ((w[3] >> 16) as u8) & 0xf;
        let is_rope = matches!(kind, UopKind::VecPost) && vec_op == VecKind::RoPE as u8;
        // `w1[16:32]` is `k_off` for COMPUTE_TILE and the DMA row `stride`
        // for the DMA ops.
        let (k_t, k_off, stride, row_off_a, row_off_asrc, row_off_c, row_off_w) = match kind {
            UopKind::DmaLoad | UopKind::DmaStore => {
                // A load carries the bank in `dst`, a store in `src`.
                let bank = if matches!(kind, UopKind::DmaLoad) {
                    dst
                } else {
                    src
                };
                let off = w1_lo;
                let (a, c, wo) = match bank / 2 {
                    0 => (0, 0, off),
                    1 => (off, 0, 0),
                    _ => (0, off, 0),
                };
                (0, 0, w1_hi, a, 0, c, wo)
            }
            UopKind::ComputeTile => (w1_lo, w1_hi, 0, 0, 0, w2_lo, 0),
            UopKind::VecPost if !is_rope => (0, 0, 0, w1_lo, w1_hi, (w[5] & 0xffff) as u16, 0),
            _ => (w1_lo, w1_hi, 0, 0, 0, 0, 0),
        };
        let m_off = match kind {
            UopKind::ComputeTile => 0,
            _ => w2_lo,
        };
        let n_off = (w[2] >> 16) as u16;
        let m_t = w[3] as u8;
        let n_t = (w[3] >> 8) as u8;
        let shift = ((w[3] >> 20) as u8) & 0x1f;
        let len = w[4];
        // Non-RoPE VEC_POST: `ext_addr` rides `w5[31:24]` (FlashSoftmax's
        // accumulator width d_h); 0 for every other op.
        let ext_addr = match kind {
            UopKind::VecPost if !is_rope => w[5] >> 24,
            _ => w[5],
        };
        // `w5[23:16]` of a non-RoPE VEC_POST carries the Scale factor `u`
        // (the `w5[31:24]` byte stays reserved zero).
        let scale_u = if matches!(kind, UopKind::VecPost) && !is_rope {
            (w[5] >> 16) as u8
        } else {
            0
        };

        if dst >= BANK_COUNT {
            bail!("uop bank id {dst} out of range");
        }
        if src >= BANK_COUNT {
            bail!("uop bank id {src} out of range");
        }
        if w[3] >> 25 != 0 {
            bail!("uop reserved bits must be zero, got {}", w[3] >> 25);
        }
        if matches!(kind, UopKind::DmaLoad | UopKind::DmaStore) && ext_addr & 0x3 != 0 {
            // W-bank loads are exempt: a packed sub-byte weight stream is
            // byte-granular (a packed row stride and a sub-tile's column
            // byte offset are not multiples of 4), and the off-chip memory
            // is byte-addressed. Every other DMA op keeps the 4-byte-aligned
            // convention.
            let w_load = kind == UopKind::DmaLoad && dst < BANK_A0;
            if !w_load {
                bail!("uop ext_addr {ext_addr:#x} not 4-byte aligned");
            }
        }
        if matches!(kind, UopKind::VecPost) && !is_rope {
            // `w5[31:24]` (the non-RoPE VEC_POST `ext_addr` slot) is only
            // legal on FlashSoftmax — its O_acc accumulator width d_h
            // riding the pipe's `vec_pos` input.
            if ext_addr != 0 && vec_op != VecKind::FlashSoftmax as u8 {
                bail!(
                    "uop ext_addr {ext_addr:#x} is only legal on FlashSoftmax \
                     (non-RoPE VEC_POST w5[31:24]; got vec_op {vec_op})"
                );
            }
            if scale_u != 0 && vec_op != VecKind::Scale as u8 && vec_op != VecKind::Silu as u8 {
                bail!(
                    "uop scale_u {scale_u} is only legal on the Scale/Silu ops \
                     (got vec_op {vec_op})"
                );
            }
            if vec_op == VecKind::Silu as u8 {
                // The SiLU input rescale exponent (signed two's complement):
                // the lane's 23-bit pre-clamp bounds the left-shifted
                // product below 2^30 for a <= +8 (see ir::fp::silu16_scaled).
                let a = scale_u as i8;
                if !(-31..=8).contains(&a) {
                    bail!(
                        "uop Silu scale_u {scale_u} ({a}) is outside the legal \
                         exponent range -31..=+8"
                    );
                }
            }
        }
        let _ = vec_op; // validated by the consumer (VecKind::from_u8 at decode time)

        Ok(MicroOp {
            kind,
            dst,
            src,
            flags,
            k_t,
            k_off,
            stride,
            m_off,
            n_off,
            m_t,
            n_t,
            vec_op,
            shift,
            scale_u,
            len,
            ext_addr,
            row_off_a,
            row_off_asrc,
            row_off_c,
            row_off_w,
        })
    }

    /// Decode and validate a VEC_POST op's `vec_op` field.
    pub fn vec_kind(&self) -> Result<VecKind> {
        if self.kind != UopKind::VecPost {
            bail!("uop {:?} is not VEC_POST", self.kind);
        }
        VecKind::from_u8(self.vec_op)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn round_trip_all_kinds() {
        let ops = vec![
            MicroOp::dma_load(BANK_A0, 0x1000, 4096),
            MicroOp::dma_store(BANK_C1, 0x20_0000, 8192),
            MicroOp::compute(BANK_C0, true, 128, 64, 256, 8, 8, 64),
            MicroOp::compute(BANK_C1, false, 0, 0, 0, 4, 4, 3),
            MicroOp::vec_post(BANK_C0, BANK_C1, VecKind::SwiGLU, 0, 32, 128),
            MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Softmax, 14, 32, 64),
            MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Softmax, 31, 32, 64), // 5-bit max
            MicroOp::vec_post(BANK_A0, BANK_A0, VecKind::ScaleShift, 13, 32, 64),
            MicroOp::vec_post(BANK_C1, BANK_A0, VecKind::Extend, 0, 32, 8),
            MicroOp::vec_post_mode(BANK_C0, BANK_C0, VecKind::RmsNorm, VEC_FLAG_ACCUM, 0, 1, 8),
            MicroOp::vec_post_mode(
                BANK_C0,
                BANK_C0,
                VecKind::Softmax,
                VEC_FLAG_COMPUTE,
                14,
                1,
                8,
            ),
            MicroOp::vec_post_mode(BANK_C0, BANK_C0, VecKind::Softmax, VEC_FLAG_APPLY, 14, 1, 8),
            MicroOp::vec_post(BANK_A0, BANK_A1, VecKind::Sub, 0, 8, 8),
            MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Scale, 0, 8, 8).with_scale_u(200),
            MicroOp::vec_post(BANK_C1, BANK_C0, VecKind::Conv1D, 4, 8, 8),
            // Flash Attention: per-row uops carrying the row offsets, the
            // smx shift (FlashSoftmax) / o_shift (FlashNormalize), and the
            // accumulator width d_h in the free `ext_addr` slot
            // (FlashSoftmax).
            {
                let mut f = MicroOp::vec_post(BANK_A0, BANK_C0, VecKind::FlashSoftmax, 8, 1, 8);
                f.row_off_a = 3;
                f.row_off_c = 3;
                f.ext_addr = 16;
                f
            },
            MicroOp::vec_post(BANK_A1, BANK_C1, VecKind::FlashNormalize, 12, 1, 16)
                .with_row_off_a(5)
                .with_row_off_c(5),
            MicroOp::loop_begin(64, 128),
            MicroOp::loop_end(),
            MicroOp::self_test(),
            MicroOp::harvest(),
            MicroOp::nop(),
            MicroOp::halt(),
        ];
        for op in ops {
            let back = MicroOp::from_words(op.to_words()).expect("decodes");
            assert_eq!(op, back, "round trip for {op:?}");
        }
    }

    #[test]
    fn dma_load_packing_modes() {
        // The packing mode rides `flags[1:0]` (w0[25:24]) and round-trips
        // through the words for every W-bank load.
        for (bank, pack) in [
            (BANK_W0, DMA_PACK_INT8),
            (BANK_W0, DMA_PACK_INT4),
            (BANK_W0, DMA_PACK_TERNARY),
            (BANK_W1, DMA_PACK_INT4),
            (BANK_W1, DMA_PACK_TERNARY),
        ] {
            let op = MicroOp::dma_load_shape_packed(bank, 0x400, 4, 8, 4, pack);
            let back = MicroOp::from_words(op.to_words()).expect("decodes");
            assert_eq!(op, back, "round trip for {op:?}");
            assert_eq!(back.flags, pack);
            assert_eq!(back.n_off, 8, "cols stay the logical element count");
        }
        // The plain constructor keeps flags = 0 (the Int8 byte stream).
        let op = MicroOp::dma_load_shape(BANK_W0, 0x400, 4, 8, 8);
        assert_eq!(op.flags, 0);
        // Mode -> source width.
        assert_eq!(dma_pack_bits(DMA_PACK_INT8).expect("bits"), 8);
        assert_eq!(dma_pack_bits(DMA_PACK_INT4).expect("bits"), 4);
        assert_eq!(dma_pack_bits(DMA_PACK_TERNARY).expect("bits"), 2);
        assert!(dma_pack_bits(3).is_err());
        // The pack mode is read from flags[1:0]; a frame mask above it
        // does not disturb it (the caller masks the bits off first).
        let masked = (0b1010u8 << DMA_FRAME_MASK_SHIFT) | DMA_PACK_INT4;
        assert_eq!(
            dma_pack_bits(masked & !DMA_FRAME_MASK_BITS).expect("bits"),
            4
        );
    }

    #[test]
    fn frame_mask_round_trip() {
        // The exclude mask rides `flags[7:4]` and round-trips through the
        // words, coexisting with the kind-specific flag bits below it.
        assert_eq!(DMA_FRAME_MASK_BITS, 0xf0);
        assert_eq!(DMA_FRAME_STEP_NONE, 0xf0);
        // Default: every active frame contributes (mask 0).
        assert_eq!(MicroOp::dma_load(BANK_A0, 0x1000, 64).frame_mask(), 0);
        assert_eq!(MicroOp::dma_store(BANK_A0, 0x1000, 64).frame_mask(), 0);
        // A masked W load keeps its packing mode.
        let op = MicroOp::dma_load_shape_packed(BANK_W0, 0x400, 4, 8, 4, DMA_PACK_INT4)
            .with_frame_mask(0b1010);
        let back = MicroOp::from_words(op.to_words()).expect("decodes");
        assert_eq!(op, back, "round trip for {op:?}");
        assert_eq!(back.frame_mask(), 0b1010);
        assert_eq!(back.flags & !DMA_FRAME_MASK_BITS, DMA_PACK_INT4);
        // A masked store keeps FLAG_KV_POS (the no-step mask ORed in as
        // the flag field).
        let mut st = MicroOp::dma_store_shape(BANK_A0, 0x100, 1, 8, 8);
        st.flags |= FLAG_KV_POS | DMA_FRAME_STEP_NONE;
        let back = MicroOp::from_words(st.to_words()).expect("decodes");
        assert_eq!(st, back, "round trip for {st:?}");
        assert_eq!(back.frame_mask(), 0xf);
        assert_eq!(back.flags & !DMA_FRAME_MASK_BITS, FLAG_KV_POS);
        // The builder only writes bits [7:4] — it never clobbers the
        // kind-specific flags below.
        let op = MicroOp::dma_load(BANK_A0, 0x1000, 64).with_frame_mask(0x3);
        assert_eq!(op.flags, 0x30);
        // LOOP_DEPTH covers the GQA flash nesting (group x head-in-group
        // x query x KV).
        assert_eq!(LOOP_DEPTH, 4);
    }

    #[test]
    fn word_layout_bits() {
        let op = MicroOp::compute(BANK_C0, true, 1, 2, 3, 4, 5, 6);
        let w = op.to_words();
        assert_eq!(
            w[0],
            (2 | ((BANK_C0 as u32) << 8)) | ((FLAG_ZERO_ACC as u32) << 24)
        );
        assert_eq!(w[1], 6 | ((3u32) << 16));
        assert_eq!(w[2], 1 | ((2u32) << 16));
        assert_eq!(w[3], 4 | ((5u32) << 8));
        assert_eq!(w[4], 0);
        assert_eq!(w[5], 0);
    }

    #[test]
    fn rejects_bad_words() {
        let mut w = MicroOp::nop().to_words();
        w[0] |= 8; // invalid op kind
        assert!(MicroOp::from_words(w).is_err());

        let mut w = MicroOp::nop().to_words();
        w[0] |= 7 << 8; // bank id out of range
        assert!(MicroOp::from_words(w).is_err());

        let mut w = MicroOp::nop().to_words();
        w[3] |= 1 << 25; // reserved bits (shift is now 5 bits, w3[24:20])
        assert!(MicroOp::from_words(w).is_err());
        // A 5-bit-max shift is valid and round-trips.
        let op = MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Softmax, 31, 4, 4);
        assert_eq!(MicroOp::from_words(op.to_words()).expect("decodes"), op);

        let mut w = MicroOp::dma_load(BANK_A0, 0, 8).to_words();
        w[5] = 0x1; // unaligned DMA ext addr
        assert!(MicroOp::from_words(w).is_err());
        // A W-bank load is exempt (packed sub-byte weight streams are
        // byte-granular): an unaligned ext addr round-trips.
        let wl = MicroOp::dma_load_shape_packed(BANK_W0, 0x1, 4, 8, 3, DMA_PACK_TERNARY);
        assert_eq!(MicroOp::from_words(wl.to_words()).expect("decodes"), wl);
        // A loop delta is a byte step, not an address: unaligned values are
        // legal for LOOP_BEGIN and round-trip.
        let lb = MicroOp::loop_begin(4, 0x1);
        assert_eq!(MicroOp::from_words(lb.to_words()).expect("decodes"), lb);
    }

    #[test]
    fn loop_fields() {
        let lb = MicroOp::loop_begin(3, 32);
        assert_eq!(lb.len, 3, "trip count lives in len");
        assert_eq!(lb.ext_addr, 32, "byte delta lives in ext_addr");
        assert_eq!(lb.flags, 0);
        assert_eq!(lb.kind, UopKind::LoopBegin);
        let le = MicroOp::loop_end();
        assert_eq!(le.kind, UopKind::LoopEnd);
        assert_eq!(le.len, 0);
        assert_eq!(le.ext_addr, 0);
        // Loop uops touch no banks.
        assert_eq!(lb.banks(), [0, 0]);
        assert_eq!(le.banks(), [0, 0]);
    }

    #[test]
    fn dma_stride_round_trip() {
        // A strided A-load (16-byte sub-rows of a 64-byte-wide region) and a
        // strided C-store (16-word sub-rows of a 64-word Int32 region).
        let ops = vec![
            MicroOp::dma_load_shape(BANK_A0, 0x1000, 16, 16, 64),
            MicroOp::dma_store_shape(BANK_C0, 0x2000, 16, 16, 256),
            MicroOp::dma_load_shape(BANK_W0, 0, 8, 8, 8), // contiguous: stride == cols
        ];
        for op in ops {
            let back = MicroOp::from_words(op.to_words()).expect("decodes");
            assert_eq!(op, back, "round trip for {op:?}");
        }
        // The stride round-trips and the compute k_off is independent of it.
        let ld = MicroOp::dma_load_shape(BANK_A0, 0, 16, 16, 64);
        assert_eq!(ld.stride, 64);
        assert_eq!(ld.k_off, 0);
        let comp = MicroOp::compute(BANK_C0, true, 1, 2, 3, 4, 5, 6);
        assert_eq!(comp.k_off, 3);
        assert_eq!(comp.stride, 0);
    }

    #[test]
    fn row_off_round_trip() {
        // DMA row offsets, one per bank family (A load / C store / W load).
        let ops = vec![
            MicroOp::dma_load_shape(BANK_A0, 0x1000, 16, 8, 8).with_row_off_a(3),
            MicroOp::dma_store_shape(BANK_C1, 0x2000, 4, 8, 32).with_row_off_c(11),
            MicroOp::dma_load_shape(BANK_W0, 0, 8, 8, 8).with_row_off_w(2),
            // COMPUTE_TILE: the C drain row offset rides w2[0:16].
            MicroOp::compute(BANK_C0, true, 0, 0, 0, 4, 4, 8).with_row_off_c(12),
            // VEC_POST (non-RoPE): all three row offsets.
            MicroOp::vec_post(BANK_A0, BANK_A1, VecKind::Add, 0, 8, 8)
                .with_row_off_a(0)
                .with_row_off_asrc(8)
                .with_row_off_c(0),
            MicroOp::vec_post(BANK_C1, BANK_A0, VecKind::Extend, 0, 8, 8)
                .with_row_off_asrc(16)
                .with_row_off_c(24),
            MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::RmsNorm, 0, 8, 8).with_row_off_c(4),
            // Scale: row_off_c and the u factor share w5.
            MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Scale, 0, 8, 8)
                .with_row_off_c(6)
                .with_scale_u(128),
            // Conv1D: shift carries K; the C row offset applies to both banks.
            MicroOp::vec_post(BANK_C1, BANK_C0, VecKind::Conv1D, 4, 8, 8).with_row_off_c(9),
            // RoPE keeps its legacy k_t/k_off/ext_addr fields; row offsets 0.
            {
                let mut u = MicroOp::vec_post(BANK_A0, BANK_A0, VecKind::RoPE, 0, 8, 8);
                u.k_t = 2;
                u.k_off = 8;
                u.ext_addr = 64;
                u
            },
        ];
        for op in ops {
            let back = MicroOp::from_words(op.to_words()).expect("decodes");
            assert_eq!(op, back, "round trip for {op:?}");
        }
    }

    #[test]
    fn row_off_word_layout() {
        // DMA A-load: row_off_a rides w1[0:16] (the k_t slot); stride stays.
        let ld = MicroOp::dma_load_shape(BANK_A1, 0, 16, 16, 64).with_row_off_a(5);
        let w = ld.to_words();
        assert_eq!(w[1], 5 | ((64u32) << 16));
        assert_eq!(ld.row_off_a, 5);
        assert_eq!(ld.row_off_c, 0);
        assert_eq!(ld.row_off_w, 0);
        // COMPUTE: row_off_c rides w2[0:16] (the m_off slot); k fields intact.
        let comp = MicroOp::compute(BANK_C0, true, 1, 2, 3, 4, 5, 6).with_row_off_c(9);
        let w = comp.to_words();
        assert_eq!(w[2], 9 | ((2u32) << 16));
        assert_eq!(w[1], 6 | ((3u32) << 16));
        assert_eq!(comp.m_off, 0);
        // VEC (non-RoPE): a/asrc ride w1, c rides w5[0:16].
        let v = MicroOp::vec_post(BANK_A0, BANK_A1, VecKind::Add, 0, 8, 8)
            .with_row_off_a(1)
            .with_row_off_asrc(2)
            .with_row_off_c(3);
        let w = v.to_words();
        assert_eq!(w[1], 1 | ((2u32) << 16));
        assert_eq!(w[5], 3);
        let back = MicroOp::from_words(w).expect("decodes");
        assert_eq!(back.row_off_a, 1);
        assert_eq!(back.row_off_asrc, 2);
        assert_eq!(back.row_off_c, 3);
        // RoPE: w1/w5 keep the FREQ class / rope_dim / pos_offset.
        let mut rope = MicroOp::vec_post(BANK_A0, BANK_A0, VecKind::RoPE, 0, 8, 8);
        rope.k_t = 4;
        rope.k_off = 16;
        rope.ext_addr = 4096;
        let w = rope.to_words();
        assert_eq!(w[1], 4 | ((16u32) << 16));
        assert_eq!(w[5], 4096);
        let back = MicroOp::from_words(w).expect("decodes");
        assert_eq!(back.k_t, 4);
        assert_eq!(back.k_off, 16);
        assert_eq!(back.ext_addr, 4096);
        assert_eq!(back.row_off_a, 0);
        assert_eq!(back.row_off_c, 0);
        // Pre-existing schedules encode bit-identically (all row offsets 0).
        let legacy = MicroOp::compute(BANK_C0, true, 1, 2, 3, 4, 5, 6);
        assert_eq!(legacy.to_words()[2], 1 | ((2u32) << 16));
        let legacy_ld = MicroOp::dma_load_shape(BANK_A0, 0, 16, 16, 64);
        assert_eq!(legacy_ld.to_words()[1], (64u32) << 16);
    }

    #[test]
    fn scale_u_encoding() {
        // Non-RoPE VEC_POST w5: [0:16] C row offset, [23:16] Scale u,
        // [31:24] reserved zero.
        let v = MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Scale, 0, 8, 8)
            .with_row_off_c(5)
            .with_scale_u(200);
        let w = v.to_words();
        assert_eq!(w[5], 5 | ((200u32) << 16));
        let back = MicroOp::from_words(w).expect("decodes");
        assert_eq!(back.row_off_c, 5);
        assert_eq!(back.scale_u, 200);
        // u = 0 (the default) encodes identically for every op.
        let plain = MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::RmsNorm, 0, 8, 8);
        assert_eq!(plain.to_words()[5] >> 16, 0);
        // The reserved high byte rejects.
        let mut w = v.to_words();
        w[5] |= 1 << 24;
        assert!(MicroOp::from_words(w).is_err());
        // A nonzero u/exponent is only legal on the Scale/Silu ops.
        let mut w = MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::RmsNorm, 0, 8, 8).to_words();
        w[5] |= 200u32 << 16;
        assert!(MicroOp::from_words(w).is_err());
        // The Silu exponent round-trips as two's complement (the legal
        // range is -31..=+8: u8 0..=8 and 225..=255).
        for u in [0u8, 4, 8, 225, 255] {
            let s = MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Silu, 0, 8, 8).with_scale_u(u);
            assert_eq!(
                MicroOp::from_words(s.to_words()).expect("decodes"),
                s,
                "u = {u}"
            );
        }
        for u in [9u8, 64, 127, 128, 224] {
            let mut w = MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Silu, 0, 8, 8).to_words();
            w[5] |= u32::from(u) << 16;
            assert!(MicroOp::from_words(w).is_err(), "u = {u} must reject");
        }
        // RoPE may use the full 32-bit ext_addr (the position offset).
        let mut rope = MicroOp::vec_post(BANK_A0, BANK_A0, VecKind::RoPE, 0, 8, 8);
        rope.ext_addr = 1 << 20;
        assert_eq!(MicroOp::from_words(rope.to_words()).expect("decodes"), rope);
    }

    #[test]
    fn vec_kind_validation() {
        let op = MicroOp::vec_post(BANK_C0, BANK_C1, VecKind::Silu, 0, 4, 4);
        assert_eq!(op.vec_kind().expect("vec"), VecKind::Silu);
        let bad = MicroOp::nop();
        assert!(bad.vec_kind().is_err());
        // The Flash Attention selectors round-trip (14/15 are valid since
        // the flash path landed; every 4-bit selector 0..=15 is now used).
        for vk in [VecKind::FlashSoftmax, VecKind::FlashNormalize] {
            let fop = MicroOp::vec_post(BANK_A0, BANK_C0, vk, 8, 1, 8);
            assert_eq!(fop.vec_kind().expect("vec"), vk);
            let back = MicroOp::from_words(fop.to_words()).expect("decodes");
            assert_eq!(back.vec_kind().expect("vec"), vk);
        }
        // Out-of-range selectors still reject at the enum boundary.
        assert!(VecKind::from_u8(16).is_err());
        assert!(VecKind::from_u8(255).is_err());
    }
}
