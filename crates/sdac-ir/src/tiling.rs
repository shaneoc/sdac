//! Tile-fit rules and matmul tiling — shared by `sdac-dse` (candidate
//! rejection with a reason) and `sdac-compiler` (tiler/scheduler). See
//! `docs/architecture.md` §5.2.
//!
//! Bank geometry (doc §4.1/§4.2) drives the fit rules:
//! - the A bank has `pe_rows` slices, one per *k element* of a region (the
//!   tile reads the A region at bank address (0,0)), so a matmul's k-tile
//!   depth `k_t` cannot exceed `pe_rows` (and the A/W slice depths) — a
//!   deeper `k` is split into k-tiles that accumulate in the C bank;
//! - the C bank has `pe_cols` slices and the vector pipe reads a `pe_cols`
//!   word row, so a matmul's n-tile width `n_t` cannot exceed `pe_cols` —
//!   a wider `n` is split into n-tiles whose C strips are stored with the
//!   strided DMA (doc §4.2);
//! - the A store is likewise width-limited (a full `pe_rows`-byte row per
//!   slot), so an A-stored row is re-loadable only when the slot fits the
//!   destination bank's slice count (A load: `pe_rows`, W load:
//!   `phys_cols`).

use anyhow::{Result, bail};

use crate::HwConfig;
use crate::fp::shift_to_bits;
use crate::microcode::VecKind;

/// Tiling of one matmul (doc §5.2). All three dimensions are tiled:
/// `m_t ≤ min(pe_rows, a_depth, c_depth)`, `n_t ≤ pe_cols`,
/// `k_t ≤ min(pe_rows, a_depth, w_depth)`; the tile `(m_t×n_t×k_t)` fits one
/// bank pair and the C bank accumulates over the k-tiles for each
/// `(m_tile, n_tile)` before the strip is quantized and stored.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatMulTiles {
    /// Rows per m-tile.
    pub m_t: u32,
    /// Number of m-tiles (exact last tile, no padding).
    pub m_tiles: u32,
    /// Cols per n-tile (≤ pe_cols).
    pub n_t: u32,
    /// Number of n-tiles (exact last tile, no padding).
    pub n_tiles: u32,
    /// Reduction depth per k-tile (≤ min(pe_rows, slice depths)).
    pub k_t: u32,
    /// Number of k-tiles (exact last tile, no padding).
    pub k_tiles: u32,
}

impl MatMulTiles {
    /// Array cycles for one `(m_t×n_t×k_t)` tile: the stream sweeps the full
    /// physical width (doc §4.1): `k_t + 2*m_t + pcols - 1`.
    pub fn tile_cycles(&self, cfg: &HwConfig) -> u64 {
        let pcols = cfg.phys_cols();
        u64::from(self.k_t) + 2 * u64::from(self.m_t) + u64::from(pcols) - 1
    }
}

/// Tile fit + tiling for `C(m×n) = A(m×k)·B(k×n)`.
pub fn matmul_tiles(m: u32, n: u32, k: u32, cfg: &HwConfig) -> Result<MatMulTiles> {
    let m_t = (m.min(cfg.pe_rows))
        .min(cfg.a_slice_depth())
        .min(cfg.c_slice_depth());
    if m_t == 0 {
        bail!("matmul m={m}: no tile depth available (pe_rows/slice depths are 0)");
    }
    let n_t = n.min(cfg.pe_cols);
    if n_t == 0 {
        bail!("matmul n={n}: no tile width available (pe_cols is 0)");
    }
    let k_t = (k.min(cfg.pe_rows))
        .min(cfg.a_slice_depth())
        .min(cfg.w_slice_depth());
    if k_t == 0 {
        bail!("matmul k={k}: no tile depth available (pe_rows/slice depths are 0)");
    }
    // The quantizing ScaleShift after this matmul shifts the Int32 C region
    // by `shift_to_bits(k, 8)` over the *full* reduction depth `k` (the
    // k-tiles accumulate in the C bank); the uop `shift` field is 5 bits
    // (0..=31) and `shift_to_bits` clamps to 31, so the shift always fits —
    // the guard remains as a net in case the clamp is ever raised.
    let ss_shift = shift_to_bits(k, 8);
    if ss_shift > 31 {
        bail!(
            "matmul k={k}: the output quantization needs a {ss_shift}-bit shift, \
              which does not fit the 5-bit uop shift field"
        );
    }
    Ok(MatMulTiles {
        m_t,
        m_tiles: m.div_ceil(m_t),
        n_t,
        n_tiles: n.div_ceil(n_t),
        k_t,
        k_tiles: k.div_ceil(k_t),
    })
}

/// Offchip slot width of a C-store row (bytes): `chm * bus/8` with
/// `chm = ceil(pe_cols*32 / bus)`.
pub fn c_slot_bytes(cfg: &HwConfig) -> u32 {
    let bus = cfg.dma_bus_bits;
    (cfg.pe_cols * 32).div_ceil(bus).saturating_mul(bus / 8)
}

/// Offchip slot width of an A-store row (bytes): `chm_a * bus/8` with
/// `chm_a = ceil(pe_rows*8 / bus)`.
pub fn a_slot_bytes(cfg: &HwConfig) -> u32 {
    let bus = cfg.dma_bus_bits;
    (cfg.pe_rows * 8).div_ceil(bus).saturating_mul(bus / 8)
}

/// Whether an A-store slot is re-loadable into a bank: `into_w` for the
/// A→W re-pack (slot must fit the W bank's `phys_cols` slices), otherwise
/// for the A→A round trip (slot must fit `pe_rows` A slices).
pub fn a_slot_reloadable(cfg: &HwConfig, into_w: bool) -> bool {
    let slot = a_slot_bytes(cfg);
    if into_w {
        slot <= cfg.phys_cols()
    } else {
        slot <= cfg.pe_rows
    }
}

/// Tile fit for a `VEC_POST` region (m, n) of `kind` (doc §4.3/§5.2).
///
/// Element-wise ops strip: the scheduler splits the region into
/// `(m_s x n_s)` strips at bank (0,0), with `n_s = min(n, pe_cols[, pe_rows])`
/// (the C read, plus the A read/write when the op touches the A bank) and
/// `m_s = min(m, c_depth[, a_depth])`, C-loading (or A-loading) each strip
/// from its off-chip region. They therefore fit any region width — the strip
/// only needs a non-degenerate bank geometry.
///
/// The row-reduction ops (RmsNorm, L2Norm, Softmax) fit any region width
/// except one Softmax case: when `n` exceeds the C bank row (`pe_cols`) the
/// scheduler runs the per-row multi-strip protocol (doc §4.3) — each row is
/// a `m = 1` sequence of flag-mode uops that C-loads the n-strips (strip
/// width `pe_cols` for RmsNorm/L2Norm, `min(pe_cols, pe_rows)` for Softmax),
/// accumulates the row scalar across them, runs the shared divider once,
/// and scales/stores the strips. Their other bounds are the 54-bit dividend
/// (RmsNorm: `n < 2^14`; L2Norm mirrors the bound — its COMPUTE uop carries
/// the full row width and the 32-bit sum-of-squares accumulator holds
/// `n·127²`) and non-degenerate bank geometry. Softmax rejects
/// `pe_rows < n <= pe_cols`: the C input stays bank-only (no region to
/// strip-load) and the pipe's A write has no column offset. Transpose reads
/// or writes whole bank rows and keeps the bank-width bounds.
pub fn vec_fit(kind: VecKind, m: u32, n: u32, cfg: &HwConfig) -> Result<()> {
    if m == 0 || n == 0 {
        bail!(
            "vector op {:?}: region shape (m={m}, n={n}) must be positive",
            kind
        );
    }
    if m > u16::MAX as u32 || n > u16::MAX as u32 {
        bail!(
            "vector op {:?}: region shape (m={m}, n={n}) exceeds the 16-bit uop fields",
            kind
        );
    }
    let c_depth = cfg.c_slice_depth();
    let a_depth = cfg.a_slice_depth();
    // Strip fit: every (m_s x n_s) strip is non-empty iff each bank family
    // the strip touches has at least one usable slice/row.
    let strip = |a_side: bool| -> Result<()> {
        if cfg.pe_cols == 0 {
            bail!(
                "vector op {:?}: pe_cols=0 — the strip C read has no width",
                kind
            );
        }
        if a_side && cfg.pe_rows == 0 {
            bail!(
                "vector op {:?}: pe_rows=0 — the strip A side has no width",
                kind
            );
        }
        if c_depth == 0 {
            bail!("vector op {:?}: C slice depth is 0 — no strip rows", kind);
        }
        if a_side && a_depth == 0 {
            bail!("vector op {:?}: A slice depth is 0 — no strip rows", kind);
        }
        Ok(())
    };
    let c_read = |m: u32, n: u32| -> Result<()> {
        if n > cfg.pe_cols {
            bail!(
                "vector op {:?}: region width n={n} exceeds pe_cols={} — the pipe \
                 reads the C row (pe_cols words wide)",
                kind,
                cfg.pe_cols
            );
        }
        if m > c_depth {
            bail!(
                "vector op {:?}: region rows m={m} exceed the C slice depth {c_depth}",
                kind
            );
        }
        Ok(())
    };
    let a_rw = |m: u32, n: u32| -> Result<()> {
        if n > cfg.pe_rows {
            bail!(
                "vector op {:?}: A-bank region width n={n} exceeds pe_rows={} \
                 (one A slice per column)",
                kind,
                cfg.pe_rows
            );
        }
        if m > a_depth {
            bail!(
                "vector op {:?}: A-bank region rows m={m} exceed the A slice depth {a_depth}",
                kind
            );
        }
        Ok(())
    };
    match kind {
        // C read -> A write (byte); strips (n_s <= min(pe_cols, pe_rows)).
        VecKind::ScaleShift => strip(true)?,
        // C read (Int16 domain) -> C write (Int16 word), in place; strips.
        VecKind::Silu => strip(false)?,
        // C read (Int8) -> C write (Int8 word), two passes (SS + scale); the
        // n*2^40 dividend is 54 bits, so n < 2^14. A wide region (n > pe_cols)
        // runs the per-row multi-strip protocol (doc §4.3): the row sum
        // accumulates across C-loaded n-strips, the divider runs once per row.
        VecKind::RmsNorm => {
            if n >= 1 << 14 {
                bail!(
                    "RmsNorm: n={n} must be < 2^14 (the row-sum dividend n*2^40 \
                     is 54 bits)"
                );
            }
            if n <= cfg.pe_cols {
                c_read(m, n)?;
            } else {
                strip(false)?;
            }
        }
        // C read (Int8) -> C write (Int8 word), two passes (SS + scale), the
        // RmsNorm structure with the constant 2^40 COMPUTE dividend and the
        // ss-floor 1. Same width bound as RmsNorm (the COMPUTE uop carries
        // the full row width; the 32-bit ss accumulator holds n*127^2).
        VecKind::L2Norm => {
            if n >= 1 << 14 {
                bail!(
                    "L2Norm: n={n} must be < 2^14 (the wide-strip COMPUTE uop \
                     carries the full row width, as RmsNorm)"
                );
            }
            if n <= cfg.pe_cols {
                c_read(m, n)?;
            } else {
                strip(false)?;
            }
        }
        // C read (Int32) -> A write (Int8 byte), three passes (max + exp/sum +
        // normalize). A wide region (n > pe_cols) stages its C input in a
        // CSlot region and runs the per-row multi-strip protocol: the row max
        // and the exp sum accumulate across C-loaded n-strips, the divider
        // runs once per row, and the A output stores per n-strip.
        VecKind::Softmax => {
            if n <= cfg.pe_cols && n <= cfg.pe_rows {
                c_read(m, n)?;
                a_rw(m, n)?;
            } else if n > cfg.pe_cols {
                strip(true)?;
            } else {
                // n <= pe_cols but n > pe_rows: the C input stays bank-only
                // (no region to strip-load) and the pipe's A write has no
                // column offset (one A slice per column) — not expressible.
                bail!(
                    "Softmax: n={n} fits the C row (pe_cols={}) but not the \
                     A row (pe_rows={}) — the A output has no column offset \
                     and the bank-only C input cannot be strip-loaded",
                    cfg.pe_cols,
                    cfg.pe_rows
                );
            }
        }
        // (m,n) C read -> (n,m) C write.
        VecKind::Transpose => {
            c_read(m, n)?;
            if m > cfg.pe_cols {
                bail!(
                    "Transpose: output width m={m} exceeds pe_cols={} — the \
                     transposed region is (n, m) in the C bank",
                    cfg.pe_cols
                );
            }
            if n > c_depth {
                bail!("Transpose: output rows n={n} exceed the C slice depth {c_depth}");
            }
        }
        // gate from C (src), up + output in A (dst); strips (both banks).
        VecKind::SwiGLU => strip(true)?,
        // A read (src) -> C write (dst), sign-extend only; strips (both banks).
        VecKind::Extend => strip(true)?,
        // Int8 in place on C (src == dst); same bank geometry as Silu.
        VecKind::Relu2 => strip(false)?,
        // A read + A write, in place (src == dst): pair rotation inside the
        // A row. Single-shot only: the pipe's pair index is the lane's
        // A-row column and its position the A-row row (it has no column or
        // row offset), so the region must fit one (m, n) A strip.
        VecKind::RoPE => {
            strip(true)?;
            if n > cfg.pe_rows {
                bail!(
                    "RoPE: region width n={n} exceeds pe_rows={} — the rotation \
                     pairs index the A row (one slice per column) and the pipe \
                     has no column offset",
                    cfg.pe_rows
                );
            }
            if m > a_depth {
                bail!(
                    "RoPE: region rows m={m} exceed the A slice depth {a_depth} \
                     — the position is the A row index and the pipe has no \
                     row offset"
                );
            }
        }
        // Two-bank A read (src, dst) + A write on dst: residual add.
        VecKind::Add => {
            if n <= cfg.pe_rows && m <= a_depth {
                a_rw(m, n)?;
            } else {
                strip(true)?;
            }
        }
        // The exact Add mirror (two-bank A read, A write on dst).
        VecKind::Sub => {
            if n <= cfg.pe_rows && m <= a_depth {
                a_rw(m, n)?;
            } else {
                strip(true)?;
            }
        }
        // C read (Int8) -> C write (Int8), in place; the scale factor rides
        // the uop's `scale_u` slot. Same bank geometry as Silu.
        VecKind::Scale => strip(false)?,
        // Flash Attention ops (doc §4.3/§5.2): the region is a query tile
        // and the scheduler expands it into per-row uops (one query row per
        // uop, the row state (m_i, l_i) held in the pipe registers across
        // them, cleared by the VEC_FLAG_RESET uop). The score/O_acc rows are
        // C-bank reads (n <= pe_cols), the P8/o8 rows are A-bank writes
        // (n <= pe_rows), and v1 keeps every row single-chunk (n <= lanes):
        // the row-state scalars and the opposite-bank O_acc latch are
        // per-row, so a multi-chunk row would need the v_mio/alpha chunk
        // plumbing that the single-chunk gate keeps out of the pipe. (Every
        // DSE config sets lanes = pe_cols, so the gate costs nothing in
        // practice.)
        VecKind::FlashSoftmax | VecKind::FlashNormalize => {
            let w = cfg.pe_cols.min(cfg.pe_rows).min(cfg.vector_lanes);
            if n > w {
                bail!(
                    "vector op {:?}: region width n={n} exceeds the single-chunk \
                     row width min(pe_cols, pe_rows, lanes)={w} — a flash row \
                     must fit one chunk (the row state and the opposite-bank \
                     O_acc latch are per-row)",
                    kind
                );
            }
            if m > c_depth {
                bail!(
                    "vector op {:?}: region rows m={m} exceed the C slice depth \
                     {c_depth} — the score/O_acc tile rows are C-bank rows",
                    kind
                );
            }
            if m > a_depth {
                bail!(
                    "vector op {:?}: region rows m={m} exceed the A slice depth \
                     {a_depth} — the P8/o8 tile rows are A-bank rows",
                    kind
                );
            }
        }
        // C read (x, `src` bank) + C write (y, `dst` bank) over the m axis,
        // depthwise K taps (K = the uop `shift`, 1..=4 — validated by the
        // scheduler/verify, not the fit): the `K x n` weight rows preload
        // into the A bank mirrored on the `src` C bank, so `n <= pe_rows`
        // (one A slice per column); `n <= pe_cols` for the C read. The
        // delay state is per column (it cannot cross a uop launch), so the
        // m rows must fit one C sweep; a region beyond the bank widths
        // n-strips like the element-wise ops (the columns are independent).
        VecKind::Conv1D => {
            if m > c_depth {
                bail!(
                    "Conv1D: region rows m={m} exceed the C slice depth {c_depth} — \
                     the per-column delay state is pipe-local (re-cleared at every \
                     uop launch), so the m rows must fit one C sweep"
                );
            }
            if n <= cfg.pe_cols && n <= cfg.pe_rows {
                c_read(m, n)?;
            } else if n > cfg.pe_cols {
                strip(true)?;
            } else {
                bail!(
                    "Conv1D: n={n} fits the C row (pe_cols={}) but not the A weight \
                     row (pe_rows={}) — the weights need one A slice per column and \
                     the bank-only C input cannot be strip-loaded",
                    cfg.pe_cols,
                    cfg.pe_rows
                );
            }
        }
    }
    Ok(())
}

/// Whether `m` rides the single-block fast path: the full m×m S/P regions
/// fit the banks, so no flash tiling is needed (and the lowering emits the
/// bit-identical single-block schedule).
pub fn attention_fast_path(m: u32, cfg: &HwConfig) -> bool {
    m <= cfg.pe_rows.min(cfg.pe_cols)
}

/// The Flash Attention tile geometry for `m` query rows (doc §5.1): the
/// query tile `B_r` (rows per query block) and the KV tile `B_c` (columns
/// per KV block). Both are clamped to every bank bound the tiles touch, so
/// a nonzero pair is always schedulable:
/// - `B_r = min(m, pe_rows, a_depth, c_depth)` — the S_ij/P8 tiles, the
///   per-tile q8/o8 A-stores and the bank-resident O_acc all carry B_r rows;
/// - `B_c = min(m, pe_cols, pe_rows, lanes, a_depth, c_depth)` — the S_ij
///   columns, the P8 columns, the V8 rows, the K^T8 columns and the
///   single-chunk flash uop rows.
///
/// The lowering uses the pair only on the flash path (`m > min(pe_rows,
/// pe_cols)`); the fast path runs the single m×m block (its softmax strip
/// protocol handles m > lanes on its own).
pub fn attention_tiles(m: u32, cfg: &HwConfig) -> (u32, u32) {
    let (a_d, c_d) = (cfg.a_slice_depth(), cfg.c_slice_depth());
    let b_r = m.min(cfg.pe_rows).min(a_d).min(c_d);
    let b_c = m
        .min(cfg.pe_cols)
        .min(cfg.pe_rows)
        .min(cfg.vector_lanes)
        .min(a_d)
        .min(c_d);
    (b_r, b_c)
}

/// Tile fit for `FusedAttention{m, d, heads}` (doc §5.1/§5.2).
///
/// The lowering (doc §5.1) runs the per-head weight-sliced projections
/// (matmuls (m, d_h, k=d) [QKV], (m, m, k=d_h) [S], (m, d_h, k=m) [O]),
/// then one Y matmul per head, `Y += O8_h·Wo[:,h]` (each (m, d, k=d_h),
/// `Wo` HeadSliced): a wide Y (d > pe_cols) stages its (m,n) strips in a
/// CSlot region (head 0 C-stores them, later heads C-load the running sum
/// before accumulating), a narrow Y accumulates in the C bank. The final
/// ScaleShift (m×d) strip-schedules over the region.
///
/// The k dimensions (QKV's k=d, O's k=m, Y's k=d_h) k-tile in the C bank
/// (bounded only by the shared slice depths, checked by [`matmul_tiles`]).
/// What bounds the array geometry: the *live* C intermediates (Q/K/V32, S,
/// O32) cannot be m/n-tiled (bank-wide, no CSlot region), and the quantized
/// q8/k8/v8/o8/p8/ktr8 regions A-store with one A slice per column. `d`
/// itself is unbounded (the Y matmul n/k-tiles and the final SS strips).
///
/// `m` beyond the array geometry rides the Flash Attention tiling (doc
/// §2.2/§5.1): query tiles `B_r` and KV tiles `B_c` ([`attention_tiles`])
/// keep the S_ij/P8 tiles, the per-tile q8/o8 A-stores and the bank-resident
/// O_acc accumulator within the banks, so the m×m S/P matrices are never
/// materialized and `m` is bounded only by the off-chip regions. The fast
/// path ([`attention_fast_path`]) keeps the bounds above (the full S/P
/// regions must fit the banks) and is bit-identical to the pre-flash
/// schedule.
pub fn attention_fit(m: u32, d: u32, heads: u32, cfg: &HwConfig) -> Result<()> {
    if d % heads != 0 {
        bail!("FusedAttention: d={d} must be divisible by heads={heads}");
    }
    // The QK^T / PV matmuls run Int8 x Int8 through A->W re-packs (the K^T8
    // / V8 / O8 operands are Int8 A-store rows re-loaded into the W banks):
    // a narrower array would silently truncate the Int8 re-pack bytes into
    // 4-/2-bit W slices. FusedAttention therefore requires an Int8 array
    // (a mixed-precision model with Int8 attention gets one via
    // `model_precision`; its Int4/Ternary FFN layers keep their packed
    // DMA loads).
    if cfg.precision.weight_bits() < 8 {
        bail!(
            "FusedAttention requires an Int8 array (weight_bits >= 8), got {} — \
             the Int8 A->W re-pack operands (K^T8/V8/O8) would be truncated \
             into {}-bit W slices",
            cfg.precision.name(),
            cfg.precision.weight_bits()
        );
    }
    let d_h = d / heads;
    if d_h > cfg.pe_cols {
        bail!(
            "FusedAttention: d_h={d_h} exceeds pe_cols={} — the QKV output \
             width (bank-wide C rows)",
            cfg.pe_cols
        );
    }
    if d_h > cfg.pe_rows {
        bail!(
            "FusedAttention: d_h={d_h} exceeds pe_rows={} — the Q/K/V \
             quantized outputs (Int8) live in the A bank (one slice per column)",
            cfg.pe_rows
        );
    }
    if d_h > cfg.a_slice_depth() || d_h > cfg.c_slice_depth() {
        bail!(
            "FusedAttention: d_h={d_h} exceeds an A/C slice depth — the K^T8 \
             region (d_h rows) is A-stored and the transposed ktr read",
        );
    }
    if attention_fast_path(m, cfg) {
        // Single-block fast path: the live C intermediates (Q/K/V32, the
        // m×m S, O32) and the m-wide A-stores (P8, K^T8) must fit one
        // m-tile (there is no C load).
        if m > cfg.a_slice_depth() || m > cfg.c_slice_depth() {
            bail!(
                "FusedAttention: m={m} exceeds an A/C slice depth — the q8/p8/o8 \
                 (m×d_h) A-stores and the S/QKV live C regions (m rows) must fit \
                 one m-tile (there is no C load)",
            );
        }
    } else {
        // Flash tiling: only the B_r × B_c tiles and the d_h-wide rows must
        // fit the banks; m itself is bounded only by the off-chip regions.
        let (b_r, b_c) = attention_tiles(m, cfg);
        if b_r == 0 || b_c == 0 {
            bail!(
                "FusedAttention: m={m} cannot tile — degenerate bank geometry \
                 (pe_rows={}, pe_cols={}, lanes={}, a_depth={}, c_depth={})",
                cfg.pe_rows,
                cfg.pe_cols,
                cfg.vector_lanes,
                cfg.a_slice_depth(),
                cfg.c_slice_depth()
            );
        }
        if d_h > cfg.vector_lanes {
            bail!(
                "FusedAttention: d_h={d_h} exceeds vector_lanes={} — the flash \
                 O_acc rescale / FlashNormalize rows are single-chunk (one \
                 lane per head dimension); the fast path (m <= min(pe_rows, \
                 pe_cols) = {}) keeps the multi-chunk softmax strip protocol",
                cfg.vector_lanes,
                cfg.pe_rows.min(cfg.pe_cols)
            );
        }
        if m > cfg.a_slice_depth() {
            bail!(
                "FusedAttention: m={m} exceeds the A slice depth {} — the head's \
                 o8 output (m x d_h) is one full A tenant the per-tile \
                 FlashNormalize uops write their query rows into",
                cfg.a_slice_depth()
            );
        }
        if d <= cfg.pe_cols {
            bail!(
                "FusedAttention: d={d} <= pe_cols={} with m={m} > min(pe_rows, pe_cols) \
                 — the flash path's Y (m, d) is bank-only (no CSlot region), so its \
                 m-tiles cannot be staged; a narrow Y rides the fast path \
                 (m <= min(pe_rows, pe_cols))",
                cfg.pe_cols
            );
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg() -> HwConfig {
        HwConfig {
            model: "m".into(),
            tech: "t".into(),
            pe_rows: 8,
            pe_cols: 8,
            precision: crate::Precision::Int8,
            weight_sram_kb: 32,
            act_sram_kb: 32,
            acc_sram_kb: 16,
            dma_bus_bits: 128,
            vector_lanes: 8,
            fifo_depth: 16,
            spare_pe_cols: 1,
            spare_sram_rows: 1,
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
            dse: Default::default(),
        }
    }

    #[test]
    fn matmul_tiling_3d() {
        let c = cfg(); // rows=8, cols=8 (pcols=9), a_depth=4096, w_depth=3640, c_depth=512
        // Only m spills: m=16 -> two m-tiles of 8; n and k fit one tile.
        let t = matmul_tiles(16, 8, 8, &c).expect("fits");
        assert_eq!(t.m_t, 8);
        assert_eq!(t.m_tiles, 2);
        assert_eq!(t.n_t, 8);
        assert_eq!(t.n_tiles, 1);
        assert_eq!(t.k_t, 8);
        assert_eq!(t.k_tiles, 1);
        // tile = k_t + 2*m_t + pcols - 1 = 8 + 16 + 9 - 1 = 32
        assert_eq!(t.tile_cycles(&c), 32);

        // n > pe_cols now n-tiles (was a hard reject): n=9 -> n_t=8, n_tiles=2.
        let t = matmul_tiles(8, 9, 8, &c).expect("n-tiles");
        assert_eq!(t.n_t, 8);
        assert_eq!(t.n_tiles, 2);

        // k > pe_rows now k-tiles (was a hard reject): k=9 -> k_t=8, k_tiles=2.
        let t = matmul_tiles(8, 8, 9, &c).expect("k-tiles");
        assert_eq!(t.k_t, 8);
        assert_eq!(t.k_tiles, 2);

        // All three spill at once (m=20, n=20, k=20 on an 8x8 array).
        let t = matmul_tiles(20, 20, 20, &c).expect("3d");
        assert_eq!((t.m_t, t.m_tiles), (8, 3));
        assert_eq!((t.n_t, t.n_tiles), (8, 3));
        assert_eq!((t.k_t, t.k_tiles), (8, 3));
    }

    #[test]
    fn matmul_tiles_shift_bound() {
        // A config that can express a deep k (pe_rows=512, A-depth 512).
        // The 5-bit uop shift field holds 0..=31 and `shift_to_bits` clamps
        // to 31, so k is bounded by geometry here, not the shift field.
        let mut c = cfg();
        c.pe_rows = 512;
        c.act_sram_kb = 256; // A-depth = 256KiB*8 / (512*8) = 512
        assert!(
            matmul_tiles(8, 8, 256, &c).is_ok(),
            "k=256 -> 15-bit shift fits"
        );
        assert!(
            matmul_tiles(8, 8, 512, &c).is_ok(),
            "k=512 -> 16-bit shift now fits the 5-bit field"
        );
    }

    #[test]
    fn slots_and_reloadability() {
        let c = cfg(); // rows=8, cols=8, bus=128
        assert_eq!(c_slot_bytes(&c), 32); // chm=2 * 16
        assert_eq!(a_slot_bytes(&c), 16); // chm_a=1 * 16
        // 16 > 8 A slices and 16 > 9 W slices: not re-loadable at bus=128.
        assert!(!a_slot_reloadable(&c, false));
        assert!(!a_slot_reloadable(&c, true));
        let mut c2 = cfg();
        c2.dma_bus_bits = 64;
        assert_eq!(a_slot_bytes(&c2), 8); // chm_a=1 * 8
        assert!(a_slot_reloadable(&c2, false));
        assert!(a_slot_reloadable(&c2, true));
    }

    #[test]
    fn vec_fit_rules() {
        let c = cfg();
        assert!(vec_fit(VecKind::Softmax, 8, 8, &c).is_ok());
        // Wide Softmax (n > pe_cols) fits via the per-row multi-strip
        // protocol.
        assert!(vec_fit(VecKind::Softmax, 8, 16, &c).is_ok(), "wide strips");
        assert!(
            vec_fit(VecKind::Softmax, 8, 1024, &c).is_ok(),
            "wide strips"
        );
        assert!(vec_fit(VecKind::RmsNorm, 8, 8, &c).is_ok());
        // Wide RmsNorm (n > pe_cols) fits via the per-row multi-strip
        // protocol, up to the 54-bit dividend bound n < 2^14.
        assert!(vec_fit(VecKind::RmsNorm, 8, 32, &c).is_ok(), "wide strips");
        assert!(
            vec_fit(VecKind::RmsNorm, 8, 1024, &c).is_ok(),
            "wide strips"
        );
        assert!(vec_fit(VecKind::RmsNorm, 8, 8192, &c).is_ok(), "n = 2^13");
        assert!(
            vec_fit(VecKind::RmsNorm, 8, 16384, &c).is_err(),
            "n >= 2^14"
        );
        // L2Norm mirrors the RmsNorm bounds (single-shot, wide strips,
        // n < 2^14).
        assert!(vec_fit(VecKind::L2Norm, 8, 8, &c).is_ok());
        assert!(vec_fit(VecKind::L2Norm, 8, 32, &c).is_ok(), "wide strips");
        assert!(vec_fit(VecKind::L2Norm, 8, 8192, &c).is_ok(), "n = 2^13");
        assert!(vec_fit(VecKind::L2Norm, 8, 16384, &c).is_err(), "n >= 2^14");
        assert!(
            vec_fit(VecKind::Transpose, 16, 8, &c).is_err(),
            "out width m=16 > 8"
        );
        // Element-wise ops strip: any n fits (the scheduler C/A-loads the
        // strips), so widths beyond the bank width are legal.
        assert!(vec_fit(VecKind::ScaleShift, 8, 9, &c).is_ok(), "strips");
        assert!(vec_fit(VecKind::ScaleShift, 8, 512, &c).is_ok(), "strips");
        assert!(vec_fit(VecKind::Silu, 8, 512, &c).is_ok(), "strips");
        assert!(vec_fit(VecKind::SwiGLU, 8, 512, &c).is_ok(), "strips");
        assert!(vec_fit(VecKind::Extend, 8, 512, &c).is_ok(), "strips");
        assert!(vec_fit(VecKind::Extend, 8, 8, &c).is_ok());
        // Sub mirrors Add (A-bank geometry: n <= pe_rows single-shot).
        assert!(vec_fit(VecKind::Sub, 8, 8, &c).is_ok());
        assert!(vec_fit(VecKind::Sub, 8, 512, &c).is_ok(), "strips");
        // Scale is a C-read element-wise op (strips any width).
        assert!(vec_fit(VecKind::Scale, 8, 8, &c).is_ok());
        assert!(vec_fit(VecKind::Scale, 8, 512, &c).is_ok(), "strips");
        // Conv1D: the weights occupy K A rows (K <= 4 <= a_depth), so the
        // fit is the C read width + the A row width (n <= pe_rows).
        assert!(vec_fit(VecKind::Conv1D, 8, 8, &c).is_ok());
        assert!(vec_fit(VecKind::Conv1D, 8, 32, &c).is_ok(), "n-strips");
        // Flash ops: query-tile regions (m rows, the scheduler expands them
        // into per-row uops), single-chunk row width
        // min(pe_cols, pe_rows, lanes), tile rows within the slice depths.
        assert!(vec_fit(VecKind::FlashSoftmax, 8, 8, &c).is_ok());
        assert!(vec_fit(VecKind::FlashNormalize, 8, 8, &c).is_ok());
        assert!(
            vec_fit(VecKind::FlashSoftmax, 512, 8, &c).is_ok(),
            "m <= c_depth=512"
        );
        assert!(
            vec_fit(VecKind::FlashSoftmax, 513, 8, &c).is_err(),
            "m=513 > c_depth=512"
        );
        assert!(
            vec_fit(VecKind::FlashSoftmax, 1, 9, &c).is_err(),
            "n=9 > 8: single-chunk row"
        );
        let mut fl = cfg();
        fl.vector_lanes = 4;
        assert!(vec_fit(VecKind::FlashSoftmax, 8, 4, &fl).is_ok(), "lanes=4");
        assert!(
            vec_fit(VecKind::FlashNormalize, 8, 5, &fl).is_err(),
            "n=5 > lanes=4"
        );

        // Wider config: the narrow (single-uop) Softmax path needs n to fit
        // both bank widths; beyond that the wide-strip path takes over.
        let mut w = cfg();
        w.pe_cols = 16;
        w.acc_sram_kb = 1024; // C depth for n=1024+ rows-of-cols
        assert!(vec_fit(VecKind::Softmax, 8, 8, &w).is_ok());
        // n=16: pe_rows=8 < n <= pe_cols=16 — the C input stays bank-only
        // (no region to strip-load) and the A write has no column offset.
        assert!(
            vec_fit(VecKind::Softmax, 8, 16, &w).is_err(),
            "n=16: pe_rows < n <= pe_cols is not expressible"
        );
        w.pe_rows = 16;
        assert!(vec_fit(VecKind::Softmax, 8, 16, &w).is_ok(), "narrow");
        w.pe_cols = 2048;
        w.pe_rows = 2048;
        assert!(vec_fit(VecKind::RmsNorm, 8, 1024, &w).is_ok());
        assert!(vec_fit(VecKind::RmsNorm, 8, 512, &w).is_ok());
        assert!(vec_fit(VecKind::L2Norm, 8, 1024, &w).is_ok());
    }

    #[test]
    fn attention_fit_rules() {
        // rows=8, cols=8, bus=64: m <= 8, d_h <= 8 (the live-C and A-store
        // widths); d itself is unbounded (Y 3D-tiles + CSlot, SS strips).
        let mut c = cfg();
        c.dma_bus_bits = 64;
        assert!(attention_fit(8, 8, 2, &c).is_ok());
        // d=16 (d_h=8) fits: the Y matmul n/k-tiles over d and CSlot-stores
        // its strips; the final SS strips at width min(d, pe_cols).
        assert!(
            attention_fit(8, 16, 2, &c).is_ok(),
            "d=16 Y-tiles on 8 cols"
        );
        // Deep d with d_h=8: d=64 k-tiles the QKV/Y reductions.
        assert!(attention_fit(8, 64, 8, &c).is_ok(), "deep d, d_h=8");
        // m=16 > pe_rows=8: the flash tiling takes over (8-row query tiles,
        // 8-column KV tiles) — the m×m S/P matrices are never materialized.
        // (d=16 > pe_cols: the flash Y is a CSlot; a narrow Y (d <= pe_cols)
        // is bank-only and its m-tiles cannot be staged — rejected below.)
        assert!(attention_fit(16, 16, 2, &c).is_ok(), "m=16 flash-tiles");
        assert_eq!(attention_tiles(16, &c), (8, 8));
        assert!(
            attention_fit(16, 8, 2, &c).is_err(),
            "flash + narrow Y (d <= pe_cols)"
        );
        assert!(attention_fast_path(8, &c) && !attention_fast_path(9, &c));
        // Deep sequences on the same 8x8 array: m=512 tiles into 64×64
        // blocks; only the off-chip regions carry m. (The 32KiB/16KiB SRAMs
        // give a_depth=4096 / c_depth=512, far beyond the 8-row tiles.)
        assert!(attention_fit(128, 64, 8, &c).is_ok(), "m=128 flash");
        assert!(attention_fit(256, 512, 64, &c).is_ok(), "m=256 flash");
        assert!(attention_fit(512, 512, 64, &c).is_ok(), "m=512 flash");
        assert_eq!(attention_tiles(512, &c), (8, 8));
        // The flash O_acc rescale / FlashNormalize rows are single-chunk:
        // d_h > lanes rejects (the fast path keeps the multi-chunk softmax
        // strip protocol, so m=8 with the same config still fits).
        let mut fl = cfg();
        fl.vector_lanes = 4;
        assert!(
            attention_fit(16, 32, 4, &fl).is_err(),
            "d_h=8 > lanes=4 (flash)"
        );
        assert!(
            attention_fit(8, 32, 4, &fl).is_ok(),
            "fast path ignores lanes"
        );
        // d_h=16 > pe_cols=8: the QKV output width (bank-wide C rows).
        assert!(attention_fit(8, 16, 1, &c).is_err(), "d_h=16 > pe_cols=8");
        // d_h=16 > pe_rows=8: the q8/k8/v8 A-store widths (heads=2, d=32).
        assert!(attention_fit(8, 32, 2, &c).is_err(), "d_h=16 > pe_rows=8");
        // FusedAttention needs an Int8 array: the Int8 A->W re-pack operands
        // (K^T8/V8/O8) would be truncated into 4-/2-bit W slices otherwise.
        let mut c4 = cfg();
        c4.precision = crate::Precision::Int4;
        assert!(attention_fit(8, 8, 2, &c4).is_err(), "Int4 array");
        let mut ct = cfg();
        ct.precision = crate::Precision::Ternary;
        assert!(attention_fit(8, 8, 2, &ct).is_err(), "Ternary array");
    }
}
