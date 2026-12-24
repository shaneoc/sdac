//! Area and cycle models for the DSE sweep (doc §6).
//!
//! Tile fit is `sdac_ir::tiling` (shared with the compiler, so the two
//! cannot disagree about feasibility). This module adds the §6 area model
//! (µm²) and the per-layer cycle roofline. The cycle model scores each
//! layer's *standard lowering* (doc §5.1) as `max(compute, dma) + 2·nops` —
//! the same structure as the compiler's per-uop `est_cycles` (§5.2) without
//! running the scheduler (the DSE must not depend on `sdac-compiler`), and
//! without counting in-chip re-pack traffic (documented approximation).

use anyhow::{Result, ensure};
use sdac_ir::microcode::{VEC_DIV_STEPS, VEC_ISQ_STEPS, VEC_SMX_DIV_STEPS, VecKind};
use sdac_ir::model::{LayerSpec, ModelGraph};
use sdac_ir::tiling::{
    MatMulTiles, attention_fast_path, attention_fit, attention_tiles, matmul_tiles, vec_fit,
};
use sdac_ir::{HwConfig, Precision, TechSpec, packed_row_bytes};

/// The model's array precision: the widest weight precision used
/// (Int8 > Int4 > Ternary); one precision mode per build.
pub fn model_precision(model: &ModelGraph) -> Precision {
    let rank = |p: Precision| match p {
        Precision::Int8 => 3,
        Precision::Int4 => 2,
        Precision::Ternary => 1,
    };
    let mut best = Precision::Ternary;
    for layer in &model.layers {
        let p = match layer {
            LayerSpec::MatMul { weight, .. }
            | LayerSpec::FusedAttention { weight, .. }
            | LayerSpec::GatedDeltaNet { weight, .. }
            | LayerSpec::SwiGLU { weight, .. }
            | LayerSpec::Relu2FFN { weight, .. }
            // BitNetFFN's gate/up/down are array weights; its optional
            // sub-norm scale is a vec-consumed raw-Int8 Conv1D operand (as
            // RmsNormW's), so it never sets the array precision.
            | LayerSpec::BitNetFFN { weight, .. } => *weight,
            LayerSpec::RmsNorm { .. }
            // RmsNormW's weight is a vec-consumed raw-Int8 Conv1D operand,
            // not an array weight: it never sets the PE array precision.
            | LayerSpec::RmsNormW { .. }
            | LayerSpec::L2Norm { .. }
            | LayerSpec::Softmax { .. }
            | LayerSpec::RoPE { .. }
            | LayerSpec::ResidualSave { .. }
            | LayerSpec::ResidualAdd { .. } => continue,
        };
        if rank(p) > rank(best) {
            best = p;
        }
    }
    best
}

/// Area breakdown of one candidate in µm² (doc §6).
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct AreaBreakdown {
    pub pe: f64,
    pub sram: f64,
    pub vec: f64,
    pub fifo: f64,
    pub router: f64,
    pub raw: f64,
    /// `raw / routing_utilization` — compared against the die budget.
    pub die: f64,
}

/// The §6 area model.
pub fn area(cfg: &HwConfig, tech: &TechSpec) -> AreaBreakdown {
    let rows = f64::from(cfg.pe_rows);
    let cols = f64::from(cfg.pe_cols);
    let sp = f64::from(cfg.spare_pe_cols);
    let pe = (rows * cols + rows * sp)
        * tech.pe_area(cfg.precision)
        * (1.0 + tech.spare_overhead_factor * sp / cols);

    // Bit rows across the three bank families (spare rows scale the macro).
    let total_rows = u64::from(cfg.pe_rows) * u64::from(cfg.a_slice_depth())
        + u64::from(cfg.phys_cols()) * u64::from(cfg.w_slice_depth())
        + u64::from(cfg.pe_cols) * u64::from(cfg.c_slice_depth());
    let spare_rows = (total_rows / 8).max(1);
    let sram = cfg.sram_total_bits() as f64
        * tech.sram_bit_area_um2()
        * (1.0 + spare_rows as f64 / total_rows.max(1) as f64);

    // The vector pipe: the lane datapath (32 std cells per lane) plus the
    // Flash Attention row-state register file (doc §2.2/§4.3): `pe_rows`
    // entries x 64 bits (the per-query-row m_i/l_i state), one std cell
    // per bit. The state file is unconditional — it lives in the pipe
    // regardless of the model.
    let vec = f64::from(cfg.vector_lanes) * tech.std_cell_area_um2 * 32.0
        + f64::from(cfg.pe_rows) * 64.0 * tech.std_cell_area_um2;

    // One FIFO entry per stream: an A row (pe_rows bytes), a W row
    // (phys_cols weight elements at the array's weight width), a C row
    // (pe_cols words).
    let fifo_bits = u64::from(cfg.fifo_depth)
        * (u64::from(cfg.pe_rows) * 8
            + u64::from(cfg.phys_cols()) * u64::from(cfg.precision.weight_bits())
            + u64::from(cfg.pe_cols) * 32);
    let fifo = fifo_bits as f64 * tech.sram_bit_area_um2();

    let router = rows * cols * 2.0 * tech.std_cell_area_um2 * 8.0;

    let raw = pe + sram + vec + fifo + router;
    let die = raw / tech.routing_utilization;
    AreaBreakdown {
        pe,
        sram,
        vec,
        fifo,
        router,
        raw,
        die,
    }
}

/// One layer's roofline row (doc §6).
#[derive(Debug, Clone, PartialEq, serde::Serialize)]
pub struct LayerRow {
    pub index: usize,
    pub kind: &'static str,
    pub shape: String,
    /// Compute/pipe busy cycles (§4.1/§4.3).
    pub compute: u64,
    /// Off-chip bytes moved by the layer.
    pub dma_bytes: u64,
    /// `max(ceil(bytes/(bus/8)), ceil(bytes/bw))`.
    pub dma_cycles: u64,
    /// The standard lowering's op count (program ops + one DMA per operand
    /// block).
    pub nops: u32,
    /// `max(compute, dma_cycles) + 2·nops`.
    pub cycles: u64,
}

fn chunks(n: u32, lanes: u32) -> u64 {
    u64::from((n + lanes.saturating_sub(1)) / lanes.max(1))
}

/// One Softmax row's pipe cycles (doc §4.3/§6): three chunk passes (row
/// max, exp-sum, normalize) plus the single 33-step division (the legacy
/// dead isqrt pass is gone). A wide region (`n > pe_cols`) runs the
/// per-row multi-strip protocol over `min(pe_cols, pe_rows)`-wide strips
/// (the pipe's A write has no column offset), so the strip count — not the
/// lane count — bounds the passes.
fn softmax_row_cycles(n: u32, cfg: &HwConfig, lanes: u32) -> u64 {
    let c = if n > cfg.pe_cols {
        chunks(n, cfg.pe_cols.min(cfg.pe_rows))
    } else {
        chunks(n, lanes)
    };
    3 * c + u64::from(VEC_SMX_DIV_STEPS)
}

/// Σ over every (m,n,k) sub-tile of `k_j + 2·m_j + pcols − 1` (the §4.1
/// full-width stream, exact last tile, no padding). The n width does not
/// change the sweep length, so the n-tiles multiply the work.
fn sum_tiles(m: u32, k: u32, t: &MatMulTiles, cfg: &HwConfig) -> u64 {
    let mut total = 0u64;
    for mi in 0..t.m_tiles {
        let m_j = m.saturating_sub(mi * t.m_t).min(t.m_t);
        for ki in 0..t.k_tiles {
            let k_j = k.saturating_sub(ki * t.k_t).min(t.k_t);
            total += u64::from(k_j) + 2 * u64::from(m_j) + u64::from(cfg.phys_cols()) - 1;
        }
    }
    total * u64::from(t.n_tiles)
}

/// The standard 3D matmul lowering's uop count: per (m,n,k) sub-tile an
/// A-load, W-load, and compute (the single C bank pair re-loads the A
/// sub-tile per n-tile and the W sub-tile per m-tile); per (m,n) strip an
/// output C-store when the matmul is the model output; plus the program
/// frame (SELF_TEST/HARVEST/HALT).
fn matmul_nops(t: &MatMulTiles, output: bool) -> u32 {
    let sub = t.m_tiles * t.n_tiles * t.k_tiles;
    3 * sub + if output { t.m_tiles * t.n_tiles } else { 0 } + 3
}

/// A packed W region addresses a column sub-tile at `col * weight_bits /
/// 8` bytes into each row, and the DMA unpacker has no bit-phase field:
/// every n-tile offset must be a whole number of packed elements, so a
/// multi-tile n loop must step by a multiple of the packing width
/// (`8 / weight_bits`). The scheduler rejects a misaligned W-load at
/// compile time; this pre-rejects the candidate so the sweep never selects
/// a configuration the compiler cannot schedule. (A single n-tile — `n <=
/// pe_cols` — loads at column 0 and is always aligned; Int8 packs one
/// element per byte and is always aligned.)
fn packed_n_fit(t: &MatMulTiles, weight: Precision) -> Result<()> {
    let wb = u64::from(weight.weight_bits());
    ensure!(
        t.n_tiles == 1 || u64::from(t.n_t) * wb % 8 == 0,
        "packed {} weight: the n-tile step {} is not a whole number of \
         {}-bit packed elements — a W-load column offset would split a packed \
         byte (the DMA unpacker has no bit-phase field)",
        weight.name(),
        t.n_t,
        wb
    );
    Ok(())
}

fn dma_cycles(bytes: u64, cfg: &HwConfig, tech: &TechSpec) -> u64 {
    if bytes == 0 {
        return 0;
    }
    let bus_bytes = u64::from(cfg.dma_bus_bits / 8).max(1);
    let bw = (bytes as f64 / tech.offchip_bytes_per_cycle().max(1e-9)).ceil() as u64;
    bytes.div_ceil(bus_bytes).max(bw)
}

/// Fit + score one layer for a candidate (doc §6). `in_shape` is the
/// layer's running input shape (rows, cols) — shape-preserving layers
/// (residuals) carry no shape of their own and report it here. The `Err`
/// is the tile-fit rejection reason (the candidate is infeasible).
pub fn layer_row(
    index: usize,
    layer: &LayerSpec,
    in_shape: (u32, u32),
    cfg: &HwConfig,
    tech: &TechSpec,
) -> Result<LayerRow> {
    let lanes = cfg.vector_lanes;
    let row =
        |kind: &'static str, shape: String, compute: u64, dma_bytes: u64, nops: u32| -> LayerRow {
            let dma = dma_cycles(dma_bytes, cfg, tech);
            LayerRow {
                index,
                kind,
                shape,
                compute,
                dma_bytes,
                dma_cycles: dma,
                nops,
                cycles: compute.max(dma) + 2 * u64::from(nops),
            }
        };
    match layer {
        LayerSpec::MatMul {
            m, n, k, weight, ..
        } => {
            let t = matmul_tiles(*m, *n, *k, cfg)?;
            packed_n_fit(&t, *weight)?;
            let compute = sum_tiles(*m, *k, &t, cfg);
            // The 3D lowering reloads A per n-tile and W per m-tile; the
            // C output is counted unconditionally (documented approximation
            // — the scheduler stores it only for the model output). The W
            // rows are bit-packed at the layer's weight precision.
            let bytes = u64::from(t.n_tiles) * u64::from(*m) * u64::from(*k)
                + u64::from(t.m_tiles) * u64::from(*k) * u64::from(packed_row_bytes(*n, *weight))
                + 4 * u64::from(*m) * u64::from(*n);
            Ok(row(
                "MatMul",
                format!("{}x{}x{}", m, n, k),
                compute,
                bytes,
                matmul_nops(&t, true),
            ))
        }
        LayerSpec::SwiGLU { m, n, weight, .. } => {
            let t = matmul_tiles(*m, *n, 2 * *n, cfg)?;
            packed_n_fit(&t, *weight)?;
            vec_fit(VecKind::SwiGLU, *m, *n, cfg)?;
            // Gate and up matmul: same (m, n, 2n) shape, both A/W/compute
            // per sub-tile (A conservatively counted per matmul), plus the
            // SwiGLU pipe pass.
            let sub = t.m_tiles * t.n_tiles * t.k_tiles;
            let compute =
                2 * sum_tiles(*m, 2 * *n, &t, cfg) + u64::from(*m) * (3 * chunks(*n, lanes));
            let bytes = u64::from(*m) * 2 * u64::from(*n)
                + 2 * u64::from(2 * *n) * u64::from(packed_row_bytes(*n, *weight))
                + u64::from(*m) * u64::from(*n);
            Ok(row(
                "SwiGLU",
                format!("{}x{}", m, n),
                compute,
                bytes,
                6 * sub + 3,
            ))
        }
        LayerSpec::RmsNorm { m, n } => {
            vec_fit(VecKind::RmsNorm, *m, *n, cfg)?;
            // Two chunk passes (accumulate the sum of squares, then scale)
            // plus the 54-bit division and the 32-step integer square root.
            // A wide region (n > pe_cols) runs the per-row multi-strip
            // protocol: the same two passes over `chunks(n, pe_cols)` strips
            // and one divider run per row. Off-chip C traffic is not counted
            // here (documented approximation — the producer matmul already
            // counts the C region output).
            let compute =
                u64::from(*m) * (2 * chunks(*n, lanes) + u64::from(VEC_DIV_STEPS + VEC_ISQ_STEPS));
            Ok(row("RmsNorm", format!("{}x{}", m, n), compute, 0, 2))
        }
        LayerSpec::RmsNormW { m, n, weight: _ } => {
            vec_fit(VecKind::RmsNorm, *m, *n, cfg)?;
            vec_fit(VecKind::Conv1D, *m, *n, cfg)?;
            // The RmsNorm pass (two chunk passes + the 54-bit division + the
            // 32-step isqrt) followed by the Conv1D(K=1) per-column scale (one
            // chunk pass). The `1 x n` raw-Int8 weight is DMA'd into the A bank
            // (n bytes); the C traffic is not counted (documented approximation,
            // as RmsNorm).
            let compute =
                u64::from(*m) * (3 * chunks(*n, lanes) + u64::from(VEC_DIV_STEPS + VEC_ISQ_STEPS));
            Ok(row(
                "RmsNormW",
                format!("{}x{}", m, n),
                compute,
                u64::from(*n),
                3,
            ))
        }
        LayerSpec::L2Norm { m, n } => {
            vec_fit(VecKind::L2Norm, *m, *n, cfg)?;
            // Identical cycle structure to RmsNorm (two chunk passes plus
            // the 54-bit division and the 32-step integer square root —
            // the L2Norm dividend 2^40 still takes the 54-bit divider); a
            // wide region (n > pe_cols) runs the same per-row multi-strip
            // protocol. Off-chip C traffic is not counted here (documented
            // approximation, as RmsNorm).
            let compute =
                u64::from(*m) * (2 * chunks(*n, lanes) + u64::from(VEC_DIV_STEPS + VEC_ISQ_STEPS));
            Ok(row("L2Norm", format!("{}x{}", m, n), compute, 0, 2))
        }
        LayerSpec::Softmax { m, n } => {
            vec_fit(VecKind::Softmax, *m, *n, cfg)?;
            // Three chunk passes (row max, exp-sum, normalize) plus the
            // 33-step division (the legacy dead isqrt pass is gone). A wide
            // region (n > pe_cols) strips at min(pe_cols, pe_rows). Off-chip
            // traffic is not counted (documented approximation, as RmsNorm).
            let compute = u64::from(*m) * softmax_row_cycles(*n, cfg, lanes);
            Ok(row("Softmax", format!("{}x{}", m, n), compute, 0, 2))
        }
        LayerSpec::FusedAttention {
            m,
            d,
            heads,
            kv_heads,
            rope_dim,
            weight,
            ..
        } => {
            attention_fit(*m, *d, *heads, cfg)?;
            if rope_dim.is_some() {
                // Inline RoPE rotates each (m, d_h) head region in the A
                // bank (Q per head, K per KV group).
                vec_fit(VecKind::RoPE, *m, *d / *heads, cfg)?;
            }
            let d_h = *d / heads;
            let kv_heads = kv_heads.unwrap_or(*heads);
            // Wq/Wo full (d x d each), Wk/Wv grouped (d x kv_d each), at the
            // layer's packed weight width. (The S/O/Y matmuls consume A->W
            // re-packs, counted in the A/Q/Y terms below.)
            let w_bytes = 2
                * u64::from(*d)
                * (u64::from(packed_row_bytes(*d, *weight))
                    + u64::from(packed_row_bytes(kv_heads * d_h, *weight)));
            // Wide Y (d > pe_cols) stages its (m,n) strips in a CSlot
            // region: head 0 C-stores them and each later head C-loads the
            // running sum before accumulating (one C DMA uop per strip each
            // way) — (2·heads−1)·4·m·d extra bytes. A narrow Y accumulates
            // in the C bank (no C traffic).
            let wide_y = *d > cfg.pe_cols;
            let y_c_bytes = if wide_y {
                (2 * u64::from(*heads) - 1) * u64::from(*m) * u64::from(*d) * 4
            } else {
                0
            };
            if attention_fast_path(*m, cfg) {
                // ---- single-block fast path (doc §5.1): the full m×m S/P
                // regions fit the banks, so the schedule is bit-identical
                // to the pre-flash lowering and the model is the legacy
                // whole-block form. ----
                // The four matmul families (QKV, S, O, Y) each 3D-tile their own
                // shape (QKV k-tiles at k=d, O k-tiles at k=m).
                let tq = matmul_tiles(*m, d_h, *d, cfg)?; // QKV
                let ts = matmul_tiles(*m, *m, d_h, cfg)?; // S (k=d_h)
                let to = matmul_tiles(*m, d_h, *m, cfg)?; // O (k=m)
                let ty = matmul_tiles(*m, *d, d_h, cfg)?; // Y per head (k=d_h)
                let per_head = 3 * sum_tiles(*m, *d, &tq, cfg) // QKV (k=d)
                    + 3 * u64::from(*m) * chunks(d_h, lanes) // SS q8/k8/v8
                    + u64::from(*m) * chunks(d_h, lanes) // Extend (m,d_h)
                    + u64::from(*m) * u64::from(d_h) // Transpose
                    + u64::from(d_h) * chunks(*m, lanes) // SS(0) (d_h,m)
                    + sum_tiles(*m, d_h, &ts, cfg) // S (k=d_h)
                    + u64::from(*m) * softmax_row_cycles(*m, cfg, lanes) // Softmax (m x m scores)
                    + sum_tiles(*m, *m, &to, cfg) // O (k=m)
                    + u64::from(*m) * chunks(d_h, lanes) // SS o8
                    + sum_tiles(*m, d_h, &ty, cfg); // Y (k=d_h)
                // GQA: K/V are projected once per KV group (kv_heads of them),
                // so the (heads - kv_heads) group followers skip the K/V
                // matmuls, the K^T re-pack chain, and the K/V quantization.
                // With kv_heads == heads the delta vanishes (the legacy form).
                let kv_delta_compute = 2 * sum_tiles(*m, *d, &tq, cfg) // K + V (k=d)
                    + 3 * u64::from(*m) * chunks(d_h, lanes) // SS k8, SS v8, Extend
                    + u64::from(*m) * u64::from(d_h) // Transpose
                    + u64::from(d_h) * chunks(*m, lanes); // SS(0) (d_h,m)
                // K+V unit cost in the nops model: the K/V sub-tile uops plus
                // the re-pack/quant ops (SS k8, SS v8, Extend, Transpose,
                // SS ktr, the ktr8/v8 A-stores + W-loads).
                let kvu = 2 * (tq.m_tiles * tq.n_tiles * tq.k_tiles) + 8;
                let mut compute = u64::from(*heads) * per_head
                    - u64::from(heads - kv_heads) * kv_delta_compute
                    + u64::from(*m) * chunks(*d, lanes); // final SS y8
                // Inline RoPE: one (m, d_h) pipe pass per Q head and per K
                // group (in place on the A bank: no off-chip traffic).
                let mut nops_extra = 0u32;
                if rope_dim.is_some() {
                    compute += u64::from(heads + kv_heads) * u64::from(*m) * chunks(d_h, lanes);
                    nops_extra = heads + kv_heads;
                }
                let kv_d = u64::from(kv_heads * d_h);
                let bytes = u64::from(*m) * u64::from(*d)
                    + w_bytes
                    + 2 * u64::from(*m) * (u64::from(*d) + kv_d) // Q/Y per head, K/V per group
                    + y_c_bytes;
                // nops: the four matmul families (A/W/compute per sub-tile)
                // plus the vector ops and A->W re-pack DMAs, per head.
                let subs = tq.m_tiles * tq.n_tiles * tq.k_tiles
                    + ts.m_tiles * ts.n_tiles * ts.k_tiles
                    + to.m_tiles * to.n_tiles * to.k_tiles
                    + ty.m_tiles * ty.n_tiles * ty.k_tiles;
                let y_c_nops = if wide_y {
                    (2 * *heads - 1) * ty.m_tiles * ty.n_tiles
                } else {
                    0
                };
                Ok(row(
                    "FusedAttention",
                    format!("m={} d={} h={} kv={}", m, d, heads, kv_heads),
                    compute,
                    bytes,
                    *heads * (3 * subs + 11) + 3 + y_c_nops + nops_extra - (heads - kv_heads) * kvu,
                ))
            } else {
                // ---- Flash Attention path (doc §2.2/§5.1): m >
                // min(pe_rows, pe_cols) — the m×m S/P matrices are never
                // materialized. Query tiles of B_r rows iterate KV tiles of
                // B_c cols carrying the online-softmax row state (m_i, l_i)
                // in the pipe's state file. The model tiles the matmul
                // families at the tile geometry (the per-tile overhead is
                // real — the streams sweep the full physical width per
                // tile) and prices the FlashSoftmax (three single-chunk
                // passes per query row per KV tile) and FlashNormalize (the
                // 33-step division + the P3 write per query row) passes.
                let (b_r, b_c) = attention_tiles(*m, cfg);
                let n_q = m.div_ceil(b_r);
                let n_kv = m.div_ceil(b_c);
                let tq = matmul_tiles(b_r, d_h, *d, cfg)?; // Q projection (B_r, d_h, k=d)
                let ts = matmul_tiles(b_r, b_c, d_h, cfg)?; // S tile (B_r, B_c, k=d_h)
                let to = matmul_tiles(b_r, d_h, b_c, cfg)?; // O tile (B_r, d_h, k=B_c)
                let tk = matmul_tiles(b_c, d_h, *d, cfg)?; // K/V projection (B_c, d_h, k=d)
                let ty = matmul_tiles(*m, *d, d_h, cfg)?; // Y per head (m, d, k=d_h)
                // Per query head: the query tiles (Q projection + SS q8,
                // then per KV tile the S matmul, the FlashSoftmax pass and
                // the accumulating O matmul), the FlashNormalize pass over
                // the query tile's rows and the RESET uop at its start;
                // then pass B's Y matmul.
                let mut per_head = 0u64;
                for r in 0..n_q {
                    let br = (m - r * b_r).min(b_r);
                    per_head += sum_tiles(br, *d, &tq, cfg);
                    per_head += u64::from(br) * chunks(d_h, lanes); // SS q8
                    for c in 0..n_kv {
                        let bc = (m - c * b_c).min(b_c);
                        per_head += sum_tiles(br, d_h, &ts, cfg); // S
                        per_head += 3 * u64::from(br); // FlashSoftmax: 3 passes
                        per_head += sum_tiles(br, bc, &to, cfg); // O
                    }
                    // FlashNormalize: the 33-step division + the P3 write.
                    per_head += u64::from(br) * (u64::from(VEC_SMX_DIV_STEPS) + 1);
                    per_head += 1; // the query tile's RESET uop
                }
                per_head += sum_tiles(*m, d_h, &ty, cfg); // Y (pass B, k=d_h)
                // Per KV group: the KV tiles (the K projection + the re-pack
                // chain + the V projection + quantization) — shared by the
                // group's query heads (GQA).
                let mut per_group = 0u64;
                for c in 0..n_kv {
                    let bc = (m - c * b_c).min(b_c);
                    per_group += sum_tiles(bc, *d, &tk, cfg); // K projection
                    per_group += u64::from(bc) * chunks(d_h, lanes); // SS k8
                    per_group += u64::from(bc) * chunks(d_h, lanes); // Extend
                    per_group += u64::from(d_h) * chunks(bc, lanes); // Transpose
                    per_group += u64::from(d_h) * chunks(bc, lanes); // SS(0) ktr8
                    per_group += sum_tiles(bc, *d, &tk, cfg); // V projection
                    per_group += u64::from(bc) * chunks(d_h, lanes); // SS v8
                }
                let mut compute = u64::from(*heads) * per_head
                    + u64::from(kv_heads) * per_group
                    + u64::from(*m) * chunks(*d, lanes); // final SS y8
                // Inline RoPE: Q per (head, query tile), K per (group, KV
                // tile) (single-chunk rows on the flash path: d_h <= lanes).
                let mut nops_rope = 0u64;
                if rope_dim.is_some() {
                    compute += (u64::from(*heads) + u64::from(kv_heads))
                        * u64::from(*m)
                        * chunks(d_h, lanes);
                    nops_rope =
                        u64::from(*heads) * u64::from(n_q) + u64::from(kv_heads) * u64::from(n_kv);
                }
                // nops: program-op level, as the fast path (the per-row
                // FS/FN expansion is the scheduler's — its cost rides
                // compute above): per head the Q projection sub-tiles +
                // SS q8 + the KV-tile loop (S + FS + O) + FN + the RESET
                // per query tile + pass B's Y; per group the KV-tile re-pack
                // chain (K/V projections, quant, K^T re-pack, the re-pack
                // DMAs).
                let sub_q = u64::from(tq.m_tiles * tq.n_tiles * tq.k_tiles);
                let sub_s = u64::from(ts.m_tiles * ts.n_tiles * ts.k_tiles);
                let sub_o = u64::from(to.m_tiles * to.n_tiles * to.k_tiles);
                let sub_k = u64::from(tk.m_tiles * tk.n_tiles * tk.k_tiles);
                let sub_y = u64::from(ty.m_tiles * ty.n_tiles * ty.k_tiles);
                let y_c_nops = if wide_y {
                    (2 * *heads - 1) * ty.m_tiles * ty.n_tiles
                } else {
                    0
                };
                let nops = u64::from(*heads)
                    * (3 * sub_q
                        + 1
                        + u64::from(n_kv) * (3 * sub_s + 1 + 3 * sub_o)
                        + 1
                        + u64::from(n_q)
                        + 3 * sub_y)
                    + u64::from(kv_heads) * (u64::from(n_kv) * (6 * sub_k + 7))
                    + nops_rope
                    + u64::from(y_c_nops)
                    + 3;
                // Off-chip traffic (program level, documented approximation):
                // the X input (m·d), the weights, per head the o8 tile's
                // store + reload for pass B (2·m·d_h — the flash head's
                // output stream; the m×m S/P never cross the boundary), per
                // group the K^T8/V8 tile stores + reloads (counted once per
                // group although every query head of the group reloads
                // them) and the wide-Y staging. The q8 tile traffic rides
                // the in-chip re-pack approximation the other rows share.
                let bytes = u64::from(*m) * u64::from(*d)
                    + w_bytes
                    + 2 * u64::from(*heads) * u64::from(*m) * u64::from(d_h)
                    + 2 * u64::from(kv_heads) * u64::from(*m) * u64::from(d_h)
                    + y_c_bytes;
                Ok(row(
                    "FusedAttention",
                    format!("m={} d={} h={} kv={} (flash)", m, d, heads, kv_heads),
                    compute,
                    bytes,
                    nops as u32,
                ))
            }
        }
        LayerSpec::GatedDeltaNet {
            m,
            d,
            heads,
            weight,
            ..
        } => {
            let d_h = *d / heads;
            // The loop body pins the d_h x d_h state in an A bank row range
            // and A-loads the v stream above it (doc §5.2): the A slice
            // must hold both (2*d_h rows).
            ensure!(
                2 * d_h <= cfg.a_slice_depth(),
                "GatedDeltaNet: 2*d_head ({}) exceeds the A slice depth ({}) — \
                 the state and the v stream load cannot co-locate",
                2 * d_h,
                cfg.a_slice_depth()
            );
            // Per head: the q/k/v projections (m, d_h, d) each.
            let tp = matmul_tiles(*m, d_h, *d, cfg)?;
            let proj = 3 * u64::from(*heads) * sum_tiles(*m, d_h, &tp, cfg);
            // The quantization/normalization chain per head: SS q8, SS k8,
            // Extend k8c, L2Norm (in place), SS k8n, SS v8 — six m x d_h
            // pipe passes plus the L2Norm row cost (a wide d_h runs the
            // per-strip protocol, as RmsNorm).
            vec_fit(VecKind::L2Norm, *m, d_h, cfg)?;
            let l2c = if d_h > cfg.pe_cols {
                chunks(d_h, cfg.pe_cols.min(cfg.pe_rows))
            } else {
                chunks(d_h, lanes)
            };
            let chain = u64::from(*heads)
                * u64::from(*m)
                * (5 * chunks(d_h, lanes) + 2 * l2c + u64::from(VEC_DIV_STEPS + VEC_ISQ_STEPS));
            // The per-step loop body per head (m steps): the pred
            // (d_h,1,d_h) and out (d_h,1,d_h) matmuls, the rank-1
            // (d_h,d_h,1) matmul, and the five d_h-wide pipe passes
            // (SS p8, Sub, SS corr8, Add, Extend, Scale, SS S, SS o8 —
            // the two (d_h x 1) passes at chunk 1).
            let tpred = matmul_tiles(d_h, 1, d_h, cfg)?;
            let tr1 = matmul_tiles(d_h, d_h, 1, cfg)?;
            let step = 2 * sum_tiles(d_h, 1, &tpred, cfg) // pred + out
                + sum_tiles(d_h, d_h, &tr1, cfg) // rank-1
                + 5 * u64::from(d_h) * chunks(d_h, lanes)
                + 3 * u64::from(d_h);
            let loopc = u64::from(*m) * u64::from(*heads) * step;
            // Pass B per head: Y += o8_h·Wo[:,h] (m, d, k=d_h).
            let tw = matmul_tiles(*m, *d, d_h, cfg)?;
            let wo = u64::from(*heads) * sum_tiles(*m, *d, &tw, cfg);
            let compute = proj + chain + loopc + wo + u64::from(*m) * chunks(*d, lanes);
            let bytes = 3 * u64::from(*heads) * u64::from(*m) * u64::from(*d) // A input, q/k/v per head
                + 4 * u64::from(*heads) * u64::from(*d)
                    * u64::from(packed_row_bytes(d_h, *weight)) // wq/wk/wv/wo (d x d_h each)
                + 5 * u64::from(*m) * u64::from(*d) // loop streams: v, k x2, q, o per step
                + u64::from(*m) * u64::from(*d); // final y8 output
            // nops per head: the three projection matmuls (A/W/compute per
            // sub-tile) + the six chain pipe uops + the loop prelude (the
            // three stream A-stores + the state zero A-load) + the rolled
            // body (5 DMAs + 3 computes + 8 vec = 16 uops per step) + the
            // LOOP_BEGIN/END frame + the pass-B matmul. Wide Y (d >
            // pe_cols) strip-stores the running sum: (2*heads-1) C DMA
            // uops over the (m,n) tiles, as FusedAttention.
            let psub = tp.m_tiles * tp.n_tiles * tp.k_tiles;
            let wsub = tw.m_tiles * tw.n_tiles * tw.k_tiles;
            let y_c_nops = if *d > cfg.pe_cols {
                (2 * *heads - 1) * tw.m_tiles * tw.n_tiles
            } else {
                0
            };
            Ok(row(
                "GatedDeltaNet",
                format!("m={} d={} h={}", m, d, heads),
                compute,
                bytes,
                *heads * (9 * psub + 6 + 4 + 16 * *m + 2 + 3 * wsub) + y_c_nops + 1,
            ))
        }
        LayerSpec::Relu2FFN {
            m, n, k, weight, ..
        } => {
            let tu = matmul_tiles(*m, *n, *k, cfg)?; // H = X·W_up (m,n,k)
            let td = matmul_tiles(*m, *k, *n, cfg)?; // Y = H·W_down (m,k,n)
            packed_n_fit(&tu, *weight)?;
            packed_n_fit(&td, *weight)?;
            vec_fit(VecKind::Relu2, *m, *n, cfg)?;
            let sub_u = tu.m_tiles * tu.n_tiles * tu.k_tiles;
            let sub_d = td.m_tiles * td.n_tiles * td.k_tiles;
            let compute = sum_tiles(*m, *k, &tu, cfg)
                + sum_tiles(*m, *n, &td, cfg)
                + u64::from(*m) * chunks(*n, lanes); // Relu2 pass (SS/Extend ride along)
            let bytes = u64::from(*m) * u64::from(*k)
                // W_up (k×n) + W_down (n×k), packed at the layer's weight
                // width.
                + u64::from(*k) * u64::from(packed_row_bytes(*n, *weight))
                + u64::from(*n) * u64::from(packed_row_bytes(*k, *weight))
                + u64::from(*m) * u64::from(*k); // Y output
            Ok(row(
                "Relu2FFN",
                format!("{}x{}x{}", m, n, k),
                compute,
                bytes,
                3 * sub_u + 3 * sub_d + 5,
            ))
        }
        LayerSpec::BitNetFFN {
            m,
            d,
            ffn,
            weight,
            sub_norm,
            ..
        } => {
            let tg = matmul_tiles(*m, *ffn, *d, cfg)?; // gate/up (m, ffn, d)
            let td = matmul_tiles(*m, *d, *ffn, cfg)?; // down (m, d, ffn)
            packed_n_fit(&tg, *weight)?;
            packed_n_fit(&td, *weight)?;
            vec_fit(VecKind::SwiGLU, *m, *ffn, cfg)?;
            vec_fit(VecKind::Silu, *m, *ffn, cfg)?;
            if *sub_norm {
                vec_fit(VecKind::RmsNorm, *m, *ffn, cfg)?;
                vec_fit(VecKind::Conv1D, *m, *ffn, cfg)?;
            }
            let sub_u = tg.m_tiles * tg.n_tiles * tg.k_tiles;
            let sub_d = td.m_tiles * td.n_tiles * td.k_tiles;
            // The two input projections + the down projection (each a 3D
            // matmul), then the SwiGLU pipe chain (SiLU — the gate
            // accumulator rescales inside the lane — quantize, SwiGLU)
            // and — with the sub-norm — the norm chain (Extend, RmsNorm,
            // Conv1D, quantize; the RmsNorm pass carries the division +
            // isqrt like the RmsNormW row).
            let mut compute = 2 * sum_tiles(*m, *d, &tg, cfg)
                + sum_tiles(*m, *ffn, &td, cfg)
                + u64::from(*m) * chunks(*ffn, lanes);
            if *sub_norm {
                compute += u64::from(*m)
                    * (3 * chunks(*ffn, lanes) + u64::from(VEC_DIV_STEPS + VEC_ISQ_STEPS));
            }
            let mut bytes = u64::from(*m) * u64::from(*d)
                // A input (re-read by both input projections)...
                + 2 * u64::from(*d) * u64::from(packed_row_bytes(*ffn, *weight))
                // ...W_gate + W_up, packed at the layer's weight width.
                + u64::from(*ffn) * u64::from(packed_row_bytes(*d, *weight))
                // W_down.
                + u64::from(*m) * u64::from(*d); // Y output
            if *sub_norm {
                bytes += u64::from(*ffn); // the 1 x ffn raw-Int8 sub-norm weight
            }
            let mut nops = 6 * sub_u + 3 * sub_d + 3;
            if *sub_norm {
                nops += 4;
            }
            Ok(row(
                "BitNetFFN",
                format!("{}x{}x{}", m, ffn, d),
                compute,
                bytes,
                nops,
            ))
        }
        LayerSpec::RoPE { m, d, heads, .. } => {
            let d_h = *d / heads;
            vec_fit(VecKind::RoPE, *m, d_h, cfg)?;
            // One (m, d_h) A-bank pipe pass per head (in place: no
            // off-chip traffic).
            let compute = u64::from(*m) * chunks(*d, lanes);
            Ok(row(
                "RoPE",
                format!("{}x{} h={}", m, d, heads),
                compute,
                0,
                3 * heads,
            ))
        }
        LayerSpec::ResidualSave { slot } => {
            // Liveness is the scheduler's (lazy A-stores); the save
            // itself is free (at most a domain move).
            Ok(row(
                "ResidualSave",
                format!("{}x{} slot={}", in_shape.0, in_shape.1, slot),
                0,
                0,
                0,
            ))
        }
        LayerSpec::ResidualAdd { slot } => {
            let (m, n) = in_shape;
            vec_fit(VecKind::Add, m, n, cfg)?;
            // One two-bank A pipe pass (A-load both operands, add,
            // A-store the result); the operand traffic is the
            // approximation's usual blind spot (documented, as RmsNorm).
            let compute = u64::from(m) * chunks(n, lanes);
            Ok(row(
                "ResidualAdd",
                format!("{}x{} slot={}", m, n, slot),
                compute,
                0,
                3,
            ))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdac_ir::DseSummary;

    fn tech() -> TechSpec {
        TechSpec {
            name: "t".into(),
            max_die_area_mm2: 16.0,
            target_freq_mhz: 100.0,
            offchip_bw_gbps: 4.0,
            pe_area_um2: 120.0,
            pe_area_int4_um2: 45.0,
            pe_area_ternary_um2: 25.0,
            pe_energy_pj: 4.0,
            pe_energy_int4_pj: 1.5,
            pe_energy_ternary_pj: 0.8,
            sram_area_per_kib_um2: 3000.0,
            sram_access_energy_pj: 2.0,
            std_cell_area_um2: 2.0,
            offchip_byte_energy_pj: 5.0,
            routing_utilization: 0.7,
            spare_overhead_factor: 0.05,
        }
    }

    fn cfg(pe_rows: u32, pe_cols: u32, w: u32, a: u32, c: u32, bus: u32) -> HwConfig {
        HwConfig {
            model: "m".into(),
            tech: "t".into(),
            pe_rows,
            pe_cols,
            precision: Precision::Int8,
            weight_sram_kb: w,
            act_sram_kb: a,
            acc_sram_kb: c,
            dma_bus_bits: bus,
            vector_lanes: pe_cols,
            fifo_depth: 16,
            spare_pe_cols: (pe_cols / 8).max(1),
            spare_sram_rows: 1,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            dse: DseSummary::default(),
        }
    }

    #[test]
    fn area_hand_computed() {
        let t = tech();
        let c = cfg(8, 8, 16, 16, 16, 128);
        // pe: (64 + 8*1) * 120 * (1 + 0.05/8) = 8280
        // phys_cols = 9; w_depth = 16*8192/(9*8) = 1820; a_depth = 16*8192/(8*8) = 2048;
        // c_depth = 16*8192/(8*32) = 512.
        // total_rows = 8*2048 + 9*1820 + 8*512 = 16384 + 16380 + 4096 = 36860
        // spare_rows = 4607; sram = 393216 * (3000/8192) * (1 + 4607/36860)
        let ab = area(&c, &t);
        // pe: (64 + 8*1) * 120 * (1 + 0.05/8) = 8640 * 1.00625 = 8694
        assert!((ab.pe - 8694.0).abs() < 1e-9, "pe={}", ab.pe);
        let want_sram = 393_216.0 * (3000.0 / 8192.0) * (1.0 + 4607.0 / 36_860.0);
        assert!(
            (ab.sram - want_sram).abs() < 1e-6,
            "sram={} want {}",
            ab.sram,
            want_sram
        );
        // vec: lanes 8 x 2 x 32 = 512 + the flash row-state register file
        // (pe_rows 8 x 64 bits x 2 = 1024) = 1536.
        assert!((ab.vec - (8.0 * 2.0 * 32.0 + 8.0 * 64.0 * 2.0)).abs() < 1e-12);
        // fifo: 16 * (8*8 + 9*8 + 8*32) = 16 * (64+72+256) = 6272 bits
        assert!((ab.fifo - 6272.0 * (3000.0 / 8192.0)).abs() < 1e-9);
        assert!((ab.router - 8.0 * 8.0 * 2.0 * 2.0 * 8.0).abs() < 1e-9);
        let want_raw = ab.pe + ab.sram + ab.vec + ab.fifo + ab.router;
        assert!((ab.raw - want_raw).abs() < 1e-6);
        assert!((ab.die - want_raw / 0.7).abs() < 1e-6);
    }

    #[test]
    fn matmul_row_hand_computed() {
        let t = tech();
        // 8x8x8 on 8x8: m_t = min(8, 8, a_depth=2048, c_depth=512) = 8, one
        // tile. compute = 8 + 16 + 9 - 1 = 32.
        let c = cfg(8, 8, 16, 16, 16, 128);
        let r = layer_row(
            0,
            &LayerSpec::MatMul {
                m: 8,
                n: 8,
                k: 8,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
            (8, 8),
            &c,
            &t,
        )
        .expect("fits");
        assert_eq!(r.compute, 32);
        assert_eq!(r.dma_bytes, 64 + 64 + 256); // 8*8 + 8*8 + 4*64
        // nops = 3·(m·n·k sub-tiles) + C store + program frame = 3 + 1 + 3.
        assert_eq!(r.nops, 7);
        // dma = max(384/16, ceil(384/5)) = max(24, 77) = 77
        assert_eq!(r.dma_cycles, 77);
        assert_eq!(r.cycles, 77 + 2 * 7);
    }

    #[test]
    fn rmsnorm_row_needs_c_depth() {
        let t = tech();
        // m=32 > c_depth(=512? no — 16KiB/8cols/32b = 512): fits.
        let ok = layer_row(
            0,
            &LayerSpec::RmsNorm { m: 32, n: 8 },
            (32, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        );
        assert!(ok.is_ok());
        // m=600 exceeds the C slice depth: infeasible with a reason.
        let bad = layer_row(
            0,
            &LayerSpec::RmsNorm { m: 600, n: 8 },
            (600, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        );
        assert!(bad.is_err());
    }

    #[test]
    fn l2norm_row_costs_like_rmsnorm() {
        let t = tech();
        // Same cycle structure as the RmsNorm row (two chunk passes +
        // 54-bit division + 32-step isqrt, per row) and the same C-depth
        // bound.
        let l2 = layer_row(
            0,
            &LayerSpec::L2Norm { m: 32, n: 8 },
            (32, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        let rms = layer_row(
            0,
            &LayerSpec::RmsNorm { m: 32, n: 8 },
            (32, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        assert_eq!(l2.cycles, rms.cycles);
        let bad = layer_row(
            0,
            &LayerSpec::L2Norm { m: 600, n: 8 },
            (600, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        );
        assert!(bad.is_err());
    }

    #[test]
    fn attention_row_fits_and_rejects() {
        let t = tech();
        // d_h = 64/4 = 16 > pe_cols=8: the QKV output width is a bank-wide
        // C row (the flash tiling bounds m, not d_h).
        let bad = layer_row(
            0,
            &LayerSpec::FusedAttention {
                m: 32,
                d: 64,
                heads: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: None,
                rope_dim: None,
            },
            (32, 64),
            &cfg(8, 8, 64, 64, 64, 512),
            &t,
        );
        assert!(bad.is_err());
        let ok = layer_row(
            0,
            &LayerSpec::FusedAttention {
                m: 32,
                d: 64,
                heads: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: None,
                rope_dim: None,
            },
            (32, 64),
            &cfg(64, 64, 64, 64, 64, 512),
            &t,
        );
        assert!(ok.is_ok());
        let r = ok.expect("fits");
        // 64x64 / 64 KiB: phys_cols = 72; every family single-tiles
        // (c_depth = 256 >= k = d = 64), so subs = 4 and
        // nops = heads·(3·subs + 11) + 3 = 4·23 + 3.
        assert_eq!(r.nops, 4 * 23 + 3);
        // per head: 3·(64+64+71) [QKV] + 3·32 [SS qkv] + 32 [Extend]
        //          + 32·16 [Transpose] + 16 [SS(0)] + (16+64+71) [S]
        //          + 32·(3+33) [Softmax] + (32+64+71) [O] + 32 [SS o8]
        //          + (16+64+71) [Y] = 2906.
        assert_eq!(r.compute, 4 * 2906 + 32);
        assert_eq!(r.dma_bytes, 32 * 64 + 4 * 64 * 64 + 4 * 32 * 64);
        // dma = max(26624/32, ceil(26624/5)) = max(832, 5325) = 5325.
        assert_eq!(r.dma_cycles, 5325);
        assert_eq!(r.cycles, 4 * 2906 + 32 + 2 * (4 * 23 + 3));

        // A small array: m=8, d=8, heads=2 (d_h=4) single-tiles on 8x8.
        let small = layer_row(
            0,
            &LayerSpec::FusedAttention {
                m: 8,
                d: 8,
                heads: 2,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: None,
                rope_dim: None,
            },
            (8, 8),
            &cfg(8, 8, 64, 64, 64, 512),
            &t,
        );
        assert!(small.is_ok());
        // Wide Y (d=16 > pe_cols=8): feasible since the per-head Y matmuls
        // (m, d, k=d_h) n-tile, staging (m,n) strips in the CSlot region
        // (head 0 C-stores, later heads C-load the running sum).
        let wide = layer_row(
            0,
            &LayerSpec::FusedAttention {
                m: 8,
                d: 16,
                heads: 2,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: None,
                rope_dim: None,
            },
            (8, 16),
            &cfg(8, 8, 64, 64, 64, 512),
            &t,
        )
        .expect("wide Y tiles");
        // 8x8 / 512-bit bus / 64 KiB: phys_cols = 9, c_depth = 2048.
        // QKV tiles (m=8, n=d_h=8, k=d=16): k-tiles 2 -> subs = 2+1+1+2 = 6
        // (S and O single-tile; Y (m, d, k=d_h) n-tiles 2).
        // nops = heads·(3·subs + 11) + 3 + (2·heads−1)·ty_subtiles
        //      = 2·29 + 3 + 3·2 = 67.
        assert_eq!(wide.nops, 67);
        // per head: 3·(32+32) [QKV k-tiles] + 3·8 [SS qkv] + 8 [Extend]
        //          + 64 [Transpose] + 8 [SS(0)] + 32 [S]
        //          + 8·(3+33) [Softmax] + 32 [O] + 8 [SS o8] + 2·32 [Y]
        //          = 720.
        assert_eq!(wide.compute, 2 * 720 + 8 * 2);
        // bytes = A 8·16 + W 4·16·16 + C 4·8·16 + wide-Y strips
        //         (2·heads−1)·4·8·16 = 128 + 1024 + 512 + 1536.
        assert_eq!(wide.dma_bytes, 3200);
        // dma = max(3200/64, ceil(3200/5)) = max(50, 640) = 640.
        assert_eq!(wide.dma_cycles, 640);
        assert_eq!(wide.cycles, 2 * 720 + 16 + 2 * 67);

        // The flash path: m=32 > min(pe_rows=8, pe_cols=8) with d_h=8 (the
        // e2e shape) — 4 query tiles x 4 KV tiles of 8 rows/cols.
        let flash = layer_row(
            0,
            &LayerSpec::FusedAttention {
                m: 32,
                d: 64,
                heads: 8,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: None,
                rope_dim: None,
            },
            (32, 64),
            &cfg(8, 8, 64, 64, 64, 512),
            &t,
        )
        .expect("flash-tiled");
        // Per query tile (br=8): Q projection 256 (8 k-tiles x 32) +
        //   SS q8 8 + 4 KV tiles x (S 32 + FS 3·8 + O 32) + FN 8·34 +
        //   RESET 1 = 889; x4 query tiles = 3556; + Y (pass B) 1024.
        // per_head = 4580. Per KV group: K proj 256 + SS k8 8 + Extend 8 +
        //   Transpose 8 + SS(0) 8 + V proj 256 + SS v8 8 = 552; x4 = 2208.
        // compute = 8·4580 + 8·2208 + 32·8 [final SS y8] = 54560.
        assert_eq!(flash.compute, 54560);
        // bytes = X 2048 + W 2·64·(64+64) + o8 2·8·32·8 + K^T8/V8 2·8·32·8
        //         + wide-Y strips (2·8−1)·4·32·64 = 2048 + 16384 + 4096
        //         + 4096 + 122880.
        assert_eq!(flash.dma_bytes, 149504);
        // dma = max(149504/64, ceil(149504/5)) = max(2336, 29901) = 29901.
        assert_eq!(flash.dma_cycles, 29901);
        // nops: per head 3·8 [Q] + 1 + 4·(3+1+3) + 1 + 4 [RESET] + 3·32 [Y]
        //       = 154; per group 4·(6·8+7) = 220; wide-Y (2·8−1)·4·8 = 480;
        //       frame 3 -> 8·154 + 8·220 + 480 + 3 = 3475.
        assert_eq!(flash.nops, 3475);
        assert_eq!(flash.cycles, 54560 + 2 * 3475);
    }

    #[test]
    fn gqa_row_shares_kv_groups() {
        let t = tech();
        // m=32, d=64, heads=4, kv_heads=2 on the single-tile 64x64 config:
        // the two group followers skip the K/V projections (2·199), the K^T
        // re-pack chain (512 + 16) and the K/V quantization (96).
        let r = layer_row(
            0,
            &LayerSpec::FusedAttention {
                m: 32,
                d: 64,
                heads: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: Some(2),
                rope_dim: None,
            },
            (32, 64),
            &cfg(64, 64, 64, 64, 64, 512),
            &t,
        )
        .expect("fits");
        // compute = 4·2906 [per head] − 2·1022 [KV delta] + 32 [final SS].
        assert_eq!(r.compute, 4 * 2906 - 2 * 1022 + 32);
        // Wk/Wv (64x32 each) and K/V (32x32 each) shrink with kv_d = 32:
        // bytes = 32·64 + 2·64·96 + 2·32·96 = 20480.
        assert_eq!(r.dma_bytes, 20480);
        // nops = heads·(3·subs+11) + 3 − (heads−kv_heads)·(2·sub_tq+8)
        //      = 4·23 + 3 − 2·10 = 75.
        assert_eq!(r.nops, 75);
        // dma = max(20480/64, ceil(20480/5)) = max(320, 4096) = 4096.
        assert_eq!(r.dma_cycles, 4096);
        assert_eq!(r.cycles, r.compute.max(r.dma_cycles) + 2 * 75);
    }

    #[test]
    fn relu2ffn_row_hand_computed() {
        let t = tech();
        // Relu2FFN { m=8, n=16, k=8 } on 8x8: H = X·W_up (8,16,8) n-tiles 2
        // (n=16 > pe_cols=8); Y = H·W_down (8,8,16) single-tiles.
        let r = layer_row(
            0,
            &LayerSpec::Relu2FFN {
                m: 8,
                n: 16,
                k: 8,
                weight: Precision::Ternary,
                act: Precision::Int8,
            },
            (8, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        // compute = 32·2 [up, 1 m-k tile x2 n-tiles] + 32·2 [down, 2 k-tiles]
        //          + 16 [Relu2: 8 rows x 2 chunks] = 144.
        assert_eq!(r.compute, 144);
        // bytes = A 8·8 + W_up 8·packed_row_bytes(16, Ternary)=8·4 +
        //         W_down 16·packed_row_bytes(8, Ternary)=16·2 + Y 8·8 = 192
        // (the Ternary weights are bit-packed, 4 trits/byte).
        assert_eq!(r.dma_bytes, 192);
        // nops = 3·2 [up] + 3·2 [down] + 5 [SS/Extend/Relu2/SS] = 17.
        assert_eq!(r.nops, 17);
        // dma = max(192/16, ceil(192/5)) = max(12, 39) = 39.
        assert_eq!(r.dma_cycles, 39);
        assert_eq!(r.cycles, 144 + 2 * 17);
    }

    #[test]
    fn bitnet_ffn_row_hand_computed() {
        let t = tech();
        // BitNetFFN { m=8, d=8, ffn=16, sub_norm } on 8x8: the gate/up
        // matmuls (8, 16, 8) n-tile 2 (ffn=16 > pe_cols=8); the down
        // matmul (8, 8, 16) k-tiles 2 (k=16 > k_t=8).
        let r = layer_row(
            0,
            &LayerSpec::BitNetFFN {
                m: 8,
                d: 8,
                ffn: 16,
                weight: Precision::Ternary,
                act: Precision::Int8,
                sub_norm: true,
            },
            (8, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        // compute = 2·64 [gate+up, each (8+2·8+9−1)·2 n-tiles] + 64 [down,
        //          2 k-tiles · (8+2·8+9−1)] + 16 [SwiGLU/SiLU/quantize:
        //          8 rows x 2 chunks] + 8·(3·2 + 54 + 32) [sub-norm: the
        //          RmsNorm pass + division + isqrt + the Conv1D chunk pass]
        //          = 128 + 64 + 16 + 736 = 944.
        assert_eq!(r.compute, 944);
        // bytes = A 8·8 = 64 + W_gate/W_up 2·d·packed_row_bytes(ffn,
        //         Ternary) = 2·8·4 = 64 + W_down ffn·packed_row_bytes(d,
        //         Ternary) = 16·2 = 32 + Y 8·8 = 64 + sub-norm ffn = 16,
        //         total 64 + 64 + 32 + 64 + 16 = 240.
        assert_eq!(r.dma_bytes, 240);
        // nops = 6·2 [gate+up] + 3·2 [down] + 3 [SwiGLU chain: SiLU/
        //        quantize/SwiGLU] + 4 [sub-norm chain:
        //        Extend/RmsNorm/Conv1D/SS] = 12 + 6 + 3 + 4 = 25.
        assert_eq!(r.nops, 25);
        // dma = max(ceil(240/16), ceil(240/5)) = max(15, 48) = 48 (the
        //       off-chip bandwidth, 4 GB/s at 100 MHz = 5 B/cycle, binds).
        assert_eq!(r.dma_cycles, 48);
        // cycles = max(944, 48) + 2·25 = 994.
        assert_eq!(r.cycles, 994);
    }

    #[test]
    fn rope_and_residual_rows() {
        let t = tech();
        // Standalone RoPE (m=8, d=8, heads=2, partial rope_dim=4) on 8x8.
        let rope = layer_row(
            0,
            &LayerSpec::RoPE {
                m: 8,
                d: 8,
                heads: 2,
                rope_dim: 4,
                pos_offset: 3,
            },
            (8, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        // One (m, d_h) A-bank pipe pass per head (in place: no off-chip
        // traffic); the row cost is the full d width (both heads).
        assert_eq!(rope.compute, 8);
        assert_eq!(rope.dma_bytes, 0);
        assert_eq!(rope.nops, 3 * 2);
        assert_eq!(rope.cycles, 8 + 2 * 6);
        // ResidualAdd over the running (8, 8) shape: one two-bank A pass.
        let add = layer_row(
            1,
            &LayerSpec::ResidualAdd { slot: 0 },
            (8, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        assert_eq!(add.compute, 8);
        assert_eq!(add.dma_bytes, 0);
        assert_eq!(add.nops, 3);
        assert_eq!(add.cycles, 8 + 6);
        // ResidualSave is free (liveness is the scheduler's).
        let save = layer_row(
            0,
            &LayerSpec::ResidualSave { slot: 0 },
            (8, 8),
            &cfg(8, 8, 16, 16, 16, 128),
            &t,
        )
        .expect("fits");
        assert_eq!(
            (save.compute, save.dma_bytes, save.nops, save.cycles),
            (0, 0, 0, 0)
        );
    }

    #[test]
    fn model_precision_picks_widest() {
        let g = ModelGraph {
            name: "g".into(),
            max_seq_len: None,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![
                LayerSpec::MatMul {
                    m: 8,
                    n: 8,
                    k: 8,
                    weight: Precision::Ternary,
                    act: Precision::Int8,
                },
                LayerSpec::RmsNorm { m: 8, n: 8 },
                LayerSpec::SwiGLU {
                    m: 8,
                    n: 4,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                },
                // The BitNet mixed-precision shape: Int8 attention +
                // Ternary FFN. The array precision stays Int8 (the
                // attention's), which is what `attention_fit` requires —
                // the FFN's ternary weights keep their packed DMA loads on
                // the wider array.
                LayerSpec::FusedAttention {
                    m: 8,
                    d: 8,
                    heads: 2,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                    kv_heads: None,
                    rope_dim: None,
                },
                LayerSpec::BitNetFFN {
                    m: 8,
                    d: 8,
                    ffn: 16,
                    weight: Precision::Ternary,
                    act: Precision::Int8,
                    sub_norm: false,
                },
            ],
        };
        assert_eq!(model_precision(&g), Precision::Int8);
    }

    #[test]
    fn packed_n_fit_rejects_misaligned_tile_steps() {
        // A packed W region addresses a column sub-tile at
        // `col * weight_bits / 8` bytes into the row: a multi-tile n loop
        // must step by a whole number of packed elements (the DMA unpacker
        // has no bit-phase field). Ternary (2 bits/element) needs a step
        // that is a multiple of 4; Int4 a multiple of 2; Int8 always fits.
        let t4 = MatMulTiles {
            m_t: 8,
            n_t: 4,
            k_t: 8,
            m_tiles: 1,
            n_tiles: 4,
            k_tiles: 1,
        };
        let t2 = MatMulTiles {
            n_t: 2,
            n_tiles: 4,
            ..t4
        };
        let single = MatMulTiles {
            n_t: 5,
            n_tiles: 1,
            ..t4
        };
        // Ternary: a step of 4 fits; a step of 2 does not; a single
        // (ragged) tile always does.
        assert!(packed_n_fit(&t4, Precision::Ternary).is_ok());
        assert!(packed_n_fit(&t2, Precision::Ternary).is_err());
        assert!(packed_n_fit(&single, Precision::Ternary).is_ok());
        // Int4: a step of 2 fits (whole nibbles); a step of 3 does not.
        let t3 = MatMulTiles {
            n_t: 3,
            n_tiles: 2,
            ..t4
        };
        assert!(packed_n_fit(&t2, Precision::Int4).is_ok());
        assert!(packed_n_fit(&t3, Precision::Int4).is_err());
        // Int8: one element per byte, every step fits.
        assert!(packed_n_fit(&t3, Precision::Int8).is_ok());
    }

    #[test]
    fn ternary_ffn_rejects_narrow_arrays() {
        // A ternary FFN on a 2-wide array: the n-tile step (2) is not a
        // whole number of 2-bit packed elements (4), so the candidate is
        // rejected at fit — the sweep never selects a configuration the
        // compiler cannot schedule (its W-load column offsets would split
        // packed bytes). The same layer on a 4-wide array fits.
        let t = tech();
        let layer = LayerSpec::BitNetFFN {
            m: 8,
            d: 8,
            ffn: 32,
            weight: Precision::Ternary,
            act: Precision::Int8,
            sub_norm: false,
        };
        let err = layer_row(0, &layer, (8, 8), &cfg(8, 2, 16, 16, 16, 128), &t)
            .expect_err("the 2-wide array rejects the ternary FFN");
        assert!(err.to_string().contains("n-tile step"), "{err}");
        assert!(
            layer_row(0, &layer, (8, 8), &cfg(8, 4, 16, 16, 16, 128), &t).is_ok(),
            "the 4-wide array fits the ternary FFN"
        );
        // The Int8 FFN is unaffected (one element per byte).
        let int8 = LayerSpec::BitNetFFN {
            m: 8,
            d: 8,
            ffn: 32,
            weight: Precision::Int8,
            act: Precision::Int8,
            sub_norm: false,
        };
        assert!(
            layer_row(0, &int8, (8, 8), &cfg(8, 2, 16, 16, 16, 128), &t).is_ok(),
            "the Int8 FFN fits the 2-wide array"
        );
    }
}
