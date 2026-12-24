//! Off-chip tensor plan: the contiguous byte layout of every staged tensor
//! (doc §5.2). The golden fills input/weight regions from the RNG before
//! the run; the scheduler emits the DMA uops that move intermediates
//! through their regions. Layouts mirror the width-limited strided DMA
//! stores (doc §4.2):
//!
//! - `Dense`: row-major, `stride = cols` bytes/row for the byte-domain
//!   tensors (the model inputs) — and `stride = packed_row_bytes(cols,
//!   precision)` for the weight tensors, whose rows are bit-packed at the
//!   consuming matmul's weight precision (Int8 = 1 byte/element, Int4 =
//!   2/byte, Ternary = 4/byte; the strided DMA load reads sub-tiles of it,
//!   unpacking sub-byte elements on the fly);
//! - `ASlot`: one A-store row per region row — `stride` is the
//!   beat-padded row pitch (`ceil(cols/bbytes) * bbytes`): the A-store
//!   writes `cols` data bytes plus zero padding to the beat width
//!   (staged A8 intermediates; the padding bytes are never re-read as
//!   data);
//! - `CSlot`: one C-store row per region row, split into beat-aligned
//!   per-n-strip slots (`ceil(4*n_t/bbytes) * bbytes` each,
//!   `n_t = min(cols, pe_cols)`): the width-limited C-store writes one
//!   slot per n-strip (the C-domain final output and any wide C
//!   intermediate, `cols > pe_cols` — those are C-loaded back per strip
//!   by the strip-scheduled vector ops — and the resident loop
//!   accumulators, whose zeroed image a pre-frame C-load one-shot
//!   zero-initializes the bank tenant, plan Phase 5d-2);
//! - `HeadSliced`: `heads` blocks of `block_rows` rows ×
//!   `packed_row_bytes(block_cols, precision)` bytes (per-head weight
//!   slices of FusedAttention; block `b_off/off_step`). A loop-stepped
//!   region (a loop-body matmul consumer with `weight_off_step ≠ 0`) pads
//!   the per-block address step to the hardware frame's byte delta
//!   (`pitch`; `0` = the natural block size — every pre-existing region).

use anyhow::{Result, bail, ensure};

use sdac_ir::Precision;
use sdac_ir::{HwConfig, packed_row_bytes};

use crate::program::{PrimOp, Program, StreamSpec};

/// One off-chip region (4-byte-aligned `ext_addr`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub enum RegionLayout {
    /// Row-major; `stride` is the per-row byte pitch (packed for the
    /// weight tensors).
    Dense,
    /// A-store rows, beat-padded row pitch (the width-limited A-store
    /// writes `cols` bytes per row plus zero padding to the beat width).
    ASlot,
    /// C-store rows, beat-padded row pitch (the width-limited C-store
    /// writes `cols` words per row plus zero padding to the beat width).
    CSlot,
    /// Per-head weight blocks: `heads` blocks of `block_rows × block_cols`
    /// bytes, selected by the op's `b_off` (`block = b_off / off_step`).
    HeadSliced {
        heads: u32,
        block_rows: u32,
        block_cols: u32,
        off_step: u32,
        /// Per-block address pitch (bytes); `0` = the natural packed block
        /// size `block_rows · stride` (every pre-existing HeadSliced
        /// region — the FusedAttention per-head projections — keeps it, so
        /// their addresses are bit-identical). A loop-stepped region (a
        /// loop-body matmul consumer with `weight_off_step ≠ 0`, M3) pads
        /// the pitch to the hardware frame's byte delta `B`: the common
        /// per-iteration step of every DMA riding the frame (the loop's
        /// streams' `row_advance·stride + col_advance`, padded up to the
        /// natural block size so the blocks never overlap), so the
        /// stepping W-load DMAs step the same delta as the stream DMAs
        /// (one delta per frame). The lowering packs the loop's streams at
        /// this pitch (`B % B_inner == 0`, doc §5.2).
        ///
        /// `#[serde(default)]`: a bundle written before the field existed
        /// deserializes with `pitch = 0` (the natural pitch — correct for
        /// every pre-existing region, none of which steps).
        #[serde(default)]
        pitch: u32,
    },
}

/// One off-chip region (4-byte-aligned `ext_addr`).
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct Region {
    pub tensor: u32,
    pub ext_addr: u32,
    pub rows: u32,
    pub cols: u32,
    /// Off-chip bytes per row (the DMA `stride` field of the loads/stores).
    pub stride: u32,
    pub layout: RegionLayout,
}

/// Beat-padded width: round `bytes` up to a multiple of the off-chip beat
/// (`dma_bus_bits/8`). Stores write full zero-padded beats, so any store
/// row pitch and strip slot is beat-padded; loads of a tight layout simply
/// over-read and discard the beat tail.
pub fn beat_pad(cfg: &HwConfig, bytes: u32) -> u32 {
    let bb = cfg.dma_bus_bits / 8;
    bytes.div_ceil(bb) * bb
}

impl Region {
    /// Byte size of the region.
    pub fn size(&self) -> u32 {
        match self.layout {
            // A HeadSliced region is `heads` pitched blocks (the pitch is
            // the per-block address step; the natural block size when no
            // frame pitch is set).
            RegionLayout::HeadSliced { heads, .. } => {
                (heads as u64 * u64::from(self.block_pitch())) as u32
            }
            _ => (u64::from(self.rows) * u64::from(self.stride)) as u32,
        }
    }

    /// The per-block address step of a `HeadSliced` region: the explicit
    /// `pitch` when set (a loop-stepped region padded to the frame delta),
    /// else the natural packed block size `block_rows · stride`.
    pub fn block_pitch(&self) -> u32 {
        match self.layout {
            RegionLayout::HeadSliced { pitch, .. } if pitch != 0 => pitch,
            RegionLayout::HeadSliced { block_rows, .. } => block_rows * self.stride,
            _ => 0,
        }
    }

    /// Byte offset of element `(r, c)` in the region: 1 byte/element for
    /// Dense/ASlot (tight rows), 4 bytes/element for CSlot, where columns
    /// beyond the first n-tile sit in beat-aligned per-strip slots (the
    /// width-limited C-store writes one beat-padded slot per n-strip).
    pub fn elem_off(&self, cfg: &HwConfig, r: u32, c: u32) -> u32 {
        match &self.layout {
            RegionLayout::CSlot => {
                let n_t = self.cols.min(cfg.pe_cols);
                let slot = beat_pad(cfg, n_t * 4);
                self.ext_addr + r * self.stride + (c / n_t) * slot + (c % n_t) * 4
            }
            _ => self.ext_addr + r * self.stride + c,
        }
    }

    /// The off-chip base of the weight block selected by the op's `b_off`.
    pub fn block_addr(&self, b_off: u32) -> u32 {
        match self.layout {
            RegionLayout::HeadSliced { off_step, .. } => {
                let block = b_off / off_step;
                // The per-block address step: the frame pitch when set,
                // else the natural packed block size (a Dense region's
                // `stride` is the per-row byte count for every layout).
                let off = block as u64 * u64::from(self.block_pitch());
                self.ext_addr + off as u32
            }
            _ => self.ext_addr,
        }
    }

    /// The W-load shape `(rows, cols)` for the block selected by `b_off`.
    pub fn w_load_shape(&self, _b_off: u32) -> (u32, u32) {
        match self.layout {
            RegionLayout::HeadSliced {
                block_rows,
                block_cols,
                ..
            } => (block_rows, block_cols),
            _ => (self.rows, self.cols),
        }
    }
}

/// The full plan: regions + the total off-chip footprint.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct TensorPlan {
    pub regions: Vec<Region>,
    pub total_bytes: u32,
    /// The persistent KV/state front block: `[state_block_base,
    /// state_block_end)` covers exactly the persistent tensors' regions
    /// (contiguous, at the FRONT of `ext`). Empty — `base == end == 0` —
    /// for a single-pass plan with no persistent tensors. The golden
    /// write-guards cached runs to this range (doc §5.2).
    pub state_block_base: u32,
    pub state_block_end: u32,
}

impl TensorPlan {
    /// The region of `tensor`, when staged (weights, inputs, A8
    /// intermediates, and the C-domain output are).
    pub fn region(&self, tensor: u32) -> Option<&Region> {
        self.regions.iter().find(|r| r.tensor == tensor)
    }
}

/// Build the off-chip plan for `program` on `cfg` (doc §5.2).
///
/// Region assignment:
/// - the persistent KV/state tensors (a cached `lower_cached` program):
///   the contiguous FRONT block, in tensor-id order — step-invariant
///   `ext_addr`, sized only by `max_seq_len`/`d_h`/`heads`/`kv_heads`,
///   never by `m`; `[state_block_base, state_block_end)` records the
///   block for the golden write-guard;
/// - then, in tensor-id order (deterministic addresses):
///   - the model input: `Dense` (A-loaded per m-tile);
///   - every weight tensor: `Dense` for a single consumer, `HeadSliced` when
///     several matmuls consume head slices of it (FusedAttention) or a
///     loop-body matmul steps `weight_off_step` over the head blocks (the
///     region's block pitch is then the stepping frame's byte delta);
///   - every other A8 tensor: `ASlot` (A-store eviction / A→W re-pack /
///     pass-B re-load / A8 final output);
///   - every C-domain tensor with `cols > pe_cols`, the C-domain model
///     output, and the resident loop accumulators (a `zero_acc = false`
///     body matmul's C — the zeroed CSlot image is the pre-frame C-load's
///     source, plan Phase 5d-2): `CSlot` (strip-stored by the producer
///     matmul, C-loaded per strip by the strip-scheduled vector ops). The
///     remaining C tensors (live, `cols <= pe_cols`) never leave their C
///     banks — there is no region for them.
pub fn build_plan(program: &Program, cfg: &HwConfig) -> Result<TensorPlan> {
    let mut regions: Vec<Region> = Vec::new();
    let mut total: u64 = 0;
    let w_precisions = weight_precisions(program)?;
    // The resident accumulators (plan Phase 5d-2): the C tensors that are
    // the `c` of a loop-body matmul with `zero_acc = false` — the frame
    // accumulates into their bank tenant across iterations, and a pre-frame
    // zero C-load one-shot zero-initializes it. Even a narrow live C
    // (bank-only by default) needs a zeroed off-chip image for that load:
    // force CSlot (the fill leaves it zero).
    let resident_accs: std::collections::HashSet<u32> = program
        .subroutines
        .iter()
        .flat_map(|sub| crate::program::flatten_ops(&sub.ops))
        .filter_map(|op| match op {
            PrimOp::MatMul(mm) if !mm.zero_acc => Some(mm.c),
            _ => None,
        })
        .collect();
    let push = |regions: &mut Vec<Region>, total: &mut u64, region: Region| -> Result<()> {
        *total = (*total + 3) & !3;
        let mut r = region;
        r.ext_addr = *total as u32;
        *total += r.size() as u64;
        regions.push(r);
        Ok(())
    };

    // The persistent front block: the cached run's KV/state regions,
    // contiguous at the front of `ext` (A-store rows: beat-padded pitch).
    let state_block_base = total as u32;
    for t in &program.tensors {
        if !t.persistent {
            continue;
        }
        ensure!(
            t.domain == crate::program::Domain::A8,
            "persistent tensor `{}` must be an A8 tensor",
            t.name
        );
        ensure!(
            t.id != program.input() && t.id != program.output(),
            "persistent tensor `{}` cannot be the model input/output",
            t.name
        );
        push(
            &mut regions,
            &mut total,
            Region {
                tensor: t.id,
                ext_addr: 0,
                rows: t.rows,
                cols: t.cols,
                stride: beat_pad(cfg, t.cols),
                layout: RegionLayout::ASlot,
            },
        )?;
    }
    let state_block_end = ((total + 3) & !3) as u32;

    for t in &program.tensors {
        if t.persistent {
            continue;
        }
        let is_input = t.id == program.input();
        let is_output = t.id == program.output();
        match (is_input, t.domain, is_output) {
            (true, _, _) => {
                push(
                    &mut regions,
                    &mut total,
                    Region {
                        tensor: t.id,
                        ext_addr: 0,
                        rows: t.rows,
                        cols: t.cols,
                        stride: t.cols,
                        layout: RegionLayout::Dense,
                    },
                )?;
            }
            (false, crate::program::Domain::W, _) => {
                // The off-chip weight packing: a matmul-consumed weight is
                // bit-packed at its precision's width (Int8 = 1 byte,
                // Int4 = 2/byte, Ternary = 4/byte per row); a W tensor with
                // no matmul consumer (the Conv1D weight rows, always Int8)
                // keeps the raw byte layout.
                let precision = w_precisions.get(t.id as usize).copied().unwrap_or_default();
                let layout = weight_layout(program, t.id, cfg, precision)?;
                let (rows, cols) = match layout {
                    RegionLayout::HeadSliced {
                        block_rows,
                        block_cols,
                        ..
                    } => (block_rows, block_cols),
                    _ => (t.rows, t.cols),
                };
                push(
                    &mut regions,
                    &mut total,
                    Region {
                        tensor: t.id,
                        ext_addr: 0,
                        rows,
                        cols: t.cols,
                        stride: packed_row_bytes(cols, precision),
                        layout,
                    },
                )?;
            }
            (false, crate::program::Domain::A8, _) => {
                // The width-limited A-store writes `cols` bytes per row plus
                // zero padding to the beat: the row pitch is beat-padded.
                push(
                    &mut regions,
                    &mut total,
                    Region {
                        tensor: t.id,
                        ext_addr: 0,
                        rows: t.rows,
                        cols: t.cols,
                        stride: beat_pad(cfg, t.cols),
                        layout: RegionLayout::ASlot,
                    },
                )?;
            }
            (false, crate::program::Domain::C, is_output) => {
                // Wide C tensors (cols > pe_cols) cannot live bank-wide: the
                // C bank holds pe_cols words per row. The C-domain model
                // output always stages (even when narrow); the wide
                // intermediates stage so the strip-scheduled vector ops can
                // C-load them per strip. A resident accumulator (a `zero_acc
                // = false` body matmul's C, plan Phase 5d-2) stages too —
                // its zeroed CSlot image is the pre-frame C-load's source.
                if !is_output && t.cols <= cfg.pe_cols && !resident_accs.contains(&t.id) {
                    // Narrow live C: bank-only, no region.
                } else {
                    // The C-store writes one beat-padded slot per n-strip
                    // (n_t = min(cols, pe_cols) words), so the row pitch is
                    // the sum of the strip slots (all full-width but the
                    // last).
                    let n_t = t.cols.min(cfg.pe_cols);
                    let n_tiles = t.cols.div_ceil(n_t);
                    let last = t.cols - (n_tiles - 1) * n_t;
                    push(
                        &mut regions,
                        &mut total,
                        Region {
                            tensor: t.id,
                            ext_addr: 0,
                            rows: t.rows,
                            cols: t.cols,
                            stride: (n_tiles - 1) * beat_pad(cfg, n_t * 4)
                                + beat_pad(cfg, last * 4),
                            layout: RegionLayout::CSlot,
                        },
                    )?;
                }
            }
        }
    }

    // The regions are laid out sequentially by `push` (disjoint, aligned
    // bases); the overlap guard catches a layout bug where two regions
    // would share bytes.
    for (i, a) in regions.iter().enumerate() {
        for b in regions[i + 1..].iter() {
            let (a0, a1) = (a.ext_addr, a.ext_addr + a.size());
            let (b0, b1) = (b.ext_addr, b.ext_addr + b.size());
            ensure!(
                a1 <= b0 || b1 <= a0,
                "plan: regions {} and {} overlap",
                a.tensor,
                b.tensor
            );
        }
    }
    Ok(TensorPlan {
        regions,
        total_bytes: total as u32,
        state_block_base,
        state_block_end,
    })
}

/// One loop level that steps a weight consumer's offset: a
/// `weight_off_step ≠ 0` level enclosing a loop-body matmul. A top-level
/// matmul (or one under a `weight_off_step = 0` level) has no stepping
/// level.
#[derive(Debug, Clone)]
pub struct WeightStep {
    /// The level's iteration count.
    pub count: u32,
    /// The level's `weight_off_step`: block `t` lives at
    /// `b_off + t·weight_off_step` — the golden's `run_loop` threads
    /// `b_off_extra + t·weight_off_step`, exactly this set.
    pub weight_off_step: u32,
    /// The level's streams — the frame's other riders; the pitch
    /// computation needs their per-iteration byte steps
    /// (`row_advance·stride + col_advance`).
    pub streams: Vec<StreamSpec>,
}

/// One matmul's consumption of a weight tensor, with the loop context
/// that decides how many off-chip blocks it stands for.
#[derive(Debug, Clone)]
pub struct WeightConsumer {
    /// The weight tensor the matmul reads (`b`).
    pub b: u32,
    /// The matmul's flattened op index — the same index space
    /// [`crate::program::flatten_ops`] enumerates (pre-order: the op,
    /// then its body), the seeded-draw basis.
    pub op_index: usize,
    /// The matmul's own `b_off`.
    pub b_off: u32,
    /// The matmul's reduction depth (= the block's row count).
    pub k: u32,
    /// The matmul's output width (= the block's column count).
    pub n: u32,
    /// The weight precision the matmul reads at.
    pub weight: Precision,
    /// The stepping levels enclosing the matmul, outermost first. More
    /// than one is supported (plan Phase 6a — the looped attention's Q
    /// projection steps the head blocks across the group frame AND the
    /// head-in-group frame): the W-load rides every `wos != 0` frame and
    /// the plan's per-level delta composition check verifies the frames'
    /// stream steps compose with the block pitch.
    pub stepping: Vec<WeightStep>,
}

impl WeightConsumer {
    /// The off-chip blocks the consumer stands for:
    /// `b_off + Σ t_level·weight_off_step_level`, in nested-loop order
    /// (the outermost level varies slowest — the golden's visit order).
    /// A consumer with no stepping level stands for the single block
    /// `b_off`.
    pub fn blocks(&self) -> Vec<u32> {
        fn rec(c: &WeightConsumer, level: usize, off: u32, out: &mut Vec<u32>) {
            match c.stepping.get(level) {
                Some(s) => {
                    for t in 0..s.count {
                        rec(c, level + 1, off + t * s.weight_off_step, out);
                    }
                }
                None => out.push(off),
            }
        }
        let mut out = Vec::new();
        rec(self, 0, self.b_off, &mut out);
        out
    }
}

/// Every matmul in the program (all subroutines, flattened pre-order —
/// the same op-index space [`crate::golden::fill_ext`] stages in), with
/// its enclosing loop levels that step the weight offset. A recursive
/// walk (`flatten_ops` loses the loop context).
pub fn weight_consumers(program: &Program) -> Vec<WeightConsumer> {
    fn walk(
        ops: &[PrimOp],
        stepping: &mut Vec<WeightStep>,
        out: &mut Vec<WeightConsumer>,
        index: &mut usize,
    ) {
        for op in ops {
            let i = *index;
            *index += 1;
            match op {
                PrimOp::MatMul(mm) => out.push(WeightConsumer {
                    b: mm.b,
                    op_index: i,
                    b_off: mm.b_off,
                    k: mm.k,
                    n: mm.n,
                    weight: mm.weight,
                    stepping: stepping.clone(),
                }),
                PrimOp::Loop {
                    count,
                    streams,
                    weight_off_step,
                    body,
                } => {
                    if *weight_off_step != 0 {
                        stepping.push(WeightStep {
                            count: *count,
                            weight_off_step: *weight_off_step,
                            streams: streams.clone(),
                        });
                    }
                    walk(body, stepping, out, index);
                    if *weight_off_step != 0 {
                        stepping.pop();
                    }
                }
                _ => {}
            }
        }
    }
    let mut out = Vec::new();
    let mut index = 0;
    for sub in &program.subroutines {
        walk(&sub.ops, &mut Vec::new(), &mut out, &mut index);
    }
    out
}

/// The layout of a weight tensor: `HeadSliced` when more than one distinct
/// off-chip block is consumed (the FusedAttention per-head projections; a
/// loop-body matmul stepping `weight_off_step` over the head blocks —
/// GDN's in-loop pass A/B), `Dense` otherwise.
///
/// A stepping consumer (a loop-body matmul under a `weight_off_step ≠ 0`
/// level) stands for its whole `b_off + t·weight_off_step` block set; the
/// region's block pitch is then padded to the hardware frame's byte delta
/// (the common per-iteration step of every DMA riding the frame: the
/// stepping level's streams' `row_advance·stride + col_advance`, padded up
/// to the natural packed block size so the blocks never overlap) — M3's
/// per-frame canonical pitch (doc §5.2).
fn weight_layout(
    program: &Program,
    id: u32,
    cfg: &HwConfig,
    precision: Precision,
) -> Result<RegionLayout> {
    let all = weight_consumers(program);
    let consumers: Vec<&WeightConsumer> = all.iter().filter(|c| c.b == id).collect();
    // The distinct off-chip blocks + the block shape (one per tensor:
    // every consumer reads the same (k, n) block) + every stepping
    // consumer's per-level stream steps (the frame deltas).
    let mut blocks: Vec<u32> = Vec::new();
    let mut shape: Option<(u32, u32)> = None;
    // Per stepping consumer: the stream step of each enclosing stepping
    // level (outermost first) and the levels' `weight_off_step`s — the
    // multi-level delta composition (plan Phase 6a — the looped
    // attention's Q projection steps the head blocks across the group
    // frame AND the head-in-group frame).
    let mut stepping_consumers: Vec<(Vec<Option<u32>>, Vec<u32>)> = Vec::new();
    for c in &consumers {
        match shape {
            None => shape = Some((c.k, c.n)),
            Some((k, n)) => ensure!(
                (c.k, c.n) == (k, n),
                "weight tensor {id}: consumers disagree on the block shape \
                 ({k}x{n} vs {}x{})",
                c.k,
                c.n
            ),
        }
        for &b in &c.blocks() {
            if !blocks.contains(&b) {
                blocks.push(b);
            }
        }
        if !c.stepping.is_empty() {
            // One entry per stepping level (aligned with `woss`): the
            // level's frame delta from its streams, `None` for a
            // stream-less level (its frame delta comes from the W-load's
            // own ride — the composition check below skips it).
            let mut steps: Vec<Option<u32>> = Vec::new();
            for s in &c.stepping {
                // The frame's common per-iteration byte step: every stream
                // of the stepping level steps `row_advance·stride +
                // col_advance` (the region stride is the beat-padded row
                // pitch); mixed steps would leave the frame without one
                // delta.
                let mut step: Option<u32> = None;
                for sp in &s.streams {
                    let st = program.tensor(sp.tensor)?;
                    let v = sp.row_advance * beat_pad(cfg, st.cols) + sp.col_advance;
                    if let Some(p) = step {
                        ensure!(
                            p == v,
                            "weight tensor {id}: mixed stream steps under the \
                             stepping frame ({p} vs {v}) — the frame cannot \
                             carry one delta"
                        );
                    }
                    step = Some(v);
                }
                steps.push(step);
            }
            let woss: Vec<u32> = c.stepping.iter().map(|s| s.weight_off_step).collect();
            stepping_consumers.push((steps, woss));
        }
    }
    blocks.sort_unstable();
    let (k, n) = shape.unwrap_or((0, 0));
    if blocks.len() < 2 {
        // A plain shared weight (no consumers, or every consumer at one
        // block — a single head slice is the whole tensor).
        return Ok(RegionLayout::Dense);
    }
    // The block-index step: the gcd of the gaps between consecutive
    // distinct blocks (an arithmetic progression {b0 + t·wos} gives wos;
    // the FusedAttention per-head projections give d_h — bit-identical to
    // the old "min positive b_off" for every regular set). The GQA group
    // frame's consumers (K/V at `G·g·d_h`) give `g·d_h`; the head-level
    // consumer (Q at `head_id·d_h`) gives `d_h`.
    let off_step = blocks.windows(2).map(|w| w[1] - w[0]).fold(0u32, gcd_u32);
    ensure!(
        off_step > 0,
        "weight tensor {id}: degenerate block set {blocks:?}"
    );
    let heads = (blocks[blocks.len() - 1] / off_step) + 1;
    // The block pitch: the innermost stepping level's stream step — the
    // byte delta the W-load takes per innermost (head) iteration — beat-
    // rounded up to at least the natural packed block size (the blocks
    // must not overlap). The multi-level delta composition must agree:
    // every enclosing level's frame delta (its stream step) advances the
    // block index by `wos/off_step` blocks per iteration, so
    // `stream_step_f · off_step == wos_f · pitch_raw` for every level
    // (the W-load rides every `wos != 0` frame — the scheduler's
    // `classify_w_load`); a disagreement means the lowering's stream
    // packing and the weight's block set do not compose.
    let mut pitch_raw: Option<u32> = None;
    for (steps, woss) in &stepping_consumers {
        let inner = steps
            .iter()
            .rev()
            .flatten()
            .next()
            .copied()
            .ok_or_else(|| {
                anyhow::anyhow!(
                    "weight tensor {id}: a stepping consumer whose levels carry no \
                 stream steps — the block pitch cannot be derived"
                )
            })?;
        if let Some(p) = pitch_raw {
            ensure!(
                p == inner,
                "weight tensor {id}: two stepping frames disagree on \
                 the block pitch ({p} vs {inner})"
            );
        }
        pitch_raw = Some(inner);
        for (f, (step, &wos)) in steps.iter().zip(woss.iter()).enumerate() {
            let Some(step) = step else { continue };
            ensure!(
                *step as u64 * u64::from(off_step) == u64::from(wos) * u64::from(inner),
                "weight tensor {id}: the level-{f} frame delta {step} and the block \
                 step {wos} do not compose with the head-level pitch {inner} \
                 (off_step {off_step}) — the W-load would land on the wrong block"
            );
        }
    }
    let pitch = match pitch_raw {
        None => 0,
        Some(fs) => {
            let natural = k * packed_row_bytes(n, precision);
            beat_pad(cfg, fs.max(natural))
        }
    };
    Ok(RegionLayout::HeadSliced {
        heads,
        block_rows: k,
        block_cols: n,
        off_step,
        pitch,
    })
}

/// The greatest common divisor (for the block-index step).
fn gcd_u32(a: u32, b: u32) -> u32 {
    let (mut a, mut b) = (a, b);
    while b != 0 {
        let t = b;
        b = a % b;
        a = t;
    }
    a
}

/// The off-chip packing precision of every weight tensor a matmul consumes,
/// indexed by tensor id (a W tensor no matmul consumes — the Conv1D weight
/// rows — is absent and keeps the raw Int8 byte layout). A tensor consumed
/// by two matmuls of different precision is a contradiction: the one
/// off-chip block could only hold one packing.
pub fn weight_precisions(program: &Program) -> Result<Vec<Precision>> {
    let mut out = vec![Precision::Int8; program.tensors.len()];
    for op in crate::program::flatten_ops(program.ops()) {
        if let crate::program::PrimOp::MatMul(mm) = op {
            let slot = out
                .get_mut(mm.b as usize)
                .ok_or_else(|| anyhow::anyhow!("weight tensor {} out of range", mm.b))?;
            if *slot != Precision::Int8 && *slot != mm.weight {
                bail!(
                    "weight tensor {}: consumed at both {} and {} precision — \
                     the off-chip block holds one packing",
                    mm.b,
                    slot.name(),
                    mm.weight.name()
                );
            }
            *slot = mm.weight;
        }
    }
    Ok(out)
}

/// The off-chip byte offset of column `col` within a packed weight row:
/// `col * weight_bits / 8`. The column must start on an element boundary
/// (a sub-tile whose column offset splits a packed byte would misalign the
/// DMA unpacker), so a non-multiple-of-the-packing width is an error.
pub fn packed_col_byte_off(col: u32, precision: Precision) -> Result<u32> {
    let bits = u64::from(col) * u64::from(precision.weight_bits());
    ensure!(
        bits % 8 == 0,
        "packed weight column {col} is not byte-aligned at {} bits/element",
        precision.weight_bits()
    );
    Ok((bits / 8) as u32)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::program::{Domain, MatMul, PrimOp, StreamSpec, Tensor};
    use sdac_ir::HwConfig;

    fn cfg() -> HwConfig {
        HwConfig {
            model: "plan-test".into(),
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

    /// input(0) + weight(1) + A8 output(2) + two persistent A8 regions
    /// (3: 16x8 KV-cache-shaped, 4: 8x8 state-shaped). Ops stay empty —
    /// the plan only walks the tensor table (and the matmul consumers for
    /// the weight layout).
    fn cached_program(persistent: bool) -> Program {
        let mut tensors = vec![
            Tensor::new(0, "x", 8, 8, 8, Domain::A8),
            Tensor::new(1, "w", 8, 8, 8, Domain::W),
            Tensor::new(2, "y", 8, 8, 8, Domain::A8),
        ];
        let mut kv = Tensor::new(3, "kv", 16, 8, 8, Domain::A8);
        let mut st = Tensor::new(4, "state", 8, 8, 8, Domain::A8);
        if persistent {
            kv = kv.with_persistent();
            st = st.with_persistent();
        }
        tensors.push(kv);
        tensors.push(st);
        Program::single("cached", 7, tensors, Vec::<PrimOp>::new(), 0, 2)
    }

    #[test]
    fn persistent_front_block() {
        let c = cfg();
        let p = cached_program(true);
        let plan = build_plan(&p, &c).expect("plans");
        // The two persistent regions (16x8 and 8x8, beat-padded 8-byte
        // rows) are the contiguous front block: [0, 128) and [128, 192).
        assert_eq!(plan.state_block_base, 0);
        assert_eq!(plan.state_block_end, 192);
        let kv = plan.region(3).expect("kv region");
        let st = plan.region(4).expect("state region");
        assert_eq!(kv.ext_addr, 0);
        assert_eq!(st.ext_addr, 128);
        assert_eq!(kv.stride, 8, "beat-padded 8-byte row");
        // Everything else sits behind the block, in tensor-id order.
        for id in [0u32, 1, 2] {
            let r = plan.region(id).expect("region");
            assert!(
                r.ext_addr >= plan.state_block_end,
                "tensor {id} at {} is inside the state block",
                r.ext_addr
            );
        }
        let x = plan.region(0).expect("input region");
        let w = plan.region(1).expect("weight region");
        let y = plan.region(2).expect("output region");
        assert_eq!(x.ext_addr, 192);
        assert_eq!(w.ext_addr, x.ext_addr + x.size());
        assert_eq!(y.ext_addr, w.ext_addr + w.size());
    }

    #[test]
    fn single_pass_plan_has_no_state_block() {
        let c = cfg();
        let p = cached_program(false);
        let plan = build_plan(&p, &c).expect("plans");
        assert_eq!(plan.state_block_base, 0);
        assert_eq!(plan.state_block_end, 0);
        // The input is the first region (ext_addr 0), as before the front
        // block existed.
        assert_eq!(plan.region(0).expect("input").ext_addr, 0);
    }

    /// The HeadSliced block addressing: `pitch = 0` keeps the natural
    /// packed block size (`block_rows · stride`) — every pre-existing
    /// region's addresses are bit-identical; a set pitch pads the blocks.
    #[test]
    fn head_sliced_pitch_zero_is_natural_padded_otherwise() {
        let region = |pitch| Region {
            tensor: 0,
            ext_addr: 16,
            rows: 4,
            cols: 8,
            stride: 8,
            layout: RegionLayout::HeadSliced {
                heads: 3,
                block_rows: 4,
                block_cols: 8,
                off_step: 4,
                pitch,
            },
        };
        let natural = region(0);
        assert_eq!(natural.block_addr(0), 16);
        assert_eq!(natural.block_addr(4), 16 + 32, "block 1 at 1·4·8");
        assert_eq!(natural.block_addr(8), 16 + 64);
        assert_eq!(natural.size(), 96, "3 natural blocks");

        let padded = region(64);
        assert_eq!(padded.block_addr(0), 16);
        assert_eq!(padded.block_addr(4), 16 + 64, "block 1 at 1·pitch");
        assert_eq!(padded.block_addr(8), 16 + 128);
        assert_eq!(padded.size(), 192, "3 pitched blocks");
        assert_eq!(natural.w_load_shape(4), (4, 8));
        assert_eq!(
            padded.w_load_shape(4),
            (4, 8),
            "the block shape ignores the pitch"
        );
    }

    /// A head loop stepping `weight_off_step` over the head blocks (GDN's
    /// in-loop pass A/B shape): the weight tensor's region is `HeadSliced`
    /// with the loop's frame delta as the block pitch — the streams'
    /// `row_advance · beat_pad(cols)` (32 here) padded up to the natural
    /// block size (8·2 = 16), beat-rounded (32).
    #[test]
    fn loop_stepped_weight_region_is_pitched() {
        let c = cfg();
        let p = wstep_program();
        let plan = build_plan(&p, &c).expect("plans");
        let w = plan.region(1).expect("w region");
        assert_eq!(
            w.layout,
            RegionLayout::HeadSliced {
                heads: 2,
                block_rows: 8,
                block_cols: 2,
                off_step: 8,
                pitch: 32,
            },
            "{:?}",
            w.layout
        );
        assert_eq!(w.block_addr(0), w.ext_addr);
        assert_eq!(
            w.block_addr(8),
            w.ext_addr + 32,
            "the pitch, not the natural 16"
        );
        assert_eq!(w.size(), 64, "2 pitched blocks");
        // The stream's own region is untouched (the lowering packs the
        // streams at the frame pitch — M3).
        let x = plan.region(0).expect("x region");
        assert_eq!(x.layout, RegionLayout::Dense);
        assert_eq!(x.stride, 8);
    }

    /// A plain (non-stepping) HeadSliced region keeps `pitch = 0`: the
    /// FusedAttention per-head projections' addresses are bit-identical to
    /// the pre-pitch layout.
    #[test]
    fn flat_head_sliced_keeps_pitch_zero() {
        let c = cfg();
        // Three flat matmuls consuming the head blocks of one weight
        // tensor at b_off 0 / 4 / 8 (the FusedAttention projection shape).
        let tensors = vec![
            Tensor::new(0, "x", 8, 8, 8, Domain::A8),
            Tensor::new(1, "w", 12, 8, 8, Domain::W),
            Tensor::new(2, "y", 8, 8, 8, Domain::C),
        ];
        let mm = |b_off| {
            PrimOp::MatMul(MatMul {
                a: 0,
                b: 1,
                c: 2,
                m: 8,
                n: 8,
                k: 4,
                a_off: 0,
                b_off,
                c_off: 0,
                weight: Precision::Int8,
                zero_acc: true,
            })
        };
        let p = Program::single("flat-hs", 7, tensors, vec![mm(0), mm(4), mm(8)], 0, 2);
        let plan = build_plan(&p, &c).expect("plans");
        let w = plan.region(1).expect("w region");
        assert_eq!(
            w.layout,
            RegionLayout::HeadSliced {
                heads: 3,
                block_rows: 4,
                block_cols: 8,
                off_step: 4,
                pitch: 0,
            },
            "{:?}",
            w.layout
        );
        assert_eq!(w.block_addr(8), w.ext_addr + 2 * 4 * 8, "natural pitch");
    }

    /// Mixed stream steps under one stepping frame leave the frame without
    /// a single delta — the plan bails instead of guessing a pitch.
    #[test]
    fn mixed_stream_steps_under_stepping_frame_bail() {
        let c = cfg();
        let mut p = wstep_program();
        // A second stream with a different step (row_advance 2 on the same
        // 8-wide tensor: 16 ≠ 32).
        if let PrimOp::Loop { streams, .. } = &mut p.ops_mut()[0] {
            streams.push(StreamSpec {
                tensor: 0,
                row_advance: 2,
                col_advance: 0,
            });
        }
        let err = build_plan(&p, &c).expect_err("must bail").to_string();
        assert!(err.contains("mixed stream steps"), "{err}");
    }

    /// Weight stepping at two nested levels is not staged yet (the W-load's
    /// delta composition across two frames is open).
    #[test]
    fn two_level_weight_stepping_bails() {
        let c = cfg();
        let mut p = wstep_program();
        // Wrap the head loop in an outer stepping loop (wos 4, no streams).
        let inner = p.ops_mut().remove(0);
        p.ops_mut().insert(
            0,
            PrimOp::Loop {
                count: 2,
                streams: vec![],
                weight_off_step: 4,
                body: vec![inner],
            },
        );
        // The outer level refines the block set {0, 8} to {0, 4, 8, 12}
        // (off_step 4), so the inner level's wos 8 advances TWO blocks per
        // iteration while its frame delta (32) steps only one block pitch —
        // the golden's block walk and the W-load's frame stepping disagree
        // (plan Phase 6a's delta-composition check).
        let err = build_plan(&p, &c).expect_err("must bail").to_string();
        assert!(err.contains("do not compose"), "{err}");
    }

    /// Two-level weight stepping COMPOSES when the levels' frame deltas and
    /// block steps agree (plan Phase 6a — the looped attention's Q
    /// projection steps the head blocks across the group frame AND the
    /// head-in-group frame): the outer level (wos 16, frame step 64 =
    /// 2·pitch) refines the block set {0, 8, 16, 24} to off_step 8; the
    /// inner level's step (32) IS the head-level pitch. The plan derives
    /// pitch 32 (beat_pad(max(32, the natural 16))).
    #[test]
    fn two_level_weight_stepping_composes() {
        let c = cfg();
        let mut p = wstep_program();
        // The outer stepping loop: streams an 8-wide tensor at row_advance
        // 8 (frame step 8·8 = 64 = 2·the inner pitch) and steps the weight
        // offset by 16 (2 blocks of the 8-step inner progression).
        p.tensors.push(Tensor::new(3, "y", 16, 8, 8, Domain::A8));
        let inner = p.ops_mut().remove(0);
        p.ops_mut().insert(
            0,
            PrimOp::Loop {
                count: 2,
                streams: vec![StreamSpec {
                    tensor: 3,
                    row_advance: 8,
                    col_advance: 0,
                }],
                weight_off_step: 16,
                body: vec![inner],
            },
        );
        let plan = build_plan(&p, &c).expect("plans");
        match &plan.regions[1].layout {
            RegionLayout::HeadSliced {
                heads,
                block_rows,
                block_cols,
                off_step,
                pitch,
            } => {
                assert_eq!((*heads, *block_rows, *block_cols), (4, 8, 2));
                assert_eq!(*off_step, 8);
                assert_eq!(*pitch, 32);
            }
            other => panic!("expected a pitched HeadSliced layout, got {other:?}"),
        }
    }

    /// The head-loop weight-stepping program the pitch tests share: a head
    /// loop (count 2, `weight_off_step` 8) streams the 8-wide `x` (5 rows,
    /// `row_advance` 4 -> frame step 32) and its body matmul reads the
    /// (16 x 2) weight `w` in (8 x 2) row blocks (`w`'s natural block size
    /// 16 < the frame step 32, so the region's pitch is 32).
    fn wstep_program() -> Program {
        let tensors = vec![
            Tensor::new(0, "x", 5, 8, 8, Domain::A8),
            Tensor::new(1, "w", 16, 2, 8, Domain::W),
            Tensor::new(2, "acc", 1, 2, 32, Domain::C),
        ];
        let body = PrimOp::Loop {
            count: 2,
            streams: vec![StreamSpec {
                tensor: 0,
                row_advance: 4,
                col_advance: 0,
            }],
            weight_off_step: 8,
            body: vec![PrimOp::MatMul(MatMul {
                a: 0,
                b: 1,
                c: 2,
                m: 1,
                n: 2,
                k: 8,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight: Precision::Int8,
                zero_acc: true,
            })],
        };
        Program::single("wstep", 7, tensors, vec![body], 0, 0)
    }

    #[test]
    fn persistent_must_be_a8() {
        let c = cfg();
        let mut p = cached_program(true);
        p.tensors[3].domain = Domain::C;
        let err = build_plan(&p, &c).expect_err("must bail").to_string();
        assert!(err.contains("must be an A8 tensor"), "{err}");
    }

    #[test]
    fn persistent_cannot_be_io() {
        let c = cfg();
        let mut p = cached_program(true);
        p.tensors[0].persistent = true; // the input
        let err = build_plan(&p, &c).expect_err("must bail").to_string();
        assert!(err.contains("cannot be the model input/output"), "{err}");
    }
}
