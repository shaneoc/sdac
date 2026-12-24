//! `Program` — the single semantic source for the golden interpreter, the
//! tiler, and the uop scheduler (doc §5.1). Lowering maps `ModelGraph`
//! layers to primitive ops over named tensors; every consumer (golden,
//! tiler, scheduler) walks the same op tree, so they cannot disagree about
//! the dataflow.
//!
//! An op is a [`PrimOp`]: a [`PrimOp::MatMul`], a [`PrimOp::Vec`], or a
//! [`PrimOp::Loop`] — a hardware `LOOP_BEGIN`/`LOOP_END` frame that runs its
//! `body` `count` times while stepping A8 stream tensors ([`StreamSpec`]) and
//! the body matmuls' weight block (`weight_off_step`). Loop bodies nest (up
//! to the hardware `LOOP_DEPTH`), so the op structure is a tree, not a flat
//! list: the looped lowering folds the per-head / per-group / per-tile work
//! into O(1) frames per graph layer — the uop-ROM invariant, doc §5.1 —
//! while the unrolled lowering emits a flat per-head op list. The golden and
//! the scheduler both execute the tree recursively, threading each level's
//! stream bases and weight offset into the inner frames (doc §5.2).

use sdac_ir::Precision;
use sdac_ir::microcode::VecKind;

/// The storage domain of a tensor (which bank family it lives in).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Domain {
    /// Signed 8-bit bytes in the A bank (activation byte domain).
    A8,
    /// Signed 8/16/32-bit values in 32-bit C words.
    C,
    /// Weight tensor: drawn from the RNG, staged offchip -> W bank.
    W,
}

/// A named tensor in the program. `rows × cols` elements, each `bits` wide
/// (8, 16 or 32 — the value domain, e.g. an Int16 SiLU region stored in a
/// 32-bit C word still has `bits = 16`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Tensor {
    pub id: u32,
    pub name: String,
    pub rows: u32,
    pub cols: u32,
    pub bits: u32,
    pub domain: Domain,
    /// The tensor is a persistent KV-cache / GDN-state region of a cached
    /// (`lower_cached`) program: the plan allocates it in the contiguous
    /// FRONT block of `ext` (step-invariant `ext_addr`; its size depends
    /// only on `max_seq_len`/`d_h`/`heads`/`kv_heads`, never on `m`), and
    /// the golden write-guards cached runs to
    /// `[state_block_base, state_block_end)`. Always `false` for the
    /// single-pass `lower()`.
    pub persistent: bool,
}

impl Tensor {
    /// A new tensor: `rows × cols` elements of the value domain, value
    /// width `bits`. Public for the hand-built test programs (the
    /// lowering interns its own).
    pub fn new(id: u32, name: &str, rows: u32, cols: u32, bits: u32, domain: Domain) -> Self {
        Tensor {
            id,
            name: name.into(),
            rows,
            cols,
            bits,
            domain,
            persistent: false,
        }
    }

    /// Mark the tensor persistent (the cached run's KV-cache / GDN-state
    /// regions — see [`Tensor::persistent`]).
    // Used by `lower_cached` (the cached-decode increment); until then the
    // lib target has no caller (the plan tests exercise it under cfg(test)).
    #[allow(dead_code)]
    pub(crate) fn with_persistent(mut self) -> Self {
        self.persistent = true;
        self
    }
}

/// `C = A·B` over the sub-views `A[m×k]` at region ROW `a_off`,
/// `B[k×n] @ (0, b_off)` into `C[m×n] @ (0, c_off)`. Exact integer
/// matmul (i64 accumulation, i32 result) — no rounding in the op itself;
/// the quantization happens in the following `Vec ScaleShift` (doc §5.1).
///
/// `a_off` is the A operand's off-chip region ROW offset: the matmul reads
/// region rows `[a_off, a_off + m)` (the flash path's per-tile Q/K/V
/// projections read sub-row windows of X; every other program carries 0 —
/// the A-load window starts at bank row 0 either way). `b_off` selects the
/// weight tensor's head block; `c_off` must be 0.
///
/// `b` is always a *weight* tensor: the golden and the offchip plan draw
/// its values from `XorShift64::new(weight_seed(seed, op_index))`.
///
/// `zero_acc` is the C accumulation contract (doc §5.1/§5.2): `true`
/// (every non-loop matmul and every v1 loop-body matmul) — a loop-body
/// matmul's C is fresh every iteration (the golden's `c_reset` zeroes it
/// at the iteration start; the scheduler emits a zero-accumulate
/// compute). `false` — a **resident cross-iteration accumulator** (the
/// in-loop pass B `Y`, the flash `O_acc`): the golden's `c_reset`
/// excludes it (it carries across iterations) and the scheduler keeps
/// its C tenant resident. Loop-body-only: a top-level `false` bails
/// (outside a frame there are no iterations — the non-loop accumulation
/// is driven by the C tenant's residency instead).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MatMul {
    pub a: u32,
    pub b: u32,
    pub c: u32,
    pub m: u32,
    pub n: u32,
    pub k: u32,
    /// The A region's row offset (0 for every non-flash program).
    pub a_off: u32,
    pub b_off: u32,
    pub c_off: u32,
    pub weight: Precision,
    /// The C accumulation contract (the struct doc above).
    pub zero_acc: bool,
}

/// One vector-post op (doc §4.3/§5.1). `in1`/`in2` are sub-viewed by
/// `off1`/`off2` (row 0, column offset); the result lands in `out` at
/// `off_out`. `shift` parameterizes `ScaleShift`/`Softmax` (and the
/// round-half-up of `Relu2`); `Scale` carries its factor `u` and `Silu`
/// its signed input rescale exponent (two's complement, −31..=+8 — the
/// scheduler moves both onto the uop's `scale_u` field) on it. `in2` is
/// `NO_TENSOR` for single-input ops.
///
/// Field reuse for `RoPE` (all other values carry the generic meaning):
/// the region is one head's `d_h` columns at `off1` (`off2` carries
/// `rope_dim`, the even pair bound — there is no in2 sub-view; `off_out`
/// is the output sub-view, equal to `off1` for in-place RoPE), and `pos`
/// is the position offset (the pipe computes
/// `pos = (row + pos) mod 2^16`). The uop carries
/// `k_t = log2(d_h/2)`, `k_off = rope_dim`, `ext_addr = pos`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct VecOp {
    pub kind: VecKind,
    pub in1: u32,
    pub in2: u32,
    pub out: u32,
    pub m: u32,
    pub n: u32,
    pub off1: u32,
    pub off2: u32,
    pub off_out: u32,
    pub shift: u8,
    pub in1_bits: u32,
    pub in2_bits: u32,
    pub out_bits: u32,
    /// RoPE position offset (0 for every other op kind). `FlashNormalize`
    /// reuses it as the query tile's row base (doc §5.1): the scheduler
    /// writes the tile's rows to the head's o8 tenant at `row_off + pos`.
    pub pos: u32,
    /// The decode KV-cache bound (`Softmax`/`FlashSoftmax` only): the uop
    /// carries `FLAG_KV_MASK`, so the pipe forces score column
    /// `j >= pos_offset + m` to `i32::MIN` before the max/sum/exp steps —
    /// the unpopulated tail of a fixed-width decode KV cache drops out of
    /// the softmax (doc §2.2). Only the cached decode subroutine sets it
    /// (the uop's column window starts at global column 0, so the
    /// uop-local bound is exact); prefill and standalone Softmax never do.
    pub kv_mask: bool,
}

/// One stream tensor of a [`PrimOp::Loop`]: the A8 region the body
/// addresses at iteration `t`, advancing either `row_advance` region rows
/// or `col_advance` region-row columns per iteration, on top of the base
/// inherited from the enclosing loop level.
///
/// `row_advance = 1` is the flat contract: the region holds `count`
/// consecutive rows (plus the enclosing levels' inherited base), and row
/// `t` of iteration `t` is the flat `cols`-element slice at region row
/// `inherited_base + t`, re-shaped by the consuming op. A packed layout
/// (a head loop over per-head blocks of one region) sets `row_advance`
/// to the block's row count, so the inner level's `row_advance = 1`
/// sweeps the block's rows on top of the inherited base.
///
/// `col_advance` is the column-stream contract (the RoPE head loop): the
/// body op's (m, n) view is one column block of every region row — at
/// iteration `t` the view takes row `r`'s elements
/// `[inherited_col + t·col_advance, + n)` — and `row_advance` is 0. The
/// loop's per-iteration byte step for the stream's DMAs is
/// `row_advance · stride + col_advance`; a column stream's block width
/// `n` equals `col_advance` (the region's columns tile into `count`
/// blocks). Exactly one of the two advances is non-zero.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct StreamSpec {
    /// The A8 stream tensor.
    pub tensor: u32,
    /// Region rows advanced per iteration (1 = one flat row per
    /// iteration; 0 for a column stream).
    pub row_advance: u32,
    /// Region-row columns advanced per iteration (the column-stream step
    /// in A8 bytes/elements; 0 for a row stream).
    pub col_advance: u32,
}

/// A loop: run `body` `count` times, with the `streams` tensors addressed
/// at iteration row `t` inside the body (doc §5.1).
///
/// The loop mirrors the hardware `LOOP_BEGIN`/`LOOP_END` frame 1:1: the
/// scheduler rolls the body into one frame only when every body DMA steps
/// by the same per-iteration byte delta (the frame's `delta`); the golden
/// runs the body `count` times with the stream views below. Stream
/// semantics (a row stream is an A8 region whose iteration row is a
/// flat `cols`-element slice, re-shaped by the consuming op; the base row
/// is the enclosing levels' inherited base + `t · row_advance`; a column
/// stream — the RoPE head loop — instead steps by `t · col_advance`
/// columns within the region rows, its view being the (m, n) column
/// block at that column of every row):
///
/// - a body `MatMul` `b` operand: `B[i][j] = slice[i·n + j]` (`k·n` must
///   equal the region's `cols`); a stream `a` (plan Phase 5d-3 — the GDN
///   pass B `o8` read-back) instead reads `m` whole region rows as its
///   (m, k) view (`k` must equal `cols`, beat-aligned region), the
///   scheduler A-loading them in-frame at bank row 0; the `c` output can
///   never be a stream (the C write addresses bank (0,0) and cannot
///   advance per iteration);
/// - a body `Vec` `in1`/`in2` operand: the op's `m·n` region is the slice
///   (`m·n` must equal `cols`) — for a column stream the op's `n` must
///   equal `col_advance` and the view is the column block at
///   `t · col_advance` of every region row; a stream `out` is the
///   whole-block write-back (plan Phase 5d-3 — the GDN pass A
///   write-back): `n = cols` with `m ≤ rows` (one A-store of `m` whole
///   rows, beat-aligned region) or the single-row form `m·n = cols` —
///   for a column stream the same `n = col_advance` column-block rule
///   applies;
/// - a body `MatMul` with a non-stream `c` is fresh every iteration (base
///   0, zero-accumulate); accumulation is only within one iteration
///   (there is no C zero-init between iterations, doc §5.2);
/// - a body read of a tensor that no op produces resolves to zero (the
///   scheduler's zero A-load of the state region — once per enclosing
///   iteration for a nested level, the golden re-zeroing it to match,
///   doc §5.2).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum PrimOp {
    MatMul(MatMul),
    Vec(VecOp),
    Loop {
        /// Trip count (`m` steps for the GDN recurrence, `heads` for a
        /// head loop).
        count: u32,
        /// The A8 tensors addressed at iteration row `t` in the body.
        streams: Vec<StreamSpec>,
        /// Per-iteration element advance of the body matmuls' weight
        /// `b_off` (a HeadSliced tensor's per-head block steps by its
        /// block offset; `0` = iteration-invariant B block — the GDN time
        /// loop). Enclosing levels accumulate: the golden threads the sum
        /// `Σ iter · weight_off_step` into the body matmuls' W-domain
        /// `b_off`.
        weight_off_step: u32,
        /// The body ops (a flat list of `MatMul`/`Vec`/`Loop`; nested
        /// loops are legal in the Program — the golden and the scheduler
        /// both execute them recursively, threading this level's stream
        /// bases and weight offset into the inner frame, doc §5.2).
        body: Vec<PrimOp>,
    },
    /// A persistent KV-cache / state write (see [`CacheWrite`]). Top-level
    /// only (never a loop-body op).
    CacheWrite(CacheWrite),
}

/// One named subroutine: a flat op list with its own input/output tensor
/// ids. A single-pass model lowers to one `"main"` subroutine; a cached
/// model (`lower_cached`) lowers to `["prefill", "decode"]`. The scheduler
/// emits each subroutine as a HALT-terminated ROM segment and records its
/// `start_pc`, so the harness enters it with `start_at` without a reset
/// (doc §4.4). All subroutines of one `Program` share its single tensor
/// table — weights are model-level and created once, so prefill and decode
/// must reference the same weight tensor ids (the weight-seed invariant).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Subroutine {
    pub name: String,
    pub ops: Vec<PrimOp>,
    pub input: u32,
    pub output: u32,
}

/// A KV-cache write: store `m` rows of `src` into the persistent `dst`
/// region at row base = `row_off` + the runtime `pos_offset` (doc §5.1).
/// The scheduler lowers it to a `DmaStore` into `dst`'s region with
/// `FLAG_KV_POS`, so the sequencer shifts the store's off-chip address by
/// `pos_offset * stride`: prefill runs at `pos_offset = 0`, decode step `t`
/// shifts by `t`. The golden merges `src`'s rows into `dst`'s view at row
/// `row_off + pos_offset` (dst view = the produced value, else a persistent
/// ext read, else zeros) and writes every produced persistent tensor back
/// to its region at the end of the run.
///
/// The cache is STACKED: one tensor per layer (`kc{li}` / `vc{li}`,
/// `kv_heads * max_seq` rows), KV group `t` occupying rows
/// `t * max_seq .. (t+1) * max_seq`. `row_off` is the static group window
/// the unrolled (decode / unrolled-prefill) writes target; a looped
/// CacheWrite (inside the looped prefill's group loop) instead advances
/// `dst`'s write window by `iter_step` rows per loop iteration (the group
/// pitch) — the scheduler lowers that to `FLAG_EXT_STEP_AUX` carrying the
/// byte step in the uop's `len` field, so the per-iteration advance rides
/// the group frame's iteration counter instead of the frame's stream
/// delta. The two fields are mutually exclusive in practice (static vs
/// per-iteration); both default to 0 for a plain row-`pos_offset` write.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CacheWrite {
    /// The source tensor (A8, `>= m` rows, `cols` = the cache row width).
    pub src: u32,
    /// The persistent destination tensor (A8, the stacked KV cache /
    /// state region).
    pub dst: u32,
    /// The rows written (prefill: `prefill_len`; decode: 1).
    pub m: u32,
    /// The static row offset within `dst` (the stacked cache's group
    /// window `kv_h * max_seq`); 0 for a write at the region's row 0.
    pub row_off: u32,
    /// The rows `dst`'s write window advances per iteration of the
    /// enclosing loop (the looped CacheWrite's cache-group pitch); 0 for a
    /// top-level (non-looped) write. Only meaningful inside a loop body.
    pub iter_step: u32,
    /// Whether the store rides the runtime position offset (`FLAG_KV_POS`
    /// — the decode's `pos_offset` shifts the write window). The KV-cache
    /// writes set it; the flash path's packed tile slice stores (the
    /// unrolled K/V chain filling the group's `ktr8`/`v8` stream regions)
    /// clear it — a plain region store at the static `row_off`.
    pub kv_pos: bool,
}

/// A lowered model: the tensor list and the named subroutines. `seed` is the
/// model seed (weight generation).
#[derive(Debug, Clone, PartialEq)]
pub struct Program {
    pub model: String,
    pub seed: u64,
    /// The model's RoPE base (the golden's RoPE rows rotate at it; the
    /// hardware's FREQ ROM is built from [`HwConfig::rope_freq_base`] —
    /// the lowering enforces the two agree, so golden == RTL).
    pub rope_freq_base: f64,
    pub tensors: Vec<Tensor>,
    pub subroutines: Vec<Subroutine>,
}

impl Program {
    /// A single-subroutine program — the common case, one `"main"`
    /// subroutine. Cached programs carry `["prefill", "decode"]` and are
    /// built from the struct directly. The RoPE base defaults to
    /// [`sdac_ir::fp::ROPE_THETA_BASE`] (hand-built programs carry no
    /// model graph); [`crate::lowering::lower`] overwrites it from the
    /// graph.
    pub fn single(
        model: &str,
        seed: u64,
        tensors: Vec<Tensor>,
        ops: Vec<PrimOp>,
        input: u32,
        output: u32,
    ) -> Self {
        Program {
            model: model.into(),
            seed,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            tensors,
            subroutines: vec![Subroutine {
                name: "main".into(),
                ops,
                input,
                output,
            }],
        }
    }

    /// The tensor with `id`, or an error (lowering assigns ids
    /// 0..tensors.len(), so this is a bounds check).
    pub fn tensor(&self, id: u32) -> anyhow::Result<&Tensor> {
        self.tensors
            .get(id as usize)
            .ok_or_else(|| anyhow::anyhow!("program tensor id {id} out of range"))
    }

    /// The first subroutine. A single-pass `Program` has exactly one
    /// (`"main"`); this is the single-pass compatibility accessor. A cached
    /// `Program` carries `["prefill", "decode"]` and its consumers address
    /// the subroutines explicitly, never via `main`.
    ///
    /// # Panics
    /// If `subroutines` is empty — an invariant every lowering maintains by
    /// construction.
    pub fn main(&self) -> &Subroutine {
        &self.subroutines[0]
    }

    /// Mutable `main` (see `main`).
    pub fn main_mut(&mut self) -> &mut Subroutine {
        &mut self.subroutines[0]
    }

    /// The first subroutine's op list (single-pass compatibility).
    pub fn ops(&self) -> &[PrimOp] {
        &self.main().ops
    }

    /// Mutable access to the first subroutine's op list (single-pass
    /// compatibility; used by the scheduler/lowering tests that patch ops).
    pub fn ops_mut(&mut self) -> &mut Vec<PrimOp> {
        &mut self.main_mut().ops
    }

    /// The first subroutine's input tensor id (single-pass compatibility).
    pub fn input(&self) -> u32 {
        self.main().input
    }

    /// The first subroutine's output tensor id (single-pass compatibility).
    pub fn output(&self) -> u32 {
        self.main().output
    }
}

/// The "unset" id for `VecOp::in2` on single-input ops.
pub const NO_TENSOR: u32 = u32::MAX;

/// Flatten an op list to its DFS pre-order (a `Loop` op, then its body,
/// recursively). This ordering is the program's op-index basis for
/// anything that seeds or stages off-chip data (`golden::weight_draw`,
/// `golden::fill_ext`, `plan::weight_layout`), so matmuls nested in loop
/// bodies get deterministic, reproducible seeds.
pub fn flatten_ops(ops: &[PrimOp]) -> Vec<&PrimOp> {
    let mut out = Vec::with_capacity(ops.len());
    for op in ops {
        out.push(op);
        if let PrimOp::Loop { body, .. } = op {
            out.extend(flatten_ops(body));
        }
    }
    out
}
