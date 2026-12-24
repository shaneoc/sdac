//! The uop scheduler (doc §5.2): `Program` + off-chip plan + config ->
//! `Schedule` (the boot-loadable uop list + a cycle estimate).
//!
//! The scheduler adds *placement* only — every Program op maps to its uop
//! 1:1, plus the DMA movements the hardware needs around it. Placement
//! rules, all consequences of the bank geometry (doc §4):
//!
//! - a `COMPUTE_TILE` with dst `Cx` reads the *paired* `Ax`/`Wx` banks
//!   (x = 0|1), so a matmul's operands and output must fit one pair. A
//!   matmul accumulating into an existing C tenant is pinned to that
//!   tenant's pair (the FusedAttention Y pass); any other matmul takes
//!   pair 0 unless its C bank holds a live region (pair 1 then);
//! - the A bank has one slice per column and the tile always reads the A
//!   region at bank address (0,0): an A operand is used *directly* only
//!   when its full region is resident and `m <= m_t`; otherwise it is
//!   A-loaded per m-tile from its off-chip region (dense input, or the
//!   A-store slot of an A8 intermediate);
//! - there is no C load: a live C region must stay single-tile in its C
//!   bank, and evicting a *live* C tenant is an error (only dead C data
//!   can be discarded). A matmul whose C output is the model output is
//!   C-stored per tile (bank-wide rows) — that is the only C-store;
//! - an A8 tenant is evictable whenever its region is staged off-chip
//!   (A-stored) or it is the dense model input; otherwise the scheduler
//!   emits the A-store *lazily*, exactly when a placement would overwrite
//!   it while it is still live;
//! - the A->W re-pack (FusedAttention K^T/V/O8 operands) is an A-store of
//!   the A8 region followed by a `W-load(rows = k, cols = slot_a)` — the
//!   slot padding bytes land in W slices the tile never feeds.
//!
//! The program is framed by `SELF_TEST` + `HARVEST` (yield-hardening,
//! doc §4.6) and ends with `HALT`. `Schedule::verify` re-checks the
//! encoded words and the per-kind bank validity of every uop.

use anyhow::{Result, anyhow, bail, ensure};
use sdac_ir::HwConfig;
use sdac_ir::Precision;
use sdac_ir::microcode::{
    BANK_A0, BANK_A1, BANK_C0, BANK_C1, BANK_W0, BANK_W1, DMA_FRAME_MASK_BITS, FLAG_EXT_STEP_AUX,
    FLAG_KV_MASK, FLAG_KV_POS, MicroOp, UopKind, VEC_DIV_STEPS, VEC_FLAG_ACCUM, VEC_FLAG_ACCUM_SE,
    VEC_FLAG_APPLY, VEC_FLAG_COMPUTE, VEC_FLAG_RESET, VEC_ISQ_STEPS, VEC_SMX_DIV_STEPS, VecKind,
    dma_pack_bits,
};
use sdac_ir::tiling::{matmul_tiles, vec_fit};

use crate::plan::{Region, RegionLayout, TensorPlan, packed_col_byte_off};
use crate::program::{
    CacheWrite, Domain, MatMul, NO_TENSOR, PrimOp, Program, StreamSpec, Subroutine, VecOp,
};

/// One scheduled subroutine segment: the `len` uops at `[start_pc,
/// start_pc + len)` of the contiguous `Schedule::uops` stream, ending in
/// `HALT`. `subroutines[0]` is always the boot segment (`SELF_TEST +
/// HARVEST + HALT` at pc 0); the rest are the `Program`'s subroutines in
/// order (doc §5.1/§5.2). The harness enters each with
/// `Harness::start_at(start_pc, pos_offset)` — no reset between them.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct ScheduledSubroutine {
    /// `"boot"` for the MBIST segment, else the `Subroutine::name`.
    pub name: String,
    /// The uop index the segment starts at (the `start_pc` port value).
    pub start_pc: u32,
    /// The segment length in uops (including the trailing `HALT`).
    pub len: u32,
    /// The estimated cycles of this segment alone ([`est_cycles`] over the
    /// segment's uop range).
    pub est_cycles: u64,
}

/// A scheduled program: the uop list + a model-estimate cycle count.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Schedule {
    pub uops: Vec<MicroOp>,
    /// Estimated total cycles: per uop, the 2-cycle FETCH+WAIT of the
    /// sequencer plus the unit's busy cycles (doc §5.2, a model estimate
    /// — the harness measures the exact count).
    pub est_cycles: u64,
    /// The subroutine table: `[boot, ...program subroutines]`, contiguous
    /// and gapless over `uops` (verified by [`Schedule::verify`]).
    pub subroutines: Vec<ScheduledSubroutine>,
}

impl Schedule {
    /// Re-encode every uop and check the word round-trip, the field
    /// ranges, the per-kind bank validity, and the subroutine table:
    /// contiguous, non-overlapping, gapless coverage of the uop stream,
    /// boot (`SELF_TEST + HARVEST + HALT`) first, every segment HALT-
    /// terminated.
    pub fn verify(&self, cfg: &HwConfig) -> Result<()> {
        let uops = &self.uops;
        ensure!(!uops.is_empty(), "empty schedule");
        ensure!(
            !self.subroutines.is_empty(),
            "schedule has no subroutine table"
        );
        let boot = &self.subroutines[0];
        ensure!(
            boot.name == "boot" && boot.start_pc == 0 && boot.len == 3,
            "subroutine 0 must be the boot segment (boot@0 len 3), got `{}` @{} len {}",
            boot.name,
            boot.start_pc,
            boot.len
        );
        ensure!(
            matches!(uops[0].kind, UopKind::SelfTest)
                && matches!(uops[1].kind, UopKind::Harvest)
                && matches!(uops[2].kind, UopKind::Halt),
            "the boot segment must be SELF_TEST, HARVEST, HALT"
        );
        // The table covers the whole uop stream: contiguous, non-
        // overlapping, gapless, every segment ends in HALT.
        let mut next = 0u32;
        for (i, sub) in self.subroutines.iter().enumerate() {
            ensure!(
                sub.start_pc == next,
                "subroutine {i} (`{}`) starts at {pc} but the previous segment ends at {next}",
                sub.name,
                pc = sub.start_pc
            );
            ensure!(sub.len >= 1, "subroutine {i} (`{}`) is empty", sub.name);
            let end = sub.start_pc.checked_add(sub.len).ok_or_else(|| {
                anyhow::anyhow!("subroutine {i} (`{}`) overflows the pc space", sub.name)
            })?;
            ensure!(
                (end as usize) <= uops.len(),
                "subroutine {i} (`{}`) runs past the end of the uop stream",
                sub.name
            );
            ensure!(
                matches!(uops[(end - 1) as usize].kind, UopKind::Halt),
                "subroutine {i} (`{}`) does not end with HALT",
                sub.name
            );
            next = end;
        }
        ensure!(
            (next as usize) == uops.len(),
            "the subroutine table stops at {next}, but the uop stream has {} uops",
            uops.len()
        );
        for (i, u) in uops.iter().enumerate() {
            let back = MicroOp::from_words(u.to_words())?;
            ensure!(back == *u, "uop {i} does not round-trip through its words");
            // The per-frame stepping-exclude mask (flags[7:4]) is DMA-only.
            // VEC_POST kind-aliases bits [5:4] (the wide-strip mode bits +
            // FLAG_KV_MASK; `check_vec_mode` rejects bits [7:6]) and every
            // other non-DMA kind rejects the field here (compute carries
            // only the zero-acc bit, the rest carry no flags).
            match u.kind {
                UopKind::DmaLoad | UopKind::DmaStore | UopKind::VecPost => {}
                _ => ensure!(
                    u.flags & DMA_FRAME_MASK_BITS == 0,
                    "uop {i}: the DMA frame mask bits [7:4] are illegal on {:?} (flags = {})",
                    u.kind,
                    u.flags
                ),
            }
            let is_c = |b: u8| b == BANK_C0 || b == BANK_C1;
            let is_a = |b: u8| b == BANK_A0 || b == BANK_A1;
            match u.kind {
                UopKind::DmaLoad => {
                    ensure!(
                        is_a(u.dst) || is_c(u.dst) || u.dst < BANK_A0,
                        "uop {i}: DMA load dst must be a W/A/C bank"
                    );
                    // The source packing mode (flags[1:0]) is only legal on
                    // a W-bank load, and the packed source width must fit
                    // the array's weight width: the DMA unpacker sign-extends
                    // each element to `weight_bits`, so an Int4/Ternary
                    // stream loads into an Int8/Int4 array (the mixed-
                    // precision 2x/4x DMA bandwidth path), but a wider
                    // source would overflow the W slices.
                    if u.dst < BANK_A0 {
                        // A W load's flags: the frame mask [7:4] plus the
                        // source packing mode [1:0]; bits [3:2] reserved.
                        ensure!(
                            u.flags & 0x0c == 0,
                            "uop {i}: W-load flags bits [3:2] are reserved (flags = {})",
                            u.flags
                        );
                        let src_bits = dma_pack_bits(u.flags & !DMA_FRAME_MASK_BITS)?;
                        ensure!(
                            src_bits <= cfg.precision.weight_bits(),
                            "uop {i}: W-load source packing {src_bits}-bit exceeds the \
                             array weight width {}",
                            cfg.precision.weight_bits()
                        );
                    } else {
                        ensure!(
                            u.flags & !DMA_FRAME_MASK_BITS == 0,
                            "uop {i}: only W loads carry a packing mode; A/C loads carry at \
                             most the DMA frame mask (flags = {})",
                            u.flags
                        );
                    }
                    if is_c(u.dst) {
                        // C loads are word-width-limited (the C bank holds
                        // pe_cols words per row).
                        ensure!(
                            u32::from(u.n_off) <= cfg.pe_cols,
                            "uop {i}: C-load width {} exceeds pe_cols={}",
                            u.n_off,
                            cfg.pe_cols
                        );
                    }
                    ensure!(u.m_off >= 1, "uop {i}: zero-row DMA transfer");
                    // Tenant co-location: the transfer lands at bank rows
                    // [row_off, row_off + rows) (doc §5.2).
                    let (off, depth) = if is_a(u.dst) {
                        (u32::from(u.row_off_a), cfg.a_slice_depth())
                    } else if is_c(u.dst) {
                        (u32::from(u.row_off_c), cfg.c_slice_depth())
                    } else {
                        (u32::from(u.row_off_w), cfg.w_slice_depth())
                    };
                    ensure!(
                        off + u32::from(u.m_off) <= depth,
                        "uop {i}: DMA row range [{off}, {}) exceeds the bank depth {depth}",
                        off + u32::from(u.m_off)
                    );
                }
                UopKind::DmaStore => {
                    ensure!(is_a(u.src) || is_c(u.src), "uop {i}: only A/C stores exist");
                    ensure!(
                        u.flags & !(FLAG_KV_POS | FLAG_EXT_STEP_AUX | DMA_FRAME_MASK_BITS) == 0,
                        "uop {i}: stores carry only the FLAG_KV_POS / FLAG_EXT_STEP_AUX flags \
                         and the DMA frame mask (flags = {})",
                        u.flags
                    );
                    ensure!(u.m_off >= 1, "uop {i}: zero-row DMA transfer");
                    let (off, depth) = if is_a(u.src) {
                        (u32::from(u.row_off_a), cfg.a_slice_depth())
                    } else {
                        (u32::from(u.row_off_c), cfg.c_slice_depth())
                    };
                    ensure!(
                        off + u32::from(u.m_off) <= depth,
                        "uop {i}: DMA row range [{off}, {}) exceeds the bank depth {depth}",
                        off + u32::from(u.m_off)
                    );
                }
                UopKind::ComputeTile => {
                    ensure!(is_c(u.dst), "uop {i}: compute dst must be a C bank");
                    ensure!(
                        u32::from(u.n_t) <= cfg.pe_cols
                            && u32::from(u.k_t) <= cfg.pe_rows
                            && u32::from(u.m_t) <= cfg.pe_rows,
                        "uop {i}: tile (m={}, n={}, k={}) exceeds the bank geometry",
                        u.m_t,
                        u.n_t,
                        u.k_t
                    );
                    // The C drain reads/writes rows [row_off_c, row_off_c + m_t).
                    let c_off = u32::from(u.row_off_c);
                    ensure!(
                        c_off + u32::from(u.m_t) <= cfg.c_slice_depth(),
                        "uop {i}: C drain row range [{c_off}, {}) exceeds the C depth {}",
                        c_off + u32::from(u.m_t),
                        cfg.c_slice_depth()
                    );
                }
                UopKind::VecPost => {
                    check_vec_mode(i, u)?;
                    // Tenant co-location: the pipe sweeps rows [row_off,
                    // row_off + m) in each bank it touches (doc §5.2). RoPE
                    // forces its row offsets to 0 at decode.
                    let m = u32::from(u.m_off);
                    if is_a(u.dst) {
                        let a_off = u32::from(u.row_off_a);
                        ensure!(
                            a_off + m <= cfg.a_slice_depth(),
                            "uop {i}: A dst row range [{a_off}, {}) exceeds the A depth {}",
                            a_off + m,
                            cfg.a_slice_depth()
                        );
                    }
                    if matches!(u.vec_kind()?, VecKind::Add | VecKind::Sub | VecKind::Extend)
                        && is_a(u.src)
                    {
                        let a_off = u32::from(u.row_off_asrc);
                        ensure!(
                            a_off + m <= cfg.a_slice_depth(),
                            "uop {i}: A src row range [{a_off}, {}) exceeds the A depth {}",
                            a_off + m,
                            cfg.a_slice_depth()
                        );
                    }
                    if is_c(u.dst) || is_c(u.src) {
                        // A Transpose writes `n` rows to the dst C bank.
                        let m = if matches!(u.vec_kind()?, VecKind::Transpose) {
                            m.max(u32::from(u.n_off))
                        } else {
                            m
                        };
                        let c_off = u32::from(u.row_off_c);
                        ensure!(
                            c_off + m <= cfg.c_slice_depth(),
                            "uop {i}: C row range [{c_off}, {}) exceeds the C depth {}",
                            c_off + m,
                            cfg.c_slice_depth()
                        );
                    }
                    match u.vec_kind()? {
                        VecKind::ScaleShift | VecKind::Softmax => {
                            ensure!(
                                is_c(u.src) && is_a(u.dst),
                                "uop {i}: {:?} reads a C bank and writes an A bank",
                                u.vec_kind()?
                            );
                        }
                        // The flash ops read their score/O_acc row from the
                        // src C bank and write P8/o8 to the dst A bank (the
                        // FlashSoftmax O_acc rescale is an in-place RMW on
                        // the opposite C bank, not visible in src/dst).
                        VecKind::FlashSoftmax | VecKind::FlashNormalize => {
                            ensure!(
                                is_c(u.src) && is_a(u.dst),
                                "uop {i}: {:?} reads a C bank and writes an A bank",
                                u.vec_kind()?
                            );
                        }
                        VecKind::Silu | VecKind::RmsNorm | VecKind::L2Norm => {
                            ensure!(
                                is_c(u.src) && is_c(u.dst),
                                "uop {i}: {:?} is a C-bank operation",
                                u.vec_kind()?
                            );
                        }
                        VecKind::Extend => {
                            ensure!(
                                is_a(u.src) && is_c(u.dst),
                                "uop {i}: Extend reads an A bank and writes a C bank"
                            );
                        }
                        VecKind::Transpose => {
                            ensure!(
                                is_c(u.src) && is_c(u.dst) && u.src != u.dst,
                                "uop {i}: Transpose needs two disjoint C banks"
                            );
                        }
                        VecKind::SwiGLU => {
                            ensure!(
                                is_c(u.src) && is_a(u.dst),
                                "uop {i}: SwiGLU reads the gate from C and the up from A"
                            );
                        }
                        VecKind::Relu2 => {
                            ensure!(
                                is_c(u.src) && is_c(u.dst) && u.src == u.dst,
                                "uop {i}: Relu2 is in place on one C bank"
                            );
                        }
                        VecKind::RoPE => {
                            ensure!(
                                is_a(u.src) && is_a(u.dst) && u.src == u.dst,
                                "uop {i}: RoPE is in place on one A bank"
                            );
                        }
                        VecKind::Add | VecKind::Sub => {
                            ensure!(
                                is_a(u.src) && is_a(u.dst) && u.src != u.dst,
                                "uop {i}: {:?} reads two distinct A banks and writes the dst",
                                u.vec_kind()?
                            );
                        }
                        VecKind::Scale => {
                            ensure!(
                                is_c(u.src) && is_c(u.dst) && u.src == u.dst,
                                "uop {i}: Scale is in place on one C bank"
                            );
                        }
                        VecKind::Conv1D => {
                            ensure!(
                                is_c(u.src) && is_c(u.dst),
                                "uop {i}: Conv1D reads x from a C bank and writes y to a \
                                 C bank (in place when src == dst)"
                            );
                            // The K weight rows read the mirrored A bank at
                            // `row_off_c + v_ch` (v_ch in 0..K): the range
                            // must fit the A slice.
                            let c_off = u32::from(u.row_off_c);
                            ensure!(
                                c_off + u32::from(u.shift) <= cfg.a_slice_depth(),
                                "uop {i}: Conv1D weight rows [{c_off}, {}) exceed the A \
                                 depth {}",
                                c_off + u32::from(u.shift),
                                cfg.a_slice_depth()
                            );
                            ensure!(
                                u.shift >= 1 && u.shift <= 4,
                                "uop {i}: Conv1D taps K={} must be in 1..=4",
                                u.shift
                            );
                        }
                    }
                }
                UopKind::LoopBegin => {
                    ensure!(u.len >= 1, "uop {i}: loop trip count must be >= 1");
                }
                UopKind::LoopEnd
                | UopKind::SelfTest
                | UopKind::Harvest
                | UopKind::Nop
                | UopKind::Halt => {}
            }
        }
        verify_loop_structure(uops)?;
        Ok(())
    }
}

/// Verify the hardware-loop structure of a uop list: `LOOP_BEGIN`/`LOOP_END`
/// are balanced and nested (depth <= `LOOP_DEPTH`), every `LOOP_BEGIN` has a
/// trip count >= 1, and no `HALT` sits inside a loop body (a back-jump over
/// a HALT would never fire).
fn verify_loop_structure(uops: &[MicroOp]) -> Result<()> {
    let mut depth: u32 = 0;
    for (i, u) in uops.iter().enumerate() {
        match u.kind {
            UopKind::LoopBegin => {
                ensure!(u.len >= 1, "uop {i}: loop trip count must be >= 1");
                depth += 1;
                ensure!(
                    depth <= sdac_ir::microcode::LOOP_DEPTH,
                    "uop {i}: loop nesting depth {depth} exceeds {}",
                    sdac_ir::microcode::LOOP_DEPTH
                );
            }
            UopKind::LoopEnd => {
                ensure!(depth >= 1, "uop {i}: LOOP_END with no open loop");
                depth -= 1;
            }
            UopKind::Halt => {
                ensure!(depth == 0, "uop {i}: HALT inside a loop body");
            }
            _ => {}
        }
    }
    ensure!(
        depth == 0,
        "unbalanced loop frames: {} open at end of program",
        depth
    );
    Ok(())
}

/// Validate a `VEC_POST` uop's wide-strip mode flag: it must be `0` (legacy)
/// or exactly one of the `VEC_FLAG_*` modes, and a non-zero mode is only
/// legal on `RmsNorm`/`L2Norm`/`Softmax` (the multi-strip row protocol) or
/// `FlashSoftmax` (the per-query-tile row-state clear: the flash ops
/// themselves launch with `flags == 0`).
fn check_vec_mode(i: usize, u: &MicroOp) -> Result<()> {
    if u.flags == 0 {
        return Ok(());
    }
    let kind = u.vec_kind()?;
    let is_row_op = matches!(
        kind,
        VecKind::RmsNorm | VecKind::L2Norm | VecKind::Softmax | VecKind::FlashSoftmax
    );
    // FLAG_KV_MASK (bit 5) is the decode KV bound: it ORs with the
    // row-protocol mode bits (bits 0-4) on Softmax/FlashSoftmax only — the
    // pipe applies the column mask independently of the mode step. A lone
    // FLAG_KV_MASK (mode 0: the single-block decode softmax) is valid too.
    let (mode, kv_mask) = (u.flags & !FLAG_KV_MASK, u.flags & FLAG_KV_MASK != 0);
    let valid = mode == 0
        || matches!(
            mode,
            VEC_FLAG_RESET | VEC_FLAG_ACCUM | VEC_FLAG_ACCUM_SE | VEC_FLAG_COMPUTE | VEC_FLAG_APPLY
        );
    ensure!(valid, "uop {i}: invalid VEC_POST mode flag {:#x}", u.flags);
    if kv_mask {
        ensure!(
            matches!(kind, VecKind::Softmax | VecKind::FlashSoftmax),
            "uop {i}: FLAG_KV_MASK is only legal on Softmax/FlashSoftmax (got {kind:?})"
        );
    }
    ensure!(
        is_row_op,
        "uop {i}: VEC_POST mode {:#x} is only legal on RmsNorm/L2Norm/Softmax/FlashSoftmax",
        u.flags
    );
    Ok(())
}

/// Bank-occupancy state: a bank holds a list of tenants in disjoint row
/// ranges (doc §5.2 co-location). A banks may hold several live A tenants
/// (e.g. a residual slot co-located above a matmul A-operand); C and W banks
/// hold a single tenant at row 0 by construction (a live C region is
/// single-tile; W blocks are re-loaded per matmul).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Tenant {
    /// An A8 tensor region in an A bank. `full` = the whole region
    /// (rows 0..m-1) is resident; false = one sub-tile at bank (0,0) of a
    /// multi-tile load. `row_off`/`rows` = the tenant's bank row range
    /// (`row_off` is 0 for a matmul A-operand, which the array reads at
    /// bank row 0).
    A {
        t: u32,
        full: bool,
        row_off: u32,
        rows: u32,
    },
    /// A C tensor region in a C bank (always the whole region: a live C
    /// region is single-tile by construction). `row_off` is the drain's C
    /// row base (0 for a plain matmul output); `rows` = the M rows the
    /// drain sweeps (the verify bound).
    C { t: u32, row_off: u32, rows: u32 },
    /// A W block in a W bank: `t` a W tensor (or an A8 tensor for the
    /// A->W re-pack), `off` the head-block offset (W tensors only),
    /// `row_off` the W bank row base (0 for a plain weight load); `rows` =
    /// the K rows of the loaded block (the verify bound).
    W {
        t: u32,
        off: u32,
        row_off: u32,
        rows: u32,
    },
}

impl Tenant {
    /// The bank rows the tenant occupies (its row-range extent).
    fn extent(&self) -> u32 {
        match self {
            Tenant::A { rows, .. } | Tenant::C { rows, .. } | Tenant::W { rows, .. } => *rows,
        }
    }
    /// The tenant's bank row base.
    fn row_off(&self) -> u32 {
        match self {
            Tenant::A { row_off, .. } | Tenant::C { row_off, .. } | Tenant::W { row_off, .. } => {
                *row_off
            }
        }
    }
    /// The tenant's tensor id.
    fn tensor(&self) -> u32 {
        match self {
            Tenant::A { t, .. } | Tenant::C { t, .. } | Tenant::W { t, .. } => *t,
        }
    }
}

/// A rectangular sub-tile of an off-chip region: rows `row..row+rows` ×
/// cols `col..col+cols` (exact last tile, no padding).
#[derive(Debug, Clone, Copy)]
struct SubTile {
    row: u32,
    rows: u32,
    col: u32,
    cols: u32,
}

/// A uop body under construction, tracking each DMA's per-iteration byte
/// delta so the caller can decide whether to wrap the body in a hardware
/// loop (`LOOP_BEGIN`/`LOOP_END`). The hardware advances the `ext_addr` of
/// every DMA launched inside a frame by `iter · delta` per frame, so a body
/// can be rolled only when every DMA in it steps by the *same* byte delta
/// per iteration (the loop's `delta`).
#[derive(Debug, Clone, Default)]
struct Body {
    uops: Vec<MicroOp>,
    /// Per-DMA frame-stepping records `(hardware frame, per-iteration
    /// byte step)`, in emission order. A body DMA on a stream tensor
    /// rides every frame whose level streams that tensor (step =
    /// `row_advance · stride`); the frame deltas are the per-frame
    /// common steps ([`frame_delta`]).
    rides: Vec<(u32, u32)>,
}

impl Body {
    fn new() -> Self {
        Body {
            uops: Vec::new(),
            rides: Vec::new(),
        }
    }

    fn vec(&mut self, op: MicroOp) {
        self.uops.push(op);
    }

    /// A body DMA with its per-frame stepping-exclude mask and the
    /// `(frame, step)` records of the frames it rides (the frame deltas'
    /// uniformity inputs).
    fn dma(&mut self, op: MicroOp, mask: u8, rides: Vec<(u32, u32)>) {
        self.uops.push(op.with_frame_mask(mask));
        self.rides.extend(rides);
    }

    /// A uop-level loop probe DMA (the wide-strip per-row loops): the
    /// per-row body rolls into a hardware loop only when every probe DMA
    /// steps by the same byte delta ([`Body::uniform_step`]). These loops
    /// are top-level — strip-scheduled kinds stay out of `PrimOp::Loop`
    /// frames — so the DMA carries no frame mask.
    fn dma_uop(&mut self, op: MicroOp, delta: u32) {
        self.uops.push(op);
        self.rides.push((0, delta));
    }

    /// Every probe DMA steps by the same byte delta (and there is at
    /// least one).
    fn uniform_step(&self) -> bool {
        !self.rides.is_empty() && self.rides.windows(2).all(|w| w[0].1 == w[1].1)
    }
}

/// One loop level's frame context (the recursion's frame stack, outermost
/// first): whether the level pushed a hardware frame, and its stream
/// table.
#[derive(Clone, Copy)]
struct FrameCtx<'a> {
    /// The hardware frame index the level pushed (`None`: `count == 1` —
    /// the body runs once at the iteration-0 addresses, no frame; the
    /// level's `row_advance` contributes nothing since only `t = 0`
    /// runs).
    frame: Option<u32>,
    /// The level's streams (tensor -> `row_advance`).
    streams: &'a [StreamSpec],
    /// The level's `weight_off_step` (0 = iteration-invariant B block):
    /// a body matmul's W-domain B W-loads ride the innermost non-zero
    /// level's frame, stepping by the region's block pitch per iteration
    /// ([`classify_w_load`]).
    weight_off_step: u32,
}

/// Classify one body DMA on stream tensor `t` (region row pitch
/// `stride`) against the frame stack: the per-frame stepping-exclude
/// mask (a DMA rides frame f iff its tensor is a stream of f's level —
/// the hardware's `Σ iter_f · delta_f` over the non-excluded active
/// frames must reproduce the golden's base-threaded address offset) and
/// the `(frame, step)` records of the frames it rides. The per-iteration
/// byte step is the stream's `row_advance · stride + col_advance` (a
/// column stream — the RoPE head loop's per-head column blocks — steps
/// by `col_advance` within the region rows).
///
/// A DMA whose tensor rides no pushed frame is iteration-invariant:
/// [`DMA_FRAME_STEP_NONE`](sdac_ir::microcode::DMA_FRAME_STEP_NONE) when
/// frames are active (its address must never advance), the default `0`
/// otherwise (no frames — bit-identical to the pre-mask encoding).
/// Frame indices above the active depth are never set: an inactive frame
/// holds `iter = 0`, so its term vanishes whatever its mask bit says —
/// leaving the bits clear keeps the pre-existing single-level schedules
/// bit-identical.
fn classify_dma(frames: &[FrameCtx], t: u32, stride: u32) -> (u8, Vec<(u32, u32)>) {
    let mut mask = 0u8;
    let mut rides = Vec::new();
    let mut n_active = 0u32;
    for f in frames {
        if let Some(fi) = f.frame {
            n_active = fi + 1;
            match f.streams.iter().find(|s| s.tensor == t) {
                Some(s) => rides.push((fi, s.row_advance * stride + s.col_advance)),
                None => mask |= 1 << fi,
            }
        }
    }
    if rides.is_empty() {
        if n_active > 0 {
            // Iteration-invariant: exclude every active frame (the
            // unshifted 0b1111 — `with_frame_mask` shifts it into the
            // `DMA_FRAME_STEP_NONE` flag field).
            return (0xf, rides);
        }
        // No frames anywhere: the default mask keeps the encoding
        // bit-identical to the pre-mask schedules.
        return (0, rides);
    }
    (mask, rides)
}

/// Classify one body W-load (a W-domain B block) against the frame stack:
/// the W-load rides the innermost enclosing level whose `weight_off_step`
/// is non-zero — its block steps by `(weight_off_step / off_step) · pitch`
/// bytes per iteration (one block step for a pure progression; the plan
/// sizes `off_step` so it divides the step) — and excludes every other
/// active frame (the block is iteration-invariant within them). The frame's
/// uniformity ([`frame_delta`]) then forces the W-load's step to equal the
/// streams' step: the lowering packs the loop's streams at the region's
/// block pitch (the plan's per-frame canonical pitch, M3).
///
/// A matmul under no stepping level — or under a count == 1 one (no frame
/// pushed), or over a dense region (which ignores `b_off`) — is
/// iteration-invariant like [`classify_dma`]'s unstreamed tensor: every
/// active frame excluded (`DMA_FRAME_STEP_NONE`) when frames are active,
/// the default `0` otherwise.
fn classify_w_load(frames: &[FrameCtx], region: &Region) -> Result<(u8, Vec<(u32, u32)>)> {
    // The stepping levels with a pushed frame (plan Phase 6a — the looped
    // attention's Q projection sits two levels under the group frame): the
    // W-load rides EVERY active `weight_off_step != 0` frame — each level's
    // iterations advance the block index by `wos/off_step` blocks, and the
    // frame's delta is that many block pitches per iteration. A `wos == 0`
    // level's iterations do not advance the weight blocks — that frame is
    // excluded.
    let mut stepping: Vec<(u32, u32)> = Vec::new(); // (frame, weight_off_step)
    let mut n_active = 0u32;
    for f in frames {
        if let Some(fi) = f.frame {
            n_active = fi + 1;
            if f.weight_off_step != 0 {
                stepping.push((fi, f.weight_off_step));
            }
        }
    }
    let mut mask = 0u8;
    for f in frames {
        if let Some(fj) = f.frame {
            if !stepping.iter().any(|(fi, _)| *fi == fj) {
                mask |= 1 << fj;
            }
        }
    }
    if stepping.is_empty() {
        if n_active > 0 {
            return Ok((0xf, Vec::new()));
        }
        return Ok((0, Vec::new()));
    }
    let RegionLayout::HeadSliced { off_step, .. } = region.layout else {
        // A dense region ignores b_off: the block is iteration-invariant
        // (the golden's dense read agrees). Unreachable for a stepping
        // consumer — the plan pitches its tensor's region.
        return Ok((0xf, Vec::new()));
    };
    let mut rides = Vec::new();
    for &(fi, wos) in &stepping {
        ensure!(
            off_step > 0 && wos % off_step == 0,
            "the body weight block step {wos} is not a multiple of the region's \
             block offset step {off_step} — the W-load cannot step the blocks \
             uniformly"
        );
        rides.push((fi, (wos / off_step) * region.block_pitch()));
    }
    Ok((mask, rides))
}

/// The per-iteration byte delta of hardware frame `frame`: the common
/// step of every body DMA riding it ([`classify_dma`]'s records). A frame
/// no DMA rides gets delta 0 (the term is unused); mixed steps bail — the
/// lowering must give the riders one pitch (the plan's per-frame
/// canonical-pitch rule).
fn frame_delta(rides: &[(u32, u32)], frame: u32) -> Result<u32> {
    let steps: Vec<u32> = rides
        .iter()
        .filter(|(f, _)| *f == frame)
        .map(|&(_, s)| s)
        .collect();
    let uniform = steps.windows(2).all(|w| w[0] == w[1]);
    ensure!(
        uniform,
        "the loop frame's DMAs do not step by one uniform per-iteration byte \
         delta (frame {frame} steps: {steps:?}) — the body cannot be rolled \
         into a hardware loop frame"
    );
    Ok(steps.first().copied().unwrap_or(0))
}

/// Whether tensor `t` is referenced by any op at or after top-level index
/// `i`, recursing into loop bodies (plan Phase 5d-4's dead-tenant
/// cleanup): `last_use` counts top-level references only, so a tensor
/// consumed by a loop body reads dead to it — the cleanup keys off this
/// stricter metric instead.
fn referenced_from(ops: &[PrimOp], i: usize, t: u32) -> bool {
    ops.iter().enumerate().any(|(j, op)| {
        if j < i {
            return false;
        }
        match op {
            PrimOp::MatMul(mm) => mm.a == t || mm.b == t || mm.c == t,
            PrimOp::Vec(v) => v.in1 == t || v.in2 == t || v.out == t,
            PrimOp::CacheWrite(cw) => cw.src == t || cw.dst == t,
            PrimOp::Loop { streams, body, .. } => {
                streams.iter().any(|s| s.tensor == t) || referenced_from(body, 0, t)
            }
        }
    })
}

/// The row-0 windows (in bank rows, `state.rows + state.cols`) that the
/// nested levels' state tensors need (plan Phase 5d-4): the enclosing
/// one-shots pre-clear them so the nested eviction A-stores — which emit
/// inside the enclosing frame's body and would re-issue per enclosing
/// iteration, storing bank data the frame has since clobbered — never fire
/// inside the frame: the tenants are staged + dropped once, before it. A
/// nested level is opaque to the state scan, so the walk recurses into
/// every nested body (the same [`loop_state_tensors`] the inner
/// [`Ctx::loop_body`] runs, so the windows match exactly).
fn nested_state_window(
    program: &Program,
    body: &[PrimOp],
    streams: &[StreamSpec],
    top_produced: &std::collections::HashSet<u32>,
    enclosing: &[u32],
) -> Result<u32> {
    let mut window = 0u32;
    let state = loop_state_tensors(program, body, streams, top_produced, enclosing)?;
    for &s in &state {
        let t = program.tensor(s)?;
        window = window.max(t.rows + t.cols);
    }
    // The nested levels' scans exclude this level's streams too (a stream of
    // an enclosing frame is frame-stepped real data, never zero state).
    let enclosing_here: Vec<u32> = enclosing
        .iter()
        .copied()
        .chain(streams.iter().map(|s| s.tensor))
        .collect();
    for b in body {
        if let PrimOp::Loop {
            streams: nested_streams,
            body: nested_body,
            ..
        } = b
        {
            window = window.max(nested_state_window(
                program,
                nested_body,
                nested_streams,
                top_produced,
                &enclosing_here,
            )?);
        }
    }
    Ok(window)
}

/// The loop's state tensors (doc §5.2): the A8, non-stream body reads that
/// are produced nowhere — not a top-level output (`top_produced`), and not
/// written by an EARLIER body op (body order — a tensor the body re-writes
/// in place, like the decayed state, still counts: its first use is the
/// read). Shared by the scheduler (the one-shot zero A-load of
/// [`Ctx::loop_body`]) and the golden (the per-enclosing-iteration reset of
/// a nested level's state, doc §5.1), so the two agree by construction.
///
/// A nested level is opaque: its tensors (streams, state, body
/// intermediates) are the inner level's concern — the inner scan runs on
/// the inner body.
///
/// `enclosing` lists the stream tensors of the ENCLOSING frames (plan
/// Phase 7b — the looped flash's packed `q8`): a stream of an enclosing
/// level is frame-stepped into this body by the enclosing levels' streams,
/// its region holding real (pre-loop-produced) data — never a zero-init
/// state. Excluding them keeps the packed `q8` a plain region read (the
/// golden's stream-base-threaded `body_view`) instead of a re-zeroed state
/// tensor.
pub(crate) fn loop_state_tensors(
    program: &Program,
    body: &[PrimOp],
    streams: &[StreamSpec],
    top_produced: &std::collections::HashSet<u32>,
    enclosing: &[u32],
) -> Result<Vec<u32>> {
    let is_stream = |t: u32| streams.iter().any(|s| s.tensor == t);
    let mut state: Vec<u32> = Vec::new();
    let mut written: Vec<u32> = Vec::new();
    for b in body {
        let a8_reads: Vec<u32> = match b {
            PrimOp::MatMul(mm) => vec![mm.a],
            PrimOp::Vec(v) => [v.in1, v.in2]
                .iter()
                .copied()
                .filter(|&t| t != NO_TENSOR)
                .filter(|&t| program.tensor(t).is_ok_and(|x| x.domain == Domain::A8))
                .collect(),
            // A nested level carries no A8 body reads here (its scan runs
            // on the inner body). A loop-body CacheWrite (Phase 6b) reads
            // its src from a BANK tenant - the emission's bank check is
            // the validation - so it carries no region read to zero-init.
            PrimOp::Loop { .. } | PrimOp::CacheWrite(_) => Vec::new(),
        };
        for &t in &a8_reads {
            if is_stream(t)
                || enclosing.contains(&t)
                || written.contains(&t)
                || state.contains(&t)
                || top_produced.contains(&t)
                || program.tensor(t)?.domain != Domain::A8
            {
                continue;
            }
            state.push(t);
        }
        if let PrimOp::Vec(v) = b {
            if !is_stream(v.out) {
                written.push(v.out);
            }
        }
    }
    Ok(state)
}

struct Ctx<'a> {
    program: &'a Program,
    /// The subroutine this context schedules (its ops, input, output).
    sub: &'a Subroutine,
    plan: &'a TensorPlan,
    cfg: &'a HwConfig,
    uops: Vec<MicroOp>,
    /// Per bank: the live tenants in disjoint row ranges (co-location). A
    /// banks may hold several; C/W banks hold one (row 0) by construction.
    banks: [Vec<Tenant>; 6],
    /// Per tensor: its off-chip region is staged (input/weight regions are
    /// staged by `golden::fill_ext` before the run; A/CSlot regions are
    /// staged by the scheduler's stores).
    ext_written: Vec<bool>,
    /// Per tensor: the last Program op index referencing it. A `Loop` op
    /// references its `streams` (the body's stream operands are the
    /// streams' last top-level use; the body-only tensors keep 0).
    last_use: Vec<usize>,
    /// Tensors that must stay bank-resident while the current `Loop` body
    /// emits (the zero-initialized state reads — an A-store of them mid-body
    /// would evict the live recurrence). Empty outside a loop.
    loop_live: Vec<u32>,
    /// The C-domain output is already staged off-chip by the op that
    /// produced it: a matmul stores per (m,n) tile, and a wide-strip
    /// RmsNorm stores per row strip (a full-region C-store would exceed the
    /// bank row width).
    output_c_stored: bool,
}

/// Schedule a program on a concrete configuration (doc §5.2).
///
/// The uop stream is `[boot, ...each subroutine]`: boot is the MBIST
/// self-test + harvest (HALT-terminated at pc 0, run once per process);
/// every `Program` subroutine follows as its own HALT-terminated segment,
/// entered via `Harness::start_at(start_pc, pos_offset)` without a reset.
/// Each subroutine schedules with a fresh bank context — the boot sweep
/// (and any prior subroutine) may have clobbered the banks, so everything
/// is load-before-read; only the off-chip staging state (`ext_written`)
/// carries across the boundary.
pub fn schedule(program: &Program, plan: &TensorPlan, cfg: &HwConfig) -> Result<Schedule> {
    ensure!(
        !program.subroutines.is_empty(),
        "program has no subroutines"
    );
    let mut uops: Vec<MicroOp> = Vec::new();
    let mut subroutines: Vec<ScheduledSubroutine> = Vec::new();
    let boot = [MicroOp::self_test(), MicroOp::harvest(), MicroOp::halt()];
    let boot_est = est_cycles(&boot, cfg);
    uops.extend_from_slice(&boot);
    subroutines.push(ScheduledSubroutine {
        name: "boot".into(),
        start_pc: 0,
        len: boot.len() as u32,
        est_cycles: boot_est,
    });
    // The off-chip staging state: weights are staged by `fill_ext` before
    // the run (carried across subroutine boundaries — they persist).
    let mut ext_written = vec![false; program.tensors.len()];
    for t in &program.tensors {
        if t.domain == Domain::W {
            ext_written[t.id as usize] = true;
        }
    }
    for sub in &program.subroutines {
        ensure!(!sub.ops.is_empty(), "subroutine `{}` has no ops", sub.name);
        let start_pc = uops.len() as u32;
        let mut s = Ctx::new(program, plan, cfg, sub, std::mem::take(&mut ext_written));
        for (i, op) in sub.ops.iter().enumerate() {
            match op {
                PrimOp::MatMul(mm) => s.matmul(i, mm)?,
                PrimOp::Vec(v) => s.vec(i, v)?,
                PrimOp::Loop { .. } => s.loop_op(i, op)?,
                PrimOp::CacheWrite(cw) => s.cache_write(i, cw)?,
            }
        }
        s.finalize()?;
        let est = est_cycles(&s.uops, cfg);
        let len = s.uops.len() as u32;
        uops.append(&mut s.uops);
        ext_written = s.ext_written;
        subroutines.push(ScheduledSubroutine {
            name: sub.name.clone(),
            start_pc,
            len,
            est_cycles: est,
        });
    }
    let est_cycles = est_cycles(&uops, cfg);
    let sched = Schedule {
        uops,
        est_cycles,
        subroutines,
    };
    sched.verify(cfg)?;
    Ok(sched)
}

impl<'a> Ctx<'a> {
    /// A fresh context for one subroutine: empty banks (nothing survives a
    /// HALT boundary — every bank read is load-before-read), `last_use`
    /// over the subroutine's own op indices, and the carried-over
    /// `ext_written` staging state (the subroutine's input is staged
    /// off-chip before entry, so it counts as written).
    fn new(
        program: &'a Program,
        plan: &'a TensorPlan,
        cfg: &'a HwConfig,
        sub: &'a Subroutine,
        mut ext_written: Vec<bool>,
    ) -> Self {
        let n = program.tensors.len();
        ext_written[sub.input as usize] = true;
        let mut last_use = vec![0usize; n];
        for (i, op) in sub.ops.iter().enumerate() {
            match op {
                PrimOp::MatMul(mm) => {
                    last_use[mm.a as usize] = i;
                    last_use[mm.b as usize] = i;
                    last_use[mm.c as usize] = i;
                }
                PrimOp::Vec(v) => {
                    last_use[v.in1 as usize] = i;
                    last_use[v.out as usize] = i;
                    if v.in2 != crate::program::NO_TENSOR {
                        last_use[v.in2 as usize] = i;
                    }
                }
                PrimOp::Loop { streams, .. } => {
                    for s in streams {
                        last_use[s.tensor as usize] = i;
                    }
                }
                PrimOp::CacheWrite(cw) => {
                    last_use[cw.src as usize] = i;
                    last_use[cw.dst as usize] = i;
                }
            }
        }
        Ctx {
            program,
            sub,
            plan,
            cfg,
            uops: Vec::new(),
            banks: Default::default(),
            ext_written,
            last_use,
            loop_live: Vec::new(),
            output_c_stored: false,
        }
    }

    // ---- bank row-range tenancy (co-location; doc §5.2) ----

    /// The bank's row depth (A: a_slice_depth, C: c_slice_depth, W:
    /// w_slice_depth).
    fn bank_depth(&self, bank: u8) -> u32 {
        match bank {
            BANK_A0 | BANK_A1 => self.cfg.a_slice_depth(),
            BANK_C0 | BANK_C1 => self.cfg.c_slice_depth(),
            _ => self.cfg.w_slice_depth(),
        }
    }

    /// The tenant of tensor `t` in `bank`, if resident.
    fn tenant_in(&self, bank: u8, t: u32) -> Option<Tenant> {
        self.banks[bank as usize]
            .iter()
            .find(|x| match x {
                Tenant::A { t: x, .. } | Tenant::C { t: x, .. } | Tenant::W { t: x, .. } => *x == t,
            })
            .copied()
    }

    /// Remove the tenant of tensor `t` from `bank` (no A-store: the caller
    /// has already staged it or it is dead/partial).
    fn drop_tenant(&mut self, bank: u8, t: u32) {
        self.banks[bank as usize].retain(|x| !matches!(x, Tenant::A { t: x, .. } | Tenant::C { t: x, .. } | Tenant::W { t: x, .. } if *x == t));
    }

    /// The free row ranges of an A bank (the gaps between tenant ranges),
    /// ascending. A bank with no tenants is one free range (0, depth).
    fn a_free_ranges(&self, bank: u8) -> Vec<(u32, u32)> {
        let depth = self.bank_depth(bank);
        let mut occ: Vec<(u32, u32)> = self.banks[bank as usize]
            .iter()
            .map(|t| (t.row_off(), t.extent()))
            .collect();
        occ.sort_unstable();
        let mut free = Vec::new();
        let mut cur = 0u32;
        for (off, rows) in occ {
            if off > cur {
                free.push((cur, off - cur));
            }
            cur = cur.max(off + rows);
        }
        if cur < depth {
            free.push((cur, depth - cur));
        }
        free
    }

    /// First-fit a `rows`-row A tenant into `bank`; the row base, or None.
    fn a_first_fit(&self, bank: u8, rows: u32) -> Option<u32> {
        self.a_free_ranges(bank)
            .into_iter()
            .find(|(_, len)| *len >= rows)
            .map(|(off, _)| off)
    }

    /// [`Self::a_first_fit`] restricted to row bases >= `low` (the tenant
    /// must clear the row-0 A-operand window `[0, low)`).
    fn a_first_fit_from(&self, bank: u8, rows: u32, low: u32) -> Option<u32> {
        self.a_free_ranges(bank)
            .into_iter()
            .find(|&(off, len)| off >= low && len >= rows)
            .map(|(off, _)| off)
    }

    /// The A bank of a stream-A body matmul (plan Phase 5d-3): the first A
    /// bank whose row-0 window `[0, rows)` is free — the in-frame A-load
    /// places the operand at row 0 with no eviction (a tenant evicted from
    /// inside the frame would re-issue its A-store every iteration). Shared
    /// by the body emission ([`Ctx::body_matmul`]) and the resident
    /// accumulator's pre-frame C-load (plan Phase 5d-4): the C-load emits
    /// LAST in the one-shot phase — after every A-bank mutation — so its
    /// prediction of the bank the body matmul will use is exact.
    fn stream_a_bank(&self, t: u32, rows: u32) -> Result<u8> {
        [BANK_A0, BANK_A1]
            .into_iter()
            .find(|&b| self.a_first_fit(b, rows) == Some(0))
            .ok_or_else(|| {
                let name = self
                    .program
                    .tensor(t)
                    .map(|x| x.name.clone())
                    .unwrap_or_else(|_| format!("tensor {t}"));
                anyhow!(
                    "no A bank can hold the stream A-load of `{}` at row 0 ({} rows) — \
                     the row-0 A-operand window is occupied",
                    name,
                    rows
                )
            })
    }

    /// Whether tensor `t` is referenced by a Program op after index `i`.
    fn alive(&self, t: u32, i: usize) -> bool {
        self.last_use[t as usize] > i
    }

    /// Whether tensor `t` is referenced by op `i` or any later op. Evictions
    /// happen DURING op `i`, whose remaining operands may still need the
    /// evicted tenant (e.g. the B re-pack A-stores and W-loads an A8 tensor
    /// that the matmul reads only after the A-operand is settled), so the
    /// current op's own use counts — unlike [`alive`], which is strictly after.
    ///
    /// The `last_use == i` case is "op `i` references `t`" for a non-loop op
    /// (`last_use` counts top-level references only, so `last_use[t] == i`
    /// means op `i`'s top-level operands include `t`). For a `Loop` op the
    /// top-level references are its STREAMS only — body-internal tensors
    /// (no top-level reference at all, `last_use` 0 by init) must not read
    /// as needed at a loop at index 0, or every nested eviction would
    /// A-store dead body data inside the frame instead of dropping it.
    fn needed_from(&self, t: u32, i: usize) -> bool {
        if self.loop_live.contains(&t) {
            return true;
        }
        let lu = self.last_use[t as usize];
        if lu > i {
            return true;
        }
        if lu < i {
            return false;
        }
        match &self.sub.ops[i] {
            PrimOp::Loop { streams, .. } => streams.iter().any(|s| s.tensor == t),
            _ => true,
        }
    }

    /// [`alive`] plus the loop-live state: a loop-live tenant must not be
    /// evicted while the body emits (it is the running recurrence — there
    /// is no off-chip copy to reload it from, and the frame's per-iteration
    /// address step would misaddress any such reload).
    fn loop_alive(&self, t: u32, i: usize) -> bool {
        self.alive(t, i) || self.loop_live.contains(&t)
    }

    fn bank_of_c(&self, t: u32) -> Option<u8> {
        [BANK_C0, BANK_C1].into_iter().find(|&b| {
            self.tenant_in(b, t)
                .is_some_and(|x| matches!(x, Tenant::C { .. }))
        })
    }

    /// The A bank holding tensor `t` (a full region preferred), if any.
    /// Returns (bank, full, row_off).
    fn bank_of_a(&self, t: u32) -> Option<(u8, bool, u32)> {
        let mut partial: Option<(u8, bool, u32)> = None;
        for b in [BANK_A0, BANK_A1] {
            if let Some(Tenant::A {
                t: x,
                full,
                row_off,
                ..
            }) = self.tenant_in(b, t)
            {
                if x == t {
                    if full {
                        return Some((b, true, row_off));
                    }
                    if partial.is_none() {
                        partial = Some((b, false, row_off));
                    }
                }
            }
        }
        partial
    }

    /// Clear an A bank, A-storing every live *full* tenant whose region is
    /// not staged yet (lazy A-store, doc §5.2). `needed_from` (not `alive`)
    /// because the current op's remaining operands may still read the tenant
    /// (B re-pack, non-direct A-load) after this eviction. A partial tenant's
    /// data is in the ext region by construction (tile A-loads only fire for
    /// staged regions), so it clears store-free.
    fn evict_a(&mut self, bank: u8, i: usize) -> Result<()> {
        let tens: Vec<Tenant> = self.banks[bank as usize].to_vec();
        for ten in tens {
            match ten {
                Tenant::A { t, .. } if self.loop_live.contains(&t) => bail!(
                    "bank {bank}: the loop-live state tensor `{}` (id {t}) cannot be \
                     evicted (it is the running recurrence)",
                    self.program.tensor(t)?.name
                ),
                Tenant::A {
                    t, full, row_off, ..
                } if self.needed_from(t, i) && full && !self.ext_written[t as usize] => {
                    self.a_store(t, bank, row_off)?;
                }
                Tenant::A { .. } => {}
                other => bail!("bank {bank} holds {other:?} during an A eviction"),
            }
        }
        self.banks[bank as usize].clear();
        Ok(())
    }

    /// Evict only the A tenants of `bank` whose row range overlaps
    /// `[off, off+rows)` (the matmul A-operand window at bank row 0),
    /// A-storing the live full ones. Co-located tenants above the window
    /// (e.g. a residual slot) stay resident.
    fn evict_a_range(&mut self, bank: u8, i: usize, off: u32, rows: u32) -> Result<()> {
        let hi = off + rows;
        let tens: Vec<Tenant> = self.banks[bank as usize].to_vec();
        for ten in tens {
            if let Tenant::A {
                t,
                full,
                row_off,
                rows: trows,
            } = ten
            {
                if row_off < hi && row_off + trows > off {
                    if self.loop_live.contains(&t) {
                        bail!(
                            "bank {bank}: the loop-live state tensor `{}` (id {t}) overlaps \
                             the eviction window [{off}, {hi})",
                            self.program.tensor(t)?.name
                        )
                    }
                    if self.needed_from(t, i) && full && !self.ext_written[t as usize] {
                        self.a_store(t, bank, row_off)?;
                    }
                    self.drop_tenant(bank, t);
                }
            }
        }
        Ok(())
    }

    /// Clear a C bank. A *live* C tenant cannot be evicted: there is no C
    /// load to stage it off-chip.
    fn evict_c(&mut self, bank: u8, i: usize) -> Result<()> {
        for ten in self.banks[bank as usize].iter().copied() {
            match ten {
                Tenant::C { t, .. } if self.alive(t, i) => {
                    bail!(
                        "C tensor `{}` (id {t}) is needed by later ops but its C bank is \
                         required — a live C region cannot be evicted (there is no C load)",
                        self.program.tensor(t)?.name
                    )
                }
                Tenant::C { .. } => {}
                other => bail!("bank {bank} holds {other:?} during a C eviction"),
            }
        }
        self.banks[bank as usize].clear();
        Ok(())
    }

    fn evict_w(&mut self, bank: u8) -> Result<()> {
        for ten in self.banks[bank as usize].iter().copied() {
            if !matches!(ten, Tenant::W { .. }) {
                bail!("bank {bank} holds {ten:?} during a W eviction");
            }
        }
        self.banks[bank as usize].clear();
        Ok(())
    }

    /// Emit an A-store of tensor `t`'s region from `bank`, reading the
    /// tenant's bank row range (`row_off`, `region.rows` rows). The store is
    /// width-limited to `region.cols` bytes per row (zero padding to the
    /// beat) with the region's beat-padded row pitch.
    fn a_store(&mut self, t: u32, bank: u8, row_off: u32) -> Result<()> {
        let region = self
            .plan
            .region(t)
            .ok_or_else(|| anyhow!("tensor {t} has no off-chip region for A-store"))?;
        ensure!(
            region.cols <= self.cfg.pe_rows,
            "tensor {t}: A-store row width {} exceeds pe_rows={} (one A slice \
             per column) — the A-store cannot write more than a bank row",
            region.cols,
            self.cfg.pe_rows
        );
        ensure!(
            row_off + region.rows <= self.cfg.a_slice_depth(),
            "tensor {t}: A-store row range [{row_off}, {}) exceeds the A slice depth {}",
            row_off + region.rows,
            self.cfg.a_slice_depth()
        );
        self.uops.push(
            MicroOp::dma_store_shape(
                bank,
                region.ext_addr,
                region.rows as u16,
                region.cols as u16,
                region.stride as u16,
            )
            .with_row_off_a(row_off as u16),
        );
        self.ext_written[t as usize] = true;
        Ok(())
    }

    /// Lower a [`CacheWrite`] (op `i`): a `DmaStore` of `cw.m` rows from
    /// `src`'s bank tenant into `dst`'s persistent region, flagged
    /// `FLAG_KV_POS` — at launch the sequencer shifts the store address by
    /// `pos_offset * stride`, so the rows land at cache row `pos_offset`
    /// (prefill at 0: rows `[0, m)`; decode step `t`: row `t`). The store
    /// is width-limited to the cache row width with the region's beat-padded
    /// row pitch, exactly like [`a_store`].
    fn cache_write(&mut self, i: usize, cw: &CacheWrite) -> Result<()> {
        let src_t = self.program.tensor(cw.src)?;
        let dst_t = self.program.tensor(cw.dst)?;
        ensure!(
            cw.iter_step == 0,
            "op {i}: CacheWrite iter_step > 0 is a loop-body op (the aux-step \
             store), not a top-level op"
        );
        ensure!(
            src_t.domain == Domain::A8 && dst_t.domain == Domain::A8,
            "op {i}: CacheWrite operands must be A8 (src `{}`, dst `{}`)",
            src_t.name,
            dst_t.name
        );
        // The dst is normally the persistent KV cache; the flash path's
        // packed tile slice stores (the unrolled K/V chain filling a
        // group's `ktr8`/`v8` stream region tile by tile, `kv_pos =
        // false`) target a scratch A8 region instead. The contract for a
        // non-persistent dst: every region row the loop's consumers read
        // is written before they read it (the chain completes before the
        // KV frame runs).
        ensure!(
            src_t.rows >= cw.m && cw.m >= 1,
            "op {i}: CacheWrite row count {} exceeds src `{}`'s {} rows",
            cw.m,
            src_t.name,
            src_t.rows
        );
        let dst_region = self.plan.region(cw.dst).ok_or_else(|| {
            anyhow!(
                "op {i}: persistent CacheWrite dst `{}` has no off-chip region",
                dst_t.name
            )
        })?;
        ensure!(
            matches!(dst_region.layout, RegionLayout::ASlot),
            "op {i}: CacheWrite dst `{}` region is not an A-store slot",
            dst_t.name
        );
        ensure!(
            src_t.cols == dst_region.cols,
            "op {i}: CacheWrite src `{}` ({} cols) != dst `{}` ({} cols)",
            src_t.name,
            src_t.cols,
            dst_t.name,
            dst_region.cols
        );
        ensure!(
            dst_region.cols <= self.cfg.pe_rows,
            "op {i}: CacheWrite row width {} exceeds pe_rows={} (one A slice per column)",
            dst_region.cols,
            self.cfg.pe_rows
        );
        // The stacked cache's static group window: the store targets rows
        // [row_off, row_off + m) of the region (the runtime FLAG_KV_POS
        // shift adds pos_offset on top — the golden bounds-checks the sum).
        ensure!(
            cw.row_off + cw.m <= dst_region.rows,
            "op {i}: CacheWrite rows [{}, {}) exceed dst `{}`'s {} rows",
            cw.row_off,
            cw.row_off + cw.m,
            dst_t.name,
            dst_region.rows
        );
        // The source must be bank-resident at the op (its producer — the
        // K/V quantize — left it there; nothing between them evicts it),
        // full-region: the store reads the tenant's bank rows directly.
        let (bank, full, row_off) = self.bank_of_a(cw.src).ok_or_else(|| {
            anyhow!(
                "op {i}: CacheWrite src `{}` is not in an A bank",
                src_t.name
            )
        })?;
        ensure!(
            full,
            "op {i}: CacheWrite src `{}` has only a partial region in bank {bank}; \
             the store would read stale bank rows",
            src_t.name
        );
        ensure!(
            row_off + cw.m <= self.cfg.a_slice_depth(),
            "op {i}: CacheWrite src row range [{row_off}, {}) exceeds the A slice depth {}",
            row_off + cw.m,
            self.cfg.a_slice_depth()
        );
        let mut u = MicroOp::dma_store_shape(
            bank,
            dst_region.ext_addr + cw.row_off * dst_region.stride,
            cw.m as u16,
            dst_region.cols as u16,
            dst_region.stride as u16,
        )
        .with_row_off_a(row_off as u16);
        if cw.kv_pos {
            u.flags = sdac_ir::microcode::FLAG_KV_POS;
        }
        self.uops.push(u);
        // The dst region is staged now (the cache rows written plus the
        // zero tail a_load_full reads); mark it written so a later
        // load-before-read check accepts the region.
        self.ext_written[cw.dst as usize] = true;
        Ok(())
    }

    /// Lower a loop-body [`CacheWrite`] (loop op `i`, body op `j`): the
    /// aux-step `DmaStore` of `cw.m` rows from `src`'s full bank tenant into
    /// `dst`'s stacked-cache region at the loop iteration's group window.
    ///
    /// The store rides the innermost active frame — the group loop whose
    /// iteration counter selects the cache window — with
    /// [`FLAG_EXT_STEP_AUX`](sdac_ir::microcode::FLAG_EXT_STEP_AUX): the
    /// sequencer steps its address by the uop's own `len` (the cache-group
    /// pitch, `iter_step * stride` bytes) per iteration instead of the
    /// frame's latched stream delta. Every other active frame is excluded
    /// (the stepping mask) — their iterations do not advance the cache
    /// window. The store records NO frame-stepping ride (its step is the
    /// uop's own `len`, uniform by construction), so the frame's delta
    /// uniformity check sees only the stream DMAs.
    ///
    /// With no active frame (a `count == 1` level and no enclosing frame —
    /// e.g. `kv_heads == 1`) the store is iteration-invariant: the plain
    /// `FLAG_KV_POS` encoding, bit-identical to the top-level write.
    ///
    /// Contract (with the golden's [`run_body_op`](crate::golden) arm): the
    /// `iter_step` advance rides the innermost FRAMED loop's iteration —
    /// the level whose `run_loop` drives this body. The lowering places
    /// body CacheWrites directly in the group loop's body, so the two agree
    /// by construction.
    fn body_cache_write(
        &mut self,
        i: usize,
        j: usize,
        cw: &CacheWrite,
        body: &mut Body,
        frames: &[FrameCtx],
    ) -> Result<()> {
        let src_t = self.program.tensor(cw.src)?;
        let dst_t = self.program.tensor(cw.dst)?;
        ensure!(
            src_t.domain == Domain::A8 && dst_t.domain == Domain::A8,
            "op {i}.{j}: CacheWrite operands must be A8 (src `{}`, dst `{}`)",
            src_t.name,
            dst_t.name
        );
        ensure!(
            dst_t.persistent,
            "op {i}.{j}: CacheWrite dst `{}` is not a persistent tensor",
            dst_t.name
        );
        ensure!(
            src_t.rows >= cw.m && cw.m >= 1,
            "op {i}.{j}: CacheWrite row count {} exceeds src `{}`'s {} rows",
            cw.m,
            src_t.name,
            src_t.rows
        );
        ensure!(
            cw.iter_step >= 1,
            "op {i}.{j}: a loop-body CacheWrite must carry iter_step >= 1 \
             (the cache-group pitch)"
        );
        let dst_region = self.plan.region(cw.dst).ok_or_else(|| {
            anyhow!(
                "op {i}.{j}: persistent CacheWrite dst `{}` has no off-chip region",
                dst_t.name
            )
        })?;
        ensure!(
            matches!(dst_region.layout, RegionLayout::ASlot),
            "op {i}.{j}: CacheWrite dst `{}` region is not an A-store slot",
            dst_t.name
        );
        ensure!(
            src_t.cols == dst_region.cols,
            "op {i}.{j}: CacheWrite src `{}` ({} cols) != dst `{}` ({} cols)",
            src_t.name,
            src_t.cols,
            dst_t.name,
            dst_region.cols
        );
        ensure!(
            dst_region.cols <= self.cfg.pe_rows,
            "op {i}.{j}: CacheWrite row width {} exceeds pe_rows={} (one A slice per column)",
            dst_region.cols,
            self.cfg.pe_rows
        );
        ensure!(
            cw.row_off + cw.m <= dst_region.rows,
            "op {i}.{j}: CacheWrite rows [{}, {}) exceed dst `{}`'s {} rows",
            cw.row_off,
            cw.row_off + cw.m,
            dst_t.name,
            dst_region.rows
        );
        // The source must be bank-resident at the op (the looped lowering's
        // k8/v8o one-shots: the quantize left a full tenant, nothing between
        // them evicts it) — the store reads the tenant's bank rows directly.
        let (bank, full, row_off) = self.bank_of_a(cw.src).ok_or_else(|| {
            anyhow!(
                "op {i}.{j}: CacheWrite src `{}` is not in an A bank",
                src_t.name
            )
        })?;
        ensure!(
            full,
            "op {i}.{j}: CacheWrite src `{}` has only a partial region in bank {bank}; \
             the store would read stale bank rows",
            src_t.name
        );
        ensure!(
            row_off + cw.m <= self.cfg.a_slice_depth(),
            "op {i}.{j}: CacheWrite src row range [{row_off}, {}) exceeds the A slice depth {}",
            row_off + cw.m,
            self.cfg.a_slice_depth()
        );
        // The frame mask: exclude every active frame except the innermost
        // (the group loop whose iteration counter steps the cache window).
        let innermost = frames.iter().rev().find_map(|f| f.frame);
        let mut mask = 0u8;
        for f in frames {
            if let Some(fi) = f.frame {
                if Some(fi) != innermost {
                    mask |= 1 << fi;
                }
            }
        }
        let mut u = MicroOp::dma_store_shape(
            bank,
            dst_region.ext_addr + cw.row_off * dst_region.stride,
            cw.m as u16,
            dst_region.cols as u16,
            dst_region.stride as u16,
        )
        .with_row_off_a(row_off as u16);
        if innermost.is_some() {
            // The aux-step store: the per-iteration byte step rides the uop's
            // `len` (the sequencer muxes it in for FLAG_EXT_STEP_AUX stores).
            u.flags = sdac_ir::microcode::FLAG_KV_POS | sdac_ir::microcode::FLAG_EXT_STEP_AUX;
            u.len = cw.iter_step * dst_region.stride;
        } else {
            // No frame to ride (a count == 1 level, no enclosing frame):
            // iteration-invariant, the plain top-level encoding.
            u.flags = sdac_ir::microcode::FLAG_KV_POS;
        }
        // `body.dma` applies the (unshifted) mask; the empty rides keep the
        // store out of the frame's delta uniformity check.
        body.dma(u, mask, Vec::new());
        self.ext_written[cw.dst as usize] = true;
        Ok(())
    }

    /// Ensure tensor `t`'s region is staged before an A-load / W re-pack
    /// load of it: A8 regions need the A-store; the dense input is staged
    /// from the start.
    fn ensure_a_staged(&mut self, t: u32, i: usize) -> Result<()> {
        let region = self
            .plan
            .region(t)
            .ok_or_else(|| anyhow!("A tensor {t} has no off-chip region"))?;
        if matches!(region.layout, RegionLayout::ASlot) && !self.ext_written[t as usize] {
            match self.bank_of_a(t) {
                Some((b, true, row_off)) => self.a_store(t, b, row_off)?,
                Some((b, false, _)) => bail!(
                    "op {i}: A8 tensor {t} has only a partial region in bank {b}; \
                     cannot A-store the full region"
                ),
                None => bail!("op {i}: A8 tensor {t} is not staged off-chip and not in a bank"),
            }
        }
        Ok(())
    }

    /// Load the full region of A8 tensor `t` into `bank` (region must be
    /// staged by the caller). The load reads the region's full row width
    /// (data + slot padding): the extra padding bytes land in bank slices
    /// the consumer never reads (its k/width is the data width, and A/W
    /// writes beyond the slice count are dropped). `ext_row_off` shifts the
    /// off-chip SOURCE window: the load starts at region row `ext_row_off`
    /// (the decode K cache's stacked group window — the compiler folds the
    /// row offset into the address, no new uop field); 0 reads from row 0.
    fn a_load_full(
        &mut self,
        t: u32,
        bank: u8,
        row_off: u32,
        rows: u32,
        ext_row_off: u32,
    ) -> Result<()> {
        let region = self
            .plan
            .region(t)
            .ok_or_else(|| anyhow!("A tensor {t} has no off-chip region"))?;
        ensure!(
            matches!(region.layout, RegionLayout::ASlot | RegionLayout::Dense),
            "A tensor {t}: region of tensor {} is not A-loadable",
            region.tensor
        );
        ensure!(
            row_off + rows <= self.cfg.a_slice_depth(),
            "A tensor {t}: full-region A-load of {rows} rows at row {row_off} exceeds the \
             A slice depth {}",
            self.cfg.a_slice_depth()
        );
        ensure!(
            ext_row_off + rows <= region.rows,
            "A tensor {t}: A-load window [{}, {}) exceeds the region's {} rows",
            ext_row_off,
            ext_row_off + rows,
            region.rows
        );
        self.uops.push(
            MicroOp::dma_load_shape(
                bank,
                region.ext_addr + ext_row_off * region.stride,
                rows as u16,
                region.stride as u16,
                region.stride as u16,
            )
            .with_row_off_a(row_off as u16),
        );
        Ok(())
    }

    /// Whether `bank` holds any live C tenant.
    fn c_bank_live(&self, bank: u8, i: usize) -> bool {
        self.banks[bank as usize]
            .iter()
            .any(|x| matches!(x, Tenant::C { t, .. } if self.alive(*t, i)))
    }

    /// Choose an A bank for a new row-0 A tenant: a completely free bank
    /// first, else the cheaper eviction (dead > staged/partial >
    /// live-unstaged, the worst tenant per bank). Row-0 by construction —
    /// the strip paths and the matmul A window cannot use an offset.
    fn choose_a_bank(&self, i: usize) -> Result<u8> {
        for b in [BANK_A0, BANK_A1] {
            if self.banks[b as usize].is_empty() {
                return Ok(b);
            }
        }
        let score = |b: u8| -> u8 {
            self.banks[b as usize]
                .iter()
                .map(|x| match x {
                    Tenant::A { t, full, .. } => {
                        if !self.loop_alive(*t, i) {
                            0
                        } else if !*full || self.ext_written[*t as usize] {
                            1
                        } else {
                            2
                        }
                    }
                    _ => 0,
                })
                .max()
                .unwrap_or(0)
        };
        Ok(if score(BANK_A0) <= score(BANK_A1) {
            BANK_A0
        } else {
            BANK_A1
        })
    }

    /// Place a new `rows`-row A tenant (co-location; doc §5.2). The tiers
    /// mirror the legacy `choose_a_bank` eviction preference exactly — so
    /// every pre-existing schedule is byte-identical — before the new
    /// co-location kicks in: (1) a completely free bank at row 0; (2) a
    /// bank whose tenants are ALL dead (the legacy score-0 class) — it
    /// must beat a merely staged bank, which is what keeps a live-staged
    /// tenant (e.g. the input) resident when a dead tenant can be dropped
    /// for free; (3) a store-free bank (every tenant already staged or
    /// partial — the legacy score-1 class), cleared at row 0; (4) first-fit
    /// in a free row range of an occupied bank (A0 before A1) — the new
    /// co-location; (5) evict the cheaper bank (the live-unstaged-full
    /// case, which costs an A-store) at row 0.
    fn place_a(&mut self, i: usize, rows: u32) -> Result<(u8, u32)> {
        for b in [BANK_A0, BANK_A1] {
            if self.banks[b as usize].is_empty() {
                return Ok((b, 0));
            }
        }
        for b in [BANK_A0, BANK_A1] {
            if self.banks[b as usize]
                .iter()
                .all(|x| matches!(x, Tenant::A { t, .. } if !self.loop_alive(*t, i)))
            {
                self.evict_a(b, i)?;
                return Ok((b, 0));
            }
        }
        // A bank is store-free when `evict_a` would A-store nothing in it.
        let store_free = |b: u8| {
            self.banks[b as usize].iter().all(|x| {
                !matches!(
                    x,
                    Tenant::A { t, full: true, .. }
                        if self.needed_from(*t, i) && !self.ext_written[*t as usize]
                )
            })
        };
        for b in [BANK_A0, BANK_A1] {
            if store_free(b) {
                self.evict_a(b, i)?;
                return Ok((b, 0));
            }
        }
        for b in [BANK_A0, BANK_A1] {
            if let Some(off) = self.a_first_fit(b, rows) {
                return Ok((b, off));
            }
        }
        let b = self.choose_a_bank(i)?;
        self.evict_a(b, i)?;
        Ok((b, 0))
    }

    /// Place a new A tenant and record it in the bank.
    fn place_a_tenant(&mut self, t: u32, i: usize, full: bool, rows: u32) -> Result<(u8, u32)> {
        let (b, off) = self.place_a(i, rows)?;
        self.banks[b as usize].push(Tenant::A {
            t,
            full,
            row_off: off,
            rows,
        });
        Ok((b, off))
    }

    /// Place an A tenant that must coexist with the row-0 A-operand window
    /// `[0, m_t)` (m_t <= pe_rows) that every matmul A-loads its operand
    /// into: the tenant goes at a first-fit row base >= `low`, evicting the
    /// tenants overlapping the target region first (the previous head's
    /// flash o8 — already A-stored, so the rows are reused, not stacked).
    ///
    /// The flash path's o8 tenant is exactly this case: the per-tile
    /// `FlashNormalize` uops write the head's (m, d_h) o8 rows into it across
    /// query tiles while the Q/S/O matmuls keep A-loading their operands at
    /// bank rows [0, m_t) — an o8 placed at row 0 would have its first query
    /// tile's rows overwritten by the next query tile's A-loads (and the
    /// head-boundary A-store would then capture the clobbered rows). Returns
    /// (bank, row base).
    fn place_a_windowed(&mut self, i: usize, rows: u32, low: u32) -> Result<(u8, u32)> {
        ensure!(
            low + rows <= self.cfg.a_slice_depth(),
            "no A bank can hold a {rows}-row tenant above the row-0 window \
             [{low}, {}): the A slice depth is {}",
            low,
            self.cfg.a_slice_depth()
        );
        for b in [BANK_A0, BANK_A1] {
            // Reuse the rows above the window: evict whatever sits there
            // (the previous head's o8 — A-stored if still needed).
            self.evict_a_range(b, i, low, rows)?;
            if let Some(off) = self.a_first_fit_from(b, rows, low) {
                return Ok((b, off));
            }
        }
        bail!(
            "no A bank can fit a {rows}-row tenant above the row-0 window [{low}, {})",
            self.cfg.a_slice_depth()
        )
    }

    /// Replace (or insert) the tenant of tensor `t` in `bank` at
    /// (`row_off`, `rows`).
    fn upsert_a_tenant(&mut self, bank: u8, t: u32, full: bool, row_off: u32, rows: u32) {
        self.drop_tenant(bank, t);
        self.banks[bank as usize].push(Tenant::A {
            t,
            full,
            row_off,
            rows,
        });
    }

    /// Choose a C bank for a new C tenant, avoiding `avoid` (Transpose
    /// disjointness). Live tenants block their bank.
    fn choose_c_bank(&self, i: usize, avoid: Option<u8>) -> Result<u8> {
        for b in [BANK_C0, BANK_C1] {
            if Some(b) == avoid {
                continue;
            }
            if !self.c_bank_live(b, i) {
                return Ok(b);
            }
        }
        bail!("no C bank for the vector output: both hold live regions")
    }

    /// Choose the compute pair for a matmul: an accumulating C tenant pins
    /// its pair; otherwise the pair where the A operand is already resident
    /// (no A-load, no staging of a possibly-dead region); else pair 0,
    /// else pair 1. Returns (A bank, W bank, C bank).
    fn choose_pair(
        &self,
        c: u32,
        i: usize,
        a: u32,
        m: u32,
        m_t: u32,
        k_tiles: u32,
    ) -> Result<(u8, u8, u8)> {
        let pair_of = |b: u8| match b {
            BANK_C1 => (BANK_A1, BANK_W1, BANK_C1),
            _ => (BANK_A0, BANK_W0, BANK_C0),
        };
        let occupied = |b: u8| self.c_bank_live(b, i);
        // A direct-use resident A region must sit at bank row 0 (the array
        // reads the A bank at row 0), be a single m-tile AND a single
        // k-tile: the tile reads the A bank at (0,0) slices 0..k_t-1.
        let direct_in = |ab: u8| {
            matches!(
                self.tenant_in(ab, a),
                Some(Tenant::A {
                    full: true,
                    row_off: 0,
                    ..
                })
            ) && m <= m_t
                && k_tiles == 1
        };
        if let Some(b) = self.bank_of_c(c) {
            if self.alive(c, i) {
                return Ok(pair_of(b));
            }
        }
        for (ab, cb) in [(BANK_A0, BANK_C0), (BANK_A1, BANK_C1)] {
            if direct_in(ab) && !occupied(cb) {
                return Ok(pair_of(cb));
            }
        }
        if !occupied(BANK_C0) {
            return Ok(pair_of(BANK_C0));
        }
        if !occupied(BANK_C1) {
            return Ok(pair_of(BANK_C1));
        }
        bail!("no compute pair: both C banks hold live regions")
    }

    // ---- ops -------------------------------------------------------------

    fn matmul(&mut self, i: usize, mm: &MatMul) -> Result<()> {
        let p = self.program;
        // `zero_acc` is a loop-body contract (doc §5.1): outside a frame
        // there are no iterations — the non-loop accumulation is driven by
        // the C tenant's residency, and a `false` here is a lowering bug.
        ensure!(
            mm.zero_acc,
            "op {i}: zero_acc = false is only meaningful inside a loop body \
             (a resident accumulator)"
        );
        let a_t = p.tensor(mm.a)?;
        let b_t = p.tensor(mm.b)?;
        ensure!(
            a_t.domain == Domain::A8,
            "op {i}: matmul A tensor must be A8 (lowering inserts the movement)"
        );
        ensure!(
            b_t.domain == Domain::W || b_t.domain == Domain::A8,
            "op {i}: matmul B tensor must be a weight or an A8 re-pack"
        );
        ensure!(
            p.tensor(mm.c)?.domain == Domain::C,
            "op {i}: matmul C tensor must be C-domain"
        );
        ensure!(
            mm.c_off == 0,
            "op {i}: the tile writes bank address (0,0); nonzero c_off is not expressible"
        );
        let t = matmul_tiles(mm.m, mm.n, mm.k, self.cfg)?;
        // A live C intermediate with no off-chip region (narrow, bank-only)
        // must stay a single m/n tile in its bank (nothing re-stages a tiled
        // one). A wide live C (CSlot region) may m/n-tile: the strips are
        // C-stored to the region and the strip-scheduled consumer C-loads
        // them back. k may always be tiled — the k-tiles accumulate in the
        // C bank for the whole (m, n) strip.
        if self.alive(mm.c, i) && (mm.m > t.m_t || mm.n > t.n_t) {
            ensure!(
                self.plan.region(mm.c).is_some(),
                "op {i}: matmul output `{}` is live and (m={}, n={}) exceeds the single \
                 m/n tile ({}x{}) — a bank-only live C region cannot be m/n-tiled \
                 (it has no off-chip region to stage the strips)",
                p.tensor(mm.c)?.name,
                mm.m,
                mm.n,
                t.m_t,
                t.n_t
            );
        }
        let (a_bank, w_bank, c_bank) = self.choose_pair(mm.c, i, mm.a, mm.m, t.m_t, t.k_tiles)?;

        // ---- A operand: direct use or per-sub-tile strided A-load ----
        let a_region = self
            .plan
            .region(mm.a)
            .ok_or_else(|| anyhow!("op {i}: A tensor {} has no off-chip region", mm.a))?;
        // `a_off` is the A region's ROW offset: the matmul reads region
        // rows [a_off, a_off + m) (the flash path's per-tile Q/K/V
        // projections read sub-row ranges of X; every other program
        // carries 0).
        ensure!(
            mm.a_off + mm.m <= a_region.rows,
            "op {i}: A region row range [{}, {}) of tensor {} exceeds the \
             region's {} rows",
            mm.a_off,
            mm.a_off + mm.m,
            mm.a,
            a_region.rows
        );
        // a_direct: the full A region is resident at bank (0,0) and there is a
        // single k-tile (the A bank holds all k rows); the A is then shared
        // across every n-tile with no reloads.
        // a_direct: the full A region is resident at bank row 0 (the array
        // reads rows 0..k_t-1) and there is a single k-tile (the A bank
        // holds all k rows); the A is then shared across every n-tile with
        // no reloads.
        let a_direct = self.tenant_in(a_bank, mm.a).is_some_and(|x| {
            matches!(
                x,
                Tenant::A {
                    full: true,
                    row_off: 0,
                    ..
                }
            )
        }) && mm.m <= t.m_t
            && t.k_tiles == 1
            // a_direct reads the A bank at rows 0..m — the region window
            // must start at row 0 (a row-windowed matmul must A-load).
            && mm.a_off == 0;
        if !a_direct {
            // Evict only the row-0 A window the A-loads overwrite
            // ([0, m_t)); co-located tenants above it (e.g. a residual
            // slot) stay resident (doc §5.2).
            self.evict_a_range(a_bank, i, 0, t.m_t)?;
            self.ensure_a_staged(mm.a, i)?;
        }

        // ---- W operand: evict once; re-pack needs the A-store first ----
        self.evict_w(w_bank)?;
        if b_t.domain != Domain::W {
            self.ensure_a_staged(mm.b, i)?;
            let region = self
                .plan
                .region(mm.b)
                .ok_or_else(|| anyhow!("op {i}: re-pack tensor {} has no region", mm.b))?;
            ensure!(
                matches!(region.layout, RegionLayout::ASlot),
                "op {i}: re-pack region of tensor {} is not an A-store slot",
                mm.b
            );
        }

        // ---- C output region: every CSlot region (the C-domain model
        //      output, or a wide C intermediate) is strip-stored per (m, n)
        //      tile; a bank-only live C intermediate is never stored. ----
        let c_region = self.plan.region(mm.c);

        // An accumulating pass (the C bank already holds this output's
        // tenant, e.g. the per-head Y matmuls) never zero-accumulates: every
        // k-tile adds on top of the resident sum. When the output is staged
        // (a CSlot region), the resident bank data is stale (the previous
        // producer C-stored its strips), so each strip is C-loaded back from
        // the region before computing onto it (doc §4.2/§5.2).
        let accum = self
            .tenant_in(c_bank, mm.c)
            .is_some_and(|x| matches!(x, Tenant::C { .. }));
        let c_accum = accum && c_region.is_some();

        // ---- 3D tile loop: for each (m_tile, n_tile) accumulate over the
        //      k-tiles in the C bank, then store the (m x n) strip. The C
        //      bank holds one (m_t x n_t) strip, so k is the inner loop and
        //      the A sub-tile is re-loaded per n-tile (and the W sub-tile per
        //      m-tile) — the price of a single C bank pair. ----
        for mt in 0..t.m_tiles {
            let m_off = mt * t.m_t;
            let m_rows = (mm.m - m_off).min(t.m_t);
            for nt in 0..t.n_tiles {
                let n_off = nt * t.n_t;
                let n_cols = (mm.n - n_off).min(t.n_t);
                // Accumulating into a staged output: C-load the running-sum
                // strip (the previous producer's C-stored value) into the C
                // bank at (0,0) before computing onto it.
                if c_accum {
                    self.c_load_sub(mm.c, c_bank, m_off, m_rows, n_off, n_cols)?;
                }
                for kt in 0..t.k_tiles {
                    let k_off = kt * t.k_t;
                    let k_rows = (mm.k - k_off).min(t.k_t);
                    if !a_direct {
                        // A-load (m_rows x k_rows) at (a_off + m_off, k_off),
                        // strided: `a_off` shifts the region row window (the
                        // flash per-tile projections; 0 elsewhere).
                        let addr = a_region.elem_off(self.cfg, mm.a_off + m_off, k_off);
                        self.uops.push(MicroOp::dma_load_shape(
                            a_bank,
                            addr,
                            m_rows as u16,
                            k_rows as u16,
                            a_region.stride as u16,
                        ));
                    }
                    // W-load (k_rows x n_cols) at (k_off, n_off), strided:
                    // the weight tensor's own packing for a W region, the
                    // Int8 byte stream for the A->W re-pack.
                    let w_precision = if b_t.domain == Domain::W {
                        mm.weight
                    } else {
                        Precision::Int8
                    };
                    self.w_load_sub(
                        w_bank,
                        mm.b,
                        mm.b_off,
                        SubTile {
                            row: k_off,
                            rows: k_rows,
                            col: n_off,
                            cols: n_cols,
                        },
                        w_precision,
                        i,
                    )?;
                    // compute (m_rows x n_cols x k_rows); zero-accumulate on
                    // the first k-tile of a fresh (m, n) strip only.
                    self.uops.push(MicroOp::compute(
                        c_bank,
                        !accum && kt == 0,
                        0,
                        0,
                        0,
                        m_rows as u8,
                        n_cols as u8,
                        k_rows as u16,
                    ));
                }
                // Store the (m_rows x n_cols) strip to its slot at
                // (m_off, n_off): width-limited, row pitch = region stride.
                if let Some(cr) = &c_region {
                    let addr = cr.elem_off(self.cfg, m_off, n_off);
                    self.uops.push(MicroOp::dma_store_shape(
                        c_bank,
                        addr,
                        m_rows as u16,
                        n_cols as u16,
                        cr.stride as u16,
                    ));
                    if mm.c == p.output() {
                        self.output_c_stored = true;
                    }
                }
            }
        }

        // ---- tenants ----
        // The matmul's A-loads / W-loads / C drain all work at bank row 0,
        // so the tenants they leave (or keep) sit at row 0; the W and C
        // banks hold a single tenant by construction. A direct-use A tenant
        // is unchanged (it was at row 0 by the a_direct check).
        if !a_direct {
            let m_rows_last = (mm.m - (t.m_tiles - 1) * t.m_t).min(t.m_t);
            // `full` = the whole A region sits at bank row 0: single m/k
            // tile, no row-window offset, and the matmul covers every
            // region row (the flash per-tile projections read sub-row
            // windows — never full).
            self.upsert_a_tenant(
                a_bank,
                mm.a,
                t.m_tiles == 1 && t.k_tiles == 1 && mm.a_off == 0 && mm.m == a_region.rows,
                0,
                m_rows_last,
            );
        }
        let k_rows_last = (mm.k - (t.k_tiles - 1) * t.k_t).min(t.k_t);
        self.banks[w_bank as usize].push(Tenant::W {
            t: mm.b,
            off: mm.b_off,
            row_off: 0,
            rows: k_rows_last,
        });
        // A live C tenant can only be this output's own (accumulating);
        // everything else in the C bank is dead and discarded.
        self.banks[c_bank as usize].retain(|x| matches!(x, Tenant::C { t, .. } if *t == mm.c));
        if self.tenant_in(c_bank, mm.c).is_none() {
            let m_rows_last = (mm.m - (t.m_tiles - 1) * t.m_t).min(t.m_t);
            self.banks[c_bank as usize].push(Tenant::C {
                t: mm.c,
                row_off: 0,
                rows: m_rows_last,
            });
        }
        Ok(())
    }

    // ---- loop (doc §5.2) ---------------------------------------------------

    /// The `PrimOp::Loop` arm (doc §5.2): a per-step recurrence over the
    /// `count` rows of the stream tensors, emitted as one hardware loop
    /// frame (`LOOP_BEGIN(count, delta)`/`LOOP_END`).
    ///
    /// The body class (each body op validated before anything emits):
    /// - `MatMul`: a single (m,n,k) tile with zero offsets, an A8 `a` that
    ///   is either a full bank tenant at row 0 (the state or a top-level
    ///   resident — a body A-load of a non-stream region cannot ride the
    ///   frame: its address would step per iteration) or a **stream**
    ///   (plan Phase 5d-3 — the GDN pass B `o8` read-back): the in-frame
    ///   A-load reads its `m` whole region rows (`k = cols`, beat-aligned
    ///   region: `cols == stride`) at bank row 0 of the compute pair; a
    ///   *stream* or **weight** `b` (a stream B is W-loaded per iteration from its
    ///   region row, the frame stepping it; a W-domain B from the block at
    ///   `block_addr(b_off)`, riding the stepping `weight_off_step` level's
    ///   frame at the region's block pitch — an A8 re-pack B would need an
    ///   in-frame A-load and bails), and a narrow body-only C (no two body
    ///   matmuls share a C: a fresh-C matmul zero-accumulates every
    ///   iteration; a resident accumulator (`zero_acc = false`, plan
    ///   Phase 5d-2) instead carries — its C tenant is pre-placed by the
    ///   level-0 one-shot zero C-load below and the compute's zero-acc
    ///   flag clears. The **wide-C RMW form** (plan Phase 7b-2 — the
    ///   looped flash's Loop B): a resident accumulator whose C is wide
    ///   (`n > pe_cols`) cannot pre-place a bank tenant — the body is the
    ///   per-(m, n)-tile strip pattern (C-load the running-sum strip,
    ///   RMW-add, C-store back; the top-level `c_accum` off-chip RMW, per
    ///   iteration) over the zero-staged CSlot region, with NO one-shot;
    ///   its A must be a stream and its B a W-domain weight, k single-tile,
    ///   level 0 only. A nested level or a multi-matmul body bails);
    /// - `Vec`: single-shot in-bank `ScaleShift` (C in -> A8 out; a stream
    ///   out is A-stored per iteration — one region row, or the whole-block
    ///   write-back (plan Phase 5d-3), `m` whole rows in one A-store; an
    ///   out that is already a bank tenant
    ///   is overwritten in place — the loop state's decay write-back),
    ///   `Add`/`Sub` (in1 a stream — its row is A-loaded co-located above
    ///   the src bank's live tenants — or a bank tenant read in place,
    ///   resident in2, in place; the two A banks must differ), `Extend`
    ///   (resident A8 -> C), `Scale` (in place on C). The strip-scheduled
    ///   vec kinds are unrollable only outside a frame (their per-row DMAs
    ///   do not share one delta).
    ///
    /// Emitted before the frame: the one-shot stream A-stores (a body-read
    /// stream's region becomes the canonical per-iteration source; a bank
    /// copy cannot advance with the frame) and the state zero A-loads
    /// (the unproduced body reads — the golden resolves them to zero and
    /// the off-chip fill leaves their regions zero).
    /// The resident accumulator (`zero_acc = false`, plan Phase 5d-2) adds
    /// a third one-shot: a pre-frame C-load zero-initializes its C tenant
    /// from the zero-staged CSlot region (the compute then carries across
    /// iterations; the golden's c_reset excludes it, doc §5.1) — except
    /// the wide-C RMW form (plan Phase 7b-2), whose strip C-loads read the
    /// zero staging per iteration instead (no one-shot).
    /// The body is emitted once with the iteration-0 addresses into a
    /// [`Body`]; for `count >= 2`
    /// every body DMA riding this level's frame must step by the same
    /// per-iteration byte delta (the frame's `delta`, [`frame_delta`]),
    /// else the loop is inexpressible (bail). For `count == 1` the body
    /// runs unframed (the iteration-0 addresses are exactly right).
    ///
    /// **Nesting** (plan Phase 3a/5d-1): a body `Loop` op frames
    /// recursively (`LOOP_BEGIN/END` per level, inner frames inside the
    /// enclosing body). Every body DMA's address stepping is classified
    /// against the frame stack ([`classify_dma`]): a DMA rides frame f iff
    /// its tensor is a stream of f's level, and the per-frame delta must be
    /// uniform across the frame's riders. A nested level's one-shots
    /// (stream staging A-stores, the state zero A-load) emit into the
    /// enclosing frame's body — they run per enclosing iteration, right
    /// before the nested frame, so a tenant produced by an enclosing body
    /// op is staged fresh every pass; they carry `DMA_FRAME_STEP_NONE` (a
    /// fixed-region address must not step with the enclosing frame, or the
    /// state zero A-load would re-zero a different region per iteration). A
    /// nested body's loop *state* re-zeros per enclosing iteration to match:
    /// the golden resets the nested state tensors to unproduced at every
    /// enclosing iteration, running the same scan ([`loop_state_tensors`]).
    ///
    /// Returns the body's frame-stepping records `(frame, step)` (this
    /// level's DMAs plus every nested level's — the enclosing frames'
    /// delta checks consume them).
    fn loop_body(
        &mut self,
        i: usize,
        op: &PrimOp,
        frames: &[FrameCtx],
        level: u32,
    ) -> Result<Vec<(u32, u32)>> {
        let PrimOp::Loop {
            count,
            streams,
            weight_off_step,
            body,
        } = op
        else {
            unreachable!("loop_op dispatch")
        };
        ensure!(*count >= 1, "op {i}: loop trip count must be >= 1");
        let is_stream = |t: u32| streams.iter().any(|s| s.tensor == t);
        // `weight_off_step` steps the body matmuls' W-domain B blocks (the
        // head loop's per-head weight slices): the W-loads ride the
        // stepping level's frame at the region's block pitch
        // ([`classify_w_load`]). A level with no W-domain body matmul
        // carries the knob inertly (the golden's `b_off_extra` only feeds
        // W-domain reads).
        // A stream advances by rows OR by columns, never both (the golden
        // view and the scheduler's stepping classification key off the
        // mode; `col_advance` is the RoPE head loop's per-head column
        // block step).
        for s in streams {
            ensure!(
                s.row_advance == 0 || s.col_advance == 0,
                "op {i}: stream tensor {} advances by rows and columns at once \
                 (row_advance = {}, col_advance = {}) — exactly one advance is \
                 non-zero",
                self.program.tensor(s.tensor)?.name,
                s.row_advance,
                s.col_advance
            );
        }
        // This level's hardware frame index = the pushed frames above it
        // (a count == 1 level pushes none); the mask/stepping classification
        // and the frame delta key off it. The hardware holds LOOP_DEPTH
        // frames (verify_loop_structure checks the emitted stream too).
        let frame_idx = frames.iter().filter(|f| f.frame.is_some()).count() as u32;
        ensure!(
            *count < 2 || frame_idx < sdac_ir::microcode::LOOP_DEPTH,
            "op {i}: loop nesting exceeds LOOP_DEPTH ({} frames: op {i} would \
             push frame {frame_idx}) — the unrolled lowering is the fallback",
            sdac_ir::microcode::LOOP_DEPTH
        );
        // The frame stack with this level appended (the body DMAs classify
        // against the levels 0..=level).
        let me = FrameCtx {
            frame: (*count >= 2).then_some(frame_idx),
            streams,
            weight_off_step: *weight_off_step,
        };
        let all_frames: Vec<FrameCtx> = frames.iter().copied().chain(std::iter::once(me)).collect();

        // ---- validate the body; collect the body matmul C outputs -------
        // The body matmul count + the resident-accumulator positions
        // (the `zero_acc = false` body matmuls — the one-shot zero C-load
        // below keys off them; the single-matmul check keys off the count).
        let body_mm_count = body
            .iter()
            .filter(|b| matches!(b, PrimOp::MatMul(_)))
            .count();
        let resident: Vec<usize> = body
            .iter()
            .enumerate()
            .filter_map(|(j, b)| match b {
                PrimOp::MatMul(mm) if !mm.zero_acc => Some(j),
                _ => None,
            })
            .collect();
        let mut mm_c: Vec<u32> = Vec::new();
        for (j, b) in body.iter().enumerate() {
            match b {
                PrimOp::MatMul(mm) => {
                    // A resident accumulator (`zero_acc = false`, plan
                    // Phase 5d-2): the C tenant persists across iterations —
                    // the pre-frame zero C-load one-shot below zero-
                    // initializes it, and the body matmul's compute
                    // accumulates into it (the RTL's SRAM RMW-add branch;
                    // the golden's carrying contract, doc §5.1). Level 0
                    // only for the zero C-load form: a nested level's
                    // one-shot would re-zero per enclosing iteration while
                    // the golden carries the accumulator across every
                    // enclosing visit. The FLASH form (below) is the
                    // exception — its one-shot is the RESET variant (no C
                    // load), and the per-visit freshness the nesting needs
                    // comes from the flash recurrence itself: the RESET uop
                    // clears the pipe's row state at every (re-)entry, the
                    // first tile's alpha = 0 rescale zeroes the accumulator
                    // bank, and the golden mirrors both (the FlashNormalize
                    // drops the row state after each query tile, so the next
                    // visit's first FlashSoftmax starts at (i32::MIN, 0) and
                    // its alpha = 0 rescale zeroes `data[o_acc]` in place).
                    // Single-matmul bodies: a second body matmul on the
                    // accumulator's C bank would clobber the tenant at
                    // runtime — the flash dual-bank form is the exception
                    // (the S matmul's C lands on the score bank, the
                    // accumulator's opposite).
                    // The flash pattern (plan Phase 7a): a body
                    // FlashSoftmax consumes this accumulator — the
                    // dual-bank online-softmax form. The one-shot RESET
                    // variant registers the tenant at the score bank's
                    // opposite (no zero C-load: the first tile's alpha = 0
                    // rescale zeroes the bank), so the CSlot region
                    // requirement drops, and a second body matmul (the S
                    // matmul) is safe: its C lands on the score bank, the
                    // accumulator's opposite (the body FS emission checks
                    // the banks meet). The nested-level rule stays strict
                    // until the golden's nested resident-C reset lands
                    // (plan Phase 7b).
                    let flash_consumer = body.iter().any(|b| {
                        matches!(b, PrimOp::Vec(w)
                            if w.kind == VecKind::FlashSoftmax && w.in2 == mm.c)
                    });
                    ensure!(
                        level == 0 || mm.zero_acc || flash_consumer,
                        "op {i}.{j}: a nested resident accumulator \
                         (zero_acc = false) is not supported — the pre-frame \
                         zero C-load cannot run once per program at a nested \
                         level (the golden carries the accumulator across \
                         the enclosing iterations). The flash form (a body \
                         FlashSoftmax consumes the accumulator — the RESET \
                         one-shot, plan Phase 7b) is the exception: its \
                         per-visit freshness is the recurrence's own \
                         (RESET + the first tile's alpha = 0 rescale)."
                    );
                    ensure!(
                        mm.zero_acc || body_mm_count == 1 || flash_consumer,
                        "op {i}.{j}: a resident accumulator (zero_acc = \
                         false) supports a single-matmul body (or the flash \
                         dual-bank form) — a second body matmul would \
                         clobber the accumulator's C tenant"
                    );
                    // The wide-C RMW form (plan Phase 7b-2 — the looped
                    // flash's Loop B): a `zero_acc = false` resident
                    // accumulator whose C is WIDE (n > pe_cols — the C bank
                    // cannot hold a region row-wide). The running sum lives
                    // in the zero-staged CSlot region; the body's per-strip
                    // C-load / RMW-add / C-store pattern (the top-level
                    // `c_accum` off-chip RMW, doc §4.2 — per iteration)
                    // carries it. No one-shot (iteration 0's strip C-loads
                    // read the zero staging), and the single-tile rule
                    // relaxes to the k-tiles only — the m/n tiling IS the
                    // strip pattern. Level 0 only (the level check above):
                    // the region carry only matches the golden's resident
                    // carry at the program's top level.
                    let rmw = !mm.zero_acc && mm.n > self.cfg.pe_cols;
                    if !mm.zero_acc && !flash_consumer {
                        let acc_name = self.program.tensor(mm.c)?.name.clone();
                        let rc = self.plan.region(mm.c).ok_or_else(|| {
                            anyhow!(
                                "op {i}.{j}: the resident accumulator `{}` has \
                                 no region",
                                acc_name
                            )
                        })?;
                        ensure!(
                            matches!(rc.layout, RegionLayout::CSlot),
                            "op {i}.{j}: the resident accumulator `{}` needs a \
                             zeroed CSlot region (the pre-frame C-load's source, or \
                             the wide-C RMW body's strip C-loads/C-stores)",
                            acc_name
                        );
                    }
                    mm_c.push(mm.c);
                    let t = matmul_tiles(mm.m, mm.n, mm.k, self.cfg)?;
                    if rmw {
                        ensure!(
                            t.k_tiles == 1,
                            "op {i}.{j}: the wide-C RMW body matmul ({},{},{}) must be a \
                             single k-tile — the strip pattern re-stages the C strip per \
                             (m, n) tile only",
                            mm.m,
                            mm.n,
                            mm.k
                        );
                    } else {
                        ensure!(
                            t.m_tiles == 1 && t.n_tiles == 1 && t.k_tiles == 1,
                            "op {i}.{j}: the loop body matmul ({},{},{}) must be a single \
                             tile — a tiled body op would need re-staging inside the frame",
                            mm.m,
                            mm.n,
                            mm.k
                        );
                    }
                    // A stream A of THIS level or an enclosing one (plan
                    // Phase 7b — the looped flash's packed `q8`: the S
                    // matmul's A rides the head frame and reads the query
                    // tile's row window via `a_off`): the region row window
                    // is checked against the region in the stream-A arm
                    // below. Every other body matmul reads/writes bank
                    // address (0,0) — the offsets stay zero.
                    let a_stream = is_stream(mm.a)
                        || all_frames
                            .iter()
                            .any(|f| f.streams.iter().any(|s| s.tensor == mm.a));
                    if rmw {
                        // The RMW arm's per-m-tile A-loads ride the stream's
                        // frames (the per-head A sub-tiles step with the head
                        // frame); a non-stream A would load iteration-
                        // invariant addresses. The B operand is the head
                        // block's weight region (the stepping frame carries
                        // the block).
                        ensure!(
                            a_stream,
                            "op {i}.{j}: the wide-C RMW body matmul's A operand must be a \
                             stream (the per-head A sub-tiles ride the frame)"
                        );
                        ensure!(
                            self.program.tensor(mm.b)?.domain == Domain::W,
                            "op {i}.{j}: the wide-C RMW body matmul's B operand must be a \
                             W-domain weight (the per-head block rides the stepping frame)"
                        );
                    }
                    if !a_stream {
                        ensure!(
                            mm.a_off == 0 && mm.c_off == 0,
                            "op {i}.{j}: the loop body matmul offsets must be zero (the \
                             tile reads/writes bank address (0,0))"
                        );
                    } else {
                        ensure!(
                            mm.c_off == 0,
                            "op {i}.{j}: the loop body matmul C offset must be zero (the \
                             tile writes bank address (0,0))"
                        );
                    }
                    ensure!(
                        !is_stream(mm.c),
                        "op {i}.{j}: a body matmul's C output cannot be a stream (the C \
                         write addresses bank (0,0) and cannot advance per iteration)"
                    );
                    if !rmw {
                        ensure!(
                            mm.n <= self.cfg.pe_cols,
                            "op {i}.{j}: a body matmul's C output must be narrow (n={} > \
                             pe_cols={}) — a wide C would need strip regions inside the \
                             frame (the wide-C RMW form requires zero_acc = false)",
                            mm.n,
                            self.cfg.pe_cols
                        );
                    }
                    ensure!(
                        self.program.tensor(mm.c)?.domain == Domain::C,
                        "op {i}.{j}: a body matmul's C output must be C-domain"
                    );
                    ensure!(
                        self.program.tensor(mm.a)?.domain == Domain::A8,
                        "op {i}.{j}: a body matmul's A operand must be A8"
                    );
                    // A stream A (plan Phase 5d-3 — the GDN pass B `o8`
                    // read-back; plan Phase 7b — the looped flash's packed
                    // `q8` riding the enclosing head frame): the in-frame
                    // A-load reads the stream's mm.m whole region rows as the
                    // (m, k) A view at the static row window `a_off` — k must
                    // be the region width, the window must fit the region, and
                    // the region must be beat-aligned (cols == stride) so the
                    // frame step (row_advance x stride) agrees with the
                    // golden's row base ((row_advance x iter + a_off) x cols).
                    if a_stream {
                        let ra = self.plan.region(mm.a).ok_or_else(|| {
                            anyhow!("op {i}.{j}: the stream A tensor {} has no region", mm.a)
                        })?;
                        let spec = streams
                            .iter()
                            .chain(all_frames.iter().flat_map(|f| f.streams.iter()))
                            .find(|s| s.tensor == mm.a)
                            .ok_or_else(|| anyhow!("op {i}.{j}: stream A has no spec"))?;
                        ensure!(
                            spec.col_advance == 0,
                            "op {i}.{j}: a body matmul's A operand cannot be a column \
                             stream — the in-frame A-load reads whole region rows"
                        );
                        let a_name = self.program.tensor(mm.a)?.name.clone();
                        ensure!(
                            mm.k == ra.cols,
                            "op {i}.{j}: the body matmul's stream A `{}` ({} cols) reads \
                             {} whole region rows as its ({} x {}) A view — k must equal \
                             the region width",
                            a_name,
                            ra.cols,
                            mm.m,
                            mm.m,
                            mm.k
                        );
                        ensure!(
                            mm.a_off + mm.m <= ra.rows,
                            "op {i}.{j}: the body matmul's stream A `{}` row window \
                             [{}, {}) exceeds the region's {} rows",
                            a_name,
                            mm.a_off,
                            mm.a_off + mm.m,
                            ra.rows
                        );
                        ensure!(
                            ra.stride == ra.cols,
                            "op {i}.{j}: the stream A `{}` has a padded region (stride {} \
                             != cols {}) — the frame step (row_advance x stride) and the \
                             golden's row base (row_advance x cols) must agree",
                            a_name,
                            ra.stride,
                            ra.cols
                        );
                    }
                    if self.program.tensor(mm.b)?.domain == Domain::W {
                        // A W-domain B: the W-load reads the loop-stepped
                        // head block (block_addr(b_off), riding the
                        // stepping frame at the region's block pitch) or
                        // the iteration-invariant block (no stepping level).
                        let rb = self.plan.region(mm.b).ok_or_else(|| {
                            anyhow!("op {i}.{j}: body weight B tensor {} has no region", mm.b)
                        })?;
                        ensure!(
                            mm.b_off == 0 || matches!(rb.layout, RegionLayout::HeadSliced { .. }),
                            "op {i}.{j}: b_off = {} on a dense weight region — the body \
                             W-load cannot select a block",
                            mm.b_off
                        );
                        let (rows, cols) = rb.w_load_shape(mm.b_off);
                        ensure!(
                            (rows, cols) == (mm.k, mm.n),
                            "op {i}.{j}: body weight B block is {rows}x{cols}, the matmul \
                             reads {}x{}",
                            mm.k,
                            mm.n
                        );
                    } else {
                        // A stream of this level OR of an enclosing one
                        // (plan Phase 6a — the looped attention's ktr8/v8
                        // ride the group frame and are read back by the
                        // head-in-group body: the B-load DMA rides every
                        // frame whose level streams the tensor, the
                        // enclosing levels' steps included — the emission's
                        // `classify_dma` runs on the full frame stack).
                        let b_of = |ss: &[StreamSpec]| ss.iter().any(|s| s.tensor == mm.b);
                        ensure!(
                            b_of(streams) || frames.iter().any(|f| b_of(f.streams)),
                            "op {i}.{j}: a body matmul's B operand must be a stream or a \
                             weight (an A8 re-pack B would A-load inside the frame)"
                        );
                        let b_specs: Vec<&StreamSpec> = streams
                            .iter()
                            .chain(frames.iter().flat_map(|f| f.streams.iter()))
                            .filter(|s| s.tensor == mm.b)
                            .collect();
                        ensure!(
                            b_specs.iter().all(|s| s.col_advance == 0),
                            "op {i}.{j}: a column-stream body matmul B is not supported yet \
                             (the k-tiled body matmul lands with Phase 3c)"
                        );
                        let rb = self.plan.region(mm.b).ok_or_else(|| {
                            anyhow!("op {i}.{j}: body stream B tensor {} has no region", mm.b)
                        })?;
                        // Two stream-B views (plan Phase 6a — the looped
                        // attention's ktr8/v8 read-backs): the single-region-
                        // row reshape (k·n == cols — the GDN time loop's
                        // k̂n row read) or whole region rows (n == cols, the
                        // view is k rows — the ktr8 (d_h, m) / v8 (m, d_h)
                        // blocks; the frame step row_advance·stride must
                        // equal the golden's row base row_advance·cols, so
                        // the region is beat-aligned: cols == stride).
                        let single_row = mm.k * mm.n == rb.cols;
                        let whole_rows = mm.n == rb.cols && mm.k <= rb.rows && rb.cols == rb.stride;
                        ensure!(
                            single_row || whole_rows,
                            "op {i}.{j}: body stream B tensor `{}` ({} cols) reads \
                             ({}x{}): either the region row holds the op's k*n elements, \
                             or the view is k whole beat-aligned region rows (n == cols)",
                            self.program.tensor(mm.b)?.name,
                            rb.cols,
                            mm.k,
                            mm.n
                        );
                    }
                }
                PrimOp::Vec(v) => {
                    ensure!(
                        matches!(
                            v.kind,
                            VecKind::ScaleShift
                                | VecKind::Add
                                | VecKind::Sub
                                | VecKind::Extend
                                | VecKind::Scale
                                | VecKind::RoPE
                                | VecKind::L2Norm
                                | VecKind::Softmax
                                | VecKind::Transpose
                                | VecKind::FlashSoftmax
                                | VecKind::FlashNormalize
                        ),
                        "op {i}.{j}: the loop body supports ScaleShift/Add/Sub/\
                         Extend/Scale/RoPE/L2Norm/Softmax/Transpose/FlashSoftmax/\
                         FlashNormalize only (the strip-scheduled kinds are \
                         unrollable only outside a frame)"
                    );
                    vec_fit(v.kind, v.m, v.n, self.cfg)?;
                    // A stream operand: the op's (m, n) view is one region
                    // row (a row stream — the region row holds the op's
                    // m·n elements) or one column block of every region
                    // row (a column stream — the RoPE head loop's per-head
                    // block, width `col_advance`).
                    for &t in [v.in1, v.in2, v.out].iter().filter(|&&t| t != NO_TENSOR) {
                        if is_stream(t) {
                            let r = self.plan.region(t).ok_or_else(|| {
                                anyhow!("op {i}.{j}: body stream tensor {t} has no region")
                            })?;
                            let spec = streams.iter().find(|s| s.tensor == t).ok_or_else(|| {
                                anyhow!("op {i}.{j}: stream tensor {t} has no spec")
                            })?;
                            if spec.col_advance > 0 {
                                ensure!(
                                    v.n == spec.col_advance,
                                    "op {i}.{j}: body stream tensor `{}` is a column \
                                     stream (col_advance = {}) — the op's view width n \
                                     must equal it",
                                    self.program.tensor(t)?.name,
                                    spec.col_advance
                                );
                                ensure!(
                                    (*count - 1) * spec.col_advance + v.n <= r.cols
                                        && v.m <= r.rows,
                                    "op {i}.{j}: the column blocks of stream tensor `{}` \
                                     do not fit its ({}, {}) region",
                                    self.program.tensor(t)?.name,
                                    r.rows,
                                    r.cols
                                );
                            } else if t == v.out {
                                // A stream OUT (plan Phase 5d-3 — the GDN
                                // pass A whole-block write-back): the op's
                                // (m, n) view is either the legacy
                                // single-region-row reshape (m·n == cols)
                                // or — when it spans more than one region
                                // row — n == cols (m whole rows, stored in
                                // ONE A-store; the bank rows pack
                                // contiguously, stride n). The whole-block
                                // form needs a beat-aligned region
                                // (cols == stride) so the frame step
                                // (row_advance x stride) agrees with the
                                // golden's row base (row_advance x cols).
                                if v.m * v.n != r.cols {
                                    let out_name = self.program.tensor(t)?.name.clone();
                                    ensure!(
                                        v.n == r.cols && v.m <= r.rows,
                                        "op {i}.{j}: body stream tensor `{}` ({} cols) \
                                         write-back view {}x{} — either m·n = the region \
                                         row or n = the region width (m whole rows, \
                                         m <= {})",
                                        out_name,
                                        r.cols,
                                        v.m,
                                        v.n,
                                        r.rows
                                    );
                                    ensure!(
                                        r.stride == r.cols,
                                        "op {i}.{j}: the whole-block write-back of stream \
                                         `{}` needs cols == stride ({} != {}) — the frame \
                                         step (row_advance x stride) and the golden's row \
                                         base (row_advance x cols) must agree",
                                        out_name,
                                        r.stride,
                                        r.cols
                                    );
                                }
                            } else if v.kind == VecKind::Extend && t == v.in1 {
                                // The looped decode's K^T re-pack (plan
                                // Phase 6c): in1 is the persistent cache as a
                                // READ-ONLY row stream — the op's (m, n) view
                                // is `m` WHOLE region rows (n == cols, m <=
                                // rows), A-loaded per iteration at the
                                // frame-stepped address (the cache group
                                // window rides the frame; the op's `pos`
                                // stays 0). The beat-aligned region
                                // (cols == stride) keeps the frame step
                                // (row_advance·stride) and the golden's row
                                // base (row_advance·cols) in agreement.
                                let in1_name = self.program.tensor(t)?.name.clone();
                                ensure!(
                                    v.n == r.cols && v.m <= r.rows,
                                    "op {i}.{j}: body Extend stream in1 `{}` ({} cols) \
                                     reads {}x{} — n must equal the region width with \
                                     m <= {} rows",
                                    in1_name,
                                    r.cols,
                                    v.m,
                                    v.n,
                                    r.rows
                                );
                                ensure!(
                                    r.stride == r.cols,
                                    "op {i}.{j}: body Extend stream in1 `{}` has a padded \
                                     region (stride {} != cols {}) — the frame step \
                                     (row_advance·stride) and the golden's row base \
                                     (row_advance·cols) must agree",
                                    in1_name,
                                    r.stride,
                                    r.cols
                                );
                            } else {
                                ensure!(
                                    v.m * v.n == r.cols,
                                    "op {i}.{j}: body stream tensor `{}` ({} cols) \
                                     re-shaped to ({}x{}): the region row must hold \
                                     the op's m*n elements",
                                    self.program.tensor(t)?.name,
                                    r.cols,
                                    v.m,
                                    v.n
                                );
                            }
                        }
                    }
                    match v.kind {
                        VecKind::ScaleShift => {
                            ensure!(
                                self.program.tensor(v.in1)?.domain == Domain::C,
                                "op {i}.{j}: body ScaleShift in1 must be C-domain (the bank-resident producer)"
                            );
                            ensure!(
                                self.program.tensor(v.out)?.domain == Domain::A8,
                                "op {i}.{j}: body ScaleShift out must be A8"
                            );
                        }
                        VecKind::Softmax => {
                            // The looped attention's per-head s -> p8 (plan
                            // Phase 6a): the single-strip form of the
                            // top-level C-read -> A-write quantization —
                            // the pipe runs the row max/sum/exp internally,
                            // one (m, n) pass (n <= pe_cols — the S region
                            // is single-column-tile under the fast-path
                            // gate). `kv_mask` stays false on the Single
                            // path (no cache to mask).
                            ensure!(
                                self.program.tensor(v.in1)?.domain == Domain::C,
                                "op {i}.{j}: body Softmax in1 must be C-domain (the bank-resident producer)"
                            );
                            ensure!(
                                self.program.tensor(v.out)?.domain == Domain::A8,
                                "op {i}.{j}: body Softmax out must be A8"
                            );
                            ensure!(
                                v.n <= self.cfg.pe_cols,
                                "op {i}.{j}: body Softmax width {} exceeds pe_cols={} — a wide \
                                 row is strip-scheduled only outside a frame",
                                v.n,
                                self.cfg.pe_cols
                            );
                            // The kv_mask form (plan Phase 6c — the looped
                            // decode's per-head Softmax): the single-strip
                            // bound is exact for the same reason the
                            // top-level single-block path is (the uop's
                            // column window starts at global column 0), so
                            // FLAG_KV_MASK rides the body vec uop like the
                            // top-level one.
                        }
                        VecKind::FlashSoftmax => {
                            // The looped flash's KV-tile online softmax (plan
                            // Phase 7a): the per-row expansion of the
                            // top-level form, over the resident tenants —
                            // the score tile (in1, the body S matmul's C
                            // output) in its C bank, the O_acc accumulator
                            // (in2) pre-registered at the score bank's
                            // opposite by the one-shot RESET, the P8 tile
                            // (out) A-stored at the bank whose compute pair
                            // is the accumulator's. No RESET here (the
                            // one-shot ran before the frame); the row state
                            // rides the pipe across the per-row uops.
                            ensure!(
                                v.in2 != crate::program::NO_TENSOR,
                                "op {i}.{j}: body FlashSoftmax needs the O_acc accumulator (in2)"
                            );
                            ensure!(
                                self.program.tensor(v.in1)?.domain == Domain::C,
                                "op {i}.{j}: body FlashSoftmax score input must be C-domain"
                            );
                            ensure!(
                                self.program.tensor(v.in2)?.domain == Domain::C,
                                "op {i}.{j}: body FlashSoftmax O_acc input must be C-domain"
                            );
                            ensure!(
                                self.program.tensor(v.out)?.domain == Domain::A8,
                                "op {i}.{j}: body FlashSoftmax P8 output must be A8"
                            );
                            ensure!(
                                v.n <= self.cfg.pe_cols,
                                "op {i}.{j}: body FlashSoftmax width {} exceeds pe_cols={} — \
                                 a wide score row is single-chunk only",
                                v.n,
                                self.cfg.pe_cols
                            );
                            ensure!(
                                !v.kv_mask,
                                "op {i}.{j}: the decode KV mask is not lowered on the flash \
                                 path"
                            );
                            ensure!(
                                self.program.tensor(v.in2)?.cols < 256,
                                "op {i}.{j}: flash accumulator width {} exceeds the uop \
                                 ext_addr slot (8 bits)",
                                self.program.tensor(v.in2)?.cols
                            );
                        }
                        VecKind::FlashNormalize => {
                            // The looped flash's per-query-tile normalization
                            // (plan Phase 7b): a body op of the enclosing head
                            // loop — in1 is the query tile's O_acc accumulator
                            // (the resident C tenant the nested KV one-shot
                            // registered; the pipe's held (m_i, l_i) row state
                            // carries from the KV loop's last FlashSoftmax),
                            // and the out is the packed o8 stream (the whole-
                            // block write-back rule above: n == cols, m whole
                            // rows, ONE per-tile A-store at the static `pos`
                            // row window riding the head frame).
                            ensure!(
                                v.in2 == crate::program::NO_TENSOR,
                                "op {i}.{j}: body FlashNormalize takes no in2"
                            );
                            ensure!(
                                self.program.tensor(v.in1)?.domain == Domain::C,
                                "op {i}.{j}: body FlashNormalize in1 must be C-domain \
                                 (the O_acc accumulator)"
                            );
                            ensure!(
                                self.program.tensor(v.out)?.domain == Domain::A8,
                                "op {i}.{j}: body FlashNormalize out must be A8"
                            );
                            ensure!(
                                !v.kv_mask,
                                "op {i}.{j}: the decode KV mask is not lowered on the \
                                 flash path"
                            );
                        }
                        VecKind::Transpose => {
                            // The looped attention's K^T re-pack (plan Phase
                            // 6a): C -> C on the two disjoint C banks (the
                            // uop validation requires src != dst), single
                            // strip (n <= pe_cols; the transposed out's
                            // max(m, n) rows must fit the C depth — the
                            // lowering's geometry gate checks it).
                            ensure!(
                                self.program.tensor(v.in1)?.domain == Domain::C,
                                "op {i}.{j}: body Transpose in1 must be C-domain"
                            );
                            ensure!(
                                self.program.tensor(v.out)?.domain == Domain::C,
                                "op {i}.{j}: body Transpose out must be C-domain"
                            );
                            ensure!(
                                v.out != v.in1,
                                "op {i}.{j}: body Transpose out must differ from in1 \
                                 (the two disjoint C banks hold different tensors)"
                            );
                            ensure!(
                                v.n <= self.cfg.pe_cols && v.m.max(v.n) <= self.cfg.c_slice_depth(),
                                "op {i}.{j}: body Transpose ({}, {}) exceeds the \
                                 geometry (pe_cols={}, C depth={})",
                                v.m,
                                v.n,
                                self.cfg.pe_cols,
                                self.cfg.c_slice_depth()
                            );
                        }
                        VecKind::Add | VecKind::Sub => {
                            ensure!(
                                v.out == v.in2,
                                "op {i}.{j}: body {:?} must be in place (out == in2)",
                                v.kind
                            );
                            ensure!(
                                !is_stream(v.in2),
                                "op {i}.{j}: body {:?} in2 must be the resident state \
                                 (not a stream)",
                                v.kind
                            );
                            ensure!(
                                self.program.tensor(v.in1)?.domain == Domain::A8
                                    && self.program.tensor(v.in2)?.domain == Domain::A8,
                                "op {i}.{j}: body {:?} operands must be A8",
                                v.kind
                            );
                            // in1 is a stream (A-loaded per iteration) or a
                            // bank tenant (a body-produced operand, or a
                            // top-level resident — read in place; the two A
                            // banks must differ, checked at emit time).
                        }
                        VecKind::Extend => {
                            ensure!(
                                self.program.tensor(v.in1)?.domain == Domain::A8,
                                "op {i}.{j}: body Extend in1 must be A8"
                            );
                            // in1 is a bank tenant (the prefill path's k8 —
                            // the SS quantize's output, checked at emit time)
                            // or a READ-ONLY stream (the looped decode's K^T
                            // re-pack: the persistent cache kc as an A1-level
                            // row stream — plan Phase 6c; the stream-operand
                            // validation above checked the whole-region-rows
                            // view: n == cols, m <= rows, beat-aligned).
                            ensure!(
                                self.program.tensor(v.out)?.domain == Domain::C,
                                "op {i}.{j}: body Extend out must be C-domain"
                            );
                        }
                        VecKind::Scale => {
                            ensure!(
                                v.out == v.in1,
                                "op {i}.{j}: body Scale must be in place on C (out == in1)"
                            );
                            ensure!(
                                self.program.tensor(v.in1)?.domain == Domain::C,
                                "op {i}.{j}: body Scale must operate on C-domain"
                            );
                        }
                        VecKind::L2Norm => {
                            ensure!(
                                self.program.tensor(v.in1)?.domain == Domain::C,
                                "op {i}.{j}: body L2Norm in1 must be C-domain"
                            );
                            ensure!(
                                v.out == v.in1,
                                "op {i}.{j}: body L2Norm must be in place (out == in1)"
                            );
                        }
                        VecKind::RoPE => {
                            ensure!(
                                v.out == v.in1 && v.in2 == v.in1,
                                "op {i}.{j}: body RoPE must be in place (in1 == in2 == out)"
                            );
                            ensure!(
                                v.off1 == 0 && v.off_out == 0,
                                "op {i}.{j}: body RoPE column offsets must be zero — \
                                 the column offset rides the frame stepping \
                                 (col_advance), not the op's offsets"
                            );
                            ensure!(
                                self.program.tensor(v.in1)?.domain == Domain::A8,
                                "op {i}.{j}: body RoPE operands must be A8"
                            );
                            if is_stream(v.in1) {
                                // The column-stream form (the standalone
                                // RoPE head loop): in1 is the loop's column
                                // stream — the per-head column block the
                                // frame steps; the emission A-loads the
                                // block, rotates it, and A-stores it back.
                                // The bank-juggling one-shots (tenant
                                // placement / eviction / staging) emit
                                // directly into the uop stream: outside every
                                // frame that is safe (they run once, before
                                // the level's LOOP_BEGIN), but inside an
                                // enclosing frame they would be captured into
                                // the enclosing body and step with it.
                                ensure!(
                                    frames.iter().all(|f| f.frame.is_none()),
                                    "op {i}.{j}: a nested column-stream body RoPE is not \
                                     supported yet — the bank one-shots must run outside \
                                     the enclosing frame"
                                );
                            } else {
                                // The body-internal form (plan Phase 6a — the
                                // looped attention's per-head q8 / per-group
                                // k8): in1 is a resident A tenant the earlier
                                // body op (the SS quantization) places during
                                // EMISSION (the validation pre-scan runs
                                // before any placement — the check here is
                                // the static producer scan; the emission arm
                                // bails if the tenant is somehow missing).
                                // The pipe rotates it in place at its row
                                // offset: NO DMA, no tenant placement, no
                                // one-shots — safe at any nesting depth. The
                                // region is never written (the body-internal
                                // tensor is dead at the loop level; the bank
                                // tenant is authoritative).
                                let produced = body[..j]
                                    .iter()
                                    .any(|b| matches!(b, PrimOp::Vec(w) if w.out == v.in1));
                                ensure!(
                                    produced,
                                    "op {i}.{j}: body RoPE in1 `{}` has no body \
                                     producer — the body-internal form needs the \
                                     SS quantization to write it first",
                                    self.program.tensor(v.in1)?.name
                                );
                            }
                        }
                        _ => unreachable!("filtered above"),
                    }
                }
                PrimOp::Loop {
                    count: inner_count,
                    streams: inner_streams,
                    body: inner_body,
                    ..
                } => {
                    // A nested level frames recursively (the inner
                    // loop_body validates its own body, trip count and
                    // frame depth included — its own entry gate keys off
                    // the pushed-frame count).
                    ensure!(
                        *inner_count >= 1,
                        "op {i}.{j}: nested loop trip count must be >= 1"
                    );
                    // The nested body may only write tensors its own
                    // level consumes: a stream (the per-iteration
                    // write-back) or a tensor the body reads in place
                    // (the GDN body's `p8`). An A8 write nothing in the
                    // body reads would cross the level boundary — and
                    // the enclosing scans treat nested levels as opaque,
                    // so an enclosing reader would misclassify the
                    // tensor as zero-initialised state. Cross-level
                    // tensor dataflow lands with Phase 6's staging
                    // loops.
                    let inner_stream_ids: Vec<u32> =
                        inner_streams.iter().map(|s| s.tensor).collect();
                    let mut inner_reads: Vec<u32> = Vec::new();
                    for bop in inner_body {
                        match bop {
                            PrimOp::MatMul(mm) => inner_reads.push(mm.a),
                            PrimOp::Vec(v) => {
                                inner_reads
                                    .extend([v.in1, v.in2].into_iter().filter(|&t| t != NO_TENSOR));
                            }
                            PrimOp::Loop { .. } | PrimOp::CacheWrite(_) => {}
                        }
                    }
                    for bop in inner_body {
                        if let PrimOp::Vec(v) = bop {
                            let out_t = self.program.tensor(v.out)?;
                            ensure!(
                                out_t.domain != Domain::A8
                                    || inner_stream_ids.contains(&v.out)
                                    || inner_reads.contains(&v.out),
                                "op {i}.{j}: the nested loop body writes `{}` (A8), \
                                 which no body op reads — a cross-level tensor \
                                 dataflow is not supported yet (it lands with the \
                                 Phase 6 staging loops)",
                                out_t.name
                            );
                        }
                    }
                }
                PrimOp::CacheWrite(_) => {
                    // The looped CacheWrite (Phase 6b): validated + emitted
                    // below (the aux-step store into the stacked cache). Its
                    // src must be bank-resident at the op — the emission's
                    // bank check is the validation.
                }
            }
        }
        // No two body matmuls share a C (the body zero-accumulates every
        // matmul; within-iteration C accumulation is k-tile accumulation
        // only, and the body is single-tile).
        for (ja, ca) in mm_c.iter().enumerate() {
            ensure!(
                !mm_c[..ja].iter().any(|x| x == ca),
                "op {i}.{ja}: a second body matmul onto C tensor `{}` is not supported \
                 (the body zero-accumulates every matmul; cross-matmul C accumulation \
                 is inexpressible between iterations)",
                self.program.tensor(*ca)?.name
            );
        }
        // The state: an A8, non-stream body READ that is produced nowhere —
        // not a top-level output, and not written by an EARLIER body op
        // (body order — a tensor the body re-writes in place, like the
        // decayed state, still counts: its first use is the read). It must
        // be bank-resident before the loop starts, zero-initialized (the
        // golden resolves unproduced body reads to zero, mirroring the
        // one-shot zero A-load below). A top-level resident (a residual
        // slot, a produced stream) carries real data and is read directly.
        let top_produced: std::collections::HashSet<u32> = {
            let mut s: std::collections::HashSet<u32> = std::collections::HashSet::new();
            s.insert(self.sub.input);
            for op in self.sub.ops.iter() {
                match op {
                    PrimOp::MatMul(mm) => {
                        s.insert(mm.c);
                    }
                    PrimOp::Vec(v) => {
                        s.insert(v.out);
                    }
                    PrimOp::CacheWrite(cw) => {
                        s.insert(cw.dst);
                    }
                    PrimOp::Loop { .. } => {}
                }
            }
            s
        };
        // The enclosing frames' stream tensors (plan Phase 7b): a nested
        // level's body reads them frame-stepped (the packed `q8` rides the
        // head frame into the KV body) — real data, never zero-init state.
        let enclosing: Vec<u32> = frames
            .iter()
            .flat_map(|f| f.streams.iter().map(|s| s.tensor))
            .collect();
        let state = loop_state_tensors(self.program, body, streams, &top_produced, &enclosing)?;
        for &s in &state {
            let t = self.program.tensor(s)?;
            ensure!(
                t.domain == Domain::A8,
                "op {i}: loop state tensor `{}` must be A8",
                t.name
            );
            ensure!(
                self.plan.region(s).is_some(),
                "op {i}: loop state tensor `{}` has no off-chip region",
                t.name
            );
            ensure!(
                t.rows <= self.cfg.a_slice_depth() && t.rows + t.cols <= self.cfg.a_slice_depth(),
                "op {i}: the loop state `{}` ({}x{}) plus its stream co-location does \
                 not fit the A slice depth {}",
                t.name,
                t.rows,
                t.cols,
                self.cfg.a_slice_depth()
            );
        }
        // A nested level's state re-zeros per enclosing iteration: its
        // one-shot zero A-load below emits into the ENCLOSING frame's body
        // (the nested frame runs inside it), so the hardware re-runs it
        // every enclosing iteration. The one-shots carry `DMA_FRAME_STEP_NONE`
        // when nested (fixed-region addresses — the masking below), and the
        // golden resets the same state tensors to unproduced at each
        // enclosing iteration ([`loop_state_tensors`], doc §5.1) — the two
        // agree (plan Phase 5d-1).
        // This level's slice of the loop-live set (the enclosing levels'
        // live state stays below it; the end-of-frame truncate restores it).
        let live_start = self.loop_live.len();
        // The pre-loop one-shot uops start here (the masking below keys off
        // it when nested).
        let one_shot_base = self.uops.len();

        // ---- pre-loop one-shots -------------------------------------------
        // Body-read streams (first-use order): stage the region — A-store a
        // resident tenant, if any — and drop the bank copy: the per-iteration
        // stream DMAs read the region, and a bank-resident row cannot advance
        // with the frame.
        let mut reads: Vec<u32> = Vec::new();
        for b in body {
            let operands = match b {
                PrimOp::MatMul(mm) => [mm.a, mm.b],
                PrimOp::Vec(v) => [v.in1, v.in2],
                // A nested level is opaque here (its streams are staged
                // by the inner level's own scan). A CacheWrite reads its
                // src from a BANK tenant (not the region) and writes its
                // dst — neither is a region read to stage.
                PrimOp::Loop { .. } | PrimOp::CacheWrite(_) => [NO_TENSOR; 2],
            };
            for &t in operands.iter().filter(|&&t| t != NO_TENSOR) {
                if is_stream(t) && !reads.contains(&t) {
                    reads.push(t);
                }
            }
        }
        for &t in &reads {
            match self.bank_of_a(t) {
                Some((b, true, _)) => {
                    self.ensure_a_staged(t, i)?;
                    self.drop_tenant(b, t);
                }
                Some((_, false, _)) => bail!(
                    "op {i}: loop stream tensor `{}` has only a partial bank tenant — \
                     the region is not canonical",
                    self.program.tensor(t)?.name
                ),
                None => {
                    ensure!(
                        self.ext_written[t as usize],
                        "op {i}: loop stream tensor `{}` is not staged off-chip and not \
                         in a bank",
                        self.program.tensor(t)?.name
                    );
                }
            }
        }
        // Non-stream body reads (plan Phase 5d-4 — the looped GDN's `x`):
        // an A8 read that is neither a stream, a state (zero A-loaded
        // below), nor body-written. The body matmul A-loads it in-frame
        // per iteration (iteration-invariant), so its REGION must be staged
        // before the frame — A-store the resident tenant once — and the
        // row-0 windows pre-cleared (below) so the in-body A-load finds a
        // free row 0 without an eviction inside the frame.
        let body_written: Vec<u32> = body
            .iter()
            .filter_map(|b| match b {
                PrimOp::Vec(v) if !is_stream(v.out) => Some(v.out),
                _ => None,
            })
            .collect();
        let mut plain_reads: Vec<u32> = Vec::new();
        for b in body {
            let operands = match b {
                PrimOp::MatMul(mm) => [mm.a, mm.b],
                PrimOp::Vec(v) => [v.in1, v.in2],
                // A CacheWrite reads its src from a BANK tenant and writes
                // its dst — neither is a region read needing staging (and
                // its src is body-written, so it is no plain read either).
                PrimOp::Loop { .. } | PrimOp::CacheWrite(_) => [NO_TENSOR; 2],
            };
            for &t in operands.iter().filter(|&&t| t != NO_TENSOR) {
                let a8 = self.program.tensor(t).is_ok_and(|x| x.domain == Domain::A8);
                if a8
                    && !is_stream(t)
                    && !state.contains(&t)
                    && !body_written.contains(&t)
                    && !plain_reads.contains(&t)
                {
                    plain_reads.push(t);
                }
            }
        }
        for &t in &plain_reads {
            self.ensure_a_staged(t, i)?;
        }
        // The row-0 window to pre-clear: the widest of the plain reads' row
        // counts and every nested level's state window — the nested
        // eviction A-stores (which emit inside this frame's body and would
        // re-issue per iteration, storing clobbered bank data) must never
        // fire inside the frame, so their tenants are staged + dropped
        // here, once, before it.
        let mut window = 0u32;
        for &t in &plain_reads {
            window = window.max(self.program.tensor(t)?.rows);
        }
        window = window.max(nested_state_window(
            self.program,
            body,
            streams,
            &top_produced,
            &enclosing,
        )?);
        if window > 0 {
            for b in [BANK_A0, BANK_A1] {
                self.evict_a_range(b, i, 0, window)?;
            }
        }
        // Dead-tenant cleanup (plan Phase 5d-4), LEVEL 0 only: a tenant no
        // op at or after this loop references (recursing into bodies —
        // [`referenced_from`], stricter than `last_use`) has no consumer
        // inside or after the loop — drop it so its bank rows are free for
        // the loop's placements (the looped GDN's pass B predicts the
        // stream-A bank from the row-0 windows the previous loop's body
        // tenants still occupy). Dead means dead: the data is never read
        // again, so no lazy A-store. A nested level keeps its tenants: an
        // enclosing body is mid-emission, and its body-local tensors are
        // the inner body's operands, not dead.
        if level == 0 {
            for b in 0..self.banks.len() {
                let dead: Vec<u32> = self.banks[b]
                    .iter()
                    .filter(|ten| !referenced_from(&self.sub.ops, i, ten.tensor()))
                    .map(|ten| ten.tensor())
                    .collect();
                for &t in &dead {
                    self.drop_tenant(b as u8, t);
                }
            }
        }
        // The loop's row-0 windows: the state sits at bank row 0 of one A-bank
        // (its stream co-located above it, `[rows, rows+cols)`) and the body
        // intermediates sit at row 0 of the *other* bank. Free that window in
        // BOTH A-banks before placing the state: a live, full, unstaged tenant
        // blocking row 0 (a pinned residual, or the loop's own input — full at
        // wide geometries, partial and non-blocking at narrow ones) is
        // A-stored off-chip and re-loaded by its later consumers.
        for &s in &state {
            let st = self.program.tensor(s)?;
            for b in [BANK_A0, BANK_A1] {
                self.evict_a_range(b, i, 0, st.rows + st.cols)?;
            }
        }
        // The state: A-load the zero region into a bank row-0 full tenant
        // (one-shot; the body matmuls then use it directly at row 0).
        for &s in &state {
            let t = self.program.tensor(s)?;
            let (b, off) = self.place_a(i, t.rows)?;
            ensure!(
                off == 0,
                "op {i}: the loop state `{}` must sit at bank row 0 (the body matmul \
                 reads its A operand at bank (0,0))",
                t.name
            );
            self.a_load_full(s, b, off, t.rows, 0)?;
            self.upsert_a_tenant(b, s, true, off, t.rows);
            self.loop_live.push(s);
        }
        // The resident accumulator (plan Phase 5d-2/5d-4): zero-initialize
        // its C tenant with a one-shot C-load from the zero-staged CSlot
        // region — BEFORE the frame, so the body matmul (`zero_acc =
        // false`) accumulates into it across iterations (the RTL's SRAM
        // RMW-add branch; the golden's carrying contract, doc §5.1). Level
        // 0 only (validated above): no frame is active yet, the mask stays
        // 0. The compute pair (and so the C-load's bank) follows the
        // accumulator's A operand — a full tenant at row 0 placed before
        // the loop (the state, or a top-level resident), or a **stream**
        // (plan Phase 5d-4 — the looped GDN's pass B `o8`): the bank the
        // body matmul's in-frame A-load will use, predicted with the exact
        // [`Ctx::stream_a_bank`] predicate. This C-load emits LAST in the
        // one-shot phase — after every A-bank mutation — so the prediction
        // is exact.
        for &j in &resident {
            let mm = match &body[j] {
                PrimOp::MatMul(mm) => mm,
                _ => unreachable!("validated above"),
            };
            // The wide-C RMW form (plan Phase 7b-2 — the looped flash's
            // Loop B): no one-shot — the running sum lives in the
            // zero-staged CSlot region; the body's per-iteration strip
            // C-loads read it (iteration 0 reads the zero staging), and
            // the strip C-stores write it back. A full-region C-load could
            // not fit the C bank anyway (n > pe_cols).
            if !mm.zero_acc && mm.n > self.cfg.pe_cols {
                continue;
            }
            // The flash pattern (plan Phase 7a): a body FlashSoftmax
            // consumes this accumulator — the RESET-derived one-shot. No
            // zero C-load: the first tile's alpha = 0 rescale zeroes the
            // bank, and the O mm's A operand (p8) is body-produced (the
            // A-operand prediction below does not apply). Evict the score
            // bank's opposite, register the O_acc tenant there, and emit
            // the RESET uop (bank-agnostic in RESET mode — the pipe fires
            // it on launch+flag+kind and clears the whole row-state file;
            // the operands below are the future S/P8 banks). xb is
            // predicted exactly: the score bank x is the S matmul's C bank
            // = the pair of the S matmul's A (q8 — a full row-0 tenant
            // before the loop); the accumulator sits on the score bank's
            // opposite xb = x ^ 1 (the FS's dual-C-bank rescale pattern),
            // and the body O matmul's A (p8) must then live in the A bank
            // whose pair is xb — the q8 bank's opposite (pair A0->C0,
            // A1->C1).
            let fs = body.iter().find_map(|b| match b {
                PrimOp::Vec(w) if w.kind == VecKind::FlashSoftmax && w.in2 == mm.c => Some(w),
                _ => None,
            });
            if let Some(fs) = fs {
                let acc_name = self.program.tensor(mm.c)?.name.clone();
                let smm = body
                    .iter()
                    .find_map(|b| match b {
                        PrimOp::MatMul(m2) if m2.c == fs.in1 => Some(m2),
                        _ => None,
                    })
                    .ok_or_else(|| {
                        anyhow!(
                            "op {i}.{j}: the flash accumulator `{acc_name}` has no body S \
                             matmul (its C is the FlashSoftmax's score input)"
                        )
                    })?;
                let q8_name = self.program.tensor(smm.a)?.name.clone();
                // The S matmul's A bank (plan Phase 7a/7b). A stream of an
                // enclosing frame (7b — the packed `q8` rides the head frame
                // into the nested KV body): the body's in-frame A-load uses
                // [`Ctx::stream_a_bank`]'s row-0 prediction — mirror it
                // exactly. The forced full-region load below is the 7a
                // non-stream form (q8 fixed across the KV iterations) — it
                // is wrong for a frame-stepping stream (the whole packed
                // region need not fit the bank, and the load's address must
                // step with the frame).
                let a_bank = if all_frames
                    .iter()
                    .any(|f| f.streams.iter().any(|s| s.tensor == smm.a))
                {
                    self.stream_a_bank(smm.a, smm.m)?
                } else {
                    match self.bank_of_a(smm.a) {
                        Some((b, true, 0)) => b,
                        _ => {
                            // Force the S matmul's A operand (q8) to row 0 of
                            // an A bank (plan Phase 7a): the loop one-shot's
                            // row-0 pre-clear dropped its tenant (the plain-read
                            // staging above wrote its region first), so stage
                            // (idempotent — already staged), free the row-0
                            // window, A-load the full region, and register the
                            // tenant. The load is iteration-invariant (it emits
                            // before the frame): q8 is fixed across the KV
                            // iterations.
                            self.ensure_a_staged(smm.a, i)?;
                            let q8_rows = self.program.tensor(smm.a)?.rows;
                            let bank = [BANK_A0, BANK_A1]
                                .into_iter()
                                .find(|&b| {
                                    self.banks[b as usize].iter().all(|ten| {
                                        ten.row_off() >= q8_rows
                                            || !self.needed_from(ten.tensor(), i)
                                    })
                                })
                                .ok_or_else(|| {
                                    anyhow!(
                                        "op {i}.{j}: no A bank can hold the flash S matmul's \
                                         A operand `{q8_name}` at row 0 ({q8_rows} rows) — a \
                                         live tenant occupies the row-0 window"
                                    )
                                })?;
                            self.evict_a_range(bank, i, 0, q8_rows)?;
                            self.a_load_full(smm.a, bank, 0, q8_rows, 0)?;
                            self.upsert_a_tenant(bank, smm.a, true, 0, q8_rows);
                            bank
                        }
                    }
                };
                // x = the score bank = the pair of q8's A bank; xb = x ^ 1.
                let x = if a_bank == BANK_A1 { BANK_C1 } else { BANK_C0 };
                let xb = x ^ 1;
                self.evict_c(xb, i)?;
                self.banks[xb as usize].push(Tenant::C {
                    t: mm.c,
                    row_off: 0,
                    rows: mm.m,
                });
                // The RESET uop: bank operands are don't-care in RESET mode
                // (the pipe fires on launch + flag + kind and clears the
                // whole row-state file); pass the future P8/S banks for
                // readability.
                self.uops.push(MicroOp::vec_post_mode(
                    a_bank ^ 1,
                    x,
                    VecKind::FlashSoftmax,
                    VEC_FLAG_RESET,
                    0,
                    1,
                    0,
                ));
                continue;
            }
            let a_bank = if streams.iter().any(|s| s.tensor == mm.a) {
                self.stream_a_bank(mm.a, mm.m)?
            } else {
                match self.bank_of_a(mm.a) {
                    Some((b, true, 0)) => b,
                    _ => bail!(
                        "op {i}.{j}: the resident accumulator's A operand `{}` is not \
                         a full bank tenant at row 0 before the loop — a body-produced \
                         A for a resident accumulator is not supported",
                        self.program.tensor(mm.a)?.name
                    ),
                }
            };
            let c_bank = if a_bank == BANK_A1 { BANK_C1 } else { BANK_C0 };
            self.evict_c(c_bank, i)?;
            let rc = self
                .plan
                .region(mm.c)
                .ok_or_else(|| anyhow!("op {i}.{j}: accumulator {} has no region", mm.c))?;
            self.uops.push(MicroOp::dma_load_shape(
                c_bank,
                rc.ext_addr,
                mm.m as u16,
                mm.n as u16,
                rc.stride as u16,
            ));
            self.banks[c_bank as usize].push(Tenant::C {
                t: mm.c,
                row_off: 0,
                rows: mm.m,
            });
        }
        // A nested level's one-shots run INSIDE the enclosing frame(s) — the
        // nested frame emits into the enclosing body — so their fixed-region
        // addresses must not step with the frame, or they would read/write the
        // wrong region row per enclosing iteration (the state zero A-load
        // would re-zero a different region per head). Make them
        // iteration-invariant (exclude every frame; inactive frames contribute
        // 0 regardless) — the unshifted 0b1111 `with_frame_mask` expects, the
        // same value [`classify_w_load`] returns for an iteration-invariant
        // DMA. At level 0 the one-shots precede the (only) frame — no frame
        // is active when they run — so their masks stay 0 and the
        // pre-existing encoding is bit-identical.
        if level > 0 {
            for u in &mut self.uops[one_shot_base..] {
                if matches!(u.kind, UopKind::DmaLoad | UopKind::DmaStore) {
                    *u = u.with_frame_mask(0xf);
                }
            }
        }

        // ---- the body (iteration-0 addresses; the frame steps them) --------
        let mut body_uops = Body::new();
        for (j, b) in body.iter().enumerate() {
            match b {
                PrimOp::MatMul(mm) => {
                    self.body_matmul(i, j, mm, &mut body_uops, streams, &all_frames)?
                }
                PrimOp::Vec(v) => self.body_vec(i, j, v, &mut body_uops, streams, &all_frames)?,
                PrimOp::Loop { .. } => {
                    // The nested level frames recursively: its one-shots
                    // (stream staging) and its LOOP_BEGIN/body/LOOP_END all
                    // emit into the ENCLOSING frame's body — they run per
                    // enclosing iteration, right before the nested frame,
                    // so a tenant an enclosing body op produces is staged
                    // fresh every pass (a stream the enclosing levels
                    // staged before the nest needs no one-shot at all).
                    // Redirect the uop stream for the duration of the
                    // nested emission and append the captured segment.
                    let saved = std::mem::take(&mut self.uops);
                    let res = self.loop_body(i, b, &all_frames, level + 1);
                    let frame_uops = std::mem::replace(&mut self.uops, saved);
                    body_uops.uops.extend(frame_uops);
                    body_uops.rides.extend(res?);
                }
                PrimOp::CacheWrite(cw) => {
                    self.body_cache_write(i, j, cw, &mut body_uops, &all_frames)?
                }
            }
        }

        // ---- frame ----------------------------------------------------------
        if *count >= 2 {
            // This level's frame delta: the common per-iteration byte
            // step of every body DMA (this level's and every nested
            // level's) riding it.
            let delta = frame_delta(&body_uops.rides, frame_idx)?;
            self.uops.push(MicroOp::loop_begin(*count, delta));
            self.uops.extend(body_uops.uops);
            self.uops.push(MicroOp::loop_end());
        } else {
            // count == 1: the body runs once at the iteration-0 addresses
            // (no frame; the level's row_advance contributes nothing —
            // only t = 0 runs — but the enclosing frames still step the
            // body DMAs, which the classification above recorded).
            self.uops.extend(body_uops.uops);
        }
        // Cached GDN: persist the updated loop state. A persistent state
        // tensor's region is the cache the next subroutine run A-loads (the
        // pre-loop one-shot above); the single-pass state is not persistent
        // and stays bank-resident (the run ends). The state sits at bank row 0
        // as a full tenant (the body matmuls read its A operand at bank (0,0));
        // A-store the whole region so the state carries across runs in one
        // `ext` image. Unconditional on `ext_written` (a decode run inherits
        // the prefill's staged flag but must re-store its updated state).
        for &s in &state {
            if !self.program.tensor(s)?.persistent {
                continue;
            }
            let (b, row_off) = match self.bank_of_a(s) {
                Some((b, true, off)) => (b, off),
                _ => bail!(
                    "op {i}: persistent loop state `{}` is not a full bank tenant — \
                     cannot persist it",
                    self.program.tensor(s)?.name
                ),
            };
            self.a_store(s, b, row_off)?;
        }
        // Drop only THIS level's loop-live state (a nested level sees the
        // enclosing levels' live state while its body emits — the
        // truncate keeps it resident across the enclosing frame).
        self.loop_live.truncate(live_start);
        Ok(body_uops.rides)
    }

    /// The top-level `PrimOp::Loop` entry (doc §5.2): no enclosing frames,
    /// level 0. The nested levels frame recursively via
    /// [`Ctx::loop_body`].
    fn loop_op(&mut self, i: usize, op: &PrimOp) -> Result<()> {
        self.loop_body(i, op, &[], 0).map(|_| ())
    }

    /// One body `MatMul` (doc §5.2): the A operand is either a full tenant
    /// at bank row 0 (direct use — no A-load inside the frame) or a
    /// **stream** (plan Phase 5d-3 — the GDN pass B `o8` read-back): the
    /// in-frame A-load reads its `m` whole region rows (`k = cols`,
    /// beat-aligned: `cols == stride`) at bank row 0 of the compute pair;
    /// the compute pair is the A bank's own pair; the stream B is
    /// W-loaded per
    /// iteration (one region row re-shaped to (k, n): row `i` of the bank
    /// takes slice bytes `[i*n, i*n+n)` — stride `n` in the region); the C
    /// zero-accumulates (fresh every iteration) — except a resident
    /// accumulator (`zero_acc = false`, plan Phase 5d-2): its C tenant is
    /// pre-placed by the level-0 one-shot zero C-load and carries across
    /// iterations (the compute's zero-acc flag clears; the C bank's RMW-add
    /// branch accumulates). A nested level or a multi-matmul body bails
    /// (validated in `loop_body`).
    fn body_matmul(
        &mut self,
        i: usize,
        j: usize,
        mm: &MatMul,
        body: &mut Body,
        streams: &[StreamSpec],
        frames: &[FrameCtx],
    ) -> Result<()> {
        // The wide-C RMW form (plan Phase 7b-2 — the looped flash's Loop B):
        // the strip C-load / RMW-add / C-store pattern over the zero-staged
        // CSlot region (validated in `loop_body`).
        if !mm.zero_acc && mm.n > self.cfg.pe_cols {
            return self.body_matmul_rmw(i, j, mm, body, frames);
        }
        let a_t = self.program.tensor(mm.a)?;
        let a_name = a_t.name.clone();
        // A stream of THIS level or an enclosing one (plan Phase 7b — the
        // looped flash's packed `q8` rides the head frame into the nested KV
        // body: the A-load steps with the head frame, excluded from the KV
        // frame — classify_dma keys off the stream's level).
        let a_stream = streams.iter().any(|s| s.tensor == mm.a)
            || frames
                .iter()
                .any(|f| f.streams.iter().any(|s| s.tensor == mm.a));
        let (a_bank, a_off) = if a_stream {
            // A stream A (plan Phase 5d-3 — the GDN pass B `o8` read-back;
            // plan Phase 7b — the looped flash's packed `q8`): the in-frame
            // A-load reads the stream's mm.m whole region rows (validated:
            // k == cols, beat-aligned, window fits) from the frame-stepped
            // address at the static row window `a_off` (the query tile's row
            // base inside the head block — baked into the uop address; the
            // frame adds the enclosing levels' steps) into bank row 0 — this
            // matmul's compute pair. No eviction: a tenant evicted from
            // inside the frame would re-issue its A-store every iteration, so
            // the load needs a bank whose row-0 window [0, m) is free. The
            // frame classification steps the load with the stream's levels
            // (the golden's row base agrees — cols == stride).
            let a_region = self.plan.region(mm.a).ok_or_else(|| {
                anyhow!("op {i}.{j}: the stream A tensor `{}` has no region", a_name)
            })?;
            let bank = self.stream_a_bank(mm.a, mm.m)?;
            let addr = a_region.ext_addr + mm.a_off * a_region.stride;
            let (mask, rides) = classify_dma(frames, mm.a, a_region.stride);
            body.dma(
                MicroOp::dma_load_shape(
                    bank,
                    addr,
                    mm.m as u16,
                    mm.k as u16,
                    a_region.stride as u16,
                )
                .with_row_off_a(0),
                mask,
                rides,
            );
            self.upsert_a_tenant(bank, mm.a, false, 0, mm.m);
            (bank, 0)
        } else {
            match self.bank_of_a(mm.a) {
                Some((b, true, off)) => (b, off),
                other => {
                    // The in-body A-load (plan Phase 5d-4 — the looped
                    // GDN's `x`): a non-stream, non-resident body read. The
                    // one-shot staged its region and pre-cleared the row-0
                    // windows; A-load it at row 0, iteration-invariant (the
                    // region address must not step with any frame — the
                    // nested one-shots' mask convention), re-executed per
                    // iteration (the body clobbers it — the time loop's state /
                    // intermediates sit at row 0). No eviction: the A-load
                    // overwrites the row-0 window, so no LIVE tenant may
                    // sit there (its data would be lost — the one-shot's
                    // pre-clear moved it off-chip).
                    ensure!(
                        other.is_none(),
                        "op {i}.{j}: the body matmul A tensor `{}` has a partial bank \
                         tenant — a body A-load of a non-stream region cannot ride the \
                         loop frame",
                        a_name
                    );
                    let region = self.plan.region(mm.a).ok_or_else(|| {
                        anyhow!("op {i}.{j}: the body A tensor `{}` has no region", a_name)
                    })?;
                    ensure!(
                        self.ext_written[mm.a as usize],
                        "op {i}.{j}: the body A tensor `{}` is not staged off-chip — the \
                         loop one-shot stages its region before the frame",
                        a_name
                    );
                    // A bank qualifies when every tenant overlapping the
                    // row-0 window `[0, m)` is dead (its data is never read
                    // again — the A-load overwrites it, no A-store). Drop
                    // the dead overlaps from the record so the tenant list
                    // stays consistent (the load's tenant replaces them).
                    let bank = [BANK_A0, BANK_A1]
                        .into_iter()
                        .find(|&b| {
                            self.banks[b as usize].iter().all(|ten| {
                                ten.row_off() >= mm.m || !self.needed_from(ten.tensor(), i)
                            })
                        })
                        .ok_or_else(|| {
                            anyhow!(
                                "op {i}.{j}: no A bank can hold the in-body A-load of \
                                 `{}` at row 0 ({} rows) — a live tenant occupies the \
                                 row-0 window",
                                a_name,
                                mm.m
                            )
                        })?;
                    let dead_overlaps: Vec<u32> = self.banks[bank as usize]
                        .iter()
                        .filter(|ten| ten.row_off() < mm.m)
                        .map(|ten| ten.tensor())
                        .collect();
                    for &t in &dead_overlaps {
                        self.drop_tenant(bank, t);
                    }
                    body.dma(
                        MicroOp::dma_load_shape(
                            bank,
                            region.ext_addr,
                            mm.m as u16,
                            mm.k as u16,
                            region.stride as u16,
                        )
                        .with_row_off_a(0),
                        // Mask 0xf (the unshifted form the nested one-shots
                        // carry — the masked value is DMA_FRAME_STEP_NONE):
                        // the region address must not step with any frame.
                        0xf,
                        Vec::new(),
                    );
                    let full = mm.m == region.rows && mm.k == region.cols;
                    self.upsert_a_tenant(bank, mm.a, full, 0, mm.m);
                    (bank, 0)
                }
            }
        };
        ensure!(
            a_off == 0,
            "op {i}.{j}: the body matmul A tenant `{}` sits at row {a_off} — the body \
             matmul reads its A operand at bank row 0",
            a_name
        );
        // The compute pair of the A bank. A resident accumulator
        // (`zero_acc = false`, plan Phase 5d-2): its C tenant was pre-
        // placed by the one-shot zero C-load (the level-0 one-shot above) —
        // validate it sits in the bank this matmul's compute pair writes,
        // and do NOT evict it (the tenant is the running sum) or re-place
        // it. A fresh C: clear the bank of the previous body op's tenants
        // (dead by construction — the body C outputs are consumed within
        // the iteration).
        let (w_bank, c_bank) = if a_bank == BANK_A1 {
            (BANK_W1, BANK_C1)
        } else {
            (BANK_W0, BANK_C0)
        };
        let resident = !mm.zero_acc;
        if resident {
            match self.bank_of_c(mm.c) {
                Some(b) if b == c_bank => {}
                Some(b) => bail!(
                    "op {i}.{j}: the resident accumulator `{}` sits in C bank {b}, \
                     the matmul's compute pair writes {c_bank}",
                    self.program.tensor(mm.c)?.name
                ),
                None => bail!(
                    "op {i}.{j}: the resident accumulator `{}` has no pre-placed C \
                     tenant — the one-shot zero C-load did not run",
                    self.program.tensor(mm.c)?.name
                ),
            }
        } else {
            self.evict_c(c_bank, i)?;
        }
        self.evict_w(w_bank)?;
        let b_region = self
            .plan
            .region(mm.b)
            .ok_or_else(|| anyhow!("op {i}.{j}: body B tensor {} has no region", mm.b))?;
        let (load, mask, rides) = if self.program.tensor(mm.b)?.domain == Domain::W {
            // A W-domain B: the W-load reads the block at block_addr(b_off)
            // (the stepping frame steps it by the region's block pitch per
            // iteration — the classification records the frames it rides;
            // the packed load unpacks the block at the layer's weight
            // precision, like the top-level W-loads).
            let base = match b_region.layout {
                RegionLayout::Dense => b_region.ext_addr,
                RegionLayout::HeadSliced { .. } => b_region.block_addr(mm.b_off),
                _ => bail!(
                    "op {i}.{j}: the body weight B tensor `{}` has no loadable region",
                    self.program.tensor(mm.b)?.name
                ),
            };
            let (mask, rides) = classify_w_load(frames, b_region)?;
            (
                MicroOp::dma_load_shape_packed(
                    w_bank,
                    base,
                    mm.k as u16,
                    mm.n as u16,
                    b_region.stride as u16,
                    mm.weight.dma_pack_flag(),
                ),
                mask,
                rides,
            )
        } else {
            // The stream B row-t W-load (the frame steps the address by the
            // region's row pitch per iteration; the classification records
            // the frames the B tensor rides — a stream of an enclosing level
            // steps with them too).
            let (mask, rides) = classify_dma(frames, mm.b, b_region.stride);
            (
                MicroOp::dma_load_shape(
                    w_bank,
                    b_region.ext_addr,
                    mm.k as u16,
                    mm.n as u16,
                    mm.n as u16,
                ),
                mask,
                rides,
            )
        };
        body.dma(load, mask, rides);
        // The compute's zero-accumulate flag: a fresh C zeroes on the first
        // k-tile write (fresh every iteration, doc §5.2); a resident
        // accumulator (`zero_acc = false`) carries — the C bank's RMW-add
        // branch accumulates into the pre-placed tenant across iterations.
        body.vec(MicroOp::compute(
            c_bank,
            mm.zero_acc,
            0,
            0,
            0,
            mm.m as u8,
            mm.n as u8,
            mm.k as u16,
        ));
        self.banks[w_bank as usize].push(Tenant::W {
            t: mm.b,
            off: 0,
            row_off: 0,
            rows: mm.k,
        });
        if !resident {
            self.banks[c_bank as usize].push(Tenant::C {
                t: mm.c,
                row_off: 0,
                rows: mm.m,
            });
        }
        Ok(())
    }

    /// The wide-C RMW body matmul (plan Phase 7b-2 — the looped flash's
    /// Loop B): a `zero_acc = false` resident accumulator whose C is WIDE
    /// (`n > pe_cols` — the C bank cannot hold a region row-wide). The
    /// running sum lives off-chip in the CSlot region (zero-staged at
    /// bundle build); per (m-tile, n-tile) strip the body C-loads the
    /// strip into the C bank, RMW-adds the head's A·B contribution (the
    /// compute's zero-acc flag clears — the C bank's RMW-add branch
    /// accumulates), and C-stores the strip back: the top-level `c_accum`
    /// off-chip RMW pattern (doc §4.2/§5.2), per iteration. No one-shot —
    /// iteration 0's strip C-loads read the zero staging, and the golden's
    /// resident carry (`data[c]` unproduced -> zero) agrees element-wise.
    ///
    /// The A operand is a **stream** (the packed `o8g` riding Loop B's
    /// frame — validated in `loop_body`): the per-m-tile A-loads read the
    /// frame-stepped block's rows `[a_off + m_off, +m_rows)` at bank row 0
    /// — the same classification the whole-row stream-A arm uses (`k =
    /// cols`, beat-aligned, window fits). The W operand is the head block's
    /// weight region: the per-(m-tile, n-tile) W sub-tile loads ride the
    /// stepping frame at the region's block pitch ([`classify_w_load`]).
    /// The strip C-loads/C-stores are iteration-invariant (y is no frame's
    /// stream — mask `DMA_FRAME_STEP_NONE`).
    fn body_matmul_rmw(
        &mut self,
        i: usize,
        j: usize,
        mm: &MatMul,
        body: &mut Body,
        frames: &[FrameCtx],
    ) -> Result<()> {
        let a_name = self.program.tensor(mm.a)?.name.clone();
        let a_region = self.plan.region(mm.a).ok_or_else(|| {
            anyhow!(
                "op {i}.{j}: the RMW body matmul's stream A `{}` has no region",
                a_name
            )
        })?;
        let a_bank = self.stream_a_bank(mm.a, mm.m)?;
        let (w_bank, c_bank) = if a_bank == BANK_A1 {
            (BANK_W1, BANK_C1)
        } else {
            (BANK_W0, BANK_C0)
        };
        // No pre-placed C tenant (no one-shot — the region is the carry):
        // clear the C bank's dead tenants and the W bank.
        self.evict_c(c_bank, i)?;
        self.evict_w(w_bank)?;
        let c_name = self.program.tensor(mm.c)?.name.clone();
        let c_region = self
            .plan
            .region(mm.c)
            .ok_or_else(|| anyhow!("op {i}.{j}: the RMW accumulator `{}` has no region", c_name))?;
        ensure!(
            matches!(c_region.layout, RegionLayout::CSlot),
            "op {i}.{j}: the RMW accumulator `{}` needs a CSlot region for the \
             strip C-loads/C-stores",
            c_name
        );
        let b_region = self
            .plan
            .region(mm.b)
            .ok_or_else(|| anyhow!("op {i}.{j}: body B tensor {} has no region", mm.b))?;
        ensure!(
            matches!(
                b_region.layout,
                RegionLayout::HeadSliced { .. } | RegionLayout::Dense
            ),
            "op {i}.{j}: the RMW body matmul's B tensor `{}` has no loadable weight \
             region",
            self.program.tensor(mm.b)?.name
        );
        let t = matmul_tiles(mm.m, mm.n, mm.k, self.cfg)?;
        ensure!(
            t.k_tiles == 1,
            "op {i}.{j}: the wide-C RMW body matmul ({},{},{}) must be a single k-tile",
            mm.m,
            mm.n,
            mm.k
        );
        // ---- the strip loop: per m-tile the A sub-tile loads once at bank
        // row 0 (the compute reads A at (0,0) — the sub-tile persists across
        // the n-tiles), per (m-tile, n-tile) the C strip RMW-adds and
        // stores. ----
        for mt in 0..t.m_tiles {
            let m_off = mt * t.m_t;
            let m_rows = (mm.m - m_off).min(t.m_t);
            // The A sub-tile (m_rows x k) at (a_off + m_off, 0) of the
            // frame-stepped block (k_off = 0 — single k-tile): the
            // classification steps it with the stream's frames (the golden's
            // row base agrees — cols == stride).
            let addr = a_region.ext_addr + (mm.a_off + m_off) * a_region.stride;
            let (mask, rides) = classify_dma(frames, mm.a, a_region.stride);
            body.dma(
                MicroOp::dma_load_shape(
                    a_bank,
                    addr,
                    m_rows as u16,
                    mm.k as u16,
                    a_region.stride as u16,
                )
                .with_row_off_a(0),
                mask,
                rides,
            );
            for nt in 0..t.n_tiles {
                let n_off = nt * t.n_t;
                let n_cols = (mm.n - n_off).min(t.n_t);
                // C-load the running-sum strip at (m_off, n_off) —
                // iteration-invariant (y is no frame's stream).
                let c_addr = c_region.elem_off(self.cfg, m_off, n_off);
                body.dma(
                    MicroOp::dma_load_shape(
                        c_bank,
                        c_addr,
                        m_rows as u16,
                        n_cols as u16,
                        c_region.stride as u16,
                    ),
                    0xf,
                    Vec::new(),
                );
                // W-load the (k x n_cols) sub-tile at (0, n_off) of the
                // head's block (the packed load unpacks at the layer's
                // weight precision; the classification steps the block with
                // the stepping frame at the region's block pitch).
                let base = match b_region.layout {
                    RegionLayout::Dense => b_region.ext_addr,
                    RegionLayout::HeadSliced { .. } => b_region.block_addr(mm.b_off),
                    _ => unreachable!("validated above"),
                };
                let col_off = packed_col_byte_off(n_off, mm.weight)?;
                let (wmask, wrides) = classify_w_load(frames, b_region)?;
                body.dma(
                    MicroOp::dma_load_shape_packed(
                        w_bank,
                        base + col_off,
                        mm.k as u16,
                        n_cols as u16,
                        b_region.stride as u16,
                        mm.weight.dma_pack_flag(),
                    ),
                    wmask,
                    wrides,
                );
                // The compute: the RMW-add onto the loaded strip (the
                // zero-acc flag clears — the accumulator carries).
                body.vec(MicroOp::compute(
                    c_bank,
                    false,
                    0,
                    0,
                    0,
                    m_rows as u8,
                    n_cols as u8,
                    mm.k as u16,
                ));
                // C-store the strip back to its slot.
                body.dma(
                    MicroOp::dma_store_shape(
                        c_bank,
                        c_addr,
                        m_rows as u16,
                        n_cols as u16,
                        c_region.stride as u16,
                    ),
                    0xf,
                    Vec::new(),
                );
            }
        }
        // ---- tenants ----
        // The A bank holds the last m-tile's sub-tile at row 0 (partial —
        // the region is canonical: a partial tenant is never lazily
        // re-stored (`evict_a*` stores full tenants only), and a frame-
        // stepped stream's A-store could not be addressed post-frame). The
        // W bank holds the last block sub-tile. The C bank holds the last
        // strip (the region is the canonical store — like the top-level
        // accumulating matmul's post-loop tenant).
        let m_rows_last = (mm.m - (t.m_tiles - 1) * t.m_t).min(t.m_t);
        self.upsert_a_tenant(a_bank, mm.a, false, 0, m_rows_last);
        self.banks[w_bank as usize].push(Tenant::W {
            t: mm.b,
            off: mm.b_off,
            row_off: 0,
            rows: mm.k,
        });
        self.banks[c_bank as usize].push(Tenant::C {
            t: mm.c,
            row_off: 0,
            rows: m_rows_last,
        });
        Ok(())
    }

    /// One body `Vec` (doc §5.2): the single-shot in-bank forms over the
    /// body tenants, with the stream operand's per-iteration DMA.
    fn body_vec(
        &mut self,
        i: usize,
        j: usize,
        v: &VecOp,
        body: &mut Body,
        streams: &[StreamSpec],
        frames: &[FrameCtx],
    ) -> Result<()> {
        match v.kind {
            // C read (src C bank) -> A write: the out tenant is placed by
            // the standard rules (a body A8 out is a full tenant when its
            // op view is the whole region); a stream out is always partial
            // (the bank holds one region row at a time) and is A-stored per
            // iteration — the tenant's rows packed into region row t.
            VecKind::ScaleShift => {
                let in1_name = self.program.tensor(v.in1)?.name.clone();
                let src = self.bank_of_c(v.in1).ok_or_else(|| {
                    anyhow!(
                        "op {i}.{j}: body ScaleShift in1 tensor `{in1_name}` is not in a C bank"
                    )
                })?;
                let region = self.plan.region(v.out).ok_or_else(|| {
                    anyhow!(
                        "op {i}.{j}: body ScaleShift out tensor {} has no region",
                        v.out
                    )
                })?;
                let stream = streams.iter().any(|s| s.tensor == v.out);
                // A tenant of the same tensor already in a bank is
                // overwritten in place (the loop state's decay write-back:
                // the op's m rows are the tenant's rows) — no new placement.
                let (dst, off) = match self.bank_of_a(v.out) {
                    Some((b, _, roff)) => {
                        ensure!(
                            roff + v.m <= self.cfg.a_slice_depth(),
                            "op {i}.{j}: body ScaleShift out tenant rows [{roff}, {}) \
                             exceed the A depth",
                            roff + v.m
                        );
                        (b, roff)
                    }
                    _ => {
                        let full = !stream && v.m == region.rows;
                        self.place_a_tenant(v.out, i, full, v.m)?
                    }
                };
                body.vec(
                    MicroOp::vec_post(dst, src, v.kind, v.shift, v.m as u16, v.n as u16)
                        .with_row_off_a(off as u16),
                );
                if stream {
                    // (rows = m, cols = n, stride = n): bank row `off+r`
                    // (the op's r-th output row, n bytes) packs into the
                    // region bytes [t*stride + r*n, ... + n) — region row t.
                    let (mask, rides) = classify_dma(frames, v.out, region.stride);
                    body.dma(
                        MicroOp::dma_store_shape(
                            dst,
                            region.ext_addr,
                            v.m as u16,
                            v.n as u16,
                            v.n as u16,
                        )
                        .with_row_off_a(off as u16),
                        mask,
                        rides,
                    );
                    self.ext_written[v.out as usize] = true;
                    // The A-store made the region canonical — drop the
                    // (partial) bank tenant: a later re-scan (an enclosing
                    // loop's one-shot staging, plan Phase 5d-4's looped GDN
                    // pass B reading the packed `o8` back) must see the
                    // stream as region-staged, not as a partial tenant the
                    // staging scan would reject.
                    self.drop_tenant(dst, v.out);
                } else {
                    self.ext_written[v.out as usize] = false;
                }
            }
            // The looped attention's per-head s -> p8 (plan Phase 6a):
            // the same C-read -> A-write shape as ScaleShift (src C bank,
            // dst A bank, the VEC_POST mode's Softmax branch — the pipe
            // runs the row max/sum/exp internally, one (m, n) pass over a
            // single-strip row). The out tenant placement and the stream
            // write-back are identical: a body-internal out (the fast
            // path's p8) is a full tenant with no DMA; a stream out is
            // partial and A-stored per iteration.
            VecKind::Softmax => {
                let in1_name = self.program.tensor(v.in1)?.name.clone();
                let src = self.bank_of_c(v.in1).ok_or_else(|| {
                    anyhow!("op {i}.{j}: body Softmax in1 tensor `{in1_name}` is not in a C bank")
                })?;
                let region = self.plan.region(v.out).ok_or_else(|| {
                    anyhow!(
                        "op {i}.{j}: body Softmax out tensor {} has no region",
                        v.out
                    )
                })?;
                let stream = streams.iter().any(|s| s.tensor == v.out);
                // A tenant of the same tensor already in a bank is
                // overwritten in place — no new placement.
                let (dst, off) = match self.bank_of_a(v.out) {
                    Some((b, _, roff)) => {
                        ensure!(
                            roff + v.m <= self.cfg.a_slice_depth(),
                            "op {i}.{j}: body Softmax out tenant rows [{roff}, {}) \
                             exceed the A depth",
                            roff + v.m
                        );
                        (b, roff)
                    }
                    _ => {
                        let full = !stream && v.m == region.rows;
                        self.place_a_tenant(v.out, i, full, v.m)?
                    }
                };
                let mut u = MicroOp::vec_post(dst, src, v.kind, v.shift, v.m as u16, v.n as u16)
                    .with_row_off_a(off as u16);
                // The decode KV bound (FLAG_KV_MASK, plan Phase 6c): the
                // looped decode's per-head Softmax (m = 1, n = max_seq <=
                // pe_cols under the loop gate). Same single-strip exactness
                // as the top-level single-block path — the uop's column
                // window starts at global column 0, so `col >= pos_offset + m`
                // is the exact unpopulated-cache-tail bound.
                if v.kv_mask {
                    u.flags |= FLAG_KV_MASK;
                }
                body.vec(u);
                if stream {
                    let (mask, rides) = classify_dma(frames, v.out, region.stride);
                    body.dma(
                        MicroOp::dma_store_shape(
                            dst,
                            region.ext_addr,
                            v.m as u16,
                            v.n as u16,
                            v.n as u16,
                        )
                        .with_row_off_a(off as u16),
                        mask,
                        rides,
                    );
                    self.ext_written[v.out as usize] = true;
                    self.drop_tenant(dst, v.out);
                } else {
                    self.ext_written[v.out as usize] = false;
                }
            }
            // The looped flash's KV-tile online softmax (plan Phase 7a):
            // the per-row expansion over the resident tenants. The score
            // tile (in1) sits in its C bank (the body S matmul's output —
            // the bank is stable across the KV iterations); the O_acc
            // accumulator (in2) was pre-registered at xb = x^1 by the
            // one-shot RESET (no RESET here — it ran before the frame);
            // the P8 tile (out) is placed at row 0 of the A bank whose
            // compute pair is xb (the body O matmul's C drain lands on the
            // accumulator — pair A0->C0, A1->C1, so the P8 bank is the q8
            // bank's opposite). One uop per query row: the pipe holds the
            // row state (m_i, l_i) across them, `ext_addr` carries the
            // accumulator width d_h.
            VecKind::FlashSoftmax => {
                let in1_name = self.program.tensor(v.in1)?.name.clone();
                let x = self.bank_of_c(v.in1).ok_or_else(|| {
                    anyhow!(
                        "op {i}.{j}: body FlashSoftmax score tensor `{in1_name}` is not in a \
                         C bank"
                    )
                })?;
                let xb = if x == BANK_C0 { BANK_C1 } else { BANK_C0 };
                let in2_name = self.program.tensor(v.in2)?.name.clone();
                match self.bank_of_c(v.in2) {
                    Some(b) => ensure!(
                        b == xb,
                        "op {i}.{j}: the flash O_acc `{in2_name}` sits in C bank {b}, the \
                         score tile's opposite is {xb} — the one-shot RESET did not run"
                    ),
                    None => bail!(
                        "op {i}.{j}: the flash O_acc `{in2_name}` has no C tenant — the \
                         one-shot RESET did not run"
                    ),
                }
                let d_h = self.program.tensor(v.in2)?.cols;
                let ab = if xb == BANK_C1 { BANK_A1 } else { BANK_A0 };
                ensure!(
                    v.m <= self.cfg.a_slice_depth(),
                    "op {i}.{j}: body FlashSoftmax P8 rows {} exceed the A slice depth {}",
                    v.m,
                    self.cfg.a_slice_depth()
                );
                // Place p8 at row 0 of ab: every tenant overlapping the
                // row-0 window is dead by construction (a body-internal
                // tensor keeps last_use 0; an earlier phase's tenants are
                // consumed) — drop the overlaps, no A-store.
                let dead: Vec<u32> = self.banks[ab as usize]
                    .iter()
                    .filter(|ten| ten.row_off() < v.m && !self.needed_from(ten.tensor(), i))
                    .map(|ten| ten.tensor())
                    .collect();
                for &t in &dead {
                    self.drop_tenant(ab, t);
                }
                for r in 0..v.m {
                    let mut u =
                        MicroOp::vec_post(ab, x, VecKind::FlashSoftmax, v.shift, 1, v.n as u16);
                    u.row_off_a = r as u16;
                    u.row_off_c = r as u16;
                    // The accumulator width d_h rides the free `ext_addr`
                    // (the pipe's `vec_pos` input), like the top-level form.
                    u.ext_addr = d_h;
                    body.vec(u);
                }
                // The P8 tenant: full at row 0 — the body O matmul reads
                // its A operand there (a_off == 0).
                self.upsert_a_tenant(ab, v.out, true, 0, v.m);
                self.ext_written[v.out as usize] = false;
            }
            // The looped flash's per-query-tile normalization (plan Phase
            // 7b): a body op of the enclosing head loop. in1 is the query
            // tile's O_acc accumulator — the C tenant the nested KV loop's
            // one-shot RESET registered at xb = x^1 — and the pipe's held
            // (m_i, l_i) row state carries from the KV loop's last
            // FlashSoftmax (the per-visit RESET cleared it at the KV
            // loop's entry). The out is the packed o8 stream: the op view
            // is m whole rows at the STATIC `pos` row window of the
            // frame-stepped head block — one per-tile A-store riding the
            // head frame (the validation's whole-block write-back rule:
            // n == cols, m whole rows).
            VecKind::FlashNormalize => {
                let in1_name = self.program.tensor(v.in1)?.name.clone();
                let src = self.bank_of_c(v.in1).ok_or_else(|| {
                    anyhow!(
                        "op {i}.{j}: body FlashNormalize O_acc `{in1_name}` is not in a C bank \
                         (the one-shot RESET did not run)"
                    )
                })?;
                let region = self.plan.region(v.out).ok_or_else(|| {
                    anyhow!(
                        "op {i}.{j}: body FlashNormalize out tensor {} has no region",
                        v.out
                    )
                })?;
                let stream = streams.iter().any(|s| s.tensor == v.out);
                ensure!(
                    stream,
                    "op {i}.{j}: the body FlashNormalize out must be a stream (the packed \
                     o8 — the per-tile write-back rides the head frame)"
                );
                ensure!(
                    v.n == region.cols,
                    "op {i}.{j}: the body FlashNormalize out ({} cols) must be the region's \
                     full width {}",
                    v.n,
                    region.cols
                );
                // A tenant of the same tensor already in a bank is
                // overwritten in place; otherwise place a partial tenant
                // (the bank holds the op's m rows; the store DMAs them to
                // the region's `pos` window).
                let (dst, off) = match self.bank_of_a(v.out) {
                    Some((b, _, roff)) => {
                        ensure!(
                            roff + v.m <= self.cfg.a_slice_depth(),
                            "op {i}.{j}: body FlashNormalize out tenant rows [{roff}, {}) \
                             exceed the A depth",
                            roff + v.m
                        );
                        (b, roff)
                    }
                    _ => self.place_a_tenant(v.out, i, false, v.m)?,
                };
                for r in 0..v.m {
                    let mut u = MicroOp::vec_post(
                        dst,
                        src,
                        VecKind::FlashNormalize,
                        v.shift,
                        1,
                        v.n as u16,
                    );
                    u.row_off_a = (off + r) as u16;
                    u.row_off_c = r as u16;
                    body.vec(u);
                }
                // The whole-block write-back: bank rows [off, off + m) pack
                // into region rows [pos, pos + m) at the frame-stepped
                // address (the classification steps the store with the head
                // frame — the golden's stream base + `pos` agrees).
                let addr = region.ext_addr + v.pos * region.stride;
                let (mask, rides) = classify_dma(frames, v.out, region.stride);
                body.dma(
                    MicroOp::dma_store_shape(dst, addr, v.m as u16, v.n as u16, v.n as u16)
                        .with_row_off_a(off as u16),
                    mask,
                    rides,
                );
                self.ext_written[v.out as usize] = true;
                // The A-store made the region canonical — drop the (partial)
                // bank tenant (the stream write-back rule above).
                self.drop_tenant(dst, v.out);
            }
            // Two-bank A read + A write on dst (out == in2, in place). in1
            // is either a stream — its row is A-loaded co-located above the
            // src bank's live tenants (no eviction — the live tenants are
            // the state / body data), one region row re-shaped to (m, n),
            // stride `n` in the region — or a bank tenant (a body-produced
            // operand read in place from its own bank, no DMA).
            VecKind::Add | VecKind::Sub => {
                let (dst, dst_off) = match self.bank_of_a(v.in2) {
                    Some((b, true, off)) => (b, off),
                    _ => bail!(
                        "op {i}.{j}: body {:?} in2 tensor {} is not a full bank tenant",
                        v.kind,
                        self.program.tensor(v.in2)?.name
                    ),
                };
                let src = if dst == BANK_A0 { BANK_A1 } else { BANK_A0 };
                let in1_name = self.program.tensor(v.in1)?.name.clone();
                let asrc_off = if streams.iter().any(|s| s.tensor == v.in1) {
                    let in1_region = self.plan.region(v.in1).ok_or_else(|| {
                        anyhow!("op {i}.{j}: body stream in1 tensor `{in1_name}` has no region")
                    })?;
                    let off = self.a_first_fit(src, v.m).ok_or_else(|| {
                        anyhow!(
                            "op {i}.{j}: no room above the live tenants of bank {src} for \
                             the stream A-load of `{in1_name}` ({} rows) — the state and \
                             stream co-location needs the A slice depth to hold both",
                            v.m
                        )
                    })?;
                    let (mask, rides) = classify_dma(frames, v.in1, in1_region.stride);
                    body.dma(
                        MicroOp::dma_load_shape(
                            src,
                            in1_region.ext_addr,
                            v.m as u16,
                            v.n as u16,
                            v.n as u16,
                        )
                        .with_row_off_a(off as u16),
                        mask,
                        rides,
                    );
                    self.upsert_a_tenant(src, v.in1, false, off, v.m);
                    off
                } else {
                    // A resident in1: read in place from its own bank, which
                    // must be the src bank (the pipe reads in1 and in2 from
                    // distinct A banks).
                    match self.bank_of_a(v.in1) {
                        Some((b, _, off)) if b == src => off,
                        Some((b, ..)) => bail!(
                            "op {i}.{j}: body {:?} in1 tensor `{in1_name}` sits in A bank \
                             {b} — the pipe reads in1 and in2 from distinct A banks \
                             (in2 is in {dst})",
                            v.kind
                        ),
                        None => bail!(
                            "op {i}.{j}: body {:?} in1 tensor `{in1_name}` is neither a \
                             stream nor a bank tenant",
                            v.kind
                        ),
                    }
                };
                body.vec(
                    MicroOp::vec_post(dst, src, v.kind, 0, v.m as u16, v.n as u16)
                        .with_row_off_a(dst_off as u16)
                        .with_row_off_asrc(asrc_off as u16),
                );
                let out_rows = self
                    .plan
                    .region(v.out)
                    .ok_or_else(|| {
                        anyhow!("op {i}.{j}: body vec out tensor {} has no region", v.out)
                    })?
                    .rows;
                self.upsert_a_tenant(dst, v.out, v.m == out_rows, dst_off, v.m);
                self.ext_written[v.out as usize] = false;
            }
            // A read (src A bank) -> C write: the in1 tenant may sit at a
            // row offset (co-location).
            VecKind::Extend => {
                ensure!(
                    v.pos == 0,
                    "op {i}.{j}: body Extend does not support an in1 row window \
                     (pos = {})",
                    v.pos
                );
                let (src, off) = if streams.iter().any(|s| s.tensor == v.in1) {
                    // The looped decode's K^T re-pack (plan Phase 6c): in1 is
                    // the persistent cache as a READ-ONLY row stream — A-load
                    // the op's `m` whole region rows (the cache group window)
                    // from the frame-stepped address into a partial tenant
                    // above the live tenants (no eviction: the stream is
                    // re-loaded every iteration; the tenant record only
                    // reserves the rows for the rest of the body, and the
                    // eviction path stores nothing back for a read-only
                    // stream). The frame classification steps the load with
                    // the cache's levels (the golden's row base agrees —
                    // cols == stride, the stream-operand rule).
                    let in1_name = self.program.tensor(v.in1)?.name.clone();
                    let in1_region = self.plan.region(v.in1).ok_or_else(|| {
                        anyhow!("op {i}.{j}: body Extend stream in1 `{in1_name}` has no region")
                    })?;
                    let (bank, off) = [BANK_A0, BANK_A1]
                        .into_iter()
                        .find_map(|b| self.a_first_fit(b, v.m).map(|off| (b, off)))
                        .ok_or_else(|| {
                            anyhow!(
                                "op {i}.{j}: no room in either A bank for the stream A-load \
                                 of `{in1_name}` ({} rows) — the cache window and the live \
                                 tenants need the A slice depth to hold both",
                                v.m
                            )
                        })?;
                    let (mask, rides) = classify_dma(frames, v.in1, in1_region.stride);
                    body.dma(
                        MicroOp::dma_load_shape(
                            bank,
                            in1_region.ext_addr,
                            v.m as u16,
                            v.n as u16,
                            v.n as u16,
                        )
                        .with_row_off_a(off as u16),
                        mask,
                        rides,
                    );
                    self.upsert_a_tenant(bank, v.in1, false, off, v.m);
                    (bank, off)
                } else {
                    match self.bank_of_a(v.in1) {
                        Some((b, true, off)) => (b, off),
                        _ => bail!(
                            "op {i}.{j}: body Extend in1 tensor {} is not a full bank tenant",
                            self.program.tensor(v.in1)?.name
                        ),
                    }
                };
                let dst = self.choose_c_bank(i, None)?;
                self.evict_c(dst, i)?;
                body.vec(
                    MicroOp::vec_post(dst, src, v.kind, 0, v.m as u16, v.n as u16)
                        .with_row_off_asrc(off as u16),
                );
                self.banks[dst as usize].push(Tenant::C {
                    t: v.out,
                    row_off: 0,
                    rows: v.m,
                });
            }
            // C read -> C write, in place (the gated decay carries its
            // factor on `scale_u`; the uop's shift slot is reserved-zero).
            VecKind::Scale => {
                let in1_name = self.program.tensor(v.in1)?.name.clone();
                let src = self.bank_of_c(v.in1).ok_or_else(|| {
                    anyhow!("op {i}.{j}: body Scale in1 tensor `{in1_name}` is not in a C bank")
                })?;
                body.vec(
                    MicroOp::vec_post(src, src, v.kind, 0, v.m as u16, v.n as u16)
                        .with_scale_u(v.shift),
                );
            }
            // C read -> C write, in place (the looped GDN's k̂ row norm —
            // the pipe runs the row-scale divider internally, the same
            // single-strip form as the top-level path). In place
            // (out == in1) and single-strip (n <= pe_cols — a wide staged
            // C would need the multi-strip protocol, unrollable only
            // outside a frame).
            VecKind::L2Norm => {
                let in1_name = self.program.tensor(v.in1)?.name.clone();
                ensure!(
                    v.out == v.in1,
                    "op {i}.{j}: body L2Norm must be in place (out == in1)"
                );
                ensure!(
                    v.n <= self.cfg.pe_cols,
                    "op {i}.{j}: body L2Norm width {} exceeds pe_cols={} — a wide \
                     staged C is unrollable only outside a frame",
                    v.n,
                    self.cfg.pe_cols
                );
                let src = self.bank_of_c(v.in1).ok_or_else(|| {
                    anyhow!("op {i}.{j}: body L2Norm in1 tensor `{in1_name}` is not in a C bank")
                })?;
                body.vec(MicroOp::vec_post(
                    src, src, v.kind, v.shift, v.m as u16, v.n as u16,
                ));
            }
            // RoPE head loop (column stream): the (m, n) head block rides
            // the frame stepping — the body runs at the iteration-0 column
            // 0, and the frame adds `iter · col_advance` to BOTH the A-load
            // and the A-store addresses (the stream's one DMA step, delta =
            // col_advance; both DMAs ride the frame, mask 0). Place a
            // partial tenant for the block, A-load it, rotate in the pipe
            // (dst = src — the pipe reads and writes the same bank at
            // `row + row_off_a`), and A-store the rotated block back. After
            // the frame the region is canonical (every column block stored
            // once): drop the tenant so later readers see the region, not
            // the stale iteration-0 block.
            VecKind::RoPE if !streams.iter().any(|s| s.tensor == v.in1) => {
                // The body-internal form (plan Phase 6a — the looped
                // attention's per-head q8 / per-group k8): the operand is a
                // resident A tenant — the earlier body op (the SS
                // quantization) placed it and the validation above checked
                // it. Rotate in place at the tenant's row offset: ONE vec
                // uop, NO DMAs (the tenant is already in the bank), no
                // tenant placement, no one-shots — safe at any nesting
                // depth. The region is never written (the body-internal
                // tensor is dead at the loop level; the bank tenant is
                // authoritative — the ext_written flag stays false like the
                // non-stream SS out path).
                let in1_name = self.program.tensor(v.in1)?.name.clone();
                let (dst, _, off) = self.bank_of_a(v.in1).ok_or_else(|| {
                    anyhow!("op {i}.{j}: body RoPE in1 tensor `{in1_name}` is not in an A bank")
                })?;
                ensure!(
                    off + v.m <= self.cfg.a_slice_depth(),
                    "op {i}.{j}: body RoPE tenant rows [{off}, {}) exceed the A depth",
                    off + v.m
                );
                body.vec(
                    rope_uop(dst, dst, v.m as u16, v.n as u16, v.n, v.off2, v.pos)
                        .with_row_off_a(off as u16),
                );
            }
            VecKind::RoPE => {
                // The column-stream form (the standalone RoPE head loop):
                // the (m, n) head block rides the frame stepping — the body
                // runs at the iteration-0 column 0, and the frame adds
                // `iter · col_advance` to BOTH the A-load and the A-store
                // addresses (the stream's one DMA step, delta = col_advance;
                // both DMAs ride the frame, mask 0). Place a partial tenant
                // for the block, A-load it, rotate in the pipe (dst = src —
                // the pipe reads and writes the same bank at `row +
                // row_off_a`), and A-store the rotated block back. After the
                // frame the region is canonical (every column block stored
                // once): drop the tenant so later readers see the region,
                // not the stale iteration-0 block.
                let region = self.plan.region(v.in1).ok_or_else(|| {
                    anyhow!(
                        "op {i}.{j}: body RoPE stream tensor {} has no region",
                        v.in1
                    )
                })?;
                ensure!(
                    matches!(region.layout, RegionLayout::ASlot | RegionLayout::Dense),
                    "op {i}.{j}: body RoPE stream tensor `{}` has a {:?} region — the \
                     block A-load/store need an ASlot or Dense region",
                    self.program.tensor(v.in1)?.name,
                    region.layout
                );
                let (dst, off) = match self.bank_of_a(v.in1) {
                    Some((b, _, roff)) => {
                        ensure!(
                            roff + v.m <= self.cfg.a_slice_depth(),
                            "op {i}.{j}: body RoPE tenant rows [{roff}, {}) exceed the A depth",
                            roff + v.m
                        );
                        (b, roff)
                    }
                    _ => self.place_a_tenant(v.in1, i, false, v.m)?,
                };
                let (mask, rides) = classify_dma(frames, v.in1, region.stride);
                body.dma(
                    MicroOp::dma_load_shape(
                        dst,
                        region.ext_addr,
                        v.m as u16,
                        v.n as u16,
                        region.stride as u16,
                    )
                    .with_row_off_a(off as u16),
                    mask,
                    rides.clone(),
                );
                body.vec(
                    rope_uop(dst, dst, v.m as u16, v.n as u16, v.n, v.off2, v.pos)
                        .with_row_off_a(off as u16),
                );
                body.dma(
                    MicroOp::dma_store_shape(
                        dst,
                        region.ext_addr,
                        v.m as u16,
                        v.n as u16,
                        region.stride as u16,
                    )
                    .with_row_off_a(off as u16),
                    mask,
                    rides,
                );
                self.ext_written[v.out as usize] = true;
                self.drop_tenant(dst, v.in1);
            }
            // The looped attention's K^T re-pack (plan Phase 6a): C -> C
            // on the two disjoint C banks (the uop validation requires
            // src != dst), writing v.n rows at row 0 of the opposite
            // bank. The forced dst eviction is silent: every body C
            // intermediate is dead at the loop level (last_use = 0 —
            // no top-level reference), so the dst bank holds only dead
            // tenants (evict_c bails on a live one).
            VecKind::Transpose => {
                let in1_name = self.program.tensor(v.in1)?.name.clone();
                let src = self.bank_of_c(v.in1).ok_or_else(|| {
                    anyhow!(
                        "op {i}.{j}: body Transpose in1 C tensor `{in1_name}` is not in a C bank"
                    )
                })?;
                let dst = if src == BANK_C0 { BANK_C1 } else { BANK_C0 };
                self.evict_c(dst, i)?;
                body.vec(MicroOp::vec_post(
                    dst, src, v.kind, 0, v.m as u16, v.n as u16,
                ));
                // The transpose writes `v.n` rows to the dst C bank.
                self.banks[dst as usize].push(Tenant::C {
                    t: v.out,
                    row_off: 0,
                    rows: v.n,
                });
            }
            _ => bail!(
                "op {i}.{j}: body vec kind {:?} is not supported (v1)",
                v.kind
            ),
        }
        Ok(())
    }

    /// Emit a strided W-load of a sub-tile of tensor `t` at the source
    /// packing `precision` (the weight tensor's own precision for a W
    /// region — Int8/Int4/Ternary bit-packed rows — or Int8 for the A8
    /// re-pack). The sub-tile is loaded at bank (0,0); the row pitch is the
    /// region's layout stride (packed for the weight regions). The packing
    /// mode rides the uop's `flags[1:0]` (see `DMA_PACK_*`): the DMA
    /// unpacker sign-extends each sub-byte element to the array's weight
    /// width, so a mixed-precision model keeps its 2x/4x DMA bandwidth
    /// savings on a wider array. The A8 re-pack is always an Int8 byte
    /// stream (`flags = 0`).
    fn w_load_sub(
        &mut self,
        w_bank: u8,
        t: u32,
        b_off: u32,
        st: SubTile,
        precision: Precision,
        i: usize,
    ) -> Result<()> {
        let region = self
            .plan
            .region(t)
            .ok_or_else(|| anyhow!("op {i}: weight tensor {t} has no region"))?;
        let base = match region.layout {
            RegionLayout::Dense => {
                ensure!(b_off == 0, "op {i}: b_off != 0 on a dense weight region");
                region.ext_addr
            }
            RegionLayout::HeadSliced { .. } => region.block_addr(b_off),
            // A->W re-pack: the A8 region's rows are the k index. `b_off`
            // is the stacked region's row window (the decode V cache's group
            // window): the base moves to region row `b_off` and the tile
            // reads from there — the compiler folds the offset into the
            // W-load's address (no new uop field).
            RegionLayout::ASlot => {
                ensure!(
                    b_off + st.row + st.rows <= region.rows,
                    "op {i}: re-pack rows [{}, {}) of tensor {t} exceed its {} rows \
                     (b_off = {})",
                    b_off + st.row,
                    b_off + st.row + st.rows,
                    region.rows,
                    b_off
                );
                region.ext_addr + b_off * region.stride
            }
            _ => bail!("op {i}: weight region of tensor {t} is not loadable"),
        };
        let col_off = packed_col_byte_off(st.col, precision)?;
        let addr = base + st.row * region.stride + col_off;
        self.uops.push(MicroOp::dma_load_shape_packed(
            w_bank,
            addr,
            st.rows as u16,
            st.cols as u16,
            region.stride as u16,
            precision.dma_pack_flag(),
        ));
        Ok(())
    }

    fn vec(&mut self, i: usize, v: &VecOp) -> Result<()> {
        vec_fit(v.kind, v.m, v.n, self.cfg)?;
        let in1_t = self.program.tensor(v.in1)?;
        // The strip-capable ops' `vec_fit` allows any width; when the region
        // is bank-wide (n <= pe_cols) it must still fit the banks it touches
        // (a non-square array can have pe_rows < n <= pe_cols, which the
        // strip path would also not serve — it needs a staged C region).
        if v.n <= self.cfg.pe_cols
            && matches!(
                v.kind,
                VecKind::ScaleShift
                    | VecKind::Silu
                    | VecKind::Relu2
                    | VecKind::Scale
                    | VecKind::SwiGLU
                    | VecKind::Extend
            )
        {
            let a_side = matches!(
                v.kind,
                VecKind::ScaleShift | VecKind::SwiGLU | VecKind::Extend
            );
            if a_side && (v.n > self.cfg.pe_rows || v.m > self.cfg.a_slice_depth()) {
                bail!(
                    "op {i}: {:?} region ({}x{}) does not fit bank-wide (n={} vs \
                     pe_rows={}, m vs A depth) and is not wide enough (n > pe_cols) \
                     to strip-schedule",
                    v.kind,
                    v.m,
                    v.n,
                    v.n,
                    self.cfg.pe_rows
                );
            }
            if v.m > self.cfg.c_slice_depth() {
                bail!(
                    "op {i}: {:?} region ({}x{}) rows exceed the C slice depth",
                    v.kind,
                    v.m,
                    v.n
                );
            }
        }
        match v.kind {
            // C read -> A write (byte).
            VecKind::ScaleShift | VecKind::Softmax => {
                ensure!(
                    in1_t.domain == Domain::C,
                    "op {i}: {:?} input must be C-domain",
                    v.kind
                );
                // Wide (cols > pe_cols) staged C region: strip-schedule
                // (doc §5.2). A narrow C input (incl. a narrow C-domain
                // output, which is bank-wide + finalize C-store) does not.
                if v.kind == VecKind::ScaleShift && v.n > self.cfg.pe_cols {
                    self.vec_strip_ss(i, v)?;
                } else if v.kind == VecKind::Softmax && v.n > self.cfg.pe_cols {
                    ensure!(
                        !v.kv_mask,
                        "op {i}: the decode KV mask needs a single-block softmax \
                         (n = {} > pe_cols = {}): the pipe's column index is uop-local, \
                         so the mask bound is only exact when the row window starts at \
                         global column 0",
                        v.n,
                        self.cfg.pe_cols
                    );
                    // Wide staged C -> A8: per-row multi-strip protocol.
                    self.vec_strip_softmax(i, v)?;
                } else {
                    // Bank-only live C: the pipe reads the resident row.
                    let src = self.bank_of_c(v.in1).ok_or_else(|| {
                        anyhow!("op {i}: in1 C tensor {} is not in a C bank", v.in1)
                    })?;
                    // The A dst may co-locate above a live tenant (doc
                    // §5.2): the pipe writes rows [row_off_a, row_off_a+m).
                    let (dst, off) = self.place_a_tenant(v.out, i, true, v.m)?;
                    let mut u =
                        MicroOp::vec_post(dst, src, v.kind, v.shift, v.m as u16, v.n as u16)
                            .with_row_off_a(off as u16);
                    // The decode KV bound (FLAG_KV_MASK): the pipe forces
                    // score columns >= pos_offset + m to i32::MIN. Only the
                    // single-block path carries it (the bound is exact only
                    // when the uop's column window starts at global column
                    // 0 — the wide-strip and flash-tile paths bail above /
                    // are never lowered with the flag set).
                    if v.kv_mask {
                        u.flags |= FLAG_KV_MASK;
                    }
                    self.uops.push(u);
                }
            }
            // C read -> C write (in place when out == in1).
            VecKind::Silu
            | VecKind::RmsNorm
            | VecKind::L2Norm
            | VecKind::Relu2
            | VecKind::Scale => {
                ensure!(
                    in1_t.domain == Domain::C,
                    "op {i}: {:?} input must be C-domain",
                    v.kind
                );
                if v.kind == VecKind::Scale {
                    ensure!(
                        v.out == v.in1,
                        "op {i}: Scale is in place on C (out == in1)"
                    );
                }
                if matches!(v.kind, VecKind::Silu | VecKind::Relu2 | VecKind::Scale)
                    && v.n > self.cfg.pe_cols
                {
                    self.vec_strip_silu(i, v)?;
                } else if matches!(v.kind, VecKind::RmsNorm | VecKind::L2Norm)
                    && v.n > self.cfg.pe_cols
                {
                    // Wide staged C, in place: per-row multi-strip protocol.
                    self.vec_strip_row_norm(i, v)?;
                } else {
                    let src = self.bank_of_c(v.in1).ok_or_else(|| {
                        anyhow!("op {i}: in1 C tensor {} is not in a C bank", v.in1)
                    })?;
                    let dst = if v.out == v.in1 {
                        src
                    } else {
                        let dst = self.choose_c_bank(i, Some(src))?;
                        self.evict_c(dst, i)?;
                        dst
                    };
                    self.uops.push(Self::vec_c_uop(v, dst, src, v.m, v.n));
                    // C tenants sit at row 0 (doc §5.2: C banks hold a
                    // single tenant by construction).
                    if self.tenant_in(dst, v.out).is_none() {
                        self.banks[dst as usize].push(Tenant::C {
                            t: v.out,
                            row_off: 0,
                            rows: v.m,
                        });
                    }
                }
            }
            // A read (src) -> C write (dst), sign-extend.
            VecKind::Extend => {
                ensure!(
                    in1_t.domain == Domain::A8,
                    "op {i}: Extend input must be A8"
                );
                if v.n > self.cfg.pe_cols {
                    // The C output is wide (staged): strip-schedule.
                    self.vec_strip_extend(i, v)?;
                } else {
                    // The A src tenant may sit at a row offset (co-location):
                    // the pipe reads rows [row_off_asrc, row_off_asrc+m).
                    let (src, asrc_off) = match self.bank_of_a(v.in1) {
                        Some((b, true, off)) => {
                            ensure!(
                                v.pos == 0,
                                "op {i}: Extend in1 row window (pos = {}) on a bank-resident \
                                 operand — the window only applies to a region A-load",
                                v.pos
                            );
                            (b, off)
                        }
                        _ => {
                            // Partial or absent: place + A-load the full
                            // region at the tenant's row offset. `pos` is the
                            // in1 row window (the decode K cache's stacked
                            // group window): the A-load's off-chip source
                            // starts at region row `pos`.
                            let (b, off) = self.place_a(i, v.m)?;
                            self.ensure_a_staged(v.in1, i)?;
                            self.a_load_full(v.in1, b, off, v.m, v.pos)?;
                            // A windowed load holds only the window: the
                            // tenant is partial (a full mark would A-store
                            // the window to region row 0 if ever staged).
                            self.upsert_a_tenant(b, v.in1, v.pos == 0, off, v.m);
                            (b, off)
                        }
                    };
                    let dst = self.choose_c_bank(i, None)?;
                    self.evict_c(dst, i)?;
                    self.uops.push(
                        MicroOp::vec_post(dst, src, v.kind, 0, v.m as u16, v.n as u16)
                            .with_row_off_asrc(asrc_off as u16),
                    );
                    self.banks[dst as usize].push(Tenant::C {
                        t: v.out,
                        row_off: 0,
                        rows: v.m,
                    });
                }
            }
            // (m,n) C read -> (n,m) C write, disjoint banks.
            VecKind::Transpose => {
                let src = self
                    .bank_of_c(v.in1)
                    .ok_or_else(|| anyhow!("op {i}: in1 C tensor {} is not in a C bank", v.in1))?;
                let dst = if src == BANK_C0 { BANK_C1 } else { BANK_C0 };
                self.evict_c(dst, i)?;
                self.uops.push(MicroOp::vec_post(
                    dst, src, v.kind, 0, v.m as u16, v.n as u16,
                ));
                // The transpose writes `v.n` rows to the dst C bank.
                self.banks[dst as usize].push(Tenant::C {
                    t: v.out,
                    row_off: 0,
                    rows: v.n,
                });
            }
            // gate from the src C bank, up from the dst A bank (overwritten
            // in place: out == in2).
            VecKind::SwiGLU => {
                ensure!(
                    in1_t.domain == Domain::C,
                    "op {i}: SwiGLU gate must be C-domain"
                );
                ensure!(
                    v.out == v.in2,
                    "op {i}: SwiGLU must overwrite its up operand (out == in2)"
                );
                if v.n > self.cfg.pe_cols {
                    // Wide staged gate: strip-schedule.
                    self.vec_strip_swiglu(i, v)?;
                } else {
                    let src = self.bank_of_c(v.in1).ok_or_else(|| {
                        anyhow!("op {i}: SwiGLU gate tensor {} is not in a C bank", v.in1)
                    })?;
                    // The up (dst A bank) tenant may sit at a row offset:
                    // the pipe reads and writes the dst bank at
                    // [row_off_a, row_off_a+m).
                    let (dst, off) = match self.bank_of_a(v.in2) {
                        Some((b, true, roff)) => (b, roff),
                        _ => {
                            let (b, off) = self.place_a(i, v.m)?;
                            self.ensure_a_staged(v.in2, i)?;
                            self.a_load_full(v.in2, b, off, v.m, 0)?;
                            (b, off)
                        }
                    };
                    self.uops.push(
                        MicroOp::vec_post(dst, src, v.kind, 0, v.m as u16, v.n as u16)
                            .with_row_off_a(off as u16),
                    );
                    self.upsert_a_tenant(dst, v.out, true, off, v.m);
                    // The up row is rewritten in the bank (region width),
                    // so the bank is now ahead of any staged copy: drop
                    // the staging flag so the next store re-stages it.
                    self.ext_written[v.out as usize] = false;
                }
            }
            // A read + A write, in place (the per-head RoPE region at
            // column off1 of the tensor).
            VecKind::RoPE => {
                ensure!(in1_t.domain == Domain::A8, "op {i}: RoPE input must be A8");
                ensure!(
                    v.out == v.in1 && v.in2 == v.in1,
                    "op {i}: RoPE is in place (in1 == in2 == out)"
                );
                match self.bank_of_a(v.in1) {
                    // In-bank single-shot: a full tenant at bank row 0 (the
                    // RoPE uop forces its row offsets to 0 — its w1/w5 slots
                    // carry the FREQ class / rope_dim / pos) and column 0
                    // (the pipe's A read has no column offset), the region
                    // is the tenant's whole row (n == d_h <= pe_rows), and
                    // the region is not staged yet — the bank is the sole
                    // authoritative copy (a staged region is canonical
                    // off-chip, and a full re-store after the in-bank
                    // mutation could clobber newer columns held by a
                    // partial tenant of the same tensor in the other
                    // bank). Gated off, the op goes through the
                    // load/rotate/store strip path, which is always
                    // consistent with the off-chip copy.
                    Some((b, true, 0)) if v.off1 == 0 && !self.ext_written[v.in1 as usize] => {
                        self.uops
                            .push(rope_uop(b, b, v.m as u16, v.n as u16, v.n, v.off2, v.pos));
                        // In place: the tenant keeps its range.
                        self.upsert_a_tenant(b, v.out, true, 0, v.m);
                    }
                    // Sub-view (off1 > 0), co-located (row offset), or not
                    // resident: strip-schedule (A-load the strip at the
                    // column offset into row 0, rotate, A-store it back).
                    _ => self.vec_strip_rope(i, v)?,
                }
            }
            // Two-bank A read (src, dst) + A write on dst (out == in2):
            // the residual Add and its exact mirror Sub (y = in1 - in2).
            VecKind::Add | VecKind::Sub => {
                ensure!(
                    in1_t.domain == Domain::A8,
                    "op {i}: {:?} in1 must be A8",
                    v.kind
                );
                ensure!(
                    self.program.tensor(v.in2)?.domain == Domain::A8,
                    "op {i}: {:?} in2 must be A8",
                    v.kind
                );
                ensure!(
                    v.out == v.in2,
                    "op {i}: {:?} must overwrite its in2 operand (out == in2)",
                    v.kind
                );
                if v.n <= self.cfg.pe_rows {
                    // In-bank: both operands as full rows in two distinct
                    // A banks, one pipe pass over m rows. Each operand
                    // addresses its own bank's tenant row offset (doc
                    // §5.2): the pipe reads in2 at `v_row + row_off_a`
                    // (the dst bank) and in1 at `v_row + row_off_asrc`
                    // (the src bank), and writes the sum at `row_off_a`.
                    let (dst, dst_off) = match self.bank_of_a(v.in2) {
                        Some((b, true, off)) => (b, off),
                        _ => {
                            let (b, off) = self.place_a(i, v.m)?;
                            self.ensure_a_staged(v.in2, i)?;
                            self.a_load_full(v.in2, b, off, v.m, 0)?;
                            (b, off)
                        }
                    };
                    let src = if dst == BANK_A0 { BANK_A1 } else { BANK_A0 };
                    let asrc_off = match self.bank_of_a(v.in1) {
                        Some((b, true, off)) if b != dst => off,
                        _ => {
                            // Resident in the dst bank (or absent): stage
                            // the region first (the lazy A-store reads the
                            // dst-bank tenant), then drop that copy — the
                            // tenant is re-created in the src bank — and
                            // A-load the full region at the src bank's
                            // row 0.
                            self.ensure_a_staged(v.in1, i)?;
                            self.drop_tenant(dst, v.in1);
                            self.evict_a(src, i)?;
                            self.a_load_full(v.in1, src, 0, v.m, 0)?;
                            0
                        }
                    };
                    self.uops.push(
                        MicroOp::vec_post(dst, src, v.kind, 0, v.m as u16, v.n as u16)
                            .with_row_off_a(dst_off as u16)
                            .with_row_off_asrc(asrc_off as u16),
                    );
                    self.upsert_a_tenant(dst, v.out, true, dst_off, v.m);
                    self.upsert_a_tenant(src, v.in1, true, asrc_off, v.m);
                    // The dst row is rewritten in the bank (region width),
                    // so the bank is now ahead of any staged copy: drop
                    // the staging flag so the next store re-stages it.
                    self.ext_written[v.out as usize] = false;
                } else {
                    self.vec_strip_two_a(i, v, v.kind)?;
                }
            }
            // C read (x, `src` bank) + C write (y, `dst` bank) over the m
            // axis, depthwise K taps (K = `shift` in 1..=4): the K x n
            // Int8 weight rows (in2, a W tensor) preload into the A bank
            // mirrored on `src` during the V_WL preamble. In place when
            // `out == in1` (legal for every K: the C read latches the
            // row before the C write of the previous row).
            VecKind::Conv1D => self.vec_conv1d(i, v)?,
            // Flash Attention: the query-tile region expands into
            // per-row uops (one query row per uop; doc §2.2/§5.1).
            VecKind::FlashSoftmax | VecKind::FlashNormalize => {
                ensure!(
                    !v.kv_mask,
                    "op {i}: the decode KV mask is not lowered on the flash path \
                     (the per-tile column index is tile-local, so the mask bound is \
                     only exact for a window starting at global column 0)"
                );
                self.vec_flash(i, v)?
            }
        }
        Ok(())
    }

    /// The Flash Attention ops (doc §2.2/§4.3/§5.1): expand the
    /// query-tile `FlashSoftmax`/`FlashNormalize` VecOp into per-row
    /// uops (m = 1 — the pipe holds the row state (m_i, l_i) in
    /// `v_mx`/`v_se` across them, cleared by the `VEC_FLAG_RESET` uop
    /// the first `FlashSoftmax` of a query tile emits).
    ///
    /// `FlashSoftmax` (in1 = the B_r x B_c score tile, in2 = the query
    /// tile's O_acc accumulator, out = the B_r x B_c P8 tile; `shift`
    /// = smx_shift): the score tile lives in the C bank `X` (the S
    /// matmul's C bank — stable across the KV tiles: q8 stays resident
    /// and the occupancy pattern repeats). The O_acc accumulator lives
    /// in the opposite C bank `xb = X ^ 1` (the dual-C-bank pattern:
    /// each FS uop reads its score row from `X` and rescales the
    /// accumulator row in place on `xb`), and the P8 tile A-stores to
    /// `place_a`'s choice. The first FS op of a query tile emits the
    /// RESET uop, evicts `xb` and registers the O_acc tenant at its row
    /// 0; the later FS ops of the tile hold the row state and must see
    /// the same `xb` (a moved S bank bails — the rescale would target
    /// the wrong bank).
    ///
    /// `FlashNormalize` (in1 = O_acc, out = the head's single
    /// (m, d_h) o8 A8 tensor; `shift` = o_shift, `pos` = the query
    /// tile's row base): reads each O_acc row from its C bank, runs
    /// the pipe's 33-step divider (q = recip32(2^32, l_i), the smx
    /// configuration) and writes the normalized Int8 row to the o8 A
    /// tenant at `row_off + pos + r`.
    fn vec_flash(&mut self, i: usize, v: &VecOp) -> Result<()> {
        match v.kind {
            VecKind::FlashSoftmax => self.vec_flash_softmax(i, v),
            _ => self.vec_flash_normalize(i, v),
        }
    }

    fn vec_flash_softmax(&mut self, i: usize, v: &VecOp) -> Result<()> {
        let in1_t = self.program.tensor(v.in1)?;
        ensure!(
            in1_t.domain == Domain::C,
            "op {i}: FlashSoftmax score input must be C-domain"
        );
        ensure!(
            v.in2 != crate::program::NO_TENSOR,
            "op {i}: FlashSoftmax needs the O_acc accumulator (in2)"
        );
        let in2_t = self.program.tensor(v.in2)?;
        ensure!(
            in2_t.domain == Domain::C,
            "op {i}: FlashSoftmax O_acc input must be C-domain"
        );
        ensure!(
            self.program.tensor(v.out)?.domain == Domain::A8,
            "op {i}: FlashSoftmax P8 output must be A8"
        );
        let d_h = in2_t.cols;
        // d_h rides the uop's `ext_addr` slot (the pipe's `vec_pos`
        // input), encoded in `w5[31:24]` (8 bits).
        ensure!(
            d_h < 256,
            "op {i}: flash accumulator width d_h={d_h} exceeds the uop ext_addr slot (8 bits)"
        );

        // The score tile's C bank (the S matmul's output bank).
        let x = self
            .bank_of_c(v.in1)
            .ok_or_else(|| anyhow!("op {i}: flash score tensor {} is not in a C bank", v.in1))?;
        let xb = if x == BANK_C0 { BANK_C1 } else { BANK_C0 };

        // The P8 tile's A tenant (the per-uop write row is its offset).
        let (ab, p8_off) = match self.bank_of_a(v.out) {
            Some((b, true, off)) => (b, off),
            _ => self.place_a_tenant(v.out, i, true, v.m)?,
        };

        // The O_acc tenant pins the query tile's accumulator bank.
        let acc_bank = [BANK_C0, BANK_C1]
            .into_iter()
            .find(|&b| matches!(self.tenant_in(b, v.in2), Some(Tenant::C { .. })));
        match acc_bank {
            // First FS op of the query tile: clear the opposite bank,
            // register the O_acc tenant at its row 0 and emit the RESET
            // uop (the pipe's row state starts at (i32::MIN, 0) — the
            // golden's fresh state; the first tile's alpha = 0 zeroes
            // the untouched accumulator bank on top of that).
            None => {
                self.evict_c(xb, i)?;
                self.banks[xb as usize].push(Tenant::C {
                    t: v.in2,
                    row_off: 0,
                    rows: v.m,
                });
                self.uops.push(MicroOp::vec_post_mode(
                    ab,
                    x,
                    VecKind::FlashSoftmax,
                    VEC_FLAG_RESET,
                    0,
                    1,
                    0,
                ));
            }
            // A later KV tile: the S bank must not have moved (the O_acc
            // bank is its opposite — the rescale targets the opposite).
            Some(b) => ensure!(
                b == xb,
                "op {i}: the flash score tile's C bank moved across KV \
                 tiles (the O_acc tenant sits in {b}, the score tile in \
                 {x}) — the FlashSoftmax O_acc rescale targets the score \
                 bank's opposite"
            ),
        }

        for r in 0..v.m {
            let mut u = MicroOp::vec_post(ab, x, VecKind::FlashSoftmax, v.shift, 1, v.n as u16);
            u.row_off_a = (p8_off + r) as u16;
            u.row_off_c = r as u16;
            // The accumulator width d_h rides the free `ext_addr`
            // (the pipe's `vec_pos` input): the O_acc rescale write
            // masks its slices < d_h (the score width is `n`).
            u.ext_addr = d_h;
            self.uops.push(u);
        }
        Ok(())
    }

    fn vec_flash_normalize(&mut self, i: usize, v: &VecOp) -> Result<()> {
        let in1_t = self.program.tensor(v.in1)?;
        ensure!(
            in1_t.domain == Domain::C,
            "op {i}: FlashNormalize O_acc input must be C-domain"
        );
        ensure!(
            self.program.tensor(v.out)?.domain == Domain::A8,
            "op {i}: FlashNormalize output must be A8"
        );

        // The O_acc row's C bank (the accumulator tenant's bank).
        let src = self
            .bank_of_c(v.in1)
            .ok_or_else(|| anyhow!("op {i}: flash O_acc tensor {} is not in a C bank", v.in1))?;

        // The head's o8 A tenant: one full (m, d_h) tenant the per-tile
        // FN uops write their query rows into (row_off + pos + r). It must
        // sit ABOVE the row-0 A-operand window ([0, m_t), m_t <= pe_rows):
        // the Q/S/O matmuls keep A-loading their operands at bank rows
        // [0, m_t) across the query tiles, which would overwrite an o8
        // placed at row 0 (the head-boundary A-store would then capture the
        // clobbered rows). `place_a_windowed` parks it above the window and
        // reuses the previous head's (A-stored) o8 rows.
        let (dst, o8_off) = match self.bank_of_a(v.out) {
            Some((b, true, off)) => (b, off),
            _ => {
                let rows = self.program.tensor(v.out)?.rows;
                let (b, off) = self.place_a_windowed(i, rows, self.cfg.pe_rows)?;
                self.upsert_a_tenant(b, v.out, true, off, rows);
                (b, off)
            }
        };

        for r in 0..v.m {
            let mut u =
                MicroOp::vec_post(dst, src, VecKind::FlashNormalize, v.shift, 1, v.n as u16);
            u.row_off_a = (o8_off + v.pos + r) as u16;
            u.row_off_c = r as u16;
            self.uops.push(u);
        }

        // Head-boundary staging: a mid-head eviction (a later query tile's
        // projection A-load sharing this bank) A-stores a *partial* o8 and
        // sets `ext_written`, so pass B's `ensure_a_staged` would skip the
        // re-store and the Y matmul would A-load stale rows. A-store the
        // full region here — unconditionally, at the head's last query
        // tile (the next flash op of another o8, or none) — so the ext
        // image is exact before pass B.
        let next_flash = self.sub.ops[i + 1..].iter().find_map(|op| match op {
            PrimOp::Vec(w) if matches!(w.kind, VecKind::FlashSoftmax | VecKind::FlashNormalize) => {
                Some(w.out)
            }
            _ => None,
        });
        if next_flash != Some(v.out) {
            self.a_store(v.out, dst, o8_off)?;
        }
        Ok(())
    }

    // ---- strip scheduling (doc §5.2) -------------------------------------

    /// The strip geometry (m_s, n_s) of an element-wise vec op: the C-read
    /// side is width-limited by `pe_cols`; the A side (an A read or an A
    /// write) additionally by `pe_rows`; rows by the slice depths of the
    /// banks the strip touches. `vec_fit` guarantees all are >= 1.
    fn strip_shape(&self, kind: VecKind, m: u32, n: u32) -> (u32, u32) {
        // RoPE never reaches this: it is single-shot (see vec_strip_rope).
        let a_side = matches!(
            kind,
            VecKind::ScaleShift | VecKind::SwiGLU | VecKind::Extend | VecKind::Add
        );
        let mut n_s = n.min(self.cfg.pe_cols);
        let mut m_s = m.min(self.cfg.c_slice_depth());
        if a_side {
            n_s = n_s.min(self.cfg.pe_rows);
            m_s = m_s.min(self.cfg.a_slice_depth());
        }
        (m_s, n_s)
    }

    /// The `VEC_POST` uop for the in-place C family (`Silu`/`Relu2`/
    /// `Scale`): `Scale` carries its factor and `Silu` its signed input
    /// rescale exponent (two's complement) on `scale_u` — the uop's `shift`
    /// slot is reserved-zero for both and checked at decode; the others
    /// carry `v.shift` directly. Legacy `Silu` ops (`v.shift = 0`) encode
    /// identically to the plain form (`scale_u = 0`).
    fn vec_c_uop(v: &VecOp, dst: u8, src: u8, m: u32, n: u32) -> MicroOp {
        if v.kind == VecKind::Scale || v.kind == VecKind::Silu {
            MicroOp::vec_post(dst, src, v.kind, 0, m as u16, n as u16).with_scale_u(v.shift)
        } else {
            MicroOp::vec_post(dst, src, v.kind, v.shift, m as u16, n as u16)
        }
    }

    /// The C bank for a strip-scheduled vec op: reuse the bank holding the
    /// C tensor's tenant (the producer's last strip), else a free C bank
    /// (a dead tenant is evicted store-free).
    fn c_bank_for(&mut self, t: u32, i: usize) -> Result<u8> {
        match self.bank_of_c(t) {
            Some(b) => Ok(b),
            None => {
                let b = self.choose_c_bank(i, None)?;
                self.evict_c(b, i)?;
                Ok(b)
            }
        }
    }

    /// Wide-strip in-place row normalization (`RmsNorm`/`L2Norm`) over a
    /// staged (CSlot) C region (doc §4.3/§5.2): per row, `RESET` the row
    /// scalar, C-load + `ACCUM` each n-strip (pass 1, `ss += Σx²`), run the
    /// divider once (`COMPUTE`, carrying the full row width `n` — the RmsNorm
    /// dividend `n·2^40` uses it, the L2Norm dividend `2^40` does not), then
    /// C-load + `APPLY` + C-store each n-strip (pass 2,
    /// `y = clamp8(x·r >> 20)`). The scalar row state is held in pipe
    /// registers across the strip uops. The per-row body is rolled into one
    /// hardware loop — every DMA in it steps by the region stride per row —
    /// so an `m`-row region costs one body of uops.
    fn vec_strip_row_norm(&mut self, i: usize, v: &VecOp) -> Result<()> {
        ensure!(
            v.out == v.in1,
            "op {i}: wide {:?} must be in place (out == in1)",
            v.kind
        );
        let region = self
            .plan
            .region(v.in1)
            .ok_or_else(|| anyhow!("op {i}: staged C tensor {} has no region", v.in1))?
            .clone();
        ensure!(
            matches!(region.layout, RegionLayout::CSlot),
            "op {i}: wide {:?} needs a CSlot region",
            v.kind
        );
        let cfg = self.cfg;
        let n_s = cfg.pe_cols; // strip width (C-side: words per bank row)
        let c_bank = self.c_bank_for(v.in1, i)?;
        let n = v.n;
        let n_strips = n.div_ceil(n_s);
        let count = v.m;
        let delta = region.stride; // every DMA in the body steps by this per row

        let build = |row: u32| -> Body {
            let mut b = Body::new();
            b.vec(MicroOp::vec_post_mode(
                c_bank,
                c_bank,
                v.kind,
                VEC_FLAG_RESET,
                0,
                1,
                n_s as u16,
            ));
            // Pass 1: accumulate ss across the strips.
            for s in 0..n_strips {
                let col = s * n_s;
                let cols = (n - col).min(n_s);
                let addr = region.elem_off(cfg, row, col);
                b.dma_uop(
                    MicroOp::dma_load_shape(c_bank, addr, 1, cols as u16, region.stride as u16),
                    delta,
                );
                b.vec(MicroOp::vec_post_mode(
                    c_bank,
                    c_bank,
                    v.kind,
                    VEC_FLAG_ACCUM,
                    0,
                    1,
                    cols as u16,
                ));
            }
            // One division + isqrt per row (the dividend carries the full n).
            b.vec(MicroOp::vec_post_mode(
                c_bank,
                c_bank,
                v.kind,
                VEC_FLAG_COMPUTE,
                0,
                1,
                n as u16,
            ));
            // Pass 2: scale + store each strip.
            for s in 0..n_strips {
                let col = s * n_s;
                let cols = (n - col).min(n_s);
                let addr = region.elem_off(cfg, row, col);
                b.dma_uop(
                    MicroOp::dma_load_shape(c_bank, addr, 1, cols as u16, region.stride as u16),
                    delta,
                );
                b.vec(MicroOp::vec_post_mode(
                    c_bank,
                    c_bank,
                    v.kind,
                    VEC_FLAG_APPLY,
                    0,
                    1,
                    cols as u16,
                ));
                let saddr = region.elem_off(cfg, row, col);
                b.dma_uop(
                    MicroOp::dma_store_shape(c_bank, saddr, 1, cols as u16, region.stride as u16),
                    delta,
                );
            }
            b
        };
        // Roll the per-row body into one loop (every DMA shares `delta`).
        let probe = build(0);
        if count >= 2 && probe.uniform_step() {
            self.uops.push(MicroOp::loop_begin(count, delta));
            self.uops.extend(probe.uops);
            self.uops.push(MicroOp::loop_end());
        } else {
            for r in 0..count {
                let b = build(r);
                self.uops.extend(b.uops);
            }
        }
        if self.tenant_in(c_bank, v.out).is_none() {
            // The C bank holds the final row of the sweep.
            self.banks[c_bank as usize].push(Tenant::C {
                t: v.out,
                row_off: 0,
                rows: 1,
            });
        }
        self.ext_written[v.out as usize] = true;
        // The strip stores above already staged the whole region, so the
        // finalize full-region C-store must not repeat it: the C bank holds
        // one strip at a time, and a store wider than `pe_cols` would read
        // past the bank row (doc §5.2).
        if v.out == self.sub.output {
            self.output_c_stored = true;
        }
        Ok(())
    }

    /// Wide-strip `Softmax` over a staged (CSlot) C region with an A8
    /// (ASlot) output (doc §4.3/§5.2): per row, `RESET`, C-load + `ACCUM`
    /// each strip (pass 1, global row max), C-load + `ACCUM_SE` each strip
    /// (pass 2, global exp sum), one division (`COMPUTE`, full row width),
    /// then C-load + `APPLY` + A-store each strip (pass 3, normalize). The
    /// per-row body is rolled into one hardware loop only when the C region
    /// and A region share a row stride (every DMA must step by the same byte
    /// delta); otherwise it is emitted per row, unrolled.
    fn vec_strip_softmax(&mut self, i: usize, v: &VecOp) -> Result<()> {
        let c_region = self
            .plan
            .region(v.in1)
            .ok_or_else(|| anyhow!("op {i}: staged C tensor {} has no region", v.in1))?
            .clone();
        let a_region = self
            .plan
            .region(v.out)
            .ok_or_else(|| anyhow!("op {i}: A8 tensor {} has no region", v.out))?
            .clone();
        ensure!(
            matches!(c_region.layout, RegionLayout::CSlot),
            "op {i}: wide Softmax needs a CSlot input region"
        );
        ensure!(
            matches!(a_region.layout, RegionLayout::ASlot),
            "op {i}: wide Softmax needs an ASlot output region"
        );
        let cfg = self.cfg;
        // Strip width bounded by both the C read (pe_cols) and the A write
        // (pe_rows): the pipe's A write has no column offset, so a strip
        // must fit one A bank row.
        let n_s = cfg.pe_cols.min(cfg.pe_rows);
        let c_bank = self.c_bank_for(v.in1, i)?;
        let a_bank = self.choose_a_bank(i)?;
        self.evict_a(a_bank, i)?;
        let n = v.n;
        let shift = v.shift;
        let n_strips = n.div_ceil(n_s);
        let count = v.m;
        // The body's DMAs step by the C stride (C-loads) and the A stride
        // (A-stores): rollable only when they agree.
        let rollable = c_region.stride == a_region.stride;
        let delta = c_region.stride;

        let build = |row: u32| -> Body {
            let mut b = Body::new();
            b.vec(MicroOp::vec_post_mode(
                a_bank,
                c_bank,
                VecKind::Softmax,
                VEC_FLAG_RESET,
                shift,
                1,
                n_s as u16,
            ));
            // Pass 1: global row max across the strips.
            for s in 0..n_strips {
                let col = s * n_s;
                let cols = (n - col).min(n_s);
                let caddr = c_region.elem_off(cfg, row, col);
                b.dma_uop(
                    MicroOp::dma_load_shape(c_bank, caddr, 1, cols as u16, c_region.stride as u16),
                    c_region.stride,
                );
                b.vec(MicroOp::vec_post_mode(
                    a_bank,
                    c_bank,
                    VecKind::Softmax,
                    VEC_FLAG_ACCUM,
                    shift,
                    1,
                    cols as u16,
                ));
            }
            // Pass 2: global exp sum across the strips.
            for s in 0..n_strips {
                let col = s * n_s;
                let cols = (n - col).min(n_s);
                let caddr = c_region.elem_off(cfg, row, col);
                b.dma_uop(
                    MicroOp::dma_load_shape(c_bank, caddr, 1, cols as u16, c_region.stride as u16),
                    c_region.stride,
                );
                b.vec(MicroOp::vec_post_mode(
                    a_bank,
                    c_bank,
                    VecKind::Softmax,
                    VEC_FLAG_ACCUM_SE,
                    shift,
                    1,
                    cols as u16,
                ));
            }
            // One division per row (no isqrt); the dividend carries full n.
            b.vec(MicroOp::vec_post_mode(
                a_bank,
                c_bank,
                VecKind::Softmax,
                VEC_FLAG_COMPUTE,
                shift,
                1,
                n as u16,
            ));
            // Pass 3: normalize + A-store each strip.
            for s in 0..n_strips {
                let col = s * n_s;
                let cols = (n - col).min(n_s);
                let caddr = c_region.elem_off(cfg, row, col);
                b.dma_uop(
                    MicroOp::dma_load_shape(c_bank, caddr, 1, cols as u16, c_region.stride as u16),
                    c_region.stride,
                );
                b.vec(MicroOp::vec_post_mode(
                    a_bank,
                    c_bank,
                    VecKind::Softmax,
                    VEC_FLAG_APPLY,
                    shift,
                    1,
                    cols as u16,
                ));
                let aaddr = a_region.elem_off(cfg, row, col);
                b.dma_uop(
                    MicroOp::dma_store_shape(a_bank, aaddr, 1, cols as u16, a_region.stride as u16),
                    a_region.stride,
                );
            }
            b
        };
        let probe = build(0);
        if count >= 2 && rollable && probe.uniform_step() {
            self.uops.push(MicroOp::loop_begin(count, delta));
            self.uops.extend(probe.uops);
            self.uops.push(MicroOp::loop_end());
        } else {
            for r in 0..count {
                let b = build(r);
                self.uops.extend(b.uops);
            }
        }
        if self.tenant_in(c_bank, v.in1).is_none() {
            self.banks[c_bank as usize].push(Tenant::C {
                t: v.in1,
                row_off: 0,
                rows: 1,
            });
        }
        // The A bank holds the final row of the sweep at row 0.
        self.upsert_a_tenant(a_bank, v.out, false, 0, 1);
        self.ext_written[v.out as usize] = true;
        Ok(())
    }

    /// Strip-schedule a `ScaleShift` over a staged (CSlot) C region: per
    /// (m-strip, n-strip) C-load the strip into a C bank, run the pipe on
    /// it at bank (0,0), and A-strip-store the quantized result. On exit
    /// the output region is fully staged off-chip; the banks hold the last
    /// strip only (C bank: the input, A bank: the output).
    fn vec_strip_ss(&mut self, i: usize, v: &VecOp) -> Result<()> {
        self.plan
            .region(v.in1)
            .ok_or_else(|| anyhow!("op {i}: staged C tensor {} has no region", v.in1))?;
        let (m_s, n_s) = self.strip_shape(v.kind, v.m, v.n);
        let c_bank = self.c_bank_for(v.in1, i)?;
        let a_bank = self.choose_a_bank(i)?;
        self.evict_a(a_bank, i)?;
        let m_us = v.m as usize;
        let n_us = v.n as usize;
        for m_off in (0..m_us).step_by(m_s as usize) {
            let m_off = m_off as u32;
            let m_rows = (v.m - m_off).min(m_s);
            for n_off in (0..n_us).step_by(n_s as usize) {
                let n_off = n_off as u32;
                let n_cols = (v.n - n_off).min(n_s);
                self.c_load_sub(v.in1, c_bank, m_off, m_rows, n_off, n_cols)?;
                self.uops.push(MicroOp::vec_post(
                    a_bank,
                    c_bank,
                    v.kind,
                    v.shift,
                    m_rows as u16,
                    n_cols as u16,
                ));
                self.a_store_sub(v.out, a_bank, m_off, m_rows, n_off, n_cols)?;
            }
        }
        // The A bank holds the final strip (m_s rows) at row 0.
        self.upsert_a_tenant(a_bank, v.out, false, 0, m_s);
        if self.tenant_in(c_bank, v.in1).is_none() {
            self.banks[c_bank as usize].push(Tenant::C {
                t: v.in1,
                row_off: 0,
                rows: m_s,
            });
        }
        self.ext_written[v.out as usize] = true;
        Ok(())
    }

    /// Strip-schedule an in-place `Silu`/`Relu2` over a staged (CSlot)
    /// C region: per strip C-load, run the pipe in the bank, C-strip-store
    /// to the same slot.
    fn vec_strip_silu(&mut self, i: usize, v: &VecOp) -> Result<()> {
        ensure!(
            v.out == v.in1,
            "op {i}: strip-scheduled SiLU/Relu2/Scale must be in place (out == in1)"
        );
        self.plan
            .region(v.in1)
            .ok_or_else(|| anyhow!("op {i}: staged C tensor {} has no region", v.in1))?;
        let (m_s, n_s) = self.strip_shape(v.kind, v.m, v.n);
        let c_bank = self.c_bank_for(v.in1, i)?;
        let m_us = v.m as usize;
        let n_us = v.n as usize;
        for m_off in (0..m_us).step_by(m_s as usize) {
            let m_off = m_off as u32;
            let m_rows = (v.m - m_off).min(m_s);
            for n_off in (0..n_us).step_by(n_s as usize) {
                let n_off = n_off as u32;
                let n_cols = (v.n - n_off).min(n_s);
                self.c_load_sub(v.in1, c_bank, m_off, m_rows, n_off, n_cols)?;
                self.uops
                    .push(Self::vec_c_uop(v, c_bank, c_bank, m_rows, n_cols));
                self.c_store_sub(v.out, c_bank, m_off, m_rows, n_off, n_cols)?;
            }
        }
        if self.tenant_in(c_bank, v.out).is_none() {
            self.banks[c_bank as usize].push(Tenant::C {
                t: v.out,
                row_off: 0,
                rows: m_s,
            });
        }
        self.ext_written[v.out as usize] = true;
        // The strip stores above already staged the whole region, so the
        // finalize full-region C-store must not repeat it: the C bank holds
        // one strip at a time, and a store wider than `pe_cols` would read
        // past the bank row (doc §5.2).
        if v.out == self.sub.output {
            self.output_c_stored = true;
        }
        Ok(())
    }

    /// Strip-schedule a `SwiGLU` over a staged (CSlot) gate region: per
    /// strip C-load the gate, A-load the up, run the pipe (gate from C,
    /// up from A, in place on the up), and A-strip-store the result.
    fn vec_strip_swiglu(&mut self, i: usize, v: &VecOp) -> Result<()> {
        ensure!(
            v.out == v.in2,
            "op {i}: SwiGLU must overwrite its up operand (out == in2)"
        );
        self.plan
            .region(v.in1)
            .ok_or_else(|| anyhow!("op {i}: staged gate tensor {} has no region", v.in1))?;
        let (m_s, n_s) = self.strip_shape(v.kind, v.m, v.n);
        let c_bank = self.c_bank_for(v.in1, i)?;
        let a_bank = self.choose_a_bank(i)?;
        self.evict_a(a_bank, i)?;
        self.ensure_a_staged(v.in2, i)?;
        let m_us = v.m as usize;
        let n_us = v.n as usize;
        for m_off in (0..m_us).step_by(m_s as usize) {
            let m_off = m_off as u32;
            let m_rows = (v.m - m_off).min(m_s);
            for n_off in (0..n_us).step_by(n_s as usize) {
                let n_off = n_off as u32;
                let n_cols = (v.n - n_off).min(n_s);
                self.c_load_sub(v.in1, c_bank, m_off, m_rows, n_off, n_cols)?;
                self.a_load_sub(v.in2, a_bank, m_off, m_rows, n_off, n_cols)?;
                self.uops.push(MicroOp::vec_post(
                    a_bank,
                    c_bank,
                    v.kind,
                    0,
                    m_rows as u16,
                    n_cols as u16,
                ));
                self.a_store_sub(v.out, a_bank, m_off, m_rows, n_off, n_cols)?;
            }
        }
        // The A bank holds the final strip (m_s rows) at row 0.
        self.upsert_a_tenant(a_bank, v.out, false, 0, m_s);
        if self.tenant_in(c_bank, v.in1).is_none() {
            self.banks[c_bank as usize].push(Tenant::C {
                t: v.in1,
                row_off: 0,
                rows: m_s,
            });
        }
        self.ext_written[v.out as usize] = true;
        Ok(())
    }

    /// Strip-schedule an `Extend` whose C output is staged (wide CSlot
    /// region): per strip A-load the source bytes, sign-extend in the
    /// pipe, and C-strip-store the words.
    fn vec_strip_extend(&mut self, i: usize, v: &VecOp) -> Result<()> {
        ensure!(
            v.pos == 0,
            "op {i}: strip-scheduled Extend does not support an in1 row window \
             (pos = {})",
            v.pos
        );
        self.plan
            .region(v.out)
            .ok_or_else(|| anyhow!("op {i}: staged C tensor {} has no region", v.out))?;
        let (m_s, n_s) = self.strip_shape(v.kind, v.m, v.n);
        let a_bank = self.choose_a_bank(i)?;
        self.evict_a(a_bank, i)?;
        self.ensure_a_staged(v.in1, i)?;
        let c_bank = self.choose_c_bank(i, None)?;
        self.evict_c(c_bank, i)?;
        let m_us = v.m as usize;
        let n_us = v.n as usize;
        for m_off in (0..m_us).step_by(m_s as usize) {
            let m_off = m_off as u32;
            let m_rows = (v.m - m_off).min(m_s);
            for n_off in (0..n_us).step_by(n_s as usize) {
                let n_off = n_off as u32;
                let n_cols = (v.n - n_off).min(n_s);
                self.a_load_sub(v.in1, a_bank, m_off, m_rows, n_off, n_cols)?;
                self.uops.push(MicroOp::vec_post(
                    c_bank,
                    a_bank,
                    v.kind,
                    0,
                    m_rows as u16,
                    n_cols as u16,
                ));
                self.c_store_sub(v.out, c_bank, m_off, m_rows, n_off, n_cols)?;
            }
        }
        // The A bank holds the final strip of the source (m_s rows) at
        // row 0.
        self.upsert_a_tenant(a_bank, v.in1, false, 0, m_s);
        self.banks[c_bank as usize].push(Tenant::C {
            t: v.out,
            row_off: 0,
            rows: m_s,
        });
        self.ext_written[v.out as usize] = true;
        Ok(())
    }

    /// Schedule an in-place `RoPE` over an A8 region as ONE (m, n) pipe
    /// pass: A-load the region at its column offset (`off1`) into the bank
    /// origin, rotate, A-store it back to the same off-chip location
    /// (`off_out`). No stripping: the pipe's pair index is the lane's
    /// A-row column and its position the A-row row, so a strip offset would
    /// mis-rotate the pairs (see `vec_fit`'s single-shot RoPE rule).
    fn vec_strip_rope(&mut self, i: usize, v: &VecOp) -> Result<()> {
        ensure!(
            v.out == v.in1 && v.in2 == v.in1,
            "op {i}: RoPE must be in place (in1 == in2 == out)"
        );
        ensure!(
            v.n <= self.cfg.pe_rows && v.m <= self.cfg.a_slice_depth(),
            "op {i}: RoPE region ({}, {}) must fit one A strip (n <= pe_rows, \
             m <= a_depth)",
            v.m,
            v.n
        );
        self.plan
            .region(v.in1)
            .ok_or_else(|| anyhow!("op {i}: A tensor {} has no region for RoPE", v.in1))?;
        // Stage BEFORE choosing/evicting: if the chosen bank holds the
        // sole (unstaged) full tenant, the eviction must see a staged
        // region and keep the store (a full tenant is evicted store-free
        // once staged, so the data is safe off-chip).
        self.ensure_a_staged(v.in1, i)?;
        let a_bank = self.choose_a_bank(i)?;
        self.evict_a(a_bank, i)?;
        self.a_load_sub(v.in1, a_bank, 0, v.m, v.off1, v.n)?;
        self.uops.push(rope_uop(
            a_bank, a_bank, v.m as u16, v.n as u16, v.n, v.off2, v.pos,
        ));
        self.a_store_sub(v.out, a_bank, 0, v.m, v.off_out, v.n)?;
        // The A bank holds the rotated region (a column sub-view, so
        // `full` is false) at row 0.
        self.upsert_a_tenant(a_bank, v.out, false, 0, v.m);
        self.ext_written[v.out as usize] = true;
        Ok(())
    }

    /// Strip-schedule a two-bank `Add`/`Sub` (out == in2): per strip
    /// A-load the in2 strip into the dst bank and the in1 strip into the
    /// other A bank, run the pipe (dst = in2 bank, src = in1 bank), and
    /// A-strip-store the result from the dst bank.
    fn vec_strip_two_a(&mut self, i: usize, v: &VecOp, kind: VecKind) -> Result<()> {
        ensure!(
            v.out == v.in2,
            "op {i}: {:?} must overwrite its in2 operand (out == in2)",
            kind
        );
        let (m_s, n_s) = self.strip_shape(v.kind, v.m, v.n);
        // Stage each operand BEFORE its bank is chosen/evicted: an
        // eviction of a bank holding the sole (unstaged) full tenant of
        // an operand that is not needed later would drop the data (a
        // full tenant is evicted store-free only when already staged).
        self.ensure_a_staged(v.in2, i)?;
        let dst = self.choose_a_bank(i)?;
        self.evict_a(dst, i)?;
        let src = if dst == BANK_A0 { BANK_A1 } else { BANK_A0 };
        self.ensure_a_staged(v.in1, i)?;
        self.evict_a(src, i)?;
        let m_us = v.m as usize;
        let n_us = v.n as usize;
        for m_off in (0..m_us).step_by(m_s as usize) {
            let m_off = m_off as u32;
            let m_rows = (v.m - m_off).min(m_s);
            for n_off in (0..n_us).step_by(n_s as usize) {
                let n_off = n_off as u32;
                let n_cols = (v.n - n_off).min(n_s);
                self.a_load_sub(v.in2, dst, m_off, m_rows, n_off, n_cols)?;
                self.a_load_sub(v.in1, src, m_off, m_rows, n_off, n_cols)?;
                self.uops.push(MicroOp::vec_post(
                    dst,
                    src,
                    kind,
                    0,
                    m_rows as u16,
                    n_cols as u16,
                ));
                self.a_store_sub(v.out, dst, m_off, m_rows, n_off, n_cols)?;
            }
        }
        // Both banks hold the final strip (m_s rows) at row 0.
        self.upsert_a_tenant(dst, v.out, false, 0, m_s);
        self.upsert_a_tenant(src, v.in1, false, 0, m_s);
        self.ext_written[v.out as usize] = true;
        Ok(())
    }

    /// `Conv1D` (depthwise causal over the m axis, K = `shift` taps in
    /// 1..=4): x is a C-domain region, the K x n Int8 weight rows are a W
    /// tensor preloaded into the A bank mirrored on the x bank (C0 <-> A0,
    /// C1 <-> A1) — the pipe's V_WL preamble reads them at
    /// `row_off_c + v_ch`, so the scheduler keeps `row_off_c` at 0. The
    /// single-shot path needs the region to fit one bank row (n <=
    /// pe_cols for the C read, n <= pe_rows for the weight A row); wider
    /// regions n-strip (the per-column delay state cannot cross a uop
    /// launch, but the columns are independent).
    fn vec_conv1d(&mut self, i: usize, v: &VecOp) -> Result<()> {
        let k = u32::from(v.shift);
        ensure!(
            (1..=4).contains(&k),
            "op {i}: Conv1D taps K={k} must be in 1..=4 (the pipe holds four \
             per-column delay rows)"
        );
        let in1_t = self.program.tensor(v.in1)?;
        ensure!(
            in1_t.domain == Domain::C,
            "op {i}: Conv1D input must be C-domain"
        );
        let w_t = self.program.tensor(v.in2)?;
        ensure!(
            w_t.domain == Domain::W,
            "op {i}: Conv1D weights (in2 tensor {}) must be a W tensor",
            v.in2
        );
        ensure!(
            w_t.rows == k && w_t.cols == v.n,
            "op {i}: Conv1D weights must be K={k} x n={} (tensor {} is {}x{})",
            v.n,
            v.in2,
            w_t.rows,
            w_t.cols
        );
        let src = self
            .bank_of_c(v.in1)
            .ok_or_else(|| anyhow!("op {i}: Conv1D in1 C tensor {} is not in a C bank", v.in1))?;
        // The mirrored A bank (C0 -> A0, C1 -> A1) holds the weight rows:
        // during V_WL the A read address is the mirrored bank's
        // `v_ch + row_off_c` (the `vec_a_rd > a_store` raddr priority would
        // otherwise feed a concurrently launched A-store the weight rows).
        let w_a = if src == BANK_C0 { BANK_A0 } else { BANK_A1 };
        if v.n <= self.cfg.pe_cols && v.n <= self.cfg.pe_rows {
            // Single-shot: x is resident at row 0 of the src C bank (the
            // m rows fit one C sweep — vec_fit), the weights preload at
            // row 0 of the mirrored A bank. In place (out == in1) for
            // every K: the C read latches each row before the previous
            // row's C write.
            let resident = matches!(self.bank_of_a(v.in2), Some((b, true, 0)) if b == w_a);
            if !resident {
                // The weights may be resident in the other A bank from an
                // earlier Conv1D: a W tensor is ext_written from Ctx::new,
                // so dropping its tenant is store-free (the off-chip
                // region is canonical).
                let other = if w_a == BANK_A0 { BANK_A1 } else { BANK_A0 };
                self.drop_tenant(other, v.in2);
                self.evict_a_range(w_a, i, 0, k)?;
                self.a_load_sub(v.in2, w_a, 0, k, 0, v.n)?;
            }
            self.upsert_a_tenant(w_a, v.in2, true, 0, k);
            let dst = if v.out == v.in1 {
                src
            } else {
                let d = self.choose_c_bank(i, Some(src))?;
                self.evict_c(d, i)?;
                d
            };
            self.uops.push(MicroOp::vec_post(
                dst,
                src,
                VecKind::Conv1D,
                v.shift,
                v.m as u16,
                v.n as u16,
            ));
            if self.tenant_in(dst, v.out).is_none() {
                self.banks[dst as usize].push(Tenant::C {
                    t: v.out,
                    row_off: 0,
                    rows: v.m,
                });
            }
        } else {
            self.vec_strip_conv1d(i, v, w_a)?;
        }
        Ok(())
    }

    /// Wide-strip `Conv1D` over a staged (CSlot) x region: per n-strip,
    /// A-load the K weight rows (the strip's columns) into the mirrored A
    /// bank, C-load the x strip, run the pipe in place on the C bank, and
    /// C-store the strip to the output region (which may be the x region
    /// itself — each strip's C write lands after the strip's last C read).
    /// The m rows always fit one C sweep (vec_fit).
    fn vec_strip_conv1d(&mut self, i: usize, v: &VecOp, w_a: u8) -> Result<()> {
        let k = u32::from(v.shift);
        self.plan
            .region(v.in1)
            .ok_or_else(|| anyhow!("op {i}: staged C tensor {} has no region", v.in1))?;
        let c_bank = self.c_bank_for(v.in1, i)?;
        let n_s = v.n.min(self.cfg.pe_cols).min(self.cfg.pe_rows);
        // The mirrored A bank holds the K weight rows: drop any copy of
        // the weights in the other A bank (a W tensor is ext_written, so
        // the drop is store-free) and evict the weight rows.
        let other = if w_a == BANK_A0 { BANK_A1 } else { BANK_A0 };
        self.drop_tenant(other, v.in2);
        self.evict_a_range(w_a, i, 0, k)?;
        let n_us = v.n as usize;
        for n_off in (0..n_us).step_by(n_s as usize) {
            let n_off = n_off as u32;
            let n_cols = (v.n - n_off).min(n_s);
            self.a_load_sub(v.in2, w_a, 0, k, n_off, n_cols)?;
            self.c_load_sub(v.in1, c_bank, 0, v.m, n_off, n_cols)?;
            self.uops.push(MicroOp::vec_post(
                c_bank,
                c_bank,
                VecKind::Conv1D,
                v.shift,
                v.m as u16,
                n_cols as u16,
            ));
            self.c_store_sub(v.out, c_bank, 0, v.m, n_off, n_cols)?;
        }
        // The C bank holds the final strip; the mirrored A bank the last
        // K weight rows (a column sub-view, so the tenant is partial).
        if self.tenant_in(c_bank, v.out).is_none() {
            self.banks[c_bank as usize].push(Tenant::C {
                t: v.out,
                row_off: 0,
                rows: v.m,
            });
        }
        self.upsert_a_tenant(w_a, v.in2, false, 0, k);
        self.ext_written[v.out as usize] = true;
        // The strip stores above already staged the whole region, so the
        // finalize full-region C-store must not repeat it (the C bank
        // holds one strip at a time; doc §5.2).
        if v.out == self.sub.output {
            self.output_c_stored = true;
        }
        Ok(())
    }

    /// C-load a sub-tile of tensor `t`'s CSlot region into `bank` at
    /// bank (0,0): `rows` x `cols` 32-bit words at element (row, col),
    /// row pitch = the region stride (the C-load streams 4 bytes per
    /// off-chip word, doc §4.2).
    fn c_load_sub(
        &mut self,
        t: u32,
        bank: u8,
        row: u32,
        rows: u32,
        col: u32,
        cols: u32,
    ) -> Result<()> {
        let region = self
            .plan
            .region(t)
            .ok_or_else(|| anyhow!("C tensor {t} has no off-chip region for a C-load"))?;
        ensure!(
            matches!(region.layout, RegionLayout::CSlot),
            "tensor {t}: C-load needs a CSlot region"
        );
        ensure!(
            cols <= self.cfg.pe_cols,
            "tensor {t}: C-load width {cols} exceeds pe_cols={}",
            self.cfg.pe_cols
        );
        ensure!(
            rows <= self.cfg.c_slice_depth(),
            "tensor {t}: C-load rows {rows} exceed the C slice depth {}",
            self.cfg.c_slice_depth()
        );
        let addr = region.elem_off(self.cfg, row, col);
        self.uops.push(MicroOp::dma_load_shape(
            bank,
            addr,
            rows as u16,
            cols as u16,
            region.stride as u16,
        ));
        Ok(())
    }

    /// A-load a sub-tile of tensor `t`'s A8 (ASlot) or Dense (input)
    /// region into `bank` at bank (0,0): `rows` x `cols` bytes at
    /// (row, col), row pitch = the region stride.
    fn a_load_sub(
        &mut self,
        t: u32,
        bank: u8,
        row: u32,
        rows: u32,
        col: u32,
        cols: u32,
    ) -> Result<()> {
        let region = self
            .plan
            .region(t)
            .ok_or_else(|| anyhow!("A tensor {t} has no off-chip region for an A-load"))?;
        ensure!(
            matches!(region.layout, RegionLayout::ASlot | RegionLayout::Dense),
            "tensor {t}: A-load needs an ASlot or Dense region"
        );
        ensure!(
            cols <= self.cfg.pe_rows,
            "tensor {t}: A-load width {cols} exceeds pe_rows={}",
            self.cfg.pe_rows
        );
        ensure!(
            rows <= self.cfg.a_slice_depth(),
            "tensor {t}: A-load rows {rows} exceed the A slice depth {}",
            self.cfg.a_slice_depth()
        );
        let addr = region.elem_off(self.cfg, row, col);
        self.uops.push(MicroOp::dma_load_shape(
            bank,
            addr,
            rows as u16,
            cols as u16,
            region.stride as u16,
        ));
        Ok(())
    }

    /// A-strip-store `rows` x `cols` bytes of tensor `t`'s region at
    /// (row, col) from `bank` (width-limited to `pe_rows` bytes per row).
    /// A partial store: does not mark the region staged.
    fn a_store_sub(
        &mut self,
        t: u32,
        bank: u8,
        row: u32,
        rows: u32,
        col: u32,
        cols: u32,
    ) -> Result<()> {
        let region = self
            .plan
            .region(t)
            .ok_or_else(|| anyhow!("tensor {t} has no off-chip region for an A-store"))?;
        ensure!(
            cols <= self.cfg.pe_rows,
            "tensor {t}: A-strip-store width {cols} exceeds pe_rows={}",
            self.cfg.pe_rows
        );
        let addr = region.elem_off(self.cfg, row, col);
        self.uops.push(MicroOp::dma_store_shape(
            bank,
            addr,
            rows as u16,
            cols as u16,
            region.stride as u16,
        ));
        Ok(())
    }

    /// C-strip-store `rows` x `cols` 32-bit words of tensor `t`'s CSlot
    /// region at (row, col) from `bank` (width-limited to `pe_cols`
    /// words per row). A partial store: does not mark the region staged.
    fn c_store_sub(
        &mut self,
        t: u32,
        bank: u8,
        row: u32,
        rows: u32,
        col: u32,
        cols: u32,
    ) -> Result<()> {
        let region = self
            .plan
            .region(t)
            .ok_or_else(|| anyhow!("C tensor {t} has no off-chip region for a C-store"))?;
        ensure!(
            matches!(region.layout, RegionLayout::CSlot),
            "tensor {t}: C-strip-store needs a CSlot region"
        );
        ensure!(
            cols <= self.cfg.pe_cols,
            "tensor {t}: C-strip-store width {cols} exceeds pe_cols={}",
            self.cfg.pe_cols
        );
        let addr = region.elem_off(self.cfg, row, col);
        self.uops.push(MicroOp::dma_store_shape(
            bank,
            addr,
            rows as u16,
            cols as u16,
            region.stride as u16,
        ));
        Ok(())
    }

    /// Frame the program: the model output must be staged off-chip
    /// (A-store for an A8 output; C-store for a C output — by its matmul
    /// when produced there, here when produced by a vector op), then HALT.
    fn finalize(&mut self) -> Result<()> {
        let out = self.sub.output;
        match self.program.tensor(out)?.domain {
            Domain::A8 => {
                if !self.ext_written[out as usize] {
                    let (b, full, row_off) = self
                        .bank_of_a(out)
                        .ok_or_else(|| anyhow!("output A8 tensor {out} is not in a bank"))?;
                    ensure!(
                        full,
                        "output A8 tensor {out} has only a partial region in a bank"
                    );
                    self.a_store(out, b, row_off)?;
                }
            }
            Domain::C => {
                if !self.output_c_stored {
                    let rows = self.program.tensor(out)?.rows;
                    let b = self
                        .bank_of_c(out)
                        .ok_or_else(|| anyhow!("output C tensor {out} is not in a C bank"))?;
                    let region = self
                        .plan
                        .region(out)
                        .ok_or_else(|| anyhow!("output C tensor {out} has no region"))?;
                    // Width-limited full-region C-store (a vector-op output:
                    // n <= pe_cols, so the bank holds the whole region).
                    self.uops.push(MicroOp::dma_store_shape(
                        b,
                        region.ext_addr,
                        rows as u16,
                        region.cols as u16,
                        region.stride as u16,
                    ));
                }
            }
            Domain::W => bail!("the model output cannot be a weight tensor"),
        }
        self.uops.push(MicroOp::halt());
        Ok(())
    }
}

/// The RoPE `VEC_POST` uop over the `m x n` region of a head of dimension
/// `d_h` (one uop per region — single-shot, see `VecKind::RoPE`): `k_t`
/// carries the FREQ ROM class `log2(d_h/2)`, `k_off` the `rope_dim` pair
/// bound, `ext_addr` the position offset (all three are free on
/// VEC_POST; see the `VecKind::RoPE` doc).
fn rope_uop(dst: u8, src: u8, m: u16, n: u16, d_h: u32, rope_dim: u32, pos: u32) -> MicroOp {
    let mut u = MicroOp::vec_post(dst, src, VecKind::RoPE, 0, m, n);
    u.k_t = (d_h / 2).trailing_zeros() as u16;
    u.k_off = rope_dim as u16;
    u.ext_addr = pos;
    u
}

/// Per-uop busy cycles (doc §5.2 model estimate).
fn uop_busy(u: &MicroOp, cfg: &HwConfig) -> u64 {
    match u.kind {
        UopKind::ComputeTile => {
            u64::from(u.k_t) + 2 * u64::from(u.m_t) + u64::from(cfg.phys_cols()) - 1
        }
        UopKind::VecPost => {
            let m = u64::from(u.m_off);
            let n = u64::from(u.n_off);
            let lanes = u64::from(cfg.vector_lanes.max(1));
            let chunks = n.div_ceil(lanes);
            let div = u64::from(VEC_DIV_STEPS);
            let isq = u64::from(VEC_ISQ_STEPS);
            let smx_div = u64::from(VEC_SMX_DIV_STEPS);
            match VecKind::from_u8(u.vec_op) {
                Ok(VecKind::ScaleShift)
                | Ok(VecKind::Silu)
                | Ok(VecKind::SwiGLU)
                | Ok(VecKind::Extend)
                | Ok(VecKind::Relu2)
                | Ok(VecKind::RoPE)
                | Ok(VecKind::Add)
                | Ok(VecKind::Sub)
                | Ok(VecKind::Scale) => m * chunks,
                // Conv1D row: the K weight-load preamble cycles (the launch
                // edge is excluded, matching the element-wise convention) +
                // the m chunk passes.
                Ok(VecKind::Conv1D) => m * chunks + u64::from(u.shift),
                // RmsNorm/L2Norm row: P1 (chunks) + divider + isqrt + P2
                // (chunks); the wide-strip modes split that across per-row
                // uops (the COMPUTE uop carries the one-shot divider +
                // isqrt). Identical cycle structure for both (the L2Norm
                // dividend 2^40 still takes the 54-bit divider).
                Ok(VecKind::RmsNorm) | Ok(VecKind::L2Norm) => match u.flags {
                    VEC_FLAG_RESET => 0,
                    VEC_FLAG_ACCUM => chunks,
                    VEC_FLAG_COMPUTE => div + isq,
                    VEC_FLAG_APPLY => chunks,
                    _ => m * (2 * chunks + div + isq),
                },
                // Softmax row: P1 + P2 + divider (no isqrt) + P3.
                Ok(VecKind::Softmax) => match u.flags {
                    VEC_FLAG_RESET => 0,
                    VEC_FLAG_ACCUM => chunks,
                    VEC_FLAG_ACCUM_SE => chunks,
                    VEC_FLAG_COMPUTE => smx_div,
                    VEC_FLAG_APPLY => chunks,
                    _ => m * (3 * chunks + smx_div),
                },
                // FlashAttention per-row uops (doc §5.2): FlashSoftmax =
                // P1 (row max + the alpha latch) + P2 (the P8 A-write +
                // the l_i update) + P3 (the O_acc rescale); the RESET uop
                // is idle (0 cycles). FlashNormalize = the smx-configured
                // 33-step divider (q = recip32(2^32, l_i)) + P3
                // (normalize + A-write).
                Ok(VecKind::FlashSoftmax) => match u.flags {
                    VEC_FLAG_RESET => 0,
                    _ => m * 3 * chunks,
                },
                Ok(VecKind::FlashNormalize) => smx_div + m * chunks,
                Ok(VecKind::Transpose) => m * n,
                Err(_) => 0,
            }
        }
        UopKind::DmaLoad => {
            let rows = u64::from(u.m_off);
            let cols = u64::from(u.n_off);
            let bus = u64::from(cfg.dma_bus_bits);
            // C loads stream 32-bit words per row (4 bytes each); A loads
            // stream bytes; a W load streams the source's *packed* bytes
            // (ceil(cols * pack_bits / 8) per row — the 2x/4x bandwidth
            // saving of the Int4/Ternary loads).
            let row_bytes = if u.dst >= BANK_C0 {
                4 * cols
            } else if u.dst < BANK_A0 {
                // The frame mask [7:4] does not affect the transfer width.
                let src_bits =
                    u64::from(dma_pack_bits(u.flags & !DMA_FRAME_MASK_BITS).unwrap_or(8));
                (cols * src_bits).div_ceil(8)
            } else {
                cols
            };
            rows * row_bytes + rows * (1 + (row_bytes * 8).div_ceil(bus)) + 8
        }
        UopKind::DmaStore => {
            let rows = u64::from(u.m_off);
            let cols = u64::from(u.n_off);
            let bus = u64::from(cfg.dma_bus_bits);
            // The width-limited store writes `cols` elements per row,
            // zero-padded to the beat.
            let row_bits = if u.src >= BANK_C0 {
                32 * cols
            } else {
                8 * cols
            };
            rows * row_bits.div_ceil(bus) + rows + 8
        }
        // MBIST sweep: four passes over every bank slice.
        UopKind::SelfTest => {
            4 * (u64::from(cfg.pe_rows) * u64::from(cfg.a_slice_depth())
                + u64::from(cfg.phys_cols()) * u64::from(cfg.w_slice_depth())
                + u64::from(cfg.pe_cols) * u64::from(cfg.c_slice_depth()))
        }
        UopKind::Harvest => u64::from(cfg.phys_cols()),
        // Loop frames ride the 2-cycle FETCH+WAIT rhythm; the back-jump is
        // zero-overhead (est_cycles repeats the body instead).
        UopKind::LoopBegin | UopKind::LoopEnd | UopKind::Nop | UopKind::Halt => 0,
    }
}

/// Total estimated cycles: per uop, the 2-cycle FETCH+WAIT plus busy; a
/// `LOOP_BEGIN` repeats the body up to its matching `LOOP_END` `len` times
/// (the back-jump is zero-overhead; the framing uops ride the rhythm).
pub fn est_cycles(uops: &[MicroOp], cfg: &HwConfig) -> u64 {
    est_range(uops, cfg)
}

/// The uop ROM usage report (plan Decision 8): the total uop count plus a
/// per-subroutine breakdown (`name len`, in uop order). The uop ROM is
/// provisioned to the schedule's uop count (`build_npu(ctx, cfg,
/// uop_count)`), so this is the number that must stay **O(layers)**: every
/// repetition factor (heads, KV groups, query/KV tiles, GDN steps) lives in
/// a loop `count`, never in the uop stream. A hard capacity gate lands when
/// a target ROM budget parameter exists.
pub fn uop_rom_report(uops: usize, subroutines: &[ScheduledSubroutine]) -> String {
    let parts: Vec<String> = subroutines
        .iter()
        .map(|s| format!("{} {}", s.name, s.len))
        .collect();
    format!("{} uops ({})", uops, parts.join(", "))
}

/// Like [`est_cycles`], but stops at the first `LOOP_END` of the current
/// nesting level (it belongs to the enclosing `LOOP_BEGIN`, which accounts
/// for it).
fn est_range(uops: &[MicroOp], cfg: &HwConfig) -> u64 {
    let mut total = 0;
    let mut i = 0;
    while i < uops.len() {
        match uops[i].kind {
            UopKind::LoopBegin => {
                let count = u64::from(uops[i].len);
                let mut depth: u32 = 1;
                let mut j = i + 1;
                while j < uops.len() && depth > 0 {
                    match uops[j].kind {
                        UopKind::LoopBegin => depth += 1,
                        UopKind::LoopEnd => depth -= 1,
                        _ => {}
                    }
                    if depth == 0 {
                        break;
                    }
                    j += 1;
                }
                let body = est_range(&uops[i + 1..j], cfg);
                total += 2 + count * body + 2;
                i = j + 1;
            }
            UopKind::LoopEnd => break,
            _ => {
                total += 2 + uop_busy(&uops[i], cfg);
                i += 1;
            }
        }
    }
    total
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lowering::lower;
    use crate::plan::build_plan;
    use crate::program::{Domain, MatMul, NO_TENSOR, PrimOp, Program, StreamSpec, Tensor, VecOp};
    use sdac_ir::microcode::{UopKind, VecKind};
    use sdac_ir::model::LayerSpec;
    use sdac_ir::{ModelGraph, Precision};

    /// The e2e cross-check config: 8x8 Int8, 1 KiB scratchpads (short MBIST),
    /// 64-bit bus (A-slot 8 bytes: A->W re-packable), 8 lanes.
    pub fn e2e_cfg() -> HwConfig {
        HwConfig {
            model: "compiler-e2e".into(),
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

    fn graph(layers: Vec<LayerSpec>) -> ModelGraph {
        ModelGraph {
            name: "t".into(),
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

    fn schedule_model(layers: Vec<LayerSpec>) -> Result<(Program, TensorPlan, Schedule)> {
        let p = lower(&graph(layers), &e2e_cfg())?;
        let plan = build_plan(&p, &e2e_cfg())?;
        let s = schedule(&p, &plan, &e2e_cfg())?;
        Ok((p, plan, s))
    }

    fn count(uops: &[MicroOp], pred: impl Fn(&MicroOp) -> bool) -> usize {
        uops.iter().filter(|u| pred(u)).count()
    }

    #[test]
    fn single_matmul_schedule_shape() {
        let (p, _plan, s) = schedule_model(vec![mm(8, 8, 8)]).expect("schedules");
        // Boot: SELF_TEST, HARVEST, HALT. Then A-load, W-load, compute,
        // C-store (output), HALT.
        let kinds: Vec<UopKind> = s.uops.iter().map(|u| u.kind).collect();
        assert_eq!(
            kinds,
            vec![
                UopKind::SelfTest,
                UopKind::Harvest,
                UopKind::Halt,
                UopKind::DmaLoad,
                UopKind::DmaLoad,
                UopKind::ComputeTile,
                UopKind::DmaStore,
                UopKind::Halt
            ],
            "single matmul: {kinds:?}"
        );
        assert!(s.est_cycles > 0);
        // The compute is a full 8x8x8 tile with zero_acc (first write).
        let comp = &s.uops[5];
        assert_eq!(comp.m_t, 8);
        assert_eq!(comp.n_t, 8);
        assert_eq!(comp.k_t, 8);
        assert_eq!(comp.flags, 1, "zero_acc on the first write");
        // The C store goes to the CSlot region (stride 32 at bus=64).
        let store = &s.uops[6];
        let c_region = _plan.region(p.output()).expect("output region");
        assert_eq!(store.ext_addr, c_region.ext_addr);
        assert_eq!(c_region.stride, 32, "c_slot at bus=64");
    }

    #[test]
    fn two_matmul_inserts_scale_shift_and_reuses_banks() {
        let (p, _plan, s) = schedule_model(vec![mm(8, 8, 8), mm(8, 8, 8)]).expect("schedules");
        // Ops: mm, SS (C->A), mm. The second matmul's A operand is the SS
        // output already in its A bank: no A-load for it.
        let vecs = count(&s.uops, |u| u.kind == UopKind::VecPost);
        let loads = count(&s.uops, |u| {
            matches!(u.dst, 2 | 3) && u.kind == UopKind::DmaLoad
        });
        let comps = count(&s.uops, |u| u.kind == UopKind::ComputeTile);
        assert_eq!(vecs, 1, "one ScaleShift: {p:?}");
        assert_eq!(comps, 2);
        assert_eq!(
            loads, 1,
            "A-load only for the model input; c1_q is reused from its A bank"
        );
        // Two W-loads total (one per matmul).
        assert_eq!(
            count(&s.uops, |u| u.kind == UopKind::DmaLoad && u.dst < BANK_A0),
            2,
            "W-loads: {p:?}"
        );
        // The SS reads the C0 bank and writes an A bank.
        let ss = s
            .uops
            .iter()
            .find(|u| u.kind == UopKind::VecPost)
            .expect("vec");
        assert_eq!(ss.vec_kind().expect("kind"), VecKind::ScaleShift);
        assert!(ss.src >= BANK_C0 && (ss.dst == BANK_A0 || ss.dst == BANK_A1));
    }

    #[test]
    fn matmul_rmsnorm_schedule() {
        let (p, _plan, s) = schedule_model(vec![mm(8, 8, 8), LayerSpec::RmsNorm { m: 8, n: 8 }])
            .expect("schedules");
        let kinds: Vec<(UopKind, Option<VecKind>)> = s
            .uops
            .iter()
            .map(|u| {
                (
                    u.kind,
                    (u.kind == UopKind::VecPost)
                        .then(|| u.vec_kind().ok())
                        .flatten(),
                )
            })
            .collect();
        // Boot: SELF_TEST, HARVEST, HALT. Then A-load, W-load, compute,
        // SS (quantize), Extend (A->C), RmsNorm (C->C in place), C-store,
        // HALT.
        assert_eq!(kinds[0], (UopKind::SelfTest, None));
        assert_eq!(kinds[2], (UopKind::Halt, None), "boot ends with HALT");
        assert_eq!(kinds[6], (UopKind::VecPost, Some(VecKind::ScaleShift)));
        assert_eq!(kinds[7], (UopKind::VecPost, Some(VecKind::Extend)));
        assert_eq!(kinds[8], (UopKind::VecPost, Some(VecKind::RmsNorm)));
        assert_eq!(kinds[9].0, UopKind::DmaStore);
        assert_eq!(kinds[kinds.len() - 1], (UopKind::Halt, None));
        // The in-place RmsNorm reads and writes the same C bank.
        let rn = &s.uops[8];
        assert_eq!(rn.src, rn.dst, "RmsNorm is in place");
        let _ = p;
    }

    #[test]
    fn matmul_l2norm_schedule() {
        let (p, _plan, s) =
            schedule_model(vec![mm(8, 8, 8), LayerSpec::L2Norm { m: 8, n: 8 }]).expect("schedules");
        let kinds: Vec<(UopKind, Option<VecKind>)> = s
            .uops
            .iter()
            .map(|u| {
                (
                    u.kind,
                    (u.kind == UopKind::VecPost)
                        .then(|| u.vec_kind().ok())
                        .flatten(),
                )
            })
            .collect();
        // Boot: SELF_TEST, HARVEST, HALT. Then A-load, W-load, compute,
        // SS (quantize), Extend (A->C), L2Norm (C->C in place), C-store,
        // HALT.
        assert_eq!(kinds[0], (UopKind::SelfTest, None));
        assert_eq!(kinds[2], (UopKind::Halt, None), "boot ends with HALT");
        assert_eq!(kinds[6], (UopKind::VecPost, Some(VecKind::ScaleShift)));
        assert_eq!(kinds[7], (UopKind::VecPost, Some(VecKind::Extend)));
        assert_eq!(kinds[8], (UopKind::VecPost, Some(VecKind::L2Norm)));
        assert_eq!(kinds[9].0, UopKind::DmaStore);
        assert_eq!(kinds[kinds.len() - 1], (UopKind::Halt, None));
        // The in-place L2Norm reads and writes the same C bank.
        let l2 = &s.uops[8];
        assert_eq!(l2.src, l2.dst, "L2Norm is in place");
        let _ = p;
    }

    #[test]
    fn wide_l2norm_strips_and_rolls() {
        // n = 32 > pe_cols = 8: 4 C strips per row; the per-row body rolls
        // into one 8-trip loop (every DMA steps by the region stride).
        let (p, _plan, s) = schedule_model(vec![mm(8, 32, 8), LayerSpec::L2Norm { m: 8, n: 32 }])
            .expect("schedules");
        s.verify(&e2e_cfg()).expect("legal");
        assert_eq!(
            count(&s.uops, |u| u.kind == UopKind::LoopBegin),
            1,
            "the wide L2Norm per-row body should roll into one 8-trip loop"
        );
        let l2: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::VecPost && u.vec_op == VecKind::L2Norm as u8)
            .collect();
        // One body: RESET + 4 ACCUM + COMPUTE + 4 APPLY = 10.
        assert_eq!(l2.len(), 10, "one per-row body of flag-mode uops");
        assert!(
            l2.iter().all(|u| u.m_off == 1 && u.src == u.dst),
            "per-row in place (m = 1, C->C)"
        );
        let _ = p;
    }

    #[test]
    fn attention_schedule_is_legal_and_stages_o8() {
        let (p, plan, s) = schedule_model(vec![LayerSpec::FusedAttention {
            m: 8,
            d: 8,
            heads: 2,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: None,
            rope_dim: None,
        }])
        .expect("schedules");
        s.verify(&e2e_cfg()).expect("legal");
        // Pass B: the two per-head Y matmuls (the last two computes — pass B
        // runs after every pass-A op) accumulate into the shared y C tenant:
        // the first zero-accumulates, the second does not.
        let comps: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::ComputeTile)
            .collect();
        assert_eq!(comps.len(), 12, "2 heads x (Q,K,V,S,O) + 2 Y");
        let y_comps = &comps[comps.len() - 2..];
        assert_eq!(y_comps[0].flags, 1, "first Y head zero-accumulates");
        assert_eq!(y_comps[1].flags, 0, "second Y head accumulates");
        // Both Y matmuls target the same C bank (the y tenant's pair).
        assert_eq!(y_comps[0].dst, y_comps[1].dst);
        // Y tiles are (m=8, n=d=8, k=d_h=4).
        assert_eq!((y_comps[0].m_t, y_comps[0].n_t, y_comps[0].k_t), (8, 8, 4));
        // Narrow d (d <= pe_cols): y stays bank-wide, so no C-store / C-load
        // uops (the final y8 output is an A-store).
        assert_eq!(
            count(&s.uops, |u| u.kind == UopKind::DmaStore && u.src >= BANK_C0),
            0,
            "narrow Y is never C-stored"
        );
        assert_eq!(
            count(&s.uops, |u| u.kind == UopKind::DmaLoad && u.dst >= BANK_C0),
            0,
            "narrow Y is never C-loaded"
        );
        // A-stores: each ktr8 and v8 is stored once (staging for the
        // A->W re-pack / lazy eviction), each o8 once (pass B reloads it),
        // plus the final y8 output store: 2+2+2+1 = 7.
        let stores = count(&s.uops, |u| u.kind == UopKind::DmaStore && u.src < BANK_C0);
        assert_eq!(stores, 7, "A-stores for the re-packs, pass B, and output");
        let _ = (p, plan);
    }

    /// A hand-built program that pins both C banks with live regions and
    /// then asks for a third C output: the scheduler must bail (no C load
    /// exists to stage a live region off-chip).
    fn live_c_pressure_program() -> (Program, TensorPlan) {
        // Tensors: 0 x (A8 8x8, input), 1 x2 (A8 8x8), 2 w (W 8x8),
        // 3 w2 (W 8x8), 4 c0 (C 8x8), 5 c1 (C 8x8), 6 c3 (C 8x8).
        let tensors = vec![
            Tensor::new(0, "x", 8, 8, 8, Domain::A8),
            Tensor::new(1, "x2", 8, 8, 8, Domain::A8),
            Tensor::new(2, "w", 8, 8, 8, Domain::W),
            Tensor::new(3, "w2", 8, 8, 8, Domain::W),
            Tensor::new(4, "c0", 8, 8, 32, Domain::C),
            Tensor::new(5, "c1", 8, 8, 8, Domain::C),
            Tensor::new(6, "c3", 8, 8, 32, Domain::C),
        ];
        let mm_op = |b: u32, c: u32| {
            PrimOp::MatMul(MatMul {
                a: 0,
                b,
                c,
                m: 8,
                n: 8,
                k: 8,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight: Precision::Int8,
                zero_acc: true,
            })
        };
        let v = |kind: VecKind, in1: u32, out: u32| {
            PrimOp::Vec(VecOp {
                kind,
                in1,
                in2: NO_TENSOR,
                out,
                m: 8,
                n: 8,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: 0,
                in1_bits: 16,
                in2_bits: 0,
                out_bits: 16,
                pos: 0,
                kv_mask: false,
            })
        };
        let ops = vec![
            // c0 -> C0 (live: SiLU at op 3), the input x extended to c1 ->
            // C1 (live: RmsNorm at op 4): both C banks hold live regions
            // when op 2 needs a pair for c3.
            mm_op(2, 4),
            v(VecKind::Extend, 0, 5),
            mm_op(3, 6),
            v(VecKind::Silu, 4, 4),
            v(VecKind::RmsNorm, 5, 5),
        ];
        let program = Program::single("pressure", 7, tensors, ops, 0, 4);
        let plan = build_plan(&program, &e2e_cfg()).expect("plan");
        (program, plan)
    }

    #[test]
    fn live_c_pair_pressure_errors() {
        let (program, plan) = live_c_pressure_program();
        let err = schedule(&program, &plan, &e2e_cfg()).expect_err("must bail");
        assert!(
            err.to_string().contains("both C banks hold live regions"),
            "got: {err}"
        );
    }

    #[test]
    fn live_c_eviction_errors() {
        // Same program minus the third matmul: the RmsNorm wants a C bank,
        // but the non-in-place path is forced by giving it a distinct out
        // tensor whose bank is the live c0 bank... instead, check the
        // eviction path directly: an in-place RmsNorm on c1 keeps c1 alive
        // and the *transpose* variant needs the other bank. Build c0 live
        // + c1 live + a Transpose(c1 -> c0') whose dst is c0's bank.
        let (mut program, plan) = live_c_pressure_program();
        // Replace op 2 (the third matmul) with a Transpose c1 -> c3:
        // dst must be disjoint from src (C0) — C0 holds live c0 -> bail.
        program.ops_mut()[2] = PrimOp::Vec(VecOp {
            kind: VecKind::Transpose,
            in1: 5,
            in2: NO_TENSOR,
            out: 6,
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
        let err = schedule(&program, &plan, &e2e_cfg()).expect_err("must bail");
        assert!(
            err.to_string().contains("needed by later ops"),
            "got: {err}"
        );
    }

    /// Two quantized matmul streams (x -> c0 -> x8, x8 -> c1 -> y8) plus
    /// the Int8-in-C stream (Extend x8 -> x8c) — the substrate for the
    /// in-bank Sub (x8 and y8 in two A banks) and, with `conv_k = Some`,
    /// a Conv1D (K x 8 W weights -> yc).
    fn two_stream_program(conv_k: Option<u32>, output: u32) -> (Program, TensorPlan) {
        // Tensors: 0 x (A8 8x8, input), 1 w (W 8x8), 2 c0 (C 8x8),
        // 3 x8 (A8 8x8), 4 w2 (W 8x8), 5 c1 (C 8x8), 6 y8 (A8 8x8),
        // 7 x8c (C 8x8, the Int8-in-C stream), and optionally
        // 8 wcv (W Kx8) + 9 yc (C 8x8) for a Conv1D.
        let mut tensors = vec![
            Tensor::new(0, "x", 8, 8, 8, Domain::A8),
            Tensor::new(1, "w", 8, 8, 8, Domain::W),
            Tensor::new(2, "c0", 8, 8, 32, Domain::C),
            Tensor::new(3, "x8", 8, 8, 8, Domain::A8),
            Tensor::new(4, "w2", 8, 8, 8, Domain::W),
            Tensor::new(5, "c1", 8, 8, 32, Domain::C),
            Tensor::new(6, "y8", 8, 8, 8, Domain::A8),
            Tensor::new(7, "x8c", 8, 8, 8, Domain::C),
        ];
        let ss = |in1: u32, out: u32| {
            PrimOp::Vec(VecOp {
                kind: VecKind::ScaleShift,
                in1,
                in2: NO_TENSOR,
                out,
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
            })
        };
        let mm_op = |a: u32, b: u32, c: u32| {
            PrimOp::MatMul(MatMul {
                a,
                b,
                c,
                m: 8,
                n: 8,
                k: 8,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight: Precision::Int8,
                zero_acc: true,
            })
        };
        let mut ops = vec![
            mm_op(0, 1, 2),
            ss(2, 3),
            mm_op(3, 4, 5),
            ss(5, 6),
            // The Int8-in-C stream: Extend x8 to C.
            PrimOp::Vec(VecOp {
                kind: VecKind::Extend,
                in1: 3,
                in2: NO_TENSOR,
                out: 7,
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
            }),
        ];
        match conv_k {
            Some(k) => {
                tensors.push(Tensor::new(8, "wcv", k, 8, 8, Domain::W));
                tensors.push(Tensor::new(9, "yc", 8, 8, 8, Domain::C));
                ops.push(PrimOp::Vec(VecOp {
                    kind: VecKind::Conv1D,
                    in1: 7,
                    in2: 8,
                    out: 9,
                    m: 8,
                    n: 8,
                    off1: 0,
                    off2: 0,
                    off_out: 0,
                    shift: k as u8,
                    in1_bits: 8,
                    in2_bits: 8,
                    out_bits: 8,
                    pos: 0,
                    kv_mask: false,
                }));
            }
            // In-bank Sub: y8 = x8 - y8 (out == in2).
            None => {
                ops.push(PrimOp::Vec(VecOp {
                    kind: VecKind::Sub,
                    in1: 3,
                    in2: 6,
                    out: 6,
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
            }
        }
        let program = Program::single("twostream", 7, tensors, ops, 0, output);
        let plan = build_plan(&program, &e2e_cfg()).expect("plan");
        (program, plan)
    }

    /// In-bank Sub (doc §2.2/§4.3): the exact Add mirror — in1 from the
    /// src A bank, in2 from the dst A bank, `y = clamp8(in1 - in2)` in
    /// place on in2.
    #[test]
    fn sub_schedule_in_bank_two_a_banks() {
        let (program, plan) = two_stream_program(None, 6);
        let s = schedule(&program, &plan, &e2e_cfg()).expect("schedules");
        s.verify(&e2e_cfg()).expect("legal");
        let subs: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::VecPost && u.vec_op == VecKind::Sub as u8)
            .collect();
        assert_eq!(subs.len(), 1, "one in-bank Sub: {program:?}");
        let sub = subs[0];
        assert!(
            (sub.dst == BANK_A0 || sub.dst == BANK_A1)
                && (sub.src == BANK_A0 || sub.src == BANK_A1)
                && sub.dst != sub.src,
            "Sub reads two distinct A banks and writes the dst: {sub:?}"
        );
        assert_eq!(sub.shift, 0, "the Sub uop carries no shift");
        assert!(s.est_cycles > 0);
    }

    /// In-place C-bank Scale (doc §2.2/§4.3): the factor rides `scale_u`
    /// (w5[23:16]); the uop's `shift` slot stays 0 (checked at decode).
    #[test]
    fn scale_schedule_in_place_c_bank() {
        // Output = Scale(x8c, u = 200): in place on the C stream.
        let (mut program, plan) = two_stream_program(None, 7);
        program.ops_mut().push(PrimOp::Vec(VecOp {
            kind: VecKind::Scale,
            in1: 7,
            in2: NO_TENSOR,
            out: 7,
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
        let s = schedule(&program, &plan, &e2e_cfg()).expect("schedules");
        s.verify(&e2e_cfg()).expect("legal");
        let scales: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::VecPost && u.vec_op == VecKind::Scale as u8)
            .collect();
        assert_eq!(scales.len(), 1, "one in-place Scale: {program:?}");
        let sc = scales[0];
        assert_eq!(sc.src, sc.dst, "Scale is in place on one C bank");
        assert!(sc.dst >= BANK_C0, "the Scale bank is a C bank");
        assert_eq!(sc.shift, 0, "the factor leaves the shift slot");
        assert_eq!(sc.scale_u, 200, "the factor rides scale_u");
    }

    /// Conv1D K=4, cross-bank (doc §2.2/§4.3): the K=4 x n=8 Int8 weight
    /// rows (a W tensor) A-load into the bank mirrored on the x bank, and
    /// the uop reads/writes two distinct C banks.
    #[test]
    fn conv1d_schedule_cross_bank_k4() {
        let (program, plan) = two_stream_program(Some(4), 9);
        let s = schedule(&program, &plan, &e2e_cfg()).expect("schedules");
        s.verify(&e2e_cfg()).expect("legal");
        let convs: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::VecPost && u.vec_op == VecKind::Conv1D as u8)
            .collect();
        assert_eq!(convs.len(), 1, "one single-shot Conv1D: {program:?}");
        let cv = convs[0];
        assert!(
            cv.dst >= BANK_C0 && cv.src >= BANK_C0 && cv.dst != cv.src,
            "cross-bank Conv1D reads/writes two C banks: {cv:?}"
        );
        assert_eq!(cv.shift, 4, "K rides the shift field");
        assert_eq!((cv.m_off, cv.n_off), (8, 8));
        // The weights A-load: K=4 rows of n=8 bytes into an A bank.
        let w_loads: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::DmaLoad && (u.dst == BANK_A0 || u.dst == BANK_A1))
            .collect();
        assert!(
            w_loads.iter().any(|u| u.m_off == 4 && u.n_off == 8),
            "the K x n weight rows A-load: {w_loads:?}"
        );
    }

    /// Conv1D K=1 in place: the dst C bank is the x bank (legal for every
    /// K — the C read latches each row before the previous row's C write).
    #[test]
    fn conv1d_schedule_in_place_k1() {
        // In place: the Conv1D writes the x stream (output = x8c).
        let (mut program, plan) = two_stream_program(Some(1), 7);
        match program.ops_mut().last_mut().expect("the Conv1D") {
            PrimOp::Vec(v) => v.out = 7,
            _ => panic!("the last op is the Conv1D"),
        }
        let s = schedule(&program, &plan, &e2e_cfg()).expect("schedules");
        s.verify(&e2e_cfg()).expect("legal");
        let convs: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::VecPost && u.vec_op == VecKind::Conv1D as u8)
            .collect();
        assert_eq!(convs.len(), 1, "one in-place Conv1D: {program:?}");
        assert_eq!(convs[0].src, convs[0].dst, "K=1 in place on the x bank");
        assert_eq!(convs[0].shift, 1);
    }

    #[test]
    fn est_cycles_counts_every_uop() {
        let (_, _plan, s) = schedule_model(vec![mm(8, 8, 8)]).expect("schedules");
        let cfg = e2e_cfg();
        let manual: u64 = s.uops.iter().map(|u| 2 + uop_busy(u, &cfg)).sum();
        assert_eq!(s.est_cycles, manual);
        // The self-test dominates the 1 KiB config.
        assert!(s.est_cycles > 2 * s.uops.len() as u64);
    }

    #[test]
    fn est_cycles_counts_loop_bodies() {
        let cfg = e2e_cfg();
        // Loop of three NOPs (2 cycles each) with count 4:
        // 2 (begin) + 4 * 6 (body) + 2 (end) = 28.
        let flat = vec![
            MicroOp::loop_begin(4, 16),
            MicroOp::nop(),
            MicroOp::nop(),
            MicroOp::nop(),
            MicroOp::loop_end(),
        ];
        assert_eq!(est_cycles(&flat, &cfg), 2 + 4 * 6 + 2);
        // Nested loops: the inner framing rides the outer count. Inner =
        // 2 + 3 * 2 + 2 = 10; outer = 2 + 2 * 10 + 2 = 24.
        let nested = vec![
            MicroOp::loop_begin(2, 16),
            MicroOp::loop_begin(3, 8),
            MicroOp::nop(),
            MicroOp::loop_end(),
            MicroOp::loop_end(),
        ];
        assert_eq!(est_cycles(&nested, &cfg), 2 + 2 * 10 + 2);
    }

    /// GDN (doc §5.2): each head's per-step recurrence rolls into one
    /// `LOOP_BEGIN(m, beat_pad(d_h))` frame — the loop-live state is a
    /// resident A-bank tenant (no body A-load), the stream rows ride the
    /// frame delta, and the body is 3 single-tile matmuls (incl. the
    /// k = 1 rank-1 correction) + 8 in-bank vector ops.
    #[test]
    fn gdn_body_rolls_into_loop_frame() {
        let (p, _plan, s) = schedule_model(vec![LayerSpec::GatedDeltaNet {
            m: 8,
            d: 8,
            heads: 2,
            weight: Precision::Int8,
            act: Precision::Int8,
        }])
        .expect("schedules");
        let d_h = 4u32;
        // One frame per head, count = the m steps, delta = the stream
        // region row pitch.
        let lbs: Vec<usize> = (0..s.uops.len())
            .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
            .collect();
        assert_eq!(lbs.len(), 2, "one loop frame per head");
        let delta = crate::plan::beat_pad(&e2e_cfg(), d_h);
        for &lb in &lbs {
            assert_eq!(s.uops[lb].len, 8, "count = the m steps");
            assert_eq!(s.uops[lb].ext_addr, delta, "delta = beat_pad(d_h)");
        }
        // The rolled body (first frame): 16 uops = 4 loads + 1 store +
        // 3 computes + 8 vector ops.
        let le = s.uops[lbs[0] + 1..]
            .iter()
            .position(|u| u.kind == UopKind::LoopEnd)
            .expect("the frame closes")
            + lbs[0]
            + 1;
        let body = &s.uops[lbs[0] + 1..le];
        assert_eq!(body.len(), 16, "the 16-uop body: {body:?}");
        assert_eq!(count(body, |u| u.kind == UopKind::DmaLoad), 4);
        assert_eq!(count(body, |u| u.kind == UopKind::DmaStore), 1);
        assert_eq!(count(body, |u| u.kind == UopKind::ComputeTile), 3);
        assert_eq!(count(body, |u| u.kind == UopKind::VecPost), 8);
        // The three body matmuls in body order: S·k̂ (d_h,1,d_h), the
        // rank-1 correction (d_h,d_h,1), S·q (d_h,1,d_h) — single tiles,
        // zero offsets, zero-accumulated fresh every iteration.
        let cks: Vec<(u8, u8, u16)> = body
            .iter()
            .filter(|u| u.kind == UopKind::ComputeTile)
            .map(|u| (u.m_t, u.n_t, u.k_t))
            .collect();
        assert_eq!(
            cks,
            vec![(4, 1, 4), (4, 4, 1), (4, 1, 4),],
            "the body matmul shapes: {cks:?}"
        );
        assert!(
            body.iter()
                .filter(|u| u.kind == UopKind::ComputeTile)
                .all(|u| u.m_off == 0 && u.n_off == 0 && u.k_off == 0),
            "body matmuls are single tiles at the origin"
        );
        // The state-update Sub's stream operand is co-located above the
        // loop-live state (the src A-bank row offset), and the rank-1
        // sum-back is an in-bank Add over the state tenant.
        let sub = body
            .iter()
            .find(|u| u.kind == UopKind::VecPost && u.vec_op == VecKind::Sub as u8)
            .expect("the state-update Sub");
        assert_eq!(
            sub.row_off_asrc, d_h as u16,
            "the v8 stream row sits above the state"
        );
        assert_eq!(sub.row_off_a, 0, "the state tenant is at row 0");
        assert!(
            body.iter()
                .any(|u| u.kind == UopKind::VecPost && u.vec_op == VecKind::Add as u8),
            "the correction sum-back Add"
        );
        // The loop-live state is resident: exactly one body A-load (the
        // v8 stream row); the o8 stream row is the body's one A-store.
        assert_eq!(
            count(body, |u| u.kind == UopKind::DmaLoad
                && matches!(u.dst, 2 | 3)),
            1,
            "only the v8 stream row A-loads in the body: {body:?}"
        );
        // The loop carries the four (m, d_h) streams.
        let streams = p
            .ops()
            .iter()
            .find_map(|op| match op {
                PrimOp::Loop { streams, .. } => Some(streams.clone()),
                _ => None,
            })
            .expect("the GDN loop");
        assert_eq!(streams.len(), 4, "q8, k8n, v8, o8");
        // Phase 3a bit-identity: every body DMA of a single-level loop
        // is a stream DMA riding the one frame — the stepping masks stay
        // 0, so the encoding is unchanged from the pre-mask schedules
        // (the deltas above are the same too).
        assert!(
            body.iter()
                .filter(|u| u.kind == UopKind::DmaLoad || u.kind == UopKind::DmaStore)
                .all(|u| u.frame_mask() == 0),
            "the single-level GDN body DMAs carry no frame exclusions: {body:?}"
        );
    }

    /// The GDN head-loop lowering (plan Phase 5d-4, 16x16 geometry — the
    /// gate holds): the TWO-loop structure. The head frame (count = heads,
    /// delta = the packed-stream step B = R·d_h) wraps pass A + the nested
    /// time frame (count = m, delta = beat_pad(d_h)); the pass-B head frame
    /// (count = heads, delta = B) wraps the single resident-accumulator
    /// matmul. The pass-A / pass-B W-loads and the write-backs all step at
    /// B (frame uniformity); the `x` in-body A-load and the nested state's
    /// zero A-load are iteration-invariant (mask `DMA_FRAME_STEP_NONE`).
    /// O(1) in heads: heads = 2 adds exactly the head frames' uops over
    /// heads = 1 (which pushes none).
    #[test]
    fn gdn_head_loops_schedule() {
        let cfg16 = HwConfig {
            pe_rows: 16,
            pe_cols: 16,
            vector_lanes: 16,
            ..e2e_cfg()
        };
        let gdn = |heads: u32| LayerSpec::GatedDeltaNet {
            m: 8,
            d: 16,
            heads,
            weight: Precision::Int8,
            act: Precision::Int8,
        };
        let sched = |heads: u32| {
            let p = lower(&graph(vec![gdn(heads)]), &cfg16).expect("lowers");
            let plan = build_plan(&p, &cfg16).expect("plans");
            schedule(&p, &plan, &cfg16).expect("schedules")
        };
        let s = sched(2);
        let d_h = 8u32;
        let row_block = 16u32; // R = max(m, d): the packed streams' row pitch
        let b = row_block * d_h; // the head frame's delta = the W block pitch
        // Three frames, in emission order: head, time, pass-B head.
        let lbs: Vec<usize> = (0..s.uops.len())
            .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
            .collect();
        assert_eq!(lbs.len(), 3, "head + time + pass-B head frames");
        let frames: Vec<(u32, u32)> = lbs
            .iter()
            .map(|&i| (s.uops[i].len, s.uops[i].ext_addr))
            .collect();
        assert_eq!(frames, vec![(2, b), (8, d_h), (2, b)]);
        assert_eq!(
            count(&s.uops, |u| u.kind == UopKind::LoopEnd),
            3,
            "every frame closes"
        );
        // The iteration-invariant DMAs: the `x` in-body A-load(s) and the
        // nested state's zero A-load carry the all-frames mask (unshifted
        // 0xf — the masked form is DMA_FRAME_STEP_NONE).
        let invariant_loads: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::DmaLoad && u.frame_mask() == 0xf)
            .collect();
        assert!(
            invariant_loads.len() >= 3,
            "the x A-loads (q-proj + v-proj) + the state zero A-load are \
             iteration-invariant: {}",
            invariant_loads.len()
        );
        // No spurious eviction A-stores of the body-internal tensors
        // (k8 / p8 / corr8 — dead at the head loop, dropped store-free):
        // exactly the four stream write-backs (q8, k8n, v8, o8) + the
        // output A-store (y8), regardless of heads.
        let stores: Vec<u32> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::DmaStore)
            .map(|u| u.ext_addr)
            .collect();
        assert_eq!(
            stores.len(),
            5,
            "4 stream write-backs + the output A-store, no eviction stores: {stores:?}"
        );
        // O(1) in heads: heads = 2 pushes two head frames (LOOP_BEGIN +
        // LOOP_END each) over heads = 1 (count = 1 pushes none) — and
        // nothing else.
        let s1 = sched(1);
        assert_eq!(
            s.uops.len() as i64 - s1.uops.len() as i64,
            4,
            "the head frames are the only heads-dependent uops"
        );
    }

    /// The uop-ROM invariant (plan Decision 8): the looped GDN's uop count
    /// is O(1) in `heads` — the repetition factor lives in the frame
    /// `count`, never in the uop stream. Sweeping `heads` at a fixed `d`
    /// (the real-world scaling axis — d_h = d/heads changes): the uop count
    /// is IDENTICAL for heads = 2 and heads = 4 (the frame counts differ,
    /// not the uops) and exactly the four head-frame uops (2 LOOP_BEGIN +
    /// 2 LOOP_END) more than heads = 1 (count = 1 pushes no frame). The
    /// 32x32/4 KiB geometry passes the gate at every d_h in the sweep
    /// (d_h = 32/16/8, all beat-aligned; d = 32 <= pe_cols; m = 8 <= the
    /// slice depths).
    #[test]
    fn gdn_head_loops_rom_o1_in_heads() {
        let cfg = HwConfig {
            pe_rows: 32,
            pe_cols: 32,
            weight_sram_kb: 4,
            act_sram_kb: 4,
            acc_sram_kb: 4,
            vector_lanes: 32,
            ..e2e_cfg()
        };
        let sched = |heads: u32| {
            let p = lower(
                &graph(vec![LayerSpec::GatedDeltaNet {
                    m: 8,
                    d: 32,
                    heads,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                }]),
                &cfg,
            )
            .expect("lowers");
            let plan = build_plan(&p, &cfg).expect("plans");
            schedule(&p, &plan, &cfg).expect("schedules")
        };
        let u1 = sched(1).uops.len();
        let u2 = sched(2).uops.len();
        let u4 = sched(4).uops.len();
        assert_eq!(
            u2, u4,
            "heads = 2 and heads = 4 differ only in the frame counts, \
             not the uop count ({u2} vs {u4})"
        );
        assert_eq!(
            u2 - u1,
            4,
            "heads >= 2 pushes the two head frames (2 LOOP_BEGIN + 2 \
             LOOP_END) over heads = 1, and nothing else ({u1} vs {u2})"
        );
    }

    /// The looped attention fast path (plan Phase 6a) schedules: the true
    /// nesting (heads=4, kv_heads=2, g=2 — every level pushes a frame) and
    /// the O(1)-in-heads invariant. At the 32x32/4 KiB geometry (m=8,
    /// d=32, R=32, d_h=8 — d_h beat-aligned, every body matmul
    /// single-tile):
    /// - **Frame census** (heads=4, kv=2): A1 (count=2, delta =
    ///   K_rows·m = g·R·d_h = 512), A2 (count=2, delta = R·d_h = 256),
    ///   pass-B (count=4, delta = R·d_h = 256) — every frame's riders (the
    ///   ktr8/v8/o8 write-backs, the S/O mm B-loads, the stepped W-loads)
    ///   share one pitch, so `frame_delta`'s uniformity holds;
    /// - **Store census**: exactly the three stream write-backs (ktr8, v8,
    ///   o8) + the output A-store — no eviction stores (the body-internal
    ///   tensors are dead at the loop level);
    /// - **O(1) in heads**: heads=2/kv=1 (g=2: the A2 frame) and
    ///   heads=2/kv=2 (g=1: the A1 frame) push the SAME two frames and the
    ///   same uop count — the repetition lives in the counts, never the
    ///   uop stream.
    #[test]
    fn attention_head_loops_schedule() {
        let cfg32 = HwConfig {
            pe_rows: 32,
            pe_cols: 32,
            weight_sram_kb: 4,
            act_sram_kb: 4,
            acc_sram_kb: 4,
            vector_lanes: 32,
            ..e2e_cfg()
        };
        let attn = |heads: u32, kv: u32| LayerSpec::FusedAttention {
            m: 8,
            d: 32,
            heads,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: Some(kv),
            rope_dim: Some(8),
        };
        let sched = |heads: u32, kv: u32| {
            let p = lower(&graph(vec![attn(heads, kv)]), &cfg32).expect("lowers");
            let plan = build_plan(&p, &cfg32).expect("plans");
            schedule(&p, &plan, &cfg32).expect("schedules")
        };
        // The true nesting: every level pushes a frame.
        let s = sched(4, 2);
        let lbs: Vec<usize> = (0..s.uops.len())
            .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
            .collect();
        assert_eq!(lbs.len(), 3, "A1 + A2 + pass-B frames");
        let frames: Vec<(u32, u32)> = lbs
            .iter()
            .map(|&i| (s.uops[i].len, s.uops[i].ext_addr))
            .collect();
        // A1: count = kv_heads = 2, delta = K_rows·m = g·R·d_h = 512.
        // A2: count = g = 2, delta = R·d_h = 256.
        // B:  count = heads = 4, delta = R·d_h = 256.
        assert_eq!(frames, vec![(2, 512), (2, 256), (4, 256)]);
        assert_eq!(
            count(&s.uops, |u| u.kind == UopKind::LoopEnd),
            3,
            "every frame closes"
        );
        // The iteration-invariant DMAs: the three body matmul A-loads of
        // `x` (the K/V projections in A1, the Q projection in A2 — x is
        // no level's stream, every frame excluded).
        let invariant_loads: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::DmaLoad && u.frame_mask() == 0xf)
            .collect();
        assert_eq!(
            invariant_loads.len(),
            3,
            "the x A-loads (K proj + V proj + Q proj) are iteration-invariant"
        );
        // Exactly the three stream write-backs + the output A-store: the
        // body-internal tensors (k8 / q8 / p8 / ktr / ...) are dead at the
        // loop level — dropped store-free, no eviction uops inside frames.
        let stores: Vec<u32> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::DmaStore)
            .map(|u| u.ext_addr)
            .collect();
        assert_eq!(
            stores.len(),
            4,
            "3 stream write-backs + the output A-store, no eviction stores: {stores:?}"
        );
        // O(1) in heads: the two nestings push the same two frames over
        // the same uop count — the repetition factor is the counts, not
        // the uops.
        let g2 = sched(2, 1); // g = 2: the A2 frame (A1 inlines at count = 1)
        let g1 = sched(2, 2); // g = 1: the A1 frame (A2 inlines at count = 1)
        assert_eq!(
            g2.uops.len(),
            g1.uops.len(),
            "same uop count ({:?})",
            g2.uops.len()
        );
        let lbs2: Vec<usize> = (0..g2.uops.len())
            .filter(|&i| g2.uops[i].kind == UopKind::LoopBegin)
            .collect();
        assert_eq!(lbs2.len(), 2, "two frames in both nestings");
        let frames2: Vec<(u32, u32)> = lbs2
            .iter()
            .map(|&i| (g2.uops[i].len, g2.uops[i].ext_addr))
            .collect();
        // g=2: A2 (count=2, delta = R·d_h = 512) + B (count=2, same);
        // g=1: A1 (count=2, delta = K_rows·m = 512) + B (same) — the two
        // nestings are frame-isomorphic.
        assert_eq!(frames2, vec![(2, 512), (2, 512)]);
    }

    /// [`classify_w_load`]: the frame-stepping classification of a
    /// W-domain body W-load — it rides the innermost `weight_off_step ≠ 0`
    /// level's frame at the region's block pitch and excludes every other
    /// active frame; with no stepping level it is iteration-invariant.
    #[test]
    fn classify_w_load_masks_and_steps() {
        let hs = Region {
            tensor: 1,
            ext_addr: 64,
            rows: 4,
            cols: 8,
            stride: 8,
            layout: RegionLayout::HeadSliced {
                heads: 2,
                block_rows: 2,
                block_cols: 8,
                off_step: 2,
                pitch: 32,
            },
        };
        let dense = Region {
            layout: RegionLayout::Dense,
            ..hs
        };
        let streams = [StreamSpec {
            tensor: 0,
            row_advance: 4,
            col_advance: 0,
        }];
        // One stepping frame: the W-load rides it at (wos/off_step)·pitch,
        // excluding nothing (the only frame).
        let frames = [FrameCtx {
            frame: Some(0),
            streams: &streams,
            weight_off_step: 2,
        }];
        let (mask, rides) = classify_w_load(&frames, &hs).expect("classifies");
        assert_eq!(mask, 0, "the only frame is ridden, not excluded");
        assert_eq!(rides, vec![(0, 32)], "1 block step · pitch 32");
        // A multi-block step: wos 4 over off_step 2 -> 2 block steps.
        let frames = [FrameCtx {
            frame: Some(0),
            streams: &streams,
            weight_off_step: 4,
        }];
        let (_, rides) = classify_w_load(&frames, &hs).expect("classifies");
        assert_eq!(rides, vec![(0, 64)]);
        // A step that is not a block multiple bails.
        let frames = [FrameCtx {
            frame: Some(0),
            streams: &streams,
            weight_off_step: 3,
        }];
        let err = classify_w_load(&frames, &hs)
            .expect_err("must bail")
            .to_string();
        assert!(err.contains("not a multiple"), "{err}");
        // Two frames, the inner one stepping: the W-load rides the inner
        // frame and excludes the outer one (bit 0).
        let frames = [
            FrameCtx {
                frame: Some(0),
                streams: &streams,
                weight_off_step: 0,
            },
            FrameCtx {
                frame: Some(1),
                streams: &streams,
                weight_off_step: 2,
            },
        ];
        let (mask, rides) = classify_w_load(&frames, &hs).expect("classifies");
        assert_eq!(mask, 0b0001, "the outer frame is excluded");
        assert_eq!(rides, vec![(1, 32)]);
        // No stepping level: iteration-invariant — every active frame
        // excluded when frames are active, the default 0 otherwise.
        let frames = [FrameCtx {
            frame: Some(0),
            streams: &streams,
            weight_off_step: 0,
        }];
        let (mask, rides) = classify_w_load(&frames, &hs).expect("classifies");
        assert_eq!(mask, 0xf);
        assert!(rides.is_empty());
        let (mask, rides) = classify_w_load(&[], &hs).expect("classifies");
        assert_eq!(mask, 0);
        assert!(rides.is_empty());
        // A count == 1 level pushes no frame: its weight step contributes
        // nothing (only t = 0 runs) — invariant under the outer frame.
        let frames = [FrameCtx {
            frame: None,
            streams: &streams,
            weight_off_step: 2,
        }];
        let (mask, rides) = classify_w_load(&frames, &hs).expect("classifies");
        assert_eq!(mask, 0, "no active frame to exclude");
        assert!(rides.is_empty());
        // A dense region ignores b_off: iteration-invariant even under a
        // stepping frame (the golden's dense read agrees).
        let frames = [FrameCtx {
            frame: Some(0),
            streams: &streams,
            weight_off_step: 2,
        }];
        let (mask, rides) = classify_w_load(&frames, &dense).expect("classifies");
        assert_eq!(mask, 0xf);
        assert!(rides.is_empty());
    }

    /// A head loop stepping `weight_off_step` over a weight tensor's head
    /// blocks (plan Phase 5c — the GDN head loop's body shape, minimally):
    /// the loop streams `x` (row_advance 4 -> frame step 32) and its body
    /// matmul reads the (4 x 8) weight `w` in (2 x 8) row blocks at
    /// `b_off + t·2` — the region's pitch is the frame step (32 > the
    /// natural 16, so the blocks are padded). The resident state `s`
    /// accumulates the streamed row (the Add's A-load rides the frame at
    /// 32 — the same delta as the stepping W-load: one frame, one delta);
    /// the quantized product writes back to `y`.
    ///
    /// The emitted frame carries delta = the block pitch: the body runs at
    /// the iteration-0 addresses, the W-load at `block_addr(0)` (riding the
    /// frame, no exclusion), and the frame steps both riders by the pitch
    /// per iteration.
    #[test]
    fn w_stepping_loop_body_schedulable() {
        let p = wstep_loop_program();
        let c = e2e_cfg();
        let plan = build_plan(&p, &c).expect("plans");
        // The weight region: 2 pitched blocks of (2 x 8) at the frame step.
        let w = plan.region(1).expect("w region");
        assert_eq!(
            w.layout,
            RegionLayout::HeadSliced {
                heads: 2,
                block_rows: 2,
                block_cols: 8,
                off_step: 2,
                pitch: 32,
            },
            "{:?}",
            w.layout
        );
        let s = schedule(&p, &plan, &c).expect("schedules");
        s.verify(&c).expect("legal");
        // One frame: LOOP_BEGIN(2, 32) — the stream A-load and the stepping
        // W-load share the pitch delta.
        let lbs: Vec<usize> = (0..s.uops.len())
            .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
            .collect();
        assert_eq!(lbs.len(), 1, "one frame: {:?}", s.uops);
        assert_eq!(s.uops[lbs[0]].len, 2, "the trip count");
        assert_eq!(s.uops[lbs[0]].ext_addr, 32, "the block-pitch delta");
        // The body: the stream A-load (mask 0 — rides the frame) and the
        // W-load at block_addr(0) (riding the frame, no exclusion), the
        // packed load at the weight precision.
        let body = &s.uops[lbs[0] + 1..s.uops.len() - 1];
        let loads: Vec<&MicroOp> = body.iter().filter(|u| u.kind == UopKind::DmaLoad).collect();
        assert_eq!(loads.len(), 2, "the A-load + the W-load: {body:?}");
        assert!(
            loads.iter().all(|u| u.frame_mask() == 0),
            "both DMAs ride the one frame: {loads:?}"
        );
        let w_load = loads
            .iter()
            .find(|u| u.dst == sdac_ir::microcode::BANK_W0 || u.dst == sdac_ir::microcode::BANK_W1)
            .copied()
            .expect("a W-bank W-load");
        assert_eq!(w_load.ext_addr, w.block_addr(0), "the block-0 address");
        assert_eq!(
            w_load.flags & 0x3,
            Precision::Int8.dma_pack_flag() & 0x3,
            "the packed weight load"
        );
        assert_eq!(w_load.m_off, 2, "the block's rows");
        assert_eq!(w_load.n_off, 8, "the block's cols");
    }

    /// The W-stepping head loop the 5c scheduler test schedules (the e2e
    /// bit-exact test mirrors it): the resident state `s` (1 x 8, zero
    /// A-load) accumulates the streamed `x` row per iteration (Add, in
    /// place), the body matmul reads the (2 x 8) weight block at
    /// `b_off + t·2` (the (4 x 8) tensor's row blocks; the region's pitch
    /// is the frame step 32), and the quantized product writes back to `y`.
    fn wstep_loop_program() -> Program {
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
        Program::single("wstep-loop", 7, tensors, vec![loop_op], 0, 4)
    }

    /// A resident accumulator (plan Phase 5d-2) schedules: the body matmul's
    /// `zero_acc = false` C tenant is pre-placed by a pre-frame zero C-load
    /// (one DmaLoad into a C bank, before LOOP_BEGIN, 1 row x 8 words) and
    /// the compute carries (`FLAG_ZERO_ACC` clear). `Schedule::verify`
    /// re-checks the encoding.
    #[test]
    fn scheduler_resident_accumulator_schedulable() {
        let p = resident_acc_program();
        let c = e2e_cfg();
        let plan = build_plan(&p, &c).expect("plans");
        let s = schedule(&p, &plan, &c).expect("schedules");
        s.verify(&c).expect("legal");
        // The frame: one LOOP_BEGIN (count 4).
        let lb = (0..s.uops.len())
            .find(|&i| s.uops[i].kind == UopKind::LoopBegin)
            .expect("LOOP_BEGIN");
        assert_eq!(s.uops[lb].len, 4, "trip count");
        // The pre-frame zero C-load: one DmaLoad into a C bank, before the
        // frame (it must NOT be inside — it would re-zero every iteration).
        let c_loads: Vec<usize> = (0..lb)
            .filter(|&i| {
                s.uops[i].kind == UopKind::DmaLoad
                    && (s.uops[i].dst == BANK_C0 || s.uops[i].dst == BANK_C1)
            })
            .collect();
        assert_eq!(c_loads.len(), 1, "the one pre-frame C-load: {:?}", s.uops);
        let cl = &s.uops[c_loads[0]];
        assert_eq!(cl.m_off, 1, "1 row");
        assert_eq!(cl.n_off, 8, "8 words");
        // The single compute (the body matmul) carries: FLAG_ZERO_ACC clear.
        let comps: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::ComputeTile)
            .collect();
        assert_eq!(comps.len(), 1, "one body matmul: {:?}", s.uops);
        assert_eq!(
            comps[0].flags & sdac_ir::microcode::FLAG_ZERO_ACC,
            0,
            "the resident accumulator's compute carries (zero_acc = false)"
        );
    }

    /// A nested resident accumulator bails: the pre-frame zero C-load cannot
    /// run once per program at a nested level (the golden carries the
    /// accumulator across the enclosing iterations — doc §5.1).
    #[test]
    fn scheduler_rejects_nested_resident_accumulator() {
        let mut p = resident_acc_program();
        let inner = p.subroutines[0].ops.remove(0);
        // Wrap in an outer loop (no streams): the resident-accumulator loop
        // is now level 1.
        let outer = PrimOp::Loop {
            count: 2,
            streams: vec![],
            weight_off_step: 0,
            body: vec![inner],
        };
        p.subroutines[0].ops.push(outer);
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let err = schedule(&p, &plan, &e2e_cfg())
            .expect_err("must bail")
            .to_string();
        assert!(err.contains("nested resident accumulator"), "{err}");
    }

    /// A resident accumulator in a multi-matmul body bails: a second body
    /// matmul would clobber the accumulator's C tenant at runtime (the bank
    /// juggling lands with the GDN lowering).
    #[test]
    fn scheduler_rejects_multi_matmul_resident_accumulator() {
        let mut p = resident_acc_program();
        // A second C tensor + a fresh-C matmul onto it (so the body has two
        // matmuls; the resident one's count check bails first).
        p.tensors.push(Tensor::new(5, "acc2", 1, 8, 32, Domain::C));
        if let PrimOp::Loop { body, .. } = &mut p.subroutines[0].ops[0] {
            body.insert(
                2,
                PrimOp::MatMul(MatMul {
                    a: 1,
                    b: 3,
                    c: 5,
                    m: 1,
                    n: 8,
                    k: 8,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: Precision::Int8,
                    zero_acc: true,
                }),
            );
        }
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let err = schedule(&p, &plan, &e2e_cfg())
            .expect_err("must bail")
            .to_string();
        assert!(err.contains("single-matmul body"), "{err}");
    }

    /// A top-level matmul with `zero_acc == false` bails: the contract is
    /// loop-body-only (outside a frame there are no iterations — the
    /// non-loop accumulation is driven by the C tenant's residency).
    #[test]
    fn scheduler_rejects_zero_acc_false_top_level_matmul() {
        let tensors = vec![
            Tensor::new(0, "x", 8, 8, 8, Domain::A8),
            Tensor::new(1, "w", 8, 8, 8, Domain::W),
            Tensor::new(2, "c", 8, 8, 32, Domain::C),
        ];
        let p = Program::single(
            "top-acc",
            7,
            tensors,
            vec![PrimOp::MatMul(MatMul {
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
                zero_acc: false,
            })],
            0,
            2,
        );
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let err = schedule(&p, &plan, &e2e_cfg())
            .expect_err("must bail")
            .to_string();
        assert!(err.contains("zero_acc = false"), "{err}");
    }

    /// Phase 3a: nested loop levels frame recursively. An outer level
    /// (head-like, `row_advance = 2`) wraps an inner level (time-like,
    /// `row_advance = 1`); both stream `x`, only the inner streams `y`.
    /// The emitted stream carries two LOOP_BEGINs (outer first): the outer
    /// frame steps `x` by 2 region rows per iteration (delta = 2·stride),
    /// the inner frame steps `x` and `y` by 1 row (delta = stride). The
    /// body A-stores carry the per-frame stepping masks: `x` rides both
    /// frames (mask 0), `y` rides only the inner frame (mask 0b0001 — the
    /// outer frame excluded, so its address never advances with the head
    /// step).
    ///
    /// `x` and `y` are both plain A8 tensors (ASlot regions, beat-padded
    /// pitch — the per-frame canonical pitch the frame deltas require)
    /// written only by the body; the top-level matmul consumes the model
    /// input `u` (a Dense region) into the narrow live C `c` the body
    /// ScaleShifts read in their C bank.
    #[test]
    fn nested_loops_frame_recursively() {
        let tensors = vec![
            Tensor::new(0, "x", 4, 2, 8, Domain::A8),
            Tensor::new(1, "y", 4, 2, 8, Domain::A8),
            Tensor::new(2, "w", 1, 4, 8, Domain::W),
            Tensor::new(3, "c", 1, 4, 32, Domain::C),
            Tensor::new(4, "u", 1, 1, 8, Domain::A8),
        ];
        let ss = |out: u32| {
            PrimOp::Vec(VecOp {
                kind: VecKind::ScaleShift,
                in1: 3,
                in2: NO_TENSOR,
                out,
                m: 1,
                n: 2,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: sdac_ir::fp::shift_to_bits(32, 8) as u8,
                in1_bits: 32,
                in2_bits: 0,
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
                    tensor: 1,
                    row_advance: 1,
                    col_advance: 0,
                },
            ],
            weight_off_step: 0,
            body: vec![ss(0), ss(1)],
        };
        let outer = PrimOp::Loop {
            count: 2,
            streams: vec![StreamSpec {
                tensor: 0,
                row_advance: 2,
                col_advance: 0,
            }],
            weight_off_step: 0,
            body: vec![inner],
        };
        let p = Program::single(
            "nested",
            7,
            tensors,
            vec![
                PrimOp::MatMul(MatMul {
                    a: 4,
                    b: 2,
                    c: 3,
                    m: 1,
                    n: 4,
                    k: 1,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: Precision::Int8,
                    zero_acc: true,
                }),
                outer,
            ],
            4,
            0,
        );
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let s = schedule(&p, &plan, &e2e_cfg()).expect("schedules");
        s.verify(&e2e_cfg()).expect("legal");
        // The A8 region row pitch: 2 bytes beat-padded to the 64-bit bus.
        let stride = crate::plan::beat_pad(&e2e_cfg(), 2);
        assert_eq!(stride, 8);
        // Two frames: the outer level first, then the inner.
        let lbs: Vec<usize> = (0..s.uops.len())
            .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
            .collect();
        assert_eq!(lbs.len(), 2, "one frame per level: {:?}", s.uops);
        assert_eq!(s.uops[lbs[0]].len, 2, "outer trip count");
        assert_eq!(
            s.uops[lbs[0]].ext_addr,
            2 * stride,
            "the outer frame steps x by row_advance 2 rows"
        );
        assert_eq!(s.uops[lbs[1]].len, 2, "inner trip count");
        assert_eq!(
            s.uops[lbs[1]].ext_addr, stride,
            "the inner frame steps x and y by 1 row"
        );
        // The inner body: two ScaleShifts, each followed by its stream
        // A-store. x rides both frames (mask 0); y rides only the inner
        // frame (mask 0b0001 — the outer frame excluded).
        let rest = &s.uops[lbs[1] + 1..];
        let le = rest
            .iter()
            .position(|u| u.kind == UopKind::LoopEnd)
            .expect("the inner frame closes")
            + 1;
        let body = &rest[..le - 1];
        assert_eq!(
            body.len(),
            4,
            "2 vec ops + 2 A-stores, nothing else: {body:?}"
        );
        let stores: Vec<&MicroOp> = body
            .iter()
            .filter(|u| u.kind == UopKind::DmaStore)
            .collect();
        assert_eq!(stores.len(), 2, "one A-store per stream out: {body:?}");
        assert_eq!(stores[0].frame_mask(), 0, "x rides both frames");
        assert_eq!(
            stores[1].frame_mask(),
            0b0001,
            "y excludes the outer (head) frame"
        );
    }

    /// [`classify_dma`]: the per-frame stepping-exclude mask and the ride
    /// records, over the mask/ride combinations the frame stack produces.
    #[test]
    fn classify_dma_masks_and_rides() {
        let outer_streams = [StreamSpec {
            tensor: 0,
            row_advance: 2,
            col_advance: 0,
        }];
        let inner_streams = [
            StreamSpec {
                tensor: 0,
                row_advance: 1,
                col_advance: 0,
            },
            StreamSpec {
                tensor: 1,
                row_advance: 1,
                col_advance: 0,
            },
        ];
        let frames = [
            FrameCtx {
                frame: Some(0),
                streams: &outer_streams,
                weight_off_step: 0,
            },
            FrameCtx {
                frame: Some(1),
                streams: &inner_streams,
                weight_off_step: 0,
            },
        ];
        // x rides both frames: no exclusion; step = row_advance · stride.
        let (mask, rides) = classify_dma(&frames, 0, 8);
        assert_eq!(mask, 0, "a both-frames rider excludes nothing");
        assert_eq!(rides, vec![(0, 16), (1, 8)]);
        // y rides only the inner frame: the outer frame excluded (bit 0).
        let (mask, rides) = classify_dma(&frames, 1, 8);
        assert_eq!(mask, 0b0001);
        assert_eq!(rides, vec![(1, 8)]);
        // An unstreamed tensor under active frames: iteration-invariant —
        // every frame excluded (the unshifted DMA_FRAME_STEP_NONE).
        let (mask, rides) = classify_dma(&frames, 7, 8);
        assert_eq!(mask, 0xf);
        assert!(rides.is_empty());
        // No frames at all (a count == 1 top level): the default mask 0
        // keeps the pre-mask encoding bit-identical.
        let (mask, rides) = classify_dma(&[], 0, 8);
        assert_eq!(mask, 0);
        assert!(rides.is_empty());
        // A count == 1 level pushes no frame: a tensor streamed only by
        // it rides no pushed frame — invariant under the outer one.
        let one = [FrameCtx {
            frame: Some(0),
            streams: &outer_streams,
            weight_off_step: 0,
        }];
        let (mask, rides) = classify_dma(&one, 1, 8);
        assert_eq!(mask, 0xf, "y rides no pushed frame under one level");
        assert!(rides.is_empty());
    }

    /// [`frame_delta`]: the common per-iteration step of a frame's riders.
    #[test]
    fn frame_delta_uniform_mixed_empty() {
        let rides = vec![(0, 16), (1, 8), (1, 8)];
        assert_eq!(frame_delta(&rides, 0).expect("uniform"), 16);
        assert_eq!(frame_delta(&rides, 1).expect("uniform"), 8);
        // A frame no DMA rides: delta 0 (the term is unused).
        assert_eq!(frame_delta(&rides, 2).expect("no riders"), 0);
        // Mixed steps: the loop is inexpressible — the riders must share
        // one pitch (the plan's per-frame canonical-pitch rule).
        let mixed = vec![(0, 16), (0, 8)];
        let err = frame_delta(&mixed, 0).expect_err("must bail").to_string();
        assert!(err.contains("do not step by one uniform"), "{err}");
    }

    /// [`uop_rom_report`]: the total uop count + the per-subroutine
    /// breakdown (the uop ROM usage report, plan Decision 8).
    #[test]
    fn uop_rom_report_format() {
        let subs = vec![
            ScheduledSubroutine {
                name: "boot".into(),
                start_pc: 0,
                len: 3,
                est_cycles: 0,
            },
            ScheduledSubroutine {
                name: "main".into(),
                start_pc: 3,
                len: 39,
                est_cycles: 0,
            },
        ];
        assert_eq!(uop_rom_report(42, &subs), "42 uops (boot 3, main 39)");
        // A single subroutine (no comma) and an empty program (no parts).
        let one = vec![ScheduledSubroutine {
            name: "main".into(),
            start_pc: 0,
            len: 7,
            est_cycles: 0,
        }];
        assert_eq!(uop_rom_report(7, &one), "7 uops (main 7)");
        assert_eq!(uop_rom_report(0, &[]), "0 uops ()");
    }

    /// Phase 3b: the RoPE head loop (column stream). A depth-1 loop over
    /// the heads of one (4, 4) A8 input tensor: `col_advance = 2`, count 2
    /// — the body's RoPE view is the (4, 2) column block at column t·2,
    /// rotated in place (rope_dim = 2, full for the d_h = 2 head block;
    /// pos = 0, the hardware adds the row index). The frame steps the
    /// block's A-load AND A-store by `col_advance` bytes per iteration
    /// (delta = 2; both DMAs ride the frame, mask 0), and the body is
    /// three uops emitted once regardless of the trip count.
    #[test]
    fn rope_head_loop_frames_column_blocks() {
        let tensors = vec![Tensor::new(0, "x", 4, 4, 8, Domain::A8)];
        let p = Program::single(
            "rope-loop",
            7,
            tensors,
            vec![PrimOp::Loop {
                count: 2,
                streams: vec![StreamSpec {
                    tensor: 0,
                    row_advance: 0,
                    col_advance: 2,
                }],
                weight_off_step: 0,
                body: vec![PrimOp::Vec(VecOp {
                    kind: VecKind::RoPE,
                    in1: 0,
                    in2: 0,
                    out: 0,
                    m: 4,
                    n: 2,
                    off1: 0,
                    off2: 2,
                    off_out: 0,
                    shift: 0,
                    in1_bits: 8,
                    in2_bits: 8,
                    out_bits: 8,
                    pos: 0,
                    kv_mask: false,
                })],
            }],
            0,
            0,
        );
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let s = schedule(&p, &plan, &e2e_cfg()).expect("schedules");
        s.verify(&e2e_cfg()).expect("legal");
        // The frame: trip count 2, per-iteration byte step = col_advance.
        let lb = s
            .uops
            .iter()
            .position(|u| u.kind == UopKind::LoopBegin)
            .expect("a frame");
        assert_eq!(s.uops[lb].len, 2, "the trip count");
        assert_eq!(s.uops[lb].ext_addr, 2, "the frame steps by col_advance");
        // The body: three uops — A-load the (4, 2) block at column 0,
        // rotate in place, A-store it back.
        let le = s.uops[lb + 1..]
            .iter()
            .position(|u| u.kind == UopKind::LoopEnd)
            .expect("the frame closes")
            + 1;
        let body = &s.uops[lb + 1..lb + le];
        assert_eq!(body.len(), 3, "load, rotate, store: {body:?}");
        let region = plan.region(0).expect("x has a region");
        assert_eq!(body[0].kind, UopKind::DmaLoad);
        assert_eq!(body[0].ext_addr, region.ext_addr, "the block at column 0");
        assert_eq!(body[0].frame_mask(), 0, "the block rides the frame");
        assert_eq!(body[1].kind, UopKind::VecPost);
        assert_eq!(body[1].k_t, 0, "the FREQ class log2(d_h/2)");
        assert_eq!(body[1].k_off, 2, "the rope_dim pair bound");
        assert_eq!(body[1].ext_addr, 0, "the compile-time pos offset");
        assert_eq!(body[2].kind, UopKind::DmaStore);
        assert_eq!(body[2].ext_addr, region.ext_addr);
        assert_eq!(body[2].frame_mask(), 0);
    }

    /// A nested body RoPE bails (plan Phase 3b): the bank-juggling
    /// one-shots (tenant placement / eviction / staging) emit directly
    /// into the uop stream — inside an enclosing frame they would be
    /// captured into the enclosing body and step with it. Nested RoPE
    /// lands with the Phase 5/6 bank design.
    #[test]
    fn nested_rope_bails() {
        let tensors = vec![Tensor::new(0, "x", 4, 4, 8, Domain::A8)];
        let inner = PrimOp::Loop {
            count: 2,
            streams: vec![StreamSpec {
                tensor: 0,
                row_advance: 0,
                col_advance: 2,
            }],
            weight_off_step: 0,
            body: vec![PrimOp::Vec(VecOp {
                kind: VecKind::RoPE,
                in1: 0,
                in2: 0,
                out: 0,
                m: 4,
                n: 2,
                off1: 0,
                off2: 2,
                off_out: 0,
                shift: 0,
                in1_bits: 8,
                in2_bits: 8,
                out_bits: 8,
                pos: 0,
                kv_mask: false,
            })],
        };
        let outer = PrimOp::Loop {
            count: 2,
            streams: vec![],
            weight_off_step: 0,
            body: vec![inner],
        };
        let p = Program::single("nested-rope", 7, tensors, vec![outer], 0, 0);
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let err = schedule(&p, &plan, &e2e_cfg())
            .expect_err("must bail")
            .to_string();
        // The column-stream form's bank one-shots cannot run inside an
        // enclosing frame (plan Phase 6a lifted the bail only for the
        // DMA-free body-internal form — a resident A tenant, no
        // placement/eviction).
        assert!(err.contains("nested column-stream body RoPE"), "{err}");
    }

    /// A column stream's block width must equal `col_advance` (the
    /// region's columns tile into the trip-count blocks): a RoPE view
    /// wider than the step bails before anything emits.
    #[test]
    fn rope_column_stream_width_must_match_col_advance() {
        let tensors = vec![Tensor::new(0, "x", 4, 4, 8, Domain::A8)];
        let p = Program::single(
            "rope-wide",
            7,
            tensors,
            vec![PrimOp::Loop {
                count: 2,
                streams: vec![StreamSpec {
                    tensor: 0,
                    row_advance: 0,
                    col_advance: 2,
                }],
                weight_off_step: 0,
                body: vec![PrimOp::Vec(VecOp {
                    kind: VecKind::RoPE,
                    in1: 0,
                    in2: 0,
                    out: 0,
                    m: 4,
                    n: 4,
                    off1: 0,
                    off2: 2,
                    off_out: 0,
                    shift: 0,
                    in1_bits: 8,
                    in2_bits: 8,
                    out_bits: 8,
                    pos: 0,
                    kv_mask: false,
                })],
            }],
            0,
            0,
        );
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let err = schedule(&p, &plan, &e2e_cfg())
            .expect_err("must bail")
            .to_string();
        assert!(err.contains("view width n"), "{err}");
    }

    /// A nested body with loop *state* schedules (plan Phase 5d-1): the
    /// inner (time-like) loop's state `s` re-zeros per enclosing (head-like)
    /// iteration. The inner body accumulates the streamed `x` row into `s`
    /// in place (Add), extends `s` to C, and writes the quantized value back
    /// to the stream `y` — so `s`'s per-head reset is observable. The state
    /// zero A-load is a one-shot INSIDE the outer frame: it carries
    /// `DMA_FRAME_STEP_NONE` (a fixed-region address must not step with the
    /// frame), and the frame deltas are the streams' pitch steps (outer
    /// `row_advance 2` -> 2·stride, inner `row_advance 1` -> stride).
    #[test]
    fn nested_loop_body_with_state_schedulable() {
        let p = nested_state_program();
        let c = e2e_cfg();
        let plan = build_plan(&p, &c).expect("plans");
        let s = schedule(&p, &plan, &c).expect("schedules");
        s.verify(&c).expect("legal");
        // Two frames: the outer (head-like) first, then the inner (time-like).
        let lbs: Vec<usize> = (0..s.uops.len())
            .filter(|&i| s.uops[i].kind == UopKind::LoopBegin)
            .collect();
        assert_eq!(lbs.len(), 2, "one frame per level: {:?}", s.uops);
        let stride = crate::plan::beat_pad(&c, 8);
        assert_eq!(s.uops[lbs[0]].len, 2, "outer trip count");
        assert_eq!(
            s.uops[lbs[0]].ext_addr,
            2 * stride,
            "the outer frame steps x/y by row_advance 2"
        );
        assert_eq!(s.uops[lbs[1]].len, 2, "inner trip count");
        assert_eq!(
            s.uops[lbs[1]].ext_addr, stride,
            "the inner frame steps x/y by row_advance 1"
        );
        // The state zero A-load (a DmaLoad into an A bank) is
        // iteration-invariant — it sits inside the outer frame but must not
        // step with it (the fixed-region address). `frame_mask()` reads the
        // unshifted exclude mask: 0b1111 = every frame excluded.
        let state_loads: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| {
                u.kind == UopKind::DmaLoad
                    && (u.dst == BANK_A0 || u.dst == BANK_A1)
                    && u.frame_mask() == 0xf
            })
            .collect();
        assert_eq!(
            state_loads.len(),
            1,
            "the one iteration-invariant A-load: {:?}",
            s.uops
        );
        // The stream DMAs ride both frames (mask 0): the Add's x A-load and
        // the ScaleShift's y A-store step by the outer AND inner deltas.
        let riders: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| {
                matches!(u.kind, UopKind::DmaLoad | UopKind::DmaStore) && u.frame_mask() == 0
            })
            .collect();
        assert!(
            riders.len() >= 2,
            "the x A-load + y A-store ride both frames: {:?}",
            s.uops
        );
    }

    /// The nested-state program the 5d-1 test schedules (and the e2e test
    /// runs): a head-like outer loop (count 2, streams `x`/`y` at
    /// `row_advance 2`) wrapping a time-like inner loop (count 2, streams
    /// `x`/`y` at `row_advance 1`) whose body accumulates the streamed `x`
    /// row into the unproduced state `s` (in place), extends `s` to C, and
    /// writes the quantized value back to `y`. `s`'s per-head reset is the
    /// observable: each head re-accumulates from zero.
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
        Program::single("nested-state", 7, tensors, vec![outer], 0, 3)
    }

    /// The resident-accumulator program the 5d-2 test schedules (and the
    /// e2e test runs): a time-like loop (count 4, streams `x`/`y` at
    /// `row_advance 1`) whose body accumulates the streamed `x` row into the
    /// state `s` (in place), multiplies `s` by the static weight `w` onto the
    /// **resident accumulator** `acc` (`zero_acc = false` — the C tenant
    /// carries across iterations, zero-initialized by the pre-frame C-load),
    /// and writes the quantized running sum back to `y`. The accumulation is
    /// the observable: `y_t = quant(Σ_{t' <= t} s_{t'} · w)`.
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
        Program::single("resident-acc", 7, tensors, vec![loop_op], 0, 4)
    }

    /// The whole-block program the 5d-3 test schedules (and the e2e test
    /// runs): a head-like loop (count 2, streams `x`/`o` at `row_advance
    /// 2`) whose body matmul reads the streamed `x` as a whole (2 x 8)
    /// block — a stream A, in-frame A-load (`k` = the region width) — and
    /// whose ScaleShift writes the quantized product back to `o` as a
    /// whole (2 x 8) block (one A-store, `n` = the region width).
    fn whole_block_program() -> Program {
        let tensors = vec![
            Tensor::new(0, "x", 4, 8, 8, Domain::A8),
            Tensor::new(1, "w", 8, 8, 8, Domain::W),
            Tensor::new(2, "c", 2, 8, 32, Domain::C),
            Tensor::new(3, "o", 4, 8, 8, Domain::A8),
        ];
        let body = vec![
            // c = x_block · w (stream A: the in-frame A-load of the
            // (2, 8) block)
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
        Program::single("whole-block", 7, tensors, vec![loop_op], 0, 3)
    }

    /// Whole-block stream write-back + stream-A in-frame A-load (plan
    /// Phase 5d-3): the head-like loop's body matmul A-loads the streamed
    /// (2, 8) block at bank row 0 (one A-bank DmaLoad, 2 rows x 8 words),
    /// and the ScaleShift A-stores the quantized (2, 8) block (one
    /// A-bank DmaStore, 2 rows x 8 words). Both DMAs ride the frame at
    /// its uniform delta = row_advance · stride = 16.
    #[test]
    fn whole_block_loop_body_schedulable() {
        let p = whole_block_program();
        let c = e2e_cfg();
        let plan = build_plan(&p, &c).expect("plans");
        let s = schedule(&p, &plan, &c).expect("schedules");
        s.verify(&c).expect("legal");
        let lb = (0..s.uops.len())
            .find(|&i| s.uops[i].kind == UopKind::LoopBegin)
            .expect("LOOP_BEGIN");
        assert_eq!(s.uops[lb].len, 2, "trip count");
        assert_eq!(
            s.uops[lb].ext_addr, 16,
            "frame delta = row_advance · stride = 2·8"
        );
        // The stream-A A-load: one A-bank DmaLoad, 2 rows x 8 words.
        let a_loads: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| {
                u.kind == UopKind::DmaLoad
                    && (u.dst == BANK_A0 || u.dst == BANK_A1)
                    && u.m_off == 2
                    && u.n_off == 8
            })
            .collect();
        assert_eq!(a_loads.len(), 1, "the one stream-A A-load: {:?}", s.uops);
        // The whole-block A-store: one A-bank DmaStore, 2 rows x 8 words.
        let a_stores: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| {
                u.kind == UopKind::DmaStore
                    && (u.src == BANK_A0 || u.src == BANK_A1)
                    && u.m_off == 2
                    && u.n_off == 8
            })
            .collect();
        assert_eq!(
            a_stores.len(),
            1,
            "the one whole-block A-store: {:?}",
            s.uops
        );
        // The compute: (2, 8, 8), zero-accumulating (fresh C).
        let comp = s
            .uops
            .iter()
            .find(|u| u.kind == UopKind::ComputeTile)
            .expect("compute");
        assert_eq!((comp.m_t, comp.n_t, comp.k_t), (2, 8, 8));
        assert_eq!(
            comp.flags & sdac_ir::microcode::FLAG_ZERO_ACC,
            sdac_ir::microcode::FLAG_ZERO_ACC
        );
    }

    /// A stream-A body matmul whose `k` ≠ the region width bails: the
    /// in-frame A-load reads whole region rows — the A view's width must
    /// be the region's `cols`.
    #[test]
    fn stream_a_k_must_equal_region_width() {
        let mut p = whole_block_program();
        if let PrimOp::Loop { body, .. } = &mut p.subroutines[0].ops[0] {
            match &mut body[0] {
                PrimOp::MatMul(mm) => mm.k = 4,
                _ => panic!("the body's first op is the matmul"),
            }
        }
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let err = schedule(&p, &plan, &e2e_cfg())
            .expect_err("must bail")
            .to_string();
        assert!(err.contains("k must equal the region width"), "{err}");
    }

    /// A frame whose riders do not share one per-iteration byte step
    /// bails (the loop is inexpressible): the outer level streams `x` at
    /// 2 rows and `y` at 1 row — both pitch-8 regions — so frame 0 would
    /// have to step 16 and 8 at once.
    #[test]
    fn mixed_frame_delta_bails() {
        let tensors = vec![
            Tensor::new(0, "x", 4, 2, 8, Domain::A8),
            Tensor::new(1, "y", 4, 2, 8, Domain::A8),
            Tensor::new(2, "w", 1, 4, 8, Domain::W),
            Tensor::new(3, "c", 1, 4, 32, Domain::C),
            Tensor::new(4, "u", 1, 1, 8, Domain::A8),
        ];
        let ss = |out: u32| {
            PrimOp::Vec(VecOp {
                kind: VecKind::ScaleShift,
                in1: 3,
                in2: NO_TENSOR,
                out,
                m: 1,
                n: 2,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: sdac_ir::fp::shift_to_bits(32, 8) as u8,
                in1_bits: 32,
                in2_bits: 0,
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
                    tensor: 1,
                    row_advance: 1,
                    col_advance: 0,
                },
            ],
            weight_off_step: 0,
            body: vec![ss(0), ss(1)],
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
                    tensor: 1,
                    row_advance: 1,
                    col_advance: 0,
                },
            ],
            weight_off_step: 0,
            body: vec![inner],
        };
        let p = Program::single(
            "mixed",
            7,
            tensors,
            vec![
                PrimOp::MatMul(MatMul {
                    a: 4,
                    b: 2,
                    c: 3,
                    m: 1,
                    n: 4,
                    k: 1,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: Precision::Int8,
                    zero_acc: true,
                }),
                outer,
            ],
            4,
            0,
        );
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let err = schedule(&p, &plan, &e2e_cfg())
            .expect_err("must bail")
            .to_string();
        assert!(err.contains("do not step by one uniform"), "{err}");
    }

    /// A nested body writing an A8 tensor its level neither streams nor
    /// reads bails (the cross-level write gate): the enclosing scans
    /// treat nested levels as opaque, so an enclosing reader would
    /// misclassify the tensor as zero-initialised state.
    #[test]
    fn cross_level_write_bails() {
        let tensors = vec![
            Tensor::new(0, "x", 4, 2, 8, Domain::A8),
            Tensor::new(1, "w8", 4, 2, 8, Domain::A8),
            Tensor::new(2, "c", 1, 4, 32, Domain::C),
            Tensor::new(3, "w", 1, 4, 8, Domain::W),
            Tensor::new(4, "u", 1, 1, 8, Domain::A8),
        ];
        let inner = PrimOp::Loop {
            count: 2,
            streams: vec![StreamSpec {
                tensor: 0,
                row_advance: 1,
                col_advance: 0,
            }],
            weight_off_step: 0,
            body: vec![PrimOp::Vec(VecOp {
                kind: VecKind::ScaleShift,
                in1: 2,
                in2: NO_TENSOR,
                out: 1,
                m: 1,
                n: 2,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: sdac_ir::fp::shift_to_bits(32, 8) as u8,
                in1_bits: 32,
                in2_bits: 0,
                out_bits: 8,
                pos: 0,
                kv_mask: false,
            })],
        };
        let outer = PrimOp::Loop {
            count: 2,
            streams: vec![StreamSpec {
                tensor: 0,
                row_advance: 2,
                col_advance: 0,
            }],
            weight_off_step: 0,
            body: vec![inner],
        };
        let p = Program::single(
            "xlevel",
            7,
            tensors,
            vec![
                PrimOp::MatMul(MatMul {
                    a: 4,
                    b: 3,
                    c: 2,
                    m: 1,
                    n: 4,
                    k: 1,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: Precision::Int8,
                    zero_acc: true,
                }),
                outer,
            ],
            4,
            0,
        );
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let err = schedule(&p, &plan, &e2e_cfg())
            .expect_err("must bail")
            .to_string();
        assert!(err.contains("cross-level tensor"), "{err}");
    }

    /// A hand-built cached program: mm -> SS quantize -> CacheWrite into a
    /// persistent 8x8 cache (the op shape `lower_cached` emits).
    fn cache_write_program() -> Program {
        use crate::program::{CacheWrite, Tensor};
        let mut k_cache = Tensor::new(4, "k_cache", 8, 8, 8, Domain::A8);
        k_cache.persistent = true;
        let tensors = vec![
            Tensor::new(0, "x", 8, 8, 8, Domain::A8),
            Tensor::new(1, "w", 8, 8, 8, Domain::W),
            Tensor::new(2, "s", 8, 8, 32, Domain::C),
            Tensor::new(3, "k8", 8, 8, 8, Domain::A8),
            k_cache,
        ];
        let ops = vec![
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
            PrimOp::Vec(VecOp {
                kind: VecKind::ScaleShift,
                in1: 2,
                in2: NO_TENSOR,
                out: 3,
                m: 8,
                n: 8,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: 8,
                in1_bits: 32,
                in2_bits: 0,
                out_bits: 8,
                pos: 0,
                kv_mask: false,
            }),
            PrimOp::CacheWrite(CacheWrite {
                src: 3,
                dst: 4,
                m: 8,
                row_off: 0,
                iter_step: 0,
                kv_pos: true,
            }),
        ];
        Program::single("cw", 7, tensors, ops, 0, 3)
    }

    #[test]
    fn cache_write_lowers_to_kv_pos_store() {
        let p = cache_write_program();
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let s = schedule(&p, &plan, &e2e_cfg()).expect("schedules");
        let region = plan.region(4).expect("cache region");
        let stores: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| u.kind == UopKind::DmaStore && u.flags == FLAG_KV_POS)
            .collect();
        assert_eq!(stores.len(), 1, "exactly one FLAG_KV_POS store");
        let u = stores[0];
        assert_eq!(u.ext_addr, region.ext_addr, "stores into the cache region");
        assert_eq!(u.m_off, 8, "8 rows");
        assert_eq!(u.n_off, 8, "cache row width");
        assert_eq!(u.stride, region.stride as u16, "beat-padded row pitch");
        // The verify table accepts the flagged store.
        s.verify(&e2e_cfg()).expect("verifies");
    }

    #[test]
    fn verify_rejects_non_kv_pos_store_flags() {
        let (_p, _plan, s) = schedule_model(vec![mm(8, 8, 8)]).expect("schedules");
        let idx = s
            .uops
            .iter()
            .position(|u| u.kind == UopKind::DmaStore)
            .expect("a store");
        let mut bad = s.clone();
        // flags = 4 (bit [2]) is not FLAG_KV_POS (bit 0), FLAG_EXT_STEP_AUX
        // (bit 1), or the frame mask (bits [7:4]) — rejected on a store.
        bad.uops[idx].flags = 4;
        let err = bad.verify(&e2e_cfg()).expect_err("must bail").to_string();
        assert!(err.contains("FLAG_KV_POS"), "{err}");
    }

    #[test]
    fn verify_accepts_ext_step_aux_store() {
        // A FLAG_EXT_STEP_AUX store (the looped CacheWrite shape) carries the
        // flag plus its per-iteration byte step in `len`; the verify table
        // accepts it and the uop round-trips through its words.
        let p = cache_write_program();
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let s = schedule(&p, &plan, &e2e_cfg()).expect("schedules");
        let mut aux = s.clone();
        let idx = aux
            .uops
            .iter()
            .position(|u| u.kind == UopKind::DmaStore)
            .expect("a store");
        aux.uops[idx].flags |= sdac_ir::microcode::FLAG_EXT_STEP_AUX;
        aux.uops[idx].len = 1024; // the aux step (cache-group pitch)
        aux.verify(&e2e_cfg()).expect("aux-step store verifies");
        // The flagged store round-trips: flags + len survive the word encode.
        let back = MicroOp::from_words(aux.uops[idx].to_words()).expect("round-trip");
        assert!(back.flags & sdac_ir::microcode::FLAG_EXT_STEP_AUX != 0);
        assert_eq!(back.len, 1024);
    }

    #[test]
    fn verify_accepts_dma_frame_masks() {
        // The per-frame stepping-exclude mask (flags[7:4]) is legal on any
        // DMA uop: a masked W load keeps its packing mode, masked A/C loads
        // and stores verify (the looped lowerings mark every body DMA).
        let (_p, _plan, s) = schedule_model(vec![mm(8, 8, 8)]).expect("schedules");
        let mut masked = s.clone();
        let mut n_dma = 0;
        for u in masked.uops.iter_mut() {
            if matches!(u.kind, UopKind::DmaLoad | UopKind::DmaStore) {
                let pack = u.flags & !DMA_FRAME_MASK_BITS;
                u.flags = pack | (0b1010 << 4);
                n_dma += 1;
            }
        }
        assert!(n_dma >= 2, "the schedule has DMAs to mask");
        masked.verify(&e2e_cfg()).expect("masked DMAs verify");
    }

    #[test]
    fn verify_rejects_frame_mask_on_other_kinds() {
        let (_p, _plan, s) = schedule_model(vec![mm(8, 8, 8)]).expect("schedules");
        // Mask bits on a COMPUTE_TILE uop: rejected.
        let idx = s
            .uops
            .iter()
            .position(|u| u.kind == UopKind::ComputeTile)
            .expect("a compute");
        let mut bad = s.clone();
        bad.uops[idx].flags |= 0x10;
        let err = bad.verify(&e2e_cfg()).expect_err("must bail").to_string();
        assert!(err.contains("frame mask"), "{err}");
        // Reserved bits [3:2] on a W load: rejected.
        let widx = s
            .uops
            .iter()
            .position(|u| u.kind == UopKind::DmaLoad && u.dst < BANK_A0)
            .expect("a W load");
        let mut bad2 = s.clone();
        bad2.uops[widx].flags |= 0x04;
        let err = bad2.verify(&e2e_cfg()).expect_err("must bail").to_string();
        assert!(err.contains("reserved"), "{err}");
    }

    #[test]
    fn est_cycles_ignores_dma_frame_mask() {
        // The mask gates the address stepping, not the transfer width: a
        // masked W load costs the same as the unmasked one.
        let cfg = e2e_cfg();
        let w =
            MicroOp::dma_load_shape_packed(BANK_W0, 0, 8, 8, 8, sdac_ir::microcode::DMA_PACK_INT4);
        let masked = w.with_frame_mask(0xf);
        assert_eq!(uop_busy(&w, &cfg), uop_busy(&masked, &cfg));
    }

    /// A hand-built masked-softmax program: mm -> Softmax(kv_mask). The
    /// single-block softmax uop carries FLAG_KV_MASK; the flag is rejected
    /// on any other op kind.
    fn kv_mask_softmax_program() -> Program {
        use crate::program::Tensor;
        let tensors = vec![
            Tensor::new(0, "x", 8, 8, 8, Domain::A8),
            Tensor::new(1, "w", 8, 8, 8, Domain::W),
            Tensor::new(2, "s", 8, 8, 32, Domain::C),
            Tensor::new(3, "p8", 8, 8, 8, Domain::A8),
        ];
        let ops = vec![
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
            PrimOp::Vec(VecOp {
                kind: VecKind::Softmax,
                in1: 2,
                in2: NO_TENSOR,
                out: 3,
                m: 8,
                n: 8,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: 8,
                in1_bits: 32,
                in2_bits: 0,
                out_bits: 8,
                pos: 0,
                kv_mask: true,
            }),
        ];
        Program::single("smx", 7, tensors, ops, 0, 3)
    }

    #[test]
    fn kv_mask_softmax_sets_flag_on_softmax_uop() {
        let p = kv_mask_softmax_program();
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let s = schedule(&p, &plan, &e2e_cfg()).expect("schedules");
        let smx: Vec<&MicroOp> = s
            .uops
            .iter()
            .filter(|u| {
                u.kind == UopKind::VecPost && u.vec_kind().is_ok_and(|k| k == VecKind::Softmax)
            })
            .collect();
        assert_eq!(smx.len(), 1, "one softmax uop");
        assert_eq!(smx[0].flags, FLAG_KV_MASK, "the decode KV mask flag");
        s.verify(&e2e_cfg()).expect("verifies");
    }

    #[test]
    fn verify_rejects_kv_mask_on_other_kinds() {
        let p = cache_write_program();
        let plan = build_plan(&p, &e2e_cfg()).expect("plans");
        let s = schedule(&p, &plan, &e2e_cfg()).expect("schedules");
        // FLAG_KV_MASK on the ScaleShift uop: rejected.
        let idx = s
            .uops
            .iter()
            .position(|u| {
                u.kind == UopKind::VecPost && u.vec_kind().is_ok_and(|k| k == VecKind::ScaleShift)
            })
            .expect("an SS uop");
        let mut bad = s.clone();
        bad.uops[idx].flags |= FLAG_KV_MASK;
        let err = bad.verify(&e2e_cfg()).expect_err("must bail").to_string();
        assert!(err.contains("FLAG_KV_MASK"), "{err}");
        // An unknown flag bit: rejected.
        let mut bad2 = s.clone();
        bad2.uops[idx].flags |= 1 << 6;
        let err = bad2.verify(&e2e_cfg()).expect_err("must bail").to_string();
        assert!(err.contains("invalid VEC_POST mode"), "{err}");
    }
}
