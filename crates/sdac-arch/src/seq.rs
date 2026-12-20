//! Uop sequencer (`uop_seq`): uop ROM + program counter + decode +
//! fire-and-forget launch with per-bank busy tracking.
//!
//! See `docs/architecture.md` §4.4. A uop is *launched* (1-cycle pulse +
//! latched fields, one cycle after the decision) when its unit is idle and
//! none of the banks it touches is held by another unit's registered bank
//! mask. The bank masks are what produce double-buffered overlap (a DMA
//! load into bank pair B is launched while the array still computes from
//! pair A). `HALT` — or ROM exhaustion — pulses `halt`.
//!
//! Uop field mapping (see `ir::microcode`):
//! - `DMA_LOAD` / `DMA_STORE`: `m_off`/`n_off` carry the transfer shape
//!   (row count, columns-per-row in byte units for loads, 32-bit word units
//!   for C stores); the core multiplies them into the byte remainder.
//! - `COMPUTE_TILE`: `dst` is the C-bank (4|5); the array reads the matching
//!   A/W banks of the same pair.
//! - `VEC_POST`: `m_off`/`n_off` carry the region shape (m, n); `flags`
//!   (w0[31:24]) carries the wide-strip mode (forwarded as `vec_flags`).
//! - `LOOP_BEGIN` / `LOOP_END` (op 8/9): a NOP-like loop frame. `LOOP_BEGIN`
//!   (`len` = trip count, `ext_addr` = per-iteration byte delta) pushes a
//!   frame when it launches; a `LOOP_END` with more iterations remaining
//!   decrements the frame's remaining count, bumps its iteration counter,
//!   and back-jumps the PC to the frame's body (`start_pc + 1`) — nested
//!   inner `LOOP_BEGIN`s re-arm naturally on each outer pass. A final
//!   `LOOP_END` pops. Up to 4 nested frames (`LOOP_DEPTH`); every DMA
//!   launched while frames are active gets
//!   `ext_addr += Σ_{f active, mask[f] = 0} iter_f · delta_f` (low 32
//!   bits), where the uop's `flags[7:4]` per-frame exclude mask
//!   ([`DMA_FRAME_MASK_BITS`](sdac_ir::microcode::DMA_FRAME_MASK_BITS))
//!   gates which frames contribute — mask 0 (every pre-existing DMA) keeps
//!   all active frames, so a loop body can sweep rows/strips of a strided
//!   off-chip region while individual DMAs ride any combination of frames
//!   (or none). Loop uops launch like NOPs (no unit, no banks) and
//!   add zero cycles to the 2-cycle rhythm.
//! - `SELF_TEST` / `HARVEST`: exclusive use of all six banks.

use anyhow::{Result, ensure};
use sdac_hdl::build::{ModuleBuilder, addr_bits};
use sdac_hdl::word::Word;
use sdac_hdl::{Context, SramWires, Src};
use sdac_ir::microcode::UOP_BITS;

use crate::util::{bit, concat, onehot, slc};

pub const SEQ: &str = "uop_seq";

const S_IDLE: u64 = 0;
const S_FETCH: u64 = 1;
const S_WAIT: u64 = 2;
const S_HALT: u64 = 3;

/// Build the `uop_seq` module for a `uop_count`-uop program.
pub fn build_seq(ctx: &mut Context, uop_count: u32) -> Result<()> {
    ensure!(uop_count >= 2, "uop_count must be >= 2");
    let rom_depth = uop_count.next_power_of_two().max(2);
    let ab_rom = addr_bits(rom_depth);

    let mut b = ctx.build(SEQ);
    let _clk = b.input("clk", 1)?;
    let _rst_n = b.input("rst_n", 1)?;
    let start = b.input("start", 1)?;
    // Subroutine entry point: the PC loaded when `start` fires from S_IDLE or
    // S_HALT (doc §4.4). `start_at(pc)` drives this so one uop ROM can hold
    // [boot, prefill, decode, ...] and each subroutine is entered by jumping
    // its `start_pc` without resetting the chip (colinv / MBIST state intact).
    let start_pc = b.input("start_pc", 32)?;
    // Runtime sequence position of the first new token (doc §4.4): a DmaStore
    // with FLAG_KV_POS offsets its off-chip address by `pos_offset * stride`
    // so K_new/V_new land at KV-cache row `pos_offset`.
    let pos_offset = b.input("pos_offset", 16)?;
    let uop_load_valid = b.input("uop_load_valid", 1)?;
    let uop_load_addr = b.input("uop_load_addr", 32)?;
    let uop_load_data = b.input("uop_load_data", UOP_BITS)?;
    let arr_busy = b.input("arr_busy", 1)?;
    let arr_mask = b.input("arr_mask", 6)?;
    let vec_busy = b.input("vec_busy", 1)?;
    let vec_mask = b.input("vec_mask", 6)?;
    let dma_busy = b.input("dma_busy", 1)?;
    let dma_mask = b.input("dma_mask", 6)?;
    let st_busy = b.input("st_busy", 1)?;

    let o_arr_go = b.output("arr_go", 1)?;
    let o_arr_kt = b.output("arr_kt", 16)?;
    let o_arr_mt = b.output("arr_mt", 8)?;
    let o_arr_nt = b.output("arr_nt", 8)?;
    let o_arr_zero = b.output("arr_zero", 1)?;
    let o_arr_bank = b.output("arr_bank", 1)?;
    let o_vec_go = b.output("vec_go", 1)?;
    let o_vec_op = b.output("vec_op", 4)?;
    let o_vec_shift = b.output("vec_shift", 5)?;
    let o_vec_m = b.output("vec_m", 16)?;
    let o_vec_n = b.output("vec_n", 16)?;
    let o_vec_dst = b.output("vec_dst", 3)?;
    let o_vec_src = b.output("vec_src", 3)?;
    let o_vec_flags = b.output("vec_flags", 8)?;
    // RoPE VEC_POST parameters (doc §4.3): the op's `k_t` (FREQ ROM class
    // log2(d_h/2)), `k_off` (rope_dim) and `ext_addr` (pos_offset) — free
    // fields for VEC_POST, zero for every other vec op.
    let o_vec_kt = b.output("vec_kt", 16)?;
    let o_vec_koff = b.output("vec_koff", 16)?;
    let o_vec_pos = b.output("vec_pos", 32)?;
    let o_dma_go = b.output("dma_go", 1)?;
    let o_dma_op = b.output("dma_op", 1)?;
    let o_dma_bank = b.output("dma_bank", 3)?;
    let o_dma_ext = b.output("dma_ext", 32)?;
    let o_dma_rows = b.output("dma_rows", 16)?;
    let o_dma_cols = b.output("dma_cols", 16)?;
    let o_dma_stride = b.output("dma_stride", 16)?;
    // W-load source packing mode (the uop's `flags[1:0]`; 0 = Int8 byte
    // stream, 1 = Int4 packed, 2 = Ternary packed): forwarded to the core's
    // DMA unpacker, which sign-extends each sub-byte element to the array's
    // weight width.
    let o_dma_pack = b.output("dma_pack", 2)?;
    // Bank row offsets (tenant co-location; doc §5.2): kind-aliased uop
    // slots (see the `ir::microcode` layout note) — DMA `w1[0:16]` (k_t
    // slot), COMPUTE `w2[0:16]` (m_off slot), VEC `w1[0:16]` / `w1[16:32]`
    // / `w5[0:16]`.
    let o_arr_rowoff = b.output("arr_rowoff", 16)?;
    let o_vec_rowoff_a = b.output("vec_rowoff_a", 16)?;
    let o_vec_rowoff_asrc = b.output("vec_rowoff_asrc", 16)?;
    let o_vec_rowoff_c = b.output("vec_rowoff_c", 16)?;
    // Scale factor u (the uop's w5[23:16]; 0 for every op but Scale).
    let o_vec_scale_u = b.output("vec_scale_u", 8)?;
    let o_dma_rowoff = b.output("dma_rowoff", 16)?;
    let o_st_go = b.output("st_go", 1)?;
    let o_st_mode = b.output("st_mode", 1)?;
    let o_halt = b.output("halt", 1)?;
    let o_pc = b.output("uop_pc", 32)?;

    let z1 = b.const_("z1", Word::from_u64(0, 1))?;
    let one1 = b.const_("one1", Word::from_u64(1, 1))?;
    let z8 = b.const_("z8", Word::from_u64(0, 8))?;
    let z16 = b.const_("z16", Word::from_u64(0, 16))?;
    let z6 = b.const_("z6", Word::from_u64(0, 6))?;
    let all6 = b.const_("all6", Word::from_u64(0x3f, 6))?;
    let c_s0 = b.const_("st_0", Word::from_u64(S_IDLE, 2))?;
    let c_s1 = b.const_("st_1", Word::from_u64(S_FETCH, 2))?;
    let c_s2 = b.const_("st_2", Word::from_u64(S_WAIT, 2))?;
    let c_s3 = b.const_("st_3", Word::from_u64(S_HALT, 2))?;
    let z32 = b.const_("z32", Word::new(32))?;
    let z192 = b.const_("z192", Word::new(UOP_BITS))?;
    let one32 = b.const_("one32", Word::from_u64(1, 32))?;

    // ---- state / PC ----
    let h_state = b.reg_new("sq_state", Word::from_u64(S_IDLE, 2), None)?;
    let h_pc = b.reg_new("sq_pc", Word::from_u64(0, 32), None)?;
    let state0 = h_state.out();
    let pc0 = h_pc.out();
    let st_idle = onehot(&mut b, "sq_s0", &state0, S_IDLE as u32)?;
    let st_fetch = onehot(&mut b, "sq_s1", &state0, S_FETCH as u32)?;
    let st_wait = onehot(&mut b, "sq_s2", &state0, S_WAIT as u32)?;
    let st_halt = onehot(&mut b, "sq_s3", &state0, S_HALT as u32)?;

    // ---- uop ROM (boot-loaded; 1-cycle registered read at PC) ----
    let ra_rom = slc(&mut b, "sq_ra", &pc0, 0, ab_rom)?;
    let la_rom = slc(&mut b, "sq_la", &uop_load_addr, 0, ab_rom)?;
    let h_rom = b.sram1rw(
        "uop_rom",
        rom_depth,
        UOP_BITS,
        SramWires {
            wen: uop_load_valid,
            waddr: la_rom,
            wdata: uop_load_data,
            ren: st_fetch,
            raddr: ra_rom,
            mbist_en: z1,
            mbist_wen: z1,
            mbist_waddr: ra_rom,
            mbist_wdata: z192,
            mbist_raddr: ra_rom,
        },
    )?;

    // ---- decode (combinational, from the ROM's registered read) ----
    // The ROM read is 1 cycle behind PC (ren in S_FETCH, consumed in
    // S_WAIT), so `rom_rdata` holds the current uop for the whole WAIT
    // cycle. No extra uop register: the launch pulses and the latched
    // field registers provide the registered outputs.
    let uop_q = h_rom.rdata();

    // ---- decode (combinational, from uop_q) ----
    let d_op = slc(&mut b, "d_op", &uop_q, 0, 8)?;
    let d_dst = slc(&mut b, "d_dst", &uop_q, 8, 16)?;
    let d_src = slc(&mut b, "d_src", &uop_q, 16, 24)?;
    let d_kt = slc(&mut b, "d_kt", &uop_q, 32, 48)?;
    // w1[16:32] carries the DMA row `stride` (bytes) for the DMA ops and the
    // compute `k_off` otherwise; the core only samples `dma_stride` at a DMA
    // launch, so driving the raw bits is safe.
    let d_stride = slc(&mut b, "d_stride", &uop_q, 48, 64)?;
    let d_moff = slc(&mut b, "d_moff", &uop_q, 64, 80)?;
    let d_noff = slc(&mut b, "d_noff", &uop_q, 80, 96)?;
    let d_mt = slc(&mut b, "d_mt", &uop_q, 96, 104)?;
    let d_nt = slc(&mut b, "d_nt", &uop_q, 104, 112)?;
    let d_vop = slc(&mut b, "d_vop", &uop_q, 112, 116)?;
    let d_shift = slc(&mut b, "d_shift", &uop_q, 116, 121)?;
    // w0[31:24]: the COMPUTE_TILE zero-acc flag, the VEC_POST mode flags,
    // and the DmaLoad source packing mode (`flags[1:0]`) share the `flags`
    // field (mutually exclusive by op kind).
    let d_flags = slc(&mut b, "d_flags", &uop_q, 24, 32)?;
    // w4: DMA byte length / LOOP_BEGIN trip count.
    let d_len = slc(&mut b, "d_len", &uop_q, 128, 160)?;
    let d_ext = slc(&mut b, "d_ext", &uop_q, 160, 192)?;

    let is_load = onehot(&mut b, "k_load", &d_op, 0)?;
    let is_store = onehot(&mut b, "k_store", &d_op, 1)?;
    let is_comp = onehot(&mut b, "k_comp", &d_op, 2)?;
    let is_vec = onehot(&mut b, "k_vec", &d_op, 3)?;
    let is_st = onehot(&mut b, "k_st", &d_op, 4)?;
    let is_hav = onehot(&mut b, "k_hav", &d_op, 5)?;
    let is_nop = onehot(&mut b, "k_nop", &d_op, 6)?;
    let is_halt = onehot(&mut b, "k_halt", &d_op, 7)?;
    let is_loopb = onehot(&mut b, "k_loopb", &d_op, 8)?;
    let is_loope = onehot(&mut b, "k_loope", &d_op, 9)?;
    let loop_any = b.or_("loop_any", &is_loopb, &is_loope)?;
    let dma_any = b.or_("dma_any", &is_load, &is_store)?;
    let st_any = b.or_("st_any", &is_st, &is_hav)?;

    // ---- banks touched by this uop (6-bit mask) ----
    let m_dst = bank_mask6(&mut b, "md", &d_dst)?;
    let m_src = bank_mask6(&mut b, "ms", &d_src)?;
    let m_vec0 = b.or_("m_vec0", &m_dst, &m_src)?;
    // Conv1D (doc §5.2) touches a third bank: the A bank mirrored on the
    // src C bank (C0 -> A0, C1 -> A1) holds the K weight rows (the schedule
    // A-loads them; the V_WL preamble reads them out). The uop occupies that
    // A bank, so a still-running weight A-load blocks the conv launch — the
    // core's `vec_mask_q` does the reverse direction while the pipe runs.
    let is_conv = onehot(
        &mut b,
        "d_isconv",
        &d_vop,
        u32::from(sdac_ir::microcode::VecKind::Conv1D as u8),
    )?;
    let d_src3m = slc(&mut b, "mdsrc3", &d_src, 0, 3)?;
    let c2s = b.const_("mdc2", Word::from_u64(2, 3))?;
    let d_srca = b.sub_u("mdsrca", &d_src3m, &c2s)?;
    let m_cvta = bank_mask6(&mut b, "mcva", &d_srca)?;
    let m_conv_a = b.mux("m_conv_a", &is_conv, &m_cvta, &z6)?;
    let m_vec = b.or_("m_vec", &m_vec0, &m_conv_a)?;
    // FlashSoftmax (doc §2.2/§5.1) touches a third bank: the score bank's
    // OPPOSITE C bank (xb = !src) holds the query tile's O_acc accumulator
    // and takes the P3 rescale write. The uop occupies xb, so a still-running
    // writer of xb (e.g. the previous tile's eviction store) blocks the flash
    // launch — the core's `vec_mask_q` does the reverse direction while the
    // pipe runs. xb = src XOR 1 (C0 <-> C1); the RESET uop (same kind) claims
    // it too (conservative — it writes no bank).
    let is_fsmx = onehot(
        &mut b,
        "d_isfsmx",
        &d_vop,
        u32::from(sdac_ir::microcode::VecKind::FlashSoftmax as u8),
    )?;
    let c1_3 = b.const_("mdc1_3", Word::from_u64(1, 3))?;
    let d_xb = b.xor("mdxb", &d_src3m, &c1_3)?;
    let m_xb = bank_mask6(&mut b, "mxb", &d_xb)?;
    let m_fsmx_xb = b.mux("m_fsmx_xb", &is_fsmx, &m_xb, &z6)?;
    let m_vec = b.or_("m_vec2", &m_vec, &m_fsmx_xb)?;
    // COMPUTE_TILE dst is a C-bank (4|5): it reads the matching A/W pair
    // and accumulates into the C bank of the same pair.
    let dst4 = onehot(&mut b, "mdst4", &d_dst, 4)?;
    let m_comp0 = b.const_("mc0", Word::from_u64(0b010101, 6))?;
    let m_comp1 = b.const_("mc1", Word::from_u64(0b101010, 6))?;
    let m_comp = b.mux("m_comp", &dst4, &m_comp0, &m_comp1)?;
    let n1 = b.mux("nd1", &is_load, &m_dst, &z6)?;
    let n2 = b.mux("nd2", &is_store, &m_src, &n1)?;
    let n3 = b.mux("nd3", &is_comp, &m_comp, &n2)?;
    let n4 = b.mux("nd4", &is_vec, &m_vec, &n3)?;
    let n5 = b.mux("nd5", &st_any, &all6, &n4)?;
    let n6 = b.mux("nd6", &is_halt, &z6, &n5)?;
    let n7 = b.mux("nd7", &is_nop, &z6, &n6)?;
    // Loop uops are NOP-like: no unit, no banks.
    let need = b.mux("nd8", &loop_any, &z6, &n7)?;

    // ---- unit idleness ----
    // `st_busy` is a *registered* status: it reflects the self-test's state
    // one cycle in the past. After we launch an st unit, the self-test
    // becomes non-idle (and starts driving MBIST) before `st_busy` rises —
    // in that hole a conflicting launch slips through and the self-test
    // silently drops the launch pulse (it only accepts `st_go` from IDLE).
    // Track the launch in `st_pending_q` until `st_busy` confirms it, and
    // treat the self-test as busy meanwhile: the (busy) status is now
    // atomic with the launch edge, as with the core's unit bank masks.
    let h_stp = b.reg_new("st_pending_q", Word::from_u64(0, 1), None)?;
    let stp0 = h_stp.out();
    let st_busy_e = b.or_("st_busy_e", &st_busy, &stp0)?;
    let idle_dma = b.not_("i_dma", &dma_busy)?;
    let idle_arr = b.not_("i_arr", &arr_busy)?;
    let idle_vec = b.not_("i_vec", &vec_busy)?;
    let idle_st = b.not_("i_st", &st_busy_e)?;
    let ui1 = b.mux("ui1", &dma_any, &idle_dma, &one1)?;
    let ui2 = b.mux("ui2", &is_comp, &idle_arr, &ui1)?;
    let ui3 = b.mux("ui3", &is_vec, &idle_vec, &ui2)?;
    let ui4 = b.mux("ui4", &st_any, &idle_st, &ui3)?;
    // HALT only fires when every unit is idle (so final stores/drain are
    // complete before the harness samples the stats).
    let h1 = b.and_("h1", &idle_arr, &idle_vec)?;
    let h2 = b.and_("h2", &idle_dma, &idle_st)?;
    let halt_idle = b.and_("halt_idle", &h1, &h2)?;
    let ui5 = b.mux("ui5", &is_halt, &halt_idle, &ui4)?;
    // Loop uops need no unit (they launch like NOPs).
    let unit_idle = b.mux("ui6", &loop_any, &one1, &ui5)?;

    // ---- banks held by running units (registered busy + masks) ----
    let a1 = b.mux("act1", &arr_busy, &arr_mask, &z6)?;
    let a2 = b.mux("act2", &vec_busy, &vec_mask, &z6)?;
    let a3 = b.mux("act3", &dma_busy, &dma_mask, &z6)?;
    let a4 = b.mux("act4", &st_busy_e, &all6, &z6)?;
    let a5 = b.or_("act5", &a1, &a2)?;
    let a6 = b.or_("act6", &a3, &a4)?;
    let active = b.or_("active", &a5, &a6)?;

    let n0 = bit(&mut b, "nf0", &need, 0)?;
    let a0 = bit(&mut b, "na0", &active, 0)?;
    let mut conf = b.and_("confl0", &n0, &a0)?;
    for i in 1..6u32 {
        let ai = bit(&mut b, &format!("nb{i}"), &active, i)?;
        let ni = bit(&mut b, &format!("nf{i}"), &need, i)?;
        let c = b.and_(&format!("confl{i}"), &ni, &ai)?;
        conf = b.or_(&format!("confx{i}"), &conf, &c)?;
    }

    // ---- launch decision ----
    let ccount = b.const_("count32", Word::from_u64(u64::from(uop_count), 32))?;
    let pc_lt = b.lt_u("pc_lt", &pc0, &ccount)?;
    let pc_ge = b.not_("pc_ge", &pc_lt)?;
    let l1 = b.and_("l1", &st_wait, &pc_lt)?;
    let l2 = b.and_("l2", &l1, &unit_idle)?;
    let bank_ok = b.not_("bank_ok", &conf)?;
    let launchable = b.and_("launchable", &l2, &bank_ok)?;

    let arr_launch = b.and_("arr_launch", &launchable, &is_comp)?;
    let vec_launch = b.and_("vec_launch", &launchable, &is_vec)?;
    let dma_launch = b.and_("dma_launch", &launchable, &dma_any)?;
    let st_launch = b.and_("st_launch", &launchable, &st_any)?;
    // Finish the pending-self-test register: set on an st launch, held
    // until the self-test's own `st_busy` confirms it is running.
    let stb_n = b.not_("stb_n", &st_busy)?;
    let stp_notb = b.and_("stp_notb", &stp0, &stb_n)?;
    let stp_n = b.or_("stp_n", &st_launch, &stp_notb)?;
    b.reg_finish(h_stp, &stp_n)?;
    let halt_launch = b.and_("halt_launch", &launchable, &is_halt)?;
    // NOP still "launches" (it just advances the PC; no unit is started).
    let nop_launch = b.and_("nop_launch", &launchable, &is_nop)?;
    // Loop uops launch like NOPs (frame update + PC, no unit).
    let loopb_launch = b.and_("loopb_launch", &launchable, &is_loopb)?;
    let loope_launch = b.and_("loope_launch", &launchable, &is_loope)?;
    let la1 = b.or_("la1", &arr_launch, &vec_launch)?;
    let la2 = b.or_("la2", &dma_launch, &st_launch)?;
    let la3 = b.or_("la3", &halt_launch, &nop_launch)?;
    let la4 = b.or_("la4", &la1, &la2)?;
    let la5 = b.or_("la5", &loopb_launch, &loope_launch)?;
    let la6 = b.or_("la6", &la4, &la5)?;
    let launch_any = b.or_("launch_any", &la3, &la6)?;

    // ---- loop frames (up to LOOP_DEPTH nested; doc §4.4) ----
    // Frame f holds (start_pc, remaining, iter, delta). A LOOP_BEGIN pushes
    // the frame at index `depth` (once — the PC never revisits it). A
    // LOOP_END with `rem > 1` decrements the top frame's remaining count,
    // bumps its iter, and back-jumps the PC to the frame's body (start_pc +
    // 1); nested inner LOOP_BEGINs re-arm on each outer pass. A LOOP_END
    // with `rem <= 1` pops the frame. Trip count 0 is not representable
    // (the body would run once); the compiler never emits it.
    const LOOP_FRAMES: usize = 4;
    let mut h_lb_pc = Vec::with_capacity(LOOP_FRAMES);
    let mut h_lb_rem = Vec::with_capacity(LOOP_FRAMES);
    let mut h_lb_iter = Vec::with_capacity(LOOP_FRAMES);
    let mut h_lb_delta = Vec::with_capacity(LOOP_FRAMES);
    for f in 0..LOOP_FRAMES {
        h_lb_pc.push(b.reg_new(&format!("lb_pc{f}"), Word::from_u64(0, 32), None)?);
        h_lb_rem.push(b.reg_new(&format!("lb_rem{f}"), Word::from_u64(0, 32), None)?);
        h_lb_iter.push(b.reg_new(&format!("lb_iter{f}"), Word::from_u64(0, 32), None)?);
        h_lb_delta.push(b.reg_new(&format!("lb_delta{f}"), Word::from_u64(0, 32), None)?);
    }
    let h_ldepth = b.reg_new("lb_depth", Word::from_u64(0, 3), None)?;
    let lb_pc = h_lb_pc.iter().map(|h| h.out()).collect::<Vec<_>>();
    let lb_rem = h_lb_rem.iter().map(|h| h.out()).collect::<Vec<_>>();
    let lb_iter = h_lb_iter.iter().map(|h| h.out()).collect::<Vec<_>>();
    let lb_delta = h_lb_delta.iter().map(|h| h.out()).collect::<Vec<_>>();
    let ldepth0 = h_ldepth.out();

    let z3 = b.const_("lb_z3", Word::from_u64(0, 3))?;
    let one3 = b.const_("lb_one3", Word::from_u64(1, 3))?;
    let two3 = b.const_("lb_two3", Word::from_u64(2, 3))?;
    let three3 = b.const_("lb_three3", Word::from_u64(3, 3))?;
    let four3 = b.const_("lb_four3", Word::from_u64(4, 3))?;
    let d0 = b.eq("lb_d0", &ldepth0, &z3)?;
    let d1 = b.eq("lb_d1", &ldepth0, &one3)?;
    let d2 = b.eq("lb_d2", &ldepth0, &two3)?;
    let d3 = b.eq("lb_d3", &ldepth0, &three3)?;
    let d4 = b.eq("lb_d4", &ldepth0, &four3)?;
    // Top frame = depth-1: 0 when depth==1, 1 when depth==2, 2 when
    // depth==3, 3 when depth==4 (the depth-0 selection is guarded out by
    // `le_valid`).
    let top_pc_s4 = b.mux("lb_top_pc_s4", &d4, &lb_pc[3], &lb_pc[2])?;
    let top_pc_s3 = b.mux("lb_top_pc_s3", &d3, &lb_pc[2], &top_pc_s4)?;
    let top_pc_s2 = b.mux("lb_top_pc_s2", &d2, &lb_pc[1], &top_pc_s3)?;
    let top_pc = b.mux("lb_top_pc", &d1, &lb_pc[0], &top_pc_s2)?;
    let top_rem_s4 = b.mux("lb_top_rem_s4", &d4, &lb_rem[3], &lb_rem[2])?;
    let top_rem_s3 = b.mux("lb_top_rem_s3", &d3, &lb_rem[2], &top_rem_s4)?;
    let top_rem_s2 = b.mux("lb_top_rem_s2", &d2, &lb_rem[1], &top_rem_s3)?;
    let top_rem = b.mux("lb_top_rem", &d1, &lb_rem[0], &top_rem_s2)?;
    let depth_ge1 = b.not_("lb_dge1", &d0)?;
    let c_one32 = b.const_("lb_one32", Word::from_u64(1, 32))?;
    let c_two32 = b.const_("lb_two32", Word::from_u64(2, 32))?;
    let rem_le1 = b.lt_u("lb_remle1", &top_rem, &c_two32)?; // rem <= 1
    // Back-jump: the top frame still has iterations left.
    let le_valid = b.and_("lb_levalid", &loope_launch, &depth_ge1)?;
    let not_rem_le1 = b.not_("lb_notbj", &rem_le1)?;
    let back_jump = b.and_("lb_back", &le_valid, &not_rem_le1)?;
    let pop_frame = b.and_("lb_pop", &le_valid, &rem_le1)?;
    // A LOOP_BEGIN always pushes (the PC never re-visits an active begin —
    // back-jumps land in the body).
    let fresh_push = loopb_launch;

    // Per-frame next state (only the push index `depth` or the top frame
    // `depth-1` ever changes).
    let mut ext_term = Vec::with_capacity(LOOP_FRAMES);
    for f in 0..LOOP_FRAMES {
        // Push index = current depth (0..=3).
        let is_push_idx = match f {
            0 => d0,
            1 => d1,
            2 => d2,
            _ => d3,
        };
        let is_top_idx = {
            // top index = depth-1: 0 when depth==1, 1 when depth==2, 2 when
            // depth==3, 3 when depth==4 (depth==0 is guarded out by
            // `le_valid`).
            match f {
                0 => d1,
                1 => d2,
                2 => d3,
                _ => d4,
            }
        };
        let fresh = b.and_(&format!("lb_fresh{f}"), &fresh_push, &is_push_idx)?;
        let bj = b.and_(&format!("lb_bj{f}"), &back_jump, &is_top_idx)?;
        let pop = b.and_(&format!("lb_popf{f}"), &pop_frame, &is_top_idx)?;
        let rem_dec = b.sub_u(&format!("lb_remd{f}"), &lb_rem[f], &c_one32)?;
        let iter_inc = b.add_u(&format!("lb_iteri{f}"), &lb_iter[f], &c_one32)?;
        let pc_n = b.mux(&format!("lb_pcN{f}"), &fresh, &pc0, &lb_pc[f])?;
        let rem_n1 = b.mux(&format!("lb_remN1{f}"), &bj, &rem_dec, &lb_rem[f])?;
        let rem_n2 = b.mux(&format!("lb_remN2{f}"), &pop, &z32, &rem_n1)?;
        let rem_n = b.mux(&format!("lb_remN{f}"), &fresh, &d_len, &rem_n2)?;
        let it_n1 = b.mux(&format!("lb_itN1{f}"), &bj, &iter_inc, &lb_iter[f])?;
        let it_n2 = b.mux(&format!("lb_itN2{f}"), &pop, &z32, &it_n1)?;
        let it_n = b.mux(&format!("lb_itN{f}"), &fresh, &z32, &it_n2)?;
        let delta_n = b.mux(&format!("lb_dN{f}"), &fresh, &d_ext, &lb_delta[f])?;
        b.reg_finish(h_lb_pc[f], &pc_n)?;
        b.reg_finish(h_lb_rem[f], &rem_n)?;
        b.reg_finish(h_lb_iter[f], &it_n)?;
        b.reg_finish(h_lb_delta[f], &delta_n)?;
        // Address contribution of frame f: iter_f * step_f (low 32 bits),
        // gated by the uop's per-frame stepping-exclude mask (`flags[4+f]`,
        // doc §2.3): bit f = 1 EXCLUDES frame f from this uop's stepping.
        // Mask 0 (every pre-existing DMA uop) keeps every active frame's
        // term — bit-identical to the unconditional sum. Inactive frames
        // hold `iter = 0`, so their terms vanish regardless of the mask.
        //
        // step_f is the frame's latched delta (`lb_delta[f]`, from
        // `LOOP_BEGIN`'s `ext_addr`) — except for a FLAG_EXT_STEP_AUX
        // DmaStore (`flags[1]`), which carries its own per-iteration byte
        // step in its `len` field (a looped CacheWrite's cache-group pitch,
        // independent of the stream pitch). The mux selects `d_len` for such
        // a store and `lb_delta[f]` otherwise; with the flag clear — every
        // pre-existing store — step_f is `lb_delta[f]` and the address is
        // bit-identical to before.
        let aux_flag = slc(&mut b, &format!("auxst{f}"), &d_flags, 1, 2)?;
        let aux_st = b.and_(&format!("auxstst{f}"), &aux_flag, &is_store)?;
        let step_f = b.mux(&format!("lb_step{f}"), &aux_st, &d_len, &lb_delta[f])?;
        let prod = b.mul_u(&format!("lb_prod{f}"), &lb_iter[f], &step_f)?;
        let prod32 = slc(&mut b, &format!("lb_prod32{f}"), &prod, 0, 32)?;
        let excl = slc(
            &mut b,
            &format!("lb_excl{f}"),
            &d_flags,
            4 + f as u32,
            5 + f as u32,
        )?;
        ext_term.push(b.mux(&format!("lb_term{f}"), &excl, &z32, &prod32)?);
    }
    // Depth: +1 on a fresh push, -1 on a pop (4-bit carry room, then the
    // 3-bit value; the compiler keeps depth <= LOOP_FRAMES).
    let depth4 = b.zero_ext("lb_depth4", &ldepth0, 4)?;
    let fresh4 = b.zero_ext("lb_fresh4", &fresh_push, 4)?;
    let pop4 = b.zero_ext("lb_pop4", &pop_frame, 4)?;
    let d_add = b.add_u("lb_dadd", &depth4, &fresh4)?;
    let d_sub = b.sub_u("lb_dsub", &d_add, &pop4)?;
    let depth_n = slc(&mut b, "lb_depthN", &d_sub, 0, 3)?;
    b.reg_finish(h_ldepth, &depth_n)?;

    // DMA ext advance: base + Σ_{mask[f] = 0} iter_f * delta_f (mod 2^32),
    // plus the FLAG_KV_POS positional shift (below).
    let ext_sum1 = b.add_u("lb_ext1", &ext_term[0], &ext_term[1])?;
    let ext_sum2 = b.add_u("lb_ext2", &ext_sum1, &ext_term[2])?;
    let ext_sum3 = b.add_u("lb_ext3", &ext_sum2, &ext_term[3])?;
    let d_ext_base = b.add_u("lb_exteff", &d_ext, &ext_sum3)?;
    // FLAG_KV_POS (DmaStore flags[0]): shift the store's off-chip address by
    // `pos_offset * stride` (mod 2^32) so K_new/V_new land at KV-cache row
    // `pos_offset`. Gated on `is_store` (a load never carries the bit) and the
    // flag itself; with the flag clear — every pre-existing store — the term
    // is 0 and the address is bit-identical to before.
    let kvpos_flag = slc(&mut b, "kvpos", &d_flags, 0, 1)?;
    let kvpos_st = b.and_("kvposst", &kvpos_flag, &is_store)?;
    let kvpos32 = b.zero_ext("kvpos32", &pos_offset, 32)?;
    let kvstride32 = b.zero_ext("kvstride32", &d_stride, 32)?;
    let kvoff = b.mul_u("kvoff", &kvpos32, &kvstride32)?;
    let kvoff_t = b.mux("kvofft", &kvpos_st, &kvoff, &z32)?;
    let d_ext_eff = b.add_u("lb_extkv", &d_ext_base, &kvoff_t)?;

    // ---- launch pulses (registered 1-cycle) ----
    let arr_go_q = b.reg("arr_go_q", &arr_launch, Word::from_u64(0, 1), None)?;
    let vec_go_q = b.reg("vec_go_q", &vec_launch, Word::from_u64(0, 1), None)?;
    let dma_go_q = b.reg("dma_go_q", &dma_launch, Word::from_u64(0, 1), None)?;
    let st_go_q = b.reg("st_go_q", &st_launch, Word::from_u64(0, 1), None)?;

    // ---- latched uop fields (captured on the launch decision) ----
    // Only the zero-acc flag (uop bit 24) is consumed; extract it directly.
    let d_zero = bit(&mut b, "d_zero", &uop_q, 24)?;
    let d_bank = bit(&mut b, "d_bank", &d_dst, 0)?;
    let d_dst3 = slc(&mut b, "d_dst3", &d_dst, 0, 3)?;
    let d_src3 = slc(&mut b, "d_src3", &d_src, 0, 3)?;
    let d_bank3 = b.mux("d_bank3", &is_store, &d_src3, &d_dst3)?;

    let h_kt = b.reg_new("arr_kt_q", Word::from_u64(0, 16), Some(arr_launch))?;
    let kt_q = b.reg_finish(h_kt, &d_kt)?;
    let h_mt = b.reg_new("arr_mt_q", Word::from_u64(0, 8), Some(arr_launch))?;
    let mt_q = b.reg_finish(h_mt, &d_mt)?;
    let h_nt = b.reg_new("arr_nt_q", Word::from_u64(0, 8), Some(arr_launch))?;
    let nt_q = b.reg_finish(h_nt, &d_nt)?;
    let h_zero = b.reg_new("arr_zero_q", Word::from_u64(0, 1), Some(arr_launch))?;
    let zero_q = b.reg_finish(h_zero, &d_zero)?;
    let h_abank = b.reg_new("arr_bank_q", Word::from_u64(0, 1), Some(arr_launch))?;
    let abank_q = b.reg_finish(h_abank, &d_bank)?;

    let h_vop = b.reg_new("vec_op_q", Word::from_u64(0, 4), Some(vec_launch))?;
    let vop_q = b.reg_finish(h_vop, &d_vop)?;
    let h_vsh = b.reg_new("vec_shift_q", Word::from_u64(0, 5), Some(vec_launch))?;
    let vsh_q = b.reg_finish(h_vsh, &d_shift)?;
    let h_vm = b.reg_new("vec_m_q", Word::from_u64(0, 16), Some(vec_launch))?;
    let vm_q = b.reg_finish(h_vm, &d_moff)?;
    let h_vn = b.reg_new("vec_n_q", Word::from_u64(0, 16), Some(vec_launch))?;
    let vn_q = b.reg_finish(h_vn, &d_noff)?;
    let h_vdst = b.reg_new("vec_dst_q", Word::from_u64(0, 3), Some(vec_launch))?;
    let vdst_q = b.reg_finish(h_vdst, &d_dst3)?;
    let h_vsrc = b.reg_new("vec_src_q", Word::from_u64(0, 3), Some(vec_launch))?;
    let vsrc_q = b.reg_finish(h_vsrc, &d_src3)?;
    let h_vf = b.reg_new("vec_flags_q", Word::from_u64(0, 8), Some(vec_launch))?;
    let vf_q = b.reg_finish(h_vf, &d_flags)?;
    // RoPE VEC_POST parameters (free fields, zero for other vec ops):
    // k_t = FREQ ROM class, k_off = rope_dim, ext_addr = pos_offset.
    let h_vkt = b.reg_new("vec_kt_q", Word::from_u64(0, 16), Some(vec_launch))?;
    let vkt_q = b.reg_finish(h_vkt, &d_kt)?;
    let h_vkoff = b.reg_new("vec_koff_q", Word::from_u64(0, 16), Some(vec_launch))?;
    let vkoff_q = b.reg_finish(h_vkoff, &d_stride)?;
    let h_vpos = b.reg_new("vec_pos_q", Word::from_u64(0, 32), Some(vec_launch))?;
    let vpos_q = b.reg_finish(h_vpos, &d_ext)?;

    // Bank row offsets (tenant co-location; doc §5.2). Kind-aliased slots:
    // DMA w1[0:16] (k_t), COMPUTE w2[0:16] (m_off), VEC w1[0:16] / w1[16:32]
    // / w5[0:16]. RoPE keeps w1/w5 for its parameters, so its row offsets
    // are forced to 0.
    let rope_v = onehot(&mut b, "d_isrope", &d_vop, 8)?;
    let d_ext16 = slc(&mut b, "d_ext16", &d_ext, 0, 16)?;
    // Scale factor u: the uop's w5[23:16] (0 for every op but Scale; RoPE
    // keeps w5 for its pos_offset, so its u is forced to 0).
    let d_su = slc(&mut b, "d_su", &d_ext, 16, 24)?;
    let v_su = b.mux("vsu", &rope_v, &z8, &d_su)?;
    let v_ro_a = b.mux("vroa", &rope_v, &z16, &d_kt)?;
    let v_ro_asrc = b.mux("vroas", &rope_v, &z16, &d_stride)?;
    let v_ro_c = b.mux("vroc", &rope_v, &z16, &d_ext16)?;
    let h_vroa = b.reg_new("vec_rowoff_a_q", Word::from_u64(0, 16), Some(vec_launch))?;
    let vroa_q = b.reg_finish(h_vroa, &v_ro_a)?;
    let h_vroas = b.reg_new("vec_rowoff_asrc_q", Word::from_u64(0, 16), Some(vec_launch))?;
    let vroas_q = b.reg_finish(h_vroas, &v_ro_asrc)?;
    let h_vroc = b.reg_new("vec_rowoff_c_q", Word::from_u64(0, 16), Some(vec_launch))?;
    let vroc_q = b.reg_finish(h_vroc, &v_ro_c)?;
    let h_vsu = b.reg_new("vec_scale_u_q", Word::from_u64(0, 8), Some(vec_launch))?;
    let vsu_q = b.reg_finish(h_vsu, &v_su)?;

    let h_aroff = b.reg_new("arr_rowoff_q", Word::from_u64(0, 16), Some(arr_launch))?;
    let aroff_q = b.reg_finish(h_aroff, &d_moff)?;
    let h_droff = b.reg_new("dma_rowoff_q", Word::from_u64(0, 16), Some(dma_launch))?;
    let droff_q = b.reg_finish(h_droff, &d_kt)?;

    let h_dop = b.reg_new("dma_op_q", Word::from_u64(0, 1), Some(dma_launch))?;
    let dop_q = b.reg_finish(h_dop, &is_store)?;
    let h_dbank = b.reg_new("dma_bank_q", Word::from_u64(0, 3), Some(dma_launch))?;
    let dbank_q = b.reg_finish(h_dbank, &d_bank3)?;
    let h_dext = b.reg_new("dma_ext_q", Word::from_u64(0, 32), Some(dma_launch))?;
    // Active loop frames advance the off-chip pointer: ext +
    // Σ_{mask[f] = 0} iter·delta (the uop's flags[7:4] exclude mask gates
    // which frames contribute).
    let dext_q = b.reg_finish(h_dext, &d_ext_eff)?;
    let h_drows = b.reg_new("dma_rows_q", Word::from_u64(0, 16), Some(dma_launch))?;
    let drows_q = b.reg_finish(h_drows, &d_moff)?;
    let h_dcols = b.reg_new("dma_cols_q", Word::from_u64(0, 16), Some(dma_launch))?;
    let dcols_q = b.reg_finish(h_dcols, &d_noff)?;
    let h_dstride = b.reg_new("dma_stride_q", Word::from_u64(0, 16), Some(dma_launch))?;
    let dstride_q = b.reg_finish(h_dstride, &d_stride)?;
    let h_dpack = b.reg_new("dma_pack_q", Word::from_u64(0, 2), Some(dma_launch))?;
    let dpack_in = slc(&mut b, "d_pack2", &d_flags, 0, 2)?;
    let dpack_q = b.reg_finish(h_dpack, &dpack_in)?;

    let h_smode = b.reg_new("st_mode_q", Word::from_u64(0, 1), Some(st_launch))?;
    let smode_q = b.reg_finish(h_smode, &is_hav)?;

    // ---- FSM next state ----
    // `start` is honored from S_IDLE (a fresh run) or S_HALT (subroutine
    // re-entry, doc §4.4): both are unit-idle states, so `halt_idle` guards a
    // clean launch. On start_dec the PC loads `start_pc` (below) and the FSM
    // moves to S_FETCH — the S_IDLE edge is `s_idle_n`, the S_HALT edge is
    // added in `t1`; `halt_q` clears on that edge.
    let start_from = b.or_("start_from", &st_idle, &st_halt)?;
    let start_ok = b.and_("start_ok", &halt_idle, &start)?;
    let start_dec = b.and_("start_dec", &start_from, &start_ok)?;
    // S_WAIT: explicit HALT uop, or ROM exhausted with every unit idle
    // (same gate as HALT, so final stores/drain finish before the harness
    // samples the stats), -> halt.
    let ge_idle = b.and_("ge_idle", &pc_ge, &halt_idle)?;
    let w0 = b.mux("sn_w0", &ge_idle, &c_s3, &c_s1)?;
    let w1 = b.mux("sn_w1", &halt_launch, &c_s3, &w0)?;
    let s_wait_n = b.mux("sn_wait", &launch_any, &w1, &c_s2)?;
    let s_idle_n = b.mux("sn_idle", &start_dec, &c_s1, &c_s0)?;
    // S_HALT + start_dec re-enters S_FETCH at start_pc (subroutine entry);
    // S_HALT without start_dec stays halted.
    let s_halt_n = b.mux("sn_halt", &start_dec, &c_s1, &c_s3)?;
    let t1 = b.mux("sn_t1", &st_fetch, &c_s2, &s_halt_n)?;
    let t2 = b.mux("sn_t2", &st_wait, &s_wait_n, &t1)?;
    let state_n = b.mux("state_n", &st_idle, &s_idle_n, &t2)?;
    b.reg_finish(h_state, &state_n)?;

    // ---- PC / run ----
    // A back-jumping LOOP_END retargets the PC at the frame's body (its
    // LOOP_BEGIN's next uop), so the iteration restarts without re-fetching
    // the begin.
    let pc_inc = b.add_u("pc_inc", &pc0, &one32)?;
    let top_pc1 = b.add_u("lb_top_pc1", &top_pc, &one32)?;
    let p1a = b.mux("pc_t2", &back_jump, &top_pc1, &pc_inc)?;
    let p1 = b.mux("pc_t1", &launch_any, &p1a, &pc0)?;
    // start_dec loads the subroutine entry point `start_pc` (doc §4.4).
    let pc_n = b.mux("pc_n", &start_dec, &start_pc, &p1)?;
    b.reg_finish(h_pc, &pc_n)?;

    // ---- outputs (all registered) ----
    let halt_n = onehot(&mut b, "halt_n", &state_n, S_HALT as u32)?;
    let halt_q = b.reg("halt_q", &halt_n, Word::from_u64(0, 1), None)?;
    b.drive_output(o_arr_go, &arr_go_q)?;
    b.drive_output(o_arr_kt, &kt_q)?;
    b.drive_output(o_arr_mt, &mt_q)?;
    b.drive_output(o_arr_nt, &nt_q)?;
    b.drive_output(o_arr_zero, &zero_q)?;
    b.drive_output(o_arr_bank, &abank_q)?;
    b.drive_output(o_vec_go, &vec_go_q)?;
    b.drive_output(o_vec_op, &vop_q)?;
    b.drive_output(o_vec_shift, &vsh_q)?;
    b.drive_output(o_vec_m, &vm_q)?;
    b.drive_output(o_vec_n, &vn_q)?;
    b.drive_output(o_vec_dst, &vdst_q)?;
    b.drive_output(o_vec_src, &vsrc_q)?;
    b.drive_output(o_vec_flags, &vf_q)?;
    b.drive_output(o_vec_kt, &vkt_q)?;
    b.drive_output(o_vec_koff, &vkoff_q)?;
    b.drive_output(o_vec_pos, &vpos_q)?;
    b.drive_output(o_dma_go, &dma_go_q)?;
    b.drive_output(o_dma_op, &dop_q)?;
    b.drive_output(o_dma_bank, &dbank_q)?;
    b.drive_output(o_dma_ext, &dext_q)?;
    b.drive_output(o_dma_rows, &drows_q)?;
    b.drive_output(o_dma_cols, &dcols_q)?;
    b.drive_output(o_dma_stride, &dstride_q)?;
    b.drive_output(o_dma_pack, &dpack_q)?;
    b.drive_output(o_arr_rowoff, &aroff_q)?;
    b.drive_output(o_vec_rowoff_a, &vroa_q)?;
    b.drive_output(o_vec_rowoff_asrc, &vroas_q)?;
    b.drive_output(o_vec_rowoff_c, &vroc_q)?;
    b.drive_output(o_vec_scale_u, &vsu_q)?;
    b.drive_output(o_dma_rowoff, &droff_q)?;
    b.drive_output(o_st_go, &st_go_q)?;
    b.drive_output(o_st_mode, &smode_q)?;
    b.drive_output(o_halt, &halt_q)?;
    b.drive_output(o_pc, &pc0)?;

    Ok(())
}

/// A 6-bit one-hot mask: bit `i` set iff `id8 == i`.
fn bank_mask6(b: &mut ModuleBuilder, base: &str, id8: &Src) -> Result<Src> {
    let mut parts = Vec::with_capacity(6);
    for i in 0..6u32 {
        parts.push(onehot(b, &format!("{base}{i}"), id8, i)?);
    }
    concat(b, &format!("{base}_c"), &parts, 1)
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdac_hdl::sim::CycleSim;
    use sdac_ir::microcode::{BANK_A0, BANK_C0, FLAG_ZERO_ACC, MicroOp, UopKind, VecKind};

    /// Drive one uop word into the ROM via the boot-load port (1 cycle).
    fn rom_write(sim: &mut CycleSim, addr: u64, uop: &MicroOp) {
        let w = uop.to_words();
        let mut data = Word::new(UOP_BITS);
        for i in 0..(UOP_BITS / 64) {
            let lo = w[(2 * i) as usize] as u64;
            let hi = w[(2 * i + 1) as usize] as u64;
            data.chunks[i as usize] = lo | (hi << 32);
        }
        sim.set_input("uop_load_valid", &Word::from_u64(1, 1))
            .expect("v");
        sim.set_input("uop_load_addr", &Word::from_u64(addr, 32))
            .expect("a");
        sim.set_input("uop_load_data", &data).expect("d");
        sim.step();
        sim.set_input("uop_load_valid", &Word::from_u64(0, 1))
            .expect("v");
    }

    #[test]
    fn seq_boot_launch_and_halt() {
        let mut ctx = Context::new();
        build_seq(&mut ctx, 4).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, SEQ).expect("sim");
        sim.set_input("clk", &Word::from_u64(1, 1)).expect("c");
        sim.set_input("rst_n", &Word::from_u64(1, 1)).expect("r");

        // pc/pc status: idle at 0, no halt.
        assert_eq!(sim.output("uop_pc").expect("p").as_u64(), 0);
        assert_eq!(sim.output("halt").expect("h").as_u64(), 0);

        rom_write(&mut sim, 0, &MicroOp::nop());
        rom_write(
            &mut sim,
            1,
            &MicroOp::compute(BANK_C0, true, 0, 0, 0, 1, 1, 1),
        );
        rom_write(&mut sim, 2, &MicroOp::nop());
        rom_write(&mut sim, 3, &MicroOp::halt());

        // start pulse
        sim.set_input("start", &Word::from_u64(1, 1)).expect("s");
        sim.step();
        sim.set_input("start", &Word::from_u64(0, 1)).expect("s");

        // uop0 (NOP) launches after the 2-cycle fetch; watch for arr_go on
        // uop1 (COMPUTE).
        let mut saw_arr_go = false;
        let mut saw_halt = false;
        for _ in 0..64 {
            sim.step();
            if sim.output("arr_go").expect("g").as_u64() == 1 {
                saw_arr_go = true;
                assert_eq!(sim.output("arr_kt").expect("k").as_u64(), 1);
                assert_eq!(sim.output("arr_mt").expect("m").as_u64(), 1);
                assert_eq!(sim.output("arr_zero").expect("z").as_u64(), 1);
                assert_eq!(sim.output("arr_bank").expect("b").as_u64(), 0);
            }
            if sim.output("halt").expect("h").as_u64() == 1 {
                saw_halt = true;
                break;
            }
        }
        assert!(saw_arr_go, "compute uop launched");
        assert!(saw_halt, "halt pulsed");
        assert_eq!(sim.output("uop_pc").expect("p").as_u64(), 4);
        // uop1's flags word carried FLAG_ZERO_ACC
        let _ = UopKind::ComputeTile;
        let _ = FLAG_ZERO_ACC;
    }

    #[test]
    fn seq_reenter_subroutine_without_reset() {
        // Subroutine entry (doc §4.4): one uop ROM holds [sub0, sub1]; after
        // sub0 halts, re-entering at sub1's `start_pc` runs it to halt again
        // with **no `rst_n` toggle** — so colinv / MBIST calibration and the
        // rest of the chip's state survive across the jump. This is the
        // primitive the prefill/decode flow rides on (one ROM, many entries).
        let mut ctx = Context::new();
        build_seq(&mut ctx, 6).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, SEQ).expect("sim");
        sim.set_input("clk", &Word::from_u64(1, 1)).expect("c");
        sim.set_input("rst_n", &Word::from_u64(1, 1)).expect("r");

        // ROM layout (sub0 entry PC 0, sub1 entry PC 3 — deliberately not the
        // PC sub0 leaves, so the assert below proves `start_pc` is loaded):
        //   pc 0: NOP        sub0 entry
        //   pc 1: HALT       sub0 end
        //   pc 2: NOP        padding (never entered)
        //   pc 3: COMPUTE    sub1 entry (the observable: fires arr_go)
        //   pc 4: NOP
        //   pc 5: HALT       sub1 end
        rom_write(&mut sim, 0, &MicroOp::nop());
        rom_write(&mut sim, 1, &MicroOp::halt());
        rom_write(&mut sim, 2, &MicroOp::nop());
        rom_write(
            &mut sim,
            3,
            &MicroOp::compute(BANK_C0, true, 0, 0, 0, 1, 1, 1),
        );
        rom_write(&mut sim, 4, &MicroOp::nop());
        rom_write(&mut sim, 5, &MicroOp::halt());

        // --- subroutine 0: enter at PC 0, run to halt. No compute -> no go.
        sim.set_input("start_pc", &Word::from_u64(0, 32))
            .expect("spc");
        sim.set_input("start", &Word::from_u64(1, 1)).expect("s");
        sim.step();
        sim.set_input("start", &Word::from_u64(0, 1)).expect("s");
        let mut go0 = false;
        let mut halted0 = false;
        for _ in 0..64 {
            sim.step();
            if sim.output("arr_go").expect("g").as_u64() == 1 {
                go0 = true;
            }
            if sim.output("halt").expect("h").as_u64() == 1 {
                halted0 = true;
                break;
            }
        }
        assert!(halted0, "subroutine 0 halted");
        assert!(!go0, "subroutine 0 (NOP+HALT) launched no compute");

        // --- subroutine 1: re-enter at PC 3 with NO rst_n toggle. The
        // halt output must clear on the re-entry edge and the COMPUTE at
        // PC 3 must launch (arr_go), proving start_pc was loaded and the
        // second subroutine actually ran.
        sim.set_input("start_pc", &Word::from_u64(3, 32))
            .expect("spc");
        sim.set_input("start", &Word::from_u64(1, 1)).expect("s");
        sim.step();
        sim.set_input("start", &Word::from_u64(0, 1)).expect("s");
        let mut go1 = false;
        let mut halted1 = false;
        for _ in 0..64 {
            sim.step();
            if sim.output("arr_go").expect("g").as_u64() == 1 {
                go1 = true;
            }
            if sim.output("halt").expect("h").as_u64() == 1 {
                halted1 = true;
                break;
            }
        }
        assert!(go1, "subroutine 1's COMPUTE launched after re-entry");
        assert!(halted1, "subroutine 1 halted");
    }

    #[test]
    fn seq_blocks_same_bank_launches() {
        // DMA into A0 then COMPUTE on the C0 pair (reads A0/W0): the compute
        // must wait for the DMA (bank conflict), so no arr_go while the DMA
        // is "busy" (we keep dma_busy asserted from the test side).
        let mut ctx = Context::new();
        build_seq(&mut ctx, 4).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, SEQ).expect("sim");
        sim.set_input("clk", &Word::from_u64(1, 1)).expect("c");
        sim.set_input("rst_n", &Word::from_u64(1, 1)).expect("r");
        rom_write(&mut sim, 0, &MicroOp::dma_load_shape(BANK_A0, 0, 8, 8, 8));
        rom_write(
            &mut sim,
            1,
            &MicroOp::compute(BANK_C0, true, 0, 0, 0, 1, 1, 1),
        );
        rom_write(&mut sim, 2, &MicroOp::nop());
        rom_write(&mut sim, 3, &MicroOp::halt());

        sim.set_input("start", &Word::from_u64(1, 1)).expect("s");
        sim.step();
        sim.set_input("start", &Word::from_u64(0, 1)).expect("s");

        // Wait for the DMA launch, then hold dma_busy high: the compute must
        // stay parked in S_WAIT.
        let mut dma_go = false;
        for _ in 0..32 {
            sim.step();
            if sim.output("dma_go").expect("g").as_u64() == 1 {
                dma_go = true;
                assert_eq!(
                    sim.output("dma_bank").expect("b").as_u64(),
                    u64::from(BANK_A0)
                );
                assert_eq!(sim.output("dma_rows").expect("r").as_u64(), 8);
                assert_eq!(sim.output("dma_cols").expect("c").as_u64(), 8);
                break;
            }
        }
        assert!(dma_go, "dma launched");
        sim.set_input("dma_busy", &Word::from_u64(1, 1)).expect("b");
        sim.set_input("dma_mask", &Word::from_u64(1u64 << u64::from(BANK_A0), 6))
            .expect("m");
        let mut parked = 0u64;
        for _ in 0..16 {
            sim.step();
            assert_eq!(
                sim.output("arr_go").expect("a").as_u64(),
                0,
                "compute parked"
            );
            parked += 1;
        }
        assert_eq!(parked, 16);
        // Release the DMA: compute launches.
        sim.set_input("dma_busy", &Word::from_u64(0, 1)).expect("b");
        sim.set_input("dma_mask", &Word::from_u64(0, 6)).expect("m");
        let mut launched = false;
        for _ in 0..16 {
            sim.step();
            if sim.output("arr_go").expect("a").as_u64() == 1 {
                launched = true;
            }
        }
        assert!(launched, "compute launched after bank freed");
    }

    #[test]
    fn seq_conv_blocks_on_weight_dma() {
        // Conv1D (in place on C0) after a DMA A-load into A0 (the weight
        // tenant's bank, mirrored on the src C bank): the conv occupies that
        // A bank, so it must wait for the DMA (we hold dma_busy/dma_mask
        // from the test side, as the core would while the load streams).
        let mut ctx = Context::new();
        build_seq(&mut ctx, 4).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, SEQ).expect("sim");
        sim.set_input("clk", &Word::from_u64(1, 1)).expect("c");
        sim.set_input("rst_n", &Word::from_u64(1, 1)).expect("r");
        rom_write(
            &mut sim,
            0,
            &MicroOp::dma_load_shape(BANK_A0, 0x1c0, 1, 8, 8),
        );
        rom_write(
            &mut sim,
            1,
            &MicroOp::vec_post(BANK_C0, BANK_C0, VecKind::Conv1D, 1, 8, 8),
        );
        rom_write(&mut sim, 2, &MicroOp::nop());
        rom_write(&mut sim, 3, &MicroOp::halt());

        sim.set_input("start", &Word::from_u64(1, 1)).expect("s");
        sim.step();
        sim.set_input("start", &Word::from_u64(0, 1)).expect("s");

        // Wait for the DMA launch, then hold dma_busy + the A0 mask: the
        // conv must stay parked in S_WAIT.
        let mut dma_go = false;
        for _ in 0..32 {
            sim.step();
            if sim.output("dma_go").expect("g").as_u64() == 1 {
                dma_go = true;
                break;
            }
        }
        assert!(dma_go, "dma launched");
        sim.set_input("dma_busy", &Word::from_u64(1, 1)).expect("b");
        sim.set_input("dma_mask", &Word::from_u64(1u64 << u64::from(BANK_A0), 6))
            .expect("m");
        for _ in 0..16 {
            sim.step();
            assert_eq!(
                sim.output("vec_go").expect("v").as_u64(),
                0,
                "conv parked on the weight A bank"
            );
        }
        // Release the DMA: the conv launches.
        sim.set_input("dma_busy", &Word::from_u64(0, 1)).expect("b");
        sim.set_input("dma_mask", &Word::from_u64(0, 6)).expect("m");
        let mut launched = false;
        for _ in 0..16 {
            sim.step();
            if sim.output("vec_go").expect("v").as_u64() == 1 {
                launched = true;
            }
        }
        assert!(launched, "conv launched after the weight DMA completed");
    }

    /// Boot the seq for `ctx`, boot-load `program`, start, and run to halt.
    /// Returns the `dma_ext` of every DMA launch, in order.
    fn loop_run(ctx: Context, program: &[MicroOp]) -> (Vec<u64>, bool) {
        let mut sim = CycleSim::new(&ctx, SEQ).expect("sim");
        sim.set_input("clk", &Word::from_u64(1, 1)).expect("c");
        sim.set_input("rst_n", &Word::from_u64(1, 1)).expect("r");
        for (i, uop) in program.iter().enumerate() {
            rom_write(&mut sim, i as u64, uop);
        }
        sim.set_input("start", &Word::from_u64(1, 1)).expect("s");
        sim.step();
        sim.set_input("start", &Word::from_u64(0, 1)).expect("s");
        let mut exts = Vec::new();
        for _ in 0..(128 + 16 * program.len()) {
            sim.step();
            if sim.output("dma_go").expect("g").as_u64() == 1 {
                exts.push(sim.output("dma_ext").expect("e").as_u64());
            }
            if sim.output("halt").expect("h").as_u64() == 1 {
                return (exts, true);
            }
        }
        (exts, false)
    }

    #[test]
    fn seq_loop_repeats_body_and_advances_dma() {
        // LOOP_BEGIN(3, +32) around a single DMA load: the body runs three
        // times and the DMA address advances by the delta each pass.
        let mut ctx = Context::new();
        build_seq(&mut ctx, 6).expect("build");
        ctx.check().expect("check");
        let program = vec![
            MicroOp::loop_begin(3, 32),
            MicroOp::dma_load_shape(BANK_A0, 100, 1, 8, 8),
            MicroOp::nop(),
            MicroOp::loop_end(),
            MicroOp::nop(),
            MicroOp::halt(),
        ];
        let (exts, halted) = loop_run(ctx, &program);
        assert!(halted, "program halted");
        assert_eq!(exts, vec![100, 132, 164]);
    }

    #[test]
    fn seq_nested_loops_two_deep() {
        // 2-deep nesting: outer (2 x +64) around inner (3 x +8) around one
        // DMA: ext = i*64 + j*8 for i in 0..2, j in 0..3 (row-major).
        let mut ctx = Context::new();
        build_seq(&mut ctx, 9).expect("build");
        ctx.check().expect("check");
        let program = vec![
            MicroOp::loop_begin(2, 64),
            MicroOp::loop_begin(3, 8),
            MicroOp::dma_load_shape(BANK_A0, 0, 1, 8, 8),
            MicroOp::nop(),
            MicroOp::loop_end(),
            MicroOp::nop(),
            MicroOp::loop_end(),
            MicroOp::nop(),
            MicroOp::halt(),
        ];
        let (exts, halted) = loop_run(ctx, &program);
        assert!(halted, "program halted");
        let mut want = Vec::new();
        for i in 0..2u64 {
            for j in 0..3u64 {
                want.push(i * 64 + j * 8);
            }
        }
        assert_eq!(exts, want);
    }

    #[test]
    fn seq_nested_loops_three_deep() {
        // The full 3-frame depth: 2 x 2 x 2 with deltas 128/16/1.
        let mut ctx = Context::new();
        build_seq(&mut ctx, 8).expect("build");
        ctx.check().expect("check");
        let program = vec![
            MicroOp::loop_begin(2, 128),
            MicroOp::loop_begin(2, 16),
            MicroOp::loop_begin(2, 1),
            MicroOp::dma_load_shape(BANK_A0, 0, 1, 8, 8),
            MicroOp::loop_end(),
            MicroOp::loop_end(),
            MicroOp::loop_end(),
            MicroOp::halt(),
        ];
        let (exts, halted) = loop_run(ctx, &program);
        assert!(halted, "program halted");
        let mut want = Vec::new();
        for i in 0..2u64 {
            for j in 0..2u64 {
                for k in 0..2u64 {
                    want.push(i * 128 + j * 16 + k);
                }
            }
        }
        assert_eq!(exts, want);
    }

    #[test]
    fn seq_nested_loops_four_deep() {
        // The full LOOP_DEPTH of 4 frames: 2 x 2 x 2 x 2 with deltas
        // 64/16/4/1 — ext = i*64 + j*16 + k*4 + l (row-major). The GQA
        // flash lowering (group x head-in-group x query x KV) needs this
        // depth.
        let mut ctx = Context::new();
        build_seq(&mut ctx, 10).expect("build");
        ctx.check().expect("check");
        let program = vec![
            MicroOp::loop_begin(2, 64),
            MicroOp::loop_begin(2, 16),
            MicroOp::loop_begin(2, 4),
            MicroOp::loop_begin(2, 1),
            MicroOp::dma_load_shape(BANK_A0, 0, 1, 8, 8),
            MicroOp::loop_end(),
            MicroOp::loop_end(),
            MicroOp::loop_end(),
            MicroOp::loop_end(),
            MicroOp::halt(),
        ];
        let (exts, halted) = loop_run(ctx, &program);
        assert!(halted, "program halted");
        let mut want = Vec::new();
        for i in 0..2u64 {
            for j in 0..2u64 {
                for k in 0..2u64 {
                    for l in 0..2u64 {
                        want.push(i * 64 + j * 16 + k * 4 + l);
                    }
                }
            }
        }
        assert_eq!(exts, want);
    }

    #[test]
    fn seq_frame_mask_selects_frames() {
        // The per-uop exclude mask (flags[7:4]): two nested frames —
        // outer delta 64 (frame 0), inner delta 8 (frame 1) — around three
        // DMAs with different masks:
        // - mask 0b0000: both frames step (the pre-existing behavior);
        // - mask 0b0001: frame 0 excluded — only the inner frame steps;
        // - mask 0b0010: frame 1 excluded — only the outer frame steps.
        let mut ctx = Context::new();
        build_seq(&mut ctx, 11).expect("build");
        ctx.check().expect("check");
        let dma = |base: u32, mask: u8| {
            MicroOp::dma_load_shape(BANK_A0, base, 1, 8, 8).with_frame_mask(mask)
        };
        let program = vec![
            MicroOp::loop_begin(2, 64),
            MicroOp::loop_begin(3, 8),
            dma(0, 0b0000),
            dma(1000, 0b0001),
            dma(2000, 0b0010),
            MicroOp::nop(),
            MicroOp::loop_end(),
            MicroOp::nop(),
            MicroOp::loop_end(),
            MicroOp::nop(),
            MicroOp::halt(),
        ];
        let (exts, halted) = loop_run(ctx, &program);
        assert!(halted, "program halted");
        let mut want = Vec::new();
        for i in 0..2u64 {
            for j in 0..3u64 {
                want.push(i * 64 + j * 8); // both frames
                want.push(1000 + j * 8); // inner only
                want.push(2000 + i * 64); // outer only
            }
        }
        assert_eq!(exts, want);
    }

    #[test]
    fn seq_frame_mask_none_is_iteration_invariant() {
        // mask 0b1111 (DMA_FRAME_STEP_NONE): the uop's address never
        // advances inside the frames — the invariant-DMA case (e.g. a
        // CacheWrite store whose address rides the runtime pos_offset).
        let mut ctx = Context::new();
        build_seq(&mut ctx, 8).expect("build");
        ctx.check().expect("check");
        let program = vec![
            MicroOp::loop_begin(2, 64),
            MicroOp::loop_begin(3, 8),
            // The builder takes the unshifted 4-bit mask: 0b1111 is the
            // DMA_FRAME_STEP_NONE flag field (0xf0).
            MicroOp::dma_load_shape(BANK_A0, 512, 1, 8, 8).with_frame_mask(0xf),
            MicroOp::loop_end(),
            MicroOp::loop_end(),
            MicroOp::nop(),
            MicroOp::halt(),
        ];
        let (exts, halted) = loop_run(ctx, &program);
        assert!(halted, "program halted");
        assert_eq!(exts, vec![512; 6]);
    }

    #[test]
    fn seq_loop_count_one_runs_body_once() {
        // count = 1: the body runs exactly once (no back-jump).
        let mut ctx = Context::new();
        build_seq(&mut ctx, 6).expect("build");
        ctx.check().expect("check");
        let program = vec![
            MicroOp::loop_begin(1, 32),
            MicroOp::dma_load_shape(BANK_A0, 100, 1, 8, 8),
            MicroOp::nop(),
            MicroOp::loop_end(),
            MicroOp::nop(),
            MicroOp::halt(),
        ];
        let (exts, halted) = loop_run(ctx, &program);
        assert!(halted, "program halted");
        assert_eq!(exts, vec![100]);
    }

    #[test]
    fn seq_vec_flags_forwarded() {
        // A VEC_POST uop's mode flags reach the (registered) vec_flags output
        // on the vec_go pulse.
        let mut ctx = Context::new();
        build_seq(&mut ctx, 3).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, SEQ).expect("sim");
        sim.set_input("clk", &Word::from_u64(1, 1)).expect("c");
        sim.set_input("rst_n", &Word::from_u64(1, 1)).expect("r");
        rom_write(
            &mut sim,
            0,
            &MicroOp::vec_post_mode(
                BANK_C0,
                BANK_C0,
                sdac_ir::microcode::VecKind::RmsNorm,
                sdac_ir::microcode::VEC_FLAG_ACCUM,
                0,
                1,
                8,
            ),
        );
        rom_write(&mut sim, 1, &MicroOp::nop());
        rom_write(&mut sim, 2, &MicroOp::halt());
        sim.set_input("start", &Word::from_u64(1, 1)).expect("s");
        sim.step();
        sim.set_input("start", &Word::from_u64(0, 1)).expect("s");
        for _ in 0..32 {
            sim.step();
            if sim.output("vec_go").expect("g").as_u64() == 1 {
                assert_eq!(
                    sim.output("vec_flags").expect("f").as_u64(),
                    u64::from(sdac_ir::microcode::VEC_FLAG_ACCUM)
                );
                assert_eq!(sim.output("vec_op").expect("o").as_u64(), 2); // RmsNorm
                assert_eq!(sim.output("vec_m").expect("m").as_u64(), 1);
                assert_eq!(sim.output("vec_n").expect("n").as_u64(), 8);
                break;
            }
        }
    }
}
