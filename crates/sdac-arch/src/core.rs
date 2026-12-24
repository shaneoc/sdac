//! `npu_core`: the SRAM banks, the systolic array, the vector post pipe and
//! the DMA engine, in one module.
//!
//! One module because the *combinational* SRAM reads must share their read
//! ports with their consumers: the systolic feed (A/W banks), the vector
//! pipe's row read (C bank) and the DMA C-store read (C bank) are all
//! zero-latency `rdata_comb` — and comb signals cannot cross registered
//! module boundaries (emitter rule: module outputs need registered drivers).
//!
//! Bank geometry (doc §4.1/§4.2, `HwConfig`):
//! - A bank: `pe_rows` slices, **transposed** Int8 storage — region element
//!   `(i, j)` lives in A slice `j`, row `i` (a region row is one address
//!   across all slices; the DMA A load and the vector pipe both use it).
//!   Double buffered (A0 = bank 2, A1 = bank 3).
//! - W bank: `phys_cols` slices, slice `jp` = B column `jp` (depth
//!   `w_slice_depth`, `weight_bits`). Double buffered (W0 = bank 0, W1 = bank 1).
//! - C bank: `pe_cols` slices, slice `j` = C column `j` (depth
//!   `c_slice_depth`, Int32). Double buffered (C0 = bank 4, C1 = bank 5).
//!
//! All bank addresses are **region-local** (a tile/region sits at bank
//! address (0, 0)); the uop `*_off` fields address off-chip space only.
//!
//! The compute tile's bank pair is selected by the 1-bit `arr_bank`
//! (`{A{b}, W{b}, C{b}}`), which is what the sequencer's per-bank busy
//! tracking uses for double-buffered overlap. The harvest `colinv` table
//! (physical column -> logical column, `pe_cols` = "none") selects, per
//! physical column, which W slice it streams (B feed) and which C slice its
//! drained acc lands in (drain).

use anyhow::{Result, ensure};
use sdac_hdl::build::{ModuleBuilder, RegHandle, addr_bits};
use sdac_hdl::word::Word;
use sdac_hdl::{Context, FifoWires, InstanceHandle, SramHandle, SramWires, Src};
use sdac_ir::microcode::FLAG_KV_MASK;
use sdac_ir::{HwConfig, fp};

use crate::pe::{build_pe, pe_module_name};
use crate::util::{
    clamp_signed, concat, max_s_tree, merge_byte_at, onehot, popcount_add, sel_mux, slc, sum_tree,
};

pub const CORE: &str = "npu_core";

/// Widen `n` to `bits` (zero-extend) or narrow it (slice) to `bits`.
fn addr_w(b: &mut ModuleBuilder, base: &str, n: &Src, bits: u32) -> Result<Src> {
    match n.width() {
        w if w == bits => Ok(*n),
        w if w < bits => b.zero_ext(base, n, bits),
        _ => b.slice(base, n, 0, bits),
    }
}

/// Build the `npu_core` module for `cfg` into `ctx`.
pub fn build_core(ctx: &mut Context, cfg: &HwConfig) -> Result<()> {
    let rows = cfg.pe_rows;
    let cols = cfg.pe_cols;
    let pcols = cfg.phys_cols();
    let wbits = cfg.precision.weight_bits();
    let a_depth = cfg.a_slice_depth();
    let w_depth = cfg.w_slice_depth();
    let c_depth = cfg.c_slice_depth();
    let ab_a = addr_bits(a_depth);
    let ab_w = addr_bits(w_depth);
    let ab_c = addr_bits(c_depth);
    let ab_max = ab_a.max(ab_w).max(ab_c);
    // pcols+1: col_inv values are 0..=pcols (pcols = NONE, "no logical
    // column fed this physical column").
    let cbw = addr_bits(pcols + 1);
    let bus = cfg.dma_bus_bits;
    let lanes = cfg.vector_lanes;
    let fifo_depth = cfg.fifo_depth;
    let bbytes = bus / 8; // bytes per offchip beat
    let chm = (cols * 32).div_ceil(bus); // offchip chunks per C row
    let chm_a = (rows * 8).div_ceil(bus); // offchip chunks per A row
    let wpc = bus / 32; // 32-bit words per offchip chunk
    ensure!(
        u64::from(chm_a) <= 127,
        "A-store chunks per row {chm_a} must fit the 7-bit chunk counter"
    );
    ensure!(
        (lanes & (lanes - 1)) == 0 && lanes >= 1 && lanes <= cols,
        "vector_lanes must be a power of two in 1..={cols}, got {lanes}"
    );
    ensure!(
        u64::from(fifo_depth) >= u64::from(rows),
        "fifo_depth {fifo_depth} must be >= pe_rows {rows} (drain peak occupancy)"
    );
    ensure!(
        u64::from(c_depth) >= u64::from(rows),
        "c_slice_depth {c_depth} must be >= pe_rows {rows} (PE self-test drain)"
    );

    build_pe(ctx, cfg.precision)?;
    let pe_name = pe_module_name(cfg.precision);

    let mut b = ctx.build(CORE);
    let clk = b.input("clk", 1)?;
    let rst_n = b.input("rst_n", 1)?;

    // ---- unit control (driven by the sequencer) ----
    let arr_go = b.input("arr_go", 1)?;
    let arr_kt = b.input("arr_kt", 16)?;
    let arr_mt = b.input("arr_mt", 8)?;
    let arr_nt = b.input("arr_nt", 8)?;
    let arr_zero = b.input("arr_zero", 1)?;
    let arr_bank = b.input("arr_bank", 1)?;
    let arr_pe_test = b.input("arr_pe_test", 1)?;
    let vec_go = b.input("vec_go", 1)?;
    let vec_op = b.input("vec_op", 4)?;
    let vec_shift = b.input("vec_shift", 5)?;
    let vec_m = b.input("vec_m", 16)?;
    let vec_n = b.input("vec_n", 16)?;
    let vec_dst = b.input("vec_dst", 3)?;
    let vec_src = b.input("vec_src", 3)?;
    let vec_flags = b.input("vec_flags", 8)?;
    // RoPE VEC_POST parameters (registered in the sequencer; the op's
    // `k_t`/`k_off`/`ext_addr` fields, zero for every other vec op):
    // FREQ ROM class log2(d_h/2), rope_dim, pos_offset.
    let vec_kt = b.input("vec_kt", 16)?;
    let vec_koff = b.input("vec_koff", 16)?;
    let vec_pos = b.input("vec_pos", 32)?;
    let dma_go = b.input("dma_go", 1)?;
    let dma_op = b.input("dma_op", 1)?; // 0 = load (A/W), 1 = store (C or A)
    let dma_bank = b.input("dma_bank", 3)?;
    let dma_ext = b.input("dma_ext", 32)?;
    let dma_rows = b.input("dma_rows", 16)?;
    let dma_cols = b.input("dma_cols", 16)?;
    let dma_stride = b.input("dma_stride", 16)?;
    // W-load source packing mode (the uop's flags[1:0]): 0 = Int8/raw bytes
    // (1 element/byte), 1 = Int4 packed (2/byte), 2 = Ternary packed
    // (4/byte). The unpacker sign-extends each sub-byte element to the
    // array's weight width before writing the W slices.
    let dma_pack = b.input("dma_pack", 2)?;
    // Bank row offsets (tenant co-location; doc §5.2): the on-chip address
    // of a row-tenant is `row counter + row offset`, latched per unit on
    // launch (the sequencer drives them; 0 for self-test launches).
    let arr_rowoff = b.input("arr_rowoff", 16)?;
    let vec_rowoff_a = b.input("vec_rowoff_a", 16)?;
    let vec_rowoff_asrc = b.input("vec_rowoff_asrc", 16)?;
    let vec_rowoff_c = b.input("vec_rowoff_c", 16)?;
    // Scale factor u (unsigned 8-bit, value u/128; the uop's w5[23:16] slot;
    // 0 for every op but Scale).
    let vec_scale_u = b.input("vec_scale_u", 8)?;
    let dma_rowoff = b.input("dma_rowoff", 16)?;
    let dma_rdata = b.input("dma_rdata", bus)?;
    // Runtime sequence position of the first NEW token in this forward pass
    // (doc §4.4): RoPE rotates at `(row + compile-time pos + pos_offset) mod
    // 2^16` and the softmax KV-mask gates columns `>= pos_offset + m`. A
    // single-pass run drives 0; the decode subroutine drives the token index.
    let pos_offset = b.input("pos_offset", 16)?;

    // ---- self-test / harvest interfaces ----
    let colinv = b.input("colinv", pcols * cbw)?;
    let defect_inj = b.input("defect_inj", rows * pcols)?;
    let mb_en_a = b.input("mb_en_a", 2 * rows)?;
    let mb_en_w = b.input("mb_en_w", 2 * pcols)?;
    let mb_en_c = b.input("mb_en_c", 2 * cols)?;
    let mb_wen = b.input("mb_wen", 1)?;
    let mb_waddr = b.input("mb_waddr", ab_max)?;
    let mb_wdata = b.input("mb_wdata", 32)?;
    let mb_raddr = b.input("mb_raddr", ab_max)?;
    let c_rd_en = b.input("c_rd_en", 1)?;
    let c_rd_bank = b.input("c_rd_bank", 1)?;
    let c_rd_addr = b.input("c_rd_addr", ab_c)?;

    // ---- outputs ----
    let o_req_valid = b.output("dma_req_valid", 1)?;
    let o_req_addr = b.output("dma_req_addr", 32)?;
    let o_req_we = b.output("dma_req_we", 1)?;
    let o_req_data = b.output("dma_req_data", bus)?;
    let o_req_be = b.output("dma_req_be", bus / 8)?;
    let o_arr_busy = b.output("arr_busy", 1)?;
    let o_vec_busy = b.output("vec_busy", 1)?;
    let o_dma_busy = b.output("dma_busy", 1)?;
    let o_arr_mask = b.output("arr_bank_mask", 6)?;
    let o_vec_mask = b.output("vec_bank_mask", 6)?;
    let o_dma_mask = b.output("dma_bank_mask", 6)?;
    let o_c_rd = b.output("c_rd_data", cols * 32)?;
    let o_mb_a = b.output("mb_rdata_a", 2 * rows * 8)?;
    let o_mb_w = b.output("mb_rdata_w", 2 * pcols * wbits)?;
    let o_mb_c = b.output("mb_rdata_c", 2 * cols * 32)?;
    let o_macs = b.output("mac_count", 40)?;
    let o_srams = b.output("sram_count", 40)?;

    let z1 = b.const_("z1", Word::from_u64(0, 1))?;
    let z8 = b.const_("z8", Word::from_u64(0, 8))?;
    let z16 = b.const_("z16", Word::from_u64(0, 16))?;
    let z17 = b.const_("z17", Word::from_u64(0, 17))?;
    let z32 = b.const_("z32", Word::from_u64(0, 32))?;
    let one16 = b.const_("one16", Word::from_u64(1, 16))?;
    let one7 = b.const_("one7", Word::from_u64(1, 7))?;
    let mask0_6 = b.const_("mask0_6", Word::from_u64(0, 6))?;
    let bbytes7 = b.const_("bbytes7", Word::from_u64(u64::from(bbytes), 7))?;
    let z7 = b.const_("z7", Word::from_u64(0, 7))?;

    // =====================================================================
    // Array FSM: IDLE -> STREAM (T = kt+mt+nt-2 cycles) -> DRAIN (mt+1)
    // =====================================================================
    let h_astate = b.reg_new("a_state", Word::from_u64(0, 2), None)?;
    let h_ac = b.reg_new("a_c", Word::from_u64(0, 17), None)?;
    let h_ad = b.reg_new("a_d", Word::from_u64(0, 8), None)?;
    let h_abusy = b.reg_new("a_busy", Word::from_u64(0, 1), None)?;

    let astate0 = h_astate.out();
    let ac0 = h_ac.out();
    let ad0 = h_ad.out();
    let abusy0 = h_abusy.out();

    let st_idle0 = onehot(&mut b, "ast0", &astate0, 0)?;
    let st_stream0 = onehot(&mut b, "ast0", &astate0, 1)?;
    let st_drain0 = onehot(&mut b, "ast0", &astate0, 2)?;
    let arr_launch = b.and_("arr_launch", &st_idle0, &arr_go)?;

    let kt_q = b.reg("a_kt", &arr_kt, Word::from_u64(0, 16), Some(&arr_launch))?;
    let mt_q = b.reg("a_mt", &arr_mt, Word::from_u64(0, 8), Some(&arr_launch))?;
    let nt_q = b.reg("a_nt", &arr_nt, Word::from_u64(0, 8), Some(&arr_launch))?;
    let zero_q = b.reg("a_zero", &arr_zero, Word::from_u64(0, 1), Some(&arr_launch))?;
    let bank_q = b.reg("a_bank", &arr_bank, Word::from_u64(0, 1), Some(&arr_launch))?;
    let petest_q = b.reg(
        "a_pe_test",
        &arr_pe_test,
        Word::from_u64(0, 1),
        Some(&arr_launch),
    )?;
    // C drain row offset (tenant co-location): the drain reads and writes
    // rows `a_d + arowoff_q` / `dr_wrow + arowoff_q`.
    let arowoff_q = b.reg(
        "a_rowoff",
        &arr_rowoff,
        Word::from_u64(0, 16),
        Some(&arr_launch),
    )?;

    // The stream sweeps the FULL physical column width `pcols` (not just the
    // `n_t` logical output columns), running `kt+mt+pcols-2` cycles. A
    // harvested spare sits at a physical position >= cols, so its A/B tokens
    // must propagate the full distance (the last MAC at PE (m_t-1, pcols-1)
    // lands at c = k_t+m_t+pcols-3). The logical output columns are still
    // extracted in the drain via colinv. (17-bit; kt is 16-bit, mt 8-bit.)
    let kt17 = b.zero_ext("kt17", &kt_q, 17)?;
    let mt17 = b.zero_ext("mt17", &mt_q, 17)?;
    let nt17 = b.const_("nt_phys17", Word::from_u64(u64::from(pcols), 17))?;
    let t_add = b.add_u("t_add", &kt17, &mt17)?;
    let t_add2 = b.add_u("t_add2", &t_add, &nt17)?;
    let t139 = b.const_("three17", Word::from_u64(3, 17))?;
    let t_len = b.sub_u("t_len", &t_add2, &t139)?;
    let t_last = b.eq("t_last", &ac0, &t_len)?;
    let stream_end = b.and_("stream_end", &st_stream0, &t_last)?;

    let t138 = b.const_("c_one", Word::from_u64(1, 17))?;
    let c_inc = b.add_u("a_c_inc", &ac0, &t138)?;
    let c_nxt = b.mux("a_c_nxt", &st_stream0, &c_inc, &z17)?;

    let d_done = b.eq("a_d_done", &ad0, &mt_q)?;
    let drain_end = b.and_("a_drain_end", &st_drain0, &d_done)?;
    let t137 = b.const_("a_d_one", Word::from_u64(1, 8))?;
    let d_inc = b.add_u("a_d_inc", &ad0, &t137)?;
    let d_nxt = b.mux("a_d_nxt", &st_drain0, &d_inc, &z8)?;

    let t136 = b.const_("s_stream_c", Word::from_u64(1, 2))?;
    let st_nxt1 = b.mux("ast_n1", &arr_launch, &t136, &astate0)?;
    let t135 = b.const_("s_drain_c", Word::from_u64(2, 2))?;
    let st_nxt2 = b.mux("ast_n2", &stream_end, &t135, &st_nxt1)?;
    let t134 = b.const_("s_idle_c", Word::from_u64(0, 2))?;
    let st_nxt = b.mux("ast_n3", &drain_end, &t134, &st_nxt2)?;

    let t133 = b.not_("a_not_end", &drain_end)?;
    let busy_hold = b.and_("a_busy_hold", &abusy0, &t133)?;
    let busy_nxt = b.or_("a_busy_nxt", &arr_launch, &busy_hold)?;

    let a_state = b.reg_finish(h_astate, &st_nxt)?;
    let a_c = b.reg_finish(h_ac, &c_nxt)?;
    let a_d = b.reg_finish(h_ad, &d_nxt)?;
    let a_busy = b.reg_finish(h_abusy, &busy_nxt)?;

    let st_stream = onehot(&mut b, "astq", &a_state, 1)?;
    let st_drain = onehot(&mut b, "astq", &a_state, 2)?;
    let pe_clear = arr_launch;
    let d_lt_mt = b.lt("d_lt_mt", &a_d, &mt_q)?;
    let dr_push = b.and_("dr_push", &st_drain, &d_lt_mt)?;
    let t132 = b.const_("a_d_c0", Word::from_u64(0, 8))?;
    // The write trails the push by one cycle (pop-before-push) and consumes
    // the RMW read issued on the push cycle (registered read), so it runs at
    // a_d = 1..=m_t, one row behind the push (a_d = 0..m_t-1).
    let d_zero = b.eq("a_d_zero", &a_d, &t132)?;
    let t131 = b.not_("d_ge1", &d_zero)?;
    let dr_write = b.and_("dr_write", &st_drain, &t131)?;
    let t130 = b.const_("d_one2", Word::from_u64(1, 8))?;
    let dr_wrow = b.sub_u("dr_wrow", &a_d, &t130)?;

    // =====================================================================
    // Vector post pipe (doc §4.3): per-row ops over the C/A banks
    // =====================================================================
    // vec_op: 0 = ScaleShift (C->A), 1 = SiLU (C->C, the vec_scale_u
    //         signed exponent rescales the input into the Int16 domain;
    //         0 = the legacy plain SiLU), 2 = RmsNorm (C->C),
    //         3 = Softmax (C->A), 4 = Transpose (C->C, disjoint banks),
    //         5 = SwiGLU (gate = C row, up = A row -> A),
    //         6 = Extend (A->C sign-extend, no math: C row = sext(A row)),
    //         7 = Relu2 (C->C in place: y8 = relu2(x8, shift), doc §2.2),
    //         8 = RoPE (A->A in place: rotate the A row's byte pairs,
    //             single-shot (m,n) region; the RoPE parameters ride in
    //             vec_kt/vec_koff/vec_pos, doc §2.2/§4.3),
    //         9 = Add (A->A: y8 = clamp8(in1 + in2), in1 from the src A
    //             bank via the vrowa2 latch, in2 from the dst A bank),
    //         10 = L2Norm (C->C in place: the RmsNorm structure with the
    //             constant 2^40 COMPUTE dividend and ss floor 1, doc §2.2),
    //         11 = Sub (A->A: y8 = clamp8(in1 - in2), the exact Add mirror —
    //             in1 from the src A bank, in2 from the dst A bank),
    //         12 = Scale (C->C in place: y8 = clamp8(ashr(x8 * u, 7)), u the
    //             vec_scale_u factor in [0, 2), doc §2.2),
    //         13 = Conv1D (C->C: depthwise causal over the m axis, K = shift
    //             taps in 1..=4; the K x n weight rows preload into the A
    //             bank mirrored on the src C bank during the V_WL preamble,
    //             doc §2.2/§4.3).
    //
    // Row latches: v_rowc (cols x 32, C row), v_rowa (rows x 8, A row,
    // SwiGLU/RoPE/Add-dst), v_rowa2 (rows x 8, the OTHER A bank's row,
    // Add-src), v_out (cols x 32, output row). The banks' zero-latency
    // `rdata_comb` ports feed the next state, so the latches are reg_new'd
    // here and reg_finish'd after the bank loops. The shared 54-bit divider
    // (W_q bit-serial steps; the dividend is pre-shifted by 54-W_q so the
    // quotient comes out of the top W_q bits) and the 64-bit restoring
    // isqrt (fixed 32 steps, mirroring `ir::fp::isqrt` cycle-for-cycle) run
    // between the row phases.
    //
    // Wide-strip mode (vec_flags, RmsNorm/L2Norm/Softmax regions wider than
    // a bank row): one uop per row phase, the scalar row state held in the
    // v_ss / v_mx / v_se and divider registers across strip uops —
    //   0      legacy single-shot (all m rows in one uop, n <= bank row);
    //   RESET  clear the row accumulators (dataless launch);
    //   ACCUM  pass 1: ss += Σx² (Rms/L2) or mx = max(mx, x) (Smax);
    //   ACCUM_SE pass 2: se += Σexp (Smax only);
    //   COMPUTE enter DIV (then ISQ for Rms/L2) once per row; the Rms/L2
    //            divisor is max(ss, n) / max(ss, 1) (the golden's clamp,
    //            bit-identical) with dividends n*2^40 / 2^40;
    //   APPLY  Rms/L2: P2 scale+store; Smax: P3 normalize+store (P3 reads
    //            the exp from the recomputed lane datapath, a pure function
    //            of the held mx / the freshly loaded strip / the shift).
    // Softmax no longer runs the dead isqrt after its division.
    //
    // Conv1D preamble: launch enters V_WL, which spends K (= the latched
    // shift) cycles reading the K weight rows (A rows `v_ch` of the bank
    // mirrored on the src C bank) into the v_wt latches; vrowc already holds
    // x row 0 (captured at launch, like every C-src op) and the v_d delay
    // rows start zero (the zero padding below row 0). V_CHUNK then runs the
    // normal row/chunk sweep: lane j computes y = clamp8(Σ_t wv_t · xv_t)
    // with xv_0 the current x row and xv_t (t >= 1) the t-th delay row.
    const V_IDLE: u32 = 0;
    const V_CHUNK: u32 = 1;
    const V_P1: u32 = 2;
    const V_P2: u32 = 3;
    const V_DIV: u32 = 4;
    const V_ISQ: u32 = 5;
    const V_P3: u32 = 6;
    const V_TL: u32 = 7;
    const V_TE: u32 = 8;
    const V_WL: u32 = 9;
    const OP_SS: u32 = 0;
    const OP_SILU: u32 = 1;
    const OP_RMS: u32 = 2;
    const OP_SMX: u32 = 3;
    const OP_TR: u32 = 4;
    const OP_SWI: u32 = 5;
    const OP_EXT: u32 = 6;
    const OP_RELU2: u32 = 7;
    const OP_ROPE: u32 = 8;
    const OP_ADD: u32 = 9;
    const OP_L2N: u32 = 10;
    const OP_SUB: u32 = 11;
    const OP_SCALE: u32 = 12;
    const OP_CONV: u32 = 13;
    // Flash Attention (doc §2.2/§5.1): one KV tile of the online-softmax
    // recurrence per uop (one query row). The per-row state (m_i, l_i) lives
    // in the `v_st*` register file below (indexed by the uop's row_off_c);
    // VEC_FLAG_RESET on a FlashSoftmax launch clears every entry to
    // (i32::MIN, 0) at the start of a query tile.
    const OP_FSMX: u32 = 14;
    const OP_FN: u32 = 15;

    let log2l = u64::from(fp::floor_log2(u64::from(lanes)));
    let ab_rows = addr_bits(rows);
    let ab_cols = addr_bits(cols);

    let h_vstate = b.reg_new("v_state", Word::from_u64(u64::from(V_IDLE), 4), None)?;
    let vstate0 = h_vstate.out();
    let st_vidle = onehot(&mut b, "vst", &vstate0, V_IDLE)?;
    let vec_launch = b.and_("vec_launch", &st_vidle, &vec_go)?;

    // Shape/control latches (launch edge only)
    let h_vop = b.reg_new("v_op", Word::from_u64(0, 4), Some(vec_launch))?;
    let h_vsh = b.reg_new("v_shift", Word::from_u64(0, 5), Some(vec_launch))?;
    // Scale factor u / SiLU input rescale exponent a (0 for every op but
    // Scale/Silu; conv's shift carries K).
    let h_vsu = b.reg_new("v_su", Word::from_u64(0, 8), Some(vec_launch))?;
    let h_vm = b.reg_new("v_m", Word::from_u64(0, 16), Some(vec_launch))?;
    let h_vn = b.reg_new("v_n", Word::from_u64(0, 16), Some(vec_launch))?;
    let h_vdst = b.reg_new("v_dst", Word::from_u64(0, 3), Some(vec_launch))?;
    let h_vsrc = b.reg_new("v_src", Word::from_u64(0, 3), Some(vec_launch))?;
    b.reg_finish(h_vop, &vec_op)?;
    b.reg_finish(h_vsh, &vec_shift)?;
    b.reg_finish(h_vsu, &vec_scale_u)?;
    b.reg_finish(h_vm, &vec_m)?;
    b.reg_finish(h_vn, &vec_n)?;
    b.reg_finish(h_vdst, &vec_dst)?;
    b.reg_finish(h_vsrc, &vec_src)?;
    let h_vfl = b.reg_new("v_flags", Word::from_u64(0, 8), Some(vec_launch))?;
    b.reg_finish(h_vfl, &vec_flags)?;
    let h_vkt = b.reg_new("v_kt", Word::from_u64(0, 16), Some(vec_launch))?;
    b.reg_finish(h_vkt, &vec_kt)?;
    let h_vkoff = b.reg_new("v_koff", Word::from_u64(0, 16), Some(vec_launch))?;
    b.reg_finish(h_vkoff, &vec_koff)?;
    let h_vpos = b.reg_new("v_pos", Word::from_u64(0, 32), Some(vec_launch))?;
    b.reg_finish(h_vpos, &vec_pos)?;
    // Bank row offsets (tenant co-location; doc §5.2): the dst A bank reads
    // and writes at `row + v_roa`, the src A bank at `row + v_roas`, the C
    // banks at `row + v_roc`. RoPE launches carry 0 (the sequencer zeroes
    // them; RoPE keeps its w1/w5 slots for the FREQ/rope_dim/pos fields).
    let h_vroa = b.reg_new("v_roa", Word::from_u64(0, 16), Some(vec_launch))?;
    b.reg_finish(h_vroa, &vec_rowoff_a)?;
    let h_vroas = b.reg_new("v_roas", Word::from_u64(0, 16), Some(vec_launch))?;
    b.reg_finish(h_vroas, &vec_rowoff_asrc)?;
    let h_vroc = b.reg_new("v_roc", Word::from_u64(0, 16), Some(vec_launch))?;
    b.reg_finish(h_vroc, &vec_rowoff_c)?;
    let v_op = h_vop.out();
    let v_sh = h_vsh.out();
    let v_su = h_vsu.out();
    let v_m = h_vm.out();
    let v_n = h_vn.out();
    let v_dst = h_vdst.out();
    let v_src = h_vsrc.out();
    let v_fl = h_vfl.out();
    let v_kt = h_vkt.out();
    let v_koff = h_vkoff.out();
    let v_pos = h_vpos.out();
    let vroa_q = h_vroa.out();
    let vroas_q = h_vroas.out();
    let vroc_q = h_vroc.out();
    // The launch-cycle row-0 read latches on the launch edge itself, but the
    // offset registers above settle only at that edge — so the launch-cycle
    // addresses must mux the inputs in, exactly like `dst_now`/`src_now`
    // (a stale offset from the previous vec uop would misplace row 0's read
    // while every later row, read after the edge, lands correctly).
    let roa_now = b.mux("v_roa_now", &vec_launch, &vec_rowoff_a, &vroa_q)?;
    let roas_now = b.mux("v_roas_now", &vec_launch, &vec_rowoff_asrc, &vroas_q)?;
    let roc_now = b.mux("v_roc_now", &vec_launch, &vec_rowoff_c, &vroc_q)?;

    let h_vrow = b.reg_new("v_row", Word::from_u64(0, 16), None)?;
    let h_vch = b.reg_new("v_ch", Word::from_u64(0, 16), None)?;
    let h_vte = b.reg_new("v_te", Word::from_u64(0, 16), None)?;
    let h_vss = b.reg_new("v_ss", Word::from_u64(0, 32), None)?; // RmsNorm/L2Norm sum of squares
    let h_vmx = b.reg_new("v_mx", Word::from_u64(0, 32), None)?; // Softmax row max
    let h_vse = b.reg_new("v_se", Word::from_u64(0, 32), None)?; // Softmax sum of exps
    let v_row = h_vrow.out();
    let v_ch = h_vch.out();
    let v_te = h_vte.out();
    let v_ss = h_vss.out();
    let v_mx = h_vmx.out();
    let v_se = h_vse.out();

    // Flash Attention row-state register file (doc §2.2/§5.1): one 64-bit
    // entry per query row — bits [31:0] = the running row max `m_i`, bits
    // [63:32] = the running denominator `l_i` — indexed by the uop's
    // `row_off_c` (the latched `v_roc`, 0..B_r-1). A FlashSoftmax
    // `VEC_FLAG_RESET` launch clears every entry to (i32::MIN, 0) at the
    // start of a query tile; FlashSoftmax rewrites entry [v_roc] at its P2;
    // FlashNormalize reads entry [v_roc]'s `l_i` for the normalize divider.
    // The tile-major uop order (all B_r rows of one KV tile back to back)
    // is what makes the per-row index necessary: a single (m_i, l_i) pair
    // would mix rows.
    let state_reset = Word::from_u64(0x8000_0000, 64);
    let mut h_vstf: Vec<RegHandle> = Vec::with_capacity(rows as usize);
    for s in 0..rows {
        let h = b.reg_new(&format!("v_srf{s}"), state_reset.clone(), None)?;
        h_vstf.push(h);
    }
    // The tile's rescale factor alpha (EXP_LUT[0] = 2^11 fits 12 bits),
    // latched at FlashSoftmax P1's final chunk: the state file is rewritten
    // at P2, so P3's O_acc rescale must use the value latched here (it was
    // computed from the *previous* m_i and the new m_new).
    let h_valpha = b.reg_new("v_alpha", Word::from_u64(0, 12), None)?;
    let v_alpha = h_valpha.out();

    // Row latches (reg_finish'd after the bank loops)
    let mut h_vrowc: Vec<RegHandle> = Vec::with_capacity(cols as usize);
    for s in 0..cols {
        let t260 = b.reg_new(&format!("v_rc{s}"), Word::from_u64(0, 32), None)?;
        h_vrowc.push(t260);
    }
    // The opposite C bank's row (FlashSoftmax's O_acc accumulator lives on
    // the score bank's opposite; the P3 rescale reads it). Same enable and
    // address as `v_rc*` (one C read port, two banks — the comb read of the
    // unselected bank), inverted bank mux.
    let mut h_vrowo: Vec<RegHandle> = Vec::with_capacity(cols as usize);
    for s in 0..cols {
        let t260o = b.reg_new(&format!("v_occ{s}"), Word::from_u64(0, 32), None)?;
        h_vrowo.push(t260o);
    }
    let mut h_vrowa: Vec<RegHandle> = Vec::with_capacity(rows as usize);
    for s in 0..rows {
        let t259 = b.reg_new(&format!("v_ra{s}"), Word::from_u64(0, 8), None)?;
        h_vrowa.push(t259);
    }
    // The opposite A bank's row (Add: vrowa2 holds in1, vrowa the dst
    // bank's in2; each bank reads its own tenant row offset whenever
    // vec_a_rd is high, so a second latch on the unselected bank's comb
    // read suffices).
    let mut h_vrowa2: Vec<RegHandle> = Vec::with_capacity(rows as usize);
    for s in 0..rows {
        // `v_rao` (not `v_ra2`): `v_ra{s}` with s >= 20 would collide with
        // `v_ra2{0}` (both `v_ra20`) on arrays of >= 21 rows.
        let t259b = b.reg_new(&format!("v_rao{s}"), Word::from_u64(0, 8), None)?;
        h_vrowa2.push(t259b);
    }
    let mut h_vout: Vec<RegHandle> = Vec::with_capacity(cols as usize);
    for s in 0..cols {
        let t258 = b.reg_new(&format!("v_or{s}"), Word::from_u64(0, 32), None)?;
        h_vout.push(t258);
    }
    // Conv1D state (doc §4.3): the K weight rows (v_wt[j][s] = tap j, A
    // slice s; captured from the mirrored A bank's comb read during the
    // V_WL preamble) and the K-1 = 3 delay rows (v_dj[s] = the j-th most
    // recent x row as C words; zero at launch = the zero padding below
    // row 0, shifted on every row advance).
    let mut h_vwt: Vec<Vec<RegHandle>> = Vec::with_capacity(4);
    for j in 0..4u32 {
        let mut tap = Vec::with_capacity(rows as usize);
        for s in 0..rows {
            let h = b.reg_new(&format!("v_wt{j}_{s}"), Word::from_u64(0, 8), None)?;
            tap.push(h);
        }
        h_vwt.push(tap);
    }
    let mut h_vd: Vec<Vec<RegHandle>> = Vec::with_capacity(3);
    for j in 0..3u32 {
        let mut drow = Vec::with_capacity(cols as usize);
        for s in 0..cols {
            let h = b.reg_new(&format!("v_dlr{j}_{s}"), Word::from_u64(0, 32), None)?;
            drow.push(h);
        }
        h_vd.push(drow);
    }
    let vrowc_words: Vec<Src> = h_vrowc.iter().map(|h| h.out()).collect();
    let vrowo_words: Vec<Src> = h_vrowo.iter().map(|h| h.out()).collect();
    let stf_outs: Vec<Src> = h_vstf.iter().map(|h| h.out()).collect();
    let vrowa_bytes: Vec<Src> = h_vrowa.iter().map(|h| h.out()).collect();
    let vrowa2_bytes: Vec<Src> = h_vrowa2.iter().map(|h| h.out()).collect();
    let vout_words: Vec<Src> = h_vout.iter().map(|h| h.out()).collect();
    let vwt_bytes: Vec<Vec<Src>> = h_vwt
        .iter()
        .map(|tap| tap.iter().map(|h| h.out()).collect())
        .collect();
    let vd_words: Vec<Vec<Src>> = h_vd
        .iter()
        .map(|drow| drow.iter().map(|h| h.out()).collect())
        .collect();

    // Shared divider + isqrt (register state; steps below). 54-bit
    // dividend/divisor: the RmsNorm dividend n*2^40 (n < 2^14), the L2Norm
    // dividend 2^40 and the Softmax dividend (2^32 + se/2)*2^21 all fit.
    let h_dn = b.reg_new("v_dn", Word::from_u64(0, 54), None)?;
    let h_dd = b.reg_new("v_dd", Word::from_u64(0, 54), None)?;
    let h_dwq = b.reg_new("v_dwq", Word::from_u64(0, 6), None)?;
    let h_drem = b.reg_new("v_drem", Word::from_u64(0, 55), None)?;
    let h_dq = b.reg_new("v_dq", Word::from_u64(0, 54), None)?;
    let h_dcnt = b.reg_new("v_dcnt", Word::from_u64(0, 6), None)?;
    let div_n = h_dn.out();
    let div_d = h_dd.out();
    let div_wq = h_dwq.out();
    let div_rem = h_drem.out();
    let div_q = h_dq.out();
    let div_cnt = h_dcnt.out();
    let h_isrem = b.reg_new("v_isrem", Word::from_u64(0, 64), None)?;
    let h_isres = b.reg_new("v_isres", Word::from_u64(0, 64), None)?;
    let h_isbit = b.reg_new("v_isbit", Word::from_u64(0, 64), None)?;
    let h_iscnt = b.reg_new("v_iscnt", Word::from_u64(0, 6), None)?;
    let isq_rem = h_isrem.out();
    let isq_res = h_isres.out();
    let isq_bit = h_isbit.out();
    let isq_cnt = h_iscnt.out();

    // State / op onehots
    let st_chunk = onehot(&mut b, "vst", &vstate0, V_CHUNK)?;
    let st_p1 = onehot(&mut b, "vst", &vstate0, V_P1)?;
    let st_p2 = onehot(&mut b, "vst", &vstate0, V_P2)?;
    let st_div = onehot(&mut b, "vst", &vstate0, V_DIV)?;
    let st_isq = onehot(&mut b, "vst", &vstate0, V_ISQ)?;
    let st_p3 = onehot(&mut b, "vst", &vstate0, V_P3)?;
    let st_tl = onehot(&mut b, "vst", &vstate0, V_TL)?;
    let st_te = onehot(&mut b, "vst", &vstate0, V_TE)?;
    let st_wl = onehot(&mut b, "vst", &vstate0, V_WL)?;

    let op_now = b.mux("v_op_now", &vec_launch, &vec_op, &v_op)?;
    let op_ss_now = onehot(&mut b, "vopsn", &op_now, OP_SS)?;
    let op_silu_now = onehot(&mut b, "vosln", &op_now, OP_SILU)?;
    let op_tr_now = onehot(&mut b, "votrn", &op_now, OP_TR)?;
    let op_swi_now = onehot(&mut b, "voswn", &op_now, OP_SWI)?;
    let op_ext_now = onehot(&mut b, "voexn", &op_now, OP_EXT)?;
    let op_ss_q = onehot(&mut b, "vopsq", &v_op, OP_SS)?;
    let op_silu_q = onehot(&mut b, "voslq", &v_op, OP_SILU)?;
    let op_rms_q = onehot(&mut b, "vornq", &v_op, OP_RMS)?;
    let op_l2n_q = onehot(&mut b, "vorlq", &v_op, OP_L2N)?;
    let op_smx_q = onehot(&mut b, "vosmq", &v_op, OP_SMX)?;
    let op_swi_q = onehot(&mut b, "voswq", &v_op, OP_SWI)?;
    let op_ext_q = onehot(&mut b, "voexq", &v_op, OP_EXT)?;
    let op_rms_now = onehot(&mut b, "vorsn", &op_now, OP_RMS)?;
    let op_l2n_now = onehot(&mut b, "vorln", &op_now, OP_L2N)?;
    // RmsNorm + L2Norm share the row-reduction path (sum-of-squares P1, the
    // divider + isqrt, the P2 scale): only the COMPUTE dividend (n*2^40 vs
    // the constant 2^40) and the ss floor (n vs 1) differ.
    let op_rmsl_q = b.or_("v_rmslq", &op_rms_q, &op_l2n_q)?;
    let op_rmsl_now = b.or_("v_rmsln", &op_rms_now, &op_l2n_now)?;
    let op_relu2_now = onehot(&mut b, "vor2n", &op_now, OP_RELU2)?;
    let op_rope_now = onehot(&mut b, "vorpn", &op_now, OP_ROPE)?;
    let op_add_now = onehot(&mut b, "voaddn", &op_now, OP_ADD)?;
    let op_sub_now = onehot(&mut b, "vosubn", &op_now, OP_SUB)?;
    let op_scale_now = onehot(&mut b, "voscn", &op_now, OP_SCALE)?;
    let op_conv_now = onehot(&mut b, "vocvn", &op_now, OP_CONV)?;
    let op_fsmx_now = onehot(&mut b, "vofsn", &op_now, OP_FSMX)?;
    let op_fn_now = onehot(&mut b, "vofnn", &op_now, OP_FN)?;
    let op_relu2_q = onehot(&mut b, "vor2q", &v_op, OP_RELU2)?;
    let op_rope_q = onehot(&mut b, "vorpq", &v_op, OP_ROPE)?;
    let op_add_q = onehot(&mut b, "voaddq", &v_op, OP_ADD)?;
    let op_sub_q = onehot(&mut b, "vosubq", &v_op, OP_SUB)?;
    let op_scale_q = onehot(&mut b, "voscq", &v_op, OP_SCALE)?;
    let op_conv_q = onehot(&mut b, "vocvq", &v_op, OP_CONV)?;
    let op_fsmx_q = onehot(&mut b, "vofsq", &v_op, OP_FSMX)?;
    let op_fn_q = onehot(&mut b, "vofnq", &v_op, OP_FN)?;

    // Wide-strip mode flags (one-hot; 0 = legacy single-shot). `*_now` use
    // the input at the launch edge, the latched value otherwise (the
    // op_now trick). `FLAG_KV_MASK` (vec_flags[5]) ORs onto the mode bits
    // (the uop validator admits any mode + the KV bound), so every mode
    // discrimination masks it off: a legacy (mode 0) softmax carrying the KV
    // bound stays legacy (the full P1→P2→DIV→P3 flow, launch reset included)
    // and a wide strip's mode matches its one-hot value. The KV mask itself
    // reads the unmasked latch (`kv_flag`).
    let fl_now = b.mux("v_fl_now", &vec_launch, &vec_flags, &v_fl)?;
    let c_nokv = b.const_("v_fnokv", Word::from_u64(u64::from(!FLAG_KV_MASK), 8))?;
    let fl_mode = b.and_("v_flmode", &fl_now, &c_nokv)?;
    let v_fl_mode = b.and_("v_flmodeq", &v_fl, &c_nokv)?;
    let fl_z8 = b.const_("v_fl0", Word::from_u64(0, 8))?;
    let m0_now = b.eq("v_m0n", &fl_mode, &fl_z8)?;
    let m_rst_now = onehot(&mut b, "v_rstn", &fl_mode, 1)?;
    let m_acc_now = onehot(&mut b, "v_accn", &fl_mode, 2)?;
    let m_accse_now = onehot(&mut b, "v_asen", &fl_mode, 4)?;
    let m_comp_now = onehot(&mut b, "v_cpnn", &fl_mode, 8)?;
    let m_apply_now = onehot(&mut b, "v_apln", &fl_mode, 16)?;
    let m0_q = b.eq("v_m0q", &v_fl_mode, &fl_z8)?;
    let m_comp_q = onehot(&mut b, "v_cpqn", &v_fl_mode, 8)?;

    let dst_now = b.mux("v_dst_now", &vec_launch, &vec_dst, &v_dst)?;
    let src_now = b.mux("v_src_now", &vec_launch, &vec_src, &v_src)?;
    // Bank ids are the *microcode* ids (W0 W1 A0 A1 C0 C1 = 0..5), the same
    // space the DMA and the sequencer's bank masks use: A0/A1 = 2/3, C0/C1
    // = 4/5. The bank pair select is bit 0; the vector pipe never touches W.
    let t256 = onehot(&mut b, "v_d3", &dst_now, 3)?;
    let t257 = onehot(&mut b, "v_d2", &dst_now, 2)?;
    let dst_is_a = b.or_("v_dsta", &t257, &t256)?;
    let t254 = onehot(&mut b, "v_d5", &dst_now, 5)?;
    let t255 = onehot(&mut b, "v_d4", &dst_now, 4)?;
    let dst_is_c = b.or_("v_dstc", &t255, &t254)?;
    let t252 = onehot(&mut b, "v_s5", &src_now, 5)?;
    let t253 = onehot(&mut b, "v_s4", &src_now, 4)?;
    let src_is_c = b.or_("v_srcc", &t253, &t252)?;
    let v_cbb = slc(&mut b, "v_cbb", &dst_now, 0, 1)?;
    let v_cbb_src = slc(&mut b, "v_cbb_s", &src_now, 0, 1)?;
    // A-row read bank: SwiGLU reads the *destination* A bank (its up operand
    // shares the output bank); Extend reads the *source* A bank; Conv1D
    // reads the A bank *mirrored on the src C bank* (the weight rows; C0 to
    // A0, C1 to A1) during the V_WL preamble.
    let a_rd_sel_src = b.or_("v_ardsrc", &op_ext_now, &op_conv_now)?;
    let a_rd_cbb = b.mux("v_ardcbb", &a_rd_sel_src, &v_cbb_src, &v_cbb)?;
    // A-bank bit of the vec dst (A0 -> 0, A1 -> 1, the `v_cbb` bit — the
    // same bit the A write uses): per-bank row offsets (tenant co-location)
    // — the dst A bank addresses at `v_roa`, the other (the src tenant for
    // Add/Extend) at `v_roas`.
    let dst_abit = v_cbb;

    // Chunk / row / te counters
    let z16c = b.const_("v_z16", Word::from_u64(0, 16))?;
    let c_lcm1 = b.const_("v_lcm1", Word::from_u64(u64::from(lanes) - 1, 16))?;
    let c_log2l = b.const_("v_log2l", Word::from_u64(log2l, 8))?;
    let ch_add = b.add_u("v_chadd", &v_n, &c_lcm1)?;
    let ch_cnt = b.shr("v_chcnt", &ch_add, &c_log2l)?; // CH
    let t251 = b.sub_u("v_chm1", &ch_cnt, &one16)?;
    let ch_last = b.eq("v_chlast", &v_ch, &t251)?;
    let t250 = b.sub_u("v_rwm1", &v_m, &one16)?;
    let row_last = b.eq("v_rowlast", &v_row, &t250)?;
    let t249 = b.sub_u("v_tem1", &v_n, &one16)?;
    let te_last = b.eq("v_telast", &v_te, &t249)?;
    let rowp1 = b.add_u("v_rowp1", &v_row, &one16)?;

    // Final chunk state per op -> row advance (SiLU/Extend complete in CHUNK,
    // like ScaleShift/SwiGLU; Sub/Scale/Conv1D join that family).
    let t267 = b.or_("v_fin_a1b", &op_swi_q, &op_silu_q)?;
    let t267c = b.or_("v_fin_a1c", &t267, &op_ext_q)?;
    let t267d = b.or_("v_fin_a1d", &op_relu2_q, &op_rope_q)?;
    let t267e = b.or_("v_fin_a1e", &t267c, &op_add_q)?;
    let t267f = b.or_("v_fin_a1f", &t267d, &t267e)?;
    let t267g = b.or_("v_fin_a1g", &t267f, &op_sub_q)?;
    let t267h = b.or_("v_fin_a1h", &t267g, &op_scale_q)?;
    let t267i = b.or_("v_fin_a1i", &t267h, &op_conv_q)?;
    let t248 = b.or_("v_fin_a1", &op_ss_q, &t267i)?;
    let fin_a = b.and_("v_fin_a", &st_chunk, &t248)?;
    let fin_rms = b.and_("v_fin_rms", &st_p2, &op_rmsl_q)?;
    let fin_smx = b.and_("v_fin_smx", &st_p3, &op_smx_q)?;
    let t247 = b.or_("v_cf2", &fin_rms, &fin_smx)?;
    let chunk_fin = b.or_("v_chunkfin", &fin_a, &t247)?;
    let not_row_last = b.not_("v_notrl", &row_last)?;
    let t246 = b.and_("v_rb1", &ch_last, &chunk_fin)?;
    let row_bump = b.and_("v_rowbump", &t246, &not_row_last)?;
    let t245 = b.and_("v_terb1", &te_last, &st_te)?;
    let te_row_bump = b.and_("v_terb", &t245, &not_row_last)?;
    let row_bump_any = b.or_("v_rb_any", &row_bump, &te_row_bump)?;
    let v_row_n = b.mux("v_row_n", &row_bump_any, &rowp1, &v_row)?;
    let t243 = b.or_("v_chst3", &st_p2, &st_p3)?;
    let t244 = b.or_("v_chst2", &st_p1, &t243)?;
    let ch_states = b.or_("v_chst", &st_chunk, &t244)?;
    let t241 = b.add_u("v_chinc", &v_ch, &one16)?;
    let t242 = b.mux("v_ch_n2", &ch_last, &z16c, &t241)?;
    let v_ch_n = b.mux("v_ch_n", &ch_states, &t242, &v_ch)?;
    // V_WL (Conv1D preamble): v_ch counts the weight-tap index 0..K-1 while
    // the K weight rows are captured; at K-1 (= v_sh - 1, K is the latched
    // shift) the preamble ends and v_ch restarts at 0 for the column chunks.
    let c1_5 = b.const_("v_c1_5", Word::from_u64(1, 5))?;
    let v_shm1 = b.sub_u("v_shm1", &v_sh, &c1_5)?;
    let v_shm1_16 = b.zero_ext("v_shm1e", &v_shm1, 16)?;
    let t_wlcm = b.eq("v_wlcm", &v_ch, &v_shm1_16)?;
    let wl_last = b.and_("v_wllast", &st_wl, &t_wlcm)?;
    let t241b = b.mux("v_ch_wl", &wl_last, &z16c, &t241)?;
    let v_ch_n3 = b.mux("v_ch_n3", &st_wl, &t241b, &v_ch_n)?;
    let t239 = b.add_u("v_teinc", &v_te, &one16)?;
    let t240 = b.mux("v_te_n2", &te_last, &z16c, &t239)?;
    let v_te_n = b.mux("v_te_n", &st_te, &t240, &v_te)?;

    // Flash Attention row-state read (doc §2.2/§5.1): the `v_srf*` register
    // file entry at the latched row index `v_roc` — m_i (low word), l_i (high
    // word). The FlashNormalize divisor is built from `state_l` in the
    // divider section below; FlashSoftmax's P1/P2 datapath (after the lane
    // loops) uses both.
    let mut entry_lows: Vec<Src> = Vec::with_capacity(rows as usize);
    let mut entry_highs: Vec<Src> = Vec::with_capacity(rows as usize);
    for s in 0..rows {
        entry_lows.push(slc(
            &mut b,
            &format!("v_stlo{s}"),
            &stf_outs[s as usize],
            0,
            32,
        )?);
        entry_highs.push(slc(
            &mut b,
            &format!("v_sthi{s}"),
            &stf_outs[s as usize],
            32,
            64,
        )?);
    }
    let state_m = sel_mux(&mut b, "v_fsm_rd", &entry_lows, &vroc_q)?; // m_i
    let state_l = sel_mux(&mut b, "v_fsl_rd", &entry_highs, &vroc_q)?; // l_i

    // ---- shared divider (W_q steps; dividend pre-shifted by 54 - W_q) ----
    let c40_8 = b.const_("v_c40", Word::from_u64(40, 8))?;
    let c21_8 = b.const_("v_c21", Word::from_u64(21, 8))?;
    let c32768_33 = b.const_("v_c232", Word::from_u64(1u64 << 32, 33))?;
    let t238 = b.zero_ext("v_ne54", &v_n, 54)?;
    let n54_rms = b.shl("v_n54r", &t238, &c40_8)?;
    // L2Norm dividend: the constant 2^40 (no n factor, the 1/||x|| scale).
    let n54_l2n = b.const_("v_c40_54", Word::from_u64(1u64 << 40, 54))?;
    let t237 = slc(&mut b, "v_se1", &v_se, 1, 32)?;
    let se1e = b.zero_ext("v_se1e", &t237, 33)?;
    let n33 = b.add_u("v_n33", &c32768_33, &se1e)?; // 2^32 + se/2
    let t236 = b.zero_ext("v_n33e", &n33, 54)?;
    let n54_smx = b.shl("v_n54s", &t236, &c21_8)?;
    // FlashNormalize dividend: (2^32 + l_i/2) << 21 with the state file's
    // l_i — the same recip32(2^32, l) form as the softmax sum, so the 33-step
    // quotient q33 = div_q[53:21] is exactly the golden's q.
    let t237f = slc(&mut b, "v_fn1", &state_l, 1, 32)?;
    let fn1e = b.zero_ext("v_fn1e", &t237f, 33)?;
    let n33f = b.add_u("v_fn33", &c32768_33, &fn1e)?; // 2^32 + l/2
    let t236f = b.zero_ext("v_fn33e", &n33f, 54)?;
    let n54_fn = b.shl("v_fn54s", &t236f, &c21_8)?;
    let t235n = b.mux("v_divn1", &op_rms_q, &n54_rms, &n54_smx)?;
    let t235nf = b.mux("v_divn1f", &op_fn_q, &n54_fn, &t235n)?;
    let div_n_c = b.mux("v_divnc", &op_l2n_q, &n54_l2n, &t235nf)?;
    // Rms/L2 divisor: the golden's max(ss, floor) clamp, floor = n (RmsNorm)
    // or 1 (L2Norm — a zero row keeps r = 2^20). Legacy mode clamps in the
    // accumulator at row end (v_ss >= floor already); the wide COMPUTE clamp
    // applies to the raw strip-accumulated sum here (bit-identical).
    let n32 = b.zero_ext("v_n32", &v_n, 32)?;
    let c1_32 = b.const_("v_c1_32", Word::from_u64(1, 32))?;
    let ss_floor = b.mux("v_ssflr", &op_l2n_q, &c1_32, &n32)?;
    let t193d = b.lt_u("v_ssgtd", &ss_floor, &v_ss)?;
    let ss_clamped = b.mux("v_ssclm", &t193d, &v_ss, &ss_floor)?;
    let d_rms_c = b.mux("v_drms", &m_comp_q, &ss_clamped, &v_ss)?;
    let t234 = b.zero_ext("v_see54", &v_se, 54)?;
    let t235 = b.zero_ext("v_sse54", &d_rms_c, 54)?;
    let t233d = b.mux("v_divdc1", &op_rms_q, &t235, &t234)?;
    // FlashNormalize divisor: the state file's l_i (always > 0 at FN time:
    // the global row max's tile contributes P8 = 127 to l_i, and every
    // later tile has m_new == m_i so alpha = 2048 leaves l_i unchanged).
    let t234f = b.zero_ext("v_fnsee54", &state_l, 54)?;
    let t233df = b.mux("v_divdc1f", &op_fn_q, &t234f, &t233d)?;
    let div_d_c = b.mux("v_divdc", &op_l2n_q, &t235, &t233df)?;
    let c54_6 = b.const_("v_c54", Word::from_u64(54, 6))?;
    let c33_6 = b.const_("v_c33", Word::from_u64(33, 6))?;
    let wq_c = b.mux("v_wqc", &op_rmsl_q, &c54_6, &c33_6)?;

    let one6 = b.const_("v_one6", Word::from_u64(1, 6))?;
    let c53_6 = b.const_("v_c53", Word::from_u64(53, 6))?;
    let c32_6 = b.const_("v_c32_6", Word::from_u64(32, 6))?;
    let zero54 = b.const_("v_zero54", Word::from_u64(0, 54))?;
    let one54 = b.const_("v_one54", Word::from_u64(1, 54))?;
    let one55 = b.const_("v_one55", Word::from_u64(1, 55))?;

    // Divider step (the start cycle uses the comb N/D and latches them)
    let t232 = b.const_("v_dcz", Word::from_u64(0, 6))?;
    let t233 = b.eq("v_divs0", &div_cnt, &t232)?;
    let div_start = b.and_("v_divs", &st_div, &t233)?;
    let n_cur = b.mux("v_divncu", &div_start, &div_n_c, &div_n)?;
    let d_cur = b.mux("v_divdcu", &div_start, &div_d_c, &div_d)?;
    let bi = b.sub_u("v_divbi", &c53_6, &div_cnt)?; // dividend bit index 53-cnt
    let t231 = b.shr("v_divnsh", &n_cur, &bi)?;
    let nbit = b.and_("v_divnb", &t231, &one54)?;
    // rem2 = 2*rem | nbit < 2^55 (the restoring invariant keeps rem < d in
    // a 54-bit divisor), so the step runs at 55 bits: bit 55 never set.
    let t228 = b.zero_ext("v_divnbz", &nbit, 55)?;
    let t230 = b.shl("v_divremsh", &div_rem, &one55)?;
    let rem2 = b.or_("v_divrem2", &t230, &t228)?;
    let d55 = b.zero_ext("v_divdz", &d_cur, 55)?;
    // Inclusive test: restore when rem2 >= d (exact integer division).
    let t_ge_lt = b.lt_u("v_divge_lt", &rem2, &d55)?;
    let ge = b.not_("v_divge", &t_ge_lt)?;
    let t227 = b.sub_u("v_divrems", &rem2, &d55)?;
    let rem_n = b.mux("v_divremn", &ge, &t227, &rem2)?;
    let t226 = b.shl("v_divqbsh", &one54, &bi)?;
    let qbit = b.mux("v_divqb", &ge, &t226, &zero54)?;
    let q_n = b.or_("v_divqn", &div_q, &qbit)?;
    let t225 = b.mux("v_divnl", &div_start, &div_n_c, &div_n)?;
    b.reg_finish(h_dn, &t225)?;
    let t224 = b.mux("v_divdl", &div_start, &div_d_c, &div_d)?;
    b.reg_finish(h_dd, &t224)?;
    let t223 = b.mux("v_divwl", &div_start, &wq_c, &div_wq)?;
    b.reg_finish(h_dwq, &t223)?;
    // DIV is entered from P1 (legacy RmsNorm/L2Norm), P2 (legacy Softmax) at the
    // final chunk, or directly at a wide-mode COMPUTE launch. The whole
    // divider state (q, rem, cnt) must be cleared on every entry: q and rem
    // accumulate with OR/shift, so row 2+ would otherwise build on the
    // previous row's leftover quotient and remainder (row 1 only worked
    // because power-on values are zero).
    let t_de1 = b.and_("v_de1", &st_p1, &ch_last)?;
    let t_de2 = b.and_("v_de2", &t_de1, &op_rmsl_q)?;
    let t_de3 = b.and_("v_de3", &st_p2, &ch_last)?;
    let t_de4 = b.and_("v_de4", &t_de3, &op_smx_q)?;
    let t_de5 = b.and_("v_de5", &vec_launch, &m_comp_now)?;
    // FlashNormalize launches straight into the divider (clear its state).
    let t_de7 = b.and_("v_de7", &vec_launch, &op_fn_now)?;
    let t_de6 = b.or_("v_deo1", &t_de2, &t_de4)?;
    let t_de8 = b.or_("v_deo2", &t_de6, &t_de5)?;
    let div_enter = b.or_("v_de", &t_de8, &t_de7)?;
    let zero55 = b.const_("v_zero55", Word::from_u64(0, 55))?;
    let t222a = b.mux("v_divrmla", &st_div, &rem_n, &div_rem)?;
    let t222 = b.mux("v_divrml", &div_enter, &zero55, &t222a)?;
    b.reg_finish(h_drem, &t222)?;
    let t220a = b.mux("v_divqla", &st_div, &q_n, &div_q)?;
    let t220 = b.mux("v_divql", &div_enter, &zero54, &t220a)?;
    b.reg_finish(h_dq, &t220)?;
    let t218 = b.add_u("v_divci", &div_cnt, &one6)?;
    let t219a = b.mux("v_divcla", &st_div, &t218, &div_cnt)?;
    let t219 = b.mux("v_divcl", &div_enter, &t232, &t219a)?;
    b.reg_finish(h_dcnt, &t219)?;
    let t217 = b.add_u("v_divcx", &div_cnt, &one6)?;
    let div_done = b.eq("v_divdone", &t217, &div_wq)?;

    // ---- isqrt (fixed 32 steps; mirrors ir::fp::isqrt cycle-for-cycle) ----
    let c1_64 = b.const_("v_c1_64", Word::from_u64(1, 64))?;
    let c2_64 = b.const_("v_c2_64", Word::from_u64(2, 64))?;
    let c262_64 = b.const_("v_c262", Word::from_u64(1u64 << 62, 64))?;
    let z64 = b.const_("v_z64", Word::from_u64(0, 64))?;
    let t215 = b.const_("v_isqcz", Word::from_u64(0, 6))?;
    let t216 = b.eq("v_isqs0", &isq_cnt, &t215)?;
    let isq_start = b.and_("v_isqs", &st_isq, &t216)?;
    let t214 = b.zero_ext("v_isqin", &div_q, 64)?;
    let rem_cur = b.mux("v_isqrc", &isq_start, &t214, &isq_rem)?;
    let res_cur = b.mux("v_isqrc2", &isq_start, &z64, &isq_res)?;
    let bit_cur = b.mux("v_isqbc", &isq_start, &c262_64, &isq_bit)?;
    let t64 = b.add_u("v_isqt", &res_cur, &bit_cur)?;
    // Inclusive test: accept when rem >= t (matches ir::fp::isqrt).
    let t_gei_lt = b.lt_u("v_isqge_lt", &rem_cur, &t64)?;
    let gei = b.not_("v_isqge", &t_gei_lt)?;
    let t213 = b.sub_u("v_isqrs", &rem_cur, &t64)?;
    let rem_i_n = b.mux("v_isqrn", &gei, &t213, &rem_cur)?;
    let res_h = b.shr("v_isqrsh", &res_cur, &c1_64)?;
    let t212 = b.add_u("v_isqra", &res_h, &bit_cur)?;
    let res_i_n = b.mux("v_isqrn2", &gei, &t212, &res_h)?;
    let bit_i_n = b.shr("v_isqbsh", &bit_cur, &c2_64)?;
    let t211 = b.mux("v_isqrl", &st_isq, &rem_i_n, &isq_rem)?;
    b.reg_finish(h_isrem, &t211)?;
    let t210 = b.mux("v_isqrl2", &st_isq, &res_i_n, &isq_res)?;
    b.reg_finish(h_isres, &t210)?;
    let t209 = b.mux("v_isqbl", &st_isq, &bit_i_n, &isq_bit)?;
    b.reg_finish(h_isbit, &t209)?;
    // ISQ is entered from DIV on div_done; restart the step counter at 0.
    let isq_enter = b.and_("v_isqe", &st_div, &div_done)?;
    let t207 = b.add_u("v_isqci", &isq_cnt, &one6)?;
    let t208a = b.mux("v_isqcla", &st_isq, &t207, &isq_cnt)?;
    let t208 = b.mux("v_isqcl", &isq_enter, &t232, &t208a)?;
    b.reg_finish(h_iscnt, &t208)?;
    let t206 = b.add_u("v_isqcx", &isq_cnt, &one6)?;
    let isq_done = b.eq("v_isqdone", &t206, &c32_6)?;

    // ---- lane datapath (per-lane, chunk-parallel) ----
    // Conv1D tap gate width: K (= v_sh) is in 1..=4, so 3 bits suffice.
    let v_sh3 = slc(&mut b, "v_sh3", &v_sh, 0, 3)?;
    let silu_data: Vec<u64> = fp::silu_lut().iter().map(|v| u64::from(*v)).collect();
    let exp_data: Vec<u64> = fp::exp_lut().iter().map(|v| u64::from(*v)).collect();
    // RoPE LUTs (doc §2.2): the 512 x 34-bit FREQ ROM (class e =
    // log2(d_h/2), entry i: F_i = round((1024/2pi)·base^(-2i/d_h)·2^26),
    // built at the config's rope_freq_base — the model's base, which the
    // lowering enforces equals the graph's so the golden rotates at the
    // same spectrum) and the 1024 x 16-bit Q1.14 SIN LUT (i16 two's
    // complement, extended at use).
    let freq_data: Vec<u64> = fp::build_rope_freq_rom(cfg.rope_freq_base).to_vec();
    let sin_data: Vec<u64> = fp::rope_sin_lut()
        .iter()
        .map(|v| u64::from(*v as u16))
        .collect();
    let neg32 = b.const_("v_neg32", Word::from_i64(-(1i64 << 31), 32))?;
    let c2_14 = b.const_("v_c214", Word::from_u64(1 << 14, 32))?;
    let c15 = b.const_("v_c15", Word::from_u64(15, 32))?;
    let c20 = b.const_("v_c20", Word::from_u64(20, 32))?;
    let c256 = b.const_("v_c256", Word::from_u64(256, 32))?;
    let c255_8 = b.const_("v_c255_8", Word::from_u64(255, 8))?;
    let c32768_17 = b.const_("v_c32768", Word::from_u64(32768, 17))?;
    let c64_18 = b.const_("v_c64_18", Word::from_u64(64, 18))?;
    let c7_18 = b.const_("v_c7_18", Word::from_u64(7, 18))?;
    let one32 = b.const_("v_one32", Word::from_u64(1, 32))?;
    let c7_32 = b.const_("v_c7_32", Word::from_u64(7, 32))?;
    let c8192_32 = b.const_("v_c8192", Word::from_u64(8192, 32))?;
    let c1_8 = b.const_("v_c1_8", Word::from_u64(1, 8))?;
    let c6_8 = b.const_("v_c6_8", Word::from_u64(6, 8))?;
    let c14_8 = b.const_("v_c14_8", Word::from_u64(14, 8))?;
    let c256_11 = b.const_("v_c256_11", Word::from_u64(256, 11))?;
    // RoPE position: (row + pos_offset) mod 2^16 (the golden's mask).
    let v_pos16 = slc(&mut b, "v_pos16", &v_pos, 0, 16)?;
    // FlashSoftmax's accumulator width d_h: the uop packs `row_off_c` in
    // `w5[15:0]`, the Scale factor in `w5[23:16]` and `ext_addr` (= d_h) in
    // `w5[31:24]`, and the sequencer emits the whole `w5` as `vec_pos` — so
    // d_h lives in `v_pos[31:24]` (the O_acc rescale masks its slices < d_h).
    let v_dh8 = slc(&mut b, "v_dh8", &v_pos, 24, 32)?;
    let v_dh16 = b.zero_ext("v_dh16", &v_dh8, 16)?;
    // Relu2 round constant: 1 << (shift-1), or 0 at shift 0 — (1<<s)>>1.
    let v_twosh = b.shl("v_twosh", &one32, &v_sh)?;
    let v_round = b.shr("v_round", &v_twosh, &c1_8)?;
    let isres32 = slc(&mut b, "v_isr32", &isq_res, 0, 32)?;
    // Softmax quotient: the top 33 bits of the 54-bit q register (the
    // dividend was pre-shifted by 54-33 = 21).
    let q33 = slc(&mut b, "v_q33", &div_q, 21, 54)?;

    // FLAG_KV_MASK (Softmax/FlashSoftmax vec_flags[5]): the decode KV bound.
    // A score column `j >= pos_offset + m` is an unpopulated KV-cache row, so
    // its score is forced to i32::MIN (`neg32`) before the max/sum/exp steps —
    // it then contributes ~0 attention weight and drops out. `m` is `v_m` (the
    // uop's compiled query-row count, from `vec_m`), `pos_offset` the runtime
    // port. Gated on the flag: with the flag clear (every pre-existing and
    // standalone `LayerSpec::Softmax` op) the per-lane `kv_hit` is 0 and the
    // datapath is bit-identical to before.
    let kv_bound = b.add_u("v_kvbnd", &pos_offset, &v_m)?;
    let kv_flag = slc(&mut b, "v_kvflg", &v_fl, 5, 6)?;

    let mut y_ss = Vec::with_capacity(lanes as usize);
    let mut y_silu = Vec::with_capacity(lanes as usize);
    let mut y_swi = Vec::with_capacity(lanes as usize);
    let mut y_ext = Vec::with_capacity(lanes as usize);
    let mut y_relu2 = Vec::with_capacity(lanes as usize);
    let mut y_add = Vec::with_capacity(lanes as usize);
    let mut y_sub = Vec::with_capacity(lanes as usize);
    let mut y_scale = Vec::with_capacity(lanes as usize);
    let mut y_conv = Vec::with_capacity(lanes as usize);
    let mut y_rope = Vec::with_capacity(lanes as usize);
    let mut sq_l = Vec::with_capacity(lanes as usize);
    let mut xm_l = Vec::with_capacity(lanes as usize);
    let mut y_rms = Vec::with_capacity(lanes as usize);
    let mut e_l = Vec::with_capacity(lanes as usize);
    let mut y_p3 = Vec::with_capacity(lanes as usize);
    // Flash Attention lanes (second pass below, after the tile max): the P8
    // block weights (zero-extended Int32 for the vout/A write and the sum
    // tree) and the FlashNormalize output (the normalized Int8, as Int32).
    let mut p8_32 = Vec::with_capacity(lanes as usize);
    let mut y_fn = Vec::with_capacity(lanes as usize);
    // SiLU input rescale (the latched `v_su`, signed two's-complement
    // exponent a; fp::silu16_scaled): the sign flag (a < 0), the left
    // amount a[4:0], and the right amount (-a)[4:0]. a = 0 — every op but
    // the FFN-gate Silu — makes the lane's input stage the identity.
    let su_zero = b.const_("v_sresz", Word::from_u64(0, 8))?;
    let su_neg = b.neg("v_sresn", &v_su)?;
    let su_amt_l = slc(&mut b, "v_sresl", &v_su, 0, 5)?;
    let su_amt_r = slc(&mut b, "v_sresr", &su_neg, 0, 5)?;
    let su_negf = b.lt("v_sresf", &v_su, &su_zero)?;
    for l in 0..lanes {
        let lc = b.const_(&format!("v_lc{l}"), Word::from_u64(u64::from(l), 16))?;
        let t205 = b.shl(&format!("v_jsh{l}"), &v_ch, &c_log2l)?;
        let j = b.or_(&format!("v_j{l}"), &t205, &lc)?;
        let js_c = slc(&mut b, &format!("v_js_c{l}"), &j, 0, ab_cols)?;
        let js_a = slc(&mut b, &format!("v_js_a{l}"), &j, 0, ab_rows)?;
        let x = sel_mux(&mut b, &format!("v_xw{l}"), &vrowc_words, &js_c)?;
        let in_n = b.lt_u(&format!("v_inn{l}"), &j, &v_n)?;
        let xm_base = b.mux(&format!("v_xmb{l}"), &in_n, &x, &neg32)?;
        // FLAG_KV_MASK: a decode KV-bound column (j >= pos_offset + m) is
        // forced to neg32 (i32::MIN) so it drops out of the row max/sum.
        let kv_lt = b.lt_u(&format!("v_kplt{l}"), &j, &kv_bound)?;
        let kv_ge = b.not_(&format!("v_kpg{l}"), &kv_lt)?;
        let kv_hit = b.and_(&format!("v_kph{l}"), &kv_flag, &kv_ge)?;
        let xm = b.mux(&format!("v_xm{l}"), &kv_hit, &neg32, &xm_base)?;
        xm_l.push(xm);

        // ScaleShift (A dst): y8 = clamp8(ashr(x, shift))
        let ss1 = b.ashr(&format!("v_ssa{l}"), &x, &v_sh)?;
        let t266 = clamp_signed(&mut b, &format!("v_ssb{l}"), &ss1, 8)?;
        y_ss.push(t266);

        // SiLU (C dst): the input stage rescales the C word into the
        // SiLU Int16 domain (fp::silu16_scaled) — pre-clamp to the signed
        // 23-bit range (bounds the left-shifted product below 2^30), then
        // the signed scale_u exponent a (left << a, arithmetic right
        // >>> -a), then the 16-bit clamp. a = 0 — every op but the
        // FFN-gate Silu — is bit-identical to the plain clamp16 (the
        // 23-bit pre-clamp is invisible to the stricter 16-bit clamp),
        // which is what the SwiGLU lane below also consumes.
        //               idx = (x16c + 32768) >> 6;
        //               y16 = clamp16((se32(x16) * LUT[idx] + 2^14) >> 15)
        let x23 = clamp_signed(&mut b, &format!("v_sx23{l}"), &x, 23)?;
        let xsl = b.shl(&format!("v_sxsl{l}"), &x23, &su_amt_l)?;
        let xsr = b.ashr(&format!("v_sxsr{l}"), &x23, &su_amt_r)?;
        let xs = b.mux(&format!("v_sxm{l}"), &su_negf, &xsr, &xsl)?;
        let x16c = clamp_signed(&mut b, &format!("v_sx16{l}"), &xs, 16)?;
        let t204 = slc(&mut b, &format!("v_sx16l{l}"), &x16c, 0, 16)?;
        let x16e = b.sign_ext(&format!("v_sx16e{l}"), &t204, 17)?;
        let x16p = b.add_u(&format!("v_sx16p{l}"), &x16e, &c32768_17)?;
        // The two's-complement sum is always in [0, 2^16), so bits [15:6]
        // are exactly the 10-bit index ((x16p >> 6)[9:0]) — slice, no shift.
        let idx10 = slc(&mut b, &format!("v_sidx{l}"), &x16p, 6, 16)?;
        let lv = b.rom(&format!("v_silu{l}"), 16, &silu_data, &idx10)?;
        let t203 = b.zero_ext(&format!("v_slvz{l}"), &lv, 32)?;
        let silp = b.mul(&format!("v_slv{l}"), &x16c, &t203)?;
        let t202 = b.add(&format!("v_sqadd{l}"), &silp, &c2_14)?;
        let silr = b.ashr(&format!("v_sqr{l}"), &t202, &c15)?;
        let t265 = clamp_signed(&mut b, &format!("v_sily{l}"), &silr, 16)?;
        y_silu.push(t265);

        // SwiGLU (A dst): y8 = clamp8(ashr(clamp16(x) * se32(up8) + 2^14, 15))
        let up8 = sel_mux(&mut b, &format!("v_uw{l}"), &vrowa_bytes, &js_a)?;
        let up32 = b.sign_ext(&format!("v_up32{l}"), &up8, 32)?;
        let swp = b.mul(&format!("v_swp{l}"), &x16c, &up32)?;
        let t201 = b.add(&format!("v_swt{l}"), &swp, &c2_14)?;
        let sws = b.ashr(&format!("v_sws{l}"), &t201, &c15)?;
        let t264 = clamp_signed(&mut b, &format!("v_swc{l}"), &sws, 8)?;
        y_swi.push(t264);

        // Extend (A src -> C dst): y = sext(A byte), no math
        let t270 = b.sign_ext(&format!("v_exa{l}"), &up8, 32)?;
        let t271 = b.mux(&format!("v_exm{l}"), &in_n, &t270, &z32)?;
        y_ext.push(t271);

        // Relu2 (C in place): y8 = relu2(x8, shift) — clamp8, zero for
        // x8 <= 0, else clamp8((x8^2 + (1 << (shift-1))) >> shift)
        // (the round constant is 0 at shift 0, matching fp::relu2).
        let rl8 = clamp_signed(&mut b, &format!("v_rl8{l}"), &x, 8)?;
        let rlsq = b.mul(&format!("v_riq{l}"), &rl8, &rl8)?;
        let rlt = b.add(&format!("v_rlt{l}"), &rlsq, &v_round)?;
        let rls = b.shr(&format!("v_rls{l}"), &rlt, &v_sh)?;
        let rlc = clamp_signed(&mut b, &format!("v_rlc{l}"), &rls, 8)?;
        let rlneg = b.lt(&format!("v_rln{l}"), &rl8, &one32)?; // x8 < 1 <=> x8 <= 0
        y_relu2.push(b.mux(&format!("v_rly{l}"), &rlneg, &z32, &rlc)?);

        // Add (A in1 + A in2 -> dst A): y8 = clamp8(in1 + in2); in2 is the
        // dst bank's byte (up8), in1 the other bank's (vrowa2).
        let ad_in1 = sel_mux(&mut b, &format!("v_adb{l}"), &vrowa2_bytes, &js_a)?;
        let ad_a = b.sign_ext(&format!("v_ada{l}"), &ad_in1, 32)?;
        let ad_b = b.sign_ext(&format!("v_adb32{l}"), &up8, 32)?;
        let ad_sum = b.add(&format!("v_ads{l}"), &ad_a, &ad_b)?;
        y_add.push(clamp_signed(&mut b, &format!("v_adc{l}"), &ad_sum, 8)?);

        // Sub (A in1 - A in2 -> dst A): y8 = clamp8(in1 - in2), the exact
        // Add mirror (in1 = the src A bank byte, in2 = the dst A bank byte).
        let ad_diff = b.sub(&format!("v_adsb{l}"), &ad_a, &ad_b)?;
        y_sub.push(clamp_signed(&mut b, &format!("v_adsc{l}"), &ad_diff, 8)?);

        // RoPE (A in place): rotate byte pair (j, partner) by the angle of
        // intra-head pair j/2; pass through (keep xj) for j >= rope_dim.
        // Lane form (doc §2.2): even y = xj*c - partner*s, odd y = xj*c +
        // partner*s, + 2^13 then >> 14, clamp8. a = ((pos*F) >> 26) & 1023
        // with F from the FREQ ROM class log2(d_h/2): the 50-bit pos*F
        // product is rebuilt from the 16-bit hi/lo partial products
        // (pos*(F>>16) and pos*(F&0xffff)); >> 26 of the full product
        // equals >> 10 of (F_hi + P_lo>>16) — no cross carry is possible
        // (P_lo < 2^16, so (F_lo10*2^16 + P_lo16) < 2^26).
        // j's bit 0 (1 = ODD lane): odd lanes pair with j-1 and add the
        // partner term, even lanes pair with j+1 and subtract it.
        let rp_jodd = slc(&mut b, &format!("v_rpjo{l}"), &j, 0, 1)?;
        let rp_jp1 = b.add_u(&format!("v_rpjp{l}"), &j, &one16)?;
        let rp_jm1 = b.sub_u(&format!("v_rpm{l}"), &j, &one16)?;
        let rp_paddr = b.mux(&format!("v_rppa{l}"), &rp_jodd, &rp_jm1, &rp_jp1)?;
        let rp_pidx = slc(&mut b, &format!("v_rppi{l}"), &rp_paddr, 0, ab_rows)?;
        let rp_pbyte = sel_mux(&mut b, &format!("v_rppb{l}"), &vrowa_bytes, &rp_pidx)?;
        let rp_xq = b.sign_ext(&format!("v_rpxq{l}"), &up8, 32)?;
        let rp_p32 = b.sign_ext(&format!("v_rpp32{l}"), &rp_pbyte, 32)?;
        let rp_e3 = slc(&mut b, &format!("v_rpe3{l}"), &v_kt, 0, 3)?;
        let rp_jhalf = b.shr(&format!("v_rph{l}"), &j, &c1_8)?;
        let rp_i6 = slc(&mut b, &format!("v_rpi6{l}"), &rp_jhalf, 0, 6)?;
        let rp_e9 = b.zero_ext(&format!("v_rpe9{l}"), &rp_e3, 9)?;
        let rp_esh = b.shl(&format!("v_rpes{l}"), &rp_e9, &c6_8)?;
        let rp_i6z = b.zero_ext(&format!("v_rpi6z{l}"), &rp_i6, 9)?;
        let rp_faddr = b.add_u(&format!("v_rpfa{l}"), &rp_esh, &rp_i6z)?;
        let rp_f34 = b.rom(&format!("v_rpf{l}"), 34, &freq_data, &rp_faddr)?;
        let rp_fhi = slc(&mut b, &format!("v_rpfi{l}"), &rp_f34, 16, 34)?; // 18
        let rp_flo = slc(&mut b, &format!("v_rpflo{l}"), &rp_f34, 0, 16)?; // 16
        // Effective RoPE angle position: (row + compile-time pos + runtime
        // pos_offset) mod 2^16. Two chained 16-bit adds == one mod-2^16 sum
        // (modular addition is associative); with pos_offset = 0 this reduces
        // to the single-pass (row + v_pos16) exactly as before.
        let rp_rowpos = b.add_u(&format!("v_rppre{l}"), &v_row, &v_pos16)?;
        let rp_pos16 = b.add_u(&format!("v_rppos{l}"), &rp_rowpos, &pos_offset)?;
        let rp_pos32 = b.zero_ext(&format!("v_rpps32{l}"), &rp_pos16, 32)?;
        let rp_flo32 = b.zero_ext(&format!("v_rpflo32{l}"), &rp_flo, 32)?;
        let rp_plo = b.mul_u(&format!("v_rpplo{l}"), &rp_pos32, &rp_flo32)?; // 32
        let rp_pos34 = b.zero_ext(&format!("v_rpps34{l}"), &rp_pos16, 34)?;
        let rp_fhi34 = b.zero_ext(&format!("v_rpfi34{l}"), &rp_fhi, 34)?;
        let rp_phi = b.mul_u(&format!("v_rpphi{l}"), &rp_pos34, &rp_fhi34)?; // 34
        let rp_plohi = slc(&mut b, &format!("v_rpploh{l}"), &rp_plo, 16, 32)?; // 16
        let rp_plohi35 = b.zero_ext(&format!("v_rpploh35{l}"), &rp_plohi, 35)?;
        let rp_phi35 = b.zero_ext(&format!("v_rpphi35{l}"), &rp_phi, 35)?;
        let rp_s = b.add_u(&format!("v_rps{l}"), &rp_plohi35, &rp_phi35)?; // 35
        let rp_a = slc(&mut b, &format!("v_rpa{l}"), &rp_s, 10, 20)?; // 10
        let rp_s16 = b.rom(&format!("v_rpsin{l}"), 16, &sin_data, &rp_a)?;
        let rp_a11 = b.zero_ext(&format!("v_rpa11{l}"), &rp_a, 11)?;
        let rp_a256 = b.add_u(&format!("v_rpa256{l}"), &rp_a11, &c256_11)?; // 11
        let rp_cidx = slc(&mut b, &format!("v_rpci{l}"), &rp_a256, 0, 10)?;
        let rp_c16 = b.rom(&format!("v_rpcos{l}"), 16, &sin_data, &rp_cidx)?;
        let rp_s32 = b.sign_ext(&format!("v_rps32{l}"), &rp_s16, 32)?;
        let rp_c32 = b.sign_ext(&format!("v_rpc32{l}"), &rp_c16, 32)?;
        let rp_xc = b.mul(&format!("v_rpcx{l}"), &rp_xq, &rp_c32)?;
        let rp_ps = b.mul(&format!("v_rpps{l}"), &rp_p32, &rp_s32)?;
        let rp_rot_s = b.sub(&format!("v_rprs{l}"), &rp_xc, &rp_ps)?;
        let rp_rot_a = b.add(&format!("v_rpra{l}"), &rp_xc, &rp_ps)?;
        let rp_rot = b.mux(&format!("v_rprot{l}"), &rp_jodd, &rp_rot_a, &rp_rot_s)?;
        // `v_rprota` (not `v_rprot2`): with l >= 20 that would collide with
        // `v_rprot{20}` (both `v_rprot20`) on pipes of >= 21 lanes.
        let rp_rot2 = b.add(&format!("v_rprota{l}"), &rp_rot, &c8192_32)?;
        let rp_rsh = b.ashr(&format!("v_rprotl{l}"), &rp_rot2, &c14_8)?;
        let rp_rcl = clamp_signed(&mut b, &format!("v_rprotc{l}"), &rp_rsh, 8)?;
        let rp_in = b.lt_u(&format!("v_rpine{l}"), &j, &v_koff)?;
        y_rope.push(b.mux(&format!("v_rpy{l}"), &rp_in, &rp_rcl, &rp_xq)?);

        // RmsNorm/L2Norm P1: sq = x8^2 (masked lane x = -2^31 -> 0)
        let x8 = slc(&mut b, &format!("v_x8{l}"), &xm, 0, 8)?;
        let xq = b.sign_ext(&format!("v_xq{l}"), &x8, 32)?;
        let t200 = b.mul(&format!("v_sq{l}"), &xq, &xq)?;
        sq_l.push(t200);

        // Scale (C in place): y8 = clamp8(ashr(x8 · u, 7)) — the arithmetic
        // (toward -inf) shift, u = the latched scale factor (value u/128 in
        // [0, 2); fp::scale8).
        let su32 = b.zero_ext(&format!("v_suz{l}"), &v_su, 32)?;
        let sclp = b.mul(&format!("v_sclp{l}"), &xq, &su32)?;
        let sclsh = b.ashr(&format!("v_sclsh{l}"), &sclp, &c7_32)?;
        y_scale.push(clamp_signed(&mut b, &format!("v_sclc{l}"), &sclsh, 8)?);

        // Conv1D (C x -> C y; the K weight rows live in the A bank mirrored
        // on the src C bank, captured into v_wt by the V_WL preamble):
        // y8 = clamp8(Σ_t wv_t · xv_t), t = 0..3 — xv_0 the current x row,
        // xv_t (t >= 1) the t-th delay row (zero at launch = the zero
        // padding below row 0), wv_t the t-th weight tap. Masked lanes
        // (col >= n) and stale taps (t >= K) are zeroed, mirroring
        // fp::conv1d's padding and K bound.
        let mut cv_sum = z32;
        for t in 0..4u32 {
            let wt = sel_mux(
                &mut b,
                &format!("v_cwt{l}_{t}"),
                &vwt_bytes[t as usize],
                &js_a,
            )?;
            let wt32 = b.sign_ext(&format!("v_cwt32{l}_{t}"), &wt, 32)?;
            let xv = if t == 0 {
                xq
            } else {
                let dv = sel_mux(
                    &mut b,
                    &format!("v_cdvv{l}_{t}"),
                    &vd_words[(t - 1) as usize],
                    &js_c,
                )?;
                let dj = slc(&mut b, &format!("v_cdj{l}_{t}"), &dv, 0, 8)?;
                b.sign_ext(&format!("v_cdj32{l}_{t}"), &dj, 32)?
            };
            let ct = b.const_(&format!("v_ctk{l}_{t}"), Word::from_u64(u64::from(t), 3))?;
            let t_tkc = b.lt_u(&format!("v_ctkc{l}_{t}"), &ct, &v_sh3)?;
            let tap_on = b.and_(&format!("v_cto{l}_{t}"), &in_n, &t_tkc)?;
            let wv = b.mux(&format!("v_cwv{l}_{t}"), &tap_on, &wt32, &z32)?;
            let xvg = b.mux(&format!("v_cxv{l}_{t}"), &tap_on, &xv, &z32)?;
            let term = b.mul(&format!("v_cterm{l}_{t}"), &wv, &xvg)?;
            cv_sum = b.add(&format!("v_csv{l}_{t}"), &cv_sum, &term)?;
        }
        y_conv.push(clamp_signed(&mut b, &format!("v_cyc{l}"), &cv_sum, 8)?);

        // RmsNorm/L2Norm P2: y8 = clamp8(ashr(x8 * r, 20))
        let rmp = b.mul(&format!("v_rmp{l}"), &xq, &isres32)?;
        let rmsy = b.ashr(&format!("v_rmsh{l}"), &rmp, &c20)?;
        let t263 = clamp_signed(&mut b, &format!("v_rmcy{l}"), &rmsy, 8)?;
        y_rms.push(t263);

        // Softmax P2: idx = min((mx - x) >> shift, 255); e = EXP_LUT[idx]
        let t199 = b.sub(&format!("v_dx{l}"), &v_mx, &xm)?;
        let dsh = b.ashr(&format!("v_dsh{l}"), &t199, &v_sh)?;
        let t198 = b.lt_u(&format!("v_lt256{l}"), &dsh, &c256)?;
        // The LUT index is 8 bits (dsh < 256 or clamped to 255): do the
        // clamp mux at 8 bits instead of 32.
        let dsh8 = slc(&mut b, &format!("v_dsh8b{l}"), &dsh, 0, 8)?;
        let idx8 = b.mux(&format!("v_idxm{l}"), &t198, &dsh8, &c255_8)?;
        // 12 bits: EXP_LUT[0] = 2048 = 2^11 (an 11-bit mask would zero it).
        let ev = b.rom(&format!("v_exp{l}"), 12, &exp_data, &idx8)?;
        let t196 = b.zero_ext(&format!("v_e32{l}"), &ev, 32)?;
        e_l.push(t196);

        // Softmax P3: y8 = clamp8(((e * q33) >> 16 + 64) >> 7). `e` comes
        // from the recomputed lane datapath (a pure function of the held
        // row max, the loaded strip and the shift): in the legacy 3-pass op
        // it is bit-identical to the value P2 latched into v_out, and it is
        // what makes the wide APPLY mode enter P3 directly (no P2 pass).
        let e33 = b.zero_ext(&format!("v_e33{l}"), &e_l[l as usize], 33)?;
        let p33 = b.mul_u(&format!("v_p33{l}"), &e33, &q33)?;
        let t195 = slc(&mut b, &format!("v_p16{l}"), &p33, 16, 33)?;
        let p18 = b.zero_ext(&format!("v_p18{l}"), &t195, 18)?;
        let t194 = b.add(&format!("v_p3t{l}"), &p18, &c64_18)?;
        let p3s = b.shr(&format!("v_p3sh{l}"), &t194, &c7_18)?;
        let t261 = clamp_signed(&mut b, &format!("v_p3c{l}"), &p3s, 8)?;
        y_p3.push(t261);
    }

    // Row accumulators. Reset at launch only for legacy/RESET modes (the
    // wide ACCUM/ACCUM_SE/APPLY launches hold the row state across strips)
    // and on every row advance (legacy m > 1; wide rows are m = 1 uops).
    let t_vres1 = b.or_("v_vres1", &m0_now, &m_rst_now)?;
    let t_vres2 = b.and_("v_vres2", &vec_launch, &t_vres1)?;
    let v_vreset = b.or_("v_vres", &t_vres2, &row_bump)?;
    let ss_chunk = sum_tree(&mut b, "v_ssc", &sq_l)?;
    let mx_chunk = max_s_tree(&mut b, "v_mxc", &xm_l)?;
    let se_chunk = sum_tree(&mut b, "v_sec", &e_l)?;

    let ss_upd = b.and_("v_ssud", &st_p1, &op_rmsl_q)?;
    let ss_n1 = b.add_u("v_ssadd", &v_ss, &ss_chunk)?;
    // The max(ss, floor) clamp at the row end (floor = n for RmsNorm, 1 for
    // L2Norm) is legacy-only: the wide mode accumulates the raw sum across
    // strips and clamps in the COMPUTE divisor instead (the golden clamps
    // the full-row sum, not per strip).
    let t_ssa1 = b.and_("v_ssaend1", &ss_upd, &ch_last)?;
    let ss_at_end = b.and_("v_ssaend2", &t_ssa1, &m0_q)?;
    let t193 = b.lt_u("v_ssgt", &ss_floor, &ss_n1)?;
    let ss_n2 = b.mux("v_ssmax", &t193, &ss_n1, &ss_floor)?; // max(ss, floor) at the row end
    let t191 = b.mux("v_ss_n2", &ss_at_end, &ss_n2, &ss_n1)?;
    let t192 = b.mux("v_ss_n", &ss_upd, &t191, &v_ss)?;
    let t185r = b.mux("v_ss_nr", &v_vreset, &z32, &t192)?;
    b.reg_finish(h_vss, &t185r)?;
    let mx_upd = b.and_("v_mxud", &st_p1, &op_smx_q)?;
    let t188 = b.lt("v_mxg", &v_mx, &mx_chunk)?;
    let t189 = b.mux("v_mx_n2", &t188, &mx_chunk, &v_mx)?;
    let t190 = b.mux("v_mx_n", &mx_upd, &t189, &v_mx)?;
    let t184r = b.mux("v_mx_nr", &v_vreset, &neg32, &t190)?;
    b.reg_finish(h_vmx, &t184r)?;
    let se_upd = b.and_("v_seud", &st_p2, &op_smx_q)?;
    let t186 = b.add("v_seadd", &v_se, &se_chunk)?;
    let t187 = b.mux("v_se_n", &se_upd, &t186, &v_se)?;
    let t183r = b.mux("v_se_nr", &v_vreset, &z32, &t187)?;
    b.reg_finish(h_vse, &t183r)?;

    // ---- Flash Attention (doc §2.2/§5.1) ----
    //
    // The per-row state (m_i, l_i) lives in the `v_srf*` register file,
    // indexed by the latched row offset `v_roc`. The tile-major uop order
    // (all B_r rows of one KV tile back to back, then the next tile) is why
    // the index is per-row: a single (m_i, l_i) pair would mix rows.
    //
    // FlashSoftmax (one query row, one KV tile): P1 computes the tile max
    // and latches alpha = EXP_LUT[clamp((m_new − m_i) >> shift)] (the state
    // file is rewritten at P2, so P3's rescale uses the latched value); P2
    // writes the P8 weights to the dst A bank, updates l_i and rewrites the
    // state entry; P3 rescales the O_acc row on the opposite C bank.
    // FlashNormalize reads the state's l_i through the shared divider
    // (q33 = recip32(2^32, l_i)) and writes the normalized row to the o8 A
    // tenant at P3. The state-file read (state_m / state_l) lives above the
    // divider section (the FN divisor is built there).

    // The tile's new running max and rescale factor (shared across lanes).
    let fm_lt = b.lt("v_fm_lt", &state_m, &mx_chunk)?;
    let fm_new = b.mux("v_fm_new", &fm_lt, &mx_chunk, &state_m)?; // max(m_i, max_c S)
    // The 32-bit delta wraps for the first tile's i32::MIN m_i; the golden's
    // i64 delta clamps to EXP_LUT[255] = 0 the same way (fp::flash_alpha),
    // so the unsigned `< 256` clamp below is bit-identical in both cases.
    let fm_delta = b.sub("v_fm_dlt", &fm_new, &state_m)?;
    let fm_dsh = b.ashr("v_fm_dsh", &fm_delta, &v_sh)?;
    let fm_lt256 = b.lt_u("v_fm_lt2", &fm_dsh, &c256)?;
    let fm_dsh8 = slc(&mut b, "v_fm_d8", &fm_dsh, 0, 8)?;
    let fm_idx8 = b.mux("v_fm_ix8", &fm_lt256, &fm_dsh8, &c255_8)?;
    let fm_alpha = b.rom("v_fm_alp", 12, &exp_data, &fm_idx8)?; // alpha

    let c4_8 = b.const_("v_c4_8", Word::from_u64(4, 8))?;
    let c127_8 = b.const_("v_c127_8", Word::from_u64(127, 8))?;
    let c16_8 = b.const_("v_c16_8", Word::from_u64(16, 8))?;
    let c7_8 = b.const_("v_c7_8", Word::from_u64(7, 8))?;
    let c11_8 = b.const_("v_c11_8", Word::from_u64(11, 8))?;
    let c32_64 = b.const_("v_c32_64", Word::from_u64(32, 64))?;
    let c64_64 = b.const_("v_c64_64", Word::from_u64(64, 64))?;
    let v_sh8 = b.zero_ext("v_sh8z", &v_sh, 8)?;
    // Latch alpha at P1's final chunk (FS's single chunk): P2's l_i update
    // and P3's O_acc rescale both read the latched value.
    let alpha_en = b.and_("v_alen1", &st_p1, &op_fsmx_q)?;
    let alpha_en2 = b.and_("v_alen2", &alpha_en, &ch_last)?;
    let alpha_n = b.mux("v_al_n", &alpha_en2, &fm_alpha, &v_alpha)?;
    b.reg_finish(h_valpha, &alpha_n)?;

    // Second lane pass (after the tile max): the P8 block weights and the
    // FlashNormalize output. Both read the latched C row (`v_rc*`): the S
    // row during FlashSoftmax, the O_acc row during FlashNormalize.
    for l in 0..lanes {
        let lc = b.const_(&format!("v_2lc{l}"), Word::from_u64(u64::from(l), 16))?;
        let t205f = b.shl(&format!("v_2jsh{l}"), &v_ch, &c_log2l)?;
        let jf = b.or_(&format!("v_2j{l}"), &t205f, &lc)?;
        let js_cf = slc(&mut b, &format!("v_2jsc{l}"), &jf, 0, ab_cols)?;
        let xw = sel_mux(&mut b, &format!("v_2xw{l}"), &vrowc_words, &js_cf)?;
        let in_nf = b.lt_u(&format!("v_2inn{l}"), &jf, &v_n)?;

        // FlashSoftmax P2: P8 = min(EXP_LUT[clamp((m_new − S) >> shift, 0,
        // 255)] >> 4, 127); masked lanes contribute 0 to the row sum.
        let f_dx = b.sub(&format!("v_2fdx{l}"), &fm_new, &xw)?;
        let f_dsh = b.ashr(&format!("v_2fdsh{l}"), &f_dx, &v_sh)?;
        let f_lt = b.lt_u(&format!("v_2flt{l}"), &f_dsh, &c256)?;
        let f_dsh8 = slc(&mut b, &format!("v_2fd8{l}"), &f_dsh, 0, 8)?;
        let f_idx = b.mux(&format!("v_2fix{l}"), &f_lt, &f_dsh8, &c255_8)?;
        let f_e = b.rom(&format!("v_2fexp{l}"), 12, &exp_data, &f_idx)?;
        let f_e4 = b.shr(&format!("v_2fe4{l}"), &f_e, &c4_8)?; // 0..=128
        let f_e48 = slc(&mut b, &format!("v_2fe48{l}"), &f_e4, 0, 8)?;
        let f_gt = b.lt_u(&format!("v_2fgt{l}"), &c127_8, &f_e48)?; // == 128
        let f_p8 = b.mux(&format!("v_2fp8{l}"), &f_gt, &c127_8, &f_e48)?; // min(·,127)
        let f_p8z = b.zero_ext(&format!("v_2fp8z{l}"), &f_p8, 32)?;
        // FLAG_KV_MASK: a decode KV-bound column (jf >= pos_offset + m)
        // contributes 0 to the Flash row sum (its P8 weight is zeroed); the
        // tile max (mx_chunk, built from the masked xm) already ignores it.
        let kv_lt_f = b.lt_u(&format!("v_2kplt{l}"), &jf, &kv_bound)?;
        let kv_ge_f = b.not_(&format!("v_2kpg{l}"), &kv_lt_f)?;
        let kv_hit_f = b.and_(&format!("v_2kph{l}"), &kv_flag, &kv_ge_f)?;
        let kv_pass_f = b.not_(&format!("v_2kpv{l}"), &kv_hit_f)?;
        let in_kvf = b.and_(&format!("v_2ikv{l}"), &in_nf, &kv_pass_f)?;
        p8_32.push(b.mux(&format!("v_2fp8m{l}"), &in_kvf, &f_p8z, &z32)?);

        // FlashNormalize P3: y8 = clamp8(((sext64(O)·zext64(q33)) >> 16 +
        // 64) >> (7 + o_shift)) — the fast path's ScaleShift(o_shift) domain.
        let o64 = b.sign_ext(&format!("v_2fo64{l}"), &xw, 64)?;
        let q64 = b.zero_ext(&format!("v_2fq64{l}"), &q33, 64)?;
        let fprod = b.mul(&format!("v_2fp{l}"), &o64, &q64)?; // 64-bit signed
        let fsh16 = b.ashr(&format!("v_2fsh16{l}"), &fprod, &c16_8)?;
        let fad = b.add(&format!("v_2fad{l}"), &fsh16, &c64_64)?;
        let fn_sh = b.add_u(&format!("v_2fnsh{l}"), &v_sh8, &c7_8)?; // 7 + o_shift
        let frs = b.ashr(&format!("v_2frs{l}"), &fad, &fn_sh)?;
        y_fn.push(clamp_signed(&mut b, &format!("v_2fyc{l}"), &frs, 8)?);
    }
    let p8_sum = sum_tree(&mut b, "v_2psc", &p8_32)?; // Σ P8 (32-bit)

    // l_i' = ((l_i·alpha) >> 11) + Σ P8 (the 2^11 cancels EXP_LUT[0] = 2^11;
    // l_i < 2^18 and alpha <= 2^11, so the product fits 64 bits).
    let l64 = b.zero_ext("v_f_l64", &state_l, 64)?;
    let a64 = b.zero_ext("v_f_a64", &v_alpha, 64)?;
    let lprod = b.mul_u("v_f_lprod", &l64, &a64)?;
    let lsh = b.shr("v_f_lsh", &lprod, &c11_8)?;
    let p8_64 = b.zero_ext("v_f_p864", &p8_sum, 64)?;
    let lnew = b.add("v_f_lnew", &lsh, &p8_64)?;
    let lnew32 = slc(&mut b, "v_f_ln32", &lnew, 0, 32)?; // l_i'

    // The state entry write: FlashSoftmax P2's final chunk rewrites entry
    // [v_roc] with (m_new, l_i'); a FlashSoftmax RESET launch clears every
    // entry to (i32::MIN, 0).
    let fs_wr = b.and_("v_f_sw1", &st_p2, &op_fsmx_q)?;
    let fs_wr2 = b.and_("v_f_sw2", &fs_wr, &ch_last)?;
    let reset_fire = b.and_("v_f_rf1", &vec_launch, &m_rst_now)?;
    let reset_fire2 = b.and_("v_f_rf2", &reset_fire, &op_fsmx_now)?;
    let state_reset_src = b.const_("v_f_sreset", state_reset)?;
    let lhi = b.zero_ext("v_f_lhi", &lnew32, 64)?;
    let lhi_sh = b.shl("v_f_lhish", &lhi, &c32_64)?; // l_i' into bits [63:32]
    let mlo = b.zero_ext("v_f_mlo", &fm_new, 64)?; // m_i into bits [31:0]
    let write64 = b.or_("v_f_w64", &lhi_sh, &mlo)?;
    for s in 0..rows {
        let sel_r = onehot(&mut b, &format!("v_f_sel{s}"), &vroc_q, s)?;
        let wr_r = b.and_(&format!("v_f_wrr{s}"), &fs_wr2, &sel_r)?;
        let nxt = b.mux(
            &format!("v_f_nx{s}"),
            &wr_r,
            &write64,
            &stf_outs[s as usize],
        )?;
        let nxt2 = b.mux(
            &format!("v_f_nx2s{s}"),
            &reset_fire2,
            &state_reset_src,
            &nxt,
        )?;
        b.reg_finish(h_vstf[s as usize], &nxt2)?;
    }

    // ---- FSM next-state ----
    let c_idle = b.const_("v_ci", Word::from_u64(u64::from(V_IDLE), 4))?;
    let c_chunk = b.const_("v_cc", Word::from_u64(u64::from(V_CHUNK), 4))?;
    let c_p1 = b.const_("v_cp1", Word::from_u64(u64::from(V_P1), 4))?;
    let c_p2 = b.const_("v_cp2", Word::from_u64(u64::from(V_P2), 4))?;
    let c_div = b.const_("v_cd", Word::from_u64(u64::from(V_DIV), 4))?;
    let c_isq = b.const_("v_cs", Word::from_u64(u64::from(V_ISQ), 4))?;
    let c_p3 = b.const_("v_cp3", Word::from_u64(u64::from(V_P3), 4))?;
    let c_tl = b.const_("v_ct", Word::from_u64(u64::from(V_TL), 4))?;
    let c_te = b.const_("v_cte", Word::from_u64(u64::from(V_TE), 4))?;
    let c_wl = b.const_("v_cwl", Word::from_u64(u64::from(V_WL), 4))?;

    // Launch state: elementwise-ish ops (incl. SiLU and Extend) into CHUNK,
    // Transpose into TL, legacy RmsNorm/L2Norm/Softmax into P1; the wide-mode
    // flags select their entry instead (RESET stays idle, ACCUM/ACCUM_SE
    // enter pass 1/2, COMPUTE enters DIV, APPLY enters the scale/normalize
    // phase).
    let t268 = b.or_("v_toc1", &op_ss_now, &op_swi_now)?;
    let t269 = b.or_("v_toc2", &t268, &op_ext_now)?;
    let t269a = b.or_("v_toc3", &op_relu2_now, &op_rope_now)?;
    let t269b = b.or_("v_toc4", &t269a, &op_add_now)?;
    let t269c = b.or_("v_toc5", &t269, &op_silu_now)?;
    // Sub and Scale are element-wise (CHUNK-complete), like Add/SiLU.
    let t269d = b.or_("v_toc6", &op_sub_now, &op_scale_now)?;
    let t269e = b.or_("v_toc7", &t269b, &t269d)?;
    let to_chunk = b.or_("v_toc", &t269c, &t269e)?;
    let t184 = b.mux("v_nx1c", &to_chunk, &c_chunk, &c_p1)?;
    let t185 = b.mux("v_nx1b", &op_tr_now, &c_tl, &t184)?;
    let apply_entry = b.mux("v_nx1d", &op_rmsl_now, &c_p2, &c_p3)?;
    let e1 = b.mux("v_nx1e", &m_rst_now, &c_idle, &t185)?;
    let e2 = b.mux("v_nx1f", &m_apply_now, &apply_entry, &e1)?;
    let e3 = b.mux("v_nx1g", &m_accse_now, &c_p2, &e2)?;
    let e4 = b.mux("v_nx1h", &m_acc_now, &c_p1, &e3)?;
    // FlashNormalize launches straight into the divider (the state's l_i is
    // the divisor); FlashSoftmax takes the default P1 entry below.
    let comp_or_fn = b.or_("v_nx1i2", &m_comp_now, &op_fn_now)?;
    let entry = b.mux("v_nx1i", &comp_or_fn, &c_div, &e4)?;
    // Conv1D launches into the V_WL weight-load preamble (K cycles), not
    // directly into CHUNK.
    let entry_c = b.mux("v_nx1j", &op_conv_now, &c_wl, &entry)?;
    let nxt_idle = b.mux("v_nx1", &vec_launch, &entry_c, &c_idle)?;
    let t183 = b.mux("v_nx2b", &row_last, &c_idle, &c_chunk)?;
    let nxt_chunk = b.mux("v_nx2", &ch_last, &t183, &c_chunk)?;
    // P1: legacy continues into DIV (Rms/L2) / P2 (Smax) at the final chunk;
    // a wide ACCUM pass is done there (the next strip uop follows).
    let t182 = b.mux("v_nx3b", &op_rmsl_q, &c_div, &c_p2)?;
    let p1_done = b.mux("v_nx3c", &m0_q, &t182, &c_idle)?;
    let nxt_p1 = b.mux("v_nx3", &ch_last, &p1_done, &c_p1)?;
    // P2: legacy Rms applies (row advance or done), legacy Smax to DIV; a
    // wide APPLY (Rms scale) / ACCUM_SE (Smax exp-sum) is done at the
    // final chunk.
    let t181 = b.mux("v_nx4b", &row_last, &c_idle, &c_p1)?;
    // FlashSoftmax skips the divider: P2 (P8 + state) runs straight into P3
    // (the O_acc rescale on the opposite C bank).
    let t181x2 = b.mux("v_nx4c2", &op_fsmx_q, &c_p3, &c_div)?;
    let t181x = b.mux("v_nx4c", &op_rmsl_q, &t181, &t181x2)?;
    let p2_done = b.mux("v_nx4d", &m0_q, &t181x, &c_idle)?;
    let nxt_p2 = b.mux("v_nx5", &ch_last, &p2_done, &c_p2)?;
    // DIV: RmsNorm/L2Norm then isqrt. Softmax: legacy straight to P3
    // (normalize + store — the dead isqrt pass is gone); the wide COMPUTE
    // mode is done here (its APPLY uop runs P3 separately). FlashNormalize
    // also runs straight to P3 (the normalize write).
    let smx_div_next = b.mux("v_nx7c", &m0_q, &c_p3, &c_idle)?;
    let t180d2 = b.mux("v_nx7b2", &op_fn_q, &c_p3, &c_isq)?;
    let t180d = b.mux("v_nx7b", &op_smx_q, &smx_div_next, &t180d2)?;
    let nxt_div = b.mux("v_nx7", &div_done, &t180d, &c_div)?;
    // After ISQ the legacy RmsNorm/L2Norm row applies (P2) — only
    // RmsNorm/L2Norm reach ISQ; the wide COMPUTE mode is done here (its
    // APPLY uops run P2 separately, using the held isqrt result).
    let isq_next = b.mux("v_nx8b", &m0_q, &c_p2, &c_idle)?;
    let nxt_isq = b.mux("v_nx8", &isq_done, &isq_next, &c_isq)?;
    let t179 = b.mux("v_nx9b", &row_last, &c_idle, &c_p1)?;
    let nxt_p3 = b.mux("v_nx9", &ch_last, &t179, &c_p3)?;
    let t178 = b.mux("v_nx10b", &row_last, &c_idle, &c_tl)?;
    let nxt_te = b.mux("v_nx10", &te_last, &t178, &c_te)?;
    // V_WL: the Conv1D preamble steps the tap counter every cycle and
    // enters V_CHUNK after the K-th (final) weight row.
    let nxt_wl = b.mux("v_nxwl", &wl_last, &c_chunk, &c_wl)?;
    let t171 = b.mux("v_nx18", &st_chunk, &nxt_chunk, &nxt_idle)?;
    let t172 = b.mux("v_nx17", &st_p1, &nxt_p1, &t171)?;
    let t173 = b.mux("v_nx16", &st_p2, &nxt_p2, &t172)?;
    let t174 = b.mux("v_nx15", &st_div, &nxt_div, &t173)?;
    let t175 = b.mux("v_nx14", &st_isq, &nxt_isq, &t174)?;
    let t176 = b.mux("v_nx13", &st_p3, &nxt_p3, &t175)?;
    let t176b = b.mux("v_nx12b", &st_wl, &nxt_wl, &t176)?;
    let t177 = b.mux("v_nx12", &st_tl, &c_te, &t176b)?;
    let v_state_n = b.mux("v_nx11", &st_te, &nxt_te, &t177)?;
    b.reg_finish(h_vstate, &v_state_n)?;
    // Shape counters restart at 0 on every launch. v_row is not
    // self-cleaning (the final row leaves it at m-1), so a second vector
    // uop on the same sim would otherwise start at the stale row. The row
    // latches already read row 0 at launch (vec_craddr/vec_araddr mux),
    // so this only fixes the counter.
    let v_row_n2 = b.mux("v_row_nl", &vec_launch, &z16c, &v_row_n)?;
    let v_ch_n2 = b.mux("v_ch_nl", &vec_launch, &z16c, &v_ch_n3)?;
    let v_te_n2 = b.mux("v_te_nl", &vec_launch, &z16c, &v_te_n)?;
    b.reg_finish(h_vrow, &v_row_n2)?;
    b.reg_finish(h_vch, &v_ch_n2)?;
    b.reg_finish(h_vte, &v_te_n2)?;

    // ---- bank-facing enables ----
    let t169 = b.not_("v_nottr", &op_tr_now)?;
    let t170 = b.or_("v_cap1", &vec_launch, &row_bump)?;
    let cap_nt = b.and_("v_capnt", &t170, &t169)?;
    let vrowc_en = b.or_("v_rcen", &cap_nt, &st_tl)?;
    let vec_crd = b.and_("v_crd", &vrowc_en, &src_is_c)?;
    let t168 = b.mux("v_craddr16b", &op_tr_now, &v_row, &rowp1)?;
    // C row offset (tenant co-location): the C read/write base is
    // `row + vroc_q`; at launch the first row addressed is the offset itself.
    let t168o = b.add_u("v_craddr16o", &t168, &roc_now)?;
    let vec_craddr16 = b.mux("v_craddr16", &vec_launch, &roc_now, &t168o)?;
    let vec_craddr = addr_w(&mut b, "v_craddr", &vec_craddr16, ab_c)?;
    let op_swi_in = onehot(&mut b, "v_swiin", &vec_op, OP_SWI)?;
    let op_ext_in = onehot(&mut b, "v_exin", &vec_op, OP_EXT)?;
    let op_rope_in = onehot(&mut b, "v_rpoin", &vec_op, OP_ROPE)?;
    let op_add_in = onehot(&mut b, "v_addin", &vec_op, OP_ADD)?;
    let op_sub_in = onehot(&mut b, "v_subin", &vec_op, OP_SUB)?;
    let op_conv_in = onehot(&mut b, "v_cvin", &vec_op, OP_CONV)?;
    let t165 = b.and_("v_aread3", &row_bump, &op_swi_q)?;
    let t166 = b.and_("v_aread2", &vec_launch, &op_swi_in)?;
    let t167 = b.and_("v_aread1", &t166, &dst_is_a)?;
    let t165b = b.and_("v_aread4", &row_bump, &op_ext_q)?;
    let t166b = b.and_("v_aread5", &vec_launch, &op_ext_in)?;
    let t167b = b.or_("v_aread6", &t166b, &t165b)?;
    // RoPE (in place) and Add (two A banks) read at launch and on every
    // row advance, like SwiGLU; each bank reads its own tenant row offset
    // whenever vec_a_rd is high (the row latches select each bank's comb
    // read).
    let t165r = b.and_("v_aread8", &row_bump, &op_rope_q)?;
    let t165a = b.and_("v_aread9", &row_bump, &op_add_q)?;
    let t165s = b.and_("v_aread23", &row_bump, &op_sub_q)?;
    let t166r = b.and_("v_aread10", &vec_launch, &op_rope_in)?;
    let t166a = b.and_("v_aread11", &vec_launch, &op_add_in)?;
    let t166s = b.and_("v_aread24", &vec_launch, &op_sub_in)?;
    let t167r = b.and_("v_aread12", &t166r, &dst_is_a)?;
    let t167a = b.and_("v_aread13", &t166a, &dst_is_a)?;
    let t167s = b.and_("v_aread25", &t166s, &dst_is_a)?;
    // Conv1D's V_WL preamble: the A read stays enabled for the K weight
    // rows (launch reads tap 0, then every V_WL cycle).
    let t165c = b.and_("v_aread19", &st_wl, &op_conv_q)?;
    let t166c = b.and_("v_aread20", &vec_launch, &op_conv_in)?;
    let t167c = b.or_("v_aread21", &t166c, &t165c)?;
    let t168c = b.or_("v_aread14", &t165, &t165r)?;
    let t168d = b.or_("v_aread15", &t168c, &t165a)?;
    let t168db = b.or_("v_aread26", &t168d, &t165s)?;
    let t168e = b.or_("v_aread16", &t168db, &t167b)?;
    let t168f = b.or_("v_aread22", &t168e, &t167c)?;
    let t169r = b.or_("v_aread17", &t167, &t167r)?;
    let t169a = b.or_("v_aread18", &t169r, &t167a)?;
    let t169ab = b.or_("v_aread27", &t169a, &t167s)?;
    let vec_a_rd = b.or_("v_aread", &t169ab, &t168f)?;
    // A row offset (tenant co-location): the 0-based A row (`t164`) plus a
    // per-bank base — each A bank's read address and the A write address get
    // the bank's tenant offset in the bank loop below.
    let t164 = b.mux("v_araddr16", &vec_launch, &z16c, &rowp1)?;
    // Conv1D's weight rows address the tap index `v_ch` (0..K-1), not the
    // row counter (t164 is 0 at launch; it would drift to rowp1 in the
    // later V_WL cycles).
    let t_var0 = b.mux("v_var0", &op_conv_q, &v_ch, &t164)?;
    let vawrow16 = b.add_u("v_awrow16", &v_row, &roa_now)?;
    let t159 = b.and_("v_aw3", &ch_last, &dst_is_a)?;
    let t160 = b.and_("v_aw2", &st_p3, &op_smx_q)?;
    let t161 = b.or_("v_aw1c", &op_ss_q, &op_swi_q)?;
    // RoPE, Add and Sub write their A dst at the final chunk, like SS/SwiGLU.
    let t161r = b.or_("v_aw1c2", &op_rope_q, &op_add_q)?;
    let t161s = b.or_("v_aw1c4", &t161r, &op_sub_q)?;
    let t161x = b.or_("v_aw1c3", &t161, &t161s)?;
    let t162 = b.and_("v_aw1b", &st_chunk, &t161x)?;
    // FlashSoftmax writes its P8 row at P2; FlashNormalize writes the
    // normalized row at P3 (both into their A dst tenant).
    let t160f2 = b.and_("v_aw2f2", &st_p2, &op_fsmx_q)?;
    let t160f3 = b.and_("v_aw2f3", &st_p3, &op_fn_q)?;
    let t160fo = b.or_("v_aw2fo", &t160f2, &t160f3)?;
    let t163 = b.or_("v_aw1", &t162, &t160)?;
    let t163b = b.or_("v_aw1b2", &t163, &t160fo)?;
    let v_awrite = b.and_("v_awrite", &t163b, &t159)?;
    let t155 = b.and_("v_cw3", &ch_last, &dst_is_c)?;
    let t156 = b.and_("v_cw2", &st_p2, &op_rmsl_q)?;
    let t157 = b.and_("v_cw1b", &st_chunk, &op_silu_q)?;
    let t157b = b.and_("v_cw1c", &st_chunk, &op_ext_q)?;
    // Relu2 writes its C dst in place at the final chunk, like SiLU/Extend.
    // Scale (in place) and Conv1D (out C bank) do the same.
    let t157r = b.and_("v_cw1e", &st_chunk, &op_relu2_q)?;
    let t157s = b.and_("v_cw1g", &st_chunk, &op_scale_q)?;
    let t157c = b.and_("v_cw1h", &st_chunk, &op_conv_q)?;
    let t158 = b.or_("v_cw1", &t157, &t156)?;
    let t158b = b.or_("v_cw1d", &t158, &t157b)?;
    let t158r = b.or_("v_cw1f", &t158b, &t157r)?;
    let t158s = b.or_("v_cw1i", &t158r, &t157s)?;
    let t158c = b.or_("v_cw1j", &t158s, &t157c)?;
    let v_cwrite = b.and_("v_cwrite", &t158c, &t155)?;
    let te_we = b.and_("v_tewe", &st_te, &dst_is_c)?;

    // Output row (v_out) next state + the transposed write data
    let mut vout_n: Vec<Src> = Vec::with_capacity(cols as usize);
    for s in 0..cols {
        let lane_s = (s % lanes) as usize;
        let t154 = b.const_(
            &format!("v_osc{s}"),
            Word::from_u64(u64::from(s >> log2l), 16),
        )?;
        let sel_s = b.eq(&format!("v_ose{s}"), &v_ch, &t154)?;
        let t_y1b = b.mux(
            &format!("v_o1b{s}"),
            &op_silu_q,
            &y_silu[lane_s],
            &y_ss[lane_s],
        )?;
        let t_y1w = b.mux(&format!("v_o1w{s}"), &op_swi_q, &y_swi[lane_s], &t_y1b)?;
        let y1_s = b.mux(&format!("v_o1{s}"), &op_ext_q, &y_ext[lane_s], &t_y1w)?;
        let y1_r = b.mux(&format!("v_o1r{s}"), &op_relu2_q, &y_relu2[lane_s], &y1_s)?;
        let y1_ad = b.mux(&format!("v_o1ad{s}"), &op_add_q, &y_add[lane_s], &y1_r)?;
        let y1_sb = b.mux(&format!("v_o1sb{s}"), &op_sub_q, &y_sub[lane_s], &y1_ad)?;
        let y1_rp = b.mux(&format!("v_o1rp{s}"), &op_rope_q, &y_rope[lane_s], &y1_sb)?;
        // Scale and Conv1D complete in CHUNK, like Relu2/Add/RoPE.
        let y1_sc = b.mux(&format!("v_o1sc{s}"), &op_scale_q, &y_scale[lane_s], &y1_rp)?;
        let y1_cv = b.mux(&format!("v_o1cv{s}"), &op_conv_q, &y_conv[lane_s], &y1_sc)?;
        // FlashSoftmax P2: the P8 block weights are the P2 output (the A dst
        // write takes their low byte).
        let y2_p8 = b.mux(
            &format!("v_o2p8{s}"),
            &op_fsmx_q,
            &p8_32[lane_s],
            &e_l[lane_s],
        )?;
        let y2_s = b.mux(&format!("v_o2{s}"), &op_rmsl_q, &y_rms[lane_s], &y2_p8)?;
        let t153 = b.mux(
            &format!("v_o1s{s}"),
            &sel_s,
            &y1_cv,
            &vout_words[s as usize],
        )?;
        let n1 = b.mux(
            &format!("v_on1{s}"),
            &st_chunk,
            &t153,
            &vout_words[s as usize],
        )?;
        let t152 = b.mux(&format!("v_o2s{s}"), &sel_s, &y2_s, &vout_words[s as usize])?;
        let n2 = b.mux(&format!("v_on2{s}"), &st_p2, &t152, &n1)?;
        let t151z = b.zero_ext(&format!("v_p3z{s}"), &y_p3[lane_s], 32)?;
        // FlashNormalize P3: the normalized row (y_fn, a 64-bit clamped
        // Int8) is the P3 output — the low 32 bits carry the sign-extended
        // value (|y| <= 127) and the o8 A dst write takes its low byte.
        let y_fn32 = slc(&mut b, &format!("v_fnz{s}"), &y_fn[lane_s], 0, 32)?;
        let t151y = b.mux(&format!("v_p3y{s}"), &op_fn_q, &y_fn32, &t151z)?;
        let t151 = b.mux(
            &format!("v_o3s{s}"),
            &sel_s,
            &t151y,
            &vout_words[s as usize],
        )?;
        let n3 = b.mux(&format!("v_on3{s}"), &st_p3, &t151, &n2)?;
        vout_n.push(n3);
        b.reg_finish(h_vout[s as usize], &n3)?;
    }
    let t150 = slc(&mut b, "v_tejs", &v_te, 0, ab_cols)?;
    let te_data = sel_mux(&mut b, "v_ted", &vrowc_words, &t150)?;

    // busy + bank mask (registered outputs)
    //
    // The (busy, mask) pair must be *atomic* at the register boundary: the
    // sequencer's bank-conflict check samples both in the same cycle, and
    // with a 2-cycle uop rhythm its first WAIT on the uop after a launch
    // lands exactly one edge after the launch edge. A mask derived one
    // stage behind busy (or a busy one stage behind the state) leaves a
    // cycle in which the unit is busy but its mask is empty (or vice
    // versa), so a conflicting uop would launch into the unit's banks.
    // Both are therefore latched at the launch edge itself: busy from the
    // launch pulse, mask from the launch-time input fields (the latched
    // copies settle at this same edge).
    let v_exit_idle = b.eq("v_exit_idle", &v_state_n, &c_idle)?;
    let h_vb = b.reg_new("vec_busy_q", Word::from_u64(0, 1), None)?;
    let vb0 = h_vb.out();
    let vb_keep = b.not_("v_nxi", &v_exit_idle)?;
    let vb_hold = b.and_("v_bh", &vb0, &vb_keep)?;
    let vec_busy_n = b.or_("v_busy_n", &vec_launch, &vb_hold)?;
    let vec_busy_f = b.reg_finish(h_vb, &vec_busy_n)?;
    b.drive_output(o_vec_busy, &vec_busy_f)?;
    let vec_busy_c = b.not_("v_busy", &st_vidle)?;
    // Banks touched = dst OR src (a bank that is both, like an in-place C op,
    // is one bit, not two). An AND would leave the mask empty for every
    // dst!=src op and blind the sequencer's bank-conflict check to the vec
    // pipe (e.g. an A-store into the SwiGLU's A bank would launch mid-write,
    // and the A SRAM raddr priority `vec_a_rd > a_store` would then feed the
    // store the pipe's prefetch rows).
    // Conv1D touches a third bank: the A bank mirrored on the src C bank
    // (C0 -> A0, C1 -> A1) holds the K weight rows (V_WL reads it; the
    // `vec_a_rd > a_store` raddr priority would otherwise feed a
    // concurrently launched A-store the pipe's weight rows).
    let src_bit = slc(&mut b, "v_mk_sb", &src_now, 0, 1)?;
    let t_sbk0 = onehot(&mut b, "v_mksb0", &src_bit, 0)?;
    let t_sbk1 = onehot(&mut b, "v_mksb1", &src_bit, 1)?;
    let cv_a0 = b.and_("v_mkcva0", &op_conv_q, &t_sbk0)?;
    let cv_a1 = b.and_("v_mkcva1", &op_conv_q, &t_sbk1)?;
    // FlashSoftmax occupies the score bank's OPPOSITE C bank too: the P3
    // O_acc rescale writes it (xb = !src: src C1 -> xb C0, src C0 -> xb C1).
    let fs_xb0 = b.and_("v_mkfsx0", &op_fsmx_q, &t_sbk1)?;
    let fs_xb1 = b.and_("v_mkfsx1", &op_fsmx_q, &t_sbk0)?;
    let mut mask_bits: Vec<Src> = Vec::with_capacity(6);
    for i in 0..6u32 {
        let md = onehot(&mut b, &format!("v_mkd{i}"), &dst_now, i)?;
        let ms = onehot(&mut b, &format!("v_mks{i}"), &src_now, i)?;
        let t149 = b.or_(&format!("v_mk{i}"), &md, &ms)?;
        let t149c = match i {
            2 => b.or_(&format!("v_mkc{i}"), &t149, &cv_a0)?,
            3 => b.or_(&format!("v_mkc{i}"), &t149, &cv_a1)?,
            4 => b.or_(&format!("v_mkc{i}"), &t149, &fs_xb0)?,
            5 => b.or_(&format!("v_mkc{i}"), &t149, &fs_xb1)?,
            _ => t149,
        };
        mask_bits.push(t149c);
    }
    let mask_c = concat(&mut b, "v_mk_all", &mask_bits, 1)?;
    // Launch-load value: the input fields (dst_now/src_now are the inputs
    // during the launch cycle, latched copies from the next).
    let src_bit_in = slc(&mut b, "v_mk_sbi", &vec_src, 0, 1)?;
    let t_sbk0i = onehot(&mut b, "v_mksbi0", &src_bit_in, 0)?;
    let t_sbk1i = onehot(&mut b, "v_mksbi1", &src_bit_in, 1)?;
    let cv_a0_in = b.and_("v_mkcvai0", &op_conv_now, &t_sbk0i)?;
    let cv_a1_in = b.and_("v_mkcvai1", &op_conv_now, &t_sbk1i)?;
    let fs_xb0_in = b.and_("v_mkfsxi0", &op_fsmx_now, &t_sbk1i)?;
    let fs_xb1_in = b.and_("v_mkfsxi1", &op_fsmx_now, &t_sbk0i)?;
    let mut mask_in_bits: Vec<Src> = Vec::with_capacity(6);
    for i in 0..6u32 {
        let md = onehot(&mut b, &format!("v_mkdi{i}"), &vec_dst, i)?;
        let ms = onehot(&mut b, &format!("v_mkis{i}"), &vec_src, i)?;
        let t148 = b.or_(&format!("v_mki{i}"), &md, &ms)?;
        let t148c = match i {
            2 => b.or_(&format!("v_mkci{i}"), &t148, &cv_a0_in)?,
            3 => b.or_(&format!("v_mkci{i}"), &t148, &cv_a1_in)?,
            4 => b.or_(&format!("v_mkci{i}"), &t148, &fs_xb0_in)?,
            5 => b.or_(&format!("v_mkci{i}"), &t148, &fs_xb1_in)?,
            _ => t148,
        };
        mask_in_bits.push(t148c);
    }
    let mask_in_c = concat(&mut b, "v_mk_all_in", &mask_in_bits, 1)?;
    let vm_hold = b.mux("v_mkh", &vec_busy_c, &mask_c, &mask0_6)?;
    let mask_n = b.mux("v_mkn", &vec_launch, &mask_in_c, &vm_hold)?;
    let vec_mask_f = b.reg("vec_mask_q", &mask_n, Word::from_u64(0, 6), None)?;
    b.drive_output(o_vec_mask, &vec_mask_f)?;

    let t129 = onehot(&mut b, "abk0", &bank_q, 0)?;
    // bank-pair activity (b = bank_q: A{b}, W{b}, C{b})
    let arr_a0 = b.and_("arr_a0", &a_busy, &t129)?;
    let t128 = onehot(&mut b, "abk1", &bank_q, 1)?;
    let arr_a1 = b.and_("arr_a1", &a_busy, &t128)?;
    let t127 = onehot(&mut b, "wbk0", &bank_q, 0)?;
    let arr_w0 = b.and_("arr_w0", &a_busy, &t127)?;
    let t126 = onehot(&mut b, "wbk1", &bank_q, 1)?;
    let arr_w1 = b.and_("arr_w1", &a_busy, &t126)?;
    let t125 = onehot(&mut b, "cbk0", &bank_q, 0)?;
    let arr_c0 = b.and_("arr_c0", &a_busy, &t125)?;
    let t124 = onehot(&mut b, "cbk1", &bank_q, 1)?;
    let arr_c1 = b.and_("arr_c1", &a_busy, &t124)?;

    // =====================================================================
    // DMA FSM (off-chip engine; the bank side is wired with the banks)
    // =====================================================================
    // Shape encoding: dma_rows = row count, dma_cols = columns per row,
    // ext_addr = off-chip base (4-byte aligned; a W load's packed stream is
    // byte-granular and may be unaligned). A/W loads consume a
    // byte-per-element stream from the bus-wide shift register (issue a
    // fresh beat when one byte is left and more remains; the 1-cycle read
    // latency is the `rwait` stall): an A load streams 1 byte per element,
    // a W load streams `dma_pack`-mode packed bytes (1 Int8 / 2 Int4 /
    // 4 Ternary elements per byte; the row is `ceil(cols / elems_per_byte)`
    // bytes and the unpacker sign-extends each element to the array's
    // weight width into the beat buffer). The C load streams the same way
    // but 4 bytes per 32-bit word column (dma_cols is the word count),
    // gathering the stream into words in `d_cword` and writing them to the
    // C bank as they complete. The C store reads C rows combinationally and
    // writes off-chip chunks of bus/32 words. The A store mirrors it: each
    // A row (the full `rows`-byte row, regardless of dma_cols) streams out
    // over `chm_a = ceil(rows*8/bus)` chunks.
    let h_drun = b.reg_new("d_run", Word::from_u64(0, 1), None)?;
    let h_drow = b.reg_new("d_row", Word::from_u64(0, 16), None)?;
    let h_dcol = b.reg_new("d_col", Word::from_u64(0, 16), None)?;
    let h_drem = b.reg_new("d_rem", Word::from_u64(0, 32), None)?;
    let h_dbc = b.reg_new("d_bcnt", Word::from_u64(0, 7), None)?;
    let h_dsh = b.reg_new("d_shift", Word::from_u64(0, bus), None)?;
    let h_dad = b.reg_new("d_addr", Word::from_u64(0, 32), None)?;
    let h_dch = b.reg_new("d_chunk", Word::from_u64(0, 7), None)?;
    let h_rwait = b.reg_new("d_rwait", Word::from_u64(0, 1), None)?;
    let h_bfull = b.reg_new("d_bfull", Word::from_u64(0, 1), None)?;
    let h_wrow = b.reg_new("d_wrow", Word::from_u64(0, 16), None)?;
    let h_beat = b.reg_new("d_beat", Word::from_u64(0, cols * 8), None)?;
    // C-load word accumulator (shifts in one byte per consumed stream byte).
    let h_cword = b.reg_new("d_cword", Word::from_u64(0, 32), None)?;
    let h_rv = b.reg_new("d_req_valid", Word::from_u64(0, 1), None)?;
    let h_ra = b.reg_new("d_req_addr", Word::from_u64(0, 32), None)?;
    let h_rw = b.reg_new("d_req_we", Word::from_u64(0, 1), None)?;
    let h_rd = b.reg_new("d_req_data", Word::from_u64(0, bus), None)?;
    let h_rbe = b.reg_new("d_req_be", Word::from_u64(0, bus / 8), None)?;

    let drun0 = h_drun.out();
    let d_idle = onehot(&mut b, "dst", &drun0, 0)?;
    let dma_launch = b.and_("dma_launch", &d_idle, &dma_go)?;

    let d_bank_q = b.reg("d_bank", &dma_bank, Word::from_u64(0, 3), Some(&dma_launch))?;
    let d_op_q = b.reg("d_op", &dma_op, Word::from_u64(0, 1), Some(&dma_launch))?;
    let d_rows_q = b.reg(
        "d_rows",
        &dma_rows,
        Word::from_u64(0, 16),
        Some(&dma_launch),
    )?;
    let d_cols_q = b.reg(
        "d_cols",
        &dma_cols,
        Word::from_u64(0, 16),
        Some(&dma_launch),
    )?;
    // Strided transfer parameters: the off-chip base and the row pitch
    // (bytes). Latched at launch; used to address sub-rows of a wider region.
    let d_ext_q = b.reg("d_ext", &dma_ext, Word::from_u64(0, 32), Some(&dma_launch))?;
    let d_stride_q = b.reg(
        "d_stride",
        &dma_stride,
        Word::from_u64(0, 16),
        Some(&dma_launch),
    )?;
    // W-load source packing mode (flags[1:0]): latched at launch.
    let d_pack_q = b.reg("d_pack", &dma_pack, Word::from_u64(0, 2), Some(&dma_launch))?;
    // Tenant row offset (co-location; doc §5.2): the bank-side row base.
    // Latched at launch; applied to the SRAM addresses, not the off-chip
    // stream index (see `d_row`'s next-state note).
    let d_rowoff_q = b.reg(
        "d_rowoff",
        &dma_rowoff,
        Word::from_u64(0, 16),
        Some(&dma_launch),
    )?;

    let d_is_w0 = onehot(&mut b, "db0", &d_bank_q, 0)?;
    let d_is_w1 = onehot(&mut b, "db1", &d_bank_q, 1)?;
    let d_is_a0 = onehot(&mut b, "db2", &d_bank_q, 2)?;
    let d_is_a1 = onehot(&mut b, "db3", &d_bank_q, 3)?;
    let d_is_c0 = onehot(&mut b, "db4", &d_bank_q, 4)?;
    let d_is_c1 = onehot(&mut b, "db5", &d_bank_q, 5)?;
    let d_is_w = b.or_("d_is_w", &d_is_w0, &d_is_w1)?;
    let d_is_a = b.or_("d_is_a", &d_is_a0, &d_is_a1)?;
    let d_is_c = b.or_("d_is_c", &d_is_c0, &d_is_c1)?;
    // `dma_op` (0 = load, 1 = store) selects each bank's direction: an A
    // bank with op 1 is an A-store (full row-width A -> offchip), op 0 an
    // A-load; a C bank with op 1 is a C-store (row -> offchip words), op 0
    // a C-load (offchip 4-byte stream -> C words).
    let not_op_store = b.not_("d_notst", &d_op_q)?;
    let d_is_a_load = b.and_("d_is_aload", &d_is_a, &not_op_store)?;
    let d_is_a_store = b.and_("d_is_astore", &d_is_a, &d_op_q)?;
    let d_is_c_load = b.and_("d_is_cload", &d_is_c, &not_op_store)?;
    let d_is_c_store = b.and_("d_is_cstore", &d_is_c, &d_op_q)?;
    let t_dil1 = b.or_("d_is_ld", &d_is_w, &d_is_a_load)?;
    let d_is_load = b.or_("d_is_load", &t_dil1, &d_is_c_load)?;

    // ---- W-load source packing (dma_pack; the uop's flags[1:0]) ----
    // Mode 0 = Int8/raw bytes (1 element/byte), 1 = Int4 packed (2/byte),
    // 2 = Ternary packed (4/byte): elements per byte E = 1 << ebit. The
    // unpacker places element (k mod E) of the incoming byte (k >> ebit)
    // into beat slot k, sign-extended to 8 bits; mode 0 degenerates to the
    // legacy one-byte-per-column merge. (Only W loads consume the mode —
    // the scheduler enforces flags = 0 on every other DMA.)
    let d_pk1 = onehot(&mut b, "dpk1", &d_pack_q, 1)?;
    let d_pk2 = onehot(&mut b, "dpk2", &d_pack_q, 2)?;
    // ebit = 0 / 1 / 2 for the modes 0 / 1 / 2 (mode 2 maps to 2).
    let dpk_two2 = b.const_("dpk_two2", Word::from_u64(2, 2))?;
    let d_ebit = b.mux("d_ebit", &d_pk2, &dpk_two2, &d_pack_q)?;
    // E - 1 (0 / 1 / 3): the ceiling-divide addend of ceil(cols / E).
    let dpk_three2 = b.const_("dpk_three2", Word::from_u64(3, 2))?;
    let d_em1 = b.mux("d_em1", &d_pk2, &dpk_three2, &d_pack_q)?;

    let dcol0 = h_dcol.out();
    let drem0 = h_drem.out();
    let dbc0 = h_dbc.out();
    let rwait0 = h_rwait.out();
    let bfull0 = h_bfull.out();
    let dsh0 = h_dsh.out();
    let dad0 = h_dad.out();
    let dch0 = h_dch.out();
    let drow0 = h_drow.out();
    // Bank-side row: the 0-based transfer row plus the tenant offset. This
    // is the address that goes to the SRAMs (load writes / store reads).
    let d_brow = b.add_u("d_brow", &drow0, &d_rowoff_q)?;

    let load_active = b.and_("load_active", &drun0, &d_is_load)?;
    // Strided per-row load: each row is `d_cols_q` bytes at off-chip offset
    // `d_row * d_stride_q` from the base. A row is fetched as beat-aligned
    // chunks; a beat may over-read past the row end and the extra bytes are
    // discarded at the row boundary (the `d_bcnt` flush below), so a beat
    // boundary can fall mid-row without corrupting the next row.
    let row_valid = b.lt_u("row_valid", &drow0, &d_rows_q)?;
    let bc_one = b.eq("bc_one", &dbc0, &one7)?;
    let bc_zero = b.eq("bc_zero", &dbc0, &z7)?;
    let not_rwait = b.not_("ie2n", &rwait0)?;
    // Per-row byte length: a W load streams `ceil(d_cols_q / E)` packed
    // bytes (E = elements per byte from the packing mode); an A load
    // streams `d_cols_q` bytes; a C-load streams 4 bytes per 32-bit word
    // column (`d_cols_q` words). 17 bits hold the x4 (the runtime width
    // never exceeds the slice depth).
    let cl_dcol17 = b.zero_ext("cl_dcol17", &dcol0, 17)?;
    let cl_cols17 = b.zero_ext("cl_cols17", &d_cols_q, 17)?;
    let cl_two17 = b.const_("cl_two17", Word::from_u64(2, 17))?;
    let cl_cols_x4 = b.shl("cl_cols_x4", &cl_cols17, &cl_two17)?;
    // W-load packed row bytes: (cols + E - 1) >> ebit.
    let cl_eb17 = b.zero_ext("dpk_eb17", &d_ebit, 17)?;
    let cl_em117 = b.zero_ext("dpk_em117", &d_em1, 17)?;
    let cl_cols_pe = b.add_u("dpk_colpe", &cl_cols17, &cl_em117)?;
    let cl_row_w17 = b.shr("dpk_roww17", &cl_cols_pe, &cl_eb17)?;
    let cl_row_wa = b.mux("cl_row_wa", &d_is_w, &cl_row_w17, &cl_cols17)?;
    let cl_row_len = b.mux("cl_row_len", &d_is_c_load, &cl_cols_x4, &cl_row_wa)?;
    let cl_one17 = b.const_("cl_one17", Word::from_u64(1, 17))?;
    let col_inc_c17 = b.add_u("d_col_inc_c17", &cl_dcol17, &cl_one17)?;
    // In-row next beat: the shift register is about to run empty and more
    // bytes remain in the current row (the issue and that byte's consume
    // happen on the same cycle, as before).
    let more_in_row = b.lt_u("more_in_row", &col_inc_c17, &cl_row_len)?;
    let t122 = b.and_("ie2", &load_active, &not_rwait)?;
    let t120 = b.and_("ie3", &bc_one, &more_in_row)?;
    let need_next = b.and_("need_next", &t122, &t120)?;
    // Row first beat: the row just started (column counter at 0) and the
    // shift register is empty; `d_addr` was preloaded with the row's first
    // beat address by the launch (row 0) or the previous row's boundary.
    let col_zero = b.eq("col_zero", &dcol0, &z16)?;
    let t126 = b.and_("nf2", &col_zero, &bc_zero)?;
    let t127 = b.and_("nf3", &t126, &row_valid)?;
    let need_first = b.and_("need_first", &t122, &t127)?;
    let load_issue = b.or_("load_issue", &need_first, &need_next)?;
    // Consume is bounded by the per-row column counter (and the global byte
    // count as a net), so over-read bytes are never consumed.
    let t115 = b.lt_u("ce5", &cl_dcol17, &cl_row_len)?;
    let t116 = b.lt_u("ce4", &z7, &dbc0)?;
    let t117 = b.and_("ce3", &t116, &t115)?;
    let t119 = b.and_("ce2", &load_active, &not_rwait)?;
    let consume_en = b.and_("consume_en", &t119, &t117)?;

    let byte0 = slc(&mut b, "sh_byte", &dsh0, 0, 8)?;
    let shift8 = b.const_("sh8", Word::from_u64(8, 8))?;
    let shift_dec = b.shr("d_shift_dec", &dsh0, &shift8)?;

    // C-load word gathering: each consumed byte shifts into the accumulator's
    // top byte (right shift, new byte at bits [31:24]); after 4 bytes the
    // register holds the little-endian word (stream byte 0 in the low byte),
    // matching the C store's word->bytes layout. The word is complete when
    // the byte index is 3 mod 4. Rows start and end at word boundaries
    // (4 bytes per column), so the accumulator needs no re-alignment between
    // rows (stale low bytes are shifted out before a word is used).
    let cl_cwsh = b.shr("cl_cwsh", &h_cword.out(), &shift8)?;
    let cl_cwm = merge_byte_at(&mut b, "cl_cwm", &cl_cwsh, &byte0, 3, 32)?;
    let cl_byte = b.and_("cl_byte", &consume_en, &d_is_c_load)?;
    let cl_cwn = b.mux("cl_cwn", &cl_byte, &cl_cwm, &h_cword.out())?;
    let _cl_cword = b.reg_finish(h_cword, &cl_cwn)?;
    let cl_two16 = b.const_("cl_two16", Word::from_u64(2, 16))?;
    let cl_dcolw = b.shr("cl_dcolw", &dcol0, &cl_two16)?; // word index dcol >> 2
    let cl_l2 = slc(&mut b, "cl_l2", &dcol0, 0, 2)?;
    let cl_three2 = b.const_("cl_three2", Word::from_u64(3, 2))?;
    let cl_w3 = b.eq("cl_w3", &cl_l2, &cl_three2)?;
    let c_word_en = b.and_("c_word_en", &cl_byte, &cl_w3)?;

    // counters
    let col_inc = b.add_u("d_col_inc", &dcol0, &one16)?;
    let col_last = b.eq("col_last", &col_inc_c17, &cl_row_len)?;
    let col_nxt = b.mux("d_col_n", &consume_en, &col_inc, &dcol0)?;
    let t114 = b.and_("cw", &consume_en, &col_last)?;
    let col_nxt2 = b.mux("d_col_n2", &t114, &z16, &col_nxt)?;
    let col_nxt3 = b.mux("d_col_n3", &dma_launch, &z16, &col_nxt2)?;
    b.reg_finish(h_dcol, &col_nxt3)?;

    let row_inc = b.add_u("d_row_inc", &drow0, &one16)?;
    // Width-limited strided stores: the per-row chunk count depends on the
    // runtime width `d_cols_q` (C store: words, `wpc` per chunk; A store:
    // bytes, `bbytes` per chunk). Both divisors are powers of two, so the
    // ceiling divide is a shift. A bank-wide store (d_cols_q = row width)
    // recovers the bank-wide chunk count (`chm` / `chm_a`).
    let lg_wpc = b.const_(
        "lg_wpc",
        Word::from_u64(u64::from(u32::trailing_zeros(wpc)), 8),
    )?;
    let lg_bb = b.const_(
        "lg_bb",
        Word::from_u64(u64::from(u32::trailing_zeros(bbytes)), 8),
    )?;
    let wpc_m1c = b.const_("wpcm1c", Word::from_u64(u64::from(wpc - 1), 16))?;
    let bb_m1c = b.const_("bbm1c", Word::from_u64(u64::from(bbytes - 1), 16))?;
    let c_cols_p = b.add_u("c_cols_p", &d_cols_q, &wpc_m1c)?;
    let chm_c = b.shr("chm_c", &c_cols_p, &lg_wpc)?; // ceil(d_cols_q / wpc)
    let a_cols_p = b.add_u("a_cols_p", &d_cols_q, &bb_m1c)?;
    let chm_ac = b.shr("chm_ac", &a_cols_p, &lg_bb)?; // ceil(d_cols_q / bbytes)
    let chm_c_m1 = b.sub_u("chm_cm1", &chm_c, &one16)?;
    let chm_ac_m1 = b.sub_u("chm_acm1", &chm_ac, &one16)?;
    let dch16 = b.zero_ext("dch16", &dch0, 16)?;
    let chunk_last = b.eq("chunk_last", &dch16, &chm_c_m1)?;
    let chunk_last_a = b.eq("chunk_last_a", &dch16, &chm_ac_m1)?;
    let store_active = b.and_("store_active", &drun0, &d_is_c_store)?;
    let a_store_active = b.and_("a_store_act", &drun0, &d_is_a_store)?;
    let t110 = b.and_("rn4", &store_active, &chunk_last)?;
    let t110a = b.and_("rn4a", &a_store_active, &chunk_last_a)?;
    let t111 = b.and_("rn3", &consume_en, &col_last)?;
    let t112 = b.or_("rn2", &t111, &t110)?;
    let t112a = b.or_("rn2a", &t112, &t110a)?;
    let row_nxt = b.mux("d_row_n", &t112a, &row_inc, &drow0)?;
    // `d_row` stays the 0-based *off-chip transfer* row index: the off-chip
    // address is `d_ext + d_row * stride` and `row_valid` is `d_row < d_rows`.
    // The tenant row offset is applied only to the SRAM bank addresses
    // (`d_brow = d_row + d_rowoff_q`, computed at the bank loops below), so a
    // transfer of `d_rows` rows lands at bank rows `[off, off+d_rows)`.
    let row_nxt2 = b.mux("d_row_n2", &dma_launch, &z16, &row_nxt)?;
    let _d_row = b.reg_finish(h_drow, &row_nxt2)?;

    // chunk counter (C store: `chm` offchip chunks per row; A store: `chm_a`)
    let ch_inc = b.add_u("d_ch_inc", &dch0, &one7)?;
    let t109 = b.mux("d_ch_n2", &chunk_last, &z7, &ch_inc)?;
    let t109a = b.mux("d_ch_n2a", &chunk_last_a, &z7, &ch_inc)?;
    let t109b = b.mux("d_ch_n2b", &a_store_active, &t109a, &t109)?;
    let store_any = b.or_("store_any", &store_active, &a_store_active)?;
    let ch_nxt = b.mux("d_ch_n", &store_any, &t109b, &z7)?;
    b.reg_finish(h_dch, &ch_nxt)?;

    let t108 = b.const_("one32", Word::from_u64(1, 32))?;
    let rem_dec = b.sub_u("d_rem_dec", &drem0, &t108)?;
    let rem_nxt = b.mux("d_rem_n", &consume_en, &rem_dec, &drem0)?;
    // Launch latches the remainder from the *input* ports: the latched
    // d_rows_q/d_cols_q only settle at this very edge.
    let in_rows32 = b.zero_ext("d_ir32", &dma_rows, 32)?;
    let in_cols32 = b.zero_ext("d_ic32", &dma_cols, 32)?;
    // C loads move 4 bytes per word column. The latched bank/op only settle
    // at the launch edge, so the launch-time classification uses the input
    // ports (as does the pointer preload below).
    let cl_opl_in = b.eq("d_opl_in", &dma_op, &z1)?;
    let cl_icb4 = onehot(&mut b, "d_icb4", &dma_bank, 4)?;
    let cl_icb5 = onehot(&mut b, "d_icb5", &dma_bank, 5)?;
    let cl_icb_in = b.or_("d_icb_in", &cl_icb4, &cl_icb5)?;
    let cl_icl_in = b.and_("d_icl_in", &cl_icb_in, &cl_opl_in)?;
    // W-load classification at launch (the latched bank/op only settle at
    // this very edge, so the input ports classify, as above).
    let cl_iwb0 = onehot(&mut b, "d_iwb0", &dma_bank, 0)?;
    let cl_iwb1 = onehot(&mut b, "d_iwb1", &dma_bank, 1)?;
    let cl_iwb_in = b.or_("d_iwb_in", &cl_iwb0, &cl_iwb1)?;
    let cl_iwl_in = b.and_("d_iwl_in", &cl_iwb_in, &cl_opl_in)?;
    // Multiply by 4 = shift by 2 bits.
    let cl_two32 = b.const_("d_two32", Word::from_u64(2, 32))?;
    let in_cols4 = b.shl("d_ic4x", &in_cols32, &cl_two32)?;
    // A W load's row is `ceil(dma_cols / E)` packed bytes (the input-port
    // packing mode: `d_pack_q` settles at this very edge).
    let ipk2 = onehot(&mut b, "ipk2", &dma_pack, 2)?;
    let ipk_two2 = b.const_("ipk_two2", Word::from_u64(2, 2))?;
    let i_ebit = b.mux("i_ebit", &ipk2, &ipk_two2, &dma_pack)?;
    let ipk_three2 = b.const_("ipk_three2", Word::from_u64(3, 2))?;
    let i_em1 = b.mux("i_em1", &ipk2, &ipk_three2, &dma_pack)?;
    let i_eb32 = b.zero_ext("i_eb32", &i_ebit, 32)?;
    let i_em132 = b.zero_ext("i_em132", &i_em1, 32)?;
    let in_cols_pe = b.add_u("d_icpe", &in_cols32, &i_em132)?;
    let in_row_w32 = b.shr("d_icrw", &in_cols_pe, &i_eb32)?;
    let rem_unit_a = b.mux("d_remu", &cl_iwl_in, &in_row_w32, &in_cols32)?;
    let rem_unit = b.mux("d_remu2", &cl_icl_in, &in_cols4, &rem_unit_a)?;
    let rem_tot = b.mul_u("d_rem_tot", &in_rows32, &rem_unit)?;
    let rem_nxt2 = b.mux("d_rem_n2", &dma_launch, &rem_tot, &rem_nxt)?;
    b.reg_finish(h_drem, &rem_nxt2)?;

    let bcnt_dec = b.sub_u("d_bcnt_dec", &dbc0, &one7)?;
    let t106 = b.mux("d_shift_n2", &consume_en, &shift_dec, &dsh0)?;
    let t107 = b.and_("refill", &load_active, &rwait0)?;
    let shift_nxt = b.mux("d_shift_n", &t107, &dma_rdata, &t106)?;
    b.reg_finish(h_dsh, &shift_nxt)?;
    let t104 = b.mux("d_bcnt_n2", &consume_en, &bcnt_dec, &dbc0)?;
    let t105 = b.and_("refill2", &load_active, &rwait0)?;
    let bcnt_nxt = b.mux("d_bcnt_n", &t105, &bbytes7, &t104)?;
    // Row boundary: the row's data is complete; discard any over-read bytes
    // left in the shift register (a beat may extend past the row end).
    let row_adv = b.and_("row_adv", &consume_en, &col_last)?;
    let bcnt_nxtf = b.mux("d_bcnt_nf", &row_adv, &z7, &bcnt_nxt)?;
    let bcnt_nxt2 = b.mux("d_bcnt_n3", &dma_launch, &z7, &bcnt_nxtf)?;
    b.reg_finish(h_dbc, &bcnt_nxt2)?;

    // W-load beat buffer: the consumed byte `dcol` carries E = 1 << ebit
    // packed elements (1 Int8 / 2 Int4 / 4 Ternary); beat slot k takes
    // element (k mod E) of byte (k >> ebit), sign-extended to 8 bits. In
    // mode 0 this degenerates to the legacy one-byte-per-column merge at
    // slot dcol. The trailing sub-byte padding elements of a ragged row
    // (slots >= d_cols_q) land in slices whose W write-enable is gated
    // off, and the beat's stale tail is never fed.
    let t102 = b.and_("bfken", &consume_en, &d_is_w)?;
    let mut beat_nxt = h_beat.out();
    for k in 0..cols {
        // The byte that carries slot k: k >> ebit (a constant per mode).
        let kx0 = b.const_(&format!("bix0_{k}"), Word::from_u64(k as u64, 16))?;
        let kx1 = b.const_(&format!("bix1_{k}"), Word::from_u64((k / 2) as u64, 16))?;
        let kx2 = b.const_(&format!("bix2_{k}"), Word::from_u64((k / 4) as u64, 16))?;
        let kxm = b.mux(&format!("bixm_{k}"), &d_pk1, &kx1, &kx0)?;
        let kx = b.mux(&format!("bixs_{k}"), &d_pk2, &kx2, &kxm)?;
        let slot_act = b.eq(&format!("bsa_{k}"), &dcol0, &kx)?;
        // Element (k mod E) of the incoming byte, sign-extended to 8 bits:
        // mode 0 = the whole byte; mode 1 = the nibble (k & 1); mode 2 =
        // the crumb (k & 3). The 2-bit crumb sign-extends as two's
        // complement (0b00 -> 0x00, 0b01 -> 0x01, 0b11 -> 0xFF); the
        // undefined 0b10 code never occurs (the packer zero-fills).
        let p1 = (k % 2) * 4;
        let nib = b.slice(&format!("bnib_{k}"), &byte0, p1, p1 + 4)?;
        let v1 = b.sign_ext(&format!("bvs_{k}"), &nib, 8)?;
        let p2 = (k % 4) * 2;
        let crumb = b.slice(&format!("bcr_{k}"), &byte0, p2, p2 + 2)?;
        let v2 = b.sign_ext(&format!("bvt_{k}"), &crumb, 8)?;
        let vm = b.mux(&format!("bvm_{k}"), &d_pk1, &v1, &byte0)?;
        let v = b.mux(&format!("bvf_{k}"), &d_pk2, &v2, &vm)?;
        let fk = b.and_(&format!("bfk_{k}"), &t102, &slot_act)?;
        let merged = merge_byte_at(&mut b, &format!("bmg_{k}"), &beat_nxt, &v, k, cols * 8)?;
        beat_nxt = b.mux(&format!("bxm_{k}"), &fk, &merged, &beat_nxt)?;
    }
    let t99 = b.const_("beat_z", Word::from_u64(0, cols * 8))?;
    let beat_nxt2 = b.mux("beat_n2", &dma_launch, &t99, &beat_nxt)?;
    let d_beat = b.reg_finish(h_beat, &beat_nxt2)?;

    // The row's last byte: a W load's packed row is
    // ceil(d_cols_q / E) bytes (mode 0: d_cols_q - 1, unchanged).
    let dpk_eb16 = b.zero_ext("dpk_eb16", &d_ebit, 16)?;
    let dpk_em116 = b.zero_ext("dpk_em116", &d_em1, 16)?;
    let cols_pe16 = b.add_u("dpk_colpe16", &d_cols_q, &dpk_em116)?;
    let row_w16 = b.shr("dpk_roww16", &cols_pe16, &dpk_eb16)?;
    let t96 = b.sub_u("cols_m1", &row_w16, &one16)?;
    let t97 = b.eq("bfl3", &dcol0, &t96)?;
    let t98 = b.and_("bfl2", &consume_en, &d_is_w)?;
    // beat complete -> one parallel W write the next cycle
    let beat_fill_last = b.and_("beat_fill_last", &t98, &t97)?;
    let w_write_en = b.and_("w_write_en", &bfull0, &d_is_w)?;
    // W write row: the bank-side row (`d_brow = d_row + d_rowoff_q`), so a
    // W-load lands at the tenant's bank rows, not row 0.
    let wrow_nxt = b.mux("d_wrow_n", &beat_fill_last, &d_brow, &h_wrow.out())?;
    let w_row = b.reg_finish(h_wrow, &wrow_nxt)?;
    let t94 = b.not_("bfull_nn", &w_write_en)?;
    let t95 = b.and_("bfull_hold", &bfull0, &t94)?;
    let bfull_nxt = b.or_("bfull_nxt", &beat_fill_last, &t95)?;
    let bfull_nxt2 = b.mux("bfull_n2", &dma_launch, &z1, &bfull_nxt)?;
    let _bfull = b.reg_finish(h_bfull, &bfull_nxt2)?;

    // done
    let rem_zero = b.eq("rem_zero", &drem0, &z32)?;
    let t92 = b.not_("da2n", &rwait0)?;
    let t93 = b.and_("da2", &rem_zero, &t92)?;
    let done_a = b.and_("done_a", &load_active, &t93)?;
    let t91 = b.not_("dw2", &bfull0)?;
    let done_w = b.and_("done_w", &done_a, &t91)?;
    let t90 = b.sub_u("rows_m1", &d_rows_q, &one16)?;
    let last_row = b.eq("last_row", &drow0, &t90)?;
    let t89 = b.and_("dc2", &last_row, &chunk_last)?;
    let done_c = b.and_("done_c", &store_active, &t89)?;
    let t89a = b.and_("da2s", &last_row, &chunk_last_a)?;
    let done_a_store = b.and_("done_astore", &a_store_active, &t89a)?;
    let t88 = b.mux("d_done2", &d_is_w, &done_w, &done_a)?;
    let t88a = b.mux("d_done2a", &d_is_a_store, &done_a_store, &t88)?;
    let done = b.mux("d_done", &d_is_c_store, &done_c, &t88a)?;
    let t86 = b.not_("d_not_done", &done)?;
    let t87 = b.and_("d_run_hold", &drun0, &t86)?;
    let run_nxt = b.or_("d_run_n2", &dma_launch, &t87)?;
    let d_run = b.reg_finish(h_drun, &run_nxt)?;

    // request registers (data finished after the C banks exist). At launch
    // the addresses come from the *input* ports (the latched copies only
    // settle at this edge): a load issues beat 0 now, so the pointer starts
    // one beat ahead; a store's first request is the next cycle, so the
    // pointer starts at the base.
    let bus_bytes32 = b.const_("bus_bytes", Word::from_u64(u64::from(bbytes), 32))?;
    let addr_inc = b.add_u("d_addr_inc", &dad0, &bus_bytes32)?;
    let t85 = b.const_("one1b", Word::from_u64(1, 1))?;
    let op_store_in = b.eq("op_store_in", &dma_op, &t85)?;
    // Strided row addressing: the off-chip sub-row pitch is `base + row*stride`
    // (stride in bytes). A stride of 0 selects the natural contiguous layout:
    // for loads the raw row width (d_cols_q bytes); for stores the beat-aligned
    // row width (the store writes full zero-padded beats: chm * bbytes, where
    // chm is the runtime chunk count). A nonzero stride strides a wider region.
    let bb16 = b.const_("bb16", Word::from_u64(u64::from(bbytes), 16))?;
    let c_beat = b.mul_u("d_cbeat", &chm_c, &bb16)?; // chm_c * bbytes (bytes)
    let a_beat = b.mul_u("d_abeat", &chm_ac, &bb16)?; // chm_ac * bbytes (bytes)
    let store_beat_stride = b.mux("d_sbs", &d_is_c_store, &c_beat, &a_beat)?;
    let is_store_path = b.or_("d_isst", &d_is_c_store, &d_is_a_store)?;
    let stride_zero = b.eq("d_strz", &d_stride_q, &z16)?;
    // A C-load strides 4 bytes per word column; A/W loads stream bytes.
    let cl_cols4 = b.shl("d_cols4", &d_cols_q, &cl_two16)?;
    let load_stride = b.mux("d_lstride", &d_is_c_load, &cl_cols4, &d_cols_q)?;
    let stride_contig = b.mux("d_sc", &is_store_path, &store_beat_stride, &load_stride)?;
    let stride_eff = b.mux("d_se", &stride_zero, &stride_contig, &d_stride_q)?;
    let stride32 = b.zero_ext("d_str32", &stride_eff, 32)?;
    let drow32 = b.zero_ext("d_row32", &drow0, 32)?;
    let row_off = b.mul_u("d_row_off", &drow32, &stride32)?;
    let row_first_addr = b.add_u("d_row_first", &d_ext_q, &row_off)?;
    let one32c = b.const_("one32c", Word::from_u64(1, 32))?;
    let row_inc32 = b.add_u("d_row_inc32", &drow32, &one32c)?;
    let next_row_off = b.mul_u("d_next_row_off", &row_inc32, &stride32)?;
    let next_row_addr = b.add_u("d_next_row_addr", &d_ext_q, &next_row_off)?;
    // Load issue address: the row's first beat (need_first) or the running
    // in-row pointer (need_next); the next pointer is always issue + beat.
    let load_issue_addr = b.mux("d_liaddr", &need_first, &row_first_addr, &dad0)?;
    let load_addr_inc = b.add_u("d_liaddr_inc", &load_issue_addr, &bus_bytes32)?;
    // Store row-last: the current chunk ends the row, so the next chunk is the
    // next row's first chunk (base + (row+1)*stride).
    let srl_c = b.and_("srl_c", &store_active, &chunk_last)?;
    let srl_a = b.and_("srl_a", &a_store_active, &chunk_last_a)?;
    let store_row_last = b.or_("store_row_last", &srl_c, &srl_a)?;
    let store_addr_inc = b.mux("d_sai", &store_row_last, &next_row_addr, &addr_inc)?;
    let req_issue = b.or_("req_issue", &load_issue, &store_any)?;
    let t84 = b.add_u("d_launch_addr_l", &dma_ext, &bus_bytes32)?;
    let launch_addr = b.mux("d_launch_addr", &op_store_in, &dma_ext, &t84)?;
    // d_req_addr: the address of the beat/chunk driven this cycle.
    let issue_addr = b.mux("d_issue_addr", &load_issue, &load_issue_addr, &dad0)?;
    let t83 = b.mux("d_ra_n2", &req_issue, &issue_addr, &h_ra.out())?;
    let ra_nxt = b.mux("d_ra_n", &dma_launch, &dma_ext, &t83)?;
    let req_addr = b.reg_finish(h_ra, &ra_nxt)?;
    // d_addr: the pointer to the next beat/chunk to issue.
    let addr_inc_sel = b.mux("d_ains", &load_issue, &load_addr_inc, &store_addr_inc)?;
    let t82 = b.mux("d_addr_n2", &req_issue, &addr_inc_sel, &dad0)?;
    let addr_nxt = b.mux("d_addr_n", &dma_launch, &launch_addr, &t82)?;
    b.reg_finish(h_dad, &addr_nxt)?;
    let t78 = b.const_("one1d", Word::from_u64(1, 1))?;
    let t79 = b.mux("d_rv_n2", &req_issue, &t78, &z1)?;
    let t80 = b.const_("one1c", Word::from_u64(1, 1))?;
    let t81 = b.mux("d_rv_l", &op_store_in, &z1, &t80)?;
    let rv_nxt = b.mux("d_rv_n", &dma_launch, &t81, &t79)?;
    let req_valid = b.reg_finish(h_rv, &rv_nxt)?;
    let t75 = b.const_("one1e", Word::from_u64(1, 1))?;
    let t76 = b.mux("d_rw_n3", &store_any, &t75, &h_rw.out())?;
    let t77 = b.mux("d_rw_n2", &load_issue, &z1, &t76)?;
    let rw_nxt = b.mux("d_rw_n", &dma_launch, &op_store_in, &t77)?;
    let req_we = b.reg_finish(h_rw, &rw_nxt)?;
    // Read-outstanding flag: set when a load issues a beat (launch or mid-
    // stream), cleared when the beat lands in the shift register. Issue and
    // refill are mutually exclusive (issue requires !rwait, refill rwait).
    let one1 = b.const_("one1", Word::from_u64(1, 1))?;
    let refill = b.and_("rwait_refill", &load_active, &rwait0)?;
    let rwait_n1 = b.mux("d_rwait_n1", &load_issue, &one1, &rwait0)?;
    let rwait_n2 = b.mux("d_rwait_n2", &refill, &z1, &rwait_n1)?;
    let launch_rwait = b.mux("d_rwait_l", &op_store_in, &z1, &one1)?;
    let rwait_nxt = b.mux("d_rwait_n", &dma_launch, &launch_rwait, &rwait_n2)?;
    let _rwait = b.reg_finish(h_rwait, &rwait_nxt)?;

    // =====================================================================
    // Feed addresses (combinational SRAM reads)
    // =====================================================================
    // Transposed A storage: element (i, j) in A slice j, row i. Slice k is
    // read at row (c - k) during the stream; row i then collects the slice
    // with k == c - i (a per-row over-slices mux).
    let mut a_feed_addr = Vec::with_capacity(rows as usize);
    let mut a_live = Vec::with_capacity(rows as usize);
    for k in 0..rows {
        let ck = b.const_(&format!("akc{k}"), Word::from_u64(k as u64, 17))?;
        let neg = b.const_(
            &format!("akn{k}"),
            Word::from_u64(((1u32 << 17) - k) as u64, 17),
        )?;
        let dk = b.add_u(&format!("akd{k}"), &a_c, &neg)?; // c - k (17b)
        // c >= k is trivially true for k == 0 (a_c < 0 is constant-false
        // unsigned); skip the compare to keep the RTL lint-clean.
        let c_ge = if k == 0 {
            one1
        } else {
            let t74 = b.lt_u(&format!("akl{k}"), &a_c, &ck)?;
            b.not_(&format!("akg{k}"), &t74)?
        };
        // The slice's value A[c-k][k] feeds row (c-k); it is valid only for
        // in-tile rows (c-k < m_t) and in-tile k (k < k_t). The per-PE
        // window [i+jp, i+jp+k_t) then falls out of the PE pass-throughs.
        let k_lt_kt = b.lt_u(&format!("akk{k}"), &ck, &kt17)?;
        let dk_lt_mt = b.lt_u(&format!("akm{k}"), &dk, &mt17)?;
        let d_lt_kt = b.and_(&format!("akr{k}"), &k_lt_kt, &dk_lt_mt)?;
        let live = b.and_(&format!("akv{k}"), &c_ge, &d_lt_kt)?;
        let t72 = b.const_(&format!("akz{k}"), Word::from_u64(0, ab_a))?;
        let t73 = slc(&mut b, &format!("aks{k}"), &dk, 0, ab_a)?;
        let raddr = b.mux(&format!("aka{k}"), &live, &t73, &t72)?;
        a_feed_addr.push(raddr);
        a_live.push(live);
    }
    // col_map[s] = the physical column that computes logical column s, i.e.
    // the position the B feed for slice s must be timed for. Derived from
    // colinv (the unique jp with colinv[jp] == s): identity for a healthy
    // column, the assigned spare for a harvested one. The drain and the B
    // feed must agree on this, or a spare column's B stream lands on the
    // wrong systolic diagonal (misaligned with its A stream).
    let mut colmap17: Vec<Src> = Vec::with_capacity(cols as usize);
    for s in 0..cols {
        let cs = b.const_(&format!("cmcs{s}"), Word::from_u64(s as u64, cbw))?;
        let mut m = cs;
        for jp in 0..pcols {
            let cj = slc(
                &mut b,
                &format!("cmc{s}_{jp}"),
                &colinv,
                jp * cbw,
                (jp + 1) * cbw,
            )?;
            let eq = b.eq(&format!("cmq{s}_{jp}"), &cj, &cs)?;
            let cjpos = b.const_(&format!("cmj{s}_{jp}"), Word::from_u64(jp as u64, cbw))?;
            m = b.mux(&format!("cmx{s}_{jp}"), &eq, &cjpos, &m)?;
        }
        colmap17.push(b.zero_ext(&format!("cmz{s}"), &m, 17)?);
    }

    // W feed: b(k, s) in slice s (logical column s), read at address
    // c - col_map[s] and live over c in [col_map[s], col_map[s]+k_t). The
    // stream is timed for the PHYSICAL position (so a spare column's B stream
    // aligns with its A stream); the data is still the logical slice.
    let z_abw = b.const_("z_abw", Word::from_u64(0, ab_w))?;
    let mut w_feed_addr = Vec::with_capacity(pcols as usize);
    for jp in 0..pcols {
        if jp < cols {
            let pos = &colmap17[jp as usize];
            let dk = b.sub_u(&format!("wkd{jp}"), &a_c, pos)?;
            let t71 = b.lt_u(&format!("wkl{jp}"), &a_c, pos)?;
            let c_ge = b.not_(&format!("wkg{jp}"), &t71)?;
            let d_lt_kt = b.lt_u(&format!("wkr{jp}"), &dk, &kt17)?;
            let live = b.and_(&format!("wkv{jp}"), &c_ge, &d_lt_kt)?;
            let t70 = slc(&mut b, &format!("wks{jp}"), &dk, 0, ab_w)?;
            let raddr = b.mux(&format!("wka{jp}"), &live, &t70, &z_abw)?;
            w_feed_addr.push(raddr);
        } else {
            let t69 = b.const_(&format!("wkz{jp}"), Word::from_u64(0, ab_w))?;
            w_feed_addr.push(t69);
        }
    }

    // =====================================================================
    // A banks (transposed Int8; DMA writes, feed reads)
    // =====================================================================
    let mut a_sram: Vec<Vec<SramHandle>> = Vec::with_capacity(2);
    let mut a_wen: Vec<Vec<Src>> = Vec::with_capacity(2);
    let mut a_mb_en: Vec<Vec<Src>> = Vec::with_capacity(2);
    for bb in 0..2u32 {
        let mut bank_s = Vec::with_capacity(rows as usize);
        let mut bank_wen = Vec::with_capacity(rows as usize);
        let mut bank_mb = Vec::with_capacity(rows as usize);
        let bank_match = onehot(&mut b, &format!("damatch{bb}"), &d_bank_q, 2 + bb)?;
        let vec_match = onehot(&mut b, &format!("vama{bb}"), &v_cbb, bb)?;
        // Per-bank vec read row offset (tenant co-location): the dst A bank
        // reads at `t164 + v_roa`; the other bank (the src tenant for Add /
        // the Extend source) at `t164 + v_roas`. When the vec dst is a C
        // bank neither bank is the dst, so both take the src offset (the
        // non-src bank's read data is ignored).
        let t_vda = onehot(&mut b, &format!("vardst{bb}"), &dst_abit, bb)?;
        let t_vdsg = b.and_(&format!("vardstg{bb}"), &dst_is_a, &t_vda)?;
        // Conv1D: dst is a C bank, so both A banks take the src offset — the
        // weight tenant's row base in the mirrored bank (the non-mirrored
        // bank's read data is ignored).
        let t_vro = b.mux(&format!("varoff{bb}"), &t_vdsg, &roa_now, &roas_now)?;
        let t_var = b.add_u(&format!("varaddr{bb}"), &t_var0, &t_vro)?;
        let varr_w = addr_w(&mut b, &format!("varrw{bb}"), &t_var, ab_a)?;
        for k in 0..rows {
            let t66 = onehot(&mut b, &format!("awc{bb}_{k}"), &dcol0, k)?;
            let t67 = b.and_(&format!("awenc{bb}_{k}"), &bank_match, &t66)?;
            let t68 = b.and_(&format!("awenb{bb}_{k}"), &consume_en, &d_is_a)?;
            let wen_dma = b.and_(&format!("awen{bb}_{k}"), &t68, &t67)?;
            // vec pipe A write (ScaleShift/Softmax/SwiGLU dst): outreg byte
            let k16 = b.const_(&format!("vk16{bb}_{k}"), Word::from_u64(u64::from(k), 16))?;
            let t147 = b.lt_u(&format!("vawenk{bb}_{k}"), &k16, &v_n)?;
            let t148 = b.and_(&format!("vawenb{bb}_{k}"), &v_awrite, &vec_match)?;
            let v_awen = b.and_(&format!("vawen{bb}_{k}"), &t148, &t147)?;
            let wen = b.or_(&format!("awenx{bb}_{k}"), &wen_dma, &v_awen)?;
            // DMA A write/read at the bank-side row (`d_brow = d_row +
            // d_rowoff_q`); the vec A write at the dst tenant's offset
            // (`vawrow16 = v_row + v_roa`).
            let waddr_dma = addr_w(&mut b, &format!("awad{bb}_{k}"), &d_brow, ab_a)?;
            let waddr_v = addr_w(&mut b, &format!("vawad{bb}_{k}"), &vawrow16, ab_a)?;
            let waddr = b.mux(&format!("awadmx{bb}_{k}"), &v_awen, &waddr_v, &waddr_dma)?;
            let wdata_v = slc(&mut b, &format!("vawd{bb}_{k}"), &vout_n[k as usize], 0, 8)?;
            let wdata = b.mux(&format!("awdmx{bb}_{k}"), &v_awen, &wdata_v, &byte0)?;
            let raddr_feed = a_feed_addr[k as usize];
            // raddr priority: vec read > A-store > feed (the first two are
            // mutually exclusive per the sequencer bank masks; the A-store
            // reads its own row d_row for the offchip request data).
            let t_st = b.and_(&format!("aston{bb}_{k}"), &a_store_active, &bank_match)?;
            let t_rf = b.mux(&format!("aradst{bb}_{k}"), &t_st, &waddr_dma, &raddr_feed)?;
            // Per-bank vec read address (each bank's tenant row offset).
            let raddr = b.mux(&format!("aradm{bb}_{k}"), &vec_a_rd, &varr_w, &t_rf)?;
            let mb_e = slc(
                &mut b,
                &format!("ambe{bb}_{k}"),
                &mb_en_a,
                bb * rows + k,
                bb * rows + k + 1,
            )?;
            let t63 = slc(&mut b, &format!("ambrad{bb}_{k}"), &mb_raddr, 0, ab_a)?;
            let t64 = slc(&mut b, &format!("ambwd{bb}_{k}"), &mb_wdata, 0, 8)?;
            let t65 = slc(&mut b, &format!("ambwa{bb}_{k}"), &mb_waddr, 0, ab_a)?;
            let h = b.sram1rw(
                &format!("a{bb}_{k}"),
                a_depth,
                8,
                SramWires {
                    wen,
                    waddr,
                    wdata,
                    ren: z1,
                    raddr,
                    mbist_en: mb_e,
                    mbist_wen: mb_wen,
                    mbist_waddr: t65,
                    mbist_wdata: t64,
                    mbist_raddr: t63,
                },
            )?;
            bank_s.push(h);
            bank_wen.push(wen);
            bank_mb.push(mb_e);
        }
        a_sram.push(bank_s);
        a_wen.push(bank_wen);
        a_mb_en.push(bank_mb);
    }

    // =====================================================================
    // W banks (B columns; DMA beat writes, feed reads)
    // =====================================================================
    let mut w_sram: Vec<Vec<SramHandle>> = Vec::with_capacity(2);
    let mut w_wen: Vec<Vec<Src>> = Vec::with_capacity(2);
    let mut w_mb_en: Vec<Vec<Src>> = Vec::with_capacity(2);
    for bb in 0..2u32 {
        let mut bank_s = Vec::with_capacity(pcols as usize);
        let mut bank_wen = Vec::with_capacity(pcols as usize);
        let mut bank_mb = Vec::with_capacity(pcols as usize);
        let bank_match = onehot(&mut b, &format!("dwmatch{bb}"), &d_bank_q, bb)?;
        for jp in 0..pcols {
            let in_cols = jp < cols;
            let wen = if in_cols {
                let t60 = b.const_(&format!("wwck{bb}_{jp}"), Word::from_u64(jp as u64, 16))?;
                let t61 = b.lt_u(&format!("wwc{bb}_{jp}"), &t60, &d_cols_q)?;
                let t62 = b.and_(&format!("wwenb{bb}_{jp}"), &w_write_en, &bank_match)?;
                b.and_(&format!("wwen{bb}_{jp}"), &t62, &t61)?
            } else {
                z1
            };
            let waddr = addr_w(&mut b, &format!("wwad{bb}_{jp}"), &w_row, ab_w)?;
            // Spare slices (jp >= cols) are never loaded: their write data is
            // a constant zero (wen is gated off for them).
            let beat_byte = if in_cols {
                slc(
                    &mut b,
                    &format!("wbeat{bb}_{jp}"),
                    &d_beat,
                    jp * 8,
                    jp * 8 + 8,
                )?
            } else {
                b.const_(&format!("wbeatz{bb}_{jp}"), Word::from_u64(0, 8))?
            };
            let wdata = if wbits < 8 {
                slc(&mut b, &format!("wdata{bb}_{jp}"), &beat_byte, 0, wbits)?
            } else {
                beat_byte
            };
            let mb_e = slc(
                &mut b,
                &format!("wmbe{bb}_{jp}"),
                &mb_en_w,
                bb * pcols + jp,
                bb * pcols + jp + 1,
            )?;
            let raddr = if in_cols {
                w_feed_addr[jp as usize]
            } else {
                z_abw
            };
            let t57 = slc(&mut b, &format!("wmbrad{bb}_{jp}"), &mb_raddr, 0, ab_w)?;
            let t58 = slc(&mut b, &format!("wmbwd{bb}_{jp}"), &mb_wdata, 0, wbits)?;
            let t59 = slc(&mut b, &format!("wmbwa{bb}_{jp}"), &mb_waddr, 0, ab_w)?;
            let h = b.sram1rw(
                &format!("w{bb}_{jp}"),
                w_depth,
                wbits,
                SramWires {
                    wen,
                    waddr,
                    wdata,
                    ren: z1,
                    raddr,
                    mbist_en: mb_e,
                    mbist_wen: mb_wen,
                    mbist_waddr: t59,
                    mbist_wdata: t58,
                    mbist_raddr: t57,
                },
            )?;
            bank_s.push(h);
            bank_wen.push(wen);
            bank_mb.push(mb_e);
        }
        w_sram.push(bank_s);
        w_wen.push(bank_wen);
        w_mb_en.push(bank_mb);
    }

    // =====================================================================
    // Feed values
    // =====================================================================
    // A: per slice k, the gated comb value of the active bank; per row i,
    // the slice with k == c - i.
    let z8q = b.const_("z8q", Word::from_u64(0, 8))?;
    let one8q = b.const_("one8q", Word::from_u64(1, 8))?;
    let mut a_feed_val = Vec::with_capacity(rows as usize);
    for k in 0..rows {
        let comb0 = a_sram[0][k as usize].rdata_comb();
        let comb1 = a_sram[1][k as usize].rdata_comb();
        let comb = b.mux(&format!("acomb{k}"), &bank_q, &comb1, &comb0)?;
        // PE test forces the fed value to 1, but the live-window gate below
        // must still apply: a continuous 1 would over-accumulate every PE into
        // a staircase (C[i][j] = kt+mt+nt-2-max(i,j)), while the in-window
        // pulse (a single k for k_t = 1) yields the intended all-1s.
        let comb_p = b.mux(&format!("apet{k}"), &petest_q, &one8q, &comb)?;
        let t56 = b.and_(&format!("agatke{k}"), &a_busy, &st_stream)?;
        let gate = b.and_(&format!("agatk{k}"), &t56, &a_live[k as usize])?;
        let t55 = b.mux(&format!("agatv{k}"), &gate, &comb_p, &z8q)?;
        a_feed_val.push(t55);
    }
    let mut afeed = Vec::with_capacity(rows as usize);
    for i in 0..rows {
        let t54 = b.const_(
            &format!("arin{i}"),
            Word::from_u64(((1u32 << 17) - i) as u64, 17),
        )?;
        let di = b.add_u(&format!("ari{i}"), &a_c, &t54)?; // c - i (17b)
        let mut acc = z8q;
        for k in 0..rows {
            let t53 = b.const_(&format!("arkc{i}_{k}"), Word::from_u64(k as u64, 17))?;
            let m = b.eq(&format!("arm{i}_{k}"), &di, &t53)?;
            acc = b.mux(&format!("arf{i}_{k}"), &m, &a_feed_val[k as usize], &acc)?;
        }
        afeed.push(acc);
    }
    // B: per logical slice s, the gated comb value; per physical column jp,
    // the slice selected by colinv[jp] (none -> 0).
    let zwb = b.const_("zwb", Word::from_u64(0, wbits))?;
    let one_wb = b.const_("one_wb", Word::from_u64(1, wbits))?;
    let mut w_feed_val = Vec::with_capacity(cols as usize);
    for s in 0..cols {
        let comb0 = w_sram[0][s as usize].rdata_comb();
        let comb1 = w_sram[1][s as usize].rdata_comb();
        let comb = b.mux(&format!("wcombs{s}"), &bank_q, &comb1, &comb0)?;
        // PE test: force the fed value to 1 (see the A feed above); the live
        // window below keeps it a single in-tile pulse per column.
        let comb_p = b.mux(&format!("bpet{s}"), &petest_q, &one_wb, &comb)?;
        // Live window timed for the physical position col_map[s] (see the W
        // feed address above), so a harvested spare column stays aligned.
        let pos = &colmap17[s as usize];
        let t51 = b.lt_u(&format!("wls{s}"), &a_c, pos)?;
        let c_ge = b.not_(&format!("wgs{s}"), &t51)?;
        let dk = b.sub_u(&format!("wvkd{s}"), &a_c, pos)?;
        let t48 = b.lt_u(&format!("wvlk{s}"), &dk, &kt17)?;
        let live = b.and_(&format!("wvlv{s}"), &c_ge, &t48)?;
        let t47 = b.and_(&format!("wgatb{s}"), &a_busy, &st_stream)?;
        let gate = b.and_(&format!("wgat{s}"), &t47, &live)?;
        let t46 = b.mux(&format!("wgtv{s}"), &gate, &comb_p, &zwb)?;
        w_feed_val.push(t46);
    }
    let mut bfeed = Vec::with_capacity(pcols as usize);
    for jp in 0..pcols {
        let cj = slc(
            &mut b,
            &format!("cin{jp}"),
            &colinv,
            jp * cbw,
            (jp + 1) * cbw,
        )?;
        let mut acc = zwb;
        for s in 0..cols {
            let t45 = b.const_(&format!("bmc{jp}_{s}"), Word::from_u64(s as u64, cbw))?;
            let m = b.eq(&format!("bcm{jp}_{s}"), &cj, &t45)?;
            acc = b.mux(&format!("bfx{jp}_{s}"), &m, &w_feed_val[s as usize], &acc)?;
        }
        bfeed.push(acc);
    }

    // =====================================================================
    // PE grid (rows x phys_cols): a right, b down, wake en, clear, defect
    // =====================================================================
    let mut pe: Vec<Vec<InstanceHandle>> = Vec::with_capacity(rows as usize);
    let mut en_row = Vec::with_capacity(rows as usize);
    let mut def_sig: Vec<Vec<Src>> = Vec::with_capacity(rows as usize);
    for i in 0..rows {
        // a_c >= i is trivially true for i == 0 (a_c < 0 is constant-false
        // unsigned); skip the compare to keep the RTL lint-clean.
        let t43 = if i == 0 {
            one1
        } else {
            let t41 = b.const_(&format!("penc{i}"), Word::from_u64(i as u64, 17))?;
            let t42 = b.lt_u(&format!("penu{i}"), &a_c, &t41)?;
            b.not_(&format!("penl{i}"), &t42)?
        };
        let en_i = b.and_(&format!("pen{i}"), &st_stream, &t43)?;
        en_row.push(en_i);
        let mut row_pe: Vec<InstanceHandle> = Vec::with_capacity(pcols as usize);
        let mut row_def = Vec::with_capacity(pcols as usize);
        for jp in 0..pcols {
            let a_in = if jp == 0 {
                afeed[i as usize]
            } else {
                row_pe[jp as usize - 1].out("a_out")?
            };
            let b_in = if i == 0 {
                bfeed[jp as usize]
            } else {
                pe[(i - 1) as usize][jp as usize].out("b_out")?
            };
            let def = slc(
                &mut b,
                &format!("def{i}_{jp}"),
                &defect_inj,
                i * pcols + jp,
                i * pcols + jp + 1,
            )?;
            row_def.push(def);
            let h = b.instance(
                &format!("pe_{i}_{jp}"),
                pe_name,
                &[
                    ("clk", clk),
                    ("rst_n", rst_n),
                    ("a_in", a_in),
                    ("b_in", b_in),
                    ("en", en_i),
                    ("defect_inj", def),
                    ("clear", pe_clear),
                ],
            )?;
            row_pe.push(h);
        }
        def_sig.push(row_def);
        pe.push(row_pe);
    }
    // =====================================================================
    // Drain: acc row mux (per physical column) -> colinv mux (per logical)
    // -> C-fifo -> C RMW write.
    // =====================================================================
    let mut acc_col = Vec::with_capacity(pcols as usize);
    for jp in 0..pcols {
        let mut m = z32;
        for i in 0..rows {
            let t40 = b.const_(&format!("dcqi{jp}_{i}"), Word::from_u64(i as u64, 8))?;
            let sel = b.eq(&format!("dcq{jp}_{i}"), &a_d, &t40)?;
            m = b.mux(
                &format!("dcm{jp}_{i}"),
                &sel,
                &pe[i as usize][jp as usize].out("acc")?,
                &m,
            )?;
        }
        acc_col.push(m);
    }
    let mut drain_words = Vec::with_capacity(cols as usize);
    let mut assigned: Vec<Src> = Vec::with_capacity(cols as usize);
    for s in 0..cols {
        let mut m = z32;
        let mut asg = z1;
        for jp in 0..pcols {
            let cj = slc(
                &mut b,
                &format!("dcin{s}_{jp}"),
                &colinv,
                jp * cbw,
                (jp + 1) * cbw,
            )?;
            let t39 = b.const_(&format!("dscm{s}_{jp}"), Word::from_u64(s as u64, cbw))?;
            let sel = b.eq(&format!("dsc{s}_{jp}"), &cj, &t39)?;
            m = b.mux(&format!("dsm{s}_{jp}"), &sel, &acc_col[jp as usize], &m)?;
            asg = b.or_(&format!("dsg{s}_{jp}"), &asg, &sel)?;
        }
        assigned.push(asg);
        drain_words.push(m);
    }
    let fifo_in = concat(&mut b, "fifo_in", &drain_words, 32)?;
    let c_fifo = b.fifo(
        "c_fifo",
        fifo_depth,
        cols * 32,
        FifoWires {
            in_valid: dr_push,
            in_data: fifo_in,
            out_ready: dr_write,
        },
    )?;
    // =====================================================================
    // C banks (drain RMW write; comb reads for store / selftest)
    // =====================================================================
    let mut c_sram: Vec<Vec<SramHandle>> = Vec::with_capacity(2);
    let mut c_wen: Vec<Vec<Src>> = Vec::with_capacity(2);
    let mut c_mb_en: Vec<Vec<Src>> = Vec::with_capacity(2);
    // C drain row offset (tenant co-location): the drain RMW read (`a_d`) and
    // write (`dr_wrow`) move together, both at `counter + arowoff_q`. The
    // C-store / C-load rides `d_brow` (the bank-side row).
    let ad16 = b.zero_ext("dr_ad16", &a_d, 16)?;
    let dr_wrow16 = b.zero_ext("dr_wrow16", &dr_wrow, 16)?;
    let a_d_off = b.add_u("dr_ad_off", &ad16, &arowoff_q)?;
    let dr_wrow_off = b.add_u("dr_wrow_off", &dr_wrow16, &arowoff_q)?;
    let dr_wrow_c = addr_w(&mut b, "dr_wrow_c", &dr_wrow_off, ab_c)?;
    // Vec C write row offsets (tenant co-location): the in-place C write
    // (`v_row`) and the transpose write (`v_te`) both ride `v_roc`.
    let vcwrow16 = b.add_u("vc_wrow16", &v_row, &roc_now)?;
    let vterow16 = b.add_u("vte_wrow16", &v_te, &roc_now)?;
    // FlashSoftmax P3: the O_acc rescale write — a direct overwrite of the
    // score bank's *opposite* (the O_acc tenant's) bank, row `v_row + v_roc`,
    // words < d_h. Single chunk (m = 1), so the final chunk is the write
    // cycle; the data is (sext64(O_acc)·zext64(alpha)) >> 11 per word.
    let fw_p3 = b.and_("fw_p3e", &st_p3, &op_fsmx_q)?;
    let fw_write = b.and_("fw_wre", &fw_p3, &ch_last)?;
    for bb in 0..2u32 {
        let mut bank_s = Vec::with_capacity(cols as usize);
        let mut bank_wen = Vec::with_capacity(cols as usize);
        let mut bank_mb = Vec::with_capacity(cols as usize);
        let arr_on = if bb == 0 { arr_c0 } else { arr_c1 };
        let t38 = onehot(&mut b, &format!("cmatch{bb}"), &d_bank_q, 4 + bb)?;
        // The store row read (raddr = d_row for the request data) is a
        // C-store activity; a C-load only writes, it never row-reads.
        let t_stb = b.and_(&format!("cstoreb{bb}"), &d_run, &t38)?;
        let store_on = b.and_(&format!("cstore{bb}"), &t_stb, &d_is_c_store)?;
        let t37 = onehot(&mut b, &format!("crdb{bb}"), &c_rd_bank, bb)?;
        let crd_on = b.and_(&format!("crrd{bb}"), &c_rd_en, &t37)?;
        let bank_match_c = onehot(&mut b, &format!("cwk{bb}"), &bank_q, bb)?;
        let vec_match_c = onehot(&mut b, &format!("vcma{bb}"), &v_cbb, bb)?;
        // FlashSoftmax's O_acc rescale targets the score bank's OPPOSITE
        // (xb = !src): the O_acc tenant sits there, so this bank takes the
        // write when the src bank bit is its inverse.
        let fw_bank_match = if bb == 0 {
            onehot(&mut b, &format!("fwmb{bb}"), &v_cbb_src, 1)?
        } else {
            onehot(&mut b, &format!("fwmb{bb}"), &v_cbb_src, 0)?
        };
        for s in 0..cols {
            let t32 = b.const_(&format!("crz{bb}_{s}"), Word::from_u64(0, ab_c))?;
            let t33 = addr_w(&mut b, &format!("crdrain{bb}_{s}"), &a_d_off, ab_c)?;
            let t34 = b.mux(&format!("craddrc{bb}_{s}"), &arr_on, &t33, &t32)?;
            // C-store row read at the bank-side row (`d_brow`).
            let t35 = addr_w(&mut b, &format!("crstore{bb}_{s}"), &d_brow, ab_c)?;
            let t36 = b.mux(&format!("craddrb{bb}_{s}"), &store_on, &t35, &t34)?;
            // raddr priority: c_rd > vec read > store > drain (mutually
            // exclusive per the sequencer bank masks)
            let t146 = b.mux(&format!("cradv{bb}_{s}"), &vec_crd, &vec_craddr, &t36)?;
            let raddr = b.mux(&format!("craddr{bb}_{s}"), &crd_on, &c_rd_addr, &t146)?;
            // Registered read: the drain RMW (row a_d) or the selftest c_rd
            // (row c_rd_addr). Mutually exclusive per the bank masks.
            let ren_drain = b.and_(&format!("crenb{bb}_{s}"), &dr_push, &arr_on)?;
            let t145 = b.or_(&format!("crenv{bb}_{s}"), &ren_drain, &vec_crd)?;
            let ren = b.or_(&format!("cren{bb}_{s}"), &crd_on, &t145)?;
            let mb_e = slc(
                &mut b,
                &format!("cmbe{bb}_{s}"),
                &mb_en_c,
                bb * cols + s,
                bb * cols + s + 1,
            )?;
            // Drain RMW: wdata = zero ? fifo : (C_rdata + fifo), where C_rdata
            // is this SRAM's own 1-cycle registered read (issued at a_d = R,
            // consumed at a_d = R+1). The write only fires for assigned,
            // in-tile logical columns. The vec pipe (SiLU/RmsNorm/L2Norm) and the
            // transpose write (slice v_row, row v_te) use the same port as
            // direct writes (sel high -> wdata = add).
            let fifo_w = c_fifo.out_data_slice(32 * s, 32 * (s + 1));
            let t31 = b.const_(&format!("sntc{bb}_{s}"), Word::from_u64(s as u64, 8))?;
            let s_lt_nt = b.lt_u(&format!("snt{bb}_{s}"), &t31, &nt_q)?;
            let t29 = b.and_(
                &format!("cwenc{bb}_{s}"),
                &s_lt_nt,
                &assigned[s as usize].clone(),
            )?;
            let t30 = b.and_(&format!("cwenb{bb}_{s}"), &dr_write, &bank_match_c)?;
            let wen_drain = b.and_(&format!("cwen{bb}_{s}"), &t30, &t29)?;
            let s16 = b.const_(&format!("vs16{bb}_{s}"), Word::from_u64(u64::from(s), 16))?;
            let t143 = b.lt_u(&format!("vcwenk{bb}_{s}"), &s16, &v_n)?;
            let t144 = b.and_(&format!("vcwenb{bb}_{s}"), &v_cwrite, &vec_match_c)?;
            let v_cwen = b.and_(&format!("vcwen{bb}_{s}"), &t144, &t143)?;
            let t142 = b.eq(&format!("vteq{bb}_{s}"), &v_row, &s16)?;
            // Bank-selected: only the destination C bank takes the TE write.
            let t142b = b.and_(&format!("vtewenb{bb}_{s}"), &vec_match_c, &t142)?;
            let te_wen = b.and_(&format!("vtewen{bb}_{s}"), &te_we, &t142b)?;
            // C-load DMA write: overwrite word s of row d_row with the
            // byte-stream word (it completes at dcol[1:0]==3, one word per
            // 4 consumed bytes). Mutually exclusive with the drain/vec
            // writes per the sequencer bank masks.
            let t_clc = onehot(&mut b, &format!("cldck{bb}_{s}"), &cl_dcolw, s)?;
            let t_clcb = b.and_(&format!("cldcb{bb}_{s}"), &c_word_en, &t_clc)?;
            let c_dma_wen = b.and_(&format!("cldwen{bb}_{s}"), &t_clcb, &t38)?;
            // FlashSoftmax P3: the O_acc rescale — a direct overwrite of
            // word s (< d_h, the `vec_pos` slot) of the opposite bank's row
            // `vcwrow16` (= v_row + v_roc; v_row = 0 for the m=1 uop), data
            // = (sext64(O_acc)·zext64(alpha)) >> 11 truncated to 32 bits
            // (the golden's i64 rescale). Mutually exclusive with the other
            // C writes per the FSM state / op onehots.
            let fw_lt = b.lt_u(&format!("fwlt{bb}_{s}"), &s16, &v_dh16)?;
            let fw_cwen2 = b.and_(&format!("fwcwen1{bb}_{s}"), &fw_write, &fw_bank_match)?;
            let fw_cwen3 = b.and_(&format!("fwcwen2_{bb}_{s}"), &fw_cwen2, &fw_lt)?;
            let o64fw = b.sign_ext(&format!("fwo64{bb}_{s}"), &vrowo_words[s as usize], 64)?;
            let a64fw = b.zero_ext(&format!("fwa64{bb}_{s}"), &v_alpha, 64)?;
            let fprodfw = b.mul(&format!("fwprod{bb}_{s}"), &o64fw, &a64fw)?;
            let fshfw = b.ashr(&format!("fwsh{bb}_{s}"), &fprodfw, &c11_8)?;
            let fwres = slc(&mut b, &format!("fwresw{bb}_{s}"), &fshfw, 0, 32)?;
            let t141 = b.or_(&format!("cwenvx{bb}_{s}"), &v_cwen, &te_wen)?;
            let t141f = b.or_(&format!("cwenvxf{bb}_{s}"), &t141, &fw_cwen3)?;
            let wen3 = b.or_(&format!("cwenx{bb}_{s}"), &wen_drain, &t141f)?;
            let wen = b.or_(&format!("cweny{bb}_{s}"), &wen3, &c_dma_wen)?;
            let t140 = b.or_(&format!("crsv{bb}_{s}"), &v_cwen, &te_wen)?;
            let t140f = b.or_(&format!("crsvf{bb}_{s}"), &t140, &fw_cwen3)?;
            let rmw_sel3 = b.or_(&format!("crs{bb}_{s}"), &zero_q, &t140f)?;
            let rmw_sel = b.or_(&format!("crsc{bb}_{s}"), &rmw_sel3, &c_dma_wen)?;
            let t103 = b.mux(
                &format!("crav{bb}_{s}"),
                &v_cwen,
                &vout_n[s as usize],
                &fifo_w,
            )?;
            let t103f = b.mux(&format!("cravf{bb}_{s}"), &fw_cwen3, &fwres, &t103)?;
            let rmw_add3 = b.mux(&format!("cra{bb}_{s}"), &te_wen, &te_data, &t103f)?;
            let rmw_add = b.mux(&format!("cracl{bb}_{s}"), &c_dma_wen, &cl_cwm, &rmw_add3)?;
            // Vec C write at the C tenant's row offset (`vcwrow16 = v_row +
            // v_roc`); the transpose write rides `vterow16 = v_te + v_roc`.
            // The flash rescale reuses `waddr_v` (the same row: v_row + v_roc).
            let waddr_v = addr_w(&mut b, &format!("vcwad{bb}_{s}"), &vcwrow16, ab_c)?;
            let waddr_te = addr_w(&mut b, &format!("vtead{bb}_{s}"), &vterow16, ab_c)?;
            let t101 = b.mux(&format!("cwadv{bb}_{s}"), &v_cwen, &waddr_v, &dr_wrow_c)?;
            let t101f = b.mux(&format!("cwadmf{bb}_{s}"), &fw_cwen3, &waddr_v, &t101)?;
            let waddr3 = b.mux(&format!("cwadx{bb}_{s}"), &te_wen, &waddr_te, &t101f)?;
            // C-load write at the bank-side row (`d_brow`).
            let waddr_cl = addr_w(&mut b, &format!("cldwad{bb}_{s}"), &d_brow, ab_c)?;
            let waddr = b.mux(&format!("cwadc{bb}_{s}"), &c_dma_wen, &waddr_cl, &waddr3)?;
            let t26 = slc(&mut b, &format!("cmbrad{bb}_{s}"), &mb_raddr, 0, ab_c)?;
            let t27 = slc(&mut b, &format!("cmbwa{bb}_{s}"), &mb_waddr, 0, ab_c)?;
            let t28 = b.sram1rw_rmw_add_mux(
                &format!("c{bb}_{s}"),
                c_depth,
                32,
                &rmw_sel,
                &rmw_add,
                SramWires {
                    wen,
                    waddr,
                    wdata: z32,
                    ren,
                    raddr,
                    mbist_en: mb_e,
                    mbist_wen: mb_wen,
                    mbist_waddr: t27,
                    mbist_wdata: mb_wdata,
                    mbist_raddr: t26,
                },
            )?;
            bank_s.push(t28);
            bank_wen.push(wen);
            bank_mb.push(mb_e);
        }
        c_sram.push(bank_s);
        c_wen.push(bank_wen);
        c_mb_en.push(bank_mb);
    }
    // ---- vec row latches (finish: the banks' comb reads feed the next
    //      state; zero-latency rdata_comb, captured on the same edge) ----
    // Conv1D: weight/delay latches clear on a Conv1D launch edge.
    let launch_cv = b.and_("v_lcv", &vec_launch, &op_conv_now)?;
    for s in 0..cols {
        let csel = b.mux(
            &format!("v_rcsel{s}"),
            &v_cbb_src,
            &c_sram[1][s as usize].rdata_comb(),
            &c_sram[0][s as usize].rdata_comb(),
        )?;
        let t100 = b.mux(
            &format!("v_rcnxt{s}"),
            &vrowc_en,
            &csel,
            &h_vrowc[s as usize].out(),
        )?;
        b.reg_finish(h_vrowc[s as usize], &t100)?;
        // The opposite C bank's row (FlashSoftmax's O_acc accumulator): the
        // inverted bank mux of the vrowc capture — the same enable and
        // address (the comb read of the unselected bank at the same raddr).
        let osel = b.mux(
            &format!("v_occsel{s}"),
            &v_cbb_src,
            &c_sram[0][s as usize].rdata_comb(),
            &c_sram[1][s as usize].rdata_comb(),
        )?;
        let t100o = b.mux(
            &format!("v_occnxt{s}"),
            &vrowc_en,
            &osel,
            &h_vrowo[s as usize].out(),
        )?;
        b.reg_finish(h_vrowo[s as usize], &t100o)?;
    }
    for s in 0..rows {
        let asel = b.mux(
            &format!("v_rasel{s}"),
            &a_rd_cbb,
            &a_sram[1][s as usize].rdata_comb(),
            &a_sram[0][s as usize].rdata_comb(),
        )?;
        let t7 = b.mux(
            &format!("v_ranxt{s}"),
            &vec_a_rd,
            &asel,
            &h_vrowa[s as usize].out(),
        )?;
        b.reg_finish(h_vrowa[s as usize], &t7)?;
        // The opposite bank's byte (Add's in1): the same enable, the
        // unselected bank's comb read (each bank reads its own tenant row
        // offset whenever vec_a_rd is high, so it is valid on every
        // capture).
        // Named `v_rao*` (not `v_rasel2`/`v_ranxt2`): with s >= 20 those
        // would collide with `v_rasel{20}`/`v_ranxt{20}`.
        let asel2 = b.mux(
            &format!("v_raosel{s}"),
            &a_rd_cbb,
            &a_sram[0][s as usize].rdata_comb(),
            &a_sram[1][s as usize].rdata_comb(),
        )?;
        let t7b = b.mux(
            &format!("v_raonxt{s}"),
            &vec_a_rd,
            &asel2,
            &h_vrowa2[s as usize].out(),
        )?;
        b.reg_finish(h_vrowa2[s as usize], &t7b)?;
        // Conv1D weight capture: during V_WL the A read is weight row `v_ch`
        // of the mirrored bank (asel); latch it on the matching tap, hold
        // otherwise, clear at launch (stale bank bytes must not leak into a
        // K < 4 op).
        for j in 0..4u32 {
            let cj = b.const_(&format!("v_wtcj{j}_{s}"), Word::from_u64(u64::from(j), 16))?;
            let t_wts = b.and_(&format!("v_wtswl{j}_{s}"), &st_wl, &op_conv_q)?;
            let t_wte = b.eq(&format!("v_wteq{j}_{s}"), &v_ch, &cj)?;
            let cap = b.and_(&format!("v_wtcap{j}_{s}"), &t_wts, &t_wte)?;
            let t_w = b.mux(
                &format!("v_wtnxt{j}_{s}"),
                &cap,
                &asel,
                &h_vwt[j as usize][s as usize].out(),
            )?;
            let t_wc = b.mux(&format!("v_wtz{j}_{s}"), &launch_cv, &z8, &t_w)?;
            b.reg_finish(h_vwt[j as usize][s as usize], &t_wc)?;
        }
    }
    // Conv1D delay rows: shift on every row advance (d1 <- the x row that
    // just finished, i.e. the pre-edge vrowc; d2 <- d1; d3 <- d2) and clear
    // at launch (the zero padding below row 0).
    let row_bump_cv = b.and_("v_rbcv", &row_bump, &op_conv_q)?;
    for j in 0..3u32 {
        for s in 0..cols {
            let dprev = if j == 0 {
                vrowc_words[s as usize]
            } else {
                h_vd[(j - 1) as usize][s as usize].out()
            };
            let t_d = b.mux(
                &format!("v_dlrs{j}_{s}"),
                &row_bump_cv,
                &dprev,
                &h_vd[j as usize][s as usize].out(),
            )?;
            let t_dc = b.mux(&format!("v_dlz{j}_{s}"), &launch_cv, &z32, &t_d)?;
            b.reg_finish(h_vd[j as usize][s as usize], &t_dc)?;
        }
    }
    // ---- C-store request data (chunk of the store bank's comb row) ----
    let mut row0_words = Vec::with_capacity(cols as usize);
    let mut row1_words = Vec::with_capacity(cols as usize);
    for s in 0..cols {
        row0_words.push(c_sram[0][s as usize].rdata_comb());
        row1_words.push(c_sram[1][s as usize].rdata_comb());
    }
    let c_row0 = concat(&mut b, "c_row0", &row0_words, 32)?;
    let c_row1 = concat(&mut b, "c_row1", &row1_words, 32)?;
    let c_row_st = b.mux("c_row_st", &d_is_c1, &c_row1, &c_row0)?;
    let mut chunk_words = Vec::with_capacity(wpc as usize);
    for w in 0..wpc {
        let mut m = z32;
        for c in 0..chm {
            let idx = c * wpc + w;
            if idx < cols {
                let arm = slc(
                    &mut b,
                    &format!("crd_{w}_{c}"),
                    &c_row_st,
                    idx * 32,
                    idx * 32 + 32,
                )?;
                let t24 = b.const_(&format!("crdk_{w}_{c}"), Word::from_u64(c as u64, 7))?;
                let t25 = b.eq(&format!("crdc_{w}_{c}"), &dch0, &t24)?;
                // Width-limit: emit the word only if it is within the runtime
                // width `d_cols_q` (a bank-wide store uses d_cols_q = cols).
                let idx16 = b.const_(&format!("crdi_{w}_{c}"), Word::from_u64(idx as u64, 16))?;
                let idx_lt = b.lt_u(&format!("crdw_{w}_{c}"), &idx16, &d_cols_q)?;
                let t25b = b.and_(&format!("crda_{w}_{c}"), &t25, &idx_lt)?;
                m = b.mux(&format!("crdm_{w}_{c}"), &t25b, &arm, &m)?;
            }
        }
        chunk_words.push(m);
    }
    let req_data_chunk = concat(&mut b, "rd_data", &chunk_words, 32)?;

    // ---- A-store request data (chunk of the store bank's comb row; one
    //      byte per A element, zero-extended into the beat words) ----
    let mut arow0 = Vec::with_capacity(rows as usize);
    let mut arow1 = Vec::with_capacity(rows as usize);
    for k in 0..rows {
        arow0.push(a_sram[0][k as usize].rdata_comb());
        arow1.push(a_sram[1][k as usize].rdata_comb());
    }
    let a_row0 = concat(&mut b, "a_row0", &arow0, 8)?;
    let a_row1 = concat(&mut b, "a_row1", &arow1, 8)?;
    let a_row_st = b.mux("a_row_st", &d_is_a1, &a_row1, &a_row0)?;
    let mut a_chunk_words = Vec::with_capacity(wpc as usize);
    for w in 0..wpc {
        let mut m = z32;
        for c in 0..chm_a {
            // Beat word w of chunk c holds global A bytes
            // c*bbytes + 4w .. c*bbytes + 4w + 3.
            let mut word_c = z32;
            // Four bytes per 32-bit word (bpos = byte position in the word).
            for bpos in 0..4 {
                let idx = c * bbytes + w * 4 + bpos;
                if idx < rows {
                    let arm = slc(
                        &mut b,
                        &format!("acw{w}_{c}_{bpos}"),
                        &a_row_st,
                        idx * 8,
                        idx * 8 + 8,
                    )?;
                    // Width-limit: emit the byte only if it is within the
                    // runtime width `d_cols_q` (a bank-wide store uses
                    // d_cols_q = rows).
                    let idx16 = b.const_(
                        &format!("acwi{w}_{c}_{bpos}"),
                        Word::from_u64(idx as u64, 16),
                    )?;
                    let idx_lt = b.lt_u(&format!("acwl{w}_{c}_{bpos}"), &idx16, &d_cols_q)?;
                    let armz = b.zero_ext(&format!("acwz{w}_{c}_{bpos}"), &arm, 32)?;
                    let sh = b.const_(
                        &format!("acws{w}_{c}_{bpos}"),
                        Word::from_u64(u64::from(bpos * 8), 8),
                    )?;
                    let armsh = b.shl(&format!("acwv{w}_{c}_{bpos}"), &armz, &sh)?;
                    let masked = b.mux(&format!("acwms{w}_{c}_{bpos}"), &idx_lt, &armsh, &z32)?;
                    word_c = b.or_(&format!("acwo{w}_{c}_{bpos}"), &word_c, &masked)?;
                }
            }
            let tce = b.const_(&format!("acwk{w}_{c}"), Word::from_u64(u64::from(c), 7))?;
            let tceq = b.eq(&format!("acweq{w}_{c}"), &dch0, &tce)?;
            m = b.mux(&format!("acwm{w}_{c}"), &tceq, &word_c, &m)?;
        }
        a_chunk_words.push(m);
    }
    let a_req_chunk = concat(&mut b, "a_rd_data", &a_chunk_words, 32)?;

    let t_rd1 = b.mux("d_rd_n1", &store_active, &req_data_chunk, &h_rd.out())?;
    let rd_nxt = b.mux("d_rd_n", &a_store_active, &a_req_chunk, &t_rd1)?;
    let req_data = b.reg_finish(h_rd, &rd_nxt)?;

    // ---- Store byte enables (doc §4.7): the beat is zero-padded past the
    //      row's data bytes, and a strided sub-store's beat may overrun the
    //      sub-row into live region bytes — the pad must not commit off-chip.
    //      A store enables beat byte g when g < d_cols_q (bytes per row); a
    //      C store enables byte g when g < 4·d_cols_q (words per row). The
    //      mask is registered with the beat it belongs to.
    // g_i = d_ch·bbytes + i (the global byte index of beat byte i). d_ch is
    // widened to 11 bits so the shift cannot truncate (d_ch < 2^7,
    // bbytes <= 16 -> g < 2^11 + 16); the row data limit is widened to 18
    // bits for the C store's 4·cols comparison (cols < 2^16 -> 4·cols < 2^18).
    let c_l2bb = b.const_(
        "be_l2bb",
        Word::from_u64(u64::from(bbytes.trailing_zeros()), 8),
    )?;
    let c_l2b2 = b.const_("be_l2b2", Word::from_u64(2, 8))?;
    let dch11 = b.zero_ext("be_dch", &dch0, 11)?;
    let cols4z = b.zero_ext("be_colsz", &d_cols_q, 18)?;
    let cols4 = b.shl("be_cols4", &cols4z, &c_l2b2)?;
    let mut a_be_bits: Vec<Src> = Vec::with_capacity(bbytes as usize);
    let mut c_be_bits: Vec<Src> = Vec::with_capacity(bbytes as usize);
    for i in 0..bbytes {
        let ci = b.const_(&format!("abei{i}"), Word::from_u64(i as u64, 11))?;
        let cbi = b.shl(&format!("abec{i}"), &dch11, &c_l2bb)?;
        let gi = b.add_u(&format!("abeg{i}"), &cbi, &ci)?;
        let g16 = b.zero_ext(&format!("abez{i}"), &gi, 16)?;
        a_be_bits.push(b.lt_u(&format!("abem{i}"), &g16, &d_cols_q)?);
        let g18 = b.zero_ext(&format!("cbpz{i}"), &gi, 18)?;
        c_be_bits.push(b.lt_u(&format!("cbem{i}"), &g18, &cols4)?);
    }
    let a_be = concat(&mut b, "abemask", &a_be_bits, 1)?;
    let c_be = concat(&mut b, "cbemask", &c_be_bits, 1)?;
    let be_nxt1 = b.mux("d_rbe_n1", &store_active, &c_be, &h_rbe.out())?;
    let be_nxt = b.mux("d_rbe_n", &a_store_active, &a_be, &be_nxt1)?;
    let req_be = b.reg_finish(h_rbe, &be_nxt)?;

    // =====================================================================
    // Counters: mac_count (en_eff popcount) + sram_count (access popcount)
    // =====================================================================
    let mut eff_bits: Vec<Src> = Vec::with_capacity((rows * pcols) as usize);
    for i in 0..rows {
        // Rows beyond the tile are not drained and must not count MACs.
        let ti_i = b.const_(&format!("miic{i}"), Word::from_u64(i as u64, 17))?;
        let i_lt_mt = b.lt_u(&format!("miim{i}"), &ti_i, &mt17)?;
        for jp in 0..pcols {
            let ij = i + jp;
            // a_c >= i+jp is trivially true for (i, jp) == (0, 0) (a_c < 0
            // is constant-false unsigned); skip the compare to keep the RTL
            // lint-clean.
            let c_ge = if ij == 0 {
                one1
            } else {
                let t22 = b.const_(&format!("mgc{i}_{jp}"), Word::from_u64(ij as u64, 17))?;
                let t23 = b.lt_u(&format!("mgeu{i}_{jp}"), &a_c, &t22)?;
                b.not_(&format!("mge{i}_{jp}"), &t23)?
            };
            let t21 = b.const_(&format!("mlc{i}_{jp}"), Word::from_u64(ij as u64, 17))?;
            let lim = b.add_u(&format!("mlim{i}_{jp}"), &kt17, &t21)?;
            let c_lt = b.lt_u(&format!("mlt{i}_{jp}"), &a_c, &lim)?;
            let cj = slc(
                &mut b,
                &format!("mci{i}_{jp}"),
                &colinv,
                jp * cbw,
                (jp + 1) * cbw,
            )?;
            let t20 = b.const_(&format!("mcc{i}_{jp}"), Word::from_u64(cols as u64, cbw))?;
            let assigned_jp = b.lt_u(&format!("mca{i}_{jp}"), &cj, &t20)?;
            let t16 = b.and_(&format!("mefe{i}_{jp}"), &c_lt, &assigned_jp)?;
            let t17 = b.and_(&format!("mefd{i}_{jp}"), &c_ge, &t16)?;
            let t18 = b.not_(&format!("mefc{i}_{jp}"), &def_sig[i as usize][jp as usize])?;
            let t19a = b.and_(&format!("mefba{i}_{jp}"), &en_row[i as usize], &t18)?;
            let t19 = b.and_(&format!("mefb{i}_{jp}"), &t19a, &i_lt_mt)?;
            let eff = b.and_(&format!("mef{i}_{jp}"), &t19, &t17)?;
            eff_bits.push(eff);
        }
    }
    let mac_inc = popcount_add(&mut b, "mac_inc", &eff_bits)?;
    let mac_inc40 = addr_w(&mut b, "mac_inc40", &mac_inc, 40)?;
    let mac_count = b.reg_rmw_add("mac_cnt", &mac_inc40, Word::from_u64(0, 40))?;

    let mut sram_bits: Vec<Src> = Vec::with_capacity((2 * rows + 2 * pcols + 2 * cols) as usize);
    for bb in 0..2u32 {
        let feed_a = b.and_(
            &format!("sfa{bb}"),
            &st_stream,
            &if bb == 0 { arr_a0 } else { arr_a1 },
        )?;
        let feed_w = b.and_(
            &format!("sfw{bb}"),
            &st_stream,
            &if bb == 0 { arr_w0 } else { arr_w1 },
        )?;
        for k in 0..rows {
            let t15 = b.or_(
                &format!("sact_ab{bb}_{k}"),
                &feed_a,
                &a_wen[bb as usize][k as usize].clone(),
            )?;
            let act = b.or_(
                &format!("sact_a{bb}_{k}"),
                &t15,
                &a_mb_en[bb as usize][k as usize].clone(),
            )?;
            sram_bits.push(act);
        }
        for jp in 0..pcols {
            let t14 = b.or_(
                &format!("sact_wb{bb}_{jp}"),
                &feed_w,
                &w_wen[bb as usize][jp as usize].clone(),
            )?;
            let act = b.or_(
                &format!("sact_w{bb}_{jp}"),
                &t14,
                &w_mb_en[bb as usize][jp as usize].clone(),
            )?;
            sram_bits.push(act);
        }
    }
    for bb in 0..2u32 {
        let arr_on = if bb == 0 { arr_c0 } else { arr_c1 };
        let dr_ren = b.and_(&format!("sdr{bb}"), &dr_push, &arr_on)?;
        let t13 = onehot(&mut b, &format!("ssco{bb}"), &d_bank_q, 4 + bb)?;
        // C-store only: a C-load's accesses are the per-cell DMA writes
        // (counted through `c_wen` below), not a whole-bank row read.
        let t_ssb = b.and_(&format!("sstob{bb}"), &d_run, &t13)?;
        let store_on = b.and_(&format!("ssto{bb}"), &t_ssb, &d_is_c_store)?;
        let t12 = onehot(&mut b, &format!("scrb{bb}"), &c_rd_bank, bb)?;
        let crd_on = b.and_(&format!("scrd{bb}"), &c_rd_en, &t12)?;
        for s in 0..cols {
            let t9 = b.or_(&format!("sact_cd{bb}_{s}"), &store_on, &crd_on)?;
            let t10 = b.or_(&format!("sact_cc{bb}_{s}"), &dr_ren, &t9)?;
            let t11 = b.or_(
                &format!("sact_cb{bb}_{s}"),
                &t10,
                &c_wen[bb as usize][s as usize].clone(),
            )?;
            let act = b.or_(
                &format!("sact_c{bb}_{s}"),
                &t11,
                &c_mb_en[bb as usize][s as usize].clone(),
            )?;
            sram_bits.push(act);
        }
    }
    let sram_inc = popcount_add(&mut b, "sram_inc", &sram_bits)?;
    let sram_inc40 = addr_w(&mut b, "sram_inc40", &sram_inc, 40)?;
    let sram_count = b.reg_rmw_add("sram_cnt", &sram_inc40, Word::from_u64(0, 40))?;

    // =====================================================================
    // MBIST readback latches + c_rd latch (wide registered outputs)
    // =====================================================================
    let mut mb_a_parts = Vec::with_capacity((2 * rows) as usize);
    for bb in 0..2u32 {
        for k in 0..rows {
            mb_a_parts.push(a_sram[bb as usize][k as usize].mbist_rdata());
        }
    }
    let mb_a_c = concat(&mut b, "mba_c", &mb_a_parts, 8)?;
    let mb_a_q = b.reg("mb_a_q", &mb_a_c, Word::from_u64(0, 2 * rows * 8), None)?;
    let mut mb_w_parts = Vec::with_capacity((2 * pcols) as usize);
    for bb in 0..2u32 {
        for jp in 0..pcols {
            mb_w_parts.push(w_sram[bb as usize][jp as usize].mbist_rdata());
        }
    }
    let mb_w_c = concat(&mut b, "mbw_c", &mb_w_parts, wbits)?;
    let mb_w_q = b.reg(
        "mb_w_q",
        &mb_w_c,
        Word::from_u64(0, 2 * pcols * wbits),
        None,
    )?;
    let mut mb_c_parts = Vec::with_capacity((2 * cols) as usize);
    for bb in 0..2u32 {
        for s in 0..cols {
            mb_c_parts.push(c_sram[bb as usize][s as usize].mbist_rdata());
        }
    }
    let mb_c_c = concat(&mut b, "mbc_c", &mb_c_parts, 32)?;
    let mb_c_q = b.reg("mb_c_q", &mb_c_c, Word::from_u64(0, 2 * cols * 32), None)?;

    // Holding latch: capture the comb C row while `c_rd_en` is high, hold
    // the last captured row afterwards (readback-friendly).
    let c_row_sel = b.mux("c_row_sel", &c_rd_bank, &c_row1, &c_row0)?;
    let h_crd = b.reg_new("c_rd_q", Word::from_u64(0, cols * 32), None)?;
    let crd0 = h_crd.out();
    let t8 = b.mux("c_rd_n", &c_rd_en, &c_row_sel, &crd0)?;
    let c_rd_q = b.reg_finish(h_crd, &t8)?;

    // bank masks (registered)
    //
    // As for the vector pipe, each (busy, mask) pair must be atomic: the
    // mask is latched on the launch edge (from the launch-time input bank,
    // whose latched copy settles at this same edge) and held while the
    // unit is busy. A purely derived mask register would lag busy by one
    // cycle and open a hole in the sequencer's bank-conflict check.
    let mut am = Vec::with_capacity(6);
    for i in 0..6u32 {
        let odd = Word::from_u64(if i % 2 == 1 { 1 } else { 0 }, 1);
        let even = Word::from_u64(if i % 2 == 0 { 1 } else { 0 }, 1);
        let t4 = b.const_(&format!("ame{i}"), even)?;
        let t5 = b.const_(&format!("amo{i}"), odd)?;
        let t6 = b.mux(&format!("am{i}"), &bank_q, &t5, &t4)?;
        am.push(t6);
    }
    let arr_mask_c = concat(&mut b, "arr_mask_c", &am, 1)?;
    let am_even = b.const_("am_even", Word::from_u64(0b010101, 6))?;
    let am_odd = b.const_("am_odd", Word::from_u64(0b101010, 6))?;
    let am_launch = b.mux("am_l", &arr_bank, &am_odd, &am_even)?;
    let am_hold = b.mux("am_h", &abusy0, &arr_mask_c, &mask0_6)?;
    let t3 = b.mux("am_nxt", &arr_launch, &am_launch, &am_hold)?;
    let arr_mask_q = b.reg("arr_mask_q", &t3, Word::from_u64(0, 6), None)?;
    let mut dm = Vec::with_capacity(6);
    for i in 0..6u32 {
        let t2 = onehot(&mut b, &format!("dmk{i}"), &d_bank_q, i)?;
        dm.push(t2);
    }
    let dma_mask_c = concat(&mut b, "dma_mask_c", &dm, 1)?;
    let mut dm_in = Vec::with_capacity(6);
    for i in 0..6u32 {
        let t0 = onehot(&mut b, &format!("dmki{i}"), &dma_bank, i)?;
        dm_in.push(t0);
    }
    let dma_mask_in_c = concat(&mut b, "dma_mask_in_c", &dm_in, 1)?;
    let dm_hold = b.mux("dma_mask_h", &drun0, &dma_mask_c, &mask0_6)?;
    let t1 = b.mux("dma_mask_n", &dma_launch, &dma_mask_in_c, &dm_hold)?;
    let dma_mask_q = b.reg("dma_mask_q", &t1, Word::from_u64(0, 6), None)?;

    // ---- drive outputs ----
    b.drive_output(o_req_valid, &req_valid)?;
    b.drive_output(o_req_addr, &req_addr)?;
    b.drive_output(o_req_we, &req_we)?;
    b.drive_output(o_req_data, &req_data)?;
    b.drive_output(o_req_be, &req_be)?;
    b.drive_output(o_arr_busy, &a_busy)?;
    b.drive_output(o_dma_busy, &d_run)?;
    b.drive_output(o_arr_mask, &arr_mask_q)?;
    b.drive_output(o_dma_mask, &dma_mask_q)?;
    b.drive_output(o_c_rd, &c_rd_q)?;
    b.drive_output(o_mb_a, &mb_a_q)?;
    b.drive_output(o_mb_w, &mb_w_q)?;
    b.drive_output(o_mb_c, &mb_c_q)?;
    b.drive_output(o_macs, &mac_count)?;
    b.drive_output(o_srams, &sram_count)?;

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdac_hdl::sim::CycleSim;
    use sdac_ir::Precision;
    use sdac_ir::microcode::{
        VEC_FLAG_ACCUM, VEC_FLAG_ACCUM_SE, VEC_FLAG_APPLY, VEC_FLAG_COMPUTE, VEC_FLAG_RESET,
    };
    use sdac_ir::rng::XorShift64;

    fn test_cfg() -> HwConfig {
        HwConfig {
            model: "core-test".into(),
            tech: "t".into(),
            pe_rows: 8,
            pe_cols: 8,
            precision: Precision::Int8,
            weight_sram_kb: 32,
            act_sram_kb: 32,
            acc_sram_kb: 16,
            dma_bus_bits: 128,
            vector_lanes: 8,
            fifo_depth: 16,
            spare_pe_cols: 1,
            spare_sram_rows: 1,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            dse: Default::default(),
        }
    }

    /// Mini off-chip memory: 1-cycle read latency, stores clamp to length.
    struct Ext {
        mem: Vec<u8>,
        /// read issued last cycle -> data fed on the next cycle
        pending: Option<u32>,
    }

    impl Ext {
        fn new(len: usize) -> Self {
            Ext {
                mem: vec![0u8; len],
                pending: None,
            }
        }

        /// One harness step: feed the pending read, step, harvest the request.
        fn step(&mut self, sim: &mut CycleSim, bus: u32) {
            if let Some(a) = self.pending {
                let mut w = Word::new(bus);
                let nb = (bus / 8) as usize;
                for i in 0..nb {
                    let byte = self.mem.get(a as usize + i).copied().unwrap_or(0);
                    let c = i / 8;
                    let s = (i % 8) * 8;
                    w.chunks[c] |= (byte as u64) << s;
                }
                sim.set_input("dma_rdata", &w).expect("dma_rdata");
                self.pending = None;
            }
            sim.step();
            if sim.output("dma_req_valid").expect("rv").as_u64() != 0 {
                let addr = sim.output("dma_req_addr").expect("ra").as_u64() as u32;
                if sim.output("dma_req_we").expect("rw").as_u64() != 0 {
                    let data = sim.output("dma_req_data").expect("rd");
                    let nb = (bus / 8) as usize;
                    for i in 0..nb {
                        let pos = 8 * i;
                        let chunk = pos / 64;
                        let shift = (pos % 64) as u32;
                        let byte = ((data.chunks[chunk] >> shift) & 0xff) as u8;
                        if let Some(slot) = self.mem.get_mut(addr as usize + i) {
                            *slot = byte;
                        }
                    }
                } else {
                    self.pending = Some(addr);
                }
            }
        }

        /// Step until `cond` holds (bounded).
        fn run_until(
            &mut self,
            sim: &mut CycleSim,
            bus: u32,
            mut cond: impl FnMut(&CycleSim) -> bool,
        ) {
            for _ in 0..200_000 {
                if cond(sim) {
                    return;
                }
                self.step(sim, bus);
            }
            panic!("run_until: condition not met in 200k cycles");
        }
    }

    fn a_val(i: u32, k: u32) -> i8 {
        ((i * 7 + k * 3) % 13) as i8 - 6
    }
    fn w_val(k: u32, j: u32) -> i8 {
        ((k * 5 + j * 11) % 11) as i8 - 5
    }

    /// Golden 8x8x8 Int8 matmul: C[i][j] = sum_k a(i,k) * w(k,j).
    fn golden_c() -> [[i32; 8]; 8] {
        let mut c = [[0i32; 8]; 8];
        for i in 0..8u32 {
            for j in 0..8u32 {
                for k in 0..8u32 {
                    c[i as usize][j as usize] += i32::from(a_val(i, k)) * i32::from(w_val(k, j));
                }
            }
        }
        c
    }

    fn word_of(row: &Word, w: u32) -> i32 {
        let mut v = Word::new(32);
        for bit in 0..32u32 {
            let pos = w * 32 + bit;
            let chunk = (pos / 64) as usize;
            let shift = pos % 64;
            if (row.chunks[chunk] >> shift) & 1 == 1 {
                v.set_bit(bit, 1);
            }
        }
        v.as_i64() as i32
    }

    #[test]
    fn core_build_smoke() {
        let mut ctx = Context::new();
        build_core(&mut ctx, &test_cfg()).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        for _ in 0..5 {
            sim.set_input_u64("rst_n", 0).expect("rst");
            sim.step();
        }
        sim.set_input_u64("rst_n", 1).expect("rst");
        for _ in 0..5 {
            sim.step();
        }
        assert_eq!(sim.output("arr_busy").expect("b").as_u64(), 0, "idle");
        assert_eq!(sim.output("dma_busy").expect("b").as_u64(), 0, "idle");
    }

    #[test]
    fn core_dma_matmul_roundtrip() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let c = golden_c();

        // ext layout: A row-major (i outer, k inner: e = i*k_t + k) @0 (64B),
        // W row-major (k outer, j inner) @64 (64B), C row-major @128 (256B).
        // The A load writes (row = e/dma_cols, slice = e%dma_cols), so the
        // off-chip A tile must be laid out with i as the row index.
        let mut ext = Ext::new(384);
        for i in 0..8u32 {
            for k in 0..8u32 {
                ext.mem[i as usize * 8 + k as usize] = a_val(i, k) as u8;
            }
        }
        for k in 0..8u32 {
            for j in 0..8u32 {
                ext.mem[64 + k as usize * 8 + j as usize] = w_val(k, j) as u8;
            }
        }

        // reset
        for _ in 0..2 {
            sim.set_input_u64("rst_n", 0).expect("rst");
            sim.step();
        }
        sim.set_input_u64("rst_n", 1).expect("rst");
        // Identity harvest map: colinv[jp] = jp for real columns, NONE (=
        // cols) for the spare physical column.
        let cols_q = cfg.pe_cols;
        let pcols_q = cfg.phys_cols();
        let cbw_q = sdac_hdl::build::addr_bits(pcols_q);
        let mut colinv_val = 0u64;
        for jp in 0..pcols_q {
            let val = if jp < cols_q { jp } else { cols_q };
            colinv_val |= (val as u64) << (cbw_q * jp);
        }
        sim.set_input_u64("colinv", colinv_val).expect("colinv");

        // DMA load: 8x8 tile into bank `bank` at off-chip `addr`
        let dma_load = |sim: &mut CycleSim, ext: &mut Ext, bank: u64, addr: u64| {
            sim.set_input_u64("dma_go", 1).expect("dma_go");
            sim.set_input_u64("dma_op", 0).expect("dma_op");
            sim.set_input_u64("dma_bank", bank).expect("dma_bank");
            sim.set_input_u64("dma_ext", addr).expect("dma_ext");
            sim.set_input_u64("dma_rows", 8).expect("dma_rows");
            sim.set_input_u64("dma_cols", 8).expect("dma_cols");
            ext.step(sim, bus); // launch edge (first read issued for loads)
            sim.set_input_u64("dma_go", 0).expect("dma_go");
            ext.run_until(sim, bus, |s| s.output("dma_busy").expect("b").as_u64() == 1);
            ext.run_until(sim, bus, |s| s.output("dma_busy").expect("b").as_u64() == 0);
        };
        dma_load(&mut sim, &mut ext, 2, 0); // A -> A0
        dma_load(&mut sim, &mut ext, 0, 64); // W -> W0

        // compute one 8x8x8 tile; returns the busy-cycle count
        let compute = |sim: &mut CycleSim, ext: &mut Ext, zero: u64| -> u64 {
            sim.set_input_u64("arr_go", 1).expect("arr_go");
            sim.set_input_u64("arr_kt", 8).expect("arr_kt");
            sim.set_input_u64("arr_mt", 8).expect("arr_mt");
            sim.set_input_u64("arr_nt", 8).expect("arr_nt");
            sim.set_input_u64("arr_zero", zero).expect("arr_zero");
            sim.set_input_u64("arr_bank", 0).expect("arr_bank");
            sim.set_input_u64("arr_pe_test", 0).expect("arr_pe_test");
            ext.step(sim, bus); // launch edge
            sim.set_input_u64("arr_go", 0).expect("arr_go");
            ext.run_until(sim, bus, |s| s.output("arr_busy").expect("b").as_u64() == 1);
            // Count the edges taken while busy is high (= tile_cycles).
            let mut n = 0u64;
            loop {
                if sim.output("arr_busy").expect("b").as_u64() == 0 {
                    break;
                }
                ext.step(sim, bus);
                n += 1;
            }
            n
        };

        // tile_cycles(kt=8, mt=8) = kt + 2*mt + pcols - 1 = 8 + 16 + 9 - 1
        // = 32 (the stream sweeps the full physical width pcols, not the
        // 8 logical output columns).
        assert_eq!(compute(&mut sim, &mut ext, 1), 32, "tile 1");
        assert_eq!(compute(&mut sim, &mut ext, 0), 32, "tile 2 (RMW)");

        // read C rows back through the selftest port: C == 2 * (A*W)
        for i in 0..8u32 {
            sim.set_input_u64("c_rd_bank", 0).expect("c_rd_bank");
            sim.set_input_u64("c_rd_addr", i as u64).expect("c_rd_addr");
            sim.set_input_u64("c_rd_en", 1).expect("c_rd_en");
            ext.step(&mut sim, bus);
            sim.set_input_u64("c_rd_en", 0).expect("c_rd_en");
            ext.step(&mut sim, bus);
            let row = sim.output("c_rd_data").expect("crd").clone();
            for j in 0..8u32 {
                assert_eq!(
                    word_of(&row, j),
                    2 * c[i as usize][j as usize],
                    "C[{i}][{j}]"
                );
            }
        }

        // store C off-chip and check the byte pattern
        sim.set_input_u64("dma_go", 1).expect("dma_go");
        sim.set_input_u64("dma_op", 1).expect("dma_op");
        sim.set_input_u64("dma_bank", 4).expect("dma_bank");
        sim.set_input_u64("dma_ext", 128).expect("dma_ext");
        sim.set_input_u64("dma_rows", 8).expect("dma_rows");
        sim.set_input_u64("dma_cols", 8).expect("dma_cols");
        ext.step(&mut sim, bus);
        sim.set_input_u64("dma_go", 0).expect("dma_go");
        ext.run_until(&mut sim, bus, |s| {
            s.output("dma_busy").expect("b").as_u64() == 1
        });
        ext.run_until(&mut sim, bus, |s| {
            s.output("dma_busy").expect("b").as_u64() == 0
        });

        for i in 0..8u32 {
            for j in 0..8u32 {
                let off = 128 + (i * 8 + j) as usize * 4;
                let v = i32::from_le_bytes([
                    ext.mem[off],
                    ext.mem[off + 1],
                    ext.mem[off + 2],
                    ext.mem[off + 3],
                ]);
                assert_eq!(v, 2 * c[i as usize][j as usize], "ext C[{i}][{j}]");
            }
        }

        // exactly kt*mt*nt MACs per tile, two tiles
        let macs = sim.output("mac_count").expect("macs").as_u64();
        assert_eq!(macs, 2 * 8 * 8 * 8, "mac_count");
        assert!(
            sim.output("sram_count").expect("srams").as_u64() > 0,
            "sram_count"
        );
    }

    // =================================================================
    // Vector pipe golden tests (vs sdac_ir::fp, bit-exact)
    // =================================================================

    /// DMA-load a `rows x cols` block from `addr` into `bank` (op 0),
    /// waiting for the transfer to complete.
    fn v_dma_load_shape(
        sim: &mut CycleSim,
        ext: &mut Ext,
        bus: u32,
        bank: u64,
        addr: u64,
        rows: u64,
        cols: u64,
    ) {
        sim.set_input_u64("dma_go", 1).expect("dma_go");
        sim.set_input_u64("dma_op", 0).expect("dma_op");
        sim.set_input_u64("dma_bank", bank).expect("dma_bank");
        sim.set_input_u64("dma_ext", addr).expect("dma_ext");
        sim.set_input_u64("dma_rows", rows).expect("dma_rows");
        sim.set_input_u64("dma_cols", cols).expect("dma_cols");
        ext.step(sim, bus);
        sim.set_input_u64("dma_go", 0).expect("dma_go");
        ext.run_until(sim, bus, |s| s.output("dma_busy").expect("b").as_u64() == 1);
        ext.run_until(sim, bus, |s| s.output("dma_busy").expect("b").as_u64() == 0);
    }

    fn v_dma_load(sim: &mut CycleSim, ext: &mut Ext, bus: u32, bank: u64, addr: u64) {
        v_dma_load_shape(sim, ext, bus, bank, addr, 8, 8);
    }

    fn v_compute(sim: &mut CycleSim, ext: &mut Ext, bus: u32, zero: u64) {
        sim.set_input_u64("arr_go", 1).expect("arr_go");
        sim.set_input_u64("arr_kt", 8).expect("arr_kt");
        sim.set_input_u64("arr_mt", 8).expect("arr_mt");
        sim.set_input_u64("arr_nt", 8).expect("arr_nt");
        sim.set_input_u64("arr_zero", zero).expect("arr_zero");
        sim.set_input_u64("arr_bank", 0).expect("arr_bank");
        sim.set_input_u64("arr_pe_test", 0).expect("arr_pe_test");
        ext.step(sim, bus);
        sim.set_input_u64("arr_go", 0).expect("arr_go");
        ext.run_until(sim, bus, |s| s.output("arr_busy").expect("b").as_u64() == 1);
        ext.run_until(sim, bus, |s| s.output("arr_busy").expect("b").as_u64() == 0);
    }

    /// Reset, identity harvest map, DMA-load A/W, one 8x8x8 tile into C0.
    fn v_setup_c(sim: &mut CycleSim, ext: &mut Ext, bus: u32, cfg: &HwConfig) {
        for _ in 0..2 {
            sim.set_input_u64("rst_n", 0).expect("rst_n");
            sim.step();
        }
        sim.set_input_u64("rst_n", 1).expect("rst_n");
        let cols_q = cfg.pe_cols;
        let pcols_q = cfg.phys_cols();
        let cbw_q = sdac_hdl::build::addr_bits(pcols_q);
        let mut colinv_val = 0u64;
        for jp in 0..pcols_q {
            let val = if jp < cols_q { jp } else { cols_q };
            colinv_val |= (val as u64) << (cbw_q * jp);
        }
        sim.set_input_u64("colinv", colinv_val).expect("colinv");
        for i in 0..8u32 {
            for k in 0..8u32 {
                ext.mem[i as usize * 8 + k as usize] = a_val(i, k) as u8;
            }
        }
        for k in 0..8u32 {
            for j in 0..8u32 {
                ext.mem[64 + k as usize * 8 + j as usize] = w_val(k, j) as u8;
            }
        }
        v_dma_load(sim, ext, bus, 2, 0); // A -> A0
        v_dma_load(sim, ext, bus, 0, 64); // W -> W0
        v_compute(sim, ext, bus, 1);
    }

    /// Read one C row (8 words) through the selftest c_rd port.
    fn v_c_row(sim: &mut CycleSim, ext: &mut Ext, bus: u32, bank: u64, row: u64) -> Vec<i32> {
        sim.set_input_u64("c_rd_bank", bank).expect("c_rd_bank");
        sim.set_input_u64("c_rd_addr", row).expect("c_rd_addr");
        sim.set_input_u64("c_rd_en", 1).expect("c_rd_en");
        ext.step(sim, bus);
        sim.set_input_u64("c_rd_en", 0).expect("c_rd_en");
        ext.step(sim, bus);
        let r = sim.output("c_rd_data").expect("crd").clone();
        (0..8u32).map(|j| word_of(&r, j)).collect()
    }

    /// Read one A row (8 bytes) through the MBIST port (2-cycle registered).
    fn v_a_row(sim: &mut CycleSim, ext: &mut Ext, bus: u32, bank: u64, row: u64) -> Vec<i8> {
        let mask = 0xFFu64 << (bank * 8);
        sim.set_input_u64("mb_en_a", mask).expect("mb_en_a");
        sim.set_input_u64("mb_raddr", row).expect("mb_raddr");
        ext.step(sim, bus);
        sim.set_input_u64("mb_en_a", 0).expect("mb_en_a");
        ext.step(sim, bus);
        let data = sim.output("mb_rdata_a").expect("mba").clone();
        (0..8u32)
            .map(|k| {
                let pos = 8u64 * (bank * 8 + u64::from(k));
                let chunk = (pos / 64) as usize;
                let shift = (pos % 64) as u32;
                ((data.chunks[chunk] >> shift) & 0xff) as u8 as i8
            })
            .collect()
    }

    /// Read one W element (bank, physical col, row) through the MBIST port.
    fn v_w_elem(sim: &mut CycleSim, ext: &mut Ext, bus: u32, bank: u64, col: u64, row: u64) -> i32 {
        let pcols = 9u64; // test cfg: pe_cols 8 + 1 spare
        let mask = 1u64 << (bank * pcols + col);
        sim.set_input_u64("mb_en_w", mask).expect("mb_en_w");
        sim.set_input_u64("mb_raddr", row).expect("mb_raddr");
        ext.step(sim, bus);
        sim.set_input_u64("mb_en_w", 0).expect("mb_en_w");
        ext.step(sim, bus);
        let data = sim.output("mb_rdata_w").expect("mbw").clone();
        let pos = 8u64 * (bank * pcols + col);
        let chunk = (pos / 64) as usize;
        let shift = (pos % 64) as u32;
        ((data.chunks[chunk] >> shift) & 0xff) as u8 as i8 as i32
    }

    /// Launch one vector uop and wait for the pipe to return to IDLE.
    #[allow(clippy::too_many_arguments)]
    fn v_run_vec(
        sim: &mut CycleSim,
        ext: &mut Ext,
        bus: u32,
        op: u64,
        shift: u64,
        m: u64,
        n: u64,
        dst: u64,
        src: u64,
    ) {
        sim.set_input_u64("vec_go", 1).expect("vec_go");
        sim.set_input_u64("vec_op", op).expect("vec_op");
        sim.set_input_u64("vec_shift", shift).expect("vec_shift");
        sim.set_input_u64("vec_m", m).expect("vec_m");
        sim.set_input_u64("vec_n", n).expect("vec_n");
        sim.set_input_u64("vec_dst", dst).expect("vec_dst");
        sim.set_input_u64("vec_src", src).expect("vec_src");
        ext.step(sim, bus); // launch edge
        sim.set_input_u64("vec_go", 0).expect("vec_go");
        ext.run_until(sim, bus, |s| s.output("vec_busy").expect("b").as_u64() == 1);
        ext.run_until(sim, bus, |s| s.output("vec_busy").expect("b").as_u64() == 0);
    }

    #[test]
    fn core_vec_silu() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        let c = golden_c();
        v_setup_c(&mut sim, &mut ext, bus, &cfg);
        // op 1 = SiLU, C0 -> C1, 8 rows x 8 cols
        v_run_vec(&mut sim, &mut ext, bus, 1, 0, 8, 8, 5, 4);
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 1, i as u64);
            for j in 0..8u32 {
                assert_eq!(
                    row[j as usize],
                    fp::silu16(c[i as usize][j as usize]),
                    "silu C[{i}][{j}]"
                );
            }
        }
    }

    /// SiLU with the signed input rescale (the `scale_u` exponent `a`): the
    /// lane's input stage pre-clamps to the signed 23-bit range, shifts
    /// (left `a` / arithmetic right `-a`), clamps to 16 bits, and runs the
    /// LUT math — bit-exact vs `fp::silu16_scaled`. The pattern spans the
    /// Int8, 16-bit-edge, and 23-bit pre-clamp boundaries; `a = 0` re-checks
    /// the legacy identity (the plain path is `core_vec_silu`).
    #[test]
    fn core_vec_silu_scaled() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_reset(&mut sim, &mut ext, bus);
        // Int8-range values, 16-bit-edge values, and words beyond the
        // 23-bit pre-clamp (both signs).
        let pat: [i32; 16] = [
            -(1 << 23),
            -(1 << 22),
            -40000,
            -32769,
            -32768,
            -1000,
            -128,
            -1,
            0,
            1,
            127,
            1000,
            32768,
            40000,
            1 << 22,
            1 << 23,
        ];
        let words: Vec<i32> = (0..64u32).map(|idx| pat[idx as usize % 16]).collect();
        // op 1 = SiLU, C0 in place, 8x8; the exponents ride the 8-bit
        // scale_u field as two's complement (+4, -3, +8, 0).
        for a in [4i8, -3, 8, 0] {
            // Re-seed: the run overwrites C0 with its output.
            for i in 0..8u32 {
                let row: [i32; 8] = words[i as usize * 8..(i as usize + 1) * 8]
                    .try_into()
                    .expect("row");
                v_c_write_row(&mut sim, &mut ext, bus, 0, i as u64, &row);
            }
            sim.set_input_u64("vec_scale_u", a as u8 as u64)
                .expect("vec_scale_u");
            v_run_vec(&mut sim, &mut ext, bus, 1, 0, 8, 8, 4, 4);
            for i in 0..8u32 {
                let row = v_c_row(&mut sim, &mut ext, bus, 0, i as u64);
                for j in 0..8u32 {
                    let want = fp::silu16_scaled(words[(i * 8 + j) as usize], a);
                    assert_eq!(row[j as usize], want, "silu a={a} C[{i}][{j}]");
                }
            }
        }
    }

    #[test]
    fn core_vec_rmsnorm() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        let c = golden_c();
        v_setup_c(&mut sim, &mut ext, bus, &cfg);
        // op 2 = RmsNorm, C0 -> C1, 8 rows x 8 cols
        v_run_vec(&mut sim, &mut ext, bus, 2, 0, 8, 8, 5, 4);
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 1, i as u64);
            let rowin: Vec<i32> = (0..8).map(|j| c[i as usize][j as usize]).collect();
            let want = fp::rmsnorm_row(&rowin);
            for j in 0..8u32 {
                assert_eq!(row[j as usize], want[j as usize], "rms C[{i}][{j}]");
            }
        }
    }

    /// L2Norm single-shot (op 10), C0 -> C1, 8 rows x 8 cols: the RmsNorm
    /// two-pass path with the constant 2^40 COMPUTE dividend; bit-exact vs
    /// `fp::l2norm_row`.
    #[test]
    fn core_vec_l2norm() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        let c = golden_c();
        v_setup_c(&mut sim, &mut ext, bus, &cfg);
        v_run_vec(&mut sim, &mut ext, bus, 10, 0, 8, 8, 5, 4);
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 1, i as u64);
            let rowin: Vec<i32> = (0..8).map(|j| c[i as usize][j as usize]).collect();
            let want = fp::l2norm_row(&rowin);
            for j in 0..8u32 {
                assert_eq!(row[j as usize], want[j as usize], "l2 C[{i}][{j}]");
            }
        }
    }

    /// Hold reset low for two cycles, then release (the core is in reset
    /// while `rst_n` is low; registers latch nothing in the meantime).
    fn v_reset(sim: &mut CycleSim, ext: &mut Ext, bus: u32) {
        for _ in 0..2 {
            sim.set_input_u64("rst_n", 0).expect("rst_n");
            ext.step(sim, bus);
        }
        sim.set_input_u64("rst_n", 1).expect("rst_n");
    }

    /// MBIST-write one C row (8 words) of bank `bank` (0|1).
    fn v_c_write_row(
        sim: &mut CycleSim,
        ext: &mut Ext,
        bus: u32,
        bank: u64,
        row: u64,
        words: &[i32; 8],
    ) {
        for s in 0..8u64 {
            let mask = 1u64 << (bank * 8 + s);
            sim.set_input_u64("mb_en_c", mask).expect("mb_en_c");
            sim.set_input_u64("mb_wen", 1).expect("mb_wen");
            sim.set_input_u64("mb_waddr", row).expect("mb_waddr");
            sim.set_input_u64("mb_wdata", words[s as usize] as u64)
                .expect("mb_wdata");
            ext.step(sim, bus);
            sim.set_input_u64("mb_wen", 0).expect("mb_wen");
            sim.set_input_u64("mb_en_c", 0).expect("mb_en_c");
        }
    }

    /// Launch one wide-mode (flagged) vector uop and wait for IDLE.
    #[allow(clippy::too_many_arguments)]
    fn v_run_vec_mode(
        sim: &mut CycleSim,
        ext: &mut Ext,
        bus: u32,
        op: u64,
        mode: u8,
        shift: u64,
        m: u64,
        n: u64,
        dst: u64,
        src: u64,
    ) {
        sim.set_input_u64("vec_go", 1).expect("vec_go");
        sim.set_input_u64("vec_op", op).expect("vec_op");
        sim.set_input_u64("vec_flags", u64::from(mode))
            .expect("vec_flags");
        sim.set_input_u64("vec_shift", shift).expect("vec_shift");
        sim.set_input_u64("vec_m", m).expect("vec_m");
        sim.set_input_u64("vec_n", n).expect("vec_n");
        sim.set_input_u64("vec_dst", dst).expect("vec_dst");
        sim.set_input_u64("vec_src", src).expect("vec_src");
        ext.step(sim, bus); // launch edge
        sim.set_input_u64("vec_go", 0).expect("vec_go");
        sim.set_input_u64("vec_flags", 0).expect("vec_flags");
        ext.run_until(sim, bus, |s| s.output("vec_busy").expect("b").as_u64() == 1);
        ext.run_until(sim, bus, |s| s.output("vec_busy").expect("b").as_u64() == 0);
    }

    /// Launch one Flash Attention vector uop (the full input set: the row
    /// state index `row_off_c`, the A-dst row offset `row_off_a` and the
    /// `vec_pos` slot that carries d_h) and wait for IDLE.
    #[allow(clippy::too_many_arguments)]
    fn v_run_vec_flash(
        sim: &mut CycleSim,
        ext: &mut Ext,
        bus: u32,
        op: u64,
        flags: u64,
        shift: u64,
        m: u64,
        n: u64,
        dst: u64,
        src: u64,
        rowoff_a: u64,
        rowoff_c: u64,
        pos: u64,
    ) {
        sim.set_input_u64("vec_go", 1).expect("vec_go");
        sim.set_input_u64("vec_op", op).expect("vec_op");
        sim.set_input_u64("vec_flags", flags).expect("vec_flags");
        sim.set_input_u64("vec_shift", shift).expect("vec_shift");
        sim.set_input_u64("vec_m", m).expect("vec_m");
        sim.set_input_u64("vec_n", n).expect("vec_n");
        sim.set_input_u64("vec_dst", dst).expect("vec_dst");
        sim.set_input_u64("vec_src", src).expect("vec_src");
        sim.set_input_u64("vec_rowoff_a", rowoff_a)
            .expect("vec_rowoff_a");
        sim.set_input_u64("vec_rowoff_asrc", 0)
            .expect("vec_rowoff_asrc");
        sim.set_input_u64("vec_rowoff_c", rowoff_c)
            .expect("vec_rowoff_c");
        sim.set_input_u64("vec_pos", pos).expect("vec_pos");
        ext.step(sim, bus); // launch edge
        sim.set_input_u64("vec_go", 0).expect("vec_go");
        sim.set_input_u64("vec_flags", 0).expect("vec_flags");
        ext.run_until(sim, bus, |s| s.output("vec_busy").expect("b").as_u64() == 1);
        ext.run_until(sim, bus, |s| s.output("vec_busy").expect("b").as_u64() == 0);
    }

    /// Flash Attention single-row datapath (doc §2.2/§5.1): RESET + one
    /// `FlashSoftmax` + one `FlashNormalize`, bit-exact vs the fp spec. The
    /// first KV tile's alpha = 0 must zero the O_acc row on the opposite C
    /// bank (the `vec_pos` d_h mask), and the normalize must divide by the
    /// state file's l_i = Σ P8.
    #[test]
    fn core_vec_flash_softmax_normalize() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_reset(&mut sim, &mut ext, bus);

        let smx_shift: u32 = 10;
        let o_shift: u32 = 12;
        let d_h: u64 = 8;
        // One query row's score tile (small Int32 scores, as attention
        // produces): the tile max drives m_new, every P8 quantizes to 127.
        let s_row: [i32; 8] = [5, 3, -2, 0, 7, -5, 2, 1];
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &s_row); // S -> C0
        // A non-zero O_acc sentinel: the first tile's alpha = 0 rescale must
        // zero it (this is what catches a wrong d_h mask width).
        let o_init: [i32; 8] = [11, 22, 33, 44, 55, 66, 77, 88];
        v_c_write_row(&mut sim, &mut ext, bus, 1, 0, &o_init); // O_acc -> C1

        // RESET (the FS kind with VEC_FLAG_RESET): clears the row state to
        // (i32::MIN, 0). dst/src are don't-care (it goes straight to idle).
        v_run_vec_flash(
            &mut sim,
            &mut ext,
            bus,
            14,
            u64::from(VEC_FLAG_RESET),
            0,
            1,
            8,
            2,
            4,
            0,
            0,
            0,
        );

        // FlashSoftmax row 0: src = C0 (the S tile), dst = A0 (the P8 tile),
        // d_h rides vec_pos[31:24]. The rescale targets the opposite bank C1.
        let pos_fs = d_h << 24;
        v_run_vec_flash(
            &mut sim,
            &mut ext,
            bus,
            14,
            0,
            u64::from(smx_shift),
            1,
            8,
            2,
            4,
            0,
            0,
            pos_fs,
        );

        // The first tile's alpha = 0 must zero the whole O_acc row (d_h
        // words) on C1.
        let o_after = v_c_row(&mut sim, &mut ext, bus, 1, 0);
        for (j, &v) in o_after.iter().enumerate().take(8) {
            assert_eq!(v, 0, "flash rescale O_acc[{j}] (alpha = 0)");
        }

        // Stand in for the accumulating O matmul: a known O_acc row on C1.
        let o_acc: [i32; 8] = [100, -200, 300, -400, 500, -600, 700, -800];
        v_c_write_row(&mut sim, &mut ext, bus, 1, 0, &o_acc);

        // FlashNormalize row 0: src = C1 (the O_acc), dst = A0 (the o8 row),
        // shift = o_shift.
        v_run_vec_flash(
            &mut sim,
            &mut ext,
            bus,
            15,
            0,
            u64::from(o_shift),
            1,
            8,
            2,
            5,
            0,
            0,
            0,
        );

        // Expected: l_i = Σ P8 over the tile (the first tile, alpha = 0),
        // q = recip32(2^32, l_i), y = clamp8(((O_acc·q)>>16 + 64) >> (7 + o_shift)).
        let m_new = s_row.iter().max().copied().expect("max");
        let p8_sum: i64 = s_row
            .iter()
            .map(|&s| fp::flash_p8(s, m_new, smx_shift))
            .sum();
        let q = fp::recip32(1i64 << 32, p8_sum);
        let o8_row = v_a_row(&mut sim, &mut ext, bus, 0, 0);
        for j in 0..8usize {
            let want =
                ((((i64::from(o_acc[j]) * q) >> 16) + 64) >> (7 + o_shift)).clamp(-128, 127) as i8;
            assert_eq!(o8_row[j], want, "flash o8[{j}] (l_i = {p8_sum})");
        }
    }

    /// Flash Attention across two KV tiles (doc §2.2/§5.1): the row state
    /// (m_i, l_i) must accumulate across the per-row `FlashSoftmax` uops —
    /// tile 1's `l_i = ((l_i·alpha) >> 11) + Σ P8` with the alpha from the
    /// running max. Bit-exact vs `fp::FlashAttnState`.
    #[test]
    fn core_vec_flash_two_tiles() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_reset(&mut sim, &mut ext, bus);

        let smx_shift: u32 = 10;
        let o_shift: u32 = 12;
        let d_h: u64 = 8;
        // Two score tiles for one query row. Tile 1's max is below tile 0's,
        // so the running max (and alpha) exercise the rescale path.
        let s0: [i32; 8] = [5, 3, -2, 0, 7, -5, 2, 1];
        let s1: [i32; 8] = [1, 2, 3, 4, 6, -1, 0, -3];

        // RESET (clears the row state to (i32::MIN, 0)).
        v_run_vec_flash(
            &mut sim,
            &mut ext,
            bus,
            14,
            u64::from(VEC_FLAG_RESET),
            0,
            1,
            8,
            2,
            4,
            0,
            0,
            0,
        );
        let pos_fs = d_h << 24;

        // KV tile 0: S_0 -> C0, FlashSoftmax row 0.
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &s0);
        v_run_vec_flash(
            &mut sim,
            &mut ext,
            bus,
            14,
            0,
            u64::from(smx_shift),
            1,
            8,
            2,
            4,
            0,
            0,
            pos_fs,
        );

        // KV tile 1: S_1 -> C0, FlashSoftmax row 0 (state accumulates).
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &s1);
        v_run_vec_flash(
            &mut sim,
            &mut ext,
            bus,
            14,
            0,
            u64::from(smx_shift),
            1,
            8,
            2,
            4,
            0,
            0,
            pos_fs,
        );

        // Stand in for the accumulating O matmul: a known O_acc row on C1.
        let o_acc: [i32; 8] = [100, -200, 300, -400, 500, -600, 700, -800];
        v_c_write_row(&mut sim, &mut ext, bus, 1, 0, &o_acc);

        // FlashNormalize row 0.
        v_run_vec_flash(
            &mut sim,
            &mut ext,
            bus,
            15,
            0,
            u64::from(o_shift),
            1,
            8,
            2,
            5,
            0,
            0,
            0,
        );

        // Expected state after the two tiles, from the fp reference.
        let mut st = fp::FlashAttnState::new(d_h as usize);
        st.softmax_tile(&s0, smx_shift);
        st.softmax_tile(&s1, smx_shift);
        for (j, &v) in o_acc.iter().enumerate().take(d_h as usize) {
            st.o_acc[j] = i64::from(v);
        }
        let want = st.normalize(o_shift);
        let o8_row = v_a_row(&mut sim, &mut ext, bus, 0, 0);
        for j in 0..8usize {
            assert_eq!(
                o8_row[j], want[j] as i8,
                "flash 2-tile o8[{j}] (l_i = {})",
                st.l_i
            );
        }
    }

    /// Flash Attention across all 8 query rows of one tile (doc §2.2/§5.1):
    /// the row state is a per-row register file indexed by `row_off_c`, so
    /// eight `FlashSoftmax` uops (rows 0..8) must keep eight independent
    /// `(m_i, l_i)` entries, and `FlashNormalize` must read back the matching
    /// entry. Bit-exact vs `fp::FlashAttnState` per row.
    #[test]
    fn core_vec_flash_eight_rows() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_reset(&mut sim, &mut ext, bus);

        let smx_shift: u32 = 10;
        let o_shift: u32 = 12;
        let d_h: u64 = 8;
        // Eight distinct score rows (different maxima exercise the per-row
        // state independently).
        let rows: [[i32; 8]; 8] = [
            [5, 3, -2, 0, 7, -5, 2, 1],
            [1, 2, 3, 4, 6, -1, 0, -3],
            [-4, -2, 0, 1, 2, 3, 4, 5],
            [8, -8, 6, -6, 4, -4, 2, -2],
            [0, 0, 0, 0, 0, 0, 0, 0],
            [3, 3, 3, 3, 3, 3, 3, 3],
            [-7, 5, -3, 1, 0, 2, -1, 4],
            [2, -5, 7, -1, 3, 0, -4, 6],
        ];
        // Stand-in O matmul outputs (one row per query row).
        let o_accs: [[i32; 8]; 8] = [
            [100, -200, 300, -400, 500, -600, 700, -800],
            [-50, 60, -70, 80, -90, 100, -110, 120],
            [200, 200, -200, -200, 100, 100, -100, -100],
            [1, -1, 2, -2, 3, -3, 4, -4],
            [1234, -1234, 56, 78, 90, -90, 80, -70],
            [0, 0, 127, -128, 5000, -5000, 1, -1],
            [-300, 200, -100, 50, 0, 0, 7, -7],
            [42, -42, 42, -42, 42, -42, 42, -42],
        ];

        // RESET.
        v_run_vec_flash(
            &mut sim,
            &mut ext,
            bus,
            14,
            u64::from(VEC_FLAG_RESET),
            0,
            1,
            8,
            2,
            4,
            0,
            0,
            0,
        );
        let pos_fs = d_h << 24;

        // Eight FlashSoftmax uops (rows 0..8): S row r -> C0 row r, state
        // entry r (`row_off_c`), P8 tile out to A0 row r (`row_off_a`),
        // O_acc rescale on C1 row r (alpha = 0 zeroes it).
        for r in 0..8u64 {
            v_c_write_row(&mut sim, &mut ext, bus, 0, r, &rows[r as usize]);
            v_run_vec_flash(
                &mut sim,
                &mut ext,
                bus,
                14,
                0,
                u64::from(smx_shift),
                1,
                8,
                2,
                4,
                r,
                r,
                pos_fs,
            );
        }
        // Eight O_acc rows (the stand-in O matmul outputs) on C1.
        for r in 0..8u64 {
            v_c_write_row(&mut sim, &mut ext, bus, 1, r, &o_accs[r as usize]);
        }
        // Eight FlashNormalize uops (rows 0..8): O_acc from C1 row r
        // (`row_off_c`), o8 to A0 row r (`row_off_a` — the A-write row).
        for r in 0..8u64 {
            v_run_vec_flash(
                &mut sim,
                &mut ext,
                bus,
                15,
                0,
                u64::from(o_shift),
                1,
                8,
                2,
                5,
                r,
                r,
                0,
            );
        }

        // Expected per row from the fp reference.
        for r in 0..8usize {
            let mut st = fp::FlashAttnState::new(d_h as usize);
            st.softmax_tile(&rows[r], smx_shift);
            for j in 0..d_h as usize {
                st.o_acc[j] = i64::from(o_accs[r][j]);
            }
            let want = st.normalize(o_shift);
            let o8_row = v_a_row(&mut sim, &mut ext, bus, 0, r as u64);
            for j in 0..8usize {
                assert_eq!(
                    o8_row[j], want[j] as i8,
                    "flash 8-row o8[{r}][{j}] (l_i = {})",
                    st.l_i
                );
            }
        }
    }

    /// Wide-strip RmsNorm (n = 16 on the 8-lane pipe, 2 strips), driven by
    /// the per-row flag protocol; bit-exact vs `fp::rmsnorm_row`. The row
    /// scalar (ss, then r) must be held in pipe registers across strip uops.
    #[test]
    fn core_vec_rmsnorm_wide() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(64);
        v_reset(&mut sim, &mut ext, bus);
        let x: Vec<i32> = [3, -3, 3, -3, 0, 0, 5, -5, 2, -2, 1, -1, 0, 4, -4, 6].to_vec();
        let strip_a: [i32; 8] = x[0..8].try_into().expect("strip");
        let strip_b: [i32; 8] = x[8..16].try_into().expect("strip");
        // Dirty the accumulator, then RESET (the protocol's row start).
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_a);
        v_run_vec_mode(&mut sim, &mut ext, bus, 2, VEC_FLAG_ACCUM, 0, 1, 8, 5, 4);
        v_run_vec_mode(&mut sim, &mut ext, bus, 2, VEC_FLAG_RESET, 0, 1, 8, 5, 4);
        // Pass 1: accumulate ss over both strips (C0 row 0 holds one strip
        // at a time, as the scheduler's C-strip loads stream it).
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_a);
        v_run_vec_mode(&mut sim, &mut ext, bus, 2, VEC_FLAG_ACCUM, 0, 1, 8, 5, 4);
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_b);
        v_run_vec_mode(&mut sim, &mut ext, bus, 2, VEC_FLAG_ACCUM, 0, 1, 8, 5, 4);
        // One division + isqrt per row; the dividend carries the full row
        // width n = 16.
        v_run_vec_mode(&mut sim, &mut ext, bus, 2, VEC_FLAG_COMPUTE, 0, 1, 16, 5, 4);
        // Pass 2: scale + store each strip (output to C1).
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_a);
        v_run_vec_mode(&mut sim, &mut ext, bus, 2, VEC_FLAG_APPLY, 0, 1, 8, 5, 4);
        let ya = v_c_row(&mut sim, &mut ext, bus, 1, 0);
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_b);
        v_run_vec_mode(&mut sim, &mut ext, bus, 2, VEC_FLAG_APPLY, 0, 1, 8, 5, 4);
        let yb = v_c_row(&mut sim, &mut ext, bus, 1, 0);
        let want = fp::rmsnorm_row(&x);
        for j in 0..8u32 {
            assert_eq!(ya[j as usize], want[j as usize], "rms wide A[{j}]");
            assert_eq!(yb[j as usize], want[(8 + j) as usize], "rms wide B[{j}]");
        }
    }

    /// Wide-strip L2Norm (n = 16 on the 8-lane pipe, 2 strips) driven by
    /// the per-row flag protocol; bit-exact vs `fp::l2norm_row`. The row
    /// scalar (ss, then r) must be held in pipe registers across strip
    /// uops; the COMPUTE dividend is the constant 2^40 (the full row width
    /// n = 16 is carried by the uop but unused by the pipe).
    #[test]
    fn core_vec_l2norm_wide() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(64);
        v_reset(&mut sim, &mut ext, bus);
        // A 64 spike (a zero floor case would not exercise the divider)
        // plus mixed-sign tail elements: the unit-vector image is 0 for the
        // positive fractions, -1 for the negative ones.
        let x: Vec<i32> = [64, 0, 0, 0, 0, 0, 0, 0, -32, 3, -3, 5, -5, 1, -1, 2].to_vec();
        let strip_a: [i32; 8] = x[0..8].try_into().expect("strip");
        let strip_b: [i32; 8] = x[8..16].try_into().expect("strip");
        // Dirty the accumulator, then RESET (the protocol's row start).
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_a);
        v_run_vec_mode(&mut sim, &mut ext, bus, 10, VEC_FLAG_ACCUM, 0, 1, 8, 5, 4);
        v_run_vec_mode(&mut sim, &mut ext, bus, 10, VEC_FLAG_RESET, 0, 1, 8, 5, 4);
        // Pass 1: accumulate ss over both strips.
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_a);
        v_run_vec_mode(&mut sim, &mut ext, bus, 10, VEC_FLAG_ACCUM, 0, 1, 8, 5, 4);
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_b);
        v_run_vec_mode(&mut sim, &mut ext, bus, 10, VEC_FLAG_ACCUM, 0, 1, 8, 5, 4);
        // One division + isqrt per row; the dividend is the constant 2^40.
        v_run_vec_mode(
            &mut sim,
            &mut ext,
            bus,
            10,
            VEC_FLAG_COMPUTE,
            0,
            1,
            16,
            5,
            4,
        );
        // Pass 2: scale + store each strip (output to C1).
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_a);
        v_run_vec_mode(&mut sim, &mut ext, bus, 10, VEC_FLAG_APPLY, 0, 1, 8, 5, 4);
        let ya = v_c_row(&mut sim, &mut ext, bus, 1, 0);
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_b);
        v_run_vec_mode(&mut sim, &mut ext, bus, 10, VEC_FLAG_APPLY, 0, 1, 8, 5, 4);
        let yb = v_c_row(&mut sim, &mut ext, bus, 1, 0);
        let want = fp::l2norm_row(&x);
        for j in 0..8u32 {
            assert_eq!(ya[j as usize], want[j as usize], "l2 wide A[{j}]");
            assert_eq!(yb[j as usize], want[(8 + j) as usize], "l2 wide B[{j}]");
        }
        // Sanity: the mix is genuinely 0/-1 (the unit-vector image), so the
        // lane path ran on both signs, not a stuck value.
        assert!(want.iter().any(|&v| v == -1) && want.iter().all(|&v| v == -1 || v == 0));
    }

    /// Wide-strip Softmax (n = 16 on the 8-lane pipe, 2 strips) through the
    /// 5-phase protocol (RESET / ACCUM x2 / ACCUM_SE x2 / COMPUTE / APPLY
    /// x2); bit-exact vs `fp::softmax_row`.
    #[test]
    fn core_vec_softmax_wide() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(64);
        v_reset(&mut sim, &mut ext, bus);
        // Int32 row with a wide spread (softmax reads the full word).
        let x: Vec<i32> = (0..16u32)
            .map(|i| (((i * 26544) % 130001) as i32) - 65000)
            .collect();
        let strip_a: [i32; 8] = x[0..8].try_into().expect("strip");
        let strip_b: [i32; 8] = x[8..16].try_into().expect("strip");
        v_run_vec_mode(&mut sim, &mut ext, bus, 3, VEC_FLAG_RESET, 14, 1, 16, 2, 4);
        // Pass 1: global row max across both strips.
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_a);
        v_run_vec_mode(&mut sim, &mut ext, bus, 3, VEC_FLAG_ACCUM, 14, 1, 8, 2, 4);
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_b);
        v_run_vec_mode(&mut sim, &mut ext, bus, 3, VEC_FLAG_ACCUM, 14, 1, 8, 2, 4);
        // Pass 2: global exp sum across both strips.
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_a);
        v_run_vec_mode(
            &mut sim,
            &mut ext,
            bus,
            3,
            VEC_FLAG_ACCUM_SE,
            14,
            1,
            8,
            2,
            4,
        );
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_b);
        v_run_vec_mode(
            &mut sim,
            &mut ext,
            bus,
            3,
            VEC_FLAG_ACCUM_SE,
            14,
            1,
            8,
            2,
            4,
        );
        // One division per row (no isqrt); q held in the divider register.
        v_run_vec_mode(
            &mut sim,
            &mut ext,
            bus,
            3,
            VEC_FLAG_COMPUTE,
            14,
            1,
            16,
            2,
            4,
        );
        // Pass 3: normalize + store each strip to A0.
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_a);
        v_run_vec_mode(&mut sim, &mut ext, bus, 3, VEC_FLAG_APPLY, 14, 1, 8, 2, 4);
        let ya = v_a_row(&mut sim, &mut ext, bus, 0, 0);
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &strip_b);
        v_run_vec_mode(&mut sim, &mut ext, bus, 3, VEC_FLAG_APPLY, 14, 1, 8, 2, 4);
        let yb = v_a_row(&mut sim, &mut ext, bus, 0, 0);
        let want = fp::softmax_row(&x, 14);
        for j in 0..8u32 {
            assert_eq!(ya[j as usize], want[j as usize] as i8, "smx wide A[{j}]");
            assert_eq!(
                yb[j as usize],
                want[(8 + j) as usize] as i8,
                "smx wide B[{j}]"
            );
        }
    }

    #[test]
    fn core_vec_transpose() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        let c = golden_c();
        v_setup_c(&mut sim, &mut ext, bus, &cfg);
        // op 4 = Transpose, C0 -> C1, 8x8
        v_run_vec(&mut sim, &mut ext, bus, 4, 0, 8, 8, 5, 4);
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 1, i as u64);
            for j in 0..8u32 {
                // C1[i][j] == C0[j][i]
                assert_eq!(row[j as usize], c[j as usize][i as usize], "tr C[{i}][{j}]");
            }
        }
    }

    #[test]
    fn core_vec_scale_shift() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        let c = golden_c();
        v_setup_c(&mut sim, &mut ext, bus, &cfg);
        // op 0 = ScaleShift, C0 -> A0, shift 5, add 0, out 8 bits
        // (bank ids are the microcode ids: A0 = 2)
        v_run_vec(&mut sim, &mut ext, bus, 0, 5, 8, 8, 2, 4);
        for i in 0..8u32 {
            let row = v_a_row(&mut sim, &mut ext, bus, 0, i as u64);
            for j in 0..8u32 {
                let want = fp::scale_shift(c[i as usize][j as usize], 5, 0, 8) as i8;
                assert_eq!(row[j as usize], want, "ss A[{i}][{j}]");
            }
        }
    }

    #[test]
    fn core_vec_softmax() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        let c = golden_c();
        v_setup_c(&mut sim, &mut ext, bus, &cfg);
        // op 3 = Softmax, C0 -> A0, shift 14, 8 rows x 8 cols (A0 = 2)
        v_run_vec(&mut sim, &mut ext, bus, 3, 14, 8, 8, 2, 4);
        for i in 0..8u32 {
            let row = v_a_row(&mut sim, &mut ext, bus, 0, i as u64);
            let rowin: Vec<i32> = (0..8).map(|j| c[i as usize][j as usize]).collect();
            let want = fp::softmax_row(&rowin, 14);
            for j in 0..8u32 {
                assert_eq!(row[j as usize], want[j as usize] as i8, "smx A[{i}][{j}]");
            }
        }
    }

    /// The decode softmax shape: a legacy single-shot Softmax whose `flags`
    /// carry `FLAG_KV_MASK` ALONE (mode 0 + the KV bound — the form the uop
    /// validator admits). The mode discriminators must mask the KV bit off
    /// before comparing: the uop has to run the full legacy flow (launch
    /// row-state reset included, then P1 -> P2 -> DIV -> P3 with the A
    /// write) and land `fp::softmax_row` over the row whose unpopulated
    /// columns (`>= pos_offset + m`) read as the `i32::MIN` sentinel.
    /// Classifying `flags = 0x20` as wide-strip mode instead exits the FSM
    /// after P1 (no `se`, no divider, no write), which silently corrupts
    /// every downstream consumer of the attention weights.
    #[test]
    fn core_vec_softmax_kv_mask() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_setup_c(&mut sim, &mut ext, bus, &cfg);
        // A decode-shaped score row in C0 row 0: a varied pattern with a
        // tail the KV bound must drop.
        let row: [i32; 8] = [96, -128, 64, 0, 31, -64, 127, -127];
        v_c_write_row(&mut sim, &mut ext, bus, 0, 0, &row);
        // Golden: the masked columns (j >= pos_offset + m = 6) read as the
        // pipe's `i32::MIN` sentinel.
        let mut rowin: Vec<i32> = row.to_vec();
        rowin[6] = i32::MIN;
        rowin[7] = i32::MIN;
        let want = fp::softmax_row(&rowin, 6);
        // Legacy Softmax (op 3) with the KV bound at pos_offset 5
        // (kv_bound = 5 + m 1 = 6), C0 -> A0, 1 row x 8 cols.
        sim.set_input_u64("pos_offset", 5).expect("pos_offset");
        v_run_vec_mode(&mut sim, &mut ext, bus, 3, FLAG_KV_MASK, 6, 1, 8, 2, 4);
        let got = v_a_row(&mut sim, &mut ext, bus, 0, 0);
        for j in 0..8u32 {
            assert_eq!(got[j as usize] as i32, want[j as usize], "smx kv A[0][{j}]");
        }
    }

    #[test]
    fn core_vec_swiglu() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        let c = golden_c();
        v_setup_c(&mut sim, &mut ext, bus, &cfg);
        // A0 currently holds the A operand (a_val) row-major; SwiGLU reads
        // u from A0 (same bank it writes) and g from C0.
        let mut u = [[0i8; 8]; 8];
        for (i, row) in u.iter_mut().enumerate() {
            for (j, cell) in row.iter_mut().enumerate() {
                *cell = a_val(i as u32, j as u32);
            }
        }
        // op 5 = SwiGLU, g=C0, u=A0, dst=A0, 8 rows x 8 cols (A0 = 2)
        v_run_vec(&mut sim, &mut ext, bus, 5, 0, 8, 8, 2, 4);
        for i in 0..8u32 {
            let row = v_a_row(&mut sim, &mut ext, bus, 0, i as u64);
            for j in 0..8u32 {
                let g = c[i as usize][j as usize];
                let want = fp::swiglu(g, i32::from(u[i as usize][j as usize]));
                assert_eq!(row[j as usize], want as i8, "swi A[{i}][{j}]");
            }
        }
    }

    #[test]
    fn core_vec_extend() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        // A0 holds a_val (8x8) after the shared setup; C0 holds the matmul
        // result (irrelevant here).
        v_setup_c(&mut sim, &mut ext, bus, &cfg);
        // op 6 = Extend, A0 (src = 2) -> C1 (dst = 5), 8 rows x 8 cols:
        // C1[i][j] = sext(A0[i][j]), no math
        v_run_vec(&mut sim, &mut ext, bus, 6, 0, 8, 8, 5, 2);
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 1, i as u64);
            for j in 0..8u32 {
                assert_eq!(
                    row[j as usize],
                    i32::from(a_val(i, j)),
                    "extend C1[{i}][{j}]"
                );
            }
        }
    }

    /// MBIST-write one A row (8 bytes) of bank `bank` (0|1), one slice per
    /// step (the shared mb_wdata byte feeds every enabled slice alike).
    fn v_a_write_row(
        sim: &mut CycleSim,
        ext: &mut Ext,
        bus: u32,
        bank: u64,
        row: u64,
        bytes: &[i8; 8],
    ) {
        for k in 0..8u64 {
            let mask = 1u64 << (bank * 8 + k);
            sim.set_input_u64("mb_en_a", mask).expect("mb_en_a");
            sim.set_input_u64("mb_wen", 1).expect("mb_wen");
            sim.set_input_u64("mb_waddr", row).expect("mb_waddr");
            sim.set_input_u64("mb_wdata", bytes[k as usize] as u8 as u64)
                .expect("mb_wdata");
            ext.step(sim, bus);
            sim.set_input_u64("mb_wen", 0).expect("mb_wen");
            sim.set_input_u64("mb_en_a", 0).expect("mb_en_a");
        }
    }

    /// Launch a RoPE vector uop (op 8) with its three parameter fields and
    /// wait for the pipe to return to IDLE.
    #[allow(clippy::too_many_arguments)]
    fn v_run_vec_rope(
        sim: &mut CycleSim,
        ext: &mut Ext,
        bus: u32,
        m: u64,
        n: u64,
        bank: u64,
        kt: u64,
        koff: u64,
        pos: u64,
    ) {
        sim.set_input_u64("vec_go", 1).expect("vec_go");
        sim.set_input_u64("vec_op", 8).expect("vec_op");
        sim.set_input_u64("vec_shift", 0).expect("vec_shift");
        sim.set_input_u64("vec_m", m).expect("vec_m");
        sim.set_input_u64("vec_n", n).expect("vec_n");
        sim.set_input_u64("vec_dst", bank).expect("vec_dst");
        sim.set_input_u64("vec_src", bank).expect("vec_src");
        sim.set_input_u64("vec_kt", kt).expect("vec_kt");
        sim.set_input_u64("vec_koff", koff).expect("vec_koff");
        sim.set_input_u64("vec_pos", pos).expect("vec_pos");
        ext.step(sim, bus); // launch edge
        sim.set_input_u64("vec_go", 0).expect("vec_go");
        sim.set_input_u64("vec_kt", 0).expect("vec_kt");
        sim.set_input_u64("vec_koff", 0).expect("vec_koff");
        sim.set_input_u64("vec_pos", 0).expect("vec_pos");
        ext.run_until(sim, bus, |s| s.output("vec_busy").expect("b").as_u64() == 1);
        ext.run_until(sim, bus, |s| s.output("vec_busy").expect("b").as_u64() == 0);
    }

    /// Int8 test pattern over [-128, 127] (hits both signs and the extremes;
    /// the wrapping cast maps 0..256 onto the full signed range).
    fn r2_val(i: u32, j: u32) -> i8 {
        ((i * 31 + j * 17) % 256) as i8
    }

    #[test]
    fn core_vec_relu2() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_reset(&mut sim, &mut ext, bus);
        // Seed C0 with the pattern as sign-extended Int8 words.
        for i in 0..8u32 {
            let words: [i32; 8] = (0..8)
                .map(|j| i32::from(r2_val(i, j)))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            v_c_write_row(&mut sim, &mut ext, bus, 0, i as u64, &words);
        }
        // op 7 = Relu2, C0 in place, shift 7.
        v_run_vec(&mut sim, &mut ext, bus, 7, 7, 8, 8, 4, 4);
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 0, i as u64);
            for j in 0..8u32 {
                let want = fp::relu2(i32::from(r2_val(i, j)), 7);
                assert_eq!(row[j as usize], want, "relu2 C[{i}][{j}]");
            }
        }
        // Re-seed and run shift 0 (no round constant, clamp x^2 directly).
        for i in 0..8u32 {
            let words: [i32; 8] = (0..8)
                .map(|j| i32::from(r2_val(i + 1, j + 1)))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            v_c_write_row(&mut sim, &mut ext, bus, 0, i as u64, &words);
        }
        v_run_vec(&mut sim, &mut ext, bus, 7, 0, 8, 8, 4, 4);
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 0, i as u64);
            for j in 0..8u32 {
                let want = fp::relu2(i32::from(r2_val(i + 1, j + 1)), 0);
                assert_eq!(row[j as usize], want, "relu2 s0 C[{i}][{j}]");
            }
        }
    }

    #[test]
    fn core_vec_rope() {
        rope_at_base(fp::ROPE_THETA_BASE);
    }

    /// The FREQ ROM is built at the config's `rope_freq_base`: the pipe
    /// rotates at the model's spectrum (BitNet b1.58's 500000), bit-exact
    /// against the golden's `rope_row` at the same base.
    #[test]
    fn core_vec_rope_custom_base() {
        rope_at_base(500_000.0);
    }

    fn rope_at_base(base: f64) {
        let mut cfg = test_cfg();
        cfg.rope_freq_base = base;
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_reset(&mut sim, &mut ext, bus);
        // Seed A0 with the pattern; d_h = 8 -> FREQ class kt = log2(8/2) = 2.
        for i in 0..8u32 {
            let bytes: [i8; 8] = (0..8)
                .map(|j| r2_val(i, j))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            v_a_write_row(&mut sim, &mut ext, bus, 0, i as u64, &bytes);
        }
        // Full RoPE (koff = d_h = 8), pos_offset = 5: pos = row + 5.
        v_run_vec_rope(&mut sim, &mut ext, bus, 8, 8, 2, 2, 8, 5);
        for i in 0..8u32 {
            let row = v_a_row(&mut sim, &mut ext, bus, 0, i as u64);
            let in_row: Vec<i32> = (0..8).map(|j| i32::from(r2_val(i, j))).collect();
            let want = fp::rope_row(&in_row, i + 5, 8, 8, base);
            for j in 0..8u32 {
                assert_eq!(row[j as usize], want[j as usize] as i8, "rope A[{i}][{j}]");
            }
        }
        // Partial RoPE (koff = 4): pairs (0,1), (2,3) rotate, the rest
        // pass through untouched.
        for i in 0..8u32 {
            let bytes: [i8; 8] = (0..8)
                .map(|j| r2_val(i + 2, j))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            v_a_write_row(&mut sim, &mut ext, bus, 0, i as u64, &bytes);
        }
        v_run_vec_rope(&mut sim, &mut ext, bus, 8, 8, 2, 2, 4, 0);
        for i in 0..8u32 {
            let row = v_a_row(&mut sim, &mut ext, bus, 0, i as u64);
            let in_row: Vec<i32> = (0..8).map(|j| i32::from(r2_val(i + 2, j))).collect();
            let want = fp::rope_row(&in_row, i, 8, 4, base);
            for j in 0..8u32 {
                assert_eq!(row[j as usize], want[j as usize] as i8, "rope4 A[{i}][{j}]");
            }
        }
    }

    #[test]
    fn core_vec_add() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_reset(&mut sim, &mut ext, bus);
        // Two distinct patterns, one per A bank (in1 = A1, in2/dst = A0).
        for i in 0..8u32 {
            let a: [i8; 8] = (0..8)
                .map(|j| r2_val(i, j))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            let b: [i8; 8] = (0..8)
                .map(|j| r2_val(i + 3, j + 1))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            v_a_write_row(&mut sim, &mut ext, bus, 0, i as u64, &a);
            v_a_write_row(&mut sim, &mut ext, bus, 1, i as u64, &b);
        }
        // op 9 = Add, dst = A0 (2), src = A1 (3).
        v_run_vec(&mut sim, &mut ext, bus, 9, 0, 8, 8, 2, 3);
        for i in 0..8u32 {
            let row = v_a_row(&mut sim, &mut ext, bus, 0, i as u64);
            for j in 0..8u32 {
                let want = fp::add8(i32::from(r2_val(i, j)), i32::from(r2_val(i + 3, j + 1))) as i8;
                assert_eq!(row[j as usize], want, "add A0[{i}][{j}]");
            }
            // in1 bank is untouched.
            let b = v_a_row(&mut sim, &mut ext, bus, 1, i as u64);
            for j in 0..8u32 {
                assert_eq!(
                    b[j as usize],
                    r2_val(i + 3, j + 1),
                    "add A1 intact [{i}][{j}]"
                );
            }
        }
    }

    #[test]
    fn core_vec_sub() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_reset(&mut sim, &mut ext, bus);
        // A0 (in2, dst) and A1 (in1, src) with the Add test patterns.
        for i in 0..8u32 {
            let a: [i8; 8] = (0..8)
                .map(|j| r2_val(i, j))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            let b: [i8; 8] = (0..8)
                .map(|j| r2_val(i + 3, j + 1))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            v_a_write_row(&mut sim, &mut ext, bus, 0, i as u64, &a);
            v_a_write_row(&mut sim, &mut ext, bus, 1, i as u64, &b);
        }
        // op 11 = Sub, dst = A0 (2) = in2, src = A1 (3) = in1: y = in1 - in2.
        v_run_vec(&mut sim, &mut ext, bus, 11, 0, 8, 8, 2, 3);
        for i in 0..8u32 {
            let row = v_a_row(&mut sim, &mut ext, bus, 0, i as u64);
            for j in 0..8u32 {
                let want = fp::sub8(i32::from(r2_val(i + 3, j + 1)), i32::from(r2_val(i, j))) as i8;
                assert_eq!(row[j as usize], want, "sub A0[{i}][{j}]");
            }
            // The in1 bank is untouched.
            let b = v_a_row(&mut sim, &mut ext, bus, 1, i as u64);
            for j in 0..8u32 {
                assert_eq!(
                    b[j as usize],
                    r2_val(i + 3, j + 1),
                    "sub A1 intact [{i}][{j}]"
                );
            }
        }
    }

    #[test]
    fn core_vec_scale() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_reset(&mut sim, &mut ext, bus);
        // Seed C0 with the pattern as sign-extended Int8 words (full range).
        for i in 0..8u32 {
            let words: [i32; 8] = (0..8)
                .map(|j| i32::from(r2_val(i, j)))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            v_c_write_row(&mut sim, &mut ext, bus, 0, i as u64, &words);
        }
        // op 12 = Scale, C0 in place, factor u = 200 (~1.5625x; clamps).
        sim.set_input_u64("vec_scale_u", 200).expect("vec_scale_u");
        v_run_vec(&mut sim, &mut ext, bus, 12, 0, 8, 8, 4, 4);
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 0, i as u64);
            for j in 0..8u32 {
                let want = fp::scale8(i32::from(r2_val(i, j)), 200);
                assert_eq!(row[j as usize], want, "scale u200 C[{i}][{j}]");
            }
        }
        // u = 1: floor(x/128) -> -1 for every negative x, 0 otherwise
        // (the GDN decay image; exercises the arithmetic shift).
        sim.set_input_u64("vec_scale_u", 1).expect("vec_scale_u");
        v_run_vec(&mut sim, &mut ext, bus, 12, 0, 8, 8, 4, 4);
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 0, i as u64);
            for j in 0..8u32 {
                let want = fp::scale8(i32::from(r2_val(i, j)), 1);
                assert_eq!(row[j as usize], want, "scale u1 C[{i}][{j}]");
            }
        }
    }

    /// Conv1D test patterns (wrapping casts spread the values over Int8).
    fn cv_x(i: u32, j: u32) -> i8 {
        ((i * 13 + j * 7 + 1) % 251) as i8
    }
    fn cv_w(j: u32, s: u32) -> i8 {
        ((j * 29 + s * 11 + 5) % 253) as i8
    }

    #[test]
    fn core_vec_conv1d() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_reset(&mut sim, &mut ext, bus);
        // x: 8x8 Int8 in C0 (bank 4), sign-extended words.
        for i in 0..8u32 {
            let words: [i32; 8] = (0..8)
                .map(|j| i32::from(cv_x(i, j)))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            v_c_write_row(&mut sim, &mut ext, bus, 0, i as u64, &words);
        }
        // Weights: K=4 x n=8 Int8 in A0 (bank 2, mirrored on C0), rows 0..3.
        for j in 0..4u32 {
            let bytes: [i8; 8] = (0..8)
                .map(|s| cv_w(j, s))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            v_a_write_row(&mut sim, &mut ext, bus, 0, j as u64, &bytes);
        }
        // op 13 = Conv1D, K = shift = 4, C0 -> C1, 8x8 (zero padding below
        // row 0; the delay rows start cleared at launch).
        v_run_vec(&mut sim, &mut ext, bus, 13, 4, 8, 8, 5, 4);
        let mut xf = Vec::with_capacity(64);
        for i in 0..8u32 {
            for j in 0..8u32 {
                xf.push(i32::from(cv_x(i, j)));
            }
        }
        let mut wf = Vec::with_capacity(32);
        for j in 0..4u32 {
            for s in 0..8u32 {
                wf.push(i32::from(cv_w(j, s)));
            }
        }
        let want = fp::conv1d(&xf, 8, 8, &wf, 4);
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 1, i as u64);
            for j in 0..8u32 {
                assert_eq!(
                    row[j as usize],
                    want[(i * 8 + j) as usize],
                    "conv C1[{i}][{j}]"
                );
            }
        }
        // The x bank and the weight A rows are untouched.
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 0, i as u64);
            for j in 0..8u32 {
                assert_eq!(
                    row[j as usize],
                    i32::from(cv_x(i, j)),
                    "conv C0 intact [{i}][{j}]"
                );
            }
        }
        for j in 0..4u32 {
            let row = v_a_row(&mut sim, &mut ext, bus, 0, j as u64);
            for s in 0..8u32 {
                assert_eq!(row[s as usize], cv_w(j, s), "conv A0[{j}][{s}]");
            }
        }
    }

    #[test]
    fn core_vec_conv1d_k1_inplace() {
        // K = 1: y = clamp8(x * w0) in place on the C bank (the read happens
        // at launch / each row advance, the write at the row's final chunk —
        // a different row on every edge, like the in-place SiLU).
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_reset(&mut sim, &mut ext, bus);
        for i in 0..8u32 {
            let words: [i32; 8] = (0..8)
                .map(|j| i32::from(cv_x(i, j)))
                .collect::<Vec<_>>()
                .try_into()
                .expect("row");
            v_c_write_row(&mut sim, &mut ext, bus, 0, i as u64, &words);
        }
        let bytes: [i8; 8] = (0..8)
            .map(|s| cv_w(0, s))
            .collect::<Vec<_>>()
            .try_into()
            .expect("row");
        v_a_write_row(&mut sim, &mut ext, bus, 0, 0, &bytes);
        // op 13 = Conv1D, K = 1, C0 in place.
        v_run_vec(&mut sim, &mut ext, bus, 13, 1, 8, 8, 4, 4);
        let mut xf = Vec::with_capacity(64);
        for i in 0..8u32 {
            for j in 0..8u32 {
                xf.push(i32::from(cv_x(i, j)));
            }
        }
        let wf: Vec<i32> = (0..8u32).map(|s| i32::from(cv_w(0, s))).collect();
        let want = fp::conv1d(&xf, 8, 8, &wf, 1);
        for i in 0..8u32 {
            let row = v_c_row(&mut sim, &mut ext, bus, 0, i as u64);
            for j in 0..8u32 {
                assert_eq!(
                    row[j as usize],
                    want[(i * 8 + j) as usize],
                    "conv K1 C0[{i}][{j}]"
                );
            }
        }
    }

    #[test]
    fn core_dma_a_store() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_setup_c(&mut sim, &mut ext, bus, &cfg);
        // A-store A0 (bank 2, op 1) -> ext@256: the full 8-byte row per row,
        // row-major; the uop `cols` field is ignored, as for C stores.
        sim.set_input_u64("dma_go", 1).expect("dma_go");
        sim.set_input_u64("dma_op", 1).expect("dma_op");
        sim.set_input_u64("dma_bank", 2).expect("dma_bank");
        sim.set_input_u64("dma_ext", 256).expect("dma_ext");
        sim.set_input_u64("dma_rows", 8).expect("dma_rows");
        sim.set_input_u64("dma_cols", 8).expect("dma_cols");
        ext.step(&mut sim, bus); // launch edge
        sim.set_input_u64("dma_go", 0).expect("dma_go");
        ext.run_until(&mut sim, bus, |s| {
            s.output("dma_busy").expect("b").as_u64() == 1
        });
        ext.run_until(&mut sim, bus, |s| {
            s.output("dma_busy").expect("b").as_u64() == 0
        });
        // Layout: one full bus beat per row (8 row bytes at the beat start,
        // zero-padded), stride = chm_a * bus/8 = 16 bytes.
        for i in 0..8u32 {
            for k in 0..8u32 {
                assert_eq!(
                    ext.mem[256 + i as usize * 16 + k as usize],
                    a_val(i, k) as u8,
                    "a-store [{i}][{k}]"
                );
            }
        }
    }

    #[test]
    fn core_a_load_store_roundtrip_bus64() {
        // A-load x into A0, A-store A0 back: roundtrip at bus=64 (one 8-byte
        // beat per row, no zero padding). Guards the A-store chunk builder
        // against dropping bytes of the row (it must copy all 4 byte
        // positions of every 32-bit word, not just `bbytes/4`).
        let mut cfg = test_cfg();
        cfg.dma_bus_bits = 64;
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        // Fill ext[0..64] with a_val.
        for i in 0..8u32 {
            for k in 0..8u32 {
                ext.mem[i as usize * 8 + k as usize] = a_val(i, k) as u8;
            }
        }
        // Reset.
        for _ in 0..2 {
            sim.set_input_u64("rst_n", 0).expect("rst");
            sim.step();
        }
        sim.set_input_u64("rst_n", 1).expect("rst");
        // A-load A0 (bank 2) from ext@0, 8x8.
        v_dma_load(&mut sim, &mut ext, bus, 2, 0);
        // A-store A0 (bank 2) to ext@256, 8x8.
        sim.set_input_u64("dma_go", 1).expect("dma_go");
        sim.set_input_u64("dma_op", 1).expect("dma_op");
        sim.set_input_u64("dma_bank", 2).expect("dma_bank");
        sim.set_input_u64("dma_ext", 256).expect("dma_ext");
        sim.set_input_u64("dma_rows", 8).expect("dma_rows");
        sim.set_input_u64("dma_cols", 8).expect("dma_cols");
        ext.step(&mut sim, bus);
        sim.set_input_u64("dma_go", 0).expect("dma_go");
        ext.run_until(&mut sim, bus, |s| {
            s.output("dma_busy").expect("b").as_u64() == 1
        });
        ext.run_until(&mut sim, bus, |s| {
            s.output("dma_busy").expect("b").as_u64() == 0
        });
        for i in 0..8u32 {
            for k in 0..8u32 {
                let got = ext.mem[256 + i as usize * 8 + k as usize];
                let want = a_val(i, k) as u8;
                assert_eq!(got, want, "a-roundtrip bus64 [{i}][{k}]");
            }
        }
    }

    #[test]
    fn core_swiglu_partial_width_stages_exact() {
        // Core-level SwiGLU at n=4 (partial width: ops touch only the first
        // `n` of `pe_cols` columns): x(8x8) -> A0; wg(8x4) -> W0; compute
        // C0 (nt=4); SS C0->A1 (g8); Extend A1->C0 (g16); SiLU C0->C0;
        // x -> A1; wu(8x4) -> W1; compute C1 (nt=4); SS C1->A0 (u8);
        // SwiGLU C0/A0->A0. Every stage's row 0 must match the fp:: golden
        // in the valid columns, and untouched columns stay stale-but-untouched.
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(512);
        // Reset.
        for _ in 0..2 {
            sim.set_input_u64("rst_n", 0).expect("rst");
            sim.step();
        }
        sim.set_input_u64("rst_n", 1).expect("rst");
        // Identity harvest map (no defects): colinv[jp] = jp for jp < 8,
        // clamped to 8 for the spare column (4-bit entries, pcols = 9).
        let mut colinv_val = 0u64;
        for jp in 0..9u64 {
            let val = if jp < 8 { jp } else { 8 };
            colinv_val |= val << (4 * jp);
        }
        sim.set_input_u64("colinv", colinv_val).expect("colinv");
        let mut rng = XorShift64::new(7);
        let x: Vec<i32> = (0..64).map(|_| rng.int8()).collect();
        let wg: Vec<i32> = (0..32).map(|_| rng.int8()).collect();
        let wu: Vec<i32> = (0..32).map(|_| rng.int8()).collect();
        for i in 0..8u32 {
            for k in 0..8u32 {
                ext.mem[i as usize * 8 + k as usize] = x[i as usize * 8 + k as usize] as i8 as u8;
            }
        }
        for k in 0..8u32 {
            for j in 0..4u32 {
                // W rows are contiguous (DMA row stride = cols bytes).
                ext.mem[64 + k as usize * 4 + j as usize] =
                    wg[k as usize * 4 + j as usize] as i8 as u8;
            }
        }
        for k in 0..8u32 {
            for j in 0..4u32 {
                ext.mem[96 + k as usize * 4 + j as usize] =
                    wu[k as usize * 4 + j as usize] as i8 as u8;
            }
        }
        // A-load x -> A0 (8x8), W-load wg -> W0 (8x4).
        v_dma_load_shape(&mut sim, &mut ext, bus, 2, 0, 8, 8);
        v_dma_load_shape(&mut sim, &mut ext, bus, 0, 64, 8, 4);
        // W0 roundtrip: the W-load beat buffer must place byte c in W slice c.
        for k in 0..8u32 {
            for j in 0..4u32 {
                assert_eq!(
                    v_w_elem(&mut sim, &mut ext, bus, 0, j as u64, k as u64),
                    wg[k as usize * 4 + j as usize],
                    "W0[{k}][{j}]"
                );
            }
        }
        // compute C0, k=8 m=8 n=4, zero_acc.
        sim.set_input_u64("arr_go", 1).expect("arr_go");
        sim.set_input_u64("arr_kt", 8).expect("arr_kt");
        sim.set_input_u64("arr_mt", 8).expect("arr_mt");
        sim.set_input_u64("arr_nt", 4).expect("arr_nt");
        sim.set_input_u64("arr_zero", 1).expect("arr_zero");
        sim.set_input_u64("arr_bank", 0).expect("arr_bank");
        ext.step(&mut sim, bus);
        sim.set_input_u64("arr_go", 0).expect("arr_go");
        ext.run_until(&mut sim, bus, |s| {
            s.output("arr_busy").expect("b").as_u64() == 0
        });
        let g32_row0: Vec<i32> = (0..4u32)
            .map(|j| {
                let mut r = 0i32;
                for t in 0..8u32 {
                    r += x[t as usize] * wg[t as usize * 4 + j as usize];
                }
                r
            })
            .collect();
        let c0_row0: Vec<i32> = v_c_row(&mut sim, &mut ext, bus, 0, 0)
            .iter()
            .take(4)
            .copied()
            .collect();
        assert_eq!(c0_row0, g32_row0, "g32 row0");
        // SS C0 -> A1 (g8), shift=10, n=4.
        v_run_vec(&mut sim, &mut ext, bus, 0, 10, 8, 4, 3, 4);
        let a1_row0: Vec<i8> = v_a_row(&mut sim, &mut ext, bus, 1, 0)
            .iter()
            .take(4)
            .copied()
            .collect();
        let g8_row0: Vec<i32> = g32_row0
            .iter()
            .map(|v| fp::scale_shift(*v, 10, 0, 8))
            .collect();
        let g8_row0_i8: Vec<i8> = g8_row0.iter().map(|v| *v as i8).collect();
        assert_eq!(a1_row0, g8_row0_i8, "g8 row0");
        // Extend A1 -> C0, n=4.
        v_run_vec(&mut sim, &mut ext, bus, 6, 0, 8, 4, 4, 3);
        // SiLU C0 -> C0 in place, n=4.
        v_run_vec(&mut sim, &mut ext, bus, 1, 0, 8, 4, 4, 4);
        let c0c_row0: Vec<i32> = v_c_row(&mut sim, &mut ext, bus, 0, 0)
            .iter()
            .take(4)
            .copied()
            .collect();
        let g16_row0: Vec<i32> = g8_row0.iter().map(|v| fp::silu16(*v)).collect();
        assert_eq!(c0c_row0, g16_row0, "g16 row0 (Extend+SiLU)");
        // x -> A1, wu -> W1, compute C1 (nt=4).
        v_dma_load_shape(&mut sim, &mut ext, bus, 3, 0, 8, 8);
        v_dma_load_shape(&mut sim, &mut ext, bus, 1, 96, 8, 4);
        sim.set_input_u64("arr_go", 1).expect("arr_go");
        sim.set_input_u64("arr_kt", 8).expect("arr_kt");
        sim.set_input_u64("arr_mt", 8).expect("arr_mt");
        sim.set_input_u64("arr_nt", 4).expect("arr_nt");
        sim.set_input_u64("arr_zero", 1).expect("arr_zero");
        sim.set_input_u64("arr_bank", 1).expect("arr_bank");
        ext.step(&mut sim, bus);
        sim.set_input_u64("arr_go", 0).expect("arr_go");
        ext.run_until(&mut sim, bus, |s| {
            s.output("arr_busy").expect("b").as_u64() == 0
        });
        let c1_row0: Vec<i32> = v_c_row(&mut sim, &mut ext, bus, 1, 0)
            .iter()
            .take(4)
            .copied()
            .collect();
        let u32_row0: Vec<i32> = (0..4u32)
            .map(|j| {
                let mut r = 0i32;
                for t in 0..8u32 {
                    r += x[t as usize] * wu[t as usize * 4 + j as usize];
                }
                r
            })
            .collect();
        assert_eq!(c1_row0, u32_row0, "u32 row0");
        // SS C1 -> A0 (u8), shift=10, n=4.
        v_run_vec(&mut sim, &mut ext, bus, 0, 10, 8, 4, 2, 5);
        let a0_row0: Vec<i8> = v_a_row(&mut sim, &mut ext, bus, 0, 0)
            .iter()
            .take(4)
            .copied()
            .collect();
        let u8_row0: Vec<i32> = u32_row0
            .iter()
            .map(|v| fp::scale_shift(*v, 10, 0, 8))
            .collect();
        let u8_row0_i8: Vec<i8> = u8_row0.iter().map(|v| *v as i8).collect();
        assert_eq!(a0_row0, u8_row0_i8, "u8 row0");
        // SwiGLU g=C0, u=A0, dst=A0, n=4.
        v_run_vec(&mut sim, &mut ext, bus, 5, 0, 8, 4, 2, 4);
        let a0f_row0: Vec<i8> = v_a_row(&mut sim, &mut ext, bus, 0, 0)
            .iter()
            .take(4)
            .copied()
            .collect();
        let fin_row0: Vec<i32> = (0..4)
            .map(|j| fp::swiglu(g16_row0[j], u8_row0[j]))
            .collect();
        let fin_row0_i8: Vec<i8> = fin_row0.iter().map(|v| *v as i8).collect();
        assert_eq!(a0f_row0, fin_row0_i8, "swiglu row0");
    }

    #[test]
    fn core_extend_downcast_a_store_roundtrip() {
        // The FusedAttention K-transpose pattern in miniature:
        // A0 --Extend--> C1 --ScaleShift(0)--> A1 --A-store--> ext.
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(384);
        v_setup_c(&mut sim, &mut ext, bus, &cfg);
        v_run_vec(&mut sim, &mut ext, bus, 6, 0, 8, 8, 5, 2); // Extend A0 -> C1
        // ScaleShift with shift 0 is the Int8 clamp, the identity for
        // |x| < 128 (a_val is in -6..6).
        v_run_vec(&mut sim, &mut ext, bus, 0, 0, 8, 8, 3, 5); // SS C1 -> A1
        sim.set_input_u64("dma_go", 1).expect("dma_go");
        sim.set_input_u64("dma_op", 1).expect("dma_op");
        sim.set_input_u64("dma_bank", 3).expect("dma_bank"); // A1
        sim.set_input_u64("dma_ext", 256).expect("dma_ext");
        sim.set_input_u64("dma_rows", 8).expect("dma_rows");
        sim.set_input_u64("dma_cols", 8).expect("dma_cols");
        ext.step(&mut sim, bus);
        sim.set_input_u64("dma_go", 0).expect("dma_go");
        ext.run_until(&mut sim, bus, |s| {
            s.output("dma_busy").expect("b").as_u64() == 1
        });
        ext.run_until(&mut sim, bus, |s| {
            s.output("dma_busy").expect("b").as_u64() == 0
        });
        // A-store layout: one bus beat per row, stride 16 (see core_dma_a_store).
        for i in 0..8u32 {
            for k in 0..8u32 {
                assert_eq!(
                    ext.mem[256 + i as usize * 16 + k as usize],
                    a_val(i, k) as u8,
                    "roundtrip [{i}][{k}]"
                );
            }
        }
    }

    // =================================================================
    // Bisection: the GDN body's first uses of two small-shape paths
    // (doc §5.2 loop body; the pre-existing suites cover k >= 4 and
    // zero row offsets only)
    // =================================================================

    /// DMA-load a `rows x cols` block from `addr` into `bank`, with the
    /// tenant row offset, waiting for the transfer to complete.
    #[allow(clippy::too_many_arguments)] // one per DMA port driven
    fn v_dma_load_shape_ro(
        sim: &mut CycleSim,
        ext: &mut Ext,
        bus: u32,
        bank: u64,
        addr: u64,
        rows: u64,
        cols: u64,
        rowoff: u64,
    ) {
        sim.set_input_u64("dma_go", 1).expect("dma_go");
        sim.set_input_u64("dma_op", 0).expect("dma_op");
        sim.set_input_u64("dma_bank", bank).expect("dma_bank");
        sim.set_input_u64("dma_ext", addr).expect("dma_ext");
        sim.set_input_u64("dma_rows", rows).expect("dma_rows");
        sim.set_input_u64("dma_cols", cols).expect("dma_cols");
        sim.set_input_u64("dma_rowoff", rowoff).expect("dma_rowoff");
        ext.step(sim, bus);
        sim.set_input_u64("dma_go", 0).expect("dma_go");
        sim.set_input_u64("dma_rowoff", 0).expect("dma_rowoff");
        ext.run_until(sim, bus, |s| s.output("dma_busy").expect("b").as_u64() == 1);
        ext.run_until(sim, bus, |s| s.output("dma_busy").expect("b").as_u64() == 0);
    }

    /// Launch one compute tile with an explicit shape and wait for done.
    #[allow(clippy::too_many_arguments)] // one per array port driven
    fn v_compute_shape(
        sim: &mut CycleSim,
        ext: &mut Ext,
        bus: u32,
        kt: u64,
        mt: u64,
        nt: u64,
        bank: u64,
        zero: u64,
    ) {
        sim.set_input_u64("arr_go", 1).expect("arr_go");
        sim.set_input_u64("arr_kt", kt).expect("arr_kt");
        sim.set_input_u64("arr_mt", mt).expect("arr_mt");
        sim.set_input_u64("arr_nt", nt).expect("arr_nt");
        sim.set_input_u64("arr_zero", zero).expect("arr_zero");
        sim.set_input_u64("arr_bank", bank).expect("arr_bank");
        sim.set_input_u64("arr_pe_test", 0).expect("arr_pe_test");
        ext.step(sim, bus); // launch edge
        sim.set_input_u64("arr_go", 0).expect("arr_go");
        ext.run_until(sim, bus, |s| s.output("arr_busy").expect("b").as_u64() == 1);
        ext.run_until(sim, bus, |s| s.output("arr_busy").expect("b").as_u64() == 0);
    }

    /// Launch one vector uop with the tenant row offsets and wait for IDLE.
    #[allow(clippy::too_many_arguments)] // one per vector-pipe port driven
    fn v_run_vec_ro(
        sim: &mut CycleSim,
        ext: &mut Ext,
        bus: u32,
        op: u64,
        m: u64,
        n: u64,
        dst: u64,
        src: u64,
        roa: u64,
        roas: u64,
    ) {
        sim.set_input_u64("vec_go", 1).expect("vec_go");
        sim.set_input_u64("vec_op", op).expect("vec_op");
        sim.set_input_u64("vec_shift", 0).expect("vec_shift");
        sim.set_input_u64("vec_m", m).expect("vec_m");
        sim.set_input_u64("vec_n", n).expect("vec_n");
        sim.set_input_u64("vec_dst", dst).expect("vec_dst");
        sim.set_input_u64("vec_src", src).expect("vec_src");
        sim.set_input_u64("vec_rowoff_a", roa)
            .expect("vec_rowoff_a");
        sim.set_input_u64("vec_rowoff_asrc", roas)
            .expect("vec_rowoff_asrc");
        sim.set_input_u64("vec_rowoff_c", 0).expect("vec_rowoff_c");
        ext.step(sim, bus); // launch edge
        sim.set_input_u64("vec_go", 0).expect("vec_go");
        sim.set_input_u64("vec_rowoff_a", 0).expect("vec_rowoff_a");
        sim.set_input_u64("vec_rowoff_asrc", 0)
            .expect("vec_rowoff_asrc");
        ext.run_until(sim, bus, |s| s.output("vec_busy").expect("b").as_u64() == 1);
        ext.run_until(sim, bus, |s| s.output("vec_busy").expect("b").as_u64() == 0);
    }

    /// The GDN body's in-place Sub with the src tenant co-located above the
    /// dst (`in1` at A rows 4..8, `in2`/out at A rows 0..4, n = 1): the
    /// launch-cycle row-0 read must use the *new* src offset (the offset
    /// registers load on the launch edge, one edge after the read latch).
    #[test]
    fn core_vec_sub_row_offset() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(64);
        v_reset(&mut sim, &mut ext, bus);
        // in1 (A0 rows 4..8, one byte per row): [21, 2, 8, 3]
        ext.mem[0..4].copy_from_slice(&[21u8, 2, 8, 3]);
        v_dma_load_shape_ro(&mut sim, &mut ext, bus, 2, 0, 4, 1, 4);
        // Sub: out/in2 = A1 rows 0..4 (offset 0), in1 = A0 rows 4..8 (offset 4).
        v_run_vec_ro(&mut sim, &mut ext, bus, 11 /* SUB */, 4, 1, 3, 2, 0, 4);
        for i in 0..4u32 {
            let row = v_a_row(&mut sim, &mut ext, bus, 1, i as u64);
            let want = [21i8, 2, 8, 3][i as usize];
            assert_eq!(row[0], want, "A1 row {i} col 0");
        }
    }

    /// A rank-1 (k = 1) matmul on the 8x8 array: C[i][j] = A[i][0] * B[0][j].
    /// The first GDN correction matmul is the first tile ever run with
    /// k_t = 1 (and m_t < rows, n_t < cols).
    #[test]
    fn core_mm_k1_rank1() {
        let cfg = test_cfg();
        let bus = cfg.dma_bus_bits;
        let mut ctx = Context::new();
        build_core(&mut ctx, &cfg).expect("build");
        ctx.check().expect("check");
        let mut sim = CycleSim::new(&ctx, CORE).expect("sim");
        let mut ext = Ext::new(80);
        v_reset(&mut sim, &mut ext, bus);
        let cols_q = cfg.pe_cols;
        let pcols_q = cfg.phys_cols();
        let cbw_q = sdac_hdl::build::addr_bits(pcols_q);
        let mut colinv_val = 0u64;
        for jp in 0..pcols_q {
            let val = if jp < cols_q { jp } else { cols_q };
            colinv_val |= (val as u64) << (cbw_q * jp);
        }
        sim.set_input_u64("colinv", colinv_val).expect("colinv");
        // A (transposed: A[i][0] in slice 0, row i): [1, 2, 3, 4]
        for i in 0..8u32 {
            ext.mem[i as usize * 8..(i as usize * 8 + 8)].copy_from_slice(&[0u8; 8]);
            if i < 4 {
                ext.mem[i as usize * 8] = [1u8, 2, 3, 4][i as usize];
            }
        }
        // B (W row 0, slices 0..3): [5, 6, 7, 8]
        ext.mem[64..72].copy_from_slice(&[5u8, 6, 7, 8, 0, 0, 0, 0]);
        v_dma_load_shape(&mut sim, &mut ext, bus, 2, 0, 8, 8); // A -> A0
        v_dma_load_shape(&mut sim, &mut ext, bus, 0, 64, 1, 8); // B -> W0
        v_compute_shape(&mut sim, &mut ext, bus, 1, 4, 4, 0, 1);
        let mut c = [[0i32; 4]; 4];
        for (i, crow) in c.iter_mut().enumerate() {
            let row = v_c_row(&mut sim, &mut ext, bus, 0, i as u64);
            crow.copy_from_slice(&row[..4]);
        }
        for i in 0..4u32 {
            for j in 0..4u32 {
                let a = [1i32, 2, 3, 4][i as usize];
                let w = [5i32, 6, 7, 8][j as usize];
                assert_eq!(c[i as usize][j as usize], a * w, "C[{i}][{j}] = {:?}", c);
            }
        }
    }
}
