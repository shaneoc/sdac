//! `Harness` — the off-chip side of `npu_top` (see
//! `docs/architecture.md` §4.7).
//!
//! Implements the external memory (`Vec<u8>`), the 1-cycle `dma_rdata`
//! read-latency feedback, the uop boot-load, the `start` pulse,
//! `defect_inj` injection, and runs the [`CycleSim`] to `halt`. Returns
//! [`SimStats`] for utilization/TOPS/energy reporting.
//!
//! Request protocol (mirrors the core's registered request outputs):
//! before each edge the harness feeds `dma_rdata` for the read that was
//! issued on the previous cycle; after the edge it samples the
//! registered `dma_req_*` — writes commit to `ext` immediately, gated by
//! `dma_req_be` (store beats are zero-padded past the row's data bytes
//! and a strided sub-store's beat may overrun the sub-row, so only the
//! enabled bytes land), reads arm the 1-cycle pending feed.

use anyhow::{Result, anyhow, ensure};
use sdac_hdl::sim::{CycleSim, SimBackend};
use sdac_hdl::word::Word;
use sdac_ir::microcode::{MicroOp, UOP_BITS};
use sdac_ir::{HwConfig, Precision};

use crate::top::{TOP, build_npu};

/// The fast test config (8x8 Int8, 32/32/16 KiB, 128-bit bus, 8 lanes,
/// 16-deep FIFO, one spare column and SRAM row). Shared by the unit tests,
/// the e2e tests, and the full-NPU RTL lint gate.
pub fn test_cfg() -> HwConfig {
    HwConfig {
        model: "e2e-test".into(),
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

/// Counters sampled when the program halts.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SimStats {
    /// Total simulated cycles (from after reset release to the halt pulse).
    pub cycles: u64,
    /// Cycles with `array_busy` high (drives the array utilization).
    pub array_cycles: u64,
    /// Bytes moved across the off-chip interface (read + write beats).
    pub dma_bytes: u64,
    /// Bank slice accesses (read or write), from the core counter.
    pub sram_accesses: u64,
    /// Effective MACs (defect-gated), from the core counter.
    pub macs: u64,
}

/// The off-chip harness around an `npu_top` simulation.
pub struct Harness {
    sim: CycleSim,
    /// Off-chip memory (byte addressable; reads past the end return 0).
    pub ext: Vec<u8>,
    bus: u32,
    /// Read issued last cycle -> data fed on the next cycle.
    pending_read: Option<u32>,
    cycles: u64,
    array_cycles: u64,
    dma_bytes: u64,
}

impl Harness {
    /// Build the full NPU for `cfg` with a `uop_count`-uop ROM and create
    /// the off-chip harness. `ext_len` sizes the external memory.
    pub fn new(cfg: &HwConfig, uop_count: u32, ext_len: usize) -> Result<Self> {
        Self::new_with_backend(cfg, uop_count, ext_len, SimBackend::from_env()?)
    }

    /// Build a harness with an explicit cycle-sim backend (the CLI's
    /// `--backend` flag; [`SimBackend::from_env`] — what [`Harness::new`]
    /// uses — reads `SDAC_SIM_BACKEND`).
    pub fn new_with_backend(
        cfg: &HwConfig,
        uop_count: u32,
        ext_len: usize,
        backend: SimBackend,
    ) -> Result<Self> {
        let mut ctx = sdac_hdl::Context::new();
        build_npu(&mut ctx, cfg, uop_count)?;
        let mut sim = CycleSim::new_with_backend(&ctx, TOP, backend)?;
        // Reset: hold rst_n low for a few cycles, then release.
        for _ in 0..4 {
            sim.set_input_u64("rst_n", 0)?;
            sim.step();
        }
        sim.set_input_u64("rst_n", 1)?;
        sim.step();
        Ok(Harness {
            sim,
            ext: vec![0u8; ext_len],
            bus: cfg.dma_bus_bits,
            pending_read: None,
            cycles: 0,
            array_cycles: 0,
            dma_bytes: 0,
        })
    }

    /// The cycle-sim backend actually in use (`"jit"` or `"interp"`).
    pub fn backend_name(&self) -> &'static str {
        self.sim.backend_name()
    }

    /// One harness step: feed the pending read, step, harvest the request.
    pub fn step(&mut self) -> Result<()> {
        let bus = self.bus;
        if let Some(a) = self.pending_read {
            let nb = (bus / 8) as usize;
            let mut w = Word::new(bus);
            for i in 0..nb {
                let byte = self.ext.get(a as usize + i).copied().unwrap_or(0);
                let c = i / 8;
                let s = (i % 8) * 8;
                w.chunks[c] |= (byte as u64) << s;
            }
            self.sim.set_input("dma_rdata", &w)?;
            self.pending_read = None;
        }
        self.sim.step();
        self.cycles += 1;
        if self.u64("array_busy")? != 0 {
            self.array_cycles += 1;
        }
        if self.u64("dma_req_valid")? != 0 {
            self.dma_bytes += (bus / 8) as u64;
            let addr = self.u64("dma_req_addr")? as u32;
            if self.u64("dma_req_we")? != 0 {
                let data = self
                    .sim
                    .output("dma_req_data")
                    .ok_or_else(|| anyhow!("npu_top has no output `dma_req_data`"))?;
                let be = self
                    .sim
                    .output("dma_req_be")
                    .ok_or_else(|| anyhow!("npu_top has no output `dma_req_be`"))?;
                let nb = (bus / 8) as usize;
                for i in 0..nb {
                    // Byte enables gate the commit: the store beat is
                    // zero-padded past the row's data bytes and a strided
                    // sub-store's beat may overrun the sub-row — only
                    // enabled bytes land off-chip.
                    let bit = (be.chunks[i / 64] >> (i % 64)) & 1;
                    if bit == 0 {
                        continue;
                    }
                    let pos = 8 * i;
                    let chunk = pos / 64;
                    let shift = pos % 64;
                    let byte = ((data.chunks[chunk] >> shift) & 0xff) as u8;
                    if let Some(slot) = self.ext.get_mut(addr as usize + i) {
                        *slot = byte;
                    }
                }
            } else {
                self.pending_read = Some(addr);
            }
        }
        Ok(())
    }

    /// Read a top output port as a `u64` (low bits).
    fn u64(&self, name: &str) -> Result<u64> {
        let w = self
            .sim
            .output(name)
            .ok_or_else(|| anyhow!("npu_top has no output `{name}`"))?;
        Ok(w.as_u64())
    }

    /// Step `n` cycles.
    pub fn step_n(&mut self, n: u64) -> Result<()> {
        for _ in 0..n {
            self.step()?;
        }
        Ok(())
    }

    /// Step until `cond` holds (bounded); fails the test on overrun.
    pub fn run_until(&mut self, cap: u64, cond: impl Fn(&CycleSim) -> bool) -> Result<()> {
        for _ in 0..cap {
            if cond(&self.sim) {
                return Ok(());
            }
            self.step()?;
        }
        Err(anyhow!("run_until: condition not met in {cap} cycles"))
    }

    /// Write one uop word into the ROM (boot-load, 1 cycle per uop).
    pub fn load_uop(&mut self, addr: u32, uop: &MicroOp) -> Result<()> {
        let w = uop.to_words();
        let mut data = Word::new(UOP_BITS);
        for i in 0..(UOP_BITS / 64) {
            let lo = w[(2 * i) as usize] as u64;
            let hi = w[(2 * i + 1) as usize] as u64;
            data.chunks[i as usize] = lo | (hi << 32);
        }
        self.sim
            .set_input("uop_load_valid", &Word::from_u64(1, 1))?;
        self.sim
            .set_input("uop_load_addr", &Word::from_u64(u64::from(addr), 32))?;
        self.sim.set_input("uop_load_data", &data)?;
        self.step()?;
        self.sim
            .set_input("uop_load_valid", &Word::from_u64(0, 1))?;
        Ok(())
    }

    /// Boot-load a whole program (uop `i` at ROM address `i`).
    pub fn load_program(&mut self, uops: &[MicroOp]) -> Result<()> {
        for (i, uop) in uops.iter().enumerate() {
            self.load_uop(i as u32, uop)?;
        }
        Ok(())
    }

    /// Assert `defect_inj` (stuck-at-0 PE test hook; bit `i * phys_cols +
    /// jp` forces PE (row i, physical column jp) to 0).
    pub fn set_defect_inj(&mut self, value: &Word) -> Result<()> {
        self.sim.set_input("defect_inj", value)
    }

    /// Enter the subroutine at ROM address `pc`, at sequence position
    /// `pos_offset`, and run it to halt.
    ///
    /// Drives the `start_pc` and `pos_offset` inputs, then pulses `start` for
    /// one cycle. The sequencer samples `start_pc` on the start edge and loads
    /// it into the program counter, so one uop ROM can hold
    /// `[boot, prefill, decode, ...]` and each subroutine is entered by
    /// jumping its `start_pc` — **without resetting the chip** (`rst_n`
    /// stays high, `colinv` / MBIST calibration and the off-chip `ext`
    /// survive across calls). `pos_offset` is the runtime index of the first
    /// new token (0 for prefill / a single-pass run; the decode step `k` drives
    /// `k`); it feeds RoPE's angle base, the KV-mask bound, and `FLAG_KV_POS`
    /// store addressing. `start` is only honored from S_IDLE or S_HALT with
    /// every unit idle (doc §4.4), so call this after the previous subroutine
    /// has halted.
    pub fn start_at(&mut self, pc: u32, pos_offset: u32) -> Result<()> {
        ensure!(
            pos_offset < (1 << 16),
            "pos_offset {pos_offset} exceeds the 16-bit `pos_offset` port (max 65535)"
        );
        self.sim.set_input_u64("start_pc", u64::from(pc))?;
        self.sim
            .set_input_u64("pos_offset", u64::from(pos_offset))?;
        self.sim.set_input_u64("start", 1)?;
        self.step()?;
        self.sim.set_input_u64("start", 0)?;
        Ok(())
    }

    /// Run to the `halt` pulse (or `cap` cycles).
    pub fn run_to_halt(&mut self, cap: u64) -> Result<()> {
        self.run_until(cap, |sim| {
            sim.output("halt").is_some_and(|h| h.as_u64() != 0)
        })
    }

    /// The single-pass flow: run the boot segment (`start_at(boot_pc, 0)` →
    /// halt), then the model's `main` subroutine (`start_at(main_pc, 0)` →
    /// halt) — **no reset between** (`colinv` / MBIST calibration and `ext`
    /// survive). The cached prefill/decode flow keeps explicit `start_at`
    /// calls; this helper is the one-shot-program convenience. `cap` bounds
    /// each of the two runs.
    pub fn run_single_pass(&mut self, boot_pc: u32, main_pc: u32, cap: u64) -> Result<()> {
        self.start_at(boot_pc, 0)?;
        self.run_to_halt(cap)?;
        self.start_at(main_pc, 0)?;
        self.run_to_halt(cap)
    }

    /// Read a top output port (full-width [`Word`]).
    pub fn output(&self, name: &str) -> Result<Word> {
        self.sim
            .output(name)
            .ok_or_else(|| anyhow!("npu_top has no output `{name}`"))
    }

    /// The stats at the current point (counters read live from the core).
    pub fn stats(&self) -> Result<SimStats> {
        Ok(SimStats {
            cycles: self.cycles,
            array_cycles: self.array_cycles,
            dma_bytes: self.dma_bytes,
            sram_accesses: self.u64("sram_count")?,
            macs: self.u64("mac_count")?,
        })
    }

    /// Read a 32-bit word back from off-chip memory.
    pub fn ext_word(&self, addr: u32) -> u32 {
        let mut v = 0u32;
        for i in 0..4u32 {
            let byte = self.ext.get((addr + i) as usize).copied().unwrap_or(0) as u32;
            v |= byte << (8 * i);
        }
        v
    }

    /// Ensure the external memory is large enough for `len` bytes.
    pub fn reserve(&mut self, len: u32) -> Result<()> {
        ensure!(
            self.ext.len() >= len as usize,
            "ext memory too small: {} < {len}",
            self.ext.len()
        );
        Ok(())
    }
}
