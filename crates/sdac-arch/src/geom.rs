//! Tile timing and geometry helpers.
//!
//! Pure functions shared by the array FSM (cycle-accurate) and — later — the
//! DSE cost model, so the two can never drift apart. See
//! `docs/architecture.md` §4.1 for the timing derivation.

use anyhow::{Result, ensure};
use sdac_ir::HwConfig;

/// Stream-phase length: cycles from the first feed to the last MAC.
///
/// `stream_cycles = k_t + m_t + n_t - 2`.
pub fn stream_cycles(k_t: u32, m_t: u32, n_t: u32) -> u32 {
    k_t + m_t + n_t - 2
}

/// Total cycles for one `COMPUTE_TILE` (stream + the C-bank drain/RMW
/// pipeline). The array FSM, the DSE cost model, and the cycle-sim must all
/// agree on this exactly:
///
/// ```text
/// tile_cycles = (k_t + m_t + n_t - 2)   # stream
///             + (m_t + 1)               # drain + RMW pipeline
///             = k_t + 2*m_t + n_t - 1
/// ```
pub fn tile_cycles(k_t: u32, m_t: u32, n_t: u32) -> u32 {
    stream_cycles(k_t, m_t, n_t) + m_t + 1
}

/// Validate that a tile fits the hardware, returning the resolved geometry.
/// This is the single place the array (and the compiler tiler) check that a
/// tile is legal.
pub fn check_tile(cfg: &HwConfig, m_t: u32, n_t: u32, k_t: u32) -> Result<()> {
    ensure!(
        m_t >= 1 && m_t <= cfg.pe_rows,
        "m_t {m_t} out of range 1..={}",
        cfg.pe_rows
    );
    ensure!(
        n_t >= 1 && n_t <= cfg.pe_cols,
        "n_t {n_t} out of range 1..={}",
        cfg.pe_cols
    );
    ensure!(k_t >= 1, "k_t must be >= 1");
    ensure!(
        k_t <= cfg.w_slice_depth(),
        "k_t {k_t} exceeds W-bank depth {}",
        cfg.w_slice_depth()
    );
    ensure!(
        k_t <= cfg.a_slice_depth(),
        "k_t {k_t} exceeds A-bank depth {}",
        cfg.a_slice_depth()
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use sdac_ir::Precision;

    fn cfg() -> HwConfig {
        HwConfig {
            model: "m".into(),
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

    #[test]
    fn tile_cycles_matches_formula() {
        // k_t + 2*m_t + n_t - 1
        assert_eq!(tile_cycles(1, 1, 1), 1 + 2 + 1 - 1);
        assert_eq!(tile_cycles(64, 8, 8), 64 + 16 + 8 - 1);
        assert_eq!(tile_cycles(3, 4, 5), 3 + 8 + 5 - 1);
        assert_eq!(stream_cycles(64, 8, 8), 64 + 8 + 8 - 2);
        assert_eq!(tile_cycles(64, 8, 8), stream_cycles(64, 8, 8) + 8 + 1);
    }

    #[test]
    fn check_tile_bounds() {
        let c = cfg();
        assert!(check_tile(&c, 8, 8, 1).is_ok());
        assert!(check_tile(&c, 9, 8, 1).is_err(), "m_t > rows");
        assert!(check_tile(&c, 8, 9, 1).is_err(), "n_t > cols");
        assert!(check_tile(&c, 8, 8, 0).is_err(), "k_t = 0");
        assert!(check_tile(&c, 1, 1, 1).is_ok());
    }
}
