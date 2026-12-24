//! The resolved concrete microarchitecture (`HwConfig`).

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

use crate::Precision;

/// Summary of the DSE result, serialized alongside the config.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct DseSummary {
    /// Predicted total model latency (cycles).
    pub total_cycles: u64,
    /// Estimated die area of the selected configuration (mm²).
    pub area_mm2: f64,
    /// Effective throughput (TOPS).
    pub tops: f64,
    /// Effective energy efficiency (TOPS/W).
    pub tops_per_w: f64,
}

impl Default for DseSummary {
    fn default() -> Self {
        DseSummary {
            total_cycles: 0,
            area_mm2: 0.0,
            tops: 0.0,
            tops_per_w: 0.0,
        }
    }
}

/// Resolved NPU microarchitecture parameters.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct HwConfig {
    pub model: String,
    pub tech: String,

    /// Systolic array shape (rows × cols).
    pub pe_rows: u32,
    pub pe_cols: u32,
    /// Weight precision of the whole array (MVP: one mode per build).
    pub precision: Precision,

    /// Double-buffered scratchpad capacities (KiB).
    pub weight_sram_kb: u32,
    pub act_sram_kb: u32,
    pub acc_sram_kb: u32,

    /// Off-chip DMA bus width (bits): 32 | 64 | 128 | 256 | 512.
    pub dma_bus_bits: u32,
    /// Vector post-processing pipe width (lanes of 32-bit data).
    pub vector_lanes: u32,
    /// Streaming FIFO depth between banks and array/pipe (power of two).
    pub fifo_depth: u32,

    /// Yield-hardening spares.
    pub spare_pe_cols: u32,
    pub spare_sram_rows: u32,

    /// The RoPE base the vector pipe's FREQ ROM is built from (the model's
    /// `rope_freq_base` — the design flow copies it from the model graph;
    /// the lowering enforces the two agree, since the golden reads the same
    /// base through the program). Defaults to [`crate::fp::ROPE_THETA_BASE`]
    /// so pre-existing configs parse unchanged. Must be finite and >= 1.0
    /// (the [`crate::model::ModelGraph::validate`] bound).
    #[serde(
        default = "crate::fp::default_rope_freq_base",
        skip_serializing_if = "crate::fp::is_default_rope_freq_base"
    )]
    pub rope_freq_base: f64,

    /// DSE result (filled by the solver; defaults for hand-built configs).
    #[serde(default)]
    pub dse: DseSummary,
}

impl HwConfig {
    pub fn validate(&self) -> Result<()> {
        if self.pe_rows == 0 || self.pe_cols == 0 {
            bail!("pe_rows/pe_cols must be > 0");
        }
        match self.dma_bus_bits {
            32 | 64 | 128 | 256 | 512 => {}
            other => bail!("dma_bus_bits must be one of 32, 64, 128, 256, 512; got {other}"),
        }
        if self.fifo_depth < 2 || self.fifo_depth & (self.fifo_depth - 1) != 0 {
            bail!(
                "fifo_depth must be a power of two >= 2, got {}",
                self.fifo_depth
            );
        }
        for (name, kb) in [
            ("weight_sram_kb", self.weight_sram_kb),
            ("act_sram_kb", self.act_sram_kb),
            ("acc_sram_kb", self.acc_sram_kb),
        ] {
            if kb == 0 {
                bail!("{name} must be > 0");
            }
        }
        if self.vector_lanes == 0 {
            bail!("vector_lanes must be > 0");
        }
        // The FREQ ROM's 34-bit frequencies: the same bound the model graph
        // validates (the lowering enforces the two bases agree).
        ensure!(
            self.rope_freq_base.is_finite() && self.rope_freq_base >= 1.0,
            "rope_freq_base must be finite and >= 1.0 (got {})",
            self.rope_freq_base
        );
        Ok(())
    }

    /// Whether this config satisfies every pinned field of `c`
    /// (`None` fields are free).
    pub fn satisfies(&self, c: &HwConstraints) -> bool {
        c.pe_rows.is_none_or(|v| self.pe_rows == v)
            && c.pe_cols.is_none_or(|v| self.pe_cols == v)
            && c.weight_sram_kb.is_none_or(|v| self.weight_sram_kb == v)
            && c.act_sram_kb.is_none_or(|v| self.act_sram_kb == v)
            && c.acc_sram_kb.is_none_or(|v| self.acc_sram_kb == v)
            && c.dma_bus_bits.is_none_or(|v| self.dma_bus_bits == v)
            && c.spare_sram_rows.is_none_or(|v| self.spare_sram_rows == v)
    }

    // ---- derived hardware geometry (single source of truth) ----
    //
    // SRAM banks are slice-organized: W-bank has `pe_cols + spare_pe_cols`
    // slices (one per *physical* array column — spare columns carry their own
    // B-column; a logical column reads the physical one `col_map` selects),
    // A-bank has `pe_rows` slices (one per array row, each an A-row across K),
    // C-bank has `pe_cols` slices (one per logical array column, each a
    // C-column across M).

    /// Number of physical array columns (logical + spares).
    pub fn phys_cols(&self) -> u32 {
        self.pe_cols + self.spare_pe_cols
    }

    /// Maximum K-tile depth the W-bank supports.
    pub fn w_slice_depth(&self) -> u32 {
        let bits = u64::from(self.weight_sram_kb) * 1024 * 8;
        let per = u64::from(self.phys_cols()) * u64::from(self.precision.weight_bits());
        (bits / per).max(1) as u32
    }

    /// Maximum K-tile depth the A-bank supports (Int8 activations).
    pub fn a_slice_depth(&self) -> u32 {
        let bits = u64::from(self.act_sram_kb) * 1024 * 8;
        let per = u64::from(self.pe_rows) * 8;
        (bits / per).max(1) as u32
    }

    /// Maximum M-tile depth the C-bank supports (Int32 accumulators).
    pub fn c_slice_depth(&self) -> u32 {
        let bits = u64::from(self.acc_sram_kb) * 1024 * 8;
        let per = u64::from(self.pe_cols) * 32;
        (bits / per).max(1) as u32
    }

    /// Total SRAM capacity in bits (for area/energy accounting).
    pub fn sram_total_bits(&self) -> u64 {
        u64::from(self.weight_sram_kb + self.act_sram_kb + self.acc_sram_kb) * 1024 * 8
    }

    pub fn to_toml(&self) -> Result<String> {
        Ok(toml::to_string_pretty(self)?)
    }

    pub fn from_toml(text: &str) -> Result<Self> {
        let cfg: HwConfig = toml::from_str(text)?;
        cfg.validate()?;
        Ok(cfg)
    }
}

/// Partial hardware constraints for the DSE: each `Some` field pins one
/// candidate parameter (the sweep only keeps candidates that match every
/// pin); `None` leaves the field free. `spare_sram_rows` overrides the
/// derived default (`max(1, total_rows/8)`) instead of filtering.
///
/// Pins do not have to sit on the candidate grid: a pinned grid field
/// collapses that dimension to the single pinned value (tile fit and the
/// area budget still decide feasibility), and the infeasible error names
/// the pinned fields.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct HwConstraints {
    /// Pinned systolic array rows.
    pub pe_rows: Option<u32>,
    /// Pinned systolic array columns.
    pub pe_cols: Option<u32>,
    /// Pinned weight scratchpad (KiB).
    pub weight_sram_kb: Option<u32>,
    /// Pinned activation scratchpad (KiB).
    pub act_sram_kb: Option<u32>,
    /// Pinned accumulator scratchpad (KiB).
    pub acc_sram_kb: Option<u32>,
    /// Pinned off-chip DMA bus width (bits).
    pub dma_bus_bits: Option<u32>,
    /// Pinned yield-hardening SRAM spare rows (overrides the derived
    /// default on every candidate).
    pub spare_sram_rows: Option<u32>,
}

impl HwConstraints {
    /// Whether any field is pinned.
    pub fn is_empty(&self) -> bool {
        *self == Self::default()
    }

    /// The pinned fields as `(name, value)` pairs (declaration order),
    /// for error messages.
    pub fn pinned(&self) -> Vec<(&'static str, u32)> {
        let mut v = Vec::new();
        if let Some(x) = self.pe_rows {
            v.push(("pe_rows", x));
        }
        if let Some(x) = self.pe_cols {
            v.push(("pe_cols", x));
        }
        if let Some(x) = self.weight_sram_kb {
            v.push(("weight_sram_kb", x));
        }
        if let Some(x) = self.act_sram_kb {
            v.push(("act_sram_kb", x));
        }
        if let Some(x) = self.acc_sram_kb {
            v.push(("acc_sram_kb", x));
        }
        if let Some(x) = self.dma_bus_bits {
            v.push(("dma_bus_bits", x));
        }
        if let Some(x) = self.spare_sram_rows {
            v.push(("spare_sram_rows", x));
        }
        v
    }

    /// A human-readable list of the pinned fields (`pe_rows = 8, ...`).
    pub fn describe(&self) -> String {
        self.pinned()
            .iter()
            .map(|(k, v)| format!("{k} = {v}"))
            .collect::<Vec<_>>()
            .join(", ")
    }

    pub fn validate(&self) -> Result<()> {
        if self.pe_rows.is_some_and(|x| x == 0) || self.pe_cols.is_some_and(|x| x == 0) {
            bail!("pe_rows/pe_cols must be > 0 when pinned");
        }
        for (name, v) in [
            ("weight_sram_kb", self.weight_sram_kb),
            ("act_sram_kb", self.act_sram_kb),
            ("acc_sram_kb", self.acc_sram_kb),
        ] {
            if v.is_some_and(|x| x == 0) {
                bail!("{name} must be > 0 when pinned");
            }
        }
        if let Some(bus) = self.dma_bus_bits {
            match bus {
                32 | 64 | 128 | 256 | 512 => {}
                other => bail!("dma_bus_bits must be one of 32, 64, 128, 256, 512; got {other}"),
            }
        }
        Ok(())
    }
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
            precision: Precision::Int8,
            weight_sram_kb: 32,
            act_sram_kb: 32,
            acc_sram_kb: 16,
            dma_bus_bits: 128,
            vector_lanes: 8,
            fifo_depth: 16,
            spare_pe_cols: 1,
            spare_sram_rows: 1,
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
            dse: DseSummary::default(),
        }
    }

    #[test]
    fn toml_round_trip() {
        let c = cfg();
        let out = c.to_toml().expect("serializes");
        let back = HwConfig::from_toml(&out).expect("round trip");
        assert_eq!(c, back);
    }

    #[test]
    fn slice_depths() {
        let c = cfg();
        // W: 32KiB*8 / ((8+1) cols * 8b) = 262144/72 = 3640 (spare column
        // carries its own B slice, so the depth shrinks accordingly)
        assert_eq!(c.w_slice_depth(), 3640);
        // A: 32KiB*8 / (8 rows * 8b) = 4096
        assert_eq!(c.a_slice_depth(), 4096);
        // C: 16KiB*8 / (8 cols * 32b) = 131072/256 = 512
        assert_eq!(c.c_slice_depth(), 512);
        assert_eq!(c.phys_cols(), 9);
    }

    #[test]
    fn validation() {
        let mut c = cfg();
        assert!(c.validate().is_ok());

        c.fifo_depth = 12;
        assert!(c.validate().is_err());

        let mut c = cfg();
        c.dma_bus_bits = 96;
        assert!(c.validate().is_err());

        let mut c = cfg();
        c.weight_sram_kb = 0;
        assert!(c.validate().is_err());
    }

    #[test]
    fn constraints_match_and_describe() {
        let c = cfg();
        let empty = HwConstraints::default();
        assert!(empty.is_empty());
        assert!(c.satisfies(&empty));
        assert_eq!(empty.describe(), "");

        // Every pin matches -> satisfies; a mismatch does not.
        let ok = HwConstraints {
            pe_rows: Some(8),
            pe_cols: Some(8),
            weight_sram_kb: Some(32),
            act_sram_kb: Some(32),
            acc_sram_kb: Some(16),
            dma_bus_bits: Some(128),
            spare_sram_rows: Some(1),
        };
        assert!(!ok.is_empty());
        assert!(c.satisfies(&ok));
        let bad = HwConstraints {
            pe_rows: Some(16),
            ..Default::default()
        };
        assert!(!c.satisfies(&bad));
        assert_eq!(bad.describe(), "pe_rows = 16");
        assert_eq!(
            ok.describe(),
            "pe_rows = 8, pe_cols = 8, weight_sram_kb = 32, act_sram_kb = 32, \
             acc_sram_kb = 16, dma_bus_bits = 128, spare_sram_rows = 1"
        );

        // Validation mirrors HwConfig's rules for the pinned fields.
        assert!(HwConstraints::default().validate().is_ok());
        assert!(ok.validate().is_ok());
        assert!(
            HwConstraints {
                pe_rows: Some(0),
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            HwConstraints {
                act_sram_kb: Some(0),
                ..Default::default()
            }
            .validate()
            .is_err()
        );
        assert!(
            HwConstraints {
                dma_bus_bits: Some(96),
                ..Default::default()
            }
            .validate()
            .is_err()
        );
    }
}
