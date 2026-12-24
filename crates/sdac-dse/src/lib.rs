//! sdac-dse — workload- and PDK-driven design-space exploration (doc §6).
//!
//! `explore` sweeps the candidate grid (PE shape, SRAM sizes, bus width),
//! rejects infeasible candidates with a reason — tile fit via
//! `sdac_ir::tiling` (the same rules the compiler enforces) and the die
//! area budget — scores the rest with the §6 area and per-layer cycle
//! models, and returns the minimum-cycle selection with a report
//! (JSON + Markdown: per-layer roofline, area breakdown, top-10).
//!
//! The DSE depends only on `sdac-ir` (never on `sdac-compiler`): the
//! cycle model is the per-layer roofline, not a scheduled uop trace.

pub mod models;

use anyhow::{Result, bail};
use sdac_ir::model::ModelGraph;
use sdac_ir::{HwConfig, HwConstraints, Precision, TechSpec};

pub use models::{AreaBreakdown, LayerRow, area, layer_row, model_precision};

/// Candidate grid (doc §6): PE shape, SRAM sizes (KiB), bus width (bits).
pub const PE_DIMS: [u32; 6] = [2, 4, 8, 16, 32, 64];
pub const SRAM_KB: [u32; 6] = [16, 32, 64, 128, 256, 512];
pub const BUS_BITS: [u32; 5] = [32, 64, 128, 256, 512];

/// All candidates in the grid, with the derived fields filled
/// (`vector_lanes = pe_cols`, `fifo_depth = next_pow2(max(4, pe_rows))`,
/// `spare_pe_cols = max(1, pe_cols/8)`, `spare_sram_rows = max(1,
/// total_rows/8)`).
///
/// `constraints` pins candidate parameters: each pinned grid field
/// collapses that dimension to the single pinned value (the pin need not
/// sit on the grid — feasibility is decided by tile fit and the area
/// budget), and a pinned `spare_sram_rows` overrides the derived default
/// on every candidate.
pub fn candidate_configs(
    model: &ModelGraph,
    tech: &TechSpec,
    constraints: Option<&HwConstraints>,
) -> Vec<HwConfig> {
    let precision = model_precision(model);
    let dim = |full: &[u32], pin: Option<u32>| -> Vec<u32> {
        match pin {
            Some(v) => vec![v],
            None => full.to_vec(),
        }
    };
    let prs = dim(&PE_DIMS, constraints.and_then(|c| c.pe_rows));
    let pcs = dim(&PE_DIMS, constraints.and_then(|c| c.pe_cols));
    let wks = dim(&SRAM_KB, constraints.and_then(|c| c.weight_sram_kb));
    let aks = dim(&SRAM_KB, constraints.and_then(|c| c.act_sram_kb));
    let cks = dim(&SRAM_KB, constraints.and_then(|c| c.acc_sram_kb));
    let buses = dim(&BUS_BITS, constraints.and_then(|c| c.dma_bus_bits));
    let mut out =
        Vec::with_capacity(prs.len() * pcs.len() * wks.len() * aks.len() * cks.len() * buses.len());
    for &pr in &prs {
        for &pc in &pcs {
            for &wk in &wks {
                for &ak in &aks {
                    for &ck in &cks {
                        for &bus in &buses {
                            let mut cfg = candidate_config(
                                model,
                                tech,
                                GridPoint {
                                    pr,
                                    pc,
                                    wk,
                                    ak,
                                    ck,
                                    bus,
                                },
                                precision,
                            );
                            // A pinned spare count overrides the derived
                            // default (the pin is a requirement, not a
                            // grid dimension).
                            if let Some(rows) = constraints.and_then(|c| c.spare_sram_rows) {
                                cfg.spare_sram_rows = rows;
                            }
                            out.push(cfg);
                        }
                    }
                }
            }
        }
    }
    out
}

/// One grid point (the bundled candidate parameters).
#[derive(Clone, Copy)]
struct GridPoint {
    pr: u32,
    pc: u32,
    wk: u32,
    ak: u32,
    ck: u32,
    bus: u32,
}

fn candidate_config(
    model: &ModelGraph,
    tech: &TechSpec,
    g: GridPoint,
    precision: Precision,
) -> HwConfig {
    let GridPoint {
        pr,
        pc,
        wk,
        ak,
        ck,
        bus,
    } = g;
    let cfg = HwConfig {
        model: model.name.clone(),
        tech: tech.name.clone(),
        pe_rows: pr,
        pe_cols: pc,
        precision,
        weight_sram_kb: wk,
        act_sram_kb: ak,
        acc_sram_kb: ck,
        dma_bus_bits: bus,
        vector_lanes: pc,
        fifo_depth: next_pow2(4.max(pr)),
        spare_pe_cols: (pc / 8).max(1),
        spare_sram_rows: 1,
        // The model's RoPE base: the FREQ ROM the candidate builds must
        // rotate at the model's spectrum (the lowering enforces the pair).
        rope_freq_base: model.rope_freq_base,
        dse: Default::default(),
    };
    // spare_sram_rows needs the slice depths (which need the spare columns):
    let total_rows = u64::from(cfg.pe_rows) * u64::from(cfg.a_slice_depth())
        + u64::from(cfg.phys_cols()) * u64::from(cfg.w_slice_depth())
        + u64::from(cfg.pe_cols) * u64::from(cfg.c_slice_depth());
    let mut cfg = cfg;
    cfg.spare_sram_rows = (total_rows / 8).max(1) as u32;
    cfg
}

fn next_pow2(mut v: u32) -> u32 {
    v = v.saturating_sub(1);
    v |= v >> 1;
    v |= v >> 2;
    v |= v >> 4;
    v |= v >> 8;
    v |= v >> 16;
    v.saturating_add(1)
}

/// One scored candidate.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Candidate {
    pub config: HwConfig,
    pub area: AreaBreakdown,
    pub rows: Vec<LayerRow>,
    pub total_cycles: u64,
    pub dma_bytes: u64,
}

/// One row of the top-10 table.
#[derive(Debug, Clone, Copy, PartialEq, serde::Serialize)]
pub struct TopEntry {
    pub pe_rows: u32,
    pub pe_cols: u32,
    pub weight_sram_kb: u32,
    pub act_sram_kb: u32,
    pub acc_sram_kb: u32,
    pub dma_bus_bits: u32,
    pub total_cycles: u64,
    pub area_mm2: f64,
    pub tops: f64,
    pub tops_per_w: f64,
}

/// The full DSE result.
#[derive(Debug, Clone, serde::Serialize)]
pub struct Report {
    pub model: String,
    pub tech: String,
    pub macs: u64,
    pub precision: String,
    pub candidates_total: u32,
    pub candidates_feasible: u32,
    pub rejected_fit: u32,
    pub rejected_area: u32,
    /// A sample rejection reason (for the all-infeasible error message).
    pub sample_rejection: Option<String>,
    pub selected: Candidate,
    pub top: Vec<TopEntry>,
    pub tops: f64,
    pub energy_pj: f64,
    pub tops_per_w: f64,
}

/// A rejection: tile fit (reason) or die-area budget (mm²).
enum Reject {
    Fit(String),
    Area(f64),
}

/// Fit + score one candidate against the model.
fn evaluate(cfg: &HwConfig, model: &ModelGraph, tech: &TechSpec) -> Result<Candidate, Reject> {
    let mut rows = Vec::with_capacity(model.layers.len());
    let mut dma = 0u64;
    // The forward running (rows, cols) shape: shape-preserving layers
    // (residuals) report it as their `in_shape`.
    let mut running = (0u32, 0u32);
    for (i, layer) in model.layers.iter().enumerate() {
        let row =
            layer_row(i, layer, running, cfg, tech).map_err(|e| Reject::Fit(e.to_string()))?;
        dma += row.dma_bytes;
        rows.push(row);
        let out = layer.output_shape();
        if out != (0, 0) {
            running = out;
        }
    }
    let area = area(cfg, tech);
    if area.die > tech.max_die_area_um2() {
        return Err(Reject::Area(area.die / 1e6));
    }
    let total_cycles = rows.iter().map(|r| r.cycles).sum();
    Ok(Candidate {
        config: cfg.clone(),
        area,
        rows,
        total_cycles,
        dma_bytes: dma,
    })
}

/// TOPS for a candidate: `2·macs / (total_cycles / freq)`.
pub fn tops(cycles: u64, macs: u64, tech: &TechSpec) -> f64 {
    let secs = cycles as f64 / (tech.target_freq_mhz * 1e6);
    if secs <= 0.0 {
        return 0.0;
    }
    2.0 * macs as f64 / secs / 1e12
}

/// Energy per model run in pJ (doc §6).
pub fn energy_pj(cand: &Candidate, macs: u64, tech: &TechSpec) -> f64 {
    let cfg = &cand.config;
    macs as f64 * tech.pe_energy(cfg.precision)
        + cfg.sram_total_bits() as f64 * 8.0 * tech.sram_access_energy_pj / 32.0
        + cand.dma_bytes as f64 * tech.offchip_byte_energy_pj
}

/// Sweep the grid and select the minimum-cycle feasible candidate.
///
/// `constraints` pins candidate parameters (see [`HwConstraints`]): the
/// sweep only keeps candidates matching every pin, and the infeasible
/// error names the pinned fields. `None` sweeps the full grid.
pub fn explore(
    model: &ModelGraph,
    tech: &TechSpec,
    constraints: Option<&HwConstraints>,
) -> Result<Report> {
    model.validate()?;
    if let Some(c) = constraints {
        c.validate()?;
    }
    let macs = model.mac_count();
    let precision = model_precision(model);

    let mut rejected_fit = 0u32;
    let mut rejected_area = 0u32;
    let mut sample: Option<String> = None;
    let mut feasible: Vec<Candidate> = Vec::new();
    let total = candidate_configs(model, tech, constraints);
    for cfg in &total {
        match evaluate(cfg, model, tech) {
            Ok(cand) => feasible.push(cand),
            Err(Reject::Fit(reason)) => {
                rejected_fit += 1;
                if sample.is_none() {
                    sample = Some(format!("tile fit: {reason}"));
                }
            }
            Err(Reject::Area(mm2)) => {
                rejected_area += 1;
                if sample.is_none() {
                    sample = Some(format!(
                        "area: {mm2:.2} mm² exceeds the {} mm² budget",
                        tech.max_die_area_mm2
                    ));
                }
            }
        }
    }
    if feasible.is_empty() {
        let pins = match constraints {
            Some(c) if !c.is_empty() => format!("; pinned: {}", c.describe()),
            _ => String::new(),
        };
        bail!(
            "model `{}`: no feasible candidate of {} ({} fail tile fit, {} over area; e.g. {}){pins}",
            model.name,
            total.len(),
            rejected_fit,
            rejected_area,
            sample.unwrap_or_else(|| "unknown".into())
        );
    }

    // Minimum total cycles, tie-broken by minimum die area.
    feasible.sort_by(|a, b| {
        a.total_cycles.cmp(&b.total_cycles).then_with(|| {
            a.area
                .die
                .partial_cmp(&b.area.die)
                .unwrap_or(std::cmp::Ordering::Equal)
        })
    });

    let selected = feasible[0].clone();
    let sel_tops = tops(selected.total_cycles, macs, tech);
    let sel_energy = energy_pj(&selected, macs, tech);
    let secs = selected.total_cycles as f64 / (tech.target_freq_mhz * 1e6);
    let sel_tops_per_w = if sel_energy > 0.0 && secs > 0.0 {
        sel_tops / (sel_energy * 1e-12 / secs)
    } else {
        0.0
    };

    // Fill the DSE summary on the selected config.
    let mut cfg = selected.config.clone();
    cfg.dse = sdac_ir::DseSummary {
        total_cycles: selected.total_cycles,
        area_mm2: selected.area.die / 1e6,
        tops: sel_tops,
        tops_per_w: sel_tops_per_w,
    };
    let selected = Candidate {
        config: cfg,
        ..selected
    };

    let top: Vec<TopEntry> = feasible
        .iter()
        .take(10)
        .map(|c| TopEntry {
            pe_rows: c.config.pe_rows,
            pe_cols: c.config.pe_cols,
            weight_sram_kb: c.config.weight_sram_kb,
            act_sram_kb: c.config.act_sram_kb,
            acc_sram_kb: c.config.acc_sram_kb,
            dma_bus_bits: c.config.dma_bus_bits,
            total_cycles: c.total_cycles,
            area_mm2: c.area.die / 1e6,
            tops: tops(c.total_cycles, macs, tech),
            tops_per_w: {
                let e = energy_pj(c, macs, tech);
                let s = c.total_cycles as f64 / (tech.target_freq_mhz * 1e6);
                if e > 0.0 && s > 0.0 {
                    tops(c.total_cycles, macs, tech) / (e * 1e-12 / s)
                } else {
                    0.0
                }
            },
        })
        .collect();

    Ok(Report {
        model: model.name.clone(),
        tech: tech.name.clone(),
        macs,
        precision: precision.name().to_string(),
        candidates_total: total.len() as u32,
        candidates_feasible: feasible.len() as u32,
        rejected_fit,
        rejected_area,
        sample_rejection: sample,
        selected,
        top,
        tops: sel_tops,
        energy_pj: sel_energy,
        tops_per_w: sel_tops_per_w,
    })
}

impl Report {
    /// The JSON report (`<out>.report.json`).
    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    /// The Markdown report (`<out>.report.md`).
    pub fn to_markdown(&self) -> String {
        let sel = &self.selected;
        let c = &sel.config;
        let a = &sel.area;
        let mut s = String::new();
        s.push_str(&format!(
            "# sdac DSE report — `{}` on `{}`\n\n",
            self.model, self.tech
        ));
        s.push_str(&format!(
            "- MACs: {} · precision: {}\n",
            self.macs, self.precision
        ));
        s.push_str(&format!(
            "- candidates: {} total, {} feasible ({} rejected on tile fit, {} over area)\n\n",
            self.candidates_total, self.candidates_feasible, self.rejected_fit, self.rejected_area
        ));
        s.push_str("## Selected configuration\n\n");
        s.push_str(
            "| pe_rows | pe_cols | weight KiB | act KiB | acc KiB | bus bits | cycles | area mm² | TOPS | TOPS/W |\n",
        );
        s.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        s.push_str(&format!(
            "| {} | {} | {} | {} | {} | {} | {} | {:.3} | {:.3} | {:.2} |\n\n",
            c.pe_rows,
            c.pe_cols,
            c.weight_sram_kb,
            c.act_sram_kb,
            c.acc_sram_kb,
            c.dma_bus_bits,
            sel.total_cycles,
            a.die / 1e6,
            self.tops,
            self.tops_per_w
        ));
        s.push_str("## Area breakdown (µm²)\n\n");
        s.push_str("| PEs | SRAM | vector | FIFO | router | raw | die |\n");
        s.push_str("|---:|---:|---:|---:|---:|---:|---:|\n");
        s.push_str(&format!(
            "| {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} | {:.0} |\n\n",
            a.pe, a.sram, a.vec, a.fifo, a.router, a.raw, a.die
        ));
        s.push_str("## Per-layer roofline (selected config)\n\n");
        s.push_str("| # | layer | shape | compute | dma B | dma cyc | nops | cycles |\n");
        s.push_str("|---:|---|---|---:|---:|---:|---:|---:|\n");
        for r in &sel.rows {
            s.push_str(&format!(
                "| {} | {} | {} | {} | {} | {} | {} | {} |\n",
                r.index, r.kind, r.shape, r.compute, r.dma_bytes, r.dma_cycles, r.nops, r.cycles
            ));
        }
        s.push_str("\n## Top-10 candidates\n\n");
        s.push_str("| pe | weight | act | acc | bus | cycles | area mm² | TOPS | TOPS/W |\n");
        s.push_str("|---:|---:|---:|---:|---:|---:|---:|---:|---:|\n");
        for t in &self.top {
            s.push_str(&format!(
                "| {}x{} | {} | {} | {} | {} | {} | {:.3} | {:.3} | {:.2} |\n",
                t.pe_rows,
                t.pe_cols,
                t.weight_sram_kb,
                t.act_sram_kb,
                t.acc_sram_kb,
                t.dma_bus_bits,
                t.total_cycles,
                t.area_mm2,
                t.tops,
                t.tops_per_w
            ));
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn tech(mm2: f64) -> TechSpec {
        TechSpec {
            name: "t".into(),
            max_die_area_mm2: mm2,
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

    #[test]
    fn grid_size() {
        let m = sdac_ir::model::ModelGraph {
            name: "g".into(),
            max_seq_len: None,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![sdac_ir::model::LayerSpec::RmsNorm { m: 8, n: 8 }],
        };
        let v = candidate_configs(&m, &tech(4.0), None);
        // 6x6 pe pairs x 6^3 sram x 5 bus
        assert_eq!(v.len(), 36 * 216 * 5);
        // Derived fields.
        for c in v.iter().take(36) {
            assert_eq!(c.vector_lanes, c.pe_cols);
            assert_eq!(
                c.fifo_depth,
                next_pow2(4.max(c.pe_rows)),
                "fifo for pe_rows={}",
                c.pe_rows
            );
            assert_eq!(c.spare_pe_cols, (c.pe_cols / 8).max(1));
        }
        assert_eq!(next_pow2(4), 4);
        assert_eq!(next_pow2(5), 8);
        assert_eq!(next_pow2(8), 8);
        assert_eq!(next_pow2(64), 64);
    }

    #[test]
    fn tiny_matmul_selects_something() {
        let m = sdac_ir::model::ModelGraph {
            name: "g".into(),
            max_seq_len: None,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![sdac_ir::model::LayerSpec::MatMul {
                m: 8,
                n: 8,
                k: 8,
                weight: Precision::Int8,
                act: Precision::Int8,
            }],
        };
        let r = explore(&m, &tech(16.0), None).expect("feasible");
        // 3D tiling: any matmul fits any grid point (all dimensions
        // tile), so every candidate is feasible.
        assert_eq!(r.candidates_feasible, r.candidates_total);
        assert_eq!(r.top.len(), 10);
        assert_eq!(
            r.top[0].total_cycles, r.selected.total_cycles,
            "top-1 is the selection"
        );
        // The selection is the min-cycle candidate; area tie-break ascending.
        for w in 1..r.top.len() {
            let (a, b) = (&r.top[w - 1], &r.top[w]);
            assert!(
                a.total_cycles < b.total_cycles
                    || (a.total_cycles == b.total_cycles && a.area_mm2 <= b.area_mm2),
                "top-10 is sorted"
            );
        }
        let cfg = &r.selected.config;
        assert!(cfg.validate().is_ok());
        assert!(cfg.dse.total_cycles == r.selected.total_cycles);
        assert!(r.tops > 0.0 && r.tops_per_w > 0.0);
        // Determinism.
        let r2 = explore(&m, &tech(16.0), None).expect("again");
        assert_eq!(r.selected.total_cycles, r2.selected.total_cycles);
        assert_eq!(r.to_json().expect("json"), r2.to_json().expect("json"));
    }

    #[test]
    fn no_feasible_candidate_errors_with_reason() {
        // d_h=128 exceeds pe_cols (<= 64 in the grid) for every candidate
        // (the QKV output width is a bank-wide C row): all 38,880 rejected
        // on tile fit, and the error carries a reason. (m no longer bounds
        // feasibility — the flash tiling tiles the sequence; k no longer
        // bounds it either — k-tiles in the C bank.)
        let m = sdac_ir::model::ModelGraph {
            name: "g".into(),
            max_seq_len: None,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![sdac_ir::model::LayerSpec::FusedAttention {
                m: 65,
                d: 512,
                heads: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: None,
                rope_dim: None,
            }],
        };
        let err = explore(&m, &tech(16.0), None).expect_err("infeasible");
        let msg = err.to_string();
        assert!(msg.contains("no feasible candidate"), "{msg}");
        assert!(msg.contains("tile fit"), "{msg}");
        assert!(
            msg.contains("FusedAttention"),
            "reason names the layer: {msg}"
        );
    }

    #[test]
    fn area_budget_rejects() {
        let m = sdac_ir::model::ModelGraph {
            name: "g".into(),
            max_seq_len: None,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![sdac_ir::model::LayerSpec::MatMul {
                m: 64,
                n: 64,
                k: 64,
                weight: Precision::Int8,
                act: Precision::Int8,
            }],
        };
        // 3D tiling makes the model fit every grid point (2x2 included),
        // so the area path needs a budget below the smallest candidate:
        // the 2x2 / 16 KiB x3 die is ~0.23 mm² (SRAM-dominated).
        let err = explore(&m, &tech(0.1), None).expect_err("infeasible");
        let msg = err.to_string();
        assert!(msg.contains("no feasible candidate"), "{msg}");
        assert!(msg.contains("over area"), "{msg}");
    }

    #[test]
    fn report_markdown_sections() {
        let m = sdac_ir::model::ModelGraph {
            name: "g".into(),
            max_seq_len: None,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![
                sdac_ir::model::LayerSpec::RmsNorm { m: 8, n: 8 },
                sdac_ir::model::LayerSpec::MatMul {
                    m: 8,
                    n: 8,
                    k: 8,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                },
            ],
        };
        let r = explore(&m, &tech(16.0), None).expect("feasible");
        let md = r.to_markdown();
        for section in [
            "Selected configuration",
            "Area breakdown",
            "Per-layer roofline",
            "Top-10 candidates",
        ] {
            assert!(md.contains(section), "missing `{section}`:\n{md}");
        }
        let js = r.to_json().expect("json");
        assert!(js.contains("\"candidates_total\""));
    }

    // ---- constraints (doc §6) -------------------------------------------

    fn tiny_model() -> sdac_ir::model::ModelGraph {
        sdac_ir::model::ModelGraph {
            name: "g".into(),
            max_seq_len: None,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![sdac_ir::model::LayerSpec::MatMul {
                m: 8,
                n: 8,
                k: 8,
                weight: Precision::Int8,
                act: Precision::Int8,
            }],
        }
    }

    #[test]
    fn pinned_fields_filter_the_grid() {
        let m = tiny_model();
        // 3D tiling: every grid point of this model is feasible, so the
        // candidate counts pin the filter exactly.
        let c = HwConstraints {
            pe_rows: Some(8),
            pe_cols: Some(8),
            ..Default::default()
        };
        let v = candidate_configs(&m, &tech(4.0), Some(&c));
        // pe shape pinned -> 1 x 1 x 6^3 sram x 5 bus = 1080.
        assert_eq!(v.len(), 1080);
        assert!(v.iter().all(|cfg| cfg.pe_rows == 8 && cfg.pe_cols == 8));

        // Pinning every grid dimension leaves exactly one candidate.
        let full = HwConstraints {
            pe_rows: Some(16),
            pe_cols: Some(32),
            weight_sram_kb: Some(64),
            act_sram_kb: Some(128),
            acc_sram_kb: Some(256),
            dma_bus_bits: Some(512),
            ..Default::default()
        };
        let v = candidate_configs(&m, &tech(4.0), Some(&full));
        assert_eq!(v.len(), 1);
        let cfg = &v[0];
        assert_eq!((cfg.pe_rows, cfg.pe_cols, cfg.weight_sram_kb), (16, 32, 64));
        assert_eq!(
            (cfg.act_sram_kb, cfg.acc_sram_kb, cfg.dma_bus_bits),
            (128, 256, 512)
        );

        // explore honours the pins end to end.
        let r = explore(&m, &tech(16.0), Some(&c)).expect("feasible");
        assert_eq!(r.candidates_total, 1080);
        assert_eq!(r.selected.config.pe_rows, 8);
        assert_eq!(r.selected.config.pe_cols, 8);
    }

    #[test]
    fn off_grid_pin_collapses_the_dimension() {
        let m = tiny_model();
        // 7 is not on the PE grid: the pin still collapses the dimension
        // (tile fit decides feasibility, not grid membership).
        let c = HwConstraints {
            pe_rows: Some(7),
            ..Default::default()
        };
        let v = candidate_configs(&m, &tech(4.0), Some(&c));
        // 1 (pinned pe_rows) x 6 pe_cols x 6^3 sram x 5 bus.
        assert_eq!(v.len(), 6480);
        assert!(v.iter().all(|cfg| cfg.pe_rows == 7));
        let r = explore(&m, &tech(16.0), Some(&c)).expect("feasible");
        assert_eq!(r.selected.config.pe_rows, 7);
    }

    #[test]
    fn infeasible_with_pins_lists_the_pins() {
        // d_h=128 exceeds every grid pe_cols (tile fit fails everywhere),
        // so the sweep is infeasible for any pin — the error must name
        // them. (m is no longer the infeasibility driver: the flash
        // tiling tiles the sequence.)
        let m = sdac_ir::model::ModelGraph {
            name: "g".into(),
            max_seq_len: None,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![sdac_ir::model::LayerSpec::FusedAttention {
                m: 65,
                d: 512,
                heads: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: None,
                rope_dim: None,
            }],
        };
        let c = HwConstraints {
            dma_bus_bits: Some(128),
            acc_sram_kb: Some(64),
            ..Default::default()
        };
        let err = explore(&m, &tech(16.0), Some(&c)).expect_err("infeasible");
        let msg = err.to_string();
        assert!(msg.contains("no feasible candidate"), "{msg}");
        // Declaration order: acc_sram_kb before dma_bus_bits.
        assert!(
            msg.contains("pinned: acc_sram_kb = 64, dma_bus_bits = 128"),
            "{msg}"
        );
    }

    #[test]
    fn pinned_spare_sram_rows_overrides_the_default() {
        let m = tiny_model();
        let c = HwConstraints {
            spare_sram_rows: Some(5),
            ..Default::default()
        };
        let v = candidate_configs(&m, &tech(4.0), Some(&c));
        // Not a grid dimension: the full grid remains, every candidate
        // carries the pinned spare count.
        assert_eq!(v.len(), 36 * 216 * 5);
        assert!(v.iter().all(|cfg| cfg.spare_sram_rows == 5));
        let r = explore(&m, &tech(16.0), Some(&c)).expect("feasible");
        assert_eq!(r.selected.config.spare_sram_rows, 5);
    }

    #[test]
    fn invalid_pin_fails_before_the_sweep() {
        let m = tiny_model();
        let c = HwConstraints {
            dma_bus_bits: Some(96),
            ..Default::default()
        };
        let err = explore(&m, &tech(16.0), Some(&c)).expect_err("invalid pin");
        assert!(err.to_string().contains("dma_bus_bits"), "{err}");
    }
}
