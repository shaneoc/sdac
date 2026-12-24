//! `CycleSim` throughput bench: the `sdac verify` run path (model ->
//! compile -> NPU harness -> run to halt) on a pinned config, reporting
//! simulated cycles per second.
//!
//! Each *sample* is one complete run from a fresh [`Harness`]; only the
//! start + run-to-halt window is timed (`Harness::new` + program load are
//! measured separately as *setup*). Samples are stacked until the timed
//! window exceeds `--min-duration-ms`, so the numbers stay meaningful as
//! the simulator gets faster (and a config that becomes too quick to
//! measure can be swapped for a larger one without code changes).
//!
//! ```text
//! cargo bench --bench sim                                  # default: large config
//! cargo bench --bench sim -- --config small               # 8x8 test config
//! cargo bench --bench sim -- --config both --runs 5
//! ```
//!
//! The sim is deterministic, so cycles/run must be identical across
//! samples; the bench reports the median and flags any drift.

use std::time::{Duration, Instant};

use anyhow::{Context, Result, bail};
use sdac_arch::Harness;
use sdac_compiler::{Compiler, fill_ext};
use sdac_ir::model::ModelFile;
use sdac_ir::{HwConfig, Precision};

/// One bench case: a pinned [`HwConfig`] + the model TOML compiled for it.
struct Case {
    name: &'static str,
    cfg: HwConfig,
    model_toml: &'static str,
}

/// The 8x8 test config (same geometry as the `sdac-arch` e2e tests) with
/// a tiny 8x8x8 Int8 matmul. Fast, but increasingly noise-prone as the
/// simulator speeds up.
fn small_case() -> Case {
    Case {
        name: "small (8x8 Int8, 32/32/16 KiB, 128-bit bus)",
        cfg: sdac_arch::harness::test_cfg(),
        model_toml: "\
[[model]]
name = \"bench-small\"
seed = 7

[[model.layers]]
kind = \"MatMul\"
m = 8
n = 8
k = 8
weight = \"Int8\"
act = \"Int8\"
",
    }
}

/// A 32x32 Int8 config (1024 PEs) with a 32x32x32 Int8 matmul: a
/// representative mid-size workload (PE-array stream + DMA + MBIST).
fn large_case() -> Case {
    Case {
        name: "large (32x32 Int8, 32/32/16 KiB, 128-bit bus)",
        cfg: HwConfig {
            model: "bench-large".into(),
            tech: "t".into(),
            pe_rows: 32,
            pe_cols: 32,
            precision: Precision::Int8,
            weight_sram_kb: 32,
            act_sram_kb: 32,
            acc_sram_kb: 16,
            dma_bus_bits: 128,
            vector_lanes: 8,
            fifo_depth: 32,
            spare_pe_cols: 1,
            spare_sram_rows: 1,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            dse: Default::default(),
        },
        model_toml: "\
[[model]]
name = \"bench-large\"
seed = 7

[[model.layers]]
kind = \"MatMul\"
m = 32
n = 32
k = 32
weight = \"Int8\"
act = \"Int8\"
",
    }
}

/// Bench options (hand-rolled parsing: the bench stays dependency-free).
struct Args {
    config: String,
    runs: usize,
    min_duration: Duration,
    cap: u64,
}

fn parse_args() -> Result<Args> {
    let mut config = "large".to_string();
    let mut runs = 3usize;
    let mut min_ms = 200u64;
    let mut cap = 20_000_000u64;
    let mut it = std::env::args().skip(1);
    while let Some(a) = it.next() {
        match a.as_str() {
            "--config" => config = it.next().context("--config needs a value")?,
            "--runs" => runs = it.next().context("--runs needs a value")?.parse()?,
            "--min-duration-ms" => {
                min_ms = it
                    .next()
                    .context("--min-duration-ms needs a value")?
                    .parse()?
            }
            "--cap" => cap = it.next().context("--cap needs a value")?.parse()?,
            // `cargo bench` appends `--bench` to harness=false binaries;
            // harmless, ignore it.
            "--bench" => {}
            "--help" | "-h" => {
                println!(
                    "usage: sim-bench [--config small|large|both] [--runs N] \
                     [--min-duration-ms N] [--cap N]"
                );
                std::process::exit(0);
            }
            other => bail!("unknown argument `{other}` (see --help)"),
        }
    }
    if runs == 0 {
        bail!("--runs must be >= 1");
    }
    Ok(Args {
        config,
        runs,
        min_duration: Duration::from_millis(min_ms),
        cap,
    })
}

/// One timed sample: a full fresh-Harness run.
struct Sample {
    cycles: u64,
    /// start + run-to-halt (the measured window).
    window: Duration,
    /// Harness::new + fill_ext + load_program (excluded from the window).
    setup: Duration,
    /// The cycle-sim backend that ran this sample (`jit` / `interp`).
    backend: &'static str,
}

/// Median of a copy of `v` (leaves `v` untouched).
fn median(v: &[f64]) -> f64 {
    let mut s = v.to_vec();
    s.sort_by(f64::total_cmp);
    let n = s.len();
    if n % 2 == 1 {
        s[n / 2]
    } else {
        0.5 * (s[n / 2 - 1] + s[n / 2])
    }
}

fn min_max(v: &[f64]) -> (f64, f64) {
    let mut lo = f64::INFINITY;
    let mut hi = f64::NEG_INFINITY;
    for &x in v {
        lo = lo.min(x);
        hi = hi.max(x);
    }
    (lo, hi)
}

fn bench_case(case: &Case, args: &Args) -> Result<()> {
    case.cfg.validate().context("bench config invalid")?;
    let file = ModelFile::from_toml(case.model_toml).context("parsing bench model")?;
    let graph = file.get(None)?.clone();
    let program = Compiler::lower(&graph, &case.cfg).context("lowering the bench model")?;
    let (plan, sched) = Compiler::schedule(&program, &case.cfg).context("scheduling")?;
    let ext_len = (plan.total_bytes as usize).next_multiple_of(4).max(4);
    let uops = sched.uops.len() as u32;

    let one = || -> Result<Sample> {
        let t0 = Instant::now();
        let mut h = Harness::new(&case.cfg, uops, ext_len)
            .context("building the NPU harness (DAG + CycleSim + reset)")?;
        let backend = h.backend_name();
        fill_ext(&mut h.ext, &program, &plan).context("filling ext memory")?;
        h.load_program(&sched.uops)
            .context("boot-loading the uop ROM")?;
        let setup = t0.elapsed();
        let t1 = Instant::now();
        h.run_single_pass(0, sched.subroutines[1].start_pc, args.cap)
            .context("simulation did not halt")?;
        let window = t1.elapsed();
        let stats = h.stats().context("reading sim stats")?;
        Ok(Sample {
            cycles: stats.cycles,
            window,
            setup,
            backend,
        })
    };

    // Warmup sample (also estimates the single-run window for stacking).
    let w = one()?;
    let est_ms = w.window.as_millis().max(1) as u64;
    let reps = (args.min_duration.as_millis().max(1) as u64)
        .div_ceil(est_ms)
        .clamp(1, 4096) as usize;

    let mut rates: Vec<f64> = Vec::new();
    let mut windows: Vec<f64> = Vec::new();
    let mut setups: Vec<f64> = Vec::new();
    let mut cycles_per_run: Vec<u64> = Vec::new();
    for _ in 0..args.runs {
        let (mut cyc, mut win, mut set) = (0u64, Duration::ZERO, Duration::ZERO);
        for _ in 0..reps {
            let s = one()?;
            cyc += s.cycles;
            win += s.window;
            set += s.setup;
            cycles_per_run.push(s.cycles);
        }
        let win_s = win.as_secs_f64();
        rates.push(cyc as f64 / win_s);
        windows.push(win_s / reps as f64);
        setups.push(set.as_secs_f64() / reps as f64);
    }

    let mut cyc = cycles_per_run.clone();
    cyc.sort_unstable();
    let med_cycles = *cyc.first().context("no samples")?;
    let drift = cycles_per_run.iter().any(|&c| c != med_cycles);
    let (w_lo, w_hi) = min_max(&windows);
    let (r_lo, r_hi) = min_max(&rates);

    println!("bench sim: {}", case.name);
    println!(
        "  {} measurements x {} samples (min window {} ms), cap {}",
        args.runs,
        reps,
        args.min_duration.as_millis(),
        args.cap
    );
    println!("  backend:     {}", w.backend);
    println!(
        "  cycles/run:  {}{}",
        med_cycles,
        if drift {
            "   WARNING: cycles drifted across samples!"
        } else {
            ""
        }
    );
    println!(
        "  window/run:  median {:.4} s   (min {:.4}, max {:.4})",
        median(&windows),
        w_lo,
        w_hi
    );
    println!("  setup/run:   median {:.4} s", median(&setups));
    println!(
        "  cycles/s:    median {:.0}   (min {:.0}, max {:.0})",
        median(&rates),
        r_lo,
        r_hi
    );
    Ok(())
}

fn main() -> Result<()> {
    let args = parse_args()?;
    let cases: Vec<Case> = match args.config.as_str() {
        "small" => vec![small_case()],
        "large" => vec![large_case()],
        "both" => vec![small_case(), large_case()],
        other => bail!("unknown --config `{other}` (small|large|both)"),
    };
    for case in &cases {
        bench_case(case, &args)?;
    }
    Ok(())
}
