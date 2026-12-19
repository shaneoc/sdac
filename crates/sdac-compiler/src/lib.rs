//! `sdac-compiler` — the `ModelGraph` -> microcode compiler (doc §5):
//!
//! - [`lowering`] maps the model graph to a [`Program`] — a flat list of
//!   primitive ops (matmul + vector-post) over named tensors, including
//!   every pure data movement (ScaleShift/Extend) as an explicit op;
//! - [`plan`] lays every staged tensor out in contiguous off-chip regions;
//! - [`scheduler`] places the program on the banks and emits the
//!   boot-loadable uop list (a [`Schedule`]);
//! - [`golden`] interprets the program bit-exactly and stages the off-chip
//!   memory, so a harness run can be checked end-to-end;
//! - [`bundle`] packs the compiled artifact (config + graph + plan + uops
//!   + staged off-chip image) into a single `.sdac-bin` file.
//!
//! All of them walk the same [`Program`], so they cannot disagree about
//! the dataflow.

use anyhow::Result;
use sdac_ir::HwConfig;
use sdac_ir::ModelGraph;

pub mod bundle;
pub mod golden;
pub mod lowering;
pub mod plan;
pub mod program;
pub mod scheduler;

pub use bundle::{BUNDLE_MAGIC, BUNDLE_VERSION, Bundle, GgufStageReport, ext_len};
pub use golden::{
    fill_ext, input_values, run as golden_run, run_all as golden_run_all,
    run_all_seeded as golden_run_all_seeded, run_all_sub as golden_run_all_sub,
    run_seeded as golden_run_seeded, run_sub as golden_run_sub, weight_draw,
};
pub use lowering::{lower, lower_cached, lower_dispatch};
pub use plan::{Region, RegionLayout, TensorPlan, build_plan};
pub use program::{
    Domain, MatMul, NO_TENSOR, PrimOp, Program, StreamSpec, Subroutine, Tensor, VecOp,
};
pub use scheduler::{Schedule, est_cycles, schedule, uop_rom_report};

/// The compiler entry points (doc §5): graph -> Program -> Schedule.
pub struct Compiler;

impl Compiler {
    /// Lower a model graph to a `Program` for the target geometry `cfg`
    /// (doc §5.1; only `FusedAttention` is cfg-dependent — fast path vs
    /// flash tiling). Dispatches on the graph: a `max_seq_len` lowers to the
    /// cached prefill + decode program ([`lowering::lower_cached`]), else the
    /// single-pass program ([`lowering::lower`]).
    pub fn lower(graph: &ModelGraph, cfg: &HwConfig) -> Result<Program> {
        lowering::lower_dispatch(graph, cfg)
    }

    /// Plan + schedule a program on a concrete configuration (doc §5.2).
    /// Returns the off-chip plan (region addresses) and the uop schedule;
    /// `Schedule::verify` runs inside, so a returned schedule is legal.
    pub fn schedule(program: &Program, cfg: &HwConfig) -> Result<(TensorPlan, Schedule)> {
        let plan = build_plan(program, cfg)?;
        let sched = scheduler::schedule(program, &plan, cfg)?;
        Ok((plan, sched))
    }
}
