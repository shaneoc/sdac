//! The golden interpreter (doc §5.1): walks the `Program` op list and
//! reproduces the hardware's bit-exact value flow.
//!
//! - matmuls accumulate in i64 and truncate to i32 (the PE accumulator is
//!   i32; wrapping is equivalent mod 2^32, and the head-accumulated Y
//!   matches the bank's wrapping 32-bit RMW adds);
//! - every vector op calls the shared `ir::fp` functions, which the RTL
//!   mirrors bit-for-bit;
//! - C-domain tensors store *word* values: every hardware C word holds the
//!   true sign-extended value, so the stored i32 is exactly the word the
//!   pipe would see (including the Int8-in-C regions, whose words hold the
//!   Int8 value sign-extended);
//! - the run is **image-backed**: [`run`] / [`run_all`] read the model
//!   input and every weight block straight out of the staged off-chip
//!   image (`ext`) at the plan's region addresses — the same bytes the
//!   hardware's DMA loads — so a bundle whose image carries staged GGUF
//!   weights verifies against exactly those weights. A matmul's B operand
//!   is either an off-chip weight tensor (read from the image) or a
//!   computed A8 region (the FusedAttention A->W re-packs), taken from the
//!   program data;
//! - [`run_seeded`] / [`run_all_seeded`] are the convenience helpers for
//!   the `.toml` path: they stage the image with [`fill_ext`] (the seeded
//!   `weight_draw` blocks + input draws) and delegate, so their results
//!   are bit-identical to reading a `fill_ext`-staged image.

use anyhow::{Result, bail, ensure};
use sdac_ir::HwConfig;
use sdac_ir::Precision;
use sdac_ir::fp;
use sdac_ir::microcode::VecKind;
use sdac_ir::model::{pack_weights, unpack_weights};
use sdac_ir::rng::XorShift64;

use crate::plan::{TensorPlan, weight_consumers};
use crate::program::{Domain, PrimOp, Program, StreamSpec, VecOp, flatten_ops};
use crate::scheduler::loop_state_tensors;

/// The Flash Attention per-query-tile row state (doc §2.2/§5.1), keyed by
/// the query tile's O_acc tensor id: one `(m_i, l_i)` pair per query row.
/// The pipe holds the same state in `v_mx`/`v_se` across the per-row
/// uops (cleared by the `VEC_FLAG_RESET` uop); a key absent at a
/// `FlashSoftmax` starts the tile's state at `(i32::MIN, 0)` — the
/// RESET-equivalent — and `FlashNormalize` consumes it (removing the key).
type FlashState = std::collections::HashMap<u32, Vec<(i32, i64)>>;

/// Run the program's `main` subroutine against the staged off-chip image
/// and return the output tensor's values (row-major i32). `ext` holds the
/// input draws and the packed weight blocks at the plan's region addresses
/// (what the hardware `ext` holds at start); see [`run_seeded`] for the
/// seeded-image path. `pos_offset` is the runtime sequence index of the
/// first new token (0 for a single-pass run; a cached decode step `k`
/// drives `k`): it feeds RoPE's absolute angle, the KV-mask bound, and the
/// cache row base (doc §5.1). The run writes every produced persistent
/// (KV/state) tensor back to its region, so the cached flow carries the
/// cache across subroutine runs in the same `ext` image.
pub fn run(
    program: &Program,
    plan: &TensorPlan,
    ext: &mut [u8],
    pos_offset: u32,
) -> Result<Vec<i32>> {
    let mut data = run_all(program, plan, ext, pos_offset)?;
    take_output(program, program.main().output, &mut data)
}

/// Run one `Program` subroutine (by index into `Program::subroutines`) and
/// return its output tensor's values. The cached flow runs `prefill`
/// (pos_offset 0) once, then `decode` once per step at the step's
/// `pos_offset` — against the same `ext` image, whose persistent KV/state
/// regions carry the cache across steps (the run writes the produced
/// persistent tensors back to their regions).
pub fn run_sub(
    program: &Program,
    plan: &TensorPlan,
    ext: &mut [u8],
    sub_idx: usize,
    pos_offset: u32,
) -> Result<Vec<i32>> {
    let mut data = run_all_sub(program, plan, ext, sub_idx, pos_offset)?;
    let out = program
        .subroutines
        .get(sub_idx)
        .ok_or_else(|| anyhow::anyhow!("program has no subroutine {sub_idx}"))?
        .output;
    take_output(program, out, &mut data)
}

/// Run the program's `main` subroutine and return every produced tensor's
/// final values, indexed by tensor id (row-major i32). Weight tensors are
/// never produced (they are only read off-chip from the image) and stay
/// `None`.
///
/// The staged off-chip regions of a run hold exactly these values at
/// halt: a region's final content is the last value stored into it, and
/// every tile/store of a region lands the corresponding slice of the
/// tensor's final data.
pub fn run_all(
    program: &Program,
    plan: &TensorPlan,
    ext: &mut [u8],
    pos_offset: u32,
) -> Result<Vec<Option<Vec<i32>>>> {
    run_all_sub(program, plan, ext, 0, pos_offset)
}

/// [`run_all`] for one subroutine (see [`run_sub`]).
pub fn run_all_sub(
    program: &Program,
    plan: &TensorPlan,
    ext: &mut [u8],
    sub_idx: usize,
    pos_offset: u32,
) -> Result<Vec<Option<Vec<i32>>>> {
    let sub = program
        .subroutines
        .get(sub_idx)
        .ok_or_else(|| anyhow::anyhow!("program has no subroutine {sub_idx}"))?;
    let mut data: Vec<Option<Vec<i32>>> = vec![None; program.tensors.len()];
    // The Flash Attention row state (doc §2.2/§5.1): the per-query-tile
    // (m_i, l_i) carried across the FlashSoftmax uops.
    let mut flash: FlashState = Default::default();
    // The subroutine-level produced set (doc §5.2): the input plus every
    // top-level op's output, `Loop` opaque — the key the loop state scan
    // ([`loop_state_tensors`]) uses to tell a real top-level resident from
    // zero-initialized loop state. The scheduler computes the same set.
    let top_produced: std::collections::HashSet<u32> = {
        let mut s: std::collections::HashSet<u32> = std::collections::HashSet::new();
        s.insert(sub.input);
        for op in sub.ops.iter() {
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

    // Model input: the staged input region (the seeded Int8 draws for a
    // `fill_ext` image, the bundle embeddings otherwise).
    let in_t = program.tensor(sub.input)?;
    data[in_t.id as usize] = Some(input_from_ext(program, plan, ext, in_t.id)?);

    for (i, op) in sub.ops.iter().enumerate() {
        match op {
            PrimOp::MatMul(mm) => {
                let a_t = program.tensor(mm.a)?;
                let a = match data[mm.a as usize].as_ref() {
                    Some(a) => a.clone(),
                    // A persistent (KV/state) tensor the run has not
                    // produced reads its staged region — the cache contents
                    // the previous step stored (doc §5.2).
                    None if a_t.persistent => persistent_from_ext(program, plan, ext, mm.a)?,
                    None => {
                        bail!("op {i}: matmul A tensor {} not produced", mm.a);
                    }
                };
                let b = if program.tensor(mm.b)?.domain == Domain::W {
                    // The off-chip block (tensor, b_off) — the exact bytes
                    // the DMA W-loads for every consumer.
                    weight_block_from_ext(plan, ext, mm.b, mm.b_off, mm.weight)?
                } else {
                    let b_t = program.tensor(mm.b)?;
                    match data[mm.b as usize].clone() {
                        Some(b) => b,
                        None if b_t.persistent => persistent_from_ext(program, plan, ext, mm.b)?,
                        None => {
                            bail!("op {i}: matmul B tensor {} not produced", mm.b);
                        }
                    }
                };
                // The A8 re-pack B's row window (the decode V cache's
                // stacked group window): B view row `t` is region row
                // `b_row_off + t`. A W-domain B's `b_off` selected the
                // weight block (applied above), so its row window is 0.
                let b_row_off = if program.tensor(mm.b)?.domain == Domain::W {
                    0
                } else {
                    mm.b_off
                };
                let c_old = data[mm.c as usize].clone().unwrap_or_default();
                let mut c = vec![0i32; (mm.m * mm.n) as usize];
                for r in 0..mm.m {
                    for j in 0..mm.n {
                        let mut acc: i64 = 0;
                        for t in 0..mm.k {
                            // `a_off` is the A region's ROW offset (the
                            // flash path's per-tile Q/K/V projections read
                            // sub-row ranges of X; every other program
                            // carries 0).
                            let av = a[(r + mm.a_off) as usize * a_t.cols as usize + t as usize];
                            let bv = b[(t + b_row_off) as usize * mm.n as usize + j as usize];
                            acc += i64::from(av) * i64::from(bv);
                        }
                        let base = c_old
                            .get(r as usize * mm.n as usize + j as usize)
                            .copied()
                            .unwrap_or(0);
                        c[r as usize * mm.n as usize + j as usize] = (i64::from(base) + acc) as i32;
                    }
                }
                data[mm.c as usize] = Some(c);
            }
            PrimOp::Vec(v) => {
                // The operands are cloned out of `data` so a flash op can
                // write its rescaled O_acc back through `&mut data`. A
                // persistent (KV/state) operand the run has not produced
                // reads its staged region — the cache contents the
                // previous step stored (doc §5.2).
                let in1 = match data[v.in1 as usize].clone() {
                    Some(x) => x,
                    None if program.tensor(v.in1)?.persistent => {
                        persistent_from_ext(program, plan, ext, v.in1)?
                    }
                    None => bail!("op {i}: vec in1 tensor {} not produced", v.in1),
                };
                let in2 = if v.in2 != crate::program::NO_TENSOR {
                    match data[v.in2 as usize].clone() {
                        Some(x) => Some(x),
                        None if program.tensor(v.in2)?.persistent => {
                            Some(persistent_from_ext(program, plan, ext, v.in2)?)
                        }
                        None => None,
                    }
                } else {
                    None
                };
                let o = vec_compute(
                    program,
                    plan,
                    ext,
                    i,
                    v,
                    &in1,
                    in2.as_deref(),
                    pos_offset,
                    &mut data,
                    &mut flash,
                )?;
                // In-place RoPE over a sub-view of a wider tensor: write
                // the region back into a copy of the full tensor's data
                // (every other op's output is exactly the region).
                if v.kind == VecKind::RoPE {
                    let mut full = in1.clone();
                    let cols = full.len() / v.m as usize;
                    for r in 0..v.m {
                        for j in 0..v.n {
                            full[r as usize * cols + v.off1 as usize + j as usize] =
                                o[r as usize * v.n as usize + j as usize];
                        }
                    }
                    data[v.out as usize] = Some(full);
                } else if v.kind == VecKind::FlashNormalize {
                    // The head's o8 (m × d_h) A8 tensor is shared across
                    // the query tiles: merge the tile's `v.m` rows into the
                    // running tensor at the tile's row base (`pos`) — the
                    // FN uops write their rows at `row_off + pos + r` in
                    // the A bank (doc §5.1) — instead of replacing it.
                    let out_t = program.tensor(v.out)?;
                    ensure!(
                        out_t.cols == v.n,
                        "op {i}: FlashNormalize output width {} != the o8 tensor's \
                         {} columns",
                        v.n,
                        out_t.cols
                    );
                    let mut full = data[v.out as usize]
                        .take()
                        .unwrap_or_else(|| vec![0i32; (out_t.rows * out_t.cols) as usize]);
                    ensure!(
                        full.len() == (out_t.rows * out_t.cols) as usize,
                        "op {i}: FlashNormalize o8 tensor data width {} != the \
                         {}x{} region",
                        full.len(),
                        out_t.rows,
                        out_t.cols
                    );
                    for r in 0..v.m {
                        for j in 0..v.n {
                            full[(r + v.pos) as usize * v.n as usize + j as usize] =
                                o[r as usize * v.n as usize + j as usize];
                        }
                    }
                    data[v.out as usize] = Some(full);
                } else {
                    data[v.out as usize] = Some(o);
                }
            }
            PrimOp::Loop {
                count,
                streams,
                weight_off_step,
                body,
            } => {
                // Top level: no inherited stream bases, no enclosing
                // weight offset.
                run_loop(
                    program,
                    plan,
                    ext,
                    &mut data,
                    i,
                    *count,
                    streams,
                    *weight_off_step,
                    body,
                    &[],
                    0,
                    pos_offset,
                    &mut flash,
                    &top_produced,
                )?;
            }
            PrimOp::CacheWrite(cw) => {
                // The golden mirror of the scheduler's FLAG_KV_POS DmaStore:
                // merge `cw.m` rows of `src` into `dst`'s view at row
                // `pos_offset` (the dst view is the produced value, else a
                // persistent ext read — the cache contents a previous step
                // stored — else zeros), doc §5.1.
                let src_t = program.tensor(cw.src)?;
                let dst_t = program.tensor(cw.dst)?;
                ensure!(
                    src_t.domain == Domain::A8 && dst_t.domain == Domain::A8,
                    "op {i}: CacheWrite operands must be A8 (src `{}`, dst `{}`)",
                    src_t.name,
                    dst_t.name
                );
                // The dst is normally the persistent KV cache; the flash
                // path's packed tile slice stores (kv_pos = false) target
                // a scratch A8 region instead (the chain completes before
                // the KV frame reads it).
                ensure!(
                    src_t.rows >= cw.m && cw.m >= 1,
                    "op {i}: CacheWrite row count {} exceeds src `{}`'s {} rows",
                    cw.m,
                    src_t.name,
                    src_t.rows
                );
                ensure!(
                    src_t.cols == dst_t.cols,
                    "op {i}: CacheWrite src `{}` ({} cols) != dst `{}` ({} cols)",
                    src_t.name,
                    src_t.cols,
                    dst_t.name,
                    dst_t.cols
                );
                ensure!(
                    cw.iter_step == 0,
                    "op {i}: CacheWrite iter_step > 0 is a loop-body op, not a top-level op"
                );
                // The stacked cache's static group window: the merge row is
                // `row_off + pos_offset` for the KV-cache form (the golden
                // mirror of the scheduler's FLAG_KV_POS store at region row
                // row_off); a `kv_pos = false` store (the flash packed tile
                // slice, scratch dst) has no runtime shift.
                let pos = if cw.kv_pos { pos_offset } else { 0 };
                ensure!(
                    cw.row_off + pos + cw.m <= dst_t.rows,
                    "op {i}: CacheWrite rows [{} + {}) exceed dst `{}`'s {} rows",
                    cw.row_off + pos,
                    cw.m,
                    dst_t.name,
                    dst_t.rows
                );
                let src = data[cw.src as usize]
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("op {i}: CacheWrite src not produced"))?
                    .clone();
                let mut dst_data: Vec<i32> = match data[cw.dst as usize].take() {
                    Some(d) => d,
                    None if dst_t.persistent => persistent_from_ext(program, plan, ext, cw.dst)?,
                    None => vec![0i32; (dst_t.rows * dst_t.cols) as usize],
                };
                let cols = src_t.cols as usize;
                let row0 = cw.row_off + pos;
                for r in 0..cw.m {
                    for c in 0..cols {
                        dst_data[(row0 + r) as usize * cols + c] = src[r as usize * cols + c];
                    }
                }
                data[cw.dst as usize] = Some(dst_data);
            }
        }
    }

    // Write every produced persistent (KV/state) tensor back to its region:
    // the cached flow carries the cache across subroutine runs in the same
    // `ext` image (prefill -> decode steps). The write is guarded to the
    // plan's persistent front block — a persistent tensor outside it is a
    // plan/lowering bug, not a silent overwrite of scratch.
    for t in &program.tensors {
        if !t.persistent {
            continue;
        }
        let Some(vals) = data[t.id as usize].as_ref() else {
            continue;
        };
        let region = plan.region(t.id).ok_or_else(|| {
            anyhow::anyhow!("persistent tensor `{}` has no off-chip region", t.name)
        })?;
        ensure!(
            region.ext_addr >= plan.state_block_base
                && region.ext_addr + region.size() <= plan.state_block_end,
            "persistent tensor `{}` region [{}, {}) is outside the state block [{}, {})",
            t.name,
            region.ext_addr,
            region.ext_addr + region.size(),
            plan.state_block_base,
            plan.state_block_end
        );
        for r in 0..t.rows {
            for c in 0..t.cols {
                let off =
                    region.ext_addr as usize + r as usize * region.stride as usize + c as usize;
                let Some(byte) = ext.get_mut(off) else {
                    bail!(
                        "persistent region byte {off} past the {}-byte image",
                        ext.len()
                    );
                };
                *byte = vals[r as usize * t.cols as usize + c as usize] as i8 as u8;
            }
        }
    }

    Ok(data)
}

/// Run the program on a freshly staged seeded image and return the output
/// tensor's values: `build_plan` -> [`fill_ext`] (the seeded input draws +
/// `weight_draw` blocks) -> [`run`]. Bit-identical to running the
/// `fill_ext`-staged image (the `.toml` path and the unit tests).
pub fn run_seeded(program: &Program, cfg: &HwConfig) -> Result<Vec<i32>> {
    let mut data = run_all_seeded(program, cfg)?;
    take_output(program, program.main().output, &mut data)
}

/// [`run_all`] on a freshly staged seeded image (see [`run_seeded`]).
pub fn run_all_seeded(program: &Program, cfg: &HwConfig) -> Result<Vec<Option<Vec<i32>>>> {
    let plan = crate::plan::build_plan(program, cfg)?;
    let mut ext = vec![0u8; crate::bundle::ext_len(&plan)];
    fill_ext(&mut ext, program, &plan)?;
    run_all(program, &plan, &mut ext, 0)
}

/// Take a subroutine's output tensor values out of a finished `run_all_sub`
/// state.
fn take_output(program: &Program, out: u32, data: &mut [Option<Vec<i32>>]) -> Result<Vec<i32>> {
    let out_t = program.tensor(out)?;
    let vals = data
        .get_mut(out as usize)
        .and_then(std::option::Option::take)
        .ok_or_else(|| anyhow::anyhow!("output tensor not produced"))?;
    Ok(vals
        .into_iter()
        .take((out_t.rows * out_t.cols) as usize)
        .collect())
}

/// The input values read from the staged input region of `tensor`: the
/// region's `rows x cols` Int8 bytes at the region stride (what
/// [`fill_ext`] and the CLI `stage_input` write).
fn input_from_ext(
    program: &Program,
    plan: &TensorPlan,
    ext: &[u8],
    tensor: u32,
) -> Result<Vec<i32>> {
    let in_t = program.tensor(tensor)?;
    let region = plan
        .region(tensor)
        .ok_or_else(|| anyhow::anyhow!("plan has no input region"))?;
    let mut vals = Vec::with_capacity((in_t.rows * in_t.cols) as usize);
    for r in 0..in_t.rows {
        for c in 0..in_t.cols {
            let off = region.ext_addr as usize + r as usize * region.stride as usize + c as usize;
            let byte = *ext.get(off).ok_or_else(|| {
                anyhow::anyhow!("input region byte {off} past the {}-byte image", ext.len())
            })?;
            vals.push(byte as i8 as i32);
        }
    }
    Ok(vals)
}

/// A persistent (cached KV/state) tensor's values read from the staged
/// off-chip image: its region's `rows x cols` Int8 bytes, sign-extended,
/// row-major at the region stride — the cache contents a previous step
/// (prefill, or an earlier decode step) stored. The persistent block is
/// A-store rows (tight `Dense`/`ASlot` pitch), so no `cfg` is needed.
fn persistent_from_ext(
    program: &Program,
    plan: &TensorPlan,
    ext: &[u8],
    tensor: u32,
) -> Result<Vec<i32>> {
    let t = program.tensor(tensor)?;
    ensure!(
        t.persistent,
        "tensor `{}` is not a persistent tensor",
        t.name
    );
    let region = plan
        .region(tensor)
        .ok_or_else(|| anyhow::anyhow!("persistent tensor `{}` has no off-chip region", t.name))?;
    ensure!(
        region.layout != crate::plan::RegionLayout::CSlot,
        "persistent tensor `{}` has a C-slot region (the cache block is A-store rows)",
        t.name
    );
    let mut vals = Vec::with_capacity((t.rows * t.cols) as usize);
    for r in 0..t.rows {
        for c in 0..t.cols {
            let off = region.ext_addr as usize + r as usize * region.stride as usize + c as usize;
            let byte = *ext.get(off).ok_or_else(|| {
                anyhow::anyhow!(
                    "persistent region byte {off} past the {}-byte image",
                    ext.len()
                )
            })?;
            vals.push(byte as i8 as i32);
        }
    }
    Ok(vals)
}

/// The off-chip block `(tensor, b_off)` of a matmul's W operand, unpacked
/// from the staged image at the plan's block address — the exact bytes the
/// DMA W-load reads (packed at the tensor's weight precision; HeadSliced
/// blocks are contiguous at `block_addr`).
fn weight_block_from_ext(
    plan: &TensorPlan,
    ext: &[u8],
    tensor: u32,
    b_off: u32,
    weight: Precision,
) -> Result<Vec<i32>> {
    let region = plan
        .region(tensor)
        .ok_or_else(|| anyhow::anyhow!("plan has no off-chip region for weight tensor {tensor}"))?;
    let (rows, cols) = region.w_load_shape(b_off);
    let base = region.block_addr(b_off) as usize;
    let need = rows as usize * sdac_ir::packed_row_bytes(cols, weight) as usize;
    let src = ext.get(base..base + need).ok_or_else(|| {
        anyhow::anyhow!(
            "weight block [{base}, {}) past the {}-byte image",
            base + need,
            ext.len()
        )
    })?;
    unpack_weights(src, rows, cols, weight)
}

/// The weights of a W tensor consumed by a vec op (`Conv1D` weights): the
/// raw Int8 bytes the image stages at the region (what [`fill_ext`] writes
/// — a W tensor with no matmul consumer keeps the raw byte layout).
fn vec_weight_from_ext(
    program: &Program,
    plan: &TensorPlan,
    ext: &[u8],
    tensor: u32,
) -> Result<Vec<i32>> {
    let w_t = program.tensor(tensor)?;
    let region = plan
        .region(tensor)
        .ok_or_else(|| anyhow::anyhow!("plan has no off-chip region for weight tensor {tensor}"))?;
    let mut vals = Vec::with_capacity((w_t.rows * w_t.cols) as usize);
    for r in 0..w_t.rows {
        for c in 0..w_t.cols {
            let off = region.ext_addr as usize + r as usize * region.stride as usize + c as usize;
            let byte = *ext.get(off).ok_or_else(|| {
                anyhow::anyhow!("weight byte {off} past the {}-byte image", ext.len())
            })?;
            vals.push(byte as i8 as i32);
        }
    }
    Ok(vals)
}

/// The `m x n` values of one vec op (doc §5.1): the exact element-wise
/// formulas of the hardware's pipe (the loop-body ops resolve their operand
/// views themselves — streams at the iteration's row, unproduced reads as
/// zero). `data` is the run state (a `FlashSoftmax` writes its rescaled
/// O_acc back through it) and `flash` the Flash Attention row state (doc
/// §2.2/§5.1).
#[allow(clippy::too_many_arguments)]
fn vec_compute(
    program: &Program,
    plan: &TensorPlan,
    ext: &[u8],
    i: usize,
    v: &VecOp,
    in1: &[i32],
    in2: Option<&[i32]>,
    pos_offset: u32,
    data: &mut [Option<Vec<i32>>],
    flash: &mut FlashState,
) -> Result<Vec<i32>> {
    let mut o = vec![0i32; (v.m * v.n) as usize];
    if v.kind == VecKind::Conv1D {
        // Depthwise causal over the m axis: the per-column delay state
        // spans rows, so the golden computes the whole m x n region at
        // once. The weights are the raw Int8 bytes the image stages for
        // the W tensor (the same bytes [`fill_ext`] writes).
        let w = vec_weight_from_ext(program, plan, ext, v.in2)?;
        o.copy_from_slice(&fp::conv1d(in1, v.m, v.n, &w, u32::from(v.shift)));
    } else {
        for r in 0..v.m {
            match v.kind {
                VecKind::ScaleShift => {
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] = fp::scale_shift(
                            in1[r as usize * v.n as usize + j as usize],
                            u32::from(v.shift),
                            0,
                            v.out_bits,
                        );
                    }
                }
                // Sign-extension is the identity on the stored value. `pos`
                // is the in1 row window (the decode K cache's stacked group
                // window): output row r reads in1 row `pos + r`.
                VecKind::Extend => {
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] =
                            in1[(r + v.pos) as usize * v.n as usize + j as usize];
                    }
                }
                // SiLU with the signed input rescale: `shift` carries the
                // two's-complement exponent `a` (the FFN gate convention;
                // a = 0 is the legacy plain SiLU, fp::silu16_scaled).
                VecKind::Silu => {
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] = fp::silu16_scaled(
                            in1[r as usize * v.n as usize + j as usize],
                            v.shift as i8,
                        );
                    }
                }
                VecKind::RmsNorm => {
                    let row: Vec<i32> = (0..v.n)
                        .map(|j| in1[r as usize * v.n as usize + j as usize])
                        .collect();
                    let y = fp::rmsnorm_row(&row);
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] = y[j as usize];
                    }
                }
                VecKind::L2Norm => {
                    let row: Vec<i32> = (0..v.n)
                        .map(|j| in1[r as usize * v.n as usize + j as usize])
                        .collect();
                    let y = fp::l2norm_row(&row);
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] = y[j as usize];
                    }
                }
                VecKind::Softmax => {
                    let mut row: Vec<i32> = (0..v.n)
                        .map(|j| in1[r as usize * v.n as usize + j as usize])
                        .collect();
                    // The decode KV bound (FLAG_KV_MASK): a column
                    // `j >= pos_offset + m` is an unpopulated KV-cache row —
                    // force it to i32::MIN (the pipe's ignore sentinel), so
                    // it drops out of the max/sum/exp steps and the unpopulated
                    // tail of the fixed-width cache gets ~0 attention weight
                    // (doc §2.2). `m` is the op's compiled query-row count,
                    // matching the uop's `vec_m`.
                    if v.kv_mask {
                        let bound = pos_offset.wrapping_add(v.m);
                        for j in 0..v.n {
                            if j >= bound {
                                row[j as usize] = i32::MIN;
                            }
                        }
                    }
                    let y = fp::softmax_row(&row, u32::from(v.shift));
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] = y[j as usize];
                    }
                }
                VecKind::Transpose => {
                    for j in 0..v.n {
                        o[j as usize * v.m as usize + r as usize] =
                            in1[r as usize * v.n as usize + j as usize];
                    }
                }
                VecKind::SwiGLU => {
                    let in2 = in2
                        .ok_or_else(|| anyhow::anyhow!("op {i}: SwiGLU in2 tensor not produced"))?;
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] = fp::swiglu(
                            in1[r as usize * v.n as usize + j as usize],
                            in2[r as usize * v.n as usize + j as usize],
                        );
                    }
                }
                // Squared ReLU, in place on the Int8-in-C region.
                VecKind::Relu2 => {
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] = fp::relu2(
                            in1[r as usize * v.n as usize + j as usize],
                            u32::from(v.shift),
                        );
                    }
                }
                // Rotary embedding, in place: the region is the
                // tensor's columns off1..off1+d_h (off1 == 0 for
                // the per-head attention tensors), position =
                // row + pos + pos_offset (the runtime sequence index of
                // the first new token; 0 for a single-pass run — doc
                // §5.1). `rope_row` takes the position mod 2^16, as the
                // pipe does, and rotates at the program's RoPE base (the
                // FREQ ROM the pipe reads is built from the same value —
                // the lowering enforces the two agree).
                VecKind::RoPE => {
                    let cols = in1.len() / v.m as usize;
                    let row: Vec<i32> = (0..v.n)
                        .map(|j| in1[r as usize * cols + v.off1 as usize + j as usize])
                        .collect();
                    let y = fp::rope_row(
                        &row,
                        r.wrapping_add(v.pos).wrapping_add(pos_offset),
                        v.n,
                        v.off2,
                        program.rope_freq_base,
                    );
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] = y[j as usize];
                    }
                }
                // Residual add: out == in2, in1 from its own A bank.
                VecKind::Add => {
                    let in2 =
                        in2.ok_or_else(|| anyhow::anyhow!("op {i}: Add in2 tensor not produced"))?;
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] = fp::add8(
                            in1[r as usize * v.n as usize + j as usize],
                            in2[r as usize * v.n as usize + j as usize],
                        );
                    }
                }
                // Residual subtract: the exact Add mirror
                // (y = in1 - in2, out == in2).
                VecKind::Sub => {
                    let in2 =
                        in2.ok_or_else(|| anyhow::anyhow!("op {i}: Sub in2 tensor not produced"))?;
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] = fp::sub8(
                            in1[r as usize * v.n as usize + j as usize],
                            in2[r as usize * v.n as usize + j as usize],
                        );
                    }
                }
                // In-place Int8 scale (the GDN decay image).
                VecKind::Scale => {
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] =
                            fp::scale8(in1[r as usize * v.n as usize + j as usize], v.shift);
                    }
                }
                // Flash Attention online-softmax (doc §2.2/§5.1): one query
                // row per iteration; the row state (m_i, l_i) lives in
                // `flash`, keyed by the query tile's O_acc tensor (the pipe
                // holds it in v_mx/v_se across the per-row uops). The op
                // writes the tile's P8 weights and rescales the O_acc row
                // in place (the pipe's opposite-C-bank RMW); the
                // accumulating O matmul adds the P8·V on top. `shift`
                // carries the softmax temperature smx_shift.
                VecKind::FlashSoftmax => {
                    let smx_shift = u32::from(v.shift);
                    let st = flash
                        .entry(v.in2)
                        .or_insert_with(|| vec![(i32::MIN, 0i64); v.m as usize]);
                    ensure!(
                        st.len() == v.m as usize,
                        "op {i}: FlashSoftmax state width {} != region rows {}",
                        st.len(),
                        v.m
                    );
                    let (m_i, l_i) = st[r as usize];
                    let m_blk = (0..v.n)
                        .map(|j| in1[r as usize * v.n as usize + j as usize])
                        .max()
                        .unwrap_or(i32::MIN);
                    let m_new = m_i.max(m_blk);
                    let alpha = fp::flash_alpha(m_new, m_i, smx_shift);
                    let mut p8_sum = 0i64;
                    for j in 0..v.n {
                        let p8 = fp::flash_p8(
                            in1[r as usize * v.n as usize + j as usize],
                            m_new,
                            smx_shift,
                        );
                        o[r as usize * v.n as usize + j as usize] = p8 as i32;
                        p8_sum += p8;
                    }
                    st[r as usize] = (m_new, ((l_i * alpha) >> 11) + p8_sum);
                    // The O_acc rescale, in place on data[in2] (the pipe
                    // rescales the opposite C bank's row). An unproduced
                    // O_acc (the first KV tile) is zero: the rescale is a
                    // no-op and the O matmul zero-accumulates on top.
                    if let Some(acc) = in2 {
                        let d_h = acc.len() / v.m as usize;
                        ensure!(
                            d_h * v.m as usize == acc.len(),
                            "op {i}: FlashSoftmax O_acc width {} is not a whole \
                             multiple of the {u_m} region rows",
                            acc.len(),
                            u_m = v.m
                        );
                        let slot =
                            data[v.in2 as usize].get_or_insert_with(|| vec![0i32; acc.len()]);
                        for j in 0..d_h {
                            let idx = r as usize * d_h + j;
                            slot[idx] = ((i64::from(acc[idx]) * alpha) >> 11) as i32;
                        }
                    }
                }
                // Flash Attention normalization (doc §2.2/§5.1): the held
                // row state's l_i drives q = recip32(2^32, l_i) (the pipe's
                // 33-step divider), and
                // y = clamp8(((O_acc·q) >> 16 + 64) >> (7 + o_shift)) —
                // the fast path's O ScaleShift domain (`shift` carries
                // o_shift — the peak-regime estimate
                // `shift_to_bits_acc(O_PEAK_ACC_RMS, STAT_TARGET_Y8)`).
                VecKind::FlashNormalize => {
                    let l_i = {
                        let st = flash.get(&v.in1).ok_or_else(|| {
                            anyhow::anyhow!(
                                "op {i}: FlashNormalize without a FlashSoftmax \
                                 state (O_acc tensor {})",
                                v.in1
                            )
                        })?;
                        ensure!(
                            st.len() == v.m as usize,
                            "op {i}: FlashNormalize state width {} != region rows {}",
                            st.len(),
                            v.m
                        );
                        st[r as usize].1
                    };
                    let o_shift = u32::from(v.shift);
                    // One query row (the pipe's per-row uop): q =
                    // recip32(2^32, l_i) and the normalize at P3.
                    let mut fst = fp::FlashAttnState::new(v.n as usize);
                    fst.l_i = l_i;
                    for j in 0..v.n {
                        fst.o_acc[j as usize] =
                            i64::from(in1[r as usize * v.n as usize + j as usize]);
                    }
                    let y = fst.normalize(o_shift);
                    for j in 0..v.n {
                        o[r as usize * v.n as usize + j as usize] = y[j as usize];
                    }
                    // The query tile is done after its last row: drop its
                    // row state (the pipe's v_mx/v_se are reset by the next
                    // query tile's RESET uop).
                    if r == v.m - 1 {
                        flash.remove(&v.in1);
                    }
                }
                // Conv1D is handled above the row loop (its
                // per-column delay state spans rows).
                VecKind::Conv1D => {}
            }
        }
    }
    Ok(o)
}

/// One loop stream's address at the current iteration (doc §5.1): the
/// base region row and the column offset (the enclosing levels' inherited
/// bases + `t · row_advance` / `t · col_advance`, folded in by
/// [`run_loop`]). `col_stream` marks a column-advancing stream (the RoPE
/// head loop's per-head column blocks): its body view is the strided
/// column sub-view of every region row, not a flat region row.
#[derive(Clone, Copy)]
struct StreamAddr {
    tensor: u32,
    row: u32,
    col: u32,
    col_stream: bool,
}

/// The stream address of tensor `tensor` at this loop level, if `tensor`
/// is a stream of this level.
fn stream_addr(bases: &[StreamAddr], tensor: u32) -> Option<&StreamAddr> {
    bases.iter().find(|s| s.tensor == tensor)
}

/// The flat (m, n)-re-shaped values of one loop-body operand (doc
/// §5.1): a stream tensor's view at this level's address — a row stream's
/// flat region-row slice, a column stream's strided (m, n) column
/// sub-view — the whole tensor for a non-stream operand, a persistent
/// (KV/state) tensor's staged region when the run has not produced it (the
/// cached GDN's persisted state — the contents a previous step stored), or
/// zero when the tensor was never produced (the scheduler's one-time zero
/// A-load of the loop state, doc §5.2).
///
/// `whole_rows`: a row-stream read of `m` WHOLE region rows (the body
/// matmul's stream A, plan Phase 5d-3) — the view width `n` must be the
/// region's `cols` (the scheduler's stream-A rule); every other read keeps
/// the single-region-row rule `m·n == cols` (the view is one region row
/// re-shaped).
///
/// `extra_row`: a static row window added to the stream's row base (the
/// matmul's `a_off` — the looped flash's packed `q8` query tiles read the
/// region rows `[a_off, a_off + m)` of the frame-stepped head block; every
/// other read carries 0). The frame step and the base compose exactly the
/// way the DMA addressing does: `(row_advance·iter + extra_row)` rows.
#[allow(clippy::too_many_arguments)] // one parameter per body-operand field
fn body_view(
    program: &Program,
    plan: &TensorPlan,
    ext: &[u8],
    data: &[Option<Vec<i32>>],
    bases: &[StreamAddr],
    tensor: u32,
    m: u32,
    n: u32,
    whole_rows: bool,
    extra_row: u32,
    what: &str,
) -> Result<Vec<i32>> {
    if let Some(s) = stream_addr(bases, tensor) {
        let region = program.tensor(tensor)?;
        let d = data[tensor as usize]
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("loop stream tensor {} not produced", tensor))?;
        if s.col_stream {
            // A column stream: row `r` of the view takes the region
            // elements [col, col + n) of region row `r` (the op's n = the
            // stream's col_advance — the per-head column block).
            ensure!(
                s.col + n <= region.cols,
                "loop {what} column sub-view of stream tensor `{}` exceeds the \
                 region row ({cols}-wide, block at column {col})",
                region.name,
                cols = region.cols,
                col = s.col
            );
            ensure!(
                m <= region.rows,
                "loop {what} column sub-view of stream tensor `{}` ({m} rows) \
                 exceeds the region's {} rows",
                region.name,
                region.rows
            );
            let cols = region.cols as usize;
            let mut v = Vec::with_capacity((m * n) as usize);
            for r in 0..m as usize {
                let off = r * cols + s.col as usize;
                v.extend_from_slice(&d[off..off + n as usize]);
            }
            return Ok(v);
        }
        if whole_rows {
            // The matmul's stream A (plan Phase 5d-3): m whole region
            // rows — the view width is the region's cols (the scheduler's
            // stream-A rule; the flat slice below is the same either way).
            ensure!(
                n == region.cols,
                "loop {what} stream tensor `{}` ({:?}) reads ({m} x {n}) whole region \
                 rows — the view width n must equal the region's {cols}",
                region.name,
                region.domain,
                cols = region.cols
            );
            ensure!(
                m <= region.rows,
                "loop {what} stream tensor `{}` ({m} rows) exceeds the region's {} rows",
                region.name,
                region.rows
            );
        } else if m * n != region.cols && n == region.cols {
            // The matmul's stream B whole-region-rows form (plan Phase
            // 6a — the looped attention's ktr8 (d_h, m) / v8 (m, d_h)
            // read-backs): the view spans m whole region rows (the single
            // region row cannot hold k·n elements). The flat slice is the
            // same contiguous m·n read — the beat-aligned region (the
            // scheduler's stream-B rule: cols == stride) keeps the golden's
            // logical rows and the hardware's region rows in agreement.
            ensure!(
                m <= region.rows,
                "loop {what} stream tensor `{}` ({m} rows) exceeds the region's {} rows",
                region.name,
                region.rows
            );
        } else {
            ensure!(
                m * n == region.cols,
                "loop {what} stream tensor `{}` ({:?}) re-shaped to ({m} x {n}): the \
                 region's {cols}-wide row holds the op's m·n = {mn} elements",
                region.name,
                region.domain,
                cols = region.cols,
                mn = m * n
            );
        }
        let base_row = s.row + extra_row;
        // The view's row span: the whole-rows forms (the stream A and the
        // stream-B whole-region-rows read-back) span m region rows; the
        // reshaped form is a SINGLE region row (m*n == cols elements — the
        // view never crosses into the next row).
        let row_span = if !whole_rows && m * n == region.cols {
            1
        } else {
            m
        };
        ensure!(
            base_row + row_span <= region.rows,
            "loop {what} stream tensor `{}` row window [{base_row}, {}) exceeds the \
             region's {} rows",
            region.name,
            base_row + row_span,
            region.rows
        );
        let base = base_row as usize * region.cols as usize;
        Ok(d[base..base + (m * n) as usize].to_vec())
    } else {
        // An unproduced body read: a persistent (cached GDN state) tensor
        // reads its staged region — the persisted state a previous step
        // wrote back; anything else is zero (the zero-initialized loop
        // state: the scheduler A-loads the tensor's zero region once, and
        // the off-chip fill leaves A/CSlot regions zero).
        match data[tensor as usize].clone() {
            Some(d) => Ok(d),
            None if program.tensor(tensor)?.persistent => {
                persistent_from_ext(program, plan, ext, tensor)
            }
            None => Ok(vec![0i32; (m * n) as usize]),
        }
    }
}

/// Execute a `PrimOp::Loop` body (doc §5.1): run `body` `count` times
/// with each stream tensor at the enclosing levels' inherited base
/// (`inherited`: tensor -> stream address) plus `t · row_advance` rows /
/// `t · col_advance` columns. A nested `Loop` body op runs its own frame
/// recursively on top of this level's addresses; the enclosing levels'
/// `weight_off_step` accumulates into the body matmuls' W-domain `b_off`
/// (`b_off_extra` = this level's contribution, `Σ_outer iter ·
/// weight_off_step`).
///
/// The body matmul's C outputs are fresh every iteration unless the matmul
/// is a resident accumulator (`zero_acc == false` — the in-loop pass B `Y`,
/// the flash `O_acc`): the scheduler zero-accumulates a fresh-C body matmul
/// on every iteration and the `c_reset` below zeroes it at the iteration
/// start (there is no C zero-init between iterations, doc §5.1/§5.2); a
/// resident accumulator carries across iterations instead. Every other
/// tensor (the unproduced state, the streams) carries across iterations —
/// EXCEPT a nested level's state: a direct nested `Loop` body op's state
/// tensors ([`loop_state_tensors`]) re-zero at every enclosing iteration,
/// mirroring the scheduler's one-shot zero A-loads, which emit into this
/// level's body and so run per enclosing iteration (plan Phase 5d-1).
/// `top_produced` is the subroutine-level output set the state scan keys
/// off (doc §5.2).
#[allow(clippy::too_many_arguments)]
fn run_loop(
    program: &Program,
    plan: &TensorPlan,
    ext: &[u8],
    data: &mut [Option<Vec<i32>>],
    i: usize,
    count: u32,
    streams: &[StreamSpec],
    weight_off_step: u32,
    body: &[PrimOp],
    inherited: &[StreamAddr],
    b_off_extra: u32,
    pos_offset: u32,
    flash: &mut FlashState,
    top_produced: &std::collections::HashSet<u32>,
) -> Result<()> {
    let c_reset: Vec<(u32, usize)> = body
        .iter()
        .filter_map(|op| match op {
            // A resident accumulator (`zero_acc == false`) carries across
            // iterations — excluded from the per-iteration reset; the
            // fresh-C reset applies to every other body matmul's C
            // (doc §5.1). The exclusion is per-level: each `run_loop`
            // resets only its own body's fresh C's.
            PrimOp::MatMul(mm) if mm.zero_acc => Some((mm.c, (mm.m * mm.n) as usize)),
            _ => None,
        })
        .collect();
    for t in 0..count {
        for (c, size) in &c_reset {
            data[*c as usize] = Some(vec![0i32; *size]);
        }
        // This level's stream addresses: the inherited base (zero for a
        // top level, or a tensor no enclosing loop streams) + t·row_advance
        // rows / t·col_advance columns. An ENCLOSING level's stream this
        // level does not re-stream keeps the enclosing level's current
        // address (plan Phase 6a — the looped attention's ktr8/v8 ride the
        // group frame and are read by the head-in-group body: the hardware's
        // `classify_dma` rides only the frames whose level streams the
        // tensor, so the golden's base must not step it here either — the
        // GDN re-streams every tensor at every level and never needed this).
        let bases: Vec<StreamAddr> = streams
            .iter()
            .map(|s| {
                let inh = inherited.iter().find(|a| a.tensor == s.tensor);
                StreamAddr {
                    tensor: s.tensor,
                    row: inh.map_or(0, |a| a.row) + t * s.row_advance,
                    col: inh.map_or(0, |a| a.col) + t * s.col_advance,
                    col_stream: s.col_advance > 0,
                }
            })
            .chain(
                inherited
                    .iter()
                    .filter(|a| !streams.iter().any(|s| s.tensor == a.tensor))
                    .map(|a| StreamAddr {
                        tensor: a.tensor,
                        row: a.row,
                        col: a.col,
                        col_stream: a.col_stream,
                    }),
            )
            .collect();
        let boff = b_off_extra + t * weight_off_step;
        for (j, bop) in body.iter().enumerate() {
            // A nested level's state re-zeros at every enclosing iteration:
            // the scheduler's one-shot zero A-loads for the nested state emit
            // into this level's body (the nested frame runs inside it), so
            // the hardware re-runs them per iteration. Mirror that by
            // resetting the nested state tensors to unproduced (the golden's
            // zero read) before each pass — the same scan the scheduler runs
            // (plan Phase 5d-1).
            if let PrimOp::Loop {
                streams: n_streams,
                body: n_body,
                ..
            } = bop
            {
                // The enclosing levels' stream tensors (plan Phase 7b): the
                // nested body reads them frame-stepped (the packed `q8`
                // rides the head frame into the KV body) — real data the
                // base-threaded view reads, never a zero-init state reset.
                let enclosing: Vec<u32> = inherited.iter().map(|a| a.tensor).collect();
                for &s in &loop_state_tensors(program, n_body, n_streams, top_produced, &enclosing)?
                {
                    data[s as usize] = None;
                }
            }
            run_body_op(
                program,
                plan,
                ext,
                data,
                i,
                j,
                t,
                bop,
                &bases,
                boff,
                pos_offset,
                flash,
                top_produced,
            )?;
        }
    }
    Ok(())
}

/// Execute one op of a loop body (doc §5.1): the exact value flow of the
/// top-level `MatMul`/`Vec` arms over the body operand views
/// (`body_view`), with the stream write-back for a stream `out`. `bases`
/// are this level's (tensor -> stream address) stream addresses;
/// `b_off_extra` the enclosing levels' accumulated weight `b_off` step;
/// `loop_iter` this level's current iteration (the loop-body CacheWrite's
/// group-window advance rides it — the scheduler's aux-step store steps the
/// cache address by `loop_iter * iter_step`). `i`/`j` are the (loop op,
/// body position) of error messages. `top_produced` threads to a nested
/// `run_loop` (the state scan's key).
#[allow(clippy::too_many_arguments)]
fn run_body_op(
    program: &Program,
    plan: &TensorPlan,
    ext: &[u8],
    data: &mut [Option<Vec<i32>>],
    i: usize,
    j: usize,
    loop_iter: u32,
    op: &PrimOp,
    bases: &[StreamAddr],
    b_off_extra: u32,
    pos_offset: u32,
    flash: &mut FlashState,
    top_produced: &std::collections::HashSet<u32>,
) -> Result<()> {
    match op {
        PrimOp::MatMul(mm) => {
            ensure!(
                stream_addr(bases, mm.c).is_none(),
                "loop op {i}.{j}: a body matmul's C output cannot be a stream"
            );
            let a = body_view(
                program, plan, ext, data, bases, mm.a, mm.m, mm.k, true, mm.a_off, "matmul A",
            )?;
            let b = if program.tensor(mm.b)?.domain == Domain::W {
                // The off-chip block (tensor, b_off + the enclosing
                // levels' weight step) — the exact bytes the DMA W-loads
                // for every consumer.
                weight_block_from_ext(plan, ext, mm.b, mm.b_off + b_off_extra, mm.weight)?
            } else {
                body_view(
                    program, plan, ext, data, bases, mm.b, mm.k, mm.n, false, 0, "matmul B",
                )?
            };
            // A body matmul with a non-stream C is fresh every iteration
            // (the Loop arm resets it at the iteration start) unless it is a
            // resident accumulator (`zero_acc == false` — the reset excludes
            // it, so `c_old` carries the previous iterations' sum); a second
            // body matmul onto the same C within one iteration accumulates
            // onto the first's result.
            let c_old = data[mm.c as usize].clone().unwrap_or_default();
            let mut c = vec![0i32; (mm.m * mm.n) as usize];
            for r in 0..mm.m {
                for col in 0..mm.n {
                    let mut acc: i64 = 0;
                    for k in 0..mm.k {
                        acc += i64::from(a[r as usize * mm.k as usize + k as usize])
                            * i64::from(b[k as usize * mm.n as usize + col as usize]);
                    }
                    let base = c_old
                        .get(r as usize * mm.n as usize + col as usize)
                        .copied()
                        .unwrap_or(0);
                    c[r as usize * mm.n as usize + col as usize] = (i64::from(base) + acc) as i32;
                }
            }
            data[mm.c as usize] = Some(c);
        }
        PrimOp::Vec(v) => {
            let in1 = body_view(
                program, plan, ext, data, bases, v.in1, v.m, v.n, false, 0, "vec in1",
            )?;
            let in2 = (v.in2 != crate::program::NO_TENSOR)
                .then(|| {
                    body_view(
                        program, plan, ext, data, bases, v.in2, v.m, v.n, false, 0, "vec in2",
                    )
                })
                .transpose()?;
            let o = vec_compute(
                program,
                plan,
                ext,
                i,
                v,
                &in1,
                in2.as_deref(),
                pos_offset,
                data,
                flash,
            )?;
            if let Some(s) = stream_addr(bases, v.out) {
                // Stream write-back: this iteration's slice of the region
                // (the region starts zero — the off-chip A/CSlot fill —
                // and the loop stores every row): a row stream's flat
                // slice (one region row, or — the whole-block write-back,
                // plan Phase 5d-3 — m whole rows), a column stream's
                // per-row column block (the RoPE in-place rotation merges
                // into the full tensor's other columns).
                let region = program.tensor(v.out)?;
                let d = data[v.out as usize]
                    .get_or_insert_with(|| vec![0i32; (region.rows * region.cols) as usize]);
                if s.col_stream {
                    ensure!(
                        d.len() == (region.rows * region.cols) as usize,
                        "loop op {i}.{j}: stream `{}` data width {} != the {:?} region",
                        region.name,
                        d.len(),
                        region.domain
                    );
                    ensure!(
                        v.m <= region.rows && s.col + v.n <= region.cols,
                        "loop op {i}.{j}: stream `{}` column write-back exceeds the region",
                        region.name
                    );
                    let cols = region.cols as usize;
                    for r in 0..v.m as usize {
                        let off = r * cols + s.col as usize;
                        let src = r * v.n as usize;
                        d[off..off + v.n as usize].copy_from_slice(&o[src..src + v.n as usize]);
                    }
                } else {
                    // The op's `pos` is the static row window inside the
                    // stream's frame-stepped block (the looped flash's
                    // FlashNormalize writes its query tile's rows at
                    // `pos` — every other body stream write-back carries 0).
                    let base_row = s.row + v.pos;
                    let base = base_row as usize * region.cols as usize;
                    ensure!(
                        base + o.len() <= (region.rows * region.cols) as usize,
                        "loop op {i}.{j}: stream `{}` write-back of {} elements at \
                         region row {} exceeds the ({}, {}) region",
                        region.name,
                        o.len(),
                        base_row,
                        region.rows,
                        region.cols
                    );
                    d[base..base + o.len()].copy_from_slice(&o);
                }
            } else {
                data[v.out as usize] = Some(o);
            }
        }
        PrimOp::Loop {
            count,
            streams,
            weight_off_step,
            body,
        } => {
            // A nested loop: its own frame on top of this level's bases
            // and weight offset (doc §5.1).
            run_loop(
                program,
                plan,
                ext,
                data,
                i,
                *count,
                streams,
                *weight_off_step,
                body,
                bases,
                b_off_extra,
                pos_offset,
                flash,
                top_produced,
            )?;
        }
        PrimOp::CacheWrite(cw) => {
            // The looped CacheWrite (Phase 6b): merge `cw.m` rows of `src`
            // into `dst`'s view at row `cw.row_off + loop_iter * cw.iter_step
            // + pos_offset` — the group window the aux-step store writes (the
            // scheduler's FLAG_EXT_STEP_AUX DmaStore steps the cache address
            // by `iter_step * stride` per iteration of this level).
            let src_t = program.tensor(cw.src)?;
            let dst_t = program.tensor(cw.dst)?;
            ensure!(
                src_t.domain == Domain::A8 && dst_t.domain == Domain::A8,
                "loop op {i}.{j}: CacheWrite operands must be A8 (src `{}`, dst `{}`)",
                src_t.name,
                dst_t.name
            );
            ensure!(
                dst_t.persistent,
                "loop op {i}.{j}: CacheWrite dst `{}` is not a persistent tensor",
                dst_t.name
            );
            ensure!(
                src_t.rows >= cw.m && cw.m >= 1,
                "loop op {i}.{j}: CacheWrite row count {} exceeds src `{}`'s {} rows",
                cw.m,
                src_t.name,
                src_t.rows
            );
            ensure!(
                src_t.cols == dst_t.cols,
                "loop op {i}.{j}: CacheWrite src `{}` ({} cols) != dst `{}` ({} cols)",
                src_t.name,
                src_t.cols,
                dst_t.name,
                dst_t.cols
            );
            let row0 = cw.row_off + loop_iter * cw.iter_step + pos_offset;
            ensure!(
                row0 + cw.m <= dst_t.rows,
                "loop op {i}.{j}: CacheWrite rows [{}, {}) exceed dst `{}`'s {} rows",
                row0,
                row0 + cw.m,
                dst_t.name,
                dst_t.rows
            );
            let src = data[cw.src as usize]
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("loop op {i}.{j}: CacheWrite src not produced"))?
                .clone();
            let mut dst_data: Vec<i32> = match data[cw.dst as usize].take() {
                Some(d) => d,
                None if dst_t.persistent => persistent_from_ext(program, plan, ext, cw.dst)?,
                None => vec![0i32; (dst_t.rows * dst_t.cols) as usize],
            };
            let cols = src_t.cols as usize;
            for r in 0..cw.m {
                for c in 0..cols {
                    dst_data[(row0 + r) as usize * cols + c] = src[r as usize * cols + c];
                }
            }
            data[cw.dst as usize] = Some(dst_data);
        }
    }
    Ok(())
}

/// Draw the B block of matmul op `i`: `k * n` values, row-major, from the
/// op's weight seed and precision. The off-chip plan stages exactly these
/// values into the weight block selected by the op's `b_off`.
pub fn weight_draw(program: &Program, i: usize, k: u32, n: u32, weight: Precision) -> Vec<i32> {
    let mut rng = XorShift64::new(XorShift64::weight_seed(program.seed, i as u64));
    let mut vals = Vec::with_capacity((k * n) as usize);
    for _ in 0..k * n {
        vals.push(match weight {
            Precision::Int8 => rng.int8(),
            Precision::Int4 => rng.int4(),
            Precision::Ternary => rng.ternary(),
        });
    }
    vals
}

/// The `count` consecutive blocks of matmul op `i`'s weight draw stream:
/// `count * k * n` values from the op's weight seed, split into `count`
/// row-major `k * n` blocks (block `t` = values `[t·k·n, (t+1)·k·n)`).
///
/// A loop-body matmul under a `weight_off_step ≠ 0` level stands for
/// `count` off-chip blocks (`b_off + t·weight_off_step` —
/// [`crate::plan::WeightConsumer::blocks`]); [`fill_ext`] stages block
/// `t` from chunk `t` of the op's draw stream. `count = 1` reproduces
/// [`weight_draw`] exactly (the same seed, the same first `k * n` values).
pub fn weight_draw_blocks(
    program: &Program,
    i: usize,
    k: u32,
    n: u32,
    count: u32,
    weight: Precision,
) -> Vec<Vec<i32>> {
    let mut rng = XorShift64::new(XorShift64::weight_seed(program.seed, i as u64));
    let mut vals = Vec::with_capacity((k * n * count) as usize);
    for _ in 0..k * n * count {
        vals.push(match weight {
            Precision::Int8 => rng.int8(),
            Precision::Int4 => rng.int4(),
            Precision::Ternary => rng.ternary(),
        });
    }
    vals.chunks((k * n) as usize).map(<[i32]>::to_vec).collect()
}

/// The model input values: seeded Int8 draws, row-major — the exact
/// values [`fill_ext`] stages into the input region (what [`run_seeded`]
/// consumes and [`Bundle::build`](crate::bundle::Bundle) snapshots as the
/// embeddings).
pub fn input_values(program: &Program) -> Result<Vec<i32>> {
    let in_t = program.tensor(program.input())?;
    let mut rng = XorShift64::new(program.seed);
    let mut vals = Vec::with_capacity((in_t.rows * in_t.cols) as usize);
    for _ in 0..in_t.rows * in_t.cols {
        vals.push(rng.int8());
    }
    Ok(vals)
}

/// Stage the off-chip memory for a simulated run: every subroutine's input
/// region and the weight regions (per-matmul draws, the same values the
/// golden consumes). A/CSlot regions are left zero — the hardware stores
/// them before reading.
///
/// The seeded draws run off ONE RNG stream in subroutine order (the main
/// input first, so a single-pass program's staging is exactly what
/// [`input_values`] returns), de-duplicated by tensor id; weight blocks are
/// de-duplicated by `(tensor, b_off)` across ALL subroutines — a cached
/// program's prefill and decode subroutines reference the same weight
/// tensor ids (the weight-seed invariant), so each block is drawn once, by
/// its first consumer, and every later consumer reads the same staged
/// bytes.
pub fn fill_ext(ext: &mut [u8], program: &Program, plan: &TensorPlan) -> Result<()> {
    let mut rng = XorShift64::new(program.seed);
    let mut staged_inputs: Vec<u32> = Vec::new();
    for sub in &program.subroutines {
        if staged_inputs.contains(&sub.input) {
            continue;
        }
        let in_t = program.tensor(sub.input)?;
        let in_region = plan
            .region(sub.input)
            .ok_or_else(|| anyhow::anyhow!("plan has no input region"))?;
        for r in 0..in_t.rows {
            for c in 0..in_t.cols {
                let off = in_region.ext_addr as usize
                    + r as usize * in_region.stride as usize
                    + c as usize;
                ext[off] = rng.int8() as u8;
            }
        }
        staged_inputs.push(sub.input);
    }

    let mut filled: Vec<(u32, u32)> = Vec::new(); // (tensor, b_off) blocks
    // Flattened pre-order across every subroutine: matmuls nested in loop
    // bodies stage their W blocks with their flattened (first-consumer)
    // index.
    let all_ops: Vec<&PrimOp> = program
        .subroutines
        .iter()
        .flat_map(|s| flatten_ops(&s.ops))
        .collect();
    // The W blocks, in the same consumer order. A loop-body matmul under a
    // `weight_off_step ≠ 0` level stands for its whole block set
    // (`b_off + t·weight_off_step` — what the golden's `run_loop` reads):
    // its draw stream holds `count` consecutive blocks and block `t`
    // stages from chunk `t` (the stream is drawn whole so the chunk
    // alignment holds even when an earlier consumer already staged one of
    // the blocks).
    for c in weight_consumers(program) {
        let b_t = program.tensor(c.b)?;
        if b_t.domain != Domain::W {
            continue;
        }
        let region = plan.region(c.b).ok_or_else(|| {
            anyhow::anyhow!(
                "op {}: no off-chip region for weight tensor {}",
                c.op_index,
                c.b
            )
        })?;
        // The consumer's whole block set (plan Phase 6a — a matmul may step
        // the weight offset at TWO nested levels: the looped attention's Q
        // projection crosses the group AND the head-in-group frames). The
        // draw is ONE stream of `blocks().len()` (k x n) chunks — chunk t
        // stages `c.blocks()[t]` (the visit order: the outermost level
        // varies slowest, the golden's block walk).
        let count = c.blocks().len() as u32;
        let chunks = weight_draw_blocks(program, c.op_index, c.k, c.n, count, c.weight);
        for (t, &b_off) in c.blocks().iter().enumerate() {
            if filled.contains(&(c.b, b_off)) {
                continue;
            }
            let vals = &chunks[t];
            let base = region.block_addr(b_off) as usize;
            let (rows, cols) = region.w_load_shape(b_off);
            ensure!(
                (rows * cols) as usize == vals.len(),
                "op {}: weight draw has {} values, block holds {}x{}",
                c.op_index,
                vals.len(),
                rows,
                cols
            );
            // Pack the block at the layer's weight precision (the canonical
            // sub-byte layout; the DMA W-load unpacker sign-extends each
            // element back to the array's weight width).
            pack_weights(&mut ext[base..], rows, vals, cols, c.weight)?;
            filled.push((c.b, b_off));
        }
    }

    // Conv1D weights: a W tensor consumed only by vec ops is staged by
    // its first consumer (the same draw the golden interpreter uses).
    let mut vec_filled: Vec<u32> = Vec::new();
    for op in all_ops.iter() {
        let v = match op {
            PrimOp::Vec(v) if v.kind == VecKind::Conv1D => v,
            _ => continue,
        };
        if vec_filled.contains(&v.in2) {
            continue;
        }
        let w_t = program.tensor(v.in2)?;
        if w_t.domain != Domain::W {
            continue;
        }
        let region = plan
            .region(v.in2)
            .ok_or_else(|| anyhow::anyhow!("no off-chip region for weight tensor {}", v.in2))?;
        let vals = vec_weight_draw(program, v.in2)?;
        let base = region.ext_addr as usize;
        for (r, row) in vals.chunks(w_t.cols as usize).enumerate() {
            for (c, val) in row.iter().enumerate() {
                ext[base + r * region.stride as usize + c] = *val as u8;
            }
        }
        vec_filled.push(v.in2);
    }
    Ok(())
}

/// The weight values of a W tensor consumed by a vec op (`Conv1D`
/// weights): drawn exactly as [`fill_ext`] stages its region — from the
/// seed of the first op that references the tensor. A tensor that is
/// also a matmul B operand is a contradiction: the two consumers would
/// draw different off-chip blocks.
fn vec_weight_draw(program: &Program, tensor: u32) -> Result<Vec<i32>> {
    let w_t = program.tensor(tensor)?;
    let mut first_vec: Option<usize> = None;
    // The same flattened op index space [`fill_ext`] stages in: every
    // subroutine's ops, in order.
    let all_ops: Vec<&PrimOp> = program
        .subroutines
        .iter()
        .flat_map(|s| flatten_ops(&s.ops))
        .collect();
    for (i, op) in all_ops.iter().enumerate() {
        match op {
            PrimOp::MatMul(mm) if mm.b == tensor => bail!(
                "weight tensor {tensor}: consumed by both a matmul (op {i}) \
                 and a vec op — the two consumers draw different off-chip blocks"
            ),
            PrimOp::Vec(v) if v.in2 == tensor && first_vec.is_none() => {
                first_vec = Some(i);
            }
            _ => {}
        }
    }
    let i =
        first_vec.ok_or_else(|| anyhow::anyhow!("weight tensor {tensor} has no vec consumer"))?;
    Ok(weight_draw(program, i, w_t.rows, w_t.cols, Precision::Int8))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::lowering::lower;
    use sdac_ir::model::LayerSpec;
    use sdac_ir::{ModelGraph, Precision};

    fn graph(layers: Vec<LayerSpec>) -> ModelGraph {
        ModelGraph {
            name: "t".into(),
            max_seq_len: None,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            seed: 7,
            layers,
        }
    }

    /// 8x8 Int8, 1 KiB scratchpads, 64-bit bus, 8 lanes (the compiler e2e
    /// config): the config [`run_seeded`] stages the seeded image on.
    fn cfg() -> HwConfig {
        HwConfig {
            model: "golden-test".into(),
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

    /// 16x16 Int8, 1 KiB scratchpads, 64-bit bus — the geometry the GDN
    /// head-loop gate passes (d_h = 8 beat-aligned, d = 16 <= pe_cols).
    fn cfg16() -> HwConfig {
        HwConfig {
            pe_rows: 16,
            pe_cols: 16,
            vector_lanes: 16,
            ..cfg()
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

    fn input_draws(program: &Program, rows: u32, cols: u32) -> Vec<i32> {
        let mut rng = XorShift64::new(program.seed);
        (0..rows * cols).map(|_| rng.int8()).collect()
    }

    /// Naive Int8 matmul with the hardware's i32 wrap.
    fn naive_mm(a: &[i32], a_cols: u32, b: &[i32], m: u32, n: u32, k: u32) -> Vec<i32> {
        let mut c = vec![0i32; (m * n) as usize];
        for r in 0..m {
            for j in 0..n {
                let mut acc: i64 = 0;
                for t in 0..k {
                    acc += i64::from(a[r as usize * a_cols as usize + t as usize])
                        * i64::from(b[t as usize * n as usize + j as usize]);
                }
                c[r as usize * n as usize + j as usize] = acc as i32;
            }
        }
        c
    }

    #[test]
    fn single_matmul_matches_naive() {
        let p = lower(&graph(vec![mm(8, 8, 8)]), &cfg()).expect("lowers");
        let got = run_seeded(&p, &cfg()).expect("runs");
        let x = input_draws(&p, 8, 8);
        let w = weight_draw(&p, 0, 8, 8, Precision::Int8);
        assert_eq!(got, naive_mm(&x, 8, &w, 8, 8, 8));
    }

    #[test]
    fn two_matmul_matches_naive() {
        let p = lower(&graph(vec![mm(8, 8, 8), mm(8, 8, 8)]), &cfg()).expect("lowers");
        let got = run_seeded(&p, &cfg()).expect("runs");
        let x = input_draws(&p, 8, 8);
        let c1 = naive_mm(&x, 8, &weight_draw(&p, 0, 8, 8, Precision::Int8), 8, 8, 8);
        // The inserted ScaleShift quantizes with the producer's shift.
        let q = fp::shift_to_bits(8, 8);
        let c1q: Vec<i32> = c1.iter().map(|v| fp::scale_shift(*v, q, 0, 8)).collect();
        let want = naive_mm(&c1q, 8, &weight_draw(&p, 2, 8, 8, Precision::Int8), 8, 8, 8);
        assert_eq!(got, want);
    }

    /// Flash Attention golden-only smoke test (doc §2.2/§5.1): m beyond
    /// the array geometry (`m > min(pe_rows, pe_cols)`) lowers to the
    /// flash tiling (query/KV tiles — the m×m S/P matrices are never
    /// materialized), plans, schedules, and the golden runs it end to
    /// end. The flash math itself (the online-softmax bit-exactness vs
    /// the full-row formula) is pinned by the fp.rs `flash_attn_head` /
    /// `flash_matches_fast_path_scale_domain` tests; the harness e2e
    /// (`e2e_flash_attention_bit_exact`) pins the RTL at m=32.
    #[test]
    fn flash_attention_golden_only() {
        // The head's o8 (m × d_h) is one full A tenant: a_depth >= m
        // (the 1 KiB test SRAMs give a_depth = 128 — too small for the
        // deep m; the DSE-default 32/32/16 KiB give 4096/512).
        let mut c = cfg();
        c.weight_sram_kb = 32;
        c.act_sram_kb = 32;
        c.acc_sram_kb = 16;
        struct Case {
            m: u32,
            d: u32,
            heads: u32,
            kv_heads: Option<u32>,
            rope_dim: Option<u32>,
        }
        let cases = [
            Case {
                m: 128,
                d: 64,
                heads: 8,
                kv_heads: None,
                rope_dim: None,
            },
            Case {
                m: 256,
                d: 64,
                heads: 8,
                kv_heads: None,
                rope_dim: None,
            },
            Case {
                m: 512,
                d: 64,
                heads: 8,
                kv_heads: None,
                rope_dim: None,
            },
            // GQA (2 KV heads per 8 query heads) + partial RoPE.
            Case {
                m: 128,
                d: 64,
                heads: 8,
                kv_heads: Some(2),
                rope_dim: Some(4),
            },
        ];
        for case in cases {
            let (m, d, heads, kv_heads, rope_dim) =
                (case.m, case.d, case.heads, case.kv_heads, case.rope_dim);
            let g = graph(vec![LayerSpec::FusedAttention {
                m,
                d,
                heads,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads,
                rope_dim,
            }]);
            let p = lower(&g, &c).expect("lowers");
            let plan = crate::plan::build_plan(&p, &c).expect("plans");
            let sched = crate::scheduler::schedule(&p, &plan, &c).expect("schedules");
            assert!(!sched.uops.is_empty(), "m={m}: no uops");
            let out = run_seeded(&p, &c).expect("golden runs");
            assert_eq!(out.len(), (m * d) as usize, "m={m}");
        }
    }

    #[test]
    fn matmul_rmsnorm_matches_naive() {
        let p = lower(
            &graph(vec![mm(8, 8, 8), LayerSpec::RmsNorm { m: 8, n: 8 }]),
            &cfg(),
        )
        .expect("lowers");
        let got = run_seeded(&p, &cfg()).expect("runs");
        let x = input_draws(&p, 8, 8);
        let c1 = naive_mm(&x, 8, &weight_draw(&p, 0, 8, 8, Precision::Int8), 8, 8, 8);
        // RmsNorm reads the Int8-in-C values: quantize, then sign-extend.
        let q = fp::shift_to_bits(8, 8);
        let c8: Vec<i32> = c1.iter().map(|v| fp::scale_shift(*v, q, 0, 8)).collect();
        let mut want = vec![0i32; 64];
        for r in 0..8u32 {
            let row: Vec<i32> = c8[r as usize * 8..(r + 1) as usize * 8].to_vec();
            let y = fp::rmsnorm_row(&row);
            want[r as usize * 8..(r + 1) as usize * 8].copy_from_slice(&y);
        }
        assert_eq!(got, want);
    }

    #[test]
    fn matmul_l2norm_matches_naive() {
        let p = lower(
            &graph(vec![mm(8, 8, 8), LayerSpec::L2Norm { m: 8, n: 8 }]),
            &cfg(),
        )
        .expect("lowers");
        let got = run_seeded(&p, &cfg()).expect("runs");
        let x = input_draws(&p, 8, 8);
        let c1 = naive_mm(&x, 8, &weight_draw(&p, 0, 8, 8, Precision::Int8), 8, 8, 8);
        // L2Norm reads the Int8-in-C values: quantize, then sign-extend.
        let q = fp::shift_to_bits(8, 8);
        let c8: Vec<i32> = c1.iter().map(|v| fp::scale_shift(*v, q, 0, 8)).collect();
        let mut want = vec![0i32; 64];
        for r in 0..8u32 {
            let row: Vec<i32> = c8[r as usize * 8..(r + 1) as usize * 8].to_vec();
            let y = fp::l2norm_row(&row);
            want[r as usize * 8..(r + 1) as usize * 8].copy_from_slice(&y);
        }
        assert_eq!(got, want);
    }

    #[test]
    fn swiglu_matches_naive() {
        let p = lower(
            &graph(vec![LayerSpec::SwiGLU {
                m: 8,
                n: 4,
                weight: Precision::Int8,
                act: Precision::Int8,
            }]),
            &cfg(),
        )
        .expect("lowers");
        let got = run_seeded(&p, &cfg()).expect("runs");
        // Input is 8x8 (the gate/up matmuls reduce over k=2n=8); the gate
        // and up regions are 8x4.
        let x = input_draws(&p, 8, 8);
        // Ops: 0 mm(g32, wg), 1 Silu (in place, the lane's input rescale),
        // 2 mm(u32, wu), 3 SS (up), 4 SwiGLU.
        let wg = weight_draw(&p, 0, 8, 4, Precision::Int8);
        let wu = weight_draw(&p, 2, 8, 4, Precision::Int8);
        let g32 = naive_mm(&x, 8, &wg, 8, 4, 8);
        let u32 = naive_mm(&x, 8, &wu, 8, 4, 8);
        // The canonical calibration: the gate accumulator rescales into
        // the SiLU domain by the uop's signed exponent; the up
        // accumulator quantizes to the statistical u8 target.
        let gate_a = fp::shift_to_silu(8, Precision::Int8);
        let up_shift =
            fp::shift_to_bits_stat(8, fp::STAT_ACT_RMS, Precision::Int8, fp::STAT_TARGET_U8);
        let mut want = vec![0i32; 32];
        let mut live = 0;
        for idx in 0..32 {
            let g16 = fp::silu16_scaled(g32[idx], gate_a);
            let u8 = fp::scale_shift(u32[idx], up_shift, 0, 8);
            let h = fp::swiglu(g16, u8);
            want[idx] = h;
            live += (h != 0) as usize;
        }
        assert_eq!(got, want);
        // The calibrated chain is alive: the hidden is no longer the
        // all-zero product of the old worst-case quantization.
        assert!(
            live >= 8,
            "the hidden must be non-degenerate (live = {live}/32)"
        );
    }

    /// The `BitNetFFN` layer composes the SwiGLU chain, the optional
    /// `ffn_sub_norm` (RMS norm + the learned `1 x ffn` per-channel scale),
    /// and the down projection. The reference composes the same tested
    /// primitives the golden interpreter uses over the seeded input and the
    /// weight draws, so a wrong op order, a swapped gate/up, a missing (or
    /// spurious) sub-norm, or a broken quantization shift would mismatch.
    #[test]
    fn bitnet_ffn_matches_naive() {
        // Geometry: m=8, d=8, ffn=16 (the hidden is wider than the array —
        // the scheduler's n-strips ride along; the golden interprets the
        // program ops on whole regions either way).
        let p = lower(
            &graph(vec![LayerSpec::BitNetFFN {
                m: 8,
                d: 8,
                ffn: 16,
                weight: Precision::Int8,
                act: Precision::Int8,
                sub_norm: true,
            }]),
            &cfg(),
        )
        .expect("lowers");
        let got = run_seeded(&p, &cfg()).expect("runs");
        let x = input_draws(&p, 8, 8);
        // Ops: 0 mm(gate, wg), 1 Silu (in place, the lane's input rescale),
        // 2 mm(up, wu), 3 SS (up), 4 SwiGLU, 5 Extend, 6 RmsNorm, 7
        // Conv1D(ws), 8 SS, 9 mm(down, wd), 10 SS.
        let wg = weight_draw(&p, 0, 8, 16, Precision::Int8);
        let wu = weight_draw(&p, 2, 8, 16, Precision::Int8);
        let ws = weight_draw(&p, 7, 1, 16, Precision::Int8);
        let wd = weight_draw(&p, 9, 16, 8, Precision::Int8);
        // The canonical calibration (the gate/up chain, k = d): the gate
        // accumulator rescales into the SiLU domain by the signed exponent;
        // the up quantizes to the statistical u8 target.
        let gate_a = fp::shift_to_silu(8, Precision::Int8);
        let up_shift =
            fp::shift_to_bits_stat(8, fp::STAT_ACT_RMS, Precision::Int8, fp::STAT_TARGET_U8);
        let g32 = naive_mm(&x, 8, &wg, 8, 16, 8);
        let u32 = naive_mm(&x, 8, &wu, 8, 16, 8);
        let mut h8 = vec![0i32; 8 * 16];
        for idx in 0..8 * 16 {
            let g16 = fp::silu16_scaled(g32[idx], gate_a);
            let u8 = fp::scale_shift(u32[idx], up_shift, 0, 8);
            h8[idx] = fp::swiglu(g16, u8);
        }
        // ffn_sub_norm: the per-row RMS norm, then the learned per-channel
        // scale (Conv1D K=1). The shift-0 ScaleShift back to the A bank is
        // the Int8 clamp — the identity for in-range values.
        let normed: Vec<i32> = h8.chunks(16).flat_map(fp::rmsnorm_row).collect();
        let hidden = fp::conv1d(&normed, 8, 16, &ws, 1);
        // Y = hidden·W_down (m x d x ffn), quantized (k = ffn) to the
        // statistical y8 target — the sub-norm path's hidden is the
        // post-norm magnitude.
        let y32 = naive_mm(&hidden, 16, &wd, 8, 8, 16);
        let shift_sub = fp::shift_to_bits_stat(
            16,
            fp::SUBNORM_HIDDEN_RMS,
            Precision::Int8,
            fp::STAT_TARGET_Y8,
        );
        let want: Vec<i32> = y32
            .iter()
            .map(|&v| fp::scale_shift(v, shift_sub, 0, 8))
            .collect();
        assert_eq!(got, want);

        // Without the sub-norm the down matmul reads the SwiGLU product
        // directly (ops: 0-4 as above, then 5 mm(down, wd), 6 SS). The raw
        // path's hidden is the SwiGLU product itself, so its down shift
        // calibrates against the raw hidden magnitude.
        let p2 = lower(
            &graph(vec![LayerSpec::BitNetFFN {
                m: 8,
                d: 8,
                ffn: 16,
                weight: Precision::Int8,
                act: Precision::Int8,
                sub_norm: false,
            }]),
            &cfg(),
        )
        .expect("lowers");
        let got2 = run_seeded(&p2, &cfg()).expect("runs");
        let wd2 = weight_draw(&p2, 5, 16, 8, Precision::Int8);
        let y32b = naive_mm(&h8, 16, &wd2, 8, 8, 16);
        let shift_raw =
            fp::shift_to_bits_stat(16, fp::RAW_HIDDEN_RMS, Precision::Int8, fp::STAT_TARGET_Y8);
        let want2: Vec<i32> = y32b
            .iter()
            .map(|&v| fp::scale_shift(v, shift_raw, 0, 8))
            .collect();
        assert_eq!(got2, want2);
        // The calibrated chain is alive end to end: both compositions
        // carry real values (the old worst-case quantization zeroed the
        // hidden for every Int8-range gate/up pair).
        for (name, out) in [("sub-norm", &want), ("raw", &want2)] {
            let rms =
                (out.iter().map(|&v| f64::from(v * v)).sum::<f64>() / out.len() as f64).sqrt();
            let live = out.iter().filter(|&&v| v != 0).count();
            assert!(rms >= 1.0, "{name} output rms {rms}");
            assert!(live >= out.len() / 4, "{name} live {live}/{}", out.len());
        }
    }

    /// Float-vs-fixed-point regression for the calibrated FFN convention
    /// (the BitNet regime: ternary weights): the fixed chain must stay
    /// close to a high-precision reference over the same requantized
    /// weights and input draws. The reference mirrors the chain's
    /// quantization structure — the same gate exponent, the same up/down
    /// shifts, the same clamp domains — but computes SiLU, the SwiGLU
    /// product, and the quantization rounding in f64, so the measured gap
    /// is the fixed-point error the convention accepts (the SiLU LUT
    /// quantization, the truncating shifts, the Int8 rounding) rather than
    /// a convention mismatch. The liveness guards catch the dead-chain
    /// regression the convention fixes (a dead chain scores ~zero
    /// correlation).
    #[test]
    fn bitnet_ffn_tracks_float_reference() {
        let p = lower(
            &graph(vec![LayerSpec::BitNetFFN {
                m: 8,
                d: 64,
                ffn: 128,
                weight: Precision::Ternary,
                act: Precision::Int8,
                sub_norm: false,
            }]),
            &cfg(),
        )
        .expect("lowers");
        let got = run_seeded(&p, &cfg()).expect("runs");
        let x = input_draws(&p, 8, 64);
        // Ops: 0 mm(gate, wg), 1 Silu, 2 mm(up, wu), 3 SS (up), 4 SwiGLU,
        // 5 mm(down, wd), 6 SS.
        let wg = weight_draw(&p, 0, 64, 128, Precision::Ternary);
        let wu = weight_draw(&p, 2, 64, 128, Precision::Ternary);
        let wd = weight_draw(&p, 5, 128, 64, Precision::Ternary);
        let gate_a = fp::shift_to_silu(64, Precision::Ternary);
        let up_shift =
            fp::shift_to_bits_stat(64, fp::STAT_ACT_RMS, Precision::Ternary, fp::STAT_TARGET_U8);
        let down_shift = fp::shift_to_bits_stat(
            128,
            fp::RAW_HIDDEN_RMS,
            Precision::Ternary,
            fp::STAT_TARGET_Y8,
        );
        // The fixed composition (the exact integer chain the lowering
        // emits): a first sanity check that the interpreter, the staged
        // weights, and the reference's weight draws agree.
        let g32 = naive_mm(&x, 64, &wg, 8, 128, 64);
        let u32 = naive_mm(&x, 64, &wu, 8, 128, 64);
        let h8: Vec<i32> = (0..8 * 128)
            .map(|idx| {
                fp::swiglu(
                    fp::silu16_scaled(g32[idx], gate_a),
                    fp::scale_shift(u32[idx], up_shift, 0, 8),
                )
            })
            .collect();
        let y32 = naive_mm(&h8, 128, &wd, 8, 64, 128);
        let fixed_ref: Vec<i32> = y32
            .iter()
            .map(|&v| fp::scale_shift(v, down_shift, 0, 8))
            .collect();
        assert_eq!(got, fixed_ref);

        // The float reference: the same weights, inputs, and shifts; the
        // SiLU, the SwiGLU product, and the quantization rounding in f64.
        let sig = |v: f64| 1.0 / (1.0 + (-v).exp());
        let scale_up = (1u32 << up_shift) as f64;
        let scale_down = (1u32 << down_shift) as f64;
        let mut y_ref = vec![0f64; 8 * 64];
        let mut h_ref = vec![0f64; 8 * 128];
        for r in 0..8 {
            for j in 0..128 {
                let idx = r * 128 + j;
                // The gate: the same 23-bit pre-clamp and exponent rescale
                // (exact integer steps), then ideal SiLU in the Q10.2
                // domain.
                let gc = (g32[idx] as i64).clamp(-(1i64 << 22), (1i64 << 22) - 1);
                let xs = if gate_a >= 0 {
                    gc << (gate_a as u32)
                } else {
                    gc >> ((-gate_a) as u32)
                };
                let x16 = xs.clamp(-32768, 32767) as f64;
                let g16 = 1024.0 * (x16 / 1024.0) * sig(x16 / 1024.0);
                // The up: round-to-nearest quantization at the same shift.
                let u = (u32[idx] as f64 / scale_up).round().clamp(-128.0, 127.0);
                // The SwiGLU product: round-to-nearest at the same 2^15
                // scale, clamped to the Int8 domain.
                h_ref[idx] = (g16 * u / 32768.0).round().clamp(-128.0, 127.0);
            }
            for c in 0..64 {
                let acc: f64 = (0..128)
                    .map(|j| h_ref[r * 128 + j] * f64::from(wd[j * 64 + c]))
                    .sum();
                y_ref[r * 64 + c] = (acc / scale_down).round().clamp(-128.0, 127.0);
            }
        }

        // Metrics: Pearson correlation and relative L2 over the output.
        assert_eq!(got.len(), y_ref.len());
        let n = got.len();
        let mean_g = got.iter().map(|&v| f64::from(v)).sum::<f64>() / n as f64;
        let mean_r = y_ref.iter().sum::<f64>() / n as f64;
        let (mut cov, mut vg, mut vr, mut rel2) = (0.0, 0.0, 0.0, 0.0);
        for i in 0..n {
            let dg = f64::from(got[i]) - mean_g;
            let dr = y_ref[i] - mean_r;
            cov += dg * dr;
            vg += dg * dg;
            vr += dr * dr;
            rel2 += (f64::from(got[i]) - y_ref[i]) * (f64::from(got[i]) - y_ref[i]);
        }
        let corr = cov / (vg.sqrt() * vr.sqrt());
        let rel_l2 = (rel2 / y_ref.iter().map(|v| v * v).sum::<f64>()).sqrt();
        let live = got.iter().filter(|&&v| v != 0).count();
        // Pinned from the measured values (corr 0.9997, rel_l2 0.024,
        // live 505/512 on the reference toolchain); the margins absorb
        // libm-level sigmoid variation while still catching a broken
        // rescale, a swapped domain, or a dead chain.
        assert!(corr >= 0.99, "corr {corr}");
        assert!(rel_l2 <= 0.1, "rel_l2 {rel_l2}");
        assert!(live >= n / 2, "live {live}/{n}");
    }

    /// Float-vs-fixed-point regression for the calibrated attention
    /// convention (the QKV statistical scale + the softmax temperature
    /// formula): the fixed chain must stay SELECTIVE and stay close to a
    /// high-precision reference over the same requantized weights and input
    /// draws. The degeneracy the convention fixes was the worst-case
    /// `shift_to_bits` starving Q8/K8 down to a fraction of the Int8 range,
    /// collapsing every score row under the softmax temperature into a
    /// uniform, content-free weighting (`O = mean(V)`). The reference
    /// mirrors the chain's structure — the same integer weights/inputs and
    /// the same shifts — but takes the softmax at the ideal float
    /// temperature `1/√d_h` (the `smx_shift` formula's target) and the
    /// attention mean in f64 over the same requantized V operand, so the
    /// measured gap is the fixed-point error the convention accepts (the
    /// LUT quantization, the truncating shifts, the P8 clamping) rather
    /// than a convention mismatch. Per-metric
    /// coverage: `sCorr` the projection quantization, `top1` the softmax
    /// ranking (the selectivity regression), `oCorr`/`oRelL2` the attention
    /// mean, the liveness guard the dead end-to-end chain.
    #[test]
    fn bitnet_attention_tracks_float_reference() {
        // The small geometry (d_h = 8) across seeds and both weight
        // precisions, plus the real head dimension (d_h = 128) — the
        // golden interpreter has no array limit, so the real d_h runs here
        // (the RTL co-sim keeps the sim-scale geometry).
        let mut cases: Vec<(u32, u32, Precision, u64)> = Vec::new();
        for seed in [7u64, 13, 42] {
            cases.push((32, 4, Precision::Int8, seed));
            cases.push((32, 4, Precision::Ternary, seed));
        }
        for precision in [Precision::Int8, Precision::Ternary] {
            cases.push((512, 4, precision, 7));
        }
        for (d, heads, weight, seed) in cases {
            let d_h = d / heads;
            let m = 8;
            let g = ModelGraph {
                name: "attn-float-ref".into(),
                max_seq_len: None,
                rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
                seed,
                layers: vec![LayerSpec::FusedAttention {
                    m,
                    d,
                    heads,
                    weight,
                    act: Precision::Int8,
                    kv_heads: None,
                    rope_dim: None,
                }],
            };
            let p = lower(&g, &cfg()).expect("lowers");
            let got = run_seeded(&p, &cfg()).expect("runs");
            let x = input_draws(&p, m, d);

            // The canonical shift triple (the lowering's `attention_shifts`
            // — recomputed here so a convention drift trips this test).
            let qkv_shift =
                fp::shift_to_bits_stat(d, fp::STAT_ACT_RMS, weight, fp::STAT_TARGET_QKV);
            let smx_shift = fp::smx_shift(d_h, 1.0, 1.0);
            let o_shift = fp::shift_to_bits_acc(fp::O_PEAK_ACC_RMS, fp::STAT_TARGET_Y8);

            // The W-consuming matmuls in program order: each one's B block
            // is its op-index draw (the (tensor, b_off) staging rule — the
            // first consumer's seed stages the block), keyed by head.
            let mut wq: Vec<Vec<i32>> = vec![Vec::new(); heads as usize];
            let mut wk: Vec<Vec<i32>> = vec![Vec::new(); heads as usize];
            let mut wv: Vec<Vec<i32>> = vec![Vec::new(); heads as usize];
            let mut wo: Vec<Vec<i32>> = vec![Vec::new(); heads as usize];
            for (i, op) in flatten_ops(&p.subroutines[0].ops).iter().enumerate() {
                let PrimOp::MatMul(mm) = op else { continue };
                let bt = match p.tensor(mm.b) {
                    Ok(t) if t.domain == Domain::W => t,
                    _ => continue,
                };
                let h = (mm.b_off / d_h) as usize;
                let draw = weight_draw(&p, i, mm.k, mm.n, weight);
                match bt.name.as_str() {
                    n if n.starts_with("wq") => wq[h] = draw,
                    n if n.starts_with("wk") => wk[h] = draw,
                    n if n.starts_with("wv") => wv[h] = draw,
                    n if n.starts_with("wo") => wo[h] = draw,
                    _ => panic!("unexpected weight tensor `{}`", bt.name),
                }
            }

            // The fixed chain (the exact integer ops the lowering emits):
            // a first sanity check that the interpreter, the staged weights,
            // and the reference's draws agree. The intermediates are kept
            // for the float-reference comparison below.
            let mut q32_all: Vec<Vec<i32>> = Vec::new();
            let mut k32_all: Vec<Vec<i32>> = Vec::new();
            let mut v8_all: Vec<Vec<i32>> = Vec::new();
            let mut s_int: Vec<Vec<i32>> = Vec::new(); // per head: m x m
            let mut p8: Vec<Vec<Vec<i32>>> = Vec::new(); // per head: m rows x m
            let mut o32: Vec<Vec<i32>> = Vec::new(); // per head: m x d_h (flat)
            let mut y32 = vec![0i64; (m * d) as usize];
            for h in 0..heads as usize {
                let q32 = naive_mm(&x, d, &wq[h], m, d_h, d);
                let k32 = naive_mm(&x, d, &wk[h], m, d_h, d);
                let q8: Vec<i32> = q32
                    .iter()
                    .map(|&v| fp::scale_shift(v, qkv_shift, 0, 8))
                    .collect();
                let k8: Vec<i32> = k32
                    .iter()
                    .map(|&v| fp::scale_shift(v, qkv_shift, 0, 8))
                    .collect();
                let v8: Vec<i32> = naive_mm(&x, d, &wv[h], m, d_h, d)
                    .iter()
                    .map(|&v| fp::scale_shift(v, qkv_shift, 0, 8))
                    .collect();
                // S = Q8·K8^T: the B operand is the K^T re-pack (B[e][j] =
                // K8[j][e]).
                let mut ktr = vec![0i32; (d_h * m) as usize];
                for j in 0..m as usize {
                    for e in 0..d_h as usize {
                        ktr[e * m as usize + j] = k8[j * d_h as usize + e];
                    }
                }
                let s = naive_mm(&q8, d_h, &ktr, m, m, d_h);
                let p8h: Vec<Vec<i32>> = (0..m as usize)
                    .map(|r| fp::softmax_row(&s[r * m as usize..(r + 1) * m as usize], smx_shift))
                    .collect();
                let o32h = naive_mm(&p8h.concat(), m, &v8, m, d_h, m);
                let o8h: Vec<i32> = o32h
                    .iter()
                    .map(|&v| fp::scale_shift(v, o_shift, 0, 8))
                    .collect();
                for (idx, &v) in naive_mm(&o8h, d_h, &wo[h], m, d, d_h).iter().enumerate() {
                    y32[idx] += i64::from(v);
                }
                q32_all.push(q32);
                k32_all.push(k32);
                v8_all.push(v8);
                s_int.push(s);
                p8.push(p8h);
                o32.push(o32h);
            }
            let fixed_ref: Vec<i32> = y32
                .iter()
                .map(|&v| fp::scale_shift(v as i32, qkv_shift, 0, 8))
                .collect();
            assert_eq!(got, fixed_ref, "d={d} {weight:?} seed={seed}");

            // The float reference per row: the same integer scores at the
            // ideal temperature `1/√d_h` (the `smx_shift` formula's target),
            // the attention mean in f64 over the same requantized V operand
            // (isolating the softmax's own error); `sCorr` separately
            // compares against the unquantized scores `Q_f·K_f^T` (the
            // projection quantization's effect on the score domain).
            let mut s_corr_a: Vec<f64> = Vec::new();
            let mut s_corr_b: Vec<f64> = Vec::new();
            let mut o_hat: Vec<f64> = Vec::new();
            let mut o_ref: Vec<f64> = Vec::new();
            let mut top1 = 0usize;
            let mut rows = 0usize;
            for h in 0..heads as usize {
                let temp = (d_h as f64).sqrt();
                for r in 0..m as usize {
                    let s_row = &s_int[h][r * m as usize..(r + 1) * m as usize];
                    let s_f: Vec<f64> = (0..m as usize)
                        .map(|j| {
                            (0..d_h as usize)
                                .map(|e| {
                                    f64::from(q32_all[h][r * d_h as usize + e])
                                        * f64::from(k32_all[h][j * d_h as usize + e])
                                })
                                .sum::<f64>()
                        })
                        .collect();
                    s_corr_a.extend(s_row.iter().map(|&v| f64::from(v)));
                    s_corr_b.extend(s_f.iter().copied());
                    // The reference weights: the ideal-temperature softmax
                    // over the fixed integer scores.
                    let mx = s_row.iter().copied().max().unwrap_or(0) as f64;
                    let ex: Vec<f64> = s_row
                        .iter()
                        .map(|&v| ((v as f64) - mx) / temp)
                        .map(|z| z.exp())
                        .collect();
                    let se: f64 = ex.iter().sum();
                    let pref: Vec<f64> = ex.iter().map(|&e| e / se).collect();
                    // top-1: the first argmax on both sides (the P8 weights
                    // are monotone in the scores, so the ranking agrees
                    // except at the LUT/clamp ties the margin absorbs).
                    let a_max = first_argmax(&p8[h][r]);
                    let b_max = first_argmax(s_row);
                    top1 += (a_max == b_max) as usize;
                    rows += 1;
                    // The attention means: the fixed chain's P8-weighted V8
                    // mean (the O accumulator over its weight sum — the
                    // domain scale and the P8 clamping cancel) vs the
                    // reference's ideal-temperature-weighted V8 mean (the
                    // same requantized operand — the softmax's own error).
                    let p8_sum: f64 = p8[h][r].iter().map(|&v| f64::from(v)).sum::<f64>();
                    let o_hat_row: Vec<f64> = (0..d_h as usize)
                        .map(|e| f64::from(o32[h][r * d_h as usize + e]) / p8_sum)
                        .collect();
                    let o_ref_row: Vec<f64> = (0..d_h as usize)
                        .map(|e| {
                            (0..m as usize)
                                .map(|j| pref[j] * f64::from(v8_all[h][j * d_h as usize + e]))
                                .sum::<f64>()
                        })
                        .collect();
                    o_hat.extend(o_hat_row);
                    o_ref.extend(o_ref_row);
                }
            }

            // Metrics over every head/row/dimension element.
            let s_corr = pearson_f64(&s_corr_a, &s_corr_b);
            let o_corr = pearson_f64(&o_hat, &o_ref);
            let rel2: f64 = o_hat
                .iter()
                .zip(o_ref.iter())
                .map(|(&a, &b)| (a - b) * (a - b))
                .sum();
            let o_rel_l2 = (rel2 / o_ref.iter().map(|v| v * v).sum::<f64>()).sqrt();
            let top1 = top1 as f64 / rows as f64;
            let n = fixed_ref.len();
            let rms = (fixed_ref.iter().map(|&v| f64::from(v * v)).sum::<f64>() / n as f64).sqrt();
            let live = fixed_ref.iter().filter(|&&v| v != 0).count();
            // Pinned from the measured values across the case grid:
            // top1 = 1.0 everywhere (a uniform-softmax regression — the
            // degeneracy the convention fixes — collapses it to ~1/m);
            // sCorr 0.957-0.995 (the Ternary geometries' Int8 clamp clips
            // the Q/K extremes — the qkv shift rounds down from ~2.4 —
            // which caps the score correlation; the margin still catches a
            // collapsed projection scale); oCorr >= 0.997 / oRelL2 <= 0.07
            // (the d_h = 128 geometries saturate to one-hot rows and score
            // exactly; the d_h = 8 geometries carry the softmax's real
            // error); rms >= 20 and live >= 96% (the dead-chain guards).
            assert!(
                s_corr >= 0.90,
                "d={d} {weight:?} seed={seed}: sCorr {s_corr}"
            );
            assert!(top1 >= 0.95, "d={d} {weight:?} seed={seed}: top1 {top1}");
            assert!(
                o_corr >= 0.99,
                "d={d} {weight:?} seed={seed}: oCorr {o_corr}"
            );
            assert!(
                o_rel_l2 <= 0.1,
                "d={d} {weight:?} seed={seed}: oRelL2 {o_rel_l2}"
            );
            assert!(rms >= 1.0, "d={d} {weight:?} seed={seed}: rms {rms}");
            assert!(
                live >= n / 4,
                "d={d} {weight:?} seed={seed}: live {live}/{n}"
            );
        }
    }

    /// The index of the first maximum.
    fn first_argmax(v: &[i32]) -> usize {
        v.iter()
            .enumerate()
            .fold(
                (i32::MIN, 0usize),
                |(bv, bi), (j, &x)| {
                    if x > bv { (x, j) } else { (bv, bi) }
                },
            )
            .1
    }

    /// Pearson correlation of two equal-length f64 vectors.
    fn pearson_f64(a: &[f64], b: &[f64]) -> f64 {
        let n = a.len();
        let ma = a.iter().sum::<f64>() / n as f64;
        let mb = b.iter().sum::<f64>() / n as f64;
        let (mut cov, mut va, mut vb) = (0.0, 0.0, 0.0);
        for i in 0..n {
            let da = a[i] - ma;
            let db = b[i] - mb;
            cov += da * db;
            va += da * da;
            vb += db * db;
        }
        cov / (va.sqrt() * vb.sqrt())
    }

    use crate::program::{MatMul, NO_TENSOR, Tensor, VecOp};

    /// The shared substrate: x (8x8 A8 input) -> mm (8x8 W) -> c0 (C) ->
    /// SS -> x8 (A8) -> Extend -> x8c (C). Ops 0..2, tensors 0..4.
    fn stream_prefix() -> (Vec<Tensor>, Vec<PrimOp>) {
        let ss = PrimOp::Vec(VecOp {
            kind: VecKind::ScaleShift,
            in1: 2,
            in2: NO_TENSOR,
            out: 3,
            m: 8,
            n: 8,
            off1: 0,
            off2: 0,
            off_out: 0,
            shift: fp::shift_to_bits(8, 8) as u8,
            in1_bits: 32,
            in2_bits: 0,
            out_bits: 8,
            pos: 0,
            kv_mask: false,
        });
        let extend = PrimOp::Vec(VecOp {
            kind: VecKind::Extend,
            in1: 3,
            in2: NO_TENSOR,
            out: 4,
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
        (
            vec![
                Tensor::new(0, "x", 8, 8, 8, Domain::A8),
                Tensor::new(1, "w", 8, 8, 8, Domain::W),
                Tensor::new(2, "c0", 8, 8, 32, Domain::C),
                Tensor::new(3, "x8", 8, 8, 8, Domain::A8),
                Tensor::new(4, "x8c", 8, 8, 8, Domain::C),
            ],
            vec![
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
                ss,
                extend,
            ],
        )
    }

    /// The quantized x8 stream (the Conv1D/Scale inputs): x -> c0 -> SS.
    fn stream_x8(p: &Program) -> Vec<i32> {
        let x = input_draws(p, 8, 8);
        let c0 = naive_mm(&x, 8, &weight_draw(p, 0, 8, 8, Precision::Int8), 8, 8, 8);
        let q = fp::shift_to_bits(8, 8);
        c0.iter().map(|v| fp::scale_shift(*v, q, 0, 8)).collect()
    }

    /// Sub (doc §2.2): two quantized streams x8 / y8, `y8 = x8 - y8` in
    /// place on y8 (out == in2).
    #[test]
    fn sub_matches_naive() {
        let (mut tensors, mut ops) = stream_prefix();
        tensors.extend([
            Tensor::new(5, "w2", 8, 8, 8, Domain::W),
            Tensor::new(6, "c1", 8, 8, 32, Domain::C),
            Tensor::new(7, "y8", 8, 8, 8, Domain::A8),
        ]);
        ops.extend([
            PrimOp::MatMul(MatMul {
                a: 3,
                b: 5,
                c: 6,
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
                in1: 6,
                in2: NO_TENSOR,
                out: 7,
                m: 8,
                n: 8,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: fp::shift_to_bits(8, 8) as u8,
                in1_bits: 32,
                in2_bits: 0,
                out_bits: 8,
                pos: 0,
                kv_mask: false,
            }),
            PrimOp::Vec(VecOp {
                kind: VecKind::Sub,
                in1: 3,
                in2: 7,
                out: 7,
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
            }),
        ]);
        let p = Program::single("sub", 7, tensors, ops, 0, 7);
        let got = run_seeded(&p, &cfg()).expect("runs");
        let x8 = stream_x8(&p);
        // Ops: 0 mm, 1 SS, 2 Extend, 3 mm, 4 SS, 5 Sub — the second
        // matmul's draw is seeded by op 3.
        let c1 = naive_mm(&x8, 8, &weight_draw(&p, 3, 8, 8, Precision::Int8), 8, 8, 8);
        let q = fp::shift_to_bits(8, 8);
        let y8: Vec<i32> = c1.iter().map(|v| fp::scale_shift(*v, q, 0, 8)).collect();
        let want: Vec<i32> = (0..64).map(|i| fp::sub8(x8[i], y8[i])).collect();
        assert_eq!(got, want);
    }

    /// Scale (doc §2.2): in place on the Int8-in-C stream, factor
    /// u = 200 (~1.5625x, clamps) and u = 1 (the GDN decay image: floor
    /// of x/128, the arithmetic shift's negative-fraction behavior).
    #[test]
    fn scale_matches_naive() {
        for u in [200u8, 1] {
            let (tensors, mut ops) = stream_prefix();
            ops.push(PrimOp::Vec(VecOp {
                kind: VecKind::Scale,
                in1: 4,
                in2: NO_TENSOR,
                out: 4,
                m: 8,
                n: 8,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: u,
                in1_bits: 8,
                in2_bits: 0,
                out_bits: 8,
                pos: 0,
                kv_mask: false,
            }));
            let p = Program::single("scale", 7, tensors, ops, 0, 4);
            let got = run_seeded(&p, &cfg()).expect("runs");
            let x8c = stream_x8(&p);
            let want: Vec<i32> = x8c.iter().map(|v| fp::scale8(*v, u)).collect();
            assert_eq!(got, want, "u = {u}");
        }
    }

    /// Conv1D (doc §2.2): K=4 depthwise causal over the m axis of the
    /// Int8-in-C stream, weights a W tensor (4x8) drawn from the conv op's
    /// seed (the first consumer); K=1 in place on the same stream.
    #[test]
    fn conv1d_matches_naive() {
        for (k, in_place) in [(4u32, false), (1u32, true)] {
            let (mut tensors, mut ops) = stream_prefix();
            let out = if in_place { 4 } else { 6 };
            tensors.push(Tensor::new(5, "wcv", k, 8, 8, Domain::W));
            if !in_place {
                tensors.push(Tensor::new(6, "yc", 8, 8, 8, Domain::C));
            }
            ops.push(PrimOp::Vec(VecOp {
                kind: VecKind::Conv1D,
                in1: 4,
                in2: 5,
                out,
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
            let p = Program::single("conv1d", 7, tensors, ops, 0, out);
            let got = run_seeded(&p, &cfg()).expect("runs");
            let x8c = stream_x8(&p);
            // Ops: 0 mm, 1 SS, 2 Extend, 3 Conv1D — the weight draw is
            // seeded by the conv op index.
            let w = weight_draw(&p, 3, k, 8, Precision::Int8);
            let want = fp::conv1d(&x8c, 8, 8, &w, k);
            assert_eq!(got, want, "K = {k}, in_place = {in_place}");
        }
    }

    /// Gated DeltaNet (doc §5.1): recompute the per-step recurrence from
    /// the draws — the per-head q/k/v projections, the L2-normalized keys,
    /// and the zero-init `d_h x d_h` state with the per-step update
    /// `S <- scale8(S + SS(S·k̂ᵀ mirror) , u)` spelled out as the body's
    /// exact ops (`p = SS(S·k̂)`, `S <- add8(SS(p8·k̂ᵀ), S)` with
    /// `p8 = sub8(v, p)`, then `S <- scale8(S, u)`), the per-step output
    /// `o8[t] = SS(S·q_t)`, and the pass-B accumulation
    /// `Y = Σ_h o8_h·Wo[:,h]` with the final quantization. The loop's
    /// golden must match this naive recurrence bit-for-bit.
    ///
    /// `looped`: the program is the head-loop lowering (plan Phase 5d-4) —
    /// each projection is ONE loop-body matmul (`b_off = 0`) whose weight
    /// draw stream holds all `heads` consecutive chunks (chunk `h` = head
    /// `h`'s block), rather than `heads` unrolled matmuls each drawing its
    /// own block.
    fn gdn_naive_expected(p: &Program, m: u32, d: u32, heads: u32, looped: bool) -> Vec<i32> {
        let d_h = d / heads;
        let x = input_draws(p, m, d);
        let proj_shift = fp::shift_to_bits(d, 8);
        let body_shift = fp::shift_to_bits(d_h, 8);
        // The decay gate: the layer's one seeded draw (li = 0, salt 2^32).
        let g8 = XorShift64::new(XorShift64::weight_seed(p.seed, 1u64 << 32)).int8();
        let u = ((g8 + 128) & 0x7F) as u8;
        // The flattened index of the first matmul that stages each weight
        // block (the same draw `fill_ext` writes).
        let flat = flatten_ops(p.ops());
        let first_idx = |bname: &str, b_off: u32| -> usize {
            flat.iter()
                .enumerate()
                .find_map(|(i, op)| match op {
                    PrimOp::MatMul(mm)
                        if p.tensor(mm.b).expect("tensor").name.as_str() == bname
                            && mm.b_off == b_off =>
                    {
                        Some(i)
                    }
                    _ => None,
                })
                .expect("weight block consumer")
        };
        // Head `h`'s block of weight tensor `bname` (k x n): the unrolled
        // program draws it at the head's own consumer (`b_off = h·d_h`);
        // the looped program draws all heads from the ONE loop-body
        // consumer's stream (chunk `h`).
        let wblock = |bname: &str, h: u32, k: u32, n: u32| -> Vec<i32> {
            if looped {
                weight_draw_blocks(p, first_idx(bname, 0), k, n, heads, Precision::Int8)[h as usize]
                    .clone()
            } else {
                weight_draw(p, first_idx(bname, h * d_h), k, n, Precision::Int8)
            }
        };
        let ss = |vals: Vec<i32>, shift: u32| -> Vec<i32> {
            vals.iter()
                .map(|v| fp::scale_shift(*v, shift, 0, 8))
                .collect()
        };
        let mut y32 = vec![0i32; (m * d) as usize];
        for h in 0..heads {
            let wq = wblock("wq0", h, d, d_h);
            let wk = wblock("wk0", h, d, d_h);
            let wv = wblock("wv0", h, d, d_h);
            let wo = wblock("wo0", h, d_h, d);
            let q8 = ss(naive_mm(&x, d, &wq, m, d_h, d), proj_shift);
            let k8 = ss(naive_mm(&x, d, &wk, m, d_h, d), proj_shift);
            // k̂ on the quantized Int8 values (per step).
            let kn: Vec<i32> = (0..m)
                .flat_map(|t| {
                    fp::l2norm_row(&k8[t as usize * d_h as usize..(t + 1) as usize * d_h as usize])
                })
                .collect();
            let v8 = ss(naive_mm(&x, d, &wv, m, d_h, d), proj_shift);
            // The per-step recurrence on the zero-init state.
            let mut s = vec![0i32; (d_h * d_h) as usize];
            for t in 0..m {
                let krow = &kn[t as usize * d_h as usize..(t + 1) as usize * d_h as usize];
                // p8 = v - p with p = SS(S·k̂).
                let mut p8 = vec![0i32; d_h as usize];
                for i in 0..d_h {
                    let mut acc: i64 = 0;
                    for j in 0..d_h {
                        acc += i64::from(s[i as usize * d_h as usize + j as usize])
                            * i64::from(krow[j as usize]);
                    }
                    p8[i as usize] = fp::sub8(
                        v8[t as usize * d_h as usize + i as usize],
                        fp::scale_shift(acc as i32, body_shift, 0, 8),
                    );
                }
                // S <- S + p8·k̂ᵀ (rank 1, per-element quantized)...
                for i in 0..d_h {
                    for j in 0..d_h {
                        let c = (i64::from(p8[i as usize]) * i64::from(krow[j as usize])) as i32;
                        s[i as usize * d_h as usize + j as usize] = fp::add8(
                            fp::scale_shift(c, fp::shift_to_bits(1, 8), 0, 8),
                            s[i as usize * d_h as usize + j as usize],
                        );
                    }
                }
                // ... then the gated decay S <- scale8(S, u).
                for v in s.iter_mut().take((d_h * d_h) as usize) {
                    *v = fp::scale_shift(fp::scale8(*v, u), 0, 0, 8);
                }
                // o8[t] = SS(S·q_t); Y += o8[t]·Wo[:,h].
                for i in 0..d_h {
                    let mut acc: i64 = 0;
                    for j in 0..d_h {
                        acc += i64::from(s[i as usize * d_h as usize + j as usize])
                            * i64::from(q8[t as usize * d_h as usize + j as usize]);
                    }
                    let o = fp::scale_shift(acc as i32, body_shift, 0, 8);
                    for c in 0..d {
                        y32[t as usize * d as usize + c as usize] = y32
                            [t as usize * d as usize + c as usize]
                            .wrapping_add(o * wo[i as usize * d as usize + c as usize]);
                    }
                }
            }
        }
        ss(y32, proj_shift)
    }

    /// The unrolled GDN lowering (the 8x8 geometry — d_h = 4 is not
    /// beat-aligned, so the head-loop gate keeps the unrolled path): its
    /// golden matches the naive recurrence bit-for-bit.
    #[test]
    fn gdn_matches_naive() {
        let (m, d, heads) = (8u32, 8u32, 2u32);
        let p = lower(
            &graph(vec![LayerSpec::GatedDeltaNet {
                m,
                d,
                heads,
                weight: Precision::Int8,
                act: Precision::Int8,
            }]),
            &cfg(),
        )
        .expect("lowers");
        let got = run_seeded(&p, &cfg()).expect("runs");
        assert_eq!(got, gdn_naive_expected(&p, m, d, heads, false));
    }

    /// The GDN head-loop lowering (plan Phase 5d-4): the looped program's
    /// golden matches the naive recurrence bit-for-bit — the two-loop
    /// structure (the head loop wrapping pass A + the nested time loop, the
    /// pass-B loop with the resident accumulator), the packed streams, the
    /// shared re-zeroed state, and the pitched weight blocks all compute the
    /// same layer. Plus the O(1)-in-heads op-count invariant: the layer is
    /// 3 top-level ops (head loop, pass-B loop, output quantization) for
    /// any `heads`.
    #[test]
    fn gdn_head_loops_match_naive() {
        let (m, d, heads) = (8u32, 16u32, 2u32);
        let cfg16 = cfg16();
        let gdn = |heads: u32| LayerSpec::GatedDeltaNet {
            m,
            d,
            heads,
            weight: Precision::Int8,
            act: Precision::Int8,
        };
        // The looped path: d_h = 8 is beat-aligned (the gate holds).
        let p = lower(&graph(vec![gdn(heads)]), &cfg16).expect("lowers");
        let got = run_seeded(&p, &cfg16).expect("runs");
        assert_eq!(got, gdn_naive_expected(&p, m, d, heads, true));
        // The O(1)-in-heads structure.
        assert_eq!(
            p.ops().len(),
            3,
            "head loop + pass-B loop + output quantization, regardless of heads"
        );
        let d_h = d / heads;
        match &p.ops()[0] {
            PrimOp::Loop {
                count,
                streams,
                weight_off_step,
                body,
            } => {
                assert_eq!(*count, heads);
                assert_eq!(*weight_off_step, d_h);
                // The packed streams step one head block per iteration.
                assert_eq!(streams.len(), 4);
                assert!(
                    streams
                        .iter()
                        .all(|s| s.row_advance == m.max(d) && s.col_advance == 0),
                    "the head frame steps the packed streams by R = max(m, d)"
                );
                // Pass A: 3 projections + the k̂ chain + 3 write-backs +
                // the nested time loop.
                assert_eq!(body.len(), 10);
                assert!(matches!(body[9], PrimOp::Loop { count: m2, .. } if m2 == m));
            }
            _ => panic!("op 0: expected the head loop"),
        }
        match &p.ops()[1] {
            PrimOp::Loop {
                count,
                streams,
                weight_off_step,
                body,
            } => {
                assert_eq!(*count, heads);
                assert_eq!(*weight_off_step, d_h);
                assert_eq!(streams.len(), 1);
                assert_eq!(streams[0].row_advance, m.max(d));
                // Pass B: the single resident-accumulator matmul.
                assert_eq!(body.len(), 1);
                match &body[0] {
                    PrimOp::MatMul(mm) => {
                        assert!(!mm.zero_acc, "Y accumulates across head iterations");
                        assert_eq!((mm.m, mm.n, mm.k), (m, d, d_h));
                    }
                    _ => panic!("op 1.0: expected the pass-B matmul"),
                }
            }
            _ => panic!("op 1: expected the pass-B loop"),
        }
        // heads = 1 (the degenerate no-frame case) keeps the same op count.
        let p1 = lower(&graph(vec![gdn(1)]), &cfg16).expect("lowers (heads = 1)");
        assert_eq!(p1.ops().len(), 3);
    }

    /// The looped attention fast path (plan Phase 6a): the looped
    /// program's golden output matches a naive per-head reference
    /// bit-for-bit — GQA (heads=2, kv_heads=1, g=2, the A1 level inlines
    /// at count = 1) and MHA (g=1, the A2 level inlines), both with the
    /// partial RoPE (rd = 8 <= d_h = 8). The reference recomputes from
    /// the looped program's OWN weight regions (the looped/unrolled weight
    /// draws differ by op index — the GDN precedent: chunk h of the loop
    /// consumer's stream).
    #[test]
    fn attention_head_loops_match_naive() {
        let (m, d, heads) = (8u32, 16u32, 2u32);
        let cfg16 = cfg16();
        let attn = |heads: u32, kv: Option<u32>, rope: Option<u32>| LayerSpec::FusedAttention {
            m,
            d,
            heads,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: kv,
            rope_dim: rope,
        };
        // GQA: kv_heads = 1 (g = 2) — the group loop inlines (count = 1),
        // the head-in-group loop (count = 2) is the only frame.
        let p = lower(&graph(vec![attn(heads, Some(1), Some(8))]), &cfg16).expect("lowers");
        let got = run_seeded(&p, &cfg16).expect("runs");
        assert_eq!(
            got,
            attention_naive_expected(&p, m, d, heads, 1, Some(8)),
            "GQA+RoPE mismatch"
        );
        // The O(1)-in-heads structure: A1 loop + Loop B + final SS.
        assert_eq!(
            p.ops().len(),
            3,
            "A1 loop + pass-B loop + output quantization, regardless of heads"
        );
        let r = m.max(d);
        match &p.ops()[0] {
            PrimOp::Loop {
                count,
                streams,
                weight_off_step,
                body,
            } => {
                assert_eq!(*count, 1, "kv_heads = 1: the group loop inlines");
                assert_eq!(*weight_off_step, 2 * (d / heads));
                // o8 (ra = g·R), v8 (ra = g·R), ktr8 (ra = K_rows).
                assert_eq!(streams.len(), 3);
                assert_eq!(streams[0].row_advance, 2 * r);
                assert_eq!(streams[1].row_advance, 2 * r);
                assert_eq!(streams[2].row_advance, (2 * r * (d / heads)) / m);
                // K mm, SS, RoPE, Extend, Transpose, SS ktr8, V mm, SS v8,
                // the nested A2 loop.
                assert_eq!(body.len(), 9);
                match &body[8] {
                    PrimOp::Loop {
                        count: c2,
                        streams: s2,
                        weight_off_step: wos2,
                        body: b2,
                    } => {
                        assert_eq!(*c2, heads, "the head-in-group loop");
                        assert_eq!(*wos2, d / heads);
                        assert_eq!(s2.len(), 1);
                        assert_eq!(s2[0].row_advance, r);
                        // Q mm, SS, RoPE, S mm, Softmax, O mm, SS o8.
                        assert_eq!(b2.len(), 7);
                    }
                    _ => panic!("op 0.8: expected the nested A2 loop"),
                }
            }
            _ => panic!("op 0: expected the A1 loop"),
        }
        match &p.ops()[1] {
            PrimOp::Loop {
                count,
                streams,
                weight_off_step,
                body,
            } => {
                assert_eq!(*count, heads);
                assert_eq!(*weight_off_step, d / heads);
                assert_eq!(streams.len(), 1);
                assert_eq!(streams[0].row_advance, r);
                // Pass B: the single resident-accumulator matmul.
                assert_eq!(body.len(), 1);
                match &body[0] {
                    PrimOp::MatMul(mm) => {
                        assert!(!mm.zero_acc, "Y accumulates across head iterations");
                        assert_eq!((mm.m, mm.n, mm.k), (m, d, d / heads));
                    }
                    _ => panic!("op 1.0: expected the pass-B matmul"),
                }
            }
            _ => panic!("op 1: expected the pass-B loop"),
        }
        // MHA: kv_heads = heads (g = 1) — the A2 level inlines (count = 1),
        // the group loop IS the head loop. Same op count.
        let p_mha = lower(&graph(vec![attn(heads, None, Some(8))]), &cfg16).expect("lowers");
        let got_mha = run_seeded(&p_mha, &cfg16).expect("runs");
        assert_eq!(
            got_mha,
            attention_naive_expected(&p_mha, m, d, heads, heads, Some(8)),
            "MHA+RoPE mismatch"
        );
        assert_eq!(p_mha.ops().len(), 3);
        match &p_mha.ops()[0] {
            PrimOp::Loop { count, body, .. } => {
                assert_eq!(*count, heads, "the group loop is the head loop (MHA)");
                // The A2 `PrimOp::Loop` node stays in the program at
                // count = 1 (the scheduler inlines it — the node's
                // row_advance contributes nothing since only t = 0
                // runs); the body is the 8-op K/V chain + the A2 Loop
                // node.
                assert_eq!(body.len(), 8 + 1);
                match &body[8] {
                    PrimOp::Loop { count: c2, .. } => {
                        assert_eq!(*c2, 1, "the head-in-group level inlines at MHA");
                    }
                    _ => panic!("op 0.8: expected the inlined A2 loop"),
                }
            }
            _ => panic!("op 0: expected the A1 loop"),
        }
    }

    /// The naive per-head attention reference for the looped program
    /// (plan Phase 6a): the unrolled fast path's math, head by head —
    /// the per-group K/V projections (shared by the group's query heads),
    /// the per-head Q/S/Softmax/O chains with the RoPE on the quantized
    /// values (position = the row index, the fast path's pos = 0), and
    /// the accumulating pass B. The weight blocks come from the looped
    /// program's own draws (chunk h of each loop consumer's stream —
    /// [`weight_draw_blocks`]).
    fn attention_naive_expected(
        p: &Program,
        m: u32,
        d: u32,
        heads: u32,
        kv_heads: u32,
        rope_dim: Option<u32>,
    ) -> Vec<i32> {
        let d_h = d / heads;
        let g = heads / kv_heads;
        let x = input_draws(p, m, d);
        // The same canonical triple the lowering emits (shared function —
        // the reference follows whatever convention the lowering uses).
        let (qkv_shift, smx_shift, o_shift) =
            crate::lowering::attention_shifts(d, d_h, Precision::Int8);
        let flat = flatten_ops(p.ops());
        // The looped program's one consumer per weight tensor (b_off = 0 —
        // the frames carry the block).
        let first_idx = |bname: &str| -> usize {
            flat.iter()
                .enumerate()
                .find_map(|(i, op)| match op {
                    PrimOp::MatMul(mm)
                        if p.tensor(mm.b).expect("tensor").name.as_str() == bname
                            && mm.b_off == 0 =>
                    {
                        Some(i)
                    }
                    _ => None,
                })
                .expect("weight block consumer")
        };
        let wblocks = |bname: &str, k: u32, n: u32, count: u32| -> Vec<Vec<i32>> {
            weight_draw_blocks(p, first_idx(bname), k, n, count, Precision::Int8)
        };
        let wq = wblocks("wq0", d, d_h, heads);
        let wk = wblocks("wk0", d, d_h, kv_heads);
        let wv = wblocks("wv0", d, d_h, kv_heads);
        let wo = wblocks("wo0", d_h, d, heads);
        let ss = |vals: Vec<i32>, shift: u32| -> Vec<i32> {
            vals.iter()
                .map(|v| fp::scale_shift(*v, shift, 0, 8))
                .collect()
        };
        // The RoPE on the quantized values: row r at position r (the
        // fast path's pos = 0, the runtime pos_offset = 0), at the
        // program's RoPE base.
        let rope = |vals: &[i32], rd: u32| -> Vec<i32> {
            (0..m)
                .flat_map(|r| {
                    fp::rope_row(
                        &vals[r as usize * d_h as usize..(r + 1) as usize * d_h as usize],
                        r,
                        d_h,
                        rd,
                        p.rope_freq_base,
                    )
                })
                .collect()
        };
        // The per-group K/V (the group's first head projects them; the
        // group's g query heads share them).
        let mut kv: Vec<(Vec<i32>, Vec<i32>)> = Vec::new();
        for kv_h in 0..kv_heads {
            let mut k8 = ss(naive_mm(&x, d, &wk[kv_h as usize], m, d_h, d), qkv_shift);
            if let Some(rd) = rope_dim {
                k8 = rope(&k8, rd);
            }
            let v8 = ss(naive_mm(&x, d, &wv[kv_h as usize], m, d_h, d), qkv_shift);
            kv.push((k8, v8));
        }
        let mut y32 = vec![0i32; (m * d) as usize];
        for h in 0..heads {
            let kv_h = h / g;
            let mut q8 = ss(naive_mm(&x, d, &wq[h as usize], m, d_h, d), qkv_shift);
            if let Some(rd) = rope_dim {
                q8 = rope(&q8, rd);
            }
            let (k8, v8) = &kv[kv_h as usize];
            // The K^T re-pack: ktr8 (d_h, m) = k8 transposed (the Int8
            // values — the unrolled chain's Extend/Transpose/SS(0)).
            let mut ktr8 = vec![0i32; (d_h * m) as usize];
            for r in 0..m {
                for c in 0..d_h {
                    ktr8[c as usize * m as usize + r as usize] =
                        k8[r as usize * d_h as usize + c as usize];
                }
            }
            // S = q8·ktr8 (m, m, k = d_h); the row softmax; O = p8·v8.
            let s = naive_mm(&q8, d_h, &ktr8, m, m, d_h);
            let mut p8 = vec![0i32; (m * m) as usize];
            for r in 0..m {
                let row = &s[r as usize * m as usize..(r + 1) as usize * m as usize];
                let y = fp::softmax_row(row, smx_shift);
                p8[r as usize * m as usize..(r + 1) as usize * m as usize].copy_from_slice(&y);
            }
            let o32 = naive_mm(&p8, m, v8, m, d_h, m);
            let o8 = ss(o32, o_shift);
            // Y += o8·Wo[:,h] (the i32 wrap — the accumulator's carry).
            for r in 0..m {
                for c in 0..d {
                    let mut acc: i64 = 0;
                    for i in 0..d_h {
                        acc += i64::from(o8[r as usize * d_h as usize + i as usize])
                            * i64::from(wo[h as usize][i as usize * d as usize + c as usize]);
                    }
                    y32[r as usize * d as usize + c as usize] =
                        (i64::from(y32[r as usize * d as usize + c as usize]) + acc) as i32;
                }
            }
        }
        ss(y32, qkv_shift)
    }

    /// Nested loops (plan Phase 2): an outer head-level loop
    /// (`row_advance = 2`) around an inner time loop (`row_advance = 1`),
    /// both streaming the same A8 region. Every body iteration computes
    /// the row's dot product and quantizes it back into the stream's
    /// column 0 — each region row is visited exactly once, in row-major
    /// order, so a base-threading slip (the inherited base dropped, or a
    /// `row_advance` applied at the wrong level) revisits or skips rows.
    #[test]
    fn nested_loop_base_threading() {
        let tensors = vec![
            Tensor::new(0, "x", 4, 2, 8, Domain::A8),
            Tensor::new(1, "c", 1, 1, 32, Domain::C),
        ];
        let inner = PrimOp::Loop {
            count: 2,
            streams: vec![StreamSpec {
                tensor: 0,
                row_advance: 1,
                col_advance: 0,
            }],
            weight_off_step: 0,
            body: vec![
                PrimOp::MatMul(MatMul {
                    a: 0,
                    b: 0,
                    c: 1,
                    m: 1,
                    n: 1,
                    k: 2,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: Precision::Int8,
                    zero_acc: true,
                }),
                PrimOp::Vec(VecOp {
                    kind: VecKind::ScaleShift,
                    in1: 1,
                    in2: NO_TENSOR,
                    out: 0,
                    m: 1,
                    n: 1,
                    off1: 0,
                    off2: 0,
                    off_out: 0,
                    shift: 10,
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
            streams: vec![StreamSpec {
                tensor: 0,
                row_advance: 2,
                col_advance: 0,
            }],
            weight_off_step: 0,
            body: vec![inner],
        };
        let p = Program::single("nested", 7, tensors, vec![outer], 0, 0);
        let got = run_seeded(&p, &cfg()).expect("runs");
        // Each row r: column 0 becomes SS(x[r]·x[r]) — the row's dot
        // product, >> 10, clamped to Int8; column 1 keeps its draw (the
        // loop only writes column 0).
        let mut want = input_draws(&p, 4, 2);
        for r in 0..4usize {
            let (x0, x1) = (want[r * 2], want[r * 2 + 1]);
            want[r * 2] = fp::scale_shift(x0 * x0 + x1 * x1, 10, 0, 8);
        }
        assert_eq!(got, want);
    }

    /// Resident accumulator (`zero_acc == false`, plan Phase 5a): the body
    /// matmul's C carries across iterations — each iteration adds the row's
    /// square onto the running sum, and the ScaleShift writes the running
    /// sum back into the stream row. A per-iteration reset (the zero-acc
    /// contract) would quantize only the current row's square; the expected
    /// values pin the carrying sum.
    #[test]
    fn golden_zero_acc_false_resident_accumulator() {
        let tensors = vec![
            Tensor::new(0, "x", 3, 1, 8, Domain::A8),
            Tensor::new(1, "acc", 1, 1, 32, Domain::C),
        ];
        let body = PrimOp::Loop {
            count: 3,
            streams: vec![StreamSpec {
                tensor: 0,
                row_advance: 1,
                col_advance: 0,
            }],
            weight_off_step: 0,
            body: vec![
                PrimOp::MatMul(MatMul {
                    a: 0,
                    b: 0,
                    c: 1,
                    m: 1,
                    n: 1,
                    k: 1,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: Precision::Int8,
                    zero_acc: false,
                }),
                PrimOp::Vec(VecOp {
                    kind: VecKind::ScaleShift,
                    in1: 1,
                    in2: NO_TENSOR,
                    out: 0,
                    m: 1,
                    n: 1,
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
            ],
        };
        let p = Program::single("acc", 7, tensors, vec![body], 0, 0);
        let got = run_seeded(&p, &cfg()).expect("runs");
        // Each row becomes SS(Σ_{t <= r} x_t²) — the running sum of the
        // squares, quantized after every addition (the reads happen before
        // the write-back of the same row, so the draws are the operands).
        let x = input_draws(&p, 3, 1);
        let mut acc = 0i64;
        let mut want = Vec::new();
        for v in &x {
            acc += i64::from(*v) * i64::from(*v);
            want.push(fp::scale_shift(acc as i32, 8, 0, 8));
        }
        assert_eq!(got, want);
    }

    /// The resident accumulator's exclusion is per-level (plan Phase 5a):
    /// an outer level's `c_reset` never sees the nested body's matmuls, and
    /// the inner level's reset excludes `zero_acc == false` — the
    /// accumulator carries across every outer·inner visit. The expected
    /// values mirror the visit order explicitly (the outer level has no
    /// streams, so the stream rows revisit under it and the written-back
    /// sums feed the later reads).
    #[test]
    fn golden_zero_acc_resident_across_nested_levels() {
        let tensors = vec![
            Tensor::new(0, "x", 2, 1, 8, Domain::A8),
            Tensor::new(1, "acc", 1, 1, 32, Domain::C),
        ];
        let inner = PrimOp::Loop {
            count: 2,
            streams: vec![StreamSpec {
                tensor: 0,
                row_advance: 1,
                col_advance: 0,
            }],
            weight_off_step: 0,
            body: vec![
                PrimOp::MatMul(MatMul {
                    a: 0,
                    b: 0,
                    c: 1,
                    m: 1,
                    n: 1,
                    k: 1,
                    a_off: 0,
                    b_off: 0,
                    c_off: 0,
                    weight: Precision::Int8,
                    zero_acc: false,
                }),
                PrimOp::Vec(VecOp {
                    kind: VecKind::ScaleShift,
                    in1: 1,
                    in2: NO_TENSOR,
                    out: 0,
                    m: 1,
                    n: 1,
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
            ],
        };
        let outer = PrimOp::Loop {
            count: 2,
            streams: vec![],
            weight_off_step: 0,
            body: vec![inner],
        };
        let p = Program::single("nested-acc", 7, tensors, vec![outer], 0, 0);
        let got = run_seeded(&p, &cfg()).expect("runs");
        // Visit order: outer h, then the stream rows in order (the outer
        // has no streams: the inherited base is 0, so the rows revisit
        // under it). The accumulator never resets; each visit adds the
        // current row's square and writes the running sum back into it.
        let mut x = input_draws(&p, 2, 1);
        let mut acc = 0i64;
        for _h in 0..2 {
            for v in x.iter_mut() {
                acc += i64::from(*v) * i64::from(*v);
                *v = fp::scale_shift(acc as i32, 8, 0, 8);
            }
        }
        assert_eq!(got, x);
    }

    /// A head loop stepping `weight_off_step` over a weight tensor's head
    /// blocks (the GDN in-loop pass A/B shape, plan Phase 5b): the head
    /// loop streams `x` (row_advance 4 -> frame step 32) and its body
    /// matmul reads the (16 x 2) weight `w` in (8 x 2) row blocks at
    /// `b_off + t·8`. The plan pitches the blocks to the frame step (32 >
    /// the natural 16); [`fill_ext`] stages block `t` from chunk `t` of
    /// the matmul's draw stream; the golden's W-domain body read resolves
    /// exactly those bytes. The expected values pin per-head blocks (a
    /// single shared block would fail the second head) and the pitch
    /// (block 1 at the padded base).
    #[test]
    fn golden_head_loop_w_domain_stepping() {
        let tensors = vec![
            Tensor::new(0, "x", 5, 8, 8, Domain::A8),
            Tensor::new(1, "w", 16, 2, 8, Domain::W),
            Tensor::new(2, "acc", 1, 2, 32, Domain::C),
        ];
        let body = vec![
            PrimOp::MatMul(MatMul {
                a: 0,
                b: 1,
                c: 2,
                m: 1,
                n: 2,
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
                out: 0,
                m: 1,
                n: 2,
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
        ];
        let loop_op = PrimOp::Loop {
            count: 2,
            streams: vec![StreamSpec {
                tensor: 0,
                row_advance: 4,
                col_advance: 0,
            }],
            weight_off_step: 8,
            body,
        };
        let p = Program::single("wstep-e2e", 7, tensors, vec![loop_op], 0, 0);

        // The draw convention: the matmul (flattened index 1) stands for
        // 2 blocks; block t = chunk t of its draw stream (count 1 would
        // reproduce weight_draw exactly).
        let blocks = weight_draw_blocks(&p, 1, 8, 2, 2, Precision::Int8);
        assert_eq!(blocks[0], weight_draw(&p, 1, 8, 2, Precision::Int8));

        // The staged image: block t packed at the pitched base, the pad
        // gap between the natural block size and the pitch zero.
        let plan = crate::plan::build_plan(&p, &cfg()).expect("plans");
        let mut ext = vec![0u8; crate::bundle::ext_len(&plan)];
        fill_ext(&mut ext, &p, &plan).expect("fills");
        let w = plan.region(1).expect("w region");
        assert_eq!(
            w.layout,
            crate::plan::RegionLayout::HeadSliced {
                heads: 2,
                block_rows: 8,
                block_cols: 2,
                off_step: 8,
                pitch: 32,
            },
            "{:?}",
            w.layout
        );
        for (t, block) in blocks.iter().enumerate() {
            let base = w.block_addr(8 * t as u32) as usize;
            for r in 0..8usize {
                for c in 0..2usize {
                    assert_eq!(
                        ext[base + r * 2 + c],
                        block[r * 2 + c] as u8,
                        "block {t} row {r} col {c}"
                    );
                }
            }
        }
        let b0 = w.block_addr(0) as usize;
        assert!(
            ext[b0 + 16..b0 + 32].iter().all(|&b| b == 0),
            "the pitch's pad gap stays zero"
        );

        // The run: head t reads stream row 4t and weight block t; the
        // quantized result writes back into the stream row. Rows 1..4
        // (never streamed) keep their input draws.
        let got = run_seeded(&p, &cfg()).expect("runs");
        let x_in = input_draws(&p, 5, 8);
        let mut want = x_in.clone();
        for (t, block) in blocks.iter().enumerate() {
            let row = 4 * t;
            for c in 0..2usize {
                let acc = (0..8)
                    .map(|j| i64::from(x_in[row * 8 + j]) * i64::from(block[j * 2 + c]))
                    .sum::<i64>() as i32;
                want[row * 8 + c] = fp::scale_shift(acc, 8, 0, 8);
            }
        }
        assert_eq!(got, want);
    }

    /// RoPE head loop (plan Phase 3b): a depth-1 loop over the heads of
    /// one (m, d) A8 tensor — a column stream (`col_advance = d_h`): at
    /// iteration t the body's RoPE view is the (m, d_h) column block at
    /// column t·d_h, rotated in place (pos = row + pos_offset = r). Each
    /// head's block is rotated exactly once — a column-step slip (the
    /// per-iteration column offset in the view or the write-back) would
    /// rotate the wrong columns or rotate a block twice.
    #[test]
    fn rope_head_loop_rotates_each_column_block() {
        let tensors = vec![Tensor::new(0, "x", 4, 4, 8, Domain::A8)];
        let rope = PrimOp::Loop {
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
                off2: 2, // rope_dim: full for d_h = 2
                off_out: 0,
                shift: 0,
                in1_bits: 8,
                in2_bits: 8,
                out_bits: 8,
                pos: 0,
                kv_mask: false,
            })],
        };
        let p = Program::single("rope-loop", 7, tensors, vec![rope], 0, 0);
        let got = run_seeded(&p, &cfg()).expect("runs");
        // Each head h's (4 x 2) block: rope_row at position r.
        let x = input_draws(&p, 4, 4);
        let mut want = x.clone();
        for h in 0..2u32 {
            for r in 0..4u32 {
                let row: Vec<i32> = (0..2)
                    .map(|j| x[r as usize * 4 + h as usize * 2 + j as usize])
                    .collect();
                let y = fp::rope_row(&row, r, 2, 2, p.rope_freq_base);
                for j in 0..2usize {
                    want[r as usize * 4 + h as usize * 2 + j] = y[j];
                }
            }
        }
        assert_eq!(got, want);
    }

    /// A persistent (cached KV/state) tensor the run has not produced
    /// reads its staged off-chip region — the cache contents the previous
    /// step stored (doc §5.2).
    #[test]
    fn persistent_tensor_reads_staged_cache() {
        use crate::program::{MatMul, Tensor};
        let tensors = vec![
            Tensor::new(0, "x", 2, 2, 8, Domain::A8),
            Tensor::new(1, "kv", 2, 2, 8, Domain::A8).with_persistent(),
            Tensor::new(2, "w", 2, 2, 8, Domain::W),
            Tensor::new(3, "y", 2, 2, 32, Domain::C),
        ];
        let ops = vec![PrimOp::MatMul(MatMul {
            a: 1,
            b: 2,
            c: 3,
            m: 2,
            n: 2,
            k: 2,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight: Precision::Int8,
            zero_acc: true,
        })];
        let p = Program::single("persist", 7, tensors, ops, 0, 3);
        let plan = crate::plan::build_plan(&p, &cfg()).expect("plans");
        let mut ext = vec![0u8; crate::bundle::ext_len(&plan)];
        fill_ext(&mut ext, &p, &plan).expect("fills");
        // Stage known cache bytes at the persistent region (beat-padded
        // row pitch — address it like the plan does).
        let cache = [1i32, -2, 3, 4];
        let region = plan.region(1).expect("kv region");
        for r in 0..2u32 {
            for c in 0..2u32 {
                let off =
                    region.ext_addr as usize + r as usize * region.stride as usize + c as usize;
                ext[off] = cache[r as usize * 2 + c as usize] as i8 as u8;
            }
        }
        let w = weight_draw(&p, 0, 2, 2, Precision::Int8);
        let got = run(&p, &plan, &mut ext, 0).expect("runs");
        assert_eq!(got, naive_mm(&cache, 2, &w, 2, 2, 2));
    }

    /// A persistent tensor the run PRODUCES takes the in-memory value: a
    /// later read never re-reads the (poisoned) ext region.
    #[test]
    fn persistent_produced_in_run_wins_over_ext() {
        use crate::program::{MatMul, Tensor};
        let tensors = vec![
            Tensor::new(0, "x", 2, 2, 8, Domain::A8),
            Tensor::new(1, "kv", 2, 2, 8, Domain::A8).with_persistent(),
            Tensor::new(2, "w0", 2, 2, 8, Domain::W),
            Tensor::new(3, "w1", 2, 2, 8, Domain::W),
            Tensor::new(4, "y", 2, 2, 32, Domain::C),
        ];
        let ops = vec![
            PrimOp::MatMul(MatMul {
                a: 0,
                b: 2,
                c: 1,
                m: 2,
                n: 2,
                k: 2,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight: Precision::Int8,
                zero_acc: true,
            }),
            PrimOp::MatMul(MatMul {
                a: 1,
                b: 3,
                c: 4,
                m: 2,
                n: 2,
                k: 2,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight: Precision::Int8,
                zero_acc: true,
            }),
        ];
        let p = Program::single("persist2", 7, tensors, ops, 0, 4);
        let plan = crate::plan::build_plan(&p, &cfg()).expect("plans");
        let mut ext = vec![0u8; crate::bundle::ext_len(&plan)];
        fill_ext(&mut ext, &p, &plan).expect("fills");
        // Poison the cache region: reading it instead of the produced
        // value would change the output.
        let region = plan.region(1).expect("kv region");
        let end = (region.ext_addr + region.size()) as usize;
        for b in ext.iter_mut().take(end).skip(region.ext_addr as usize) {
            *b = 9;
        }
        let x = input_draws(&p, 2, 2);
        let c1 = naive_mm(&x, 2, &weight_draw(&p, 0, 2, 2, Precision::Int8), 2, 2, 2);
        let got = run(&p, &plan, &mut ext, 0).expect("runs");
        let want = naive_mm(&c1, 2, &weight_draw(&p, 1, 2, 2, Precision::Int8), 2, 2, 2);
        assert_eq!(got, want);
    }

    /// RoPE's runtime `pos_offset` is additive with the compile-time
    /// `VecOp::pos`: the pipe computes `(row + pos + pos_offset) mod
    /// 2^16`, so moving the offset between the two changes nothing.
    #[test]
    fn rope_pos_offset_is_additive() {
        use crate::program::Tensor;
        let rope_program = |pos: u32| {
            let tensors = vec![
                Tensor::new(0, "x", 4, 4, 8, Domain::A8),
                Tensor::new(1, "y", 4, 4, 8, Domain::A8),
            ];
            let ops = vec![PrimOp::Vec(VecOp {
                kind: VecKind::RoPE,
                in1: 0,
                in2: crate::program::NO_TENSOR,
                out: 0, // in place
                m: 4,
                n: 4,
                off1: 0,
                off2: 4, // rope_dim: full
                off_out: 0,
                shift: 0,
                in1_bits: 8,
                in2_bits: 0,
                out_bits: 8,
                pos,
                kv_mask: false,
            })];
            Program::single("rope", 7, tensors, ops, 0, 0)
        };
        let p_a = rope_program(2);
        let p_b = rope_program(5);
        let p_c = rope_program(0);
        let plan = crate::plan::build_plan(&p_a, &cfg()).expect("plans");
        let mut ext = vec![0u8; crate::bundle::ext_len(&plan)];
        fill_ext(&mut ext, &p_a, &plan).expect("fills");
        let got_a = run(&p_a, &plan, &mut ext, 3).expect("runs (pos=2, po=3)");
        let got_b = run(&p_b, &plan, &mut ext, 0).expect("runs (pos=5, po=0)");
        let got_c = run(&p_c, &plan, &mut ext, 5).expect("runs (pos=0, po=5)");
        assert_eq!(got_a, got_b);
        assert_eq!(got_a, got_c);
        // And the values are the row-wise rope at position r + 5.
        let x = input_draws(&p_a, 4, 4);
        let mut want = Vec::new();
        for r in 0..4u32 {
            let row: Vec<i32> = (0..4).map(|j| x[r as usize * 4 + j as usize]).collect();
            want.extend(fp::rope_row(&row, r + 5, 4, 4, p_a.rope_freq_base));
        }
        assert_eq!(got_a, want);
    }

    /// A two-subroutine cached program: sub 0 quantizes K and CacheWrites
    /// it into the persistent cache; sub 1 matmuls the cache into the
    /// output. The run writes the produced persistent tensor back to its
    /// region, and the next subroutine's run reads it from there.
    #[test]
    fn cache_write_merge_and_writeback() {
        use crate::program::{CacheWrite, Subroutine, Tensor};
        let mut k_cache = Tensor::new(4, "k_cache", 8, 8, 8, Domain::A8);
        k_cache.persistent = true;
        let tensors = vec![
            Tensor::new(0, "x", 8, 8, 8, Domain::A8),
            Tensor::new(1, "w", 8, 8, 8, Domain::W),
            Tensor::new(2, "s", 8, 8, 32, Domain::C),
            Tensor::new(3, "k8", 8, 8, 8, Domain::A8),
            k_cache,
            Tensor::new(5, "w2", 8, 8, 8, Domain::W),
            Tensor::new(6, "y", 8, 8, 32, Domain::C),
        ];
        let prefill_ops = vec![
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
                in2: crate::program::NO_TENSOR,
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
        let decode_ops = vec![PrimOp::MatMul(MatMul {
            a: 4,
            b: 5,
            c: 6,
            m: 8,
            n: 8,
            k: 8,
            a_off: 0,
            b_off: 0,
            c_off: 0,
            weight: Precision::Int8,
            zero_acc: true,
        })];
        let p = Program {
            model: "cw2".into(),
            seed: 7,
            rope_freq_base: fp::ROPE_THETA_BASE,
            tensors,
            subroutines: vec![
                Subroutine {
                    name: "prefill".into(),
                    ops: prefill_ops,
                    input: 0,
                    output: 3,
                },
                Subroutine {
                    name: "decode".into(),
                    ops: decode_ops,
                    input: 0,
                    output: 6,
                },
            ],
        };
        let plan = crate::plan::build_plan(&p, &cfg()).expect("plans");
        let mut ext = vec![0u8; crate::bundle::ext_len(&plan)];
        fill_ext(&mut ext, &p, &plan).expect("fills");

        // Sub 0: the CacheWrite's dst view starts unproduced (zero region),
        // merges k8's 8 rows at pos_offset 0, and the write-back lands them
        // in the cache region.
        let k8 = run_sub(&p, &plan, &mut ext, 0, 0).expect("prefill runs");
        let region = plan.region(4).expect("cache region");
        for r in 0..8u32 {
            for c in 0..8u32 {
                let off =
                    region.ext_addr as usize + r as usize * region.stride as usize + c as usize;
                assert_eq!(
                    ext[off],
                    k8[r as usize * 8 + c as usize] as i8 as u8,
                    "cache region [{r},{c}]"
                );
            }
        }

        // Sub 1 at pos_offset 3: the matmul reads the persistent cache
        // (unproduced in this run) from the staged region.
        let y = run_sub(&p, &plan, &mut ext, 1, 3).expect("decode runs");
        // The decode matmul is the flattened op 3 (sub 0 has 3 ops).
        let w2 = weight_draw(&p, 3, 8, 8, Precision::Int8);
        assert_eq!(y, naive_mm(&k8, 8, &w2, 8, 8, 8));
    }

    /// The KV mask: a `kv_mask` Softmax forces columns
    /// `j >= pos_offset + m` to i32::MIN before the row softmax, so the
    /// unpopulated cache tail drops out (EXP_LUT[255] = 0: its weight is
    /// exactly 0 and the other columns are untouched).
    #[test]
    fn kv_mask_drops_unpopulated_cache_tail() {
        use crate::program::Tensor;
        let tensors = vec![
            Tensor::new(0, "x", 1, 4, 8, Domain::A8),
            Tensor::new(1, "w", 4, 4, 8, Domain::W),
            Tensor::new(2, "s", 1, 4, 32, Domain::C),
            Tensor::new(3, "p8", 1, 4, 8, Domain::A8),
        ];
        let ops = vec![
            PrimOp::MatMul(MatMul {
                a: 0,
                b: 1,
                c: 2,
                m: 1,
                n: 4,
                k: 4,
                a_off: 0,
                b_off: 0,
                c_off: 0,
                weight: Precision::Int8,
                zero_acc: true,
            }),
            PrimOp::Vec(VecOp {
                kind: VecKind::Softmax,
                in1: 2,
                in2: crate::program::NO_TENSOR,
                out: 3,
                m: 1,
                n: 4,
                off1: 0,
                off2: 0,
                off_out: 0,
                shift: 4,
                in1_bits: 32,
                in2_bits: 0,
                out_bits: 8,
                pos: 0,
                kv_mask: true,
            }),
        ];
        let p = Program::single("mask", 7, tensors, ops, 0, 3);
        let plan = crate::plan::build_plan(&p, &cfg()).expect("plans");
        let mut ext = vec![0u8; crate::bundle::ext_len(&plan)];
        fill_ext(&mut ext, &p, &plan).expect("fills");

        // pos_offset 1, m 1 -> bound 2: columns 2, 3 are masked.
        let got = run(&p, &plan, &mut ext, 1).expect("runs");
        let x = input_values(&p).expect("input draws");
        let w = weight_draw(&p, 0, 4, 4, Precision::Int8);
        let s = naive_mm(&x, 4, &w, 1, 4, 4);
        let mut row = s.clone();
        row[2] = i32::MIN;
        row[3] = i32::MIN;
        let want = fp::softmax_row(&row, 4);
        assert_eq!(got, want);
        // The masked columns carry exactly 0 weight ...
        assert_eq!(got[2], 0);
        assert_eq!(got[3], 0);
        // ... and the mask changed the row vs the unmasked softmax.
        let unmasked = fp::softmax_row(&s, 4);
        assert_ne!(got, unmasked, "the mask must bite");
    }
}
