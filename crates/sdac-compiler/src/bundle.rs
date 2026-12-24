//! `.sdac-bin` — the compiled model bundle (doc §5.4): a single
//! self-contained artifact with everything a run needs — the resolved
//! [`HwConfig`], the [`ModelGraph`], the off-chip [`TensorPlan`], the uop
//! stream, the input embeddings, and the staged off-chip image.
//!
//! # Container layout (little-endian, hand-rolled)
//!
//! ```text
//! magic      7 bytes: "SDACBIN"
//! version    u32 = 1
//! count      u32: the section count
//! sections   count x (kind u32 | byte_len u64 | payload)
//! ```
//!
//! | kind | section       | payload                                            |
//! |------|---------------|----------------------------------------------------|
//! | 1    | `hw_config`   | JSON (`HwConfig`)                                  |
//! | 2    | `model_graph` | JSON (`ModelGraph`)                                |
//! | 3    | `tensor_plan` | JSON (`TensorPlan`)                                |
//! | 4    | `uops`        | u32 count + `count * UOP_WORDS` LE u32 words       |
//! | 5    | `embeddings`  | the input tensor values, `rows * cols` i8 bytes    |
//! | 6    | `weights`     | the staged off-chip image (`ext_len` bytes)        |
//!
//! The `weights` payload is exactly what [`crate::golden::fill_ext`]
//! writes (the input draws + the `weight_draw` blocks, packed at each
//! layer's weight precision) — the image is the authoritative weight
//! source for a run, and the golden reads it back
//! ([`crate::golden::run`]). [`Bundle::compile_gguf`] stages a GGUF
//! model's requantized tensors into the same image (the container format
//! is unchanged; tensors absent from the GGUF keep their seeded draws).
//! Unknown section kinds are skipped on load (forward compatibility).
//!
//! # Load-time checks
//!
//! The [`Program`] is **not** stored: it is a pure function of the graph
//! ([`crate::lowering::lower`]), so the loader recomputes it and verifies
//! the stored plan against `build_plan(program, cfg)` (catching
//! version/semantic drift), re-decodes and verifies the uop stream
//! (`Schedule::verify`), and bounds-checks every section against the
//! recomputed shapes.

use std::path::Path;

use anyhow::{Result, bail, ensure};
use sdac_ir::gguf::{GgufFile, requantize};
use sdac_ir::microcode::{MicroOp, UOP_WORDS};
use sdac_ir::model::LayerSpec;
use sdac_ir::{HwConfig, ModelGraph, Precision, pack_weights};

use crate::golden::{fill_ext, input_values};
use crate::plan::{RegionLayout, TensorPlan, build_plan, weight_consumers, weight_precisions};
use crate::program::{Domain, Program};
use crate::scheduler::{Schedule, ScheduledSubroutine, est_cycles};

/// The bundle magic: the ASCII bytes `SDACBIN`.
pub const BUNDLE_MAGIC: [u8; 7] = *b"SDACBIN";
/// The only supported bundle version.
pub const BUNDLE_VERSION: u32 = 2;

/// What [`Bundle::compile_gguf`] staged from the GGUF file.
#[derive(Debug, Clone, Default)]
pub struct GgufStageReport {
    /// The weight tensors staged from the GGUF.
    pub staged: usize,
    /// The total weight tensors in the program.
    pub total: usize,
    /// The names of the weight tensors that kept their seeded
    /// `weight_draw` blocks (absent from the GGUF), in tensor-id order.
    pub fallbacks: Vec<String>,
}

// Section kinds (u32 tags in the container).
const SEC_HW_CONFIG: u32 = 1;
const SEC_MODEL_GRAPH: u32 = 2;
const SEC_TENSOR_PLAN: u32 = 3;
const SEC_UOPS: u32 = 4;
const SEC_EMBEDDINGS: u32 = 5;
const SEC_WEIGHTS: u32 = 6;
const SEC_SUBROUTINES: u32 = 7;

/// The off-chip image length for a plan: `total_bytes` rounded up to a
/// 64-byte beat (the widest bus's beat granularity — the harness `ext`
/// size every run stages into).
pub fn ext_len(plan: &TensorPlan) -> usize {
    ((plan.total_bytes as usize) + 63) & !63
}

/// A compiled model artifact: everything a run needs, in one file.
///
/// [`Bundle::build`] snapshots the staged off-chip image from the golden
/// staging (the `.toml` path: input draws + `weight_draw` blocks); the
/// image is the authoritative weight source for a loaded bundle, so a
/// GGUF-extracted bundle can stage requantized weights into it instead.
#[derive(Debug, Clone)]
pub struct Bundle {
    /// The resolved microarchitecture the bundle was compiled for.
    pub cfg: HwConfig,
    /// The model graph (provenance; the `Program` is recomputed from it).
    pub graph: ModelGraph,
    /// The lowered program (recomputed from [`Bundle::graph`] on load).
    pub program: Program,
    /// The off-chip tensor plan (region addresses).
    pub plan: TensorPlan,
    /// The boot-loadable uop stream (`[boot, ...subroutines]`, see
    /// [`ScheduledSubroutine`]).
    pub uops: Vec<MicroOp>,
    /// The subroutine table: `boot` + each `Program` subroutine, contiguous
    /// over `uops` (the harness enters each with `start_at(start_pc, ...)`).
    pub subroutines: Vec<ScheduledSubroutine>,
    /// The input tensor values (`rows * cols` i8 bytes, row-major) — the
    /// token embeddings a `serve` run feeds the model.
    pub embeddings: Vec<u8>,
    /// The staged off-chip image (`ext_len(&plan)` bytes): what the
    /// harness `ext` holds at start (input + weight regions staged,
    /// A/CSlot scratch zero).
    pub ext_image: Vec<u8>,
}

impl Bundle {
    /// The one-call path (the CLI `compile` flow): lower -> plan ->
    /// schedule -> bundle.
    pub fn compile(cfg: &HwConfig, graph: &ModelGraph) -> Result<Bundle> {
        let program = crate::lowering::lower_dispatch(graph, cfg)?;
        let (plan, sched) = crate::Compiler::schedule(&program, cfg)?;
        Bundle::build(cfg, graph, &program, &plan, &sched)
    }

    /// Compile with GGUF weight staging: [`Bundle::compile`] as usual (the
    /// image starts as the seeded `fill_ext` staging), then overwrite the
    /// mapped weight regions with the GGUF's requantized tensors
    /// ([`stage_gguf_weights`]). Tensors absent from the GGUF keep their
    /// seeded draws. Returns the bundle and what was staged.
    pub fn compile_gguf(
        cfg: &HwConfig,
        graph: &ModelGraph,
        gguf: &GgufFile,
    ) -> Result<(Bundle, GgufStageReport)> {
        let mut bundle = Bundle::compile(cfg, graph)?;
        let report = stage_gguf_weights(&mut bundle, gguf)?;
        Ok((bundle, report))
    }

    /// Bundle compiled artifacts: verifies the config/graph/plan/uops,
    /// snapshots the embeddings, and stages the off-chip image exactly as
    /// [`fill_ext`] writes it.
    pub fn build(
        cfg: &HwConfig,
        graph: &ModelGraph,
        program: &Program,
        plan: &TensorPlan,
        sched: &Schedule,
    ) -> Result<Bundle> {
        cfg.validate()?;
        graph.validate()?;
        // The stored plan must be the plan the compiler derives (the
        // load-time drift guard runs the same check).
        let derived = build_plan(program, cfg)?;
        ensure!(
            derived == *plan,
            "the plan does not match build_plan(program, cfg)"
        );
        // Verify the schedule (uop round-trip + subroutine table) before
        // bundling it.
        sched.verify(cfg)?;

        let embeddings = input_values(program)?
            .into_iter()
            .map(|v| v as i8 as u8)
            .collect();
        let mut ext_image = vec![0u8; ext_len(plan)];
        fill_ext(&mut ext_image, program, plan)?;

        Ok(Bundle {
            cfg: cfg.clone(),
            graph: graph.clone(),
            program: program.clone(),
            plan: plan.clone(),
            uops: sched.uops.clone(),
            subroutines: sched.subroutines.clone(),
            embeddings,
            ext_image,
        })
    }

    /// Serialize to `.sdac-bin` bytes.
    pub fn to_bytes(&self) -> Result<Vec<u8>> {
        let mut sections: Vec<(u32, Vec<u8>)> = Vec::with_capacity(6);
        sections.push((
            SEC_HW_CONFIG,
            serde_json::to_vec(&self.cfg).map_err(|e| anyhow::anyhow!("hw_config: {e}"))?,
        ));
        sections.push((
            SEC_MODEL_GRAPH,
            serde_json::to_vec(&self.graph).map_err(|e| anyhow::anyhow!("model_graph: {e}"))?,
        ));
        sections.push((
            SEC_TENSOR_PLAN,
            serde_json::to_vec(&self.plan).map_err(|e| anyhow::anyhow!("tensor_plan: {e}"))?,
        ));
        // The uop stream: a u32 count + the LE 32-bit words.
        let mut uops = Vec::with_capacity(self.uops.len() * UOP_WORDS * 4 + 4);
        uops.extend_from_slice(&(self.uops.len() as u32).to_le_bytes());
        for op in &self.uops {
            for w in op.to_words() {
                uops.extend_from_slice(&w.to_le_bytes());
            }
        }
        sections.push((SEC_UOPS, uops));
        sections.push((SEC_EMBEDDINGS, self.embeddings.clone()));
        sections.push((
            SEC_SUBROUTINES,
            serde_json::to_vec(&self.subroutines)
                .map_err(|e| anyhow::anyhow!("subroutines: {e}"))?,
        ));
        sections.push((SEC_WEIGHTS, self.ext_image.clone()));

        let mut out = Vec::new();
        out.extend_from_slice(&BUNDLE_MAGIC);
        out.extend_from_slice(&BUNDLE_VERSION.to_le_bytes());
        out.extend_from_slice(&(sections.len() as u32).to_le_bytes());
        for (kind, payload) in &sections {
            out.extend_from_slice(&kind.to_le_bytes());
            out.extend_from_slice(&(payload.len() as u64).to_le_bytes());
            out.extend_from_slice(payload);
        }
        Ok(out)
    }

    /// Parse a `.sdac-bin` blob: every section is bounds-checked, the
    /// `Program` is recomputed from the stored graph, and the stored plan
    /// and uop stream are verified against it.
    pub fn from_bytes(bytes: &[u8]) -> Result<Bundle> {
        let mut r = Reader::new(bytes);
        let mut magic = [0u8; 7];
        magic.copy_from_slice(r.take(7)?);
        ensure!(
            magic == BUNDLE_MAGIC,
            "not a .sdac-bin bundle (bad magic {magic:?})"
        );
        let version = r.u32()?;
        ensure!(
            version == BUNDLE_VERSION,
            "unsupported bundle version {version} (only v{BUNDLE_VERSION} is supported)"
        );
        let count = r.u32()?;
        ensure!(
            (count as usize) <= bytes.len(),
            "implausible bundle section count {count} (file {} bytes)",
            bytes.len()
        );

        let mut hw_config: Option<&[u8]> = None;
        let mut model_graph: Option<&[u8]> = None;
        let mut tensor_plan: Option<&[u8]> = None;
        let mut uops_blob: Option<&[u8]> = None;
        let mut embeddings: Option<&[u8]> = None;
        let mut weights: Option<&[u8]> = None;
        let mut subroutines_blob: Option<&[u8]> = None;
        for _ in 0..count {
            let kind = r.u32()?;
            let len = r.u64()?;
            let payload = r.take(len as usize)?;
            let slot = match kind {
                SEC_HW_CONFIG => &mut hw_config,
                SEC_MODEL_GRAPH => &mut model_graph,
                SEC_TENSOR_PLAN => &mut tensor_plan,
                SEC_UOPS => &mut uops_blob,
                SEC_EMBEDDINGS => &mut embeddings,
                SEC_WEIGHTS => &mut weights,
                SEC_SUBROUTINES => &mut subroutines_blob,
                // Unknown section: skip (forward compatibility).
                _ => continue,
            };
            ensure!(slot.is_none(), "duplicate bundle section {kind}");
            *slot = Some(payload);
        }

        let cfg: HwConfig = serde_json::from_slice(
            hw_config.ok_or_else(|| anyhow::anyhow!("bundle has no hw_config section"))?,
        )
        .map_err(|e| anyhow::anyhow!("hw_config section: {e}"))?;
        cfg.validate()?;
        let graph: ModelGraph = serde_json::from_slice(
            model_graph.ok_or_else(|| anyhow::anyhow!("bundle has no model_graph section"))?,
        )
        .map_err(|e| anyhow::anyhow!("model_graph section: {e}"))?;
        graph.validate()?;
        let plan: TensorPlan = serde_json::from_slice(
            tensor_plan.ok_or_else(|| anyhow::anyhow!("bundle has no tensor_plan section"))?,
        )
        .map_err(|e| anyhow::anyhow!("tensor_plan section: {e}"))?;

        // Recompute the Program from the graph (the lowering is a pure
        // function, dispatched on the graph's max_seq_len) and verify the
        // stored plan against it.
        let program = crate::lowering::lower_dispatch(&graph, &cfg)?;
        let derived = build_plan(&program, &cfg)?;
        ensure!(
            derived == plan,
            "bundle plan does not match the recomputed program (config/version drift?)"
        );

        // The uop stream: count + LE words, re-decoded and verified.
        let ub = uops_blob.ok_or_else(|| anyhow::anyhow!("bundle has no uops section"))?;
        let mut ur = Reader::new(ub);
        let n = ur.u32()?;
        ensure!(
            (n as usize)
                .checked_mul(UOP_WORDS)
                .and_then(|w| w.checked_mul(4))
                .is_some_and(|bytes| bytes <= ub.len() - 4),
            "uops section: {n} uops do not fit in {} bytes",
            ub.len()
        );
        let mut uops = Vec::with_capacity(n as usize);
        for _ in 0..n {
            let mut words = [0u32; UOP_WORDS];
            for w in words.iter_mut() {
                *w = ur.u32()?;
            }
            uops.push(MicroOp::from_words(words)?);
        }
        // The subroutine table: boot + each Program subroutine, contiguous
        // over the uop stream (the harness enters each with start_at).
        let subroutines: Vec<ScheduledSubroutine> = serde_json::from_slice(
            subroutines_blob.ok_or_else(|| anyhow::anyhow!("bundle has no subroutines section"))?,
        )
        .map_err(|e| anyhow::anyhow!("subroutines section: {e}"))?;
        Schedule {
            uops: uops.clone(),
            est_cycles: est_cycles(&uops, &cfg),
            subroutines: subroutines.clone(),
        }
        .verify(&cfg)?;

        // The embeddings: the recomputed input tensor's values.
        let in_t = program.tensor(program.input())?;
        let emb = embeddings.ok_or_else(|| anyhow::anyhow!("bundle has no embeddings section"))?;
        ensure!(
            emb.len() == (in_t.rows * in_t.cols) as usize,
            "embeddings section has {} bytes, expected {} (the input tensor's {}x{})",
            emb.len(),
            (in_t.rows * in_t.cols) as usize,
            in_t.rows,
            in_t.cols
        );

        // The staged off-chip image.
        let img = weights.ok_or_else(|| anyhow::anyhow!("bundle has no weights section"))?;
        ensure!(
            img.len() == ext_len(&plan),
            "weights section has {} bytes, expected {} (the plan's {}-byte image)",
            img.len(),
            ext_len(&plan),
            plan.total_bytes
        );

        Ok(Bundle {
            cfg,
            graph,
            program,
            plan,
            uops,
            subroutines,
            embeddings: emb.to_vec(),
            ext_image: img.to_vec(),
        })
    }

    /// Write the bundle to `path`.
    pub fn to_file(&self, path: impl AsRef<Path>) -> Result<()> {
        let path = path.as_ref();
        let bytes = self.to_bytes()?;
        std::fs::write(path, bytes).map_err(|e| anyhow::anyhow!("writing {}: {e}", path.display()))
    }

    /// Read a bundle from `path`.
    pub fn from_file(path: impl AsRef<Path>) -> Result<Bundle> {
        let path = path.as_ref();
        let bytes =
            std::fs::read(path).map_err(|e| anyhow::anyhow!("reading {}: {e}", path.display()))?;
        Self::from_bytes(&bytes).map_err(|e| anyhow::anyhow!("parsing {}: {e}", path.display()))
    }
}

// ---------------------------------------------------------------------------
// GGUF weight staging (doc §5.4)
// ---------------------------------------------------------------------------

/// Where a program weight tensor's weights come from in the GGUF.
enum GgufSource {
    /// A standalone tensor whose `dims` must equal `[rows, cols]` — the
    /// GGUF stores projection weights as `[in_features, out_features]`
    /// with `in_features` fastest (the llama.cpp convention), so the
    /// staging path transposes them into the program orientation.
    Plain(String),
    /// A part of a merged QKV tensor (`dims = [d, d + 2*kv_d]`), split
    /// along the output dimension: part 0 = Q (columns `[0, d)`),
    /// 1 = K (`[d, d + kv_d)`), 2 = V (`[d + kv_d, d + 2*kv_d)`).
    QkvPart {
        name: String,
        part: u8,
        /// The residual width `d` (the Q part's out width).
        d: u32,
        /// The KV width `kv_d = kv_heads * d_head`.
        kv_d: u32,
    },
    /// A 1-D vector weight — an RMSNorm's learned per-channel scale. The GGUF
    /// stores it as `[n]` (the norm-weight convention; the `[1, n]` / `[n, 1]`
    /// spellings are accepted too), staged into the `1 x n` program tensor
    /// as-is: a single row needs no transpose, and the values stay in channel
    /// order for every accepted shape.
    Vec { name: String },
}

/// One program weight tensor and the GGUF sources to try, in priority
/// order (the first present in the file wins).
struct StageSpec {
    /// The program weight tensor's id.
    tensor: u32,
    /// The candidate GGUF sources.
    candidates: Vec<GgufSource>,
}

/// The requantized weights of one program weight tensor, in the program
/// orientation: `rows x cols` row-major (`rows` = k = in_features,
/// `cols` = n = out_features).
struct GgufWeights {
    /// The GGUF tensor the values came from (error messages).
    source: String,
    rows: u32,
    cols: u32,
    /// Row-major `rows * cols` values, requantized into the tensor's
    /// weight precision (per-tensor absmax).
    vals: Vec<i32>,
}

/// Map the graph's weight layers onto GGUF tensor names (graph order):
/// each FusedAttention/GatedDeltaNet layer's `wq/wk/wv/wo{li}` <- the
/// block's `attn_{q,k,v,output}.weight` (with the merged `attn_qkv.weight`
/// and `attn_out.weight` fallbacks); each Relu2FFN's `wu{li}` <-
/// `ffn_up.weight` (fallback `ffn_gate.weight`) and `wd{li}` <-
/// `ffn_down.weight`; each SwiGLU's `wg{li}` <- `ffn_gate.weight` and
/// `wu{li}` <- `ffn_up.weight`; each BitNetFFN's `wg/wu/wd{li}` <-
/// `ffn_{gate,up,down}.weight` (plus `ws{li}` <- `ffn_sub_norm.weight`
/// when the layer carries the sub-norm); each RmsNormW's `wn{li}` <- the
/// preceding layer's block norm (`attn_norm.weight` before an attention,
/// `ffn_norm.weight` before an FFN). The block index `i` counts attention
/// and FFN weight layers in graph order (in the reference block layouts
/// both equal the `blk.{i}.*` block index).
///
/// The epilogue (the graph's last two layers: a norm followed by the LM-head
/// matmul) maps onto the top-level tensors: the norm's `wn{li}` <-
/// `output_norm.weight` (when weighted), and the head's `w{li}` <-
/// `output.weight` (untied) with the tied `token_embd.weight` as fallback —
/// the `[in, out]` staging transpose yields `head[i][v] = emb[v][i]`, i.e.
/// `logits = cur · embᵀ`. A trailing matmul without a preceding norm is not
/// an epilogue; its weight keeps its seeded draw.
fn gguf_weight_mapping(graph: &ModelGraph, program: &Program) -> Result<Vec<StageSpec>> {
    let find = |name: &str| -> Result<u32> {
        program
            .tensors
            .iter()
            .find(|t| t.name == name && t.domain == Domain::W)
            .map(|t| t.id)
            .ok_or_else(|| anyhow::anyhow!("program has no weight tensor `{name}`"))
    };
    // The epilogue head: the last layer is the LM-head matmul preceded by a
    // norm (the extracted epilogue, or a hand-built one). `None` when the
    // graph does not end that way — a trailing matmul without a preceding
    // norm keeps its seeded draw.
    let head_li = (graph.layers.len() >= 2)
        .then(|| graph.layers.len() - 1)
        .filter(|&l| {
            matches!(graph.layers[l], LayerSpec::MatMul { .. })
                && matches!(
                    graph.layers[l - 1],
                    LayerSpec::RmsNorm { .. } | LayerSpec::RmsNormW { .. }
                )
        });
    let mut out: Vec<StageSpec> = Vec::new();
    let mut i_attn = 0u32;
    let mut i_ffn = 0u32;
    for (li, layer) in graph.layers.iter().enumerate() {
        match layer {
            LayerSpec::FusedAttention { .. } | LayerSpec::GatedDeltaNet { .. } => {
                let b = i_attn;
                let wq = find(&format!("wq{li}"))?;
                let wk = find(&format!("wk{li}"))?;
                // The merged-QKV split points: d = the Q out width,
                // kv_d = the K out width (the program tensors' cols).
                let d = program.tensor(wq)?.cols;
                let kv_d = program.tensor(wk)?.cols;
                let qkv = |part: u8| GgufSource::QkvPart {
                    name: format!("blk.{b}.attn_qkv.weight"),
                    part,
                    d,
                    kv_d,
                };
                out.push(StageSpec {
                    tensor: wq,
                    candidates: vec![GgufSource::Plain(format!("blk.{b}.attn_q.weight")), qkv(0)],
                });
                out.push(StageSpec {
                    tensor: wk,
                    candidates: vec![GgufSource::Plain(format!("blk.{b}.attn_k.weight")), qkv(1)],
                });
                out.push(StageSpec {
                    tensor: find(&format!("wv{li}"))?,
                    candidates: vec![GgufSource::Plain(format!("blk.{b}.attn_v.weight")), qkv(2)],
                });
                out.push(StageSpec {
                    tensor: find(&format!("wo{li}"))?,
                    candidates: vec![
                        GgufSource::Plain(format!("blk.{b}.attn_output.weight")),
                        GgufSource::Plain(format!("blk.{b}.attn_out.weight")),
                    ],
                });
                i_attn += 1;
            }
            LayerSpec::Relu2FFN { .. } => {
                let b = i_ffn;
                out.push(StageSpec {
                    tensor: find(&format!("wu{li}"))?,
                    candidates: vec![
                        GgufSource::Plain(format!("blk.{b}.ffn_up.weight")),
                        GgufSource::Plain(format!("blk.{b}.ffn_gate.weight")),
                    ],
                });
                out.push(StageSpec {
                    tensor: find(&format!("wd{li}"))?,
                    candidates: vec![GgufSource::Plain(format!("blk.{b}.ffn_down.weight"))],
                });
                i_ffn += 1;
            }
            LayerSpec::SwiGLU { .. } => {
                let b = i_ffn;
                out.push(StageSpec {
                    tensor: find(&format!("wg{li}"))?,
                    candidates: vec![GgufSource::Plain(format!("blk.{b}.ffn_gate.weight"))],
                });
                out.push(StageSpec {
                    tensor: find(&format!("wu{li}"))?,
                    candidates: vec![GgufSource::Plain(format!("blk.{b}.ffn_up.weight"))],
                });
                i_ffn += 1;
            }
            LayerSpec::BitNetFFN { sub_norm, .. } => {
                let b = i_ffn;
                out.push(StageSpec {
                    tensor: find(&format!("wg{li}"))?,
                    candidates: vec![GgufSource::Plain(format!("blk.{b}.ffn_gate.weight"))],
                });
                out.push(StageSpec {
                    tensor: find(&format!("wu{li}"))?,
                    candidates: vec![GgufSource::Plain(format!("blk.{b}.ffn_up.weight"))],
                });
                out.push(StageSpec {
                    tensor: find(&format!("wd{li}"))?,
                    candidates: vec![GgufSource::Plain(format!("blk.{b}.ffn_down.weight"))],
                });
                if *sub_norm {
                    // The `ffn_sub_norm` learned scale: the same 1-D vector
                    // convention as the block norms (a `1 x ffn` raw-Int8
                    // Conv1D(K=1) operand, no transpose).
                    out.push(StageSpec {
                        tensor: find(&format!("ws{li}"))?,
                        candidates: vec![GgufSource::Vec {
                            name: format!("blk.{b}.ffn_sub_norm.weight"),
                        }],
                    });
                }
                i_ffn += 1;
            }
            LayerSpec::RmsNormW { .. } => {
                // The epilogue's output norm: the graph ends with the LM-head
                // matmul, so this norm is `output_norm` — a top-level tensor,
                // not a block's.
                if head_li == Some(li + 1) {
                    out.push(StageSpec {
                        tensor: find(&format!("wn{li}"))?,
                        candidates: vec![GgufSource::Vec {
                            name: "output_norm.weight".into(),
                        }],
                    });
                } else {
                    // The norm weight belongs to the block of the weight layer
                    // it precedes: a norm before an attention (or GDN) is
                    // `attn_norm`, a norm before an FFN is `ffn_norm`. The
                    // block index is the counter the following weight layer
                    // will use (the norm itself does not advance it).
                    let next_is_attn = graph.layers[li + 1..].iter().find_map(|l| match l {
                        LayerSpec::FusedAttention { .. } | LayerSpec::GatedDeltaNet { .. } => {
                            Some(true)
                        }
                        LayerSpec::Relu2FFN { .. }
                        | LayerSpec::SwiGLU { .. }
                        | LayerSpec::BitNetFFN { .. } => Some(false),
                        _ => None,
                    });
                    let (b, suffix) = match next_is_attn {
                        Some(true) => (i_attn, "attn_norm"),
                        Some(false) => (i_ffn, "ffn_norm"),
                        None => bail!(
                            "RmsNormW at layer {li}: no following attention/FFN weight layer to \
                             bind its block index"
                        ),
                    };
                    out.push(StageSpec {
                        tensor: find(&format!("wn{li}"))?,
                        candidates: vec![GgufSource::Vec {
                            name: format!("blk.{b}.{suffix}.weight"),
                        }],
                    });
                }
            }
            LayerSpec::MatMul { .. } => {
                // The epilogue's LM head (doc §7): the tied `token_embd`
                // transposed by the `[in, out]` staging convention, or an
                // explicit `output.weight`. A matmul that is not the epilogue
                // head carries no GGUF mapping (its weight keeps its seeded
                // draw).
                if head_li == Some(li) {
                    out.push(StageSpec {
                        tensor: find(&format!("w{li}"))?,
                        candidates: vec![
                            GgufSource::Plain("output.weight".into()),
                            GgufSource::Plain("token_embd.weight".into()),
                        ],
                    });
                }
            }
            // The remaining layers carry no weight tensors.
            _ => {}
        }
    }
    Ok(out)
}

/// Resolve one [`StageSpec`] against the GGUF: the first candidate present
/// in the file wins. The dequantized values are validated against the
/// GGUF orientation convention (`dims = [in, out]`, in fastest),
/// requantized per-tensor (absmax), and transposed into the program
/// orientation (row-major `rows x cols`). `None` when no candidate is in
/// the file (the tensor keeps its seeded draw).
fn resolve_gguf_tensor(
    gguf: &GgufFile,
    program: &Program,
    spec: &StageSpec,
    precision: Precision,
) -> Result<Option<GgufWeights>> {
    let t = program.tensor(spec.tensor)?;
    for candidate in &spec.candidates {
        match candidate {
            GgufSource::Plain(name) => {
                let Some(info) = gguf.tensor(name) else {
                    continue;
                };
                let v = gguf.dequantize(info)?;
                ensure!(
                    info.dims.len() == 2 && info.dims[0] == t.rows && info.dims[1] == t.cols,
                    "GGUF tensor `{name}` has dims {:?}, but weight tensor `{}` is {}x{} \
                     (rows k x cols n) — GGUF projection weights are stored as \
                     [in_features, out_features] with in_features fastest (the llama.cpp \
                     convention), and staging transposes them, so the dims must match the \
                     program tensor",
                    info.dims,
                    t.name,
                    t.rows,
                    t.cols
                );
                let q = requantize(&v, precision);
                // Storage order: index = i_in + i_out * rows (in fastest);
                // the program orientation is W[i_in][i_out].
                let mut vals = vec![0i32; (t.rows * t.cols) as usize];
                for i in 0..t.rows {
                    for j in 0..t.cols {
                        vals[i as usize * t.cols as usize + j as usize] =
                            q[i as usize + j as usize * t.rows as usize];
                    }
                }
                return Ok(Some(GgufWeights {
                    source: name.clone(),
                    rows: t.rows,
                    cols: t.cols,
                    vals,
                }));
            }
            GgufSource::QkvPart {
                name,
                part,
                d,
                kv_d,
            } => {
                let Some(info) = gguf.tensor(name) else {
                    continue;
                };
                let total = d + 2 * kv_d;
                let v = gguf.dequantize(info)?;
                ensure!(
                    info.dims.len() == 2 && info.dims[0] == *d && info.dims[1] == total,
                    "GGUF merged-QKV tensor `{name}` has dims {:?}, expected [{} x {}] \
                     ([in, out] with in_features fastest; out = d + 2*kv_d = {} + 2*{})",
                    info.dims,
                    d,
                    total,
                    d,
                    kv_d
                );
                ensure!(
                    t.rows == *d,
                    "weight tensor `{}` is {}x{} — the merged-QKV split expects {} rows",
                    t.name,
                    t.rows,
                    t.cols,
                    d
                );
                // Requantize the *whole* merged tensor first (the
                // per-tensor absmax scale spans Q/K/V, preserving their
                // relative magnitudes), then split along the output dim:
                // Q [0, d), K [d, d + kv_d), V [d + kv_d, d + 2*kv_d).
                let q = requantize(&v, precision);
                let (lo, width) = match part {
                    0 => (0, *d),
                    1 => (*d, *kv_d),
                    2 => (*d + *kv_d, *kv_d),
                    other => bail!("QKV part {other} out of range"),
                };
                let mut vals = vec![0i32; (*d * width) as usize];
                for i in 0..*d {
                    for j in 0..width {
                        vals[i as usize * width as usize + j as usize] =
                            q[i as usize + (lo + j) as usize * *d as usize];
                    }
                }
                return Ok(Some(GgufWeights {
                    source: format!("{name} (part {part})"),
                    rows: *d,
                    cols: width,
                    vals,
                }));
            }
            GgufSource::Vec { name } => {
                let Some(info) = gguf.tensor(name) else {
                    continue;
                };
                let v = gguf.dequantize(info)?;
                ensure!(
                    t.rows == 1,
                    "weight tensor `{}` is {}x{} — a norm weight stages into a \
                     1 x n tensor",
                    t.name,
                    t.rows,
                    t.cols
                );
                let n = t.cols;
                let dims_ok = match info.dims.as_slice() {
                    [d] => *d == n,
                    [1, d] | [d, 1] => *d == n,
                    _ => false,
                };
                ensure!(
                    dims_ok,
                    "GGUF norm tensor `{name}` has dims {:?}, expected a [{n}] vector \
                     (the 1-D norm-weight convention; [1, {n}] or [{n}, 1] also accepted)",
                    info.dims
                );
                // Every accepted shape stores the `n` values in channel order
                // (a single row / column has no fastest-axis ambiguity), so the
                // requantized values drop straight into the `1 x n` program
                // tensor — no transpose.
                let q = requantize(&v, precision);
                return Ok(Some(GgufWeights {
                    source: name.clone(),
                    rows: 1,
                    cols: n,
                    vals: q,
                }));
            }
        }
    }
    Ok(None)
}

/// The packed image patches for one staged weight tensor: `(ext offset,
/// packed bytes)` per off-chip block — one patch for a `Dense` tensor, one
/// per consumed block for a `HeadSliced` tensor (column slices for the
/// Q/K/V projections, row slices for the output projection).
fn gguf_region_patches(
    program: &Program,
    plan: &TensorPlan,
    tensor: u32,
    w: &GgufWeights,
    precision: Precision,
) -> Result<Vec<(usize, Vec<u8>)>> {
    let t = program.tensor(tensor)?;
    let region = plan.region(tensor).ok_or_else(|| {
        anyhow::anyhow!("plan has no off-chip region for weight tensor `{}`", t.name)
    })?;
    ensure!(
        w.rows == t.rows && w.cols == t.cols,
        "staged weights for `{}` (from `{}`) are {}x{}, the tensor is {}x{}",
        t.name,
        w.source,
        w.rows,
        w.cols,
        t.rows,
        t.cols
    );
    match region.layout {
        RegionLayout::HeadSliced { .. } => {
            // The consumed blocks, by their `b_off` (the block's start in
            // tensor coordinates: a column offset for the Q/K/V
            // projections, a row offset for the output projection). A
            // loop-body matmul stepping `weight_off_step` stands for its
            // whole block set (`b_off + t·weight_off_step` — the same
            // enumeration [`crate::plan::weight_layout`] sized the region
            // from).
            let mut offs: Vec<u32> = Vec::new();
            for c in weight_consumers(program) {
                if c.b != tensor {
                    continue;
                }
                let (rows, cols) = region.w_load_shape(c.b_off);
                ensure!(
                    c.k == rows && c.n == cols,
                    "op on `{}`: matmul {}x{} vs the block's {}x{}",
                    t.name,
                    c.k,
                    c.n,
                    rows,
                    cols
                );
                for &b in &c.blocks() {
                    if !offs.contains(&b) {
                        offs.push(b);
                    }
                }
            }
            ensure!(
                !offs.is_empty(),
                "weight tensor `{}` has no matmul consumer to stage",
                t.name
            );
            let (block_rows, block_cols) = region.w_load_shape(offs[0]);
            let n_blocks = offs.len() as u64;
            let col_sliced =
                t.rows == block_rows && u64::from(t.cols) == n_blocks * u64::from(block_cols);
            let row_sliced =
                t.cols == block_cols && u64::from(t.rows) == n_blocks * u64::from(block_rows);
            ensure!(
                col_sliced || row_sliced,
                "weight tensor `{}`: {}x{} does not tile into {} {}x{} blocks",
                t.name,
                t.rows,
                t.cols,
                n_blocks,
                block_rows,
                block_cols
            );
            let mut patches = Vec::with_capacity(offs.len());
            for &b_off in &offs {
                let mut vals = vec![0i32; (block_rows * block_cols) as usize];
                for i in 0..block_rows {
                    for j in 0..block_cols {
                        vals[i as usize * block_cols as usize + j as usize] = if col_sliced {
                            w.vals[i as usize * t.cols as usize + (b_off + j) as usize]
                        } else {
                            w.vals[(b_off + i) as usize * t.cols as usize + j as usize]
                        };
                    }
                }
                let mut buf = vec![
                    0u8;
                    block_rows as usize
                        * sdac_ir::packed_row_bytes(block_cols, precision) as usize
                ];
                pack_weights(&mut buf, block_rows, &vals, block_cols, precision)?;
                patches.push((region.block_addr(b_off) as usize, buf));
            }
            Ok(patches)
        }
        _ => {
            // Dense: the whole tensor packed at the region stride.
            let mut buf =
                vec![0u8; t.rows as usize * sdac_ir::packed_row_bytes(t.cols, precision) as usize];
            pack_weights(&mut buf, t.rows, &w.vals, t.cols, precision)?;
            Ok(vec![(region.ext_addr as usize, buf)])
        }
    }
}

/// Stage the GGUF weights into the bundle's image (doc §5.4): map each
/// weight layer to its GGUF source, dequantize -> requantize (per-tensor
/// absmax) -> transpose to the program orientation -> pack at the plan's
/// block addresses, and overwrite the seeded image. Tensors absent from
/// the GGUF keep their seeded `weight_draw` blocks.
fn stage_gguf_weights(bundle: &mut Bundle, gguf: &GgufFile) -> Result<GgufStageReport> {
    let precs = weight_precisions(&bundle.program)?;
    let mapping = gguf_weight_mapping(&bundle.graph, &bundle.program)?;
    let mut patches: Vec<(usize, Vec<u8>)> = Vec::new();
    let mut staged_ids: Vec<u32> = Vec::new();
    for spec in &mapping {
        let precision = *precs
            .get(spec.tensor as usize)
            .ok_or_else(|| anyhow::anyhow!("weight tensor {} out of range", spec.tensor))?;
        let Some(w) = resolve_gguf_tensor(gguf, &bundle.program, spec, precision)? else {
            continue;
        };
        patches.extend(gguf_region_patches(
            &bundle.program,
            &bundle.plan,
            spec.tensor,
            &w,
            precision,
        )?);
        staged_ids.push(spec.tensor);
    }
    // Apply the patches (bounds-checked against the image).
    for (off, buf) in patches {
        ensure!(
            off + buf.len() <= bundle.ext_image.len(),
            "staged weight patch [{off}, {}) past the {}-byte image",
            off + buf.len(),
            bundle.ext_image.len()
        );
        bundle.ext_image[off..off + buf.len()].copy_from_slice(&buf);
    }
    let total = bundle
        .program
        .tensors
        .iter()
        .filter(|t| t.domain == Domain::W)
        .count();
    let fallbacks = bundle
        .program
        .tensors
        .iter()
        .filter(|t| t.domain == Domain::W && !staged_ids.contains(&t.id))
        .map(|t| t.name.clone())
        .collect();
    Ok(GgufStageReport {
        staged: staged_ids.len(),
        total,
        fallbacks,
    })
}

// ---------------------------------------------------------------------------
// Little-endian section reader
// ---------------------------------------------------------------------------

struct Reader<'a> {
    b: &'a [u8],
    pos: usize,
}

impl<'a> Reader<'a> {
    fn new(b: &'a [u8]) -> Self {
        Reader { b, pos: 0 }
    }

    fn take(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .filter(|&e| e <= self.b.len())
            .ok_or_else(|| anyhow::anyhow!("unexpected end of bundle at offset {}", self.pos))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn u64(&mut self) -> Result<u64> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(u64::from_le_bytes(a))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::golden::run as golden_run;
    use crate::plan::RegionLayout;
    use sdac_arch::harness::Harness;
    use sdac_ir::model::LayerSpec;
    use sdac_ir::rng::XorShift64;

    /// The compiler e2e config: 8x8 Int8, 1 KiB scratchpads (short MBIST),
    /// 64-bit bus, 8 lanes.
    fn cfg() -> HwConfig {
        HwConfig {
            model: "bundle-test".into(),
            tech: "t".into(),
            pe_rows: 8,
            pe_cols: 8,
            precision: sdac_ir::Precision::Int8,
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
            name: "bundle".into(),
            max_seq_len: None,
            rope_freq_base: sdac_ir::fp::ROPE_THETA_BASE,
            seed: 7,
            layers,
        }
    }

    fn test_graph() -> ModelGraph {
        graph(vec![
            LayerSpec::MatMul {
                m: 8,
                n: 8,
                k: 8,
                weight: sdac_ir::Precision::Int8,
                act: sdac_ir::Precision::Int8,
            },
            LayerSpec::RmsNorm { m: 8, n: 8 },
        ])
    }

    fn compile_bundle() -> Bundle {
        Bundle::compile(&cfg(), &test_graph()).expect("compiles")
    }

    #[test]
    fn round_trip() {
        let b = compile_bundle();
        let bytes = b.to_bytes().expect("serializes");

        // The magic + version + section count.
        assert_eq!(&bytes[..7], &BUNDLE_MAGIC);
        assert_eq!(
            u32::from_le_bytes(bytes[7..11].try_into().expect("4 bytes")),
            BUNDLE_VERSION
        );
        assert_eq!(
            u32::from_le_bytes(bytes[11..15].try_into().expect("4 bytes")),
            7
        );

        let back = Bundle::from_bytes(&bytes).expect("round trip");
        assert_eq!(back.cfg, b.cfg);
        assert_eq!(back.graph, b.graph);
        assert_eq!(back.plan, b.plan);
        assert_eq!(back.uops, b.uops);
        assert_eq!(back.embeddings, b.embeddings);
        assert_eq!(back.ext_image, b.ext_image);
        // The Program is recomputed from the graph — it must match the
        // one the bundle was built from.
        assert_eq!(back.program, b.program);
    }

    /// The `.toml` path: the staged image is exactly what `fill_ext`
    /// writes (input draws + `weight_draw` blocks), and the embeddings are
    /// the seeded input draws.
    #[test]
    fn staged_image_matches_fill_ext() {
        let b = compile_bundle();
        let mut expected = vec![0u8; ext_len(&b.plan)];
        fill_ext(&mut expected, &b.program, &b.plan).expect("fills");
        assert_eq!(b.ext_image, expected);

        let vals = input_values(&b.program).expect("input values");
        let emb: Vec<u8> = vals.into_iter().map(|v| v as i8 as u8).collect();
        assert_eq!(b.embeddings, emb);
        // ... and the draws match the raw RNG convention (guards drift).
        let mut rng = XorShift64::new(b.program.seed);
        for (i, e) in b.embeddings.iter().enumerate() {
            assert_eq!((*e as i8) as i32, rng.int8(), "embeddings[{i}]");
        }
    }

    /// A loaded bundle runs bit-exact on the full-NPU harness: the output
    /// region matches `golden::run` element for element.
    #[test]
    fn bundle_runs_bit_exact() {
        let b = compile_bundle();
        let back = Bundle::from_bytes(&b.to_bytes().expect("bytes")).expect("load");

        let mut h =
            Harness::new(&back.cfg, back.uops.len() as u32, ext_len(&back.plan)).expect("harness");
        h.ext.copy_from_slice(&back.ext_image);
        h.load_program(&back.uops).expect("load_program");
        h.run_single_pass(0, back.subroutines[1].start_pc, 1_000_000)
            .expect("single pass");

        let mut img = back.ext_image.clone();
        let golden = golden_run(&back.program, &back.plan, &mut img, 0).expect("golden");
        let out = back
            .program
            .tensor(back.program.output())
            .expect("output tensor");
        let region = back
            .plan
            .region(back.program.output())
            .expect("output region");
        let mut idx = 0usize;
        for r in 0..out.rows {
            for c in 0..out.cols {
                let off = region.elem_off(&back.cfg, r, c) as usize;
                let got = match out.domain {
                    crate::program::Domain::C => i32::from_le_bytes([
                        h.ext[off],
                        h.ext[off + 1],
                        h.ext[off + 2],
                        h.ext[off + 3],
                    ]),
                    crate::program::Domain::A8 => h.ext[off] as i8 as i32,
                    crate::program::Domain::W => panic!("weight output"),
                };
                assert_eq!(got, golden[idx], "output[{r}][{c}]");
                idx += 1;
            }
        }
        // The output region is staged (C or A8 domain, never a weight).
        assert!(matches!(
            region.layout,
            RegionLayout::CSlot | RegionLayout::ASlot | RegionLayout::Dense
        ));
    }

    #[test]
    fn file_round_trip() {
        let dir = std::env::temp_dir().join(format!("sdac_bundle_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("mkdir");
        let path = dir.join("model.sdac-bin");
        let b = compile_bundle();
        b.to_file(&path).expect("write");
        let back = Bundle::from_file(&path).expect("read");
        assert_eq!(back.uops, b.uops);
        assert_eq!(back.ext_image, b.ext_image);
        std::fs::remove_file(&path).ok();
    }

    #[test]
    fn container_errors() {
        let bytes = compile_bundle().to_bytes().expect("bytes");

        // Bad magic.
        let mut bad = bytes.clone();
        bad[0] ^= 0xFF;
        let err = Bundle::from_bytes(&bad).expect_err("bad magic").to_string();
        assert!(err.contains("bad magic"), "{err}");

        // Bad version (the u32 right after the magic).
        let mut bad = bytes.clone();
        let ver = BUNDLE_MAGIC.len();
        bad[ver..ver + 4].copy_from_slice(&99u32.to_le_bytes());
        let err = Bundle::from_bytes(&bad)
            .expect_err("bad version")
            .to_string();
        assert!(err.contains("version"), "{err}");

        // Truncated (header only / mid-weights).
        let header = BUNDLE_MAGIC.len() + 8;
        assert!(Bundle::from_bytes(&bytes[..header]).is_err());
        let weights_start = section_payload_start(&bytes, SEC_WEIGHTS);
        let mut short = bytes.clone();
        short.truncate(weights_start + 8);
        assert!(Bundle::from_bytes(&short).is_err());

        // A bundle missing the weights section entirely (it is the last
        // one): drop the section and fix the count.
        let mut missing = bytes[..weights_start - 12].to_vec();
        let cnt = BUNDLE_MAGIC.len() + 4;
        missing[cnt..cnt + 4].copy_from_slice(&6u32.to_le_bytes());
        let err = Bundle::from_bytes(&missing)
            .expect_err("missing weights")
            .to_string();
        assert!(err.contains("weights"), "{err}");
    }

    /// The byte offset of a section's payload (its kind u32 + len u64 sit
    /// right before it).
    fn section_payload_start(bytes: &[u8], kind: u32) -> usize {
        // magic + version u32 + count u32, then the section table.
        let sections = BUNDLE_MAGIC.len() + 8;
        let mut pos = sections;
        let count_field = BUNDLE_MAGIC.len() + 4;
        let count =
            u32::from_le_bytes(bytes[count_field..sections].try_into().expect("4 bytes")) as usize;
        for _ in 0..count {
            let k = u32::from_le_bytes(bytes[pos..pos + 4].try_into().expect("4 bytes"));
            let len =
                u64::from_le_bytes(bytes[pos + 4..pos + 12].try_into().expect("8 bytes")) as usize;
            if k == kind {
                return pos + 12;
            }
            pos += 12 + len;
        }
        panic!("section {kind} not found");
    }

    #[test]
    fn plan_drift_is_detected() {
        // A bundle whose stored plan disagrees with the recomputed one
        // (config/version drift) fails to load.
        let mut b = compile_bundle();
        b.plan.total_bytes = b.plan.total_bytes.wrapping_add(64);
        let err = Bundle::from_bytes(&b.to_bytes().expect("bytes"))
            .expect_err("drift")
            .to_string();
        assert!(err.contains("plan does not match"), "{err}");
    }

    #[test]
    fn corrupt_uop_is_detected() {
        // Flip a bit in the uop payload: the word decode or the schedule
        // verify must reject it.
        let b = compile_bundle();
        let mut bytes = b.to_bytes().expect("bytes");
        let start = section_payload_start(&bytes, SEC_UOPS);
        // Skip the u32 count, flip a bit in the first uop's first word.
        bytes[start + 4] ^= 0x01;
        assert!(Bundle::from_bytes(&bytes).is_err());
    }

    #[test]
    fn empty_uop_stream_is_rejected() {
        // A bundle with zero uops fails Schedule::verify ("empty schedule").
        let b = compile_bundle();
        let mut bytes = b.to_bytes().expect("bytes");
        let start = section_payload_start(&bytes, SEC_UOPS);
        bytes[start..start + 4].copy_from_slice(&0u32.to_le_bytes());
        let err = Bundle::from_bytes(&bytes)
            .expect_err("empty uops")
            .to_string();
        assert!(
            err.contains("empty schedule") || err.contains("uops"),
            "{err}"
        );
    }
}
