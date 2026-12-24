//! GGUF weight staging (doc §5.4): `Bundle::compile_gguf` stages a GGUF
//! model's requantized tensors into the bundle image, and the image-backed
//! golden reads them back.
//!
//! The synthetic files below write tensors in the real llama.cpp
//! orientation — `dims = [in_features, out_features]` with `in_features`
//! fastest — and the expected staged bytes are computed here from the
//! dequantized values with the documented convention spelled out
//! independently of the staging implementation:
//!
//! ```text
//! W[i_in][i_out] = requantize(dequant)[i_in + i_out * in_features]
//! ```
//!
//! (per-tensor absmax requantize, then the transpose into the program's
//! `(rows = k = in, cols = n = out)` row-major layout, then the region's
//! block slicing + packing).
//!
//! The model: one block, d=16, 4 heads with GQA (`head_count_kv = 2`, so
//! the K/V projections are the non-square 16x8), ffn=32, seq_len=8, with
//! Q8_0 / Q4_0 / TQ2_0 / F16 tensors — and, in the ternary test, the
//! BitNet fork's type 36 (BitNetI2S) carrying every weight.

use sdac_compiler::bundle::Bundle;
use sdac_compiler::{Domain, Program, Tensor, build_plan, fill_ext, golden_run, golden_run_seeded};
use sdac_ir::gguf::{GgmlType, GgufBuilder, GgufFile, MetadataValue, requantize};
use sdac_ir::model::pack_weights;
use sdac_ir::{HwConfig, Precision};

/// 8x8 Int8, 1 KiB scratchpads, 64-bit bus, 8 lanes (the compiler e2e
/// config).
fn cfg() -> HwConfig {
    HwConfig {
        model: "gguf-stage".into(),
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

/// Deterministic non-zero f32 values spread over [-125/64, 125/64].
fn weights(n: usize, salt: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u32)
                .wrapping_mul(2654435761)
                .wrapping_add(salt)
                .rotate_left(13);
            ((h % 251) as f32 - 125.0) / 64.0
        })
        .collect()
}

/// TQ2_0-friendly values: {-2, -1, 0, +1, +2} (one 256-weight block; the
/// quantizer's scale is the block absmax, so every non-zero value stays
/// representable after the round trip).
fn tq2_values() -> Vec<f32> {
    (0..256).map(|i| (i % 5) as f32 - 2.0).collect()
}

/// BitNetI2S-friendly values: {-s, 0, +s}, multiples of the per-tensor
/// absmax scale `s` (so the type-36 round trip is bit-exact and the
/// Int8 requantize lands exactly on {0, ±127}).
fn bitnet_ternary(n: usize, s: f32, salt: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let h = (i as u32)
                .wrapping_mul(2654435761)
                .wrapping_add(salt)
                .rotate_left(13);
            match h % 3 {
                0 => -s,
                1 => 0.0,
                _ => s,
            }
        })
        .collect()
}

/// The metadata KV pairs of the synthetic one-block model.
fn set_meta(b: &mut GgufBuilder) {
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()));
    b.set_kv("llama.block_count", MetadataValue::U32(1));
    b.set_kv("llama.embedding_length", MetadataValue::U32(16));
    b.set_kv("llama.feed_forward_length", MetadataValue::U32(32));
    b.set_kv("llama.attention.head_count", MetadataValue::U32(4));
    b.set_kv("llama.attention.head_count_kv", MetadataValue::U32(2));
}

/// The seven projection weights of the synthetic one-block model
/// (d=16, 4 heads, kv_heads=2, ffn=32), in the real (in, out)-oriented
/// llama.cpp layout.
fn add_synth_proj_tensors(b: &mut GgufBuilder) {
    // dims = [in_features, out_features], in fastest (llama.cpp).
    b.add_tensor_quantized(
        "blk.0.attn_q.weight",
        &[16, 16],
        GgmlType::Q8_0,
        &weights(256, 1),
    )
    .expect("attn_q");
    b.add_tensor_quantized(
        "blk.0.attn_k.weight",
        &[16, 8],
        GgmlType::Q4_0,
        &weights(128, 2),
    )
    .expect("attn_k");
    b.add_tensor_quantized(
        "blk.0.attn_v.weight",
        &[16, 8],
        GgmlType::F16,
        &weights(128, 3),
    )
    .expect("attn_v");
    b.add_tensor_quantized(
        "blk.0.attn_output.weight",
        &[16, 16],
        GgmlType::TQ2_0,
        &tq2_values(),
    )
    .expect("attn_output");
    b.add_tensor_quantized(
        "blk.0.ffn_gate.weight",
        &[16, 32],
        GgmlType::Q8_0,
        &weights(512, 7),
    )
    .expect("ffn_gate");
    b.add_tensor_quantized(
        "blk.0.ffn_up.weight",
        &[16, 32],
        GgmlType::Q8_0,
        &weights(512, 4),
    )
    .expect("ffn_up");
    b.add_tensor_quantized(
        "blk.0.ffn_down.weight",
        &[32, 16],
        GgmlType::Q4_0,
        &weights(512, 5),
    )
    .expect("ffn_down");
}

/// The synthetic GGUF with real (in, out)-oriented weights: d=16, 4 heads,
/// kv_heads=2 (attn_k/v are the non-square [16, 8]), ffn=32.
fn synth_gguf() -> GgufFile {
    let mut b = GgufBuilder::new();
    set_meta(&mut b);
    add_synth_proj_tensors(&mut b);
    GgufFile::parse(&b.finish().expect("gguf bytes")).expect("parses")
}

/// The synthetic model plus the two learned RMSNorm weights (F32, the 1-D
/// `[n_embd]` convention the reference engines use): the extracted graph
/// carries `RmsNormW` for both norms, and they stage as the raw-Int8
/// operands of the `Conv1D(K=1)` per-channel scale.
fn synth_gguf_with_norms() -> GgufFile {
    let mut b = GgufBuilder::new();
    set_meta(&mut b);
    add_synth_proj_tensors(&mut b);
    b.add_tensor_quantized(
        "blk.0.attn_norm.weight",
        &[16],
        GgmlType::F32,
        &weights(16, 11),
    )
    .expect("attn_norm");
    b.add_tensor_quantized(
        "blk.0.ffn_norm.weight",
        &[16],
        GgmlType::F32,
        &weights(16, 12),
    )
    .expect("ffn_norm");
    GgufFile::parse(&b.finish().expect("gguf bytes")).expect("parses")
}

/// The synthetic model plus the epilogue: the final `output_norm.weight`
/// (F32, 1-D) and the tied LM head `token_embd.weight` (F32, [d, vocab]
/// with d fastest — the projection convention, so the staging transpose
/// yields `head[i][v] = emb[v][i]`). The extracted graph carries the
/// `RmsNormW` + head-matmul epilogue producing logits.
fn synth_gguf_with_epilogue() -> GgufFile {
    let mut b = GgufBuilder::new();
    set_meta(&mut b);
    add_synth_proj_tensors(&mut b);
    b.add_tensor_quantized(
        "blk.0.attn_norm.weight",
        &[16],
        GgmlType::F32,
        &weights(16, 11),
    )
    .expect("attn_norm");
    b.add_tensor_quantized(
        "blk.0.ffn_norm.weight",
        &[16],
        GgmlType::F32,
        &weights(16, 12),
    )
    .expect("ffn_norm");
    b.add_tensor_quantized("output_norm.weight", &[16], GgmlType::F32, &weights(16, 14))
        .expect("output_norm");
    b.add_tensor_quantized(
        "token_embd.weight",
        &[16, 32],
        GgmlType::F32,
        &weights(16 * 32, 15),
    )
    .expect("token_embd");
    GgufFile::parse(&b.finish().expect("gguf bytes")).expect("parses")
}

/// The same one-block model, but every weight matrix is the BitNet fork's
/// ternary type 36 (BitNetI2S) with values in {-s, 0, +s} — plus the
/// block's learned `ffn_sub_norm.weight` (F32, the 1-D `[n_ff]` convention
/// the reference engines use), so the extracted FFN carries the sub-norm.
fn synth_gguf_bitnet() -> GgufFile {
    let s = 1.5f32;
    let mut b = GgufBuilder::new();
    set_meta(&mut b);
    // dims = [in_features, out_features], in fastest (llama.cpp); every
    // numel is a multiple of the type's 128-element group.
    for (name, dims, n, salt) in [
        ("blk.0.attn_q.weight", [16u32, 16], 256usize, 1u32),
        ("blk.0.attn_k.weight", [16, 8], 128, 2),
        ("blk.0.attn_v.weight", [16, 8], 128, 3),
        ("blk.0.attn_output.weight", [16, 16], 256, 4),
        ("blk.0.ffn_gate.weight", [16, 32], 512, 7),
        ("blk.0.ffn_up.weight", [16, 32], 512, 5),
        ("blk.0.ffn_down.weight", [32, 16], 512, 6),
    ] {
        b.add_tensor_quantized(
            name,
            &dims,
            GgmlType::BitNetI2S,
            &bitnet_ternary(n, s, salt),
        )
        .expect("tensor");
    }
    b.add_tensor_quantized(
        "blk.0.ffn_sub_norm.weight",
        &[32],
        GgmlType::F32,
        &weights(32, 8),
    )
    .expect("ffn_sub_norm");
    GgufFile::parse(&b.finish().expect("gguf bytes")).expect("parses")
}

fn tensor<'a>(program: &'a Program, name: &str) -> &'a Tensor {
    program
        .tensors
        .iter()
        .find(|t| t.name == name)
        .unwrap_or_else(|| panic!("no tensor `{name}`"))
}

/// The requantized program-orientation matrix of a dequantized GGUF
/// tensor at Int8 (the [in, out] storage transposed into the program's
/// (rows = in, cols = out) row-major layout).
fn program_matrix(gguf: &GgufFile, name: &str, rows: u32, cols: u32) -> Vec<i32> {
    program_matrix_at(gguf, name, rows, cols, Precision::Int8)
}

/// The requantized program-orientation matrix of a dequantized GGUF
/// tensor at `precision`: `W[i][j] = q[i + j * rows]` (the [in, out]
/// storage transposed into the program's (rows = in, cols = out)
/// row-major layout).
fn program_matrix_at(
    gguf: &GgufFile,
    name: &str,
    rows: u32,
    cols: u32,
    precision: Precision,
) -> Vec<i32> {
    let deq = gguf
        .dequantize_named(name)
        .expect("dequantizes")
        .expect("tensor present");
    let q = requantize(&deq, precision);
    let mut vals = vec![0i32; (rows * cols) as usize];
    for i in 0..rows {
        for j in 0..cols {
            vals[i as usize * cols as usize + j as usize] =
                q[i as usize + j as usize * rows as usize];
        }
    }
    vals
}

/// The packed bytes of a `rows x cols` Int8 block.
fn packed(rows: u32, cols: u32, vals: &[i32]) -> Vec<u8> {
    packed_at(rows, cols, vals, Precision::Int8)
}

/// The packed bytes of a `rows x cols` block at `precision`.
fn packed_at(rows: u32, cols: u32, vals: &[i32], precision: Precision) -> Vec<u8> {
    let mut buf = vec![0u8; rows as usize * sdac_ir::packed_row_bytes(cols, precision) as usize];
    pack_weights(&mut buf, rows, vals, cols, precision).expect("packs");
    buf
}

/// Full staging: every mapped tensor is in the file, the staged bytes are
/// exactly `pack(requantize(transpose(dequant)))` at the plan's block
/// addresses, and the image-backed golden runs on them.
#[test]
fn gguf_weights_stage_bit_exact() {
    let gguf = synth_gguf();
    let graph = gguf.extract_model_graph(8).expect("graph");
    let (bundle, report) = Bundle::compile_gguf(&cfg(), &graph, &gguf).expect("compile_gguf");
    assert_eq!(report.staged, 7, "all seven weight tensors stage");
    assert_eq!(report.total, 7);
    assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);

    let program = &bundle.program;
    let plan = &bundle.plan;

    // wq2: HeadSliced, column-sliced (d x d_h) blocks, one per query head;
    // block h = W_q[:, h*4 .. h*4+4] packed at block_addr(h*4).
    let wq = tensor(program, "wq2");
    let region = plan.region(wq.id).expect("wq2 region");
    let wq_vals = program_matrix(&gguf, "blk.0.attn_q.weight", 16, 16);
    for h in 0..4u32 {
        let mut block = vec![0i32; 16 * 4];
        for i in 0..16u32 {
            for j in 0..4u32 {
                block[i as usize * 4 + j as usize] =
                    wq_vals[i as usize * 16 + (h * 4 + j) as usize];
            }
        }
        let want = packed(16, 4, &block);
        let base = region.block_addr(h * 4) as usize;
        assert_eq!(
            &bundle.ext_image[base..base + want.len()],
            &want[..],
            "wq2 head block {h}"
        );
    }

    // wk2/wv2: GQA — kv_heads=2 column-sliced (16 x 4) blocks.
    for (name, gguf_name) in [
        ("wk2", "blk.0.attn_k.weight"),
        ("wv2", "blk.0.attn_v.weight"),
    ] {
        let t = tensor(program, name);
        let region = plan.region(t.id).expect("region");
        let vals = program_matrix(&gguf, gguf_name, 16, 8);
        for kv in 0..2u32 {
            let mut block = vec![0i32; 16 * 4];
            for i in 0..16u32 {
                for j in 0..4u32 {
                    block[i as usize * 4 + j as usize] =
                        vals[i as usize * 8 + (kv * 4 + j) as usize];
                }
            }
            let want = packed(16, 4, &block);
            let base = region.block_addr(kv * 4) as usize;
            assert_eq!(
                &bundle.ext_image[base..base + want.len()],
                &want[..],
                "{name} kv block {kv}"
            );
        }
    }

    // wo2: HeadSliced, row-sliced (d_h x d) blocks; block h =
    // W_o[h*4 .. h*4+4, :] (the per-head input-feature slice).
    let wo = tensor(program, "wo2");
    let region = plan.region(wo.id).expect("wo2 region");
    let wo_vals = program_matrix(&gguf, "blk.0.attn_output.weight", 16, 16);
    for h in 0..4u32 {
        let mut block = vec![0i32; 4 * 16];
        for i in 0..4u32 {
            for j in 0..16u32 {
                block[i as usize * 16 + j as usize] =
                    wo_vals[(h * 4 + i) as usize * 16 + j as usize];
            }
        }
        let want = packed(4, 16, &block);
        let base = region.block_addr(h * 4) as usize;
        assert_eq!(
            &bundle.ext_image[base..base + want.len()],
            &want[..],
            "wo2 head block {h}"
        );
    }

    // wg6/wu6/wd6: Dense (the FFN gate/up/down projections), whole-tensor
    // pack.
    for (name, gguf_name, rows, cols) in [
        ("wg6", "blk.0.ffn_gate.weight", 16u32, 32u32),
        ("wu6", "blk.0.ffn_up.weight", 16u32, 32u32),
        ("wd6", "blk.0.ffn_down.weight", 32u32, 16u32),
    ] {
        let t = tensor(program, name);
        let region = plan.region(t.id).expect("region");
        let want = packed(rows, cols, &program_matrix(&gguf, gguf_name, rows, cols));
        let base = region.ext_addr as usize;
        assert_eq!(
            &bundle.ext_image[base..base + want.len()],
            &want[..],
            "{name}"
        );
    }

    // The image-backed golden runs on the staged image (the harness
    // bit-exactness is the CLI e2e's job; here the image simply executes).
    let mut img = bundle.ext_image.clone();
    let out = golden_run(&bundle.program, &bundle.plan, &mut img, 0).expect("golden");
    let out_t = bundle
        .program
        .tensor(bundle.program.output())
        .expect("output");
    assert_eq!(out.len(), (out_t.rows * out_t.cols) as usize);
    // The staged weights actually changed the run (vs the seeded draws).
    let seeded = golden_run_seeded(&bundle.program, &cfg()).expect("seeded golden");
    assert_ne!(out, seeded, "the staged weights change the output");
}

/// The learned per-channel norm weights stage through the same pipeline as
/// the projections: each 1-D `[n]` GGUF norm tensor requantizes to Int8 and
/// lands as the raw bytes of the `1 x n` `Conv1D(K=1)` weight operand (a
/// Dense region, no transpose). Because the tensors are present, the
/// extracted graph carries `RmsNormW` for both norms (not the weightless
/// `RmsNorm`), and the image-backed golden runs on the staged image.
#[test]
fn gguf_norm_weights_stage_bit_exact() {
    let gguf = synth_gguf_with_norms();
    let graph = gguf.extract_model_graph(8).expect("graph");
    // Both norms are in the file, so the graph emits the weighted layer.
    let weighted = graph
        .layers
        .iter()
        .filter(|l| matches!(l, sdac_ir::model::LayerSpec::RmsNormW { .. }))
        .count();
    assert_eq!(weighted, 2, "attn_norm + ffn_norm are weighted");

    let (bundle, report) = Bundle::compile_gguf(&cfg(), &graph, &gguf).expect("compile_gguf");
    assert_eq!(report.staged, 9, "7 projections + 2 norm weights stage");
    assert_eq!(report.total, 9);
    assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);

    // wn1 = attn_norm (the norm before the attention), wn5 = ffn_norm (the
    // norm before the FFN): each is a 1 x d Dense region holding the
    // requantized norm values as raw Int8 bytes.
    for (name, gguf_name) in [
        ("wn1", "blk.0.attn_norm.weight"),
        ("wn5", "blk.0.ffn_norm.weight"),
    ] {
        let t = tensor(&bundle.program, name);
        assert_eq!((t.rows, t.cols), (1, 16), "{name} is a 1 x d norm weight");
        let region = bundle.plan.region(t.id).expect("region");
        let deq = gguf
            .dequantize_named(gguf_name)
            .expect("dequantizes")
            .expect("tensor present");
        let want = packed(1, 16, &requantize(&deq, Precision::Int8));
        let base = region.ext_addr as usize;
        assert_eq!(
            &bundle.ext_image[base..base + want.len()],
            &want[..],
            "{name} <- {gguf_name}"
        );
    }

    // The image-backed golden runs on the staged image.
    let mut img = bundle.ext_image.clone();
    let out = golden_run(&bundle.program, &bundle.plan, &mut img, 0).expect("golden");
    let out_t = bundle
        .program
        .tensor(bundle.program.output())
        .expect("output");
    assert_eq!(out.len(), (out_t.rows * out_t.cols) as usize);
}

/// The LM-head epilogue stages through the same machinery: the output norm
/// as a `1 x d` Dense region and the tied `token_embd` as the head matmul's
/// dense weight (the `[in, out]` transpose yields `head[i][v] = emb[v][i]`,
/// i.e. `logits = cur · embᵀ`); the model output is the vocab-wide Int32
/// logits region, and the image-backed golden runs on the staged image.
#[test]
fn gguf_lm_head_epilogue_stages_bit_exact() {
    let gguf = synth_gguf_with_epilogue();
    let graph = gguf.extract_model_graph(8).expect("graph");
    // The epilogue extends the graph to logits: the last two layers are the
    // output norm + the head matmul (m x 32, k = 16).
    let last = graph.layers.len() - 1;
    assert!(matches!(
        graph.layers[last],
        sdac_ir::model::LayerSpec::MatMul {
            m: 8,
            n: 32,
            k: 16,
            ..
        }
    ));
    assert!(matches!(
        graph.layers[last - 1],
        sdac_ir::model::LayerSpec::RmsNormW { m: 8, n: 16, .. }
    ));
    assert_eq!(graph.output_shape(), (8, 32));

    let (bundle, report) = Bundle::compile_gguf(&cfg(), &graph, &gguf).expect("compile_gguf");
    assert_eq!(
        report.staged, 11,
        "7 projections + 2 block norms + norm + head"
    );
    assert_eq!(report.total, 11);
    assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);

    // wn8 = output_norm: a 1 x 16 Dense region of the requantized values.
    let wn8 = tensor(&bundle.program, "wn8");
    assert_eq!((wn8.rows, wn8.cols), (1, 16));
    let region = bundle.plan.region(wn8.id).expect("region");
    let deq = gguf
        .dequantize_named("output_norm.weight")
        .expect("dequantizes")
        .expect("tensor present");
    let want = packed(1, 16, &requantize(&deq, Precision::Int8));
    let base = region.ext_addr as usize;
    assert_eq!(&bundle.ext_image[base..base + want.len()], &want[..], "wn8");

    // w9 = the tied head: a 16 x 32 Dense region, the transposed
    // `token_embd` (head[i][v] = emb[v][i]).
    let w9 = tensor(&bundle.program, "w9");
    assert_eq!((w9.rows, w9.cols), (16, 32));
    let region = bundle.plan.region(w9.id).expect("region");
    let want = packed(16, 32, &program_matrix(&gguf, "token_embd.weight", 16, 32));
    let base = region.ext_addr as usize;
    assert_eq!(&bundle.ext_image[base..base + want.len()], &want[..], "w9");

    // The output is the vocab-wide logits region (the head matmul's Int32 C
    // tensor), and the image-backed golden runs on the staged image.
    let out_t = bundle
        .program
        .tensor(bundle.program.output())
        .expect("output");
    assert_eq!((out_t.rows, out_t.cols), (8, 32));
    let mut img = bundle.ext_image.clone();
    let out = golden_run(&bundle.program, &bundle.plan, &mut img, 0).expect("golden");
    assert_eq!(out.len(), (8 * 32) as usize);
}

/// The epilogue survives the cached (prefill + decode) lowering: both
/// subroutines end at the head matmul — prefill produces
/// `(prefill_len, vocab)` logits, decode `(1, vocab)` — and the head weight
/// interns once (the weight-seed invariant: both subroutines consume the
/// same W id).
#[test]
fn gguf_lm_head_epilogue_cached_lowering() {
    let gguf = synth_gguf_with_epilogue();
    let mut graph = gguf.extract_model_graph(8).expect("graph");
    graph.max_seq_len = Some(8);
    let program = sdac_compiler::lower_dispatch(&graph, &cfg()).expect("lowers");
    assert_eq!(program.subroutines.len(), 2);
    let prefill_out = program
        .tensor(program.subroutines[0].output)
        .expect("prefill output");
    let decode_out = program
        .tensor(program.subroutines[1].output)
        .expect("decode output");
    assert_eq!((prefill_out.rows, prefill_out.cols), (8, 32));
    assert_eq!((decode_out.rows, decode_out.cols), (1, 32));
    // One shared head weight tensor (and one shared output norm).
    assert_eq!(
        program.tensors.iter().filter(|t| t.name == "w9").count(),
        1,
        "the head weight interns once"
    );
    assert_eq!(
        program.tensors.iter().filter(|t| t.name == "wn8").count(),
        1,
        "the output norm weight interns once"
    );
    let w9 = tensor(&program, "w9");
    assert_eq!(w9.domain, Domain::W);
}

/// The staged values of a type-36 source must land exactly on the
/// requantized ternary set: the per-tensor absmax scale maps
/// {-s, 0, +s} to {0, ±127} at Int8 and {0, ±1} at Ternary, with no
/// rounding loss.
fn assert_ternary(name: &str, vals: &[i32], precision: Precision) {
    let range = match precision {
        Precision::Int8 => 127,
        Precision::Int4 => 7,
        Precision::Ternary => 1,
    };
    let off: Vec<i32> = vals
        .iter()
        .copied()
        .filter(|&v| v != 0 && v.abs() != range)
        .collect();
    assert!(
        off.is_empty(),
        "{name}: staged values must be {{0, ±{range}}}, off-set values: {off:?}"
    );
}

/// The staged bytes of one head-sliced weight tensor: block `h` is the
/// per-head slice of the requantized program matrix (columns for the
/// Q/K/V projections, rows for the output projection), packed
/// independently at `block_addr(h * slice)`.
#[allow(clippy::too_many_arguments)] // one per block-layout field; the alternative is a struct
fn assert_sliced_staged(
    bundle: &Bundle,
    gguf: &GgufFile,
    name: &str,
    gguf_name: &str,
    precision: Precision,
    rows: u32,
    cols: u32,
    heads: u32,
    slice: u32,
    column_sliced: bool,
) {
    let vals = program_matrix_at(gguf, gguf_name, rows, cols, precision);
    assert_ternary(name, &vals, precision);
    let t = tensor(&bundle.program, name);
    let region = bundle.plan.region(t.id).expect("region");
    let (br, bc) = if column_sliced {
        (rows, slice)
    } else {
        (slice, cols)
    };
    for h in 0..heads {
        let mut block = vec![0i32; (br * bc) as usize];
        for i in 0..br {
            for j in 0..bc {
                let (r, c) = if column_sliced {
                    (i, h * slice + j)
                } else {
                    (h * slice + i, j)
                };
                block[i as usize * bc as usize + j as usize] =
                    vals[r as usize * cols as usize + c as usize];
            }
        }
        let want = packed_at(br, bc, &block, precision);
        let base = region.block_addr(h * slice) as usize;
        assert_eq!(
            &bundle.ext_image[base..base + want.len()],
            &want[..],
            "{name} head block {h}"
        );
    }
}

/// The staged bytes of one dense weight tensor: the whole requantized
/// program matrix packed at the region's external address. The region's
/// row stride is the tensor precision's packed width (a ternary tensor's
/// region is ~4x smaller than the same matrix at Int8).
fn assert_dense_staged(
    bundle: &Bundle,
    gguf: &GgufFile,
    name: &str,
    gguf_name: &str,
    precision: Precision,
    rows: u32,
    cols: u32,
) {
    let vals = program_matrix_at(gguf, gguf_name, rows, cols, precision);
    assert_ternary(name, &vals, precision);
    let t = tensor(&bundle.program, name);
    let region = bundle.plan.region(t.id).expect("region");
    assert_eq!(
        region.stride,
        sdac_ir::packed_row_bytes(cols, precision),
        "{name}: the region is sized at the tensor's packing width"
    );
    let want = packed_at(rows, cols, &vals, precision);
    let base = region.ext_addr as usize;
    assert_eq!(
        &bundle.ext_image[base..base + want.len()],
        &want[..],
        "{name}"
    );
}

/// The BitNet fork's ternary type 36 stages through the same pipeline as
/// the other quantized types: every tensor dequantizes to {-s, 0, +s},
/// requantizes losslessly, the staged bytes are the packed
/// program-orientation matrices, and the image-backed golden runs on them.
///
/// The FFN's three weight matrices (all type 36 in this file) stage
/// **ternary** — 4 trits/byte, the region at the 2-bit packing width —
/// while the attention stays Int8 (it sets the model's array precision,
/// which `attention_fit` requires to be Int8; {-s, 0, +s} -> {-127, 0,
/// +127} is lossless there too).
#[test]
fn gguf_bitnet_i2_s_ternary_stages_bit_exact() {
    let gguf = synth_gguf_bitnet();
    let graph = gguf.extract_model_graph(8).expect("graph");
    // The all-type-36 block's FFN stages ternary; the attention stays
    // Int8 (the array-precision derivation).
    assert!(
        graph.layers.iter().any(|l| matches!(
            l,
            sdac_ir::model::LayerSpec::BitNetFFN {
                weight: Precision::Ternary,
                ..
            }
        )),
        "the all-type-36 FFN stages ternary"
    );
    assert!(
        graph
            .layers
            .iter()
            .filter(|l| matches!(l, sdac_ir::model::LayerSpec::FusedAttention { .. }))
            .all(|l| matches!(
                l,
                sdac_ir::model::LayerSpec::FusedAttention {
                    weight: Precision::Int8,
                    ..
                }
            )),
        "the attention stays Int8"
    );
    let (bundle, report) = Bundle::compile_gguf(&cfg(), &graph, &gguf).expect("compile_gguf");
    assert_eq!(report.staged, 8, "7 ternary + the sub-norm weight stage");
    assert_eq!(report.total, 8);
    assert!(report.fallbacks.is_empty(), "{:?}", report.fallbacks);
    // The block carries `ffn_sub_norm.weight`, so the FFN carries the
    // sub-norm (the hidden is normalized before the down projection).
    assert!(
        graph.layers.iter().any(|l| matches!(
            l,
            sdac_ir::model::LayerSpec::BitNetFFN { sub_norm: true, .. }
        )),
        "the FFN carries the sub-norm"
    );

    // Head-sliced projections: Q/K/V column-sliced per head, the output
    // projection row-sliced — Int8 (the attention's precision).
    assert_sliced_staged(
        &bundle,
        &gguf,
        "wq2",
        "blk.0.attn_q.weight",
        Precision::Int8,
        16,
        16,
        4,
        4,
        true,
    );
    assert_sliced_staged(
        &bundle,
        &gguf,
        "wk2",
        "blk.0.attn_k.weight",
        Precision::Int8,
        16,
        8,
        2,
        4,
        true,
    );
    assert_sliced_staged(
        &bundle,
        &gguf,
        "wv2",
        "blk.0.attn_v.weight",
        Precision::Int8,
        16,
        8,
        2,
        4,
        true,
    );
    assert_sliced_staged(
        &bundle,
        &gguf,
        "wo2",
        "blk.0.attn_output.weight",
        Precision::Int8,
        16,
        16,
        4,
        4,
        false,
    );
    // Dense FFN projections: ternary-packed (4 trits/byte, the region at
    // the 2-bit packing width — ~4x smaller than the same matrices at
    // Int8).
    assert_dense_staged(
        &bundle,
        &gguf,
        "wg6",
        "blk.0.ffn_gate.weight",
        Precision::Ternary,
        16,
        32,
    );
    assert_dense_staged(
        &bundle,
        &gguf,
        "wu6",
        "blk.0.ffn_up.weight",
        Precision::Ternary,
        16,
        32,
    );
    assert_dense_staged(
        &bundle,
        &gguf,
        "wd6",
        "blk.0.ffn_down.weight",
        Precision::Ternary,
        32,
        16,
    );

    // ws6 = the `ffn_sub_norm.weight` learned scale: the 1-D [n_ff] vector
    // requantizes to Int8 and lands as the raw bytes of the 1 x ffn
    // Conv1D(K=1) operand (a Dense region, no transpose — like the block
    // norm weights').
    {
        let t = tensor(&bundle.program, "ws6");
        assert_eq!(
            (t.rows, t.cols),
            (1, 32),
            "ws6 is a 1 x ffn sub-norm weight"
        );
        let region = bundle.plan.region(t.id).expect("region");
        let deq = gguf
            .dequantize_named("blk.0.ffn_sub_norm.weight")
            .expect("dequantizes")
            .expect("tensor present");
        let want = packed(1, 32, &requantize(&deq, Precision::Int8));
        let base = region.ext_addr as usize;
        assert_eq!(
            &bundle.ext_image[base..base + want.len()],
            &want[..],
            "ws6 <- blk.0.ffn_sub_norm.weight"
        );
    }

    // The image-backed golden runs on the staged image, and the staged
    // ternary weights change the output (vs the seeded draws).
    let mut img = bundle.ext_image.clone();
    let out = golden_run(&bundle.program, &bundle.plan, &mut img, 0).expect("golden");
    let out_t = bundle
        .program
        .tensor(bundle.program.output())
        .expect("output");
    assert_eq!(out.len(), (out_t.rows * out_t.cols) as usize);
    let seeded = golden_run_seeded(&bundle.program, &cfg()).expect("seeded golden");
    assert_ne!(out, seeded, "the staged weights change the output");
}

/// A metadata-only GGUF stages nothing: every tensor keeps its seeded
/// draw, and the image is exactly the plain `Bundle::compile` staging.
#[test]
fn gguf_metadata_only_keeps_seeded_draws() {
    let mut b = GgufBuilder::new();
    set_meta(&mut b);
    let gguf = GgufFile::parse(&b.finish().expect("gguf bytes")).expect("parses");
    let graph = gguf.extract_model_graph(8).expect("graph");

    let (bundle, report) = Bundle::compile_gguf(&cfg(), &graph, &gguf).expect("compile_gguf");
    assert_eq!(report.staged, 0);
    assert_eq!(report.total, 7);
    assert_eq!(report.fallbacks.len(), 7, "{:?}", report.fallbacks);
    let seeded = Bundle::compile(&cfg(), &graph).expect("seeded compile");
    assert_eq!(bundle.ext_image, seeded.ext_image);
}

/// A partial GGUF stages the tensors it carries and keeps the seeded draws
/// for the rest (the region bytes of a fallback tensor are untouched).
#[test]
fn gguf_partial_falls_back_per_tensor() {
    let mut b = GgufBuilder::new();
    set_meta(&mut b);
    b.add_tensor_quantized(
        "blk.0.attn_q.weight",
        &[16, 16],
        GgmlType::Q8_0,
        &weights(256, 1),
    )
    .expect("attn_q");
    b.add_tensor_quantized(
        "blk.0.ffn_up.weight",
        &[16, 32],
        GgmlType::Q8_0,
        &weights(512, 4),
    )
    .expect("ffn_up");
    let gguf = GgufFile::parse(&b.finish().expect("gguf bytes")).expect("parses");
    let graph = gguf.extract_model_graph(8).expect("graph");

    let (bundle, report) = Bundle::compile_gguf(&cfg(), &graph, &gguf).expect("compile_gguf");
    assert_eq!(report.staged, 2);
    assert_eq!(report.total, 7);
    let mut fallbacks = report.fallbacks.clone();
    fallbacks.sort();
    assert_eq!(
        fallbacks,
        vec!["wd6", "wg6", "wk2", "wo2", "wv2"],
        "{fallbacks:?}"
    );

    // The staged tensors match the full-file staging ...
    let full = Bundle::compile_gguf(&cfg(), &graph, &synth_gguf()).expect("full staging");
    for name in ["wq2", "wu6"] {
        let t = tensor(&bundle.program, name);
        let region = bundle.plan.region(t.id).expect("region");
        let (a, bimg) = (&bundle.ext_image, &full.0.ext_image);
        let size = region.size() as usize;
        assert_eq!(
            a[region.ext_addr as usize..region.ext_addr as usize + size],
            bimg[region.ext_addr as usize..region.ext_addr as usize + size],
            "{name} matches the full staging"
        );
    }
    // ... and the fallback tensors keep the seeded image's bytes.
    let seeded = Bundle::compile(&cfg(), &graph).expect("seeded compile");
    for name in ["wk2", "wv2", "wo2", "wg6", "wd6"] {
        let t = tensor(&bundle.program, name);
        let region = bundle.plan.region(t.id).expect("region");
        let size = region.size() as usize;
        assert_eq!(
            bundle.ext_image[region.ext_addr as usize..region.ext_addr as usize + size],
            seeded.ext_image[region.ext_addr as usize..region.ext_addr as usize + size],
            "{name} keeps the seeded draw"
        );
    }
}

/// A merged `attn_qkv.weight` (plus the `attn_out.weight` naming variant)
/// stages q/k/v by splitting the merged tensor along the output dimension
/// and wo from the fallback name.
#[test]
fn gguf_merged_qkv_and_attn_out_fallback() {
    let d = 16u32;
    let kv_d = 8u32;
    let mut b = GgufBuilder::new();
    set_meta(&mut b);
    // [in, out] = [d, d + 2*kv_d], split q | k | v along the output dim.
    b.add_tensor_quantized(
        "blk.0.attn_qkv.weight",
        &[d, d + 2 * kv_d],
        GgmlType::Q8_0,
        &weights(((d + 2 * kv_d) * d) as usize, 9),
    )
    .expect("attn_qkv");
    b.add_tensor_quantized(
        "blk.0.attn_out.weight",
        &[d, d],
        GgmlType::Q8_0,
        &weights(256, 10),
    )
    .expect("attn_out");
    let gguf = GgufFile::parse(&b.finish().expect("gguf bytes")).expect("parses");
    let graph = gguf.extract_model_graph(8).expect("graph");

    let (bundle, report) = Bundle::compile_gguf(&cfg(), &graph, &gguf).expect("compile_gguf");
    assert_eq!(report.staged, 4, "q/k/v from the split + wo");
    assert_eq!(
        report.fallbacks,
        vec!["wg6", "wu6", "wd6"],
        "{:?}",
        report.fallbacks
    );

    // The requantized *whole* merged tensor (the per-tensor absmax scale
    // spans Q/K/V), split along the output dimension.
    let deq = gguf
        .dequantize_named("blk.0.attn_qkv.weight")
        .expect("dequantizes")
        .expect("present");
    let q = requantize(&deq, Precision::Int8);
    let merged = |i: u32, out: u32| q[i as usize + out as usize * d as usize];

    let program = &bundle.program;
    let plan = &bundle.plan;
    // wq2: column slice [0, d) of the merged output dim.
    let wq = tensor(program, "wq2");
    let region = plan.region(wq.id).expect("wq2 region");
    for h in 0..4u32 {
        let mut block = vec![0i32; 16 * 4];
        for i in 0..16u32 {
            for j in 0..4u32 {
                block[i as usize * 4 + j as usize] = merged(i, h * 4 + j);
            }
        }
        let want = packed(16, 4, &block);
        let base = region.block_addr(h * 4) as usize;
        assert_eq!(
            &bundle.ext_image[base..base + want.len()],
            &want[..],
            "wq2 block {h}"
        );
    }
    // wk2: column slice [d, d + kv_d).
    let wk = tensor(program, "wk2");
    let region = plan.region(wk.id).expect("wk2 region");
    for kv in 0..2u32 {
        let mut block = vec![0i32; 16 * 4];
        for i in 0..16u32 {
            for j in 0..4u32 {
                block[i as usize * 4 + j as usize] = merged(i, d + kv * 4 + j);
            }
        }
        let want = packed(16, 4, &block);
        let base = region.block_addr(kv * 4) as usize;
        assert_eq!(
            &bundle.ext_image[base..base + want.len()],
            &want[..],
            "wk2 block {kv}"
        );
    }
    // wv2: column slice [d + kv_d, d + 2*kv_d).
    let wv = tensor(program, "wv2");
    let region = plan.region(wv.id).expect("wv2 region");
    for kv in 0..2u32 {
        let mut block = vec![0i32; 16 * 4];
        for i in 0..16u32 {
            for j in 0..4u32 {
                block[i as usize * 4 + j as usize] = merged(i, d + kv_d + kv * 4 + j);
            }
        }
        let want = packed(16, 4, &block);
        let base = region.block_addr(kv * 4) as usize;
        assert_eq!(
            &bundle.ext_image[base..base + want.len()],
            &want[..],
            "wv2 block {kv}"
        );
    }
    // wo2 from `attn_out.weight`: row-sliced blocks.
    let wo = tensor(program, "wo2");
    let region = plan.region(wo.id).expect("wo2 region");
    let wo_vals = program_matrix(&gguf, "blk.0.attn_out.weight", 16, 16);
    for h in 0..4u32 {
        let mut block = vec![0i32; 4 * 16];
        for i in 0..4u32 {
            for j in 0..16u32 {
                block[i as usize * 16 + j as usize] =
                    wo_vals[(h * 4 + i) as usize * 16 + j as usize];
            }
        }
        let want = packed(4, 16, &block);
        let base = region.block_addr(h * 4) as usize;
        assert_eq!(
            &bundle.ext_image[base..base + want.len()],
            &want[..],
            "wo2 block {h}"
        );
    }
}

/// A GGUF tensor whose dims disagree with the program tensor's orientation
/// is a hard error (the [in, out] convention is unconditional).
#[test]
fn gguf_orientation_mismatch_is_rejected() {
    let mut b = GgufBuilder::new();
    set_meta(&mut b);
    // attn_q written in the PyTorch (out, in) orientation — 8x16 instead
    // of the required 16x16 ... a non-square mismatch on a square tensor
    // is caught by the dims check.
    b.add_tensor_quantized(
        "blk.0.attn_q.weight",
        &[8, 16],
        GgmlType::Q8_0,
        &weights(128, 1),
    )
    .expect("attn_q");
    let gguf = GgufFile::parse(&b.finish().expect("gguf bytes")).expect("parses");
    let graph = gguf.extract_model_graph(8).expect("graph");
    let err = Bundle::compile_gguf(&cfg(), &graph, &gguf)
        .expect_err("dims mismatch")
        .to_string();
    assert!(
        err.contains("attn_q.weight") && err.contains("dims"),
        "{err}"
    );

    // The transposed (non-square) K projection: [8, 16] instead of [16, 8].
    let mut b = GgufBuilder::new();
    set_meta(&mut b);
    b.add_tensor_quantized(
        "blk.0.attn_k.weight",
        &[8, 16],
        GgmlType::Q4_0,
        &weights(128, 2),
    )
    .expect("attn_k");
    let gguf = GgufFile::parse(&b.finish().expect("gguf bytes")).expect("parses");
    let graph = gguf.extract_model_graph(8).expect("graph");
    let err = Bundle::compile_gguf(&cfg(), &graph, &gguf)
        .expect_err("dims mismatch")
        .to_string();
    assert!(
        err.contains("attn_k.weight") && err.contains("dims"),
        "{err}"
    );
}

/// The seeded staging and the image-backed golden agree: `fill_ext` +
/// `golden::run` reproduce `golden::run_seeded` exactly (the invariant
/// every staged-bundle run relies on).
#[test]
fn seeded_image_matches_run_seeded() {
    let graph = synth_gguf().extract_model_graph(8).expect("graph");
    let program = sdac_compiler::lower(&graph, &cfg()).expect("lowers");
    let plan = build_plan(&program, &cfg()).expect("plans");
    let mut ext = vec![0u8; sdac_compiler::ext_len(&plan)];
    fill_ext(&mut ext, &program, &plan).expect("fills");
    let via_image = golden_run(&program, &plan, &mut ext, 0).expect("image golden");
    let seeded = golden_run_seeded(&program, &cfg()).expect("seeded golden");
    assert_eq!(via_image, seeded);
}
