//! CLI end-to-end (doc §9.6): the `sdac` binary itself.
//!
//! 1. `design` -> `generate` on the repo's block model: the DSE writes
//!    hw_config.toml + reports, and `generate` builds the NPU DAG and emits
//!    SystemVerilog that passes `verilator --lint-only -Wall --sv` (the
//!    lint gate runs inside `generate` and fails the command on any warning).
//! 2. `design` (pinned) -> `compile` -> `verify` -> `serve` on a tiny model:
//!    the bundle round-trips, the harness run is bit-exact against the
//!    golden, and the serve loop answers JSON requests (embeddings, an
//!    explicit input, and error responses for malformed ones).
//! 3. `design` -> `compile` -> `verify` on a synthetic metadata-only GGUF:
//!    the GGUF extraction path feeds the same pipeline.
//! 4. `design` -> `compile` -> `verify` -> `serve` on a synthetic GGUF with
//!    real (in, out)-oriented quantized weights: the staged weights run
//!    bit-exact on the harness and the serve loop answers with exactly the
//!    image-backed golden's output.
//! 5. `design` -> `compile` -> `verify` -> `serve` on a synthetic GGUF whose
//!    every weight is the BitNet fork's ternary type 36 (BitNetI2S): the
//!    same pipeline, with the ternary values requantizing to exactly
//!    {0, ±127}.

use std::io::Write;
use std::path::PathBuf;
use std::process::{Command, Stdio};

fn sdac() -> Command {
    Command::new(env!("CARGO_BIN_EXE_sdac"))
}

fn repo_file(name: &str) -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../..")
        .join(name)
}

/// Per-test scratch dir under the system temp (tests share the process id,
/// so each test gets its own subdir).
fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("sdac_cli_{}", std::process::id()))
        .join(name);
    std::fs::create_dir_all(&dir).expect("scratch dir");
    dir
}

const TINY_TOML: &str = "# Tiny CLI e2e model: one 8x8x8 Int8 matmul + RmsNorm (m=8, n=8).\n\
     [[model]]\nname = \"tiny\"\nseed = 7\n\n\
     [[model.layers]]\nkind = \"MatMul\"\nm = 8\nn = 8\nk = 8\nweight = \"Int8\"\nact = \"Int8\"\n\n\
     [[model.layers]]\nkind = \"RmsNorm\"\nm = 8\nn = 8\n";

#[test]
fn design_then_generate_block_model() {
    let dir = scratch("design_gen");
    let out = dir.join("hw_block.toml");
    let rtl = dir.join("rtl");

    let dse = sdac()
        .args([
            "design",
            "--model",
            repo_file("model_transformer_block.toml")
                .to_str()
                .expect("utf-8 path"),
            "--tech",
            repo_file("tech.toml").to_str().expect("utf-8 path"),
            "--out",
            out.to_str().expect("utf-8 path"),
        ])
        .output()
        .expect("runs sdac design");
    assert!(
        dse.status.success(),
        "design failed: {}",
        String::from_utf8_lossy(&dse.stderr)
    );
    assert!(out.exists(), "hw_config.toml written");
    assert!(dir.join("hw_block.report.json").exists());
    assert!(dir.join("hw_block.report.md").exists());
    let stdout = String::from_utf8_lossy(&dse.stdout);
    assert!(
        stdout.contains("64x64"),
        "only the 64x64 PE shape fits: {stdout}"
    );

    let gen_result = sdac()
        .args([
            "generate",
            "--config",
            out.to_str().expect("utf-8 path"),
            "--out-dir",
            rtl.to_str().expect("utf-8 path"),
        ])
        .output()
        .expect("runs sdac generate");
    assert!(
        gen_result.status.success(),
        "generate failed: {}",
        String::from_utf8_lossy(&gen_result.stderr)
    );
    let top = rtl.join("npu_top.sv");
    assert!(top.exists(), "npu_top.sv emitted");
    // The lint gate ran inside generate (skipped only when verilator is absent).
    let gstdout = String::from_utf8_lossy(&gen_result.stdout);
    let gstderr = String::from_utf8_lossy(&gen_result.stderr);
    assert!(
        gstdout.contains("verilator") || gstderr.contains("verilator not found"),
        "lint gate reported: {gstdout}{gstderr}"
    );
}

#[test]
fn design_compile_verify_serve_tiny_model() {
    let dir = scratch("bundle_flow");
    let model = dir.join("tiny.toml");
    std::fs::write(&model, TINY_TOML).expect("writes tiny.toml");
    let hw = dir.join("hw.toml");
    let bin = dir.join("tiny.sdac-bin");

    // design with pinned PE shape (exercises the HwConstraints pins): the
    // 8x8x8 matmul fits an 8x8 array, and the sweep collapses to that shape.
    let d = sdac()
        .args([
            "design",
            "--model",
            model.to_str().expect("utf-8 path"),
            "--tech",
            repo_file("tech.toml").to_str().expect("utf-8 path"),
            "--out",
            hw.to_str().expect("utf-8 path"),
            "--pe-rows",
            "8",
            "--pe-cols",
            "8",
        ])
        .output()
        .expect("runs sdac design");
    assert!(
        d.status.success(),
        "design failed: {}\n{}",
        String::from_utf8_lossy(&d.stderr),
        String::from_utf8_lossy(&d.stdout)
    );
    let dstdout = String::from_utf8_lossy(&d.stdout);
    assert!(
        dstdout.contains("pinned: pe_rows = 8, pe_cols = 8"),
        "pins echoed: {dstdout}"
    );
    assert!(
        dstdout.contains("8x8 PEs"),
        "the pinned shape was selected: {dstdout}"
    );

    // compile: the bundle artifact.
    let c = sdac()
        .args([
            "compile",
            "--model",
            model.to_str().expect("utf-8 path"),
            "--config",
            hw.to_str().expect("utf-8 path"),
            "--out",
            bin.to_str().expect("utf-8 path"),
        ])
        .output()
        .expect("runs sdac compile");
    assert!(
        c.status.success(),
        "compile failed: {}\n{}",
        String::from_utf8_lossy(&c.stderr),
        String::from_utf8_lossy(&c.stdout)
    );
    assert!(bin.exists(), "the bundle was written");
    // The uop ROM usage report (plan Decision 8): the total + the
    // per-subroutine breakdown, on both compile and verify.
    let cstdout = String::from_utf8_lossy(&c.stdout);
    assert!(
        cstdout.contains("uops (boot "),
        "the compile uop ROM report: {cstdout}"
    );

    // verify: the harness run is bit-exact against the golden.
    let v = sdac()
        .args(["verify", "--bundle", bin.to_str().expect("utf-8 path")])
        .output()
        .expect("runs sdac verify");
    let vstdout = String::from_utf8_lossy(&v.stdout);
    assert!(
        v.status.success(),
        "verify failed: {}\n{vstdout}",
        String::from_utf8_lossy(&v.stderr)
    );
    assert!(
        vstdout.contains("BIT-EXACT"),
        "bit-exact vs golden: {vstdout}"
    );
    assert!(
        vstdout.contains("uop ROM:"),
        "the verify uop ROM report: {vstdout}"
    );
    assert!(
        vstdout.contains("DSE prediction"),
        "the config's DSE prediction is echoed: {vstdout}"
    );

    // serve: one valid request (the bundle's embeddings), then two malformed
    // ones (error responses, the loop keeps going). Each valid request is a
    // full cold boot, so the loop stays to a single run here.
    let mut child = sdac()
        .args(["serve", "--bundle", bin.to_str().expect("utf-8 path")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawns sdac serve");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        writeln!(stdin, "{{}}").expect("writes the embeddings request");
        writeln!(stdin, "{{\"input\": [1, 2, 3]}}").expect("writes the short input");
        writeln!(stdin, "not json").expect("writes the malformed line");
    }
    let served = child.wait_with_output().expect("serve exits at EOF");
    assert!(
        served.status.success(),
        "serve failed: {}\n{}",
        String::from_utf8_lossy(&served.stderr),
        String::from_utf8_lossy(&served.stdout)
    );
    let served_stdout = String::from_utf8_lossy(&served.stdout);
    let lines: Vec<&str> = served_stdout.lines().collect();
    assert_eq!(lines.len(), 3, "one response per request: {:?}", lines);
    let ok: serde_json::Value = serde_json::from_str(lines[0]).expect("response JSON");
    let out = ok["output"].as_array().expect("output array");
    assert_eq!(out.len(), 64, "the 8x8 output tensor");
    assert!(ok["cycles"].as_u64().expect("cycles") > 0);
    assert!(
        lines[1].contains("\"error\""),
        "short input is an error response: {}",
        lines[1]
    );
    assert!(
        lines[2].contains("\"error\""),
        "malformed JSON is an error response: {}",
        lines[2]
    );
}

#[test]
fn design_compile_verify_gguf_model() {
    use sdac_ir::gguf::{GgufBuilder, MetadataValue};

    let dir = scratch("gguf_flow");
    // A metadata-only synthetic GGUF: one block, d=16, 4 heads (d_head=4),
    // ffn=32. extract_model_graph reads the metadata alone, so no tensors
    // are needed (the bundle stages the golden-consistent seeded draws).
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()));
    b.set_kv("llama.block_count", MetadataValue::U32(1));
    b.set_kv("llama.embedding_length", MetadataValue::U32(16));
    b.set_kv("llama.feed_forward_length", MetadataValue::U32(32));
    b.set_kv("llama.attention.head_count", MetadataValue::U32(4));
    let gguf = dir.join("tiny.gguf");
    std::fs::write(&gguf, b.finish().expect("gguf bytes")).expect("writes tiny.gguf");

    let hw = dir.join("hw.toml");
    let d = sdac()
        .args([
            "design",
            "--model",
            gguf.to_str().expect("utf-8 path"),
            "--tech",
            repo_file("tech.toml").to_str().expect("utf-8 path"),
            "--out",
            hw.to_str().expect("utf-8 path"),
            "--seq-len",
            "8",
            "--pe-rows",
            "8",
            "--pe-cols",
            "8",
        ])
        .output()
        .expect("runs sdac design");
    let dstdout = String::from_utf8_lossy(&d.stdout);
    assert!(
        d.status.success(),
        "design failed: {}\n{dstdout}",
        String::from_utf8_lossy(&d.stderr)
    );
    assert!(
        dstdout.contains("(gguf, seq_len 8)"),
        "the GGUF source is echoed: {dstdout}"
    );

    let bin = dir.join("tiny.sdac-bin");
    let c = sdac()
        .args([
            "compile",
            "--model",
            gguf.to_str().expect("utf-8 path"),
            "--config",
            hw.to_str().expect("utf-8 path"),
            "--out",
            bin.to_str().expect("utf-8 path"),
            "--seq-len",
            "8",
        ])
        .output()
        .expect("runs sdac compile");
    assert!(
        c.status.success(),
        "compile failed: {}\n{}",
        String::from_utf8_lossy(&c.stderr),
        String::from_utf8_lossy(&c.stdout)
    );
    assert!(bin.exists(), "the bundle was written");
    let cstdout = String::from_utf8_lossy(&c.stdout);
    assert!(
        cstdout.contains("staged 0/7 weight tensors from the GGUF"),
        "the metadata-only GGUF stages nothing: {cstdout}"
    );
    assert!(
        cstdout.contains("kept seeded draws for: wq2, wk2, wv2, wo2, wg6, wu6, wd6"),
        "the fallback list is echoed: {cstdout}"
    );

    let v = sdac()
        .args(["verify", "--bundle", bin.to_str().expect("utf-8 path")])
        .output()
        .expect("runs sdac verify");
    let vstdout = String::from_utf8_lossy(&v.stdout);
    assert!(
        v.status.success(),
        "verify failed: {}\n{vstdout}",
        String::from_utf8_lossy(&v.stderr)
    );
    assert!(
        vstdout.contains("BIT-EXACT"),
        "the GGUF-derived bundle runs bit-exact: {vstdout}"
    );
}

/// A synthetic GGUF with real weights: one block, d=16, 4 heads with GQA
/// (`head_count_kv = 2`), ffn=32, seq_len=8, with Q8_0 / Q4_0 / TQ2_0 /
/// F16 tensors in the real llama.cpp orientation (`dims = [in, out]`, in
/// fastest). The full pipeline must stage every tensor, run the staged
/// weights bit-exact on the harness, and serve exactly the image-backed
/// golden's output.
#[test]
fn design_compile_verify_serve_gguf_real_weights() {
    use sdac_ir::gguf::{GgmlType, GgufBuilder, MetadataValue};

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

    let dir = scratch("gguf_real_weights");
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()));
    b.set_kv("llama.block_count", MetadataValue::U32(1));
    b.set_kv("llama.embedding_length", MetadataValue::U32(16));
    b.set_kv("llama.feed_forward_length", MetadataValue::U32(32));
    b.set_kv("llama.attention.head_count", MetadataValue::U32(4));
    b.set_kv("llama.attention.head_count_kv", MetadataValue::U32(2));
    // dims = [in_features, out_features], in fastest (llama.cpp); the
    // GQA K/V projections are the non-square [16, 8].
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
        &(0..256).map(|i| (i % 5) as f32 - 2.0).collect::<Vec<f32>>(),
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
    let gguf = dir.join("real.gguf");
    std::fs::write(&gguf, b.finish().expect("gguf bytes")).expect("writes real.gguf");

    let hw = dir.join("hw.toml");
    let d = sdac()
        .args([
            "design",
            "--model",
            gguf.to_str().expect("utf-8 path"),
            "--tech",
            repo_file("tech.toml").to_str().expect("utf-8 path"),
            "--out",
            hw.to_str().expect("utf-8 path"),
            "--seq-len",
            "8",
            "--pe-rows",
            "8",
            "--pe-cols",
            "8",
        ])
        .output()
        .expect("runs sdac design");
    assert!(
        d.status.success(),
        "design failed: {}\n{}",
        String::from_utf8_lossy(&d.stderr),
        String::from_utf8_lossy(&d.stdout)
    );

    let bin = dir.join("real.sdac-bin");
    let c = sdac()
        .args([
            "compile",
            "--model",
            gguf.to_str().expect("utf-8 path"),
            "--config",
            hw.to_str().expect("utf-8 path"),
            "--out",
            bin.to_str().expect("utf-8 path"),
            "--seq-len",
            "8",
        ])
        .output()
        .expect("runs sdac compile");
    let cstdout = String::from_utf8_lossy(&c.stdout);
    assert!(
        c.status.success(),
        "compile failed: {}\n{cstdout}",
        String::from_utf8_lossy(&c.stderr)
    );
    assert!(
        cstdout.contains("staged 7/7 weight tensors from the GGUF"),
        "every weight tensor stages: {cstdout}"
    );

    // verify: the harness run of the *staged* image is bit-exact against
    // the image-backed golden.
    let v = sdac()
        .args(["verify", "--bundle", bin.to_str().expect("utf-8 path")])
        .output()
        .expect("runs sdac verify");
    let vstdout = String::from_utf8_lossy(&v.stdout);
    assert!(
        v.status.success(),
        "verify failed: {}\n{vstdout}",
        String::from_utf8_lossy(&v.stderr)
    );
    assert!(
        vstdout.contains("BIT-EXACT"),
        "the staged GGUF weights run bit-exact: {vstdout}"
    );

    // serve: the embeddings request answers with exactly the golden's
    // output on the bundle's staged image.
    let mut child = sdac()
        .args(["serve", "--bundle", bin.to_str().expect("utf-8 path")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawns sdac serve");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        writeln!(stdin, "{{}}").expect("writes the embeddings request");
    }
    let served = child.wait_with_output().expect("serve exits at EOF");
    assert!(
        served.status.success(),
        "serve failed: {}\n{}",
        String::from_utf8_lossy(&served.stderr),
        String::from_utf8_lossy(&served.stdout)
    );
    let served_stdout = String::from_utf8_lossy(&served.stdout);
    let line = served_stdout
        .lines()
        .find(|l| !l.trim().is_empty())
        .expect("a response line");
    let resp: serde_json::Value = serde_json::from_str(line).expect("response JSON");
    let got = resp["output"].as_array().expect("output array");

    // The in-process golden on the bundle's staged image.
    let bundle = sdac_compiler::bundle::Bundle::from_file(&bin).expect("load bundle");
    let mut img = bundle.ext_image.clone();
    let golden =
        sdac_compiler::golden_run(&bundle.program, &bundle.plan, &mut img, 0).expect("golden");
    assert_eq!(got.len(), golden.len(), "output length");
    for (i, (g, w)) in got.iter().zip(golden.iter()).enumerate() {
        assert_eq!(
            g.as_i64(),
            Some(*w as i64),
            "serve output[{i}] != golden (the staged GGUF weights)"
        );
    }
}

/// A synthetic GGUF whose every weight matrix is the BitNet fork's ternary
/// type 36 (BitNetI2S): one block, d=16, 4 heads with GQA
/// (`head_count_kv = 2`), ffn=32, seq_len=8, RoPE at the BitNet b1.58
/// base (500000), values in {-s, 0, +s} (a
/// multiple of the per-tensor absmax scale, so the type-36 round trip is
/// bit-exact), plus the LM-head epilogue (the final norm + the tied
/// `token_embd` head, so the model output is the vocab-wide logits
/// region). The full pipeline must stage every tensor, run the staged
/// weights bit-exact on the harness, and serve exactly the image-backed
/// golden's output.
#[test]
fn design_compile_verify_serve_gguf_bitnet_ternary() {
    use sdac_ir::gguf::{GgmlType, GgufBuilder, MetadataValue};

    /// Ternary values {-s, 0, +s} for the type-36 quantizer.
    fn ternary(n: usize, s: f32, salt: u32) -> Vec<f32> {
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

    let dir = scratch("gguf_bitnet");
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()));
    b.set_kv("llama.block_count", MetadataValue::U32(1));
    b.set_kv("llama.embedding_length", MetadataValue::U32(16));
    b.set_kv("llama.feed_forward_length", MetadataValue::U32(32));
    b.set_kv("llama.attention.head_count", MetadataValue::U32(4));
    b.set_kv("llama.attention.head_count_kv", MetadataValue::U32(2));
    // RoPE on, at the BitNet b1.58 base: the extracted graph carries
    // rope_dim = d_head = 4 (d = 16 / 4 heads) and the 500000 base, which
    // the design copies into the config and the FREQ ROM bakes in — the
    // verify/serve steps then run the whole pipeline (harness vs golden)
    // at the per-model spectrum.
    b.set_kv("llama.rope.dimension_count", MetadataValue::U32(4));
    b.set_kv("llama.rope.freq_base", MetadataValue::F32(500_000.0));
    // dims = [in_features, out_features], in fastest (llama.cpp); every
    // numel is a multiple of the type's 128-element group.
    let s = 1.5f32;
    for (name, dims, n, salt) in [
        ("blk.0.attn_q.weight", [16u32, 16], 256usize, 1u32),
        ("blk.0.attn_k.weight", [16, 8], 128, 2),
        ("blk.0.attn_v.weight", [16, 8], 128, 3),
        ("blk.0.attn_output.weight", [16, 16], 256, 4),
        ("blk.0.ffn_gate.weight", [16, 32], 512, 7),
        ("blk.0.ffn_up.weight", [16, 32], 512, 5),
        ("blk.0.ffn_down.weight", [32, 16], 512, 6),
    ] {
        b.add_tensor_quantized(name, &dims, GgmlType::BitNetI2S, &ternary(n, s, salt))
            .expect("tensor");
    }
    // The learned per-channel norm weights (F32, the 1-D [n_embd] convention
    // the reference engines use): the extracted graph carries RmsNormW for
    // both, and they stage as the raw-Int8 operands of the Conv1D(K=1)
    // per-channel scale. The block's `ffn_sub_norm.weight` ([n_ff]) does
    // the same for the FFN's hidden sub-norm.
    for (name, n, salt) in [
        ("blk.0.attn_norm.weight", 16u32, 11u32),
        ("blk.0.ffn_norm.weight", 16, 12),
        ("blk.0.ffn_sub_norm.weight", 32, 13),
        // The epilogue: the final norm + the tied LM head ([d, vocab], d
        // fastest — the projection convention, so the staging transpose
        // yields head[i][v] = emb[v][i]). The extracted graph carries the
        // RmsNormW + head-matmul epilogue, and the model output is the
        // vocab-wide Int32 logits region.
        ("output_norm.weight", 16, 14),
    ] {
        let vals: Vec<f32> = (0..n)
            .map(|i| {
                let h = i
                    .wrapping_mul(2654435761)
                    .wrapping_add(salt)
                    .rotate_left(13);
                ((h % 251) as f32 - 125.0) / 64.0
            })
            .collect();
        b.add_tensor_quantized(name, &[n], GgmlType::F32, &vals)
            .expect("norm tensor");
    }
    let emb: Vec<f32> = (0..16 * 32)
        .map(|i| {
            let h = (i as u32)
                .wrapping_mul(2654435761)
                .wrapping_add(15)
                .rotate_left(13);
            ((h % 251) as f32 - 125.0) / 64.0
        })
        .collect();
    b.add_tensor_quantized("token_embd.weight", &[16, 32], GgmlType::F32, &emb)
        .expect("token_embd");
    let gguf = dir.join("bitnet.gguf");
    std::fs::write(&gguf, b.finish().expect("gguf bytes")).expect("writes bitnet.gguf");

    let hw = dir.join("hw.toml");
    let d = sdac()
        .args([
            "design",
            "--model",
            gguf.to_str().expect("utf-8 path"),
            "--tech",
            repo_file("tech.toml").to_str().expect("utf-8 path"),
            "--out",
            hw.to_str().expect("utf-8 path"),
            "--seq-len",
            "8",
            "--pe-rows",
            "8",
            "--pe-cols",
            "8",
        ])
        .output()
        .expect("runs sdac design");
    assert!(
        d.status.success(),
        "design failed: {}\n{}",
        String::from_utf8_lossy(&d.stderr),
        String::from_utf8_lossy(&d.stdout)
    );

    let bin = dir.join("bitnet.sdac-bin");
    let c = sdac()
        .args([
            "compile",
            "--model",
            gguf.to_str().expect("utf-8 path"),
            "--config",
            hw.to_str().expect("utf-8 path"),
            "--out",
            bin.to_str().expect("utf-8 path"),
            "--seq-len",
            "8",
        ])
        .output()
        .expect("runs sdac compile");
    let cstdout = String::from_utf8_lossy(&c.stdout);
    assert!(
        c.status.success(),
        "compile failed: {}\n{cstdout}",
        String::from_utf8_lossy(&c.stderr)
    );
    assert!(
        cstdout.contains("staged 12/12 weight tensors from the GGUF"),
        "every ternary weight tensor + norm weight + epilogue stages: {cstdout}"
    );

    // verify: the harness run of the *staged* image is bit-exact against
    // the image-backed golden.
    let v = sdac()
        .args(["verify", "--bundle", bin.to_str().expect("utf-8 path")])
        .output()
        .expect("runs sdac verify");
    let vstdout = String::from_utf8_lossy(&v.stdout);
    assert!(
        v.status.success(),
        "verify failed: {}\n{vstdout}",
        String::from_utf8_lossy(&v.stderr)
    );
    assert!(
        vstdout.contains("BIT-EXACT"),
        "the staged BitNetI2S weights run bit-exact: {vstdout}"
    );

    // serve: the embeddings request answers with exactly the golden's
    // output on the bundle's staged image.
    let mut child = sdac()
        .args(["serve", "--bundle", bin.to_str().expect("utf-8 path")])
        .stdin(Stdio::piped())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawns sdac serve");
    {
        let mut stdin = child.stdin.take().expect("stdin");
        writeln!(stdin, "{{}}").expect("writes the embeddings request");
    }
    let served = child.wait_with_output().expect("serve exits at EOF");
    assert!(
        served.status.success(),
        "serve failed: {}\n{}",
        String::from_utf8_lossy(&served.stderr),
        String::from_utf8_lossy(&served.stdout)
    );
    let served_stdout = String::from_utf8_lossy(&served.stdout);
    let line = served_stdout
        .lines()
        .find(|l| !l.trim().is_empty())
        .expect("a response line");
    let resp: serde_json::Value = serde_json::from_str(line).expect("response JSON");
    let got = resp["output"].as_array().expect("output array");

    // The in-process golden on the bundle's staged image.
    let bundle = sdac_compiler::bundle::Bundle::from_file(&bin).expect("load bundle");
    let mut img = bundle.ext_image.clone();
    let golden =
        sdac_compiler::golden_run(&bundle.program, &bundle.plan, &mut img, 0).expect("golden");
    assert_eq!(got.len(), golden.len(), "output length");
    for (i, (g, w)) in got.iter().zip(golden.iter()).enumerate() {
        assert_eq!(
            g.as_i64(),
            Some(*w as i64),
            "serve output[{i}] != golden (the staged BitNetI2S weights)"
        );
    }
}
