//! Unit tests for the GGUF v2/v3 reader: synthetic binaries for every
//! supported tensor type (F32, F16, BF16, Q8_0, Q4_0, Q4_1, TQ1_0,
//! TQ2_0, I2_S, BitNetI2S), container/KV parsing, model extraction, the
//! tokenizer, and the requantization helpers.

use super::*;
use crate::model::{LayerSpec, Precision, pack_weights};

/// A deterministic value pattern in [-1, 1] (steps of 0.02, hitting the
/// endpoints and zero).
fn vals(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 37) % 101) as f32 / 50.0 - 1.0)
        .collect()
}

// ---------------------------------------------------------------------------
// f16 / bf16
// ---------------------------------------------------------------------------

#[test]
fn f16_round_trip() {
    // Exactly representable values round-trip bit-exactly.
    for x in [
        0.0f32,
        1.0,
        -1.0,
        0.5,
        -0.5,
        2.0,
        -2.0,
        65504.0, // max finite f16
        -65504.0,
        6.1035156e-5, // min subnormal
        -6.1035156e-5,
        1.0 / 1024.0,
    ] {
        let h = f32_to_f16(x);
        assert_eq!(f16_to_f32(h), x, "f16 round trip of {x}");
    }
    // inf / nan
    assert_eq!(f16_to_f32(f32_to_f16(f32::INFINITY)), f32::INFINITY);
    assert_eq!(f16_to_f32(f32_to_f16(f32::NEG_INFINITY)), f32::NEG_INFINITY);
    assert!(f16_to_f32(f32_to_f16(f32::NAN)).is_nan());
    // f32 subnormals underflow to zero
    assert_eq!(f16_to_f32(f32_to_f16(1.0e-40)), 0.0);
    // rounding: the f16 ulp at 1.0 is 2^-10; ties round to the even
    // mantissa. 1 + 2^-11 is the tie between mantissa 0 (even) and 1:
    // it rounds down to 1.0. 1 + 3*2^-11 is the tie between mantissa 1
    // and 2 (even): it rounds up to mantissa 2.
    assert_eq!(f32_to_f16(1.0 + 1.0 / 2048.0), 0x3C00); // tie -> even (1.0)
    assert_eq!(f32_to_f16(1.0 + 3.0 / 2048.0), 0x3C02); // tie -> even (1 + 2 ulp)
    assert_eq!(f32_to_f16(1.0 + 2.0 / 2048.0), 0x3C01); // exact 1 ulp
    // subnormal normalization: 2^-15 is the smallest f16 normal
    assert_eq!(f16_to_f32(0x0400), 2.0f32.powi(-14));
    // and a subnormal value
    assert!((f16_to_f32(0x0001) - 2.0f32.powi(-24)).abs() < 1e-12);
}

#[test]
fn bf16_round_trip() {
    // Values exactly representable in bfloat16 (8 mantissa bits).
    for x in [0.0f32, 1.0, -1.0, 0.5, 3.25, -13.75, 0.001953125, -2048.0] {
        let b = f32_to_bf16(x);
        let back = bf16_to_f32(b);
        assert_eq!(back, x, "bf16 round trip of {x}");
    }
    // Truncation (not rounding): 1 + 2^-9 truncates to 1.0.
    assert_eq!(bf16_to_f32(f32_to_bf16(1.0 + 2.0f32.powi(-9))), 1.0);
    // A value beyond the 8-bit mantissa is not exact (relative error
    // bounded by 2^-8).
    let x = 1.234567f32;
    let back = bf16_to_f32(f32_to_bf16(x));
    assert!((back - x).abs() / x < 2.0f32.powi(-8) + 1e-6);
}

// ---------------------------------------------------------------------------
// Hand-crafted block layouts (pins the nibble/bit order per type)
// ---------------------------------------------------------------------------

#[test]
fn q8_0_hand_crafted() {
    let mut blk = Vec::new();
    blk.extend_from_slice(&f32_to_f16(0.5).to_le_bytes()); // d = 0.5
    let mut qs = [0i8; 32];
    qs[0] = 100;
    qs[31] = -128;
    for q in qs {
        blk.push(q as u8);
    }
    let out = dequant_q8_0(&blk);
    assert_eq!(out.len(), 32);
    assert_eq!(out[0], 50.0); // 100 * 0.5
    assert_eq!(out[31], -64.0); // -128 * 0.5
    assert_eq!(out[1], 0.0);
}

#[test]
fn q4_0_hand_crafted() {
    // d = 1.0; byte 0 = 0x21 -> low nibble 1 (element 0), high nibble 2
    // (element 16); value = (nibble - 8) * d.
    let mut blk = Vec::new();
    blk.extend_from_slice(&f32_to_f16(1.0).to_le_bytes());
    blk.push(0x21);
    blk.extend(std::iter::repeat(0x88).take(15)); // nibbles 8 -> value 0
    let out = dequant_q4_0(&blk);
    assert_eq!(out.len(), 32);
    assert_eq!(out[0], -7.0); // (1 - 8) * 1
    assert_eq!(out[16], -6.0); // (2 - 8) * 1
    assert_eq!(out[1], 0.0); // (8 - 8) * 1
    assert_eq!(out[31], 0.0);
}

#[test]
fn q4_1_hand_crafted() {
    // d = 1.0, m = 2.0; byte 0 = 0x43 -> low nibble 3 (element 0), high
    // nibble 4 (element 16); value = nibble * d + m.
    let mut blk = Vec::new();
    blk.extend_from_slice(&f32_to_f16(1.0).to_le_bytes());
    blk.extend_from_slice(&f32_to_f16(2.0).to_le_bytes());
    blk.push(0x43);
    blk.extend(std::iter::repeat(0).take(15));
    let out = dequant_q4_1(&blk);
    assert_eq!(out.len(), 32);
    assert_eq!(out[0], 5.0); // 3 * 1 + 2
    assert_eq!(out[16], 6.0); // 4 * 1 + 2
    assert_eq!(out[1], 2.0); // 0 * 1 + 2
}

#[test]
fn i2_s_hand_crafted() {
    // d = 1.5; codes 0,1,2,3 -> 0, 1, -2, -1 (two's complement).
    let mut blk = Vec::new();
    blk.extend_from_slice(&f32_to_f16(1.5).to_le_bytes());
    blk.push(0b11_10_01_00);
    blk.extend(std::iter::repeat(0).take(63));
    let out = dequant_i2_s(&blk);
    assert_eq!(out.len(), 256);
    assert_eq!(out[0], 0.0);
    assert_eq!(out[1], 1.5);
    assert_eq!(out[2], -3.0);
    assert_eq!(out[3], -1.5);
    assert_eq!(out[4], 0.0); // code 0
}

#[test]
fn tq1_0_hand_crafted() {
    // d = 1.0; pair 0 code 5 -> (-1, 0); pair 1 code 4 -> (1, 1).
    // 3 bits per pair, LSB-first: byte 0 = 5 | (4 << 3) = 0x25.
    let mut blk = Vec::new();
    blk.extend_from_slice(&f32_to_f16(1.0).to_le_bytes());
    blk.push(0x25);
    blk.extend(std::iter::repeat(0).take(47)); // code 0 -> (0, 0)
    let out = dequant_tq1_0(&blk);
    assert_eq!(out.len(), 256);
    assert_eq!(out[0], -1.0);
    assert_eq!(out[1], 0.0);
    assert_eq!(out[2], 1.0);
    assert_eq!(out[3], 1.0);
    assert_eq!(out[4], 0.0);
}

#[test]
fn tq2_0_hand_crafted() {
    // d = 2.0; codes 0,1,2,3 -> (c - 1) * d = -2, 0, 2, 4.
    let mut blk = Vec::new();
    blk.extend_from_slice(&f32_to_f16(2.0).to_le_bytes());
    blk.push(0b11_10_01_00);
    blk.extend(std::iter::repeat(0).take(63)); // code 0 -> -2
    let out = dequant_tq2_0(&blk);
    assert_eq!(out.len(), 256);
    assert_eq!(out[0], -2.0);
    assert_eq!(out[1], 0.0);
    assert_eq!(out[2], 2.0);
    assert_eq!(out[3], 4.0);
    assert_eq!(out[4], -2.0);
}

// ---------------------------------------------------------------------------
// Synthetic GGUF round trips: quantize -> build -> parse -> dequantize
// ---------------------------------------------------------------------------

#[test]
fn synthetic_round_trip_all_types() {
    // (type, tolerance) for values in [-1, 1].
    let cases: [(GgmlType, f32); 10] = [
        (GgmlType::F32, 0.0),
        (GgmlType::F16, 1e-3),
        (GgmlType::BF16, 1e-2),
        (GgmlType::Q8_0, 0.01),
        (GgmlType::Q4_0, 0.1),
        (GgmlType::Q4_1, 0.1),
        (GgmlType::I2_S, 0.6),
        (GgmlType::TQ1_0, 0.6),
        (GgmlType::TQ2_0, 0.6),
        // Ternary: round-to-nearest trit of x / absmax, so <= 0.5 error.
        (GgmlType::BitNetI2S, 0.5),
    ];
    for (dtype, tol) in cases {
        let n = match dtype {
            // BitNetI2S has no `block()` entry: its groups are 128 elements.
            GgmlType::BitNetI2S => 256,
            other => match other.block() {
                Some((block, _)) => 2 * block as usize,
                None => 64,
            },
        };
        let x = vals(n);
        let bytes = quantize_gguf(&x, dtype).expect("quantize");

        // The builder + parser must reproduce exactly the dequantized
        // bytes (container correctness), and the dequantized values must
        // stay within the quantization tolerance.
        let mut b = GgufBuilder::new();
        b.add_tensor("t.weight", &[n as u32], dtype, bytes.clone())
            .expect("add tensor");
        let file = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
        let info = file.tensor("t.weight").expect("tensor info");
        assert_eq!(info.dtype, dtype);
        assert_eq!(info.dims, vec![n as u32]);
        let got = file.dequantize(info).expect("dequantize");
        let direct = dequantize_bytes(dtype, &bytes, n as u64).expect("direct");
        assert_eq!(got, direct, "{dtype:?}: parser vs direct dequant");
        for (i, (&g, &xi)) in got.iter().zip(x.iter()).enumerate() {
            assert!(
                (g - xi).abs() <= tol + 1e-6,
                "{dtype:?}: element {i}: {g} vs {xi} (tol {tol})"
            );
        }
    }
}

#[test]
fn synthetic_multidim_tensor() {
    // A (rows, cols) matrix tensor: dims = [cols, rows] (GGUF order,
    // dims[0] fastest); the matrix view must line up.
    let (rows, cols) = (4usize, 8usize);
    let n = rows * cols;
    let x = vals(n);
    let bytes = quantize_q8_0(&x);
    let mut b = GgufBuilder::new();
    b.add_tensor(
        "blk.0.attn_q.weight",
        &[cols as u32, rows as u32],
        GgmlType::Q8_0,
        bytes,
    )
    .expect("add tensor");
    let file = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let info = file.tensor("blk.0.attn_q.weight").expect("info");
    assert_eq!(info.shape(), (rows as u64, cols as u64));
    let got = file.dequantize(info).expect("dequantize");
    // Row 1 of the matrix view = elements [cols .. 2*cols).
    let row = &got[cols..2 * cols];
    for (i, &g) in row.iter().enumerate() {
        let xi = x[cols + i];
        assert!((g - xi).abs() <= 0.01 + 1e-6, "row 1 col {i}: {g} vs {xi}");
    }
}

// ---------------------------------------------------------------------------
// BitNetI2S (the BitNet fork's ternary type, ggml id 36)
// ---------------------------------------------------------------------------

#[test]
fn bitnet_i2_s_plane_order_and_scale_tail() {
    // Hand-built 128-element tensor: scale 1.5 as the first f32 of the
    // 32-byte tail; byte 0 = 0b10_01_10_00 (plane p=0 code 2 -> +1.5 at
    // element 0; p=1 code 1 -> 0 at element 32; p=2 code 2 -> +1.5 at
    // element 64; p=3 code 0 -> -1.5 at element 96); every other byte is
    // 0 (code 0 -> -1.5). The 4x32-plane ordering is pinned by elements
    // 1..=31: a "4 consecutive elements per byte" reading would put
    // 0/+1.5 at elements 1/2 instead of -1.5.
    let scale = 1.5f32;
    let mut data = vec![0u8; 128 / 4 + 32];
    data[0] = 0b10_01_10_00;
    data[32..36].copy_from_slice(&scale.to_le_bytes());
    // Junk in the rest of the tail must be ignored.
    for (i, b) in data[36..].iter_mut().enumerate() {
        *b = 0xA5 ^ i as u8;
    }
    let mut b = GgufBuilder::new();
    b.add_tensor("t.weight", &[128], GgmlType::BitNetI2S, data)
        .expect("add");
    let file = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let info = file.tensor("t.weight").expect("info");
    let got = file.dequantize(info).expect("dequantize");
    assert_eq!(got.len(), 128);
    for (i, &g) in got.iter().enumerate() {
        let expected = match i {
            0 | 64 => scale,
            32 => 0.0,
            _ => -scale,
        };
        assert_eq!(g, expected, "element {i}");
    }
}

#[test]
fn bitnet_i2_s_ternary_round_trip() {
    // Ternary values {-s, 0, +s} round-trip bit-exactly: the quantizer
    // writes the absmax scale as the first f32 of the tail and codes the
    // trits {-1, 0, +1} as {0, 1, 2}.
    let s = 2.16316f32;
    let x: Vec<f32> = (0..256)
        .map(|i| match i % 3 {
            0 => -s,
            1 => 0.0,
            _ => s,
        })
        .collect();
    let bytes = quantize_bitnet_i2_s(&x).expect("quantize");
    assert_eq!(bytes.len(), 256 / 4 + 32);
    let mut scale_bytes = [0u8; 4];
    scale_bytes.copy_from_slice(&bytes[256 / 4..256 / 4 + 4]);
    assert_eq!(f32::from_le_bytes(scale_bytes), s);
    assert!(
        bytes[256 / 4 + 4..].iter().all(|&b| b == 0),
        "tail padding must be zero"
    );
    let got = dequantize_bytes(GgmlType::BitNetI2S, &bytes, 256).expect("dequant");
    assert_eq!(got, x);
}

#[test]
fn bitnet_i2_s_size_rules() {
    // Sizing follows the declared format: numel/4 + 32 bytes, numel a
    // multiple of 4.
    let info = TensorInfo {
        name: "t".into(),
        dims: vec![6],
        dtype: GgmlType::BitNetI2S,
        offset: 0,
    };
    let err = info.byte_len().expect_err("numel % 4 != 0").to_string();
    assert!(err.contains("divisible by 4"), "{err}");
    let info = TensorInfo {
        name: "t".into(),
        dims: vec![132],
        dtype: GgmlType::BitNetI2S,
        offset: 0,
    };
    assert_eq!(info.byte_len().expect("len"), 132 / 4 + 32);
    // Dequantization, however, requires whole 128-element groups (the
    // reference kernels process groups, not ragged tails).
    let mut b = GgufBuilder::new();
    b.add_tensor("t", &[132], GgmlType::BitNetI2S, vec![0u8; 132 / 4 + 32])
        .expect("add");
    let file = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let info = file.tensor("t").expect("info");
    let err = file.dequantize(info).expect_err("ragged").to_string();
    assert!(err.contains("128"), "{err}");
    // The builder's quantizer rejects non-multiples of 128 too.
    let err = quantize_bitnet_i2_s(&vec![0.0f32; 130])
        .expect_err("ragged")
        .to_string();
    assert!(err.contains("128"), "{err}");
}

// ---------------------------------------------------------------------------
// Container / metadata
// ---------------------------------------------------------------------------

#[test]
fn container_all_metadata_types() {
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()))
        .set_kv("general.name", MetadataValue::Str("test".into()))
        .set_kv("general.file_type", MetadataValue::U32(7))
        .set_kv("general.alignment", MetadataValue::U64(32))
        .set_kv("llama.block_count", MetadataValue::U32(2))
        .set_kv("llama.leaf", MetadataValue::Bool(true))
        .set_kv("llama.tiny", MetadataValue::I8(-3))
        .set_kv("llama.pos_i8", MetadataValue::I8(7))
        .set_kv("llama.small", MetadataValue::U16(65535))
        .set_kv("llama.s16", MetadataValue::I16(-300))
        .set_kv("llama.s32", MetadataValue::I32(-70000))
        .set_kv("llama.f32", MetadataValue::F32(1.5))
        .set_kv("llama.f64", MetadataValue::F64(-2.25))
        .set_kv("llama.u64", MetadataValue::U64(1u64 << 40))
        .set_kv("llama.i64", MetadataValue::I64(-(1i64 << 40)))
        .set_kv(
            "tokenizer.ggml.tokens",
            MetadataValue::Array(vec![
                MetadataValue::Str("a".into()),
                MetadataValue::Str("b".into()),
            ]),
        )
        .set_kv(
            "tokenizer.ggml.scores",
            MetadataValue::Array(vec![MetadataValue::F32(-1.0), MetadataValue::F32(-2.0)]),
        );
    let bytes = b.finish().expect("finish");
    let f = GgufFile::parse(&bytes).expect("parse");
    assert_eq!(f.version(), 3);
    assert_eq!(f.alignment(), 32);
    assert_eq!(
        f.get("general.architecture")
            .and_then(MetadataValue::as_str),
        Some("llama")
    );
    assert_eq!(
        f.get("llama.block_count").and_then(MetadataValue::as_u32),
        Some(2)
    );
    assert_eq!(
        f.get("llama.leaf").and_then(MetadataValue::as_bool),
        Some(true)
    );
    // Negative integers do not convert to u64 (no silent wrap).
    assert_eq!(f.get("llama.tiny").and_then(MetadataValue::as_u64), None);
    assert_eq!(
        f.get("llama.pos_i8").and_then(MetadataValue::as_u64),
        Some(7)
    );
    assert_eq!(
        f.get("llama.small").and_then(MetadataValue::as_u64),
        Some(65535)
    );
    assert_eq!(f.get("llama.s16").and_then(MetadataValue::as_u64), None);
    assert_eq!(
        f.get("llama.f32").and_then(MetadataValue::as_f32),
        Some(1.5)
    );
    assert_eq!(
        f.get("llama.f64").and_then(MetadataValue::as_f32),
        Some(-2.25)
    );
    assert_eq!(
        f.get("llama.u64").and_then(MetadataValue::as_u64),
        Some(1u64 << 40)
    );
    assert_eq!(
        f.get("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_str_array),
        Some(vec!["a", "b"])
    );
    assert_eq!(
        f.get("tokenizer.ggml.scores")
            .and_then(MetadataValue::as_f32_array),
        Some(vec![-1.0, -2.0])
    );
}

#[test]
fn multi_tensor_alignment_and_offsets() {
    // Three tensors of different types/sizes with alignment 64: every
    // offset must land inside the padded data section.
    let f32_vals = vals(16);
    let q8_vals = vals(64);
    let tq2_vals = vals(256);
    let mut b = GgufBuilder::new().with_alignment(64);
    b.set_kv("general.architecture", MetadataValue::Str("x".into()))
        .set_kv("general.alignment", MetadataValue::U64(64));
    b.add_tensor("a.f32", &[16], GgmlType::F32, quantize_f32(&f32_vals))
        .expect("a");
    b.add_tensor("b.q8", &[64], GgmlType::Q8_0, quantize_q8_0(&q8_vals))
        .expect("b");
    b.add_tensor("c.tq2", &[256], GgmlType::TQ2_0, quantize_tq2_0(&tq2_vals))
        .expect("c");
    let bytes = b.finish().expect("finish");
    let f = GgufFile::parse(&bytes).expect("parse");
    assert_eq!(f.alignment(), 64);
    // The data section starts at a 64-byte file boundary (tensor offsets
    // are relative to it).
    assert_eq!(f.data_start() % 64, 0);
    let a = f.tensor("a.f32").expect("a");
    assert_eq!(a.offset, 0);
    let bq = f.tensor("b.q8").expect("b");
    assert_eq!(bq.offset, 64); // 16 * 4 = 64 bytes
    let cq = f.tensor("c.tq2").expect("c");
    assert_eq!(cq.offset, 64 + 68); // 64 weights -> 2 blocks * 34 bytes
    // Round-trip each.
    for name in ["a.f32", "b.q8", "c.tq2"] {
        let info = f.tensor(name).expect(name);
        let _ = f.dequantize(info).expect(name);
    }
    // The data section covers every tensor.
    let last_end = cq.offset + cq.byte_len().expect("len");
    assert_eq!(f.data.len() as u64, last_end);
}

#[test]
fn parse_errors() {
    // Bad magic.
    let mut bytes = GgufBuilder::new().finish().expect("finish");
    bytes[0] ^= 0xFF;
    assert!(GgufFile::parse(&bytes).is_err());

    // v2 parses (v2/v3 share the layout; only v1 used u32 dims).
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("x".into()));
    let mut bytes = b.finish().expect("finish");
    bytes[4..8].copy_from_slice(&2u32.to_le_bytes());
    let f = GgufFile::parse(&bytes).expect("v2 parses");
    assert_eq!(f.version(), 2);

    // v1 is rejected (u32 dims, dropped by llama.cpp as well).
    let mut bytes = b.finish().expect("finish");
    bytes[4..8].copy_from_slice(&1u32.to_le_bytes());
    let err = GgufFile::parse(&bytes).expect_err("v1").to_string();
    assert!(err.contains("v1"), "{err}");

    // A version newer than the reader is rejected.
    let mut bytes = b.finish().expect("finish");
    bytes[4..8].copy_from_slice(&4u32.to_le_bytes());
    let err = GgufFile::parse(&bytes).expect_err("v4").to_string();
    assert!(err.contains("version"), "{err}");

    // Dims are written as u64 (the v2+ layout).
    let mut b = GgufBuilder::new();
    b.add_tensor("t", &[4], GgmlType::F32, vec![0u8; 16])
        .expect("add");
    let mut bytes = b.finish().expect("finish");
    // Descriptor layout: name_len u64 | name | n_dims u32 | dim u64 | ...
    // With no KV pairs the descriptor starts at byte 24 (the header); the
    // single tensor's dim follows the 1-byte name "t".
    let dim_at = 24 + 8 + 1 + 4;
    assert_eq!(
        u64::from_le_bytes(bytes[dim_at..dim_at + 8].try_into().expect("8 bytes")),
        4
    );
    // A dim wider than u32 is rejected (the reader stores dims as u32).
    bytes[dim_at..dim_at + 8].copy_from_slice(&(u32::MAX as u64 + 1).to_le_bytes());
    let err = GgufFile::parse(&bytes).expect_err("dim > u32").to_string();
    assert!(err.contains("u32::MAX"), "{err}");

    // Truncated file.
    let bytes = GgufBuilder::new().finish().expect("finish");
    assert!(GgufFile::parse(&bytes[..bytes.len() - 4]).is_err());

    // Tensor data running past the data section.
    let mut b = GgufBuilder::new();
    b.add_tensor("t", &[4], GgmlType::F32, vec![0u8; 16])
        .expect("add");
    let mut bytes = b.finish().expect("finish");
    // Corrupt the offset of the single tensor descriptor: the descriptor
    // sits right after the (empty) KV store; easiest is to truncate the
    // data section instead.
    bytes.truncate(bytes.len() - 8);
    assert!(GgufFile::parse(&bytes).is_err());

    // A tensor whose data size disagrees with dims x dtype (and a
    // non-divisible block size on top).
    let mut b = GgufBuilder::new();
    assert!(
        b.add_tensor("t", &[33], GgmlType::Q8_0, vec![0u8; 34])
            .is_err()
    );
}

// ---------------------------------------------------------------------------
// Model extraction
// ---------------------------------------------------------------------------

fn dense_meta(b: &mut GgufBuilder) {
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()))
        .set_kv("llama.block_count", MetadataValue::U32(2))
        .set_kv("llama.embedding_length", MetadataValue::U32(64))
        .set_kv("llama.feed_forward_length", MetadataValue::U32(128))
        .set_kv("llama.attention.head_count", MetadataValue::U32(4))
        .set_kv("llama.attention.head_count_kv", MetadataValue::U32(2))
        .set_kv("llama.rope.dimension_count", MetadataValue::U32(8));
}

#[test]
fn extract_dense_block_graph() {
    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(16).expect("extract");
    assert_eq!(g.name, "llama");
    assert_eq!(g.seed, 7);

    let block = vec![
        LayerSpec::ResidualSave { slot: 0 },
        LayerSpec::RmsNorm { m: 16, n: 64 },
        LayerSpec::FusedAttention {
            m: 16,
            d: 64,
            heads: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: Some(2),
            rope_dim: Some(8),
        },
        LayerSpec::ResidualAdd { slot: 0 },
        LayerSpec::ResidualSave { slot: 1 },
        LayerSpec::RmsNorm { m: 16, n: 64 },
        // No `ffn_sub_norm.weight` in the file: the plain gated FFN.
        LayerSpec::BitNetFFN {
            m: 16,
            d: 64,
            ffn: 128,
            weight: Precision::Int8,
            act: Precision::Int8,
            sub_norm: false,
        },
        LayerSpec::ResidualAdd { slot: 1 },
    ];
    let mut expected = Vec::new();
    expected.extend(block.clone());
    expected.extend(block);
    assert_eq!(g.layers, expected);
    g.validate().expect("valid graph");
    // The graph must chain: input (16, 64), output (16, 64).
    assert_eq!(g.input_shape(), (16, 64));
    assert_eq!(g.output_shape(), (16, 64));
    // No `rope.freq_base` in the file: the Llama-convention default.
    assert_eq!(g.rope_freq_base, crate::fp::ROPE_THETA_BASE);
}

#[test]
fn extract_rope_freq_base() {
    // The base rides `rope.freq_base` (the GGUF float; BitNet b1.58 uses
    // 500000) into the graph's `rope_freq_base` — the FREQ ROM the pipe
    // builds and the golden rotates at.
    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    b.set_kv("llama.rope.freq_base", MetadataValue::F32(500_000.0));
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(16).expect("extract");
    assert_eq!(g.rope_freq_base, 500_000.0);
    g.validate().expect("valid graph");

    // A non-float value for the key is rejected (the spec carries it as a
    // float; a mis-typed key is a file bug, not a silent default).
    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    b.set_kv("llama.rope.freq_base", MetadataValue::U32(500_000));
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    assert!(f.extract_model_graph(16).is_err());

    // Out-of-range bases are rejected (the FREQ ROM's 34-bit bound:
    // base >= 1.0 keeps every frequency <= the base-invariant pair-0 one).
    for bad in [0.5f32, 0.0] {
        let mut b = GgufBuilder::new();
        dense_meta(&mut b);
        b.set_kv("llama.rope.freq_base", MetadataValue::F32(bad));
        let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
        assert!(f.extract_model_graph(16).is_err(), "base {bad}");
    }
}

#[test]
fn extract_lm_head_epilogue() {
    // The epilogue: `output_norm.weight` + a head table extend the graph to
    // logits — `RmsNormW(output_norm)` then the head matmul (m x vocab,
    // k = d). The head stages through the projection convention (dims = [d,
    // vocab], d fastest), so the tied `token_embd` needs no special
    // orientation.
    let epilogue_layers = |seq: u32, vocab: u32| -> Vec<LayerSpec> {
        vec![
            LayerSpec::RmsNormW {
                m: seq,
                n: 64,
                weight: Precision::Int8,
            },
            LayerSpec::MatMul {
                m: seq,
                n: vocab,
                k: 64,
                weight: Precision::Int8,
                act: Precision::Int8,
            },
        ]
    };

    // Tied head (`token_embd.weight`, the BitNet b1.58 layout).
    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    b.add_tensor_quantized(
        "output_norm.weight",
        &[64],
        GgmlType::F32,
        &vec![0.5f32; 64],
    )
    .expect("output_norm");
    b.add_tensor_quantized(
        "token_embd.weight",
        &[64, 32],
        GgmlType::F32,
        &vec![0.25f32; 64 * 32],
    )
    .expect("token_embd");
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(16).expect("extract");
    assert_eq!(
        &g.layers[g.layers.len() - 2..],
        &epilogue_layers(16, 32)[..]
    );
    assert_eq!(g.output_shape(), (16, 32));
    g.validate().expect("valid graph");

    // Untied head (`output.weight` wins over the tied table).
    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    b.add_tensor_quantized(
        "output_norm.weight",
        &[64],
        GgmlType::F32,
        &vec![0.5f32; 64],
    )
    .expect("output_norm");
    b.add_tensor_quantized(
        "output.weight",
        &[64, 48],
        GgmlType::F32,
        &vec![0.25f32; 64 * 48],
    )
    .expect("output");
    b.add_tensor_quantized(
        "token_embd.weight",
        &[64, 32],
        GgmlType::F32,
        &vec![0.25f32; 64 * 32],
    )
    .expect("token_embd");
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(16).expect("extract");
    // The extraction emits the same layer pair either way; the name
    // preference (output.weight first) lives in the bundle's staging map.
    assert_eq!(
        &g.layers[g.layers.len() - 2..],
        &epilogue_layers(16, 48)[..]
    );

    // No epilogue tensors: the graph keeps the pre-epilogue shape (the last
    // layer is the final block's residual add), and neither tensor alone is
    // enough.
    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(16).expect("extract");
    assert!(matches!(
        g.layers.last(),
        Some(LayerSpec::ResidualAdd { slot: 1 })
    ));
    assert_eq!(g.output_shape(), (16, 64));

    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    b.add_tensor_quantized(
        "output_norm.weight",
        &[64],
        GgmlType::F32,
        &vec![0.5f32; 64],
    )
    .expect("output_norm");
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(16).expect("extract");
    assert!(
        !g.layers
            .iter()
            .any(|l| matches!(l, LayerSpec::MatMul { .. })),
        "output_norm alone emits no epilogue"
    );

    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    b.add_tensor_quantized(
        "token_embd.weight",
        &[64, 32],
        GgmlType::F32,
        &vec![0.25f32; 64 * 32],
    )
    .expect("token_embd");
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(16).expect("extract");
    assert!(
        !g.layers
            .iter()
            .any(|l| matches!(l, LayerSpec::MatMul { .. })),
        "token_embd alone emits no epilogue"
    );

    // A mis-shaped head table is a file bug (the staging transpose requires
    // the [in, out] convention): hard error, not a silent mis-compile.
    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    b.add_tensor_quantized(
        "output_norm.weight",
        &[64],
        GgmlType::F32,
        &vec![0.5f32; 64],
    )
    .expect("output_norm");
    b.add_tensor_quantized(
        "token_embd.weight",
        &[32, 64],
        GgmlType::F32,
        &vec![0.25f32; 32 * 64],
    )
    .expect("token_embd");
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let err = f.extract_model_graph(16).expect_err("mis-shaped head");
    assert!(
        err.to_string().contains("token_embd.weight"),
        "error names the tensor: {err}"
    );
}

#[test]
fn extract_ffn_ternary_detection() {
    // The FFN stages ternary when all three of the block's ffn weight
    // tensors are the BitNet fork's type 36 (BitNetI2_S): their per-tensor
    // absmax scale makes {-s, 0, +s} requantize to {-1, 0, +1} losslessly
    // (~4x smaller off-chip image / DMA bandwidth). The decision is per
    // block: a mixed or missing ffn tensor keeps that block's FFN Int8.
    // Attention stays Int8 either way — it sets the model's array
    // precision (`model_precision`), which `attention_fit` requires to be
    // Int8 (and {-s, 0, +s} -> {-127, 0, +127} is lossless anyway).
    let ffn = |weight: Precision, sub_norm: bool| -> LayerSpec {
        LayerSpec::BitNetFFN {
            m: 16,
            d: 64,
            ffn: 128,
            weight,
            act: Precision::Int8,
            sub_norm,
        }
    };
    let type36 = |b: &mut GgufBuilder, blk: u32, sub_norm: bool| {
        for (name, dims) in [
            (format!("blk.{blk}.ffn_gate.weight"), [64u32, 128]),
            (format!("blk.{blk}.ffn_up.weight"), [64, 128]),
            (format!("blk.{blk}.ffn_down.weight"), [128, 64]),
        ] {
            b.add_tensor_quantized(
                &name,
                &dims,
                GgmlType::BitNetI2S,
                &vals((dims[0] * dims[1]) as usize),
            )
            .expect("type-36 tensor");
        }
        if sub_norm {
            b.add_tensor_quantized(
                &format!("blk.{blk}.ffn_sub_norm.weight"),
                &[128],
                GgmlType::F32,
                &vals(128),
            )
            .expect("sub-norm tensor");
        }
    };

    // Block 0's ffn tensors are all type 36 -> Ternary; block 1 carries no
    // ffn tensors at all -> Int8 (the per-block decision). The sub-norm
    // tensor does not affect the decision (it stages as a raw-Int8 Conv1D
    // operand, never the array precision).
    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    type36(&mut b, 0, true);
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(16).expect("extract");
    let ffns: Vec<&LayerSpec> = g
        .layers
        .iter()
        .filter(|l| matches!(l, LayerSpec::BitNetFFN { .. }))
        .collect();
    assert_eq!(
        ffns[0],
        &ffn(Precision::Ternary, true),
        "all-type-36 block 0 stages ternary (with its sub-norm)"
    );
    assert_eq!(
        ffns[1],
        &ffn(Precision::Int8, false),
        "block 1 without ffn tensors stays Int8"
    );
    // Attention is Int8 in both blocks (it sets the array precision).
    assert!(
        g.layers
            .iter()
            .filter(|l| matches!(l, LayerSpec::FusedAttention { .. }))
            .all(|l| matches!(
                l,
                LayerSpec::FusedAttention {
                    weight: Precision::Int8,
                    ..
                }
            )),
        "attention stays Int8"
    );
    g.validate().expect("valid graph");

    // Mixed types (gate/up type 36, down F32) -> Int8: one layer, one
    // weight precision.
    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    for (name, dims) in [
        ("blk.0.ffn_gate.weight", [64u32, 128]),
        ("blk.0.ffn_up.weight", [64, 128]),
    ] {
        b.add_tensor_quantized(
            name,
            &dims,
            GgmlType::BitNetI2S,
            &vals((dims[0] * dims[1]) as usize),
        )
        .expect("type-36 tensor");
    }
    b.add_tensor_quantized(
        "blk.0.ffn_down.weight",
        &[128, 64],
        GgmlType::F32,
        &vals(128 * 64),
    )
    .expect("down as F32");
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(16).expect("extract");
    assert_eq!(
        g.layers
            .iter()
            .find(|l| matches!(l, LayerSpec::BitNetFFN { .. }))
            .map(|l| match l {
                LayerSpec::BitNetFFN { weight, .. } => *weight,
                _ => unreachable!(),
            }),
        Some(Precision::Int8),
        "a mixed-precision block stays Int8"
    );

    // A plain quantized block (Q8_0 everywhere) -> Int8, as before.
    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    for (name, dims) in [
        ("blk.0.ffn_gate.weight", [64u32, 128]),
        ("blk.0.ffn_up.weight", [64, 128]),
        ("blk.0.ffn_down.weight", [128, 64]),
    ] {
        b.add_tensor_quantized(
            name,
            &dims,
            GgmlType::Q8_0,
            &vals((dims[0] * dims[1]) as usize),
        )
        .expect("q8 tensor");
    }
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(16).expect("extract");
    assert_eq!(
        g.layers
            .iter()
            .find(|l| matches!(l, LayerSpec::BitNetFFN { .. }))
            .map(|l| match l {
                LayerSpec::BitNetFFN { weight, .. } => *weight,
                _ => unreachable!(),
            }),
        Some(Precision::Int8),
        "a Q8_0 block stays Int8"
    );
}

#[test]
fn extract_ffn_sub_norm_detection() {
    // The same dense model, but the block carries the learned
    // `ffn_sub_norm.weight` (the BitNet convention): the FFN carries the
    // sub-norm (the hidden is normalized between the gate product and the
    // down projection).
    let mut b = GgufBuilder::new();
    dense_meta(&mut b);
    b.add_tensor_quantized(
        "blk.0.ffn_sub_norm.weight",
        &[128],
        GgmlType::F32,
        &vec![0.5f32; 128],
    )
    .expect("ffn_sub_norm");
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(16).expect("extract");
    let sub_norms = g
        .layers
        .iter()
        .filter_map(|l| match l {
            LayerSpec::BitNetFFN { sub_norm, .. } => Some(*sub_norm),
            _ => None,
        })
        .collect::<Vec<_>>();
    // Detection is per block (as the norm weights'): block 0 carries the
    // tensor, block 1 does not.
    assert_eq!(sub_norms, vec![true, false]);
    g.validate().expect("valid graph");
}

#[test]
fn extract_hybrid_block_graph() {
    let mut b = GgufBuilder::new();
    b.set_kv(
        "general.architecture",
        MetadataValue::Str("qwen3next".into()),
    )
    .set_kv("qwen3next.block_count", MetadataValue::U32(1))
    .set_kv("qwen3next.embedding_length", MetadataValue::U32(64))
    .set_kv("qwen3next.attention.head_count", MetadataValue::U32(4))
    .set_kv("qwen3next.attention.head_count_kv", MetadataValue::U32(2))
    .set_kv("qwen3next.rope.dimension_count", MetadataValue::U32(8))
    .set_kv("qwen3next.linear_conv_kernel_dim", MetadataValue::U32(4));
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let g = f.extract_model_graph(32).expect("extract");
    assert_eq!(g.name, "qwen3next");
    let expected = vec![
        LayerSpec::ResidualSave { slot: 0 },
        LayerSpec::RmsNorm { m: 32, n: 64 },
        LayerSpec::FusedAttention {
            m: 32,
            d: 64,
            heads: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: Some(2),
            rope_dim: Some(8),
        },
        LayerSpec::ResidualAdd { slot: 0 },
        LayerSpec::ResidualSave { slot: 1 },
        LayerSpec::RmsNorm { m: 32, n: 64 },
        LayerSpec::GatedDeltaNet {
            m: 32,
            d: 64,
            heads: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
        },
        LayerSpec::ResidualAdd { slot: 1 },
    ];
    assert_eq!(g.layers, expected);
    g.validate().expect("valid graph");
}

#[test]
fn extract_general_key_fallback_and_arch_inference() {
    // No `general.architecture`; keys carry the `<arch>.` prefix.
    let mut b = GgufBuilder::new();
    b.set_kv("llama.block_count", MetadataValue::U32(1))
        .set_kv("llama.embedding_length", MetadataValue::U32(32))
        .set_kv("llama.feed_forward_length", MetadataValue::U32(64))
        .set_kv("llama.attention.head_count", MetadataValue::U32(4));
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    assert_eq!(f.architecture().expect("arch"), "llama");
    let g = f.extract_model_graph(8).expect("extract");
    // No kv_heads key -> MHA; no rope key -> RoPE off.
    match &g.layers[2] {
        LayerSpec::FusedAttention {
            kv_heads,
            rope_dim,
            m,
            d,
            heads,
            ..
        } => {
            assert_eq!(*m, 8);
            assert_eq!(*d, 32);
            assert_eq!(*heads, 4);
            assert_eq!(*kv_heads, Some(4));
            assert_eq!(*rope_dim, None);
        }
        other => panic!("expected FusedAttention, got {other:?}"),
    }
}

#[test]
fn extract_errors() {
    // Missing block_count.
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()));
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    assert!(f.extract_model_graph(8).is_err());

    // d not divisible by heads.
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()))
        .set_kv("llama.block_count", MetadataValue::U32(1))
        .set_kv("llama.embedding_length", MetadataValue::U32(63))
        .set_kv("llama.feed_forward_length", MetadataValue::U32(64))
        .set_kv("llama.attention.head_count", MetadataValue::U32(4));
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let err = f
        .extract_model_graph(8)
        .expect_err("expected failure")
        .to_string();
    assert!(err.contains("divisible"), "{err}");

    // kv_heads not dividing heads.
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()))
        .set_kv("llama.block_count", MetadataValue::U32(1))
        .set_kv("llama.embedding_length", MetadataValue::U32(64))
        .set_kv("llama.feed_forward_length", MetadataValue::U32(64))
        .set_kv("llama.attention.head_count", MetadataValue::U32(4))
        .set_kv("llama.attention.head_count_kv", MetadataValue::U32(3));
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let err = f
        .extract_model_graph(8)
        .expect_err("expected failure")
        .to_string();
    assert!(err.contains("head_count_kv"), "{err}");

    // Dense without feed_forward_length.
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()))
        .set_kv("llama.block_count", MetadataValue::U32(1))
        .set_kv("llama.embedding_length", MetadataValue::U32(64))
        .set_kv("llama.attention.head_count", MetadataValue::U32(4));
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let err = f
        .extract_model_graph(8)
        .expect_err("expected failure")
        .to_string();
    assert!(err.contains("feed_forward_length"), "{err}");

    // RoPE with a non-power-of-two d_head.
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()))
        .set_kv("llama.block_count", MetadataValue::U32(1))
        .set_kv("llama.embedding_length", MetadataValue::U32(48))
        .set_kv("llama.feed_forward_length", MetadataValue::U32(64))
        .set_kv("llama.attention.head_count", MetadataValue::U32(4))
        .set_kv("llama.rope.dimension_count", MetadataValue::U32(4));
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let err = f
        .extract_model_graph(8)
        .expect_err("expected failure")
        .to_string();
    assert!(err.contains("power of two"), "{err}");
}

// ---------------------------------------------------------------------------
// Vocabulary + tokenizer
// ---------------------------------------------------------------------------

#[test]
fn vocab_and_tokenizer() {
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()))
        .set_kv(
            "tokenizer.ggml.tokens",
            MetadataValue::Array(
                ["hello", " world", "hello world", "a", "b", " c"]
                    .iter()
                    .map(|t| MetadataValue::Str(t.to_string()))
                    .collect(),
            ),
        )
        .set_kv(
            "tokenizer.ggml.scores",
            MetadataValue::Array(
                [-1.0f32, -2.0, -3.0, -4.0, -5.0, -6.0]
                    .iter()
                    .map(|v| MetadataValue::F32(*v))
                    .collect(),
            ),
        )
        .set_kv(
            "tokenizer.ggml.merges",
            MetadataValue::Array(vec![MetadataValue::Str("h e llo".into())]),
        );
    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let vocab = f.extract_vocab().expect("vocab");
    assert_eq!(vocab.tokens.len(), 6);
    assert_eq!(vocab.scores, vec![-1.0, -2.0, -3.0, -4.0, -5.0, -6.0]);
    assert_eq!(vocab.merges, vec!["h e llo".to_string()]);

    let tok = VocabTokenizer::new(&vocab);
    // Greedy longest match: "hello world" beats "hello" + " world".
    assert_eq!(tok.encode("hello world"), vec![2]);
    assert_eq!(tok.encode("hello"), vec![0]);
    assert_eq!(tok.encode("hello world a"), vec![2, 3]);
    assert_eq!(tok.encode("ab"), vec![3, 4]);
    // Unmatched characters are skipped (byte fallback).
    assert_eq!(tok.encode("hello zzz"), vec![0]);
    assert_eq!(tok.decode(&[0, 1]), "hello world");
    assert_eq!(tok.decode(&[2]), "hello world");
    assert_eq!(tok.token(0), Some("hello"));
    assert_eq!(tok.token(99), None);
}

// ---------------------------------------------------------------------------
// Requantization
// ---------------------------------------------------------------------------

#[test]
fn requantize_domains() {
    let x = [-1.0f32, -0.5, 0.0, 0.3, 1.0];

    let i8v = requantize(&x, Precision::Int8);
    assert_eq!(i8v, vec![-127, -64, 0, 38, 127]);
    for v in &i8v {
        assert!((-127..=127).contains(v));
    }

    let i4v = requantize(&x, Precision::Int4);
    assert_eq!(i4v, vec![-7, -4, 0, 2, 7]);
    for v in &i4v {
        assert!((-8..=7).contains(v)); // pack_weights' Int4 range
    }

    let tv = requantize(&x, Precision::Ternary);
    assert_eq!(tv, vec![-1, -1, 0, 0, 1]);
    for v in &tv {
        assert!((-1..=1).contains(v));
    }

    // Everything must be valid for pack_weights.
    let mut buf = vec![0u8; 16];
    pack_weights(&mut buf, 1, &i8v, 5, Precision::Int8).expect("int8 pack");
    pack_weights(&mut buf, 1, &i4v, 5, Precision::Int4).expect("int4 pack");
    pack_weights(&mut buf, 1, &tv, 5, Precision::Ternary).expect("ternary pack");

    // Degenerate inputs.
    assert_eq!(requantize(&[0.0; 4], Precision::Int8), vec![0; 4]);
    assert_eq!(requantize(&[], Precision::Int8), Vec::<i32>::new());
    let nan_in = [f32::NAN, 1.0, f32::INFINITY];
    let out = requantize(&nan_in, Precision::Int8);
    assert_eq!(out[0], 0);
    assert_eq!(out[2], 0);
    assert_eq!(out[1], 127);
}

/// [`tensor_absmax`] is the exact statistic [`requantize`] derives its
/// per-tensor scale from: `requantize(x)[i] == clamp(round(x[i] * range /
/// tensor_absmax(x)))` for every precision, and the degenerate cases (empty,
/// all-non-finite -> 0.0) match the requantize early-out. A BitNetI2_S-style
/// tensor `s * {-1, 0, +1}` carries `amax = s` — the scale the ternary
/// staging needs to survive the requantization.
#[test]
fn tensor_absmax_pins_the_requantize_scale() {
    let x = vals(64);
    for precision in [Precision::Int8, Precision::Int4, Precision::Ternary] {
        let range: f32 = match precision {
            Precision::Int8 => 127.0,
            Precision::Int4 => 7.0,
            Precision::Ternary => 1.0,
        };
        let amax = tensor_absmax(&x);
        assert!(amax > 0.0 && amax <= 1.0);
        let scale = range / amax;
        let q = requantize(&x, precision);
        for (i, &got) in q.iter().enumerate() {
            let want = (x[i] * scale).round().clamp(-range, range) as i32;
            assert_eq!(got, want, "requantize identity at {i} ({precision:?})");
        }
    }

    // Non-finite entries never set the scale.
    assert_eq!(tensor_absmax(&[f32::NAN, -2.5, f32::INFINITY, 1.25]), 2.5);
    // Degenerate inputs: the requantize early-out statistic.
    assert_eq!(tensor_absmax(&[]), 0.0);
    assert_eq!(
        tensor_absmax(&[f32::NAN, f32::INFINITY, f32::NEG_INFINITY]),
        0.0
    );
    assert_eq!(tensor_absmax(&[0.0; 4]), 0.0);

    // BitNetI2_S-style: the {-s, 0, +s} tensor carries amax = s and
    // requantizes to {-1, 0, +1} losslessly.
    let bitnet: Vec<f32> = [-0.75, 0.0, 0.75, -0.75, 0.75].into();
    assert_eq!(tensor_absmax(&bitnet), 0.75);
    assert_eq!(
        requantize(&bitnet, Precision::Ternary),
        vec![-1, 0, 1, -1, 1]
    );
}

// ---------------------------------------------------------------------------
// Full extraction
// ---------------------------------------------------------------------------

#[test]
fn extract_full_gguf() {
    let d = 16u32;
    let vocab_n = 8u32;
    let mut b = GgufBuilder::new();
    b.set_kv("general.architecture", MetadataValue::Str("llama".into()))
        .set_kv("llama.block_count", MetadataValue::U32(1))
        .set_kv("llama.embedding_length", MetadataValue::U32(d))
        .set_kv("llama.feed_forward_length", MetadataValue::U32(32))
        .set_kv("llama.attention.head_count", MetadataValue::U32(4))
        .set_kv(
            "tokenizer.ggml.tokens",
            MetadataValue::Array(
                (0..vocab_n)
                    .map(|i| MetadataValue::Str(format!("tok{i}")))
                    .collect(),
            ),
        );
    // token_embd.weight: (vocab, d) — GGUF dims [d, vocab].
    let emb = vals((vocab_n * d) as usize);
    b.add_tensor_quantized("token_embd.weight", &[d, vocab_n], GgmlType::F32, &emb)
        .expect("emb");
    // blk.0.attn_q.weight: (d, d) — GGUF dims [d, d].
    let wq = vals((d * d) as usize);
    b.add_tensor_quantized("blk.0.attn_q.weight", &[d, d], GgmlType::Q8_0, &wq)
        .expect("wq");
    // output.weight: tied-head models omit it; add an explicit one.
    let wo = vals((d * vocab_n) as usize);
    b.add_tensor_quantized("output.weight", &[d, vocab_n], GgmlType::F16, &wo)
        .expect("wo");

    let f = GgufFile::parse(&b.finish().expect("finish")).expect("parse");
    let m = f.extract(16).expect("extract");
    assert_eq!(m.graph.name, "llama");
    assert_eq!(m.tensors.len(), 3);
    assert!(m.vocab.is_some());
    let emb_t = m.embedding.as_ref().expect("embedding");
    assert_eq!(emb_t.name, "token_embd.weight");
    assert_eq!(emb_t.shape(), (vocab_n as usize, d as usize));
    let lm = m.lm_head.as_ref().expect("lm head");
    assert_eq!(lm.name, "output.weight");
    assert_eq!(lm.shape(), (vocab_n as usize, d as usize));
    // The embedding values survive the F32 path exactly.
    assert_eq!(emb_t.values, emb);
    // ... and the Q8_0 weight within tolerance.
    let wq_t = m
        .tensors
        .iter()
        .find(|t| t.name == "blk.0.attn_q.weight")
        .expect("wq tensor");
    for (g, x) in wq_t.values.iter().zip(wq.iter()) {
        assert!((g - x).abs() <= 0.01 + 1e-6);
    }
}
