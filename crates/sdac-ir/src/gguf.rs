//! GGUF v2/v3 reader — a zero-dependency binary parser plus the model /
//! weight extractor that turns a `.gguf` file into a [`ModelGraph`] and
//! dequantized tensors.
//!
//! The container format follows the GGUF v2/v3 spec as implemented by
//! llama.cpp (v2 and v3 share the layout below; v3 only changed the magic
//! spelling and added an endianness check, v1 used 32-bit dims and is
//! rejected):
//!
//! ```text
//! magic        u32 = 0x4655_4747 ("GGUF" little-endian)
//! version      u32 = 2 or 3
//! tensor_count u64
//! kv_count     u64
//! metadata     kv_count key/value pairs (key: string, value: typed)
//! tensor info  tensor_count descriptors (name, n_dims u32, dims u64 each,
//!              type u32, offset u64)
//! padding      to `general.alignment` (default 32) — tensor data alignment
//! tensor data  the raw tensor bytes, each tensor at its `offset` from the
//!              start of the data section
//! ```
//!
//! # Supported tensor types
//!
//! | type    | id | layout (little-endian)                                   |
//! |---------|----|---------------------------------------------------------|
//! | F32     | 0  | raw f32 elements                                        |
//! | F16     | 1  | raw IEEE-754 binary16 elements                          |
//! | Q4_0    | 2  | per 32-weight block: f16 scale `d`, 16 bytes; byte `j`  |
//! |         |    | holds weight `j` in its low nibble and `j+16` in its    |
//! |         |    | high nibble; `x = (nibble - 8) * d`                     |
//! | Q4_1    | 3  | per 32-weight block: f16 `d`, f16 `m`, 16 bytes packed  |
//! |         |    | like Q4_0; `x = nibble * d + m`                         |
//! | Q8_0    | 8  | per 32-weight block: f16 scale `d`, 32 signed bytes;    |
//! |         |    | `x = q * d`                                             |
//! | I2_S    | 22 | per 256-weight block: f16 scale `d`, 64 bytes of        |
//! |         |    | 2-bit two's-complement codes (`0`->0, `1`->1,           |
//! |         |    | `2`->-2, `3`->-1); `x = q * d`                          |
//! | BF16    | 30 | raw bfloat16 elements (the high 16 bits of an f32)      |
//! | TQ1_0   | 34 | per 256-weight block: f16 scale `d`, 48 bytes holding   |
//! |         |    | 128 weight pairs at 3 bits each (LSB-first); the pair   |
//! |         |    | code indexes an 8-entry table over {-1, 0, +1}          |
//! | TQ2_0   | 35 | per 256-weight block: f16 scale `d`, 64 bytes of        |
//! |         |    | 2-bit codes (LSB-first); `x = (code - 1) * d`           |
//! | BitNetI2S | 36 | BitNet fork's ternary `I2_S` (fork type 36): `numel/4`  |
//! |         |    | packed 2-bit codes + 32-byte tail whose first f32 is    |
//! |         |    | the per-tensor scale; codes in 4x32 planes per          |
//! |         |    | 128-weight group (byte `gp`, plane `p` -> element       |
//! |         |    | `p*32+gp`, MSB-first), `0/1/2/3 -> -1/0/+1/0`           |
//!
//! The Q4_0/Q4_1/Q8_0/F16/BF16 layouts are the canonical llama.cpp ones.
//! `I2_S` (ggml's slot 22), `TQ1_0` and `TQ2_0` are the BitNet-style
//! types: their block sizes and f16 scales are canonical, but the exact
//! sub-byte packing of TQ1_0/TQ2_0/I2_S is a documented reconstruction
//! (the ggml public header fixes the type ids and bpw, not the nibble
//! order); adjust the `dequant_*` / `quantize_*` pair below if a real
//! file disagrees — the container parsing is unaffected. `BitNetI2S`
//! (id 36) is the exception: its layout is the BitNet fork's canonical
//! one (the `dequantize_row_i2_s` / i2s GEMM kernels), not a
//! reconstruction — verified against a real BitNet b1.58 GGUF.
//!
//! Quantized tensors must have a number of elements divisible by their
//! block size (llama.cpp pads at quantization time); anything else is a
//! parse error.
//!
//! # Weight orientation
//!
//! Real llama.cpp/GGUF files store projection weights as
//! `dims = [in_features, out_features]` with `in_features` fastest (the
//! ggml `mul_mat` contract reduces along `ne[0]`; the HF->GGUF conversion
//! transposes the PyTorch `(out, in)` weights). This reader stays
//! format-faithful — `dequantize` returns the values in storage order
//! (`dims[0]` fastest) and makes no orientation claim — the conversion
//! into the sdac program layout lives at the staging boundary
//! (`sdac-compiler`'s `Bundle::compile_gguf`: validate the dims,
//! transpose, requantize, pack; doc §5.4/§7).

use std::collections::HashMap;
use std::path::Path;

use anyhow::{Result, bail, ensure};

use crate::model::{LayerSpec, ModelGraph, Precision};

/// The GGUF magic (little-endian u32 of the ASCII bytes `GGUF`).
pub const GGUF_MAGIC: u32 = 0x4655_4747;
/// The GGUF version this reader writes and the highest it accepts. v2 and
/// v3 share the same layout (v3 changed the magic spelling to the literal
/// `"GGUF"` bytes and added an endianness check); v1 stored tensor dims as
/// u32 and is rejected (llama.cpp dropped v1 support as well).
pub const GGUF_VERSION: u32 = 3;
/// Default tensor-data alignment (overridable via `general.alignment`).
pub const GGUF_DEFAULT_ALIGNMENT: u64 = 32;

// ---------------------------------------------------------------------------
// ggml tensor types
// ---------------------------------------------------------------------------

/// A ggml tensor type (the GGUF `type` field). Supported subset plus an
/// [`GgmlType::Unknown`] fallback that reports the raw id.
// The `I2_S` variant keeps the GGUF type's canonical name (it is not
// upper-camel — the name is part of the format's vocabulary).
#[allow(non_camel_case_types)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgmlType {
    /// 32-bit float.
    F32,
    /// 16-bit float (IEEE-754 binary16).
    F16,
    /// 4-bit symmetric, block 32, 18 bytes/block.
    Q4_0,
    /// 4-bit asymmetric (d + m), block 32, 20 bytes/block.
    Q4_1,
    /// 8-bit symmetric, block 32, 34 bytes/block.
    Q8_0,
    /// 2-bit signed integer with an f16 scale, block 256, 66 bytes/block
    /// (ggml's slot 22 — `IQ2_S` upstream; the sdac name is `I2_S`).
    I2_S,
    /// The BitNet fork's ternary `I2_S` (fork ggml type 36 — distinct from
    /// the id-22 `I2_S` above, which is upstream's `IQ2_S`): `numel/4`
    /// packed 2-bit codes plus a 32-byte tail whose first f32 is the
    /// per-tensor scale; codes live in 4x32 planes per 128-element group
    /// (see [`dequant_bitnet_i2_s`]).
    BitNetI2S,
    /// bfloat16 (the high half of an f32).
    BF16,
    /// 1.5625-bpwh ternary, block 256, 50 bytes/block (reconstructed
    /// packing — see the module doc).
    TQ1_0,
    /// 2.0625-bpwh ternary-family, block 256, 66 bytes/block
    /// (reconstructed packing — see the module doc).
    TQ2_0,
    /// Any other type id (parse error if a tensor uses it).
    Unknown(u32),
}

impl GgmlType {
    /// The raw GGUF/ggml type id.
    pub fn to_u32(self) -> u32 {
        match self {
            GgmlType::F32 => 0,
            GgmlType::F16 => 1,
            GgmlType::Q4_0 => 2,
            GgmlType::Q4_1 => 3,
            GgmlType::Q8_0 => 8,
            GgmlType::I2_S => 22,
            GgmlType::BF16 => 30,
            GgmlType::TQ1_0 => 34,
            GgmlType::TQ2_0 => 35,
            GgmlType::BitNetI2S => 36,
            GgmlType::Unknown(id) => id,
        }
    }

    /// Parse a raw type id.
    pub fn from_u32(id: u32) -> Self {
        match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            8 => GgmlType::Q8_0,
            22 => GgmlType::I2_S,
            30 => GgmlType::BF16,
            34 => GgmlType::TQ1_0,
            35 => GgmlType::TQ2_0,
            36 => GgmlType::BitNetI2S,
            other => GgmlType::Unknown(other),
        }
    }

    /// The canonical type name.
    pub fn name(self) -> &'static str {
        match self {
            GgmlType::F32 => "F32",
            GgmlType::F16 => "F16",
            GgmlType::Q4_0 => "Q4_0",
            GgmlType::Q4_1 => "Q4_1",
            GgmlType::Q8_0 => "Q8_0",
            GgmlType::I2_S => "I2_S",
            GgmlType::BF16 => "BF16",
            GgmlType::TQ1_0 => "TQ1_0",
            GgmlType::TQ2_0 => "TQ2_0",
            GgmlType::BitNetI2S => "BitNetI2S",
            GgmlType::Unknown(_) => "Unknown",
        }
    }

    /// Bytes per element for the raw (non-block) types.
    fn elem_bytes(self) -> Option<u64> {
        match self {
            GgmlType::F32 => Some(4),
            GgmlType::F16 | GgmlType::BF16 => Some(2),
            _ => None,
        }
    }

    /// `(weights per block, bytes per block)` for the block-quantized types.
    fn block(self) -> Option<(u64, u64)> {
        match self {
            GgmlType::Q4_0 => Some((32, 18)),
            GgmlType::Q4_1 => Some((32, 20)),
            GgmlType::Q8_0 => Some((32, 34)),
            GgmlType::I2_S => Some((256, 66)),
            GgmlType::TQ1_0 => Some((256, 50)),
            GgmlType::TQ2_0 => Some((256, 66)),
            _ => None,
        }
    }

    /// Whether the type is a supported tensor type (not
    /// [`GgmlType::Unknown`]).
    pub fn is_supported(self) -> bool {
        !matches!(self, GgmlType::Unknown(_))
    }
}

// ---------------------------------------------------------------------------
// Metadata values
// ---------------------------------------------------------------------------

/// A GGUF metadata value (the KV store's value side). Arrays are flat
/// (GGUF does not nest them).
#[derive(Debug, Clone, PartialEq)]
pub enum MetadataValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    Str(String),
    Array(Vec<MetadataValue>),
    U64(u64),
    I64(i64),
    F64(f64),
}

impl MetadataValue {
    /// The integer as `u64` (unsigned types and non-negative integers).
    pub fn as_u64(&self) -> Option<u64> {
        match self {
            MetadataValue::U8(v) => Some(u64::from(*v)),
            MetadataValue::U16(v) => Some(u64::from(*v)),
            MetadataValue::U32(v) => Some(u64::from(*v)),
            MetadataValue::U64(v) => Some(*v),
            MetadataValue::I8(v) if *v >= 0 => Some(u64::from(*v as u8)),
            MetadataValue::I16(v) if *v >= 0 => Some(u64::from(*v as u16)),
            MetadataValue::I32(v) if *v >= 0 => Some(u64::from(*v as u32)),
            MetadataValue::I64(v) if *v >= 0 => Some(*v as u64),
            _ => None,
        }
    }

    /// The value as `u32` (must fit).
    pub fn as_u32(&self) -> Option<u32> {
        self.as_u64().and_then(|v| u32::try_from(v).ok())
    }

    /// The value as a string slice.
    pub fn as_str(&self) -> Option<&str> {
        match self {
            MetadataValue::Str(s) => Some(s),
            _ => None,
        }
    }

    /// The value as a bool.
    pub fn as_bool(&self) -> Option<bool> {
        match self {
            MetadataValue::Bool(b) => Some(*b),
            _ => None,
        }
    }

    /// The value as f32 (float types widen/narrow).
    pub fn as_f32(&self) -> Option<f32> {
        match self {
            MetadataValue::F32(v) => Some(*v),
            MetadataValue::F64(v) => Some(*v as f32),
            _ => None,
        }
    }

    /// The value as an array slice.
    pub fn as_array(&self) -> Option<&[MetadataValue]> {
        match self {
            MetadataValue::Array(items) => Some(items),
            _ => None,
        }
    }

    /// An array of strings (all elements must be strings).
    pub fn as_str_array(&self) -> Option<Vec<&str>> {
        self.as_array()?
            .iter()
            .map(MetadataValue::as_str)
            .collect::<Option<Vec<_>>>()
    }

    /// An array of floats (f32/f64 elements).
    pub fn as_f32_array(&self) -> Option<Vec<f32>> {
        self.as_array()?
            .iter()
            .map(|v| v.as_f32())
            .collect::<Option<Vec<f32>>>()
    }
}

// ---------------------------------------------------------------------------
// Tensor info + the file
// ---------------------------------------------------------------------------

/// One tensor descriptor (name, shape, type, data offset).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TensorInfo {
    /// Tensor name (e.g. `blk.0.attn_q.weight`).
    pub name: String,
    /// Dimensions in GGUF order: `dims[0]` is the fastest-varying
    /// (column) dimension.
    pub dims: Vec<u32>,
    /// Element type.
    pub dtype: GgmlType,
    /// Byte offset of the tensor data from the start of the tensor-data
    /// section (after the alignment padding).
    pub offset: u64,
}

impl TensorInfo {
    /// Total element count (`prod(dims)`).
    pub fn numel(&self) -> Result<u64> {
        let mut n = 1u64;
        for &d in &self.dims {
            n = n
                .checked_mul(u64::from(d))
                .ok_or_else(|| anyhow::anyhow!("tensor `{}`: dims overflow", self.name))?;
        }
        Ok(n)
    }

    /// Total byte size of the tensor data.
    pub fn byte_len(&self) -> Result<u64> {
        let numel = self.numel()?;
        if let Some(eb) = self.dtype.elem_bytes() {
            return Ok(numel * eb);
        }
        if let Some((block, bytes)) = self.dtype.block() {
            ensure!(
                numel % block == 0,
                "tensor `{}`: {} elements not divisible by the {}-weight block of {}",
                self.name,
                numel,
                block,
                self.dtype.name()
            );
            return Ok(numel / block * bytes);
        }
        if self.dtype == GgmlType::BitNetI2S {
            // Not a block type: numel/4 packed 2-bit codes plus the 32-byte
            // scale tail (dequant_bitnet_i2_s).
            ensure!(
                numel % 4 == 0,
                "tensor `{}`: {} elements not divisible by 4 ({} packs 2 bits/weight)",
                self.name,
                numel,
                self.dtype.name()
            );
            return Ok(numel / 4 + 32);
        }
        bail!(
            "tensor `{}`: unsupported tensor type {} (id {})",
            self.name,
            self.dtype.name(),
            self.dtype.to_u32()
        );
    }

    /// The matrix view of the tensor: `(rows, cols)` with `cols = dims[0]`
    /// (the fastest-varying dimension) and `rows = prod(dims[1..])`.
    pub fn shape(&self) -> (u64, u64) {
        let cols = u64::from(self.dims.first().copied().unwrap_or(0));
        let rows = self.dims[1..]
            .iter()
            .fold(1u64, |acc, &d| acc * u64::from(d));
        (rows, cols)
    }
}

/// A parsed GGUF v2/v3 file: the metadata KV store, the tensor descriptors,
/// and the tensor-data blob.
#[derive(Debug, Clone)]
pub struct GgufFile {
    version: u32,
    /// Tensor-data alignment (from `general.alignment`, default 32).
    alignment: u64,
    /// The absolute file offset where the tensor-data section starts
    /// (after the alignment padding); tensor `offset`s are relative to it.
    data_start: usize,
    /// Metadata key/value pairs in file order.
    kvs: Vec<(String, MetadataValue)>,
    /// Tensor descriptors in file order.
    tensors: Vec<TensorInfo>,
    /// The tensor-data section (after the alignment padding); tensor
    /// `offset`s are relative to its start.
    data: Vec<u8>,
}

impl GgufFile {
    /// Parse a GGUF v2/v3 binary.
    pub fn parse(bytes: &[u8]) -> Result<Self> {
        let mut r = Reader::new(bytes);
        let magic = r.u32()?;
        ensure!(
            magic == GGUF_MAGIC,
            "not a GGUF file (magic {magic:#010x}, expected {GGUF_MAGIC:#010x})"
        );
        let version = r.u32()?;
        if version == 1 {
            bail!(
                "GGUF v1 is no longer supported (tensor dims are u64 since v2); \
                 re-convert the model with a current gguf writer"
            );
        }
        ensure!(
            (2..=GGUF_VERSION).contains(&version),
            "unsupported GGUF version {version} (only v2 and v3 are supported)"
        );
        let tensor_count = r.u64()?;
        let kv_count = r.u64()?;
        // Plausibility: every KV pair costs >= 9 bytes (key header alone)
        // and every tensor descriptor >= 12, so a count above the file
        // size is corrupt (guards the untrusted u64 against a huge alloc).
        ensure!(
            kv_count <= bytes.len() as u64 && tensor_count <= bytes.len() as u64,
            "implausible GGUF header (kv_count {kv_count}, tensor_count {tensor_count}, \
             file {} bytes)",
            bytes.len()
        );

        let mut kvs = Vec::new();
        for _ in 0..kv_count {
            let key = r.string()?;
            let tag = r.u32()?;
            let value = read_metadata_value(&mut r, tag)?;
            kvs.push((key, value));
        }

        let mut tensors = Vec::new();
        for _ in 0..tensor_count {
            let name = r.string()?;
            let n_dims = r.u32()?;
            ensure!(n_dims <= 16, "tensor `{name}`: {n_dims} dims (> 16)");
            let mut dims = Vec::with_capacity(n_dims as usize);
            for _ in 0..n_dims {
                // Dims are u64 in GGUF v2+ (v1 used u32 and is rejected
                // above); the reader stores them as u32, so range-check.
                let d = r.u64()?;
                ensure!(
                    d <= u32::MAX as u64,
                    "tensor `{name}`: dim {d} exceeds u32::MAX"
                );
                dims.push(d as u32);
            }
            let dtype = GgmlType::from_u32(r.u32()?);
            let offset = r.u64()?;
            tensors.push(TensorInfo {
                name,
                dims,
                dtype,
                offset,
            });
        }

        // The tensor-data section starts at the next `alignment` boundary.
        let alignment = kvs
            .iter()
            .find(|(k, _)| k == "general.alignment")
            .and_then(|(_, v)| v.as_u64())
            .unwrap_or(GGUF_DEFAULT_ALIGNMENT);
        ensure!(
            alignment.is_power_of_two() && alignment >= 1,
            "general.alignment must be a power of two, got {alignment}"
        );
        let data_start = align_up(r.pos, alignment);
        ensure!(
            data_start <= bytes.len(),
            "tensor-data alignment runs past the end of the file"
        );
        let data = bytes[data_start..].to_vec();

        // Every tensor must sit inside the data section.
        for t in &tensors {
            let end = t
                .offset
                .checked_add(t.byte_len()?)
                .ok_or_else(|| anyhow::anyhow!("tensor `{}`: offset overflow", t.name))?;
            ensure!(
                end <= data.len() as u64,
                "tensor `{}`: data [{}, {end}) runs past the {}-byte data section",
                t.name,
                t.offset,
                data.len()
            );
        }

        Ok(GgufFile {
            version,
            alignment,
            data_start,
            kvs,
            tensors,
            data,
        })
    }

    /// Read and parse a GGUF file from disk.
    pub fn from_path(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref();
        let bytes =
            std::fs::read(path).map_err(|e| anyhow::anyhow!("reading {}: {e}", path.display()))?;
        Self::parse(&bytes).map_err(|e| anyhow::anyhow!("parsing {}: {e}", path.display()))
    }

    /// The file version.
    pub fn version(&self) -> u32 {
        self.version
    }

    /// The tensor-data alignment.
    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    /// The absolute file offset where the tensor-data section starts
    /// (aligned up to [`GgufFile::alignment`]); tensor `offset`s are
    /// relative to it.
    pub fn data_start(&self) -> usize {
        self.data_start
    }

    /// All metadata key/value pairs (file order).
    pub fn kvs(&self) -> &[(String, MetadataValue)] {
        &self.kvs
    }

    /// Look up one metadata value.
    pub fn get(&self, key: &str) -> Option<&MetadataValue> {
        self.kvs.iter().find(|(k, _)| k == key).map(|(_, v)| v)
    }

    /// All tensor descriptors (file order).
    pub fn tensors(&self) -> &[TensorInfo] {
        &self.tensors
    }

    /// Look up one tensor descriptor by name.
    pub fn tensor(&self, name: &str) -> Option<&TensorInfo> {
        self.tensors.iter().find(|t| t.name == name)
    }

    /// The raw bytes of one tensor (bounds-checked).
    pub fn tensor_bytes(&self, info: &TensorInfo) -> Result<&[u8]> {
        let start = info.offset as usize;
        let len = info.byte_len()? as usize;
        self.data
            .get(start..start + len)
            .ok_or_else(|| anyhow::anyhow!("tensor `{}`: data out of bounds", info.name))
    }

    /// Dequantize one tensor to f32 (row-major in GGUF storage order:
    /// `dims[0]` fastest).
    pub fn dequantize(&self, info: &TensorInfo) -> Result<Vec<f32>> {
        let bytes = self.tensor_bytes(info)?;
        let vals = dequantize_bytes(info.dtype, bytes, info.numel()?)?;
        ensure!(
            vals.len() == info.numel()? as usize,
            "tensor `{}`: dequantized {} values, expected {}",
            info.name,
            vals.len(),
            info.numel()?
        );
        Ok(vals)
    }

    /// Dequantize a named tensor to f32.
    pub fn dequantize_named(&self, name: &str) -> Result<Option<Vec<f32>>> {
        match self.tensor(name) {
            Some(info) => Ok(Some(self.dequantize(info)?)),
            None => Ok(None),
        }
    }

    // -- model extraction ---------------------------------------------------

    /// The architecture name (`general.architecture`, or inferred from a
    /// `<arch>.block_count` / `<arch>.embedding_length` key when the
    /// `general.*` keys are absent).
    pub fn architecture(&self) -> Result<String> {
        if let Some(s) = self
            .get("general.architecture")
            .and_then(MetadataValue::as_str)
        {
            return Ok(s.to_string());
        }
        for (key, _) in &self.kvs {
            for suffix in [".block_count", ".embedding_length"] {
                if let Some(arch) = key.strip_suffix(suffix) {
                    if !arch.is_empty() {
                        return Ok(arch.to_string());
                    }
                }
            }
        }
        bail!("GGUF file has no general.architecture key (cannot infer the architecture)")
    }

    /// Map the standard GGUF architecture metadata onto a [`ModelGraph`]:
    ///
    /// - `general.architecture` (or the `<arch>.*` key family) — the model
    ///   name and the key prefix;
    /// - `block_count` — the number of pre-norm blocks emitted;
    /// - `embedding_length` — `d` (the residual width);
    /// - `feed_forward_length` — the FFN hidden width (dense models);
    /// - `attention.head_count` / `attention.head_count_kv` — the query /
    ///   KV head counts of every block's [`LayerSpec::FusedAttention`];
    /// - `rope.dimension_count` — the partial-RoPE width (RoPE is on iff
    ///   this key is present; the width is clamped to even and
    ///   `<= d_head`, and `d_head` must be a power of two in `2..=128` —
    ///   the RoPE FREQ ROM's coverage);
    /// - `rope.freq_base` — the RoPE base (float; `theta_i =
    ///   base^(-2i/d_head)` per head pair, BitNet b1.58 uses 500000).
    ///   Defaults to the Llama convention (10000) when the file omits it;
    ///   must be a finite float >= 1.0 (the FREQ ROM's 34-bit bound);
    /// - `linear_conv_kernel_dim` — when present, the model is a
    ///   Qwen3-Next/Qwen3.8-style hybrid and each block's FFN slot is a
    ///   [`LayerSpec::GatedDeltaNet`] instead of the dense FFN.
    ///
    /// `seq_len` sets `m` (the token rows) of every block layer.
    ///
    /// The emitted block sequence is structurally identical to the repo's
    /// reference blocks (`model_llama_block.toml` /
    /// `model_qwen38_hybrid_block.toml`):
    ///
    /// ```text
    /// ResidualSave(0), RmsNorm, FusedAttention, ResidualAdd(0),
    /// ResidualSave(1), RmsNorm, <FFN or GatedDeltaNet>, ResidualAdd(1)
    /// ```
    ///
    /// The dense FFN is a [`LayerSpec::BitNetFFN`] with `ffn =
    /// feed_forward_length`, `d = embedding_length`: the reference
    /// engines' gated SiLU FFN — `h = silu(X·W_gate) ⊙ (X·W_up)`, then
    /// `Y = h·W_down` — whose weight shapes (`W_gate`/`W_up: d x ffn`,
    /// `W_down: ffn x d`) map 1:1 onto the GGUF `ffn_gate`/`ffn_up` +
    /// `ffn_down` tensors. When the block carries `ffn_sub_norm.weight`
    /// (the BitNet convention), the layer also normalizes the hidden
    /// between the gate product and the down projection (`sub_norm =
    /// true`); without it the FFN is the plain `down(silu(gate) ⊙ up)`
    /// every llama.cpp-family GGUF uses.
    ///
    /// The FFN's weight precision follows the file: when all three of
    /// `ffn_gate`/`ffn_up`/`ffn_down` are the BitNet fork's type 36
    /// (BitNetI2_S), the layer stages **ternary** — their per-tensor
    /// absmax scale makes {-s, 0, +s} requantize to {-1, 0, +1}
    /// losslessly, at ~4x the off-chip image / DMA bandwidth saving
    /// (the on-chip array stays Int8; only the off-chip packing and the
    /// DMA loads narrow). A mixed or missing ffn tensor keeps Int8.
    /// Attention stays Int8 either way: the model takes the array
    /// precision of its widest layer weight, and `attention_fit`
    /// requires an Int8 array (the Int8-staged attention weights are
    /// lossless anyway: {-s, 0, +s} -> {-127, 0, +127}).
    ///
    /// After the blocks, the file's epilogue extends the graph to logits
    /// when it carries both `output_norm.weight` and a head table
    /// (`output.weight`, or the tied `token_embd.weight` — BitNet b1.58
    /// ties the head to the embedding):
    ///
    /// ```text
    /// RmsNormW(output_norm), MatMul(m x vocab, k = d)
    /// ```
    ///
    /// The head table stages through the same `[in, out]` projection
    /// convention (dims = [d, vocab], d fastest — validated at extraction),
    /// so the tied table needs no special orientation: the staging transpose
    /// yields `head[i][v] = token_embd[v][i]`, i.e. `logits = cur ·
    /// tok_embdᵀ`. A file without both tensors keeps the pre-epilogue graph
    /// (the m x d residual stream as the model output).
    pub fn extract_model_graph(&self, seq_len: u32) -> Result<ModelGraph> {
        let arch = self.architecture()?;
        // Key lookup: `<arch>.<suffix>` first, then the legacy `general.<suffix>`.
        let get = |suffix: &str| -> Option<&MetadataValue> {
            self.get(&format!("{arch}.{suffix}"))
                .or_else(|| self.get(&format!("general.{suffix}")))
        };
        let need = |suffix: &str| -> Result<u32> {
            get(suffix).and_then(MetadataValue::as_u32).ok_or_else(|| {
                anyhow::anyhow!("GGUF metadata `{arch}.{suffix}` missing or not a u32")
            })
        };

        ensure!(seq_len > 0, "seq_len must be > 0");
        let block_count = need("block_count")?;
        let d = need("embedding_length")?;
        let heads = need("attention.head_count")?;
        let kv_heads = get("attention.head_count_kv").and_then(MetadataValue::as_u32);
        let rope_dim_key = get("rope.dimension_count").and_then(MetadataValue::as_u32);
        let hybrid =
            get("linear_conv_kernel_dim").is_some() || self.get("linear_conv_kernel_dim").is_some();
        let ffn = if hybrid {
            None
        } else {
            Some(need("feed_forward_length")?)
        };

        ensure!(
            d > 0 && heads > 0,
            "embedding_length/head_count must be > 0"
        );
        ensure!(
            d % heads == 0,
            "embedding_length ({d}) must be divisible by attention.head_count ({heads})"
        );
        let d_h = d / heads;
        if let Some(kvh) = kv_heads {
            ensure!(
                kvh > 0 && kvh <= heads && heads % kvh == 0,
                "attention.head_count_kv ({kvh}) must divide attention.head_count ({heads})"
            );
        }
        // RoPE: on iff `rope.dimension_count` is present (default: the
        // full d_head; clamped to even and <= d_h). The FREQ ROM requires
        // d_h to be a power of two in 2..=128 whenever RoPE is on
        // (model.rs `check_rope_dh`).
        let rope_dim = if rope_dim_key.is_some() {
            ensure!(
                d_h.is_power_of_two() && (2..=128).contains(&d_h),
                "rope: d_head ({d_h}) must be a power of two in 2..=128 (the RoPE FREQ \
                 ROM's coverage); drop rope.dimension_count to run without RoPE"
            );
            let rd = rope_dim_key.unwrap_or(d_h).min(d_h);
            // Even down (odd rope widths are not pairable).
            Some(if rd % 2 == 0 { rd } else { rd - 1 })
        } else {
            None
        };
        // A fully-zero rope_dim would be a no-op; keep it (valid) but the
        // FusedAttention validation only rejects 0 when explicitly set —
        // clamp to None instead.
        let rope_dim = rope_dim.filter(|&rd| rd > 0);

        // The RoPE base: `rope.freq_base` (the float the GGUF spec carries;
        // BitNet b1.58 uses 500000), defaulting to the Llama convention
        // when the file omits it. The bound matches ModelGraph's validate
        // (finite and >= 1.0 keeps every FREQ ROM frequency in 34 bits).
        let rope_freq_base = match get("rope.freq_base") {
            None => crate::fp::ROPE_THETA_BASE,
            Some(v) => v
                .as_f32()
                .map(f64::from)
                .filter(|b| b.is_finite() && *b >= 1.0)
                .ok_or_else(|| {
                    anyhow::anyhow!(
                        "GGUF metadata `{arch}.rope.freq_base` must be a finite float >= 1.0"
                    )
                })?,
        };

        // The RMS norm is weighted (`RmsNormW`, carrying the learned
        // per-channel scale) when the GGUF carries that block's norm tensor,
        // and the weightless `RmsNorm` otherwise: a model without norm weights
        // still compiles exactly as before, and a model with them (e.g.
        // BitNet) gets its norms staged instead of dropped.
        let norm = |i: u32, suffix: &str| -> LayerSpec {
            if self.tensor(&format!("blk.{i}.{suffix}.weight")).is_some() {
                LayerSpec::RmsNormW {
                    m: seq_len,
                    n: d,
                    weight: Precision::Int8,
                }
            } else {
                LayerSpec::RmsNorm { m: seq_len, n: d }
            }
        };
        let mut layers = Vec::with_capacity((block_count as usize) * 8);
        for i in 0..block_count {
            layers.push(LayerSpec::ResidualSave { slot: 0 });
            layers.push(norm(i, "attn_norm"));
            layers.push(LayerSpec::FusedAttention {
                m: seq_len,
                d,
                heads,
                weight: Precision::Int8,
                act: Precision::Int8,
                kv_heads: Some(kv_heads.unwrap_or(heads)),
                rope_dim,
            });
            layers.push(LayerSpec::ResidualAdd { slot: 0 });
            layers.push(LayerSpec::ResidualSave { slot: 1 });
            layers.push(norm(i, "ffn_norm"));
            match ffn {
                None => layers.push(LayerSpec::GatedDeltaNet {
                    m: seq_len,
                    d,
                    heads,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                }),
                Some(ffn) => {
                    // The sub-norm is carried when the block has the learned
                    // `ffn_sub_norm.weight` tensor (the BitNet convention);
                    // without it the FFN is the plain gated FFN the
                    // llama.cpp-family GGUFs use.
                    let sub_norm = self
                        .tensor(&format!("blk.{i}.ffn_sub_norm.weight"))
                        .is_some();
                    // The FFN's three weight matrices stage ternary when the
                    // file carries all of them as the BitNet fork's type 36
                    // (BitNetI2_S): the per-tensor absmax scale makes
                    // {-s, 0, +s} requantize to {-1, 0, +1} losslessly, at
                    // ~4x the off-chip image / DMA bandwidth saving. A mixed
                    // or missing ffn tensor keeps the layer Int8 (one layer,
                    // one weight precision). Attention stays Int8: the model
                    // takes the array precision of its widest layer weight
                    // (`model_precision`), and `attention_fit` requires an
                    // Int8 array for the Int8 A->W re-pack operands — the
                    // Int8-staged attention weights are lossless anyway
                    // ({-s, 0, +s} -> {-127, 0, +127}).
                    let ffn_ternary = ["ffn_gate", "ffn_up", "ffn_down"].iter().all(|s| {
                        self.tensor(&format!("blk.{i}.{s}.weight"))
                            .is_some_and(|t| t.dtype == GgmlType::BitNetI2S)
                    });
                    layers.push(LayerSpec::BitNetFFN {
                        m: seq_len,
                        d,
                        ffn,
                        weight: if ffn_ternary {
                            Precision::Ternary
                        } else {
                            Precision::Int8
                        },
                        act: Precision::Int8,
                        sub_norm,
                    });
                }
            }
            layers.push(LayerSpec::ResidualAdd { slot: 1 });
        }

        // The epilogue: the final weighted norm + the LM head, emitted when
        // the file carries both `output_norm.weight` and a head table
        // (`output.weight`, or the tied `token_embd.weight` — BitNet b1.58
        // ties the head to the embedding). The head stages through the same
        // `[in, out]` projection convention (dims = [d, vocab], d fastest),
        // so the tied table needs no special orientation: the staging
        // transpose yields head[i][v] = token_embd[v][i], i.e.
        // logits = cur · tok_embdᵀ. A file without both tensors keeps the
        // pre-epilogue graph (the m x d residual stream as the output).
        let head_name = ["output.weight", "token_embd.weight"]
            .into_iter()
            .find(|n| self.tensor(n).is_some());
        if let (Some(head_name), true) = (head_name, self.tensor("output_norm.weight").is_some()) {
            let info = self.tensor(head_name).expect("just checked");
            ensure!(
                info.dims.len() == 2 && info.dims[0] == d && info.dims[1] > 0,
                "GGUF LM-head tensor `{head_name}` has dims {:?}, expected \
                 [{} x vocab] with vocab > 0 ([in_features, out_features], \
                 in_features fastest — the tied `token_embd` and the explicit \
                 `output` weight share the projection convention)",
                info.dims,
                d
            );
            layers.push(LayerSpec::RmsNormW {
                m: seq_len,
                n: d,
                weight: Precision::Int8,
            });
            layers.push(LayerSpec::MatMul {
                m: seq_len,
                n: info.dims[1],
                k: d,
                weight: Precision::Int8,
                act: Precision::Int8,
            });
        }

        let graph = ModelGraph {
            name: arch,
            seed: 7,
            layers,
            max_seq_len: None,
            rope_freq_base,
        };
        graph.validate()?;
        Ok(graph)
    }

    /// The tokenizer vocabulary (`tokenizer.ggml.*`), when present.
    pub fn extract_vocab(&self) -> Option<GgufVocab> {
        let tokens = self
            .get("tokenizer.ggml.tokens")
            .and_then(MetadataValue::as_str_array)?;
        let tokens: Vec<String> = tokens.into_iter().map(str::to_string).collect();
        let scores = self
            .get("tokenizer.ggml.scores")
            .and_then(MetadataValue::as_f32_array)
            .unwrap_or_default();
        let merges = self
            .get("tokenizer.ggml.merges")
            .and_then(MetadataValue::as_str_array)
            .map(|m| m.into_iter().map(str::to_string).collect())
            .unwrap_or_default();
        Some(GgufVocab {
            tokens,
            scores,
            merges,
        })
    }

    /// Dequantize every tensor in the file.
    pub fn dequantize_all(&self) -> Result<Vec<GgufTensor>> {
        self.tensors
            .iter()
            .map(|info| {
                let values = self.dequantize(info)?;
                Ok(GgufTensor {
                    name: info.name.clone(),
                    dims: info.dims.clone(),
                    dtype: info.dtype,
                    values,
                })
            })
            .collect()
    }

    /// The full extraction: model graph + every tensor dequantized + the
    /// vocabulary + the embedding / LM-head tables (for token inference).
    pub fn extract(&self, seq_len: u32) -> Result<GgufModel> {
        let graph = self.extract_model_graph(seq_len)?;
        let tensors = self.dequantize_all()?;
        let vocab = self.extract_vocab();
        let find = |n: &str| tensors.iter().find(|t| t.name == n).cloned();
        let embedding = find("token_embd.weight").or_else(|| find("tok_embeddings.weight"));
        let lm_head = find("output.weight")
            .or_else(|| find("lm_head.weight"))
            // Tied heads: the LM head is the embedding table transposed.
            .or_else(|| embedding.clone());
        Ok(GgufModel {
            graph,
            tensors,
            vocab,
            embedding,
            lm_head,
        })
    }
}

// ---------------------------------------------------------------------------
// Little-endian reader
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
            .ok_or_else(|| anyhow::anyhow!("unexpected end of file at offset {}", self.pos))?;
        let s = &self.b[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    fn u8(&mut self) -> Result<u8> {
        Ok(self.take(1)?[0])
    }

    fn i8(&mut self) -> Result<i8> {
        Ok(self.u8()? as i8)
    }

    fn u16(&mut self) -> Result<u16> {
        let s = self.take(2)?;
        Ok(u16::from_le_bytes([s[0], s[1]]))
    }

    fn i16(&mut self) -> Result<i16> {
        Ok(self.u16()? as i16)
    }

    fn u32(&mut self) -> Result<u32> {
        let s = self.take(4)?;
        Ok(u32::from_le_bytes([s[0], s[1], s[2], s[3]]))
    }

    fn i32(&mut self) -> Result<i32> {
        Ok(self.u32()? as i32)
    }

    fn u64(&mut self) -> Result<u64> {
        let s = self.take(8)?;
        let mut a = [0u8; 8];
        a.copy_from_slice(s);
        Ok(u64::from_le_bytes(a))
    }

    fn i64(&mut self) -> Result<i64> {
        Ok(self.u64()? as i64)
    }

    fn f32(&mut self) -> Result<f32> {
        Ok(f32::from_bits(self.u32()?))
    }

    fn f64(&mut self) -> Result<f64> {
        Ok(f64::from_bits(self.u64()?))
    }

    /// A GGUF string: u64 length + UTF-8 bytes.
    fn string(&mut self) -> Result<String> {
        let n = self.u64()?;
        ensure!(
            n <= self.b.len() as u64,
            "string length {n} overruns the file at offset {}",
            self.pos
        );
        let s = self.take(n as usize)?;
        String::from_utf8(s.to_vec())
            .map_err(|e| anyhow::anyhow!("invalid UTF-8 string at offset {}: {e}", self.pos))
    }
}

fn read_metadata_value(r: &mut Reader<'_>, tag: u32) -> Result<MetadataValue> {
    match tag {
        0 => Ok(MetadataValue::U8(r.u8()?)),
        1 => Ok(MetadataValue::I8(r.i8()?)),
        2 => Ok(MetadataValue::U16(r.u16()?)),
        3 => Ok(MetadataValue::I16(r.i16()?)),
        4 => Ok(MetadataValue::U32(r.u32()?)),
        5 => Ok(MetadataValue::I32(r.i32()?)),
        6 => Ok(MetadataValue::F32(r.f32()?)),
        7 => Ok(MetadataValue::Bool(r.u8()? != 0)),
        8 => Ok(MetadataValue::Str(r.string()?)),
        9 => {
            let elem = r.u32()?;
            ensure!(elem != 9, "nested GGUF arrays are not supported");
            let n = r.u64()?;
            ensure!(
                n <= r.b.len() as u64,
                "array length {n} overruns the file at offset {}",
                r.pos
            );
            let mut items = Vec::new();
            for _ in 0..n {
                items.push(read_metadata_value(r, elem)?);
            }
            Ok(MetadataValue::Array(items))
        }
        10 => Ok(MetadataValue::U64(r.u64()?)),
        11 => Ok(MetadataValue::I64(r.i64()?)),
        12 => Ok(MetadataValue::F64(r.f64()?)),
        other => bail!("unknown GGUF metadata type {other} at offset {}", r.pos),
    }
}

fn align_up(v: usize, alignment: u64) -> usize {
    let a = alignment as usize;
    v.div_ceil(a) * a
}

// ---------------------------------------------------------------------------
// f16 / bf16 conversions
// ---------------------------------------------------------------------------

/// Decode an IEEE-754 binary16 (half) to f32.
pub fn f16_to_f32(h: u16) -> f32 {
    let h = u32::from(h);
    let sign = (h & 0x8000) << 16;
    let exp = (h >> 10) & 0x1F;
    let man = h & 0x3FF;
    let bits = if exp == 0 {
        if man == 0 {
            sign
        } else {
            // Subnormal: value = man * 2^-24; normalize into an f32.
            let p = 31 - man.leading_zeros(); // msb position, 0..=9
            let e = 103 + p; // 127 + (p - 24)
            sign | (e << 23) | ((man & !(1 << p)) << 13)
        }
    } else if exp == 0x1F {
        sign | 0x7F80_0000 | (man << 13) // inf / nan
    } else {
        sign | ((exp + 112) << 23) | (man << 13) // exp + (127 - 15)
    };
    f32::from_bits(bits)
}

/// Encode an f32 to IEEE-754 binary16 (round-to-nearest-even). f32
/// subnormals underflow to zero; overflow becomes infinity.
pub fn f32_to_f16(x: f32) -> u16 {
    let bits = x.to_bits();
    let sign = ((bits >> 16) & 0x8000) as u16;
    let exp = ((bits >> 23) & 0xFF) as i32;
    let man = bits & 0x007F_FFFF;
    if exp == 0xFF {
        // inf / nan
        return if man == 0 {
            sign | 0x7C00
        } else {
            sign | 0x7C00 | 0x0200 | ((man >> 13) as u16 & 0x01FF)
        };
    }
    if exp == 0 {
        return sign; // f32 subnormal: far below the f16 range
    }
    let e16 = exp - 127 + 15;
    if e16 >= 0x1F {
        return sign | 0x7C00; // overflow -> inf
    }
    if e16 <= 0 {
        // f16 subnormal (or underflow): value = M * 2^(exp-150) with the
        // implicit bit; the f16 subnormal grid is m * 2^-24.
        let shift = 126 - exp;
        if shift >= 32 {
            return sign; // underflow
        }
        let m64 = (man | 0x0080_0000) as u64;
        let mut m = (m64 >> shift) as u32;
        let rem = m64 & ((1u64 << shift) - 1);
        let half = 1u64 << (shift - 1);
        if rem > half || (rem == half && (m & 1) == 1) {
            m += 1;
        }
        return if m >= 0x400 {
            sign | (1 << 10) // carried into the smallest normal
        } else {
            sign | m as u16
        };
    }
    // Normal: round the 23-bit mantissa to 10 bits (nearest-even).
    let mut m = man >> 13;
    let rem = man & 0x1FFF;
    if rem > 0x1000 || (rem == 0x1000 && (m & 1) == 1) {
        m += 1;
    }
    if m == 0x400 {
        let e16 = e16 + 1;
        if e16 >= 0x1F {
            return sign | 0x7C00;
        }
        return sign | ((e16 as u16) << 10);
    }
    sign | ((e16 as u16) << 10) | m as u16
}

/// Decode a bfloat16 (the high 16 bits of an f32) to f32.
pub fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits(u32::from(b) << 16)
}

/// Encode an f32 to bfloat16 (truncation of the low mantissa bits).
pub fn f32_to_bf16(x: f32) -> u16 {
    (x.to_bits() >> 16) as u16
}

// ---------------------------------------------------------------------------
// Dequantizers (gguf bytes -> f32, storage order)
// ---------------------------------------------------------------------------

fn dequantize_bytes(dtype: GgmlType, bytes: &[u8], numel: u64) -> Result<Vec<f32>> {
    match dtype {
        GgmlType::F32 => Ok(bytes
            .chunks(4)
            .map(|c| f32::from_bits(u32::from_le_bytes([c[0], c[1], c[2], c[3]])))
            .collect()),
        GgmlType::F16 => Ok(bytes
            .chunks(2)
            .map(|c| f16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        GgmlType::BF16 => Ok(bytes
            .chunks(2)
            .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
            .collect()),
        GgmlType::Q8_0 => Ok(dequant_q8_0(bytes)),
        GgmlType::Q4_0 => Ok(dequant_q4_0(bytes)),
        GgmlType::Q4_1 => Ok(dequant_q4_1(bytes)),
        GgmlType::I2_S => Ok(dequant_i2_s(bytes)),
        GgmlType::TQ1_0 => Ok(dequant_tq1_0(bytes)),
        GgmlType::TQ2_0 => Ok(dequant_tq2_0(bytes)),
        GgmlType::BitNetI2S => dequant_bitnet_i2_s(bytes, numel),
        other => bail!(
            "unsupported tensor type {} (id {})",
            other.name(),
            other.to_u32()
        ),
    }
    .map(|mut v: Vec<f32>| {
        v.truncate(numel as usize);
        v
    })
}

/// Q8_0: per 34-byte block, an f16 scale + 32 signed bytes;
/// `x[i] = q[i] * d`.
pub fn dequant_q8_0(bytes: &[u8]) -> Vec<f32> {
    ensure_block_len(bytes, 34);
    let mut out = Vec::with_capacity(bytes.len() / 34 * 32);
    for blk in bytes.chunks(34) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        for i in 0..32 {
            out.push(f32::from(blk[2 + i] as i8) * d);
        }
    }
    out
}

/// Q4_0: per 18-byte block, an f16 scale + 16 packed bytes; byte `j`
/// holds weight `j` in its low nibble and `j + 16` in its high nibble;
/// `x = (nibble - 8) * d`.
pub fn dequant_q4_0(bytes: &[u8]) -> Vec<f32> {
    ensure_block_len(bytes, 18);
    let mut out = Vec::with_capacity(bytes.len() / 18 * 32);
    for blk in bytes.chunks(18) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let mut vals = [0f32; 32];
        for j in 0..16 {
            let b = blk[2 + j];
            vals[j] = (f32::from(b & 0x0F) - 8.0) * d;
            vals[j + 16] = (f32::from(b >> 4) - 8.0) * d;
        }
        out.extend_from_slice(&vals);
    }
    out
}

/// Q4_1: per 20-byte block, f16 `d` + f16 `m` + 16 packed bytes (the
/// Q4_0 nibble layout); `x = nibble * d + m`.
pub fn dequant_q4_1(bytes: &[u8]) -> Vec<f32> {
    ensure_block_len(bytes, 20);
    let mut out = Vec::with_capacity(bytes.len() / 20 * 32);
    for blk in bytes.chunks(20) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let m = f16_to_f32(u16::from_le_bytes([blk[2], blk[3]]));
        let mut vals = [0f32; 32];
        for j in 0..16 {
            let b = blk[4 + j];
            vals[j] = f32::from(b & 0x0F) * d + m;
            vals[j + 16] = f32::from(b >> 4) * d + m;
        }
        out.extend_from_slice(&vals);
    }
    out
}

/// I2_S: per 66-byte block, an f16 scale + 64 bytes of 2-bit
/// two's-complement codes (LSB-first); `x = q * d` with
/// `0 -> 0, 1 -> 1, 2 -> -2, 3 -> -1`.
pub fn dequant_i2_s(bytes: &[u8]) -> Vec<f32> {
    ensure_block_len(bytes, 66);
    let mut out = Vec::with_capacity(bytes.len() / 66 * 256);
    for blk in bytes.chunks(66) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        for i in 0..256 {
            let code = (qs[i / 4] >> (2 * (i % 4))) & 0x03;
            let q = match code {
                0 => 0,
                1 => 1,
                2 => -2,
                _ => -1,
            };
            out.push(q as f32 * d);
        }
    }
    out
}

/// BitNetI2S: `numel/4` packed 2-bit codes plus a 32-byte tail whose
/// first f32 is the per-tensor scale (the BitNet fork's runtime reads it
/// as `*(const float *)(data + numel/4)`; the remaining 28 tail bytes are
/// unused — real files carry writer junk there).
///
/// Codes are laid out in 4x32 planes per 128-element group, MSB-first:
/// group byte `gp`, bit-pair `p` (shift `6 - 2p`) -> element `p*32 + gp`;
/// the code map is `0 -> -1, 1 -> 0, 2 -> +1, 3 -> 0` (code 3 is never
/// produced). This is the fork's canonical `dequantize_row_i2_s` / i2s
/// GEMM layout — verified against a real BitNet b1.58 GGUF (the codes
/// decode to a clean {-1, 0, +1} distribution). Elements must be a
/// multiple of 128: the reference kernels process whole 128-element
/// groups (a ragged tail is not runnable by them).
pub fn dequant_bitnet_i2_s(bytes: &[u8], numel: u64) -> Result<Vec<f32>> {
    ensure!(
        numel % 128 == 0,
        "BitNetI2S: {numel} elements not divisible by 128 (the reference \
         kernels process whole 128-element groups)"
    );
    let packed_len = (numel / 4) as usize;
    ensure!(
        bytes.len() >= packed_len + 32,
        "BitNetI2S: {} data bytes, expected at least {}",
        bytes.len(),
        packed_len + 32
    );
    let mut scale_bytes = [0u8; 4];
    scale_bytes.copy_from_slice(&bytes[packed_len..packed_len + 4]);
    let scale = f32::from_le_bytes(scale_bytes);
    // map2bit: code -> {-1, 0, +1, 0}.
    const MAP2BIT: [f32; 4] = [-1.0, 0.0, 1.0, 0.0];
    let packed = &bytes[..packed_len];
    let mut out = vec![0.0f32; numel as usize];
    for (g, grp) in packed.chunks_exact(32).enumerate() {
        let base = g as u64 * 128;
        for (gp, &byte) in grp.iter().enumerate() {
            for p in 0..4usize {
                let code = ((byte >> (6 - 2 * p)) & 0x03) as usize;
                let idx = (base + p as u64 * 32 + gp as u64) as usize;
                out[idx] = MAP2BIT[code] * scale;
            }
        }
    }
    Ok(out)
}

/// The TQ1_0 pair table: 3 bits per weight pair index into these eight
/// `{-1, 0, +1}` pairs (the `(-1, -1)` pair is not representable — the
/// quantizer rounds it to `(-1, 0)`).
const TQ1_PAIRS: [(i32, i32); 8] = [
    (0, 0),
    (0, 1),
    (0, -1),
    (1, 0),
    (1, 1),
    (-1, 0),
    (-1, 1),
    (1, -1),
];

/// TQ1_0: per 50-byte block, an f16 scale + 48 bytes holding 128 weight
/// pairs at 3 bits each (LSB-first); `x = pair_value * d`. (Reconstructed
/// packing — see the module doc.)
pub fn dequant_tq1_0(bytes: &[u8]) -> Vec<f32> {
    ensure_block_len(bytes, 50);
    let mut out = Vec::with_capacity(bytes.len() / 50 * 256);
    for blk in bytes.chunks(50) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..50];
        for j in 0..128 {
            let code = read_bits_le(qs, j * 3, 3) as usize;
            let (lo, hi) = TQ1_PAIRS[code];
            out.push(lo as f32 * d);
            out.push(hi as f32 * d);
        }
    }
    out
}

/// TQ2_0: per 66-byte block, an f16 scale + 64 bytes of 2-bit codes
/// (LSB-first); `x = (code - 1) * d`. (Reconstructed packing — see the
/// module doc.)
pub fn dequant_tq2_0(bytes: &[u8]) -> Vec<f32> {
    ensure_block_len(bytes, 66);
    let mut out = Vec::with_capacity(bytes.len() / 66 * 256);
    for blk in bytes.chunks(66) {
        let d = f16_to_f32(u16::from_le_bytes([blk[0], blk[1]]));
        let qs = &blk[2..66];
        for i in 0..256 {
            let code = read_bits_le(qs, i * 2, 2);
            out.push((code as f32 - 1.0) * d);
        }
    }
    out
}

fn ensure_block_len(bytes: &[u8], block_bytes: usize) {
    debug_assert!(bytes.len() % block_bytes == 0);
}

/// Read `n` (<= 32) bits at a bit offset from a byte slice, LSB-first.
fn read_bits_le(data: &[u8], bit: usize, n: u32) -> u32 {
    let byte = bit / 8;
    let off = bit % 8;
    let mut v: u64 = 0;
    for i in 0..8 {
        if let Some(&b) = data.get(byte + i) {
            v |= (b as u64) << (8 * i);
        }
    }
    ((v >> off) & ((1u64 << n) - 1)) as u32
}

// ---------------------------------------------------------------------------
// Quantizers (f32 -> gguf bytes; synthetic GGUF construction + tests)
// ---------------------------------------------------------------------------

/// Encode f32 values as raw LE f32 bytes.
pub fn quantize_f32(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 4);
    for &v in values {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

/// Encode f32 values as LE f16 bytes.
pub fn quantize_f16(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_f16(v).to_le_bytes());
    }
    out
}

/// Encode f32 values as LE bfloat16 bytes.
pub fn quantize_bf16(values: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(values.len() * 2);
    for &v in values {
        out.extend_from_slice(&f32_to_bf16(v).to_le_bytes());
    }
    out
}

/// Quantize to Q8_0 (per 32-weight block: absmax scale, symmetric).
pub fn quantize_q8_0(values: &[f32]) -> Vec<u8> {
    ensure_block(values, 32);
    let mut out = Vec::with_capacity(values.len() / 32 * 34);
    for blk in values.chunks(32) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if amax > 0.0 && amax.is_finite() {
            amax / 127.0
        } else {
            1.0
        };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        for &v in blk {
            let q = if v.is_finite() {
                (v / d).round().clamp(-127.0, 127.0) as i8
            } else {
                0
            };
            out.push(q as u8);
        }
    }
    out
}

/// Quantize to Q4_0 (per 32-weight block: absmax scale `d = amax/7` —
/// the offset-nibble range is `[-8, 7]`, so `/7` keeps `+-amax` inside
/// it without clipping; nibbles offset by 8, `q[j] | q[j+16] << 4`
/// packing).
pub fn quantize_q4_0(values: &[f32]) -> Vec<u8> {
    ensure_block(values, 32);
    let mut out = Vec::with_capacity(values.len() / 32 * 18);
    for blk in values.chunks(32) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if amax > 0.0 && amax.is_finite() {
            amax / 7.0
        } else {
            1.0
        };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut qs = [0u8; 16];
        for (i, &v) in blk.iter().enumerate() {
            let q = if v.is_finite() {
                (v / d).round().clamp(-8.0, 7.0)
            } else {
                0.0
            };
            let nib = (q + 8.0) as u32 & 0x0F;
            qs[i % 16] |= (nib << (4 * (i / 16))) as u8;
        }
        out.extend_from_slice(&qs);
    }
    out
}

/// Quantize to Q4_1 (per 32-weight block: min/max scale, unsigned
/// nibbles, `q[j] | q[j+16] << 4` packing).
pub fn quantize_q4_1(values: &[f32]) -> Vec<u8> {
    ensure_block(values, 32);
    let mut out = Vec::with_capacity(values.len() / 32 * 20);
    for blk in values.chunks(32) {
        let mut min = f32::INFINITY;
        let mut max = f32::NEG_INFINITY;
        for &v in blk {
            if v.is_finite() {
                min = min.min(v);
                max = max.max(v);
            }
        }
        if !min.is_finite() {
            min = 0.0;
            max = 0.0;
        }
        let m = min;
        let d = if max > min { (max - min) / 15.0 } else { 1.0 };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        out.extend_from_slice(&f32_to_f16(m).to_le_bytes());
        let mut qs = [0u8; 16];
        for (i, &v) in blk.iter().enumerate() {
            let q = if v.is_finite() && d > 0.0 {
                ((v - m) / d).round().clamp(0.0, 15.0)
            } else {
                0.0
            };
            let nib = q as u32 & 0x0F;
            qs[i % 16] |= (nib << (4 * (i / 16))) as u8;
        }
        out.extend_from_slice(&qs);
    }
    out
}

/// Quantize to I2_S (per 256-weight block: absmax scale `d = amax/2`,
/// 2-bit two's-complement codes LSB-first, `q` clamped to `[-2, 1]`).
pub fn quantize_i2_s(values: &[f32]) -> Vec<u8> {
    ensure_block(values, 256);
    let mut out = Vec::with_capacity(values.len() / 256 * 66);
    for blk in values.chunks(256) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if amax > 0.0 && amax.is_finite() {
            amax / 2.0
        } else {
            1.0
        };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut qs = [0u8; 64];
        for (i, &v) in blk.iter().enumerate() {
            let q = if v.is_finite() {
                (v / d).round().clamp(-2.0, 1.0) as i32
            } else {
                0
            };
            let code = match q {
                0 => 0,
                1 => 1,
                -1 => 3,
                _ => 2, // -2
            };
            qs[i / 4] |= (code as u8) << (2 * (i % 4));
        }
        out.extend_from_slice(&qs);
    }
    out
}

/// Quantize to BitNetI2S: the per-tensor absmax scale (1.0 for an
/// all-zero tensor) is written as the first f32 of a 32-byte zero-padded
/// tail; values round to the nearest trit of `x / scale` (clamped to
/// {-1, 0, +1}), coded `{-1, 0, +1}` -> `{0, 1, 2}` and packed in the
/// 4x32-plane layout (see [`dequant_bitnet_i2_s`]). Ternary inputs that
/// are multiples of the scale round-trip bit-exactly.
pub fn quantize_bitnet_i2_s(values: &[f32]) -> Result<Vec<u8>> {
    ensure!(
        values.len() % 128 == 0,
        "BitNetI2S: {} values not divisible by 128",
        values.len()
    );
    let amax = values.iter().fold(0.0f32, |m, &v| {
        m.max(if v.is_finite() { v.abs() } else { 0.0 })
    });
    let scale = if amax > 0.0 { amax } else { 1.0 };
    let mut packed = vec![0u8; values.len() / 4];
    for (i, &v) in values.iter().enumerate() {
        let q = if v.is_finite() {
            (v / scale).round().clamp(-1.0, 1.0) as i32
        } else {
            0
        };
        let code = match q {
            -1 => 0u8,
            0 => 1,
            _ => 2, // +1
        };
        // Plane layout: element i = plane p*32 + gp <- byte gp, bits 6-2p.
        let (p, gp) = (i % 128 / 32, i % 32);
        packed[i / 128 * 32 + gp] |= code << (6 - 2 * p);
    }
    let mut out = packed;
    out.extend_from_slice(&scale.to_le_bytes());
    out.extend_from_slice(&[0u8; 28]);
    Ok(out)
}

/// Quantize to TQ1_0 (per 256-weight block: absmax scale, ternary
/// threshold at `amax/2`, 3 bits per pair LSB-first). (Reconstructed
/// packing — see the module doc; the `(-1, -1)` pair rounds to `(-1, 0)`.)
pub fn quantize_tq1_0(values: &[f32]) -> Vec<u8> {
    ensure_block(values, 256);
    let mut out = Vec::with_capacity(values.len() / 256 * 50);
    for blk in values.chunks(256) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if amax > 0.0 && amax.is_finite() {
            amax
        } else {
            1.0
        };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut qs = [0u8; 48];
        let t = d / 2.0;
        let tri = |v: f32| -> i32 {
            if !v.is_finite() || v.abs() < t {
                0
            } else if v > 0.0 {
                1
            } else {
                -1
            }
        };
        for j in 0..128 {
            let lo = tri(blk[2 * j]);
            let hi = tri(blk[2 * j + 1]);
            // Pair index in the table; (-1, -1) is unrepresentable and
            // rounds to (-1, 0).
            let mut code = 0usize;
            for (k, &(pl, ph)) in TQ1_PAIRS.iter().enumerate() {
                if pl == lo && ph == hi {
                    code = k;
                    break;
                }
            }
            if lo == -1 && hi == -1 {
                code = 5; // (-1, 0)
            }
            write_bits_le(&mut qs, j * 3, 3, code as u32);
        }
        out.extend_from_slice(&qs);
    }
    out
}

/// Quantize to TQ2_0 (per 256-weight block: absmax scale, `q =
/// clamp(round(x/d), -1, 2)` stored as `q + 1`, 2 bits LSB-first).
/// (Reconstructed packing — see the module doc.)
pub fn quantize_tq2_0(values: &[f32]) -> Vec<u8> {
    ensure_block(values, 256);
    let mut out = Vec::with_capacity(values.len() / 256 * 66);
    for blk in values.chunks(256) {
        let amax = blk.iter().fold(0.0f32, |m, &v| m.max(v.abs()));
        let d = if amax > 0.0 && amax.is_finite() {
            amax
        } else {
            1.0
        };
        out.extend_from_slice(&f32_to_f16(d).to_le_bytes());
        let mut qs = [0u8; 64];
        for (i, &v) in blk.iter().enumerate() {
            let q = if v.is_finite() {
                (v / d).round().clamp(-1.0, 2.0)
            } else {
                0.0
            };
            let code = (q + 1.0) as u32 & 0x03;
            qs[i / 4] |= (code as u8) << (2 * (i % 4));
        }
        out.extend_from_slice(&qs);
    }
    out
}

/// Quantize f32 values to a GGUF tensor type's byte layout (the raw
/// types pass through; the block types quantize per block).
pub fn quantize_gguf(values: &[f32], dtype: GgmlType) -> Result<Vec<u8>> {
    let out = match dtype {
        GgmlType::F32 => quantize_f32(values),
        GgmlType::F16 => quantize_f16(values),
        GgmlType::BF16 => quantize_bf16(values),
        GgmlType::Q8_0 => quantize_q8_0(values),
        GgmlType::Q4_0 => quantize_q4_0(values),
        GgmlType::Q4_1 => quantize_q4_1(values),
        GgmlType::I2_S => quantize_i2_s(values),
        GgmlType::TQ1_0 => quantize_tq1_0(values),
        GgmlType::TQ2_0 => quantize_tq2_0(values),
        GgmlType::BitNetI2S => quantize_bitnet_i2_s(values)?,
        other => bail!(
            "unsupported tensor type {} (id {})",
            other.name(),
            other.to_u32()
        ),
    };
    let info_len = TensorInfo {
        name: String::new(),
        dims: vec![values.len() as u32],
        dtype,
        offset: 0,
    }
    .byte_len()?;
    ensure!(
        out.len() == info_len as usize,
        "quantize_gguf: {} bytes, expected {info_len}",
        out.len()
    );
    Ok(out)
}

fn ensure_block(values: &[f32], block: usize) {
    debug_assert!(values.len() % block == 0);
}

fn write_bits_le(data: &mut [u8], bit: usize, _n: u32, v: u32) {
    let byte = bit / 8;
    let off = bit % 8;
    // A 3-bit field never straddles more than two bytes when the source
    // is 48 bytes and `bit < 384`; write the low byte, then the carry.
    data[byte] |= ((v << off) & 0xFF) as u8;
    if off + 3 > 8 {
        data[byte + 1] |= ((v >> (8 - off)) & 0xFF) as u8;
    }
}

// ---------------------------------------------------------------------------
// Requantization into the sdac weight domain
// ---------------------------------------------------------------------------

/// The per-tensor absmax the requantization scale is derived from: the
/// largest finite magnitude in `values` (non-finite entries are ignored;
/// an all-non-finite tensor gives 0.0). This is the exact statistic
/// [`requantize`] folds internally — exposed so the extraction-time scale
/// plumbing (and any downstream calibration that needs the float units
/// per quantization unit, e.g. the ternary `amax = s` of a BitNetI2_S
/// tensor) can derive the same per-tensor scale without duplicating the
/// finite-value handling.
pub fn tensor_absmax(values: &[f32]) -> f32 {
    values.iter().fold(
        0.0f32,
        |m, &v| if v.is_finite() { m.max(v.abs()) } else { m },
    )
}

/// Requantize f32 values into the sdac weight domain of `precision`
/// (per-tensor absmax scaling, round-to-nearest, clamp):
///
/// - `Int8` -> `[-127, 127]` (the [`crate::rng`] draw range),
/// - `Int4` -> `[-7, 7]`,
/// - `Ternary` -> `{-1, 0, +1}` (round-to-nearest with a 0.5 deadband).
///
/// Non-finite inputs map to 0; an all-zero (or non-finite) tensor maps
/// to all zeros. The output is always valid for
/// [`crate::model::pack_weights`].
pub fn requantize(values: &[f32], precision: Precision) -> Vec<i32> {
    let range: f32 = match precision {
        Precision::Int8 => 127.0,
        Precision::Int4 => 7.0,
        Precision::Ternary => 1.0,
    };
    let amax = tensor_absmax(values);
    if amax == 0.0 {
        return vec![0; values.len()];
    }
    let scale = range / amax;
    values
        .iter()
        .map(|&v| {
            if !v.is_finite() {
                return 0;
            }
            let q = (v * scale).round();
            q.clamp(-range, range) as i32
        })
        .collect()
}

// ---------------------------------------------------------------------------
// Extracted model artifacts
// ---------------------------------------------------------------------------

/// One dequantized GGUF tensor (values in GGUF storage order: `dims[0]`
/// fastest).
#[derive(Debug, Clone, PartialEq)]
pub struct GgufTensor {
    /// The tensor name.
    pub name: String,
    /// Dimensions in GGUF order (`dims[0]` fastest).
    pub dims: Vec<u32>,
    /// The source tensor type.
    pub dtype: GgmlType,
    /// The dequantized values (row-major in storage order).
    pub values: Vec<f32>,
}

impl GgufTensor {
    /// The matrix view `(rows, cols)`: `cols = dims[0]`,
    /// `rows = prod(dims[1..])`.
    pub fn shape(&self) -> (usize, usize) {
        let cols = self.dims.first().copied().unwrap_or(0) as usize;
        let rows = self.dims[1..]
            .iter()
            .fold(1usize, |acc, &d| acc * d as usize);
        (rows, cols)
    }

    /// Row `r` of the matrix view.
    pub fn row(&self, r: usize) -> Option<&[f32]> {
        let cols = self.dims.first().copied().unwrap_or(0) as usize;
        self.values.get(r * cols..(r + 1) * cols)
    }
}

/// The tokenizer vocabulary (`tokenizer.ggml.*` metadata).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct GgufVocab {
    /// Token strings by id.
    pub tokens: Vec<String>,
    /// Token scores (empty when the file has none).
    pub scores: Vec<f32>,
    /// BPE merge rules (empty when the file has none; reserved — the v1
    /// tokenizer is a greedy longest-match over [`GgufVocab::tokens`]).
    pub merges: Vec<String>,
}

/// The full GGUF extraction: the model graph, every tensor dequantized,
/// the vocabulary, and the embedding / LM-head tables for token inference.
#[derive(Debug, Clone)]
pub struct GgufModel {
    /// The extracted model graph (see [`GgufFile::extract_model_graph`]).
    pub graph: ModelGraph,
    /// Every tensor in the file, dequantized.
    pub tensors: Vec<GgufTensor>,
    /// The tokenizer vocabulary, when the file carries one.
    pub vocab: Option<GgufVocab>,
    /// `token_embd.weight` (the `(vocab, d)` embedding table), when present.
    pub embedding: Option<GgufTensor>,
    /// `output.weight` (the `(d, vocab)` LM head) — or the embedding
    /// table when the head is tied — when present.
    pub lm_head: Option<GgufTensor>,
}

/// The v1 tokenizer: greedy longest-match over the vocabulary token
/// strings, with a single-byte fallback (characters that match no token
/// are skipped — a full BPE merge decoder can be layered on later without
/// changing the bundle format).
#[derive(Debug, Clone)]
pub struct VocabTokenizer<'a> {
    vocab: &'a GgufVocab,
    map: HashMap<&'a str, u32>,
    max_len: usize,
}

impl<'a> VocabTokenizer<'a> {
    /// Build a tokenizer over `vocab`.
    pub fn new(vocab: &'a GgufVocab) -> Self {
        let mut map = HashMap::with_capacity(vocab.tokens.len());
        let mut max_len = 1usize;
        for (id, t) in vocab.tokens.iter().enumerate() {
            max_len = max_len.max(t.len());
            map.entry(t.as_str()).or_insert(id as u32);
        }
        VocabTokenizer {
            vocab,
            map,
            max_len,
        }
    }

    /// The vocabulary behind the tokenizer.
    pub fn vocab(&self) -> &'a GgufVocab {
        self.vocab
    }

    /// The token string of one id.
    pub fn token(&self, id: u32) -> Option<&str> {
        self.vocab.tokens.get(id as usize).map(String::as_str)
    }

    /// Encode text to token ids (greedy longest match; unmatched
    /// characters are skipped).
    pub fn encode(&self, text: &str) -> Vec<u32> {
        let b = text.as_bytes();
        let mut pos = 0usize;
        let mut out = Vec::new();
        while pos < b.len() {
            let end_max = (pos + self.max_len).min(b.len());
            let mut matched = None;
            for end in (pos + 1..=end_max).rev() {
                if let Ok(s) = std::str::from_utf8(&b[pos..end]) {
                    if let Some(&id) = self.map.get(s) {
                        matched = Some((end, id));
                        break;
                    }
                }
            }
            match matched {
                Some((end, id)) => {
                    out.push(id);
                    pos = end;
                }
                // Byte fallback: no token starts here — skip the byte
                // (single-byte tokens already matched above).
                None => pos += 1,
            }
        }
        out
    }

    /// Decode token ids back to text (unknown ids contribute nothing).
    pub fn decode(&self, ids: &[u32]) -> String {
        let mut s = String::new();
        for &id in ids {
            if let Some(t) = self.vocab.tokens.get(id as usize) {
                s.push_str(t);
            }
        }
        s
    }
}

// ---------------------------------------------------------------------------
// Synthetic GGUF builder (tests + tooling)
// ---------------------------------------------------------------------------

/// Builds synthetic GGUF v3 binaries (metadata + tensors with computed
/// offsets and alignment padding). Used by the unit tests and by tooling
/// that needs a valid `.gguf` without a real model file.
#[derive(Debug, Clone, Default)]
pub struct GgufBuilder {
    kvs: Vec<(String, MetadataValue)>,
    tensors: Vec<(String, Vec<u32>, GgmlType, Vec<u8>)>,
    alignment: u64,
}

impl GgufBuilder {
    /// A new builder (alignment 32, version 3).
    pub fn new() -> Self {
        GgufBuilder {
            alignment: GGUF_DEFAULT_ALIGNMENT,
            ..Default::default()
        }
    }

    /// Set the tensor-data alignment (must be a power of two).
    pub fn with_alignment(mut self, alignment: u64) -> Self {
        self.alignment = alignment;
        self
    }

    /// Set (or replace) one metadata KV pair.
    pub fn set_kv(&mut self, key: &str, value: MetadataValue) -> &mut Self {
        match self.kvs.iter_mut().find(|(k, _)| k == key) {
            Some(slot) => slot.1 = value,
            None => self.kvs.push((key.to_string(), value)),
        }
        self
    }

    /// Append one tensor (raw bytes; the size is checked against
    /// `dims x dtype` immediately).
    pub fn add_tensor(
        &mut self,
        name: &str,
        dims: &[u32],
        dtype: GgmlType,
        data: Vec<u8>,
    ) -> Result<&mut Self> {
        let info = TensorInfo {
            name: name.to_string(),
            dims: dims.to_vec(),
            dtype,
            offset: 0,
        };
        let expect = info.byte_len()?;
        ensure!(
            expect as usize == data.len(),
            "tensor `{name}`: {} data bytes, expected {expect}",
            data.len()
        );
        self.tensors
            .push((name.to_string(), dims.to_vec(), dtype, data));
        Ok(self)
    }

    /// Quantize + append one tensor in a single call.
    pub fn add_tensor_quantized(
        &mut self,
        name: &str,
        dims: &[u32],
        dtype: GgmlType,
        values: &[f32],
    ) -> Result<&mut Self> {
        let data = quantize_gguf(values, dtype)?;
        self.add_tensor(name, dims, dtype, data)
    }

    /// Serialize the file (header + KV store + tensor descriptors +
    /// alignment padding + tensor data).
    pub fn finish(&self) -> Result<Vec<u8>> {
        let mut out = Vec::new();
        out.extend_from_slice(&GGUF_MAGIC.to_le_bytes());
        out.extend_from_slice(&GGUF_VERSION.to_le_bytes());
        out.extend_from_slice(&(self.tensors.len() as u64).to_le_bytes());
        out.extend_from_slice(&(self.kvs.len() as u64).to_le_bytes());

        for (key, value) in &self.kvs {
            write_string(&mut out, key);
            write_metadata_value(&mut out, value)?;
        }

        // Tensor descriptors: compute the data-section layout first so the
        // offsets are exact (the sizes were validated at add time).
        let mut infos: Vec<(TensorInfo, usize)> = Vec::with_capacity(self.tensors.len());
        let mut cursor = 0u64;
        for (name, dims, dtype, data) in &self.tensors {
            let info = TensorInfo {
                name: name.clone(),
                dims: dims.clone(),
                dtype: *dtype,
                offset: cursor,
            };
            cursor += info.byte_len()?;
            infos.push((info, data.len()));
        }
        for (info, _) in &infos {
            write_string(&mut out, &info.name);
            out.extend_from_slice(&(info.dims.len() as u32).to_le_bytes());
            for &d in &info.dims {
                // Dims are u64 in the GGUF v2+ layout (see `parse`).
                out.extend_from_slice(&(d as u64).to_le_bytes());
            }
            out.extend_from_slice(&info.dtype.to_u32().to_le_bytes());
            out.extend_from_slice(&info.offset.to_le_bytes());
        }

        // Alignment padding, then the tensor data in descriptor order.
        while out.len() % self.alignment as usize != 0 {
            out.push(0);
        }
        for (_, _, _, data) in &self.tensors {
            out.extend_from_slice(data);
        }
        Ok(out)
    }
}

fn write_string(out: &mut Vec<u8>, s: &str) {
    out.extend_from_slice(&(s.len() as u64).to_le_bytes());
    out.extend_from_slice(s.as_bytes());
}

/// Write one metadata value (u32 type tag + body) — the KV value form.
fn write_metadata_value(out: &mut Vec<u8>, value: &MetadataValue) -> Result<()> {
    out.extend_from_slice(&tag_of(value).to_le_bytes());
    write_metadata_body(out, value)
}

/// Write one metadata value's body (no type tag). Array elements are
/// stored without a per-element tag (GGUF spec): the array's element
/// type covers every element, so the parser reads them back with the
/// element type alone.
fn write_metadata_body(out: &mut Vec<u8>, value: &MetadataValue) -> Result<()> {
    match value {
        MetadataValue::U8(v) => out.push(*v),
        MetadataValue::I8(v) => out.push(*v as u8),
        MetadataValue::U16(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::I16(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::U32(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::I32(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::F32(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::Bool(v) => out.push(u8::from(*v)),
        MetadataValue::Str(v) => write_string(out, v),
        MetadataValue::Array(items) => {
            // Element type: the first item's tag (GGUF arrays are flat
            // and homogeneous), then the length, then the untagged
            // element bodies.
            let elem = items.first().map(tag_of).ok_or_else(|| {
                anyhow::anyhow!("cannot serialize an empty array (no element type)")
            })?;
            out.extend_from_slice(&elem.to_le_bytes());
            out.extend_from_slice(&(items.len() as u64).to_le_bytes());
            for it in items {
                write_metadata_body(out, it)?;
            }
        }
        MetadataValue::U64(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::I64(v) => out.extend_from_slice(&v.to_le_bytes()),
        MetadataValue::F64(v) => out.extend_from_slice(&v.to_le_bytes()),
    }
    Ok(())
}

fn tag_of(v: &MetadataValue) -> u32 {
    match v {
        MetadataValue::U8(_) => 0,
        MetadataValue::I8(_) => 1,
        MetadataValue::U16(_) => 2,
        MetadataValue::I16(_) => 3,
        MetadataValue::U32(_) => 4,
        MetadataValue::I32(_) => 5,
        MetadataValue::F32(_) => 6,
        MetadataValue::Bool(_) => 7,
        MetadataValue::Str(_) => 8,
        MetadataValue::Array(_) => 9,
        MetadataValue::U64(_) => 10,
        MetadataValue::I64(_) => 11,
        MetadataValue::F64(_) => 12,
    }
}

#[cfg(test)]
mod tests;
