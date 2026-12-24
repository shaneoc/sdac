//! Model topology graph (model.toml / JSON IR).

use anyhow::{Result, bail, ensure};
use serde::{Deserialize, Serialize};

/// Compute precision for weights.
///
/// `Ternary` weights are {-1, 0, +1} and map to multiplierless add/sub/skip
/// PEs in silicon; they are stored bit-packed, 2 bits per weight (4 trits
/// per off-chip byte and per W-bank slice row: `0b00` = 0, `0b01` = +1,
/// `0b11` = -1; `0b10` is never produced). `Int4` weights are stored
/// bit-packed, 4 bits per weight (2 per byte, sign-extended).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "PascalCase")]
pub enum Precision {
    #[default]
    Int8,
    Int4,
    Ternary,
}

impl Precision {
    /// Storage width of a weight element in bits (the canonical packed
    /// width: Int8 = 8, Int4 = 4, Ternary = 2).
    pub fn weight_bits(self) -> u32 {
        match self {
            Precision::Int8 => 8,
            Precision::Int4 => 4,
            Precision::Ternary => 2,
        }
    }

    /// Canonical name (for reports / RTL identifiers).
    pub fn name(self) -> &'static str {
        match self {
            Precision::Int8 => "int8",
            Precision::Int4 => "int4",
            Precision::Ternary => "ternary",
        }
    }

    /// The `DmaLoad` packing-mode flag (`flags[1:0]`) that encodes this
    /// precision's off-chip element packing: Int8 = 0 (raw bytes),
    /// Int4 = 1 (2 weights/byte), Ternary = 2 (4 trits/byte).
    pub fn dma_pack_flag(self) -> u8 {
        match self {
            Precision::Int8 => 0,
            Precision::Int4 => 1,
            Precision::Ternary => 2,
        }
    }
}

/// The off-chip row length in bytes of a packed weight row of `cols`
/// elements: `ceil(cols * weight_bits / 8)`.
pub fn packed_row_bytes(cols: u32, precision: Precision) -> u32 {
    (u64::from(cols) * u64::from(precision.weight_bits())).div_ceil(8) as u32
}

/// The one-weight element code of `v` under `precision` (the canonical
/// sub-byte encoding: Int8/Int4 are the value's two's-complement code,
/// Ternary maps 0/+1/-1 to `0b00`/`0b01`/`0b11`).
fn element_code(v: i32, precision: Precision) -> Result<u32> {
    match precision {
        Precision::Int8 => Ok(v as u32 & 0xff),
        Precision::Int4 => {
            ensure!(
                (-8..=7).contains(&v),
                "Int4 weight {v} out of range [-8, 7]"
            );
            Ok(v as u32 & 0xf)
        }
        Precision::Ternary => match v {
            0 => Ok(0b00),
            1 => Ok(0b01),
            -1 => Ok(0b11),
            other => bail!("Ternary weight {other} not in {{-1, 0, +1}}"),
        },
    }
}

/// Pack a `rows x cols` row-major block of `precision` weights into `dst`
/// (`dst.len()` must be at least `rows * packed_row_bytes(cols, precision)`).
///
/// Canonical little-endian sub-byte layout, row-major: within each row the
/// element of column `j` sits at bit `[j * weight_bits, (j + 1) * weight_bits)`
/// (the low nibble holds the lower column index for Int4, the low crumb for
/// Ternary), and the trailing sub-byte padding of a ragged row (`cols % 2 != 0`
/// for Int4, `cols % 4 != 0` for Ternary) is zero-filled.
pub fn pack_weights(
    dst: &mut [u8],
    rows: u32,
    vals: &[i32],
    cols: u32,
    precision: Precision,
) -> Result<()> {
    let stride = packed_row_bytes(cols, precision);
    let need = rows as usize * stride as usize;
    ensure!(
        dst.len() >= need,
        "pack_weights: destination {} bytes, need {need}",
        dst.len()
    );
    ensure!(
        vals.len() >= (rows * cols) as usize,
        "pack_weights: {} values, need {}",
        vals.len(),
        (rows * cols) as usize
    );
    let wb = precision.weight_bits();
    debug_assert_eq!(8 % wb, 0, "weight_bits must divide 8");
    for r in 0..rows {
        let base = r as usize * stride as usize;
        // Zero the row (the ragged tail's padding bits stay 0).
        for byte in dst[base..base + stride as usize].iter_mut() {
            *byte = 0;
        }
        for c in 0..cols {
            let v = vals[r as usize * cols as usize + c as usize];
            let code = element_code(v, precision)?;
            // `wb` divides 8, so an element never straddles a byte boundary:
            // column c sits at bit (c * wb) % 8 of byte (c * wb) / 8.
            let bit = c as usize * wb as usize;
            let byte_i = bit / 8;
            let shift = bit % 8;
            dst[base + byte_i] |= (code << shift) as u8;
        }
    }
    Ok(())
}

/// Unpack a `rows x cols` packed weight block (the inverse of
/// [`pack_weights`]: `src.len()` must be at least
/// `rows * packed_row_bytes(cols, precision)`). The undefined Ternary code
/// `0b10` decodes to -1, matching the ternary PE's `b != 0 && b != 1 -> -a`
/// rule (the packer never produces it).
pub fn unpack_weights(src: &[u8], rows: u32, cols: u32, precision: Precision) -> Result<Vec<i32>> {
    let stride = packed_row_bytes(cols, precision);
    let need = rows as usize * stride as usize;
    ensure!(
        src.len() >= need,
        "unpack_weights: source {} bytes, need {need}",
        src.len()
    );
    let wb = precision.weight_bits();
    debug_assert_eq!(8 % wb, 0, "weight_bits must divide 8");
    let mut out = Vec::with_capacity((rows * cols) as usize);
    for r in 0..rows {
        let base = r as usize * stride as usize;
        for c in 0..cols {
            let bit = c as usize * wb as usize;
            let code = (u32::from(src[base + bit / 8]) >> (bit % 8)) & ((1 << wb) - 1);
            out.push(match precision {
                Precision::Int8 => {
                    let v = code as i32;
                    if v >= 128 { v - 256 } else { v }
                }
                Precision::Int4 => {
                    let v = code as i32;
                    if v >= 8 { v - 16 } else { v }
                }
                Precision::Ternary => match code {
                    0b00 => 0,
                    0b01 => 1,
                    // `0b10` is undefined (the packer never produces it);
                    // it decodes to -1 like the ternary PE's catch-all.
                    _ => -1,
                },
            });
        }
    }
    Ok(out)
}

/// A single layer of the model graph.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "kind", rename_all = "PascalCase")]
pub enum LayerSpec {
    /// C(m×n) = A(m×k) · B(k×n).
    MatMul {
        m: u32,
        n: u32,
        k: u32,
        weight: Precision,
        act: Precision,
    },
    /// Self-attention block: d = d_model, heads, d_head = d / heads.
    ///
    /// Lowers to QKV projections + per-head (QK^T, softmax, PV) + output
    /// projection (see `docs/architecture.md` §5.1).
    ///
    /// `kv_heads` (optional, defaults to `heads`) enables grouped-query
    /// attention: K/V are projected to `kv_heads` head groups and head `h`
    /// attends to group `h / (heads / kv_heads)`. `rope_dim` (optional,
    /// defaults to the full `d_head`) enables RoPE on the Q and K heads
    /// right before the QK^T; `rope_dim` is even and ≤ `d_head` (partial
    /// RoPE leaves the trailing dims untouched).
    FusedAttention {
        m: u32,
        d: u32,
        heads: u32,
        weight: Precision,
        act: Precision,
        #[serde(default)]
        kv_heads: Option<u32>,
        #[serde(default)]
        rope_dim: Option<u32>,
    },
    /// Row-wise RMS normalization (input = output = m×n, Int8 domain).
    RmsNorm { m: u32, n: u32 },
    /// Weighted row-wise RMS normalization: `h = rmsnorm(x)` followed by the
    /// learned per-channel scale `h_i *= w_i` (the `*_norm.weight` of the
    /// reference engines). Lowers to the [`LayerSpec::RmsNorm`] vec op plus a
    /// `Conv1D(K=1)` vec op carrying the `1 x n` Int8 weight — a per-column
    /// activation multiply, so the weight is applied to the activations and a
    /// sub-8-bit weight precision elsewhere stays intact. `weight` must be
    /// `Int8` (the Conv1D weight path stages raw Int8 bytes). Input = output =
    /// m×n, Int8 domain.
    RmsNormW { m: u32, n: u32, weight: Precision },
    /// Row-wise L2 normalization (input = output = m×n, Int8 domain):
    /// each row is scaled to unit L2 length in the `ir::fp::l2norm_row`
    /// fixed point (the coarse Int8 image of `x / ||x||`).
    L2Norm { m: u32, n: u32 },
    /// SwiGLU feed-forward: input m×2n, output m×n.
    SwiGLU {
        m: u32,
        n: u32,
        weight: Precision,
        act: Precision,
    },
    /// Row-wise softmax (Int32 in, Int8 out after quantization).
    Softmax { m: u32, n: u32 },
    /// Squared-ReLU feed-forward (BitNet-style): `H = relu2(X·W_up)` with
    /// `W_up` (k×n), then `Y = H·W_down` with `W_down` (n×k). Input m×k,
    /// output m×k (residual-friendly). `weight` may be `Ternary`.
    Relu2FFN {
        m: u32,
        n: u32,
        k: u32,
        weight: Precision,
        act: Precision,
    },
    /// Gated feed-forward (the reference engines' SiLU FFN):
    /// `h = silu(X·W_gate) ⊙ (X·W_up)` with `W_gate`/`W_up` (d×ffn), then
    /// `Y = h·W_down` with `W_down` (ffn×d). Input m×d, output m×d
    /// (residual-friendly); `ffn` is the hidden width (independent of `d`).
    /// `weight` (gate/up/down) may be `Ternary`. With `sub_norm`, the hidden
    /// is normalized between the gate product and the down projection —
    /// `h = rmsnorm(h) ⊙ w_sub` (the reference `ffn_sub_norm`), the learned
    /// per-channel scale being a `1 x ffn` raw-Int8 `Conv1D(K=1)` operand
    /// (vec-consumed, never the PE-array precision).
    BitNetFFN {
        m: u32,
        d: u32,
        ffn: u32,
        weight: Precision,
        act: Precision,
        sub_norm: bool,
    },
    /// Standalone rotary position embedding over the `heads` heads of the
    /// m×d activation (d_head = d / heads): each head's adjacent pairs
    /// (2i, 2i+1) with 2i < `rope_dim` are rotated by the position angle
    /// `theta_i * (row + pos_offset)`. `rope_dim` is even and ≤ d_head.
    RoPE {
        m: u32,
        d: u32,
        heads: u32,
        rope_dim: u32,
        pos_offset: u32,
    },
    /// Gated DeltaNet (linear attention) block: `d` = d_model, `heads`,
    /// `d_head = d / heads`.
    ///
    /// A recurrent linear-attention layer that replaces self-attention in
    /// the hybrid transformer blocks (Qwen3-Next / Qwen3.8). Per head, a
    /// `d_head × d_head` Int8 state `S` (transposed, zero-initialized,
    /// pinned in an A bank) evolves over the `m` steps:
    /// `k̂ = L2norm(k)`; `p = S·k̂`; `e = p − v`; `S ← S − e·k̂ᵀ` (the
    /// delta / rank-1 correction); `S ← S ⊙ γ` (the scalar gated decay,
    /// `γ = u/128 < 1` with `u` from one seeded Int8 draw per layer, baked
    /// into the decay `Scale` shift); `o = S·q`.
    /// q/k/v are each projected from the input (width `d`) to `d_head`
    /// per head. The per-step body runs in one hardware loop
    /// (`LOOP_BEGIN(m)`); see `docs/architecture.md` §5.1.
    GatedDeltaNet {
        m: u32,
        d: u32,
        heads: u32,
        weight: Precision,
        act: Precision,
    },
    /// Save the current activation to residual slot `slot` (shape-
    /// preserving; the slot is resolved against the running shape in
    /// [`ModelGraph::validate`]).
    ResidualSave { slot: u32 },
    /// Add the activation saved in residual slot `slot` to the current one,
    /// in place: `cur = clamp8(cur + saved)`. Slot-only (shape-preserving);
    /// the slot must have been saved earlier at the same (m, n) shape.
    ResidualAdd { slot: u32 },
}

impl LayerSpec {
    /// Shape (rows, cols) of the layer's input tensor. `(0, 0)` for
    /// shape-preserving layers (residuals), whose shape is the running
    /// shape of the graph.
    pub fn input_shape(&self) -> (u32, u32) {
        match self {
            LayerSpec::MatMul { m, k, .. } => (*m, *k),
            LayerSpec::FusedAttention { m, d, .. } => (*m, *d),
            LayerSpec::GatedDeltaNet { m, d, .. } => (*m, *d),
            LayerSpec::RmsNorm { m, n } | LayerSpec::L2Norm { m, n } => (*m, *n),
            LayerSpec::RmsNormW { m, n, .. } => (*m, *n),
            LayerSpec::SwiGLU { m, n, .. } => (*m, 2 * n),
            LayerSpec::Softmax { m, n } => (*m, *n),
            LayerSpec::Relu2FFN { m, k, .. } => (*m, *k),
            LayerSpec::BitNetFFN { m, d, .. } => (*m, *d),
            LayerSpec::RoPE { m, d, .. } => (*m, *d),
            LayerSpec::ResidualSave { .. } | LayerSpec::ResidualAdd { .. } => (0, 0),
        }
    }

    /// Shape (rows, cols) of the layer's output tensor. `(0, 0)` for
    /// shape-preserving layers (residuals).
    pub fn output_shape(&self) -> (u32, u32) {
        match self {
            LayerSpec::MatMul { m, n, .. } => (*m, *n),
            LayerSpec::FusedAttention { m, d, .. } => (*m, *d),
            LayerSpec::GatedDeltaNet { m, d, .. } => (*m, *d),
            LayerSpec::RmsNorm { m, n } | LayerSpec::L2Norm { m, n } => (*m, *n),
            LayerSpec::RmsNormW { m, n, .. } => (*m, *n),
            LayerSpec::SwiGLU { m, n, .. } => (*m, *n),
            LayerSpec::Softmax { m, n } => (*m, *n),
            LayerSpec::Relu2FFN { m, k, .. } => (*m, *k),
            LayerSpec::BitNetFFN { m, d, .. } => (*m, *d),
            LayerSpec::RoPE { m, d, .. } => (*m, *d),
            LayerSpec::ResidualSave { .. } | LayerSpec::ResidualAdd { .. } => (0, 0),
        }
    }

    /// MAC count contributed by this layer (for TOPS accounting).
    pub fn mac_count(&self) -> u64 {
        match self {
            LayerSpec::MatMul { m, n, k, .. } => u64::from(*m) * u64::from(*n) * u64::from(*k),
            LayerSpec::FusedAttention {
                m,
                d,
                heads,
                kv_heads,
                ..
            } => {
                let (m, d) = (u64::from(*m), u64::from(*d));
                let kv = u64::from(kv_heads.unwrap_or(*heads));
                // Q (m×d) + O (m×d) projections at full width; K/V at the
                // grouped width kv_heads·d_h; QK^T + PV at 2·m²·d.
                let d_h = d / u64::from(*heads);
                2 * m * d * (d + kv * d_h) + 2 * m * m * d
            }
            LayerSpec::GatedDeltaNet { m, d, heads, .. } => {
                let (m, d) = (u64::from(*m), u64::from(*d));
                let d_h = d / u64::from(*heads);
                // Per head: the q/k/v projections (3·m·d·d_h, k = d), the
                // per-step pred / rank-1 / out matmuls (3·d_h² each over m
                // steps -> 3·m·d_h²), and the output projection
                // (m·d·d_h, k = d_h). Over all heads (heads·d_h = d):
                // 3·m·d² + 3·m·d·d_h + m·d² = m·d·(4·d + 3·d_h).
                m * d * (4 * d + 3 * d_h)
            }
            LayerSpec::SwiGLU { m, n, .. } => {
                let (m, n) = (u64::from(*m), u64::from(*n));
                2 * (m * n * 2 * n)
            }
            LayerSpec::Relu2FFN { m, n, k, .. } => {
                let (m, n, k) = (u64::from(*m), u64::from(*n), u64::from(*k));
                2 * m * n * k
            }
            LayerSpec::BitNetFFN { m, d, ffn, .. } => {
                // gate + up + down, each m·d·ffn.
                let (m, d, ffn) = (u64::from(*m), u64::from(*d), u64::from(*ffn));
                3 * m * d * ffn
            }
            _ => 0,
        }
    }

    /// Structural validation (shapes positive, attention divisible, etc.).
    pub fn validate(&self) -> Result<()> {
        let check = |name: &str, v: u32| {
            if v == 0 {
                bail!("layer {}: dimension `{name}` must be > 0", self.kind_name());
            }
            Ok(())
        };
        match self {
            LayerSpec::MatMul {
                m,
                n,
                k,
                weight: _,
                act,
            } => {
                check("m", *m)?;
                check("n", *n)?;
                check("k", *k)?;
                check_act(*act)?;
                Ok(())
            }
            LayerSpec::FusedAttention {
                m,
                d,
                heads,
                act,
                kv_heads,
                rope_dim,
                weight: _,
            } => {
                check("m", *m)?;
                check("d", *d)?;
                check("heads", *heads)?;
                if d % heads != 0 {
                    bail!("FusedAttention: d ({d}) must be divisible by heads ({heads})");
                }
                let d_h = d / heads;
                if let Some(kvh) = *kv_heads {
                    check("kv_heads", kvh)?;
                    if kvh > *heads || *heads % kvh != 0 {
                        bail!(
                            "FusedAttention: kv_heads ({kvh}) must divide heads ({heads}) \
                             and be <= it"
                        );
                    }
                }
                if let Some(rd) = *rope_dim {
                    check("rope_dim", rd)?;
                    if rd % 2 != 0 || rd > d_h {
                        bail!("FusedAttention: rope_dim ({rd}) must be even and <= d_head ({d_h})");
                    }
                    check_rope_dh("FusedAttention", *d, *heads)?;
                }
                check_act(*act)?;
                Ok(())
            }
            LayerSpec::GatedDeltaNet {
                m,
                d,
                heads,
                weight: _,
                act,
            } => {
                check("m", *m)?;
                check("d", *d)?;
                check("heads", *heads)?;
                if d % heads != 0 {
                    bail!("GatedDeltaNet: d ({d}) must be divisible by heads ({heads})");
                }
                check_act(*act)?;
                Ok(())
            }
            LayerSpec::RmsNorm { m, n }
            | LayerSpec::L2Norm { m, n }
            | LayerSpec::Softmax { m, n } => {
                check("m", *m)?;
                check("n", *n)?;
                Ok(())
            }
            LayerSpec::RmsNormW { m, n, weight } => {
                check("m", *m)?;
                check("n", *n)?;
                if *weight != Precision::Int8 {
                    bail!(
                        "RmsNormW: the Conv1D weight path stages raw Int8 bytes; got {}",
                        weight.name()
                    );
                }
                Ok(())
            }
            LayerSpec::SwiGLU { m, n, act, .. } => {
                check("m", *m)?;
                check("n", *n)?;
                check_act(*act)?;
                Ok(())
            }
            LayerSpec::Relu2FFN { m, n, k, act, .. } => {
                check("m", *m)?;
                check("n", *n)?;
                check("k", *k)?;
                check_act(*act)?;
                Ok(())
            }
            LayerSpec::BitNetFFN { m, d, ffn, act, .. } => {
                check("m", *m)?;
                check("d", *d)?;
                check("ffn", *ffn)?;
                check_act(*act)?;
                Ok(())
            }
            LayerSpec::RoPE {
                m,
                d,
                heads,
                rope_dim,
                pos_offset: _,
            } => {
                check("m", *m)?;
                check("d", *d)?;
                check("heads", *heads)?;
                if d % heads != 0 {
                    bail!("RoPE: d ({d}) must be divisible by heads ({heads})");
                }
                let d_h = d / heads;
                if *rope_dim % 2 != 0 || *rope_dim > d_h {
                    bail!("RoPE: rope_dim ({rope_dim}) must be even and <= d_head ({d_h})");
                }
                check_rope_dh("RoPE", *d, *heads)?;
                Ok(())
            }
            LayerSpec::ResidualSave { slot: _ } | LayerSpec::ResidualAdd { slot: _ } => {
                // Slot liveness and shape matching are graph-level checks
                // (ModelGraph::validate).
                Ok(())
            }
        }
    }

    fn kind_name(&self) -> &'static str {
        match self {
            LayerSpec::MatMul { .. } => "MatMul",
            LayerSpec::FusedAttention { .. } => "FusedAttention",
            LayerSpec::GatedDeltaNet { .. } => "GatedDeltaNet",
            LayerSpec::RmsNorm { .. } => "RmsNorm",
            LayerSpec::RmsNormW { .. } => "RmsNormW",
            LayerSpec::L2Norm { .. } => "L2Norm",
            LayerSpec::SwiGLU { .. } => "SwiGLU",
            LayerSpec::Softmax { .. } => "Softmax",
            LayerSpec::Relu2FFN { .. } => "Relu2FFN",
            LayerSpec::BitNetFFN { .. } => "BitNetFFN",
            LayerSpec::RoPE { .. } => "RoPE",
            LayerSpec::ResidualSave { .. } => "ResidualSave",
            LayerSpec::ResidualAdd { .. } => "ResidualAdd",
        }
    }
}

/// RoPE geometry: the FREQ ROM covers `d_h in {2, 4, ..., 128}` (class
/// `log2(d_h/2)`), so `d_head` must be a power of two in that range.
fn check_rope_dh(kind: &str, d: u32, heads: u32) -> Result<()> {
    let d_h = d / heads;
    if !d_h.is_power_of_two() || d_h > 128 {
        bail!(
            "{kind}: d_head ({d_h}) must be a power of two in 2..=128 \
             (the RoPE FREQ ROM's coverage)"
        );
    }
    Ok(())
}

fn check_act(act: Precision) -> Result<()> {
    if act != Precision::Int8 {
        bail!(
            "activation precision must be Int8 in the MVP (got {:?}); \
             low-precision activations are a phase-2 feature",
            act
        );
    }
    Ok(())
}

/// A named, seeded model graph (one `[[model]]` entry in model.toml).
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct ModelGraph {
    pub name: String,
    pub seed: u64,
    pub layers: Vec<LayerSpec>,
    /// Maximum context window: the total number of token positions the KV
    /// cache is provisioned for (the fixed decode attention width and the KV
    /// cache row count). `None` = single-pass compilation (`lower`); `Some` =
    /// cached prefill/decode compilation (`lower_cached`). Sizes the attention
    /// KV caches only — a GatedDeltaNet state is a fixed `(d_head, d_head)`
    /// matrix independent of the sequence length. Defaults to `None` so
    /// pre-existing model files (which omit it) parse unchanged.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_seq_len: Option<u32>,
    /// The RoPE base (`theta_i = base^(-2i/d_h)` per head pair; the FREQ
    /// ROM the vector pipe reads is built from it). GGUF models carry it
    /// in `rope.freq_base` (BitNet b1.58 uses 500000); `.toml` models may
    /// set `rope_freq_base`. Defaults to [`crate::fp::ROPE_THETA_BASE`]
    /// (the Llama convention) so pre-existing model files parse unchanged.
    /// Must be finite and >= 1.0 (the bound that keeps every fixed-point
    /// frequency inside the 34-bit FREQ ROM).
    #[serde(
        default = "crate::fp::default_rope_freq_base",
        skip_serializing_if = "crate::fp::is_default_rope_freq_base"
    )]
    pub rope_freq_base: f64,
}

impl ModelGraph {
    pub fn validate(&self) -> Result<()> {
        if self.layers.is_empty() {
            bail!("model `{}` has no layers", self.name);
        }
        // The FREQ ROM's 34-bit frequencies: base >= 1.0 keeps every
        // F_i <= F_0 (theta_0 = 1 is base-invariant); a finite base keeps
        // the powf spectrum well-defined.
        ensure!(
            self.rope_freq_base.is_finite() && self.rope_freq_base >= 1.0,
            "model `{}`: rope_freq_base must be finite and >= 1.0 (got {})",
            self.name,
            self.rope_freq_base
        );
        if let Some(msl) = self.max_seq_len {
            ensure!(msl >= 1, "model `{}`: max_seq_len must be >= 1", self.name);
            let m = self.input_shape().0;
            if m > 0 {
                ensure!(
                    msl >= m,
                    "model `{}`: max_seq_len ({msl}) must be >= the model's \
                     token rows m ({m}) — the prefill length must fit the \
                     context window",
                    self.name
                );
            }
        }
        let wrap = |i: usize, e: anyhow::Error| {
            anyhow::anyhow!("model `{}` layer {} ({})", self.name, i, e.to_string())
        };
        // Forward walk over the running (rows, cols) shape: residual
        // slots are saved against the running shape and a ResidualAdd
        // must find its slot alive at the same shape. The walk starts at
        // the model input's shape (the first shaped layer's input — a
        // leading ResidualSave pins the raw input, the pre-norm pattern).
        let mut running = self.input_shape();
        let mut slots: std::collections::BTreeMap<u32, (u32, u32)> =
            std::collections::BTreeMap::new();
        for (i, layer) in self.layers.iter().enumerate() {
            layer.validate().map_err(|e| wrap(i, e))?;
            match layer {
                LayerSpec::ResidualSave { slot } => {
                    if running == (0, 0) {
                        return Err(wrap(
                            i,
                            anyhow::anyhow!(
                                "ResidualSave {slot} precedes any shaped layer — \
                             the model input shape comes from the first \
                             shaped layer"
                            ),
                        ));
                    }
                    if slots.insert(*slot, running).is_some() {
                        return Err(wrap(i, anyhow::anyhow!("duplicate residual slot {slot}")));
                    }
                }
                LayerSpec::ResidualAdd { slot } => {
                    let saved = slots.get(slot).ok_or_else(|| {
                        anyhow::anyhow!("ResidualAdd {slot} before a ResidualSave of that slot")
                    })?;
                    if running == (0, 0) || *saved != running {
                        return Err(wrap(
                            i,
                            anyhow::anyhow!(
                                "ResidualAdd {slot}: saved shape {saved:?} does not match \
                             the current shape {running:?}"
                            ),
                        ));
                    }
                    slots.remove(slot);
                }
                _ => {}
            }
            let out = layer.output_shape();
            if out != (0, 0) {
                running = out;
            }
        }
        Ok(())
    }

    /// Total MACs across all layers (TOPS numerator).
    pub fn mac_count(&self) -> u64 {
        self.layers.iter().map(LayerSpec::mac_count).sum()
    }

    /// Shape of the model input: the first shaped layer's input (residual
    /// layers are shape-preserving and carry no shape of their own).
    pub fn input_shape(&self) -> (u32, u32) {
        self.layers
            .iter()
            .find_map(|l| {
                let s = l.input_shape();
                (s != (0, 0)).then_some(s)
            })
            .unwrap_or((0, 0))
    }

    /// Shape of the model output: the forward running shape (the last
    /// shaped layer's output).
    pub fn output_shape(&self) -> (u32, u32) {
        let mut s = (0u32, 0u32);
        for l in &self.layers {
            let o = l.output_shape();
            if o != (0, 0) {
                s = o;
            }
        }
        s
    }
}

/// Optional top-level metadata.
#[derive(Debug, Clone, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct ModelMeta {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
}

/// The full model file: metadata + one or more model graphs.
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct ModelFile {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub meta: Option<ModelMeta>,
    /// TOML: `[[model]]` array entries.
    #[serde(default, rename = "model", skip_serializing_if = "Vec::is_empty")]
    pub models: Vec<ModelGraph>,
}

impl ModelFile {
    pub fn from_toml(text: &str) -> Result<Self> {
        let file: ModelFile = toml::from_str(text)?;
        file.validate()?;
        Ok(file)
    }

    pub fn to_toml(&self) -> Result<String> {
        Ok(toml::to_string_pretty(self)?)
    }

    pub fn from_json(text: &str) -> Result<Self> {
        let file: ModelFile = serde_json::from_str(text)?;
        file.validate()?;
        Ok(file)
    }

    pub fn to_json(&self) -> Result<String> {
        Ok(serde_json::to_string_pretty(self)?)
    }

    fn validate(&self) -> Result<()> {
        if self.models.is_empty() {
            bail!("model file contains no [[model]] entries");
        }
        let mut seen = std::collections::HashSet::new();
        for model in &self.models {
            model.validate()?;
            if !seen.insert(model.name.as_str()) {
                bail!("duplicate model name `{}`", model.name);
            }
        }
        Ok(())
    }

    /// Look a model up by name, or take the first one when `name` is `None`.
    pub fn get(&self, name: Option<&str>) -> Result<&ModelGraph> {
        match name {
            None => self
                .models
                .first()
                .ok_or_else(|| anyhow::anyhow!("model file has no models")),
            Some(n) => self
                .models
                .iter()
                .find(|m| m.name == n)
                .ok_or_else(|| anyhow::anyhow!("model `{n}` not found in file")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const TOML: &str = r#"
[meta]
description = "unit test model"

[[model]]
name = "tiny_int8"
seed = 7

  [[model.layers]]
  kind = "RmsNorm"
  m = 32
  n = 64

  [[model.layers]]
  kind = "FusedAttention"
  m = 32
  d = 64
  heads = 2
  weight = "Int8"
  act = "Int8"

  [[model.layers]]
  kind = "SwiGLU"
  m = 32
  n = 128
  weight = "Ternary"
  act = "Int8"

[[model]]
name = "tiny_ternary"
seed = 9

  [[model.layers]]
  kind = "MatMul"
  m = 8
  n = 8
  k = 8
  weight = "Ternary"
  act = "Int8"
"#;

    #[test]
    fn toml_round_trip() {
        let file = ModelFile::from_toml(TOML).expect("parses");
        assert_eq!(file.models.len(), 2);
        assert_eq!(
            file.get(Some("tiny_ternary"))
                .expect("by name")
                .layers
                .len(),
            1
        );
        assert_eq!(file.get(None).expect("default").name, "tiny_int8");

        let out = file.to_toml().expect("serializes");
        let reparsed = ModelFile::from_toml(&out).expect("round trip");
        assert_eq!(file, reparsed);
    }

    #[test]
    fn json_round_trip() {
        let file = ModelFile::from_toml(TOML).expect("parses");
        let js = file.to_json().expect("serializes");
        let reparsed = ModelFile::from_json(&js).expect("round trip");
        assert_eq!(file, reparsed);
    }

    #[test]
    fn validation_rejects_bad_models() {
        let bad = r#"
[[model]]
name = "bad"
seed = 1
  [[model.layers]]
  kind = "FusedAttention"
  m = 32
  d = 64
  heads = 5
  weight = "Int8"
  act = "Int8"
"#;
        assert!(ModelFile::from_toml(bad).is_err());

        let bad2 = r#"
[[model]]
name = "bad2"
seed = 1
  [[model.layers]]
  kind = "MatMul"
  m = 4
  n = 4
  k = 0
  weight = "Int8"
  act = "Int8"
"#;
        assert!(ModelFile::from_toml(bad2).is_err());

        let bad3 = r#"
[[model]]
name = "bad3"
seed = 1
  [[model.layers]]
  kind = "MatMul"
  m = 4
  n = 4
  k = 4
  weight = "Int8"
  act = "Int4"
"#;
        assert!(ModelFile::from_toml(bad3).is_err());
    }

    #[test]
    fn max_seq_len_validation() {
        let mm = || LayerSpec::MatMul {
            m: 32,
            n: 64,
            k: 64,
            weight: Precision::Int8,
            act: Precision::Int8,
        };
        // None = single-pass compilation (backward compatible).
        let none = ModelGraph {
            name: "a".into(),
            seed: 1,
            layers: vec![mm()],
            max_seq_len: None,
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
        };
        none.validate().expect("None valid");
        // Some(msl) with msl >= m (the prefill length) is valid.
        let eq = ModelGraph {
            name: "b".into(),
            seed: 1,
            layers: vec![mm()],
            max_seq_len: Some(32),
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
        };
        eq.validate().expect("max_seq_len == m valid");
        let gt = ModelGraph {
            name: "b2".into(),
            seed: 1,
            layers: vec![mm()],
            max_seq_len: Some(128),
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
        };
        gt.validate().expect("max_seq_len > m valid");
        // max_seq_len < m is rejected: the prefill would not fit the cache.
        let small = ModelGraph {
            name: "c".into(),
            seed: 1,
            layers: vec![mm()],
            max_seq_len: Some(16),
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
        };
        assert!(small.validate().is_err());
        // max_seq_len = 0 is rejected.
        let zero = ModelGraph {
            name: "d".into(),
            seed: 1,
            layers: vec![mm()],
            max_seq_len: Some(0),
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
        };
        assert!(zero.validate().is_err());
    }

    #[test]
    fn max_seq_len_toml_round_trip() {
        let toml = r#"
[[model]]
name = "cached"
seed = 1
max_seq_len = 128
  [[model.layers]]
  kind = "MatMul"
  m = 32
  n = 64
  k = 64
  weight = "Int8"
  act = "Int8"
"#;
        let file = ModelFile::from_toml(toml).expect("parses");
        assert_eq!(file.models[0].max_seq_len, Some(128));
        let out = file.to_toml().expect("serializes");
        assert!(out.contains("max_seq_len"), "Some is serialized: {out}");
        let reparsed = ModelFile::from_toml(&out).expect("round trip");
        assert_eq!(file, reparsed);
        // A model that omits max_seq_len parses to None (serde default).
        let no_msl = r#"
[[model]]
name = "plain"
seed = 1
  [[model.layers]]
  kind = "MatMul"
  m = 32
  n = 64
  k = 64
  weight = "Int8"
  act = "Int8"
"#;
        let f2 = ModelFile::from_toml(no_msl).expect("parses");
        assert_eq!(f2.models[0].max_seq_len, None);
    }

    #[test]
    fn rope_freq_base_toml_round_trip() {
        // A model file may set the RoPE base (BitNet b1.58's 500000); it
        // round-trips through TOML and JSON.
        let toml = r#"
[[model]]
name = "wide-base"
seed = 1
rope_freq_base = 500000.0
  [[model.layers]]
  kind = "MatMul"
  m = 32
  n = 64
  k = 64
  weight = "Int8"
  act = "Int8"
"#;
        let file = ModelFile::from_toml(toml).expect("parses");
        assert_eq!(file.models[0].rope_freq_base, 500_000.0);
        let out = file.to_toml().expect("serializes");
        assert!(
            out.contains("rope_freq_base"),
            "set base is serialized: {out}"
        );
        let reparsed = ModelFile::from_toml(&out).expect("round trip");
        assert_eq!(file, reparsed);
        let js = file.to_json().expect("json");
        let reparsed = ModelFile::from_json(&js).expect("json round trip");
        assert_eq!(file, reparsed);

        // The default base is not serialized (default-base artifacts stay
        // byte-identical) and an omitted field parses to the default.
        let no_base = r#"
[[model]]
name = "plain"
seed = 1
  [[model.layers]]
  kind = "MatMul"
  m = 32
  n = 64
  k = 64
  weight = "Int8"
  act = "Int8"
"#;
        let f2 = ModelFile::from_toml(no_base).expect("parses");
        assert_eq!(f2.models[0].rope_freq_base, crate::fp::ROPE_THETA_BASE);
        let out2 = f2.to_toml().expect("serializes");
        assert!(
            !out2.contains("rope_freq_base"),
            "the default base is skipped: {out2}"
        );

        // An integer literal parses into the float field (the TOML reader
        // widens integers).
        let int_lit = no_base.replace("seed = 1", "seed = 1\nrope_freq_base = 500000");
        let f3 = ModelFile::from_toml(&int_lit).expect("parses");
        assert_eq!(f3.models[0].rope_freq_base, 500_000.0);

        // Out-of-range bases are rejected (the FREQ ROM's 34-bit bound).
        for bad in ["0.5", "0.0", "-10000.0", "inf", "nan"] {
            let bad_toml =
                no_base.replace("seed = 1", &format!("seed = 1\nrope_freq_base = {bad}"));
            assert!(
                ModelFile::from_toml(&bad_toml).is_err(),
                "base {bad} must be rejected"
            );
        }
    }

    #[test]
    fn shapes_and_macs() {
        let g = ModelGraph {
            name: "g".into(),
            max_seq_len: None,
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![
                LayerSpec::RmsNorm { m: 32, n: 64 },
                LayerSpec::FusedAttention {
                    m: 32,
                    d: 64,
                    heads: 2,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                    kv_heads: None,
                    rope_dim: None,
                },
                LayerSpec::SwiGLU {
                    m: 32,
                    n: 128,
                    weight: Precision::Ternary,
                    act: Precision::Int8,
                },
            ],
        };
        g.validate().expect("valid");
        assert_eq!(g.input_shape(), (32, 64));
        assert_eq!(g.output_shape(), (32, 128));
        // FA: 4*m*d*d + 2*m*m*d = 4*32*64*64 + 2*32*32*64 = 524288 + 131072
        // SwiGLU: 4*m*n*n = 4*32*128*128 = 2097152
        assert_eq!(g.mac_count(), 524288 + 131072 + 2097152);
        assert_eq!(Precision::Ternary.weight_bits(), 2);
    }

    #[test]
    fn gqa_macs_and_validation() {
        // GQA heads=4, kv_heads=2, d=64 (d_h=16, kv_d=32):
        // 2*m*d*(d+kv_d) + 2*m*m*d = 2*32*64*96 + 2*32*32*64
        let l = LayerSpec::FusedAttention {
            m: 32,
            d: 64,
            heads: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: Some(2),
            rope_dim: Some(16),
        };
        l.validate().expect("valid");
        assert_eq!(l.mac_count(), 2 * 32 * 64 * 96 + 2 * 32 * 32 * 64);
        // kv_heads must divide heads
        let bad = LayerSpec::FusedAttention {
            m: 32,
            d: 64,
            heads: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: Some(3),
            rope_dim: None,
        };
        assert!(bad.validate().is_err());
        // rope_dim must be even and <= d_h
        let bad2 = LayerSpec::FusedAttention {
            m: 32,
            d: 64,
            heads: 4,
            weight: Precision::Int8,
            act: Precision::Int8,
            kv_heads: None,
            rope_dim: Some(18),
        };
        assert!(bad2.validate().is_err());
    }

    #[test]
    fn residuals_validate_slots() {
        // A full pre-norm-style block with two residual slots.
        let g = ModelGraph {
            name: "r".into(),
            max_seq_len: None,
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![
                LayerSpec::RmsNorm { m: 32, n: 64 },
                LayerSpec::ResidualSave { slot: 0 },
                LayerSpec::FusedAttention {
                    m: 32,
                    d: 64,
                    heads: 2,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                    kv_heads: None,
                    rope_dim: None,
                },
                LayerSpec::ResidualAdd { slot: 0 },
                LayerSpec::ResidualSave { slot: 1 },
                LayerSpec::MatMul {
                    m: 32,
                    n: 64,
                    k: 64,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                },
                LayerSpec::ResidualAdd { slot: 1 },
            ],
        };
        g.validate().expect("valid");
        assert_eq!(g.input_shape(), (32, 64));
        assert_eq!(g.output_shape(), (32, 64));

        // Use-before-save
        let bad = ModelGraph {
            name: "b".into(),
            max_seq_len: None,
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![
                LayerSpec::RmsNorm { m: 32, n: 64 },
                LayerSpec::ResidualAdd { slot: 0 },
            ],
        };
        assert!(bad.validate().is_err());
        // Shape mismatch between save and add
        let bad2 = ModelGraph {
            name: "b2".into(),
            max_seq_len: None,
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![
                LayerSpec::RmsNorm { m: 32, n: 64 },
                LayerSpec::ResidualSave { slot: 0 },
                LayerSpec::MatMul {
                    m: 32,
                    n: 128,
                    k: 64,
                    weight: Precision::Int8,
                    act: Precision::Int8,
                },
                LayerSpec::ResidualAdd { slot: 0 },
            ],
        };
        assert!(bad2.validate().is_err());
        // Leading ResidualSave pins the raw input (the pre-norm pattern):
        // valid as long as a shaped layer follows (input shape 32x64).
        let lead = ModelGraph {
            name: "l".into(),
            max_seq_len: None,
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![
                LayerSpec::ResidualSave { slot: 0 },
                LayerSpec::RmsNorm { m: 32, n: 64 },
                LayerSpec::ResidualAdd { slot: 0 },
            ],
        };
        lead.validate().expect("leading save valid");
        assert_eq!(lead.input_shape(), (32, 64));
        // A residual-only model has no shaped layer (no input shape).
        let bad3 = ModelGraph {
            name: "b3".into(),
            max_seq_len: None,
            rope_freq_base: crate::fp::ROPE_THETA_BASE,
            seed: 1,
            layers: vec![LayerSpec::ResidualSave { slot: 0 }],
        };
        assert!(bad3.validate().is_err());
    }

    #[test]
    fn relu2_and_rope_layers() {
        let ffn = LayerSpec::Relu2FFN {
            m: 32,
            n: 128,
            k: 64,
            weight: Precision::Ternary,
            act: Precision::Int8,
        };
        ffn.validate().expect("valid");
        assert_eq!(ffn.input_shape(), (32, 64));
        assert_eq!(ffn.output_shape(), (32, 64));
        assert_eq!(ffn.mac_count(), 2 * 32 * 128 * 64);

        let rope = LayerSpec::RoPE {
            m: 32,
            d: 64,
            heads: 4,
            rope_dim: 8, // partial RoPE (d_h = 16)
            pos_offset: 5,
        };
        rope.validate().expect("valid");
        assert_eq!(rope.mac_count(), 0);
        let bad = LayerSpec::RoPE {
            m: 32,
            d: 64,
            heads: 4,
            rope_dim: 20,
            pos_offset: 5,
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn bitnet_ffn_layer() {
        let ffn = LayerSpec::BitNetFFN {
            m: 32,
            d: 64,
            ffn: 128,
            weight: Precision::Ternary,
            act: Precision::Int8,
            sub_norm: true,
        };
        ffn.validate().expect("valid");
        // Residual-friendly: input = output = m x d (the hidden width is
        // internal).
        assert_eq!(ffn.input_shape(), (32, 64));
        assert_eq!(ffn.output_shape(), (32, 64));
        // gate + up + down, each m·d·ffn.
        assert_eq!(ffn.mac_count(), 3 * 32 * 64 * 128);
        // The sub-norm flag does not change the shape (the `1 x ffn` weight
        // is a vec-consumed operand).
        let plain = LayerSpec::BitNetFFN {
            m: 32,
            d: 64,
            ffn: 128,
            weight: Precision::Ternary,
            act: Precision::Int8,
            sub_norm: false,
        };
        assert_eq!(plain.input_shape(), ffn.input_shape());
        assert_eq!(plain.output_shape(), ffn.output_shape());
        // A zero hidden width is rejected.
        let bad = LayerSpec::BitNetFFN {
            m: 32,
            d: 64,
            ffn: 0,
            weight: Precision::Ternary,
            act: Precision::Int8,
            sub_norm: false,
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn rmsnormw_layer() {
        let l = LayerSpec::RmsNormW {
            m: 32,
            n: 64,
            weight: Precision::Int8,
        };
        l.validate().expect("valid");
        assert_eq!(l.input_shape(), (32, 64));
        assert_eq!(l.output_shape(), (32, 64));
        // A vec op: no matmul MACs.
        assert_eq!(l.mac_count(), 0);
        // The Conv1D weight path is raw Int8; a lower precision is rejected.
        let bad = LayerSpec::RmsNormW {
            m: 32,
            n: 64,
            weight: Precision::Ternary,
        };
        assert!(bad.validate().is_err());
    }

    #[test]
    fn packed_row_bytes_widths() {
        assert_eq!(Precision::Int8.weight_bits(), 8);
        assert_eq!(Precision::Int4.weight_bits(), 4);
        assert_eq!(Precision::Ternary.weight_bits(), 2);
        // Int8: 1 byte/element; Int4: 2/byte; Ternary: 4/byte.
        assert_eq!(packed_row_bytes(8, Precision::Int8), 8);
        assert_eq!(packed_row_bytes(8, Precision::Int4), 4);
        assert_eq!(packed_row_bytes(8, Precision::Ternary), 2);
        // Ragged rows round up to the next byte.
        assert_eq!(packed_row_bytes(5, Precision::Int4), 3); // ceil(20/8)
        assert_eq!(packed_row_bytes(5, Precision::Ternary), 2); // ceil(10/8)
        assert_eq!(packed_row_bytes(13, Precision::Ternary), 4); // ceil(26/8)
        assert_eq!(packed_row_bytes(3, Precision::Ternary), 1);
        // DMA pack flags: 0 = Int8, 1 = Int4, 2 = Ternary.
        assert_eq!(Precision::Int8.dma_pack_flag(), 0);
        assert_eq!(Precision::Int4.dma_pack_flag(), 1);
        assert_eq!(Precision::Ternary.dma_pack_flag(), 2);
    }

    #[test]
    fn pack_unpack_round_trip() {
        for (precision, cols) in [
            (Precision::Int8, 8u32),
            (Precision::Int4, 8),
            (Precision::Int4, 5), // ragged: odd count
            (Precision::Ternary, 8),
            (Precision::Ternary, 5),  // ragged: not a multiple of 4
            (Precision::Ternary, 13), // ragged
        ] {
            let rows = 3u32;
            let mut rng = crate::rng::XorShift64::new(cols as u64 + 1);
            let vals: Vec<i32> = (0..rows * cols)
                .map(|_| match precision {
                    Precision::Int8 => rng.int8(),
                    Precision::Int4 => rng.int4(),
                    Precision::Ternary => rng.ternary(),
                })
                .collect();
            let stride = packed_row_bytes(cols, precision);
            let mut packed = vec![0xAAu8; rows as usize * stride as usize];
            pack_weights(&mut packed, rows, &vals, cols, precision).expect("packs");
            let back = unpack_weights(&packed, rows, cols, precision).expect("unpack");
            assert_eq!(back, vals, "round trip {precision:?} cols={cols}");
        }
    }

    #[test]
    fn pack_canonical_layout() {
        // Int4: 2 weights/byte, low nibble = lower column, sign-extended.
        let vals = [1i32, -1, 7, -8, 0, 5];
        let mut packed = [0u8; 3];
        pack_weights(&mut packed, 1, &vals, 6, Precision::Int4).expect("packs");
        assert_eq!(packed[0], 0xF1); // col0=1 (low nibble), col1=-1 (0xF)
        assert_eq!(packed[1], 0x87); // col2=7, col3=-8 (0x8)
        assert_eq!(packed[2], 0x50); // col4=0, col5=5; padding nibble = 0

        // Ternary: 4 trits/byte, 0b00=0, 0b01=+1, 0b11=-1, low crumb = col0.
        let vals = [1i32, -1, 0, -1, 1, 0, 0, 0];
        let mut packed = [0u8; 2];
        pack_weights(&mut packed, 1, &vals, 8, Precision::Ternary).expect("packs");
        assert_eq!(packed[0], 0b11_00_11_01); // cols 0..3: +1,-1,0,-1
        assert_eq!(packed[1], 0b00_00_00_01); // cols 4..7: +1,0,0,0

        // Ragged Ternary row (5 trits): the last byte's top 2 padding bits
        // are zero-filled.
        let vals = [-1i32, 1, 1, 1, -1];
        let mut packed = [0u8; 2];
        pack_weights(&mut packed, 1, &vals, 5, Precision::Ternary).expect("packs");
        assert_eq!(packed[0], 0b01_01_01_11); // cols 0..3: -1,+1,+1,+1
        assert_eq!(packed[1], 0b00_00_00_11); // col4=-1 (0b11) + 2 zero pad bits

        // Out-of-range draws are rejected.
        let mut dst = [0u8; 4];
        assert!(pack_weights(&mut dst, 1, &[8], 1, Precision::Int4).is_err());
        assert!(pack_weights(&mut dst, 1, &[2], 1, Precision::Ternary).is_err());
    }
}
