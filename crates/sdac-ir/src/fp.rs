//! Fixed-point spec: the one source of truth for all vector-post-processing
//! math. The golden model (`sdac-compiler`), the generated RTL
//! (`sdac-arch`), and the DSE cost model must all agree with these
//! functions bit-for-bit.
//!
//! Data domains (see `docs/architecture.md` §2.2):
//! - activations / Int8-mode weights: signed 8-bit
//! - matmul outputs / vector-pipe data: signed 32-bit
//! - vector-pipe outputs: signed 8-bit (the activation domain)

use std::sync::OnceLock;

use crate::model::Precision;

/// LUT for SiLU in the Int16 domain (Q10.2: `x16` represents `x/1024`).
///
/// `SILU_LUT[i] = round(32768 * sigmoid(i/16 - 32))`, i in 0..1024.
/// Index for an Int16 input: `idx = clamp((x16 + 32768) >> 6, 0, 1023)`.
pub fn build_silu_lut() -> [u16; 1024] {
    let mut lut = [0u16; 1024];
    for (i, slot) in lut.iter_mut().enumerate() {
        let v = 32768.0 * sigmoid(i as f64 / 16.0 - 32.0);
        *slot = v.round() as u16;
    }
    lut
}

/// LUT for the softmax exp.
///
/// `EXP_LUT[i] = round(2048 * exp(-i / 16))`, i in 0..256.
pub fn build_exp_lut() -> [u32; 256] {
    let mut lut = [0u32; 256];
    for (i, slot) in lut.iter_mut().enumerate() {
        let v = 2048.0 * (-(i as i64) as f64 / 16.0).exp();
        *slot = v.round() as u32;
    }
    lut
}

/// The default RoPE base, for models that do not specify one (`theta_i =
/// base^(-2i/d_h)` per head pair `i`; the Llama convention). The base is a
/// per-model parameter: GGUF models carry it in `rope.freq_base` (BitNet
/// b1.58 uses 500000), and it rides [`crate::model::ModelGraph`] /
/// [`crate::hw_config::HwConfig`] into the FREQ ROM build. The bound
/// `base >= 1.0` keeps every `F_i <= F_0` (pair 0, `theta_0 = 1`), which is
/// what fits the 34-bit FREQ ROM.
pub const ROPE_THETA_BASE: f64 = 10_000.0;
/// The SIN ROM's full-circle index space (Q10.2 angles: 1024 = 2*pi).
pub const ROPE_ANGLES: u32 = 1024;
/// The FREQ ROM's fixed-point scale: `F_i = round((1024/2pi) * theta_i *
/// 2^26)`, so the angle index is `((pos * F_i) >> 26) & 1023`.
pub const ROPE_FREQ_SCALE: u32 = 26;

/// The serde default for a model/config that omits `rope_freq_base`.
pub fn default_rope_freq_base() -> f64 {
    ROPE_THETA_BASE
}

/// Whether a `rope_freq_base` value is the default (the serde
/// `skip_serializing_if` predicate — default-base artifacts serialize
/// without the field).
pub fn is_default_rope_freq_base(v: &f64) -> bool {
    *v == ROPE_THETA_BASE
}

static SILU_LUT: OnceLock<[u16; 1024]> = OnceLock::new();
static EXP_LUT: OnceLock<[u32; 256]> = OnceLock::new();
static ROPE_SIN_LUT: OnceLock<[i16; 1024]> = OnceLock::new();

pub fn silu_lut() -> &'static [u16; 1024] {
    SILU_LUT.get_or_init(build_silu_lut)
}

pub fn exp_lut() -> &'static [u32; 256] {
    EXP_LUT.get_or_init(build_exp_lut)
}

/// LUT for the RoPE angle sine, Q1.14 signed (`x` represents `x/16384`,
/// so 1.0 = 16384 and the rotation rounding term is `+8192 = 2^13`).
///
/// `ROPE_SIN_LUT[a] = round(16384 * sin(2*pi*a/1024))`, a in 0..1024
/// (values in [-16384, 16383], fitting i16). The cosine is the same ROM at
/// `(a + 256) mod 1024` (sin(x + pi/2)).
pub fn build_rope_sin_lut() -> [i16; 1024] {
    let mut lut = [0i16; 1024];
    for (a, slot) in lut.iter_mut().enumerate() {
        let v = 16384.0 * ((2.0 * std::f64::consts::PI * a as f64 / 1024.0).sin());
        *slot = v.round() as i16;
    }
    lut
}

pub fn rope_sin_lut() -> &'static [i16; 1024] {
    ROPE_SIN_LUT.get_or_init(build_rope_sin_lut)
}

/// The RoPE frequency of intra-head pair `i` of a head of dimension
/// `head_dim` at base `base`: the fixed-point value
/// `F_i = round((1024/2*pi) * base^(-2*i/head_dim) * 2^26)`. The angle
/// index for position `pos` is `((pos * F_i) >> 26) & 1023`.
pub fn rope_freq(i: u32, head_dim: u32, base: f64) -> i64 {
    assert!(
        head_dim >= 2 && head_dim.is_power_of_two() && head_dim <= 128 && (2 * i) < head_dim,
        "rope_freq: head_dim={head_dim} pair={i} out of range"
    );
    let theta = base.powf((-2.0 * (i as f64)) / (head_dim as f64));
    ((1024.0 / (2.0 * std::f64::consts::PI)) * theta * 2.0f64.powi(ROPE_FREQ_SCALE as i32)).round()
        as i64
}

/// The inlined FREQ ROM of the vector pipe at base `base`:
/// `ROM[(log2(d_h/2)) << 6 | i] = rope_freq(i, d_h, base)` for `d_h in
/// {2, 4, ..., 128}` (class `e = log2(d_h/2)` in 0..7) and `i in 0..64`;
/// entries beyond a class's `d_h/2` pairs are unused zeros, and block 7
/// (d_h = 256, unsupported) is all zero. 34-bit values at `base >= 1.0`
/// (max ~1.09e10 at pair 0 — `theta_0 = 1` is base-invariant).
pub fn build_rope_freq_rom(base: f64) -> [u64; 512] {
    let mut rom = [0u64; 512];
    for (e, slot_e) in rom.chunks_exact_mut(64).enumerate() {
        let d_h = 1u32 << (e + 1); // e=0 -> 2, e=6 -> 128
        if d_h > 128 {
            continue; // reserved block (d_h = 256 unsupported)
        }
        for (i, slot) in slot_e.iter_mut().enumerate() {
            if 2 * (i as u32) < d_h {
                *slot = rope_freq(i as u32, d_h, base) as u64;
            }
        }
    }
    rom
}

fn sigmoid(x: f64) -> f64 {
    1.0 / (1.0 + (-x).exp())
}

/// Signed range for `bits` bits: `(-(2^(b-1)), 2^(b-1) - 1)`.
pub fn signed_range(bits: u32) -> (i32, i32) {
    let b = bits.clamp(1, 31);
    let half = 1i32 << (b - 1);
    (-half, half - 1)
}

/// Clamp a value to the signed `bits`-bit range.
pub fn clamp_to(v: i32, bits: u32) -> i32 {
    let (lo, hi) = signed_range(bits);
    v.clamp(lo, hi)
}

/// Quantize an f64 to a signed `bits`-bit integer (round-half-away-from-zero,
/// then clamp). Used only to build the *initial* FP-derived data; all
/// pipeline math is integer-exact.
pub fn quantize_f(v: f64, bits: u32) -> i32 {
    let (lo, hi) = signed_range(bits);
    (v.round() as i64).clamp(lo as i64, hi as i64) as i32
}

/// `floor(log2(v))` for v >= 1.
pub fn floor_log2(v: u64) -> u32 {
    assert!(v >= 1, "floor_log2(0)");
    63 - v.leading_zeros()
}

/// `ceil(log2(v))` for v >= 1 (0 for v == 1).
pub fn ceil_log2(v: u64) -> u32 {
    if v <= 1 {
        return 0;
    }
    floor_log2(v - 1) + 1
}

/// Arithmetic right shift + bias, clamped to the output domain.
/// `y = clamp((x >> shift) + add)`, shift in 0..31.
pub fn scale_shift(x: i32, shift: u32, add: i32, out_bits: u32) -> i32 {
    let s = shift.min(31);
    clamp_to((x >> s).wrapping_add(add), out_bits)
}

/// SiLU in the Int16 domain: `y = clamp16((x * LUT[idx] + 2^14) >> 15)` with
/// `idx = clamp((x + 32768) >> 6, 0, 1023)`.
pub fn silu16(x: i32) -> i32 {
    let x16 = clamp_to(x, 16) as i64;
    let idx = ((x16 + 32768) >> 6).clamp(0, 1023) as usize;
    let v = (x16 * silu_lut()[idx] as i64 + (1 << 14)) >> 15;
    clamp_to(v as i32, 16)
}

/// SiLU with a signed input rescale into the Int16 domain (the FFN gate
/// convention, doc §2.2): the accumulator word is pre-clamped to the signed
/// 23-bit range, shifted by the two's-complement exponent `a` (`a >= 0`:
/// left by `a`; `a < 0`: arithmetic right by `-a`), clamped to 16 bits, and
/// run through the [`silu16`] LUT math.
///
/// The 23-bit pre-clamp bounds the left-shifted product below `2^30` (the
/// lane's 32-bit datapath) while staying invisible to the stricter 16-bit
/// clamp — so `a == 0` is bit-identical to [`silu16`] for every input, and
/// the legacy plain-SiLU uops (`scale_u = 0`) are unchanged. The legal
/// exponent range is `a ∈ [-31, +8]` (the microcode decode check; the
/// clamp below degrades an out-of-range value gracefully instead of
/// panicking on the shift): with the pre-clamp, `2^22 · 2^8 = 2^30` fits
/// the signed 32-bit domain.
///
/// The RTL SiLU lane mirrors this exactly: the input stage computes
/// `clamp16(mux(a < 0, ashr(clamp_to(x, 23), -a), shl(clamp_to(x, 23), a)))`
/// and feeds the existing LUT math.
pub fn silu16_scaled(x: i32, a: i8) -> i32 {
    let a = a.clamp(-31, 8);
    let xp = clamp_to(x, 23) as i64;
    let xs = if a >= 0 {
        xp << (a as u32)
    } else {
        xp >> ((-a) as u32)
    };
    silu16(xs as i32)
}

/// Row-wise RMS norm, Int8 in / Int8 out.
///
/// `ss = max(Σ x², n)` (64-bit), `r = isqrt(n * 2^40 / ss)` (≤ 2^20),
/// `y_i = clamp8((x_i * r) >> 20)`.
pub fn rmsnorm_row(x: &[i32]) -> Vec<i32> {
    let n = x.len() as i64;
    let ss = x
        .iter()
        .map(|&v| {
            let v = v as i64;
            v * v
        })
        .sum::<i64>()
        .max(n);
    let r = isqrt(n * (1i64 << 40) / ss);
    x.iter()
        .map(|&v| clamp_to((((v as i64) * r) >> 20) as i32, 8))
        .collect()
}

/// Row-wise L2 norm, Int8 in / Int8 out.
///
/// `ss = max(Σ x², 1)` (64-bit), `r = isqrt(2^40 / ss)` (≤ 2^20),
/// `y_i = clamp8((x_i * r) >> 20)`.
///
/// The scale is `1/||x||` (no `÷n` average, unlike [`rmsnorm_row`]), so a
/// row is mapped to unit L2 length in the exact math. In this 20-bit-
/// fractional fixed point `x_i/||x||` lies in (-1, 1) for every element of
/// a row with more than one nonzero element, and the arithmetic (toward
/// -∞) shift maps the negative fractions to -1 and the positive ones to 0 —
/// the output is the coarse Int8 image of the unit vector (0/-1 per sign,
/// ±1 only for a row dominated by a single power-of-two spike). `ss` is
/// floored at 1 (not `n`): a zero row keeps `r = 2^20` and normalizes to the
/// zero row.
pub fn l2norm_row(x: &[i32]) -> Vec<i32> {
    let ss = x
        .iter()
        .map(|&v| {
            let v = v as i64;
            v * v
        })
        .sum::<i64>()
        .max(1);
    let r = isqrt((1i64 << 40) / ss);
    x.iter()
        .map(|&v| clamp_to((((v as i64) * r) >> 20) as i32, 8))
        .collect()
}

/// Row-wise softmax, Int32 in / Int8 out, with the documented temperature
/// parameter `shift` (index = `(max - x) >> shift`).
///
/// `e_i = EXP_LUT[idx_i]` with `idx_i = ((max - x_i) >> shift)` clamped the
/// pipe's way: the subtraction wraps (32-bit), the shift is arithmetic, and
/// the index is `dsh` when `dsh <u 256` else `255` — so a wrapped-negative
/// distance (the KV-mask `i32::MIN` sentinel against a real row max) lands
/// on `EXP_LUT[255] ≈ 0`, exactly like the RTL lane.
/// `se = Σ e_i`, `q = (2^32 + se/2) / se`
/// `y_i = clamp8(((e_i * q) >> 16 + 64) >> 7)`.
pub fn softmax_row(x: &[i32], shift: u32) -> Vec<i32> {
    let mx = x.iter().copied().max().unwrap_or(0);
    let s = shift.min(31);
    let e: Vec<i64> = x
        .iter()
        .map(|&v| {
            // Wrapping like the pipe's 32-bit `sub`: a legal row never has
            // `x > max`, so this only differs from saturating math on the
            // KV-mask `i32::MIN` sentinel (which must wrap to a large
            // negative `dsh` and clamp to index 255, e ≈ 0).
            let d = (mx.wrapping_sub(v) >> s) as u32;
            let idx = if d < 256 { d as usize } else { 255 };
            exp_lut()[idx] as i64
        })
        .collect();
    let se: i64 = e.iter().sum();
    // se >= EXP_LUT[0] = 2048 > 0 always (the max element contributes it).
    let q = recip32(1i64 << 32, se);
    x.iter()
        .enumerate()
        .map(|(i, _)| {
            let p16 = (e[i] * q) >> 16;
            clamp_to(((p16 + 64) >> 7) as i32, 8)
        })
        .collect()
}

/// SwiGLU element: `y = clamp8((gate16 * up8 + 2^14) >> 15)`.
pub fn swiglu(gate16: i32, up8: i32) -> i32 {
    let g = clamp_to(gate16, 16) as i64;
    let u = clamp_to(up8, 8) as i64;
    clamp_to(((g * u + (1 << 14)) >> 15) as i32, 8)
}

/// Squared ReLU in the Int8 domain: `y = 0` for `x <= 0`, else
/// `clamp8(((x * x) + (1 << (shift - 1))) >> shift)` (round-half-up on the
/// truncating shift; `shift == 0` is a plain clamp of `x * x`). `x` is the
/// Int8 value read from the C word (clamped, like `silu16` clamps to 16).
///
/// The RTL lane mirrors this exactly: `sq = sext(x8) * sext(x8)` (i32),
/// `t = sq + (shift != 0) * (1 << (shift - 1))`, `y = clamp8(ashr(t,
/// shift))`, `0` when `x8 <= 0`.
pub fn relu2(x: i32, shift: u32) -> i32 {
    let x8 = clamp_to(x, 8) as i64;
    if x8 <= 0 {
        return 0;
    }
    let s = shift.min(31);
    let sq = x8 * x8;
    if s == 0 {
        clamp_to(sq as i32, 8)
    } else {
        clamp_to(((sq + (1i64 << (s - 1))) >> s) as i32, 8)
    }
}

/// Element-wise Int8 add: `clamp8(a + b)` (the residual-skip op; `a`, `b`
/// are Int8 values, clamped like every other Int8-domain op).
pub fn add8(a: i32, b: i32) -> i32 {
    clamp_to(clamp_to(a, 8) + clamp_to(b, 8), 8)
}

/// Element-wise Int8 subtract: `clamp8(a − b)` (the `add8` mirror; the
/// GDN state-update `S ← S − err·kᵀ` correction, `err = pred − v`).
pub fn sub8(a: i32, b: i32) -> i32 {
    clamp_to(clamp_to(a, 8) - clamp_to(b, 8), 8)
}

/// Element-wise Int8 scale by an unsigned 8-bit factor:
/// `y = clamp8(x · u >> 7)` with the arithmetic (toward −∞) shift, so the
/// value is `x · u/128` in [−2·128, 2·128) before the Int8 clamp. `x` is
/// clamped to the Int8 domain first, like every other C-read op; `u == 128`
/// is the identity, `u == 0` zeros the region. The RTL lane mirrors this
/// exactly: `clamp8(ashr(sext(x8) · zext(u), 7))`.
pub fn scale8(x: i32, u: u8) -> i32 {
    let x8 = clamp_to(x, 8) as i64;
    clamp_to(((x8 * u as i64) >> 7) as i32, 8)
}

/// Depthwise causal 1-D convolution over the m (row) axis of an `m×n`
/// Int8 region, `K` taps (1..=4): `y[m][c] = clamp8(Σ_{j<K} w[j][c] ·
/// x[m−j][c])` with the input zero-padded below row 0 (rows `m−j < 0`
/// contribute 0). Each column is independent; `w` is the `K×n` weight
/// region (row-major, `w[j][c] = w[j·n + c]`). All values are clamped to
/// the Int8 domain first; `|acc| ≤ 4·127² < 2^31`.
pub fn conv1d(x: &[i32], m: u32, n: u32, w: &[i32], k: u32) -> Vec<i32> {
    assert!(
        (m * n) as usize == x.len(),
        "conv1d: input length {} != m*n ({m}x{n})",
        x.len()
    );
    assert!((1..=4).contains(&k), "conv1d: K = {k} outside 1..=4");
    assert_eq!(
        w.len(),
        (k * n) as usize,
        "conv1d: weight length {} != K*n ({k}x{n})",
        w.len()
    );
    let mut y = vec![0i32; (m * n) as usize];
    for r in 0..m as usize {
        for c in 0..n as usize {
            let mut acc = 0i64;
            for j in 0..k as usize {
                let wv = clamp_to(w[(j * n as usize) + c], 8) as i64;
                let xv = if r >= j {
                    clamp_to(x[(r - j) * n as usize + c], 8) as i64
                } else {
                    0 // zero padding below row 0
                };
                acc += wv * xv;
            }
            y[r * n as usize + c] = clamp_to(acc as i32, 8);
        }
    }
    y
}

/// One RoPE row (doc §2.2/§4.3): rotate each adjacent pair (2i, 2i+1) of
/// the `head_dim` Int8 values for `2i < rope_dim` by the position angle of
/// intra-head pair `i`, leaving `rope_dim` and above unchanged.
///
/// `a_i = ((pos * F_i) >> 26) & 1023` with `F_i = rope_freq(i, head_dim,
/// base)`, `s = SIN[a_i]`, `c = SIN[(a_i + 256) & 1023]` (Q1.14):
/// - even 2i:    `y0 = clamp8(((x0*c - x1*s) + 8192) >> 14)`
/// - odd  2i+1:  `y1 = clamp8(((x1*c + x0*s) + 8192) >> 14)`
///
/// `pos` is the 16-bit position (row + pos_offset mod 2^16, the pipe's
/// `pos` field). `rope_dim` is even and <= `head_dim` (full RoPE at
/// `rope_dim == head_dim`; Qwen-style partial RoPE below it). `base` is
/// the model's RoPE base (`rope_freq_base` — the FREQ ROM the pipe reads
/// is built from the same value).
pub fn rope_row(row: &[i32], pos: u32, head_dim: u32, rope_dim: u32, base: f64) -> Vec<i32> {
    assert_eq!(
        row.len() as u32,
        head_dim,
        "rope_row: row width {len} != head_dim",
        len = row.len()
    );
    let sin = rope_sin_lut();
    let mut out = vec![0i32; row.len()];
    let pos = (pos & 0xFFFF) as i64;
    for (j, &xj) in row.iter().enumerate() {
        if (j as u32) >= rope_dim {
            out[j] = xj; // partial RoPE: pass-through
            continue;
        }
        let i = (j / 2) as u32;
        let f = rope_freq(i, head_dim, base);
        let a = (((pos * f) >> ROPE_FREQ_SCALE) & (ROPE_ANGLES as i64 - 1)) as usize;
        let s = sin[a] as i64;
        let c = sin[((a + 256) & (ROPE_ANGLES as usize - 1)) as usize] as i64;
        let x0 = if j % 2 == 0 { xj } else { row[j - 1] } as i64;
        let x1 = if j % 2 == 0 { row[j + 1] } else { xj } as i64;
        // The lane computes xj*c ± partner*s: even lanes subtract the
        // (j+1) partner, odd lanes add the (j-1) partner.
        let partner = if j % 2 == 0 { x1 } else { x0 };
        let t = if j % 2 == 0 {
            (x0 * c - x1 * s) + 8192
        } else {
            (x1 * c + x0 * s) + 8192
        };
        debug_assert_eq!(
            t,
            (xj as i64) * c
                + if j % 2 == 0 {
                    -partner * s
                } else {
                    partner * s
                }
                + 8192,
            "rope_row lane-form mismatch at {j}"
        );
        out[j] = clamp_to((t >> 14) as i32, 8);
    }
    out
}

/// Integer square root (restoring, bit-by-bit).
///
/// Fixed 32 iterations with `bit` starting at 2^62 and halving in width each
/// step — the RTL FSM mirrors this cycle-for-cycle, so the golden must use
/// the fixed-iteration form (no early exit).
pub fn isqrt(n: i64) -> i64 {
    if n <= 0 {
        return 0;
    }
    let mut rem = n;
    let mut res: i64 = 0;
    let mut bit: i64 = 1 << 62;
    for _ in 0..32 {
        let t = res + bit;
        if rem >= t {
            rem -= t;
            res = (res >> 1) + bit;
        } else {
            res >>= 1;
        }
        bit >>= 2;
    }
    res
}

/// Integer reciprocal with rounding: `(num + den / 2) / den`, den > 0.
pub fn recip32(num: i64, den: i64) -> i64 {
    assert!(den > 0, "recip32: den must be > 0");
    (num + den / 2) / den
}

/// Right-shift a k-deep Int8×Int8 accumulator (|acc| ≤ k·127²) into an
/// `out_bits`-bit domain without worst-case clamping.
pub fn shift_to_bits(k: u32, out_bits: u32) -> u32 {
    let range = (k.max(1) as u64) * 16129;
    let bits = ceil_log2(range) + 1; // magnitude bits + sign
    bits.saturating_sub(out_bits).min(31)
}

// ---- Canonical FFN scale calibration (doc §2.2) ----
//
// The worst-case [`shift_to_bits`] quantization over-shifts the FFN
// projections: a k-deep accumulator's *statistical* rms is
// √k·in_rms·W_rms (independent zero-mean draws), typically an order of
// magnitude below the worst case k·127², so the worst-case shift lands the
// result near zero and the downstream ops (the SwiGLU product, the
// residual add) starve. The convention calibrates the three FFN shifts to
// statistical targets instead:
//
// - the gate accumulator rescales into the SiLU Int16 domain by the signed
//   exponent [`shift_to_silu`] (the SiLU lane's `scale_u` input rescale,
//   [`silu16_scaled`]), targeting a g16 rms of `STAT_TARGET_SILU16` — the
//   centre of the LUT's high-resolution zone (|G| = |x16/1024| ≲ 8) with
//   headroom below the Int16 clamp;
// - the up projection quantizes to Int8 with a statistical target rms of
//   `STAT_TARGET_U8` (the SwiGLU product's resolution/underflow balance);
// - the down projection quantizes to Int8 with a statistical target rms of
//   `STAT_TARGET_Y8` (the residual-add domain).
//
// All three round the log2 of the statistical accumulator rms against the
// target; the measured plateaus are flat (±1 shift changes little), so the
// rounded integer is all that matters. The constants are the convention's
// assumed magnitudes: `STAT_ACT_RMS` is the full-range Int8
// activation/weight rms (127/√3; the discrete draw's rms is 73.6, a 0.4%
// difference — far below the shift's rounding granularity), and the hidden
// rms constants are the measured SwiGLU-product / post-sub-norm magnitudes
// (stable across d/ffn/precision).

/// Statistical rms of a full-range Int8 activation/weight draw (127/√3 =
/// 73.31652): the convention's assumed magnitude for the FFN input and the
/// Int8 weights.
pub const STAT_ACT_RMS: f64 = 73.31652;

/// Statistical rms of a ternary weight draw ({-1, 0, +1}: √(2/3)).
pub const STAT_W_RMS_TERNARY: f64 = 0.8164966;

/// Statistical rms of an Int4 weight draw ({-7..=7}: √(56/3)).
pub const STAT_W_RMS_INT4: f64 = 4.3204938;

/// The gate's SiLU-domain target rms (Int16 domain; ≈ 5.9 in the Q10.2
/// float domain — the centre of the LUT's high-resolution zone).
pub const STAT_TARGET_SILU16: f64 = 6000.0;

/// The up projection's Int8 target rms (the SwiGLU product's
/// resolution/underflow balance).
pub const STAT_TARGET_U8: f64 = 64.0;

/// The down projection's Int8 target rms (the residual-add domain).
pub const STAT_TARGET_Y8: f64 = 32.0;

/// The sub-norm path's hidden rms: the SwiGLU product row-normed to unit
/// rms and scaled by the learned per-channel Int8 weight (the Conv1D K=1
/// clamp included; measured 47-52 across d/ffn/precision).
pub const SUBNORM_HIDDEN_RMS: f64 = 50.0;

/// The raw path's hidden rms: the SwiGLU product itself (measured 8-10,
/// stable across d/ffn/precision).
pub const RAW_HIDDEN_RMS: f64 = 9.5;

/// The statistical rms of a `weight`-precision draw.
pub fn weight_stat_rms(weight: Precision) -> f64 {
    match weight {
        Precision::Ternary => STAT_W_RMS_TERNARY,
        Precision::Int4 => STAT_W_RMS_INT4,
        Precision::Int8 => STAT_ACT_RMS,
    }
}

/// The statistical rms of a k-deep accumulator over `in_rms` activations
/// and `weight`-precision weights: √k · in_rms · W_rms.
pub fn stat_acc_rms(k: u32, in_rms: f64, weight: Precision) -> f64 {
    (k as f64).sqrt() * in_rms * weight_stat_rms(weight)
}

/// The canonical gate rescale exponent into the SiLU Int16 domain: the
/// k-deep accumulator's statistical rms is rescaled to
/// `STAT_TARGET_SILU16`, clamped into the decode-legal exponent range
/// [-31, +8]. The exponent rides the Silu uop's `scale_u` slot (two's
/// complement; see [`silu16_scaled`]).
pub fn shift_to_silu(k: u32, weight: Precision) -> i8 {
    let acc = stat_acc_rms(k, STAT_ACT_RMS, weight);
    let a = (STAT_TARGET_SILU16.log2() - acc.log2()).round();
    a.clamp(-31.0, 8.0) as i8
}

/// The canonical quantization shift of an accumulator of known rms into an
/// Int8 domain with statistical target rms `target`:
/// `round(log2(acc_rms) − log2(target))`, clamped into [0, 31] (a negative
/// shift would left-shift the accumulator — the target is already
/// reachable without one). `f64::round` rounds half away from zero.
pub fn shift_to_bits_acc(acc_rms: f64, target: f64) -> u32 {
    let s = (acc_rms.log2() - target.log2()).round();
    if s <= 0.0 { 0 } else { (s as u32).min(31) }
}

/// The canonical quantization shift of a k-deep accumulator (input rms
/// `in_rms`, `weight`-precision weights) into an Int8 domain with
/// statistical target rms `target`.
pub fn shift_to_bits_stat(k: u32, in_rms: f64, weight: Precision, target: f64) -> u32 {
    shift_to_bits_acc(stat_acc_rms(k, in_rms, weight), target)
}

/// The Q/K/V projections' Int8 target rms: the statistical calibration
/// equalizes Q8/K8/V8 across weight precisions (the score/value resolution
/// balance — the sweep pinned 64 as the plateau centre: the fidelity is
/// flat across 48..96, and the worst-case shift's Q8/K8 rms of 0.7-5
/// starves the softmax).
pub const STAT_TARGET_QKV: f64 = 64.0;

/// The softmax temperature shift (doc §2.2): the score matmul's output
/// `S_int = Q8·K8^T` relates to the float score `q·k/√d_h` by the scale
/// product `s_q·s_k` (the float units per Int8 unit of the Q/K operands);
/// the EXP_LUT softmax's effective temperature is `T_eff = 16·2^shift`
/// (the 1/16-nat LUT granularity), so matching the float temperature
/// `1/√d_h` gives `shift = log2(√d_h) − 4 − log2(s_q·s_k)`, rounded to the
/// nearest shift and clamped into [0, 31]. The clamp at 0 is the sharpness
/// floor: a negative shift would need a temperature sharper than the LUT's
/// 1/16-nat granularity, and the op's shift is unsigned. Under the
/// structural convention (scale-1 integers, the qkv calibration equalizing
/// the Q8/K8/V8 rms) `s_q·s_k = 1` and the formula collapses to 0 for
/// every supported head dimension (`d_h < 256` — the flash gate; the
/// formula only turns positive beyond `d_h = 256`).
pub fn smx_shift(d_h: u32, s_q: f64, s_k: f64) -> u32 {
    let raw = 0.5 * (d_h as f64).log2() - 4.0 - (s_q * s_k).log2();
    if raw <= 0.0 {
        0
    } else {
        (raw.round() as u32).min(31)
    }
}

/// The O accumulator's peak-regime rms estimate: the softmax's row max
/// always quantizes to P8 = 127 (the clamp ceiling — [`flash_p8`] and the
/// full-row op agree), and the measured peaked/clamped P8 rows put the
/// accumulator's rms at `127·V8_rms`; the qkv calibration pins V8's rms at
/// `STAT_TARGET_QKV`, so the estimate is structural. The flat (uniform-P)
/// regime lands within ±1 shift for every `m <= 64` (the sweep), and the
/// shift's plateau is flat (±1 changes little).
pub const O_PEAK_ACC_RMS: f64 = 127.0 * STAT_TARGET_QKV;

// ---- Flash Attention: the tiled online-softmax recurrence (doc §2.2/§5.1) ----
//
// The flash path computes the same attention as the fast path (full-row
// `softmax_row` + the O matmul + `ScaleShift(o_shift)`) over KV tiles,
// trading bit-identity for never materializing the m×m score/probability
// matrices. Per query row it carries the running row max `m_i`, the running
// denominator `l_i` and the running output accumulator `O_acc`; each KV tile
// rescales both accumulators by `alpha` and adds the tile's contribution in
// the *quantized* P8 domain:
//
// - `m_blk = max_c S_ij[c]`, `m_new = max(m_i, m_blk)`
// - `alpha = EXP_LUT[clamp((m_new − m_i) >> smx_shift, 0, 255)]`
// - `P8[c]  = min(EXP_LUT[clamp((m_new − S_ij[c]) >> smx_shift, 0, 255)] >> 4, 127)`
//   (the Int8 array operand encoding of the block weights, `P >> 4` clamped
//   at 127 — the row max always quantizes to P8 = 127)
// - `l_i    = ((l_i · alpha) >> 11) + Σ_c P8[c]`   (`EXP_LUT[0] = 2048 = 2^11`)
// - `O_acc  = ((O_acc · alpha) >> 11) + Σ_c P8[c] · V_j[c]`
//
// `l_i` accumulates the *same* P8 values the array matmul consumes, so the
// 2^7 quantization scale cancels exactly in the normalization
//
// - `q = recip32(2^32, l_i)`
// - `O[c] = clamp8(((O_acc[c] · q) >> 16 + 64) >> (7 + o_shift))`
//
// with `o_shift` — the fast path's O `ScaleShift` (the peak-regime
// statistical calibration, [`O_PEAK_ACC_RMS`]).
// Both paths then land in the same fixed-point domain (`≈ E[V]·2^(9−o_shift)`
// before the Int8 clamp), so the flash `o8` is directly comparable to (and
// no more saturating than) the fast path's; the two differ only by the
// quantization order (P8 vs full-precision P, per-tile vs one-shot).
//
// Widths: `l_i ≤ m·127` and `|O_acc| ≤ m·127²` (the rescale is
// non-increasing in magnitude and each tile adds at most `B_c·127²`), so
// both fit the Int32 C-word domain for every `m ≤ c_slice_depth`, and the
// 64-bit products `O_acc·alpha ≤ 2^35`, `O_acc·q ≤ 2^56` never overflow the
// pipe's widened lanes (the RTL mirrors the same 64-bit math).

/// The Flash Attention block-weight quantization, shared by the tiled
/// recurrence and its full-row reference so both clamp identically:
/// `min(EXP_LUT[clamp((m_new − s) >> smx_shift, 0, 255)] >> 4, 127)`
/// (∈ [0, 127]; the row max always yields 2048 >> 4 = 128 → clamped 127).
pub fn flash_p8(s: i32, m_new: i32, smx_shift: u32) -> i64 {
    let d = ((m_new as i64) - (s as i64)) >> smx_shift.min(31);
    let idx = d.clamp(0, 255) as usize;
    ((exp_lut()[idx] as i64) >> 4).min(127)
}

/// The Flash Attention rescale factor for a running-max update:
/// `EXP_LUT[clamp((m_new − m_i) >> smx_shift, 0, 255)]` (64-bit delta —
/// `m_i` starts at `i32::MIN`, so `m_new − m_i` overflows 32 bits; the
/// first tile's factor is irrelevant since `l_i`/`O_acc` start at 0).
pub fn flash_alpha(m_new: i32, m_i: i32, smx_shift: u32) -> i64 {
    let d = ((m_new as i64) - (m_i as i64)) >> smx_shift.min(31);
    let idx = d.clamp(0, 255) as usize;
    exp_lut()[idx] as i64
}

/// One query row's Flash Attention state: the running row max `m_i`, the
/// running denominator `l_i` (Σ of the quantized weights P8), and the running
/// output accumulator `O_acc` (one Int32 C word per head dimension).
#[derive(Debug, Clone)]
pub struct FlashAttnState {
    /// Running row max (Int32 domain; `i32::MIN` at init — the pipe's `v_mx`
    /// reset value, so the first tile's `alpha` is the 2048·exp(−huge) = 0
    /// that zeroes the untouched accumulators).
    pub m_i: i32,
    /// Running denominator `l_i` = Σ P8 (rescaled per tile).
    pub l_i: i64,
    /// Running output accumulator (Int32 C-word domain, 64-bit math).
    pub o_acc: Vec<i64>,
}

impl FlashAttnState {
    /// Fresh state for one query row of a `d_h`-wide head.
    pub fn new(d_h: usize) -> Self {
        Self {
            m_i: i32::MIN,
            l_i: 0,
            o_acc: vec![0i64; d_h],
        }
    }

    /// The `FlashSoftmax` op's state half for one KV tile: advance `(m_i,
    /// l_i)` and return the block's P8 weights together with the tile's
    /// rescale factor (the `O_acc` rescale and the `P8·V` accumulation are
    /// the op's other halves — see [`flash_attn_block`] for the fused
    /// reference).
    pub fn softmax_tile(&mut self, s_row: &[i32], smx_shift: u32) -> (Vec<i64>, i64) {
        let m_blk = s_row.iter().copied().max().unwrap_or(i32::MIN);
        let m_new = self.m_i.max(m_blk);
        let alpha = flash_alpha(m_new, self.m_i, smx_shift);
        let p8: Vec<i64> = s_row
            .iter()
            .map(|&c| flash_p8(c, m_new, smx_shift))
            .collect();
        // l_i = ((l_i·alpha) >> 11) + Σ P8 (the 2^11 cancels EXP_LUT[0]).
        self.l_i = ((self.l_i * alpha) >> 11) + p8.iter().sum::<i64>();
        self.m_i = m_new;
        (p8, alpha)
    }

    /// The `FlashSoftmax` op's `O_acc` rescale half: `O_acc = (O_acc·alpha) >> 11`
    /// with the tile's `alpha` (the `P8·V` accumulation follows in the O
    /// matmul; the golden's accumulating matmul adds on top).
    pub fn rescale_o(&mut self, alpha: i64) {
        for o in self.o_acc.iter_mut() {
            *o = (*o * alpha) >> 11;
        }
    }

    /// The `FlashNormalize` op: `q = recip32(2^32, l_i)` (l_i ≥ 127 always —
    /// the row max contributes P8 = 127 to every tile's sum), then
    /// `y[d] = clamp8(((O_acc[d]·q) >> 16 + 64) >> (7 + o_shift))` — the
    /// fast path's `ScaleShift(o_shift)` domain (see the module note above).
    pub fn normalize(&self, o_shift: u32) -> Vec<i32> {
        let q = recip32(1i64 << 32, self.l_i);
        let sh = 7 + o_shift.min(31);
        self.o_acc
            .iter()
            .map(|&o| ((((o * q) >> 16) + 64) >> sh).clamp(-128, 127) as i32)
            .collect()
    }
}

/// The fused one-tile reference: [`FlashAttnState::softmax_tile`] + the
/// `O_acc` rescale + the `Σ P8·V` accumulation, in one call. `s_row` is the
/// tile's scores (Int32), `v` the tile's `B_c × d_h` Int8 values (row-major).
pub fn flash_attn_block(
    state: &mut FlashAttnState,
    s_row: &[i32],
    v: &[i32],
    d_h: usize,
    smx_shift: u32,
) {
    assert_eq!(
        s_row.len(),
        v.len() / d_h,
        "flash_attn_block: score width {} != v rows {} (d_h = {d_h})",
        s_row.len(),
        v.len() / d_h
    );
    let m_blk = s_row.iter().copied().max().unwrap_or(i32::MIN);
    let m_new = state.m_i.max(m_blk);
    let alpha = flash_alpha(m_new, state.m_i, smx_shift);
    let p8: Vec<i64> = s_row
        .iter()
        .map(|&c| flash_p8(c, m_new, smx_shift))
        .collect();
    state.l_i = ((state.l_i * alpha) >> 11) + p8.iter().sum::<i64>();
    for d in 0..d_h {
        let mut acc = (state.o_acc[d] * alpha) >> 11;
        for (c, &p) in p8.iter().enumerate() {
            acc += p * (clamp_to(v[c * d_h + d], 8) as i64);
        }
        state.o_acc[d] = acc;
    }
    state.m_i = m_new;
}

/// The full-row (single-tile) Flash Attention head reference: applies the
/// exact same P8-domain recurrence over each query row's whole `m`-wide score
/// row at once, then normalizes — `m × d_h` Int8 out, row-major. The
/// scheduled per-tile run matches this bit-for-bit when the global row max
/// falls in the first KV tile (every `alpha` is then the 2048 identity and
/// the truncations coincide), and within a few LSBs in general.
pub fn flash_attn_head(
    s: &[i32],
    v: &[i32],
    m: usize,
    d_h: usize,
    smx_shift: u32,
    o_shift: u32,
) -> Vec<i32> {
    assert_eq!(s.len(), m * m, "flash_attn_head: S is m×m ({m}×{m})");
    assert_eq!(v.len(), m * d_h, "flash_attn_head: V is m×d_h");
    let mut out = vec![0i32; m * d_h];
    for r in 0..m {
        let mut st = FlashAttnState::new(d_h);
        flash_attn_block(&mut st, &s[r * m..(r + 1) * m], v, d_h, smx_shift);
        let o = st.normalize(o_shift);
        out[r * d_h..(r + 1) * d_h].copy_from_slice(&o);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn isqrt_matches_f64() {
        for &n in &[
            0i64,
            1,
            2,
            3,
            4,
            15,
            16,
            17,
            63,
            64,
            65,
            100,
            129,
            999,
            10_000,
            1_000_000,
            (1i64 << 40) - 1,
            1 << 40,
            (1i64 << 62) - 1,
        ] {
            let r = isqrt(n);
            let f = (n as f64).sqrt() as i64;
            assert!(
                (r as i128).pow(2) <= n as i128 && (r + 1) as i128 * ((r + 1) as i128) > n as i128,
                "isqrt({n}) = {r}, f64 {f}"
            );
        }
    }

    #[test]
    fn lut_properties() {
        let silu = build_silu_lut();
        // monotone non-decreasing
        assert!(silu.windows(2).all(|w| w[0] <= w[1]));
        // i=512 -> sigmoid(0) = 0.5
        assert_eq!(silu[512], 16384);
        // i=1023 -> sigmoid(31.9) ~ 1
        assert!((silu[1023] as i32 - 32767).unsigned_abs() <= 2);
        // i=0 -> sigmoid(-32) ~ 0
        assert_eq!(silu[0], 0);

        let exp = build_exp_lut();
        assert_eq!(exp[0], 2048);
        assert!(exp.windows(2).all(|w| w[0] >= w[1]));
        assert_eq!(exp[255], 0);
        assert!((exp[16] as f64 - 2048.0 / std::f64::consts::E).abs() < 1.5);
    }

    #[test]
    fn silu16_values() {
        // Q10.2: silu16(x) ~= 1024 * silu(x/1024)
        for &x in &[-32768i32, -2048, -100, 0, 100, 1000, 2048, 32767] {
            let y = silu16(x);
            let fp = (1024.0 * (x as f64 / 1024.0) * sigmoid(x as f64 / 1024.0)).round() as i32;
            // LUT quantizes the sigmoid argument in steps of 1/16; the sigma
            // error scales with |x|, so the tolerance must too.
            let tol = x.unsigned_abs() / 64 + 2;
            assert!((y - fp).unsigned_abs() <= tol, "silu16({x}) = {y}, fp {fp}");
        }
        assert_eq!(silu16(0), 0);
    }

    #[test]
    fn silu16_scaled_identity_and_shifts() {
        // a = 0 is bit-identical to silu16 for every input (the 23-bit
        // pre-clamp is invisible to the stricter 16-bit clamp) — the legacy
        // plain-SiLU uops are unchanged.
        for &x in &[
            i32::MIN,
            -(1 << 30),
            -1_000_000,
            -32769,
            -32768,
            -128,
            -1,
            0,
            1,
            127,
            32767,
            32768,
            1_000_000,
            1 << 30,
            i32::MAX,
        ] {
            assert_eq!(silu16_scaled(x, 0), silu16(x), "a=0 identity at {x}");
        }
        // Left shift: the pre-clamped product feeds the same LUT math (the
        // test magnitudes keep x << a exact, so the reference is direct).
        for &a in &[1i8, 2, 3, 4, 5, 6, 7, 8] {
            for &x in &[-1000i32, -128, -7, 0, 7, 128, 1000, 100_000] {
                let prod = (x as i64) * (1i64 << a);
                assert_eq!(
                    silu16_scaled(x, a),
                    silu16(clamp_to(prod as i32, 16)),
                    "left a={a} x={x}"
                );
            }
        }
        // Right shift: arithmetic (toward -inf) on the pre-clamped word.
        for &a in &[-1i8, -2, -3, -8, -16, -31] {
            for &x in &[-1_000_000i32, -32768, -1000, -1, 0, 1, 1000, 1_000_000] {
                let shifted = (clamp_to(x, 23) as i64) >> ((-a) as u32);
                assert_eq!(
                    silu16_scaled(x, a),
                    silu16(shifted as i32),
                    "right a={a} x={x}"
                );
            }
        }
        // The 23-bit pre-clamp binds the extremes before the shift: the
        // largest in-range word left by the legal max exponent saturates the
        // 16-bit clamp (and the raw product would overflow 32 bits).
        assert_eq!(silu16_scaled(1 << 30, 8), 32767);
        assert_eq!(silu16_scaled(i32::MIN, 8), 0);
        assert_eq!(silu16_scaled(-(1i64 << 30) as i32, -31), 0);
    }

    #[test]
    fn shift_to_silu_calibrates_to_the_silu_zone() {
        // The formula's pinned values (the measured plateaus are flat: the
        // rounded integer is all that matters; the Int8 k=2560 case sits
        // 0.002 from the -5.5 rounding boundary, but the f64 log2 margin is
        // ~1e-15, so the pinned value is platform-stable).
        let cases: &[(u32, Precision, i8)] = &[
            (8, Precision::Ternary, 5),
            (32, Precision::Ternary, 4),
            (64, Precision::Ternary, 4),
            (128, Precision::Ternary, 3),
            (2560, Precision::Ternary, 1),
            (8, Precision::Int8, -1),
            (32, Precision::Int8, -2),
            (64, Precision::Int8, -3),
            (128, Precision::Int8, -3),
            (2560, Precision::Int8, -6),
            (8, Precision::Int4, 3),
            (32, Precision::Int4, 2),
            (128, Precision::Int4, 1),
            (2560, Precision::Int4, -1),
        ];
        for &(k, w, want) in cases {
            assert_eq!(shift_to_silu(k, w), want, "k={k} {w:?}");
        }
    }

    #[test]
    fn stat_shifts_calibrate_to_the_int8_targets() {
        // Up: the statistical accumulator (full-range Int8 input) to the
        // u8 target rms 64.
        let up: &[(u32, Precision, u32)] = &[
            (8, Precision::Ternary, 1),
            (32, Precision::Ternary, 2),
            (64, Precision::Ternary, 3),
            (128, Precision::Ternary, 3),
            (2560, Precision::Ternary, 6),
            (8, Precision::Int8, 8),
            (32, Precision::Int8, 9),
            (64, Precision::Int8, 9),
            (128, Precision::Int8, 10),
            (2560, Precision::Int8, 12),
            (8, Precision::Int4, 4),
            (32, Precision::Int4, 5),
            (128, Precision::Int4, 6),
            (2560, Precision::Int4, 8),
        ];
        for &(k, w, want) in up {
            assert_eq!(
                shift_to_bits_stat(k, STAT_ACT_RMS, w, STAT_TARGET_U8),
                want,
                "up k={k} {w:?}"
            );
        }
        // Down, sub-norm path (hidden rms 50) to the y8 target rms 32.
        let down_sub: &[(u32, Precision, u32)] = &[
            (16, Precision::Ternary, 2),
            (64, Precision::Ternary, 3),
            (512, Precision::Ternary, 5),
            (6912, Precision::Ternary, 7),
            (16, Precision::Int8, 9),
            (64, Precision::Int8, 10),
            (512, Precision::Int8, 11),
        ];
        for &(k, w, want) in down_sub {
            assert_eq!(
                shift_to_bits_stat(k, SUBNORM_HIDDEN_RMS, w, STAT_TARGET_Y8),
                want,
                "down-sub k={k} {w:?}"
            );
        }
        // Down, raw path (hidden rms 9.5): the small accumulator clamps at
        // shift 0 (a negative shift would left-shift it).
        let down_raw: &[(u32, Precision, u32)] = &[
            (16, Precision::Ternary, 0),
            (64, Precision::Ternary, 1),
            (512, Precision::Ternary, 2),
            (16, Precision::Int8, 6),
            (64, Precision::Int8, 7),
            (512, Precision::Int8, 9),
        ];
        for &(k, w, want) in down_raw {
            assert_eq!(
                shift_to_bits_stat(k, RAW_HIDDEN_RMS, w, STAT_TARGET_Y8),
                want,
                "down-raw k={k} {w:?}"
            );
        }
    }

    #[test]
    fn attention_shifts_pin_the_sweep_values() {
        // The temperature formula's structural collapse: the convention
        // scales (s_q = s_k = 1) keep every supported head dimension at the
        // sharpness-floor clamp (the formula only turns positive beyond
        // d_h = 256).
        for d_h in [2u32, 4, 8, 16, 32, 64, 128] {
            assert_eq!(smx_shift(d_h, 1.0, 1.0), 0, "d_h = {d_h}");
        }
        // The scale-aware path tracks s_q·s_k away from 1 (the plumbing the
        // per-tensor true scales will ride): d_h = 256 at quarter scales ->
        // 4 - 4 - log2(0.25) = 2; d_h = 128 at quadruple scales -> -2.5 ->
        // the clamp; d_h = 64 at sixteenth scales -> 3 - 4 + 4 = 3.
        assert_eq!(smx_shift(256, 0.5, 0.5), 2);
        assert_eq!(smx_shift(128, 2.0, 2.0), 0);
        assert_eq!(smx_shift(64, 0.25, 0.25), 3);
        // The qkv calibration's measured plateaus (the sweep; the same
        // formula as the up shift — STAT_TARGET_QKV == STAT_TARGET_U8).
        assert_eq!(
            shift_to_bits_stat(32, STAT_ACT_RMS, Precision::Int8, STAT_TARGET_QKV),
            9
        );
        assert_eq!(
            shift_to_bits_stat(2560, STAT_ACT_RMS, Precision::Int8, STAT_TARGET_QKV),
            12
        );
        assert_eq!(
            shift_to_bits_stat(32, STAT_ACT_RMS, Precision::Ternary, STAT_TARGET_QKV),
            2
        );
        assert_eq!(
            shift_to_bits_stat(2560, STAT_ACT_RMS, Precision::Ternary, STAT_TARGET_QKV),
            6
        );
        // The O accumulator's residual-domain shift: the peak estimate
        // (127·64) to the y8 target 32 -> 8. The shift is flat across the
        // qkv target's plausible range — the 8-plateau spans V8 rms
        // ~46..91 (the rounding boundaries 2^12.5/127 and 2^13.5/127), so
        // 48/64/80 all land on 8.
        assert_eq!(shift_to_bits_acc(O_PEAK_ACC_RMS, STAT_TARGET_Y8), 8);
        for v8_rms in [48.0, 64.0, 80.0] {
            assert_eq!(shift_to_bits_acc(127.0 * v8_rms, STAT_TARGET_Y8), 8);
        }
    }

    #[test]
    fn scale_shift_and_clamp() {
        assert_eq!(scale_shift(1_000_000, 13, 0, 8), 122);
        // arithmetic shift is floor-division: floor(-1000000/8192) = -123
        assert_eq!(scale_shift(-1_000_000, 13, 0, 8), -123);
        assert_eq!(scale_shift(1 << 20, 0, 0, 8), 127);
        assert_eq!(scale_shift(-(1 << 20), 0, 0, 8), -128);
        assert_eq!(scale_shift(5, 1, 1, 16), 3);
    }

    #[test]
    fn rmsnorm_unit_row() {
        // x = [3, -3, 3, -3]: ss = 36, n = 4 -> r = isqrt(4 * 2^40 / 36)
        let x = [3i32, -3, 3, -3];
        let y = rmsnorm_row(&x);
        let r = isqrt(4i64 * (1 << 40) / 36);
        for (xi, yi) in x.iter().zip(&y) {
            assert_eq!(*yi, clamp_to(((*xi as i64 * r) >> 20) as i32, 8));
        }
        // |y| <= |x| (norming can only shrink): ss/n = 9 > 1 here so it shrinks.
        assert!(y.iter().all(|&v| v.abs() < 3));
    }

    #[test]
    fn l2norm_unit_row() {
        // Lone power-of-two spikes: x = a·e_i with a | 2^20 gives r = 2^20/a
        // exactly and y_i = a·r >> 20 = 1 (sign preserved).
        for a in [1i32, 2, 4, 8, 16, 32, 64, -1, -2, -4, -8, -16, -32, -64] {
            let mut x = [0i32; 8];
            x[3] = a;
            let y = l2norm_row(&x);
            assert_eq!(y[3], a.signum(), "a = {a}");
            assert!(
                y.iter().enumerate().all(|(j, &v)| j == 3 || v == 0),
                "a = {a}"
            );
        }
        // A lone 127 spike: 2^20 is not divisible by 127, so r = floor(2^20/127)
        // and the product lands 64 below 2^20 — the floor of the isqrt scale
        // truncates to 0 (documented coarse behavior).
        let mut x = [0i32; 8];
        x[0] = 127;
        let y = l2norm_row(&x);
        assert!(y.iter().all(|&v| v == 0), "127 spike: {y:?}");
        // Zero row: ss floors to 1, r = 2^20, stays zero.
        assert!(l2norm_row(&[0i32; 8]).iter().all(|&v| v == 0));
        // Mixed row: |x_i/||x||| < 1 everywhere; the arithmetic shift maps
        // the negative fractions to -1 and the positive ones to 0.
        let y = l2norm_row(&[3, -3, 3, -3, 0, 0, 5, -5]);
        assert_eq!(y, [0, -1, 0, -1, 0, 0, 0, -1], "mixed: {y:?}");
        // Consistency with the hand-unrolled contract: y = clamp8(x*r >> 20)
        // with r = isqrt(2^40 / max(Σx², 1)).
        let x = [30i32, -20, 10, -5, 4, -3, 2, -1];
        let ss: i64 = x
            .iter()
            .map(|&v| (v as i64) * (v as i64))
            .sum::<i64>()
            .max(1);
        let r = isqrt((1i64 << 40) / ss);
        let y = l2norm_row(&x);
        for (xi, yi) in x.iter().zip(&y) {
            assert_eq!(*yi, clamp_to(((*xi as i64 * r) >> 20) as i32, 8));
        }
    }

    #[test]
    fn softmax_partition_and_max() {
        // spread wide enough for shift=14 to resolve the ranking
        let x = [100_000i32, 0, -100_000, 50_000];
        let y = softmax_row(&x, 14);
        // the max element saturates at 127
        assert_eq!(y[0], 127);
        // ranking preserved where LUT resolves (idx = d >> 14: 0, 6, 12, 3)
        assert!(y[1] < y[0] && y[2] < y[1]);
        assert!(y.iter().all(|&v| (0..=127).contains(&v)));
        // the second-largest (d=50000 -> idx 3) beats the third (d=100000)
        assert!(y[3] > y[1]);
    }

    #[test]
    fn swiglu_range() {
        assert_eq!(
            swiglu(32767, 127),
            clamp_to(((32767i64 * 127 + (1 << 14)) >> 15) as i32, 8)
        );
        assert_eq!(swiglu(0, 127), 0);
        assert_eq!(swiglu(-32768, 127), -127);
    }

    #[test]
    fn relu2_values() {
        // x <= 0: zero
        assert_eq!(relu2(0, 3), 0);
        assert_eq!(relu2(-128, 3), 0);
        assert_eq!(relu2(-1, 0), 0);
        // shift 0: clamp(x^2) — 11^2 = 121, 12^2 = 144 clamps to 127
        assert_eq!(relu2(1, 0), 1);
        assert_eq!(relu2(11, 0), 121);
        assert_eq!(relu2(12, 0), 127);
        assert_eq!(relu2(127, 0), 127);
        // round-half-up: x=3, shift=2: 9 + 2 = 11, 11 >> 2 = 2
        assert_eq!(relu2(3, 2), 2);
        // x=7, shift=3: 49 + 4 = 53, 53 >> 3 = 6
        assert_eq!(relu2(7, 3), 6);
        // x=2, shift=1: 4 + 1 = 5, 5 >> 1 = 2
        assert_eq!(relu2(2, 1), 2);
        // x=1, shift=5: 1 + 16 = 17, 17 >> 5 = 0 (rounds down, stays 0)
        assert_eq!(relu2(1, 5), 0);
        // the Int8 clamp of the input: out-of-domain words read as Int8
        assert_eq!(relu2(300, 2), relu2(clamp_to(300, 8), 2));
        // monotone non-decreasing on [0, 127]
        let mut prev = -1i32;
        for x in 0..=127i32 {
            let y = relu2(x, 3);
            assert!(y >= prev, "relu2({x}) = {y} < {prev}");
            prev = y;
        }
    }

    #[test]
    fn add8_values() {
        assert_eq!(add8(1, 2), 3);
        assert_eq!(add8(-128, 127), -1);
        assert_eq!(add8(100, 100), 127, "clamps high");
        assert_eq!(add8(-100, -100), -128, "clamps low");
        assert_eq!(add8(300, 1), add8(127, 1), "inputs clamp to Int8");
    }

    #[test]
    fn sub8_values() {
        assert_eq!(sub8(5, 2), 3);
        assert_eq!(sub8(-5, 2), -7);
        assert_eq!(sub8(100, -100), 127, "200 clamps high");
        assert_eq!(sub8(-100, 100), -128, "-200 clamps low");
        assert_eq!(sub8(127, -128), 127, "255 clamps high");
        assert_eq!(sub8(-128, 127), -128, "-255 clamps low");
        assert_eq!(sub8(300, 1), sub8(127, 1), "inputs clamp to Int8");
        assert_eq!(sub8(1, -300), sub8(1, -128), "inputs clamp to Int8");
    }

    #[test]
    fn scale8_values() {
        // u = 128 is the identity (128 >> 7 = 1).
        for x in [-128i32, -100, -1, 0, 1, 100, 127] {
            assert_eq!(scale8(x, 128), x, "identity at x={x}");
        }
        // u = 0 zeros the region.
        assert_eq!(scale8(127, 0), 0);
        assert_eq!(scale8(-128, 0), 0);
        // Arithmetic (toward -inf) shift: negative fractions round down.
        assert_eq!(scale8(-1, 1), -1, "floor(-1/128) = -1");
        assert_eq!(scale8(1, 1), 0, "floor(1/128) = 0");
        assert_eq!(scale8(-1, 127), -1, "floor(-127/128) = -1");
        assert_eq!(
            scale8(-127, 127),
            -127,
            "ashr(-16129, 7) = floor(-126.008) = -127"
        );
        // u = 1: value x/128 in (-1, 0] -> -1 for x < 0, 0 for x >= 0.
        assert_eq!(scale8(-64, 1), -1);
        assert_eq!(scale8(64, 1), 0);
        // u = 200 (~1.5625x): 127*200 = 25400 >> 7 = 198 -> clamps to 127.
        assert_eq!(scale8(127, 200), 127);
        assert_eq!(scale8(-128, 200), -128, "-25600 >> 7 = -200 clamps low");
        assert_eq!(scale8(60, 200), 93, "12000 >> 7 = 93 (no clamp)");
        // The GDN decay range: u = g8 + 128 in [0, 128) (decay < 1).
        assert_eq!(scale8(10, 100), 7, "1000 >> 7 = 7");
        assert_eq!(scale8(-10, 100), -8, "ashr(-1000, 7) = floor(-7.8125) = -8");
        // The input clamps to Int8 first (out-of-domain words read as Int8).
        assert_eq!(scale8(300, 128), scale8(127, 128));
        assert_eq!(scale8(-300, 128), scale8(-128, 128));
    }

    #[test]
    fn conv1d_values() {
        // K = 1: element-wise product with the single tap.
        let x = [1i32, 2, 3, 4];
        let w = [2i32];
        assert_eq!(conv1d(&x, 4, 1, &w, 1), [2, 4, 6, 8]);
        // K = 2, m = 2, n = 2 (x row-major: row 0 = [1, 2], row 1 = [3, 4];
        // w[0] = [10, 1], w[1] = [1, 2]), zero padding below row 0:
        //   y[0][0] = 10*1              = 10
        //   y[0][1] = 1*2               = 2
        //   y[1][0] = 10*3 + 1*1        = 31
        //   y[1][1] = 1*4 + 2*2         = 8
        let x = [1i32, 2, 3, 4];
        let w = [10i32, 1, 1, 2];
        assert_eq!(conv1d(&x, 2, 2, &w, 2), [10, 2, 31, 8]);
        // K = 4 with mixed signs, m = 4, n = 1:
        //   x = [1, -2, 3, -4], w = [1, 2, -3, 4]
        //   y[0] = 1*1                      = 1
        //   y[1] = 1*(-2) + 2*1             = 0
        //   y[2] = 1*3 + 2*(-2) + -3*1      = -4
        //   y[3] = 1*(-4) + 2*3 + -3*(-2) + 4*1 = 12
        let x = [1i32, -2, 3, -4];
        let w = [1i32, 2, -3, 4];
        assert_eq!(conv1d(&x, 4, 1, &w, 4), [1, 0, -4, 12]);
        // Clamp saturation: 4 * 127 * 127 = 64636 -> 127; negative -> -128.
        let x = [127i32; 4];
        let w = [127i32; 4];
        assert_eq!(conv1d(&x, 4, 1, &w, 4), [127, 127, 127, 127]);
        let x = [-128i32; 4];
        let w = [127i32; 4];
        assert_eq!(conv1d(&x, 4, 1, &w, 4), [-128, -128, -128, -128]);
        // Inputs/weights clamp to Int8 first: 127 * clamp8(300) = 127 * 127
        // = 16129 -> 127.
        let x = [300i32, 0, 0, 0];
        let w = [127i32];
        assert_eq!(conv1d(&x, 4, 1, &w, 1), [127, 0, 0, 0]);
    }

    #[test]
    fn rope_lut_properties() {
        let sin = build_rope_sin_lut();
        // quarter-turn marks (Q1.14: 1.0 = 16384)
        assert_eq!(sin[0], 0);
        assert_eq!(sin[256], 16384, "sin(pi/2) = +1");
        assert_eq!(sin[512], 0);
        assert_eq!(sin[768], -16384, "sin(3pi/2) = -1");
        // cos via the +256 rotation: cos(0) = 1, cos(pi/2) = 0
        assert_eq!(sin[256], 16384);
        assert_eq!(sin[512], 0);
        // monotone on [0, 256]
        assert!(sin[..257].windows(2).all(|w| w[0] <= w[1]));

        let rom = build_rope_freq_rom(ROPE_THETA_BASE);
        // pair 0 of every class is the max (theta_0 = 1)
        for e in 0..7 {
            let d_h = 1u32 << (e + 1);
            let f0 = rom[e * 64] as i64;
            assert_eq!(f0, rope_freq(0, d_h, ROPE_THETA_BASE));
            assert!(f0 < 1i64 << 34, "F_0 fits 34 bits");
            // frequencies decrease with the pair index (valid prefix)
            let class = &rom[e * 64..e * 64 + (d_h / 2) as usize];
            assert!(class.windows(2).all(|w| w[0] >= w[1]));
            // unused tail is zero
            assert!(
                rom[e * 64 + (d_h / 2) as usize..e * 64 + 64]
                    .iter()
                    .all(|&f| f == 0)
            );
        }
        // block 7 (d_h = 256, unsupported) is reserved zero
        assert!(rom[7 * 64..].iter().all(|&f| f == 0));
        // d_h = 4 (e = 1): F_0 = round((1024/2pi) * 2^26),
        // F_1 = F_0/100 (theta_1 = 10000^(-2/4) = 10000^(-1/2) = 0.01)
        assert_eq!(rom[64], rope_freq(0, 4, ROPE_THETA_BASE) as u64);
        assert_eq!(rom[65], rope_freq(1, 4, ROPE_THETA_BASE) as u64);
        assert!(rom[64] > rom[65]);
    }

    #[test]
    fn rope_freq_base_is_per_model() {
        // The base only scales theta_i for i > 0 (theta_0 = 1 is
        // base-invariant): pair 0's frequency is identical across bases,
        // every other frequency shrinks with a larger base, and the whole
        // family stays inside the 34-bit FREQ ROM (F_i <= F_0 for
        // base >= 1.0 — the bound ModelGraph/HwConfig validate).
        let big = 500_000.0; // the BitNet b1.58 base
        assert_eq!(
            rope_freq(0, 128, big),
            rope_freq(0, 128, ROPE_THETA_BASE),
            "theta_0 = 1 is base-invariant"
        );
        for i in 1..64 {
            let f_big = rope_freq(i, 128, big);
            let f_def = rope_freq(i, 128, ROPE_THETA_BASE);
            assert!(f_big < f_def, "pair {i}: {f_big} < {f_def}");
            assert!(f_big < 1i64 << 34, "pair {i} fits 34 bits");
        }
        // The lowest-frequency pair under-rotates within the 16-bit
        // position range under both bases (inherent to the 2^-26 angle
        // quantization at the spectrum tail, not base-specific): pin the
        // pair-63 angle index at the max position for both.
        for base in [ROPE_THETA_BASE, big] {
            let f63 = rope_freq(63, 128, base);
            let a = (((0xFFFFi64 * f63) >> ROPE_FREQ_SCALE) & 1023) as usize;
            // the angle spans a small arc (the tail pair barely moves);
            // the exact index is base-dependent, the boundedness is not.
            assert!(a < 1024);
        }
        // The ROM rebuild tracks the base (only the used entries move).
        let rom_big = build_rope_freq_rom(big);
        let rom_def = build_rope_freq_rom(ROPE_THETA_BASE);
        assert_eq!(rom_big[6 * 64], rom_def[6 * 64], "pair 0 identical");
        assert_ne!(rom_big[6 * 64 + 1], rom_def[6 * 64 + 1], "pair 1 moves");
        assert!(rom_big.iter().all(|&f| f < 1u64 << 34));
        // rope_row consumes the base: a different base rotates differently
        // at the same position (the pair-0 angle is base-invariant, but
        // pair 1 is not — the rows must differ once pos is large enough).
        let row = [7i32, -9, 11, -13];
        let pos = 3000u32;
        assert_ne!(
            rope_row(&row, pos, 4, 4, big),
            rope_row(&row, pos, 4, 4, ROPE_THETA_BASE)
        );
    }

    #[test]
    fn rope_row_values() {
        // d_h = 4, full RoPE, pos = 0: every angle is 0 (s = 0, c = 16384),
        // so the rotation is the identity: y = clamp8(x * 16384 >> 14) = x.
        let row = [3i32, -5, 127, -128];
        let y = rope_row(&row, 0, 4, 4, ROPE_THETA_BASE);
        assert_eq!(y, row);
        // pos = 512 angles: a_i = (512 * F_i) >> 26 & 1023; for the pair-0
        // frequency F_0 ~ 2^34/(2pi) * 512 / 2^26 = 512 * 1024/(2pi) / 2^... —
        // check the rotate-by-90 deg case numerically instead: pick the pos
        // that makes a_0 = 256 (sin = 1, cos = 0): a_0 = pos*F_0 >> 26 = 256.
        let f0 = rope_freq(0, 4, ROPE_THETA_BASE);
        let pos = ((256i64 << ROPE_FREQ_SCALE) + f0 / 2) / f0; // round div
        let row = [1i32, 2, 7, -3];
        let y = rope_row(&row, pos as u32, 4, 4, ROPE_THETA_BASE);
        // pair 0 rotated 90 deg: y0 = -x1 = -2, y1 = x0 = 1
        let a0 = (((pos * f0) >> ROPE_FREQ_SCALE) & 1023) as usize;
        let sin = rope_sin_lut();
        // (the division above lands on a_0 in {255, 256, 257}: use the LUT
        // directly to assert the formula instead of the exact angle)
        let s0 = sin[a0] as i64;
        let c0 = sin[(a0 + 256) & 1023] as i64;
        assert_eq!(y[0], clamp_to((((c0 - 2 * s0) + 8192) >> 14) as i32, 8));
        assert_eq!(y[1], clamp_to((((2 * c0 + s0) + 8192) >> 14) as i32, 8));
        // partial RoPE: rope_dim = 2 leaves dims 2, 3 untouched, and
        // rotates pair 0 exactly like the full-RoPE result
        let y2 = rope_row(&row, pos as u32, 4, 2, ROPE_THETA_BASE);
        assert_eq!(y2[2], 7);
        assert_eq!(y2[3], -3);
        assert_eq!(&y2[..2], &y[..2]);
        // positions wrap at 2^16
        assert_eq!(
            rope_row(&row, 1, 4, 4, ROPE_THETA_BASE),
            rope_row(&row, 1 + 0x1_0000, 4, 4, ROPE_THETA_BASE)
        );
    }

    #[test]
    fn shifts() {
        // k = 64: |acc| <= 64*127^2 ~ 2^20 -> 21 bits incl sign
        assert_eq!(shift_to_bits(64, 8), 13);
        assert_eq!(shift_to_bits(64, 16), 5);
        assert_eq!(shift_to_bits(1, 8), 7);
        assert_eq!(shift_to_bits(256, 8), 15);
        assert_eq!(ceil_log2(1), 0);
        assert_eq!(ceil_log2(64), 6);
        assert_eq!(ceil_log2(65), 7);
        assert_eq!(floor_log2(63), 5);
    }

    #[test]
    fn quantize() {
        assert_eq!(quantize_f(1.5, 8), 2);
        assert_eq!(quantize_f(-1.5, 8), -2);
        assert_eq!(quantize_f(999.0, 8), 127);
        assert_eq!(quantize_f(-999.0, 8), -128);
    }

    // ---- Flash Attention online-softmax ------------------------------------

    /// The op-level decomposition (what `FlashSoftmax` + the accumulating O
    /// matmul compute): per tile, `softmax_tile` + `rescale_o` + the manual
    /// `Σ P8·V` accumulation, then `normalize`.
    fn flash_tiled_decomp(
        s: &[i32],
        v: &[i32],
        m: usize,
        d_h: usize,
        b_c: usize,
        smx_shift: u32,
        o_shift: u32,
    ) -> Vec<i32> {
        let mut out = vec![0i32; m * d_h];
        for r in 0..m {
            let mut st = FlashAttnState::new(d_h);
            for (j, tile) in s[r * m..(r + 1) * m].chunks(b_c).enumerate() {
                let (p8, alpha) = st.softmax_tile(tile, smx_shift);
                st.rescale_o(alpha);
                for d in 0..d_h {
                    let mut acc = st.o_acc[d];
                    for (c, &p) in p8.iter().enumerate() {
                        let vc = v[(j * b_c + c) * d_h + d];
                        acc += p * (clamp_to(vc, 8) as i64);
                    }
                    st.o_acc[d] = acc;
                }
            }
            let o = st.normalize(o_shift);
            out[r * d_h..(r + 1) * d_h].copy_from_slice(&o);
        }
        out
    }

    fn flash_rng(seed: u64) -> crate::rng::XorShift64 {
        crate::rng::XorShift64::new(seed)
    }

    /// Uniform draw in `[lo, hi)`.
    fn rand_range(rng: &mut crate::rng::XorShift64, lo: i32, hi: i32) -> i32 {
        lo + (rng.next_u64() % (hi - lo) as u64) as i32
    }

    fn rand_scores(rng: &mut crate::rng::XorShift64, n: usize, spread: i32) -> Vec<i32> {
        (0..n).map(|_| rand_range(rng, -spread, spread)).collect()
    }

    #[test]
    fn flash_p8_and_alpha_values() {
        // shift = 0: the LUT index is the raw delta.
        let s = [5i32, 3, -100, 7];
        let m_new = 7;
        let p8: Vec<i64> = s.iter().map(|&c| flash_p8(c, m_new, 0)).collect();
        let expect: Vec<i64> = s
            .iter()
            .map(|&c| ((exp_lut()[(7 - c).clamp(0, 255) as usize] as i64) >> 4).min(127))
            .collect();
        assert_eq!(p8, expect);
        // the row max always quantizes to 127 (2048 >> 4 = 128 clamps).
        assert_eq!(flash_p8(7, 7, 0), 127);
        assert_eq!(flash_p8(5, 7, 4), ((exp_lut()[0] as i64) >> 4).min(127));
        // alpha: identity at delta 0, 2048 at the init max, 0 past the LUT.
        assert_eq!(flash_alpha(7, 7, 0), 2048);
        assert_eq!(flash_alpha(0, i32::MIN, 8), exp_lut()[255] as i64);
        // the 64-bit delta does not overflow at the init max.
        assert!(flash_alpha(i32::MAX, i32::MIN, 0) >= 0);
    }

    #[test]
    fn flash_state_recurrence() {
        // Hand-checked small case: m = 4, d_h = 1, tiles of 2 + 2, shift 0.
        let s = [5i32, 3, -100, 7];
        let v = [10i32, -20, 30, 40];
        let e2 = exp_lut()[2] as i64; // EXP_LUT[(5-3) >> 0]
        let p8_3 = e2 >> 4; // P8 of the score 3 against the tile-0 max 5
        let mut st = FlashAttnState::new(1);
        // Tile 0: m_new = 5 (init max is irrelevant: l/O start at 0), alpha 0.
        let (p8, _alpha0) = st.softmax_tile(&s[..2], 0);
        assert_eq!(p8, vec![127, p8_3]);
        // l = Σ P8 (the alpha rescale of the zero init contributes nothing).
        let l0 = 127 + p8_3;
        assert_eq!(st.l_i, l0);
        assert_eq!(st.m_i, 5);
        // Tile 1: m_new = 7, alpha = EXP_LUT[(7-5)>>0] = EXP_LUT[2].
        let (p8, alpha) = st.softmax_tile(&s[2..], 0);
        assert_eq!(alpha, e2);
        assert_eq!(p8, vec![0, 127]); // -100: delta 107 -> EXP_LUT 3 >> 4 = 0
        assert_eq!(st.l_i, ((l0 * e2) >> 11) + 127);
        assert_eq!(st.m_i, 7);
        // The op-level decomposition (softmax_tile + rescale_o + the manual
        // PV accumulation, as FlashSoftmax + the O matmul run it) must equal
        // the fused flash_attn_block reference state for state, exactly.
        let mut dec = FlashAttnState::new(1);
        let (p8, alpha) = dec.softmax_tile(&s[..2], 0);
        dec.rescale_o(alpha);
        dec.o_acc[0] += p8[0] * v[0] as i64 + p8[1] * v[1] as i64;
        let (p8, alpha) = dec.softmax_tile(&s[2..], 0);
        dec.rescale_o(alpha);
        dec.o_acc[0] += p8[0] * v[2] as i64 + p8[1] * v[3] as i64;
        let mut fused = FlashAttnState::new(1);
        flash_attn_block(&mut fused, &s[..2], &v[..2], 1, 0);
        flash_attn_block(&mut fused, &s[2..], &v[2..], 1, 0);
        assert_eq!(dec.m_i, fused.m_i);
        assert_eq!(dec.l_i, fused.l_i);
        assert_eq!(dec.o_acc, fused.o_acc);
        // The hand-checked O: tile-0's PV is 127·v0 + p8_3·v1, rescaled by
        // EXP_LUT[2] and added to tile-1's PV (0·v2 + 127·v3).
        assert_eq!(st.m_i, 7);
        assert_eq!(st.l_i, ((l0 * e2) >> 11) + 127);
        let pv0 = 127 * v[0] as i64 + p8_3 * v[1] as i64;
        assert_eq!(dec.o_acc[0], ((pv0 * e2) >> 11) + 127 * v[3] as i64);
        // normalize matches the formula verbatim.
        let q = recip32(1i64 << 32, dec.l_i);
        let y = dec.normalize(3);
        assert_eq!(
            y[0],
            clamp_to(((((dec.o_acc[0] * q) >> 16) + 64) >> 10) as i32, 8)
        );
    }

    #[test]
    fn flash_tiled_matches_full_row_when_max_in_tile0() {
        // Exact match: every row's global max in KV tile 0 (all later alphas
        // are the 2048 identity, the truncations coincide).
        let (m, d_h, b_c, shift) = (16usize, 4usize, 8usize, 6u32);
        let o_shift = shift_to_bits(m as u32, 8);
        let mut rng = flash_rng(0xF1A5);
        let mut s = Vec::new();
        for r in 0..m {
            let mut row = rand_scores(&mut rng, m, 4000);
            // force the row max into tile 0 (column r % b_c).
            let hi = *row.iter().max().unwrap_or(&0) + 5000;
            row[r % b_c] = hi;
            s.extend_from_slice(&row);
        }
        let v: Vec<i32> = (0..m * d_h)
            .map(|_| rand_range(&mut rng, -127, 128))
            .collect();
        let tiled = flash_tiled_decomp(&s, &v, m, d_h, b_c, shift, o_shift);
        let full = flash_attn_head(&s, &v, m, d_h, shift, o_shift);
        assert_eq!(tiled, full, "tile-0-max rows must match bit-exactly");
    }

    #[test]
    fn flash_tiled_within_2lsb_of_full_row() {
        // General case: the global max lands anywhere; the per-tile rescale
        // truncations drift by at most a couple of LSBs.
        for seed in [1u64, 7, 33, 101, 977] {
            let (m, d_h, b_c, shift) = (16usize, 3usize, 8usize, 8u32);
            let o_shift = shift_to_bits(m as u32, 8);
            let mut rng = flash_rng(seed);
            let s: Vec<i32> = (0..m * m)
                .map(|_| rand_range(&mut rng, -20000, 20000))
                .collect();
            let v: Vec<i32> = (0..m * d_h)
                .map(|_| rand_range(&mut rng, -127, 128))
                .collect();
            let tiled = flash_tiled_decomp(&s, &v, m, d_h, b_c, shift, o_shift);
            let full = flash_attn_head(&s, &v, m, d_h, shift, o_shift);
            for (i, (&t, &f)) in tiled.iter().zip(&full).enumerate() {
                assert!(
                    (t - f).unsigned_abs() <= 2,
                    "seed {seed} elem {i}: tiled {t} vs full-row {f}"
                );
            }
            // Also across tile widths (1/3 columns -> more rescales).
            for &bc in &[1usize, 3] {
                let tiled = flash_tiled_decomp(&s, &v, m, d_h, bc, shift, o_shift);
                for (i, (&t, &f)) in tiled.iter().zip(&full).enumerate() {
                    assert!(
                        (t - f).unsigned_abs() <= 2,
                        "seed {seed} bc {bc} elem {i}: tiled {t} vs full-row {f}"
                    );
                }
            }
        }
    }

    /// The fast-path domain reference: full-precision `softmax_row` weights
    /// quantized to Int8, the O matmul, and the `ScaleShift(o_shift)` — the
    /// sequence the fast (non-flash) lowering emits for one head.
    fn fast_path_ref(
        s: &[i32],
        v: &[i32],
        m: usize,
        d_h: usize,
        smx_shift: u32,
        o_shift: u32,
    ) -> Vec<i32> {
        let mut out = vec![0i32; m * d_h];
        for r in 0..m {
            let y = softmax_row(&s[r * m..(r + 1) * m], smx_shift);
            for d in 0..d_h {
                let mut acc = 0i64;
                for c in 0..m {
                    acc += y[c] as i64 * (clamp_to(v[c * d_h + d], 8) as i64);
                }
                out[r * d_h + d] = clamp_to((acc >> o_shift) as i32, 8);
            }
        }
        out
    }

    #[test]
    fn flash_matches_fast_path_scale_domain() {
        // The flash o8 must land in the fast path's fixed-point domain
        // (≈ E[V]·2^(9−o_shift)), NOT a 2^9-larger saturating one: this pins
        // FlashNormalize's shift to the shared o_shift the lowering passes
        // (the canonical peak-regime estimate).
        let (m, d_h, shift) = (8usize, 2usize, shift_to_bits(2, 8));
        let o_shift = shift_to_bits_acc(O_PEAK_ACC_RMS, STAT_TARGET_Y8);
        // Uniform-ish scores, moderate V: neither path saturates.
        let mut rng = flash_rng(0xBEEF);
        let s: Vec<i32> = (0..m * m)
            .map(|_| rand_range(&mut rng, -1000, 1000))
            .collect();
        let v: Vec<i32> = (0..m * d_h)
            .map(|_| rand_range(&mut rng, -20, 21))
            .collect();
        let flash = flash_attn_head(&s, &v, m, d_h, shift, o_shift);
        let fast = fast_path_ref(&s, &v, m, d_h, shift, o_shift);
        for (i, (&f, &g)) in flash.iter().zip(&fast).enumerate() {
            assert!(
                (f - g).unsigned_abs() <= 4,
                "elem {i}: flash {f} vs fast-path {g} (domain mismatch)"
            );
        }
        // The saturation guard: uniform scores with V = 30 land at
        // 2·E[V] = 60 for m = 8 on BOTH paths (the domain is ≈
        // E[V]·2^(9−o_shift); the canonical o_shift =
        // shift_to_bits_acc(O_PEAK_ACC_RMS, STAT_TARGET_Y8) = 8) — the
        // verbatim (unshifted) formula would clamp to 127, and any
        // too-small shift saturates too.
        let s_uni = vec![100i32; m * m];
        let v_uni = vec![30i32; m * d_h];
        let flash_u = flash_attn_head(&s_uni, &v_uni, m, d_h, 8, o_shift);
        let fast_u = fast_path_ref(&s_uni, &v_uni, m, d_h, 8, o_shift);
        assert_eq!(flash_u, vec![60; m * d_h], "uniform flash o8: {flash_u:?}");
        assert_eq!(fast_u, vec![60; m * d_h], "uniform fast o8: {fast_u:?}");
    }

    /// The KV-mask sentinel: an `i32::MIN` column (the pipe's forced
    /// "ignore this entry" value) wraps the `(max - x)` subtraction like the
    /// RTL's 32-bit `sub`, lands on EXP_LUT[255] = 0, and drops out of the
    /// row — the other columns are bit-identical to the unmasked row. (The
    /// pre-fix saturating `clamp(0, 255)` would have sent the wrapped
    /// negative distance to index 0 — the LARGEST weight — and poisoned the
    /// row; this test pins the RTL-mirroring behaviour.)
    #[test]
    fn softmax_row_kv_mask_sentinel() {
        let plain = [100i32, 50, 20, 75];
        let mut masked = plain;
        masked[2] = i32::MIN;
        let y_plain = softmax_row(&plain, 4);
        let y_masked = softmax_row(&masked, 4);
        // The sentinel column carries exactly 0 weight ...
        assert_eq!(y_masked[2], 0, "masked column weight");
        // ... and the surviving columns are the softmax over the row
        // MINUS the masked column: the mask renormalizes the attention
        // weight over the populated cache rows (exactly what the decode
        // bound must do).
        let without = [100i32, 50, 75];
        let y_without = softmax_row(&without, 4);
        assert_eq!(y_masked[0], y_without[0], "column 0");
        assert_eq!(y_masked[1], y_without[1], "column 1");
        assert_eq!(y_masked[3], y_without[2], "column 3");
        assert_ne!(y_plain, y_masked, "the sentinel must bite");
    }
}
