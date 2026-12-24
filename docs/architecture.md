# SDAC Architecture

SDAC (Spatial Dataflow Architecture Compiler) is a workload-and-PDK-driven AI-accelerator ASIC generator and
cycle-accurate simulator. Inputs:

1. **Model Topology Graph** — `model.toml` (JSON-compatible IR): layers
   (`MatMul`, `FusedAttention`, `RmsNorm`, `L2Norm`, `SwiGLU`, `Softmax`) with exact
   `(M, N, K)` shapes and `Int8` / `Int4` / `Ternary {-1,0,+1}` precisions.
2. **Silicon & PDK Constraints** — `tech.toml`: `max_die_area_mm2`,
   `target_freq_mhz`, `offchip_bw_gbps`, and cell/SRAM area & energy parameters
   for standard cells, INT8/INT4 MACs, multiplierless ternary PEs, and SRAM.

Outputs: a resolved `HwConfig` (DSE result), synthesizable SystemVerilog RTL,
a cycle-accurate Rust simulator *of the same hardware DAG*, a static tiled
microcode schedule, and end-to-end bit-exact + cycle-accurate verification.

---

## 1. Workspace layout

```
sdac/
├── Cargo.toml                  # virtual workspace (resolver = "2")
├── AGENTS.md                   # build/test/clippy/verilator commands
├── tech.toml                   # default PDK (sky130-small, 4.0 mm² budget)
├── docs/architecture.md        # this file
├── crates/
│   ├── sdac-ir/                # IR types + fixed-point spec + microcode encoding
│   ├── sdac-hdl/               # hardware DAG + emit_sv + CycleSim
│   ├── sdac-arch/              # builds the concrete NPU DAG from HwConfig
│   ├── sdac-compiler/          # lowering, tiler, microcode scheduler, golden model
│   ├── sdac-dse/               # roofline + area-budget DSE, JSON/MD reports
│   └── sdac-cli/               # `sdac` binary (dse / gen / sim)
├── model_transformer_block.toml     # m=32, d=64  (Int8 + Ternary graphs)
├── model_transformer_medium.toml    # m=256, d=512, 4 layers (Int8 + Ternary)
├── model_llama_block.toml           # m=32, d=64, GQA + partial RoPE + SwiGLU
├── model_bitnet_block.toml          # m=32, d=64, ternary + squared-ReLU FFN
└── model_qwen38_hybrid_block.toml   # m=32, d=64, GQA + RoPE + GatedDeltaNet
```

Dependency order (strict):

```
sdac-ir  <-  sdac-hdl  <-  sdac-arch  <-  sdac-cli
   ^                           ^
   |                           |
   +---- sdac-compiler ----+   +---- sdac-dse ----+
```

- `sdac-ir` is dependency-free (serde only). It owns the *shared semantics*:
  model/tech/config types, the fixed-point spec (`fp`), the microcode word
  encoding (`microcode`), and the seeded RNG (`rng`).
- `sdac-hdl` is generic (no sdac deps): a small hardware-DAG kernel with two
  backends — SystemVerilog emission and a cycle-accurate Rust simulator.
- `sdac-arch` instantiates the NPU microarchitecture into a `sdac-hdl` DAG from
  an `HwConfig`.
- `sdac-compiler` lowers `ModelGraph` -> `Program` (typed primitive ops), tiles
  it to `HwConfig`, schedules `MicroOp`s, and hosts the golden reference.
- `sdac-dse` sweeps configurations against the `TechSpec` budget.
- `sdac-cli` wires it together.

---

## 2. `sdac-ir` — shared semantics

### 2.1 Types (serde, TOML + JSON)

```rust
pub enum Precision { Int8, Int4, Ternary }
// weight_bits (the canonical *packed* width): Int8 -> 8, Int4 -> 4,
// Ternary -> 2. Weights are stored bit-packed off-chip and in the W
// banks: Int4 = 2 weights/byte (sign-extended nibbles), Ternary =
// 4 trits/byte with codes 0b00 = 0, 0b01 = +1, 0b11 = -1 (0b10 is never
// produced; the PE's `b != 0 && b != 1 -> -a` rule decodes it to -1 like
// any non-0/1 code). Ternary is multiplierless in silicon: add/sub/skip
// on the activation.

pub enum LayerSpec {
    MatMul { m: u32, n: u32, k: u32, weight: Precision, act: Precision },
    // Self-attention block: d = d_model, heads, d_head = d/heads.
    // `kv_heads` (default `heads`) enables GQA: K/V are projected to
    // `kv_heads` groups, head h attends group h / (heads / kv_heads).
    // `rope_dim` (default `d_head`) applies RoPE to Q and K per head right
    // before QK^T (even, <= d_head; partial RoPE leaves trailing dims).
    // m beyond min(pe_rows, pe_cols) rides the Flash Attention tiling
    // (doc §2.2/§5.1): the m x m S/P matrices are never materialized.
    FusedAttention {
        m: u32, d: u32, heads: u32, weight: Precision, act: Precision,
        kv_heads: Option<u32>, rope_dim: Option<u32>,
    },
    // Gated DeltaNet (d_head = d/heads): per head, q/k/v projections, a
    // per-step recurrence over the m steps on a d_head x d_head Int8 state
    // S (the Gated Delta Rule), then an output projection (doc §5.1).
    GatedDeltaNet { m: u32, d: u32, heads: u32, weight: Precision, act: Precision },
    RmsNorm { m: u32, n: u32 },
    // Weighted row-wise RMS normalization (in: m x n, out: m x n, Int8
    // domain): h = rmsnorm(x) followed by the learned per-channel scale
    // h_i *= w_i (the reference engines' `*_norm.weight`). Lowers to the
    // RmsNorm vec op plus a Conv1D(K=1) vec op carrying the 1 x n Int8
    // weight — a per-column activation multiply, so the weight is applied to
    // the activations and any sub-8-bit weight precision elsewhere is kept
    // intact. `weight` must be Int8 (the Conv1D weight path stages raw Int8
    // bytes); it is a vec-consumed operand, never the PE-array precision.
    RmsNormW { m: u32, n: u32, weight: Precision },
    // Row-wise L2 normalization (in: m x n, out: m x n, Int8 domain):
    // each row scaled to unit L2 length (the coarse Int8 image of x / ||x||).
    L2Norm { m: u32, n: u32 },
    SwiGLU { m: u32, n: u32, weight: Precision, act: Precision }, // in: m x 2n, out: m x n
    Softmax { m: u32, n: u32 },
    // Squared-ReLU FFN (BitNet-style): H = relu2(X·W_up) (k x n weights),
    // Y = H·W_down (n x k); in: m x k, out: m x k (residual-friendly).
    Relu2FFN { m: u32, n: u32, k: u32, weight: Precision, act: Precision },
    // Gated feed-forward (the reference engines' SiLU FFN):
    // h = silu(X·W_gate) ⊙ (X·W_up) with W_gate/W_up (d x ffn), then
    // Y = h·W_down with W_down (ffn x d); in: m x d, out: m x d
    // (residual-friendly), ffn independent of d. With sub_norm the hidden
    // is normalized between the gate product and the down projection
    // (h = rmsnorm(h) ⊙ w_sub, the reference ffn_sub_norm — a 1 x ffn
    // raw-Int8 Conv1D(K=1) operand, vec-consumed, never the array
    // precision).
    BitNetFFN { m: u32, d: u32, ffn: u32, weight: Precision, act: Precision, sub_norm: bool },
    // Standalone RoPE over the m x d activation (`d_head = d / heads`):
    // each head's pairs (2i, 2i+1) with 2i < rope_dim rotate at position
    // row + pos_offset.
    RoPE { m: u32, d: u32, heads: u32, rope_dim: u32, pos_offset: u32 },
    // Residual skip (shape-preserving; slots validated in
    // `ModelGraph::validate` against the running (m, n)): save the current
    // activation / add a saved one in place (`cur = clamp8(cur + saved)`).
    ResidualSave { slot: u32 },
    ResidualAdd { slot: u32 },
}

pub struct ModelGraph {
    pub name: String, pub seed: u64, pub layers: Vec<LayerSpec>,
    // Maximum context window: the total token positions the KV caches are
    // provisioned for (the fixed decode attention width and the KV-cache row
    // count). `None` = single-pass compilation (`lower`); `Some` = cached
    // prefill/decode compilation (`lower_cached`, doc §5.1). Sizes the
    // FusedAttention KV caches only — a GatedDeltaNet state is a fixed
    // (d_head, d_head) matrix independent of the sequence length. Defaults to
    // `None` so pre-existing model files (which omit it) parse unchanged;
    // `validate` requires max_seq_len >= the model's token rows m (the prefill
    // must fit the context window).
    pub max_seq_len: Option<u32>,
    // The RoPE base (theta_i = base^(-2i/d_head) per head pair; the FREQ ROM
    // the vector pipe reads is built from it, doc §2.2). GGUF models carry
    // it in `rope.freq_base` (BitNet b1.58 uses 500000); model files may set
    // `rope_freq_base`. Defaults to 10000 (the Llama convention) so
    // pre-existing model files parse unchanged; `validate` requires a finite
    // base >= 1.0 (the bound that keeps every fixed-point frequency inside
    // the 34-bit FREQ ROM). The lowering enforces that the config carries
    // the same base (the golden rotates at the program's base, the pipe at
    // the config's — they must agree for golden == RTL).
    pub rope_freq_base: f64,
}
// A model file is { "meta": {...}, "models": [ModelGraph, ...] }; TOML uses
// [[model]] arrays. `act` precisions other than Int8 are rejected at load time
// (MVP: activations are always Int8; Ternary/Int4 apply to weights).

pub struct TechSpec {
    pub name: String,
    pub max_die_area_mm2: f64,
    pub target_freq_mhz: f64,
    pub offchip_bw_gbps: f64,        // GB/s off-chip
    pub pe_area_um2: f64,            // Int8 MAC PE
    pub pe_area_int4_um2: f64,
    pub pe_area_ternary_um2: f64,    // add/sub/skip PE (no multiplier)
    pub pe_energy_pj: f64,           // energy per MAC, Int8
    pub pe_energy_int4_pj: f64,
    pub pe_energy_ternary_pj: f64,
    pub sram_area_per_kib_um2: f64,
    pub sram_access_energy_pj: f64,  // per 32-bit access (read or write)
    pub std_cell_area_um2: f64,      // NAND2-equivalent cell (vec lane / FIFO area)
    pub offchip_byte_energy_pj: f64,
    pub routing_utilization: f64,    // 0..1, area / utilization = die area
    pub spare_overhead_factor: f64,  // extra area fraction for spare PEs/SRAM rows
}

pub struct HwConfig {
    pub model: String, pub tech: String,
    pub pe_rows: u32, pub pe_cols: u32,
    pub precision: Precision,
    pub weight_sram_kb: u32, pub act_sram_kb: u32, pub acc_sram_kb: u32,
    pub dma_bus_bits: u32,           // 32 | 64 | 128 | 256 | 512
    pub vector_lanes: u32,
    pub fifo_depth: u32,             // power of two
    pub spare_pe_cols: u32,
    pub spare_sram_rows: u32,
    // The RoPE base the FREQ ROM is built at (the model's rope_freq_base —
    // the design copies it from the graph; the lowering enforces the pair,
    // doc §2.2). Defaults to 10000 so pre-existing configs parse unchanged.
    pub rope_freq_base: f64,
    // DSE result (filled by the solver, serialized alongside):
    pub dse: DseSummary,             // total_cycles, area_mm2, tops, tops_per_w
}

// Partial DSE constraints (doc §6): each Some field pins one candidate
// parameter; None leaves it free.
pub struct HwConstraints {
    pub pe_rows: Option<u32>, pub pe_cols: Option<u32>,
    pub weight_sram_kb: Option<u32>, pub act_sram_kb: Option<u32>,
    pub acc_sram_kb: Option<u32>, pub dma_bus_bits: Option<u32>,
    pub spare_sram_rows: Option<u32>,  // overrides the derived default
}
```

Derived hardware geometry (single source of truth, `HwConfig` methods):

```
w_slice_depth = weight_sram_kb * 1024 * 8 / (pe_cols * weight_bits)   // max k-tile
a_slice_depth = act_sram_kb    * 1024 * 8 / (pe_rows * 8)
c_slice_depth = acc_sram_kb    * 1024 * 8 / (pe_cols * 32)
```

SRAM banks are **slice-organized** (one 1R/1W SRAM per slice), so the total
area is exactly `slices * depth * width * sram_bit_area` with
`sram_bit_area = sram_area_per_kib_um2 / 8192`.

### 2.2 Fixed-point spec — `ir::fp`

Data domains:

| domain   | width | where                                   |
|----------|-------|-----------------------------------------|
| Int8     | 8 s   | activations, weights (Int8 mode)        |
| Int4     | 4 s   | weights (Int4 mode)                     |
| Ternary  | {-1,0,+1} | weights (Ternary mode)           |
| Int32 acc| 32 s  | systolic accumulators, matmul outputs   |
| vec32    | 32 s  | vector-pipe lane data                   |

All vector post-processing operates on the **Int32 acc domain** and emits
**Int8** (the activation domain), so the PE array is precision-uniform.
Quantization of a raw value `v` to `b` signed bits:
`q = clamp(round(v), -(2^(b-1)), 2^(b-1)-1)`.

**Packed weight storage.** Sub-byte weights are stored bit-packed both
off-chip and in the W banks, at their canonical `weight_bits` width
(Int8 = 8, Int4 = 4, Ternary = 2). The layout (canonical little-endian,
`ir::model::pack_weights` / `unpack_weights`) is row-major: within each
row the element of column `j` sits at bits `[j * weight_bits,
(j+1) * weight_bits)` (for Int4 the low nibble holds the lower column;
for Ternary the low crumb), and the trailing sub-byte padding of a
ragged row (`cols % 2` for Int4, `cols % 4` for Ternary) is
zero-filled. A packed row of `cols` elements is
`packed_row_bytes = ceil(cols * weight_bits / 8)` bytes. The W bank
stores one slice per column at exactly `weight_bits` (a Ternary array
therefore has 4x the slice depth of the same SRAM budget at Int8); the
DMA unpacker sign-extends each sub-byte source element to the array's
weight width, so a mixed-precision model (Int8 array + Int4/Ternary
layers) keeps the 2x/4x DMA bandwidth savings — the element code written
to the slice is the packed code itself (0xFF -> 0b11 for Ternary, a
nibble -> Int4).

LUTs (built at runtime by `ir::fp::build_*`; the golden and the SV emitter call
the *same* Rust functions, so constants agree bit-for-bit; the emitter inlines
them as `logic [w-1:0] LUT [0:N-1] = '{...}`):

```
SILU_LUT[i], i in 0..1024:  round(32768 * sigmoid(i/16 - 32))
EXP_LUT[i],  i in 0..256:   round(2048  * exp(-i/16))
ROPE_SIN_LUT[a], a in 0..1024: round(16384 * sin(2*pi*a/1024))   (i16, Q1.14)
ROPE_FREQ_ROM[(log2(d_h/2)) << 6 | i], i in 0..64, d_h in {2..128}:
    round((1024 / 2*pi) * base^(-2i/d_h) * 2^26)   (u34; pair freq F_i)
```

The RoPE ROMs: `ROPE_SIN_LUT` is the Q1.14 sine over the 1024-step
full-circle index space (the cosine is the same ROM at `(a + 256) mod
1024`). `ROPE_FREQ_ROM` precomputes each head-pair's fixed-point frequency
`F_i` for every head-dimension class `d_h` (the uop's `k_t` field selects
the class `log2(d_h/2)`); entries past a class's `d_h/2` pairs are zero,
and block 7 (`d_h = 256`, unsupported) is reserved. The base is a
**per-model parameter**: the model's `rope_freq_base` (GGUF
`rope.freq_base`; BitNet b1.58 uses 500000, the default 10000 is the
Llama convention) — the design copies it into every candidate config and
`build_core` bakes the ROM at it, while the golden rotates at the same
base through the program (the lowering enforces the pair). `base >= 1.0`
keeps every `F_i <= F_0` (pair 0, `theta_0 = 1`, is base-invariant) — the
bound that fits the 34-bit entries; the SIN LUT itself is base-independent.

Operations (exact integer semantics; the golden implements these verbatim in
Rust and the vector pipe implements the same algorithms in RTL):

- **ScaleShift** (in: Int32, out: Int8 or Int16):
  `y = clamp((x >> shift) + add)` (arithmetic shift; shift in 0..31).
- **SiLU** (in: accumulator word, out: Int16; Q10.2, i.e. `x16` represents
  `x/1024`; parameter `a` — the signed input rescale exponent, two's
  complement in −31..=+8, carried on the uop's `scale_u` slot): the input
  word is first rescaled into the Int16 domain — pre-clamped to the signed
  23-bit range (`xs = clamp_to(x, 23)`), then shifted by the exponent
  (`a >= 0`: `xs << a`; `a < 0`: `xs >> -a`, arithmetic) and clamped to 16
  bits (`x' = clamp16(xs)`) — and the LUT math runs on `x'`:
  `idx = clamp((x' + 32768) >> 6, 0, 1023)`
  `y = clamp16((x' * SILU_LUT[idx] + (1<<14)) >> 15)`
  The 23-bit pre-clamp bounds the shifted product below 2^30 (the lane's
  32-bit datapath) while staying invisible to the stricter 16-bit clamp, so
  `a = 0` — every op but the FFN-gate SiLU — is bit-identical to the plain
  SiLU of the input word (`ir::fp::silu16_scaled`).
- **RmsNorm** (in: Int8, out: Int8), per row of `n`:
  `ss = max(Σ x_i², n)`  (64-bit)
  `r  = isqrt(n * 2^40 / ss)`  (≤ 2^20)
  `y_i = clamp8((x_i * r) >> 20)`
- **L2Norm** (in: Int8, out: Int8, in place on C), per row of `n`:
  `ss = max(Σ x_i², 1)`  (64-bit)
  `r  = isqrt(2^40 / ss)`  (≤ 2^20)
  `y_i = clamp8((x_i * r) >> 20)`

  The scale is `1/||x||` (no `n` average, unlike RmsNorm): the row maps to
  unit L2 length in exact math, so `x_i/||x||` lies in (-1, 1) for every
  element of a row with more than one nonzero element and the arithmetic
  (toward -∞) shift gives the coarse Int8 unit-vector image — 0 for the
  positive fractions, -1 for the negative ones (±1 only for a row dominated
  by a single power-of-two spike, where `a · floor(2^20/a) == 2^20`). The
  `ss` floor is 1 (not `n`): a zero row keeps `r = 2^20` and stays zero.
- **Softmax** (in: Int32, out: Int8), per row of `n`, parameter `shift`:
  `mx  = max x_i`
  `e_i = EXP_LUT[ min((mx - x_i) >> shift, 255) ]`   (u32)
  `se  = Σ e_i`
  `q   = (2^32 + se/2) / se`                          (integer reciprocal, rounded)
  `p16_i = (e_i * q) >> 16`
  `y_i = clamp8((p16_i + 64) >> 7)`
- **FlashSoftmax / FlashNormalize** (the Flash Attention online-softmax
  recurrence, `ir::fp::flash_*` is the shared spec; lowering doc §5.1): the
  m×m score/probability matrices are never materialized — each query row
  carries the running state `(m_i, l_i)` (`i32::MIN`/0 at init) across the
  KV tiles, in a `pe_rows`-entry register file in the vector pipe (doc
  §4.3). Per KV tile of scores `s` (Int32) with the running max update
  `m_new = max(m_i, max s)`:

  `alpha = EXP_LUT[ clamp((m_new − m_i) >> smx_shift, 0, 255) ]`
  `P8[c] = min(EXP_LUT[ clamp((m_new − s[c]) >> smx_shift, 0, 255)] >> 4, 127)`
  `l_i   = ((l_i · alpha) >> 11) + Σ_c P8[c]`   (`EXP_LUT[0] = 2^11`)
  `O_acc = ((O_acc · alpha) >> 11) + Σ_c P8[c] · V[c]`   (the O matmul accumulates on top)

  The first tile's `m_i − max s` wraps 32 bits and clamps to
  `EXP_LUT[255] = 0` exactly like the golden's 64-bit delta — `alpha = 0`
  zeroes the untouched accumulators. `P8` is the Int8 array-operand
  encoding of the block weights (the row max always quantizes to 127), and
  `l_i` accumulates the *same* values the matmul consumes, so the 2^7
  quantization scale cancels in the normalization
  (`FlashNormalize`, one query row):

  `q = recip32(2^32, l_i)`
  `y = clamp8(((O_acc · q) >> 16 + 64) >> (7 + o_shift))`

  with `o_shift` — the fast path's O `ScaleShift` shift, the depth-
  independent peak-regime estimate `shift_to_bits_acc(O_PEAK_ACC_RMS,
  STAT_TARGET_Y8)` (§2.2's attention calibration: the row-max P8 = 127
  clamp ceiling times the qkv-calibrated V8 rms; decode's `k = max_seq`
  O matmul shares it, so every attention form — fast path, flash, decode
  — lands in the same fixed-point domain; a tile-sized shift would
  mis-scale it — `flash_matches_fast_path_scale_domain` pins the domain
  match). Widths:
  `l_i ≤ m·127`, `|O_acc| ≤ m·127²`, the 64-bit products
  `O_acc·alpha ≤ 2^35` and `O_acc·q ≤ 2^56` never overflow (the RTL
  mirrors the same 64-bit math on the widened lanes).
- **SwiGLU** (in1: Int16 silued gate, in2: Int8 up, out: Int8):
  `y = clamp8((in1 * in2 + (1<<14)) >> 15)`
- **Extend** (in: Int8, out: Int32): `y = sext(x)` — sign-extension only,
  no math.
- **Transpose** (in: Int32 m×n, out: Int32 n×m): exact, no rounding.
- **Relu2** (in: Int8, out: Int8, in place on C; parameter `shift`):
  squared ReLU — `y = 0` for `x <= 0`, else
  `clamp8(((x*x) + (1 << (shift-1))) >> shift)` (round-half-up on the
  truncating shift; `shift == 0` is a plain clamp of `x*x`).
- **Add** (in1, in2: Int8, out: Int8, in place on the destination):
  element-wise residual add `y = clamp8(in1 + in2)` (Int8-clamped inputs,
  clamped output).
- **Sub** (in1, in2: Int8, out: Int8, in place on the destination):
  element-wise residual subtract `y = clamp8(in1 − in2)` — the `add8`
  mirror (the GDN state-update correction `S ← S − err·kᵀ`, `err = pred − v`).
- **Scale** (in: Int8, out: Int8, in place on the destination; parameter `u`,
  unsigned 8-bit, carried on the uop's `scale_u` slot):
  `y = clamp8(x · u >> 7)` with the arithmetic (toward −∞) shift, so the
  value is `x · u/128` in [−2·128, 2·128) before the Int8 clamp. `x` is
  clamped to the Int8 domain first, like every other C-read op; `u == 128`
  is the identity, `u == 0` zeros the region. The RTL lane mirrors this
  exactly: `clamp8(ashr(sext(x8) · zext(u), 7))`.
- **Conv1D** (in: Int8 `m×n` region + Int8 `K×n` weight region, out: Int8
  `m×n`, in place on the destination; parameter `K = shift` ∈ 1..=4):
  depthwise causal 1-D convolution over the m (row) axis,
  `y[m][c] = clamp8(Σ_{j<K} w[j][c] · x[m−j][c])` with the input zero-padded
  below row 0 (rows `m−j < 0` contribute 0). Each column is independent;
  `w` is the `K×n` weight region (row-major). All values are clamped to the
  Int8 domain first; `|acc| ≤ 4·127² < 2^31`. In place is legal for every
  `K` (each row's C read latches before the previous row's C write). `K = 1`
  degenerates to a per-channel activation scale `y[m][c] = clamp8(w[0][c] ·
  x[m][c])` — what the `RmsNormW` layer uses to apply its learned norm
  weight.
- **RoPE** (in: Int8, out: Int8, in place on A; parameters the head pair
  frequency class, `rope_dim`, and position `pos`): rotate each adjacent
  pair (2i, 2i+1) with `2i < rope_dim` of the `head_dim`-wide row by the
  position angle of intra-head pair `i`, leave `rope_dim` and above
  unchanged. `a_i = ((pos * F_i) >> 26) & 1023`, `s = SIN[a_i]`,
  `c = SIN[(a_i + 256) & 1023]` (Q1.14):
  - even 2i:    `y0 = clamp8(((x0*c - x1*s) + 8192) >> 14)`
  - odd  2i+1:  `y1 = clamp8(((x1*c + x0*s) + 8192) >> 14)`

  `pos` is 16-bit (`row + pos_offset mod 2^16` in the golden). The lane
  computes `xj*c ± partner*s`: even lanes subtract the (j+1) partner, odd
  lanes add the (j-1) partner.

`isqrt(n)` — restoring bit-by-bit, 32 iterations (the RTL FSM mirrors it
cycle-for-cycle):

```
x = 0; bit = 1 << 62
while bit != 0:
    t = x + bit
    if n >= t: n -= t; x = (x >> 1) + bit
    else:      x >>= 1
    bit >>= 2
return x
```

`recip32(num, den) = (num + den/2) / den` with `num = 2^32` (rounding); its
RTL counterpart is the Softmax's 33-bit restoring division
(`VEC_SMX_DIV_STEPS = 33` cycles, quotient `q ≤ 2^32`). RmsNorm's larger
dividend `n·2^40 / max(ss, n)` and L2Norm's `2^40 / max(ss, 1)` use the
wider 54-bit divider (`VEC_DIV_STEPS = 54`, doc §4.3) followed by the
32-step `isqrt`.

### 2.3 Microcode encoding — `ir::microcode`

One uop = 192 bits = 6×u32 words (little-endian):

```
w0: op(8) | dst(8) | src(8) | flags(8)
w1: lo16 | hi16  (aliased per op kind, below)
w2: lo16 | n_off(16)  (lo16 aliased per op kind, below)
w3: m_t(8) | n_t(8) | vec_op(4) | shift(5) | rsvd(7)
w4: len(32)
w5: ext_addr(32)  (VEC non-RoPE: lo16 = C row offset, [23:16] = Scale `u`,
                   [31:24] = d_h for FlashSoftmax, 0 otherwise)
```

`w1`/`w2[0:16]`/`w5` slots by op kind:

| op             | `w1[0:16)`                 | `w1[16:32)`        | `w2[0:16)`       | `w5`                        |
|----------------|----------------------------|--------------------|------------------|-----------------------------|
| `DMA_LOAD/STORE` | bank-family row offset   | off-chip `stride`  | `m_off` (rows)   | `ext_addr`                  |
| `COMPUTE_TILE` | `k_t`                     | `k_off`            | C drain row offset | `ext_addr`                |
| `VEC_POST` non-RoPE | A dst row offset      | A src row offset   | `m_off` (m)      | lo16 = C row offset, [23:16] = Scale `u` (0 for every other op), [31:24] = d_h for FlashSoftmax (0 otherwise) |
| `VEC_POST` RoPE  | `k_t` (FREQ class)        | `rope_dim`         | `m_off` (m)      | `pos_offset`                |
| others         | 0                          | 0                  | 0                | 0                           |

The row-offset fields are kind-aliased over slots that are free for the
respective op kind, so the encoding is 100% round-trippable and every
pre-existing schedule (all row offsets 0) encodes bit-identically.

`op` codes:

| code | name         | fields used                                                        |
|------|--------------|--------------------------------------------------------------------|
| 0    | `DMA_LOAD`   | dst bank, ext_addr, rows=`m_off`, cols=`n_off`, stride=`k_off` slot, bank-family row offset = `k_t` slot |
| 1    | `DMA_STORE`  | src bank, ext_addr, rows=`m_off`, cols=`n_off`, stride=`k_off` slot, bank-family row offset = `k_t` slot |
| 2    | `COMPUTE_TILE` | n_off,k_off, m_t,n_t,k_t, dst c-bank, flags.zero_acc, C drain row offset = `m_off` slot (always-0 `m_off`) |
| 3    | `VEC_POST`   | dst bank, src bank, m, n, vec_op, shift; non-RoPE row offsets in the `w1`/`w5` slots (RoPE: row offsets forced 0) |
| 4    | `SELF_TEST`  | none                                                               |
| 5    | `HARVEST`    | none                                                               |
| 6    | `NOP`        | none                                                               |
| 7    | `HALT`       | none                                                               |
| 8    | `LOOP_BEGIN` | `len` = trip count, `ext_addr` = per-iteration byte `delta` for the DMAs inside the frame that do not exclude it (`flags[7:4]`) |
| 9    | `LOOP_END`   | none (closes the innermost open frame)                             |

A DMA uop carries an explicit transfer **shape**: `m_off` = row count,
`n_off` = columns per row (bytes for A/W loads and A stores, 32-bit words
for C stores), `stride` = the off-chip row pitch in bytes — the latter
shares the `k_off` bit slot (`w1[16:32]`), which it is mutually exclusive
with by op kind. `stride == 0` selects the natural contiguous layout
(§4.2); a nonzero `stride` strides a wider region (a sub-tile
load/store). `len = rows·cols` is bookkeeping only; the hardware derives
everything else from the shape fields (one exception: a `FLAG_EXT_STEP_AUX`
store's `len` is its per-iteration byte step, below). A W-bank load's
`flags[1:0]` carry
the source off-chip **packing mode** (`DMA_PACK_INT8/INT4/TERNARY` =
0/1/2): `n_off` stays the *logical* element count, the packed row is
`ceil(n_off / E)` bytes (`E` = 1/2/4 elements/byte), and `stride` is the
region's packed row pitch; the DMA unpacker sign-extends each element to
the array's weight width (§4.2). Every other op (and every store) keeps
`flags` as documented per kind — `Schedule::verify` rejects a nonzero
packing mode anywhere but a W load. The 4-byte `ext_addr` alignment rule
exempts W-bank loads (a packed stream is byte-granular). A `DmaStore`'s
`flags[0]` is **`FLAG_KV_POS`** (the `CacheWrite` lowering, doc §5.1): at
launch the sequencer adds `pos_offset * stride` to the uop's off-chip
`ext_addr`, so a `1 x d_h` K_new/V_new store lands at cache row `pos_offset`
of the persistent KV cache instead of row 0. The bit is kind-distinct from the
`DmaLoad` packing mode (a store never carries a load), and additive — every
pre-existing store keeps `flags = 0` and encodes unchanged.

A `DmaStore`'s `flags[1]` is **`FLAG_EXT_STEP_AUX`** (the looped
`CacheWrite` lowering, doc §5.1): the store rides the innermost active
hardware loop frame, but its per-iteration address step is the uop's own
`len` — the stacked-cache group pitch, `iter_step * stride` bytes — not the
frame's latched stream delta. The sequencer muxes `len` in for such stores
(`step = aux ? len : delta_f`), so one loop body's cache write advances its
cache-group window with the loop iteration counter while every other body
DMA keeps stepping by the frame delta (the looped prefill's group loop).
The bit is store-only (`Schedule::verify` rejects it elsewhere), composes
with `FLAG_KV_POS` (both set: the runtime `pos_offset` shift plus the aux
step), and the store records no frame ride — the frame's delta-uniformity
check sees only the stream DMAs. Every pre-existing store keeps `flags[1] = 0`.

A DMA uop's `flags[7:4]` carry the **per-frame stepping-exclude mask**
(`DMA_FRAME_MASK_BITS`, `ir::microcode`): while hardware loop frames are
active (§4.4), the uop's off-chip address advances by
`Σ_{f active, mask[f] = 0} iter_f · delta_f` — bit f = 1 **excludes** frame f
from this uop's stepping. The exclude encoding is deliberate: mask `0` (every
pre-existing DMA) keeps every active frame's contribution — bit-identical to
the unconditional sum the frames first shipped with — while `0b1111`
(`DMA_FRAME_STEP_NONE`) makes the uop iteration-invariant (its address rides
neither frame; e.g. a nested level's fixed-region one-shots). A body can
therefore mix DMAs that ride different frame
combinations (GQA: `ktr8` loads riding group × KV but not head × query,
per-head weight blocks riding group × head but not query). The field is
kind-aliased: `VecPost` keeps bits [5:4] for its mode flags + `FLAG_KV_MASK`
(bits [7:6] rejected); every other non-DMA kind rejects the field.
`Schedule::verify` accepts any mask value on a `DmaLoad`/`DmaStore` (a W
load's reserved bits [3:2] must be zero).

Bank ids are in the **microcode space and unified across every unit** (DMA,
`COMPUTE_TILE`, and the vector pipe's `dst`/`src`): 0=W0, 1=W1, 2=A0, 3=A1,
4=C0, 5=C1 (double-buffered pairs).
`vec_op` (4 bits): 0=ScaleShift(out8), 1=SiLU, 2=RmsNorm, 3=Softmax,
4=Transpose, 5=SwiGLU, 6=Extend, 7=Relu2, 8=RoPE, 9=Add, 10=L2Norm,
11=Sub, 12=Scale, 13=Conv1D, 14=FlashSoftmax, 15=FlashNormalize; `shift`
(5 bits, 0..=31) parameterizes
ScaleShift/Softmax/Relu2 and carries the Conv1D tap count `K` (1..=4);
the flash ops carry their quantization shifts (`smx_shift`/`o_shift`,
§2.2); the
Scale factor `u` and the SiLU input rescale exponent `a` (signed two's
complement, −31..=+8) ride `w5[23:16]` (`scale_u`).
For `VEC_POST`, `m_off`/`n_off` carry the region shape (m, n).
SwiGLU reads the `src` C bank (the silued gate: an Int32 word holding an
Int16-domain Q10.2 value) and the `dst` A bank (up, Int8 domain); the
result overwrites the `dst` A bank.
Extend reads the `src` bank (Int8 domain) and writes the `dst` C bank
(sign-extended words). Relu2 is in place on C (`src == dst`), the Int8
value of the C word is the input. RmsNorm/L2Norm are C-bank ops: they
read the Int8 value of the C word from the `src` C bank and write the
resulting Int8 word to the `dst` C bank (in place when `src == dst`).
SiLU is a C-bank op too: it rescales the C word into the Int16 domain by
the `scale_u` exponent (§2.2) and writes the Int16-domain result to the
`dst` C bank (in place when `src == dst`; `scale_u = 0` is the plain
SiLU).
Add reads the `src` A bank (in1) and the
`dst` A bank (in2) and overwrites the `dst` A bank. Sub is the Add mirror
(`in1 − in2`, same banks). Scale is a C-bank op: it reads the Int8 value
of the C word from the `src` C bank, scales by `u` (`w5[23:16]`), and
overwrites the `dst` C bank (in place when `src == dst`). Conv1D is a
C-bank op: it reads the Int8 value of the C word from the `src` C bank and
overwrites the `dst` C bank (in place when `src == dst`, legal for every
`K`); its `K×n` Int8 weight region (a W tensor) is pre-loaded by the
scheduler into the A bank mirrored on the src C bank (C0 ↔ A0, C1 ↔ A1)
and read out by the V_WL preamble (doc §4.3/§5.2). RoPE is in place on A
(`src == dst`) and reuses three otherwise-free VEC_POST fields for its
parameters: `k_t` = `log2(d_h / 2)` (the FREQ ROM class; n == d_h, the
head dimension), `k_off` = `rope_dim`, `ext_addr` = `pos_offset`.

**Row offsets (tenant co-location, §5.2).** A bank may hold several
row-tenants at once; a uop addresses its tenant at `row counter + row
offset`. The offsets are kind-aliased slots (table above):

- **DMA** carries one row offset for the transfer's *bank family*
  (load → `dst` bank, store → `src` bank; family W/A/C selects
  `row_off_w`/`row_off_a`/`row_off_c`). The transfer's row index stays
  0-based for the off-chip address (`addr = ext_addr + d_row·stride`);
  the offset applies only to the bank-side SRAM address
  (`d_brow = d_row + rowoff`), so a co-located tenant stores/loads to
  its natural off-chip rows.
- **`COMPUTE_TILE`** carries the C drain row offset in the `m_off` slot
  (compute `m_off` is always 0 — matmuls drain C rows
  `[off, off+m_t)`).
- **`VEC_POST` (non-RoPE)** carries the dst A-bank row offset, the src
  A-bank row offset (Add's `in1`, Extend's source read), and the C row
  offset (the pipe's C read/write base); `w5[23:16]` carries the Scale
  factor `u` (checked to 0 at decode for every other op) and `w5[31:24]`
  is reserved 0. Conv1D's `row_off_c` is 0 (the scheduler always emits 0:
  the weight tenant's row base is in the mirrored A bank, not the C bank).
  The pipe addresses each A bank at
  `v_row + (bank == dst A bank ? row_off_a : row_off_asrc)` and each C
  bank at `row + row_off_c`.
- **`VEC_POST` RoPE** keeps the legacy `k_t`/`k_off`/`ext_addr`
  parameters and forces every row offset to 0 (the sequencer muxes them
  to 0): an in-bank RoPE requires a row-0 tenant, else the strip path.

`VEC_POST` `flags` (8 bits) select the wide-strip mode. `0` is the legacy
single-shot mode (the whole region processed by one uop, `n <= pe_cols`).
The one-hot wide modes are legal only on `RmsNorm`/`L2Norm`/`Softmax`
regions wider than `pe_cols`, and process the region per-row (`m = 1` uops)
with the row scalar state held in pipe registers across strip uops:
`RESET` (1, clear the row accumulators), `ACCUM` (2, pass 1: `ss += Σx²`
for RmsNorm/L2Norm / `mx = max(mx, x)` for Softmax), `ACCUM_SE` (4, pass 2:
`se += Σexp(mx − x)`, Softmax), `COMPUTE` (8, run the divider once for the
row scale `r`/`q`), and
`APPLY` (16, scale and store the strip using the held scalar). The per-row
order is `RESET → [C-load + ACCUM]×strips → COMPUTE →
[C-load + (ACCUM_SE)]* → [C-load + APPLY + store]×strips` (§4.3).
`RESET` doubles as the Flash Attention state-file clear: a `VEC_FLAG_RESET`
`FlashSoftmax` launch (the query tile's first, §4.3) clears every
row-state entry to `(i32::MIN, 0)`.

Above the wide-strip modes (`flags[4:0]`), `flags[5]` is **`FLAG_KV_MASK`**
(`Softmax`/`FlashSoftmax` only): while the pipe sweeps the score row's columns
it forces `score = i32::MIN` for every column `col_idx >= pos_offset + m` (m =
the uop's query-row count) before the max/sum/exp step, so the unpopulated tail
of a fixed-width decode KV cache gets ~0 attention weight and drops out of the
softmax (`i32::MIN` is the pipe's existing "ignore this entry" sentinel). Only
the attention score softmaxes set it (the decode subroutine, doc §5.1); the
standalone `Softmax { m, n }` layer and prefill never do, so masking is
flag-gated and every pre-existing VEC uop keeps the bit clear.

Every mode discriminator masks the KV bit off before comparing
(`flags & !FLAG_KV_MASK`): the uop validator admits any mode together with
the KV bound, and a legacy single-shot `Softmax` carrying `FLAG_KV_MASK`
alone (mode 0 + the bound — the decode softmax's form) must stay legacy: the
full row max/sum/divide/write flow, launch row-state reset included.
Misclassifying `flags = 0x20` as wide-strip exits the FSM after the max
pass (no `se`, no divider, no A write), silently corrupting every downstream
consumer of the attention weights. The lane mask (`kv_flag`) reads the
unmasked latch by design — the mask is active exactly when the bit is set.

The vector pipe's restoring divider runs a fixed `VEC_DIV_STEPS = 54` steps
(RmsNorm dividend `n·2^40`, which needs all 54 bits for `n < 2^14`; the
L2Norm dividend `2^40` fits with room to spare), the integer square root a
fixed `VEC_ISQ_STEPS = 32`, and the Softmax/FlashNormalize divider a fixed
`VEC_SMX_DIV_STEPS = 33` (`q = ⌊(2^32 + se/2)/se⌋ ≤ 2^32`; FlashNormalize's
dividend is the state's `l_i`, `q = recip32(2^32, l_i)`).

The compiler emits uops; `sdac-arch`'s uop sequencer consumes the same words.

### 2.4 RNG — `ir::rng`

`XorShift64 { seed }`: `x ^= x<<13; x ^= x>>7; x ^= x<<17`.
Sampling: `int8() = (next() % 255) as i64 - 127`;
`ternary() = (next() % 3) as i64 - 1`; `int4() = (next() % 15) as i64 - 7`.
Per-matmul weight seed = `model.seed ^ (0x9E3779B97F4A7C15 * op_index)`.
A loop-body matmul under a `weight_off_step ≠ 0` level with count `C`
stands for `C` off-chip blocks (`b_off + t·weight_off_step`): its draw
stream is `C` consecutive `k·n` blocks from the one seeded RNG (block `t`
= chunk `t`; `C = 1` reproduces a single block exactly). The golden and
the CLI both draw weights/inputs from this — never invent data.

---

## 3. `sdac-hdl` — hardware DAG kernel

### 3.1 IR

Word-level (bus-width) netlist. `Word` = little-endian `Vec<u64>` chunks with a
known bit width. Nodes live inside `Module`s; modules form an acyclic instance
graph inside a `Context`.

```rust
pub struct Context { modules: BTreeMap<String, Module> }
pub struct Module {
    name: String,
    inputs:  Vec<Port>,   // { name, width }
    outputs: Vec<Port>,
    nodes: Vec<Node>,
}
pub enum Node {
    Op   { id, name, kind: Op, width, inputs: Vec<Src> },
    Reg  { id, name, width, input: Src, reset: Word, enable: Option<Src> },
    Sram1Rw  { id, name, rows, cols_bits },
    StreamFifo { id, name, depth /*pow2*/, width },
    Instance { id, name, child: String, conns: Vec<(port, Src)> },
}
pub enum Src {
    Port { id, lo, hi },                  // slice of a module input
    Node { id, sig: String, lo, hi },     // "" = Op/Reg output; otherwise a
                                          // named signal (rdata, in_ready, ...)
}
pub enum Op { Add, Sub, Mul, And, Or, Xor, Not, Mux, Eq, Lt, Shl, Shr,
              SignExt, ZeroExt, BitSlice, Neg, Abs, Const(Word) }
```

Rules (enforced by the builder at construction time):

- All slices/widths are checked: `lo <= hi < width`, op operand widths,
  `Mul` result width <= a+b, extends grow, etc. Widths are tracked exactly.
- **Registered module boundaries**: every module *output* port must be driven
  by a `Reg`, `Sram1Rw.rdata`, or `StreamFifo` output (inherently registered
  signals). The builder asserts this; the emitters rely on it.
- Every module with a `clk` input also has `rst_n` (active-low, async).
  `Reg` nodes latch their `reset` value while `rst_n == 0`.
- `Sram1Rw` semantics: 1-cycle registered read
  (`rdata <= mem[raddr]` when `ren`), write `mem[waddr] <= wdata` when `wen`
  (read returns the pre-write value on a same-cycle read/write collision).
  MBIST wrapper hooks: `mbist_en, mbist_wen, mbist_waddr, mbist_wdata,
  mbist_raddr` + `mbist_rdata, mbist_rvalid`; when `mbist_en`, these override
  the normal ports.
- `StreamFifo` semantics: `in_ready = !full`, `out_valid = !empty`,
  push when `in_valid && in_ready`, pop when `out_valid && out_ready`.
  Depth is a power of two (binary pointer FIFO).

### 3.2 Builder API

```rust
let mut ctx = Context::new();
let m = ctx.module("pe");
m.input("clk", 1);  m.input("rst_n", 1);
let a = m.input("a", 8);   let b = m.input("b", 8);
let p = m.mul("prod", &a, &b);
let acc = m.reg("acc_q", &m.add("acc_next", &p, &m.input("acc_in", 32)), W0);
m.output("acc_out", 32).drive(&acc);
let mem = m.sram("buf", 64, 32);      // -> SramRef with .wen() .rdata() ...
let f   = m.fifo("f", 8, 32);         // -> FifoRef with .in_valid() .out_data() ...
let sub = m.instance("sub", "child", &[("clk", &clk), ...]); // -> InstRef
```

All helpers return `Src` (a named, width-carrying reference). The same `Context`
feeds both backends — there is no second description of the hardware.

### 3.3 Backend A — `emit_sv`

One `.sv` file per module, written to an output dir (or string). Conventions:

- `module <name> ( input logic clk, input logic rst_n, ... );` with
  `localparam` bit widths (`DW`, `AW`, ...).
- Combinational nodes: `assign <name> = <expr>;` — all nets are plain
  `logic` (two's-complement); signed ops emit a `$signed()` cast on the
  operands: `$signed(a) * $signed(b)`, `$signed(a) < $signed(b)`, and
  `$signed(a) >>> b`. The cast is what makes `Op::Ashr` correct: in
  SystemVerilog the fill of a shift follows the *signedness of the left
  operand*, so a bare `logic` net shifted with `>>>` zero-fills and
  corrupts every negative value (the DAG's `shift_arith` sign-fills).
- `Reg`: `always_ff @(posedge clk or negedge rst_n) begin if (!rst_n) q <= RST;
  else if (EN) q <= D; end`.
- `Sram1Rw` / `StreamFifo` emit as *behavioral* parameterized modules
  (`sdac_sram_1rw`, `sdac_stream_fifo`) with MBIST hooks and reset, as
  specified in 3.1.
- `Instance`: plain instantiation with named connections; connection widths are
  checked at build time.
- Header comment per file: generator version, module, port table, DAG node map.
- Emitted RTL must pass `verilator --lint-only -Wall --sv` (explicit widths,
  no latches, registered outputs, no unused internal signals). A driven net
  whose bits are only partially or entirely unread (wide arithmetic
  intermediates whose low bits the design never consumes, `reconnect`
  placeholder constants, structurally wide interface fields) gets a targeted
  `/* verilator lint_off UNUSEDSIGNAL|UNUSEDPARAM */` around its declaration —
  the emitter computes the exact union of referenced bit ranges per net.

### 3.4 Backend B — `CycleSim`

Evaluates the *same* DAG cycle-by-cycle in pure Rust. The DAG is compiled
once at construction into a flat *compiled plan*: `Copy` instructions per
instance over a preallocated arena, with every signal read pre-resolved to
an arena slot. Register state, SRAM `rdata`, and FIFO outputs are mirrored
into the arena at the start of each settle, so the hot path only walks flat
instruction slices and precomputed edge metadata — `step()` performs no heap
allocation.

Protocol (one `step()` = one rising clock edge):

1. **Combinational settle** — mirror state into the arena, then walk the
   instance DAG in topological node order (children first, via compiled
   instance instructions that drive the child's input slots). Source reads
   are uniform arena reads: primary inputs (written directly into their
   arena slots), child instance outputs (the child's *current* register
   values — registered boundaries), `Reg` state, SRAM `rdata` registers,
   FIFO handshake outputs, combinational ROM lookups, and zero-latency
   SRAM reads.
2. **Async reset** — where `rst_n` is low, Regs take their reset value,
   FIFOs empty, and SRAM `rdata` clears; if any instance entered reset the
   combinational network re-settles (mirrors the `negedge rst_n`
   sensitivity in the RTL).
3. **Clock edge** — two-phase plan/apply over the frozen arena: all edge
   actions (`Reg` latches with `reset` winning while `rst_n == 0`, SRAM
   writes and 1-cycle reads, FIFO push/pop per the valid/ready handshake)
   are resolved from the pre-edge state first, then applied — register
   updates stay atomic across nodes and instances exactly like the
   concurrent `always_ff` evaluation they model.

`CycleSim::output(name)` returns the top's registered output values (stable
between edges) — the same values a Verilator testbench samples after the
positive edge. This convention is what makes the co-sim equivalence test
well-defined. Outputs resolve through precomputed state regions.

State is word-chunked (`Vec<u64>`) and updated in place; `step()` performs
no allocation on the hot path (the harness's per-cycle `output()` calls
allocate `Word`s, as the public API requires).

**JIT backend (feature `jit`, default-on).** `sdac-hdl` can additionally
compile the *same* settle + edge hot paths to native code with Cranelift, for
a Verilator-comparable runtime. A `CycleSim` runs on a `SimBackend`: `Auto`
(the default) uses the JIT when the feature is compiled in, the host is
supported, and the JIT compile succeeds — otherwise it falls back to the
interpreter silently; `Jit` forces the JIT (a build failure is an error);
`Interp` forces the interpreter. `SDAC_SIM_BACKEND=jit|interp|auto`
overrides the choice, and `CycleSim::backend` / `backend_name` report which
backend actually ran (`sdac verify`/`serve` print it). Shapes the JIT does not inline
— multi-chunk multiplies, wide compares, degenerate slices — route
per-instruction to the interpreter through an FFI trampoline, so results stay
bit-identical to the interpreter by construction (the differential test drives
both in lockstep). The compiled code addresses simulator state through raw
pointers, so a `CycleSim` with the JIT active is `!Send`/`!Sync`.

---

## 4. `sdac-arch` — the NPU

Built by `build_npu(ctx, &HwConfig, uop_count)` into a single `Context` whose
top module is `npu_top`. All of it is plain `sdac-hdl` DAG.

### 4.1 Dataflow (wire-systolic, K-streaming, double-buffered)

For tile `(m_t, n_t, k_t)` with `m_t <= pe_rows`, `n_t <= pe_cols`,
`k_t <= pe_rows` (there is one A-slice per `k`, so `k` cannot exceed the
row/slice count):

- **A is stored transposed.** A-tile `A[m_t × k_t]` (Int8) lives in the
  **A-bank**: `pe_rows` slices, slice `k` holds column `k` of A (row `i` =
  `A[i][k]`, depth `a_slice_depth`). At stream cycle `c`, slice `k` is read at
  row `c-k`, giving `A[c-k][k]`, which feeds row `c-k`; equivalently row `i`
  presents `A[i][c-i]` at cycle `c`. So the token `A[i][k]` enters the left
  edge of row `i` at cycle `i+k` and streams right (A feeds left-to-right).
- **B lives in the W-bank**: `pe_cols` slices, slice `s` = logical weight
  column `s` (row `k` = `W[k][s]`, depth `w_slice_depth`). The B token
  `W[k][s]` enters the top edge of the physical column that computes logical
  column `s` (see §4.1 spares) at cycle `pos + k` and streams down (B feeds
  top-to-bottom).
- **C-tile `C[m_t × n_t]` (Int32)** lives in the **C-bank**: `pe_cols` slices,
  slice `j` = C column `j` (row `i` = `C[i][j]`, depth `c_slice_depth`).
- **PE** (`pe_int8` / `pe_int4` / `pe_ternary`): `acc_q <= acc_q + a*b`
  (Int8/Int4 signed MAC; Ternary `acc += mux(w==0 ? 0 : w>0 ? a : -a)`, no
  multiplier). `a` passes one stage **right** (along the row), `b` one stage
  **down** (down the column). With the feed above, PE `(row i, phys col jp)`
  meets `A[i][k]` and `W[k][·]` at cycle `c = i + jp + k` — the classical
  K-streaming alignment — so `C[i][jp] = Σ_k A[i][k]·W[k][colinv[jp]]`.
  `defect_inj` (test hook) force-holds a PE's accumulator at 0 (stuck-at-0);
  the pass-throughs are unaffected, so one defective PE zeros only its own
  output cell.
- **Staggered wake-up**: a per-row enable `en[i] = st_stream & (c >= i)` wakes
  each row once its first A token has entered — power-spiking mitigation. It
  gates accumulator updates (and the `mac_count`).
- **Drain**: after the stream, a row counter `a_d` walks the rows; each cycle
  the `cols` physical-column accs of row `a_d` are selected, mapped to logical
  columns by `colinv` (§4.1 spares), packed into `c_fifo`, and a
  read-modify-write adder writes the C-bank (`zero_acc` overwrites instead of
  accumulating for the first tile). The uop's C row offset
  (`row_off_c`, the `m_off` slot, §2.3) latches at launch and shifts the RMW
  read and write together (`a_d + row_off_c`), so the drain serves a C
  tenant at a bank row offset; pre-existing schedules carry 0.
- **Cycle count** (used identically by DSE and the array FSM). The stream
  sweeps the **full physical width `pcols`** (not just `n_t`), because a
  harvested spare sits at a physical position ≥ `cols` and its A/B tokens must
  still propagate the full distance:

```
tile_cycles(k_t, m_t) = (k_t + m_t + pcols - 2)     # stream (fills the full width)
                       + (m_t + 1)                  # drain + RMW pipeline
                       = k_t + 2*m_t + pcols - 1
```

- **Spare columns & the harvest map**: `spare_pe_cols` physical columns beyond
  `pe_cols` exist in the array (`pcols = pe_cols + spare_pe_cols`). The core
  receives `colinv[jp]` — the logical column that physical column `jp`
  computes, or `NONE (= pcols)` when `jp` is idle. Its inverse, `col_map[s]`
  (the physical position for logical column `s`), is derived in the core and is
  the single source of truth for three things that must agree: (a) the B-feed
  read address and live window for slice `s` are timed for `col_map[s]` (so a
  spare's B stream lands on the same systolic diagonal as its A stream),
  (b) the drain maps `C[i][s]` from `PE(i, col_map[s]).acc`, and (c) the
  `mac_count` only credits assigned (`colinv[jp] < cols`) non-defective PEs.

### 4.2 Banks & DMA

- W/A/C are **double-buffered**: banks `W0/W1`, `A0/A1`, `C0/C1`
  (independent slice arrays; the array feed and the vector pipe select a bank
  pair via the uop `dst`/`src` fields). The A and W feeds are **zero-latency
  combinational SRAM reads** (`rdata_comb`) addressed by the stream counter
  (§4.1) — no A/W feed FIFOs. The only array FIFO is `c_fifo` (drain), a
  `StreamFifo` of depth `fifo_depth` and width `cols*32`, between the PE acc
  select and the C-bank RMW writer.
- **DMA engine** (in the core): burst FSM, `dma_bus_bits/8` bytes per beat,
  4-byte-aligned offchip addresses. Offchip interface (simulated by the
  harness; in RTL it is the SoC-side slave port):

```
out: dma_req_valid, dma_req_addr[31:0], dma_req_we, dma_req_data[dma_bus_bits-1:0],
     dma_req_be[dma_bus_bits/8-1:0]   # store byte enables (gate the zero pad)
in:  dma_rdata[dma_bus_bits-1:0]      # 1-cycle read latency
```

  Every uop is a **strided, width-limited 2-D transfer**: `rows`
  (`m_off`) rows, each `cols` (`n_off`) elements (bytes for A/W loads and
  A stores, 32-bit words for C loads and C stores), at an off-chip row pitch of
  `stride` bytes (the `dma_stride` signal, latched at launch). `stride ==
  0` selects the natural contiguous layout (loads: the raw row width,
  `cols` bytes; stores: the beat-aligned row width `chm·bbytes`, since a
  store writes full zero-padded beats); a nonzero `stride` strides a wider
  region (a sub-tile load/store, §5.2). Off-chip sub-row `r` starts at
  `ext_addr + r·stride`; a beat may run past the sub-row end — on a load
  the over-read bytes are discarded at the row boundary (the `d_bcnt`
  flush), on a store the tail is zero-padded AND byte-disabled (`dma_req_be`
  enables exactly the row's data bytes: `byte_g < cols` for an A store,
  `byte_g < 4·cols` for a C store) so the pad never commits off-chip; a
  strided sub-store's beat may therefore overrun the sub-row without
  clobbering adjacent live region bytes — so a beat boundary need not
  coincide with the row pitch.

  **Bank-side row offset (tenant co-location, §5.2).** A DMA uop may carry
  a row offset for its bank family (the `k_t` slot, §2.3; family chosen by
  the transfer's dst/load or src/store bank). The row counter `d_row`
  stays the **0-based off-chip transfer index** (off-chip address
  `ext_addr + d_row·stride`, `row_valid = d_row < rows`); the offset
  latches at launch and applies only to the bank-side SRAM address
  (`d_brow = d_row + rowoff` — the A write/read rows, the C store read,
  the C-load write, the W write row), so a co-located tenant transfers
  to/from its natural off-chip rows.

  - **Load** (A/W): a byte-stream shift register de-packs beats into the
    per-slice write ports (sub-row `r` = the bytes
    `[r·stride, r·stride+cols)`); a 1-cycle `rwait` absorbs the read
    latency. The same engine covers A sub-tiles (`rows=m_t'`, `cols=k_t'`),
    W sub-tiles (`rows=k_t'`, `cols=n_t'`), and full-region re-load loads
    (`cols = region stride`, the extra slot-padding bytes land in bank
    slices the consumer never reads — A-bank writes are one-hot masked to
    the slice count, W writes gated to `cols`). A W load additionally
    carries the source **packing mode** in the uop's `flags[1:0]`
    (`DMA_PACK_INT8`/`INT4`/`TERNARY` = 0/1/2, `ir::microcode`): `cols`
    stays the *logical* element count, the row is
    `ceil(cols / E)` packed bytes (`E` = 1/2/4 elements per byte), and the
    unpacker sign-extends element (k mod E) of the incoming byte
    (k / E) to the array's weight width into beat slot k — mode 0 is the
    raw Int8 byte stream (byte-identical to the legacy path), mode 1
    sign-extends nibbles (Int4), mode 2 sign-extends 2-bit crumbs (the
    undefined Ternary code 0b10 decodes like any non-0/1 code, to -1).
    The ragged row's trailing sub-byte padding elements land in slices
    whose W write-enable (`jp < d_cols`) is gated off. The scheduler only
    emits a nonzero mode on a W-bank load (`Schedule::verify` rejects it
    elsewhere and on any store), and the packed source width must fit the
    array's weight width (an Int4/Ternary stream loads into an Int8/Int4
    array; a wider source would overflow the W slices). A W load's
    off-chip address is byte-granular (a packed row stride and a
    sub-tile's column byte offset are not multiples of 4), so the
    microcode 4-byte `ext_addr` alignment rule exempts W-bank loads only.
  - **Load** (C): the byte stream is gathered into 32-bit words: a word
    accumulator shifts in one stream byte per cycle (little-endian: stream
    byte 0 lands in the word's low byte) and the word writes its C-bank
    slice when the byte index reaches 3 mod 4. `cols` is the **word**
    count (row length `cols·4` bytes, one write per row word); the
    row-stride select is `cols·4` bytes, and rows start and end on word
    boundaries, so no re-alignment is needed between rows. This is the
    strip-staging path: the scheduler C-loads `(m_s, n_s)` CSlot sub-tiles
    into the bank at (0,0) before the op that consumes them (§5.2).
  - **Store** (C): width-limited to the uop `cols` words per row —
    `chm = ceil(cols·32 / dma_bus_bits)` 32-bit words per beat, streamed
    over `chm` chunks per row; bytes beyond `cols` in the last chunk are
    zero-padded and byte-disabled.
  - **Store** (A): mirrors the C store, width-limited to `cols` bytes per
    row — `chm_a = ceil(cols·8 / dma_bus_bits)` beats per row; the row
    bytes occupy the first `cols` bytes of the slot, zero-padded to the
    beat width (the slot pitch is beat-aligned, §5.2); the pad bytes are
    byte-disabled, so a sub-row store (columns inside a wider row) never
    clobbers the row's live bytes beyond the sub-row.

### 4.3 Vector post pipe

`vector_lanes` lanes of 32-bit data, fed from C-bank slice reads (one region
row = `n` values per cycle, chunked by `lanes`). Ops per `ir::fp` semantics,
one op per uop (`ScaleShift`/`SiLU`/`RmsNorm`/`L2Norm`/`Softmax`/
`Transpose`/`SwiGLU`/`Extend`/`Relu2`/`RoPE`/`Add`/`Sub`/`Scale`/`Conv1D`/
`FlashSoftmax`/`FlashNormalize`):

- **LUTs**: a 12-bit **EXP ROM** (natural-exponential table for `Softmax`,
  indexed by the reduced exponent/mantissa), a 16-bit **SILU ROM**, a
  16-bit **SIN ROM** (Q1.14 sine over the 1024-step full circle, §2.2) and
  a 34-bit × 512-entry **FREQ ROM** (the RoPE pair frequencies, one 64-entry
  block per head-dimension class, §2.2 — built at the config's
  `rope_freq_base`, the model's base). All are `Rom` nodes
  (combinational, registered at the pipe boundary).
- **Per-row restoring division and integer `isqrt`** run as their own pipe
  states (`DIV`, `ISQ`); the golden mirrors them exactly. The divider is a
  fixed **54-bit** restoring divider (`VEC_DIV_STEPS = 54` steps) wide enough
  for the RmsNorm dividend `n·2^40` at `n < 2^14` and the L2Norm dividend
  `2^40`; the `isqrt` runs a fixed `VEC_ISQ_STEPS = 32`. `Softmax` skips
  the `isqrt` entirely (its row scale is
  the reciprocal `q = ⌊(2^32 + se/2)/se⌋`, a `VEC_SMX_DIV_STEPS = 33`-step
  division — the legacy dead `isqrt` pass was removed).
- `RmsNorm`/`L2Norm` (2 passes: SS-accumulate → scale) and `Softmax`
  (3 passes: max → exp/sum → normalize) read the **32-bit** C region. A
  **wide** region
  (`n > pe_cols`) runs the per-row multi-strip protocol below instead of the
  single-shot passes. `Transpose` (m×n → n×m, one output write per cycle),
  `SwiGLU` (reads gate + up bank, one pass), and `Extend` (reads the `src`
  A-bank byte, writes the `dst` C-bank word, no math) are single-pass.
  `Relu2` (in place on C: square the Int8 value of the C word, shift
  round-half-up, clamp), `Add` (two A banks: `y = clamp8(in1 + in2)`
  in place on the `dst` bank), `Sub` (the Add mirror: `y = clamp8(in1 − in2)`,
  same banks), and `Scale` (in place on C: `y = clamp8(x·u >> 7)`, the
  factor `u` latched from the uop's `scale_u` slot) are single-pass
  element-wise lanes.
- **`Conv1D`** (in place on C, `K` taps ∈ 1..=4): depthwise causal
  over the m (row) axis, `y[m][c] = clamp8(Σ_{j<K} w[j][c]·x[m−j][c])`,
  zero-padded below row 0. The `K×n` Int8 weight region is pre-loaded by
  the scheduler into the **A bank mirrored on the src C bank** (C0 ↔ A0,
  C1 ↔ A1); the launch enters a K-cycle **V_WL** preamble (tap 0 read at
  launch, then one A read per V_WL cycle) that captures the K weight rows
  into the per-tap weight latches, then the pipe sweeps the m rows
  depthwise through a K−1 delay-line shift register per lane (the
  tap-`j` line holds the `j`-th most recent row; taps `t >= K` and the
  sub-row-0 reads are masked to 0 — the zero pad). In place is legal for
  every `K`: each row's C read latches before the previous row's C write,
  so the zero-pad reads below row 0 are real SRAM reads, not hazards.
- **`RoPE` is in place on the A bank and single-shot only** (`src == dst`):
  one (m, n) strip per uop, with `n = d_h` (the head dimension) and the
  region at bank column 0 — the pipe's A read has no column offset, so a
  head sub-view at a nonzero column is strip-loaded to column 0 first
  (the scheduler's load/rotate/store path, §5.2). The lane `j` (the A-row
  column, 0..n) rotates pair `j/2` of the row at position = the A-row row
  `+ uop pos + runtime pos_offset` (mod 2^16; the runtime port is 0 for a
  single-pass / prefill run and the decode step `k` drives `k`, doc §4.6);
  lanes `j >= rope_dim` pass their byte through (partial RoPE). The per-lane
  angle index rebuilds the 50-bit `pos·F`
  product without a wide multiplier: `F = F_hi·2^16 + F_lo` from the FREQ
  ROM, `P_hi = pos·F_hi` (< 2^34) and `P_lo = pos·F_lo` (< 2^32) are
  16-bit-wide products, and `a = ((P_hi + (P_lo >> 16)) >> 10) & 1023` —
  the disjoint bit ranges make the shift exact. Lane `j` then computes
  `xj·c ± partner·s` (odd lanes take partner `j−1` and add, even lanes
  partner `j+1` and subtract), `+ 2^13`, `>> 14`, `clamp8` (§2.2).
- **Row offsets (tenant co-location, §5.2).** The pipe's row counter
  `v_row` walks 0..m; every bank address gets the uop's tenant row offset
  latched at launch: the dst A bank reads/writes at `v_row + row_off_a`
  (and, for Add, its `in1` from the src A bank at `v_row + row_off_asrc`),
  the C banks at `row + row_off_c` (reads and writes, including the
  transpose write). The row-0 read latches **on the launch edge itself**
  (the banks' zero-latency `rdata_comb` is captured in the same edge that
  loads the offset registers), so the launch-cycle addresses mux the
  *inputs* in (`row_off_a`/`row_off_asrc`/`row_off_c` are launch-muxed
  exactly like `dst_now`/`src_now`); every later row, read after the edge,
  takes the settled registers — a stale offset from the previous vec uop
  would misplace only row 0's read. Conv1D's dst is a C bank, so both A
  banks take the src offset — the mirrored A bank serves the weight rows
  at `tap + row_off_asrc` during the V_WL preamble (the non-mirrored bank's
  read data is ignored). RoPE launches carry 0 — the sequencer forces
  every row offset to 0 on RoPE uops (their `w1`/`w5` slots are the FREQ
  class / `rope_dim` / `pos`), so an in-bank RoPE requires a row-0
  tenant.

**Flash Attention row state (`FlashSoftmax`/`FlashNormalize`, doc §2.2).**
The pipe carries a **row-state register file**: `pe_rows` entries of 64 bits
each (`m_i`: i32 low word, `l_i`: u32 high word), indexed by the uop's
`row_off_c` — one entry per query row of the current tile. A
`VEC_FLAG_RESET` launch (emitted by the scheduler at each query tile's
start) clears every entry to `(i32::MIN, 0)`; the flash uops never touch
the legacy `v_mx`/`v_se` row scalars. The scheduler expands each
query-tile `FlashSoftmax`/`FlashNormalize` region into **per-row uops**
(`m = 1`), so the state entries are the only thing that carries a row
across KV tiles:

- `FlashSoftmax` (one query row): launch → `P1` (the tile's row max,
  `alpha`, the 64-bit `l_i` update) → `P2` (the `P8` weights out to the
  dst A tenant at `row_off_a + v_row`, the state-entry rewrite) → `P3`
  (the `O_acc` rescale — it **skips the divider**). The score row is read
  from the S tile's C bank (`src`); the `O_acc` accumulator row lives in
  the **opposite** C bank and is latched through the inverted bank mux
  (the same capture enable/address as the `vrowc` row latch), rescaled
  word-by-word for `d_h < lanes` (the `d_h` head-width rides the uop's
  `ext_addr` slot into `v_pos[31:24]`, not `v_pos[15:0]` which is the
  row offset). The first tile's `alpha = 0` is the zeroing mechanism for
  the untouched accumulators (the golden starts its row state at
  `(i32::MIN, 0)` the same way).
- `FlashNormalize` (one query row): launch → `DIV` (the 33-step
  reciprocal `q = recip32(2^32, l_i)` from the state entry, the smx
  dividend configuration) → `P3` (the normalized Int8 row written to the
  head's o8 A tenant at `row_off_a + pos + r`, `pos` the query tile's row
  base — the o8 A-tenant write row is `row_off_a`, the C read row is
  `row_off_c`).

The FS uop also claims the opposite C bank (`xb = !src`) in the
sequencer's vec `need` mask and the core's `vec_mask` (the Conv1D
third-bank pattern): the O_acc rescale write targets that bank at
`v_row + row_off_c`, words `< d_h`.

**Wide multi-strip row reduction (doc §2.3 flags).** When `n > pe_cols` a row
does not fit one C-bank row, so the pipe processes it per row (`m = 1` uops),
C-loading each `n_s`-wide strip (strip width `pe_cols` for `RmsNorm`/`L2Norm`,
`min(pe_cols, pe_rows)` for `Softmax` — the A write has no column offset), with
the row scalar state (sum of squares / row max / exp sum) held in pipe
registers across the strip uops:

- `RmsNorm`: `RESET → [C-load + ACCUM]×strips → COMPUTE →
  [C-load + APPLY + C-store]×strips`. `ACCUM` folds `ss += Σx²` across strips;
  `COMPUTE` runs the 54-step division + 32-step `isqrt` once for the row scale
  `r = isqrt(n·2^40 / max(ss, n))`; `APPLY` scales and stores each strip.
- `L2Norm`: the same protocol with the constant COMPUTE dividend `2^40`
  (row scale `r = isqrt(2^40 / max(ss, 1))`, §2.2).
- `Softmax`: `RESET → [C-load + ACCUM]×strips → [C-load + ACCUM_SE]×strips →
  COMPUTE → [C-load + APPLY + A-store]×strips`. `ACCUM` folds the row max,
  `ACCUM_SE` folds `se += Σexp(mx − x)`, `COMPUTE` runs the 33-step division
  once for `q`; `APPLY` normalizes and stores each strip.

The row scalar is latched (not recomputed) between strips, so the full-row
`ss`/`mx`/`se` are exact and the golden (`rmsnorm_row`/`softmax_row`) agrees
bit-for-bit. A wide `C` output is staged by the per-strip stores — the
scheduler marks it stored and skips the `finalize` full-region C-store (a C
bank row is only `pe_cols` words wide; a wider store would read zeros).

**Tile-fit rules enforced by the compiler (doc §5.2):** the *elementwise*
ops (`ScaleShift`, `SiLU`, `SwiGLU`, `Extend`, `Add`, `Sub`, `Scale`)
**strip-schedule** — the scheduler splits the region into `(m_s, n_s)`
strips at bank (0,0) with
`n_s = min(n, pe_cols, pe_rows for the A side)` and C-loads (or A-loads)
each strip, so they fit **any** region width. `Conv1D` is **single-shot**
when `n <= pe_cols && n <= pe_rows` (x resident at row 0 of the src C
bank, weights at row 0 of the mirrored A bank) and **strip-schedules**
otherwise (per `n_s`-wide strip: A-load the strip's K weight rows,
C-load the x strip, run in place, C-store the strip; the m rows always
fit one C sweep). The row-reduction ops
(`RmsNorm`, `L2Norm`, `Softmax`) likewise fit **any** region width: `n <=
pe_cols` runs the single-shot passes above, and `n > pe_cols` runs the wide
multi-strip protocol — their only extra bounds are the 54-bit dividend
(`RmsNorm`: `n < 2^14`; `L2Norm` mirrors the bound) and non-degenerate bank
geometry. `Softmax` rejects the one
unexpressible case `pe_rows < n <= pe_cols` (the C input stays bank-only with
no region to strip-load, and the A write has no column offset). `Transpose`
reads/writes whole bank rows and keeps the bank-width bounds. `n <= lanes`
chunks the elementwise ops. `RoPE` is single-shot (no strips): the whole
(m, d_h) region is one pass, so `n = d_h <= pe_rows` (the A row width) and
`m <= a_depth`; a head sub-view never exceeds a bank row. `FlashSoftmax`/
`FlashNormalize` fit the **query-tile** regions: the single-chunk row width
`n <= min(pe_cols, pe_rows, lanes)` (v1 — the row-state scalars and the
opposite-bank `O_acc` latch are per-row, so a multi-chunk row would need
chunk plumbing the single-chunk gate keeps out of the pipe) and the tile
rows within both slice depths (the score/`O_acc` rows are C-bank rows, the
P8/o8 rows A-bank rows).

**Cycle counts (DSE + sim agree):** `ScaleShift/SiLU/SwiGLU/Extend/Relu2/
Add/Sub/Scale: ceil(n/lanes) * m`; `RoPE: ceil(n/lanes) * m` (one pass, the
lane math is per-cycle); `Conv1D: ceil(n/lanes) * m + K` (the K weight-load
preamble cycles, launch edge excluded as for the element-wise ops, + the m
chunk passes); `RmsNorm`/`L2Norm: 2*ceil(n/lanes)*m + m*(54+32)` (two chunk
passes + the 54-step division + the 32-step `isqrt`; a wide region uses
`ceil(n/pe_cols)` strips per pass); `Softmax: 3*ceil(n/lanes)*m + m*33`
(three chunk passes + the 33-step division; a wide region uses
`ceil(n/min(pe_cols,pe_rows))` strips per pass); `Transpose: m*n`;
`FlashSoftmax: 3*m` per KV tile (three single-chunk passes — no divider)
plus one `RESET` uop per query tile; `FlashNormalize: m*(33+1)` (the
33-step division + the P3 write).

### 4.4 Uop sequencer

`uop_rom` (`Sram1Rw`, `rom_depth >= 2` × 192b, boot-loaded via the
`uop_load_*` ports, one 192-bit word per uop), a PC register, and decode +
issue logic. The FSM is `S_IDLE / S_FETCH / S_WAIT / S_HALT`. Each uop takes
**two cycles** (a `FETCH` to present the decoded fields, a `WAIT` while its
unit(s) run). A uop is *launched* (fire-and-forget) when every unit it touches
is idle and its per-unit "need" is satisfied; the PC advances on launch. A
`NOP` launches unconditionally (need = 0) and is the filler between real uops.

- **Per-bank busy/mask atomicity (core contract).** Each unit's `(busy, mask)`
  pair flips at the *same* register edge: the launch edge latches the mask from
  the launch-time input bank field and holds it while `busy`. The mask is the
  set of banks the unit occupies:
  `load = 1<<dst`, `store = 1<<src`, `compute = {dst-4, dst-2, dst}` (W, A, C),
  `vec = {dst, src}`, `self_test`/`harvest = all six`, `nop`/`halt = 0`.
  The sequencer serializes units that share any bank, which is what produces
  **double-buffered overlap** (a DMA into bank B while the array computes from
  bank A) while forbidding a second compute on the same banks.
- **`HALT`** is a *registered level* (sticky). `S_HALT` is entered only from
  `S_IDLE`, and only when **every** unit (array, DMA, vector, self-test) is
  idle; once entered it is sticky and drives the `halt` output. A ROM
  exhaustion with the PC past the last valid uop also halts, gated by
  `ge_idle = pc_ge & halt_idle` (the launch path requires the PC to be in
  range, so this is the only way to observe a past-end PC).
- **Subroutine entry (`start_pc`, `S_HALT → S_FETCH` restart).** `start` is
  honored from `S_IDLE` (a fresh run) **or** `S_HALT` (subroutine re-entry) —
  both are unit-idle states, so `halt_idle` guards a clean launch. On the
  `start_dec` edge the PC loads the `start_pc` input and the FSM moves to
  `S_FETCH` (`halt_q` clears on that edge); `S_HALT` without `start_dec` stays
  halted. This lets **one uop ROM hold `[boot, prefill, decode, ...]`** and each
  subroutine be entered by jumping its `start_pc` — **without resetting the
  chip** (`rst_n` stays high, so the `colinv` / MBIST calibration and the
  off-chip `ext` image survive across calls, which is what carries a persistent
  KV cache / GDN state from one run to the next; doc §4.6/§5.1). The companion
  `pos_offset` input is the runtime index of the first new token (0 for
  prefill / a single-pass run; the decode step `k` drives `k`); it feeds RoPE's
  angle base, the softmax KV-mask bound, and `FLAG_KV_POS` store addressing
  (doc §4.3/§5.1).
- **Self-test entry hole.** The self-test's `st_go`/`st_mode` are one-cycle
  pulses from the sequencer but the self-test only becomes non-idle two edges
  later (pulse → entry → non-idle), so `st_busy` lags the launch. The
  sequencer tracks this with `st_pending_q` (set when it issues `st_go`,
  cleared when `st_busy` rises) and treats the self-test as busy while
  `st_pending_q | st_busy`, closing the hole where a following uop could launch
  into the not-yet-busy self-test.
 - **Hardware loop frames (`LOOP_BEGIN`/`LOOP_END`, op 8/9).** Compact uops
   that roll a repetitive body so a 3D-tiled program fits a small uop ROM.
   `LOOP_BEGIN` (`len` = trip count, `ext_addr` = per-iteration byte `delta`)
   pushes a frame `(start_pc, remaining, iter, delta)`; a `LOOP_END` with more
   than one iteration remaining decrements `remaining`, bumps `iter`, and
   back-jumps the PC to the frame's body (`start_pc + 1`, the first body uop),
   so nested inner `LOOP_BEGIN`s re-arm naturally on each outer pass; the
   final `LOOP_END` pops. Up to `LOOP_DEPTH = 4` nested frames (GQA flash
   nests group × head-in-group × query × KV). Every DMA launched while
   frames are active gets
   `ext_addr += Σ_{f active, mask[f] = 0} iter_f · delta_f` (low 32 bits),
   gated by the uop's `flags[7:4]` per-frame stepping-exclude mask
   (§2.3): mask `0` (every pre-existing DMA) sums all active frames —
   bit-identical to the unconditional sum — and `0b1111`
   (`DMA_FRAME_STEP_NONE`) steps with neither. So a body can sweep the
   rows/strips of a strided off-chip region without re-encoding the address,
   while individual DMAs ride any combination of frames (or none:
   iteration-invariant addresses). Inactive frames hold `iter = 0`, so their
   terms vanish regardless of the mask. Loop uops launch like `NOP`s (no
   unit, no banks) and add zero cycles to the 2-cycle rhythm. A `LOOP_BEGIN`
   always pushes (the PC never re-visits an active begin — back-jumps land
   in the body), and the compiler never emits a zero-trip frame.

### 4.5 Self-test & harvest

The self-test FSM is
`IDLE → MB → MBF0 → PEL → PEW → PEC → IDLE` (mode 0, `SELF_TEST`) and
`IDLE → HARV → IDLE` (mode 1, `HARVEST`); it accepts `st_go` only from `IDLE`
and assumes the array is idle on entry (guaranteed by the sequencer bank masks,
which hold all six banks for the whole self-test).

- **MBIST (A/W/C in parallel).** Each bank's slices are swept row by row with a
  two-phase checkerboard: even rows `P = 0xAAAAAAAA`, odd rows `~P = 0x55555555`
  (the pattern is replicated across the full slice width). Four sub-phases per
  row, `r` held for 4 cycles: write `P(r)`, write `~P(r)`, read back and check.
  - **Readback latency (verified):** a `Sram1Rw` MBIST read shows during cycle
    `t` the word at `mem[raddr during t−2]` (pre-write at edge `t−2`) — the
    SRAM `rdata_q` plus the core's re-latch of `mb_*_q`. All checks are
    scheduled two edges after the corresponding write.
  - **Depth-constant width rule.** A slice's depth can be `2^ab_max` (one more
    than fits in `ab_max` bits), so every `r < depth` comparison uses an
    `ab_max+1`-bit constant and a zero-extended row register (`r_n2c`/`r0c` via
    `width_fit`); the flush/terminal checks (`r_last`) use the same widened
    constants and *hold* `r`/phase at `r_last`/`3` (no wrap) for the final
    `MBF0`/`PEL` read-backs.
  - A-bank mismatch is **fatal** (`selftest_fail`); W/C mismatches are
    per-physical-column (`defect_col[jp]`), identity-mapped pre-harvest.
- **PE test.** A single `k_t=1, m_t=rows, n_t=cols` compute with `zero_acc=1`
  and the feed **muxed to 1** (the `arr_pe_test` → `petest_q` latch). The 1 is
  substituted for the SRAM value *inside* the live-window gate, so each row/
  column sees a single in-window pulse (not a continuous 1, which would
  over-accumulate into a staircase); every PE therefore does exactly one MAC and
  the drained C-tile is all-ones. A per-column mismatch flags
  `defect_col[jp]`.
- **PEC (PE check read-back).** After the array drains, PEC reads each C row
  back through the C-bank combinational read port (`c_rd`), one row every two
  cycles (the en pulse and the 1-edge-later read data alternate), comparing
  against all-ones. **Entry-hole fix:** `arr_go` pulses in the first `PEW` cycle
  (registered from `st_pel`) but the core's array launch is itself registered,
  so `arr_idle` is still high in the launch cycle. `PEC` entry therefore
  requires `pe_latched` (set on the launch cycle, cleared on the last `PEC` row
  compare) in addition to `arr_idle`, or PEC would read C while the array is
  still streaming — same race family as the sequencer's `st_pending_q`.
- **`HARVEST`.** A one-cycle state: for each logical column `j`, if
  `defect_col` marks its current physical column and a spare is free, the
  harvested `colinv_q` maps `j` onto the first free spare (ascending), else
  identity; `NONE` for idle spares. `colinv_q` resets to identity and updates
  only on `HARVEST`; from the next compute the §4.1 B-feed timing, the drain
  map, and the `mac_count` all follow it.
- `defect_col` and `selftest_fail` are registered top outputs.
- `defect_inj[rows*pcols]` (bit `i*pcols+jp` sticks `PE(i, phys col jp)` at 0)
  is a documented test input, default 0; production binds it to 0.

### 4.6 `npu_top` ports

`npu_top` composes `npu_core` + `uop_seq` + `selftest`. The core's
array-control inputs are **muxed by the self-test's `arr_go`** between the two
mutually-exclusive launchers (the sequencer's compute launch and the self-test's
PE-test launch): `arr_kt/mt/nt/zero/bank/pe_test` select the active launcher's
values, and `arr_go = seq.arr_go | st.arr_go`. The sibling graph has two
reference cycles (core↔sequencer: launch pulses vs. registered busy/mask;
sequencer↔self-test: `st_go`/`st_mode` vs. `st_busy`), so instances are built
with placeholder constants and patched with `reconnect` once their drivers
exist.

```
clk, rst_n
dma_req_valid, dma_req_addr[31:0], dma_req_we, dma_req_data[bus-1:0],
dma_req_be[bus/8-1:0]                                                (out)
dma_rdata[bus-1:0]                                                    (in)
uop_load_valid, uop_load_addr, uop_load_data[191:0]                  (in, boot)
start                                                                (in, pulse)
start_pc[31:0]                                                       (in, subroutine entry)
pos_offset[15:0]                                                     (in, runtime token index)
halt, array_busy, dma_busy, vec_busy, selftest_fail                  (out)
defect_col[pcols-1:0], uop_pc[31:0], mac_count[39:0], sram_count[39:0] (out)
defect_inj[rows*pcols-1:0]                                           (in, test hook)
```

`start_pc` is the subroutine entry point the sequencer loads into the PC on the
`start` edge from `S_IDLE`/`S_HALT` (doc §4.4): one uop ROM holds
`[boot, prefill, decode, ...]` and each subroutine is entered by its `start_pc`
without resetting the chip. `pos_offset` is the runtime index of the first new
token (0 for prefill / a single-pass run; the decode step `k` drives `k`); it
feeds RoPE's angle base (`row + pos_offset` mod 2^16), the softmax KV-mask bound
(columns `>= pos_offset + m` are unpopulated KV-cache rows, doc §4.3), and
`FLAG_KV_POS` store addressing (a `DmaStore` offsets its off-chip address by
`pos_offset * stride` so `K_new`/`V_new` land at KV-cache row `pos_offset`).
Both are driven by the `Harness::start_at(pc, pos_offset)` entry point (doc
§4.7).

### 4.7 `Harness` (Rust, used by CLI + tests)

Implements the offchip side: an ext memory `Vec<u8>`, the 1-cycle `dma_rdata`
feedback, uop boot load, `defect_inj` injection, and runs `CycleSim` to `halt`.
Returns `SimStats { cycles, array_cycles, dma_bytes, sram_accesses, macs }` for
utilization/TOPS/W reporting.

Entry is `start_at(pc, pos_offset)`: it drives the `start_pc`/`pos_offset`
inputs, pulses `start` for one cycle (the sequencer samples them on the start
edge, doc §4.4), then `run_to_halt(cap)` steps to the `halt` output. `start_at`
is only honored from `S_IDLE`/`S_HALT` with every unit idle, so the previous
subroutine must have halted first; **no reset between calls** (`colinv` / MBIST
calibration and `ext` survive). `run_single_pass(boot_pc, main_pc, cap)` is the
one-shot-program convenience: `start_at(boot_pc, 0)` → halt → `start_at(main_pc,
0)` → halt. The cached prefill/decode flow keeps explicit `start_at` calls (boot
once, then `prefill` at pos_offset 0, then `decode` re-entered once per step at
the step's pos_offset — doc §5.1).

---

## 5. `sdac-compiler`

### 5.1 Lowering — `ModelGraph -> Program`

```rust
pub enum Domain { A8 /*Int8 A-bank bytes*/, C /*8/16/32-bit values in 32-bit
                       C words*/, W /*RNG-drawn weights*/ }
pub struct Tensor { id, name, rows, cols, bits /*8|16|32*/, domain }
pub enum PrimOp {
    // zero_acc: the C accumulation contract — true (every non-loop and
    // every v1 body matmul): a body matmul's C is fresh every iteration
    // (zero-accumulated); false: a resident cross-iteration accumulator
    // (the in-loop pass B Y, the flash O_acc) — the golden's per-iteration
    // C reset excludes it (loop-body-only; a top-level false bails).
    MatMul { a, b, c, m, n, k, a_off, b_off, c_off, weight: Precision,
             zero_acc: bool },
    Vec { kind: VecKind, in1, in2, out, m, n, off1, off2, off_out,
          shift, in1_bits, in2_bits, out_bits, pos },
    Loop { count: u32, streams: Vec<StreamSpec>, weight_off_step: u32,
           body: Vec<PrimOp> },
    // StreamSpec { tensor, row_advance, col_advance }: an A8 stream
    // tensor — the region the body addresses at iteration t, advancing
    // either row_advance region rows or col_advance region-row columns
    // per iteration on top of the base inherited from the enclosing loop
    // level (row_advance = 1 = one flat row per iteration; a packed head
    // loop packs the per-head blocks and steps them with row_advance =
    // the block's row count; a column stream — the RoPE head loop — sets
    // col_advance = the head block width and row_advance = 0: the body's
    // (m, n) view is one column block of every region row, stepping by
    // col_advance within the rows; the per-iteration DMA step is
    // row_advance · stride + col_advance). Exactly one advance is
    // non-zero.
    // weight_off_step: per-iteration element advance of the body
    // matmuls' weight b_off (a HeadSliced tensor's per-head block steps
    // by its block offset; 0 = iteration-invariant B block — the time
    // loops); enclosing levels accumulate. Nested loops are legal in the
    // Program and schedule recursively (the golden executes them too,
    // threading the inherited stream bases and weight offset): each
    // level pushes one hardware LOOP frame and every body DMA's address
    // stepping is classified against the frame stack (doc §5.2). A
    // non-zero weight_off_step steps the body matmuls' W-domain B: the
    // per-iteration W-load reads block b_off + t·weight_off_step at the
    // region's block_addr, riding the innermost stepping level's frame at
    // the region's block pitch — the stepping frame's byte delta (the
    // plan stages the loop-stepped blocks and pitches the region to it,
    // doc §5.2). A level with no W-domain body matmul carries the knob
    // inertly (the golden's weight-offset threading only feeds W-domain
    // reads).
    // A persistent KV-cache / state write: store `m` rows of `src` into the
    // persistent `dst` region at row base = row_off + the runtime pos_offset
    // (`kv_pos = true`, the FLAG_KV_POS encoding). The cache is STACKED: one
    // tensor per layer (kc{li}/vc{li}, kv_heads*max_seq rows), KV group t
    // owning rows t*max_seq..(t+1)*max_seq. `row_off` is the static group
    // window (the unrolled decode / prefill writes); a looped CacheWrite
    // inside the prefill group loop instead sets `iter_step` (the group
    // pitch) and leaves row_off = 0 — the scheduler lowers that to a
    // FLAG_EXT_STEP_AUX DmaStore carrying the byte step in the uop's len
    // (doc §2.3), so the write window rides the group loop's iteration
    // counter. Top-level writes carry iter_step = 0. `kv_pos = false` (the
    // looped flash's packed ktr8g/v8g tile slice stores, doc §5.1) is the
    // plain region store at the static row_off — no runtime shift, dst a
    // scratch A8 region (contract: the chain completes before the KV frame
    // reads it).
    CacheWrite { src, dst, m, row_off, iter_step, kv_pos },
}
pub struct Subroutine { name: String, ops: Vec<PrimOp>, input: u32, output: u32 }
pub struct Program { model: String, seed: u64, tensors: Vec<Tensor>,
                     subroutines: Vec<Subroutine> }
// One named subroutine: a flat op list with its own input/output ids. A
// single-pass model lowers to one "main" subroutine; a cached model
// (lower_cached) lowers to ["prefill", "decode"]. All subroutines share the
// single tensor table (weights are model-level, created once — prefill and
// decode reference the same weight ids, the weight-seed invariant).
```

`Program` is the **single semantic source**: the golden interpreter, the
offchip plan, and the uop scheduler all walk the same op list, so they
cannot disagree about the dataflow. Every data movement is an op in the
list — `Extend`, `ScaleShift`, `Transpose` are explicit, and the scheduler
emits them 1:1 (it adds only *placement*: bank choice, DMA, A-store
evictions). In-place ops use `out == in1`. Lowerings:

- `MatMul{m,n,k}` -> `ensure_a8(cur)` + one `MatMul` (A8 × W -> Int32 C).
  `ensure_a8` moves a C producer into the A-bank byte domain: an Int32
  C region gets the quantizing `ScaleShift(shift_to_bits(k', 8))`
  (k' = the producer matmul's depth), an Int8-in-C region gets
  `ScaleShift(shift=0)` (the Int8 clamp — the identity for in-range
  values).
- `RmsNorm{m,n}` / `L2Norm{m,n}` -> **in-place** `Vec RmsNorm` / `Vec
  L2Norm` on an Int8-in-C region (`ensure_int8_c` inserts an `Extend` for an
  A8 producer, `ScaleShift` + `Extend` for an Int32 producer); the pipe
  latches each row before overwriting it.
- `RmsNormW{m,n}` -> the `RmsNorm{m,n}` lowering (same `ensure_int8_c`
  domain moves + **in-place** `Vec RmsNorm`) followed by one **in-place**
  `Vec Conv1D(K=1)` on the same C region carrying a `1 x n` Int8 weight
  (`wn{li}`, DMA'd into the A bank): `y[m][c] = clamp8(w[0][c] · x[m][c])`,
  the learned per-channel scale applied to the normalized activations. The
  weight is a vec-consumed raw-Int8 operand (not a matmul B operand), so it
  never sets the PE-array precision and never disturbs a sub-8-bit weight
  elsewhere.
- `Softmax{m,n}` -> `Vec Softmax(shift=14)` reading the **Int32 C row
  directly** (no pre-scale op) and writing Int8 bytes straight into the
  A bank.
- `SwiGLU{m,n}` (k2 = 2n) -> 5 ops: `G32 = X·Wg` (m×n×k2), `SiLU(G32)` in
  place — the gate accumulator stays Int32-in-C and rescales into the
  SiLU Int16 domain inside the lane by the canonical exponent
  `shift_to_silu(k2, weight)` (§2.2) — `U32 = X·Wu`,
  `ScaleShift(U32, shift_to_bits_stat(k2, STAT_ACT_RMS, weight,
  STAT_TARGET_U8))` -> Int8 `u8`, `SwiGLU(g32, u8)` -> Int8 (overwrites
  `u8`). There is **no Int16 intermediate tensor**: the gate quantization
  round trip that used to starve the SwiGLU product is gone, and both
  quantization shifts are the statistical calibration of §2.2 (the
  worst-case `shift_to_bits` over-shifts a k-deep accumulator by ~an order
  of magnitude and lands the result near zero).
- `FusedAttention{m,d,heads,kv_heads?,rope_dim?}` (d_h = d/heads) -> a
  **two-pass, per-head** expansion over the canonical shift triple
  (`lowering::attention_shifts`, shared by every lowering form — the
  flash paths receive it as parameters): `qkv_shift =
  shift_to_bits_stat(d, STAT_ACT_RMS, weight, STAT_TARGET_QKV)` — the
  Q/K/V projections quantize to a statistical Int8 target rms (the
  worst-case `shift_to_bits(d,8)` over-shifts the k=d accumulator by ~an
  order of magnitude, lands Q8/K8 at rms 0.7-5, and starves the softmax
  into a uniform, content-free row); `smx_shift = smx_shift(d_h, 1.0,
  1.0)` — the softmax temperature formula (doc §2.2's EXP_LUT
  effective-temperature match to `1/√d_h`; under the structural
  convention the qkv calibration equalizes the Q8/K8 rms, so the scales
  are 1.0 and the formula is the sharpness floor 0 at every supported
  head dimension — `d_h < 256`); and `o_shift =
  shift_to_bits_acc(O_PEAK_ACC_RMS, STAT_TARGET_Y8)` — the O accumulator
  quantizes to the residual-add domain by the peak-regime estimate
  (depth-independent, so decode's `k = max_seq` O matmul shares it).
  **Pass A** (per head `h`, no live Y):
  `Q_h = X·Wq[:, h·d_h..]`, `K_h = X·Wk[...]`, `V_h = X·Wv[...]` (each
  m×d_h, k=d; `b_off = h·d_h` selects the head's weight block), each
  followed by `ScaleShift(qkv_shift)` -> Int8. **GQA**
  (`kv_heads < heads`): the K/V projections run **once per KV group**
  `kv_h = h / (heads / kv_heads)` (at the group's first head) and are
  shared by the group's `heads / kv_heads` query heads — the K/V weight
  blocks are `kv_heads·d_h` wide and head `h` reads column
  `kv_h·d_h + [0..d_h)`. **RoPE** (`rope_dim` set): right after its
  quantization, each `Q8_h` and each group's `K8` is rotated **in place**
  by a single-shot `Vec RoPE` (n = d_h, `off2 = rope_dim`, position = row,
  `pos_offset = 0` — doc §4.3). Then the K^T
  re-pack chain on the *quantized* K8 — `Extend` (A->C), `Transpose`
  (C->C), `ScaleShift(0)` (C->A) — producing the A8 tensor `ktr8`;
  `S_h = Q8_h·ktr8` (m×m×d_h; B is the A->W re-pack of `ktr8`);
  `Softmax(S_h, smx_shift)` -> Int8 `P8_h`;
  `O_h = P8_h·v8` (m×d_h×m; B is the A->W re-pack of `v8`);
  `ScaleShift(o_shift)` -> Int8 `O8_h`. **Pass B** (per head):
  `Y += O8_h·Wo[:, h·d_h..]` into one **shared** Int32 C tensor `Y` (m×d):
  each head is its own (m, d, k=d_h) matmul over the HeadSliced `Wo`, and
  the scheduler zero-accumulates only the first head's write. A **wide** Y
  (d > pe_cols) is not a bank-wide row, so it gets a CSlot region: each
  head C-stores its `(m, n)` strips after computing, and heads after the
  first **C-load the running-sum strip before accumulating** (doc §4.2);
  a narrow Y accumulates in its C bank with zero C traffic. A final
  `ScaleShift(qkv_shift)` (the reuse — both are k=d accumulator shifts,
  and the O accumulator's residual-domain level sits within a factor of
  two of the qkv calibration's input-rms assumption) quantizes `Y` to
  the Int8 `y8` output (strip-scheduled for wide d).
  **Flash Attention** (`m > min(pe_rows, pe_cols)`,
  `ir::tiling::attention_fast_path` false): the same per-head expansion
  with the S/P middle **tiled** — the m×m `S_h`/`P8_h` matrices are never
  materialized. Query tiles `B_r = min(m, pe_rows, a_depth, c_depth)` rows
  and KV tiles `B_c = min(m, pe_cols, pe_rows, lanes, a_depth, c_depth)`
  cols (`attention_tiles`). The tile loops are **hardware loops** (plan
  Phase 7a/7b — O(1) ops per layer in `heads`/`n_q`/`n_kv`: the head loop
  wraps the KV tile loops): per KV group, the K projection at the tile's
  row window (`a_off = c·B_c`), the K^T re-pack chain and the V projection
  run **unrolled per KV tile** (RoPE's `pos` is a per-tile static constant
  — the ISA blocker: frame-stepped `pos` would need a per-frame pos delta
  latched at LOOP_BEGIN + a VEC_POST flag bit, plus padding every
  frame-stepping flash region to pitch d — ~heads× attention-scratch
  inflation, recorded as a follow-up), and each tile's K^T8/V8 quantize
  **slice-stores** into the packed group regions `ktr8g` `(kv_heads·blk_k,
  B_c)` / `v8g` `(kv_heads·blk_v, d_h)` via a top-level `CacheWrite`
  (`kv_pos = false` — the plain region store at the static `row_off`:
  group grp's tile `c` at rows `[grp·blk_k + c·d_h, +d_h)` /
  `[grp·blk_v + c·B_c, +B_c)`; the chain completes before the KV frame
  reads the region). The per-group block row counts `blk_k = g·R·d_h/B_c`
  / `blk_v = g·R` (R = max(m, d) — the 6a padding trick; head h's live
  window is `[h·R, h·R + m)`, dead rows pad m -> R) make the group
  frame's ONE byte delta `g·R·d_h` uniform across the ktr8g/v8g/q8g/o8g
  streams. Per head x query tile: the Q projection at `a_off = r·B_r` +
  quantization (+ RoPE at the tile's position base — unrolled, same
  static-`pos` blocker), the tile's slice-store into the packed `q8g`
  `(heads·R, d_h)` (head h's tile r at rows `[h·R + r·B_r, +B_r)`). The
  **head loop** — MHA (g = 1): one merged loop, count = heads, delta =
  R·d_h, streams = q8g/o8g at `row_advance` R + ktr8g/v8g at `blk_k`/
  `blk_v` (all four step the same byte delta); GQA: the group loop, count
  = kv_heads, delta = g·R·d_h, wrapping the head-in-group loop, count = g,
  delta = R·d_h, streams = q8g/o8g only (the packed KV regions never ride
  the head frame — they address non-linearly in a flat head index when
  g > 1, Decision 7) — carries the per-query-tile body: **Loop KV**
  (count = `n_kv`; streams = the packed `ktr8g`/`v8g` at `row_advance`
  `d_h` / `B_c` — the frame's ONE byte delta is the equal product
  `d_h·B_c` for both): the `S_ij = q8g·ktr8g` tile (B_r×B_c×d_h — the A
  operand is the packed q8g, a **cross-frame stream**: the A-load rides
  the head frame at the static `a_off = r·B_r` row window, B is the
  group's packed ktr8 frame-stepped at the tile's row base), the body
  `FlashSoftmax` (the online-softmax recurrence of doc §2.2 — the
  scheduler expands it into per-row uops carrying the `(m_i, l_i)` row
  state, doc §4.3), and the resident `O_acc += p8·v8g` matmul
  (B_r×d_h×B_c, `zero_acc = false` — the C bank's RMW-add carries the
  running sum across the KV iterations). The s/p8/o_acc intermediates
  are **shared per query tile across the head visits** — the per-visit
  freshness is the flash recurrence's own: the one-shot RESET clears the
  pipe's row state at every (re-)entry, the first tile's `alpha = 0`
  rescale zeroes the accumulator bank, and the golden's `FlashNormalize`
  drops the row state after each query tile (the next visit's first
  FlashSoftmax restarts at `(i32::MIN, 0)`). The scheduler **derives the
  state clear from the body** (no marker op): a `zero_acc = false` body
  matmul whose C is a body FlashSoftmax's `in2` → the one-shot registers
  the O_acc tenant on the score bank's **opposite** (xb = the pair of
  the S matmul's A bank — q8g rides the enclosing head frame, so the
  prediction is the body A-load's `stream_a_bank` row-0 bank, the 7a
  fixed-q8 form forcing the row-0 full tenant — and the body O mm's A
  operand p8 lands in the A bank paired with xb) and emits the
  `VEC_FLAG_RESET` uop before `LOOP_BEGIN` — no zero C-load: the first
  tile's `alpha = 0` rescale zeroes the untouched accumulator bank, and
  the golden reads the unproduced accumulator as zero. After each KV
  loop, one `FlashNormalize` VecOp (per-row uops: `q = recip32(2^32,
  l_i)`) writes the query tile's o8 rows into the packed `o8g`
  `(heads·R, d_h)` stream at the head block's static `pos = r·B_r`
  window (the whole-block write-back rides the head frame; the partial
  A tenant is A-stored + dropped per visit). Pass B (plan Phase 7b-2)
  is **Loop B** — one top-level loop (count = heads, delta = R·d_h,
  stream = o8g at `row_advance` R, `weight_off_step` = d_h) whose body
  is the single **wide-C RMW resident matmul** `Y += o8g_h·Wo[:,h]`
  (`zero_acc = false`, n = d > pe_cols — the C bank cannot hold a
  region row-wide): the per-(m, n)-tile strip pattern C-loads the
  running-sum strip from the zero-staged y region, RMW-adds the head's
  contribution, and C-stores it back (the top-level `c_accum` off-chip
  RMW, per iteration — no one-shot: iteration 0's C-loads read the zero
  staging, and the golden reads the unproduced `data[y]` as zero). Wo's
  HeadSliced pitch must equal the frame delta — the plan pads it to
  `max(R·d_h, d_h·prb(d, weight))`, so the gate requires
  `prb(d, weight) ≤ R`; a miss keeps the unrolled per-head Y matmuls
  (the A operand at the static `a_off = h·R`). The looped gate:
  `m % B_r == 0
  && m % B_c == 0` (exact tiles — the body shape is uniform), `B_c %
  beat == 0 && d_h % beat == 0` (the packed regions' strides
  beat-aligned: the frame step `row_advance·stride` = the golden's row
  base `row_advance·cols`), `(g·R·d_h) % B_c == 0` (blk_k integral),
  both body matmuls single-tile (the a/w/c slice depths), `d_h < 256`
  (the FS uop's d_h field); a miss keeps the unrolled per-tile
  expansion (Decision 3 fallback). Residuals: `heads·n_q·3` Q-chain
  ops + `kv_heads·n_kv·9` KV-chain ops (+1 RoPE each where present);
  pass B is O(1) via Loop B (the pitch gate's miss falls back to the
  unrolled per-head Y matmuls). The flash `o8` lands in the fast
  path's fixed-point domain
  (the shared depth-independent `o_shift = shift_to_bits_acc(O_PEAK_ACC_RMS,
  STAT_TARGET_Y8)`, doc §2.2); the two differ only by the quantization
  order (P8 vs full-precision P, per-tile vs one-shot). The flash path requires a
  **wide** Y (`d > pe_cols`): a narrow Y is bank-only and its m-tiles
  cannot be staged — narrow Y rides the fast path.
  The single-block fast-path expansion above is the **unrolled fallback**:
  its op (and uop ROM) count grows with `heads` + `kv_heads`. When the
  geometry allows (plan Phase 6a), `lower_attention` instead emits the
  **head-loop** form — O(1) ops per layer regardless of `heads`/`kv_heads`
  (the uop-ROM invariant; §5.2's loop op) — mirroring the GDN two-loop
  structure: **Loop A1** (count = `kv_heads`, the GROUP loop; streams =
  the packed `o8`/`v8` at `row_advance = g·R` and `ktr8` at `row_advance =
  K_rows`, `weight_off_step = g·d_h`) carries the per-group K/V chain
  (K mm, SS, RoPE, the K^T re-pack Extend/Transpose/SS -> `ktr8`, V mm ->
  `v8`) + the nested **Loop A2** (count = `g = heads/kv_heads`, the
  head-in-group loop; stream `o8` at `row_advance = R`, `weight_off_step
  = d_h`) carrying the per-head chain (Q mm, SS, RoPE, S mm, Softmax, O
  mm, SS -> `o8` write-back). `g = 1` (MHA) collapses: count = 1 pushes no
  frame, the group level IS the head level. **Loop B** (count = heads;
  pass B ALONE — the GDN loop-2 pattern) carries the single
  resident-accumulator matmul `Y += o8_h·Wo[:, h]` (`zero_acc = false`,
  the pre-frame zero C-load; a nested resident accumulator is unsupported
  — the zero C-load cannot run once per program at a nested level, so
  pass B is its own top-level loop); the final `y8` SS stays top-level
  after it. The packed streams use the pass's common pitch X — `R = max(m,
  d)` for Single (the GDN's common pitch), `P = max_seq / g` for the cached
  passes (plan Phase 6c: the plan's weight block pitch is ONE number shared
  across both cached subroutines — the Q/K/V W-loads ride the shared frames
  at it — and the decode's A1 frame delta is forced to `max_seq·d_h` by the
  stacked cache window, the A1 delta being `g·X`, so the cached pitch is
  P; head `h` owns rows `[h·X, h·X+m)`): `o8`/`v8` `(heads·X, d_h)` (A1
  steps both by `g·X`; `v8` is A1-only — the group's `g` heads share its
  V, read back through the inherited base), `ktr8` `(kv_heads·K_rows, m)`
  with `K_rows = g·X·d_h/m` (the A1 frame's ONE delta is the streams'
  common step `g·X·d_h`; the gate requires `m | g·X·d_h`). The per-head/
  per-group intermediates (q32/q8/s/p8/o32/k32/k8/k8c/ktr/v32) are
  **shared single tensors** (dead at the loop level — the 5d-4
  dead-tenant discipline, store-free eviction); the body RoPE ops are the
  DMA-free body-internal form (the SS-placed resident A tenant, rotated
  in place at its row offset); the S/O mm B-loads read `ktr8`/`v8` as
  whole region rows and ride A1 only (A2 is not their stream's level —
  `classify_dma` excludes it). The Q projection's W-load is the
  multi-level case: it rides BOTH stepping frames (A1 `g·d_h` + A2 `d_h` =
  head_id·`d_h` — the head's Wq block). The gate (per cache mode):
  **Single/Prefill** — `d <= pe_cols` + `d_h % beat == 0` + `m % beat == 0`
  (the packed streams' strides beat-aligned) + `m | g·X·d_h` + every body
  matmul single-tile (the a/w/c slice depths) + the RoPE single-strip
  (`rd <= d_h`, `d_h <= pe_rows`); the cached pass adds the X = P
  constraints (`max_seq % g == 0`, `max_seq >= g·d` — the wq/wo block pitch
  must EQUAL the frame delta AND cover the natural packed block `d·d_h`,
  and the prefill's m-row `o8` blocks fit P rows). **Decode** (plan Phase
  6c) — the same beat alignment at `max_seq` (`d_h % beat == 0`, `max_seq %
  beat == 0`), `max_seq % g == 0`, `max_seq >= g·d`, `d`/`max_seq <=
  pe_cols`, the depth floors (`d`, `d_h`, `max_seq` against the a/w/c slice
  depths + `pe_rows`; the O mm's `k = max_seq` single k-tile, the
  Transpose's C depth, the kc A-load), and the RoPE single-strip. The
  cached decode's A1 streams add the stacked `kc`/`vc` as READ-ONLY row
  streams (ra = `max_seq` — the group window; the K^T re-pack's `Extend`
  A-loads the cache window, whole region rows, and the decode's `ktr8` is
  `(kv_heads·d_h, max_seq)` at ra = `d_h`), the decode's `v8` becomes a
  (1, d_h) body-internal tensor (its O mm reads the V cache window), and
  the per-head Softmax carries `kv_mask` (`FLAG_KV_MASK`; the single-strip
  bound is exact — the column window starts at global column 0). A miss
  keeps the unrolled expansion above (prefill/decode) — bit-identical to
  the pre-loop schedules.
- `GatedDeltaNet{m,d,heads,weight,act}` (d_h = d/heads) -> a **two-pass,
  per-head** expansion around one hardware `Loop`. **Pass A** (per head
  `h`, single-shot, before the loop): `Q_h = X·Wq[:, h·d_h..]`,
  `K_h = X·Wk[...]`, `V_h = X·Wv[...]` (each m×d_h, k=d, `b_off = h·d_h`),
  each followed by `ScaleShift(shift_to_bits(d,8))` -> Int8 `q8`/`k8`/`v8`;
  the quantized key is L2-normalized **in place** (`Extend` A->C,
  `L2Norm` on the Int8-in-C region, `ScaleShift(0)` back to A) producing
  `k8n` (the normalized `k̂`, doc §2.2's row-wise `l2norm_row`). **The
  recurrence** is one `Loop { count: m, streams: [q8, k8n, v8, o8]
  (row_advance 1), weight_off_step: 0, body }` per head — an 11-op body (`m = d_h` rows, `n` per op):
  `p32 = S·k̂n` (d_h×1×d_h; the `c` output is fresh every iteration),
  `ScaleShift(p32, shift_to_bits(d_h,8))` -> `p8`,
  `Sub(v8 − p8)` -> `p8` in place (`p8 = −e`, the delta error),
  `corr32 = p8·k̂nᵀ` (d_h×d_h×**1** — a rank-1 outer product, the first
  k = 1 tile the array runs),
  `ScaleShift(corr32, shift_to_bits(1,8)=0)` -> `corr8`,
  `Add(corr8)` into `S` in place (`S ← S − e·k̂ᵀ`),
  `Extend(S)` -> Int32 `sc`, `Scale(sc, u)` in place (`S ← S ⊙ u/128`,
  the gated decay; `u` is one seeded Int8 draw per layer, `(g8+128)&0x7F` ∈
  [0,127], salt `2^32 + li` — never a matmul op index, so it cannot
  collide with a weight draw, doc §2.4),
  `ScaleShift(sc, 0)` back to A -> `S` (the decayed, quantized state,
  in place), `o32 = S·q8` (d_h×1×d_h), `ScaleShift(o32,
  shift_to_bits(d_h,8))` -> `o8` (the output stream, A-stored every
  iteration). The `d_h×d_h` Int8 state `S` is **unproduced** (the zero
  state): a body read of a tensor no op produces resolves to zero, and
  the scheduler one-time zero-loads the state region (doc §5.2). **Pass
  B** (per head): `Y += o8_h·Wo[:, h·d_h..]` into one shared Int32 C
  tensor `Y` (m×d, k=d_h) — the same protocol as FusedAttention pass B
  (the o8 regions are staged off-chip by the loop's per-iteration
  A-stores); a final `ScaleShift(shift_to_bits(d,8))` quantizes `Y` to
  the Int8 `y8` output. `PrimOp::Loop` stream semantics: each stream
  tensor is a `count × cols` A8 region whose row `t` is a flat `cols`-
  element slice, re-shaped by the consuming body op (a body `MatMul`
  operand re-shapes to `m·k`/`k·n` — a stream A reads `m` whole region
  rows, `k = cols`, plan Phase 5d-3; a body `Vec` READ operand requires
  `m·n == cols` — except a body `Extend` whose in1 is a stream (the looped
  decode's K^T re-pack reads the persistent cache): it reads `m` WHOLE
  region rows (`n = cols`, `m ≤ rows`, the region beat-aligned, plan
  Phase 6c); a body `Vec` stream OUT is the whole-block write-back,
  `n = cols` with `m ≤ rows` — one A-store of `m` whole rows — or the
  single-row form `m·n == cols`); a body `MatMul` `c` can never be a
  stream (the C write
  addresses bank (0,0) and cannot advance per iteration); a body `MatMul`
  with a non-stream `c` is fresh every iteration (zero-accumulation,
  doc §5.2). `Program::flatten_ops` (DFS pre-order: a `Loop` op, then its
  body, recursively) is the op-index basis for `golden::weight_draw`,
  `golden::fill_ext`, and `plan::weight_layout`, so matmuls nested in
  loop bodies get deterministic, reproducible seeds. The per-head
   expansion above is the **unrolled fallback**: its op (and uop ROM)
   count grows with `heads`. When the geometry allows (plan Phase 5d-4),
   `lower_gdn` instead emits the **head-loop** form — O(1) ops per layer
   regardless of `heads` (the uop-ROM invariant; §5.2's loop op). The
   gate: `CacheMode::Single` (a cached GDN's per-head persistent states
   don't fit one shared loop state), `d_h % beat == 0` (beat =
   `dma_bus_bits/8` — the packed stream's stride equals `cols`, so the
   frame step and the golden's row base agree), and every projection /
   recurrence matmul a single tile (`d <= pe_cols`,
   `d <= min(pe_rows, a/w slice depth)`, `m <= min(pe_rows, a/c slice
   depth)`). **Loop 1** (count = heads; streams = the packed
   `q8`/`k8n`/`v8`/`o8` — `(heads·R, d_h)` regions, `R = max(m, d)`,
   head `h` owning rows `[h·R, h·R+m)` — at `row_advance = R`,
   `weight_off_step = d_h`) carries pass A: the per-head projections
   with their stepping W-loads (`b_off = 0` — the frame steps the head
   block at the region's block pitch `B = R·d_h`, which the plan pads
   the HeadSliced weight regions to; the golden accumulates `h·d_h` into
   `b_off_extra`), the k̂ chain, the whole-block stream write-backs,
   and the nested time `Loop` above (the packed streams at
   `row_advance = 1` ride both frames: row base `h·R + t`). The per-head
   state `S` is ONE shared tensor: the nested level's one-shot zero
   A-load re-zeros it per head iteration, and its region is never
   written (the zero A-load reads zeros every pass — the golden resets
   the state to unproduced per enclosing iteration, the state scan
   above). The pass-A `x` operand rides the in-body iteration-invariant
   A-load (§5.2's plain-read path — re-loaded per head; the time loop
   clobbers its row-0 window). **Loop 2** (count = heads; stream = the
   packed `o8` at `row_advance = R`, `weight_off_step = d_h`) carries
   pass B alone — the single matmul `Y += o8_h·Wo[:, h·d_h..]` with the
   resident accumulator `Y` (`zero_acc = false`, the pre-frame zero
   C-load one-shot). The two loops are forced by the hardware: the
   compute pairs are pinned (A0↔C0, A1↔C1) and a resident
   accumulator's C tenant cannot survive a second body matmul on its
   bank (§5.2's single-matmul resident check) — pass B's pair must stay
   clean, so pass A lives in its own loop.
- `Relu2FFN{m,n,k}` (BitNet-style; in: m×k, out: m×k) -> 5 ops:
  `H32 = X·W_up` (m×n×k), `ScaleShift(shift_to_bits(k,8))` -> Int8 `h8`
  (in place on C), `Vec Relu2` in place on the same C region (the
  square/shift/clamp of §2.2), `ScaleShift(0)` (the Int8 clamp before the
  next matmul), `Y32 = h8·W_down` (m×k×n), and the final quantizing
  `ScaleShift(shift_to_bits(n,8))` -> the m×k `y8` output (the
  residual-friendly m×k shape).
- `BitNetFFN{m,d,ffn,sub_norm}` (gated SiLU FFN; in: m×d, out: m×d) ->
  the `SwiGLU` layer's 5-op gate/up chain (`G32 = X·W_gate`, in-place
  `Silu` with the canonical gate exponent, `U32 = X·W_up`,
  `ScaleShift` -> Int8 `h8`, `SwiGLU(g32, h8)` overwriting `h8`), then —
  with `sub_norm` — the `ffn_sub_norm` chain (`Extend` h8 -> Int8-in-C
  `h8c`, in-place `RmsNorm`, in-place `Conv1D(K=1)` with the `1 x ffn`
  raw-Int8 weight `ws{li}` (shift 1), `ScaleShift(0)` back to the A bank
  `h8d`), then the down projection `Y32 = down_in·W_down` (m×d×ffn) and
  the final quantizing `ScaleShift` with the canonical down shift
  `shift_to_bits_stat(ffn, hidden_rms, weight, STAT_TARGET_Y8)` —
  `hidden_rms` is the sub-norm path's post-norm magnitude
  (`SUBNORM_HIDDEN_RMS`) or the raw SwiGLU product's (`RAW_HIDDEN_RMS`) —
  -> the m×d `y8` output. Without `sub_norm` the down matmul reads the
  SwiGLU product `h8` directly (7 ops, no `ws{li}` tensor; 11 ops with it).
  The gate/up/down weights are `wg{li}`/`wu{li}`/`wd{li}`.
- `RoPE{m,d,heads,rope_dim,pos_offset}` (standalone; in: m×d A8) ->
  **one head loop** (`Loop { count: heads, streams: [(a, row_advance 0,
  col_advance d_h), weight_off_step: 0, body ]`): the body is a single
  single-shot `Vec RoPE` on the head's column block (n = d_h, `off1 =
  off_out = 0` — the column offset rides the frame stepping, `off2 =
  rope_dim`, `pos = pos_offset`; position = region row + pos_offset —
  doc §4.3). The uop count is O(1) in `heads` (one frame + one 3-uop
  body), not `heads` unrolled rotations.
- `ResidualSave{slot}` / `ResidualAdd{slot}` (slot-only, shape-
  preserving) -> the save resolves the running activation to the A-bank
  byte domain (`ensure_a8`) and pins it in the scheduler's slot table
  (no op); the add is a `Vec Add` (in place on the current activation,
  the saved tensor as in1). Slot existence and matching (m, n) are
  validated in `ModelGraph::validate`.

**Stateful KV-cache prefill + decode (`lower_cached`).** When a graph sets
`max_seq_len`, `lower_dispatch` routes to `lower_cached(graph, cfg,
prefill_len, max_seq)` (`prefill_len` = the graph's inherent `m`,
`input_shape().0`) and emits a `prefill` subroutine (`m = prefill_len`,
compute-bound) + a `decode` subroutine (`m = 1`, memory-bound) over **one
shared tensor table**. A `CacheMode` (`Single` / `Prefill{max_seq}` /
`Decode{max_seq}`) threads through the attention / GDN lowerings, with a
per-layer `m_override` shadowing each layer's `m` for the two cached passes.
Per Decision 9 there is **no per-layer cache opt-in**: when `max_seq_len` is
set, every `FusedAttention` gets a KV cache and every `GatedDeltaNet` a
persistent state.

The persistent regions — **stacked** KV caches `kc{li}` / `vc{li}`
(`kv_heads · max_seq × d_h`; KV group `t` owns rows `t·max_seq..(t+1)·max_seq`)
and per-head GDN states `s{li}_{h}` (`d_h × d_h`) — are interned by name
(`intern_persistent`): the prefill pass creates them and the decode pass finds
the same ids, so one region per layer is carried across runs in one `ext` image
(placed in the plan's contiguous persistent front block, doc §5.2). Stacking
the groups into one tensor per layer keeps the persistent footprint O(kv_heads)
and lets the looped prefill's group loop advance the write window with the
loop iteration (below). The harness enters `prefill` once at `pos_offset = 0`,
then `decode` once per step at the step's `pos_offset` (`prefill_len`,
`prefill_len + 1`, ...) — no reset between (doc §4.4/§4.7).

- **FusedAttention prefill** (`m = prefill_len`): when the attention head-loop
  fast path gates (doc §5.1's `lower_attention_head_loops`), the prefill rides
  the O(1) head loops and each group's rotated K / V are **looped `CacheWrite`
  body ops** into the stacked `kc` / `vc` caches: the store carries
  `iter_step = max_seq` (the group pitch) and lowers to a `FLAG_EXT_STEP_AUX`
  `DmaStore` (doc §2.3) whose per-iteration byte step is the uop's `len`, so
  iteration `t` writes group `t`'s window `t·max_seq..` at row base
  `pos_offset = 0`. The K write rides the k8 tenant right after RoPE (before
  the K^T re-pack chain's row-0 A-load); the V write needs a one-shot
  `v8o` quantize (the `v8` stream write-back re-quantizes `v32` for the O
  matmul's B and drops its bank tenant). The unrolled fallback (gate miss)
  keeps the single-pass expansion with top-level `CacheWrite`s carrying the
  static `row_off = kv_h · max_seq` window — bit-identical schedules.
- **FusedAttention decode** (`m = 1`): when the decode head-loop gate passes
  (doc §5.1's `lower_attention_head_loops` — the X = P pitch, `max_seq % g ==
  0`, `max_seq >= g·d`, beat alignment, depth floors), the decode rides the
  same O(1) A1/A2/pass-B head loops as the looped prefill: the stacked
  `kc`/`vc` windows and the K^T re-pack ride A1 as READ-ONLY row streams
  (ra = `max_seq`; the re-pack's `Extend` A-loads the whole group window —
  the new row included, the `CacheWrite K8` right before it committed),
  `ktr8` re-shapes to `(kv_heads·d_h, max_seq)` (the A1 write-back stores the
  re-packed window at ra = `d_h`, step `d_h·max_seq` = the A1 delta), the
  per-head chain carries the **masked Softmax** (`FLAG_KV_MASK`, single-strip),
  and the O mm reads the group's V-cache window instead of `v8` (the decode's
  `v8` becomes a (1, d_h) body-internal tensor the aux-step CacheWrite rides
  directly — no one-shot `v8o`). The K/V cache writes are the same
  `FLAG_EXT_STEP_AUX` stores as the prefill (m = 1 row, the same group-pitch
  step), riding the runtime `pos_offset` via `FLAG_KV_POS`. The decode
  `o_shift` is the shared depth-independent `shift_to_bits_acc(O_PEAK_ACC_RMS,
  STAT_TARGET_Y8)` — the `k = max_seq` O matmul needs no context-window-
  fixed shift of its own. A gate miss keeps the unrolled form
  (bit-identical schedules): per-head `Q8 = X·Wq[:,h] + ScaleShift + RoPE(pos
  = 0)` (the runtime `pos_offset` port supplies Q's position; the cached K
  rows carry their own baked-in positions); per-KV-group `K8`/`V8` projections
  + RoPE (pos = 0); `CacheWrite K8 -> kc` **before** the V projection (same
  eviction reason) with the static stacked window `row_off = kv_h·max_seq`
  folded into the store's address, `V8 -> vc` after; `Extend(kc -> k8c, m =
  max_seq, pos = kv_h·max_seq)` re-packs the window (the `pos` field is the
  in1 row window the scheduler folds into the A-load's off-chip source
  address) -> `Transpose` -> `ScaleShift(0)` -> `ktr8`; then `S = Q8·ktr8` (1
  × max_seq), `Softmax` carrying **`FLAG_KV_MASK`**, and `O = P8·vc` with
  `b_off = kv_h·max_seq` (the re-pack W-load's base reads the group's window;
  the masked P8 tail contributes 0).
- **Decode mask geometry.** The hardware `FLAG_KV_MASK` compares a uop-**local**
  column `j` against `pos_offset + v_m` (doc §4.3), which is exact only when
  the uop's column window starts at global column 0. The decode softmax is
  therefore **single-block**: `lower_cached` validates `max_seq <= pe_cols`,
  and the wide-strip / flash paths are not lowered for a cached program
  (prefill is validated to `prefill_len <= min(pe_rows, pe_cols)`, so it always
  rides the fast path; the flash + KV-cache combination bails with a clear
  message). `lower_cached` also validates `1 <= prefill_len <= max_seq`.
- **GatedDeltaNet** is unchanged except the per-step state `s` becomes a
  persistent shared region (`intern_persistent`): the scheduler A-loads it
  before the loop frame and `a_store`s it **unconditionally on `ext_written`**
  after (a decode run inherits the prefill's staged flag but must re-store its
  updated state), so the state carries across runs in one `ext` image. The
  golden needs no change — the end-of-run persistent write-back and the
  zero-init / persistent-fallback body reads (doc §5.3) already cover it.
- **Deferred: loop bounding.** `FLAG_LOOP_KV_TILES` (runtime KV-tile trip-count
  bounding to `ceil((pos_offset + m) / B_c)`) is deferred: masking alone already
  gives correctness, and decode sweeps all `max_seq` tiles (wasteful for early
  steps, cheap for late ones). Revisit if decode throughput matters.

Scale shifts (`ir::fp::shift_to_bits`): a k-deep Int8×Int8 accumulator has
|acc| ≤ k·127², so `shift_to_bits(k, out) = clamp(ceil_log2(k·16129) + 1
− out, 0, 31)`. The uop `shift` field is 5 bits (0..=31), matching the
clamp, so the quantization shift always fits and a matmul's k is bounded
by the tile geometry below, not the shift field.

### 5.2 Plan & scheduler — `Program + HwConfig -> (TensorPlan, Schedule)`

**Offchip tensor plan** (`plan::build_plan`): contiguous, 4-byte-aligned
byte layout, regions assigned in tensor-id order (deterministic
addresses). For a cached (`lower_cached`) program the **persistent KV/state
front block** comes first: the persistent tensors' regions, contiguous at the
front of `ext` in tensor-id order, **step-invariant** `ext_addr` and sized only
by `max_seq_len`/`d_h`/`heads`/`kv_heads` — never by `m` (the cache is the
same size whether prefill or a decode step runs). `[state_block_base,
state_block_end)` records the block for the golden write-guard (doc §5.3). Then,
in tensor-id order: the model input (`Dense`, row-major `stride = cols` bytes),
every weight (`Dense` for a single consumer, `HeadSliced` when several
matmuls consume head slices of it — FusedAttention: `heads` blocks of
`k × d_h` elements, block `b_off/off_step`; a loop-body matmul under a
`weight_off_step ≠ 0` level stands for its whole block set
`b_off + t·weight_off_step`, and the region's per-block address step is
then padded to the hardware **frame pitch** `B` — the common per-iteration
byte step of every DMA riding the frame: the stepping level's streams'
uniform `row_advance·beat_pad(cols) + col_advance`, rounded up to at least
the natural block size `block_rows·packed_row_bytes(block_cols)` and to a
beat multiple, so the stepping W-load DMAs step the same delta as the
stream DMAs (one delta per frame; the lowering packs the loop's streams at
this pitch, `B % B_inner == 0`. Pitch `0` = the natural block size — every
pre-existing region keeps its addresses bit-identically), bit-packed at the
consuming matmul's weight precision (a weight row of `cols` elements is
`packed_row_bytes(cols, precision)` bytes — Int8 = 1 byte/element, Int4 =
2/byte, Ternary = 4/byte; a W tensor no matmul consumes — the Conv1D
weight rows — keeps the raw Int8 byte layout), every other A8 intermediate
(`ASlot`: one A-store row per region row; the row pitch is
`beat_pad(cols)` — the width-limited A-store writes `cols` data bytes plus
zero padding to the beat width), every wide C intermediate
(`cols > pe_cols`: the strips a narrow bank cannot hold bank-wide), and
the C-domain final output (`CSlot`: one
C-store row per region row; each row is split into **beat-aligned per
n-strip slots** — strip `i` (of `n_tiles = ceil(cols/n_t)`,
`n_t = min(cols, pe_cols)`) occupies `beat_pad(n_t·4)` bytes, the last
slot `beat_pad(last·4)`; the row pitch is the sum of the slots). The slot
padding bytes are never re-read as data. `Region::elem_off(cfg, r, c)`
resolves an element's byte offset for every layout (the e2e tests read
the staged output through it).

Block-pitch consistency spans **every stepping consumer of a weight tensor across
all subroutines** (plan Phase 6c): a cached program's `prefill` and `decode`
subroutines share the weight tensors (one shared tensor table — `intern_weight`
dedupes by name), so their stepping frames must agree on ONE block pitch or the
plan bails. The looped attention's cached passes satisfy this by packing the
head streams at the common pitch `X = P = max_seq/g` (doc §5.1): the decode's
A1 frame delta is forced to `max_seq·d_h` by the stacked cache window (the
`kc`/`vc` streams step `max_seq` rows per group iteration), the A1 delta is
`g·pitch`, and the `wq`/`wo` block pitch (`P·d_h`, A1 delta `g·P·d_h`, A2
delta `P·d_h`) and `wk`/`wv` block pitch (`max_seq·d_h`) all compose into the
two subroutines' frames at the plan's per-frame canonical pitch. The gate the
geometry must pass for this: `max_seq % g == 0`, `max_seq >= g·d` (the `wq`/`wo`
pitch must EQUAL the frame delta AND cover the natural packed block `d·d_h` —
no ISA escape: the aux step is store-only), and the prefill's m-row `o8`
blocks fitting P rows (`m <= P`, `m | max_seq·d_h`).

**Tiling** (`ir::tiling::matmul_tiles`, shared with the DSE): **all three
dimensions tile** — `m_t = min(m, pe_rows, a_depth, c_depth)`,
`n_t = min(n, pe_cols)`, `k_t = min(k, pe_rows, a_depth, w_depth)`, with
exact last tiles (no padding). The tile `(m_t×n_t×k_t)` fits one bank
pair, and the C bank accumulates over the k-tiles of each
`(m-tile, n-tile)` before the strip is stored (the scheduler's 3D loop
below). A **live** C output that has an off-chip region (the model output,
or a wide row: `cols > pe_cols`) **may** m/n-tile — the strips are
C-stored to the region and the strip-scheduled consumer C-loads them back
(doc §4.2); a live C **without** a region (narrow, bank-only) cannot
m/n-tile (nothing would re-stage a tiled one): `m > m_t` or `n > n_t`
with a regionless live dst is a hard error. Any C output's k may still
tile. The 5-bit `shift` field (0..=31)
matches the `shift_to_bits` clamp, so the quantization shift always fits.
`vec_fit` checks the vec ops the same way: the elementwise ops
(ScaleShift/SiLU/SwiGLU/Extend/Relu2/Add/Sub/Scale) **strip-schedule**
and fit any region width (the strip is at most `pe_cols`/`pe_rows` wide,
C-/A-loaded from the region). `Conv1D` fits `m <= c_depth` (the
per-column delay state is pipe-local, so the m rows must fit one C sweep)
and single-shots at `n <= min(pe_cols, pe_rows)` (the C read + the
mirrored-A-bank weight rows, one A slice per column), n-strips for
`n > pe_cols` (like the elementwise ops — the columns are independent),
and rejects the one unexpressible case `pe_rows < n <= pe_cols` (the
weights need one A slice per column and the bank-only C input cannot be
strip-loaded). The row-reduction ops (RmsNorm, L2Norm, Softmax) **also**
fit any region width: `n <= pe_cols` keeps the single-shot bank bounds (RmsNorm/
L2Norm C-read fit; Softmax C-read + A-write fit), and `n > pe_cols` runs the
wide multi-strip protocol (doc §4.3) — bounded only by the 54-bit dividend
(RmsNorm: `n < 2^14`; L2Norm mirrors the bound) and non-degenerate bank
geometry. Softmax rejects the one
unexpressible case `pe_rows < n <= pe_cols` (bank-only C input, no A column
offset). Transpose reads/writes whole bank rows and keeps the bank-width
bounds (the (n,m) output fits). `attention_fit` is the
FusedAttention-specific rule (doc §5.1's per-head lowering): it requires
an **Int8 array** (`weight_bits >= 8`) — the Int8 A->W re-pack operands
(K^T8/V8/O8) would be truncated into 4-/2-bit W slices on a narrower
array; the live-C
intermediates (Q/K/V32, S, P, O32) must fit one m/n tile each
(`m ≤ pe_rows` and `m ≤ pe_cols` for S/P, `d_h ≤ pe_cols` for QKV);
`d` is **unbounded** — the per-head Y matmuls (m, d, k=d_h) n/k-tile, and
a wide Y stages its strips in the CSlot region — and the quantized
A-stored regions (q8/k8/v8/o8, p8, ktr8) need `m ≤ pe_rows` and
`d_h ≤ min(pe_rows, a_depth, c_depth)`. The QKV reduction (`k=d`), the O
projection (`k=m`), and the Y projections (`k=d_h`) k-tile like any other
matmul. These m bounds bind the **fast path** only (`m ≤ min(pe_rows,
pe_cols)`, `attention_fast_path`): beyond it the **Flash Attention**
tiling (`attention_tiles`: query tiles `B_r`, KV tiles `B_c`, doc §5.1)
keeps the S_ij/P8 tiles, the per-tile q8/o8 A-stores and the
bank-resident O_acc within the banks — the m×m S/P matrices are never
materialized and `m` is bounded only by the off-chip regions, plus
`d_h ≤ vector_lanes` (the single-chunk flash rows, doc §4.3),
`m ≤ a_depth` (the head's (m, d_h) o8 tenant) and a **wide** Y
(`d > pe_cols` — a narrow Y is bank-only and its m-tiles cannot be
staged).

**Scheduling** (`scheduler::schedule`): a sequential uop program — no
DMA/compute overlap is emitted (the hardware's bank-conflict masks still
guard every launch, so the emitted program is correct by construction).
Prefix: `SELF_TEST` + `HARVEST` (doc §9.3). Then, per Program op:

- *tenants & liveness* — the six banks hold tenants (A regions, W weights,
  C regions); `alive(t, i) = last_use(t) > i`. An **A bank is
  multi-tenant**: it may hold several row-tenants at once, each owning a
  disjoint row range `[row_off, row_off + rows)` within the A slice depth
  (a uop addressing the bank carries the tenant's row offset — §2.3); a
  typical layout is a residual slot co-located above a matmul's A
  operand. C and W banks hold a single tenant by construction (their
  traffic always works from bank row 0). Live C tenants never leave
  their C bank (at most 2 live C regions); dead C is silently
  overwritten; nonzero `a_off`/`c_off` are not expressible (the tile
  reads/writes bank address (0,0)) and are rejected. Evictions happen
  DURING op `i`, whose remaining operands may still read the evicted
  tenant (the B re-pack, a non-direct A-load): an A tenant is therefore
  evicted as dead only when `last_use(t) < i` (op `i`'s own use counts
  as live — it gets the lazy A-store instead of a bare clear).
- *compute pair* — `COMPUTE_TILE` with dst `C{0,1}` reads the **paired**
  `A{0,1}`/`W{0,1}` banks (pair 0 = W0/A0/C0, pair 1 = W1/A1/C1). Pair
  choice: (1) the dst C tenant's pair (accumulation pins it), (2) the
  pair whose A bank holds the A operand full (direct use), (3) pair 0,
  (4) pair 1, else bail.
- *A operand* — used directly from its A bank when the bank holds the
  full region **at bank row 0**, `m ≤ m_t`, **and** `k_tiles == 1` (the
  tile reads bank address (0,0), slices `0..k_t'` — a k-tiled A cannot be
  shared across k-tiles without a C-bank reload); otherwise the bank's
  row-0 window `[0, m_t)` is evicted *surgically* (only the tenants whose
  row range overlaps it; a co-located tenant above the window stays
  resident), the region is staged (A-stored from the tenant's row offset
  into its `ASlot` — the **lazy A-store**) and the A sub-tile is A-loaded
  per (m-tile, n-tile, k-tile) with a strided load (`cols = k_rows`,
  `stride = region stride`) at bank row 0.
- *B operand* — a weight W-loads its sub-tile per (n-tile, k-tile)
  (`rows = k_rows`, `cols = n_t'`, strided at `(k_off, n_off)` inside the
  block; HeadSliced: block `b_off/off_step`), at the weight tensor's own
  packing (`flags[1:0]`, §4.2 — the sub-tile's column byte offset is
  `col · weight_bits / 8`); an A8 B (the A->W re-pack,
  e.g. the attention `ktr8`/`v8`) is A-stored first, then W-loaded from
  its `ASlot` (row pitch = the beat-padded slot, `cols = n_t'` data
  bytes) as a raw Int8 byte stream (the re-pack operands are Int8 and
  must never truncate into 4-/2-bit W slices — `attention_fit` requires
  an Int8 array for FusedAttention for exactly this reason).
- *vec op* — an elementwise op with `n > pe_cols` (ScaleShift, SiLU,
  SwiGLU, Extend) strip-schedules over its staged region: per
  `(m_off, n_off)` strip (`m_s = min(m, c_depth[, a_depth])`,
  `n_s = min(n, pe_cols[, pe_rows for the A side])`) it C-loads (or
  A-loads) the strip into the bank at (0,0), runs the pipe over the
  strip, and strip-stores the result (A-store for an A8 output, C-store
  for a C output, in place to the same slot for SiLU). An op with
  `n <= pe_cols` runs bank-wide over its resident rows, addressing each
  bank's tenant at its row offset (the uop carries the per-bank offsets,
  §2.3); a new A dst tenant is placed by the tiers below. The strip
  paths always work at bank row 0 (their loads/stores are pinned there).
  Transpose is always bank-wide.
  The row-reduction ops (RmsNorm, L2Norm, Softmax) **also** fit any
  width: `n <= pe_cols` runs the single-shot bank-wide op, and `n > pe_cols`
  runs the **wide multi-strip protocol** (doc §4.3) — a per-row (`m = 1`)
  sequence of flag-mode uops, `RESET`, then `C-load + ACCUM` per strip
  (RmsNorm/L2Norm strip width `pe_cols`; Softmax
  `min(pe_cols, pe_rows)`), `COMPUTE` once (L2Norm with the constant `2^40`
  dividend), then `C-load + (ACCUM_SE) + (APPLY) + store` per strip. The
  per-row body is rolled into one hardware loop (`LOOP_BEGIN`/`LOOP_END`,
  doc §4.4) only when every DMA in the body shares the same byte `delta`
  (RmsNorm/L2Norm: always — one C stride; Softmax: only when the C and A
  regions share a row stride) and `m >= 2`; otherwise it is emitted per
  row, unrolled.
  `Relu2` is in place on C and follows the in-place SiLU shape (bank-wide
  when `n <= pe_cols`, strip C-load/in-place C-store otherwise). `Add`
  (two distinct A banks, in place on the `dst` bank) runs bank-wide when
  `n <= pe_cols` (the resident dst rows read their in1 from the other
  bank; each operand is addressed at its own tenant's row offset — `dst`
  at `row_off_a`, `in1` at `row_off_asrc` — and the sum overwrites the
  `dst` tenant's rows) and strip-schedules otherwise (per strip: A-load
  in2 into the dst bank, A-load in1 into the other bank, run the pipe,
  A-strip-store). If `in1`'s tenant sits in the `dst` bank it is
  re-loaded at the other bank's row 0 first (stage it, drop the dst-bank
  copy). `Sub` is the Add mirror (same banks, same bounds,
  `y = clamp8(in1 − in2)`). `Scale` is in place on C (like Relu2):
  bank-wide when `n <= pe_cols`, strip C-load/in-place C-store otherwise;
  the factor `u` rides the uop's `scale_u` slot.
  `Conv1D` (in place on C, `K` taps 1..=4) pins the `K×n` Int8 weight
  region (a W tensor) in the **A bank mirrored on the src C bank**
  (C0 ↔ A0, C1 ↔ A1): the V_WL preamble reads the weight rows out of
  that bank, so the tenant must sit at the mirrored bank's row 0
  (single-shot) or at the strip's row 0 (strip path). It is
  **single-shot** when `n <= pe_cols && n <= pe_rows` (x resident at row
  0 of the src C bank — the m rows fit one C sweep; the weights preload
  at row 0 of the mirrored A bank) and **strip-schedules** otherwise
  (per `n_s`-wide strip: A-load the strip's K weight rows into the
  mirrored A bank, C-load the x strip, run the pipe in place on the C
  bank, C-store the strip — the output region may be the x region
  itself, each strip's C write landing after the strip's last C read).
  In place is legal for every `K`. The mirrored-bank rule is
  two-sided: while the conv pipe runs, the core's `vec_mask_q` holds the
  mirrored A bank (a concurrently launched A-store would otherwise
  collide with the V_WL's weight reads through the `vec_a_rd > a_store`
  raddr priority); while the weights' A-load is still running, the
  sequencer's bank-conflict mask for the Conv1D uop includes that same
  A bank (its `need` mask ORs in the mirrored A bit), so the conv cannot
  launch before the weight load retires.
  `RoPE` is **single-shot** (doc §4.3): when the tensor's full region is a
  full tenant at bank **row 0** and column 0 (the RoPE uop forces its row
  offsets to 0 — its `w1`/`w5` slots carry the FREQ class / `rope_dim` /
  `pos`) **and the region is not staged yet**
  (`!ext_written` — the bank is then the sole authoritative copy; a staged
  region is canonical off-chip, and a full re-store after the in-bank
  mutation could clobber newer columns held by a *partial* tenant of the
  same tensor in the other bank), the uop runs in place in the bank with
  zero DMA. Gated off (partial tenant, or already staged), it goes through
  the strip path: stage the region, A-load the (m, d_h) sub-view to bank
  column 0, run the pipe, A-strip-store the sub-row.
  **Staging invariants:** a strip path stages its operand(s) *before*
  choosing/evicting a bank (an eviction of a bank holding the sole
  unstaged full tenant of an operand not needed later would drop the
  data; a staged full tenant evicts store-free), and an in-bank op that
  rewrites the *whole* dst row at region width (Add, Sub, SwiGLU) marks
  the region dirty (`ext_written = false`) so the next eviction or the
  finalize re-stores it.
  **Flash ops** (`FlashSoftmax`/`FlashNormalize`, doc §5.1's tiled
  expansion) are expanded into **per-row uops** (`m = 1`, one query row
  each — the `(m_i, l_i)` row state rides the pipe's state file across
  them, doc §4.3). `FlashSoftmax`: the first uop of a query tile emits a
  `VEC_FLAG_RESET` launch (clears the state file), registers the O_acc
  tenant in the score tile's **opposite** C bank, and the per-row uops
  read their score row from the S bank (which must not move across the
  KV tiles — a moved S bank bails, the rescale would target the wrong
  bank) and rescale the O_acc row on the opposite bank (the uop claims
  both C banks in the sequencer's `need` mask and the core's `vec_mask`,
  the Conv1D third-bank pattern); the P8 tile A-stores to a `place_a`
  tenant. `FlashNormalize` writes the head's single (m, d_h) o8 A
  tenant at `row_off + pos + r` (one tenant the per-tile uops write
  their query rows into) — **placed above the row-0 A-operand window**
  `[0, m_t)` that every matmul A-loads into (the *A operand* rule
  below evicts only tenants overlapping that window surgically, so a
  tenant at row 0 would have its first query tile's rows physically
  overwritten by the next query tile's A-loads; `place_a_windowed`
  first-fits at a row base >= `pe_rows`, evicting the previous head's
  (A-stored) o8 to reuse the rows across heads).
- *3D tile loop & zero-acc* — for each `(m-tile, n-tile)` the k-tiles run
  as `A-load, W-load, COMPUTE_TILE` triples accumulating in the C bank
  (the A sub-tile is re-loaded per n-tile, the W sub-tile per m-tile —
  the price of the single C bank pair); `zero_acc` is set on the first
  k-tile of a fresh strip only. A pass whose C bank already holds the
  same output (FusedAttention's per-head Y matmuls) **never**
  zero-accumulates: when the output is a wide C (a CSlot region), the
  strip is **C-loaded first** (`rows = m_rows`, `cols = n_t'` words,
  strided to `(m_off, n_off)`) so every k-tile adds on top of the
  running sum; a narrow Y has no region and accumulates in the bank
  with zero C traffic. Afterwards, a C output that has a region
  (the model output, or a wide live intermediate) is stored
  width-limited per strip (`rows = m_rows`, `cols = n_t'` words) into
  its slot at `(m_off, n_off)` (row pitch = the region stride); a
  narrow live C intermediate is never stored (it stays in its bank).
- *loop op* (`PrimOp::Loop`, doc §5.1) — loop levels frame **recursively**
   (a nested body `Loop` pushes its own `LOOP_BEGIN`/`LOOP_END` inside the
   enclosing body, up to `LOOP_DEPTH` frames; the golden executes them the
   same way). **Body class:** every body op is single-tile and
   in-bank — a body `MatMul` is one m/n/k tile at zero offsets with a
   C-domain `c` that is **narrow** (`n ≤ pe_cols` — the exception is
   the wide-C RMW form below), non-stream, and unique
   per body matmul (a fresh-C matmul zero-accumulates every iteration —
   zero_acc = true; cross-matmul C accumulation is inexpressible between
   iterations. A zero_acc = false resident accumulator (the in-loop
   pass B `Y`, the flash `O_acc`: the golden's per-iteration C reset
   excludes it, it carries across iterations) is schedulable at level 0
   — the plan gives it a zeroed CSlot region and a pre-frame one-shot
   C-load zero-initializes its bank tenant, the compute's zero-acc flag
   clears so the C bank's RMW-add branch carries (plan Phase 5d-2).
   The **wide-C RMW form** (plan Phase 7b-2 — the looped flash's Loop
   B: n > pe_cols, the C bank cannot hold a region row-wide) skips the
   one-shot: the body is the per-(m, n)-tile strip pattern (C-load the
   running-sum strip from the zero-staged region, RMW-add, C-store back
   — the top-level `c_accum` off-chip RMW, per iteration), its A must
   be a stream (the per-m-tile A sub-tiles ride the frame at their
   static row window) and its B a W-domain weight (the head block rides
   the stepping frame at the region's block pitch), k single-tile,
   level 0 only. A nested level bails — the exception is the flash
   dual-bank form below
   (plan Phase 7b: its RESET-derived one-shot needs no C-load and is
   nestable). A **multi-matmul body** is allowed only in the flash
   dual-bank form (plan Phase 7a): a body FlashSoftmax consumes the
   accumulator (its `in2`), the one-shot's RESET variant registers the
   O_acc tenant on the score bank's opposite (xb — no zero C-load: the
   first tile's `alpha = 0` rescale zeroes the bank; the CSlot
   requirement drops), and the other body matmul's C (the S tile) lands
   on the score bank, the accumulator's opposite (the body FS emission
   checks the banks meet) — any other second body matmul bails),
   with an A8 `a` and a **stream** or **weight** `b`: a non-stream A is
   a resident full bank tenant at row 0 (direct use) — or, plan Phase
   5d-4 (the looped GDN's `x`), a **plain-read** body tensor whose
   region the one-shot staged: the in-body iteration-invariant A-load
   (mask `DMA_FRAME_STEP_NONE` — the region address steps with no
   frame) re-loads it at row 0 every iteration, the body clobbering its
   row-0 window (the nested time loop's state sits there); a **stream** A
   (plan Phase 5d-3 — the GDN pass B `o8` read-back) in-frame A-loads
   its `m` whole region rows (`k = cols`, beat-aligned region:
   `cols == stride`) at bank row 0 of the matmul's compute pair; the
   stream A may belong to an ENCLOSING frame (plan Phase 7b — the
   looped flash's packed `q8g` rides the head frame into the nested KV
   body), at the static `a_off` row window: the A-load rides every frame
   whose level streams it (`classify_dma` on the full frame stack) and
   reads the region rows `[a_off, a_off + m)` of the frame-stepped block
   (validated: the window fits the region; the golden's base-threaded
   view mirrors it); a
   stream B is W-loaded per iteration from its region (the frame steps
   it) — the single-region-row reshape (`k·n == cols`) or, plan Phase
   6a (the looped attention's ktr8/v8 read-backs), whole region rows
   (`n == cols`, the view is `k` rows; the region is beat-aligned:
   `cols == stride`); the B stream may belong to an ENCLOSING level (the
   ktr8/v8 ride the group frame and are read by the head-in-group body —
   the B-load rides every frame whose level streams it, `classify_dma`
   runs on the full frame stack); a W-domain B is
   W-loaded per iteration from the block at `block_addr(b_off)` — a
   `weight_off_step ≠ 0` level's head blocks step at the region's block
   pitch, riding EVERY active `weight_off_step ≠ 0` frame (plan Phase
   6a — the looped attention's Q projection sits two levels under the
   group frame: the W-load's step is the sum over the ridden frames,
   `Σ iter_f · delta_f` = the head's block) (the W-load's step equals the
   streams' step: one delta per frame; an A8 re-pack B would need an
   in-frame A-load and a column-stream B bails — the k-tiled body
   matmul lands with Phase 3c); a body `Vec` is
   `ScaleShift`/`Add`/`Sub`/`Extend`/`Scale`/`RoPE`/`L2Norm`/
   `Softmax`/`Transpose`/`FlashSoftmax`/`FlashNormalize` only (the other
   strip-scheduled kinds are unrollable only outside a frame) and
   `vec_fit`-bounded; the
   body
   `Softmax` (plan Phase 6a — the looped attention's per-head s -> p8;
   Phase 6c carries the decode's `kv_mask`) is the single-strip C-read
   -> A-write form (in1 resident C, out A8; the pipe's Softmax VEC_POST
   mode — the row max/sum/exp run internally; `FLAG_KV_MASK` rides the
   body uop like the top-level one — the single-strip bound is exact,
   the column window starts at global column 0); the body
   `FlashSoftmax` (plan Phase 7a — the looped flash's KV-tile
   online-softmax) is the dual-C-bank form: the per-row uops read their
   score row from the S bank (the body S matmul's C — stable across the
   KV iterations; a moved S bank bails), rescale the O_acc row on the
   opposite bank (pre-registered by the one-shot RESET — no RESET inside
   the frame), and place the P8 tile at row 0 of the A bank whose
   compute pair is the O_acc bank (so the body O matmul's C drain lands
   on the accumulator); `ext_addr` carries the accumulator width d_h;
   the body `FlashNormalize` (plan Phase 7b — the looped flash's
   per-query-tile o8 write-back, a body op of the ENCLOSING head loop)
   reads the O_acc row from its C bank (the pipe's held (m_i, l_i) row
   state carries from the KV loop's last FlashSoftmax), quantizes it,
   and writes the m rows into the packed o8 stream at the static `pos`
   row window — the whole-block write-back (n == cols) as ONE per-tile
   A-store at the frame-stepped address (the classification steps it
   with the head frame; the partial A tenant is dropped after the
   store); the `Transpose` (the K^T re-pack) is the C -> C two-bank
   form (src ->
   the opposite bank, writing `v.n` rows at row 0 — the forced dst
   eviction is silent: every body C intermediate is dead at the loop
   level, `last_use = 0`); the body `L2Norm` (plan Phase 5d-4 — the looped
   GDN's k̂ row norm) is in place on C (`out == in1`) and single-strip
   (`n <= pe_cols`): the pipe runs the row-scale divider internally, the
   same single-strip form as the top-level path. A body `RoPE` (the head loop) is in place
   (`in1 == in2 == out`), rotates its column stream's (m, n) head
   block at the iteration-0 column 0 (`off1 = off_out = 0` — the
   column offset rides the frame stepping, `col_advance`), and bails
   inside an enclosing frame (its bank one-shots emit directly into
   the uop stream and would step with the enclosing frame). The
   body-internal form (plan Phase 6a — the looped attention's per-head
   q8 / per-group k8) is the frame-safe one: in1 is the SS-placed
   resident A tenant (an earlier body op wrote it — the validation
   scans the body for the producer), and the emission is ONE vec uop
   at the tenant's row offset (no DMAs, no placement, no one-shots) —
   the pipe rotates it in place; the region is never written (the
   body-internal tensor is dead at the loop level, the bank tenant is
   authoritative). **Pre-loop one-shots**
   (first-use order): each stream read is staged (an A-store of a resident
   tenant, if any) and its bank copy dropped — a bank-resident row cannot
   advance with the frame; the per-iteration stream DMAs read the
   region. A level-0 loop then drops its **dead tenants** — a tenant no
   op at or after the loop references, recursing into the body
   (`referenced_from`, stricter than the top-level `last_use`): its rows
   are free for the loop's placements, and dead means dead — no lazy
   A-store. The dead check is stream-aware for loops: a body-internal
   tensor (no top-level reference) is dead at its enclosing loop, so a
   nested eviction drops it store-free instead of A-storing dead body
   data inside the frame. **State detection:** a body `A8` READ that is produced nowhere — not a
   top-level input/output, not a stream (of this level OR an enclosing
   one — plan Phase 7b: the packed `q8g` rides the head frame into the
   KV body, frame-stepped real data, never zero state), and not written
   by an *earlier* body op (body order — a tensor the body re-writes in
   place, like the decayed state, still counts, its first use being the
   read) — is the
   **loop state** (unproduced ⇒ the golden resolves it to zero). Each
   state must fit `rows ≤ a_depth` and `rows + cols ≤ a_depth` (its stream
   co-location) and is A-loaded **once** into a bank **row-0 full tenant**
   before the frame (`loop_live`, so it never evicts mid-body). Because
   both the state (row 0 of one A-bank, stream above) and the body
   intermediates (row 0 of the other) need row 0, the scheduler first
   frees the state's row-0 window `[0, rows+cols)` in **both** A-banks
   (an `evict_a_range`): a live, full, *unstaged* tenant blocking it (a
   pinned residual — full at wide geometries, partial and non-blocking
   at narrow ones) is A-stored off-chip and re-loaded by its later
   consumers; staged/partial/dead tenants clear store-free — the loop's
   own body-read input (`x`: no top-level reference, dead at the loop)
   is one of the latter — its staged region is canonical and the
   in-body A-load re-reads it every iteration. **Body
   emission** (iteration-0 addresses): a body `MatMul` uses its A tenant
   directly at row 0 in the A bank's own compute pair (a **stream** A —
   plan Phase 5d-3 — in-frame A-loads its `m` whole region rows at row
   0, the frame stepping the region address; an enclosing-frame stream A
   — plan Phase 7b — reads its static `a_off` row window of the
   frame-stepped block), W-loads the stream
   B row per iteration (one region row re-shaped to (k, n): bank row `i`
   takes bytes `[i·n, i·n+n)` — stride `n`), and zero-accumulates the C
   (fresh every iteration); a body `ScaleShift` reads the src C bank and
   writes the A dst — an A tenant of the same tensor already resident is
   **overwritten in place** (the state's decay write-back) with no new
   placement, and a *stream* out is always a partial tenant A-stored per
   iteration (its bank rows packed into region row `t` — or, the
   whole-block write-back (plan Phase 5d-3), `m` whole rows packed
   contiguously into `m·cols` bytes); the body `Softmax` (plan Phase
   6a) is the ScaleShift arm's shape (src C bank, dst A bank — a
   body-internal out like the fast path's `p8` is a full tenant with no
   DMA; a stream out the partial A-stored write-back); a body
   `Transpose` rotates src C bank -> the opposite bank (writing `v.n`
   rows at row 0, the forced dst eviction dropping only dead body
   intermediates); `Add`/`Sub` are
   in place (`out == in2`, the resident state) with `in1` either a stream
   (A-loaded per iteration into the src A bank, co-located *above* the
   dst tenant — the two A banks must differ) or a body-produced bank
   tenant read in place; `Extend` (resident A8 → C — the looped decode's K^T re-pack instead A-loads its STREAM in1, the cache's whole region rows at the frame-stepped address, plan Phase 6c) and `Scale` (in place
   on C) are the single-shot forms; a body `RoPE` A-loads its column
   stream's (m, n) head block into a partial tenant, rotates it in the
   pipe (dst = src at the tenant's row offset), and A-stores it back —
   both DMAs ride the frame (delta `col_advance`), and after the frame
   the region is canonical (the tenant is dropped). The body-internal
   form (plan Phase 6a) skips all of it: the SS-placed resident tenant
   is already in the bank — ONE vec uop at the tenant's row offset, no
   DMAs, no placement (frame-safe at any nesting depth). **Framing:** with `count ≥ 2` the body
   rolls into one `LOOP_BEGIN(count, delta)` / `LOOP_END` frame. Every
   body DMA's address stepping is classified against the frame stack
   (`classify_dma`): a DMA rides frame `f` iff its tensor is a stream of
   `f`'s level (step = `row_advance · stride + col_advance` — a column
   stream steps by its `col_advance` within the region rows), and rides
   no other frame — the uop's `flags[7:4]` EXCLUDE mask (doc §2.3) keeps the hardware's
   `Σ iter_f · delta_f` equal to the golden's base-threaded offset; a DMA
   no pushed frame steps is iteration-invariant (`DMA_FRAME_STEP_NONE`
   when frames are active, the default 0 otherwise). Each frame's `delta`
   is the common step of its riders (`frame_delta`; mixed steps bail —
   the riders must share one region pitch). `count == 1` emits the body
   unframed (no frame; the enclosing frames still step its DMAs). The
   golden's `run_loop` mirrors the classification for its stream bases:
   a nested level chains the enclosing levels' inherited addresses for
   tensors the level does not re-stream (the ktr8/v8 read-backs ride the
   group frame only — the MHA inlining exposed the fall-through where an
   enclosing-level stream read at a nested level pinned to block 0; the
   GDN re-streams every tensor at every level and never needed it). The
   single-level GDN body's DMAs are all stream DMAs riding the one frame
   (masks 0, delta `beat_pad(d_h)`), so its encoding stays bit-identical
   to the pre-mask schedules. **Nesting:** a nested level's one-shots
   (stream staging, zero A-loads) emit into the enclosing frame's body —
   they run per enclosing iteration, right before the nested frame, so a
   tenant an enclosing body op produces is staged fresh every pass. They
   carry `DMA_FRAME_STEP_NONE` (a fixed-region address must not step with
   the enclosing frame, or the state zero A-load would re-zero a different
   region per iteration). A nested body's loop *state* re-zeros per
   enclosing iteration to match: the golden resets the nested state
   tensors to unproduced (zero) at every enclosing iteration, running the
   same state scan the scheduler runs (`loop_state_tensors`, doc §5.2
   — both excluding the enclosing levels' stream tensors, plan Phase
   7b), so the hardware's per-enclosing-iteration zero A-loads and the
   golden's reset agree. A nested body may only write tensors
   its own level streams or reads in place: the enclosing scans treat
   nested levels as opaque, so a cross-level A8 write would be
   misclassified as zero-initialised state (it bails).
- *placement & evictions* — a new `rows`-row A tenant is placed in five
  tiers that mirror the legacy single-tenant eviction preference
  *exactly* (so every pre-existing schedule is byte-identical) before the
  new co-location: (1) a completely free bank, at row 0; (2) a bank whose
  tenants are ALL dead (the legacy score-0 class — it must beat a merely
  staged bank, which keeps a live-staged tenant like the model input
  resident); (3) a store-free bank (every tenant already staged or
  partial, so clearing it costs no A-store — the legacy score-1 class),
  at row 0; (4) first-fit in a free row range of an occupied bank (A0
  before A1) — the co-location; (5) evict the cheaper bank (worst tenant
  by dead > staged/partial > live-unstaged) at row 0. An A eviction
  A-stores each live, full, unstaged tenant **from its row offset**; a
  matmul evicts only its row-0 A window `[0, m_t)` (`evict_a_range`), so
  a co-located tenant above the window survives and is itself lazy-A-
  stored (from its row offset) when the op needs the region staged.
  W tenants always evict (re-loadable from offchip).
- *output* — the model output is stored at the end: A8 via A-store
  (re-stored when an in-bank op — Add, SwiGLU — marked the region
  dirty after it was staged, doc above), strip-scheduled when
  `n > pe_cols` (per strip a width-limited A-store, `cols = min(n,
  pe_cols)` — a full beat is always written, but its pad bytes are
  byte-disabled, so a sub-row store never clobbers the row's live bytes
  — column-offset A-stores never exist), C-domain via the per-strip
  C-stores above. A C-domain output that a *producing* op already staged
  off-chip per strip — a matmul (per `(m,n)` tile) or a **wide** RmsNorm/
  L2Norm (per row strip) — is marked stored and the finalize full-region
  C-store is **skipped**: the C bank holds one `pe_cols`-word row at a
  time, so a store wider than `pe_cols` would read zeros past the bank
  row. A narrow in-place RmsNorm/L2Norm output (the C bank still holds the
  whole row) is stored width-limited from the bank, `cols = region cols`.
  Then `HALT` (sticky).

Output: `Schedule { uops: Vec<MicroOp>, est_cycles: u64, subroutines:
Vec<ScheduledSubroutine> }`. The uop stream is laid out as **contiguous, gapless
HALT-terminated segments** — the `subroutines` table: segment 0 is always
`boot` (`SELF_TEST + HARVEST + HALT` at `start_pc = 0`), then one segment per
`Program` subroutine (`main`, or `prefill` + `decode` for a cached program),
each recording its `start_pc` (the `start_at` entry, doc §4.4). `Schedule::verify`
checks the table covers the whole stream (contiguous, non-overlapping, gapless,
boot first, every segment HALT-terminated). `est_cycles` is a documented
*estimate* for reporting (`sdac verify` prints it
next to the DSE prediction and the measured run; the DSE itself uses its own
per-layer roofline, doc §6 — it must not depend on this crate): per
uop, the 2-cycle FETCH+WAIT plus the busy cycles — compute
`k_t + 2·m_t + pcols − 1` (§4.1 full-width stream);
ScaleShift/SiLU/SwiGLU/Extend/Relu2/Add/RoPE `m·ceil(n/lanes)`;
RmsNorm/L2Norm (legacy) `m·(2·ceil(n/lanes)+54+32)` (two chunk passes + the
54-step division + the 32-step `isqrt` — the L2Norm dividend `2^40` still
takes the 54-bit divider); Softmax (legacy) `m·(3·ceil(n/lanes)+33)` (three
chunk passes + the 33-step division); the wide-strip modes bill per uop —
`RESET` 0, `ACCUM`/`ACCUM_SE`/`APPLY` `ceil(n/lanes)`, `COMPUTE` `54+32`
(RmsNorm/L2Norm) or `33` (Softmax) — so a
rolled wide row sums to the same per-row cost; Transpose `m·n`; A-load
`rows·cols + rows·(1 + ceil(cols·8/bus)) + 8`; A/C-store
`rows·ceil(cols·row_bits_elem/bus) + rows + 8` (width-limited by the uop
`cols`: `row_bits_elem` = 32 for a C bank, 8 for an A bank); SELF_TEST
`4·(pe_rows·a_depth + pcols·w_depth + pe_cols·c_depth)`; HARVEST `pcols`.

### 5.3 Golden reference — `golden::run`

A Rust interpreter over `Program` (the exact `ir::fp` formulas, i64
intermediates). The run is **image-backed**: `golden::run(&Program,
&TensorPlan, &[u8]) -> Vec<i32>` reads the model input and every weight
block straight out of the staged off-chip image — the same bytes the
hardware's DMA loads, at the plan's region addresses (packed weight
blocks unpacked at the tensor's precision, HeadSliced blocks at their
`block_addr`) — so a bundle whose image carries staged GGUF weights
(doc §5.4) verifies against exactly those weights.
`golden::run_seeded(&Program, &HwConfig)` is the convenience path for the
`.toml` flow: it stages the image with `golden::fill_ext` (the seeded
`ir::rng` draws by tensor id / Program op index) and delegates, and is
what every e2e test compares against bit-for-bit. A `PrimOp::Loop` runs
its `body` `count` times, re-shaping each stream tensor's region row `t`
(a flat `cols`-element slice) into the consuming op's view (a body
`MatMul` operand to `m·k`/`k·n` — a stream A reads `m` whole region
rows, `k = cols`, plan Phase 5d-3 — a body `Vec` READ operand to `m·n`,
required to equal `cols`; a body `Vec` stream OUT writes the whole
block, `n = cols`, or the single-row form). Two loop rules keep the
golden in lock-step
with the scheduler's frame: (1) a body `MatMul` with a **non-stream** `c`
is **fresh every iteration** — the interpreter resets the C output before
each iteration's body (the zero-accumulation contract, doc §5.2; the
hardware zero-accumulates the body C at iteration 0's launch and the
frame's per-iteration relaunch), so accumulation is only *within* one
iteration — **except** a resident accumulator (`zero_acc = false`, plan
Phase 5d-2), whose C the reset excludes: it carries across iterations
(the scheduler's pre-frame zero C-load zero-initializes its bank tenant,
the compute's zero-acc flag clears); and (2) a body READ of a tensor
**produced nowhere** (the loop state) resolves to **zero** — the golden
zero-fills such operands
(`body_view`), mirroring the scheduler's one-shot zero A-load of the state
region. Nested loops are executed recursively, and the scheduler frames
them recursively (each level pushes its own frame, doc §5.2): a nested
level's state re-zeros at every enclosing iteration — the golden resets
the nested state tensors to unproduced before each pass, mirroring the
scheduler's per-enclosing-iteration zero A-loads.

The golden mirrors the cached prefill/decode flow (doc §5.1) with a runtime
`pos_offset` argument: `golden::run(&Program, &TensorPlan, &mut [u8],
pos_offset)` runs the `main` subroutine and `golden::run_sub(..., sub_idx,
pos_offset)` runs one subroutine by index. The cached flow runs `prefill` once
at `pos_offset = 0`, then `decode` once per step at the step's `pos_offset` —
against the **same** `ext` image, whose persistent KV/state regions carry the
cache across steps. `pos_offset` feeds RoPE's angle base (`row + pos_offset`),
the KV-mask bound (`col >= pos_offset + m`, `FLAG_KV_MASK`), and `CacheWrite`'s
row base (the golden merges `src`'s rows into `dst`'s view at row
`row_off + pos_offset` — a loop-body CacheWrite at
`row_off + iter · iter_step + pos_offset`, the group window the aux-step
store writes; `dst`'s view is the produced value, else a persistent ext read,
else zeros). At
the end of every run the golden writes **every produced persistent tensor** back
to its region (guarded to the plan's persistent front block, doc §5.2), so the
cache carries across subroutine runs in one image. A decode step's persistent
state body reads resolve through the same `body_view` fallback: a body read of a
persistent tensor this run has not produced reads its staged region — the state
a previous step stored (zero-init for the first run's prefill).

### 5.4 Compiled model bundle — `.sdac-bin`

`bundle::Bundle` packs a compiled artifact into one self-contained file:
the resolved `HwConfig`, the `ModelGraph`, the `TensorPlan`, the uop
stream, the input embeddings, and the staged off-chip image. The
container is hand-rolled little-endian:

```text
magic      7 bytes: "SDACBIN"
version    u32 = 1
count      u32
sections   count x (kind u32 | byte_len u64 | payload)
  1 hw_config    JSON      4 uops         u32 count + LE u32 words
  2 model_graph  JSON      5 embeddings   rows*cols i8 bytes
  3 tensor_plan  JSON      6 weights      the staged ext image
```

The `weights` payload is exactly what `golden::fill_ext` stages (input
draws + `weight_draw` blocks, packed per layer) — the image is the
authoritative weight source for a run, and the image-backed golden
(doc §5.3) reads it back. `Bundle::compile_gguf` stages a GGUF model's
requantized tensors into the same image (the mapping and the orientation
conversion are doc §7): each mapped weight tensor is dequantized,
requantized per-tensor (absmax), transposed from the GGUF's
`[in_features, out_features]` orientation into the program's
`(rows = k, cols = n)` row-major layout, and packed at the plan's block
addresses (HeadSliced tensors split into their per-head blocks); tensors
absent from the file keep their seeded draws. (The one exception is a
learned per-channel norm vector — an `RmsNormW` layer's `1 x n` weight, or
a `BitNetFFN` sub-norm's `1 x ffn` `ws` weight (`ffn_sub_norm`)): the GGUF
stores these as the 1-D `[n]` vector, which stages into the `1 x n`
`Conv1D(K=1)` operand as-is — a single row needs no transpose. The graph
carries `RmsNormW` only for the norm sites whose `*_norm.weight` the file
has (and `BitNetFFN.sub_norm` only when `ffn_sub_norm.weight` is present),
so a model without those weights compiles exactly as before.) The container
format is
unchanged. The `Program` is **not** stored (it is a pure function of the
graph): the
loader recomputes it via `lowering::lower_dispatch` — the single-pass
`lower` when the graph declares no `max_seq_len`, the cached `lower_cached`
(prefill + decode) when it does (doc §5.1) — and verifies the stored plan
against `build_plan(program, cfg)`, re-decodes and verifies the uop stream
(`Schedule::verify`), and bounds-checks every section against the
recomputed shapes. The dispatch is a pure function of `(graph, cfg)`, so the
load-time recomputation derives the same program the compile-time path lowered
(`Bundle::compile` and `compile_gguf` both go through it). `sdac compile
--max-seq-len <N>` overrides the graph's declared context window (switching to
the cached lowering); `--seq-len` is the `.gguf` prefill-length knob (default
128), and for a `.toml` model the prefill length is the model's own `m` —
passing a conflicting `--seq-len` is an error. Unknown section kinds are skipped
(forward compatibility).

---

## 6. `sdac-dse`

Candidate sweep: `pe_rows, pe_cols ∈ {2,4,8,16,32,64}` (rows ≤ cols allowed),
`{weight,act,acc}_sram_kb ∈ {16,32,64,128,256,512}`, `dma_bus_bits ∈
{32,64,128,256,512}`; derived: `vector_lanes = pe_cols`,
`fifo_depth = next_pow2(max(4, pe_rows))` (the drain holds up to `pe_rows` acc
words, so the C-fifo is at least that deep),
`spare_pe_cols = max(1, pe_cols/8)`, `spare_sram_rows = max(1, total_rows/8)`.
The array precision is fixed by the model (the widest weight precision used,
one precision mode per build) — not a sweep dimension.

**Area model** (µm², then `/ routing_utilization` = die area; must be ≤
`max_die_area_mm2 * 1e6`):

```
pe_area  = (rows*cols + rows*spare_cols) * pe_area_um2(precision)
           * (1 + spare_overhead_factor * spare_cols/cols)
sram     = total_sram_bits * sram_bit_area
           * (1 + spare_sram_rows / total_rows)
           # total_rows = pe_rows*a_depth + phys_cols*w_depth + pe_cols*c_depth
vec      = lanes * std_cell_area_um2 * 32
           + pe_rows * 64 * std_cell_area_um2
           # the Flash Attention row-state register file (§4.3): pe_rows
           # entries x 64 bits (m_i/l_i per query row), unconditional
fifo     = fifo_depth * (pe_rows*8 + phys_cols*wbits + pe_cols*32) * sram_bit_area
router   = rows*cols*2 * std_cell_area_um2 * 8
die      = (pe + sram + vec + fifo + router) / routing_utilization
```

**Cycle model** (per layer — the layer's standard lowering, §5.1, scored
without running the scheduler, which the DSE must not depend on):

```
tiles: the §5.2 3D tiling (m_t/m_tiles, n_t/n_tiles, k_t/k_tiles)
compute  = Σ over (m,n,k) sub-tiles (k_j + 2·m_j + pcols − 1)   # §4.1
           + the vec counts from §4.3
           # FusedAttention flash path: the matmul families tile at the
           # B_r/B_c query/KV-tile geometry (exact last tiles — the
           # per-tile overhead is real: the streams sweep the full
           # physical width per tile); the vec counts are the §4.3
           # flash rows (FS 3 per query row per KV tile, FN 34 per query
           # row) + one RESET uop per query tile
dma_bytes: MatMul n_tiles·m·k + m_tiles·k·packed_row_bytes(n, weight) + 4·m·n
           # A re-loaded per n-tile, W re-loaded per m-tile (the 3D
           # lowering, §5.2; the W rows are bit-packed at the layer's
           # weight precision, §2.2); the C output is counted
           # unconditionally (it is stored only for the model output —
           # approximation);
           SwiGLU 2·n·m + 2·(2n)·packed_row_bytes(n, weight) + m·n;
           FusedAttention (fast path, m <= min(pe_rows, pe_cols))
               m·d + 2·d·(packed_row_bytes(d, weight)
               + packed_row_bytes(kv_d, weight)) + 2·m·(d + kv_d)
               + (2·heads−1)·4·m·d if d > pe_cols
               # Wq/Wo full width, Wk/Wv at the GQA projection width
               # kv_d = kv_heads·d_h (kv_d = d without GQA); Q/Y per
               # head, K/V per KV group; wide-Y CSlot strip traffic
               # (head 0 C-stores, later heads C-load the running sum;
               # §5.1 pass B);
           FusedAttention (flash path)
               m·d + the same weight terms + 2·heads·m·d_h
               + 2·kv_heads·m·d_h + (2·heads−1)·4·m·d if d > pe_cols
               # per head the o8 tile's store + reload for pass B (the
               # flash head's output stream — the m×m S/P never cross
               # the boundary); per group the K^T8/V8 tile stores +
               # reloads (counted once per group although every query
               # head of the group reloads them); the q8 tile traffic
               # rides the in-chip re-pack approximation;
           GatedDeltaNet 3·heads·m·d
               + 4·heads·d·packed_row_bytes(d_h, weight) + 5·m·d + m·d
               # A input (q/k/v per head), Wq/Wk/Wv/Wo (d×d_h each per
               # head), the loop streams (v, k×2, q, o per step), the
               # final y8;
           Relu2FFN m·k + k·packed_row_bytes(n, weight)
               + n·packed_row_bytes(k, weight) + m·k;
               # X, W_up + W_down (packed), Y
           BitNetFFN m·d + 2·d·packed_row_bytes(ffn, weight)
               + ffn·packed_row_bytes(d, weight) + m·d (+ ffn if sub_norm)
               # X, W_gate + W_up (packed), W_down (packed), Y, and the
               # 1 x ffn raw-Int8 sub-norm weight when sub_norm
           RmsNorm/L2Norm/Softmax 0  (in-chip re-pack traffic is not counted)
           RoPE/Residual* 0  (in-bank passes)
dma      = max(⌈dma_bytes/(bus/8)⌉, ⌈dma_bytes/offchip_bytes_per_cycle⌉)
layer    = max(compute, dma) + 2·nops
```

with `sub = m_tiles·n_tiles·k_tiles` and `nops` = the standard 3D
lowering's uop count (MatMul: `3·sub + (1 if output) + 3`; SwiGLU:
`6·sub + 3`; RmsNorm/L2Norm/Softmax: `2`; FusedAttention (fast path):
`heads·(3·Σsub + 11)
+ 3`, plus `(2·heads−1)·ty_subtiles` for a wide Y (d > pe_cols: one C
DMA uop per (m,n) strip, per head — C-store, and C-load of the running
sum for heads after the first), plus inline RoPE `heads + kv_heads`
(one in-bank uop per Q head and per K group), minus the GQA
`kvn = 2·sub_tq + 8` uops each of the `heads − kv_heads` group followers
skips (the K/V matmul uops + the re-pack/quant chain);
FusedAttention (flash path, `B_r`/`B_c` = the `attention_tiles`
geometry, `n_q`/`n_kv` the tile counts):
`heads·(3·sub_q + 1 + n_kv·(3·sub_s + 1 + 3·sub_o) + 1 + n_q + 3·sub_y)`
+ `kv_heads·n_kv·(6·sub_k + 7)` + `3` (per head: the Q projection
sub-tiles + SS q8, the per-KV-tile loop S+FS+O, FlashNormalize, the
RESET per query tile, pass B's Y; per group: the KV-tile re-pack chain —
K/V projections, quant, K^T re-pack, the re-pack DMAs; program-op level
as the fast path — the per-row FS/FN expansion is the scheduler's and
its cost rides the compute term: `3` per query row per KV tile for
FlashSoftmax, `34` per query row for FlashNormalize); Relu2FFN:
`3·sub_u + 3·sub_d + 5` (the two matmuls + the Relu2/SS chain);
BitNetFFN: `6·sub_u + 3·sub_d + 3` (+ `4` with `sub_norm`) — `sub_u` the
gate/up tile count and `sub_d` the down tile count (the two input
projections + the down projection at `3·sub` each), the SwiGLU pipe
chain (SiLU/quantize/SwiGLU + the final SS), and the sub-norm chain
(Extend/RmsNorm/Conv1D/SS = `4`);
GatedDeltaNet: `heads·(9·psub + 6 + 4 + 16·m + 2 + 3·wsub) + y_c_nops + 1`
(the three projection matmuls at `3·psub` each — `9·psub`, the six
quantization/normalization chain uops, the loop prelude: three stream
A-stores + the state zero A-load = `4`, the rolled body `16·m` (5 DMAs +
3 computes + 8 vec per step), the `LOOP_BEGIN`/`END` frame = `2`, the
pass-B matmul `3·wsub`, the wide-Y C-strip `y_c_nops = (2·heads−1)·m_tiles·n_tiles`
when `d > pe_cols`, and the final `y8` SS = `1`). The GDN formula counts
uop EXECUTIONS of the standard (unrolled) lowering — a frame's body runs
`count` times, so the gated head-loop form (doc §5.1, plan Phase 5d-4)
has the same execution count; its uop ROM, however, is O(1) per layer
(one body per loop, not one per head), which is what `uop_rom_report`
sizes (the O(layers) invariant);
standalone RoPE: `3·heads`; ResidualAdd: `3` (A-load both, add,
A-store); ResidualSave: `0`) — A-load/W-load/compute per sub-tile,
plus the program frame). The model total is `Σ over layers`;
deliberately pessimistic, but every candidate is scored with the same
formula, so the ranking is consistent.

`explore(model, tech, constraints) -> Report`: evaluates all candidates,
rejects infeasible (area or tile fit) with a reason, selects minimum total
cycles, emits JSON + Markdown (per-layer roofline table, area breakdown,
top-10 candidates, TOPS, energy, TOPS/W from the `TechSpec` energy model).
`constraints: Option<&HwConstraints>` pins candidate parameters
(`pe_rows`, `pe_cols`, `{weight,act,acc}_sram_kb`, `dma_bus_bits`): each
pinned grid field collapses that grid dimension to the pinned value (pins
need not sit on the grid — tile fit and the area budget still decide
feasibility, and the infeasible error names the pinned fields), and a
pinned `spare_sram_rows` overrides the derived default on every candidate.
`None` sweeps the full grid.

TOPS = `2 * Σ(m*n*k) / (total_cycles / freq)`;
energy = `Σmac*pe_energy(p) + sram_bits*8*sram_access_energy_pj/32 +
dma_bytes*offchip_byte_energy_pj`; TOPS/W = TOPS / (energy / (total_cycles/freq)).

---

## 7. `sdac-cli`

```
sdac design --model <model.toml|model.gguf> --tech <tech.toml> --out <hw_config.toml>
            [--model-name NAME] [--seq-len N]
            [--pe-rows N] [--pe-cols N] [--weight-sram-kb N] [--act-sram-kb N]
            [--acc-sram-kb N] [--dma-bus-bits N] [--spare-sram-rows N]
    # DSE (optionally pinned, doc §6) -> hw_config.toml + <out>.report.{json,md}
    # (.gguf: the graph is extracted from the metadata at --seq-len token rows)
sdac generate --config <hw_config.toml> --out-dir <build_rtl/> [--uops N]
    # DSE-free: builds the NPU DAG, emits *.sv + arch_summary.md
    # (+ verilator --lint-only -Wall --sv when Verilator is on PATH)
sdac compile --model <model.toml|model.gguf> --config <hw_config.toml>
             --out <model.sdac-bin> [--model-name NAME] [--seq-len N]
             [--max-seq-len N]
    # graph + config -> Bundle (plan + uops + staged image, doc §5.4)
    # (.gguf: the requantized tensor weights are staged into the image;
    #  --max-seq-len: cached prefill + decode lowering, doc §5.1)
sdac serve --bundle <model.sdac-bin> [--backend auto|jit|interp] [--cap N]
    # line-oriented JSON requests on stdin -> {"output": [...], "cycles": N}
    # on stdout; each request is one cold boot (MBIST + harvest + run)
sdac verify --bundle <model.sdac-bin> [--backend ...] [--cap N]   (hidden)
    # run the bundle on the NPU harness, bit-exact vs the golden model
```

`design` flow: load model+tech (`.toml` or `.gguf`) -> `dse::explore` with
the optional `HwConstraints` pins -> write the config + reports.
`compile` flow: load model+config -> `Bundle::compile` (lower -> plan ->
schedule -> stage the off-chip image; `.gguf`: `Bundle::compile_gguf`
additionally stages the requantized tensor weights) -> one
`.sdac-bin` artifact. `compile` and `verify` both report the uop ROM usage
(`scheduler::uop_rom_report`: the total uop count + the per-subroutine
breakdown, e.g. `617 uops (boot 3, prefill 309, decode 305)`) — the uop
ROM is provisioned to the schedule's uop count, so this is the number the
loop lowerings keep **O(layers)** (doc §5.1/§5.2). The lower goes through
`lowering::lower_dispatch` (doc §5.4): a graph with `max_seq_len` (from the
`.toml` or `--max-seq-len`)
lowers to the cached prefill + decode program, else single-pass. `--seq-len`
is the `.gguf` prefill-length knob (default 128, stamps the graph's `m`); for
a `.toml` model the prefill length is the model's own `m` and a conflicting
`--seq-len` is an error.
`verify` flow: load bundle -> `golden::run` (the image-backed golden over
the bundle's staged image, doc §5.3) -> `Harness::run_to_halt` ->
compare the output tensor bit-for-bit -> report (the uop ROM usage,
cycles, DSE prediction, utilization, DMA/SRAM/MAC counters). Mismatch =
hard error with the first diverging offset. `serve`/`verify` pick their
cycle-sim backend from `--backend`, falling back to `SDAC_SIM_BACKEND`
(`auto` default).

GGUF weight staging: a bundle's `weights` section is the authoritative
weight source for a run, and for a `.gguf` model `compile` stages the
requantized tensors into it (`Bundle::compile_gguf`), printing a
`staged N/M weight tensors from the GGUF` summary (the fallback list when
some tensors are absent). The mapping: each block's `wq/wk/wv/wo` <-
`blk.{i}.attn_{q,k,v,output}.weight` (fallbacks: the merged
`attn_qkv.weight`, split along the output dimension into q | k | v, and
`attn_out.weight`); `Relu2FFN`'s `wu/wd` <- `ffn_up.weight` (fallback
`ffn_gate.weight`) + `ffn_down.weight`; `SwiGLU`'s `wg/wu` <-
`ffn_gate.weight` + `ffn_up.weight`; `BitNetFFN`'s `wg/wu/wd` <-
`ffn_{gate,up,down}.weight` (plus `ws` <- `ffn_sub_norm.weight` when the
layer carries the sub-norm — the 1-D `[n_ff]` vector, staged as the
raw-Int8 `Conv1D(K=1)` operand); the block index `i` counts attention
and FFN weight layers in graph order. The LM-head epilogue (the graph's
last two layers: a norm + the head matmul — what GGUF extraction emits
when the file carries `output_norm.weight` and a head table) maps onto
the top-level tensors: the norm's `wn` <- `output_norm.weight`, the
head's `w` <- `output.weight` (untied) with the tied `token_embd.weight`
as fallback — the `[in, out]` staging transpose yields
`head[i][v] = emb[v][i]`, i.e. `logits = cur · embᵀ` (the tied table
needs no special orientation). A trailing matmul without a preceding
norm is not an epilogue; its weight keeps its seeded draw.

The FFN weight precision follows the file: when a block's
`ffn_gate`/`ffn_up`/`ffn_down` are all the BitNet fork's type 36
(BitNetI2_S), extraction marks the FFN layer **ternary**, and staging
requantizes them losslessly to {-1, 0, +1} (the per-tensor absmax is
their scale) packed at 4 trits/byte — ~4x smaller image and DMA traffic.
The on-chip array stays Int8 (the attention weights set the model's
precision, and `attention_fit` requires an Int8 array for the Int8 A->W
re-pack operands); only the off-chip packing and the W-load DMA narrow
(the unpacker sign-extends each 2-bit source element). A mixed or
missing ffn tensor keeps the layer Int8 ({-s, 0, +s} -> {-127, 0, +127}
is lossless there too).

GGUF projection weights are stored
as `dims = [in_features, out_features]` with `in_features` fastest (the
llama.cpp convention — `ir::gguf` stays format-faithful and returns the
values in storage order); staging validates the dims against the program
tensor (hard error on mismatch — the convention is unconditional),
requantizes per-tensor (absmax, so the relative magnitudes across heads /
Q|K|V are preserved), and transposes into the program's
`(rows = k, cols = n)` row-major layout, splitting HeadSliced tensors
into their per-head blocks. Tensors absent from the file keep their
seeded `weight_draw` blocks, and `verify` checks the run against the
image-backed golden — so a staged bundle is bit-exact against exactly the
weights it carries.

---

## 8. RTL conventions

- One module per `.sv` file, named as in the DAG (`npu_top`, `pe_int8`,
  `sdac_sram_1rw`, ...). Snake_case; registers end in `_q`, next-value
  combinational in `_nxt`.
- Single clock `clk`; async active-low reset `rst_n` on all flops (the
  builder's `Reg` convention).
- **Registered module boundaries**: all top/child output ports are flops
  (or `sram rdata` / fifo outputs). No combinational port-to-port paths across
  instances.
- All buses carry explicit widths via `localparam`; signed arithmetic uses
  `$signed()` casts on plain `logic` nets (§3.3), arithmetic shifts included
  (`$signed(x) >>> n` — SV shift fill follows left-operand signedness).
- SRAMs and FIFOs are the behavioral primitives of 3.1 (MBIST hooks on every
  SRAM; FIFOs are binary-pointer with reset).
- Spare-column routing is `always_comb` muxes keyed on the harvested `colinv`
  table (and the `col_map` derived from it in the core): the B-feed, the drain
  map, and the `mac_count` all follow `colinv`/`col_map`.
- Staggered wake-up: per-row enable = `st_stream & (c >= i)` (the stream counter
  `c` reaches row `i` once its first A token has entered), emitted with a
  comment.
- Every file header: `// AUTO-GENERATED by sdac <ver> — do not edit.`

## 9. Test strategy

1. **`sdac-ir`**: serde round-trips (TOML + JSON), `fp` LUT/isqrt/recip
   properties (isqrt² ≤ n < (isqrt+1)²), microcode word round-trip, RNG
   determinism.
2. **`sdac-hdl`**: `CycleSim` vs hand-computed golden on a small DAG;
   `StreamFifo` backpressure (throttled `out_ready`, random `in_valid` — no
   loss/duplication); `Reg` reset behavior; SV structural assertions
   (module/always_ff/assign presence, balanced begin/end, FIFO/SRAM/MBIST
   constructs). **Verilator integration** (the harness is strict: fails if
   absent from PATH unless `SDAC_ALLOW_NO_VERILATOR` is set to a
   non-empty value other than `0`, which skips with a notice; the `sdac
   gen` binary itself stays lenient):
   - `--lint-only -Wall --sv` over emitted files;
   - `--cc --exe --build` co-sim of a `StreamFifo` backpressure top, a
     signed 16x16->32 MAC/accumulator top, and a bitwise top
     (And/Or/Xor/Not/Shr with shift-clamp): identical output traces to
     `CycleSim` for a shared per-cycle stimulus.
3. **`sdac-arch`**: build for a small `HwConfig`, tick smoke, harness
   DMA round-trip (load/store a pattern through ext memory).
4. **`sdac-compiler`**: tiler bounds (tiles fit SRAMs), schedule legality
   (uop word round-trip, per-uop bank/geometry legality via the static
   verifier), golden self-consistency (matmul vs
   naive nested loops). Full-NPU e2e (`tests/e2e.rs`, doc §9.3): the
   compiler's uop schedule executed on the cycle-accurate harness must
   stage the same off-chip output regions as the golden — bit for bit —
   covering GQA attention, **Flash Attention** (m = 32 on an 8x8 array —
   the tiled online-softmax path, incl. a GQA + partial-RoPE variant),
   Ternary Relu2FFN, standalone full + partial
   RoPE, residual add, a full pre-norm block (RmsNorm + GQA/RoPE +
   residual, RmsNorm + SwiGLU + projection + residual), native packed
   Int4/Ternary MatMuls (incl. ragged rows), and a mixed-precision
   Int8+Int4+Ternary graph on an Int8 array. The `sdac-arch` core tests
   additionally verify the flash datapaths themselves (single-row,
   two-tile and 8-row `FlashSoftmax`/`FlashNormalize` sequences bit-exact
   vs `ir::fp::FlashAttnState`).
5. **Full-`npu_top` co-simulation** (`sdac-compiler/tests/cosim_npu.rs`):
   the emitted RTL is compiled to C++ (`verilator --cc --exe --build -O2`,
   with `OPT_FAST=-O1` via `MAKEFLAGS` — verilated.mk's default `-Os` makes
   the huge generated C++ slow to compile, and `-O1` trades a slightly
   slower simulation for a ~3x faster build) and driven by the closed-loop
   `tb_npu.cpp` (boot-loads the 192-bit uop ROM word-wise, models off-chip
   memory with 1-cycle read latency, runs the program to `halt`, compares
    the final off-chip state). The gates: the 8x8 pre-norm block (the e2e
    model through the emitted RTL, ~14 s wall); the 16x16 GDN head loops
    (the two-loop form's new frame shapes — plan Phase 5d-4); the 32x64
    llama and Qwen3.8-hybrid blocks on a 32x32 config (1024-PE arrays the
    Rust CycleSim covers only impractically, ~85-90 s wall each, dominated
    by the co-sim build); and the 32x32 nested attention head loops (plan
    Phase 6d: m=8, d=32, heads=4, kv_heads=2, rope=8 on a 2 KiB-W-SRAM
    32x32 config — the TRUE g = 2 nesting (framed A1 group loop + nested
    A2 head-in-group loop + pass-B loop, the multi-frame Q W-load, the
    pitch composition), with a structural pre-check pinning the looped
    form so a gate regression cannot silently downgrade the co-sim to the
    unrolled expansion). The expected state is the golden run's final values
   for every region the schedule stores (`golden_run_all` + the schedule's
   `DmaStore` uops); every other byte — input/weight staging, never-stored
   regions, everything outside the regions — must remain exactly as filled,
   and the beat-padded tails of narrow stored rows are masked out (they hold
   on-chip residue, not architectural state). The harness is strict: a
   missing Verilator / C++ compiler / `make` fails with install/opt-out
   instructions unless `SDAC_ALLOW_NO_VERILATOR` is set to a non-empty
   value other than `0` (skip with a notice); the `sdac generate` binary stays
   lenient.
6. **`sdac-dse`**: hand-computed roofline for a tiny model/tech (assert exact
   cycle count of the selected candidate); area enforcement (impossible budget
   -> `Err`; tight budget -> selected area ≤ budget); determinism.
7. **`sdac-cli` e2e**: Int8 and Ternary transformer-block matmul + fused
   vector post verified bit-exact vs golden; **defective-column harvest**
   (inject a faulted PE column -> SELF_TEST flags it -> HARVEST remaps ->
   matmul still bit-exact); verilator lint over the full emitted NPU RTL.
