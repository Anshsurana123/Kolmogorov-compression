# Information-Theoretic Foundations & Grammar Ledger (`THEORY.md`)

> **Purpose:** Enforce strict Minimum Description Length (MDL) bit accounting, track the fixed decompressor constants ($C_{\text{minimal}}$ and $C_{\text{full}}$), and log every opcode in `KolVM` under an ironclad **No-Oracle Rule**.

---

## 1. Two-Part MDL Bit-Budget Equation

For an $N$-byte input file $x \in \{0, \dots, 255\}^N$ lifted into $M \ge 1$ topologically ordered channels $x^{(0)}, \dots, x^{(M-1)}$, every `.kol` archive's exact stored size is accounted honestly as:

$$L_{\text{total}}(x) = L_{\text{hdr}} + L_{\text{schema}} + \sum_{c=0}^{M-1} \Big( L_{\text{ch\_hdr}}^{(c)} + L_{\text{prog}}(p^{(c)}) + L_{\text{res}}\big(r^{(c)}\big) \Big)$$

where:
* $L_{\text{hdr}} = 52$ bytes is the fixed global file header (including the 32-byte `SHA-256` integrity digest).
* $L_{\text{schema}}$ is the reversible structural schema length (`0` for `LIFT_NONE` / `LIFT_FIXED_STRIDE`; compact header + RLE exception stream for `LIFT_CSV_SCHEMA` / `LIFT_GENERAL_TABLE` / `LIFT_FRAMED_BINARY`).
* $L_{\text{prog}}(p^{(c)})$ is the exact encoded `KolVM` bytecode length of Channel $c$'s program (0 bytes in fallback modes).
* $r^{(c)} = x^{(c)} \ominus \hat{x}^{(c)}$ is the invertible modular element residual stream where $\hat{x}^{(c)} = U_{\text{KolVM}}(p^{(c)};\; x^{(0 \dots c-1)})$.
* $L_{\text{res}}(r^{(c)})$ is the exact stored residual payload length under the chosen residual codec (`EXACT_ZERO`, `SPARSE_RLE_PATCH`, `MOD_ZIGZAG_RANS`, `RAW_MOD_DELTA`, `SPLIT_ESCAPE_RANS`, `DELTA_ZIGZAG_RANS`, `LPC_AR_ZIGZAG_RANS`, or optional ADR-004 `MOD_DELTA_ZSTD`).

### Dual Additive Constant $C$ Discipline (ADR-004)
True Kolmogorov complexity $K_U(x)$ is defined up to the constant size $C = |U|$ of the universal interpreter $U$. To maintain full transparency without smuggling complexity into the decompressor, we track and report **two** compiled WebAssembly (`wasm32-unknown-unknown`) decompressor profiles side-by-side:
1. **$C_{\text{minimal}}$ (`web/kol_wasm.wasm` — 83,693 bytes / 81.73 KiB):** Strictly `#![no_std]`, zero `unsafe`, zero Zstandard — contains only `KolVM` v0.1/v0.2 (41 opcodes), pure-integer trig/exp/ln/sqrt, in-place streaming $O(1)$-RAM rANS/RLE/Delta/LPC residual decoders with pure-integer min-KL scaling, all 5 channel unlifters, bounded disassembler, and `SHA-256`.
2. **$C_{\text{full}}$ (`web/kol_wasm_full.wasm` — 147,316 bytes / 143.86 KiB):** Adds the pure-Rust `#![no_std]` `ruzstd` decoder (still zero `unsafe`, zero C FFI) enabling ZigZag byte-shuffled `MOD_DELTA_ZSTD (0x07, filters 0..=8)` and strict-EOF `MODE_ZSTD_FALLBACK (0x02)` so worst-case natural prose / binary performance matches `zstd -19 + 52 B`.

Both $C_{\text{minimal}}$ and $C_{\text{full}}$ are held strictly **fixed** across all files and all tiers.

---

## 2. The No-Oracle Rule (Anti-Cheating Invariant)

**Strict Rule:** No opcode in `KolVM` and no lifter in `kol-core` may encode dataset-specific knowledge, precomputed mathematical sequences (e.g., `PI_DIGIT`, `PRIME_TABLE`), or benchmark-specific templates. Every opcode and lifter MUST be a general-purpose arithmetic, bitwise, fixed-point, control-flow, memory, or structural-data primitive.

---

## 3. `KolVM` v0.1 & v0.2 Instruction Set Registry (41 General-Purpose Opcodes)

All registers `r0..r15` hold 64-bit signed two's-complement integers (`i64`). Fixed-point operations interpret register values as **`I32F32`** (signed 32-bit integer part, 32-bit fractional part; scale factor $2^{32}$), implemented **100% in pure self-contained `#![no_std]` integer Rust** inside `crates/kol-core/src/vm.rs` (zero FPU instructions, zero host `libm`, zero external math crates — no `fixed` or `cordic` crate dependency):
* **v0.1 (`version = 0x01`, 31 opcodes `0x00..=0x1E`):** 32-iteration hand-written integer CORDIC `sin`/`cos`, bit-exact integer `isqrt` on `u128`, wrapping `FX_MUL`/`FX_DIV` (preserved verbatim for 100% `.kol` v1 backward compatibility).
* **v0.2 (`version = 0x02`, +10 opcodes `0x1F..=0x28`, total 41 opcodes):** Saturating `I32F32` `FX_MUL`/`FX_DIV`, 96-bit `Q64` $2\pi$ range reduction eliminating huge-angle drift, 256-entry quarter-wave `u32` LUT + 2nd-order integer Taylor `FX_SIN`/`FX_COS` (`< 22 ULPs`, ~12× faster than CORDIC), plus pure-integer `FX_EXP` (7th-order Horner Taylor on `i128`) and `FX_LN` (binary exponent + `atanh` series).

| Opcode | Mnemonic | Encoding | Semantics (Integer ALU Wrapping; Div-by-Zero = Deterministic Trap) | Version |
| :---: | :--- | :--- | :--- | :---: |
| `0x00` | `HALT` | `op` | Terminate program cleanly. | v0.1 |
| `0x01` | `LOAD_IMM` | `op, rd, varint_s64` | `R[rd] = imm` (ZigZag LEB128 signed 64-bit constant). | v0.1 |
| `0x02` | `MOV` | `op, rd, rs` | `R[rd] = R[rs]` | v0.1 |
| `0x03` | `ADD` | `op, rd, ra, rb` | `R[rd] = R[ra].wrapping_add(R[rb])` | v0.1 |
| `0x04` | `SUB` | `op, rd, ra, rb` | `R[rd] = R[ra].wrapping_sub(R[rb])` | v0.1 |
| `0x05` | `MUL` | `op, rd, ra, rb` | `R[rd] = R[ra].wrapping_mul(R[rb])` | v0.1 |
| `0x06` | `DIV` | `op, rd, ra, rb` | Truncating signed integer division (traps if `R[rb] == 0`; saturating on `i64::MIN / -1`). | v0.1 |
| `0x07` | `MOD` | `op, rd, ra, rb` | Euclidean modulo `R[ra].rem_euclid(R[rb])` (traps if `R[rb] == 0`). | v0.1 |
| `0x08` | `AND` | `op, rd, ra, rb` | `R[rd] = R[ra] & R[rb]` | v0.1 |
| `0x09` | `OR` | `op, rd, ra, rb` | `R[rd] = R[ra] \| R[rb]` | v0.1 |
| `0x0A` | `XOR` | `op, rd, ra, rb` | `R[rd] = R[ra] ^ R[rb]` | v0.1 |
| `0x0B` | `SHL` | `op, rd, ra, rb` | `R[rd] = R[ra].wrapping_shl((R[rb] as u32) & 63)` | v0.1 |
| `0x0C` | `SHR` | `op, rd, ra, rb` | Arithmetic right shift `R[ra].wrapping_shr((R[rb] as u32) & 63)` | v0.1 |
| `0x0D` | `SHR_U` | `op, rd, ra, rb` | Logical unsigned right shift `((R[ra] as u64).wrapping_shr(...)) as i64` | v0.1 |
| `0x0E` | `FX_MUL` | `op, rd, ra, rb` | `I32F32` multiply `(ra * rb) >> 32` (v1: wrapping; v2: saturating `i64`). | v0.1 / v0.2 |
| `0x0F` | `FX_DIV` | `op, rd, ra, rb` | `I32F32` divide `(ra << 32) / rb` (traps if `rb == 0`; v2: saturating `i64`). | v0.1 / v0.2 |
| `0x10` | `FX_SIN` | `op, rd, ra` | Pure-integer `sin(ra)` in `I32F32` (v1: 32-step CORDIC; v2: 96-bit reduction + LUT-Taylor). | v0.1 / v0.2 |
| `0x11` | `FX_COS` | `op, rd, ra` | Pure-integer `cos(ra)` in `I32F32` (v1: 32-step CORDIC; v2: 96-bit reduction + LUT-Taylor). | v0.1 / v0.2 |
| `0x12` | `FX_SQRT` | `op, rd, ra` | Exact integer `isqrt((ra as u128) << 32)` in `I32F32` (traps if `ra < 0`). | v0.1 |
| `0x13` | `CMP_LT` | `op, rd, ra, rb` | `R[rd] = if R[ra] < R[rb] { 1 } else { 0 }` | v0.1 |
| `0x14` | `CMP_EQ` | `op, rd, ra, rb` | `R[rd] = if R[ra] == R[rb] { 1 } else { 0 }` | v0.1 |
| `0x15` | `JMP` | `op, varint_s32` | Relative bytecode jump `pc = pc + offset` (checked bounds). | v0.1 |
| `0x16` | `JZ` | `op, rs, varint_s32` | Relative jump if `R[rs] == 0`. | v0.1 |
| `0x17` | `JNZ` | `op, rs, varint_s32` | Relative jump if `R[rs] != 0`. | v0.1 |
| `0x18` | `MEM_LOAD` | `op, rd, r_addr` | Load `i64` from bounded scratchpad `mem[idx]` (traps if OOB). | v0.1 |
| `0x19` | `MEM_STORE` | `op, r_addr, r_val` | Store `i64` into bounded scratchpad `mem[idx]` (traps if OOB). | v0.1 |
| `0x1A` | `EMIT_U8` | `op, rs` | Append `(R[rs] & 0xFF) as u8` to output buffer (checked output cap). | v0.1 |
| `0x1B` | `EMIT_I32LE` | `op, rs` | Append `(R[rs] as i32).to_le_bytes()` to output buffer (checked output cap). | v0.1 |
| `0x1C` | `READ_CH_U8` | `op, rd, ch_idx, r_pos` | Cross-channel causal read (`u8`, enforces `ch_idx < current_ch` & checked bounds). | v0.1 |
| `0x1D` | `READ_CH_I32LE` | `op, rd, ch_idx, r_elem` | Cross-channel causal read (`i32 LE`, checked `checked_mul`/`checked_add`). | v0.1 |
| `0x1E` | `OUT_LEN` | `op, rd` | `R[rd] = target_output_bytes as i64`. | v0.1 |
| `0x1F` | `DIV_EUCLID` | `op, rd, ra, rb` | Euclidean integer division `R[ra].div_euclid(R[rb])` matching `MOD` (`(a//b)*b + (a%b) == a`). | v0.2 |
| `0x20` | `EMIT_I16LE` | `op, rs` | Append `(R[rs] as i16).to_le_bytes()` (2 bytes) to output buffer. | v0.2 |
| `0x21` | `EMIT_I64LE` | `op, rs` | Append `R[rs].to_le_bytes()` (8 bytes) to output buffer. | v0.2 |
| `0x22` | `READ_CH_I16LE` | `op, rd, ch_idx, r_elem` | Cross-channel causal read (`i16 LE`, sign-extended to `i64`). | v0.2 |
| `0x23` | `READ_CH_I64LE` | `op, rd, ch_idx, r_elem` | Cross-channel causal read (`i64 LE`). | v0.2 |
| `0x24` | `ABS` | `op, rd, ra` | `R[rd] = R[ra].saturating_abs()` | v0.2 |
| `0x25` | `MIN` | `op, rd, ra, rb` | `R[rd] = R[ra].min(R[rb])` | v0.2 |
| `0x26` | `MAX` | `op, rd, ra, rb` | `R[rd] = R[ra].max(R[rb])` | v0.2 |
| `0x27` | `FX_EXP` | `op, rd, ra` | Pure-integer `exp(ra)` in `I32F32` (range-reduced by $\ln 2$, saturating). | v0.2 |
| `0x28` | `FX_LN` | `op, rd, ra` | Pure-integer `ln(ra)` in `I32F32` (traps with `DomainError` if `ra <= 0`). | v0.2 |

---

## 4. Incompressibility Boundary, $Kt$ Wall & Three-Layer Attribution
1. **Pigeonhole Principle:** At least $1 - 2^{-k}$ of all $N$-byte files cannot be compressed by $k$ bits by any lossless compressor. Whenever $\min_p L_{\text{total}}(x; p)$ exceeds `MODE_ZSTD_FALLBACK` (in `$C_{\text{full}}$`) or `MODE_RAW_FALLBACK`, the encoder selects the strictly smallest fallback mode, bounding worst-case expansion to `min(raw + 52 B, zstd19(raw) + 52 B)`.
2. **Levin $Kt$ Wall for Unbounded Big-Int Algorithms & General Synthesis:** True Kolmogorov complexity $K(x)$ is uncomputable, and even time-bounded $Kt(x)$ program discovery has an intractable search space on arbitrary unknown files (prose, generic binaries, digits of $\pi$). Programs whose naive execution exceeds $O(N)$ work (e.g., $O(N^2)$ Rabinowitz-Wagon $\pi$ spigot over 50,000 digits requires $\sim 2.5 \times 10^9$ steps and multi-precision arithmetic) naturally hit `KolVM`'s deterministic linear fuel budget (`64 * N + 100_000`) and scratchpad cap (`4,096` words)—an intentional security-versus-expressiveness tradeoff preventing halting-problem DoS.
3. **Three-Layer Attribution Discipline (`EXP-009`):** Because our archive equation $L_{\text{total}}(x; \Phi, p)$ combines three orthogonal compression mechanisms inside one fixed universal decompressor, every benchmark MUST separate their marginal contributions rather than crediting all savings to program synthesis:
   * **Layer 1 — Format-Aware Structural Lifting ($\Phi$):** `GeneralTable` (`0x03`) and `FramedBinary` (`0x04`) parse delimited/fixed-width text schemas and packed binary frames into typed numeric columns (the same schema-lifting paradigm as Meta's OpenZL and Apache Parquet).
   * **Layer 2 — Classical Predictive DSP Residual Coding ($p = \text{HALT}$):** `DELTA_ZIGZAG_RANS` (`0x05`), `LPC_AR_ZIGZAG_RANS` (`0x06`), and `SPLIT_ESCAPE_RANS` (`0x04`) apply FLAC/WavPack-style autoregressive/finite-difference prediction + ZigZag + Order-0 rANS directly on lifted channels with a 1-byte `HALT` program.
   * **Layer 3 — Embedded `KolVM` Program Synthesis ($p \neq \text{HALT}$):** Classical symbolic solvers, zero-cost grammar-driven SyGuS, and optional MDL-guarded `KolLang` LLM programs yield *marginal* savings $\Delta_{\text{VM}} = L_{\text{total}}(x; \Phi, \text{HALT}) - L_{\text{total}}(x; \Phi, p)$ specifically where deterministic algorithmic, harmonic, or cross-channel algebraic laws exist.

---

## 5. Beyond Two-Part MDL: Theoretical Foundations & The Open-Loop Glass Ceiling

While `Kol` v0.2/v0.3 uses **Two-Part MDL** ($L(p) + L(r)$) over an open-loop batch generator, modern Algorithmic Information Theory and Minimum Description Length theory pinpoint *exactly* why this architecture hits a real-world ceiling—and establish the mathematical roadmap for Phases 2–4:

1. **The Open-Loop Batch Generator Bottleneck (Executive Verdict):**
   In `KolVM` v0.1–v0.3, `execute_vm` runs to completion before residual decoding begins; the program emits only additive point predictions $\hat{x}_t$ into a homoscedastic Order-0 residual coder and never sees true decoded samples $x_t$ online. Consequently, `KolVM` is structurally locked out of:
   * **Causal autoregressive & adaptive filtering** (online ECG beat templates, seasonal lag-24 VAR, adaptive Kalman/RLS filters)—forcing `Kol` v0.2 to hardcode `DELTA` and `LPC_AR` in Rust `residual.rs` (inflating $C$ while leaving Layer-3 VM share at `0.00%` on MIT-BIH ECG).
   * **Heteroscedastic coding** (conditioning entropy on local volatility $\hat{\sigma}_t$).
   * **Universal sequential probabilistic coding** (Order-$k$ PPM/CTW on prose, JSON, logs, binaries).
   * **Non-additive / bijective transforms** ($x = \text{Patch}(f_p(r_{\text{latent}}), E_{\text{exc}})$ for decimal-origin IEEE-754 floats vs. `ALP`/`Pcodec`).
2. **Parameter Penalty of Two-Part MDL vs. Prequential MDL & NML Regret (Rissanen 1984; Grünwald 2007):**
   Encoding $k$ continuous or high-precision parameters explicitly inside $p$ incurs an asymptotic $O\!\left(\frac{k}{2}\log_2 N\right)$ two-part model-cost penalty (matching the minimax Normalized Maximum Likelihood regret $\text{COMP}(\mathcal{M}) = \log \sum_{x^N} \sup_\theta P_\theta(x^N)$). **Prequential (Predictive Sequential) MDL** instead scores a model by cumulative online code length:
   $$L_{\text{preq}}(x^N) = \sum_{t=1}^N -\log_2 P(x_t \mid x_{<t})$$
   requiring zero separate parameter header when parameters adapt causally from decoded history $x_{<t}$ (the theoretical basis of closed-loop `KolVM-CL`).
3. **Context Tree Weighting (CTW, Willems, Shtarkov & Tjalkens 1995):**
   Provides an exact closed-loop Bayesian mixture over all variable-order tree sources of bounded depth $D$ in $O(D)$ time per symbol with provably optimal redundancy—generalizing hand-tuned context mixers (`ZPAQL`) into a principled sequential coding target.
4. **Bit-Back Coding (`BB-ANS`, Townsend, Bird & Barber, ICLR 2019):**
   Because `Kol` already relies on asymmetric numeral systems (rANS, a LIFO stack), a variational latent model $q(\theta \mid x)$ can *decode* noisy quantized parameters $\tilde{\theta}$ from the initial rANS stack (reclaiming $H(q(\theta \mid x))$ bits) and pay only the KL divergence:
   $$L_{\text{BB-ANS}}(x) \approx D_{\text{KL}}\!\big(q(\theta \mid x)\,\|\,p(\theta)\big) + \mathbb{E}_{q(\theta \mid x)}\!\big[-\log_2 P(x \mid \theta)\big]$$
   rather than the full precision of $\theta$, unifying sparse symbolic programs with continuous micro-INRs inside a tiny VM.
5. **Kolmogorov Structure Function $h_x(\alpha)$ (Kolmogorov 1974; Vereshchagin & Vitányi 2004):**
   For any string $x$ and model complexity budget $\alpha$, the structure function
   $$h_x(\alpha) = \min_{S \ni x:\; K(S) \le \alpha} \log_2 |S|$$
   traces the exact rate-complexity Pareto frontier separating *meaningful algorithmic structure* ($\alpha \approx L(p)$) from *irreducible random noise* ($h_x(\alpha) \approx L(r)$). The "knee" (minimal sufficient statistic) formalizes `Kol`'s MDL selection rule and white-noise sufficiency gate.
6. **Kolmogorov–Deep Learning & Singular Learning Theory Bridges (Shaw et al., ICLR 2026; Urdshals et al., 2025):**
   Shaw et al. (`arXiv:2509.22445`) establish asymptotically optimal Kolmogorov description-length objectives for Transformers yet show standard gradient optimizers struggle to discover low-complexity algorithmic solutions from random initialization. Urdshals et al. (`arXiv:2510.12077`) connect MDL to Singular Learning Theory, replacing naive parameter count $k/2$ with the Real Log Canonical Threshold (RLCT $\lambda$) as effective complexity—illuminating why `Kol`'s discrete sparse symbolic synthesis outperforms large black-box models in low-$K$ algorithmic regimes while motivating differentiable/neuro-symbolic synthesis for continuous laws.
