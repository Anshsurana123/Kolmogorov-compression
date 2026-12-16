# Information-Theoretic Foundations & Grammar Ledger (`THEORY.md`)

> **Purpose:** Enforce strict Minimum Description Length (MDL) bit accounting, track the fixed universal decompressor constants ($C_{\text{minimal}}$ and $C_{\text{full}}$), and log every opcode across `.kol` Archive v1–v5 under an ironclad **No-Oracle Rule**.
>
> **Status:** Synchronized to **`Kol` v2.0** (Archive v1–v5, 63 general-purpose opcodes, `#![no_std]`, `#![forbid(unsafe_code)]`, zero FPU).

---

## 1. MDL Bit-Budget Equations (Two-Part, Closed-Loop Prequential & Variational Bit-Back)

For an $N$-byte input file $x \in \{0, \dots, 255\}^N$ lifted into $M \ge 1$ topologically ordered channels $x^{(0)}, \dots, x^{(M-1)}$, every `.kol` archive's exact stored size is accounted honestly as:

$$L_{\text{total}}(x) = L_{\text{hdr}} + L_{\text{ext}} + L_{\text{schema}} + \sum_{c=0}^{M-1} \Big( L_{\text{ch\_hdr}}^{(c)} + L_{\text{prog}}(p^{(c)}) + L_{\text{res}}\big(r^{(c)}\big) \Big)$$

where:
* $L_{\text{hdr}} = 52$ bytes is the fixed global file header (including the mandatory 32-byte `SHA-256` integrity digest).
* $L_{\text{ext}}$ is the optional Archive v3+ Compute/Scratch Tier extension (`1` byte for Tier `0`; `1 + varint(scratch_words)` for Tier `1`/`2`) plus the `41`-byte base-binding header (`base_sha256 || base_size || base_flags`) when `mode == 0x04` (`MODE_CONDITIONAL_DELTA` $K(y \mid x)$).
* $L_{\text{schema}}$ is the reversible structural schema length (`0` for `LIFT_NONE` / `LIFT_FIXED_STRIDE`; compact header + RLE exception stream for `LIFT_CSV_SCHEMA` / `LIFT_GENERAL_TABLE` / `LIFT_FRAMED_BINARY`).
* $L_{\text{prog}}(p^{(c)})$ is the exact encoded `KolVM` / `KolVM-CL` / `KolVec` bytecode length of Channel $c$'s program (`0` bytes in passthrough/Zstd fallback modes).
* $L_{\text{res}}(r^{(c)})$ is the exact stored residual / coroutine entropy stream length under the active codec:
  * **Open-Loop Additive (`v1`–`v5`):** `0x00 EXACT_ZERO`, `0x01 SPARSE_RLE_PATCH`, `0x02 MOD_ZIGZAG_RANS`, `0x03 RAW_MOD_DELTA`, `0x04 SPLIT_ESCAPE_RANS`, plus optional ADR-004 `0x07 MOD_DELTA_ZSTD` (`$C_{\text{full}}$` only). *(Hardcoded Rust DSP codecs `0x05 DELTA_ZIGZAG_RANS` and `0x06 LPC_AR_ZIGZAG_RANS` were **deleted from `kol-core` in `v0.5`** and replaced by 15–155 B `KolVM-CL` bytecode programs!)*
  * **Closed-Loop Prequential & Bijective (`v3+`):** `0x08 CL_ADAPTIVE_RICE_RANS` (zero-header heteroscedastic Rice-rANS + optional exception overlay $E_{\text{exc}}$), `0x09 CL_MULTI_CTX_RANS` (`1..=16` contexts + $E_{\text{exc}}$), and `0x0A CL_RANGE_DIST` (32-bit carry-buffered range coder for `STEP_DIST`).
  * **Block-Vectorized 64K-Checkpointed SIMD (`v4+`):** `0x0B VEC_RANS8` (8-way interleaved rANS) and `0x0C VEC_BITPACK` (64-element adaptive ZigZag bitpacking), both carrying per-64K checkpoint carry states for parallel multi-core decode and $O(1)$ random-access slicing.
  * **Variational Bit-Back (`v5`, Thesis C):** `0x0D CL_BB_ANS` (bijective LIFO 12-bit rANS stack amortizing continuous/high-dimensional program parameters $\theta$ down to $D_{\text{KL}}(q(\theta \mid x)\,\|\,p(\theta))$).

### Dual Additive Constant $C$ Discipline (ADR-004)
True Kolmogorov complexity $K_U(x)$ is defined up to the constant size $C = |U|$ of the universal interpreter $U$. To maintain full transparency without smuggling complexity into the decompressor, we compile and report **two** standalone zero-`unsafe` WebAssembly (`wasm32-unknown-unknown`, `+simd128`) decompressor profiles side-by-side:
1. **$C_{\text{minimal}}$ (`web/kol_wasm.wasm` — 99,369 bytes / 97.04 KiB `< 100 KiB`):** Strictly `#![no_std]`, `#![forbid(unsafe_code)]`, zero FPU, zero Zstandard — contains 100% of Archive v1–v5 decompression: all **63 opcodes** (`KolVM` v0.1/v0.2, `KolVM-CL` v3, `KolVec` SIMD128 v4, `CALL`/`RET`/`EMIT_SLICE`/`EMIT_MEM_BYTES` v5), pure-integer trig/exp/ln/sqrt and IEEE-754 rational lattice conversion, all `#![no_std]` residual codecs (`0x00..=0x04`, `0x08..=0x0D`), all 5 channel unlifters, `MODE_CONDITIONAL_DELTA` $K(y \mid x)$, bounded live bytecode disassembler, and compact software `SHA-256`.
2. **$C_{\text{full}}$ (`web/kol_wasm_full.wasm` — 177,115 bytes / 172.96 KiB):** Adds the pure-Rust `#![no_std]` `ruzstd` decoder (enabling ZigZag byte-shuffled `MOD_DELTA_ZSTD` `0x07` filters `0..=8` and strict-EOF `MODE_ZSTD_FALLBACK` `0x02`) **plus** the interactive `explorer` analytics exports (`kol_query` pushdown queries/anomalies and `kol_progressive` lossy-to-lossless streaming) powering `web/index.html`.

Both $C_{\text{minimal}}$ and $C_{\text{full}}$ are held strictly **fixed** across all files and all tiers.

---

## 2. The No-Oracle Rule (Anti-Cheating Invariant)

**Strict Rule:** No opcode in `KolVM`/`KolVM-CL`/`KolVec`, no lifter in `kol-core`, and no autonomous synthesizer in `python/kol/` may encode dataset-specific knowledge, precomputed mathematical sequences (e.g., `PI_DIGIT`, `PRIME_TABLE`), or domain-named branches (`no if ecg`, `no if weather`, `no if prose`, `no if pi`, `no if fastq` — enforced automatically by our AST Zero-Domain-Template audit in `tests/test_phase4_v20.py` and `EXP-026`). Every opcode and lifter MUST be a general-purpose arithmetic, bitwise, fixed-point, control-flow, memory, vector, coroutine, or structural-data primitive.

---

## 3. Complete `KolVM` / `KolVM-CL` / `KolVec` Instruction Set Registry (63 General-Purpose Opcodes, v1–v5)

All scalar registers `r0..r15` hold 64-bit signed two's-complement integers (`i64`). Vector registers `v0..v7` (`v4+`) hold 64 lanes of `i64`. Fixed-point operations interpret scalar registers as **`I32F32`** (scale $2^{32}$), implemented **100% in pure self-contained `#![no_std]` integer Rust** inside `crates/kol-core/src/vm.rs` and `crates/kol-core/src/kolvec.rs` (zero hardware FPU instructions, zero host `libm`, zero external math crates).

### 3.1 Core Scalar & Fixed-Point Opcodes (v0.1 `0x00..=0x1E` & v0.2 `0x1F..=0x28`, 41 Opcodes)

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
| `0x0E` | `FX_MUL` | `op, rd, ra, rb` | `I32F32` multiply `(ra * rb) >> 32` (v1: wrapping; v2+: saturating `i64`). | v0.1 / v0.2 |
| `0x0F` | `FX_DIV` | `op, rd, ra, rb` | `I32F32` divide `(ra << 32) / rb` (traps if `rb == 0`; v2+: saturating `i64`). | v0.1 / v0.2 |
| `0x10` | `FX_SIN` | `op, rd, ra` | Pure-integer `sin(ra)` in `I32F32` (v1: 32-step CORDIC; v2+: 96-bit Q64 reduction + LUT-Taylor). | v0.1 / v0.2 |
| `0x11` | `FX_COS` | `op, rd, ra` | Pure-integer `cos(ra)` in `I32F32` (v1: 32-step CORDIC; v2+: 96-bit Q64 reduction + LUT-Taylor). | v0.1 / v0.2 |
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
| `0x1F` | `DIV_EUCLID` | `op, rd, ra, rb` | Euclidean integer division `R[ra].div_euclid(R[rb])` matching `MOD`. | v0.2 |
| `0x20` | `EMIT_I16LE` | `op, rs` | Append `(R[rs] as i16).to_le_bytes()` (2 bytes) to output buffer. | v0.2 |
| `0x21` | `EMIT_I64LE` | `op, rs` | Append `R[rs].to_le_bytes()` (8 bytes) to output buffer. | v0.2 |
| `0x22` | `READ_CH_I16LE` | `op, rd, ch_idx, r_elem` | Cross-channel causal read (`i16 LE`, sign-extended to `i64`). | v0.2 |
| `0x23` | `READ_CH_I64LE` | `op, rd, ch_idx, r_elem` | Cross-channel causal read (`i64 LE`). | v0.2 |
| `0x24` | `ABS` | `op, rd, ra` | `R[rd] = R[ra].saturating_abs()` | v0.2 |
| `0x25` | `MIN` | `op, rd, ra, rb` | `R[rd] = R[ra].min(R[rb])` | v0.2 |
| `0x26` | `MAX` | `op, rd, ra, rb` | `R[rd] = R[ra].max(R[rb])` | v0.2 |
| `0x27` | `FX_EXP` | `op, rd, ra` | Pure-integer `exp(ra)` in `I32F32` (range-reduced by $\ln 2$, saturating). | v0.2 |
| `0x28` | `FX_LN` | `op, rd, ra` | Pure-integer `ln(ra)` in `I32F32` (traps with `DomainError` if `ra <= 0`). | v0.2 |

### 3.2 Closed-Loop `KolVM-CL` Coroutine & Wide-Math Opcodes (Archive v3 `0x29..=0x2E`, +6 Opcodes)

| Opcode | Mnemonic | Encoding | Semantics (Closed-Loop Streaming Coroutine & 128-bit High Multiply) | Version |
| :---: | :--- | :--- | :--- | :---: |
| `0x29` | `MUL_HI_S` | `op, rd, ra, rb` | Signed 64×64 -> upper 64 bits `((ra as i128 * rb as i128) >> 64) as i64` (Q2.61 minimax math). | v3 (`v0.5`) |
| `0x2A` | `MUL_HI_U` | `op, rd, ra, rb` | Unsigned 64×64 -> upper 64 bits `(((ra as u64 as u128) * (rb as u64 as u128)) >> 64) as i64` (multi-precision & float lattices). | v3 (`v0.5`) |
| `0x2B` | `STEP_PRED` | `op, rd, r_pred, r_ctx` | Coroutine step: yields `(pred, ctx)` to host decoder, emits reconstructed `true_x` (LE `elem_width`), returns `true_x` in `R[rd]`. | v3 (`v0.5`) |
| `0x2C` | `STEP_LATENT` | `op, rd, r_pred, r_ctx` | Bijective latent step: yields `(pred, ctx)`, returns reconstructed latent `true_z` in `R[rd]` without emitting (program emits via `EMIT_*`, followed by optional $E_{\text{exc}}$). | v3 (`v0.5`) |
| `0x2D` | `STEP_DIST` | `op, rd, r_ptr, r_len` | Discrete probability step: decodes `sym` from `mem[ptr..ptr+len]` (`(sym<<32)\|freq`, `1<=len<=257`), emits `sym as u8` if `sym < 256`, returns `sym` in `R[rd]`. | v3 (`v0.5`) |
| `0x2E` | `BIT_LEN` | `op, rd, ra` | Unsigned bit-length `64 - (R[ra] as u64).leading_zeros()` (`0` for `0`, `1..=64` otherwise). | v3 (`v0.5`) |

### 3.3 Block-Vectorized `KolVec` SIMD128 Opcodes (Archive v4 `0x30..=0x3B`, +12 Opcodes)

Executes over 64-lane vector registers `v0..v7` (`[i64; 64]`) per independent 64K state checkpoint (`r8..r15` carry causal state across checkpoint boundaries; zero `unsafe`, auto-vectorizing cleanly to x86 AVX2, ARM NEON, and Wasm32 SIMD128):

| Opcode | Mnemonic | Encoding | Semantics (64-Lane Deterministic Block-Vector Operations) | Version |
| :---: | :--- | :--- | :--- | :---: |
| `0x30` | `VLOAD_IOTA` | `op, vd, r_base, r_step` | `V[vd][j] = R[base] + (global_offset + j) * R[step]` | v4 (`v1.0`) |
| `0x31` | `VBROADCAST` | `op, vd, r_val` | `V[vd][j] = R[val]` for all `j in 0..64` | v4 (`v1.0`) |
| `0x32` | `VADD` | `op, vd, va, vb` | 64-lane wrapping `V[vd][j] = V[va][j].wrapping_add(V[vb][j])` | v4 (`v1.0`) |
| `0x33` | `VSUB` | `op, vd, va, vb` | 64-lane wrapping `V[vd][j] = V[va][j].wrapping_sub(V[vb][j])` | v4 (`v1.0`) |
| `0x34` | `VMUL` | `op, vd, va, vb` | 64-lane wrapping `V[vd][j] = V[va][j].wrapping_mul(V[vb][j])` | v4 (`v1.0`) |
| `0x35` | `VSHIFT` | `op, vd, va, mode_amt` | 64-lane shift (`mode = mode_amt >> 6`: `0=SHL`, `1=SHR_S`, `2=SHR_U`; `amt = mode_amt & 63`). | v4 (`v1.0`) |
| `0x36` | `VBITOP` | `op, vd, va, vb, mode` | 64-lane bitwise op (`0=XOR`, `1=AND`, `2=OR`). | v4 (`v1.0`) |
| `0x37` | `VFIR` | `op, vd, flags, ...` | Fused filter: `flags=0` Delta-1+`VSTEP_PRED`; `1` Delta-2+`VSTEP_PRED`; `2` cross-channel fixed-point FIR; `3` Q12 AR($p$)+`VSTEP_PRED`. | v4 (`v1.0`) |
| `0x38` | `VREAD_CH` | `op, vd, ch_idx, ch_w` | Bulk 64-element causal read from prior channel `ch_idx`. | v4 (`v1.0`) |
| `0x39` | `VSTEP_PRED` | `op, vd, vp` | Decode 64 residuals (`0x0B`/`0x0C`), compute `wrap_w(V[vp] + res)`, emit LE bytes. | v4 (`v1.0`) |
| `0x3A` | `VSTEP_LATENT_F64` | `op, vd, vp, rm, rd, ro` | 64-lane zero-FPU IEEE-754 binary64 lattice `(R[rm]*z + R[ro]) / R[rd]` round-to-nearest-even (`vp=0xFF`: fused Delta-1 latent carry). | v4 (`v1.0`) |
| `0x3B` | `VLOOP_END` | `op, rel_i32` | Advance `block_off += min(64, rem)`; branch back if `block_off < chunk_elems`. | v4 (`v1.0`) |

### 3.4 Bounded Subroutines & Executable Grammar Opcodes (Archive v5 `0x40..=0x43`, +4 Opcodes)

| Opcode | Mnemonic | Encoding | Semantics (Zero-Heap Depth-16 Call Stack & Bulk Slice Emission) | Version |
| :---: | :--- | :--- | :--- | :---: |
| `0x40` | `CALL` | `op, varint_s32` | Push return `pc` onto fixed `[usize; 16]` call stack (`CallStackOverflow` if depth == 16); jump `pc + rel`. | v5 (`v2.0`) |
| `0x41` | `RET` | `op` | Pop return `pc` from fixed call stack (`CallStackUnderflow` if empty) and resume. | v5 (`v2.0`) |
| `0x42` | `EMIT_SLICE` | `op, len: varint_u64, [u8; len]` | Emit literal byte slice directly to channel output in 1 instruction (fuel-metered by slice length). | v5 (`v2.0`) |
| `0x43` | `EMIT_MEM_BYTES` | `op, r_ptr, r_len` | Emit `R[r_len]` bytes packed as 8 LE bytes/word from `mem[R[r_ptr]..]` (bounds-checked). | v5 (`v2.0`) |

---

## 4. Incompressibility Boundary, Compute Tiers & Empirical Levin $Kt$ Pareto Frontier

1. **Pigeonhole Principle:** At least $1 - 2^{-k}$ of all $N$-byte files cannot be compressed by $k$ bits by any lossless compressor. Whenever $\min_p L_{\text{total}}(x; p)$ exceeds `MODE_ZSTD_FALLBACK` (`$C_{\text{full}}$`) or `MODE_RAW_FALLBACK`, the encoder deterministically selects the strictly smallest fallback mode, bounding worst-case expansion to `min(raw + 52 B, zstd19(raw) + 52 B)`.
2. **Compute/Scratch Tiers (`v3+`) & Honest Empirical Levin $Kt$ Boundary:** Rather than a single hard-coded linear fuel cap, Archive v3+ declares a policy-enforced Compute Tier (`0`: Real-Time `64*N + 100k` ops & `32 KiB` scratchpad; `1`: Compute `1024*N + 1M` ops & `<= 4*N` scratchpad; `2`: Archival `min(2B, 32768*N + 16M)` ops & `<= 4*N` scratchpad). Under **Axis A (ISA Expressiveness Upper Bound — strictly outside `python/kol/`, zero $\pi$-lookup in the encoder)**, our two 50,000-byte $\pi$ benchmarks empirically map a sharp **Kolmogorov-vs-Levin-$Kt$ Pareto trade-off** on a scalar bytecode VM:
   * **$O(N^2)$ Base-$10^{14}$ Machin (`EXP-016c`):** **`451 B`** archive (`388 B` bytecode, `0 B` residual, `56.0 KiB` RAM) at **`~1.46B` ops** (Tier 2 archival, `25.5 s` native / `30.3 s` Wasm32).
   * **Sub-Quadratic 13-Subroutine `CALL`/`RET` Binary-Splitting Chudnovsky (`EXP-022`):** Cuts ops **`2.48×`** (`589.3M` ops), native runtime **`2.62×`** (`9.73 s`), and Wasm32 runtime **`3.21×`** (`9.44 s`, `0 B` residual, `195.3 KiB` RAM), **but** requires **`6,510 B`** of bytecode and still sits in Tier 2 (`589.3M > 52.2M` Tier-1 cap) — honestly documenting that sub-quadratic bignum Karatsuba/Newton in a scalar integer VM trades program length $|p|$ for runtime $\log t(p)$.
3. **Strict Layer Attribution Discipline:** Every benchmark separates **Layer 1 (Format Lifting $\Phi$)**, **Layer 2 (`L2_HALT`, `L2_CL_CORE_DSP`, `L2_UNIVERSAL_BYTECODE_FALLBACK` such as bounded-RAM PPM-4)**, and **Layer 3 (Autonomous `KolVM` / `KolVM-CL` / Stitch / `BB-ANS` Synthesis)** so universal statistical fallbacks or format parsing are never conflated with autonomous law discovery.

---

## 5. Beyond Two-Part MDL: Prequential Coding, Bit-Back ELBO, Conditional $K(y \mid x)$ & Structure Functions

`Kol` v2.0 directly operationalizes five modern Algorithmic Information Theory and MDL frameworks inside its `< 100 KiB` Wasm VM:

1. **Prequential MDL via Closed-Loop `KolVM-CL` (`v0.5`, Rissanen 1984; Grünwald 2007):**
   Encoding $k$ parameters explicitly in $p$ incurs an $O\!\left(\frac{k}{2}\log_2 N\right)$ two-part model tax (matching minimax NML regret $\text{COMP}(\mathcal{M}) = \log \sum_{x^N} \sup_\theta P_\theta(x^N)$). By replacing batch open-loop generation with `STEP_PRED`/`STEP_LATENT`/`STEP_DIST`, `KolVM-CL` executes causal adaptive filters, online leaky-Bayes expert switchers, and bijective float lattices scoring cumulative prequential code length:
   $$L_{\text{preq}}(x^N) = \sum_{t=1}^N -\log_2 P(x_t \mid x_{<t})$$
   with zero changepoint bits and $O(1)$ streaming RAM overhead, while **Context Tree Weighting / PPM-D** (Willems et al. 1995) executes as a bounded-RAM `STEP_DIST` universal fallback (`ZPAQL` paradigm).
2. **Bit-Back Variational Algorithmic Compression (`0x0D CL_BB_ANS`, `v2.0` Thesis C, Townsend et al. ICLR 2019):**
   Using a pure `#![no_std]` bijective LIFO 12-bit rANS stack (`crates/kol-core/src/bbans.rs`), the encoder pops noisy quantized program parameters $\tilde{\theta} \sim q(\theta \mid x_b)$ from the existing rANS stack (reclaiming $H(q)$ bits), encodes residuals under $p(x_b \mid \tilde{\theta})$, and pushes $\tilde{\theta}$ under prior $p(\theta)$, paying only the variational KL divergence:
   $$L_{\text{BB-ANS}}(x) \approx D_{\text{KL}}\!\big(q(\theta \mid x)\,\|\,p(\theta)\big) + \mathbb{E}_{q(\theta \mid x)}\!\big[-\log_2 P(x \mid \theta)\big]$$
   Verified empirically in `EXP-023` (`+645 B` strict net bit-back savings vs. exact `--no-bitback` Two-Part MDL across `spline16`, `var16`, and `micro_inr`).
3. **Conditional Kolmogorov Complexity $K(y \mid x)$ (`0x04 MODE_CONDITIONAL_DELTA`, `v2.0`):**
   Binds an external base file $x$ cryptographically by `SHA-256(x)` and pre-loads $x$ as causal prior channel(s) `ch[0..K]`, enabling synthesized nonlinear generative diffs ($y = f_p(x) + r$) that strictly generalize byte-copy delta coders (`bsdiff`, `zstd --patch-from`).
4. **Empirical Kolmogorov Structure Function $h_x(\alpha)$ (Kolmogorov 1974; Vereshchagin & Vitányi 2004):**
   For model complexity budget $\alpha \approx L(p)$, the structure function
   $$h_x(\alpha) = \min_{S \ni x:\; K(S) \le \alpha} \log_2 |S|$$
   traces the exact rate-complexity Pareto knee separating meaningful algorithmic structure from irreducible noise $L(r)$ — rendered live client-side in `web/index.html` alongside zero-decompression pushdown residual anomaly detection (`|r_t| > k\sigma_r`) and progressive Stage-0-to-100 decoding.
5. **Kolmogorov–Deep Learning & Singular Learning Theory Bridges (Shaw et al. ICLR 2026; Urdshals et al. 2025):**
   Shaw et al. (`arXiv:2509.22445`) establish asymptotically optimal Kolmogorov description-length objectives for Transformers while showing standard gradient optimizers struggle to discover concise discrete algorithmic rules from random initialization, and Urdshals et al. (`arXiv:2510.12077`) link MDL to Singular Learning Theory's Real Log Canonical Threshold (RLCT $\lambda$) — motivating `Kol`'s neuro-symbolic synthesis stack (`OE-SyGuS` + differentiable `Soft-KolVM` + E-Graph equality saturation + verifiable MDL-reward LoRA routing).
