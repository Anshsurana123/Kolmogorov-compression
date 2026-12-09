# Information-Theoretic Foundations & Grammar Ledger (`THEORY.md`)

> **Purpose:** Enforce strict Minimum Description Length (MDL) bit accounting, track the fixed decompressor constant $C$, and log every opcode in `KolVM` under an ironclad **No-Oracle Rule**.

---

## 1. Two-Part MDL Bit-Budget Equation

For an $N$-byte input file $x \in \{0, \dots, 255\}^N$ lifted into $M \ge 1$ channels $x^{(0)}, \dots, x^{(M-1)}$, every `.kol` archive's exact stored size is accounted honestly as:

$$L_{\text{total}}(x) = L_{\text{hdr}} + \sum_{c=0}^{M-1} \Big( L_{\text{ch\_hdr}}^{(c)} + L_{\text{prog}}(p^{(c)}) + L_{\text{res}}\big(r^{(c)}\big) \Big)$$

where:
* $L_{\text{hdr}}$ is the fixed global file header (52 bytes in `.kol` v1, including the 32-byte `SHA-256` integrity digest).
* $L_{\text{prog}}(p^{(c)})$ is the exact encoded bytecode length of Channel $c$'s program (0 bytes if fallback mode).
* $r^{(c)} = x^{(c)} \ominus \hat{x}^{(c)}$ is the invertible modular residual stream where $\hat{x}^{(c)} = U_{\text{KolVM}}(p^{(c)};\; x^{(0 \dots c-1)})$.
* $L_{\text{res}}(r^{(c)})$ is the exact stored residual payload length under the chosen residual codec (`EXACT_ZERO`, `SPARSE_RLE_PATCH`, `MOD_ZIGZAG_RANS`, `RAW_MOD_DELTA`, or optional `MOD_DELTA_ZSTD`).

### Additive Constant $C$ Discipline
True Kolmogorov complexity $K_U(x)$ is defined up to the constant size $C = |U|$ of the universal interpreter $U$. To prevent "smuggling complexity into the decompressor":
* We report $C_{\text{minimal}}$ (compiled size of the `#![no_std]` `kol-core` decompressor binary / Wasm module) alongside every benchmark table.
* $C$ is held **fixed** across all files and all tiers.

---

## 2. The No-Oracle Rule (Anti-Cheating Invariant)

**Strict Rule:** No opcode in `KolVM` may encode dataset-specific knowledge, precomputed mathematical sequences (e.g., `PI_DIGIT`, `PRIME_TABLE`), or benchmark-specific templates. Every opcode MUST be a general-purpose arithmetic, bitwise, fixed-point, control-flow, memory, or structural-channel primitive.

---

## 3. `KolVM` v0.1 Instruction Set Registry (28 General-Purpose Opcodes)

All registers `r0..r15` hold 64-bit signed two's-complement integers (`i64`). Fixed-point operations interpret register values as **`I32F32`** (signed 32-bit integer part, 32-bit fractional part; scale factor $2^{32}$), computed strictly with deterministic bit-exact integer shifts and CORDIC iterations (`fixed` + `cordic` crates, `#![no_std]`, zero FPU/host-`libm` calls).

| Opcode | Mnemonic | Encoding | Semantics (All Integer Ops Wrapping; Div-by-Zero = Deterministic Trap) | Date Added |
| :---: | :--- | :--- | :--- | :---: |
| `0x00` | `HALT` | `op` | Terminate program cleanly. | 2026-12-09 |
| `0x01` | `LOAD_IMM` | `op, rd, varint_s64` | `R[rd] = imm` (ZigZag LEB128 signed 64-bit constant). | 2026-12-09 |
| `0x02` | `MOV` | `op, rd, rs` | `R[rd] = R[rs]` | 2026-12-09 |
| `0x03` | `ADD` | `op, rd, ra, rb` | `R[rd] = R[ra].wrapping_add(R[rb])` | 2026-12-09 |
| `0x04` | `SUB` | `op, rd, ra, rb` | `R[rd] = R[ra].wrapping_sub(R[rb])` | 2026-12-09 |
| `0x05` | `MUL` | `op, rd, ra, rb` | `R[rd] = R[ra].wrapping_mul(R[rb])` | 2026-12-09 |
| `0x06` | `DIV` | `op, rd, ra, rb` | Signed integer division (traps if `R[rb] == 0`; saturating on `i64::MIN / -1`). | 2026-12-09 |
| `0x07` | `MOD` | `op, rd, ra, rb` | Euclidean modulo `R[ra].rem_euclid(R[rb])` (traps if `R[rb] == 0`). | 2026-12-09 |
| `0x08` | `AND` | `op, rd, ra, rb` | `R[rd] = R[ra] & R[rb]` | 2026-12-09 |
| `0x09` | `OR` | `op, rd, ra, rb` | `R[rd] = R[ra] \| R[rb]` | 2026-12-09 |
| `0x0A` | `XOR` | `op, rd, ra, rb` | `R[rd] = R[ra] ^ R[rb]` | 2026-12-09 |
| `0x0B` | `SHL` | `op, rd, ra, rb` | `R[rd] = R[ra].wrapping_shl((R[rb] as u32) & 63)` | 2026-12-09 |
| `0x0C` | `SHR` | `op, rd, ra, rb` | Arithmetic right shift `R[ra].wrapping_shr((R[rb] as u32) & 63)` | 2026-12-09 |
| `0x0D` | `SHR_U` | `op, rd, ra, rb` | Logical unsigned right shift `((R[ra] as u64).wrapping_shr(...)) as i64` | 2026-12-09 |
| `0x0E` | `FX_MUL` | `op, rd, ra, rb` | Deterministic `I32F32` fixed-point multiply: `((ra as i128 * rb as i128) >> 32) as i64`. | 2026-12-09 |
| `0x0F` | `FX_DIV` | `op, rd, ra, rb` | Deterministic `I32F32` fixed-point divide (traps if `rb == 0`). | 2026-12-09 |
| `0x10` | `FX_SIN` | `op, rd, ra` | Deterministic CORDIC `sin(ra)` in `I32F32` (range-reduced to $[-\pi, \pi]$ via fixed-point math). | 2026-12-09 |
| `0x11` | `FX_COS` | `op, rd, ra` | Deterministic CORDIC `cos(ra)` in `I32F32` (range-reduced to $[-\pi, \pi]$). | 2026-12-09 |
| `0x12` | `FX_SQRT` | `op, rd, ra` | Deterministic CORDIC `sqrt(ra)` in `I32F32` (traps if `ra < 0`). | 2026-12-09 |
| `0x13` | `CMP_LT` | `op, rd, ra, rb` | `R[rd] = if R[ra] < R[rb] { 1 } else { 0 }` | 2026-12-09 |
| `0x14` | `CMP_EQ` | `op, rd, ra, rb` | `R[rd] = if R[ra] == R[rb] { 1 } else { 0 }` | 2026-12-09 |
| `0x15` | `JMP` | `op, varint_s32` | Relative bytecode jump `pc = pc + offset` (bounds-checked). | 2026-12-09 |
| `0x16` | `JZ` | `op, rs, varint_s32` | Relative jump if `R[rs] == 0`. | 2026-12-09 |
| `0x17` | `JNZ` | `op, rs, varint_s32` | Relative jump if `R[rs] != 0`. | 2026-12-09 |
| `0x18` | `MEM_LOAD` | `op, rd, r_addr` | Load `i64` from bounded scratchpad `mem[idx]` (traps if out of bounds). | 2026-12-09 |
| `0x19` | `MEM_STORE` | `op, r_addr, r_val` | Store `i64` into bounded scratchpad `mem[idx]` (traps if out of bounds). | 2026-12-09 |
| `0x1A` | `EMIT_U8` | `op, rs` | Append `(R[rs] & 0xFF) as u8` to output buffer (traps if `len == max_output_bytes`). | 2026-12-09 |
| `0x1B` | `EMIT_I32LE` | `op, rs` | Append `(R[rs] as i32).to_le_bytes()` (4 bytes) to output buffer (bounds-checked). | 2026-12-09 |
| `0x1C` | `READ_CH_U8` | `op, rd, ch_idx, r_pos` | **Cross-channel causal read:** `R[rd] = prior_channels[ch_idx][R[r_pos]] as i64` (traps if `ch_idx >= current_ch` or OOB). | 2026-12-09 |
| `0x1D` | `READ_CH_I32LE` | `op, rd, ch_idx, r_elem` | **Cross-channel causal read (32-bit):** reads little-endian `i32` element `r_elem` from already-decoded `prior_channels[ch_idx]`. | 2026-12-09 |
| `0x1E` | `OUT_LEN` | `op, rd` | `R[rd] = target_output_bytes as i64` (allows loops to run for exact channel byte length without hardcoding constants). | 2026-12-09 |

---

## 4. Incompressibility Boundary
By the Pigeonhole Principle, at least $1 - 2^{-k}$ of all $N$-byte files cannot be compressed by $k$ bits by any lossless compressor. Whenever $\min_p L_{\text{total}}(x; p)$ exceeds `MODE_RAW` (or `MODE_ZSTD` in Phase 1+), the compressor selects the fallback mode, guaranteeing worst-case expansion is strictly bounded by $L_{\text{hdr}} = 52$ bytes.
