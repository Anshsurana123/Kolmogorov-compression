# Binary Archive Format Specification (`spec/FORMAT.md`)

> **Versions:** `.kol` v1 (`0x01`), v2 (`0x02`), v3 (`0x03`, `KolVM-CL`), v4 (`0x04`, `KolVec` SIMD + 64K Checkpoints), & **`.kol` v5 (`0x05`, `CALL`/`RET` Subroutines + `EMIT_SLICE` Grammars + `0x0D CL_BB_ANS` Bit-Back + `0x04 MODE_CONDITIONAL_DELTA` $K(y \mid x)$)**  
> **Endianness:** All multi-byte integers are **little-endian**. All unsigned variable-length integers (`varint_u64`) use unsigned LEB128; signed constants (`varint_s64`, `varint_s32`) use ZigZag + LEB128 (`zigzag(v) = (v << 1) ^ (v >> (W - 1))`).  
> **Independent Verification:** Wire conformance is verified continuously by a clean-room independent Python decoder in [`tests/test_format_spec_independent_decoder.py`](../tests/test_format_spec_independent_decoder.py).

---

## 1. Global File Header (Fixed 52 Bytes)

```text
Offset  Size  Field            Description
------  ----  ---------------  ----------------------------------------------------------
0       4     magic            ASCII "KOL1" (0x4B, 0x4F, 0x4C, 0x31)
4       1     version          Format version: 0x01..=0x05 (v5 adds CALL/RET/EMIT_SLICE, CL_BB_ANS, ConditionalDelta)
5       1     mode             Archive mode:
                                 0x00 = MODE_RAW_FALLBACK (passthrough original bytes)
                                 0x01 = MODE_PROGRAM_RESIDUAL (KolVM + residual channels)
                                 0x02 = MODE_ZSTD_FALLBACK (v2+ only: raw zstd payload)
                                 0x03 = MODE_CHUNKED_STREAM (v2+ only: sequential sub-archives)
                                 0x04 = MODE_CONDITIONAL_DELTA (v5 only: content-addressed K(y | x))
6       1     lift_id          Structural channel lifting transform:
                                 0x00 = LIFT_NONE (1 single channel)
                                 0x01 = LIFT_FIXED_STRIDE (interleaved M i32 channels)
                                 0x02 = LIFT_CSV_SCHEMA (canonical ASCII i32 CSV -> M i32 chs)
                                 0x03 = LIFT_GENERAL_TABLE (v2 only: universal CSV/TSV/fixed-ws)
                                 0x04 = LIFT_FRAMED_BINARY (v2 only: headers/BE/float/12-bit/mixed)
7       1     num_channels     Number of channels M (1..=64; must be 1 for RAW/ZSTD/CHUNKED)
8       8     original_size    Exact original uncompressed file size N in bytes (u64 LE)
16      32    sha256           SHA-256 digest of exact original bytes (mandatory verify!)
48      4     lift_param       Lift metadata (u32 LE): `M * 4` for FixedStride; MUST be `0`
                               for all other modes/lifts (non-zero rejected as InvalidHeaderField).
```

**Header Size Invariant:** $L_{\text{hdr}} = 52$ bytes (constant for every `.kol` v1 and v2 archive).

**Strict Header Safety Invariants:**
1. Decoders MUST check `original_size <= limits.max_output_bytes` **before** allocating any output buffer.
2. All slice advances MUST use checked arithmetic (`pos.checked_add(len)` + `.get(pos..end)`); unchecked `pos + len` wrap-arounds are forbidden on both 64-bit and 32-bit (`wasm32`) targets.
3. Trailing bytes after the end of the decoded payload MUST return `Err(ArchiveError::TrailingBytes)`.

---

## 2. Mode Payloads

### 2.1 `MODE_RAW_FALLBACK` (`mode = 0x00`)
Requires `num_channels == 1`, `lift_id == 0x00`, `lift_param == 0`. Immediately following byte 52 are the exact `original_size` raw bytes.
* **Worst-case incompressible file expansion:** Exactly **+52 bytes**.

### 2.2 `MODE_ZSTD_FALLBACK` (`mode = 0x02`, v2 only)
Requires `version == 0x02`, `num_channels == 1`, `lift_id == 0x00`, `lift_param == 0`. Immediately following byte 52 are the raw RFC 8878 Zstandard frame bytes directly (no leading `zstd_len` prefix); bounded decompression MUST yield `original_size` bytes and MUST consume the entire remaining archive slice with zero trailing bytes (`Err(ArchiveError::TrailingBytes)` otherwise). Decoders compiled without the `zstd-decode` feature (`$C_{\text{minimal}}$`) return `Err(ArchiveError::UnsupportedMode(2))`.

### 2.3 `MODE_CHUNKED_STREAM` (`mode = 0x03`, v2 only)
Requires `version == 0x02`, `num_channels == 1`, `lift_id == 0x00`, `lift_param == 0`. Immediately following byte 52 sits an upfront chunk index table followed by the concatenated chunk archives:
1. `num_chunks: varint_u64` (`num_chunks <= min(original_size + 1, 1_048_576)`; must be `>= 1` when `original_size > 0`).
2. `num_chunks` index entries: `(chunk_arc_len: varint_u64, chunk_raw_len: varint_u64)`. Every entry MUST satisfy `chunk_arc_len >= 52` and `chunk_raw_len > 0` (except a single 0-byte chunk when `original_size == 0 && num_chunks == 1`), and $\sum \text{chunk\_raw\_len} = \text{original\_size}$.
3. `num_chunks` concatenated self-contained `.kol` sub-archives (of lengths `chunk_arc_len[0..num_chunks]`, non-nested: sub-archive `mode != 0x03`). All sub-chunks share ONE single cumulative VM fuel budget computed once from the outer `original_size` and ONE cumulative memory cap. Concatenating all decoded chunks MUST equal `original_size`, consume the entire archive with zero trailing bytes, and match the outer header `sha256`.

### 2.4 `MODE_PROGRAM_RESIDUAL` (`mode = 0x01`)
When `version == 0x03`, immediately following byte 52 sits the **Archive v3 Compute/Scratch Tier Extension**:
* `compute_tier: u8` (`0` = Real-Time `64*N + 100k` ops & fixed `32 KiB` scratchpad; `1` = Compute `1024*N + 1M` ops & proportional scratchpad `<= max(32 KiB, 4 * original_size)`; `2` = Archival `min(2B, 32768*N + 16M)` ops & proportional scratchpad `<= max(32 KiB, 4 * original_size)`). Decoders MUST reject `compute_tier > limits.max_compute_tier` or `compute_tier > 2` with `Err(ArchiveError::InvalidHeaderField)`.
* `scratch_words: varint_u64` (**present ONLY when `compute_tier > 0`**; implicit `4096` words when `compute_tier == 0`). Must satisfy `scratch_words >= 1` and `scratch_words * 8 <= min(limits.max_scratch_words * 8, tier_scratch_cap_bytes(original_size, compute_tier))`.

Following the optional v3 tier extension sits an optional **Lift Schema Block** (present when `lift_id ∈ {0x02, 0x03, 0x04}`), followed by $M$ consecutive **Channel Blocks** (`c = 0 .. M-1`) decoded strictly in ascending order so Channel `c` can read already-decoded Channels `0 .. c-1` via `READ_CH_*`.

#### Channel Block Layout
```text
Field                 Type         Description
--------------------  -----------  ------------------------------------------------------
channel_len           varint_u64   Exact uncompressed byte length of Channel c
elem_width            u8           Element width in bytes: {1, 2, 4, 8} (v1: {1, 2, 4})
residual_codec_id     u8           Residual codec selector:
                                     0x00 = EXACT_ZERO (0 residual bytes)
                                     0x01 = SPARSE_RLE_PATCH
                                     0x02 = MOD_ZIGZAG_RANS (v1 byte-aligned rANS)
                                     0x03 = RAW_MOD_DELTA
                                     0x04 = SPLIT_ESCAPE_RANS (v2/v3)
                                     0x05 = [DELETED in v0.5 C_minimal; superseded by KolVM-CL]
                                     0x06 = [DELETED in v0.5 C_minimal; superseded by KolVM-CL]
                                     0x07 = MOD_DELTA_ZSTD (v2/v3 full only: ADR-004)
                                     0x08 = CL_ADAPTIVE_RICE_RANS (v3 closed-loop: STEP_PRED / STEP_LATENT)
                                     0x09 = CL_MULTI_CTX_RANS (v3 closed-loop: 1..=16 contexts)
                                     0x0A = CL_RANGE_DIST (v3 closed-loop: 32-bit range coder for STEP_DIST)
                                     0x0B = VEC_RANS8 (v4+ KolVec: 8-way interleaved rANS + 64K checkpoints)
                                     0x0C = VEC_BITPACK (v4+ KolVec: 64-elem SIMD bitpacking + 64K checkpoints)
                                     0x0D = CL_BB_ANS (v5 closed-loop Bit-Back Variational rANS)
prog_len              varint_u64   Byte length of KolVM / KolVM-CL bytecode for Channel c
prog_bytes            [u8]         KolVM / KolVM-CL bytecode (len = prog_len)
res_len               varint_u64   Byte length of encoded residual / coroutine entropy stream
res_bytes             [u8]         Encoded residual / coroutine stream bytes (len = res_len)
```

---

## 3. Residual Codec Wire Encodings

Let $\hat{x}$ be the `channel_len`-byte prediction emitted by `KolVM` (zero-padded if the program halts early, trapped if it emits beyond `channel_len`). Element width $w \in \{1, 2, 4, 8\}$ divides `channel_len` into $N_c = \text{channel\_len} / w$ signed little-endian elements (`i8`, `i16`, `i32`, `i64`). Signed modular residual is $r_i = \text{wrap}_w(x_i - \hat{x}_i)$, and reconstruction is $x_i = \text{wrap}_w(\hat{x}_i + r_i)$. ZigZag maps signed $r_i$ to unsigned $u_i \in [0, 2^{8w}-1]$.

### Shared Byte-Aligned rANS Primitives (`SCALE = 4096 = 2^12`, `RANS_L = 1 << 23`)
* **v1 Standard rANS (`rans_encode_bytes`):**
  1. `out_len: varint_u64` (if `0`, stream ends immediately).
  2. `active: u16 LE` (`1..=256`).
  3. `active` pairs of `(sym: u8, freq: u16 LE)` where `freq >= 1`, symbols are unique, and $\sum \text{freq} = 4096$.
  4. `init_state: u32 LE`, followed by forward-renormalized byte stream; after emitting `out_len` symbols, final `state` MUST equal `RANS_L` and `pos == payload.len()`.
* **v2 Compact-Header rANS (`rans_encode_compact`):**
  1. `out_len: varint_u64` (if `0`, stream ends immediately).
  2. `active_minus_1: u8` (`active = active_minus_1 + 1`, `1..=256`).
  3. `active` ascending symbol entries: `(sym_gap: u8, freq_minus_1: varint_u64)` where `sym_0 = sym_gap_0`, `sym_k = sym_{k-1} + 1 + sym_gap_k`, `freq = freq_minus_1 + 1`, and $\sum \text{freq} = 4096$.
  4. `init_state: u32 LE` + identical rANS core stream.

### Codec Payloads
1. **`0x00 EXACT_ZERO`:** `res_len = 0`. Every element matches $\hat{x}_i$ bit-exactly.
2. **`0x01 SPARSE_RLE_PATCH`:** Concatenated `(zero_run: varint_u64, delta_zigzag: varint_u64)` pairs until end-of-payload. Trailing untouched elements have $r = 0$.
3. **`0x02 MOD_ZIGZAG_RANS`:** The $N_c$ ZigZag element deltas are each serialized as `varint_u64` into a temporary byte stream $B$, then $B$ is encoded with **v1 Standard rANS** (`rans_encode_bytes`).
4. **`0x03 RAW_MOD_DELTA`:** Exact `channel_len` raw byte deltas $d_i = (x_i - \hat{x}_i) \bmod 256$.
5. **`0x04 SPLIT_ESCAPE_RANS` (v2):**
   * When `elem_width == 1`: directly `rans_compact(u_bytes)` (single compact rANS stream of `count` unsigned bytes; no `prim_len` or overflow stream).
   * When `elem_width > 1`: splits each ZigZag delta $u_i$ into a 1-byte `tag = min(u_i, 255)` (len $N_c$) and an overflow escape stream of `varint_u64(u_i - 255)` for every $u_i \ge 255$. Wire payload: `prim_len: varint_u64`, `prim_bytes: [u8]` (`rans_compact(tags)` of exact length `prim_len`), `ov_mode: u8` (`0` = no escapes, remaining payload MUST be empty; `1` = raw concatenated `varint_u64(u_i - 255)` bytes to end of payload; `2` = `rans_compact(escapes)` to end of payload; no separate `esc_len` prefix).
6. **`0x05 DELTA_ZIGZAG_RANS` (v2):** `order: u8` (`1` or `2`), followed by `SPLIT_ESCAPE_RANS` over the `order`-th wrapping signed temporal differences (`d[0] = r[0]`, `d[i] = wrap_w(r[i] - r[i-1])` repeated `order` times).
7. **`0x06 LPC_AR_ZIGZAG_RANS` (v2):** `order: u8` (`1..=8`), `shift: u8` (`12`), `order` quantized `i16 LE` coefficients $q_0 \dots q_{p-1}$, followed by `SPLIT_ESCAPE_RANS` over wrapping Q12 AR($p$) innovations:
   * For $t = 0$: $\hat{r}_0 = 0$; for $0 < t < p$: $\hat{r}_t = r_{t-1}$; for $t \ge p$: $\hat{r}_t = \text{wrap}_w\big((\;2048 + \sum_{k=0}^{p-1} q_k \cdot r_{t-1-k}\;) \gg 12\big)$ using exact `i128` accumulation.
8. **`0x07 MOD_DELTA_ZSTD` (v2/v3 full / ADR-004):** `filter_id: u8` followed by a single RFC 8878 Zstandard frame (strictly zero trailing bytes):
   * `0`: raw signed LE elements + Zstd frame
   * `1`: byte-plane transposed (`width > 1`) signed LE elements + Zstd frame
   * `2`: order-1 temporal delta + byte-plane shuffle signed LE + Zstd frame
   * `3`: order-2 temporal delta + byte-plane shuffle signed LE + Zstd frame
   * `4`: `order: u8` (`1..=8`), `order x i16 LE` Q12 LPC coeffs, Q12 AR($p$) signed innovations + byte-plane shuffle + Zstd frame
   * `5` *(v0.3)*: ZigZag-mapped unsigned LE + byte-plane shuffle (`width > 1`) + Zstd frame
   * `6` *(v0.3)*: order-1 temporal delta + ZigZag-mapped unsigned LE + byte-plane shuffle + Zstd frame
   * `7` *(v0.3)*: order-2 temporal delta + ZigZag-mapped unsigned LE + byte-plane shuffle + Zstd frame
   * `8` *(v0.3)*: `order: u8` (`1..=8`), `order x i16 LE` Q12 LPC coeffs, Q12 AR($p$) innovations + ZigZag-mapped unsigned LE + byte-plane shuffle + Zstd frame.
9. **`0x08 CL_ADAPTIVE_RICE_RANS` (v3 closed-loop `STEP_PRED` / `STEP_LATENT`):**
   * Wire layout: `flags: u8` (`bits 0..=3 = scale_shift`, `bit4 = direct_k`, `bit5 = has_exc`, `bit6 = is_latent`, `bit7` MUST be `0`), two optional compact-rANS streams (`len0: varint_u64`, `stream0` for `k == 0`; `len1: varint_u64`, `stream1` for `k > 0`; each encoding quotient tags `0..=15` with `15` as escape), an overflow escape section (`ov_mode: u8` in `{0, 1, 2}`, followed by `ov_len: varint_u64`, `ov_bytes` when `ov_mode != 0`), `lsb_len: varint_u64`, `lsb_bytes` (LSB-first Rice remainder bitstream; trailing unused padding bits MUST be zero), and when `has_exc == 1`, a sparse exception overlay `exc_slice` to end of payload (`n_exc: varint_u64`, followed by `n_exc` tuples of `(idx_gap: varint_u64, raw_elem: [u8; w])` applied in-place after VM completion).
   * At each step with causal context `ctx = r_ctx`: `eff = (max(0, ctx) as u64) >> scale_shift`; `k = min(62, eff)` if `direct_k` else `(0 if eff <= 1 else min(62, 63 - eff.leading_zeros()))`. Decodes `q` from stream `0` (`k==0`) or `1` (`k>0`), reads `k` LSB bits `rem`, reconstructs ZigZag delta `u = (q << k) | rem`, signed residual `r = unzigzag(u)`. For `STEP_PRED`, returns and emits `true_x = wrap_w(pred + r)`; for `STEP_LATENT`, returns `true_z = wrap_64(pred + r)` without emitting (program emits reconstructed output via `EMIT_*`, followed by optional `exc_slice`).
10. **`0x09 CL_MULTI_CTX_RANS` (v3 closed-loop `STEP_PRED` / `STEP_LATENT`):**
   * Wire layout: `flags: u8` (`bits 0..=3 = num_ctx - 1` for `1..=16` contexts, `bit4 = has_exc`, `bit5 = is_latent`, `bits 6..=7` MUST be `0`), `num_ctx` optional compact-rANS streams (`len_c: varint_u64`, `stream_c`), an overflow escape section (`ov_mode`, `ov_len`, `ov_bytes`) when `is_latent || elem_width > 1`, and `exc_slice` to end of payload when `has_exc == 1`. At each step, selects stream `c = clamp(ctx, 0, num_ctx - 1)` and decodes a byte tag (`< 255` direct, `255` + overflow varint when `is_latent || elem_width > 1`).
11. **`0x0A CL_RANGE_DIST` (v3 closed-loop `STEP_DIST`):**
   * Wire layout: empty if 0 steps; otherwise a 32-bit carry-buffered LZMA-style range-coded bitstream starting with `0x00` carry byte + 4-byte big-endian initial `code` word (`range = 0xFFFF_FFFF`, `RANGE_TOP = 1 << 24`). At each `STEP_DIST rd, r_ptr, r_len` (`1 <= len <= 257`), the VM reads `mem[ptr .. ptr + len]` where each 64-bit word encodes `(sym << 32) | freq` (`sym <= 256`, `freq >= 1`, `sum(freq) <= 65536`), decodes `sym` directly from the discrete distribution (`step = range / total`, `target = code / step`), emits `sym as u8` if `0 <= sym < 256` (allowing `sym == 256` as an escape symbol!), and returns `sym` in `rd`. All input bytes MUST be consumed at end of channel.

### Archive v3 `KolVM-CL` Opcodes (`version == 0x03`, strictly deterministic, zero FPU)
* `0x29 MUL_HI_S rd, ra, rb`: upper 64 bits of signed `i128(ra) * i128(rb)` (`((a as i128 * b as i128) >> 64) as i64`)
* `0x2A MUL_HI_U rd, ra, rb`: upper 64 bits of unsigned `u128(ra as u64) * u128(rb as u64)` (`(((a as u64 as u128) * (b as u64 as u128)) >> 64) as i64`)
* `0x2B STEP_PRED rd, r_pred, r_ctx`: closed-loop coroutine step; yields `(pred, ctx)` to host entropy decoder, emits reconstructed `true_x` (LE `elem_width`), returns `true_x` in `rd`
* `0x2C STEP_LATENT rd, r_pred, r_ctx`: bijective latent coroutine step; yields `(pred, ctx)` to host entropy decoder, returns `true_z` in `rd` without emitting bytes (program emits reconstructed output via `EMIT_*`, followed by optional sparse exception overlay $E_{\text{exc}}$)
* `0x2D STEP_DIST rd, r_ptr, r_len`: universal discrete distribution coroutine step; decodes symbol from `mem[r_ptr .. r_ptr + r_len]` (`(sym << 32) | freq`), emits `sym` as `u8` if `sym in 0..256`, returns `sym` in `rd`
* `0x2E BIT_LEN rd, ra`: unsigned bit-length `64 - (ra as u64).leading_zeros()` (`0` for `0`, `1..=64` otherwise)

### Archive v4 `KolVec` Block-Vector SIMD ISA & 64K State Checkpoints (`version == 0x04`, `#![forbid(unsafe_code)]`, Zero FPU)
* **Vector Register File:** 8 vector registers `v0..v7` of 64 × `i64` lanes (`VEC_LEN = 64`), plus 16 scalar registers `r0..r15` (with `r8..r15` holding causal checkpoint carry state).
* **Vector Opcodes (`0x30..=0x3B` + shared `0x00 HALT` & `0x01 LOAD_IMM`):**
  * `0x30 VLOAD_IOTA vd, r_base, r_step`: `vd[j] = r[base] + (global_offset + j) * r[step]`
  * `0x31 VBROADCAST vd, r_val`: broadcast `r[val]` to all 64 lanes
  * `0x32 VADD` / `0x33 VSUB` / `0x34 VMUL`: 64-lane wrapping add / sub / mul
  * `0x35 VSHIFT vd, va, mode_amt`: 64-lane shift (`mode = mode_amt >> 6`: `0=SHL`, `1=SHR_S`, `2=SHR_U`; `amt = mode_amt & 63`)
  * `0x36 VBITOP vd, va, vb, mode`: 64-lane bitwise op (`0=XOR`, `1=AND`, `2=OR`)
  * `0x37 VFIR vd, flags`: fused vectorized filter (`flags=0`: Delta-1 + `VSTEP_PRED`; `flags=1`: Delta-2 + `VSTEP_PRED`; `flags=2`: cross-channel fixed-point FIR dot product; `flags=3`: causal Q12 AR($p$) + `VSTEP_PRED`)
  * `0x38 VREAD_CH vd, ch_idx, ch_width`: bulk 64-element read from already-decoded prior channel `ch_idx`
  * `0x39 VSTEP_PRED vd_true, v_pred`: decode 64 residuals, SIMD-add `v_pred + res`, write `cnt` elements to output
  * `0x3A VSTEP_LATENT_F64 vd_latent, v_pred, r_mul, r_div, r_off`: 64-lane zero-FPU deterministic integer-to-IEEE-754 binary64 lattice reconstruction (`(r_mul * z + r_off) / r_div` round-to-nearest-even; `v_pred = 0xFF` enables fused Delta-1 latent carry in `r8`)
  * `0x3B VLOOP_END rel_i32`: advance `block_off += min(64, rem)`; branch back if `block_off < chunk_elems`
* **Checkpointed Vector Residual Codecs (`0x0B VEC_RANS8`, `0x0C VEC_BITPACK`):**
  * Header: `ckpt_block_elems: varint_u64` (default `65_536`), `num_ckpts: varint_u64`, followed by `num_ckpts` entries `(chunk_byte_len: varint_u64, carry_len: u8, carry: [varint_s64; carry_len])`, followed by `num_ckpts` independent checkpoint chunk payloads (enabling multi-core parallel decompression AND $O(1)$ random-access row slicing).
  * `0x0B VEC_RANS8` chunk: `flags: u8` (`bit0 = has_exc`), compact rANS frequency table, `8 × u32 LE` initial states (`>= RANS_L`), `stream_len: varint_u64`, `stream_bytes`, optional `esc_len` + `escapes` (`elem_width > 1`), optional sparse exception overlay. All 8 states MUST end at `RANS_L` with 0 unread bytes.
  * `0x0C VEC_BITPACK` chunk: `flags: u8` (`bit0 = has_exc`), sequence of `(bw: u8, packed_zigzag_bits)` per 64-element block (unused trailing bits MUST be `0`), optional sparse exception overlay.

### Archive v5 Extensions (`version == 0x05`, Zero Heap, `#![forbid(unsafe_code)]`, Zero FPU)
* **Bounded Subroutines & Executable Grammar Opcodes (`0x40..=0x43`, fixed call stack `CALL_STACK_DEPTH = 16`):**
  * `0x40 CALL rel_i32`: push return `pc` onto fixed `[usize; 16]` call stack (`Err(VmError::CallStackOverflow)` if depth == 16), jump to `pc + rel_i32` (`Err(VmError::JumpOutOfBounds)` if OOB).
  * `0x41 RET`: pop return `pc` from fixed call stack (`Err(VmError::CallStackUnderflow)` if empty) and resume execution.
  * `0x42 EMIT_SLICE len: varint_u64, bytes: [u8; len]`: emit literal byte slice directly to channel output in 1 instruction (fuel-metered by slice length + bounded by `target_output_bytes`).
  * `0x43 EMIT_MEM_BYTES r_ptr, r_len`: emit `r_len` bytes packed as 8 LE bytes per scratchpad `i64` word starting at `mem[r_ptr]` (bounds-checked against `scratch_words` and `target_output_bytes`).
* **Codec `0x0D CL_BB_ANS` (Bijective LIFO Bit-Back Variational rANS, `version == 0x05`):**
  * Wire payload: `flags: u8` (`bits 0..=3 = scale_shift`, `bit4 = direct_k`, `bit5 = disable_bitback`, `bits 6..=7` MUST be `0`), `num_params: varint_u64` (`1..=64`), `block_elems: varint_u64`, `prior_scale: varint_u64` (`1..=2048`), `post_scale: varint_u64` (`1..=2048`), `post_prog_len: varint_u64`, `post_prog: [u8; post_prog_len]`, 16-symbol compact Rice quotient frequency table (`16` entries summing to `4096`), `init_pad_bytes: varint_u64`, `init_state: u32 LE` (`>= 1 << 23`), followed by reversed LIFO rANS byte stack.
  * Bijective `DiscreteLaplace(center, scale)` uses exact geometric quotient tags `0..=10` + escape tag `11` followed by **bijective base-15** nibbles (`0..=14` = digits `1..=15`, terminated by `15`).
  * Block decode loop (`b = 0..B`): (1) pop `num_params` parameters `theta` from LIFO stack under `DiscreteLaplace(0, prior_scale)` into `mem[0..num_params]`; (2) execute `pred_prog` with `BbStepDecoder` popping block residuals from the SAME LIFO stack; (3) if `disable_bitback == 0 && b + 1 < B`, run deterministic `post_prog` on decoded block to compute `(mu_q, sigma_q)` and push `theta` BACK onto the LIFO stack under `DiscreteLaplace(mu_q, sigma_q)` (recovering `H(q(theta | x_b))` bits for block `b + 1`). Final state MUST equal `RANS_L` (`1 << 23`) with zero unread bytes.
* **Mode `0x04 MODE_CONDITIONAL_DELTA` (Content-Addressed Conditional Kolmogorov Archive $K(y \mid x)$, `version == 0x05`):**
  * Immediately after byte 52 (before the v3/v5 tier extension and channel blocks) sits the **Conditional Base Header**:
    * `base_sha256: [u8; 32]` (cryptographic SHA-256 of required external base file $x$)
    * `base_size: u64 LE` (exact byte length of external base file $x$)
    * `base_flags: u8` (`0` = single raw base channel `ch[0]`; `1` = `num_base_ch: u8` + `base_widths: [u8; num_base_ch]` fixed-stride pre-lifted base channels `ch[0..num_base_ch]`)
  * Decoders MUST verify `base_x` is provided (`Err(ArchiveError::BaseRequired)` if missing), `base_x.len() == base_size` and `SHA-256(base_x) == base_sha256` (`Err(ArchiveError::BaseChecksumMismatch)` otherwise), pre-load base channel(s) at `ch[0..K]`, and decode target channel(s) `y` at indices `K..K+M` (giving `y`'s `KolVM` / `KolVM-CL` programs full `READ_CH_*` access to `x`!).

---

## 4. Channel Unlifting & Schema Blocks (`lift_id`)

* **`0x00 LIFT_NONE`:** Strictly requires `num_channels == 1` (`Err(ArchiveError::InvalidChannelCount)` if `num_channels != 1`). Output is directly `channels[0]`.
* **`0x01 LIFT_FIXED_STRIDE`:** Strictly requires `original_size % (num_channels * 4) == 0`, `lift_param == num_channels * 4`, and every channel `elem_width == 4`, `channel_len == original_size / num_channels`. Row `r` concatenates `channels[0][4r..4r+4] || ... || channels[M-1][4r..4r+4]`.
* **`0x02 LIFT_CSV_SCHEMA`:** Preceding the $M$ Channel Blocks sits: `csv_header_len: varint_u64`, `csv_header: [u8]`, `delimiter: u8`, `newline_flags: u8` (`bit0 = CRLF`, `bit1 = trailing_newline`, bits `2..7` MUST be `0`), `num_rows: varint_u64`. Every channel MUST have `elem_width == 4` and `channel_len == num_rows * 4`. Decoders enforce tight row-count & total-memory caps before allocating.
* **`0x03 LIFT_GENERAL_TABLE` (v2):** Preceding the $M$ Channel Blocks sits `GeneralTableSchema`:
  * `preamble_len: varint_u64`, `preamble_bytes: [u8]`
  * `num_rows: varint_u64`, `flags: u8` (`bit0 = CRLF`, `bit1 = trailing_newline`, `bit2 = fixed_width_ws`, bits `3..7` MUST be `0`), `delimiter: u8`
  * `col_order: [u8; M]` (strict permutation mapping channel index `c` → file column index `col_order[c]`)
  * `M` per-channel descriptors in channel order: `kind: u8` (`0=Int32`, `1=Int64`, `2=FixedDec32`, `3=FixedDec64`, `4=Iso8601Ts`, `5=RawStringCol`), `extra1: u8`, `extra2: u8` (`bit0=fixed_dp`, `bit1=show_plus`, `bit2=pad_zero`), `pad_width: u8`, `exc_len: varint_u64`, `exc_bytes: [u8]`. Unused/reserved descriptor fields MUST be `0` (`Int32`/`Int64`: `extra1==0`, `extra2 & !0x06 == 0`; `FixedDec32`: `extra1 in 1..=9`, `extra2 & !0x07 == 0`; `FixedDec64`: `extra1 in 1..=12`, `extra2 & !0x07 == 0`; `Iso8601Ts`: `extra1 in 0..=3`, `extra2 == 0`; `RawStringCol`: `extra1==0`, `extra2==0`, `pad_width==0` if `!fixed_width_ws` else `pad_width > 0`; `pad_zero` requires `pad_width > 0`).
  * `exc_bytes` encodes sparse per-cell exact-text overrides: empty if 0 exceptions; else `exc_mode: u8` (`0=raw`, `1=compact_rans` of `(row_gap, len, raw_bytes)` tuples; `2=compact_rans` of `common_tok` + 1-bit-tagged common-token RLE runs `(gap<<1, run_len-1)` and custom cells `(gap<<1|1, len, raw_bytes)`). All columns share one cumulative exception memory budget (`32 + cell_len` bytes/row). Exception rows are **omitted** from their column's channel stream: numeric channels have exact length `(num_rows - n_exc) * elem_width`, `RawStringCol` stores `(num_rows - n_exc)` NUL-terminated (`0x00`) cell strings (`elem_width = 1`), and unlifting strictly asserts all exception entries and channel bytes are completely consumed (`Err(ArchiveError::TrailingBytes)` otherwise).
* **`0x04 LIFT_FRAMED_BINARY` (v2):** Preceding the $M$ Channel Blocks sits `FramedBinarySchema`:
  * `prefix_len: varint_u64`, `prefix_bytes: [u8]`, `tail_len: varint_u64`, `tail_bytes: [u8]`
  * `pack_mode: u8` (`0 = RecordStruct`, `1 = BitPack12LePair` for 3-byte ↔ 2 × 12-bit signed ADC pairs requiring `M == 2`, `elem_width == 2`)
  * `num_records: varint_u64`, `col_order: [u8; M]` (strict permutation), `M` field descriptors `(elem_width: u8, flags: u8)` where `flags`: `bit0 = FLAG_BIG_ENDIAN`, `bit1 = FLAG_FLOAT_SORTABLE` (bijective order-preserving IEEE-754 float ↔ signed int transform: positive floats flip sign bit, negative floats invert all bits), bits `2..7` MUST be `0`.

---

## 5. Mandatory Verification
After unlifting, the decompressor computes `SHA-256(output)` and compares it to bytes `16..48` of the global header. Any mismatch MUST return `Err(ArchiveError::ChecksumMismatch)` and discard the output.
