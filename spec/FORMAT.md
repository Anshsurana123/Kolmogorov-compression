# Binary Archive Format Specification (`spec/FORMAT.md`)

> **Versions:** `.kol` v1 (`0x01`, backward-compatible) & `.kol` v2 (`0x02`)  
> **Endianness:** All multi-byte integers are **little-endian**. All unsigned variable-length integers (`varint_u64`) use unsigned LEB128; signed constants (`varint_s64`, `varint_s32`) use ZigZag + LEB128 (`zigzag(v) = (v << 1) ^ (v >> (W - 1))`).  
> **Independent Verification:** Wire conformance is verified continuously by a clean-room independent Python decoder in [`tests/test_format_spec_independent_decoder.py`](../tests/test_format_spec_independent_decoder.py).

---

## 1. Global File Header (Fixed 52 Bytes)

```text
Offset  Size  Field            Description
------  ----  ---------------  ----------------------------------------------------------
0       4     magic            ASCII "KOL1" (0x4B, 0x4F, 0x4C, 0x31)
4       1     version          Format version: 0x01 (v1) or 0x02 (v2)
5       1     mode             Archive mode:
                                 0x00 = MODE_RAW_FALLBACK (passthrough original bytes)
                                 0x01 = MODE_PROGRAM_RESIDUAL (KolVM + residual channels)
                                 0x02 = MODE_ZSTD_FALLBACK (v2 only: raw zstd payload)
                                 0x03 = MODE_CHUNKED_STREAM (v2 only: sequential sub-archives)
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
Requires `version == 0x02`, `num_channels == 1`, `lift_id == 0x00`, `lift_param == 0`. Immediately following byte 52 is `zstd_len: varint_u64` followed by `zstd_len` bytes of a standard RFC 8878 Zstandard frame whose bounded decompression yields `original_size` bytes. Decoders compiled without the `zstd-decode` feature (`$C_{\text{minimal}}$`) return `Err(Residual(UnsupportedCodec(7)))`.

### 2.3 `MODE_CHUNKED_STREAM` (`mode = 0x03`, v2 only)
Requires `version == 0x02`, `num_channels == 1`, `lift_id == 0x00`, `lift_param == 0`. Immediately following byte 52 is `num_chunks: varint_u64`, followed by `num_chunks` entries each encoded as `chunk_arc_len: varint_u64` + `chunk_archive: [u8]` (a complete self-contained `.kol` archive verified independently with its own SHA-256 and bounded by remaining output budget). Concatenating all decoded chunks MUST equal `original_size` and match the outer header `sha256`.

### 2.4 `MODE_PROGRAM_RESIDUAL` (`mode = 0x01`)
Following byte 52 sits an optional **Lift Schema Block** (present when `lift_id ∈ {0x02, 0x03, 0x04}`), followed by $M$ consecutive **Channel Blocks** (`c = 0 .. M-1`) decoded strictly in ascending order so Channel `c` can read already-decoded Channels `0 .. c-1` via `READ_CH_*`.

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
                                     0x04 = SPLIT_ESCAPE_RANS (v2 only)
                                     0x05 = DELTA_ZIGZAG_RANS (v2 only: order 1 or 2)
                                     0x06 = LPC_AR_ZIGZAG_RANS (v2 only: Q12 AR(p))
                                     0x07 = MOD_DELTA_ZSTD (v2 full only: ADR-004)
prog_len              varint_u64   Byte length of KolVM bytecode for Channel c
prog_bytes            [u8]         KolVM bytecode (len = prog_len)
res_len               varint_u64   Byte length of encoded residual payload
res_bytes             [u8]         Encoded residual bytes (len = res_len)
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
5. **`0x04 SPLIT_ESCAPE_RANS` (v2):** Splits each ZigZag delta $u_i$ into a 1-byte `tag = min(u_i, 255)` (len $N_c$) and an overflow escape stream of `varint_u64(u_i - 255)` for every $u_i \ge 255$. Wire payload: `tag_len: varint_u64`, `rans_compact(tags)`, `esc_len: varint_u64`, `rans_compact(escapes)` (or 0 bytes when no escapes).
6. **`0x05 DELTA_ZIGZAG_RANS` (v2):** `order: u8` (`1` or `2`), followed by `SPLIT_ESCAPE_RANS` over the `order`-th wrapping signed temporal differences (`d[0] = r[0]`, `d[i] = wrap_w(r[i] - r[i-1])` repeated `order` times).
7. **`0x06 LPC_AR_ZIGZAG_RANS` (v2):** `order: u8` (`1..=8`), `shift: u8` (`12`), `order` quantized `i16 LE` coefficients $q_0 \dots q_{p-1}$, followed by `SPLIT_ESCAPE_RANS` over wrapping Q12 AR($p$) innovations:
   * For $t = 0$: $\hat{r}_0 = 0$; for $0 < t < p$: $\hat{r}_t = r_{t-1}$; for $t \ge p$: $\hat{r}_t = \text{wrap}_w\big((\;2048 + \sum_{k=0}^{p-1} q_k \cdot r_{t-1-k}\;) \gg 12\big)$ using exact `i128` accumulation.
8. **`0x07 MOD_DELTA_ZSTD` (v2 full / ADR-004):** `filter_id: u8`:
   * `0`: raw signed LE elements + Zstd frame
   * `1`: byte-plane transposed (`width > 1`) LE elements + Zstd frame
   * `2`: order-1 temporal delta + byte-plane shuffle + Zstd frame
   * `3`: order-2 temporal delta + byte-plane shuffle + Zstd frame
   * `4`: `order: u8`, `order x i16 LE` Q12 LPC coeffs, Q12 AR($p$) innovations + byte-plane shuffle + Zstd frame.

---

## 4. Channel Unlifting & Schema Blocks (`lift_id`)

* **`0x00 LIFT_NONE`:** `num_channels == 1`. Output is directly `channels[0]`.
* **`0x01 LIFT_FIXED_STRIDE`:** Strictly requires `original_size % (num_channels * 4) == 0`, `lift_param == num_channels * 4`, and every channel `elem_width == 4`, `channel_len == original_size / num_channels`. Row `r` concatenates `channels[0][4r..4r+4] || ... || channels[M-1][4r..4r+4]`.
* **`0x02 LIFT_CSV_SCHEMA`:** Preceding the $M$ Channel Blocks sits: `csv_header_len: varint_u64`, `csv_header: [u8]`, `delimiter: u8`, `newline_flags: u8` (`bit0 = CRLF`, `bit1 = trailing_newline`, bits `2..7` MUST be `0`), `num_rows: varint_u64`. Every channel MUST have `elem_width == 4` and `channel_len == num_rows * 4`. Decoders enforce tight row-count & total-memory caps before allocating.
* **`0x03 LIFT_GENERAL_TABLE` (v2):** Preceding the $M$ Channel Blocks sits `GeneralTableSchema`:
  * `preamble_len: varint_u64`, `preamble_bytes: [u8]`
  * `num_rows: varint_u64`, `flags: u8` (`bit0 = CRLF`, `bit1 = trailing_newline`, `bit2 = fixed_width_ws`, bits `3..7` MUST be `0`), `delimiter: u8`
  * `col_order: [u8; M]` (strict permutation mapping channel index `c` → file column index `col_order[c]`)
  * `M` per-channel descriptors in channel order: `kind: u8` (`0=Int32`, `1=Int64`, `2=FixedDec32`, `3=FixedDec64`, `4=Iso8601Ts`, `5=RawStringCol`), `extra1: u8` (decimal scale `1..=12` or ISO-8601 style `0..=3`), `extra2: u8` (`bit0=fixed_dp`, `bit1=show_plus`, `bit2=pad_zero`), `pad_width: u8`, `exc_len: varint_u64`, `exc_bytes: [u8]`.
  * `exc_bytes` encodes sparse per-cell exact-text overrides: empty if 0 exceptions; else `exc_mode: u8` (`0=raw`, `1=compact_rans` of `(row_gap, len, raw_bytes)` tuples; `2=compact_rans` of `common_tok` + 1-bit-tagged common-token RLE runs `(gap<<1, run_len-1)` and custom cells `(gap<<1|1, len, raw_bytes)`). `RawStringCol` stores `num_rows` null-terminated (`0x00`) raw cell strings (`elem_width = 1`).
* **`0x04 LIFT_FRAMED_BINARY` (v2):** Preceding the $M$ Channel Blocks sits `FramedBinarySchema`:
  * `prefix_len: varint_u64`, `prefix_bytes: [u8]`, `tail_len: varint_u64`, `tail_bytes: [u8]`
  * `pack_mode: u8` (`0 = RecordStruct`, `1 = BitPack12LePair` for 3-byte ↔ 2 × 12-bit signed ADC pairs requiring `M == 2`, `elem_width == 2`)
  * `num_records: varint_u64`, `col_order: [u8; M]` (strict permutation), `M` field descriptors `(elem_width: u8, flags: u8)` where `flags`: `bit0 = FLAG_BIG_ENDIAN`, `bit1 = FLAG_FLOAT_SORTABLE` (bijective order-preserving IEEE-754 float ↔ signed int transform: positive floats flip sign bit, negative floats invert all bits), bits `2..7` MUST be `0`.

---

## 5. Mandatory Verification
After unlifting, the decompressor computes `SHA-256(output)` and compares it to bytes `16..48` of the global header. Any mismatch MUST return `Err(ArchiveError::ChecksumMismatch)` and discard the output.
