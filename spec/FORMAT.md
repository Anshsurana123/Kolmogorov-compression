# Binary Archive Format Specification (`spec/FORMAT.md`)

> **Version:** `.kol` v1 (`KOL1`)  
> **Endianness:** All multi-byte integers are **little-endian**. All variable-length integers (`varint_u64`) use unsigned LEB128; signed constants (`varint_s64`) use ZigZag + LEB128.

---

## 1. Global File Header (Fixed 52 Bytes)

```text
Offset  Size  Field            Description
------  ----  ---------------  ----------------------------------------------------------
0       4     magic            ASCII "KOL1" (0x4B, 0x4F, 0x4C, 0x31)
4       1     version          Format version = 0x01
5       1     mode             Archive mode:
                                 0x00 = MODE_RAW_FALLBACK (passthrough original bytes)
                                 0x01 = MODE_PROGRAM_RESIDUAL (KolVM + residual channels)
                                 0x02 = MODE_ZSTD_FALLBACK (reserved for Phase 1 zstd)
6       1     lift_id          Structural channel lifting transform:
                                 0x00 = LIFT_NONE (1 single raw byte channel)
                                 0x01 = LIFT_FIXED_STRIDE (interleaved M fixed-width channels)
                                 0x02 = LIFT_CSV_SCHEMA (reversible ASCII integer CSV -> M i32 channels)
7       1     num_channels     Number of channels M (1..=64; must be 1 for MODE_RAW_FALLBACK)
8       8     original_size    Exact original uncompressed file size N in bytes (u64 LE)
16      32    sha256           SHA-256 digest of exact original bytes (mandatory verify!)
48      4     lift_param       Lift-specific metadata (e.g., record stride in bytes, or 0)
```

**Header Size Invariant:** $L_{\text{hdr}} = 52$ bytes (constant for every `.kol` v1 file).

---

## 2. Mode Payloads

### 2.1 `MODE_RAW_FALLBACK` (`mode = 0x00`)
Immediately following byte 52 are the exact `original_size` raw bytes.
* **Worst-case incompressible file expansion:** Exactly **+52 bytes**.

### 2.2 `MODE_PROGRAM_RESIDUAL` (`mode = 0x01`)
Immediately following byte 52 are $M$ consecutive **Channel Blocks** (`c = 0 .. M-1`), decoded strictly in ascending order so Channel `c` can read already-decoded Channels `0 .. c-1` via `READ_CH_*`.

#### Channel Block Layout
```text
Field                 Type         Description
--------------------  -----------  ------------------------------------------------------
channel_len           varint_u64   Exact uncompressed byte length of Channel c
elem_width            u8           Element width in bytes for residual delta (1, 2, or 4)
residual_codec_id     u8           Residual codec selector:
                                     0x00 = EXACT_ZERO (0 residual bytes!)
                                     0x01 = SPARSE_RLE_PATCH
                                     0x02 = MOD_ZIGZAG_RANS
                                     0x03 = RAW_MOD_DELTA
                                     0x04 = MOD_DELTA_ZSTD (reserved Phase 1)
prog_len              varint_u64   Byte length of KolVM bytecode for Channel c
prog_bytes            [u8]         KolVM bytecode (len = prog_len)
res_len               varint_u64   Byte length of encoded residual payload
res_bytes             [u8]         Encoded residual bytes (len = res_len)
```

---

## 3. Residual Codec Encodings

Let $\hat{x}$ be the `channel_len`-byte prediction emitted by `KolVM` (padded with `0x00` if the program halts early, trapped if it emits beyond `channel_len`). Modular byte delta is $d_i = (x_i - \hat{x}_i) \bmod 256$; reconstruction is $x_i = (\hat{x}_i + d_i) \bmod 256$. (For `elem_width = 4`, modular `i32` little-endian element delta $(x_k - \hat{x}_k) \bmod 2^{32}$ is used so small negative `i32` errors stay small instead of borrowing across bytes!)

1. **`0x00 EXACT_ZERO`:** `res_len = 0`. Every byte matches $\hat{x}_i$ exactly ($d_i = 0$).
2. **`0x01 SPARSE_RLE_PATCH`:** Sequence of `(zero_run: varint_u64, delta_zigzag: varint_u64)` pairs terminated by end-of-stream (`res_bytes`). Any trailing untouched elements after the final patch have $d = 0$.
3. **`0x02 MOD_ZIGZAG_RANS`:**
   * Byte deltas $d_i \in [-128, 127]$ are ZigZag-mapped to $s_i \in [0, 255]$ (`0 → 0, -1 → 1, +1 → 2, -2 → 3, +2 → 4, ...`).
   * Header: `num_nonzero_syms: u16 LE` (1..=256), followed by `(symbol: u8, freq: u16 LE)` pairs whose frequencies sum to `SCALE = 4096` ($2^{12}$).
   * Payload: Final `u32 LE` rANS state followed by compressed byte stream decoded in forward order into `channel_len` symbols.
4. **`0x03 RAW_MOD_DELTA`:** Exact `channel_len` raw delta bytes (deterministic fallback for tiny channels where entropy table overhead exceeds payload).

---

## 4. Channel Unlifting (`lift_id`)

* **`0x00 LIFT_NONE`:** Output is directly `channels[0]`.
* **`0x01 LIFT_FIXED_STRIDE`:** Each channel `c` has width `w_c = elem_width` bytes, with `record_count = original_size / sum(w_c)` (plus optional trailing tail bytes in the last channel if non-divisible). Row `r` is reconstructed by concatenating `channels[0][r*w_0 ..]`, `channels[1][r*w_1 ..]`, …, `channels[M-1][r*w_{M-1} ..]`.
* **`0x02 LIFT_CSV_SCHEMA`:** Preceding the $M$ Channel Blocks sits a compact CSV Schema Block: `csv_header_len: varint_u64`, `csv_header: [u8]`, `delimiter: u8`, `newline_flags: u8` (`bit0 = CRLF`, `bit1 = trailing_newline`), `num_rows: varint_u64`. Each channel stores `num_rows` signed `i32` values (`elem_width = 4`); unlifting emits `csv_header` followed by canonical base-10 ASCII formatting of each row (encoder strictly verifies bit-exact round-trip equality before selecting `LIFT_CSV_SCHEMA`).

---

## 5. Mandatory Verification
After unlifting, the decompressor computes `SHA-256(output)` and compares it to bytes `16..48` of the global header. Any mismatch MUST return `Err(ArchiveError::ChecksumMismatch)` and discard the output.
