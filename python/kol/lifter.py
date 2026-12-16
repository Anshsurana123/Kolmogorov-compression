"""Stage 1: Universal Structural Channel Lifters (General Tables, Framed Binary, 12-bit ADC, Causal Ordering).

Supports:
  - Legacy canonical ASCII integer CSV (`try_lift_ascii_csv` -> `LIFT_CSV_SCHEMA = 0x02`)
  - Universal real-world delimited & fixed-width text tables (`try_lift_general_table` -> `LIFT_GENERAL_TABLE = 0x03`):
    UTF-8 headers/preambles, `;`/`\t`/`|` delimiters, fixed-width space-aligned tables (NOAA),
    floats, ISO-8601 timestamps, 64-bit integers, missing cells (`MM`/`NaN`/empty), zero-padded IDs,
    quoted CSV strings, and topological causal column reordering!
  - Universal framed binary layouts (`detect_framed_binary_layout` -> `LIFT_FRAMED_BINARY = 0x04`):
    arbitrary prefix/tail headers (WAV/NPY/FITS/unaligned), Big-Endian, IEEE-754 float-sortable,
    12-bit packed ADC pairs (MIT-BIH 212), mixed-width structs (`i64/i32/i16/u8/f32/f64`), and up to 32 channels!
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from kol.asm import encode_u64
from kol.bridge import lift_framed_via_worker, lift_table_via_worker

# TableColKind enum matching crates/kol-core/src/table.rs
COL_INT32 = 0
COL_INT64 = 1
COL_FIXED_DEC32 = 2
COL_FIXED_DEC64 = 3
COL_ISO8601 = 4
COL_RAW_STR = 5

COL_KIND_WIDTH = {
    COL_INT32: 4,
    COL_INT64: 8,
    COL_FIXED_DEC32: 4,
    COL_FIXED_DEC64: 8,
    COL_ISO8601: 8,
    COL_RAW_STR: 1,
}

# FramedBinary pack modes & flags matching crates/kol-core/src/framed.rs
PACK_RECORD_STRUCT = 0
PACK_BIT12_LE_PAIR = 1
FLAG_BIG_ENDIAN = 0x01
FLAG_FLOAT_SORTABLE = 0x02

_MISSING_TOKENS = frozenset({b"", b"MM", b"NA", b"N/A", b"NaN", b"nan", b"NULL", b"null", b"-", b"None"})
_ISO_PATTERNS = [
    (0, re.compile(rb"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}$")),
    (1, re.compile(rb"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}Z$")),
    (2, re.compile(rb"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z$")),
    (3, re.compile(rb"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}$")),
]
_INT_RE = re.compile(rb"^([+-]?)(\d+)$")
_DEC_RE = re.compile(rb"^([+-]?)(\d+)(?:\.(\d+))?$")


@dataclass
class LiftedChannel:
    elem_width: int
    data: bytes
    is_numeric: bool
    file_col: int
    desc: str


@dataclass
class LiftedLayout:
    lift_mode: str  # "csv" | "table" | "framed" | "stride" | "none"
    schema_bytes: Optional[bytes]
    channels: list[LiftedChannel]
    col_order: list[int]
    description: str


# ==================== TOPOLOGICAL CAUSAL COLUMN ORDERING ====================


def _array_from_channel(raw: bytes, width: int) -> np.ndarray:
    dtype = {1: np.uint8, 2: "<i2", 4: "<i4", 8: "<i8"}[width]
    return np.frombuffer(raw, dtype=dtype)


def order_channels_causally(
    raw_channels: Sequence[bytes],
    widths: Sequence[int],
    is_numeric: Sequence[bool],
) -> list[int]:
    """Compute a topological permutation `col_order[ch_idx] = file_col` placing independent
    driver channels FIRST (timestamps, monotonic ramps, independent sensors) and causally
    derived channels AFTER (Power = V*I, DewPoint = f(T, H), Gust = f(Wspd), Lead V5 = f(MLII)).
    """
    m = len(raw_channels)
    if m <= 1:
        return list(range(m))

    num_idxs = [i for i in range(m) if is_numeric[i] and len(raw_channels[i]) >= 16 * widths[i]]
    non_num_idxs = [i for i in range(m) if i not in num_idxs]
    if len(num_idxs) <= 1:
        return num_idxs + non_num_idxs

    # Extract compact sample arrays (<= 2048 points) for fast O(M^2) causal scoring
    arrays: dict[int, np.ndarray] = {}
    self_mad: dict[int, float] = {}
    is_ramp_or_const: dict[int, bool] = {}

    for i in num_idxs:
        arr = _array_from_channel(raw_channels[i], widths[i])
        n = arr.size
        step = max(1, n // 2048)
        f = arr[::step].astype(np.float64)
        arrays[i] = f
        d1 = np.diff(f)
        d2 = np.diff(d1) if d1.size > 1 else np.array([0.0])
        mad_raw = float(np.median(np.abs(f - np.median(f)))) + 1e-9
        mad_d1 = float(np.median(np.abs(d1 - np.median(d1))))
        mad_d2 = float(np.median(np.abs(d2 - np.median(d2))))
        self_mad[i] = mad_raw
        # Constant or exact linear/quadratic ramp (timestamps, row indices) -> pure independent driver!
        is_ramp_or_const[i] = (mad_raw < 1e-6) or (mad_d1 <= 1e-6) or (mad_d2 <= 1e-6)

    # Identify directed dependencies: does column `j` look like a smooth/bilinear function of `(a, b)`
    # where `a` and `b` are simpler (lower d1/d2 complexity or more harmonic)?
    # Measure standalone complexity = log2(min(mad_raw, mad_d1, mad_d2) + 1)
    # Wait: for bilinear `P = V * I`, V and I are simpler harmonic curves than P (which is a product
    # of two frequencies -> 2x bandwidth, higher d2_mad / raw_mad ratio AND P is explained by (V, I)
    # MUCH better than V is explained by (P, I) when V has clean periodic structure!).
    # Measure periodic/spectral purity (FFT peak concentration):
    fft_purity: dict[int, float] = {}
    for i in num_idxs:
        f = arrays[i]
        fc = f - float(np.mean(f))
        std = float(np.std(fc))
        if std < 1e-9 or f.size < 32:
            fft_purity[i] = 100.0
        else:
            spec = np.abs(np.fft.rfft(fc * np.hanning(f.size)))
            spec[0] = 0.0
            # Ratio of top-2 peak energy to total spectral energy
            top2 = float(np.sum(np.sort(spec**2)[-4:]))
            tot = float(np.sum(spec**2)) + 1e-12
            fft_purity[i] = top2 / tot

    # Score bilinear explainability for every candidate target `t` given pair `(a, b)` (when <= 12 numeric cols)
    derived_score: dict[int, float] = {i: 0.0 for i in num_idxs}
    drivers_of: dict[int, set[int]] = {i: set() for i in num_idxs}

    if 3 <= len(num_idxs) <= 12:
        # Check which columns are strongly explained by a bilinear combination of two OTHER columns
        non_ramp = [i for i in num_idxs if not is_ramp_or_const[i]]
        for t in non_ramp:
            yt = arrays[t]
            ymad = self_mad[t]
            if ymad < 1e-6:
                continue
            best_rel = 1.0
            best_pair: Optional[tuple[int, int]] = None
            for idx_a in range(len(non_ramp)):
                a = non_ramp[idx_a]
                if a == t:
                    continue
                xa = arrays[a]
                if xa.size != yt.size or (len(raw_channels[a]) // widths[a]) != (len(raw_channels[t]) // widths[t]):
                    continue
                sa = float(np.max(np.abs(xa))) + 1.0
                xan = xa / sa
                for idx_b in range(idx_a + 1, len(non_ramp)):
                    b = non_ramp[idx_b]
                    if b == t:
                        continue
                    xb = arrays[b]
                    if xb.size != yt.size or (len(raw_channels[b]) // widths[b]) != (len(raw_channels[t]) // widths[t]):
                        continue
                    sb = float(np.max(np.abs(xb))) + 1.0
                    xbn = xb / sb
                    A = np.column_stack([xan * xbn, xan, xbn, np.ones_like(xan)])
                    coef, *_ = np.linalg.lstsq(A, yt, rcond=None)
                    res_mad = float(np.median(np.abs(yt - A @ coef)))
                    rel = res_mad / ymad
                    if rel < best_rel:
                        best_rel = rel
                        best_pair = (a, b)
            if best_pair is not None and best_rel < 0.12:
                # Only treat `t` as derived from (a, b) if `t` has lower spectral purity than BOTH a and b
                # OR if `best_rel` is dramatically tighter than the reverse regressions!
                a, b = best_pair
                # Check reverse: how well does (t, b) explain `a`?
                xt_n = yt / (float(np.max(np.abs(yt))) + 1.0)
                xb_n = arrays[b] / (float(np.max(np.abs(arrays[b]))) + 1.0)
                xa_n = arrays[a] / (float(np.max(np.abs(arrays[a]))) + 1.0)
                A_rev_a = np.column_stack([xt_n * xb_n, xt_n, xb_n, np.ones_like(xt_n)])
                ca, *_ = np.linalg.lstsq(A_rev_a, arrays[a], rcond=None)
                rel_a = float(np.median(np.abs(arrays[a] - A_rev_a @ ca))) / self_mad[a]
                A_rev_b = np.column_stack([xt_n * xa_n, xt_n, xa_n, np.ones_like(xt_n)])
                cb, *_ = np.linalg.lstsq(A_rev_b, arrays[b], rcond=None)
                rel_b = float(np.median(np.abs(arrays[b] - A_rev_b @ cb))) / self_mad[b]
                # Bilinear product P = V*I has exact polynomial forward fit (rel ~ 0) whereas inverse V = P/I is rational (rel >> 0)!
                if best_rel < min(rel_a, rel_b) * 0.55 or (
                    fft_purity[t] < min(fft_purity[a], fft_purity[b]) - 0.03
                ):
                    derived_score[t] = 1.0 - best_rel
                    drivers_of[t].update((a, b))

    # Instrument 7 (v0.3): Directed Transfer Entropy DAG edges for non-bilinear lag-1 causal chains
    non_ramp_all = [i for i in num_idxs if not is_ramp_or_const[i]]
    if 2 <= len(non_ramp_all) <= 12:
        # Group by exact full element count so exception-omitted columns never misalign
        eq_groups: dict[int, list[int]] = {}
        for i in non_ramp_all:
            cnt = len(raw_channels[i]) // widths[i]
            eq_groups.setdefault(cnt, []).append(i)
        from kol.microscope import compute_transfer_entropy_dag

        for cnt, grp in eq_groups.items():
            if len(grp) < 2 or cnt < 32:
                continue
            dag = compute_transfer_entropy_dag([arrays[i] for i in grp], n_bins=12, max_rows=2048)
            for edge in dag["directed_edges"]:
                if float(edge["net_te"]) >= 0.15:
                    src_col = grp[int(edge["src"])]
                    dst_col = grp[int(edge["dst"])]
                    # Avoid contradicting a stronger bilinear driver edge
                    if dst_col not in drivers_of[src_col]:
                        drivers_of[dst_col].add(src_col)
                        if derived_score[dst_col] == 0.0:
                            derived_score[dst_col] = float(edge["net_te"])

    # Build clean topological order:
    # 1. Ramps/constants (timestamps) first (preserve original file order among ties)
    # 2. Independent non-derived numeric signals (ordered by original file index)
    # 3. Derived numeric targets AFTER their drivers (ordered by derived_score ascending / original index)
    # 4. Non-numeric string columns last
    ordered: list[int] = []
    remaining = list(num_idxs)
    # First place pure ramps/constants
    for i in list(remaining):
        if is_ramp_or_const[i]:
            ordered.append(i)
            remaining.remove(i)
    # Iteratively place columns whose drivers are all already placed
    while remaining:
        ready = [i for i in remaining if drivers_of[i].issubset(set(ordered))]
        if not ready:
            # Break any cycle by lowest derived_score (most independent first)
            ready = [min(remaining, key=lambda i: (derived_score[i], i))]
        else:
            ready.sort(key=lambda i: (derived_score[i] > 0.0, i))
        pick = ready[0]
        ordered.append(pick)
        remaining.remove(pick)

    ordered.extend(non_num_idxs)
    return ordered


# ==================== LEGACY CANONICAL CSV LIFTER (v1 compatible) ====================


def try_lift_ascii_csv(data: bytes, delimiter: str = ",") -> Optional[list[np.ndarray]]:
    """Detect and lift a canonical signed-i32 ASCII CSV into parallel `int32` column arrays.

    Strictly verifies bit-exact canonical round-trip before returning (matches Rust `lift_csv_schema`).
    """
    if len(data) < 32 or b"\n" not in data:
        return None
    try:
        text = data.decode("ascii")
    except UnicodeDecodeError:
        return None

    crlf = "\r\n" in text[: text.find("\n") + 1]
    nl = "\r\n" if crlf else "\n"
    trailing_nl = text.endswith(nl)
    lines = text.split(nl)
    if trailing_nl:
        lines = lines[:-1]
    if len(lines) < 4:
        return None

    def parse_row(line: str) -> Optional[list[int]]:
        toks = line.split(delimiter)
        if not (1 <= len(toks) <= 64):
            return None
        vals: list[int] = []
        for t in toks:
            if not t:
                return None
            digits = t[1:] if t[0] == "-" else t
            if not digits or not digits.isdigit() or (len(digits) > 1 and digits[0] == "0"):
                return None
            v = int(t)
            if not (-2_147_483_648 <= v <= 2_147_483_647):
                return None
            vals.append(v)
        return vals

    first_parsed = parse_row(lines[0])
    if first_parsed is None:
        header_line = lines[0] + nl
        data_lines = lines[1:]
    else:
        header_line = ""
        data_lines = lines

    if len(data_lines) < 4:
        return None

    rows: list[list[int]] = []
    num_cols: Optional[int] = None
    for ln in data_lines:
        r = parse_row(ln)
        if r is None:
            return None
        if num_cols is None:
            num_cols = len(r)
        elif len(r) != num_cols:
            return None
        rows.append(r)

    rebuilt = header_line + nl.join(delimiter.join(str(v) for v in r) for r in rows)
    if trailing_nl:
        rebuilt += nl
    if rebuilt.encode("ascii") != data:
        return None

    mat = np.array(rows, dtype="<i4")
    return [np.ascontiguousarray(mat[:, c], dtype="<i4") for c in range(mat.shape[1])]


# ==================== GENERAL REAL-WORLD TABLE LIFTER (`0x03`) ====================


def _split_delimited_bytes(line: bytes, delim: int) -> list[bytes]:
    out: list[bytes] = []
    start = 0
    in_quotes = False
    for i, b in enumerate(line):
        if b == 34:  # '"'
            in_quotes = not in_quotes
        elif b == delim and not in_quotes:
            out.append(line[start:i])
            start = i + 1
    out.append(line[start:])
    return out


def _encode_table_schema_template(
    preamble: bytes,
    num_rows: int,
    crlf: bool,
    trailing_nl: bool,
    fixed_width_ws: bool,
    delim: int,
    col_order: Sequence[int],
    cols_in_ch_order: Sequence[tuple[int, int, int, int]],
) -> bytes:
    out = bytearray()
    out.extend(encode_u64(len(preamble)))
    out.extend(preamble)
    out.extend(encode_u64(num_rows))
    flags = (1 if crlf else 0) | (2 if trailing_nl else 0) | (4 if fixed_width_ws else 0)
    out.append(flags)
    out.append(delim)
    for c in col_order:
        out.append(c)
    for kind, extra1, extra2, pad_width in cols_in_ch_order:
        out.extend((kind, extra1, extra2, pad_width))
        out.extend(encode_u64(0))  # empty exc_bytes in template
    return bytes(out)


def _infer_col_spec(
    sample_toks: list[bytes],
    fixed_width_ws: bool,
    col_width: int,
) -> tuple[int, int, int, int]:
    """Infer `(kind, extra1, extra2, pad_width)` for a table column from sampled raw tokens."""
    if not sample_toks:
        return (COL_RAW_STR, 0, 0, col_width if fixed_width_ws else 0)

    # Strip spaces for fixed-width whitespace columns during type probing
    stripped = [t.lstrip(b" ") if fixed_width_ws else t for t in sample_toks]
    non_missing = [t for t in stripped if t not in _MISSING_TOKENS]
    if len(non_missing) < max(4, int(0.15 * len(sample_toks))):
        # Mostly missing (e.g., offline sensor '   MM') -> RawStringCol compresses constant token to ~15 B!
        return (COL_RAW_STR, 0, 0, col_width if fixed_width_ws else 0)

    # 1. Check ISO-8601 timestamps
    for style, pat in _ISO_PATTERNS:
        hits = sum(1 for t in non_missing if pat.match(t))
        if hits >= int(0.85 * len(non_missing)):
            return (COL_ISO8601, style, 0, col_width if fixed_width_ws else 0)

    # 2. Check pure integers (possibly signed `+`, zero-padded `007`, or space-padded)
    int_matches = []
    has_leading_zero = False
    plus_count = 0
    nonneg_count = 0
    zero_pad_lens: set[int] = set()
    for t in non_missing:
        m = _INT_RE.match(t)
        if m:
            sign, digits = m.group(1), m.group(2)
            v = int(t)
            int_matches.append(v)
            if len(digits) > 1 and digits[0] == 48:  # '0'
                has_leading_zero = True
                zero_pad_lens.add(len(t))
            if v >= 0:
                nonneg_count += 1
                if sign == b"+":
                    plus_count += 1

    if len(int_matches) >= int(0.80 * len(non_missing)):
        min_v, max_v = min(int_matches), max(int_matches)
        kind = COL_INT32 if (-2_147_483_648 <= min_v and max_v <= 2_147_483_647) else COL_INT64
        show_plus = nonneg_count > 0 and plus_count >= int(0.5 * nonneg_count)
        if fixed_width_ws:
            pad_zero = has_leading_zero and len(zero_pad_lens) == 1 and next(iter(zero_pad_lens)) == col_width
            pad_w = col_width
        elif has_leading_zero and len(zero_pad_lens) == 1:
            pad_zero = True
            pad_w = next(iter(zero_pad_lens))
        else:
            pad_zero = False
            pad_w = 0
        extra2 = (2 if show_plus else 0) | (4 if pad_zero else 0)
        return (kind, 0, extra2, pad_w)

    # 3. Check fixed-point decimals (`23.47`, `-2.3`, `+1.4`, `1010.8`)
    dec_frac_lens: list[int] = []
    dec_vals_mag: list[int] = []
    plus_count = 0
    nonneg_count = 0
    dec_hits = 0
    for t in non_missing:
        m = _DEC_RE.match(t)
        if m:
            sign, whole, frac = m.group(1), m.group(2), m.group(3) or b""
            if len(whole) > 1 and whole[0] == 48:
                continue  # leading zero float -> irregular
            if len(frac) > 6:
                continue  # high-precision scientific float (e.g. 14 dp USGS) -> better as RawStringCol
            dec_hits += 1
            dec_frac_lens.append(len(frac))
            dec_vals_mag.append(int(whole))
            if sign != b"-":
                nonneg_count += 1
                if sign == b"+":
                    plus_count += 1

    if dec_hits >= int(0.80 * len(non_missing)) and dec_frac_lens:
        max_scale = max(dec_frac_lens)
        if 1 <= max_scale <= 6:
            fixed_dp = sum(1 for fl in dec_frac_lens if fl == max_scale) >= int(0.85 * len(dec_frac_lens))
            max_scaled = (max(dec_vals_mag) + 1) * (10**max_scale)
            kind = COL_FIXED_DEC32 if max_scaled < 2_000_000_000 else COL_FIXED_DEC64
            show_plus = nonneg_count > 0 and plus_count >= int(0.5 * nonneg_count)
            pad_w = col_width if fixed_width_ws else 0
            extra2 = (1 if fixed_dp else 0) | (2 if show_plus else 0)
            return (kind, max_scale, extra2, pad_w)

    return (COL_RAW_STR, 0, 0, col_width if fixed_width_ws else 0)


def _detect_fixed_width_ws_columns(lines: list[bytes]) -> Optional[list[int]]:
    """Auto-detect fixed-width right-aligned space-separated columns (e.g., NOAA buoy `.txt`)."""
    if len(lines) < 8:
        return None
    line_len = len(lines[0])
    if line_len < 12 or line_len > 1024:
        return None
    sample = lines[: min(len(lines), 256)]
    if any(len(ln) != line_len for ln in sample):
        return None
    # Also verify full table has consistent line length
    if any(len(ln) != line_len for ln in lines):
        return None

    # A column boundary space is a byte position `p` that is `b' '` in EVERY line while `p - 1` is
    # non-space in AT LEAST ONE line (marks the exact right edge of a right-aligned column!).
    sep_positions: list[int] = []
    for p in range(1, line_len - 1):
        if all(ln[p] == 32 for ln in lines) and any(ln[p - 1] != 32 for ln in sample):
            sep_positions.append(p)
    if not (1 <= len(sep_positions) <= 63):
        return None
    widths: list[int] = []
    prev = 0
    for sp in sep_positions:
        w = sp - prev
        if w <= 0 or w > 255:
            return None
        widths.append(w)
        prev = sp + 1
    last_w = line_len - prev
    if last_w <= 0 or last_w > 255:
        return None
    widths.append(last_w)
    if len(widths) < 2 or len(widths) > 64:
        return None
    return widths


def try_lift_general_table(data: bytes) -> Optional[LiftedLayout]:
    """Automatically detect & lift arbitrary real-world CSV/TSV/semicolon/fixed-width text tables.

    Always verifies 100% bit-exactness through Rust's `lift_general_table` via worker pipe!
    """
    n = len(data)
    if n < 64 or b"\n" not in data:
        return None
    # Reject binary files (more than 0.1% NUL or control bytes outside CR/LF/TAB)
    sample_b = np.frombuffer(data[: min(n, 8192)], dtype=np.uint8)
    bad_ctrl = int(np.sum((sample_b < 32) & (sample_b != 10) & (sample_b != 13) & (sample_b != 9)))
    if bad_ctrl > max(4, int(0.005 * sample_b.size)):
        return None

    first_nl = data.find(b"\n")
    crlf = first_nl > 0 and data[first_nl - 1] == 13
    nl = b"\r\n" if crlf else b"\n"
    trailing_nl = data.endswith(nl)
    lines = data.split(nl)
    if trailing_nl:
        lines = lines[:-1]
    if len(lines) < 5:
        return None

    # Helper to compute exact byte offset of line `idx` in `data`
    line_offsets: list[int] = []
    off = 0
    for ln in lines:
        line_offsets.append(off)
        off += len(ln) + len(nl)

    # Candidate 1: Fixed-width whitespace-aligned table (skip leading `#` comment lines)
    comment_end = 0
    while comment_end < len(lines) and (lines[comment_end].startswith(b"#") or not lines[comment_end].strip()):
        comment_end += 1
    if len(lines) - comment_end >= 8:
        ws_widths = _detect_fixed_width_ws_columns(lines[comment_end:])
        if ws_widths is not None:
            data_lines = lines[comment_end:]
            preamble = data[: line_offsets[comment_end]]
            m = len(ws_widths)
            # Sample rows for column type inference
            step = max(1, len(data_lines) // 256)
            sampled_rows = data_lines[::step]
            col_specs_file: list[tuple[int, int, int, int]] = []
            for c_idx in range(m):
                start_pos = sum(ws_widths[:c_idx]) + c_idx
                end_pos = start_pos + ws_widths[c_idx]
                toks = [ln[start_pos:end_pos] for ln in sampled_rows]
                col_specs_file.append(_infer_col_spec(toks, True, ws_widths[c_idx]))

            if any(sp[0] != COL_RAW_STR for sp in col_specs_file):
                res = _finalize_table_lift(
                    data, preamble, len(data_lines), crlf, trailing_nl, True, 32, col_specs_file
                )
                if res is not None:
                    return res

    # Candidate 2: Delimited CSV / TSV / Semicolon / Pipe table (supports multi-line preamble + UTF-8 headers!)
    best_delim_cand: Optional[tuple[int, int, int, list[list[bytes]]]] = None
    for delim in (44, 59, 9, 124):  # ',', ';', '\t', '|'
        # Check tail 64 lines to find the stable data body column count `M`
        tail_sample = lines[max(0, len(lines) - 64) :]
        counts = [len(_split_delimited_bytes(ln, delim)) for ln in tail_sample if ln]
        if not counts:
            continue
        m_target = max(set(counts), key=counts.count)
        if not (2 <= m_target <= 64):
            continue
        if counts.count(m_target) < len(counts):
            continue  # Tail rows don't have uniform column count for this delimiter

        # Walk backward from end to find the first row belonging to the consistent M-column body
        body_start = len(lines)
        for idx_l in range(len(lines) - 1, -1, -1):
            ln = lines[idx_l]
            if not ln or ln.startswith(b"#"):
                break
            if len(_split_delimited_bytes(ln, delim)) != m_target:
                break
            body_start = idx_l

        if len(lines) - body_start < 4:
            continue

        # Check if line `body_start` is a text column header (non-numeric while row `body_start + 1` has numbers)
        row0 = _split_delimited_bytes(lines[body_start], delim)
        row1 = _split_delimited_bytes(lines[body_start + 1], delim)
        r0_num = sum(1 for t in row0 if _DEC_RE.match(t) or any(p.match(t) for _, p in _ISO_PATTERNS))
        r1_num = sum(1 for t in row1 if _DEC_RE.match(t) or any(p.match(t) for _, p in _ISO_PATTERNS))
        if r0_num == 0 and r1_num >= 1:
            body_start += 1
        elif r0_num < r1_num and all(not _DEC_RE.match(t) for t in row0):
            body_start += 1

        if len(lines) - body_start < 4:
            continue
        # Prefer delimiter covering the most data rows (break ties by column count)
        n_data = len(lines) - body_start
        if best_delim_cand is None or n_data > best_delim_cand[0]:
            best_delim_cand = (n_data, delim, body_start, [])

    if best_delim_cand is not None:
        n_data, delim, body_start, _ = best_delim_cand
        data_lines = lines[body_start:]
        preamble = data[: line_offsets[body_start]]
        step = max(1, len(data_lines) // 256)
        sampled_rows = [_split_delimited_bytes(ln, delim) for ln in data_lines[::step]]
        m = len(sampled_rows[0])
        col_specs_file = []
        for c_idx in range(m):
            toks = [row[c_idx] for row in sampled_rows]
            col_specs_file.append(_infer_col_spec(toks, False, 0))

        # Only lift as a table if at least 1 column is typed numeric/timestamp (or >=3 structured cols)
        n_typed = sum(1 for sp in col_specs_file if sp[0] != COL_RAW_STR)
        if n_typed >= 1:
            res = _finalize_table_lift(
                data, preamble, len(data_lines), crlf, trailing_nl, False, delim, col_specs_file
            )
            if res is not None:
                return res

    return None


def _finalize_table_lift(
    data: bytes,
    preamble: bytes,
    num_rows: int,
    crlf: bool,
    trailing_nl: bool,
    fixed_width_ws: bool,
    delim: int,
    col_specs_file: list[tuple[int, int, int, int]],
) -> Optional[LiftedLayout]:
    m = len(col_specs_file)
    # Pass 1: Lift in identity order via Rust to extract verified numeric arrays & check exception rate
    id_order = list(range(m))
    tmpl1 = _encode_table_schema_template(
        preamble, num_rows, crlf, trailing_nl, fixed_width_ws, delim, id_order, col_specs_file
    )
    try:
        schema1, chs1 = lift_table_via_worker(m, data, tmpl1)
    except Exception:
        return None

    # Compute topological causal column order!
    widths1 = [COL_KIND_WIDTH[sp[0]] for sp in col_specs_file]
    is_num1 = [sp[0] != COL_RAW_STR for sp in col_specs_file]
    col_order = order_channels_causally(chs1, widths1, is_num1)

    if col_order != id_order:
        specs_reordered = [col_specs_file[fc] for fc in col_order]
        tmpl2 = _encode_table_schema_template(
            preamble, num_rows, crlf, trailing_nl, fixed_width_ws, delim, col_order, specs_reordered
        )
        try:
            final_schema, final_chs = lift_table_via_worker(m, data, tmpl2)
        except Exception:
            final_schema, final_chs = schema1, chs1
            col_order = id_order
            specs_reordered = col_specs_file
    else:
        final_schema, final_chs = schema1, chs1
        specs_reordered = col_specs_file

    kind_names = {0: "i32", 1: "i64", 2: "dec32", 3: "dec64", 4: "iso8601", 5: "str"}
    lifted_channels = [
        LiftedChannel(
            elem_width=COL_KIND_WIDTH[sp[0]],
            data=final_chs[i],
            is_numeric=(sp[0] != COL_RAW_STR),
            file_col=col_order[i],
            desc=f"col{col_order[i]}({kind_names[sp[0]]})",
        )
        for i, sp in enumerate(specs_reordered)
    ]
    mode_tag = "fixed_ws" if fixed_width_ws else f"delim={chr(delim)!r}"
    return LiftedLayout(
        lift_mode="table",
        schema_bytes=final_schema,
        channels=lifted_channels,
        col_order=col_order,
        description=f"GeneralTable({m} cols, {num_rows} rows, {mode_tag}, order={col_order})",
    )


# ==================== FRAMED BINARY LIFTER (`0x04`) ====================


def _channel_predictability_cost(col: np.ndarray) -> float:
    """Fast empirical bit-length proxy `mean(log2(|d| + 1))` (bits per element; lower = better).

    Unlike `median(|d|)`, empirical mean log-bit-length NEVER collapses to `0.0` when >=50% of bytes
    are `0x00` (e.g., upper zero bytes of `i32` streams), while remaining logarithmic/robust to outliers!
    """
    f = col[: min(col.size, 4096)].astype(np.float64)
    if f.size < 8:
        return 32.0
    if not np.all(np.isfinite(f)):
        return 64.0
    d0 = f - float(np.median(f))
    d1 = np.diff(f)
    d2 = np.diff(d1)
    bits0 = float(np.mean(np.log2(np.abs(d0) + 1.0)))
    bits1 = float(np.mean(np.log2(np.abs(d1) + 1.0)))
    bits2 = float(np.mean(np.log2(np.abs(d2) + 1.0)))
    cost = min(bits0, bits1, bits2)
    if not math.isfinite(cost):
        return 64.0
    # Also check spectral energy concentration for single-channel carrier waves: require the top-3
    # low-frequency peaks (period > 12) to capture >60% of TOTAL variance so M-column interleaving
    # combs (whose variance sits at f = k/M) NEVER masquerade as a 1-channel sine!
    if cost > 6.0 and f.size >= 64:
        fc = f - float(np.mean(f))
        std = float(np.std(fc))
        if std > 1e-6:
            spec2 = np.abs(np.fft.rfft(fc * np.hanning(f.size))) ** 2
            spec2[0] = 0.0
            tot_e = float(np.sum(spec2)) + 1e-12
            low_lim = max(4, f.size // 12)
            top3_low = float(np.sum(np.sort(spec2[:low_lim])[-6:]))
            if top3_low / tot_e > 0.60:
                cost = max(1.0, cost * 0.45)
    # Penalize unstripped binary headers at the start of the stream (huge head outliers relative to body!)
    if f.size >= 64:
        body = f[32:]
        b_med = float(np.median(body))
        b_iqr = float(np.percentile(body, 90) - np.percentile(body, 10)) + 16.0
        head_outliers = int(np.sum(np.abs(f[:32] - b_med) > 8.0 * b_iqr))
        if head_outliers >= 2:
            cost += 0.35 * head_outliers
    return cost


def _bits_per_byte_for_view(raw_slice: bytes, width: int, flags: int) -> float:
    """Estimate bits/byte cost for a single field buffer under `(width, flags)`."""
    n_elems = len(raw_slice) // width
    if n_elems < 16:
        return 8.0
    sample_n = min(n_elems, 4096)
    sub = raw_slice[: sample_n * width]
    be = (flags & FLAG_BIG_ENDIAN) != 0
    flt = (flags & FLAG_FLOAT_SORTABLE) != 0
    if flt:
        dt = (">f4" if be else "<f4") if width == 4 else (">f8" if be else "<f8")
        arr_f = np.frombuffer(sub, dtype=dt)
        if not np.all(np.isfinite(arr_f)):
            return 8.5
        # Guard against garbage random bytes that accidentally parse as tiny/huge subnormals
        abs_f = np.abs(arr_f)
        if float(np.max(abs_f)) > 1e15 or (float(np.median(abs_f)) > 0 and float(np.median(abs_f)) < 1e-12):
            return 8.5
        # Map to float-sortable int space (exact mirror of framed.rs!)
        u_dt = (">u4" if be else "<u4") if width == 4 else (">u8" if be else "<u8")
        u = np.frombuffer(sub, dtype=u_dt)
        if width == 4:
            sign_bit = np.uint32(0x8000_0000)
            s = np.where((u & sign_bit) == 0, u ^ sign_bit, ~u).astype(np.int32)
        else:
            sign_bit = np.uint64(0x8000_0000_0000_0000)
            s = np.where((u & sign_bit) == 0, u ^ sign_bit, ~u).astype(np.int64)
        # Note: sortable float ints live in exponent-mantissa space; compare bit-width cost!
        return _channel_predictability_cost(s) / float(width)
    else:
        dt_map = {
            (1, False): np.int8,
            (1, True): np.int8,
            (2, False): "<i2",
            (2, True): ">i2",
            (4, False): "<i4",
            (4, True): ">i4",
            (8, False): "<i8",
            (8, True): ">i8",
        }
        arr = np.frombuffer(sub, dtype=dt_map[(width, be)])
        return _channel_predictability_cost(arr) / float(width)


def detect_best_i32_stride(data: bytes, max_channels: int = 32) -> int:
    """Automatically infer interleaved `M x i32` stride (`1..=32`, upgraded from 6!)."""
    n = len(data)
    if n < 256 or n % 4 != 0:
        return 1

    arr_u8 = np.frombuffer(data[: min(n, 4096)], dtype=np.uint8)
    printable = int(np.sum(((arr_u8 >= 32) & (arr_u8 <= 126)) | (arr_u8 == 10) | (arr_u8 == 13)))
    if printable / arr_u8.size > 0.90:
        return 1

    all_i32 = np.frombuffer(data, dtype="<i4")
    base_cost = _channel_predictability_cost(all_i32)

    best_m = 1
    best_cost = base_cost

    for m in range(2, max_channels + 1):
        if all_i32.size % m != 0 or (all_i32.size // m) < 32:
            continue
        mat = all_i32.reshape(-1, m)
        avg_cost = float(np.mean([_channel_predictability_cost(mat[:, c]) for c in range(m)]))
        penalized = avg_cost + 0.25 * math.log2(m)
        if penalized < best_cost - 0.5:
            best_cost = penalized
            best_m = m

    return best_m


def _encode_framed_schema_bytes(
    prefix: bytes,
    tail: bytes,
    pack_mode: int,
    num_records: int,
    col_order: Sequence[int],
    fields_in_ch_order: Sequence[tuple[int, int]],
) -> bytes:
    out = bytearray()
    out.extend(encode_u64(len(prefix)))
    out.extend(prefix)
    out.extend(encode_u64(len(tail)))
    out.extend(tail)
    out.append(pack_mode)
    out.extend(encode_u64(num_records))
    for c in col_order:
        out.append(c)
    for w, fl in fields_in_ch_order:
        out.extend((w, fl))
    return bytes(out)


def _find_candidate_prefix_offsets(data: bytes) -> list[int]:
    """Identify candidate binary container header offsets (0, WAV 'data', NPY, and alignment scan)."""
    offsets = [0]
    # RIFF / WAVE data chunk
    if len(data) >= 44 and data[:4] == b"RIFF" and data[8:12] == b"WAVE":
        idx = data.find(b"data", 12, min(len(data), 256))
        if idx >= 0 and idx + 8 < len(data):
            offsets.append(idx + 8)
        if 44 not in offsets:
            offsets.append(44)
        if 46 < len(data):
            offsets.append(46)
    # NumPy .npy header
    if len(data) >= 16 and data[:6] == b"\x93NUMPY":
        hdr_len = int.from_bytes(data[8:10], "little") + 10
        if hdr_len < len(data):
            offsets.append(hdr_len)

    # General small-header scanner for unaligned / custom headers (e.g. 44B, 46B, 64B, 128B)
    # Check where smooth i32/i16 signal starts by scanning alignment residues mod 4 & common header sizes
    if len(data) >= 1024:
        for cand in (44, 46, 48, 52, 64, 128):
            if cand < len(data) - 512 and cand not in offsets:
                offsets.append(cand)
        # Also test alignments 1, 2, 3 if file size is not divisible by 4 (catches arbitrary unaligned headers!)
        rem = len(data) % 4
        if rem != 0:
            for cand in range(rem, min(96, len(data) - 512), 4):
                if cand not in offsets:
                    offsets.append(cand)
    return offsets


def _partition_mixed_struct(body: bytes, period: int) -> Optional[tuple[float, list[tuple[int, int]]]]:
    """DP partition of a `period`-byte record into `(width, flags)` fields minimizing bits/byte cost."""
    n_rows = min(len(body) // period, 2048)
    if n_rows < 32:
        return None
    mat = np.frombuffer(body[: n_rows * period], dtype=np.uint8).reshape(n_rows, period)

    # DP over byte offset 0..=period
    INF = 1e9
    dp = [INF] * (period + 1)
    choice: list[Optional[tuple[int, int, int]]] = [None] * (period + 1)
    dp[0] = 0.0

    for pos in range(period):
        if dp[pos] >= INF:
            continue
        for w in (1, 2, 4, 8):
            if pos + w > period:
                continue
            col_bytes = np.ascontiguousarray(mat[:, pos : pos + w]).tobytes()
            cand_flags = [0]
            if w > 1:
                cand_flags.append(FLAG_BIG_ENDIAN)
            if w in (4, 8):
                cand_flags.append(FLAG_FLOAT_SORTABLE)
                cand_flags.append(FLAG_BIG_ENDIAN | FLAG_FLOAT_SORTABLE)
            best_f_cost = INF
            best_fl = 0
            for fl in cand_flags:
                bpb = _bits_per_byte_for_view(col_bytes, w, fl)
                # Slight preference for LE integers over BE/float on ties
                tie_pen = 0.02 * (1 if fl != 0 else 0)
                if bpb + tie_pen < best_f_cost:
                    best_f_cost = bpb + tie_pen
                    best_fl = fl
            # Small per-field overhead penalty so we prefer 1 x i64 over 8 x u8 when equal!
            field_total = best_f_cost * w + 0.45
            if dp[pos] + field_total < dp[pos + w]:
                dp[pos + w] = dp[pos] + field_total
                choice[pos + w] = (pos, w, best_fl)

    if dp[period] >= INF:
        return None
    fields: list[tuple[int, int]] = []
    cur = period
    while cur > 0:
        prev_pos, w, fl = choice[cur]  # type: ignore[misc]
        fields.append((w, fl))
        cur = prev_pos
    fields.reverse()
    avg_bpb = dp[period] / float(period)
    return avg_bpb, fields


def detect_framed_binary_layout(
    data: bytes, prefer_raw_f64_lattice: bool = False
) -> Optional[LiftedLayout]:
    """Automatically discover structured binary layout: prefix/tail headers, 12-bit packed ADC (MIT-BIH 212),
    Big-Endian, IEEE-754 floats (`f32`/`f64`), 16/32/64-bit uniform frames (up to 32 ch), or mixed-width structs.
    """
    n = len(data)
    if n < 128:
        return None

    # Baseline byte-level predictability (raw u8)
    raw_u8_bpb = _bits_per_byte_for_view(data[: min(n, 16384)], 1, 0)

    best_score = raw_u8_bpb - 0.35  # Must meaningfully beat raw byte stream!
    best_cfg: Optional[tuple[bytes, bytes, int, int, list[tuple[int, int]]]] = None

    offsets = _find_candidate_prefix_offsets(data)

    for pre_len in offsets:
        rem = n - pre_len
        if rem < 128:
            continue
        body_full = data[pre_len:]
        prefix_penalty = (pre_len / max(n, 1)) * 8.0 + (0.08 if pre_len > 0 else 0.0)

        # 1. Check universal 12-bit signed ADC packed-pair layout (3 bytes = 2 x i16, e.g., MIT-BIH 212)
        if pre_len == 0 and rem >= 300 and (rem % 3 == 0):
            n_trip = min(rem // 3, 4096)
            b = np.frombuffer(body_full[: n_trip * 3], dtype=np.uint8).reshape(-1, 3)
            b0 = b[:, 0].astype(np.int32)
            b1 = b[:, 1].astype(np.int32)
            b2 = b[:, 2].astype(np.int32)
            s0 = b0 | ((b1 & 0x0F) << 8)
            s1 = b2 | ((b1 & 0xF0) << 4)
            s0 = np.where(s0 >= 2048, s0 - 4096, s0)
            s1 = np.where(s1 >= 2048, s1 - 4096, s1)
            c0 = _channel_predictability_cost(s0)
            c1 = _channel_predictability_cost(s1)
            # 2 channels packed into 3 raw bytes -> bits per raw byte = (c0 + c1) / 3
            bpb_212 = (c0 + c1) / 3.0 + 0.15
            if bpb_212 < best_score:
                best_score = bpb_212
                best_cfg = (b"", b"", PACK_BIT12_LE_PAIR, rem // 3, [(2, 0), (2, 0)])

        # 2. Check uniform single-channel & multi-channel frames for widths {2, 4, 8} x (LE, BE, FloatSortable)
        widths_to_try = [4, 2, 8] if pre_len == 0 else [4, 2]
        for w in widths_to_try:
            tail_len = rem % w
            if tail_len > 16:
                continue
            body_len = rem - tail_len
            n_elems = body_len // w
            if n_elems < 32:
                continue
            body = body_full[:body_len]
            # Try M=1 across LE / BE / FloatSortable
            cand_flags = [0, FLAG_BIG_ENDIAN]
            if w in (4, 8):
                cand_flags.extend([FLAG_FLOAT_SORTABLE, FLAG_BIG_ENDIAN | FLAG_FLOAT_SORTABLE])

            for fl in cand_flags:
                # For prefix > 0, check if body at pre_len is MUCH smoother than at 0!
                bpb = _bits_per_byte_for_view(body, w, fl) + prefix_penalty + (0.04 if fl != 0 else 0.0)
                if bpb < best_score:
                    best_score = bpb
                    best_cfg = (
                        data[:pre_len],
                        body_full[body_len:],
                        PACK_RECORD_STRUCT,
                        n_elems,
                        [(w, fl)],
                    )

            # Archive v3 (KolVM-CL): score raw LE f64 channels via their true rational-lattice or
            # harmonic predictability so real f64 streams aren't mis-split into 2 x i32 or raw bytes!
            if prefer_raw_f64_lattice and w == 8 and n_elems >= 32:
                from kol.cl_solvers import _discover_float_lattice

                sample_f64 = np.frombuffer(body[: min(body_len, 4096 * 8)], dtype="<f8")
                if np.all(np.isfinite(sample_f64)):
                    lat = _discover_float_lattice(sample_f64)
                    if lat is not None:
                        _, _, _, z_s, mrate = lat
                        z_raw_bits = float(np.mean(np.log2(1.0 + np.abs(z_s - np.median(z_s)).astype(np.float64)))) + 1.5
                        z_bpe = min(_channel_predictability_cost(z_s), z_raw_bits)
                        lat_bpb = z_bpe / 8.0 + (1.0 - mrate) * 8.0 + prefix_penalty
                        if lat_bpb < best_score:
                            best_score = lat_bpb
                            best_cfg = (
                                data[:pre_len],
                                body_full[body_len:],
                                PACK_RECORD_STRUCT,
                                n_elems,
                                [(8, 0)],
                            )
                    else:
                        xc = sample_f64 - float(np.mean(sample_f64))
                        if float(np.std(xc)) > 1e-12:
                            spec = np.abs(np.fft.rfft(xc * np.hanning(sample_f64.size)))
                            spec[0] = 0.0
                            if spec.size > 4 and float(np.max(spec)) / (float(np.median(spec)) + 1e-15) > 25.0:
                                harm_bpb = 1.25 + prefix_penalty
                                if harm_bpb < best_score:
                                    best_score = harm_bpb
                                    best_cfg = (
                                        data[:pre_len],
                                        body_full[body_len:],
                                        PACK_RECORD_STRUCT,
                                        n_elems,
                                        [(8, 0)],
                                    )

            # Multi-channel uniform frames (M in 2..=32 at pre_len=0, or 2..=8 after a prefix header)
            if tail_len == 0:
                max_m = (32 if w == 4 else (16 if w == 2 else 8)) if pre_len == 0 else 8
                m_flags = [0, FLAG_BIG_ENDIAN]
                if w in (4, 8):
                    m_flags.append(FLAG_FLOAT_SORTABLE)
                for m in range(2, max_m + 1):
                    if n_elems % m != 0 or (n_elems // m) < 32:
                        continue
                    sample_rows = min(n_elems // m, 2048)
                    mat_u8 = np.frombuffer(body[: sample_rows * m * w], dtype=np.uint8).reshape(sample_rows, m, w)
                    for fl in m_flags:
                        if fl == FLAG_FLOAT_SORTABLE and m > 8:
                            continue
                        costs = []
                        for c in range(m):
                            cb = np.ascontiguousarray(mat_u8[:, c, :]).tobytes()
                            c_bpb = _bits_per_byte_for_view(cb, w, fl)
                            if prefer_raw_f64_lattice and w == 8 and fl == 0:
                                from kol.cl_solvers import _discover_float_lattice

                                col_f = np.frombuffer(cb, dtype="<f8")
                                if np.all(np.isfinite(col_f)):
                                    lat_c = _discover_float_lattice(col_f)
                                    if lat_c is not None:
                                        zc = lat_c[3]
                                        zc_raw = float(np.mean(np.log2(1.0 + np.abs(zc - np.median(zc)).astype(np.float64)))) + 1.5
                                        zc_bpe = min(_channel_predictability_cost(zc), zc_raw)
                                        c_bpb = min(
                                            c_bpb,
                                            zc_bpe / 8.0 + (1.0 - lat_c[4]) * 8.0,
                                        )
                            costs.append(c_bpb)
                        bpb = float(np.mean(costs)) + prefix_penalty + 0.07 * math.log2(m) + (0.04 if fl != 0 else 0.0)
                        if bpb < best_score:
                            best_score = bpb
                            best_cfg = (
                                data[:pre_len],
                                b"",
                                PACK_RECORD_STRUCT,
                                n_elems // m,
                                [(w, fl)] * m,
                            )

        # 3. Check mixed-width record structs (e.g. 15-byte `(i64, i16, u8, f32)`!) at pre_len == 0
        if pre_len == 0 and rem >= 512:
            # Fast period scan: find top-3 record periods P in 3..=48 with lowest vertical byte diff!
            sample_lim = min(rem, 32768)
            raw_s = np.frombuffer(body_full[:sample_lim], dtype=np.uint8)
            period_scores: list[tuple[float, int]] = []
            for p in range(3, 49):
                if rem % p != 0:
                    continue
                if rem // p < 32:
                    continue
                nr = min(sample_lim // p, 1024)
                if nr < 16:
                    continue
                mat_p = raw_s[: nr * p].reshape(nr, p).astype(np.int16)
                vdiff = float(np.mean(np.abs(np.diff(mat_p, axis=0))))
                # Penalize multiples of smaller already-good periods mildly
                period_scores.append((vdiff, p))
            period_scores.sort(key=lambda t: t[0])
            for _, p in period_scores[:4]:
                part = _partition_mixed_struct(body_full, p)
                if part is None:
                    continue
                bpb_mix, fields_mix = part
                # Only use mixed struct if heterogeneous widths/flags or beats uniform!
                if bpb_mix + 0.12 < best_score:
                    best_score = bpb_mix + 0.12
                    best_cfg = (b"", b"", PACK_RECORD_STRUCT, rem // p, fields_mix)

    if best_cfg is None:
        return None

    prefix, tail, pack_mode, num_records, fields_file = best_cfg
    m = len(fields_file)

    # For Archive v3 (KolVM-CL), leave LE IEEE-754 f64 fields in raw IEEE-754 bit form (clear FLAG_FLOAT_SORTABLE)
    # whenever a rational float lattice or strong transcendental harmonic is present, so STEP_LATENT + MUL_HI
    # can compress the exact raw IEEE-754 bits directly without float-sortable distortion!
    raw_f64_cols: set[int] = set()
    if prefer_raw_f64_lattice and pack_mode == PACK_RECORD_STRUCT and any(
        w == 8 and fl == FLAG_FLOAT_SORTABLE for w, fl in fields_file
    ):
        from kol.cl_solvers import _discover_float_lattice

        rec_size = sum(w for w, _ in fields_file)
        body_mv = memoryview(data)[len(prefix) : len(data) - len(tail)]
        new_fields: list[tuple[int, int]] = []
        off = 0
        for fi, (w, fl) in enumerate(fields_file):
            if w == 8 and fl == FLAG_FLOAT_SORTABLE and num_records >= 16:
                sample_n = min(num_records, 4096)
                if m == 1:
                    col_f64 = np.frombuffer(body_mv[: sample_n * 8], dtype="<f8")
                else:
                    mat_b = np.frombuffer(body_mv[: sample_n * rec_size], dtype=np.uint8).reshape(sample_n, rec_size)
                    col_f64 = np.frombuffer(np.ascontiguousarray(mat_b[:, off : off + 8]).tobytes(), dtype="<f8")
                use_raw_f64 = False
                if np.all(np.isfinite(col_f64)):
                    if _discover_float_lattice(col_f64) is not None:
                        use_raw_f64 = True
                    else:
                        xc = col_f64 - float(np.mean(col_f64))
                        if float(np.std(xc)) > 1e-12:
                            spec = np.abs(np.fft.rfft(xc * np.hanning(col_f64.size)))
                            spec[0] = 0.0
                            if spec.size > 4 and float(np.max(spec)) / (float(np.median(spec)) + 1e-15) > 25.0:
                                use_raw_f64 = True
                if use_raw_f64:
                    fl = 0
                    raw_f64_cols.add(fi)
            new_fields.append((w, fl))
            off += w
        fields_file = new_fields

    id_order = list(range(m))
    schema1 = _encode_framed_schema_bytes(prefix, tail, pack_mode, num_records, id_order, fields_file)
    try:
        chs1 = lift_framed_via_worker(m, data, schema1)
    except Exception:
        return None

    # Run topological causal ordering for multi-channel framed binaries!
    widths1 = [f[0] for f in fields_file]
    is_num1 = [True] * m
    col_order = order_channels_causally(chs1, widths1, is_num1)
    if col_order != id_order:
        fields_reordered = [fields_file[fc] for fc in col_order]
        schema2 = _encode_framed_schema_bytes(prefix, tail, pack_mode, num_records, col_order, fields_reordered)
        try:
            final_chs = lift_framed_via_worker(m, data, schema2)
            final_schema = schema2
        except Exception:
            final_chs = chs1
            final_schema = schema1
            col_order = id_order
            fields_reordered = fields_file
    else:
        final_chs = chs1
        final_schema = schema1
        fields_reordered = fields_file

    def _fdesc(idx: int, w: int, fl: int) -> str:
        tag = f"f{w*8}" if ((fl & FLAG_FLOAT_SORTABLE) or idx in raw_f64_cols) else f"i{w*8}"
        if fl & FLAG_BIG_ENDIAN:
            tag += "_BE"
        return f"field{idx}({tag})"

    channels = [
        LiftedChannel(
            elem_width=w,
            data=final_chs[i],
            is_numeric=True,
            file_col=col_order[i],
            desc=_fdesc(col_order[i], w, fl),
        )
        for i, (w, fl) in enumerate(fields_reordered)
    ]
    # Downgrade zero-overhead canonical LE layouts to native `none`/`stride` when col_order is identity!
    if (
        len(prefix) == 0
        and len(tail) == 0
        and pack_mode == PACK_RECORD_STRUCT
        and col_order == id_order
        and all(w == 4 and fl == 0 for w, fl in fields_reordered)
    ):
        native_mode = "none" if m == 1 else "stride"
        return LiftedLayout(
            lift_mode=native_mode,
            schema_bytes=None,
            channels=channels,
            col_order=col_order,
            description=f"{'Raw' if m == 1 else 'FixedStride'}({m} x i32, {num_records} recs)",
        )
    if (
        len(prefix) == 0
        and len(tail) == 0
        and pack_mode == PACK_RECORD_STRUCT
        and m == 1
        and fields_reordered[0] == (8, 0)
    ):
        return LiftedLayout(
            lift_mode="none",
            schema_bytes=None,
            channels=channels,
            col_order=[0],
            description=f"Raw(1 x {'f64' if 0 in raw_f64_cols else 'i64'}, {num_records} recs)",
        )

    pm_name = "BitPack12LePair" if pack_mode == PACK_BIT12_LE_PAIR else "RecordStruct"
    return LiftedLayout(
        lift_mode="framed",
        schema_bytes=final_schema,
        channels=channels,
        col_order=col_order,
        description=f"FramedBinary({pm_name}, pre={len(prefix)}B, tail={len(tail)}B, {m} ch, {num_records} recs)",
    )
