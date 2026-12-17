"""ASCII CSV (`0x02`) and universal delimited/fixed-width text table (`0x03`) lifters."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from kol.asm import encode_u64
from kol.bridge import lift_table_via_worker
from .types import (
    COL_FIXED_DEC32,
    COL_FIXED_DEC64,
    COL_INT32,
    COL_INT64,
    COL_ISO8601,
    COL_KIND_WIDTH,
    COL_RAW_STR,
    LiftedChannel,
    LiftedLayout,
    _DEC_RE,
    _INT_RE,
    _ISO_PATTERNS,
    _MISSING_TOKENS,
    order_channels_causally,
)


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
