"""Fixed-stride (`0x01`) and universal framed binary (`0x04`) layout lifters."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from kol.asm import encode_u64
from kol.bridge import lift_framed_via_worker
from .types import (
    FLAG_BIG_ENDIAN,
    FLAG_FLOAT_SORTABLE,
    LiftedChannel,
    LiftedLayout,
    PACK_BIT12_LE_PAIR,
    PACK_RECORD_STRUCT,
    order_channels_causally,
)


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
