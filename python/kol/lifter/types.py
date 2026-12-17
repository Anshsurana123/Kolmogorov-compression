"""Shared lifter schema constants, dataclasses, and causal channel ordering."""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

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
