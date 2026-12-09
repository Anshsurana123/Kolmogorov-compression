"""Stage 2: Deterministic Signal & Structure Microscope + 2ms Early-Exit Gate."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional

import numpy as np


def shannon_entropy_bytes(data: bytes) -> float:
    if not data:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    probs = counts[counts > 0] / arr.size
    return float(-np.sum(probs * np.log2(probs)))


def _solve_lcg_mod_pow2(u_vals: np.ndarray, bits: int) -> Optional[tuple[int, int, int]]:
    """RANSAC + 2-adic exact solver for `x[i+1] = (a * x[i] + c) mod 2^bits`.

    Survives sparse bitflips (including corruption at index 0!) by scanning candidate anchors
    and backtracking `x0` when `a` is odd.
    """
    n_u = u_vals.size
    if n_u < 6:
        return None
    m = 1 << bits
    mask = m - 1
    u = [int(v) & mask for v in u_vals[: min(n_u, 64)]]
    lim = len(u)

    # Scan candidate anchor indices so a bitflip at i=0 doesn't break detection (22a).
    for start in range(min(32, lim - 3)):
        d0 = (u[start + 1] - u[start]) & mask
        d1 = (u[start + 2] - u[start + 1]) & mask
        if d0 == 0:
            continue
        tz = (d0 & -d0).bit_length() - 1
        if tz >= min(16, bits - 4):
            continue
        if (d1 & ((1 << tz) - 1)) != 0:
            continue

        red_mod = m >> tz
        d0_odd = d0 >> tz
        d1_red = d1 >> tz
        a_base = (d1_red * pow(d0_odd, -1, red_mod)) % red_mod

        limit_k = min(1 << tz, 64)
        for k in range(limit_k):
            a = (a_base + k * red_mod) & mask
            c = (u[start + 1] - a * u[start]) & mask

            # Fast check on next element after anchor before full scan
            if start + 3 < lim and ((a * u[start + 2] + c) & mask) != u[start + 3]:
                continue

            # Backtrack x0 if anchor started after index 0
            if start == 0:
                x0 = u[0]
            elif (a & 1) == 1:
                a_inv = pow(a, -1, m)
                st_b = u[start]
                for _ in range(start):
                    st_b = ((st_b - c) * a_inv) & mask
                x0 = st_b
            else:
                x0 = u[0]

            # Verify forward over the full 64-element window
            st = x0
            matches = 0
            for idx in range(lim):
                if st == u[idx]:
                    matches += 1
                st = (a * st + c) & mask
            if matches >= max(6, int(0.85 * lim)):
                return (x0, a, c)
    return None


def try_detect_lcg_u32(vals: np.ndarray) -> Optional[tuple[int, int, int]]:
    """Fast (<0.3 ms) RANSAC + 2-adic exact solver for `x[i+1] = (a * x[i] + c) mod 2^32`."""
    return _solve_lcg_mod_pow2(vals.astype(np.uint64), 32)


def try_detect_lcg_u32_ext(vals: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Detect 32-bit LCG mod 2^32 OR 31-bit LCG mod 2^31 (glibc), returning `(x0, a, c, mask)`."""
    res32 = _solve_lcg_mod_pow2(vals.astype(np.uint64), 32)
    if res32 is not None:
        return (res32[0], res32[1], res32[2], 0xFFFF_FFFF)
    # Check 31-bit modulus if all sampled elements fit in 0..2^31-1
    sample = vals[: min(vals.size, 64)].astype(np.uint64) & 0xFFFF_FFFF
    if sample.size >= 6 and int(np.max(sample)) < (1 << 31):
        res31 = _solve_lcg_mod_pow2(sample, 31)
        if res31 is not None:
            return (res31[0], res31[1], res31[2], 0x7FFF_FFFF)
    return None


def try_detect_lcg_u64(vals: np.ndarray) -> Optional[tuple[int, int, int]]:
    """Fast RANSAC + 2-adic exact solver for `x[i+1] = (a * x[i] + c) mod 2^64`."""
    return _solve_lcg_mod_pow2(vals.astype(np.uint64), 64)


def _signed_mod(v: int, mod: int) -> int:
    v %= mod
    return v - mod if v > (mod // 2) else v


def try_detect_rec2_u32(vals: np.ndarray) -> Optional[tuple[int, int, int, int, int]]:
    """Fast RANSAC + 2-adic exact solver for order-2 recurrence `x[i] = (alpha*x[i-1] + beta*x[i-2] + gamma) mod 2^32`.

    Handles BOTH odd and even determinants (e.g., `2 * Fib(n) mod 2^32` where `det` is divisible by 4!)
    and survives corrupted prefix samples.
    """
    if vals.size < 8:
        return None
    m = 1 << 32
    mask = m - 1
    u = [int(v) & mask for v in vals[: min(vals.size, 48)].astype(np.uint64)]
    lim = len(u)

    def _verify_and_backtrack(start: int, alpha: int, beta: int, gamma: int) -> Optional[tuple[int, int, int, int, int]]:
        # Backtrack (x0, x1) from (u[start], u[start+1]) if start > 0 and beta is odd
        if start == 0:
            x0, x1 = u[0], u[1]
        elif (beta & 1) == 1:
            b_inv = pow(beta & mask, -1, m)
            p2, p1 = u[start], u[start + 1]
            for _ in range(start):
                prev = ((p1 - alpha * p2 - gamma) * b_inv) & mask
                p1, p2 = p2, prev
            x0, x1 = p2, p1
        else:
            x0, x1 = u[0], u[1]

        p2, p1 = x0, x1
        matches = (1 if p2 == u[0] else 0) + (1 if p1 == u[1] else 0)
        for idx in range(2, lim):
            nxt = (alpha * p1 + beta * p2 + gamma) & mask
            if nxt == u[idx]:
                matches += 1
            p2, p1 = p1, nxt
        if matches >= max(6, int(0.85 * lim)):
            return (x0, x1, int(alpha), int(beta), int(gamma))
        return None

    # 1. Homogeneous (gamma = 0) with 2-adic determinant reduction
    for start in range(min(16, lim - 4)):
        a11, a12, b1 = u[start + 1], u[start], u[start + 2]
        a21, a22, b2 = u[start + 2], u[start + 1], u[start + 3]
        det = (a11 * a22 - a12 * a21) & mask
        if det == 0:
            continue
        tz = (det & -det).bit_length() - 1
        if tz > 12:
            continue
        num_a = (b1 * a22 - a12 * b2) & mask
        num_b = (a11 * b2 - b1 * a21) & mask
        if (num_a & ((1 << tz) - 1)) != 0 or (num_b & ((1 << tz) - 1)) != 0:
            continue
        red_mod = m >> tz
        inv_det = pow(det >> tz, -1, red_mod)
        a_base = ((num_a >> tz) * inv_det) % red_mod
        b_base = ((num_b >> tz) * inv_det) % red_mod

        # Try canonical minimal-magnitude signed solution first (handles even Fib immediately!)
        res = _verify_and_backtrack(start, _signed_mod(a_base, red_mod), _signed_mod(b_base, red_mod), 0)
        if res is not None:
            return res
        # For small 2-adic valuation (tz <= 3), test all modular lifts
        if 0 < tz <= 3:
            step_lim = 1 << tz
            for ka in range(step_lim):
                alpha = _signed_mod(a_base + ka * red_mod, m)
                for kb in range(step_lim):
                    beta = _signed_mod(b_base + kb * red_mod, m)
                    res = _verify_and_backtrack(start, alpha, beta, 0)
                    if res is not None:
                        return res

    # 2. Affine recurrences via first differences (eliminating gamma) with 2-adic reduction
    diffs = [(u[i + 1] - u[i]) & mask for i in range(lim - 1)]
    for start in range(min(10, len(diffs) - 4)):
        a11, a12, b1 = diffs[start + 1], diffs[start], diffs[start + 2]
        a21, a22, b2 = diffs[start + 2], diffs[start + 1], diffs[start + 3]
        det = (a11 * a22 - a12 * a21) & mask
        if det == 0:
            continue
        tz = (det & -det).bit_length() - 1
        if tz > 12:
            continue
        num_a = (b1 * a22 - a12 * b2) & mask
        num_b = (a11 * b2 - b1 * a21) & mask
        if (num_a & ((1 << tz) - 1)) != 0 or (num_b & ((1 << tz) - 1)) != 0:
            continue
        red_mod = m >> tz
        inv_det = pow(det >> tz, -1, red_mod)
        alpha = _signed_mod(((num_a >> tz) * inv_det) % red_mod, red_mod)
        beta = _signed_mod(((num_b >> tz) * inv_det) % red_mod, red_mod)
        gamma = _signed_mod((u[start + 2] - alpha * u[start + 1] - beta * u[start]) & mask, m)
        res = _verify_and_backtrack(start, alpha, beta, gamma)
        if res is not None:
            return res

    return None


def _detect_change_points(f: np.ndarray, max_points: int = 3) -> list[int]:
    """Fast O(N) sliding-slope / sliding-mean change-point detector (returns candidate indices)."""
    n = f.size
    if n < 128:
        return []
    # Work on decimated window if very large
    step = max(1, n // 4096)
    s = f[::step]
    m = s.size
    if m < 64:
        return []
    w = max(16, min(64, m // 12))
    # Compare local mean AND local slope before vs after index i
    d1 = np.diff(s)
    cs_v = np.concatenate([[0.0], np.cumsum(s)])
    cs_d = np.concatenate([[0.0], np.cumsum(d1)])
    # Mean jump score
    left_v = (cs_v[w : m - w] - cs_v[: m - 2 * w]) / float(w)
    right_v = (cs_v[2 * w : m] - cs_v[w : m - w]) / float(w)
    jump_v = np.abs(right_v - left_v)
    std_v = float(np.std(s)) + 1e-9
    # Slope jump score
    m_d = d1.size
    left_d = (cs_d[w : m_d - w] - cs_d[: m_d - 2 * w]) / float(w)
    right_d = (cs_d[2 * w : m_d] - cs_d[w : m_d - w]) / float(w)
    jump_d = np.abs(right_d - left_d)
    mad_d = float(np.median(np.abs(d1 - np.median(d1)))) + 1e-6

    score = np.maximum(jump_v[: jump_d.size] / std_v, jump_d / (6.0 * mad_d + 1e-6))
    med_sc = float(np.median(score)) + 1e-6
    peaks: list[int] = []
    work = score.copy()
    for _ in range(max_points):
        k = int(np.argmax(work))
        if work[k] < max(2.0, 5.0 * med_sc):
            break
        orig_idx = int((k + w) * step)
        peaks.append(orig_idx)
        lo = max(0, k - 2 * w)
        hi = min(work.size, k + 2 * w)
        work[lo:hi] = 0.0
    peaks.sort()
    return peaks


def _detect_mod_period(arr: np.ndarray) -> Optional[int]:
    """Detect exact or near-exact periodic wrap/modulo period P in 2..=512 (e.g., `2200 + i % 100`)."""
    n = arr.size
    if n < 32:
        return None
    sub = arr[: min(n, 2048)].astype(np.int64)
    if int(np.min(sub)) == int(np.max(sub)):
        return None
    # Check candidate periods where sub[p:] == sub[:-p] holds for >= 95% of entries
    max_p = min(512, sub.size // 3)
    for p in range(2, max_p + 1):
        eq = int(np.sum(sub[p:] == sub[:-p]))
        if eq >= int(0.95 * (sub.size - p)):
            return p
    return None


@dataclass
class ChannelProfile:
    index: int
    count: int
    min_val: int
    max_val: int
    mean: float
    std: float
    diff1_median: float
    diff1_mad: float
    diff2_mad: float
    fft_peak_snr: float
    fft_top_freqs: list[tuple[float, float]] = field(default_factory=list)
    has_lcg: bool = False
    has_rec2: bool = False
    has_lcg64: bool = False
    elem_width: int = 4
    lag1_acf: float = 0.0
    zero_frac: float = 0.0
    change_points: list[int] = field(default_factory=list)
    mod_period: Optional[int] = None


@dataclass
class FileMicroscopeReport:
    raw_bytes: int
    byte_entropy: float
    ascii_printable_ratio: float
    early_exit_incompressible: bool
    early_exit_reason: str
    detected_i32_stride: int
    has_global_lcg: bool
    has_global_rec2: bool
    has_global_lcg64: bool = False
    channel_profiles: list[ChannelProfile] = field(default_factory=list)
    cross_channel_corrs: dict[str, float] = field(default_factory=dict)

    def to_compact_dict(self) -> dict:
        """Compact ~400-token structured dossier ready for both logging and Phase 2 LLM prompts."""
        return {
            "raw_bytes": self.raw_bytes,
            "byte_entropy": round(self.byte_entropy, 4),
            "ascii_printable_ratio": round(self.ascii_printable_ratio, 4),
            "early_exit": self.early_exit_incompressible,
            "early_exit_reason": self.early_exit_reason,
            "detected_i32_stride": self.detected_i32_stride,
            "has_global_lcg": self.has_global_lcg,
            "has_global_rec2": self.has_global_rec2,
            "has_global_lcg64": self.has_global_lcg64,
            "channels": [
                {
                    "ch": p.index,
                    "w": p.elem_width,
                    "n": p.count,
                    "range": [p.min_val, p.max_val],
                    "std": round(p.std, 2),
                    "d1_med": round(p.diff1_median, 2),
                    "d1_mad": round(p.diff1_mad, 2),
                    "d2_mad": round(p.diff2_mad, 2),
                    "acf1": round(p.lag1_acf, 3),
                    "fft_snr": round(p.fft_peak_snr, 2),
                    "lcg": p.has_lcg,
                    "lcg64": p.has_lcg64,
                    "rec2": p.has_rec2,
                    "cps": p.change_points,
                    "mod_p": p.mod_period,
                }
                for p in self.channel_profiles
            ],
            "cross_corrs": {k: round(v, 4) for k, v in self.cross_channel_corrs.items()},
        }


def profile_channel(ch_idx: int, arr: np.ndarray, elem_width: int = 4) -> ChannelProfile:
    """Profile any numeric channel with `elem_width in {1, 2, 4, 8}`."""
    n = int(arr.size)
    if n == 0:
        return ChannelProfile(ch_idx, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, elem_width=elem_width)

    f = arr.astype(np.float64)
    d1 = np.diff(f)
    d2 = np.diff(d1) if d1.size > 1 else np.array([0.0])
    d1_med = float(np.median(d1)) if d1.size else 0.0
    d1_mad = float(np.median(np.abs(d1 - d1_med))) if d1.size else 0.0
    d2_med = float(np.median(d2)) if d2.size else 0.0
    d2_mad = float(np.median(np.abs(d2 - d2_med))) if d2.size else 0.0

    # Lag-1 autocorrelation
    lag1_acf = 0.0
    win_acf = f[: min(n, 8192)]
    if win_acf.size >= 8 and float(np.std(win_acf)) > 1e-9:
        c = win_acf - float(np.mean(win_acf))
        denom = float(np.dot(c, c))
        if denom > 1e-12:
            lag1_acf = float(np.dot(c[:-1], c[1:]) / denom)

    # Zero / floor fraction
    min_val = int(np.min(arr))
    max_val = int(np.max(arr))
    zero_frac = float(np.mean(arr == 0))

    # FFT SNR on centered sample window (up to 16384 points for speed)
    win = f[: min(n, 16384)] - float(np.mean(f[: min(n, 16384)]))
    fft_snr = 0.0
    top_freqs: list[tuple[float, float]] = []
    if win.size >= 32 and float(np.std(win)) > 1e-9:
        spec = np.abs(np.fft.rfft(win))
        spec[0] = 0.0
        med_spec = float(np.median(spec)) + 1e-9
        peak_idx = int(np.argmax(spec))
        fft_snr = float(spec[peak_idx] / med_spec)
        top_idxs = np.argsort(spec)[-3:][::-1]
        for idx in top_idxs:
            if idx > 0:
                omega = 2.0 * math.pi * float(idx) / float(win.size)
                amp = 2.0 * float(spec[idx]) / float(win.size)
                top_freqs.append((round(omega, 6), round(amp, 2)))

    has_lcg = False
    has_rec2 = False
    has_lcg64 = False
    if elem_width == 4:
        u32_view = arr.astype("<i4", copy=False).view(np.uint32)
        has_lcg = try_detect_lcg_u32_ext(u32_view) is not None
        has_rec2 = try_detect_rec2_u32(u32_view) is not None
    elif elem_width == 8:
        u64_view = arr.astype("<i8", copy=False).view(np.uint64)
        has_lcg64 = try_detect_lcg_u64(u64_view) is not None

    return ChannelProfile(
        index=ch_idx,
        count=n,
        min_val=min_val,
        max_val=max_val,
        mean=float(np.mean(f)),
        std=float(np.std(f)),
        diff1_median=d1_med,
        diff1_mad=d1_mad,
        diff2_mad=d2_mad,
        fft_peak_snr=fft_snr,
        fft_top_freqs=top_freqs,
        has_lcg=has_lcg,
        has_rec2=has_rec2,
        has_lcg64=has_lcg64,
        elem_width=elem_width,
        lag1_acf=lag1_acf,
        zero_frac=zero_frac,
        change_points=_detect_change_points(f),
        mod_period=_detect_mod_period(arr),
    )


def profile_i32_channel(ch_idx: int, arr: np.ndarray) -> ChannelProfile:
    """Backward-compatible wrapper for 32-bit channels."""
    return profile_channel(ch_idx, arr, elem_width=4)


def inspect_file(data: bytes, detect_stride_fn) -> FileMicroscopeReport:
    """Run the 2ms Early-Exit Gate + full Signal & Structure Microscope on opaque bytes."""
    n = len(data)
    h0 = shannon_entropy_bytes(data)
    arr_u8 = np.frombuffer(data, dtype=np.uint8)
    printable = int(np.sum(((arr_u8 >= 32) & (arr_u8 <= 126)) | (arr_u8 == 10) | (arr_u8 == 13) | (arr_u8 == 9)))
    ascii_ratio = printable / max(n, 1)

    if n < 64:
        return FileMicroscopeReport(
            raw_bytes=n,
            byte_entropy=h0,
            ascii_printable_ratio=ascii_ratio,
            early_exit_incompressible=True,
            early_exit_reason="too_small_for_header_amortization",
            detected_i32_stride=1,
            has_global_lcg=False,
            has_global_rec2=False,
        )

    # IMPORTANT: Check LCG32, Rec2, AND LCG64 BEFORE high-entropy early exit!
    # A PRNG/Fibonacci stream has H0 ~ 7.99 bits/byte yet compresses >400x-700x!
    has_lcg = False
    has_rec2 = False
    has_lcg64 = False
    if n % 4 == 0:
        u32_all = np.frombuffer(data, dtype="<u4")
        has_lcg = try_detect_lcg_u32_ext(u32_all) is not None
        has_rec2 = try_detect_rec2_u32(u32_all) is not None
    if not (has_lcg or has_rec2) and n % 8 == 0:
        u64_all = np.frombuffer(data, dtype="<u8")
        has_lcg64 = try_detect_lcg_u64(u64_all) is not None

    if has_lcg or has_rec2:
        prof = profile_channel(0, np.frombuffer(data, dtype="<i4"), elem_width=4)
        return FileMicroscopeReport(
            raw_bytes=n,
            byte_entropy=h0,
            ascii_printable_ratio=ascii_ratio,
            early_exit_incompressible=False,
            early_exit_reason="none",
            detected_i32_stride=1,
            has_global_lcg=has_lcg,
            has_global_rec2=has_rec2,
            has_global_lcg64=False,
            channel_profiles=[prof],
        )

    if has_lcg64:
        prof = profile_channel(0, np.frombuffer(data, dtype="<i8"), elem_width=8)
        return FileMicroscopeReport(
            raw_bytes=n,
            byte_entropy=h0,
            ascii_printable_ratio=ascii_ratio,
            early_exit_incompressible=False,
            early_exit_reason="none",
            detected_i32_stride=1,
            has_global_lcg=False,
            has_global_rec2=False,
            has_global_lcg64=True,
            channel_profiles=[prof],
        )

    # High-entropy gate: check byte FFT AND byte lag autocorrelation + multi-channel LCG before early exit!
    if h0 > 7.95:
        sample = arr_u8[: min(n, 8192)].astype(np.float64) - 127.5
        spec = np.abs(np.fft.rfft(sample))
        spec[0] = 0.0
        snr = float(np.max(spec) / (np.median(spec) + 1e-9)) if spec.size > 1 else 0.0
        # Also check interleaved LCG stride M=2..4 (high-entropy multi-channel PRNG)
        interleaved_lcg = False
        if n % 4 == 0:
            u32_all = np.frombuffer(data, dtype="<u4")
            for m in (2, 3, 4):
                if u32_all.size >= 32 * m and u32_all.size % m == 0:
                    if try_detect_lcg_u32_ext(u32_all[::m]) is not None:
                        interleaved_lcg = True
                        break
        # Check lag autocorrelation at common record strides (1, 2, 3, 4, 8)
        max_lag_corr = 0.0
        s_norm = float(np.dot(sample, sample)) + 1e-9
        for lag in (1, 2, 3, 4, 8):
            if sample.size > lag + 16:
                c = abs(float(np.dot(sample[:-lag], sample[lag:]) / s_norm))
                if c > max_lag_corr:
                    max_lag_corr = c
        if snr < 12.0 and not interleaved_lcg and max_lag_corr < 0.08:
            return FileMicroscopeReport(
                raw_bytes=n,
                byte_entropy=h0,
                ascii_printable_ratio=ascii_ratio,
                early_exit_incompressible=True,
                early_exit_reason=f"high_entropy_flat_spectrum(H0={h0:.4f},snr={snr:.1f})",
                detected_i32_stride=1,
                has_global_lcg=False,
                has_global_rec2=False,
            )

    # Detect best i32 multi-channel stride automatically
    stride = detect_stride_fn(data)
    profiles: list[ChannelProfile] = []
    cross_corrs: dict[str, float] = {}
    if n % (4 * stride) == 0 and ascii_ratio < 0.85:
        mat = np.frombuffer(data, dtype="<i4").reshape(-1, stride)
        for c in range(stride):
            profiles.append(profile_channel(c, mat[:, c], elem_width=4))
        if stride > 1:
            sub = mat[: min(mat.shape[0], 4096)].astype(np.float64)
            for i in range(stride):
                for j in range(i + 1, stride):
                    si, sj = float(np.std(sub[:, i])), float(np.std(sub[:, j]))
                    if si > 1e-9 and sj > 1e-9:
                        corr = float(np.corrcoef(sub[:, i], sub[:, j])[0, 1])
                        if abs(corr) > 0.35:
                            cross_corrs[f"ch{i}_ch{j}"] = corr

    return FileMicroscopeReport(
        raw_bytes=n,
        byte_entropy=h0,
        ascii_printable_ratio=ascii_ratio,
        early_exit_incompressible=False,
        early_exit_reason="none",
        detected_i32_stride=stride,
        has_global_lcg=False,
        has_global_rec2=False,
        has_global_lcg64=False,
        channel_profiles=profiles,
        cross_channel_corrs=cross_corrs,
    )
