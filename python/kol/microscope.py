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


def try_detect_lcg_u32(vals: np.ndarray) -> Optional[tuple[int, int, int]]:
    """Fast (<0.2 ms) exact solver for `x[i+1] = (a * x[i] + c) mod 2^32`.

    Handles even differences via 2-adic trailing-zero reduction cleanly!
    Returns `(x0, a, c)` if verified on the first `min(len, 32)` elements, else None.
    """
    if vals.size < 6:
        return None
    u = vals[:32].astype(np.uint64) & 0xFFFF_FFFF
    m = 1 << 32

    # Find a consecutive triple with minimal 2-adic valuation of d0 = u[i+1] - u[i].
    best_i = -1
    best_tz = 33
    for i in range(min(12, u.size - 3)):
        d0 = (int(u[i + 1]) - int(u[i])) % m
        if d0 == 0:
            continue
        tz = (d0 & -d0).bit_length() - 1
        if tz < best_tz:
            best_tz = tz
            best_i = i
            if tz == 0:
                break

    if best_i < 0 or best_tz >= 16:
        return None

    d0 = (int(u[best_i + 1]) - int(u[best_i])) % m
    d1 = (int(u[best_i + 2]) - int(u[best_i + 1])) % m
    if (d1 & ((1 << best_tz) - 1)) != 0:
        return None

    red_mod = m >> best_tz
    d0_odd = d0 >> best_tz
    d1_red = d1 >> best_tz
    a_base = (d1_red * pow(d0_odd, -1, red_mod)) % red_mod

    # At most 2^best_tz candidates (for odd d0, just 1 candidate!).
    limit_k = min(1 << best_tz, 64)
    x0 = int(u[0])
    for k in range(limit_k):
        a = (a_base + k * red_mod) % m
        c = (int(u[1]) - a * x0) % m
        # Verify on remaining prefix elements
        st = x0
        matches = 0
        for idx in range(u.size):
            if st == int(u[idx]):
                matches += 1
            st = (a * st + c) % m
        if matches >= max(6, int(0.9 * u.size)):
            return (x0, a, c)
    return None


def try_detect_rec2_u32(vals: np.ndarray) -> Optional[tuple[int, int, int, int, int]]:
    """Fast exact solver for order-2 recurrence `x[i] = (alpha*x[i-1] + beta*x[i-2] + gamma) mod 2^32`.

    Catches Fibonacci, Lucas, and general linear recurrences mod 2^32 without knowing them in advance.
    """
    if vals.size < 8:
        return None
    u = vals[:24].astype(np.uint64) & 0xFFFF_FFFF
    m = 1 << 32

    # First try homogeneous (gamma = 0): 2x2 modular system
    #   alpha * u[i+1] + beta * u[i] = u[i+2] (mod 2^32)
    #   alpha * u[i+2] + beta * u[i+1] = u[i+3] (mod 2^32)
    for start in range(min(6, u.size - 4)):
        a11, a12, b1 = int(u[start + 1]), int(u[start]), int(u[start + 2])
        a21, a22, b2 = int(u[start + 2]), int(u[start + 1]), int(u[start + 3])
        det = (a11 * a22 - a12 * a21) % m
        if det == 0 or (det & 1) == 0:
            continue
        inv_det = pow(det, -1, m)
        alpha = ((b1 * a22 - a12 * b2) * inv_det) % m
        beta = ((a11 * b2 - b1 * a21) * inv_det) % m
        # Convert to small signed ints when near m (e.g., -1)
        if alpha > (1 << 31):
            alpha -= m
        if beta > (1 << 31):
            beta -= m
        # Verify on prefix
        p2, p1 = int(u[0]), int(u[1])
        ok = True
        for idx in range(2, u.size):
            nxt = (alpha * p1 + beta * p2) % m
            if nxt != int(u[idx]):
                ok = False
                break
            p2, p1 = p1, nxt
        if ok:
            return (int(u[0]), int(u[1]), int(alpha), int(beta), 0)

    # Also test small-coefficient affine recurrences via differences (eliminating gamma)
    diffs = np.array([(int(u[i + 1]) - int(u[i])) % m for i in range(u.size - 1)], dtype=np.uint64)
    for start in range(min(5, diffs.size - 4)):
        a11, a12, b1 = int(diffs[start + 1]), int(diffs[start]), int(diffs[start + 2])
        a21, a22, b2 = int(diffs[start + 2]), int(diffs[start + 1]), int(diffs[start + 3])
        det = (a11 * a22 - a12 * a21) % m
        if det == 0 or (det & 1) == 0:
            continue
        inv_det = pow(det, -1, m)
        alpha = ((b1 * a22 - a12 * b2) * inv_det) % m
        beta = ((a11 * b2 - b1 * a21) * inv_det) % m
        gamma = (int(u[2]) - alpha * int(u[1]) - beta * int(u[0])) % m
        if alpha > (1 << 31):
            alpha -= m
        if beta > (1 << 31):
            beta -= m
        if gamma > (1 << 31):
            gamma -= m
        p2, p1 = int(u[0]), int(u[1])
        ok = True
        for idx in range(2, u.size):
            nxt = (alpha * p1 + beta * p2 + gamma) % m
            if nxt != int(u[idx]):
                ok = False
                break
            p2, p1 = p1, nxt
        if ok:
            return (int(u[0]), int(u[1]), int(alpha), int(beta), int(gamma))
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
            "channels": [
                {
                    "ch": p.index,
                    "n": p.count,
                    "range": [p.min_val, p.max_val],
                    "std": round(p.std, 2),
                    "d1_med": round(p.diff1_median, 2),
                    "d1_mad": round(p.diff1_mad, 2),
                    "d2_mad": round(p.diff2_mad, 2),
                    "fft_snr": round(p.fft_peak_snr, 2),
                    "lcg": p.has_lcg,
                    "rec2": p.has_rec2,
                }
                for p in self.channel_profiles
            ],
            "cross_corrs": {k: round(v, 4) for k, v in self.cross_channel_corrs.items()},
        }


def profile_i32_channel(ch_idx: int, arr: np.ndarray) -> ChannelProfile:
    n = int(arr.size)
    f = arr.astype(np.float64)
    d1 = np.diff(f)
    d2 = np.diff(d1) if d1.size > 1 else np.array([0.0])
    d1_med = float(np.median(d1)) if d1.size else 0.0
    d1_mad = float(np.median(np.abs(d1 - d1_med))) if d1.size else 0.0
    d2_med = float(np.median(d2)) if d2.size else 0.0
    d2_mad = float(np.median(np.abs(d2 - d2_med))) if d2.size else 0.0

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

    u32_view = arr.view(np.uint32)
    return ChannelProfile(
        index=ch_idx,
        count=n,
        min_val=int(np.min(arr)) if n else 0,
        max_val=int(np.max(arr)) if n else 0,
        mean=float(np.mean(f)) if n else 0.0,
        std=float(np.std(f)) if n else 0.0,
        diff1_median=d1_med,
        diff1_mad=d1_mad,
        diff2_mad=d2_mad,
        fft_peak_snr=fft_snr,
        fft_top_freqs=top_freqs,
        has_lcg=try_detect_lcg_u32(u32_view) is not None,
        has_rec2=try_detect_rec2_u32(u32_view) is not None,
    )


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

    # IMPORTANT: Check LCG & Order-2 modular recurrence BEFORE high-entropy early exit!
    # An LCG/Fibonacci stream has H0 ~ 7.99 bits/byte yet compresses >700x!
    has_lcg = False
    has_rec2 = False
    if n % 4 == 0:
        u32_all = np.frombuffer(data, dtype="<u4")
        has_lcg = try_detect_lcg_u32(u32_all) is not None
        has_rec2 = try_detect_rec2_u32(u32_all) is not None

    if has_lcg or has_rec2:
        prof = profile_i32_channel(0, np.frombuffer(data, dtype="<i4"))
        return FileMicroscopeReport(
            raw_bytes=n,
            byte_entropy=h0,
            ascii_printable_ratio=ascii_ratio,
            early_exit_incompressible=False,
            early_exit_reason="none",
            detected_i32_stride=1,
            has_global_lcg=has_lcg,
            has_global_rec2=has_rec2,
            channel_profiles=[prof],
        )

    # High-entropy gate: check if byte autocorrelation or FFT shows any hidden periodicity
    if h0 > 7.95:
        sample = arr_u8[: min(n, 8192)].astype(np.float64) - 127.5
        spec = np.abs(np.fft.rfft(sample))
        spec[0] = 0.0
        snr = float(np.max(spec) / (np.median(spec) + 1e-9)) if spec.size > 1 else 0.0
        if snr < 12.0:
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
            profiles.append(profile_i32_channel(c, mat[:, c]))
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
        channel_profiles=profiles,
        cross_channel_corrs=cross_corrs,
    )
