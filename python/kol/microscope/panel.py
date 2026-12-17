"""10-instrument diagnostic panel, channel profiles, and file-level microscope gate."""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np

from .algebraic import (
    _detect_change_points,
    _detect_mod_period,
    shannon_entropy_bytes,
    try_detect_lcg_u32_ext,
    try_detect_lcg_u64,
    try_detect_rec2_u32,
)
from .info_theory import (
    bit_byte_plane_mi,
    byte_stride_mi,
    compute_transfer_entropy_dag,
    detect_wrap_jumps,
    local_volatility_contrast,
)
from .spectral import (
    berlekamp_massey_z32_order,
    detect_diff_gcd_lattice,
    detect_integer_relations,
    matrix_pencil_poles,
    walsh_hadamard_spectrum,
)


def run_10_instrument_panel(
    arr: np.ndarray,
    elem_width: int = 4,
    prior_arrays: Sequence[np.ndarray] = (),
    raw_bytes: Optional[bytes] = None,
) -> dict:
    """Execute the complete 10-Instrument Mathematical Diagnostic Panel on a numeric channel."""
    prof = profile_channel(0, arr, elem_width=elem_width)
    wht = walsh_hadamard_spectrum(arr)
    bm = berlekamp_massey_z32_order(arr)
    poles = matrix_pencil_poles(arr)
    gcd_lat = detect_diff_gcd_lattice(arr)
    bp_mi = bit_byte_plane_mi(arr, elem_width=elem_width)
    wraps = detect_wrap_jumps(arr)
    vol_contrast = local_volatility_contrast(arr)

    # Instrument 6c + 7 when prior channels exist
    te_dag: Optional[dict] = None
    int_rel: Optional[list[int]] = None
    if prior_arrays:
        cols = [p for p in prior_arrays if p.size == arr.size] + [arr]
        if len(cols) >= 2:
            te_dag = compute_transfer_entropy_dag(cols)
            # Check LLL cross-channel linear relation on sampled mean-removed projections
            if len(cols) <= 6 and arr.size >= 16:
                sample_t = min(arr.size, 64)
                mat = np.column_stack([c[:sample_t].astype(np.float64) for c in cols])
                try:
                    _, _, vt = np.linalg.svd(mat - np.mean(mat, axis=0), full_matrices=False)
                    null_v = vt[-1]
                    int_rel = detect_integer_relations(list(null_v))
                except np.linalg.LinAlgError:
                    int_rel = None

    panel: dict = {
        "inst1_stats_acf": {
            "range": [prof.min_val, prof.max_val],
            "std": round(prof.std, 2),
            "d1_med": round(prof.diff1_median, 2),
            "d1_mad": round(prof.diff1_mad, 2),
            "d2_mad": round(prof.diff2_mad, 2),
            "lag1_acf": round(prof.lag1_acf, 3),
            "zero_frac": round(prof.zero_frac, 4),
        },
        "inst2_fft": {
            "fft_snr": round(prof.fft_peak_snr, 2),
            "fft_top_freqs": prof.fft_top_freqs,
        },
        "inst3_wht_bitwise": wht,
        "inst4_berlekamp_massey": bm,
        "inst5_matrix_pencil_poles": poles,
        "inst6_lll_gcd_lattice": {
            **gcd_lat,
            "cross_channel_int_relation": int_rel,
        },
        "inst7_transfer_entropy_dag": te_dag,
        "inst8_bit_byte_plane_mi": {
            **bp_mi,
            "raw_stride_mi": byte_stride_mi(raw_bytes) if raw_bytes is not None else None,
        },
        "inst9_wrap_jumps": {
            **wraps,
            "exact_mod_period": prof.mod_period,
        },
        "inst10_changepoints_volatility": {
            "change_points": prof.change_points,
            "local_volatility_contrast": vol_contrast,
        },
    }
    return panel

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
    # v0.3 10-Instrument summary fields
    wht_peak_snr: float = 0.0
    best_shift_xor_k: Optional[int] = None
    best_shift_xor_ratio: float = 1.0
    wrap_modulus: Optional[int] = None
    diff_gcd: int = 1
    local_volatility_contrast: float = 1.0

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
                    "wht_snr": p.wht_peak_snr,
                    "xor_sh_k": p.best_shift_xor_k,
                    "wrap_m": p.wrap_modulus,
                    "d_gcd": p.diff_gcd,
                    "vol_c": p.local_volatility_contrast,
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

    wht_info = walsh_hadamard_spectrum(arr, max_pow2=256)
    wrap_info = detect_wrap_jumps(arr)
    gcd_info = detect_diff_gcd_lattice(arr)
    vol_c = local_volatility_contrast(arr)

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
        wht_peak_snr=float(wht_info["wht_peak_snr"]),
        best_shift_xor_k=wht_info["best_shift_xor_k"],
        best_shift_xor_ratio=float(wht_info["best_shift_xor_ratio"]),
        wrap_modulus=wrap_info["wrap_modulus"],
        diff_gcd=int(gcd_info["diff_gcd"]),
        local_volatility_contrast=vol_c,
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
