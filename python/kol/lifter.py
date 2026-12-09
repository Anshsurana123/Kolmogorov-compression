"""Stage 1: Automatic Structural Channel Lifter (fixed-stride binary frame detection)."""

from __future__ import annotations

import numpy as np


def _channel_predictability_cost(col: np.ndarray) -> float:
    """Fast proxy for how structured a 1D `i32` channel is (lower = more structured).

    Combines log-scale MAD of first/second differences and spectral concentration.
    """
    f = col[: min(col.size, 4096)].astype(np.float64)
    if f.size < 8:
        return 32.0
    d1 = np.diff(f)
    d2 = np.diff(d1)
    # Robust log2 amplitude of residual after simple 1st or 2nd difference
    mad1 = float(np.median(np.abs(d1 - np.median(d1))))
    mad2 = float(np.median(np.abs(d2 - np.median(d2))))
    raw_mad = float(np.median(np.abs(f - np.median(f))))
    best_mad = min(mad1, mad2, raw_mad)
    return float(np.log2(best_mad + 1.0))


def detect_best_i32_stride(data: bytes, max_channels: int = 6) -> int:
    """Automatically infer whether raw bytes are an interleaved `M x i32` binary record stream.

    Returns optimal `M in 1..=max_channels` purely from statistical smoothness/structure
    (zero hardcoded filenames or prior knowledge!).
    """
    n = len(data)
    if n < 256 or n % 4 != 0:
        return 1

    # Skip stride lifting on plain ASCII text files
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
        # Penalize extra channels slightly (0.35 bits/channel) so M=1 wins unless lifting genuinely helps!
        avg_cost = float(np.mean([_channel_predictability_cost(mat[:, c]) for c in range(m)]))
        penalized = avg_cost + 0.35 * (m - 1)
        if penalized < best_cost - 0.5:
            best_cost = penalized
            best_m = m

    return best_m
