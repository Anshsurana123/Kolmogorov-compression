"""Shared closed-loop solver types, Rust worker scoring helper, and Q12 linear fitters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from kol.bridge import eval_channel_bytes
from kol.solvers.classical import DTYPE_FOR_WIDTH, SolverCandidate


@dataclass
class ClCandidate(SolverCandidate):
    layer: str = "L3_AUTONOMOUS_CL_SYNTHESIS"
    compute_tier: int = 0
    scratch_words: int = 4096
    latent_bytes: bytes = b""


def _score_cl(
    ch_bytes: bytes,
    cand: ClCandidate,
    prior_bytes: Sequence[bytes] = (),
    allow_v2: bool = True,
    allow_zstd: bool = False,
) -> ClCandidate:
    cand.eval_stats = eval_channel_bytes(
        ch_bytes,
        cand.elem_width,
        cand.bytecode,
        prior_bytes,
        allow_v2=allow_v2,
        allow_zstd=allow_zstd,
        compute_tier=cand.compute_tier,
        scratch_words=cand.scratch_words,
        latent_bytes=cand.latent_bytes,
    )
    return cand


def _strided_windows(arr: np.ndarray, max_total: int = 65536, win_len: int = 4096) -> list[np.ndarray]:
    n = arr.size
    if n <= max_total:
        return [arr]
    n_win = max(1, max_total // win_len)
    if n <= win_len or n_win <= 1:
        return [arr[:max_total]]
    span = n - win_len
    return [arr[(w * span) // (n_win - 1) : (w * span) // (n_win - 1) + win_len] for w in range(n_win)]


# ==================== 1. L2 CORE CLOSED-LOOP DSP (REPLACES DELETED RUST 0x05 / 0x06) ====================


def _fit_lpc_q12_py(
    vals: np.ndarray, order: int, diff_mode: bool = False, robust: bool = False
) -> Optional[list[int]]:
    """Stabilized Levinson-Durbin Q12 AR(p) over strided windows (regular, DC-invariant diff-LPC, or Huber-robust)."""
    n = vals.size
    if n <= order + 12 or order < 1 or order > 8:
        return None
    sub_ord = order - 1 if diff_mode else order
    if sub_ord == 0:
        return [4096]
    r = np.zeros(sub_ord + 1, dtype=np.float64)
    for w in _strided_windows(vals.astype(np.float64)):
        s = np.diff(w) if diff_mode else w
        if s.size <= sub_ord + 2:
            continue
        if robust:
            med = float(np.median(s))
            mad = max(1.0, float(np.median(np.abs(s - med))))
            s = np.clip(s - med, -5.0 * mad, 5.0 * mad) + med
        for lag in range(sub_ord + 1):
            r[lag] += float(np.dot(s[lag:], s[: s.size - lag]))
    if r[0] <= 1e-6:
        return None
    r[0] *= 1.00001
    a = np.zeros(sub_ord + 1, dtype=np.float64)
    e = r[0]
    for k in range(1, sub_ord + 1):
        acc = r[k]
        for j in range(1, k):
            acc -= a[j] * r[k - j]
        if abs(e) < 1e-12:
            break
        ki = max(-0.99, min(0.99, acc / e))
        a_new = a.copy()
        a_new[k] = ki
        for j in range(1, k):
            a_new[j] = a[j] - ki * a[k - j]
        a = a_new
        e *= 1.0 - ki * ki
        if e <= 1e-12:
            break
    qb = [int(max(-32768, min(32767, round(a[j] * 4096.0)))) for j in range(1, sub_ord + 1)]
    if not diff_mode:
        return qb
    # Fold (1 - B) so sum(q) == 4096 identically (DC-invariant!)
    q = [4096 + qb[0]]
    for k in range(1, order - 1):
        q.append(qb[k] - qb[k - 1])
    q.append(-qb[order - 2])
    if any(abs(c) > 32767 for c in q):
        return None
    return q




def _fit_ridge_q12(X: np.ndarray, y: np.ndarray, ridge: float = 1e-4, robust: bool = False) -> Optional[list[int]]:
    if X.shape[0] < X.shape[1] + 16:
        return None
    if robust:
        # 2-pass IRLS Huber weighting so 5% spikes don't hijack 95% baseline coefficients!
        mad = max(1.0, float(np.median(np.abs(y - np.median(y)))))
        w_row = 1.0 / np.sqrt(1.0 + (y / (3.0 * mad)) ** 2)
        Xw = X * w_row[:, None]
        yw = y * w_row
    else:
        Xw, yw = X, y
    xtx = Xw.T @ Xw
    diag_scale = float(np.mean(np.diag(xtx))) + 1e-9
    xtx[np.diag_indices_from(xtx)] += ridge * diag_scale
    xty = Xw.T @ yw
    try:
        w = np.linalg.solve(xtx, xty)
    except np.linalg.LinAlgError:
        return None
    if not np.all(np.isfinite(w)):
        return None
    wq = [int(round(v * 4096.0)) for v in w]
    if any(abs(v) > 65535 for v in wq):
        return None
    return wq
