"""Closed-loop cross-channel Diff-VAR, joint volatility contexts, and motif recurrence."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from kol.asm import Asm, Op, encode_i32
from kol.kollang import compile_kollang
from kol.solvers.classical import DTYPE_FOR_WIDTH
from kol.solvers.cl_common import (
    ClCandidate,
    _fit_lpc_q12_py,
    _fit_ridge_q12,
    _score_cl,
    _strided_windows,
)


def _try_cross_channel_var_and_motif(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int,
    prior_arrays: Sequence[np.ndarray],
    prior_bytes: Sequence[bytes],
    prior_widths: Sequence[int],
    allow_zstd: bool,
) -> list[ClCandidate]:
    """Domain-agnostic Cross-Channel Diff-VAR + Joint Volatility + Unsupervised Motif-Recurrence."""
    n = arr.size
    if n < 128:
        return []
    cands: list[ClCandidate] = []
    dy_full = np.diff(arr.astype(np.float64))

    # --- A. Unsupervised Cross-Channel Diff-VAR (works on ANY coupled multi-sensor stream!) ---
    same_len_priors = [
        (idx, p, prior_widths[idx])
        for idx, p in enumerate(prior_arrays)
        if p.size == n and prior_widths[idx] in (1, 2, 4, 8)
    ]
    if same_len_priors:
        # Rank prior channels purely by |corr(dy, dx)| on a strided probe
        probe_step = max(1, (n - 1) // 8192)
        dy_p = dy_full[::probe_step]
        dy_std = float(np.std(dy_p)) + 1e-9
        ranked: list[tuple[float, int, np.ndarray, int]] = []
        for idx, p_arr, pw in same_len_priors:
            dx_p = np.diff(p_arr.astype(np.float64))[::probe_step]
            dx_std = float(np.std(dx_p)) + 1e-9
            corr = abs(float(np.mean((dy_p - dy_p.mean()) * (dx_p - dx_p.mean()))) / (dy_std * dx_std))
            if corr >= 0.08:
                ranked.append((corr, idx, p_arr, pw))
        ranked.sort(key=lambda t: -t[0])

        if ranked:
            best_corr, p_idx, p_arr, pw = ranked[0]
            read_fn = {1: "ch_u8", 2: "ch_i16", 4: "ch_i32", 8: "ch_i64"}[pw]
            # Fit DC-invariant diff-VAR: dy[t] ~ a1*dy[t-1] + a2*dy[t-2] + a3*dy[t-3] + b0*dx[t] + b1*dx[t-1] + b2*dx[t-2]
            wins_y = _strided_windows(arr.astype(np.float64), max_total=65536, win_len=4096)
            wins_x = _strided_windows(p_arr.astype(np.float64), max_total=65536, win_len=4096)
            X_rows = []
            Y_rows = []
            for wy, wx in zip(wins_y, wins_x):
                if wy.size < 16:
                    continue
                dyw = np.diff(wy)
                dxw = np.diff(wx)
                # Predict dyw[t] for t >= 3 using dyw[t-1..t-3], dxw[t..t-2]
                m = dyw.size
                mat = np.column_stack([
                    dyw[2 : m - 1],
                    dyw[1 : m - 2],
                    dyw[0 : m - 3],
                    dxw[3:m],
                    dxw[2 : m - 1],
                    dxw[1 : m - 2],
                ])
                X_rows.append(mat)
                Y_rows.append(dyw[3:m])
            if X_rows:
                X_all = np.vstack(X_rows)
                Y_all = np.concatenate(Y_rows)
                # Fit BOTH standard ridge and Huber-robust ridge (crucial for spiky heavy-tailed signals!)
                for rob in (True, False):
                    wq = _fit_ridge_q12(X_all, Y_all, robust=rob)
                    if wq is None:
                        continue
                    a1, a2, a3, b0, b1, b2 = wq
                    rtag = "rob" if rob else "l2"
                    # Zero-spill 4-tap joint volatility sum in mem[0..3] (keeps scalar vars <= 10!)
                    for vol_mode in ("buckets", "rice"):
                        ctx_line = "ctx = min(7, bit_len(v))" if vol_mode == "buckets" else "ctx = v"
                        src = f"""
y1 = 0
dy1 = 0
dy2 = 0
x1 = {read_fn}({p_idx}, 0)
dx1 = 0
v = 4
for i in range(N):
    x0 = {read_fn}({p_idx}, i)
    dx0 = x0 - x1
    if i < 4:
        pred = y1
    else:
        acc = 2048 + ({a1}) * dy1 + ({a2}) * dy2 + ({a3}) * mem[4]
        acc += ({b0}) * dx0 + ({b1}) * dx1 + ({b2}) * mem[5]
        pred = y1 + (acc >> 12)
    {ctx_line}
    y0 = step_pred(pred, ctx)
    r = abs(y0 - pred) + (abs(dx0) >> 1)
    v = v - mem[i & 3] + r
    mem[i & 3] = r
    mem[4] = dy2
    dy2 = dy1
    dy1 = y0 - y1
    y1 = y0
    mem[5] = dx1
    dx1 = dx0
    x1 = x0
"""
                        try:
                            bc = compile_kollang(src, elem_width=elem_width)
                            tier = 1 if elem_width <= 2 else 0
                            cand = _score_cl(
                                ch_bytes,
                                ClCandidate(
                                    solver_name=f"cl_cross_var_{rtag}_{vol_mode}",
                                    description=f"CL Cross-Channel Diff-VAR(ch{p_idx}, {rtag}, corr={best_corr:.2f}, {vol_mode})",
                                    elem_width=elem_width,
                                    bytecode=bc,
                                    layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                                    compute_tier=tier,
                                ),
                                prior_bytes=prior_bytes,
                                allow_zstd=allow_zstd,
                            )
                            cands.append(cand)
                        except Exception:
                            pass

    # --- B. Domain-Agnostic Causal Motif-Recurrence Synthesizer (Zero Hardcoded Domain Constants!) ---
    # Detects spiky recurring transients via MAD transient-kurtosis ratio, infers burst width W
    # from |dy| autocorrelation decay, and infers refractory gap R from 5th percentile of inter-peak gaps!
    probe_n = min(n, 65536)
    dy_pr = np.diff(arr[:probe_n].astype(np.float64))
    abs_dy = np.abs(dy_pr)
    mad = max(1.0, float(np.median(abs_dy)))
    p995 = float(np.percentile(abs_dy, 99.5))
    tail_ratio = p995 / mad

    if tail_ratio >= 6.0 and probe_n >= 512:
        # Choose dominant transient polarity purely from data (positive vs negative extreme tail)
        pos_q = float(np.percentile(dy_pr, 99.7))
        neg_q = float(-np.percentile(dy_pr, 0.3))
        neg_polarity = neg_q > pos_q * 1.15
        sig_d = -dy_pr if neg_polarity else dy_pr

        # Unsupervised threshold: geometric midpoint between quiet MAD and extreme P99.7
        thresh = int(max(4, round(min(0.45 * max(pos_q, neg_q), 8.0 * mad))))
        # Find transient peak onset indices with temporary min spacing of 8 samples
        raw_hits = np.flatnonzero(sig_d > thresh)
        if raw_hits.size >= 8:
            # Group consecutive hits into events to estimate burst duration W and min inter-event gap R
            gaps = np.diff(raw_hits)
            # An inter-event gap is a gap > 16 samples (or > median of gaps > 4)
            big_gaps = gaps[gaps > 12]
            if big_gaps.size >= 5:
                # Refractory R = 5th percentile of inter-event gaps (bounded below)
                R = int(max(24, min(2048, int(np.percentile(big_gaps, 5) * 0.7))))
                # Extract clean event starts separated by >= R
                starts = [int(raw_hits[0])]
                for h in raw_hits[1:]:
                    if int(h) - starts[-1] >= R:
                        starts.append(int(h))
                if len(starts) >= 6:
                    # Estimate burst active duration W from average |dy| decay after event starts
                    max_w = min(96, R - 4)
                    if max_w >= 16:
                        prof = np.zeros(max_w, dtype=np.float64)
                        cnt = 0
                        for st in starts[:256]:
                            if st + max_w < abs_dy.size:
                                prof += abs_dy[st : st + max_w]
                                cnt += 1
                        if cnt >= 4:
                            prof /= cnt
                            # Burst ends when average |dy| settles near 1.8 * MAD
                            active_bins = np.flatnonzero(prof > 1.8 * mad)
                            W = int(max(16, min(64, int(active_bins[-1]) + 4 if active_bins.size > 0 else 32)))
                            # Fit Huber-robust DC-invariant AR(2) on baseline (avoids QRS spike ringing!)
                            ar_c = _fit_lpc_q12_py(arr, 2, diff_mode=True, robust=True)
                            if ar_c is None:
                                ar_c = [4096, 0]
                            c0, c1 = ar_c[0], ar_c[1]
                            trig_cond = f"(y0 - y1) < {-thresh}" if neg_polarity else f"(y0 - y1) > {thresh}"
                            # Zero-spill causal EMA motif template in mem[4..4+W-1] + 4-tap volatility sum in mem[0..3]!
                            src_motif = f"""
y1 = 0
y2 = 0
v = 4
pos = {W}
cool = 0
for i in range(N):
    if i < 2:
        ar = y1
    else:
        ar = (2048 + ({c0}) * y1 + ({c1}) * y2) >> 12
    t_off = mem[4 + pos] if pos < {W} else 0
    pred = ar + t_off
    ctx = min(7, bit_len(v))
    y0 = step_pred(pred, ctx)
    r = abs(y0 - pred)
    v = v - mem[i & 3] + r
    mem[i & 3] = r
    if pos < {W}:
        mem[4 + pos] = t_off + ((y0 - ar - t_off) >> 3)
        pos += 1
    else:
        if cool > 0:
            cool -= 1
        elif {trig_cond}:
            pos = 0
            cool = {R}
    y2 = y1
    y1 = y0
"""
                            try:
                                bc_m = compile_kollang(src_motif, elem_width=elem_width)
                                tier = 1 if elem_width <= 2 else 0
                                cand_m = _score_cl(
                                    ch_bytes,
                                    ClCandidate(
                                        solver_name="cl_causal_motif_ar2",
                                        description=f"CL Unsupervised Motif-Recurrence (W={W}, R={R}, thr={thresh}) + RobAR2",
                                        elem_width=elem_width,
                                        bytecode=bc_m,
                                        layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                                        compute_tier=tier,
                                    ),
                                    prior_bytes=prior_bytes,
                                    allow_zstd=allow_zstd,
                                )
                                cands.append(cand_m)
                            except Exception:
                                pass
    return cands
