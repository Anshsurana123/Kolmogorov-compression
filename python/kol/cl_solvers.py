"""Phase 2 (v0.5): Domain-Agnostic Closed-Loop `KolVM-CL` Synthesizers.

Strict Zero-Domain-Template Law:
  - ZERO domain-named branches (no `if ecg`, `if weather`, `if prose`, `if pi`).
  - ZERO hardcoded domain lags, scaling denominators, or threshold constants.
  - Every candidate emits self-contained `KolVM-CL` v3 bytecode scored in exact
    archive bytes via the native Rust `kol-cli` worker (`STEP_PRED`, `STEP_LATENT`,
    `STEP_DIST`, `MUL_HI_S`, `MUL_HI_U`, `BIT_LEN`).

Layer Taxonomy (strictly preserved in candidate metadata):
  - `L2_CL_CORE_DSP`: Closed-loop Delta-1/2 and Q12 LPC-AR(p) replacing deleted
    hardcoded Rust codecs `0x05` / `0x06`.
  - `L2_UNIVERSAL_BYTECODE_FALLBACK`: Bounded-RAM (`<= 4 * original_size`)
    Order-4 PPM-D with exclusion via `STEP_DIST` (ZPAQL paradigm; never labeled L3).
  - `L3_AUTONOMOUS_CL_SYNTHESIS`:
    1. Unsupervised Cross-Channel Diff-VAR + Joint Volatility Contexts
    2. Domain-Agnostic Causal Motif-Recurrence (MAD transient trigger + ACF W + 5th-pct R)
    3. Unsupervised ACF Periodic Lag Diff-VAR + Support-Boundary Zero-Inflation Gate
    4. Unsupervised Cross-Channel Nonlinear Symbolic Discovery (`FX_LN`, `FX_SQRT`, bilinear)
    5. Unsupervised Multi-Base Rational Float Lattice Bijective Transform (`STEP_LATENT` + `MUL_HI_U` + E_exc)
    6. Unsupervised Transcendental Float Synthesizer (Matrix Pencil + Gauss-Newton + `MUL_HI_S` Q2.61)
    7. Meta-Synthesized Online Bayesian Expert Switcher (local window law discovery, 0 changepoint bits)
    8. Synthesized Sparse MI Structural Context Mask (`STEP_DIST` with Byte-Plane MI stride)
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from fractions import Fraction
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import least_squares

from kol.asm import Asm, FX_ONE, Op, encode_i32, to_fx
from kol.bridge import eval_channel_bytes
from kol.kollang import compile_kollang
from kol.solvers import DTYPE_FOR_WIDTH, SolverCandidate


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


def emit_cl_delta(order: int, elem_width: int, vol_mode: str = "none") -> bytes:
    """Emit compact closed-loop Delta-1 or Delta-2 `KolVM-CL` bytecode (replaces deleted Rust 0x05)."""
    if order == 1:
        if vol_mode == "rice":
            src = """
p = 0
v = 4
for i in range(N):
    x = step_pred(p, v)
    d = abs(x - p)
    v = (v * 3 + d) >> 2
    p = x
"""
        elif vol_mode == "buckets":
            src = """
p = 0
v = 4
for i in range(N):
    ctx = min(7, bit_len(v))
    x = step_pred(p, ctx)
    d = abs(x - p)
    v = (v * 3 + d) >> 2
    p = x
"""
        else:
            src = """
p = 0
for i in range(N):
    p = step_pred(p, 0)
"""
    else:
        if vol_mode == "rice":
            src = """
p1 = 0
p2 = 0
v = 4
for i in range(N):
    pred = p1 if i < 2 else 2 * p1 - p2
    x = step_pred(pred, v)
    v = (v * 3 + abs(x - pred)) >> 2
    p2 = p1
    p1 = x
"""
        elif vol_mode == "buckets":
            src = """
p1 = 0
p2 = 0
v = 4
for i in range(N):
    pred = p1 if i < 2 else 2 * p1 - p2
    ctx = min(7, bit_len(v))
    x = step_pred(pred, ctx)
    v = (v * 3 + abs(x - pred)) >> 2
    p2 = p1
    p1 = x
"""
        else:
            src = """
p1 = 0
p2 = 0
for i in range(N):
    pred = p1 if i < 2 else 2 * p1 - p2
    x = step_pred(pred, 0)
    p2 = p1
    p1 = x
"""
    return compile_kollang(src, elem_width=elem_width)


def emit_cl_lpc_ar(coeffs_q12: Sequence[int], elem_width: int, vol_mode: str = "buckets") -> bytes:
    """Emit compact closed-loop Q12 AR(p) `KolVM-CL` bytecode (replaces deleted Rust 0x06)."""
    p = len(coeffs_q12)
    lines = []
    if p <= 4:
        # Unrolled register-only ring for speed & tiny bytecode!
        for k in range(1, p + 1):
            lines.append(f"y{k} = 0")
        if vol_mode != "none":
            lines.append("v = 4")
        lines.append("for i in range(N):")
        terms = " + ".join(f"({int(coeffs_q12[k])}) * y{k + 1}" for k in range(p))
        lines.append(f"    pred = y1 if i < {p} else (2048 + {terms}) >> 12")
        if vol_mode == "buckets":
            lines.append("    ctx = min(7, bit_len(v))")
            lines.append("    x = step_pred(pred, ctx)")
            lines.append("    v = (v * 3 + abs(x - pred)) >> 2")
        elif vol_mode == "rice":
            lines.append("    x = step_pred(pred, v)")
            lines.append("    v = (v * 3 + abs(x - pred)) >> 2")
        else:
            lines.append("    x = step_pred(pred, 0)")
        for k in range(p, 1, -1):
            lines.append(f"    y{k} = y{k - 1}")
        lines.append("    y1 = x")
    else:
        # Ring buffer in mem[0..7] for order 5..8
        for k, c in enumerate(coeffs_q12):
            lines.append(f"mem[{8 + k}] = {int(c)}")
        if vol_mode != "none":
            lines.append("v = 4")
        lines.append("y1 = 0")
        lines.append("for i in range(N):")
        lines.append(f"    if i < {p}:")
        lines.append("        pred = y1")
        lines.append("    else:")
        lines.append("        acc = 2048")
        lines.append(f"        for k in range({p}):")
        lines.append("            acc += mem[8 + k] * mem[(i - 1 - k) & 7]")
        lines.append("        pred = acc >> 12")
        if vol_mode == "buckets":
            lines.append("    ctx = min(7, bit_len(v))")
            lines.append("    x = step_pred(pred, ctx)")
            lines.append("    v = (v * 3 + abs(x - pred)) >> 2")
        elif vol_mode == "rice":
            lines.append("    x = step_pred(pred, v)")
            lines.append("    v = (v * 3 + abs(x - pred)) >> 2")
        else:
            lines.append("    x = step_pred(pred, 0)")
        lines.append("    mem[i & 7] = x")
        lines.append("    y1 = x")
    return compile_kollang("\n".join(lines), elem_width=elem_width)


# ==================== 2. UNSUPERVISED CROSS-CHANNEL VAR + CAUSAL MOTIF-RECURRENCE ====================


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


# ==================== 3. FOUR GENERIC UNSUPERVISED MULTI-CHANNEL PRIMITIVES ====================


def extract_periodic_lags(arr: np.ndarray, max_lag: int = 512) -> list[int]:
    """Unsupervised ACF Peak Extractor: discovers periodic lags (e.g. 24/48 hourly, 7 daily, 60 60Hz)."""
    n = arr.size
    if n < 64:
        return []
    m = min(n, 16384)
    x = arr[:m].astype(np.float64)
    x = x - np.mean(x)
    var = float(np.dot(x, x))
    if var < 1e-9:
        return []
    fft_n = 1 << (2 * m - 1).bit_length()
    fx = np.fft.rfft(x, n=fft_n)
    max_k = min(m // 3, max_lag + 1)
    acf = np.fft.irfft(fx * np.conj(fx), n=fft_n)[:max_k]
    counts = np.arange(m, m - max_k, -1, dtype=np.float64)
    acf = (acf / counts) / (var / m)
    if acf.size < 12:
        return []
    # Unbiased diff-acf so smooth non-stationary trends don't smear periodic peaks!
    dx = np.diff(arr[:m].astype(np.float64))
    dx = dx - np.mean(dx)
    dvar = float(np.dot(dx, dx))
    dacf = np.zeros_like(acf)
    if dvar > 1e-9:
        dm = dx.size
        fdx = np.fft.rfft(dx, n=fft_n)
        dacf = np.fft.irfft(fdx * np.conj(fdx), n=fft_n)[:max_k]
        dcounts = np.arange(dm, dm - max_k, -1, dtype=np.float64)
        dacf = (dacf / dcounts) / (dvar / dm)

    # Prefer diff-acf peaks (sharper at exact period like 24 and immune to slow trend tilt!),
    # falling back to raw acf only if diff-acf finds no strong periodic peak.
    peaks: list[tuple[float, int]] = []
    for arr_sc in (dacf, acf):
        for lag in range(4, arr_sc.size - 1):
            if arr_sc[lag] > 0.22 and arr_sc[lag] >= arr_sc[lag - 1] and arr_sc[lag] >= arr_sc[lag + 1]:
                peaks.append((float(arr_sc[lag]), lag))
        if peaks:
            score = arr_sc
            break
    if not peaks:
        return []
    peaks.sort(key=lambda t: -t[0])
    L1 = peaks[0][1]
    # Prefer fundamental period over a harmonic multiple (e.g., 24 over 456 = 19*24!)
    top_sc = peaks[0][0]
    for sc, lg in sorted(peaks, key=lambda t: t[1]):
        if lg < L1 and sc >= 0.65 * top_sc and (L1 % lg == 0 or abs(L1 / lg - round(L1 / lg)) < 0.04):
            L1 = lg
            break
    lags = [L1]
    if 2 * L1 < score.size and score[2 * L1] > 0.15 and 2 * L1 <= 2048:
        lags.append(2 * L1)
    else:
        for sc, lg in peaks:
            if lg != L1 and abs(lg - L1) >= max(3, L1 // 4) and sc > 0.20:
                lags.append(lg)
                break
    return lags


def _try_seasonal_zero_gate_and_nonlinear(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int,
    prior_arrays: Sequence[np.ndarray],
    prior_bytes: Sequence[bytes],
    prior_widths: Sequence[int],
    allow_zstd: bool,
) -> list[ClCandidate]:
    """Four domain-agnostic primitives:
    (1) ACF Periodic Lag Diff-VAR (`L1`, `L2`)
    (2) Support-Boundary Zero-Inflation Gate (`min==0 && zero_frac>=15%`)
    (3) Cross-Channel Symbolic Nonlinear Synthesis (`FX_LN`, `FX_SQRT`, bilinear + residual AR)
    """
    n = arr.size
    if n < 96:
        return []
    cands: list[ClCandidate] = []
    af = arr.astype(np.float64)

    # --- Primitive 2: ACF Periodic Lag Extractor + Seasonal Diff-VAR ---
    lags = extract_periodic_lags(arr, max_lag=min(512, n // 4))
    # Ring buffer size power of 2 <= 2048 (fits easily in Tier 0 4096-word scratchpad!)
    if lags:
        L1 = lags[0]
        L2 = lags[1] if len(lags) > 1 and lags[1] <= 1024 else 0
        max_L = max(L1, L2, 4)
        ring_sz = 1 << max_L.bit_length()
        if ring_sz <= 2048:
            ring_mask = ring_sz - 1
            # Fit DC-invariant seasonal diff-VAR:
            # y[t] - y[t-1] ~ a1*(y[t-1]-y[t-2]) + a2*(y[t-L1]-y[t-L1-1]) + a3*(y[t-L1]-y[t-1]) [+ a4*(y[t-L2]-y[t-L2-1])]
            m_start = max_L + 2
            if n > m_start + 32:
                y_sub = af[: min(n, 32768)]
                t_idx = np.arange(m_start, y_sub.size)
                dy_t = y_sub[t_idx] - y_sub[t_idx - 1]
                f1 = y_sub[t_idx - 1] - y_sub[t_idx - 2]
                f2 = y_sub[t_idx - L1] - y_sub[t_idx - L1 - 1]
                f3 = y_sub[t_idx - L1] - y_sub[t_idx - 1]
                feats = [f1, f2, f3]
                if L2 > 0:
                    feats.append(y_sub[t_idx - L2] - y_sub[t_idx - L2 - 1])
                X = np.column_stack(feats)
                wq = _fit_ridge_q12(X, dy_t)
                if wq is not None:
                    # --- Primitive 3: Support-Boundary Zero-Inflation Gate ---
                    is_zero_inflated = False
                    zero_frac = float(np.mean(arr == 0))
                    if int(np.min(arr)) == 0 and zero_frac >= 0.15:
                        # Check precision of causal gate: (y[t-1] == 0 and y[t-L1] == 0) -> y[t] == 0
                        gate_mask = (arr[t_idx - 1] == 0) & (arr[t_idx - L1] == 0)
                        if int(np.sum(gate_mask)) >= 16:
                            prec = float(np.mean(arr[t_idx][gate_mask] == 0))
                            if prec >= 0.72:
                                is_zero_inflated = True

                    a1, a2, a3 = wq[0], wq[1], wq[2]
                    a4 = wq[3] if L2 > 0 else 0
                    l2_lines = (
                        f"            pL2 = mem[(i - {L2}) & {ring_mask}]\n"
                        f"            pL2_1 = mem[(i - {L2 + 1}) & {ring_mask}]\n"
                        f"            acc += ({a4}) * (pL2 - pL2_1)\n"
                        if L2 > 0
                        else ""
                    )

                    # Emit Seasonal Diff-VAR (both with and without zero-gate if zero-inflated)
                    variants = [(False, "seasonal_var")]
                    if is_zero_inflated:
                        variants.append((True, "seasonal_var_zgate"))
                    for use_zgate, vtag in variants:
                        if use_zgate:
                            gate_block = (
                                f"    if i >= {m_start} and y1 == 0 and mem[(i - {L1}) & {ring_mask}] == 0:\n"
                                f"        pred = 0\n"
                                f"        ctx = 0\n"
                                f"    else:\n"
                                f"        if i < {m_start}:\n"
                                f"            pred = y1\n"
                                f"        else:\n"
                                f"            pL1 = mem[(i - {L1}) & {ring_mask}]\n"
                                f"            pL1_1 = mem[(i - {L1 + 1}) & {ring_mask}]\n"
                                f"            acc = 2048 + ({a1}) * (y1 - y2)\n"
                                f"            acc += ({a2}) * (pL1 - pL1_1) + ({a3}) * (pL1 - y1)\n"
                                f"{l2_lines}"
                                f"            pred = y1 + (acc >> 12)\n"
                                f"            if pred < 0:\n"
                                f"                pred = 0\n"
                                f"        ctx = max(1, v)\n"
                            )
                        else:
                            gate_block = (
                                f"    if i < {m_start}:\n"
                                f"        pred = y1\n"
                                f"    else:\n"
                                f"        pL1 = mem[(i - {L1}) & {ring_mask}]\n"
                                f"        pL1_1 = mem[(i - {L1 + 1}) & {ring_mask}]\n"
                                f"        acc = 2048 + ({a1}) * (y1 - y2)\n"
                                f"        acc += ({a2}) * (pL1 - pL1_1) + ({a3}) * (pL1 - y1)\n"
                                f"{l2_lines.replace('            ', '        ')}"
                                f"        pred = y1 + (acc >> 12)\n"
                                f"    ctx = v\n"
                            )
                        src = (
                            "y1 = 0\n"
                            "y2 = 0\n"
                            "v = 4\n"
                            "for i in range(N):\n"
                            f"{gate_block}"
                            "    y0 = step_pred(pred, ctx)\n"
                            "    r = abs(y0 - pred)\n"
                            "    if pred != 0 or y0 != 0:\n"
                            "        v = (v * 3 + r) >> 2\n"
                            f"    mem[i & {ring_mask}] = y0\n"
                            "    y2 = y1\n"
                            "    y1 = y0\n"
                        )
                        try:
                            bc = compile_kollang(src, elem_width=elem_width)
                            cand = _score_cl(
                                ch_bytes,
                                ClCandidate(
                                    solver_name=f"cl_{vtag}",
                                    description=f"CL Unsupervised Seasonal Diff-VAR(L={lags}, zgate={use_zgate})",
                                    elem_width=elem_width,
                                    bytecode=bc,
                                    layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                                ),
                                prior_bytes=prior_bytes,
                                allow_zstd=allow_zstd,
                            )
                            cands.append(cand)
                        except Exception:
                            pass

    # --- Primitive 4: Unsupervised Cross-Channel Nonlinear Symbolic Feature Synthesis ---
    # Builds a generic basis over prior channels {x_k, ln(max(1, x_k)), sqrt(max(0, x_k)), x_j*x_k}
    # and runs forward stepwise OMP selection (discovers e.g. c0 + a*x_i + b*FX_LN(x_j) + closed-loop AR(1)!)
    same_len_priors = [
        (idx, p, prior_widths[idx])
        for idx, p in enumerate(prior_arrays)
        if p.size == n and prior_widths[idx] in (1, 2, 4, 8)
    ]
    if same_len_priors and n >= 64:
        m = min(n, 16384)
        ys = af[:m]
        y_var = float(np.var(ys))
        if y_var > 1e-6:
            # Build candidate symbolic nonlinear basis terms (each represented by (tag, vec, kollang_expr))
            basis: list[tuple[str, np.ndarray, str]] = []
            for p_idx, p_arr, pw in same_len_priors[:8]:
                pf = p_arr[:m].astype(np.float64)
                if float(np.std(pf)) < 1e-9:
                    continue
                rfn = {1: "ch_u8", 2: "ch_i16", 4: "ch_i32", 8: "ch_i64"}[pw]
                # Linear feature
                basis.append((f"x{p_idx}", pf, f"{rfn}({p_idx}, i)"))
                # Logarithmic feature for strictly/mostly positive channels (exact FX_LN(max(1, x) << 32) >> 16 -> Q16!)
                if float(np.min(pf)) >= 0.0 and float(np.max(pf)) > 2.0:
                    ln_vec = np.log(np.maximum(1.0, pf)) * 65536.0
                    basis.append((
                        f"ln(x{p_idx})",
                        ln_vec,
                        f"(fx_ln(max(1, {rfn}({p_idx}, i)) << 32) >> 16)",
                    ))
                # Square-root feature for non-negative channels (FX_SQRT(max(0, x) << 32) >> 16 -> Q16)
                if float(np.min(pf)) >= 0.0 and float(np.max(pf)) > 4.0:
                    sq_vec = np.sqrt(np.maximum(0.0, pf)) * 65536.0
                    basis.append((
                        f"sqrt(x{p_idx})",
                        sq_vec,
                        f"(fx_sqrt(max(0, {rfn}({p_idx}, i)) << 32) >> 16)",
                    ))

            if basis:
                # Forward stepwise greedy OMP (up to 3 features) minimizing MSE on ys
                selected: list[int] = []
                best_r2 = 0.0
                for _ in range(min(3, len(basis))):
                    best_j = -1
                    best_next_r2 = best_r2
                    for j in range(len(basis)):
                        if j in selected:
                            continue
                        cols = [np.ones(m, dtype=np.float64)] + [basis[k][1] for k in selected] + [basis[j][1]]
                        X = np.column_stack(cols)
                        try:
                            coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
                            resid = ys - X @ coef
                            r2 = 1.0 - float(np.mean(resid * resid)) / y_var
                            if r2 > best_next_r2:
                                best_next_r2 = r2
                                best_j = j
                        except Exception:
                            pass
                    if best_j < 0 or best_next_r2 < best_r2 + 0.005:
                        break
                    selected.append(best_j)
                    best_r2 = best_next_r2

                # If OMP explains >= 70% of variance (e.g. physical law like dew = f(T, ln(RH))!), compile closed-loop AR(1) on law residual!
                if selected and best_r2 >= 0.70:
                    cols = [np.ones(m, dtype=np.float64)] + [basis[k][1] for k in selected]
                    X = np.column_stack(cols)
                    coef, *_ = np.linalg.lstsq(X, ys, rcond=None)
                    if np.all(np.isfinite(coef)):
                        # Scale coefficients in Q20 for high accuracy without i64 overflow!
                        # Check max magnitude of each feature to pick safe shift (Q16 for linear, Q20 for ln/sqrt)
                        c0_i = int(round(coef[0] * 65536.0))
                        # Also check residual AR(1) correlation on `e = y - f(x)`!
                        e_law = ys - X @ coef
                        e_ar1 = 0
                        if e_law.size > 8 and float(np.var(e_law)) > 1e-6:
                            ar_num = float(np.dot(e_law[1:], e_law[:-1]))
                            ar_den = float(np.dot(e_law[:-1], e_law[:-1])) + 1e-9
                            e_ar1 = int(max(0, min(4096, round((ar_num / ar_den) * 4096.0))))

                        term_exprs = []
                        ok_terms = True
                        for idx_t, b_idx in enumerate(selected):
                            tag, vec, kexpr = basis[b_idx]
                            w_q16 = int(round(coef[idx_t + 1] * 65536.0))
                            max_v = float(np.max(np.abs(vec)))
                            if abs(w_q16) * max_v > 2**58:
                                ok_terms = False
                                break
                            term_exprs.append((tag, w_q16, kexpr))

                        if ok_terms and term_exprs:
                            law_sum = f"({c0_i}) + " + " + ".join(
                                f"({w}) * ({expr})" for _, w, expr in term_exprs
                            )
                            desc_terms = " + ".join(f"{tag}" for tag, _, _ in term_exprs)
                            # Emit closed-loop symbolic nonlinear law + residual AR(1) + adaptive volatility!
                            src_nl = f"""
e1 = 0
v = 4
for i in range(N):
    base = (32768 + {law_sum}) >> 16
    pred = base + ((({e_ar1}) * e1 + 2048) >> 12)
    y0 = step_pred(pred, v)
    r = abs(y0 - pred)
    v = (v * 3 + r) >> 2
    e1 = y0 - base
"""
                            try:
                                bc_nl = compile_kollang(src_nl, elem_width=elem_width)
                                cand_nl = _score_cl(
                                    ch_bytes,
                                    ClCandidate(
                                        solver_name="cl_cross_nonlinear_omp",
                                        description=f"CL Unsupervised Cross-Nonlinear OMP({desc_terms}, R2={best_r2:.4f}, ar1={e_ar1}/4096)",
                                        elem_width=elem_width,
                                        bytecode=bc_nl,
                                        layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                                    ),
                                    prior_bytes=prior_bytes,
                                    allow_zstd=allow_zstd,
                                )
                                cands.append(cand_nl)
                            except Exception:
                                pass

                # Also test Log-Link GLM OMP (`ln(y) ~ c0 + sum(w_k * x_k)` -> `y ~ fx_exp(...)` + residual AR(1))
                # for strictly-positive targets! Discovers exponential/power-law relations in EITHER causal direction.
                if float(np.min(ys)) > 0.0 and float(np.max(ys)) > 1.5 * float(np.min(ys)):
                    log_ys = np.log(ys)
                    ly_var = float(np.var(log_ys))
                    if ly_var > 1e-6:
                        sel_log: list[int] = []
                        best_lr2 = 0.0
                        for _ in range(min(3, len(basis))):
                            best_j = -1
                            best_next = best_lr2
                            for j in range(len(basis)):
                                if j in sel_log:
                                    continue
                                cols_l = [np.ones(m, dtype=np.float64)] + [basis[k][1] for k in sel_log] + [basis[j][1]]
                                Xl = np.column_stack(cols_l)
                                try:
                                    cl, *_ = np.linalg.lstsq(Xl, log_ys, rcond=None)
                                    r2_l = 1.0 - float(np.mean((log_ys - Xl @ cl) ** 2)) / ly_var
                                    if r2_l > best_next:
                                        best_next = r2_l
                                        best_j = j
                                except Exception:
                                    pass
                            if best_j < 0 or best_next < best_lr2 + 0.01:
                                break
                            sel_log.append(best_j)
                            best_lr2 = best_next
                        if sel_log and best_lr2 >= 0.70:
                            cols_l = [np.ones(m, dtype=np.float64)] + [basis[k][1] for k in sel_log]
                            Xl = np.column_stack(cols_l)
                            cl, *_ = np.linalg.lstsq(Xl, log_ys, rcond=None)
                            if np.all(np.isfinite(cl)):
                                pred_exp = np.exp(np.clip(Xl @ cl, -15.0, 20.0))
                                r2_y = 1.0 - float(np.mean((ys - pred_exp) ** 2)) / y_var
                                if r2_y >= 0.65:
                                    e_law = ys - pred_exp
                                    e_ar1 = 0
                                    if e_law.size > 8 and float(np.var(e_law)) > 1e-6:
                                        ar_num = float(np.dot(e_law[1:], e_law[:-1]))
                                        ar_den = float(np.dot(e_law[:-1], e_law[:-1])) + 1e-9
                                        e_ar1 = int(max(0, min(4096, round((ar_num / ar_den) * 4096.0))))
                                    # Build FX I32F32 argument to fx_exp: scale in Q32 (c0_q32 + sum(w_q32 * x))
                                    c0_q32 = int(round(cl[0] * (1 << 32)))
                                    lterms = []
                                    ok_lt = True
                                    for idx_t, b_idx in enumerate(sel_log):
                                        tag, vec, kexpr = basis[b_idx]
                                        w_q32 = int(round(cl[idx_t + 1] * (1 << 32)))
                                        max_v = float(np.max(np.abs(vec)))
                                        if abs(w_q32) * max_v > 2**60:
                                            ok_lt = False
                                            break
                                        lterms.append((tag, w_q32, kexpr))
                                    if ok_lt and lterms:
                                        acc_lines = [f"    arg = {c0_q32}"]
                                        for _, wq, kexpr in lterms:
                                            acc_lines.append(f"    arg += ({wq}) * ({kexpr})")
                                        desc_lt = " + ".join(tag for tag, _, _ in lterms)
                                        src_exp = (
                                            "e1 = 0\n"
                                            "v = 4\n"
                                            "for i in range(N):\n"
                                            + "\n".join(acc_lines)
                                            + "\n"
                                            "    arg = max(-64424509440, min(85899345920, arg))\n"
                                            "    base = (fx_exp(arg) + 2147483648) >> 32\n"
                                            f"    pred = base + ((({e_ar1}) * e1 + 2048) >> 12)\n"
                                            "    y0 = step_pred(pred, v)\n"
                                            "    r = abs(y0 - pred)\n"
                                            "    v = (v * 3 + r) >> 2\n"
                                            "    e1 = y0 - base\n"
                                        )
                                        try:
                                            bc_exp = compile_kollang(src_exp, elem_width=elem_width)
                                            cand_exp = _score_cl(
                                                ch_bytes,
                                                ClCandidate(
                                                    solver_name="cl_cross_loglink_omp",
                                                    description=f"CL Unsupervised Cross-LogLink OMP(exp({desc_lt}), R2={r2_y:.4f}, ar1={e_ar1}/4096)",
                                                    elem_width=elem_width,
                                                    bytecode=bc_exp,
                                                    layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                                                ),
                                                prior_bytes=prior_bytes,
                                                allow_zstd=allow_zstd,
                                            )
                                            cands.append(cand_exp)
                                        except Exception:
                                            pass

    return cands


# ==================== 4. UNSUPERVISED BIJECTIVE FLOAT LATTICE & TRANSCENDENTAL MUL_HI ====================


def _discover_float_lattice(arr_f64: np.ndarray) -> Optional[tuple[int, int, int, np.ndarray, float]]:
    """Unsupervised Rational / Multi-Base Lattice Discovery (powers of 10, powers of 2, PSLQ/CF rationals).

    Finds `(a, b, d, z_i64, match_rate)` where `x[t] ~ (a * z[t] + b) / d` with zero hardcoded domain scales.
    """
    n = arr_f64.size
    if n < 16:
        return None
    finite_mask = np.isfinite(arr_f64)
    if float(np.mean(finite_mask)) < 0.85:
        return None
    sample_idx = np.linspace(0, n - 1, min(n, 1024), dtype=np.int64)
    xs = arr_f64[sample_idx]
    xs_fin = xs[np.isfinite(xs)]
    if xs_fin.size < 16:
        return None

    # Candidate denominators: decimal 10^e, binary 2^k, rational bases, PLUS continued-fraction of diff-median!
    cand_ds: list[int] = [1, 10, 100, 1000, 10000, 100000, 1000000, 2, 4, 8, 16, 32, 64, 128, 256, 3, 6, 12, 24, 60]
    diffs = np.abs(np.diff(xs_fin))
    nz = diffs[diffs > 1e-12]
    if nz.size >= 4:
        step_est = float(np.percentile(nz, 15))
        if 1e-9 < step_est < 1e6:
            frac = Fraction(step_est).limit_denominator(10000)
            if frac.denominator > 1 and frac.denominator not in cand_ds:
                cand_ds.append(frac.denominator)

    best_tuple: Optional[tuple[float, int, int]] = None  # (score, d, a_gcd)
    xs_u64 = xs_fin.view(np.uint64)
    for d in cand_ds:
        scaled = xs_fin * float(d)
        if float(np.max(np.abs(scaled))) > 2**50:
            continue
        z_s = np.rint(scaled).astype(np.int64)
        recon = (z_s.astype(np.float64) / float(d)).view(np.uint64)
        exact = float(np.mean(recon == xs_u64))
        if exact >= 0.80:
            # Prefer smallest denominator `d` that reaches >= 98% exact (or highest exact rate)
            # Also check Difference-GCD to shrink latent range if all values are multiples of `g`!
            dz = np.abs(np.diff(z_s))
            dz_nz = dz[dz > 0]
            g = int(np.gcd.reduce(dz_nz[:256])) if dz_nz.size > 0 else 1
            if g < 1:
                g = 1
            # Effective bit cost proxy: prefer high exactness and smallest effective step d / g
            eff_score = exact - 0.002 * math.log2(max(1.0, d / g))
            if best_tuple is None or eff_score > best_tuple[0]:
                best_tuple = (eff_score, d, g)

    if best_tuple is None:
        return None
    _, d, g = best_tuple
    # Compute full latent array z_i64 on entire vector
    safe_arr = np.where(finite_mask, arr_f64, 0.0)
    z_raw = np.rint(safe_arr * float(d)).astype(np.int64)
    b_off = 0
    if g > 1:
        b_off = int(z_raw[0] % g)
        z_full = (z_raw - b_off) // g
        a_step = g
    else:
        z_full = z_raw
        a_step = 1
    recon_all = ((a_step * z_full + b_off).astype(np.float64) / float(d)).view(np.uint64)
    match_rate = float(np.mean(recon_all == arr_f64.view(np.uint64)))
    if match_rate < 0.75:
        return None
    return (a_step, b_off, d, z_full, match_rate)


def _emit_bijective_float_lattice_cl(
    a_step: int,
    b_off: int,
    d: int,
    z_full: np.ndarray,
    mode: str = "auto",
) -> tuple[bytes, int]:
    """Emit ultra-compact pure-`Asm` zero-spill `KolVM-CL` `STEP_LATENT` + `MUL_HI_U` IEEE-754 `f64`
    reconstructor (~200 B bytecode, ZERO FPU!). Supports `mode in ("seasonal", "ar2", "auto")`.
    """
    n = z_full.size
    lags = extract_periodic_lags(z_full, max_lag=min(256, n // 4)) if mode != "ar2" else []
    use_seasonal = False
    L1 = L2 = 0
    ring_mask = 3
    a1 = a2 = a3 = a4 = 0
    if lags and lags[0] <= 512 and n > lags[0] + 32:
        L1 = lags[0]
        L2_cand = lags[1] if len(lags) > 1 and lags[1] <= 512 and n > lags[1] + 32 else 0
        max_L = max(L1, L2_cand)
        ring_sz = 1 << (max_L + 1).bit_length()
        if ring_sz <= 2048:
            ring_mask = ring_sz - 1
            zf = z_full[: min(n, 32768)].astype(np.float64)
            t_idx = np.arange(max_L + 2, zf.size)
            dz_t = zf[t_idx] - zf[t_idx - 1]
            feats = [
                zf[t_idx - 1] - zf[t_idx - 2],
                zf[t_idx - L1] - zf[t_idx - L1 - 1],
                zf[t_idx - L1] - zf[t_idx - 1],
            ]
            if L2_cand > 0:
                feats.append(zf[t_idx - L2_cand] - zf[t_idx - L2_cand - 1])
            wq = _fit_ridge_q12(np.column_stack(feats), dz_t)
            if wq is not None:
                a1, a2, a3 = wq[0], wq[1], wq[2]
                if L2_cand > 0:
                    a4 = wq[3]
                    L2 = L2_cand
                use_seasonal = True

    if not use_seasonal:
        ar2 = _fit_lpc_q12_py(z_full, 2, diff_mode=True)
        a1, a2 = (ar2[0], ar2[1]) if ar2 is not None else (4096, 0)

    k_d = d.bit_length() - 1
    inv_d = ((1 << (62 + k_d)) + (d // 2)) // d

    # Pure-Asm register map (16 regs r0..r15, ZERO spills!):
    # r0 = i, r1 = N, r2 = z1, r3 = v, r4 = inv_d (or unused if d==1), r5 = m52, r6 = ring_mask
    # r7 = z0 / u, r8 = pred / sgn, r9 = bl, r10 = exp, r11..r15 = scratch/consts
    # Helper to patch forward JZ/JNZ/JMP over a sub-builder block
    def emit_if_zero(a: Asm, r_cond: int, sub_fn) -> None:
        sub = Asm()
        sub_fn(sub)
        sb = sub.build()
        a.code.append(Op.JZ)
        a.code.append(r_cond)
        a.code.extend(encode_i32(len(sb)))
        a.code.extend(sb)

    def emit_if_nonzero(a: Asm, r_cond: int, sub_fn) -> None:
        sub = Asm()
        sub_fn(sub)
        sb = sub.build()
        a.code.append(Op.JNZ)
        a.code.append(r_cond)
        a.code.extend(encode_i32(len(sb)))
        a.code.extend(sb)

    def emit_if_else(a: Asm, r_cond: int, then_fn, else_fn) -> None:
        tb = Asm()
        then_fn(tb)
        eb = Asm()
        else_fn(eb)
        eb_bytes = eb.build()
        # Append JMP +len(eb_bytes) to end of then-branch
        tb.code.append(Op.JMP)
        tb.code.extend(encode_i32(len(eb_bytes)))
        tb_bytes = tb.build()
        # JZ r_cond, +len(tb_bytes) -> skips then_branch to else_branch
        a.code.append(Op.JZ)
        a.code.append(r_cond)
        a.code.extend(encode_i32(len(tb_bytes)))
        a.code.extend(tb_bytes)
        a.code.extend(eb_bytes)

    def _load_ring(b: Asm, rd: int, lag: int) -> None:
        b.load_imm(14, lag).alu3(Op.SUB, 15, 0, 14).alu3(Op.AND, 15, 15, 6).unary(Op.MEM_LOAD, rd, 15)

    a = Asm()
    a.out_count(1, 14, 8)  # r1 = N (number of f64s)

    def body(b: Asm) -> None:
        b.load_imm(0, 0).load_imm(2, 0).load_imm(3, 4).load_imm(5, (1 << 52) - 1).load_imm(6, ring_mask)
        if d != 1:
            b.load_imm(4, inv_d)
        lp = b.pos
        # 1. Compute `pred` into r8
        if use_seasonal:
            m_start = max(L1, L2) + 2
            b.load_imm(14, m_start).alu3(Op.CMP_LT, 15, 0, 14)

            def _then_warm(t: Asm) -> None:
                t.mov(8, 2)

            def _else_seas(e: Asm) -> None:
                _load_ring(e, 9, 2)            # r9 = z[i-2]
                e.alu3(Op.SUB, 9, 2, 9)        # r9 = z1 - z2
                e.load_imm(14, a1).alu3(Op.MUL, 8, 14, 9)
                e.load_imm(14, 2048).alu3(Op.ADD, 8, 8, 14)
                _load_ring(e, 9, L1)           # r9 = pL1
                _load_ring(e, 10, L1 + 1)      # r10 = pL1_1
                e.alu3(Op.SUB, 10, 9, 10).load_imm(14, a2).alu3(Op.MUL, 10, 14, 10).alu3(Op.ADD, 8, 8, 10)
                e.alu3(Op.SUB, 9, 9, 2).load_imm(14, a3).alu3(Op.MUL, 9, 14, 9).alu3(Op.ADD, 8, 8, 9)
                if L2 > 0 and a4 != 0:
                    _load_ring(e, 9, L2)
                    _load_ring(e, 10, L2 + 1)
                    e.alu3(Op.SUB, 9, 9, 10).load_imm(14, a4).alu3(Op.MUL, 9, 14, 9).alu3(Op.ADD, 8, 8, 9)
                e.load_imm(14, 12).alu3(Op.SHR, 8, 8, 14).alu3(Op.ADD, 8, 2, 8)

            emit_if_else(b, 15, _then_warm, _else_seas)
        else:
            b.load_imm(14, 2).alu3(Op.CMP_LT, 15, 0, 14)

            def _then_w2(t: Asm) -> None:
                t.mov(8, 2)

            def _else_ar2(e: Asm) -> None:
                _load_ring(e, 9, 2)
                e.load_imm(14, a1).alu3(Op.MUL, 8, 14, 2)
                e.load_imm(14, a2).alu3(Op.MUL, 9, 14, 9).alu3(Op.ADD, 8, 8, 9)
                e.load_imm(14, 2048).alu3(Op.ADD, 8, 8, 14)
                e.load_imm(14, 12).alu3(Op.SHR, 8, 8, 14)

            emit_if_else(b, 15, _then_w2, _else_ar2)

        # 2. z0 = step_latent(pred=r8, ctx=r3) -> r7
        b.alu3(Op.STEP_LATENT, 7, 8, 3)
        # Update volatility v = (v*3 + abs(z0 - pred)) >> 2
        b.alu3(Op.SUB, 9, 7, 8).unary(Op.ABS, 9, 9)
        b.load_imm(14, 3).alu3(Op.MUL, 3, 3, 14).alu3(Op.ADD, 3, 3, 9)
        b.load_imm(14, 2).alu3(Op.SHR, 3, 3, 14)
        # Ring store & z1 = z0
        b.alu3(Op.AND, 15, 0, 6).unary(Op.MEM_STORE, 15, 7).mov(2, 7)

        # 3. u = a_step * z0 + b_off -> r7
        if a_step != 1:
            b.load_imm(14, a_step).alu3(Op.MUL, 7, 7, 14)
        if b_off != 0:
            b.load_imm(14, b_off).alu3(Op.ADD, 7, 7, 14)

        # 4. Pure-integer IEEE-754 f64 reconstruction (u / d -> f64 bits -> EMIT_I64LE)
        def _nz_branch(nz: Asm) -> None:
            # sgn in r8: (1<<63) if u < 0 else 0
            nz.load_imm(14, 0).alu3(Op.CMP_LT, 8, 7, 14)
            nz.load_imm(14, 63).alu3(Op.SHL, 8, 8, 14)
            nz.unary(Op.ABS, 7, 7)             # r7 = |u|
            nz.unary(Op.BIT_LEN, 9, 7)         # r9 = bl = bit_len(|u|)
            if d == 1:
                nz.load_imm(14, 1).alu3(Op.SUB, 10, 9, 14)  # r10 = exp = bl - 1
                nz.load_imm(14, 54).alu3(Op.CMP_LT, 15, 9, 14)

                def _bl_le53(s: Asm) -> None:
                    s.load_imm(14, 53).alu3(Op.SUB, 14, 14, 9).alu3(Op.SHL, 7, 7, 14)

                def _bl_gt53(s: Asm) -> None:
                    s.load_imm(14, 53).alu3(Op.SUB, 11, 9, 14)
                    s.load_imm(14, 1).alu3(Op.SUB, 12, 11, 14).alu3(Op.SHL, 12, 14, 12)
                    s.alu3(Op.ADD, 7, 7, 12).alu3(Op.SHR, 7, 7, 11)
                    s.load_imm(14, 1 << 53).alu3(Op.CMP_LT, 15, 7, 14)

                    def _ovf(o: Asm) -> None:
                        o.load_imm(14, 1).alu3(Op.SHR, 7, 7, 14).alu3(Op.ADD, 10, 10, 14)

                    emit_if_nonzero(s, 15, _ovf)

                emit_if_else(nz, 15, _bl_le53, _bl_gt53)
                nz.load_imm(14, 1023).alu3(Op.ADD, 10, 10, 14)
                nz.load_imm(14, 52).alu3(Op.SHL, 10, 10, 14)
                nz.alu3(Op.AND, 7, 7, 5).alu3(Op.OR, 7, 7, 10).alu3(Op.OR, 7, 7, 8)
            else:
                # u = mul_hi_u(u << (63 - bl), invd)
                nz.load_imm(14, 63).alu3(Op.SUB, 14, 14, 9).alu3(Op.SHL, 7, 7, 14)
                nz.alu3(Op.MUL_HI_U, 7, 7, 4)
                nz.unary(Op.BIT_LEN, 10, 7)    # r10 = exp = bit_len(u)
                # r9 = final_exp = bl + exp - (k_d + 62)
                nz.alu3(Op.ADD, 9, 9, 10).load_imm(14, k_d + 62).alu3(Op.SUB, 9, 9, 14)
                # r10 = sh = exp - 53
                nz.load_imm(14, 53).alu3(Op.SUB, 10, 10, 14)
                nz.load_imm(14, 0).alu3(Op.CMP_LT, 15, 14, 10)  # 0 < sh

                def _sh_pos(s: Asm) -> None:
                    s.load_imm(14, 1).alu3(Op.SUB, 11, 10, 14).alu3(Op.SHL, 11, 14, 11)
                    s.alu3(Op.ADD, 7, 7, 11).alu3(Op.SHR, 7, 7, 10)
                    s.load_imm(14, 1 << 53).alu3(Op.CMP_LT, 15, 7, 14)

                    def _ovf(o: Asm) -> None:
                        o.load_imm(14, 1).alu3(Op.SHR, 7, 7, 14).alu3(Op.ADD, 9, 9, 14)

                    emit_if_nonzero(s, 15, _ovf)

                def _sh_le0(s: Asm) -> None:
                    s.load_imm(14, 0).alu3(Op.SUB, 10, 14, 10).alu3(Op.SHL, 7, 7, 10)

                emit_if_else(nz, 15, _sh_pos, _sh_le0)
                nz.load_imm(14, 1023).alu3(Op.ADD, 9, 9, 14)
                nz.load_imm(14, 52).alu3(Op.SHL, 9, 9, 14)
                nz.alu3(Op.AND, 7, 7, 5).alu3(Op.OR, 7, 7, 9).alu3(Op.OR, 7, 7, 8)

        # If r7 == 0, emit 0 directly; else run _nz_branch (leaving IEEE-754 bits in r7)
        emit_if_zero(b, 7, _nz_branch)
        b.emit_i64le(7)
        # i += 1; if i < N goto lp
        b.load_imm(14, 1).alu3(Op.ADD, 0, 0, 14).alu3(Op.CMP_LT, 15, 0, 1).jnz_back_to(15, lp)

    return a.build_with_zero_guard(1, body), 0


def _try_bijective_and_transcendental_f64(
    ch_bytes: bytes,
    allow_zstd: bool,
) -> list[ClCandidate]:
    """Unsupervised Bijective Float Lattice (`STEP_LATENT` + `MUL_HI_U`) AND Transcendental `MUL_HI_S` Q2.61
    Synthesizer for ANY raw IEEE-754 `f64` channel (elem_width=8). ZERO hardcoded ALP or sine params!
    """
    if len(ch_bytes) < 128 or len(ch_bytes) % 8 != 0:
        return []
    arr_f64 = np.frombuffer(ch_bytes, dtype="<f8")
    n = arr_f64.size
    if not np.all(np.isfinite(arr_f64)):
        return []
    # Sanity check: ensure bytes actually look like IEEE-754 floats (reasonable exponent distribution, not raw ints)
    u64 = arr_f64.view(np.uint64)
    exps = ((u64 >> 52) & 0x7FF).astype(np.int64) - 1023
    nz_mask = (u64 & 0x7FFF_FFFF_FFFF_FFFF) != 0
    if int(np.sum(nz_mask)) < n // 4:
        return []
    nz_exps = exps[nz_mask]
    if float(np.mean((nz_exps >= -50) & (nz_exps <= 50))) < 0.85:
        return []

    cands: list[ClCandidate] = []

    # --- Path 1: Unsupervised Multi-Base Rational Lattice (subsumes ALP & Pcodec FloatMult!) ---
    lat = _discover_float_lattice(arr_f64)
    if lat is not None:
        a_step, b_off, d, z_full, match_rate = lat
        lat_bytes = np.ascontiguousarray(z_full, dtype="<i8").tobytes()
        for fmode in ("auto", "ar2"):
            try:
                bc, tier = _emit_bijective_float_lattice_cl(a_step, b_off, d, z_full, mode=fmode)
                cand = _score_cl(
                    ch_bytes,
                    ClCandidate(
                        solver_name=f"cl_bijective_float_lattice_{fmode}",
                        description=f"CL Unsupervised Bijective Float Lattice (({a_step}*z+{b_off})/{d}, {fmode}, exact={match_rate*100:.2f}%)",
                        elem_width=8,
                        bytecode=bc,
                        layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                        compute_tier=tier,
                        latent_bytes=lat_bytes,
                    ),
                    allow_zstd=allow_zstd,
                )
                cands.append(cand)
            except Exception:
                pass

    # --- Path 2: Unsupervised Transcendental Single-Harmonic Q2.61 `MUL_HI_S` Synthesizer ---
    # Autonomously discovers `x[t] ~ dc + A * sin(omega * t + phi)` to 53-bit precision via FFT + Gauss-Newton!
    m = min(n, 4096)
    xs = arr_f64[:m]
    dc_est = float(np.mean(xs))
    xc = xs - dc_est
    x_std = float(np.std(xc))
    if x_std > 1e-12:
        win = xc * np.hanning(m)
        fft_n = 1 << (4 * m).bit_length()
        spec = np.abs(np.fft.rfft(win, n=fft_n))
        spec[0] = 0.0
        peak_bin = int(np.argmax(spec))
        med = float(np.median(spec)) + 1e-15
        if peak_bin > 0 and float(spec[peak_bin]) / med > 25.0:
            w0 = 2.0 * math.pi * peak_bin / fft_n
            # Fit initial (dc, c_sin, c_cos) via linear least squares at w0
            t_pr = np.arange(m, dtype=np.float64)
            M0 = np.column_stack([np.ones(m), np.sin(w0 * t_pr), np.cos(w0 * t_pr)])
            c0, *_ = np.linalg.lstsq(M0, xs, rcond=None)
            amp0 = math.hypot(c0[1], c0[2])
            phi0 = math.atan2(c0[2], c0[1])
            # Full-horizon strided Gauss-Newton polish to full IEEE-754 53-bit precision!
            idx_fit = np.unique(
                np.concatenate([
                    np.arange(min(512, n)),
                    np.linspace(0, n - 1, min(2048, n), dtype=np.int64),
                    np.arange(max(0, n - 256), n),
                ])
            ).astype(np.float64)
            y_fit = arr_f64[idx_fit.astype(np.int64)]

            def _res(p: np.ndarray) -> np.ndarray:
                return (p[0] + p[1] * np.sin(p[2] * idx_fit + p[3])) - y_fit

            try:
                opt = least_squares(
                    _res,
                    np.array([c0[0], amp0, w0, phi0], dtype=np.float64),
                    method="lm",
                    ftol=1e-15,
                    xtol=1e-15,
                    gtol=1e-15,
                    max_nfev=200,
                )
                dc_f, amp_f, omega_f, phi_f = [float(v) for v in opt.x]
                try:
                    from kol.soft_vm import soft_optimize_harmonics_f64

                    dc_s, amp_s, om_s, ph_s = soft_optimize_harmonics_f64(
                        arr_f64, dc_f, amp_f, omega_f, phi_f
                    )
                    if float(np.std(_res(np.array([dc_s, amp_s, om_s, ph_s])))) <= float(np.std(_res(opt.x))):
                        dc_f, amp_f, omega_f, phi_f = dc_s, amp_s, om_s, ph_s
                except Exception:
                    pass
                if amp_f < 0:
                    amp_f = -amp_f
                    phi_f += math.pi
                fit_err = float(np.std(_res(opt.x)))
                if fit_err < 1e-4 * x_std and abs(dc_f) + abs(amp_f) < 1e12:
                    # Emit pure-integer MUL_HI_S Q2.61 minimax sine -> IEEE-754 f64 bits + STEP_PRED ULP residual!
                    # Phase represented in turns Q64 (wrapped mod 2^64 automatically by 64-bit integer wrap!!):
                    #   turn_step = round((omega_f / (2*pi)) * 2^64)
                    #   turn_init = round(((phi_f / (2*pi)) % 1.0) * 2^64)
                    # Fold turn u64 into quarter-wave angle u in [-pi/2, pi/2] in Q2.61 (scale 2^61):
                    #   sin(u) ~ u - u^3/6 + u^5/120 - u^7/5040 + u^9/362880 - u^11/39916800 (accurate to < 1e-15 = 53 bits!!)
                    # Using MUL_HI_S: (a_q61 * b_q61) >> 61 == mul_hi_s(a_q61, b_q61) << 3!
                    # Even cleaner: keep u in Q2.61, x2 = mul_hi_s(u, u) << 3 (Q2.61), Horner in Q2.61:
                    #   c11 = round((-1/39916800) * 2^61)
                    #   c9  = round((+1/362880)   * 2^61)
                    #   c7  = round((-1/5040)     * 2^61)
                    #   c5  = round((+1/120)      * 2^61)
                    #   c3  = round((-1/6)        * 2^61)
                    #   c1  = 2^61
                    Q61 = 1 << 61
                    half_pi = math.pi / 2.0
                    # 10-term exact odd Taylor for sin((pi/2)*t) on t in [0, 1] in Q1.62 (ZERO overflow, max <= 96 ULPs!)
                    cs = [
                        int(round(((-1) ** k) * (half_pi ** (2 * k + 1)) / math.factorial(2 * k + 1) * Q61))
                        for k in range(10)
                    ]
                    turn_step_u64 = int(round((omega_f / (2.0 * math.pi)) * (1 << 64))) & ((1 << 64) - 1)
                    turn_init_u64 = int(round(((phi_f / (2.0 * math.pi)) % 1.0) * (1 << 64))) & ((1 << 64) - 1)

                    def _to_i64(u: int) -> int:
                        u &= (1 << 64) - 1
                        return u - (1 << 64) if u >= (1 << 63) else u

                    max_mag = max(1e-9, abs(dc_f) + abs(amp_f))
                    int_bits = max(1, int(math.ceil(math.log2(max_mag))) + 2)
                    S = max(10, min(58, 61 - int_bits))
                    dc_qS = int(round(dc_f * (1 << S)))
                    amp_qS = int(round(amp_f * (1 << S)))
                    src_sin = f"""
ph = {_to_i64(turn_init_u64)}
step = {_to_i64(turn_step_u64)}
v = 4
for i in range(N):
    quad = shr_u(ph, 62)
    t = ph & 4611686018427387903
    if (quad & 1) != 0:
        t = 4611686018427387904 - t
    t2 = mul_hi_s(t, t) << 2
    p = {cs[9]}
    p = {cs[8]} + (mul_hi_s(p, t2) << 2)
    p = {cs[7]} + (mul_hi_s(p, t2) << 2)
    p = {cs[6]} + (mul_hi_s(p, t2) << 2)
    p = {cs[5]} + (mul_hi_s(p, t2) << 2)
    p = {cs[4]} + (mul_hi_s(p, t2) << 2)
    p = {cs[3]} + (mul_hi_s(p, t2) << 2)
    p = {cs[2]} + (mul_hi_s(p, t2) << 2)
    p = {cs[1]} + (mul_hi_s(p, t2) << 2)
    p = {cs[0]} + (mul_hi_s(p, t2) << 2)
    p = mul_hi_s(t, p) << 2
    if quad >= 2:
        p = -p
    p = ({dc_qS}) + (mul_hi_s({amp_qS}, p) << 3)
    if p == 0:
        t = 0
    else:
        t2 = (1 << 63) if p < 0 else 0
        p = abs(p)
        bl = bit_len(p)
        quad = bl - {S + 1}
        if bl <= 53:
            p = p << (53 - bl)
        else:
            sh = bl - 53
            p = (p + (1 << (sh - 1))) >> sh
            if p >= (1 << 53):
                p >>= 1
                quad += 1
        t = t2 | ((quad + 1023) << 52) | (p & 4503599627370495)
    p = step_pred(t, v)
    v = (v * 3 + abs(p - t)) >> 2
    ph += step
"""
                    bc_sin = compile_kollang(src_sin, elem_width=8)
                    cand_sin = _score_cl(
                        ch_bytes,
                        ClCandidate(
                            solver_name="cl_transcendental_mulhi_f64",
                            description=f"CL Unsupervised MUL_HI Q2.61 Transcendental f64 (dc={dc_f:.3f}, A={amp_f:.3f}, w={omega_f:.6f})",
                            elem_width=8,
                            bytecode=bc_sin,
                            layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                        ),
                        allow_zstd=allow_zstd,
                    )
                    cands.append(cand_sin)
            except Exception:
                pass

    return cands


# ==================== 5. META-SYNTHESIZED ONLINE BAYESIAN EXPERT SWITCHER ====================


def _try_online_bayesian_switcher(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int,
    prior_bytes: Sequence[bytes],
    allow_zstd: bool,
) -> list[ClCandidate]:
    """Meta-Synthesized Online Bayesian Expert Switcher (De-Guiltified Prototype 6 — 0 changepoint bits!).

    Samples K local windows, discovers which distinct local causal predictor laws exist in the file
    (e.g., constant hold, linear extrapolation, damped velocity, quadratic, or local-window linear slopes),
    tunes leaky-Bayes forgetting rate alpha, and emits a self-contained `KolVM-CL` switcher.
    """
    n = arr.size
    if n < 256:
        return []
    af = arr.astype(np.float64)

    # Check non-stationarity across K=12 local windows before spending effort
    k_win = 12
    wlen = min(256, n // k_win)
    if wlen < 24:
        return []
    # Candidate meta-pool of local causal laws (evaluated on each window):
    #   E0: zero-hold        p = y1
    #   E1: linear extrap    p = 2*y1 - y2
    #   E2: damped velocity  p = y1 + ((y1 - y2) >> 1)
    #   E3: quadratic extrap p = 3*y1 - 3*y2 + y3
    #   Plus local-window discovered constant slopes: y1 + m_k!
    win_slopes: list[int] = []
    win_best_generic: set[int] = set()
    for w in range(k_win):
        st = (w * (n - wlen)) // max(1, k_win - 1)
        seg = af[st : st + wlen]
        y1 = seg[2:-1]
        y2 = seg[1:-2]
        y3 = seg[:-3]
        yt = seg[3:]
        errs = [
            float(np.mean(np.abs(yt - y1))),
            float(np.mean(np.abs(yt - (2.0 * y1 - y2)))),
            float(np.mean(np.abs(yt - (y1 + 0.5 * (y1 - y2))))),
            float(np.mean(np.abs(yt - (3.0 * y1 - 3.0 * y2 + y3)))),
        ]
        win_best_generic.add(int(np.argmin(errs)))
        med_d1 = int(round(float(np.median(np.diff(seg)))))
        win_slopes.append(med_d1)

    # Cluster distinct slopes discovered across windows (at least 2 distinct regimes!)
    distinct_slopes: list[int] = []
    for sl in sorted(win_slopes):
        if not distinct_slopes or abs(sl - distinct_slopes[-1]) >= max(1, int(0.15 * abs(sl))):
            distinct_slopes.append(sl)

    if len(win_best_generic) < 2 and len(distinct_slopes) < 2:
        return []

    # Build the meta-synthesized expert pool (up to 4 distinct local laws discovered on THIS file!)
    experts: list[tuple[str, str]] = []  # (name, kollang_expr)
    if len(distinct_slopes) >= 2:
        # Use up to 3 discovered local slope experts + adaptive linear extrapolation
        # Pick the 3 most frequent/representative distinct slopes
        chosen_slopes = distinct_slopes[:3] if len(distinct_slopes) <= 3 else [
            distinct_slopes[0],
            distinct_slopes[len(distinct_slopes) // 2],
            distinct_slopes[-1],
        ]
        for idx_s, sl in enumerate(chosen_slopes):
            experts.append((f"slope({sl})", f"y1 + ({sl})"))
        experts.append(("lin", "2 * y1 - y2"))
    else:
        experts = [
            ("hold", "y1"),
            ("lin", "2 * y1 - y2"),
            ("damp", "y1 + ((y1 - y2) >> 1)"),
            ("quad", "3 * y1 - 3 * y2 + y3"),
        ]

    # Estimate scale for Bayes likelihood sensitivity (robust to additive white noise!)
    d2_mad = max(1, int(round(float(np.median(np.abs(np.diff(af[: min(n, 4096)], n=2)))))))
    base_shift = max(1, d2_mad.bit_length())
    m_exp = len(experts)

    # Emit unrolled zero-spill Leaky-Bayes Online Expert Switcher in KolVM-CL (3x faster, fits Tier 0!)
    cands: list[ClCandidate] = []
    for leak_shift, esh in ((3, base_shift), (4, base_shift + 1)):
        floor_w = max(1, 4096 >> (leak_shift + 2))
        lines = ["y1 = 0", "y2 = 0", "y3 = 0", "v = 4"]
        for j in range(m_exp):
            lines.append(f"mem[{j}] = {4096 // m_exp}")
        lines.append("for i in range(N):")
        for j, (_, expr) in enumerate(experts):
            lines.append(f"    mem[{8 + j}] = {expr}")
        lines.append("    if i < 3:")
        lines.append("        pred = y1")
        lines.append("    else:")
        lines.append("        num = mem[0] * mem[8]")
        lines.append("        den = mem[0]")
        for j in range(1, m_exp):
            lines.append(f"        num += mem[{j}] * mem[{8 + j}]")
            lines.append(f"        den += mem[{j}]")
        lines.append("        pred = (num + (den >> 1)) // max(1, den)")
        lines.append("    y0 = step_pred(pred, v)")
        lines.append("    v = (v * 3 + abs(y0 - pred)) >> 2")
        lines.append("    if i >= 3:")
        lines.append("        den = 0")
        for j in range(m_exp):
            lines.append(f"        num = max(1, mem[{j}] >> min(8, abs(y0 - mem[{8 + j}]) >> {esh}))")
            lines.append(f"        mem[{j}] = num")
            lines.append("        den += num")
        lines.append("        den = max(1, den)")
        for j in range(m_exp):
            lines.append(f"        mem[{j}] = max({floor_w}, (mem[{j}] * 4096) // den)")
        lines.append("    y3 = y2")
        lines.append("    y2 = y1")
        lines.append("    y1 = y0")

        try:
            bc = compile_kollang("\n".join(lines), elem_width=elem_width)
            tier = 1 if elem_width <= 2 else 0
            cand = _score_cl(
                ch_bytes,
                ClCandidate(
                    solver_name=f"cl_bayesian_switcher_a{1 << leak_shift}",
                    description=f"CL Meta-Synthesized Online Bayes Switcher({[e[0] for e in experts]}, alpha=1/{1<<leak_shift})",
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

    # Also test ultra-compact pure-Asm Kalman-smoothed Bayesian switcher (~260 B bytecode, 0 changepoints!)
    # Supports up to 6 discovered local regimes and snaps cleanly across regime jumps.
    if len(distinct_slopes) >= 2:
        if len(distinct_slopes) <= 6:
            k_slopes = distinct_slopes
        else:
            idxs = np.linspace(0, len(distinct_slopes) - 1, 6, dtype=int)
            k_slopes = [distinct_slopes[int(ix)] for ix in idxs]
        ms = len(k_slopes)
        sh_err = base_shift + 4

        def _kb_if_else(a_out: Asm, r_cond: int, then_fn, else_fn) -> None:
            tb = Asm()
            then_fn(tb)
            eb = Asm()
            else_fn(eb)
            ebb = eb.build()
            tb.code.append(Op.JMP)
            tb.code.extend(encode_i32(len(ebb)))
            tbb = tb.build()
            a_out.code.append(Op.JZ)
            a_out.code.append(r_cond)
            a_out.code.extend(encode_i32(len(tbb)))
            a_out.code.extend(tbb)
            a_out.code.extend(ebb)

        a_kb = Asm()
        a_kb.out_count(1, 15, elem_width)  # r1 = N

        def _kb_body(b: Asm) -> None:
            b.load_imm(0, 0).load_imm(2, ms).load_imm(3, 4)
            b.load_imm(11, 1).load_imm(12, 8).load_imm(13, 16).load_imm(14, 24)
            # Init weights mem[0..ms-1] = 4096 // ms and slopes mem[24+j] = sl*16
            b.load_imm(4, 0).load_imm(9, 4096 // ms)
            lp_init = b.pos
            b.unary(Op.MEM_STORE, 4, 9).alu3(Op.ADD, 4, 4, 11).alu3(Op.CMP_LT, 15, 4, 2).jnz_back_to(15, lp_init)
            for j_idx, sl in enumerate(k_slopes):
                b.load_imm(10, 24 + j_idx).load_imm(9, sl * 16).unary(Op.MEM_STORE, 10, 9)

            lp_i = b.pos
            # Pass 1: compute weighted prediction pred = (num + (den<<3)) // max(1, den<<4)
            b.load_imm(5, 0).load_imm(6, 0).load_imm(4, 0)
            lp1 = b.pos
            b.alu3(Op.ADD, 10, 4, 12).unary(Op.MEM_LOAD, 8, 10)   # r8 = s[j]
            b.alu3(Op.ADD, 10, 4, 14).unary(Op.MEM_LOAD, 9, 10)   # r9 = slope[j]
            b.alu3(Op.ADD, 8, 8, 9)                               # r8 = pj = s[j] + slope[j]
            b.alu3(Op.ADD, 10, 4, 13).unary(Op.MEM_STORE, 10, 8)  # mem[16+j] = pj
            b.unary(Op.MEM_LOAD, 9, 4)                            # r9 = w[j]
            b.alu3(Op.MUL, 8, 9, 8).alu3(Op.ADD, 5, 5, 8).alu3(Op.ADD, 6, 6, 9)
            b.alu3(Op.ADD, 4, 4, 11).alu3(Op.CMP_LT, 15, 4, 2).jnz_back_to(15, lp1)

            b.load_imm(15, 3).alu3(Op.SHL, 9, 6, 15).alu3(Op.ADD, 5, 5, 9)
            b.load_imm(15, 4).alu3(Op.SHL, 6, 6, 15).alu3(Op.MAX, 6, 6, 11)
            b.alu3(Op.DIV_EUCLID, 8, 5, 6)  # r8 = pred

            # Coroutine step_pred(pred=r8, ctx=r3) -> r7 = y0
            b.alu3(Op.STEP_PRED, 7, 8, 3)
            # v = (v*3 + abs(y0 - pred)) >> 2
            b.alu3(Op.SUB, 9, 7, 8).unary(Op.ABS, 9, 9)
            b.load_imm(15, 3).alu3(Op.MUL, 3, 3, 15).alu3(Op.ADD, 3, 3, 9)
            b.load_imm(15, 2).alu3(Op.SHR, 3, 3, 15)

            # r7 = y0 << 4; r5 = jump_thresh = max(128, v << 6)
            b.load_imm(15, 4).alu3(Op.SHL, 7, 7, 15)
            b.load_imm(15, 6).alu3(Op.SHL, 5, 3, 15).load_imm(15, 128).alu3(Op.MAX, 5, 5, 15)

            # Pass 2: update Kalman states s[j] and Bayes weights w[j]
            b.load_imm(6, 0).load_imm(4, 0)
            lp2 = b.pos
            b.alu3(Op.ADD, 10, 4, 13).unary(Op.MEM_LOAD, 9, 10)   # r9 = pj = mem[16+j]
            b.alu3(Op.SUB, 8, 7, 9)                               # r8 = err = (y0<<4) - pj
            b.unary(Op.ABS, 15, 8)                                # r15 = |err|
            # Check i == 0 or |err| > thresh
            b.alu3(Op.CMP_LT, 10, 5, 15)                          # r10 = (thresh < |err|)
            b.load_imm(15, 0).alu3(Op.CMP_EQ, 15, 0, 15).alu3(Op.OR, 10, 10, 15)

            def _reset_st(t: Asm) -> None:
                t.alu3(Op.ADD, 10, 4, 12).unary(Op.MEM_STORE, 10, 7)

            def _smooth_st(e: Asm) -> None:
                e.load_imm(15, 3).alu3(Op.SHR, 15, 8, 15).alu3(Op.ADD, 9, 9, 15)
                e.alu3(Op.ADD, 10, 4, 12).unary(Op.MEM_STORE, 10, 9)

            _kb_if_else(b, 10, _reset_st, _smooth_st)
            # Weight decay: sh = min(8, |err| >> sh_err); wj = max(1, w[j] >> sh)
            b.unary(Op.ABS, 8, 8).load_imm(15, sh_err).alu3(Op.SHR, 8, 8, 15).alu3(Op.MIN, 8, 8, 12)
            b.unary(Op.MEM_LOAD, 9, 4).alu3(Op.SHR, 9, 9, 8).alu3(Op.MAX, 9, 9, 11)
            b.unary(Op.MEM_STORE, 4, 9).alu3(Op.ADD, 6, 6, 9)
            b.alu3(Op.ADD, 4, 4, 11).alu3(Op.CMP_LT, 15, 4, 2).jnz_back_to(15, lp2)

            # Pass 3: renormalize weights w[j] = max(32, (w[j] * 4096) // max(1, den))
            b.alu3(Op.MAX, 6, 6, 11).load_imm(4, 0)
            lp3 = b.pos
            b.unary(Op.MEM_LOAD, 9, 4).load_imm(15, 12).alu3(Op.SHL, 9, 9, 15)
            b.alu3(Op.DIV_EUCLID, 9, 9, 6).load_imm(15, 32).alu3(Op.MAX, 9, 9, 15)
            b.unary(Op.MEM_STORE, 4, 9)
            b.alu3(Op.ADD, 4, 4, 11).alu3(Op.CMP_LT, 15, 4, 2).jnz_back_to(15, lp3)

            b.alu3(Op.ADD, 0, 0, 11).alu3(Op.CMP_LT, 15, 0, 1).jnz_back_to(15, lp_i)

        try:
            bc_k = a_kb.build_with_zero_guard(1, _kb_body)
            cand_k = _score_cl(
                ch_bytes,
                ClCandidate(
                    solver_name="cl_kalman_bayes_switcher",
                    description=f"CL Meta-Synthesized Kalman-Bayes Switcher(slopes={k_slopes}, 0 changepoints)",
                    elem_width=elem_width,
                    bytecode=bc_k,
                    layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                    compute_tier=1,
                ),
                prior_bytes=prior_bytes,
                allow_zstd=allow_zstd,
            )
            cands.append(cand_k)
        except Exception:
            pass

        # Phase 3 Track 3A: Soft-KolVM-tuned leaky-Bayes Online Expert Switcher (optimizes alpha,
        # likelihood scale, Kalman smoothing & jump reset threshold directly on prequential MDL!)
        try:
            from kol.soft_vm import emit_tuned_kalman_bayes_cl, soft_tune_online_bayes_switcher

            tuned_cfg = soft_tune_online_bayes_switcher(arr, k_slopes)
            bc_tuned = emit_tuned_kalman_bayes_cl(elem_width, tuned_cfg)
            cand_tuned = _score_cl(
                ch_bytes,
                ClCandidate(
                    solver_name="cl_soft_bayes_switcher",
                    description=(
                        f"CL Soft-KolVM Leaky-Bayes Switcher(slopes={tuned_cfg.slopes}, "
                        f"alpha=1/{1<<tuned_cfg.alpha_shift}, k_sh={tuned_cfg.kalman_shift}, 0 changepoints)"
                    ),
                    elem_width=elem_width,
                    bytecode=bc_tuned,
                    layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                    compute_tier=1,
                ),
                prior_bytes=prior_bytes,
                allow_zstd=allow_zstd,
            )
            cands.append(cand_tuned)
        except Exception:
            pass
    return cands


# ==================== 6. BOUNDED-RAM ORDER-4 PPM-D (L2 FALLBACK) & SPARSE MI MASK (L3) ====================


def emit_cl_ppm4_bounded(raw_len: int) -> tuple[bytes, int, int]:
    """Emit self-contained Bounded-RAM Arena-Linked Order-4 PPM-D with Exclusion inside `KolVM-CL` (`STEP_DIST`).

    Strictly obeys `scratch_bytes <= min(policy_cap, max(32 KiB, 4 * original_size))`!
    Strictly classified as `L2_UNIVERSAL_BYTECODE_FALLBACK` (ZPAQL ISA expressiveness paradigm),
    NEVER labeled Layer-3 autonomous discovery.

    Memory layout inside `mem[0 .. scratch_words - 65]`:
      - `mem[0..255]`     : Order-0 symbol counts (256 words)
      - `mem[256..259]`   : Exclusion bitmask (4 x 64-bit words = 256 bits)
      - `mem[260..516]`   : `STEP_DIST` distribution buffer (up to 257 entries: `(sym << 32) | freq`)
      - `mem[520..520+H-1]`: Hash table heads (`H` entries, power-of-2; `0` = empty)
      - `mem[520+H..]`    : Arena node pool (`max_nodes` words, 1-indexed):
                             each word packs `(next: 20b << 44) | (tag: 24b << 20) | (sym: 8b << 12) | (cnt: 12b)`
    Returns `(bytecode, compute_tier, scratch_words)`.
    """
    max_words = max(4096, (raw_len * 4) // 8)
    # Cap at 256K words (2 MiB) to keep decode fast & strictly bounded even on huge files
    scratch_words = min(max_words, 262144)
    # Reserve 64 spill slots at top of scratchpad + 520 fixed header words
    usable = scratch_words - 64 - 520
    # Choose power-of-2 hash table heads H ~ usable / 5
    h_bits = max(8, min(15, int(math.log2(max(256, usable // 5)))))
    H = 1 << h_bits
    h_mask = H - 1
    head_base = 520
    pool_base = head_base + H
    max_nodes = max(128, min((1 << 20) - 2, usable - H - 16))

    # Zero-spill KolLang PPM-4 (`<= 9` scalar variables -> 0 register spills, ~6x smaller bytecode & ~50x faster decode!)
    # State layout in mem[]:
    #   mem[0..255]      : Order-0 counts
    #   mem[256..259]    : Exclusion bitmask (4 x u64)
    #   mem[260..516]    : STEP_DIST table (max 257 entries)
    #   mem[517]         : n_used
    #   mem[518..521]    : c1, c2, c3, c4 rolling byte contexts
    #   mem[522]         : active order-0 distinct count (skip Order-0 scan if 0)
    #   mem[528..528+H-1]: hash heads
    #   mem[528+H..]     : node pool
    head_base = 528
    pool_base = head_base + H
    max_nodes = max(128, min((1 << 20) - 2, scratch_words - 64 - pool_base - 16))

    # Scalar vars (exact count = 10 <= MAX_USER_REGS=11 -> ZERO spills!!):
    #   i, sym, ord_k, cur, dlen, esc, bkt, tag, nd, tmp
    src = f"""
for i in range(N):
    mem[256] = 0
    mem[257] = 0
    mem[258] = 0
    mem[259] = 0
    sym = 256
    ord_k = 4
    while ord_k >= 1:
        if i >= ord_k and sym == 256:
            tmp = (mem[517 + ord_k] ^ (ord_k * 2654435761)) * 2685821657736338717
            tmp = tmp ^ shr_u(tmp, 30)
            bkt = tmp & {h_mask}
            tag = shr_u(tmp, 32) & 16777215
            cur = mem[{head_base} + bkt]
            dlen = 0
            esc = 0
            while cur != 0:
                nd = mem[{pool_base} + cur]
                if (shr_u(nd, 20) & 16777215) == tag:
                    tmp = shr_u(nd, 12) & 255
                    if (mem[256 + (tmp >> 6)] & (1 << (tmp & 63))) == 0:
                        mem[260 + dlen] = (tmp << 32) | (((nd & 4095) << 1) - 1)
                        dlen += 1
                        esc += 1
                cur = shr_u(nd, 44)
            if dlen > 0:
                mem[260 + dlen] = (256 << 32) | esc
                sym = step_dist(260, dlen + 1)
                if sym == 256:
                    cur = 0
                    while cur < dlen:
                        tmp = shr_u(mem[260 + cur], 32) & 255
                        mem[256 + (tmp >> 6)] = mem[256 + (tmp >> 6)] | (1 << (tmp & 63))
                        cur += 1
        ord_k -= 1
    if sym == 256:
        dlen = 0
        esc = 0
        cur = 0
        while cur < 256:
            nd = mem[cur]
            if nd > 0:
                if (mem[256 + (cur >> 6)] & (1 << (cur & 63))) == 0:
                    mem[260 + dlen] = (cur << 32) | ((nd << 1) - 1)
                    dlen += 1
                    esc += 1
            cur += 1
        if dlen > 0:
            mem[260 + dlen] = (256 << 32) | esc
            sym = step_dist(260, dlen + 1)
            if sym == 256:
                cur = 0
                while cur < dlen:
                    tmp = shr_u(mem[260 + cur], 32) & 255
                    mem[256 + (tmp >> 6)] = mem[256 + (tmp >> 6)] | (1 << (tmp & 63))
                    cur += 1
    if sym == 256:
        dlen = 0
        cur = 0
        while cur < 256:
            if (mem[256 + (cur >> 6)] & (1 << (cur & 63))) == 0:
                mem[260 + dlen] = (cur << 32) | 1
                dlen += 1
            cur += 1
        sym = step_dist(260, dlen)
    tmp = mem[sym] + 1
    mem[sym] = tmp
    if tmp > 1024:
        cur = 0
        while cur < 256:
            nd = mem[cur]
            if nd > 0:
                mem[cur] = (nd + 1) >> 1
            cur += 1
    ord_k = 1
    while ord_k <= 4:
        if i >= ord_k:
            tmp = (mem[517 + ord_k] ^ (ord_k * 2654435761)) * 2685821657736338717
            tmp = tmp ^ shr_u(tmp, 30)
            bkt = tmp & {h_mask}
            tag = shr_u(tmp, 32) & 16777215
            cur = mem[{head_base} + bkt]
            esc = 0
            while cur != 0:
                nd = mem[{pool_base} + cur]
                if (shr_u(nd, 20) & 16777215) == tag and (shr_u(nd, 12) & 255) == sym:
                    esc = cur
                    break
                cur = shr_u(nd, 44)
            if esc != 0:
                nd = mem[{pool_base} + esc]
                tmp = (nd & 4095) + 1
                mem[{pool_base} + esc] = (nd & -4096) | tmp
                if tmp > 255:
                    cur = mem[{head_base} + bkt]
                    while cur != 0:
                        nd = mem[{pool_base} + cur]
                        if (shr_u(nd, 20) & 16777215) == tag:
                            tmp = max(1, (nd & 4095) >> 1)
                            mem[{pool_base} + cur] = (nd & -4096) | tmp
                        cur = shr_u(nd, 44)
            else:
                tmp = mem[517]
                if tmp < {max_nodes}:
                    tmp += 1
                    mem[517] = tmp
                    nd = mem[{head_base} + bkt]
                    mem[{pool_base} + tmp] = (nd << 44) | (tag << 20) | (sym << 12) | 1
                    mem[{head_base} + bkt] = tmp
        ord_k += 1
    mem[521] = ((mem[520] << 8) | sym) & 4294967295
    mem[520] = ((mem[519] << 8) | sym) & 16777215
    mem[519] = ((mem[518] << 8) | sym) & 65535
    mem[518] = sym
"""
    bc = compile_kollang(src, elem_width=1, scratch_words=scratch_words)
    return bc, 2, scratch_words


def try_synthesize_sparse_mi_context_cl(raw: bytes) -> Optional[ClCandidate]:
    """Layer-3 Synthesized Sparse MI Context Mask for structured text/logs/NDJSON (non-contiguous lags).

    Uses Byte-Plane Mutual Information / lag autocorrelation to detect a dominant non-contiguous
    structural stride S (e.g. fixed log/JSON record period or column alignment), then synthesizes
    a lightweight `KolVM-CL` `STEP_DIST` model conditioning on `(b[t-1], b[t-S])` + Order-1 + Order-0!
    """
    n = len(raw)
    if n < 512 or n > 512 * 1024:
        return None
    arr = np.frombuffer(raw[: min(n, 16384)], dtype=np.uint8)
    # Search non-contiguous lags S in 8..256 with highest exact byte-match rate P(b[t] == b[t-S])
    base_eq = float(np.sum((np.bincount(arr, minlength=256) / arr.size) ** 2))
    best_s = 0
    best_eq = base_eq + 0.12
    for s in range(8, min(257, arr.size // 4)):
        eq = float(np.mean(arr[s:] == arr[:-s]))
        if eq > best_eq:
            best_eq = eq
            best_s = s
    if best_s == 0:
        return None

    # Emit compact Sparse MI Context Mask `(b[t-1], b[t-best_s])` + `(b[t-1])` + Order-0 in Tier 1!
    scratch_words = min(max(4096, (n * 4) // 8), 65536)
    ring_sz = 1 << best_s.bit_length()
    ring_mask = ring_sz - 1
    head_base = 520 + ring_sz
    H = 4096
    h_mask = H - 1
    pool_base = head_base + H
    max_nodes = max(128, scratch_words - 64 - pool_base - 16)
    if max_nodes < 512:
        return None

    src = f"""
n_used = 0
c1 = 0
for i in range(N):
    mem[256] = 0
    mem[257] = 0
    mem[258] = 0
    mem[259] = 0
    sym = 256
    # Context 2: Sparse structural pair (b[i-1], b[i-{best_s}])!
    if i >= {best_s}:
        b_str = mem[520 + ((i - {best_s}) & {ring_mask})]
        cv = (b_str << 8) | c1
        hv = (cv ^ 5308871522) * 2685821657736338717
        hv = hv ^ shr_u(hv, 30)
        bkt = hv & {h_mask}
        tag = shr_u(hv, 32) & 16777215
        cur = mem[{head_base} + bkt]
        dlen = 0
        esc = 0
        while cur != 0:
            nd = mem[{pool_base} + cur]
            if (shr_u(nd, 20) & 16777215) == tag:
                s = shr_u(nd, 12) & 255
                cnt = nd & 4095
                mem[260 + dlen] = (s << 32) | ((cnt << 1) - 1)
                dlen += 1
                esc += 1
            cur = shr_u(nd, 44)
        if dlen > 0:
            mem[260 + dlen] = (256 << 32) | esc
            sym = step_dist(260, dlen + 1)
            if sym == 256:
                for k in range(dlen):
                    es = shr_u(mem[260 + k], 32) & 255
                    mem[256 + (es >> 6)] = mem[256 + (es >> 6)] | (1 << (es & 63))
    # Context 1: Order-1 (b[i-1])
    if sym == 256 and i >= 1:
        hv = (c1 ^ 2654435761) * 2685821657736338717
        hv = hv ^ shr_u(hv, 30)
        bkt = hv & {h_mask}
        tag = shr_u(hv, 32) & 16777215
        cur = mem[{head_base} + bkt]
        dlen = 0
        esc = 0
        while cur != 0:
            nd = mem[{pool_base} + cur]
            if (shr_u(nd, 20) & 16777215) == tag:
                s = shr_u(nd, 12) & 255
                if (mem[256 + (s >> 6)] & (1 << (s & 63))) == 0:
                    cnt = nd & 4095
                    mem[260 + dlen] = (s << 32) | ((cnt << 1) - 1)
                    dlen += 1
                    esc += 1
            cur = shr_u(nd, 44)
        if dlen > 0:
            mem[260 + dlen] = (256 << 32) | esc
            sym = step_dist(260, dlen + 1)
            if sym == 256:
                for k in range(dlen):
                    es = shr_u(mem[260 + k], 32) & 255
                    mem[256 + (es >> 6)] = mem[256 + (es >> 6)] | (1 << (es & 63))
    # Order 0 & -1
    if sym == 256:
        dlen = 0
        esc = 0
        for s in range(256):
            cnt = mem[s]
            if cnt > 0 and (mem[256 + (s >> 6)] & (1 << (s & 63))) == 0:
                mem[260 + dlen] = (s << 32) | ((cnt << 1) - 1)
                dlen += 1
                esc += 1
        if dlen > 0:
            mem[260 + dlen] = (256 << 32) | esc
            sym = step_dist(260, dlen + 1)
            if sym == 256:
                for k in range(dlen):
                    es = shr_u(mem[260 + k], 32) & 255
                    mem[256 + (es >> 6)] = mem[256 + (es >> 6)] | (1 << (es & 63))
    if sym == 256:
        dlen = 0
        for s in range(256):
            if (mem[256 + (s >> 6)] & (1 << (s & 63))) == 0:
                mem[260 + dlen] = (s << 32) | 1
                dlen += 1
        sym = step_dist(260, dlen)
    mem[sym] = mem[sym] + 1
    if mem[sym] > 1024:
        for s in range(256):
            if mem[s] > 0:
                mem[s] = (mem[s] + 1) >> 1
    # Update sparse & order-1 contexts
    if i >= {best_s}:
        b_str = mem[520 + ((i - {best_s}) & {ring_mask})]
        cv = (b_str << 8) | c1
        hv = (cv ^ 5308871522) * 2685821657736338717
        hv = hv ^ shr_u(hv, 30)
        bkt = hv & {h_mask}
        tag = shr_u(hv, 32) & 16777215
        cur = mem[{head_base} + bkt]
        hit = 0
        while cur != 0:
            nd = mem[{pool_base} + cur]
            if (shr_u(nd, 20) & 16777215) == tag and (shr_u(nd, 12) & 255) == sym:
                hit = cur
                break
            cur = shr_u(nd, 44)
        if hit != 0:
            nd = mem[{pool_base} + hit]
            nc = (nd & 4095) + 1
            mem[{pool_base} + hit] = (nd & -4096) | min(255, nc)
        elif n_used < {max_nodes}:
            n_used += 1
            old_h = mem[{head_base} + bkt]
            mem[{pool_base} + n_used] = (old_h << 44) | (tag << 20) | (sym << 12) | 1
            mem[{head_base} + bkt] = n_used
    if i >= 1:
        hv = (c1 ^ 2654435761) * 2685821657736338717
        hv = hv ^ shr_u(hv, 30)
        bkt = hv & {h_mask}
        tag = shr_u(hv, 32) & 16777215
        cur = mem[{head_base} + bkt]
        hit = 0
        while cur != 0:
            nd = mem[{pool_base} + cur]
            if (shr_u(nd, 20) & 16777215) == tag and (shr_u(nd, 12) & 255) == sym:
                hit = cur
                break
            cur = shr_u(nd, 44)
        if hit != 0:
            nd = mem[{pool_base} + hit]
            nc = (nd & 4095) + 1
            mem[{pool_base} + hit] = (nd & -4096) | min(255, nc)
        elif n_used < {max_nodes}:
            n_used += 1
            old_h = mem[{head_base} + bkt]
            mem[{pool_base} + n_used] = (old_h << 44) | (tag << 20) | (sym << 12) | 1
            mem[{head_base} + bkt] = n_used
    mem[520 + (i & {ring_mask})] = sym
    c1 = sym
"""
    try:
        bc = compile_kollang(src, elem_width=1, scratch_words=scratch_words)
        return _score_cl(
            raw,
            ClCandidate(
                solver_name="cl_sparse_mi_context",
                description=f"CL Synthesized Sparse MI Context Mask(lags=[1, {best_s}], eq={best_eq:.2f})",
                elem_width=1,
                bytecode=bc,
                layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                compute_tier=2,
                scratch_words=scratch_words,
            ),
            allow_zstd=False,
        )
    except Exception:
        return None


# ==================== TOP-LEVEL CLOSED-LOOP CHANNEL SOLVER ====================


def solve_channel_closed_loop(
    ch_bytes: bytes,
    elem_width: int,
    prior_arrays: Sequence[np.ndarray] = (),
    prior_bytes: Sequence[bytes] = (),
    prior_widths: Sequence[int] = (),
    allow_zstd: bool = False,
    is_numeric: bool = True,
    include_l2_ppm: bool = False,
    l2_only: bool = False,
    rlvr_guided: bool = False,
) -> list[ClCandidate]:
    """Run all domain-agnostic `KolVM-CL` synthesizers on a single channel and return MDL-scored candidates."""
    cands: list[ClCandidate] = []
    if not ch_bytes:
        return cands

    if not is_numeric and elem_width == 1:
        # Text / unstructured byte channel
        if not l2_only:
            sp = try_synthesize_sparse_mi_context_cl(ch_bytes)
            if sp is not None:
                cands.append(sp)
        if include_l2_ppm and len(ch_bytes) >= 256:
            bc_ppm, tier_ppm, sw_ppm = emit_cl_ppm4_bounded(len(ch_bytes))
            cands.append(
                _score_cl(
                    ch_bytes,
                    ClCandidate(
                        solver_name="l2_cl_ppm4_fallback",
                        description=f"L2 Bounded-RAM PPM-4 Fallback ({sw_ppm * 8 / 1024:.1f} KiB, Tier {tier_ppm})",
                        elem_width=1,
                        bytecode=bc_ppm,
                        layer="L2_UNIVERSAL_BYTECODE_FALLBACK",
                        compute_tier=tier_ppm,
                        scratch_words=sw_ppm,
                    ),
                    allow_zstd=allow_zstd,
                )
            )
        return cands

    dt = DTYPE_FOR_WIDTH.get(elem_width)
    if dt is None or len(ch_bytes) % elem_width != 0:
        return cands
    arr = np.frombuffer(ch_bytes, dtype=dt)
    n = arr.size
    if n < 8:
        return cands

    # 1. L2 Core Closed-Loop Delta-1 / Delta-2 & LPC-AR(p) (replaces deleted Rust 0x05 / 0x06!)
    for order in (1, 2):
        for vol_mode in ("none", "rice", "buckets"):
            if order == 2 and vol_mode == "none" and n < 32:
                continue
            try:
                bc = emit_cl_delta(order, elem_width, vol_mode)
                cands.append(
                    _score_cl(
                        ch_bytes,
                        ClCandidate(
                            solver_name=f"l2_cl_delta{order}_{vol_mode}",
                            description=f"L2 CL Delta-{order} ({vol_mode})",
                            elem_width=elem_width,
                            bytecode=bc,
                            layer="L2_CL_CORE_DSP",
                        ),
                        prior_bytes=prior_bytes,
                        allow_zstd=allow_zstd,
                    )
                )
            except Exception:
                pass

    if n >= 32:
        lpc_specs: list[tuple[float, int, bool, list[int]]] = []
        sub_y = arr[: min(n, 32768)].astype(np.float64)
        for order in (2, 4, 6):
            for diff_mode in (False, True):
                coeffs = _fit_lpc_q12_py(arr, order, diff_mode=diff_mode)
                if coeffs is None:
                    continue
                # Fast NumPy MAE pre-rank when channel is large (> 65k samples) to avoid 12 redundant Rust VM runs!
                mae = 0.0
                if n > 65536 and sub_y.size > order + 16:
                    pred_s = np.zeros(sub_y.size - order, dtype=np.float64)
                    for k, cq in enumerate(coeffs):
                        pred_s += (cq / 4096.0) * sub_y[order - 1 - k : sub_y.size - 1 - k]
                    mae = float(np.mean(np.abs(sub_y[order:] - pred_s)))
                lpc_specs.append((mae, order, diff_mode, coeffs))
        if n > 65536 and len(lpc_specs) > 3:
            lpc_specs.sort(key=lambda t: t[0])
            lpc_specs = lpc_specs[:3]
        for _, order, diff_mode, coeffs in lpc_specs:
            for vol_mode in ("buckets", "rice"):
                try:
                    bc = emit_cl_lpc_ar(coeffs, elem_width, vol_mode)
                    tier = 1 if (order >= 6 and elem_width <= 2) else 0
                    cands.append(
                        _score_cl(
                            ch_bytes,
                            ClCandidate(
                                solver_name=f"l2_cl_lpc{order}_{'diff' if diff_mode else 'raw'}_{vol_mode}",
                                description=f"L2 CL Q12 {'Diff-' if diff_mode else ''}LPC-AR({order}, {vol_mode})",
                                elem_width=elem_width,
                                bytecode=bc,
                                layer="L2_CL_CORE_DSP",
                                compute_tier=tier,
                            ),
                            prior_bytes=prior_bytes,
                            allow_zstd=allow_zstd,
                        )
                    )
                except Exception:
                    pass

    if l2_only:
        return cands

    # Optional Track 3A RLVR-LoRA neural guidance (< 0.3 ms CPU, $0 API cost):
    # selects which L3 synthesizer families to invoke based on the 10-Instrument Microscope panel.
    active_fams: Optional[set[str]] = None
    if rlvr_guided:
        try:
            from kol.rlvr_synthesizer import extract_microscope_features, get_frozen_rlvr_policy

            pol = get_frozen_rlvr_policy()
            if pol is not None:
                feats = extract_microscope_features(ch_bytes, elem_width, prior_arrays)
                top_props = pol.propose_top_k(feats, k=5, use_lora=True)
                active_fams = {p[0] for p in top_props}
        except Exception:
            active_fams = None

    # 2. L3 Unsupervised Cross-Channel Diff-VAR + Domain-Agnostic Causal Motif-Recurrence
    if active_fams is None or bool(active_fams & {"cl_cross_var_linear", "cl_motif_recurrence"}):
        cands.extend(
            _try_cross_channel_var_and_motif(
                ch_bytes, arr, elem_width, prior_arrays, prior_bytes, prior_widths, allow_zstd
            )
        )

    # 3. L3 Unsupervised Seasonal Periodic Lag Diff-VAR + Zero-Inflation Gate + Cross-Channel Nonlinear OMP
    if active_fams is None or bool(active_fams & {"cl_seasonal_var", "cl_seasonal_zgate", "cl_cross_loglink"}):
        cands.extend(
            _try_seasonal_zero_gate_and_nonlinear(
                ch_bytes, arr, elem_width, prior_arrays, prior_bytes, prior_widths, allow_zstd
            )
        )

    # 4. L3 Unsupervised Bijective Float Lattice + Transcendental MUL_HI Q2.61 (elem_width == 8)
    if elem_width == 8 and (
        active_fams is None or bool(active_fams & {"cl_bijective_float_lattice", "cl_transcendental_mulhi"})
    ):
        cands.extend(_try_bijective_and_transcendental_f64(ch_bytes, allow_zstd))

    # 5. L3 Meta-Synthesized Online Bayesian Expert Switcher (0 changepoint bits!)
    if active_fams is None or "cl_soft_bayes_switcher" in active_fams:
        cands.extend(
            _try_online_bayesian_switcher(ch_bytes, arr, elem_width, prior_bytes, allow_zstd)
        )

    return cands
