"""Polynomial (RANSAC/L1 & naive L2), piecewise-linear, and periodic-modulo solvers."""

from __future__ import annotations

from typing import Optional

import numpy as np
from scipy.optimize import least_squares

from kol.asm import emit_constant, emit_poly, emit_poly_i32
from kol.microscope import _detect_change_points, _detect_mod_period
from .common import (
    SolverCandidate,
    _emit_mod_affine,
    _emit_piecewise_linear,
    _head_tail_indices,
    _score_candidate,
)


def solve_poly_ransac_l1(arr: np.ndarray, elem_width: int = 4) -> list[SolverCandidate]:
    """Robust median/RANSAC constant, linear, and quadratic integer polynomial solvers (widths 1/2/4/8)."""
    n = arr.size
    cands: list[SolverCandidate] = []
    if n == 0:
        return cands

    # 1. Constant (median) — works even for n = 1, 2, 3! (fixes BUG-CODE-01)
    med_val = int(round(float(np.median(arr))))
    cands.append(
        SolverCandidate(
            "poly_const",
            f"y[i] = {med_val}",
            elem_width,
            emit_constant(med_val, elem_width),
        )
    )
    if n < 4:
        return cands

    # 2. Exact integer-safe linear via median(diff) + median(y - slope*i)
    #    Use int64 arithmetic so 64-bit Unix ms timestamps don't lose precision in float64!
    arr64 = arr.astype(np.int64)
    idx64 = np.arange(n, dtype=np.int64)
    d1_i64 = np.diff(arr64)
    slope_int = int(round(float(np.median(d1_i64))))
    if abs(slope_int) * n < (1 << 61):
        res_lin = arr64 - slope_int * idx64
        intercept_int = int(round(float(np.median(res_lin))))
        cands.append(
            SolverCandidate(
                "poly_linear_ransac",
                f"y[i] = {slope_int}*i + {intercept_int}",
                elem_width,
                emit_poly(intercept_int, slope_int, 0, 1, elem_width),
            )
        )

    # 3. True 3-Point Deterministic RANSAC Quadratic + Normalized-Domain soft_l1 Polish!
    #    Skip quadratic if values exceed float64 safe integer range (~2^50, e.g. sortable f64).
    if float(np.max(np.abs(arr.astype(np.float64)))) > 1e15:
        return cands

    f = arr.astype(np.float64)
    slope_f = float(np.median(np.diff(f)))
    sample_idx = _head_tail_indices(n, 2048)
    xs = sample_idx.astype(np.float64)
    ys = f[sample_idx]
    n_f = float(max(n - 1, 1))
    us = xs / n_f

    rng = np.random.default_rng(0)
    best_mad = float("inf")
    best_q_u = np.array([float(np.median(ys)), slope_f * n_f, 0.0], dtype=np.float64)
    m_s = sample_idx.size
    if m_s >= 12:
        for _ in range(40):
            i0 = int(rng.integers(0, m_s // 3))
            i1 = int(rng.integers(m_s // 3, (2 * m_s) // 3))
            i2 = int(rng.integers((2 * m_s) // 3, m_s))
            u0, u1, u2 = us[i0], us[i1], us[i2]
            V = np.array([[1.0, u0, u0 * u0], [1.0, u1, u1 * u1], [1.0, u2, u2 * u2]])
            if abs(float(np.linalg.det(V))) < 1e-9:
                continue
            coef_u = np.linalg.solve(V, np.array([ys[i0], ys[i1], ys[i2]]))
            pred_u = coef_u[0] + coef_u[1] * us + coef_u[2] * us * us
            mad = float(np.median(np.abs(ys - pred_u)))
            if mad < best_mad:
                best_mad = mad
                best_q_u = coef_u

    def res_fn_u(p: np.ndarray) -> np.ndarray:
        return (p[0] + p[1] * us + p[2] * us * us) - ys

    opt = least_squares(res_fn_u, best_q_u, loss="soft_l1", f_scale=2.0, x_scale="jac", max_nfev=120)
    c0_f = float(opt.x[0])
    c1_f = float(opt.x[1]) / n_f
    c2_f = float(opt.x[2]) / (n_f * n_f)

    # Use Python `//` matching KolVM `Op.DIV_EUCLID` cleanly (fixes BUG-CODE-11!)
    best_quad_cand: Optional[tuple[float, SolverCandidate]] = None
    xs_i64 = sample_idx.astype(np.int64)
    ys_i64 = arr64[sample_idx]
    for scale in (1, 10, 100, 1000, 10000):
        c2_i = int(round(c2_f * scale))
        c1_i = int(round(c1_f * scale))
        c0_i = int(round(c0_f * scale))
        if c2_i == 0 and scale > 1:
            continue
        max_mag = abs(c2_i) * (n * n) + abs(c1_i) * n + abs(c0_i)
        if max_mag >= (1 << 61):
            continue
        num = c2_i * xs_i64 * xs_i64 + c1_i * xs_i64 + c0_i
        pred_euclid = num // scale
        mad_i = float(np.median(np.abs(ys_i64 - pred_euclid)))
        cand = SolverCandidate(
            f"poly_quad_ransac_s{scale}",
            f"y[i] = ({c2_i}*i^2 + {c1_i}*i + {c0_i}) // {scale}",
            elem_width,
            emit_poly(c0_i, c1_i, c2_i, scale, elem_width),
        )
        if best_quad_cand is None or mad_i < best_quad_cand[0]:
            best_quad_cand = (mad_i, cand)
    if best_quad_cand is not None:
        cands.append(best_quad_cand[1])

    return cands

def solve_poly_l2_naive(arr: np.ndarray) -> SolverCandidate:
    """Naive L2 least-squares polynomial (used strictly for L1/RANSAC vs. L2 ablation!)."""
    n = arr.size
    xs = np.arange(n, dtype=np.float64)
    ys = arr.astype(np.float64)
    coeffs = np.polyfit(xs, ys, 2)
    c2_i, c1_i, c0_i = int(round(coeffs[0])), int(round(coeffs[1])), int(round(coeffs[2]))
    return SolverCandidate(
        "poly_quad_l2_naive",
        f"L2: y[i] = {c2_i}*i^2 + {c1_i}*i + {c0_i}",
        4,
        emit_poly_i32(c0_i, c1_i, c2_i, 1),
    )

def solve_piecewise_linear(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int = 4,
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> list[SolverCandidate]:
    """Detect 1..=2 regime change-points and fit exact piecewise linear `m_s*i + b_s` segments."""
    n = arr.size
    if n < 128 or not allow_v2:
        return []
    f = arr.astype(np.float64)
    if float(np.max(np.abs(f))) > 1e14:
        return []

    cps = _detect_change_points(f, max_points=2)
    if not cps:
        return []

    arr64 = arr.astype(np.int64)
    idx64 = np.arange(n, dtype=np.int64)

    def _fit_line(lo: int, hi: int) -> tuple[int, int]:
        seg = arr64[lo:hi]
        if seg.size < 4:
            return (0, int(seg[0]) if seg.size else 0)
        d1 = np.diff(seg)
        m = int(round(float(np.median(d1))))
        b = int(round(float(np.median(seg - m * idx64[lo:hi]))))
        return (m, b)

    cands: list[SolverCandidate] = []
    # Try single best breakpoint first (refining exact integer index via L1 prefix/suffix DP!)
    for rough_cp in cps[:2]:
        margin = max(16, min(128, rough_cp // 4, (n - rough_cp) // 4))
        if rough_cp - margin < 8 or rough_cp + margin > n - 8:
            continue
        m1, b1 = _fit_line(0, rough_cp - margin)
        m2, b2 = _fit_line(rough_cp + margin, n)
        if m1 == m2 and abs(b1 - b2) < 4:
            continue

        # Exact integer breakpoint search within +/- 512 around rough_cp
        lo_s = max(1, rough_cp - 512)
        hi_s = min(n - 1, rough_cp + 512)
        sub_i = idx64[lo_s:hi_s]
        sub_y = arr64[lo_s:hi_s]
        e1 = np.abs(sub_y - (m1 * sub_i + b1)).astype(np.float64)
        e2 = np.abs(sub_y - (m2 * sub_i + b2)).astype(np.float64)
        # Cost of switching at local offset k: sum(e1[:k]) + sum(e2[k:])
        prefix1 = np.concatenate([[0.0], np.cumsum(e1)])
        suffix2 = np.concatenate([np.cumsum(e2[::-1])[::-1], [0.0]])
        best_k = int(np.argmin(prefix1 + suffix2))
        t_bp = lo_s + best_k
        if not (4 <= t_bp <= n - 4):
            continue

        # Re-fit cleanly on exact split [0..t_bp) and [t_bp..n)
        m1, b1 = _fit_line(0, t_bp)
        m2, b2 = _fit_line(t_bp, n)
        code = _emit_piecewise_linear([(t_bp, m1, b1), (n, m2, b2)], elem_width=elem_width)
        cands.append(
            _score_candidate(
                ch_bytes,
                SolverCandidate(
                    "piecewise_linear_2seg",
                    f"i<{t_bp}: {m1}*i+{b1} else {m2}*i+{b2}",
                    elem_width,
                    code,
                ),
                allow_v2=allow_v2,
                allow_zstd=allow_zstd,
            )
        )

    # If 2 distinct breakpoints were found, also try a 3-segment piecewise linear fit!
    if len(cps) >= 2 and cps[1] - cps[0] >= 64:
        t1, t2 = cps[0], cps[1]
        m1, b1 = _fit_line(0, max(8, t1 - 32))
        m2, b2 = _fit_line(min(t1 + 32, t2 - 8), max(t1 + 40, t2 - 32))
        m3, b3 = _fit_line(min(n - 8, t2 + 32), n)
        code3 = _emit_piecewise_linear([(t1, m1, b1), (t2, m2, b2), (n, m3, b3)], elem_width=elem_width)
        cands.append(
            _score_candidate(
                ch_bytes,
                SolverCandidate(
                    "piecewise_linear_3seg",
                    f"3-seg linear split at {t1}, {t2}",
                    elem_width,
                    code3,
                ),
                allow_v2=allow_v2,
                allow_zstd=allow_zstd,
            )
        )

    return cands

def solve_periodic_mod(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int = 4,
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> list[SolverCandidate]:
    """Detect exact periodic modulo sawtooth `y[i] = base + slope * (i % P)` (e.g., Scenario 16)."""
    p = _detect_mod_period(arr)
    if p is None or p < 2:
        return []
    sub = arr[: min(arr.size, p * 4)].astype(np.int64)
    xs = np.arange(sub.size, dtype=np.int64) % p
    # Check if y[i] is affine in (i % p)
    d1 = np.diff(sub[:p])
    slope = int(round(float(np.median(d1))))
    base = int(round(float(np.median(sub - slope * xs))))
    pred = base + slope * xs
    if float(np.mean(pred == sub)) < 0.90:
        return []
    code = _emit_mod_affine(base, slope, p, elem_width=elem_width)
    return [
        _score_candidate(
            ch_bytes,
            SolverCandidate("periodic_mod_affine", f"y[i] = {base} + {slope}*(i % {p})", elem_width, code),
            allow_v2=allow_v2,
            allow_zstd=allow_zstd,
        )
    ]
