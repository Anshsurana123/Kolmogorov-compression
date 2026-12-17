"""Cross-channel causal unary-quadratic and bilinear law solver."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.optimize import least_squares

from kol.asm import emit_causal_bilinear, emit_causal_unary_quad
from .common import CAUSAL_DENOMS, SolverCandidate, _head_tail_indices, _score_candidate


def solve_causal_channel(
    ch_bytes: bytes,
    arr: np.ndarray,
    prior_arrays: Sequence[np.ndarray],
    prior_bytes: Sequence[bytes],
    elem_width: int = 4,
    prior_widths: Optional[Sequence[int]] = None,
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> list[SolverCandidate]:
    """Discover Cross-Channel Causal Laws `ch[c] = f(ch[0..c-1])` via robust L1 regression!

    Supports mixed channel widths (`prior_widths` in `{1, 2, 4, 8}`), Euclidean `//` consistency
    (`BUG-CODE-11`), and broader physical denominators (`1..10000`).
    """
    if not prior_arrays:
        return []

    n = arr.size
    if n < 16:
        return []
    p_widths = list(prior_widths) if prior_widths is not None else [4] * len(prior_arrays)

    # Filter prior channels that have the exact same element count `n`
    valid_priors = [
        (j, p_arr, p_widths[j])
        for j, p_arr in enumerate(prior_arrays)
        if p_arr.size == n and float(np.max(np.abs(p_arr.astype(np.float64)))) < 1e14
    ]
    if not valid_priors:
        return []

    sample_idx = _head_tail_indices(n, 2048)
    ys = arr[sample_idx].astype(np.float64)
    ys64 = arr[sample_idx].astype(np.int64)
    y_mad_base = float(np.median(np.abs(ys - np.median(ys)))) + 1e-6

    proposals: list[tuple[float, SolverCandidate]] = []

    # 1. Unary linear & quadratic causal laws: y ~ (a*x^2 + b*x + d) // scale
    for j, p_arr, pw in valid_priors:
        xj = p_arr[sample_idx].astype(np.float64)
        if float(np.std(xj)) < 1e-6:
            continue
        xj64 = p_arr[sample_idx].astype(np.int64)

        def res_lin(p: np.ndarray) -> np.ndarray:
            return (p[0] * xj + p[1]) - ys

        opt_l = least_squares(res_lin, np.array([1.0, 0.0]), loss="soft_l1", f_scale=5.0, max_nfev=60)
        pred_l = opt_l.x[0] * xj + opt_l.x[1]
        mad_l = float(np.median(np.abs(ys - pred_l)))
        if mad_l < 0.65 * y_mad_base:
            best_lin: Optional[tuple[float, SolverCandidate]] = None
            for scale in CAUSAL_DENOMS:
                b_i = int(round(opt_l.x[0] * scale))
                d_i = int(round(opt_l.x[1] * scale))
                if b_i == 0:
                    continue
                if abs(b_i) * int(np.max(np.abs(xj64)) + 1) + abs(d_i) > (1 << 60):
                    continue
                pred_int = (b_i * xj64 + d_i) // scale
                m_int = float(np.median(np.abs(ys64 - pred_int)))
                if m_int < 0.65 * y_mad_base and (best_lin is None or m_int < best_lin[0]):
                    best_lin = (
                        m_int,
                        SolverCandidate(
                            f"causal_lin_ch{j}_s{scale}",
                            f"ch_out = ({b_i}*ch[{j}] + {d_i}) // {scale}",
                            elem_width,
                            emit_causal_unary_quad(j, 0, b_i, d_i, scale, elem_width=elem_width, src_width=pw),
                        ),
                    )
            if best_lin is not None:
                proposals.append(best_lin)

        # Robust quadratic fit
        x_scale = float(np.max(np.abs(xj))) + 1.0
        xn = xj / x_scale

        def res_quad(p: np.ndarray) -> np.ndarray:
            return (p[0] * xn * xn + p[1] * xn + p[2]) - ys

        opt_q = least_squares(res_quad, np.array([0.0, 1.0, 0.0]), loss="soft_l1", f_scale=5.0, max_nfev=80)
        a_f = opt_q.x[0] / (x_scale * x_scale)
        b_f = opt_q.x[1] / x_scale
        d_f = opt_q.x[2]
        pred_q = a_f * xj * xj + b_f * xj + d_f
        mad_q = float(np.median(np.abs(ys - pred_q)))
        if mad_q < 0.5 * y_mad_base:
            max_x = int(np.max(np.abs(p_arr.astype(np.int64))))
            best_q: Optional[tuple[float, SolverCandidate]] = None
            for scale in (1, 10, 100, 1000, 10000):
                a_i = int(round(a_f * scale))
                b_i = int(round(b_f * scale))
                d_i = int(round(d_f * scale))
                if a_i == 0:
                    continue
                if abs(a_i) * max_x * max_x > (1 << 60):
                    continue
                pred_int = (a_i * xj64 * xj64 + b_i * xj64 + d_i) // scale
                m_int = float(np.median(np.abs(ys64 - pred_int)))
                if m_int < 0.5 * y_mad_base and (best_q is None or m_int < best_q[0]):
                    best_q = (
                        m_int,
                        SolverCandidate(
                            f"causal_quad_ch{j}_s{scale}",
                            f"ch_out = ({a_i}*ch[{j}]^2 + {b_i}*ch[{j}] + {d_i}) // {scale}",
                            elem_width,
                            emit_causal_unary_quad(j, a_i, b_i, d_i, scale, elem_width=elem_width, src_width=pw),
                        ),
                    )
            if best_q is not None:
                proposals.append(best_q)

    # 2. Bilinear / 2-Channel laws (cap pairs if M > 10 for O(1) speed)
    pair_priors = valid_priors[:10]
    for idx_a in range(len(pair_priors)):
        j, arr_j, wj = pair_priors[idx_a]
        xj = arr_j[sample_idx].astype(np.float64)
        if float(np.std(xj)) < 1e-6:
            continue
        sxj = float(np.max(np.abs(xj))) + 1.0
        xjn = xj / sxj
        xj64 = arr_j[sample_idx].astype(np.int64)
        max_xj = int(np.max(np.abs(arr_j.astype(np.int64))))

        for idx_b in range(idx_a + 1, len(pair_priors)):
            k, arr_k, wk = pair_priors[idx_b]
            xk = arr_k[sample_idx].astype(np.float64)
            if float(np.std(xk)) < 1e-6:
                continue
            sxk = float(np.max(np.abs(xk))) + 1.0
            xkn = xk / sxk

            def res_bi(p: np.ndarray) -> np.ndarray:
                return (p[0] * xjn * xkn + p[1] * xjn + p[2] * xkn + p[3]) - ys

            opt_b = least_squares(res_bi, np.zeros(4), loss="soft_l1", f_scale=5.0, max_nfev=90)
            cab_f = opt_b.x[0] / (sxj * sxk)
            ca_f = opt_b.x[1] / sxj
            cb_f = opt_b.x[2] / sxk
            c0_f = opt_b.x[3]
            pred_b = cab_f * xj * xk + ca_f * xj + cb_f * xk + c0_f
            mad_b = float(np.median(np.abs(ys - pred_b)))
            if mad_b < 0.5 * y_mad_base:
                xk64 = arr_k[sample_idx].astype(np.int64)
                max_xk = int(np.max(np.abs(arr_k.astype(np.int64))))
                best_bi: Optional[tuple[float, SolverCandidate]] = None
                for scale in (1, 10, 100, 1000, 10000):
                    cab_i = int(round(cab_f * scale))
                    ca_i = int(round(ca_f * scale))
                    cb_i = int(round(cb_f * scale))
                    c0_i = int(round(c0_f * scale))
                    if cab_i == 0 and ca_i == 0 and cb_i == 0:
                        continue
                    if abs(cab_i) * max_xj * max_xk > (1 << 60):
                        continue
                    pred_int = (cab_i * xj64 * xk64 + ca_i * xj64 + cb_i * xk64 + c0_i) // scale
                    m_int = float(np.median(np.abs(ys64 - pred_int)))
                    if m_int < 0.5 * y_mad_base and (best_bi is None or m_int < best_bi[0]):
                        best_bi = (
                            m_int,
                            SolverCandidate(
                                f"causal_bi_ch{j}_ch{k}_s{scale}",
                                f"ch_out = ({cab_i}*ch[{j}]*ch[{k}] + {ca_i}*ch[{j}] + {cb_i}*ch[{k}] + {c0_i}) // {scale}",
                                elem_width,
                                emit_causal_bilinear(
                                    j, k, cab_i, ca_i, cb_i, c0_i, scale, elem_width=elem_width, width_a=wj, width_b=wk
                                ),
                            ),
                        )
                if best_bi is not None:
                    proposals.append(best_bi)

    proposals.sort(key=lambda t: t[0])
    scored: list[SolverCandidate] = []
    for _, cand in proposals[:4]:
        scored.append(_score_candidate(ch_bytes, cand, prior_bytes, allow_v2=allow_v2, allow_zstd=allow_zstd))
    return scored
