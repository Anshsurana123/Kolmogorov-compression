"""Stage 3a: Classical Non-AI Solvers with RANSAC/L1 Fitting, Symbolic Residual Boosting,
and Cross-Channel Causal Law Discovery (Zero Hardcoded Dataset Knowledge).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from kol.asm import (
    emit_causal_bilinear_i32,
    emit_causal_unary_quad_i32,
    emit_constant_i32,
    emit_lcg_u32,
    emit_linear_rec2_u32,
    emit_multi_harmonic_i32,
    emit_poly_i32,
    to_fx,
)
from kol.bridge import eval_channel_bytes, predict_channel_bytes
from kol.microscope import try_detect_lcg_u32, try_detect_rec2_u32


@dataclass
class SolverCandidate:
    solver_name: str
    description: str
    elem_width: int
    bytecode: bytes
    eval_stats: Optional[dict] = None

    @property
    def total_bytes(self) -> int:
        if self.eval_stats and self.eval_stats.get("ok"):
            return int(self.eval_stats["total_bytes"])
        return 10**12


def _head_tail_indices(n: int, max_pts: int = 3072) -> np.ndarray:
    """Sample dense head + stride middle + tail so frequency/slope estimates never drift over N."""
    if n <= max_pts:
        return np.arange(n, dtype=np.int64)
    head = np.arange(0, 1200, dtype=np.int64)
    tail = np.arange(n - 600, n, dtype=np.int64)
    mid = np.linspace(1200, n - 601, max_pts - 1800, dtype=np.int64)
    return np.unique(np.concatenate([head, mid, tail]))


def _score_candidate(
    ch_bytes: bytes,
    cand: SolverCandidate,
    prior_bytes: Sequence[bytes] = (),
) -> SolverCandidate:
    cand.eval_stats = eval_channel_bytes(ch_bytes, cand.elem_width, cand.bytecode, prior_bytes)
    return cand


def solve_poly_ransac_l1(arr: np.ndarray) -> list[SolverCandidate]:
    """Robust median/RANSAC constant, linear, and quadratic integer polynomial solvers."""
    n = arr.size
    cands: list[SolverCandidate] = []
    if n < 4:
        return cands

    # 1. Constant (median)
    med_val = int(round(float(np.median(arr))))
    cands.append(
        SolverCandidate(
            "poly_const",
            f"y[i] = {med_val}",
            4,
            emit_constant_i32(med_val),
        )
    )

    # 2. Ultra-robust linear via median(diff) + median(y - slope*i)
    f = arr.astype(np.float64)
    idx = np.arange(n, dtype=np.float64)
    d1 = np.diff(f)
    slope_f = float(np.median(d1))
    slope_int = int(round(slope_f))
    intercept_int = int(round(float(np.median(f - slope_int * idx))))
    cands.append(
        SolverCandidate(
            "poly_linear_ransac",
            f"y[i] = {slope_int}*i + {intercept_int}",
            4,
            emit_poly_i32(intercept_int, slope_int, 0, 1),
        )
    )

    # 3. True 3-Point Deterministic RANSAC Quadratic + Normalized-Domain soft_l1 Polish!
    #    Normalizing u = x / N eliminates the 10^8 Jacobian ill-conditioning of unnormalized x^2.
    sample_idx = _head_tail_indices(n, 2048)
    xs = sample_idx.astype(np.float64)
    ys = f[sample_idx]
    n_f = float(max(n - 1, 1))
    us = xs / n_f  # u in [0, 1], condition number ~ 1!

    rng = np.random.default_rng(0)
    best_mad = float("inf")
    best_q_u = np.array([float(intercept_int), slope_f * n_f, 0.0], dtype=np.float64)
    # 40 deterministic spread triples spanning [0..N/3], [N/3..2N/3], [2N/3..N]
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

    # Test clean integer scales D in {1, 10, 100, 1000, 10000} and keep the lowest-MAD safe scale!
    best_quad_cand: Optional[tuple[float, SolverCandidate]] = None
    xs_i64 = sample_idx.astype(np.int64)
    ys_i64 = arr[sample_idx].astype(np.int64)
    for scale in (1, 10, 100, 1000, 10000):
        c2_i = int(round(c2_f * scale))
        c1_i = int(round(c1_f * scale))
        c0_i = int(round(c0_f * scale))
        if c2_i == 0 and scale > 1:
            continue
        max_mag = abs(c2_i) * (n * n) + abs(c1_i) * n + abs(c0_i)
        if max_mag >= (1 << 61):
            continue
        # KolVM DIV uses truncating integer division toward zero!
        num = c2_i * xs_i64 * xs_i64 + c1_i * xs_i64 + c0_i
        pred_trunc = np.trunc(num / float(scale)).astype(np.int64)
        mad_i = float(np.median(np.abs(ys_i64 - pred_trunc)))
        cand = SolverCandidate(
            f"poly_quad_ransac_s{scale}",
            f"y[i] = ({c2_i}*i^2 + {c1_i}*i + {c0_i}) / {scale}",
            4,
            emit_poly_i32(c0_i, c1_i, c2_i, scale),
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
    coeffs = np.polyfit(xs, ys, 2)  # [c2, c1, c0]
    c2_i, c1_i, c0_i = int(round(coeffs[0])), int(round(coeffs[1])), int(round(coeffs[2]))
    return SolverCandidate(
        "poly_quad_l2_naive",
        f"L2: y[i] = {c2_i}*i^2 + {c1_i}*i + {c0_i}",
        4,
        emit_poly_i32(c0_i, c1_i, c2_i, 1),
    )


def _fft_dominant_harmonic(signal: np.ndarray) -> Optional[tuple[float, float, float, float]]:
    """Return `(amp, omega, phi, snr)` of the strongest spectral peak using full-length 4x zero-padded
    Hann-windowed FFT + strictly main-lobe 1D Variable-Projection refinement.

    Zero-padding the full signal eliminates 1-cycle phase-aliasing sidelobes over long N (e.g. 25,000)!
    """
    n = signal.size
    win_n = min(n, 65536)
    raw_w = signal[:win_n].astype(np.float64)
    w_centered = raw_w - float(np.mean(raw_w))
    if float(np.std(w_centered)) < 1e-6:
        return None

    # 4x zero-padded Hann-windowed FFT locks peak inside +/- 0.125 of a full-length bin!
    hann = np.hanning(win_n)
    n_fft = 1 << (win_n * 4 - 1).bit_length()
    fft_vals = np.fft.rfft(w_centered * hann, n=n_fft)
    mags = np.abs(fft_vals)
    mags[0] = 0.0
    if mags.size < 4:
        return None
    peak_k = int(np.argmax(mags))
    med = float(np.median(mags)) + 1e-9
    snr = float(mags[peak_k] / med)
    if snr < 6.0 or peak_k == 0:
        return None

    omega_fft = 2.0 * math.pi * float(peak_k) / float(n_fft)
    # Main-lobe bracket strictly within +/- 0.65 * (2*pi / N) -> cannot jump onto adjacent sidelobe!
    half_lobe = 0.65 * (2.0 * math.pi / float(max(n, win_n)))
    w_lo = max(1e-7, omega_fft - half_lobe)
    w_hi = min(math.pi - 1e-6, omega_fft + half_lobe)

    idx_vp = _head_tail_indices(n, 2048)
    xs_vp = idx_vp.astype(np.float64)
    ys_vp = signal[idx_vp].astype(np.float64)
    ones = np.ones_like(xs_vp)

    def vp_loss(w_cand: float) -> float:
        A = np.column_stack([ones, np.sin(w_cand * xs_vp), np.cos(w_cand * xs_vp)])
        coef, *_ = np.linalg.lstsq(A, ys_vp, rcond=None)
        return float(np.mean(np.abs(A @ coef - ys_vp)))

    res = minimize_scalar(vp_loss, bounds=(w_lo, w_hi), method="bounded", options={"xatol": 1e-9})
    omega = float(res.x)

    A = np.column_stack([ones, np.sin(omega * xs_vp), np.cos(omega * xs_vp)])
    coef, *_ = np.linalg.lstsq(A, ys_vp, rcond=None)
    a_sin, a_cos = float(coef[1]), float(coef[2])
    amp = math.hypot(a_sin, a_cos)
    phi = math.atan2(a_cos, a_sin)
    return (amp, omega, phi, snr)


def solve_harmonics_boosted(
    ch_bytes: bytes,
    arr: np.ndarray,
    max_layers: int = 3,
) -> list[SolverCandidate]:
    """Hann-FFT + Variable-Projection + Joint Huber/L1 polishing + True KolVM Symbolic Residual Boosting!

    Layer 1 discovers the primary oscillation (+ optional linear drift).
    Layers 2–3 run the Error Microscope directly on the EXACT integer residual from Rust `KolVM`,
    and jointly micro-polish all harmonic parameters with `x_scale='jac'`, accepting each added
    harmonic strictly if total MDL bytes decrease!
    """
    n = arr.size
    if n < 32:
        return []

    sample_idx = _head_tail_indices(n, 3072)
    xs = sample_idx.astype(np.float64)
    ys_full = arr.astype(np.float64)
    ys = ys_full[sample_idx]

    # Estimate baseline offset + optional subtle linear drift robustly
    offset_init = float(np.median(ys))
    slope_init = 0.0
    if n >= 256:
        q = min(512, n // 4)
        slope_est = (float(np.median(ys_full[-q:])) - float(np.median(ys_full[:q]))) / float(n - q)
        if abs(slope_est * n) > 0.15 * float(np.std(ys_full)):
            slope_init = slope_est

    detrended = ys_full - (offset_init + slope_init * np.arange(n, dtype=np.float64))
    h1 = _fft_dominant_harmonic(detrended)
    if h1 is None:
        return []

    amp1, om1, phi1, _ = h1
    p0 = np.array([offset_init, slope_init, amp1, om1, phi1], dtype=np.float64)

    def res1(p: np.ndarray) -> np.ndarray:
        return (p[0] + p[1] * xs + p[2] * np.sin(p[3] * xs + p[4])) - ys

    opt1 = least_squares(res1, p0, loss="soft_l1", f_scale=5.0, x_scale="jac", max_nfev=120)
    off_cur, slope_cur, a1, w1, ph1 = [float(v) for v in opt1.x]
    if abs(slope_cur * n) < 2.0:
        slope_cur = 0.0

    harmonics: list[tuple[float, float, float]] = [(a1, w1, ph1)]
    code1 = emit_multi_harmonic_i32(int(round(off_cur)), harmonics, to_fx(slope_cur))
    best_cand = _score_candidate(
        ch_bytes,
        SolverCandidate(
            "harmonic_L1",
            f"1-harmonic CORDIC (w1={w1:.5f}, A1={a1:.1f}, off={int(round(off_cur))})",
            4,
            code1,
        ),
    )
    accepted = [best_cand]

    # Greedy MDL Symbolic Residual Boosting (Layers 2..max_layers)
    for layer in range(2, max_layers + 1):
        pred_bytes = predict_channel_bytes(len(ch_bytes), best_cand.bytecode)
        pred_i32 = np.frombuffer(pred_bytes, dtype="<i4")
        residual = (arr.astype(np.int64) - pred_i32.astype(np.int64)).astype(np.float64)

        hk = _fft_dominant_harmonic(residual)
        if hk is None or hk[3] < 8.0:
            break

        amp_k, om_k, phi_k, _ = hk
        # Jointly micro-polish offset + slope + all harmonics so coupled frequencies lock cleanly!
        p_init = [off_cur, slope_cur]
        for a_h, w_h, ph_h in harmonics:
            p_init.extend([a_h, w_h, ph_h])
        p_init.extend([amp_k, om_k, phi_k])

        def res_joint(p: np.ndarray) -> np.ndarray:
            pred = p[0] + p[1] * xs
            for m_idx in range(layer):
                base = 2 + 3 * m_idx
                pred = pred + p[base] * np.sin(p[base + 1] * xs + p[base + 2])
            return pred - ys

        opt_j = least_squares(
            res_joint,
            np.array(p_init, dtype=np.float64),
            loss="soft_l1",
            f_scale=4.0,
            x_scale="jac",
            max_nfev=150,
        )
        pj = [float(v) for v in opt_j.x]
        new_off = pj[0]
        new_slope = pj[1] if abs(pj[1] * n) >= 2.0 else 0.0
        new_harmonics = [
            (pj[2 + 3 * m_idx], pj[3 + 3 * m_idx], pj[4 + 3 * m_idx]) for m_idx in range(layer)
        ]

        code_k = emit_multi_harmonic_i32(int(round(new_off)), new_harmonics, to_fx(new_slope))
        cand_k = _score_candidate(
            ch_bytes,
            SolverCandidate(
                f"harmonic_boost_L{layer}",
                f"{layer}-layer boosted CORDIC harmonics",
                4,
                code_k,
            ),
        )
        # Strict monotone MDL acceptance rule!
        if cand_k.total_bytes < best_cand.total_bytes:
            harmonics = new_harmonics
            off_cur = new_off
            slope_cur = new_slope
            best_cand = cand_k
            accepted.append(cand_k)
        else:
            break

    return accepted


def solve_causal_channel(
    ch_bytes: bytes,
    arr: np.ndarray,
    prior_arrays: Sequence[np.ndarray],
    prior_bytes: Sequence[bytes],
) -> list[SolverCandidate]:
    """Discover Cross-Channel Causal Laws `ch[c] = f(ch[0..c-1])` via robust L1 regression!

    Tests unary linear/quadratic and bilinear product `ch[j] * ch[k]` templates across prior channels,
    pre-filters top candidates by L1 MAD, and scores winners via exact Rust `KolVM` MDL bytes.
    """
    if not prior_arrays:
        return []

    n = arr.size
    sample_idx = _head_tail_indices(n, 2048)
    ys = arr[sample_idx].astype(np.float64)
    y_mad_base = float(np.median(np.abs(ys - np.median(ys)))) + 1e-6

    proposals: list[tuple[float, SolverCandidate]] = []

    # 1. Unary linear & quadratic causal laws: y ~ (a*x^2 + b*x + d) / scale
    for j, p_arr in enumerate(prior_arrays):
        xj = p_arr[sample_idx].astype(np.float64)
        if float(np.std(xj)) < 1e-6:
            continue

        # Robust linear fit
        def res_lin(p: np.ndarray) -> np.ndarray:
            return (p[0] * xj + p[1]) - ys

        opt_l = least_squares(res_lin, np.array([1.0, 0.0]), loss="soft_l1", f_scale=5.0, max_nfev=60)
        pred_l = opt_l.x[0] * xj + opt_l.x[1]
        mad_l = float(np.median(np.abs(ys - pred_l)))
        if mad_l < 0.6 * y_mad_base:
            for scale in (1, 100, 1000):
                b_i = int(round(opt_l.x[0] * scale))
                d_i = int(round(opt_l.x[1] * scale))
                if b_i == 0:
                    continue
                pred_int = (b_i * p_arr[sample_idx].astype(np.int64) + d_i) // scale
                m_int = float(np.median(np.abs(arr[sample_idx].astype(np.int64) - pred_int)))
                if m_int < 0.6 * y_mad_base:
                    proposals.append(
                        (
                            m_int,
                            SolverCandidate(
                                f"causal_lin_ch{j}_s{scale}",
                                f"ch_out = ({b_i}*ch[{j}] + {d_i}) / {scale}",
                                4,
                                emit_causal_unary_quad_i32(j, 0, b_i, d_i, scale),
                            ),
                        )
                    )

        # Robust quadratic fit (catches Power = V^2 / R, kinetic energy, etc.)
        # Scale xj internally for numerical stability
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
            for scale in (1, 100, 1000, 10000):
                a_i = int(round(a_f * scale))
                b_i = int(round(b_f * scale))
                d_i = int(round(d_f * scale))
                if a_i == 0:
                    continue
                # Check i64 safety
                max_x = int(np.max(np.abs(p_arr.astype(np.int64))))
                if abs(a_i) * max_x * max_x > (1 << 60):
                    continue
                x_s64 = p_arr[sample_idx].astype(np.int64)
                pred_int = (a_i * x_s64 * x_s64 + b_i * x_s64 + d_i) // scale
                m_int = float(np.median(np.abs(arr[sample_idx].astype(np.int64) - pred_int)))
                if m_int < 0.5 * y_mad_base:
                    proposals.append(
                        (
                            m_int,
                            SolverCandidate(
                                f"causal_quad_ch{j}_s{scale}",
                                f"ch_out = ({a_i}*ch[{j}]^2 + {b_i}*ch[{j}] + {d_i}) / {scale}",
                                4,
                                emit_causal_unary_quad_i32(j, a_i, b_i, d_i, scale),
                            ),
                        )
                    )

    # 2. Bilinear / Physical Product & 2-Channel Linear laws: y ~ (c_ab*xj*xk + c_a*xj + c_b*xk + c_0) / D
    m_prior = len(prior_arrays)
    for j in range(m_prior):
        for k in range(j + 1, m_prior):
            xj = prior_arrays[j][sample_idx].astype(np.float64)
            xk = prior_arrays[k][sample_idx].astype(np.float64)
            if float(np.std(xj)) < 1e-6 or float(np.std(xk)) < 1e-6:
                continue
            sxj = float(np.max(np.abs(xj))) + 1.0
            sxk = float(np.max(np.abs(xk))) + 1.0
            xjn, xkn = xj / sxj, xk / sxk

            def res_bi(p: np.ndarray) -> np.ndarray:
                return (p[0] * xjn * xkn + p[1] * xjn + p[2] * xkn + p[3]) - ys

            opt_b = least_squares(res_bi, np.zeros(4), loss="soft_l1", f_scale=5.0, max_nfev=100)
            cab_f = opt_b.x[0] / (sxj * sxk)
            ca_f = opt_b.x[1] / sxj
            cb_f = opt_b.x[2] / sxk
            c0_f = opt_b.x[3]
            pred_b = cab_f * xj * xk + ca_f * xj + cb_f * xk + c0_f
            mad_b = float(np.median(np.abs(ys - pred_b)))
            if mad_b < 0.5 * y_mad_base:
                xj64 = prior_arrays[j][sample_idx].astype(np.int64)
                xk64 = prior_arrays[k][sample_idx].astype(np.int64)
                max_xj = int(np.max(np.abs(prior_arrays[j].astype(np.int64))))
                max_xk = int(np.max(np.abs(prior_arrays[k].astype(np.int64))))
                for scale in (1, 100, 1000, 10000):
                    cab_i = int(round(cab_f * scale))
                    ca_i = int(round(ca_f * scale))
                    cb_i = int(round(cb_f * scale))
                    c0_i = int(round(c0_f * scale))
                    if cab_i == 0 and ca_i == 0 and cb_i == 0:
                        continue
                    if abs(cab_i) * max_xj * max_xk > (1 << 60):
                        continue
                    pred_int = (cab_i * xj64 * xk64 + ca_i * xj64 + cb_i * xk64 + c0_i) // scale
                    m_int = float(np.median(np.abs(arr[sample_idx].astype(np.int64) - pred_int)))
                    if m_int < 0.5 * y_mad_base:
                        proposals.append(
                            (
                                m_int,
                                SolverCandidate(
                                    f"causal_bi_ch{j}_ch{k}_s{scale}",
                                    f"ch_out = ({cab_i}*ch[{j}]*ch[{k}] + {ca_i}*ch[{j}] + {cb_i}*ch[{k}] + {c0_i}) / {scale}",
                                    4,
                                    emit_causal_bilinear_i32(j, k, cab_i, ca_i, cb_i, c0_i, scale),
                                ),
                            )
                        )

    # Evaluate only the top-4 lowest-MAD causal candidates through real Rust KolVM for speed
    proposals.sort(key=lambda t: t[0])
    scored: list[SolverCandidate] = []
    for _, cand in proposals[:4]:
        scored.append(_score_candidate(ch_bytes, cand, prior_bytes))
    return scored


def solve_i32_channel_classical(
    ch_bytes: bytes,
    prior_arrays: Sequence[np.ndarray] = (),
    prior_bytes: Sequence[bytes] = (),
) -> tuple[SolverCandidate, list[SolverCandidate]]:
    """Run all general-purpose Classical Non-AI Solvers on an opaque `i32` channel,
    scoring every candidate by exact Rust `KolVM` + residual MDL byte length.
    """
    arr = np.frombuffer(ch_bytes, dtype="<i4")
    u32 = arr.view(np.uint32)
    scored: list[SolverCandidate] = []

    # 1. Fast exact algorithmic checks (LCG + Order-2 Modular Recurrence)
    lcg = try_detect_lcg_u32(u32)
    if lcg is not None:
        x0, a_mul, c_inc = lcg
        c = _score_candidate(
            ch_bytes,
            SolverCandidate(
                "lcg_u32",
                f"LCG: x0={x0}, a={a_mul}, c={c_inc} (mod 2^32)",
                4,
                emit_lcg_u32(x0, a_mul, c_inc),
            ),
            prior_bytes,
        )
        scored.append(c)
        if c.eval_stats and c.eval_stats.get("codec") == "EXACT_ZERO":
            return c, scored

    rec2 = try_detect_rec2_u32(u32)
    if rec2 is not None:
        x0, x1, alpha, beta, gamma = rec2
        c = _score_candidate(
            ch_bytes,
            SolverCandidate(
                "rec2_u32",
                f"Rec2: x[n]={alpha}*x[n-1]+{beta}*x[n-2]+{gamma} (mod 2^32)",
                4,
                emit_linear_rec2_u32(x0, x1, alpha, beta, gamma),
            ),
            prior_bytes,
        )
        scored.append(c)
        if c.eval_stats and c.eval_stats.get("codec") == "EXACT_ZERO":
            return c, scored

    # 2. Robust RANSAC/L1 Polynomial candidates
    for pc in solve_poly_ransac_l1(arr):
        scored.append(_score_candidate(ch_bytes, pc, prior_bytes))

    # 3. FFT Multi-Harmonic CORDIC + Symbolic Residual Boosting
    scored.extend(solve_harmonics_boosted(ch_bytes, arr, max_layers=3))

    # 4. Cross-Channel Causal Laws (if prior channels exist!)
    if prior_arrays:
        scored.extend(solve_causal_channel(ch_bytes, arr, prior_arrays, prior_bytes))

    best = min(scored, key=lambda c: c.total_bytes)
    return best, scored
