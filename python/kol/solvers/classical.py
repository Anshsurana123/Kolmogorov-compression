"""Stage 3a: Classical Non-AI Solvers with RANSAC/L1 Fitting, Symbolic Residual Boosting,
Non-Stationary Physical Models (Piecewise, Chirp, Damped, Phase-Jump, Rectified),
Multi-Width Support (`u8/i16/i32/i64`), and Cross-Channel Causal Law Discovery.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from kol.asm import (
    FX_HALF,
    Asm,
    Op,
    emit_causal_bilinear,
    emit_causal_unary_quad,
    emit_chirp,
    emit_constant,
    emit_damped_harmonic,
    emit_lcg_u32,
    emit_lcg_u64,
    emit_linear_rec2_u32,
    emit_multi_harmonic,
    emit_poly,
    emit_poly_i32,
    encode_i32,
    to_fx,
)
from kol.bridge import eval_channel_bytes, predict_channel_bytes
from kol.microscope import (
    _detect_change_points,
    _detect_mod_period,
    try_detect_lcg_u32_ext,
    try_detect_lcg_u64,
    try_detect_rec2_u32,
)

DTYPE_FOR_WIDTH = {1: np.uint8, 2: "<i2", 4: "<i4", 8: "<i8"}
CAUSAL_DENOMS = (1, 2, 4, 8, 10, 12, 16, 60, 100, 256, 1000, 1024, 3600, 10000)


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
    head_n = min(1200, max_pts // 3)
    tail_n = min(600, max_pts // 5)
    mid_n = max(1, max_pts - head_n - tail_n)
    head = np.arange(0, head_n, dtype=np.int64)
    tail = np.arange(n - tail_n, n, dtype=np.int64)
    mid = np.linspace(head_n, n - tail_n - 1, mid_n, dtype=np.int64)
    return np.unique(np.concatenate([head, mid, tail]))


def _fx_safe(offset: float, amp: float = 0.0) -> bool:
    """Ensure offset and amplitude fit cleanly inside signed I32F32 (`|v| < 2^30`)."""
    return math.isfinite(offset) and math.isfinite(amp) and abs(offset) < (1 << 30) and abs(amp) < (1 << 30)


def _score_candidate(
    ch_bytes: bytes,
    cand: SolverCandidate,
    prior_bytes: Sequence[bytes] = (),
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> SolverCandidate:
    cand.eval_stats = eval_channel_bytes(
        ch_bytes,
        cand.elem_width,
        cand.bytecode,
        prior_bytes,
        allow_v2=allow_v2,
        allow_zstd=allow_zstd,
    )
    return cand


# ==================== EXTRA COMPACT BYTECODE EMITTERS FOR NON-STATIONARY MODELS ====================


def _emit_piecewise_linear(
    segments: Sequence[tuple[int, int, int]],  # [(end_idx_excl, slope, intercept), ...]
    elem_width: int = 4,
) -> bytes:
    """Emit piecewise linear `y[i] = m_s * i + b_s` across 2..=3 segments (compact register-only)."""
    # For 2 segments split at `t1`: `y[i] = m1*i + b1` if `i < t1` else `m2*i + b2`
    a = Asm()
    a.out_count(0, 1, elem_width)  # r0 = N

    def body(b: Asm) -> None:
        b.load_imm(1, 0)  # i
        b.load_imm(2, 1)  # const 1
        # Emit sequential loops for each segment: `for i in prev..min(end_s, N)`
        prev = 0
        for seg_idx, (end_s, slope, intercept) in enumerate(segments):
            is_last = seg_idx == len(segments) - 1
            if is_last:
                b.mov(3, 0)  # seg_end = N
            else:
                b.load_imm(3, end_s)
                b.alu3(Op.MIN, 3, 3, 0)
            # Skip segment if i >= seg_end
            b.alu3(Op.CMP_LT, 7, 1, 3)
            # Compute y_cur = slope * prev + intercept (recurrence y += slope!)
            seg_body = Asm()
            seg_body.load_imm(4, slope * prev + intercept)
            seg_body.load_imm(5, slope)
            lp = seg_body.pos
            seg_body.emit_elem(4, elem_width)
            seg_body.alu3(Op.ADD, 4, 4, 5)
            seg_body.alu3(Op.ADD, 1, 1, 2)
            seg_body.alu3(Op.CMP_LT, 7, 1, 3)
            seg_body.jnz_back_to(7, lp)
            sb = seg_body.build()
            b.code.append(Op.JZ)
            b.code.append(7)
            b.code.extend(encode_i32(len(sb)))
            b.code.extend(sb)
            prev = end_s

    return a.build_with_zero_guard(0, body)


def _emit_phase_jump_harmonic(
    offset: int,
    amp: float,
    omega: float,
    phi_left: float,
    t_drop: int,
    delta_phi: float,
    elem_width: int = 4,
) -> bytes:
    """Emit 1-harmonic wave with an exact phase step `delta_phi` at index `t_drop` (packet drop)."""
    a = Asm()
    a.out_count(0, 1, elem_width)  # r0 = N

    def body(b: Asm) -> None:
        b.load_imm(1, 0)  # i
        b.load_imm(2, (offset << 32) + FX_HALF)
        b.load_imm(3, to_fx(phi_left))  # phase
        b.load_imm(4, to_fx(omega))  # d_phase
        b.load_imm(5, to_fx(amp))
        b.load_imm(6, t_drop)
        b.load_imm(7, to_fx(delta_phi))
        b.load_imm(8, 32)
        b.load_imm(9, 1)
        lp = b.pos
        # if i == t_drop: phase += delta_phi
        b.alu3(Op.CMP_EQ, 12, 1, 6)
        b.code.append(Op.JZ)
        b.code.append(12)
        b.code.extend(encode_i32(4))  # skip single 4-byte ADD(3, 3, 7)
        b.alu3(Op.ADD, 3, 3, 7)
        b.unary(Op.FX_SIN, 10, 3)
        b.alu3(Op.FX_MUL, 10, 10, 5)
        b.alu3(Op.ADD, 10, 10, 2)
        b.alu3(Op.SHR, 10, 10, 8)
        b.emit_elem(10, elem_width)
        b.alu3(Op.ADD, 3, 3, 4)
        b.alu3(Op.ADD, 1, 1, 9)
        b.alu3(Op.CMP_LT, 13, 1, 0)
        b.jnz_back_to(13, lp)

    return a.build_with_zero_guard(0, body)


def _emit_mod_affine(base: int, slope: int, period: int, elem_width: int = 4) -> bytes:
    """Emit periodic sawtooth `y[i] = base + slope * (i % period)`."""
    a = Asm()
    a.out_count(0, 1, elem_width)  # r0 = N

    def body(b: Asm) -> None:
        b.load_imm(1, 0)  # i
        b.load_imm(2, base)
        b.load_imm(3, slope)
        b.load_imm(4, period)
        b.load_imm(5, 1)
        lp = b.pos
        b.alu3(Op.MOD, 6, 1, 4)
        if slope != 1:
            b.alu3(Op.MUL, 6, 6, 3)
        b.alu3(Op.ADD, 6, 6, 2)
        b.emit_elem(6, elem_width)
        b.alu3(Op.ADD, 1, 1, 5)
        b.alu3(Op.CMP_LT, 7, 1, 0)
        b.jnz_back_to(7, lp)

    return a.build_with_zero_guard(0, body)


# ==================== POLYNOMIAL SOLVERS (ALL WIDTHS) ====================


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


# ==================== HARMONIC SOLVERS WITH PROGRESSIVE HORIZON LOCKING ====================


def _fft_dominant_harmonic(signal: np.ndarray) -> Optional[tuple[float, float, float, float]]:
    """Return `(amp, omega, phi, snr)` of the strongest spectral peak using 4x zero-padded
    Hann-windowed FFT + Progressive Horizon-Locking Variable-Projection refinement!

    Fixes BUG-CODE-07: Stage 1 locks strictly within the `win_n` main lobe `+/- 0.65 * 2*pi/win_n`,
    then expands the horizon `H -> min(n, 4*H)` iteratively so `omega` converges to `< 1e-9 rad/sample`
    with zero sidelobe aliasing even at `N >= 1,000,000`!
    """
    n = signal.size
    if n < 16:
        return None
    win_n = min(n, 65536)
    raw_w = signal[:win_n].astype(np.float64)
    w_centered = raw_w - float(np.mean(raw_w))
    if float(np.std(w_centered)) < 1e-6:
        return None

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

    omega = 2.0 * math.pi * float(peak_k) / float(n_fft)

    def _refine_on_horizon(w_center: float, h_cur: int) -> tuple[float, float, float]:
        # Bracket strictly inside +/- 0.45 * (2*pi / h_cur) -> strictly unimodal main lobe at h_cur!
        half_lobe = 0.45 * (2.0 * math.pi / float(h_cur))
        w_lo = max(1e-8, w_center - half_lobe)
        w_hi = min(math.pi - 1e-6, w_center + half_lobe)

        idx_vp = _head_tail_indices(h_cur, 1536)
        xs_vp = idx_vp.astype(np.float64)
        ys_vp = signal[idx_vp].astype(np.float64)
        ones = np.ones_like(xs_vp)

        def vp_loss(w_cand: float) -> float:
            A = np.column_stack([ones, np.sin(w_cand * xs_vp), np.cos(w_cand * xs_vp)])
            coef, *_ = np.linalg.lstsq(A, ys_vp, rcond=None)
            return float(np.mean(np.abs(A @ coef - ys_vp)))

        xatol = min(1e-9, 0.005 / float(h_cur))
        res = minimize_scalar(vp_loss, bounds=(w_lo, w_hi), method="bounded", options={"xatol": xatol})
        w_opt = float(res.x)

        A = np.column_stack([ones, np.sin(w_opt * xs_vp), np.cos(w_opt * xs_vp)])
        coef, *_ = np.linalg.lstsq(A, ys_vp, rcond=None)
        a_sin, a_cos = float(coef[1]), float(coef[2])
        return w_opt, math.hypot(a_sin, a_cos), math.atan2(a_cos, a_sin)

    # Stage 1: lock on `win_n` (4x zero-padded FFT is already within +/-0.125 bin of true omega!)
    h_cur = win_n
    omega, amp, phi = _refine_on_horizon(omega, h_cur)

    # Stage 2..K: progressively expand horizon 3x at a time up to full `n` (always strictly inside main lobe!)
    while h_cur < n:
        h_cur = min(n, h_cur * 3)
        omega, amp, phi = _refine_on_horizon(omega, h_cur)

    return (amp, omega, phi, snr)


def solve_harmonics_boosted(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int = 4,
    max_layers: int = 3,
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> list[SolverCandidate]:
    """Hann-FFT + Progressive Variable-Projection + Joint Huber/L1 + KolVM Symbolic Residual Boosting."""
    n = arr.size
    if n < 32:
        return []

    ys_full = arr.astype(np.float64)
    if not np.all(np.isfinite(ys_full)) or float(np.max(np.abs(ys_full))) > (1 << 29):
        return []

    sample_idx = _head_tail_indices(n, 3072)
    xs = sample_idx.astype(np.float64)
    ys = ys_full[sample_idx]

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
    if not _fx_safe(offset_init, amp1):
        return []
    p0 = np.array([offset_init, slope_init, amp1, om1, phi1], dtype=np.float64)

    def res1(p: np.ndarray) -> np.ndarray:
        return (p[0] + p[1] * xs + p[2] * np.sin(p[3] * xs + p[4])) - ys

    opt1 = least_squares(res1, p0, loss="soft_l1", f_scale=5.0, x_scale="jac", max_nfev=120)
    off_cur, slope_cur, a1, w1, ph1 = [float(v) for v in opt1.x]
    if abs(slope_cur * n) < 2.0:
        slope_cur = 0.0
    if not _fx_safe(off_cur, a1):
        return []

    harmonics: list[tuple[float, float, float]] = [(a1, w1, ph1)]
    code1 = emit_multi_harmonic(int(round(off_cur)), harmonics, to_fx(slope_cur), elem_width=elem_width)
    best_cand = _score_candidate(
        ch_bytes,
        SolverCandidate(
            "harmonic_L1",
            f"1-harmonic (w1={w1:.5f}, A1={a1:.1f}, off={int(round(off_cur))})",
            elem_width,
            code1,
        ),
        allow_v2=allow_v2,
        allow_zstd=allow_zstd,
    )
    accepted = [best_cand]

    dt = DTYPE_FOR_WIDTH[elem_width]
    vm_ver = 2 if allow_v2 else 1

    # Greedy MDL Symbolic Residual Boosting (Layers 2..max_layers)
    for layer in range(2, max_layers + 1):
        pred_bytes = predict_channel_bytes(len(ch_bytes), best_cand.bytecode, vm_version=vm_ver)
        pred_arr = np.frombuffer(pred_bytes, dtype=dt)
        residual = (arr.astype(np.int64) - pred_arr.astype(np.int64)).astype(np.float64)

        hk = _fft_dominant_harmonic(residual)
        if hk is None or hk[3] < 8.0:
            break

        amp_k, om_k, phi_k, _ = hk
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
        if not all(_fx_safe(new_off, h[0]) for h in new_harmonics):
            break

        code_k = emit_multi_harmonic(int(round(new_off)), new_harmonics, to_fx(new_slope), elem_width=elem_width)
        cand_k = _score_candidate(
            ch_bytes,
            SolverCandidate(
                f"harmonic_boost_L{layer}",
                f"{layer}-layer boosted harmonics",
                elem_width,
                code_k,
            ),
            allow_v2=allow_v2,
            allow_zstd=allow_zstd,
        )
        if cand_k.total_bytes < best_cand.total_bytes:
            harmonics = new_harmonics
            off_cur = new_off
            slope_cur = new_slope
            best_cand = cand_k
            accepted.append(cand_k)
        else:
            break

    return accepted


# ==================== NON-STATIONARY & PHYSICAL SIGNAL SOLVERS ====================


def solve_rectified_harmonic(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int = 4,
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> list[SolverCandidate]:
    """Fit floor-clamped / half-wave rectified periodic signals `max(floor, off + sum A_k*sin(w_k*i+p_k))`
    (e.g., diurnal solar radiation clamped at 0 overnight, rectified AC waveforms)."""
    n = arr.size
    if n < 64 or not allow_v2:
        return []
    floor_val = int(np.min(arr))
    floor_frac = float(np.mean(arr == floor_val))
    if floor_frac < 0.25 or floor_frac > 0.95:
        return []
    ys_full = arr.astype(np.float64)
    if float(np.max(np.abs(ys_full))) > (1 << 29):
        return []

    h1 = _fft_dominant_harmonic(ys_full)
    if h1 is None or h1[3] < 8.0:
        return []
    amp1, w1, phi1, _ = h1
    sample_idx = _head_tail_indices(n, 2048)
    xs = sample_idx.astype(np.float64)
    ys = ys_full[sample_idx]
    fl_f = float(floor_val)

    # Fit 1-harmonic rectified wave first
    p0 = np.array([fl_f - 0.1 * amp1, amp1 * 1.4, w1, phi1], dtype=np.float64)

    def res_r1(p: np.ndarray) -> np.ndarray:
        pred = np.maximum(fl_f, p[0] + p[1] * np.sin(p[2] * xs + p[3]))
        return pred - ys

    opt1 = least_squares(res_r1, p0, loss="soft_l1", f_scale=5.0, x_scale="jac", max_nfev=120)
    off1, a1, w_opt, ph1 = [float(v) for v in opt1.x]
    cands: list[SolverCandidate] = []
    if _fx_safe(off1, a1):
        code1 = emit_multi_harmonic(
            int(round(off1)), [(a1, w_opt, ph1)], 0, elem_width=elem_width, rectify_floor=floor_val
        )
        c1 = _score_candidate(
            ch_bytes,
            SolverCandidate("rectified_harmonic_1", f"max({floor_val}, 1-harm w={w_opt:.5f})", elem_width, code1),
            allow_v2=allow_v2,
            allow_zstd=allow_zstd,
        )
        cands.append(c1)

        # Also test 2nd harmonic (e.g., diurnal + annual modulation for solar radiation!)
        p2_0 = np.array([off1, a1, w_opt, ph1, 0.25 * a1, w_opt / 365.0 if w_opt > 0.05 else 2.0 * w_opt, 0.0])

        def res_r2(p: np.ndarray) -> np.ndarray:
            pred = np.maximum(fl_f, p[0] + p[1] * np.sin(p[2] * xs + p[3]) + p[4] * np.sin(p[5] * xs + p[6]))
            return pred - ys

        opt2 = least_squares(res_r2, p2_0, loss="soft_l1", f_scale=5.0, x_scale="jac", max_nfev=120)
        off2, a2_1, w2_1, ph2_1, a2_2, w2_2, ph2_2 = [float(v) for v in opt2.x]
        if _fx_safe(off2, max(abs(a2_1), abs(a2_2))):
            code2 = emit_multi_harmonic(
                int(round(off2)),
                [(a2_1, w2_1, ph2_1), (a2_2, w2_2, ph2_2)],
                0,
                elem_width=elem_width,
                rectify_floor=floor_val,
            )
            cands.append(
                _score_candidate(
                    ch_bytes,
                    SolverCandidate("rectified_harmonic_2", f"max({floor_val}, 2-harm)", elem_width, code2),
                    allow_v2=allow_v2,
                    allow_zstd=allow_zstd,
                )
            )
    return cands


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


def solve_damped_harmonic(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int = 4,
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> list[SolverCandidate]:
    """Fit exponentially damped oscillation `y[i] = off + A * exp(-d*i) * sin(w*i + phi)` via `FX_EXP`."""
    n = arr.size
    if n < 128 or not allow_v2:
        return []
    f = arr.astype(np.float64)
    if float(np.max(np.abs(f))) > (1 << 29):
        return []

    # Check if signal decays strongly from front quarter to back quarter
    med_tail = float(np.median(f[3 * n // 4 :]))
    centered = f - med_tail
    q_len = max(32, n // 4)
    env0 = float(np.percentile(np.abs(centered[:q_len]), 95))
    env3 = float(np.percentile(np.abs(centered[3 * q_len :]), 95))
    if env0 < 20.0 or env0 < 2.2 * max(env3, 1.0):
        return []

    # Estimate decay rate `d` from windowed envelopes over active portion
    win = max(16, min(256, n // 16))
    xs_env: list[float] = []
    ys_log: list[float] = []
    for k in range(0, min(n - win, 12 * win), win):
        e_k = float(np.percentile(np.abs(centered[k : k + win]), 95))
        if e_k > max(8.0, 0.05 * env0):
            xs_env.append(float(k + win * 0.5))
            ys_log.append(math.log(e_k))
    if len(xs_env) < 3:
        return []
    slope_log, intercept_log = np.polyfit(np.array(xs_env), np.array(ys_log), 1)
    decay_init = float(-slope_log)
    if not (1e-6 < decay_init < 0.2):
        return []
    amp_init = float(math.exp(intercept_log))

    # Detect carrier frequency on the strong front window (up to ~3/decay samples)
    active_n = min(n, max(128, int(3.0 / decay_init)))
    h = _fft_dominant_harmonic(centered[:active_n])
    if h is None or h[3] < 6.0:
        return []
    _, w_init, phi_init, _ = h

    # Joint nonlinear refinement on dense front + spread tail samples
    front_pts = np.arange(0, min(active_n, 2048), dtype=np.int64)
    tail_pts = _head_tail_indices(n, 1024)
    sample_idx = np.unique(np.concatenate([front_pts, tail_pts]))
    xs = sample_idx.astype(np.float64)
    ys = f[sample_idx]

    p0 = np.array([med_tail, amp_init, decay_init, w_init, phi_init], dtype=np.float64)

    def res_d(p: np.ndarray) -> np.ndarray:
        arg = np.clip(-p[2] * xs, -40.0, 20.0)
        return (p[0] + p[1] * np.exp(arg) * np.sin(p[3] * xs + p[4])) - ys

    opt = least_squares(res_d, p0, loss="soft_l1", f_scale=4.0, x_scale="jac", max_nfev=150)
    off_o, amp_o, dec_o, w_o, phi_o = [float(v) for v in opt.x]
    if dec_o <= 0.0 or not _fx_safe(off_o, amp_o) or abs(dec_o * n) > 1e6:
        return []

    code = emit_damped_harmonic(int(round(off_o)), amp_o, dec_o, w_o, phi_o, elem_width=elem_width)
    return [
        _score_candidate(
            ch_bytes,
            SolverCandidate(
                "damped_harmonic",
                f"off={int(round(off_o))}, A={amp_o:.1f}, decay={dec_o:.6f}, w={w_o:.5f}",
                elem_width,
                code,
            ),
            allow_v2=allow_v2,
            allow_zstd=allow_zstd,
        )
    ]


def solve_chirp(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int = 4,
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> list[SolverCandidate]:
    """Detect & fit linear-frequency quadratic-phase chirps `off + A*sin(phi + w0*i + alpha*i^2)`
    using short-time FFT head/tail frequency shift + progressive horizon-locking polish."""
    n = arr.size
    if n < 256 or not allow_v2:
        return []
    f = arr.astype(np.float64)
    if float(np.max(np.abs(f))) > (1 << 29):
        return []

    med = float(np.median(f))
    c = f - med
    seg = min(1024, n // 4)
    if seg < 64:
        return []

    h_head = _fft_dominant_harmonic(c[:seg])
    h_tail = _fft_dominant_harmonic(c[n - seg :])
    if h_head is None or h_tail is None:
        return []
    a_h, w_h, _, snr_h = h_head
    a_t, w_t, _, snr_t = h_tail
    if snr_h < 7.0 or snr_t < 7.0:
        return []
    # Require a clear frequency drift (> 2.5 bins of segment FFT) and similar amplitudes
    if abs(w_t - w_h) < 2.5 * (2.0 * math.pi / float(seg)):
        return []
    if not (0.4 < a_h / max(a_t, 1e-6) < 2.5):
        return []

    # Instantaneous frequency w(i) = w0 + 2*alpha*i
    i1 = 0.5 * float(seg)
    i2 = float(n) - 0.5 * float(seg)
    alpha = (w_t - w_h) / (2.0 * (i2 - i1))
    w0 = w_h - 2.0 * alpha * i1
    amp = 0.5 * (a_h + a_t)
    off = med

    # Estimate initial phase on first `min(256, seg)` points using linear projection
    h0 = min(256, seg)
    x0 = np.arange(h0, dtype=np.float64)
    ph0 = w0 * x0 + alpha * x0 * x0
    A0 = np.column_stack([np.ones_like(x0), np.sin(ph0), np.cos(ph0)])
    coef0, *_ = np.linalg.lstsq(A0, f[:h0], rcond=None)
    off = float(coef0[0])
    amp = math.hypot(float(coef0[1]), float(coef0[2]))
    phi = math.atan2(float(coef0[2]), float(coef0[1]))

    # Progressive horizon locking: 512 -> 1536 -> 4096 -> N so quadratic phase never skips a cycle!
    p_cur = np.array([off, amp, w0, alpha, phi], dtype=np.float64)
    horizons: list[int] = []
    h_step = min(512, n)
    while h_step < n:
        horizons.append(h_step)
        h_step = min(n, int(h_step * 2.5))
    horizons.append(n)

    for h_lim in horizons:
        idx_h = _head_tail_indices(h_lim, 2048)
        xs = idx_h.astype(np.float64)
        ys = f[idx_h]

        def res_c(p: np.ndarray) -> np.ndarray:
            return (p[0] + p[1] * np.sin(p[4] + p[2] * xs + p[3] * xs * xs)) - ys

        opt = least_squares(res_c, p_cur, loss="soft_l1", f_scale=4.0, x_scale="jac", max_nfev=120)
        p_cur = opt.x

    off_o, amp_o, w0_o, alpha_o, phi_o = [float(v) for v in p_cur]
    if not _fx_safe(off_o, amp_o):
        return []
    code = emit_chirp(int(round(off_o)), amp_o, w0_o, alpha_o, phi_o, elem_width=elem_width)
    return [
        _score_candidate(
            ch_bytes,
            SolverCandidate(
                "chirp_quadratic_phase",
                f"off={int(round(off_o))}, A={amp_o:.1f}, w0={w0_o:.5f}, alpha={alpha_o:.2e}",
                elem_width,
                code,
            ),
            allow_v2=allow_v2,
            allow_zstd=allow_zstd,
        )
    ]


def solve_phase_jump_harmonic(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int = 4,
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> list[SolverCandidate]:
    """Detect a single phase discontinuity (e.g., dropped sensor packet) inside an otherwise clean
    harmonic wave, pinpoint the exact sample index `t_drop`, and emit a phase-step harmonic loop."""
    n = arr.size
    if n < 256 or not allow_v2:
        return []
    f = arr.astype(np.float64)
    if float(np.max(np.abs(f))) > (1 << 29):
        return []

    q = min(2048, n // 4)
    if q < 64:
        return []
    h_l = _fft_dominant_harmonic(f[:q])
    h_r = _fft_dominant_harmonic(f[n - q :])
    if h_l is None or h_r is None:
        return []
    a_l, w_l, p_l, snr_l = h_l
    a_r, w_r, p_r, snr_r = h_r
    if snr_l < 12.0 or snr_r < 12.0:
        return []
    # Same frequency and amplitude on both ends
    if abs(w_l - w_r) > 0.015 * max(w_l, 1e-4) + 2e-4:
        return []
    if not (0.7 < a_l / max(a_r, 1e-6) < 1.4):
        return []

    # Polish shared (off, amp, omega, phi_l) on left quarter
    off0 = float(np.median(f))
    w_avg = 0.5 * (w_l + w_r)
    xl = np.arange(q, dtype=np.float64)
    yl = f[:q]

    def res_l(p: np.ndarray) -> np.ndarray:
        return (p[0] + p[1] * np.sin(p[2] * xl + p[3])) - yl

    opt_l = least_squares(res_l, np.array([off0, a_l, w_avg, p_l]), loss="soft_l1", f_scale=4.0, x_scale="jac", max_nfev=100)
    off_o, amp_o, w_o, phi_l = [float(v) for v in opt_l.x]

    # Solve exact phase on right quarter holding (off_o, amp_o, w_o) fixed
    xr = np.arange(n - q, n, dtype=np.float64)
    yr = f[n - q :] - off_o
    Ar = np.column_stack([np.sin(w_o * xr), np.cos(w_o * xr)])
    cr, *_ = np.linalg.lstsq(Ar, yr, rcond=None)
    phi_r = math.atan2(float(cr[1]), float(cr[0]))

    # Check if there is actually a meaningful phase jump between left and right!
    dphi = ((phi_r - phi_l + math.pi) % (2.0 * math.pi)) - math.pi
    if abs(dphi) < 0.02:
        return []

    # Pinpoint exact drop index `t_drop` via O(N) prefix+suffix L1 error minimization
    idx_all = np.arange(n, dtype=np.float64)
    e_l = np.abs(f - (off_o + amp_o * np.sin(w_o * idx_all + phi_l)))
    e_r = np.abs(f - (off_o + amp_o * np.sin(w_o * idx_all + phi_r)))
    prefix_l = np.concatenate([[0.0], np.cumsum(e_l)])
    suffix_r = np.concatenate([np.cumsum(e_r[::-1])[::-1], [0.0]])
    t_drop = int(np.argmin(prefix_l + suffix_r))
    if not (16 <= t_drop <= n - 16):
        return []

    # Jointly polish (off, amp, w, phi_l, dphi) across full array with exact t_drop!
    s_idx = _head_tail_indices(n, 2048)
    xs = s_idx.astype(np.float64)
    ys = f[s_idx]
    is_right = (s_idx >= t_drop).astype(np.float64)

    def res_j(p: np.ndarray) -> np.ndarray:
        return (p[0] + p[1] * np.sin(p[2] * xs + p[3] + p[4] * is_right)) - ys

    opt_j = least_squares(
        res_j,
        np.array([off_o, amp_o, w_o, phi_l, dphi]),
        loss="soft_l1",
        f_scale=4.0,
        x_scale="jac",
        max_nfev=120,
    )
    off_f, amp_f, w_f, phi_lf, dphi_f = [float(v) for v in opt_j.x]
    if not _fx_safe(off_f, amp_f):
        return []

    code = _emit_phase_jump_harmonic(
        int(round(off_f)), amp_f, w_f, phi_lf, t_drop, dphi_f, elem_width=elem_width
    )
    return [
        _score_candidate(
            ch_bytes,
            SolverCandidate(
                "phase_jump_harmonic",
                f"w={w_f:.5f}, t_drop={t_drop}, dphi={dphi_f:.4f}",
                elem_width,
                code,
            ),
            allow_v2=allow_v2,
            allow_zstd=allow_zstd,
        )
    ]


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


# ==================== CROSS-CHANNEL CAUSAL LAW SOLVER (MULTI-WIDTH) ====================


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


# ==================== UNIFIED MULTI-WIDTH CHANNEL DISPATCHER ====================


def solve_channel_classical(
    ch_bytes: bytes,
    elem_width: int = 4,
    prior_arrays: Sequence[np.ndarray] = (),
    prior_bytes: Sequence[bytes] = (),
    prior_widths: Optional[Sequence[int]] = None,
    allow_v2: bool = True,
    allow_zstd: bool = True,
    is_numeric: bool = True,
) -> tuple[SolverCandidate, list[SolverCandidate]]:
    """Run all general-purpose Classical Non-AI Solvers on a channel of width `1, 2, 4, or 8`,
    scoring every candidate by exact Rust `KolVM` + multi-codec residual MDL byte length.
    """
    scored: list[SolverCandidate] = []

    # 0. Zero-overhead `HALT` baseline (lets Delta/LPC/Zstd operate directly on the channel with 1 B prog!)
    halt_cand = _score_candidate(
        ch_bytes,
        SolverCandidate("zero_prog_ar_or_codec", "HALT (pure Delta/LPC/rANS/Zstd residual)", elem_width, bytes([Op.HALT])),
        prior_bytes,
        allow_v2=allow_v2,
        allow_zstd=allow_zstd,
    )
    scored.append(halt_cand)
    if not is_numeric or len(ch_bytes) == 0 or (halt_cand.eval_stats and halt_cand.eval_stats.get("codec") == "EXACT_ZERO"):
        return halt_cand, scored

    dt = DTYPE_FOR_WIDTH[elem_width]
    arr = np.frombuffer(ch_bytes, dtype=dt)

    # 1. Exact algorithmic recurrence checks (LCG32/31, Rec2, LCG64)
    if elem_width == 4:
        u32 = arr.view(np.uint32)
        lcg = try_detect_lcg_u32_ext(u32)
        if lcg is not None:
            x0, a_mul, c_inc, mask = lcg
            c = _score_candidate(
                ch_bytes,
                SolverCandidate(
                    "lcg_u32",
                    f"LCG: x0={x0}, a={a_mul}, c={c_inc} (mask={hex(mask)})",
                    4,
                    emit_lcg_u32(x0, a_mul, c_inc, mask),
                ),
                prior_bytes,
                allow_v2=allow_v2,
                allow_zstd=allow_zstd,
            )
            scored.append(c)
            if c.eval_stats and c.eval_stats.get("codec") == "EXACT_ZERO":
                return min(scored, key=lambda x: x.total_bytes), scored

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
                allow_v2=allow_v2,
                allow_zstd=allow_zstd,
            )
            scored.append(c)
            if c.eval_stats and c.eval_stats.get("codec") == "EXACT_ZERO":
                return min(scored, key=lambda x: x.total_bytes), scored

    elif elem_width == 8 and allow_v2:
        u64 = arr.view(np.uint64)
        lcg64 = try_detect_lcg_u64(u64)
        if lcg64 is not None:
            x0, a_mul, c_inc = lcg64
            c = _score_candidate(
                ch_bytes,
                SolverCandidate(
                    "lcg_u64",
                    f"LCG64: x0={x0}, a={a_mul}, c={c_inc} (mod 2^64)",
                    8,
                    emit_lcg_u64(x0, a_mul, c_inc),
                ),
                prior_bytes,
                allow_v2=allow_v2,
                allow_zstd=allow_zstd,
            )
            scored.append(c)
            if c.eval_stats and c.eval_stats.get("codec") == "EXACT_ZERO":
                return min(scored, key=lambda x: x.total_bytes), scored

    # 2. Robust RANSAC/L1 Polynomial candidates (constant, linear, quadratic)
    for pc in solve_poly_ransac_l1(arr, elem_width=elem_width):
        sc = _score_candidate(ch_bytes, pc, prior_bytes, allow_v2=allow_v2, allow_zstd=allow_zstd)
        scored.append(sc)
        if sc.eval_stats and sc.eval_stats.get("codec") == "EXACT_ZERO":
            return min(scored, key=lambda x: x.total_bytes), scored

    # 3. Periodic sawtooth / modulo affine check
    for pm in solve_periodic_mod(ch_bytes, arr, elem_width=elem_width, allow_v2=allow_v2, allow_zstd=allow_zstd):
        scored.append(pm)
        if pm.eval_stats and pm.eval_stats.get("codec") == "EXACT_ZERO":
            return min(scored, key=lambda x: x.total_bytes), scored

    # 4. FFT Multi-Harmonic + Symbolic Residual Boosting (when signal fits I32F32)
    harm_cands = solve_harmonics_boosted(
        ch_bytes, arr, elem_width=elem_width, max_layers=3, allow_v2=allow_v2, allow_zstd=allow_zstd
    )
    scored.extend(harm_cands)
    best_so_far = min(scored, key=lambda c: c.total_bytes)
    if best_so_far.eval_stats and best_so_far.eval_stats.get("codec") == "EXACT_ZERO":
        return best_so_far, scored

    # 5. Non-Stationary & Physical Signal Solvers (Piecewise, Rectified, Damped, Chirp, Phase-Jump)
    if allow_v2 and arr.size >= 64:
        scored.extend(solve_rectified_harmonic(ch_bytes, arr, elem_width=elem_width, allow_v2=allow_v2, allow_zstd=allow_zstd))
        scored.extend(solve_piecewise_linear(ch_bytes, arr, elem_width=elem_width, allow_v2=allow_v2, allow_zstd=allow_zstd))
        scored.extend(solve_damped_harmonic(ch_bytes, arr, elem_width=elem_width, allow_v2=allow_v2, allow_zstd=allow_zstd))
        scored.extend(solve_chirp(ch_bytes, arr, elem_width=elem_width, allow_v2=allow_v2, allow_zstd=allow_zstd))
        if best_so_far.eval_stats and float(best_so_far.eval_stats.get("exact_match_pct", 0.0)) < 95.0:
            scored.extend(
                solve_phase_jump_harmonic(ch_bytes, arr, elem_width=elem_width, allow_v2=allow_v2, allow_zstd=allow_zstd)
            )

    # 6. Cross-Channel Causal Laws (if prior channels exist!)
    if prior_arrays:
        scored.extend(
            solve_causal_channel(
                ch_bytes,
                arr,
                prior_arrays,
                prior_bytes,
                elem_width=elem_width,
                prior_widths=prior_widths,
                allow_v2=allow_v2,
                allow_zstd=allow_zstd,
            )
        )

    # 7. Zero-Cost Vectorized Bottom-Up Observational-Equivalence SyGuS (v0.3)
    best_pre_sygus = min(scored, key=lambda c: c.total_bytes)
    if (
        arr.size >= 32
        and (not best_pre_sygus.eval_stats or best_pre_sygus.eval_stats.get("codec") != "EXACT_ZERO")
        and float((best_pre_sygus.eval_stats or {}).get("exact_match_pct", 0.0)) < 95.0
    ):
        from kol.sygus import solve_sygus_channel

        scored.extend(
            solve_sygus_channel(
                ch_bytes,
                arr,
                elem_width=elem_width,
                prior_arrays=prior_arrays,
                prior_bytes=prior_bytes,
                prior_widths=prior_widths,
                allow_v2=allow_v2,
                allow_zstd=allow_zstd,
            )
        )

    best = min(scored, key=lambda c: c.total_bytes)
    return best, scored


def solve_i32_channel_classical(
    ch_bytes: bytes,
    prior_arrays: Sequence[np.ndarray] = (),
    prior_bytes: Sequence[bytes] = (),
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> tuple[SolverCandidate, list[SolverCandidate]]:
    """Backward-compatible wrapper for 32-bit `i32` channels."""
    return solve_channel_classical(
        ch_bytes,
        elem_width=4,
        prior_arrays=prior_arrays,
        prior_bytes=prior_bytes,
        prior_widths=[4] * len(prior_arrays),
        allow_v2=allow_v2,
        allow_zstd=allow_zstd,
        is_numeric=True,
    )
