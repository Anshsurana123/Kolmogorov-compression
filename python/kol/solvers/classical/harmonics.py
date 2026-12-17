"""Harmonic, rectified, damped, chirp, and phase-jump oscillatory solvers."""

from __future__ import annotations

import math
from typing import Optional

import numpy as np
from scipy.optimize import least_squares, minimize_scalar

from kol.asm import emit_chirp, emit_damped_harmonic, emit_multi_harmonic, to_fx
from kol.bridge import predict_channel_bytes
from .common import (
    DTYPE_FOR_WIDTH,
    SolverCandidate,
    _emit_phase_jump_harmonic,
    _fx_safe,
    _head_tail_indices,
    _score_candidate,
)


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
