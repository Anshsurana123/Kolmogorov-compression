"""Closed-loop periodic lag extraction, seasonal zero-inflation gate, and nonlinear symbolic laws."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from kol.asm import Asm, FX_ONE, Op, encode_i32, to_fx
from kol.kollang import compile_kollang
from kol.solvers.classical import DTYPE_FOR_WIDTH
from kol.solvers.cl_common import ClCandidate, _fit_ridge_q12, _score_cl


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
