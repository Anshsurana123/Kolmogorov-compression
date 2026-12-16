"""Hybrid Discrete/Continuous L1 Parameter Polisher for Parameterized `KolLang` Skeletons (`theta[0..m-1]`).

Fixes BUG-CODE-06 (Nelder-Mead flat plateau freeze on integer `theta[k]`) and §7.4 (prefix overfitting):
  - Integer `theta[k]` slots (`not is_fx`): multi-scale discrete coordinate pattern search with
    guaranteed non-zero step sizes (`>= 1` even when initialized at `0`!).
  - Fixed-point `FX(theta[k])` slots (`is_fx`): non-degenerate Nelder-Mead simplex polish.
  - Evaluates directly against real Rust `KolVM` over the persistent worker pipe on FULL data when
    `N <= 20,000` (eliminating prefix-window overfitting on mid-file regime breaks!), and 2-stage
    progressive horizon (`4096 -> N`) for larger channels.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import minimize

from kol.bridge import eval_channel_bytes, predict_channel_bytes
from kol.kollang import compile_kollang, extract_theta_spec
from kol.soft_vm import soft_optimize_kollang_theta

_DTYPE_FOR_WIDTH = {1: np.uint8, 2: "<i2", 4: "<i4", 8: "<i8"}


@dataclass
class PolishResult:
    source: str
    theta_opt: list[float]
    bytecode: bytes
    eval_stats: dict


def polish_kollang_theta(
    source: str,
    ch_bytes: bytes,
    elem_width: int = 4,
    prior_bytes: Sequence[bytes] = (),
    prior_widths: Optional[Sequence[int]] = None,
    max_evals: int = 60,
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> PolishResult:
    """Optimize `theta[k]` slots directly against Rust `KolVM` L1 loss, then score on full data."""
    indices, init_vals, is_fx = extract_theta_spec(source)
    if not indices:
        code = compile_kollang(source, elem_width=elem_width)
        stats = eval_channel_bytes(
            ch_bytes, elem_width, code, prior_bytes, allow_v2=allow_v2, allow_zstd=allow_zstd
        )
        return PolishResult(source=source, theta_opt=[], bytecode=code, eval_stats=stats)

    max_idx = max(indices)
    theta_vec = np.zeros(max_idx + 1, dtype=np.float64)
    for pos, k in enumerate(indices):
        theta_vec[k] = init_vals[pos]

    dtype = _DTYPE_FOR_WIDTH[elem_width]
    n_elems = len(ch_bytes) // elem_width
    vm_ver = 2 if allow_v2 else 1

    # Evaluate on FULL channel when N <= 20,000 (persistent worker takes < 1 ms/call!),
    # otherwise 2-stage progressive horizon (4096 -> full N) so mid-file regime breaks are never missed!
    horizons = [n_elems] if n_elems <= 20_000 else [4096, n_elems]

    int_positions = [pos for pos, fx_flag in enumerate(is_fx) if not fx_flag]
    fx_positions = [pos for pos, fx_flag in enumerate(is_fx) if fx_flag]

    active_cur = np.array([theta_vec[k] for k in indices], dtype=np.float64)
    # Round initial integer slots cleanly
    for pos in int_positions:
        active_cur[pos] = float(int(round(active_cur[pos])))

    # Phase 3 Track 3A: Try differentiable Soft-KolVM relaxation FIRST (optimizes 2..500 continuous
    # & relaxed integer parameters in milliseconds with exact analytic MDL entropy gradients!).
    try:
        full_target = np.frombuffer(ch_bytes, dtype=dtype).astype(np.float64)
        prior_arrs_soft: list[np.ndarray] = []
        for k, pb in enumerate(prior_bytes):
            pw = (
                int(prior_widths[k])
                if (prior_widths is not None and k < len(prior_widths))
                else (len(pb) // n_elems if (n_elems > 0 and len(pb) % n_elems == 0 and (len(pb) // n_elems) in (1, 2, 4, 8)) else elem_width)
            )
            p_dt = _DTYPE_FOR_WIDTH.get(pw, np.uint8)
            prior_arrs_soft.append(np.frombuffer(pb, dtype=p_dt).astype(np.float64))
        soft_res = soft_optimize_kollang_theta(
            source,
            full_target,
            prior_arrays=prior_arrs_soft,
            steps=100,
        )
        if soft_res is not None and soft_res.ok and soft_res.final_loss < soft_res.initial_loss:
            cand_active = np.array([soft_res.theta_opt[k] for k in indices], dtype=np.float64)
            for pos in int_positions:
                cand_active[pos] = float(int(round(cand_active[pos])))
            # Verify against real Rust KolVM before accepting Soft-KolVM warm-start
            h0 = min(n_elems, 4096)
            obj0, _ = make_objective(h0)
            if obj0(cand_active) < obj0(active_cur):
                active_cur = cand_active
    except Exception:
        pass

    def make_objective(horizon_elems: int):
        sub_len = horizon_elems * elem_width
        target_sub = np.frombuffer(ch_bytes[:sub_len], dtype=dtype).astype(np.int64)
        # BUG-NEW-CODE-15: slice each prior channel by its OWN width (`prior_widths[k]`),
        # inferring width from `len(p) // n_elems` when caller omits `prior_widths`!
        prior_sub: list[bytes] = []
        for k, p in enumerate(prior_bytes):
            if prior_widths is not None and k < len(prior_widths):
                pw = int(prior_widths[k])
                prior_sub.append(p[: min(len(p), horizon_elems * pw)])
            elif n_elems > 0 and len(p) % n_elems == 0 and (len(p) // n_elems) in (1, 2, 4, 8):
                pw = len(p) // n_elems
                prior_sub.append(p[: min(len(p), horizon_elems * pw)])
            else:
                prior_sub.append(p)

        def l1_obj(active_params: np.ndarray) -> float:
            cand_theta = theta_vec.copy()
            for pos, k in enumerate(indices):
                cand_theta[k] = float(active_params[pos])
            try:
                code = compile_kollang(source, elem_width=elem_width, theta=cand_theta.tolist())
                pred_raw = predict_channel_bytes(sub_len, code, prior_sub, vm_version=vm_ver)
                pred_arr = np.frombuffer(pred_raw, dtype=dtype).astype(np.int64)
                return float(np.mean(np.abs(target_sub - pred_arr)))
            except Exception:
                return 1e18

        return l1_obj, target_sub

    budget_left = max(max_evals, 20)

    for stage_idx, h_elems in enumerate(horizons):
        obj_fn, target_sub = make_objective(h_elems)
        stage_budget = budget_left if stage_idx == len(horizons) - 1 else max(20, budget_left // 2)
        evals_used = 0

        def eval_tracked(p: np.ndarray) -> float:
            nonlocal evals_used
            evals_used += 1
            return obj_fn(p)

        best_loss = eval_tracked(active_cur)

        # 1. Sensitivity-ordered bottom-up galloping discrete coordinate search for integer `theta[k]` slots
        #    Fixes BUG-CODE-06 AND coupled slope/intercept starvation (e.g., `theta[0] + i * theta[1]` from [0,0]):
        #    probing +/-1 per coordinate first orders high-leverage parameters (slope) ahead of low-leverage (intercept).
        if int_positions and evals_used < stage_budget:
            data_span = max(64, int(np.max(np.abs(target_sub))) if target_sub.size else 64)
            max_step = min(max(data_span, n_elems), 1 << 20)
            ordered_int = list(int_positions)
            if len(ordered_int) >= 2 and evals_used + 2 * len(ordered_int) < stage_budget:
                sens: list[tuple[float, int]] = []
                for pos in ordered_int:
                    best_drop = 0.0
                    for direction in (1.0, -1.0):
                        if evals_used >= stage_budget:
                            break
                        cand = active_cur.copy()
                        cand[pos] += direction
                        loss = eval_tracked(cand)
                        drop = best_loss - loss
                        if drop > best_drop:
                            best_drop = drop
                    sens.append((best_drop, pos))
                sens.sort(key=lambda t: t[0], reverse=True)
                ordered_int = [pos for _, pos in sens]

            for _pass in range(3):
                improved_pass = False
                pass_coord_cap = (
                    max(20, stage_budget // max(1, len(ordered_int))) if _pass == 0 else stage_budget
                )
                for pos in ordered_int:
                    if evals_used >= stage_budget or best_loss == 0.0:
                        break
                    coord_start_evals = evals_used
                    # Probe bottom-up (1 first! If flat at +/-1, try coarser jumps 4, 16, 64, 256, 1024)
                    init_probes = [1, 4, 16, 64, 256, 1024]
                    for probe_step in init_probes:
                        if (
                            probe_step > max_step
                            or evals_used >= stage_budget
                            or (evals_used - coord_start_evals) >= pass_coord_cap
                        ):
                            break
                        found_dir = 0.0
                        for direction in (1.0, -1.0):
                            if evals_used >= stage_budget:
                                break
                            cand = active_cur.copy()
                            cand[pos] += direction * probe_step
                            loss = eval_tracked(cand)
                            if loss < best_loss - 1e-9:
                                active_cur = cand
                                best_loss = loss
                                improved_pass = True
                                found_dir = direction
                                break
                        if found_dir != 0.0:
                            # Gallop exponentially in winning direction while strictly improving
                            gallop = probe_step * 2
                            while (
                                evals_used < stage_budget
                                and (evals_used - coord_start_evals) < pass_coord_cap
                                and gallop <= max_step
                                and best_loss > 0.0
                            ):
                                cand2 = active_cur.copy()
                                cand2[pos] += found_dir * gallop
                                loss2 = eval_tracked(cand2)
                                if loss2 < best_loss - 1e-9:
                                    active_cur = cand2
                                    best_loss = loss2
                                    gallop = min(gallop * 2, max_step)
                                else:
                                    break
                            # Binary-refine back down to step = 1
                            ref = max(1, gallop // 2)
                            while (
                                ref >= 1
                                and evals_used < stage_budget
                                and (evals_used - coord_start_evals) < pass_coord_cap
                                and best_loss > 0.0
                            ):
                                moved_r = False
                                for direction in (found_dir, -found_dir):
                                    if evals_used >= stage_budget:
                                        break
                                    cand3 = active_cur.copy()
                                    cand3[pos] += direction * ref
                                    loss3 = eval_tracked(cand3)
                                    if loss3 < best_loss - 1e-9:
                                        active_cur = cand3
                                        best_loss = loss3
                                        moved_r = True
                                        break
                                if not moved_r:
                                    ref //= 2
                            break
                if not improved_pass or best_loss == 0.0:
                    break

        # 2. Non-degenerate Nelder-Mead simplex polish for continuous `FX(theta[k])` slots
        rem_fx = max(0, stage_budget - evals_used)
        if fx_positions and rem_fx >= 4 and best_loss > 0.0:
            x0_fx = np.array([active_cur[pos] for pos in fx_positions], dtype=np.float64)
            dim = len(fx_positions)
            init_simplex = np.tile(x0_fx, (dim + 1, 1))
            for d in range(dim):
                delta = max(abs(x0_fx[d]) * 0.05, 0.01)
                init_simplex[d + 1, d] += delta

            def fx_obj(sub_x: np.ndarray) -> float:
                full_p = active_cur.copy()
                for d, pos in enumerate(fx_positions):
                    full_p[pos] = float(sub_x[d])
                return eval_tracked(full_p)

            res = minimize(
                fx_obj,
                x0_fx,
                method="Nelder-Mead",
                options={"initial_simplex": init_simplex, "maxfev": rem_fx, "xatol": 1e-5, "fatol": 1e-2},
            )
            if float(res.fun) < best_loss:
                best_loss = float(res.fun)
                for d, pos in enumerate(fx_positions):
                    active_cur[pos] = float(res.x[d])

        budget_left = max(12, budget_left - evals_used)

    opt_theta = theta_vec.copy()
    for pos, k in enumerate(indices):
        opt_theta[k] = float(int(round(active_cur[pos]))) if not is_fx[pos] else float(active_cur[pos])

    final_code = compile_kollang(source, elem_width=elem_width, theta=opt_theta.tolist())
    final_stats = eval_channel_bytes(
        ch_bytes, elem_width, final_code, prior_bytes, allow_v2=allow_v2, allow_zstd=allow_zstd
    )
    return PolishResult(
        source=source,
        theta_opt=opt_theta.tolist(),
        bytecode=final_code,
        eval_stats=final_stats,
    )
