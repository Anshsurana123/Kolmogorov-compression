"""L1/Huber Parameter Polisher for Parameterized `KolLang` Skeletons (`theta[0..m-1]`).

Separates structural discovery (LLM emits `KolLang` skeleton with `theta[k]`) from exact numerical
constant optimization, evaluating candidates directly against real Rust `KolVM` bit-exact outputs!
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

import numpy as np
from scipy.optimize import minimize

from kol.bridge import eval_channel_bytes, predict_channel_bytes
from kol.kollang import compile_kollang, extract_theta_spec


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
    max_evals: int = 45,
) -> PolishResult:
    """If `source` contains `theta[k]` slots, optimize `theta` directly against Rust `KolVM` L1 loss
    on a fast prefix subsample (zero float-to-CORDIC mismatch!), then score the polished bytecode on full data.
    """
    indices, init_vals, _ = extract_theta_spec(source)
    if not indices:
        code = compile_kollang(source, elem_width=elem_width)
        stats = eval_channel_bytes(ch_bytes, elem_width, code, prior_bytes)
        return PolishResult(source=source, theta_opt=[], bytecode=code, eval_stats=stats)

    max_idx = max(indices)
    theta_vec = np.zeros(max_idx + 1, dtype=np.float64)
    for pos, k in enumerate(indices):
        theta_vec[k] = init_vals[pos]

    # Use a prefix window (up to 1024 elements) during Nelder-Mead/Powell so each KolVM call takes ~2 ms!
    sub_bytes_len = min(len(ch_bytes), 1024 * elem_width)
    sub_bytes_len -= sub_bytes_len % elem_width
    dtype = {1: np.uint8, 2: "<i2", 4: "<i4"}[elem_width]
    target_sub = np.frombuffer(ch_bytes[:sub_bytes_len], dtype=dtype).astype(np.int64)
    prior_sub = [p[:sub_bytes_len] for p in prior_bytes]

    def l1_objective(active_params: np.ndarray) -> float:
        cand_theta = theta_vec.copy()
        for pos, k in enumerate(indices):
            cand_theta[k] = float(active_params[pos])
        try:
            code = compile_kollang(source, elem_width=elem_width, theta=cand_theta.tolist())
            pred_raw = predict_channel_bytes(sub_bytes_len, code, prior_sub)
            pred_arr = np.frombuffer(pred_raw, dtype=dtype).astype(np.int64)
            return float(np.mean(np.abs(target_sub - pred_arr)))
        except Exception:
            return 1e18

    x0 = np.array([theta_vec[k] for k in indices], dtype=np.float64)
    res = minimize(
        l1_objective,
        x0,
        method="Nelder-Mead",
        options={"maxfev": max_evals, "xatol": 1e-4, "fatol": 1e-2},
    )
    opt_theta = theta_vec.copy()
    for pos, k in enumerate(indices):
        opt_theta[k] = float(res.x[pos])

    final_code = compile_kollang(source, elem_width=elem_width, theta=opt_theta.tolist())
    final_stats = eval_channel_bytes(ch_bytes, elem_width, final_code, prior_bytes)
    return PolishResult(
        source=source,
        theta_opt=opt_theta.tolist(),
        bytecode=final_code,
        eval_stats=final_stats,
    )
