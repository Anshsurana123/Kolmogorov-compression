"""Top-level classical channel solver dispatcher across all candidate families."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from kol.asm import Op, emit_lcg_u32, emit_lcg_u64, emit_linear_rec2_u32
from kol.microscope import try_detect_lcg_u32_ext, try_detect_lcg_u64, try_detect_rec2_u32
from .causal import solve_causal_channel
from .common import DTYPE_FOR_WIDTH, SolverCandidate, _score_candidate
from .harmonics import (
    solve_chirp,
    solve_damped_harmonic,
    solve_harmonics_boosted,
    solve_phase_jump_harmonic,
    solve_rectified_harmonic,
)
from .poly_periodic import solve_periodic_mod, solve_piecewise_linear, solve_poly_ransac_l1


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
