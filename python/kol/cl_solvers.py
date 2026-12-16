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

from typing import Optional, Sequence

import numpy as np

from kol.solvers.classical import DTYPE_FOR_WIDTH, SolverCandidate
from kol.solvers.cl_bayesian import _try_online_bayesian_switcher
from kol.solvers.cl_common import (
    ClCandidate,
    _fit_lpc_q12_py,
    _fit_ridge_q12,
    _score_cl,
    _strided_windows,
)
from kol.solvers.cl_context import emit_cl_ppm4_bounded, try_synthesize_sparse_mi_context_cl
from kol.solvers.cl_core_dsp import emit_cl_delta, emit_cl_lpc_ar
from kol.solvers.cl_float_lattice import (
    _discover_float_lattice,
    _emit_bijective_float_lattice_cl,
    _try_bijective_and_transcendental_f64,
)
from kol.solvers.cl_multichannel import _try_cross_channel_var_and_motif
from kol.solvers.cl_seasonal import (
    _try_seasonal_zero_gate_and_nonlinear,
    extract_periodic_lags,
)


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
