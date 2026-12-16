"""Modular classical and closed-loop solver families (`python/kol/solvers/`)."""

from kol.solvers.classical import (
    CAUSAL_DENOMS,
    DTYPE_FOR_WIDTH,
    SolverCandidate,
    _emit_mod_affine,
    _emit_phase_jump_harmonic,
    _emit_piecewise_linear,
    _fft_dominant_harmonic,
    _fx_safe,
    _head_tail_indices,
    _score_candidate,
    solve_causal_channel,
    solve_channel_classical,
    solve_chirp,
    solve_damped_harmonic,
    solve_harmonics_boosted,
    solve_i32_channel_classical,
    solve_periodic_mod,
    solve_phase_jump_harmonic,
    solve_piecewise_linear,
    solve_poly_l2_naive,
    solve_poly_ransac_l1,
    solve_rectified_harmonic,
)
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
