"""Stage 3a: Classical non-AI solvers (modular package re-exporting full legacy API)."""

from .causal import solve_causal_channel
from .common import (
    CAUSAL_DENOMS,
    DTYPE_FOR_WIDTH,
    SolverCandidate,
    _emit_mod_affine,
    _emit_phase_jump_harmonic,
    _emit_piecewise_linear,
    _fx_safe,
    _head_tail_indices,
    _score_candidate,
)
from .dispatch import solve_channel_classical, solve_i32_channel_classical
from .harmonics import (
    _fft_dominant_harmonic,
    solve_chirp,
    solve_damped_harmonic,
    solve_harmonics_boosted,
    solve_phase_jump_harmonic,
    solve_rectified_harmonic,
)
from .poly_periodic import (
    solve_periodic_mod,
    solve_piecewise_linear,
    solve_poly_l2_naive,
    solve_poly_ransac_l1,
)
