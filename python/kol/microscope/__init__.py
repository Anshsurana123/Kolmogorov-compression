"""Stage 2: Deterministic 10-instrument signal & structure microscope + early-exit gate."""

from .algebraic import (
    _detect_change_points,
    _detect_mod_period,
    _signed_mod,
    _solve_lcg_mod_pow2,
    shannon_entropy_bytes,
    try_detect_lcg_u32,
    try_detect_lcg_u32_ext,
    try_detect_lcg_u64,
    try_detect_rec2_u32,
)
from .info_theory import (
    _discrete_entropy,
    _discretize_bins,
    bit_byte_plane_mi,
    byte_stride_mi,
    compute_transfer_entropy_dag,
    detect_wrap_jumps,
    local_volatility_contrast,
)
from .panel import (
    ChannelProfile,
    FileMicroscopeReport,
    inspect_file,
    profile_channel,
    profile_i32_channel,
    run_10_instrument_panel,
)
from .spectral import (
    berlekamp_massey_f2,
    berlekamp_massey_z32_order,
    detect_diff_gcd_lattice,
    detect_integer_relations,
    lll_reduce,
    matrix_pencil_poles,
    walsh_hadamard_spectrum,
)
