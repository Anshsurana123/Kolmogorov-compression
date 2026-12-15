"""Unit & integration tests for the 10-Instrument Mathematical Microscope and Zero-Cost Vectorized SyGuS (v0.3)."""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from kol.compressor import compress_file
from kol.microscope import (
    berlekamp_massey_f2,
    berlekamp_massey_z32_order,
    bit_byte_plane_mi,
    byte_stride_mi,
    compute_transfer_entropy_dag,
    detect_diff_gcd_lattice,
    detect_integer_relations,
    detect_wrap_jumps,
    lll_reduce,
    local_volatility_contrast,
    matrix_pencil_poles,
    run_10_instrument_panel,
    walsh_hadamard_spectrum,
)
from kol.sygus import solve_sygus_channel


def test_microscope_inst3_wht_and_shift_xor() -> None:
    i = np.arange(1024, dtype=np.int64)
    # Unseen dyadic shift-XOR signal: `(7 * i) ^ (i >> 2) + 123`
    y = ((7 * i) ^ (i >> 2)) + 123
    res = walsh_hadamard_spectrum(y)
    assert res["wht_peak_snr"] > 5.0
    assert len(res["wht_top_sequencies"]) >= 1
    assert res["best_shift_xor_k"] == 2
    assert res["best_shift_xor_ratio"] < 0.5


def test_microscope_inst4_berlekamp_massey_f2_and_z32() -> None:
    # Degree-5 primitive LFSR over GF(2): s[t] = s[t-2] ^ s[t-5]
    bits = [1, 0, 1, 1, 0]
    for _ in range(180):
        bits.append(bits[-2] ^ bits[-5])
    bm2 = berlekamp_massey_f2(bits)
    assert bm2["linear_complexity"] == 5
    assert bm2["taps"] == [2, 5]
    assert bm2["verified_exact_pct"] == 100.0
    assert bm2["is_low_order_lfsr"] is True

    # Order-3 linear recurrence over Z/2^32Z: x[t] = 2*x[t-1] - x[t-2] + x[t-3] (not LCG/Rec2!)
    seq = [1, 2, 5]
    for _ in range(45):
        seq.append((2 * seq[-1] - seq[-2] + seq[-3]) & 0xFFFF_FFFF)
    arr = np.array(seq, dtype=np.uint32).view(np.int32)
    bm32 = berlekamp_massey_z32_order(arr)
    assert bm32["z32_order"] == 3


def test_microscope_inst5_matrix_pencil_super_resolution() -> None:
    t = np.arange(96, dtype=np.float64)
    omega_true = 0.37
    alpha_true = 0.03
    y = np.round(5000.0 * np.exp(-alpha_true * t) * np.cos(omega_true * t + 0.4)).astype(np.int32)
    poles = matrix_pencil_poles(y)
    assert len(poles) >= 1
    assert abs(poles[0]["omega"] - omega_true) < 0.01
    assert abs(poles[0]["alpha"] - alpha_true) < 0.01


def test_microscope_inst6_lll_and_diff_gcd() -> None:
    # Difference-GCD with 2% outlier glitches
    rng = np.random.default_rng(11)
    y = (rng.integers(-200, 200, size=500) * 7 + 11).astype(np.int32)
    y[::50] += 3  # 2% exceptions
    gcd_res = detect_diff_gcd_lattice(y)
    assert gcd_res["diff_gcd"] == 7
    assert gcd_res["inlier_frac"] >= 0.90

    # LLL integer linear relation on [1.0, 2.5, -3.5] -> 2*(1.0) + 5*(2.5) - ... or 1 + 2.5 - 3.5 = 0 -> [1, 1, 1]
    rel = detect_integer_relations([1.0, 2.5, -3.5])
    assert rel is not None
    assert abs(rel[0] * 1.0 + rel[1] * 2.5 + rel[2] * (-3.5)) < 1e-4

    # Direct LLL reduction shortens a skewed 2D lattice basis
    B = np.array([[1.0, 0.0], [1000.0, 1.0]])
    R = lll_reduce(B)
    assert np.linalg.norm(R[0]) <= 1.01 and np.linalg.norm(R[1]) <= 1.01


def test_microscope_inst7_transfer_entropy_dag() -> None:
    rng = np.random.default_rng(42)
    n = 2048
    # Causal chain: driver x0 (independent AR1) drives target x1 at lag 1!
    x0 = np.zeros(n, dtype=np.int32)
    x1 = np.zeros(n, dtype=np.int32)
    for t in range(1, n):
        x0[t] = int(0.6 * x0[t - 1] + rng.integers(-50, 51))
        x1[t] = int(0.3 * x1[t - 1] + 0.9 * x0[t - 1] + rng.integers(-5, 6))

    # Even when passed in REVERSED column order [x1, x0], TE must identify x0 -> x1!
    dag = compute_transfer_entropy_dag([x1, x0])
    assert dag["te_matrix"][1][0] > dag["te_matrix"][0][1] + 0.1
    assert dag["suggested_dag_order"][0] == 1  # driver x0 placed first!


def test_microscope_inst8_bit_byte_plane_and_stride_mi() -> None:
    # 32-bit integers occupying only low 10 bits -> 22 constant zero bits!
    rng = np.random.default_rng(9)
    y = rng.integers(0, 1024, size=512, dtype=np.int32)
    bp = bit_byte_plane_mi(y, elem_width=4)
    assert bp["active_bit_count"] == 10
    assert bp["constant_bit_count"] == 22
    assert bp["byte_plane_entropy"][2] == 0.0 and bp["byte_plane_entropy"][3] == 0.0

    # Misaligned 6-byte repeating-structure blob -> stride 6 dominates byte MI!
    rec = bytearray()
    for t in range(400):
        rec.extend(bytes([(t * 3) & 0xFF, 0xAA, (t // 2) & 0xFF, 0x55, (t & 15) * 16, 0x01]))
    smi = byte_stride_mi(bytes(rec), max_stride=12)
    assert smi["best_stride"] in (6, 12)
    assert smi["best_stride_mi"] > 0.5


def test_microscope_inst9_and_10_wrap_jumps_and_volatility() -> None:
    rng = np.random.default_rng(77)
    i = np.arange(2000, dtype=np.int64)
    # Unseen modular sawtooth with 1% outlier spikes
    y = (137 + (73 * i) % 1999).astype(np.int32)
    y[rng.choice(2000, size=20, replace=False)] += 4000
    w = detect_wrap_jumps(y)
    assert w["dominant_step"] == 73
    assert w["wrap_modulus"] == 1999

    # Quiet first half + high-volatility second half
    v = np.concatenate([np.zeros(512, dtype=np.int32), rng.integers(-500, 500, size=512, dtype=np.int32)])
    assert local_volatility_contrast(v) > 5.0

    # Full unified 10-instrument panel runs cleanly and returns all 10 keys
    panel = run_10_instrument_panel(y, elem_width=4)
    assert len(panel) == 10


def test_sygus_unseen_bitwise_modular_and_cross_channel() -> None:
    """Prove SyGuS is 100% domain-agnostic by testing UNSEEN constants not present in any repo file."""
    rng = np.random.default_rng(2026)
    n = 4096
    i = np.arange(n, dtype=np.int64)

    # 1. Unseen bitwise shift-XOR with 1% glitches: `(19 * i) ^ (i >> 3) + 777`
    y1 = (((19 * i) ^ (i >> 3)) + 777).astype(np.int32)
    y1[rng.choice(n, size=40, replace=False)] += rng.integers(-500, 500, size=40)
    t0 = time.perf_counter()
    c1 = solve_sygus_channel(y1.tobytes(), y1, elem_width=4, allow_zstd=False)
    ms1 = (time.perf_counter() - t0) * 1000.0
    assert c1, "SyGuS should synthesize unseen bitwise XOR law"
    best1 = min(c1, key=lambda c: c.total_bytes)
    assert float(best1.eval_stats["exact_match_pct"]) >= 98.0
    assert ms1 < 350.0

    # 2. Unseen modular sawtooth with 1% glitches: `333 + (97 * i) % 2311`
    y2 = (333 + (97 * i) % 2311).astype(np.int32)
    y2[rng.choice(n, size=40, replace=False)] += rng.integers(-300, 300, size=40)
    t0 = time.perf_counter()
    c2 = solve_sygus_channel(y2.tobytes(), y2, elem_width=4, allow_zstd=False)
    ms2 = (time.perf_counter() - t0) * 1000.0
    assert c2, "SyGuS should synthesize unseen modular sawtooth law"
    best2 = min(c2, key=lambda c: c.total_bytes)
    assert float(best2.eval_stats["exact_match_pct"]) >= 98.0
    assert ms2 < 350.0

    # 3. Unseen cross-channel bitwise law: `y[i] = (ch0[i] * 3) ^ (i >> 1) + 42`
    ch0 = (rng.integers(0, 1000, size=n)).astype(np.int32)
    y3 = (((ch0.astype(np.int64) * 3) ^ (i >> 1)) + 42).astype(np.int32)
    c3 = solve_sygus_channel(
        y3.tobytes(),
        y3,
        elem_width=4,
        prior_arrays=[ch0],
        prior_bytes=[ch0.tobytes()],
        prior_widths=[4],
        allow_zstd=False,
    )
    assert c3, "SyGuS should synthesize unseen cross-channel bitwise law"
    best3 = min(c3, key=lambda c: c.total_bytes)
    assert float(best3.eval_stats["exact_match_pct"]) == 100.0


def test_phase1_pass_gate_sygus_challenge_targets(tmp_path: Path) -> None:
    """Phase 1 Pass Gate: t2_llm_bitwise_xor <= 500 B & t2_llm_modular_sawtooth <= 600 B at $0 LLM cost (C_min)."""
    root = Path(__file__).resolve().parents[1] / "benchmarks" / "data" / "llm_challenges"
    p_xor = root / "t2_llm_bitwise_xor_glitches.bin"
    p_mod = root / "t2_llm_modular_sawtooth_spikes.bin"
    if not (p_xor.exists() and p_mod.exists()):
        return

    res_xor = compress_file(p_xor, tmp_path / "xor.kol", llm_backend=None, allow_zstd=False)
    assert res_xor.pack_stats["sha256_verified"] is True
    assert int(res_xor.pack_stats["archive_bytes"]) <= 500

    res_mod = compress_file(p_mod, tmp_path / "mod.kol", llm_backend=None, allow_zstd=False)
    assert res_mod.pack_stats["sha256_verified"] is True
    assert int(res_mod.pack_stats["archive_bytes"]) <= 600
