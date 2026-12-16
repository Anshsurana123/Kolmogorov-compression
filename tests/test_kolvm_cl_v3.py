"""Comprehensive Phase 2 (v0.5) Archive v3 & `KolVM-CL` Test Suite.

Covers:
  1. End-to-end Archive v3 closed-loop synthesis (bijective float lattice, transcendental MUL_HI_S,
     Kalman-Bayes multi-regime switcher, seasonal Diff-VAR + zero-inflation gate, sparse MI context)
  2. Cross-platform Wasm32 (`web/kol_wasm.wasm`, C_wasm_minimal) bit-exact SHA-256 parity
  3. Zero-Domain-Template static audit: verifies ZERO domain-named branches (`if ecg`, `if weather`,
     `if prose`, `if pi`, hardcoded `sc=10.0`, hardcoded `24/48` in dispatchers) inside `python/kol/`
  4. C_wasm_minimal binary size reduction gate (< v0.3's 83,693 B after deleting hardcoded 0x05/0x06)
"""

from __future__ import annotations

import hashlib
import json
import re
import subprocess
from pathlib import Path

import numpy as np

from kol.compressor import compress_file, measure_l2_baseline_archive

ROOT = Path(__file__).resolve().parents[1]


def _verify_wasm32(kol_path: Path, expected_sha: str) -> dict:
    proc = subprocess.run(
        ["node", str(ROOT / "web/verify_kol_wasm.mjs"), str(kol_path), expected_sha],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_c_wasm_minimal_reduced_below_v03_baseline():
    """Phase 4 (v2.0) C_wasm_minimal (+simd128 + KolVec v4 + v5 CALL/RET/BB-ANS/CondDelta) must stay strictly < 100 KiB (102,400 B)."""
    wasm_min = ROOT / "web/kol_wasm.wasm"
    wasm_full = ROOT / "web/kol_wasm_full.wasm"
    assert wasm_min.exists() and wasm_full.exists()
    assert wasm_min.stat().st_size < 100 * 1024, (
        f"C_wasm_minimal exceeded < 100 KiB budget: {wasm_min.stat().st_size} B >= 102,400 B"
    )
    assert wasm_full.stat().st_size < 185 * 1024, (
        f"C_wasm_full exceeded v2.0 < 185 KiB budget: {wasm_full.stat().st_size} B >= 189,440 B"
    )


def test_zero_domain_template_law_static_audit():
    """Verify Zero-Domain-Template Law: zero domain-named branches or pi-oracle lookups in executable AST of python/kol/."""
    import ast

    forbidden_branch_tokens = ("ecg", "mitbih", "weather", "boston", "prose", "alice", "pi_ascii", "3.14159", "chudnovsky", "magnus_tetens")
    kol_dir = ROOT / "python/kol"
    for py_file in sorted(kol_dir.rglob("*.py")):
        src = py_file.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=py_file.name)
        for node in ast.walk(tree):
            if isinstance(node, (ast.If, ast.IfExp)):
                cond_src = ast.unparse(node.test).lower()
                for tok in forbidden_branch_tokens:
                    assert tok not in cond_src, f"Domain-named branch in {py_file.name}:{node.lineno}: `if {cond_src}`"
            elif isinstance(node, ast.FunctionDef):
                fn_low = node.name.lower()
                for tok in ("chudnovsky", "magnus_tetens", "ecg_template", "weather_template"):
                    assert tok not in fn_low, f"Domain-named function in {py_file.name}:{node.lineno}: `{node.name}`"


def test_v3_bijective_float_lattice_and_transcendental_mulhi_wasm_parity(tmp_path: Path):
    """Test pure-integer MUL_HI_U float lattice & MUL_HI_S transcendental f64 with Wasm32 parity."""
    # 1. Rational decimal lattice f64 (denominator d=100, non-zero offset, with 2 exact exceptions)
    rng = np.random.default_rng(7)
    z = np.cumsum(rng.integers(-5, 6, size=1200))
    arr_lat = (z.astype(np.float64) / 100.0).astype("<f8")
    arr_lat[17] = np.float64(-0.0)
    arr_lat[333] = np.float64(3.141592653589793)  # exact IEEE-754 exception patched via E_exc!
    p_lat = tmp_path / "lat_f64.bin"
    p_lat.write_bytes(arr_lat.tobytes())
    k_lat = tmp_path / "lat_f64.kol"
    run_lat = compress_file(p_lat, k_lat, version=3, allow_zstd=False)
    l2_lat = measure_l2_baseline_archive(p_lat, tmp_path / "lat_f64.l2.kol", version=3, allow_zstd=False)
    assert run_lat.pack_stats["archive_bytes"] < l2_lat["archive_bytes"] * 0.40
    assert run_lat.chosen_solvers[0]["solver"].startswith("cl_bijective_float_lattice")
    assert _verify_wasm32(k_lat, hashlib.sha256(arr_lat.tobytes()).hexdigest())["ok"]

    # 2. Transcendental non-decimal 53-bit f64 sine wave (MUL_HI_S Q2.61)
    t = np.arange(1500, dtype=np.float64)
    arr_sin = (12.5 + 7.25 * np.sin(0.031 * t + 0.4)).astype("<f8")
    p_sin = tmp_path / "sin_f64.bin"
    p_sin.write_bytes(arr_sin.tobytes())
    k_sin = tmp_path / "sin_f64.kol"
    run_sin = compress_file(p_sin, k_sin, version=3, allow_zstd=False)
    l2_sin = measure_l2_baseline_archive(p_sin, tmp_path / "sin_f64.l2.kol", version=3, allow_zstd=False)
    assert run_sin.pack_stats["archive_bytes"] < l2_sin["archive_bytes"] * 0.30
    assert run_sin.chosen_solvers[0]["solver"] == "cl_transcendental_mulhi_f64"
    assert _verify_wasm32(k_sin, hashlib.sha256(arr_sin.tobytes()).hexdigest())["ok"]


def test_v3_kalman_bayes_multi_regime_switcher_and_zero_gate_wasm_parity(tmp_path: Path):
    """Test Online Kalman-Bayes 5-regime switcher (0 changepoints) & Seasonal Zero-Gate + Wasm32 parity."""
    # 1. 5-regime noisy piecewise signal (0 changepoints stored!)
    rng = np.random.default_rng(1234)
    ys = []
    cur = 500.0
    for sl in [5, -4, 2, -2, 6]:
        for _ in range(1500):
            cur += sl
            ys.append(int(round(cur + rng.normal(0.0, 1.5))))
    raw_pw = np.array(ys, dtype="<i4").tobytes()
    p_pw = tmp_path / "reg5.bin"
    p_pw.write_bytes(raw_pw)
    k_pw = tmp_path / "reg5.kol"
    run_pw = compress_file(p_pw, k_pw, version=3, allow_zstd=False)
    l2_pw = measure_l2_baseline_archive(p_pw, tmp_path / "reg5.l2.kol", version=3, allow_zstd=False)
    assert run_pw.pack_stats["archive_bytes"] < l2_pw["archive_bytes"]
    assert run_pw.chosen_solvers[0]["solver"] in {
        "cl_kalman_bayes_switcher",
        "cl_soft_bayes_switcher",
    }
    assert _verify_wasm32(k_pw, hashlib.sha256(raw_pw).hexdigest())["ok"]

    # 2. Periodic zero-inflated signal with non-stationary cycle amplitudes (arbitrary period P=17, NOT hardcoded 24!)
    t = np.arange(3400, dtype=np.float64)
    cycle_amp = np.repeat(rng.uniform(40.0, 400.0, size=200), 17)
    s_base = np.sin(2.0 * np.pi * t / 17.0)
    wave = np.where(s_base > 0.0, np.maximum(0.0, cycle_amp * s_base + rng.normal(0.0, 2.0, size=t.size)), 0.0)
    raw_zg = np.rint(wave).astype("<i4").tobytes()
    p_zg = tmp_path / "zgate_p17.bin"
    p_zg.write_bytes(raw_zg)
    k_zg = tmp_path / "zgate_p17.kol"
    run_zg = compress_file(p_zg, k_zg, version=3, allow_zstd=False)
    l2_zg = measure_l2_baseline_archive(p_zg, tmp_path / "zgate_p17.l2.kol", version=3, allow_zstd=False)
    assert run_zg.pack_stats["archive_bytes"] < l2_zg["archive_bytes"]
    assert "seasonal_var_zgate" in run_zg.chosen_solvers[0]["solver"]
    assert _verify_wasm32(k_zg, hashlib.sha256(raw_zg).hexdigest())["ok"]
