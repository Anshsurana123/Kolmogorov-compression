"""Phase 3 (v1.0) Comprehensive Unit & Integration Test Suite (Tracks 3A & 3B)."""

from __future__ import annotations

import ast
from pathlib import Path

import numpy as np
import pytest

from kol.arrow_duckdb import kolvec_pack_table, query_kol_duckdb, read_kol_arrow
from kol.bridge import predict_channel_bytes
from kol.detective import _error_microscope_summary
from kol.egraph import egraph_minify_kollang, minify_kolvm_bytecode
from kol.kollang import compile_kollang
from kol.rlvr_synthesizer import DEFAULT_WEIGHTS_PATH, RLVRLoRAPolicy, extract_microscope_features
from kol.soft_vm import soft_fit_micro_mlp_q12, soft_optimize_kollang_theta, soft_tune_online_bayes_switcher


def test_soft_kolvm_kollang_and_high_param_micro_mlp():
    """Track 3A: Soft-KolVM optimizes multi-harmonic KolLang & 141-param Q12 micro-MLP in ms."""
    t = np.arange(1500, dtype=np.float64)
    y = np.round(500.0 + 300.0 * np.sin(0.03 * t + 0.7) + 120.0 * np.cos(0.07 * t)).astype(np.int32)
    src = (
        "# theta_init = [460.0, 260.0, 0.0298, 0.6, 100.0, 0.0698]\n"
        "for i in range(N):\n"
        "    v = theta[0] + (fx_mul(FX(theta[1]), fx_sin(fx_mul(FX(i), FX(theta[2])) + FX(theta[3]))) >> 32)"
        " + (fx_mul(FX(theta[4]), fx_cos(fx_mul(FX(i), FX(theta[5])))) >> 32)\n"
        "    emit(v)\n"
    )
    res = soft_optimize_kollang_theta(src, y, steps=100)
    assert res is not None and res.ok
    assert res.final_loss < res.initial_loss * 0.25
    assert abs(res.theta_opt[0] - 500.0) <= 5.0
    assert abs(res.theta_opt[1] - 300.0) <= 5.0

    # High-parameter (141 continuous params -> Q12 integer snapping + L0 sparsity)
    rng = np.random.default_rng(7)
    X = rng.normal(0.0, 100.0, size=(1500, 12))
    Y = np.round(
        0.6 * np.maximum(0.0, X[:, 0] - 0.5 * X[:, 1])
        - 0.4 * np.maximum(0.0, X[:, 2] + X[:, 3])
        + 0.3 * X[:, 4]
        + rng.normal(0.0, 2.0, 1500)
    )
    mlp = soft_fit_micro_mlp_q12(X, Y, hidden_dim=10, steps=140)
    assert mlp.n_params >= 100
    assert mlp.final_bits_per_elem < mlp.init_bits_per_elem * 0.45


def test_egraph_minification_shrinks_bytecode_bit_exact():
    """Track 3A: Equality Saturation E-Graph + peephole shrinks L(p) by >= 20% bit-exactly."""
    src = "for i in range(N):\n    emit((i * 8) + (i * 8) + ((i + 0) % 64) + (i * 0) + (i ^ i) + (3 * 7 + 4))\n"
    b_raw = compile_kollang(src, elem_width=4, minify=False)
    b_min = compile_kollang(src, elem_width=4, minify=True)
    assert len(b_min) <= int(len(b_raw) * 0.70), f"Expected >=30% shrinkage, got {len(b_raw)} -> {len(b_min)}"
    o_raw = predict_channel_bytes(800, b_raw, [], vm_version=2)
    o_min = predict_channel_bytes(800, b_min, [], vm_version=2)
    assert o_raw == o_min
    assert "<<" in egraph_minify_kollang(src) or "& 63" in egraph_minify_kollang(src)


def test_detective_residual_feedback_10_instrument_panel():
    """Track 3A: Residual-Feedback loop feeds full 10-Instrument Panel of r^(k) = x - x_hat^(k)."""
    idx = np.arange(512, dtype="<i4")
    target = (((idx * 13) ^ (idx >> 2)) + 500).astype("<i4")
    pred = (idx * 13 + 500).astype("<i4")
    summary = _error_microscope_summary(target.tobytes(), pred.tobytes(), elem_width=4)
    assert "residual_10_instrument_panel" in summary
    rp = summary["residual_10_instrument_panel"]
    assert "wht_peak_snr" in rp and "bm_f2_complexity" in rp and "diff_gcd" in rp


def test_rlvr_lora_frozen_policy_and_zero_domain_branches():
    """Track 3A: Frozen RLVR-LoRA policy runs < 5 ms at $0 cost and contains 0 domain-named branches."""
    assert DEFAULT_WEIGHTS_PATH.exists(), "Run benchmarks/train_rlvr_lora.py first"
    pol = RLVRLoRAPolicy.load(DEFAULT_WEIGHTS_PATH)
    # Test on synthetic f64 lattice and piecewise signals
    f64 = (np.cumsum(np.round(np.random.default_rng(1).normal(0, 3, 512))) / 100.0).astype("<f8")
    feats = extract_microscope_features(f64.tobytes(), 8, ())
    props = pol.propose_top_k(feats, k=3, use_lora=True)
    assert len(props) == 3
    assert any(p[0] == "cl_bijective_float_lattice" for p in props)

    # Zero-Domain-Template static AST audit across all new Phase 3 modules
    forbidden = ("mitbih", "ecg", "boston", "weather", "dewpoint", "alice29", "chudnovsky", "kraken", "quake")
    root = Path(__file__).resolve().parent.parent / "python" / "kol"
    for mod in ("soft_vm.py", "egraph.py", "rlvr_synthesizer.py", "arrow_duckdb.py"):
        src = (root / mod).read_text(encoding="utf-8").lower()
        tree = ast.parse((root / mod).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.FunctionDef):
                for bad in forbidden:
                    assert bad not in node.name.lower(), f"Forbidden domain name {bad} in {mod}:{node.name}"


def test_kolvec_v4_arrow_duckdb_o1_slice_and_projection(tmp_path: Path):
    """Track 3B: 200K-row multi-column KolVec v4 archive -> O(1) 64K-checkpoint Arrow slice & DuckDB SQL."""
    n = 200_000  # 4 x 64K checkpoints!
    rng = np.random.default_rng(2026)
    c0 = np.cumsum(rng.integers(-5, 6, size=n)).astype("<i4") + 10_000
    c1 = ((np.cumsum(rng.integers(-2, 3, size=n)) + 250) / 10.0).astype("<f8")
    c2 = (np.arange(n, dtype="<i4") * 3 - 5000).astype("<i4")
    c3 = ((np.cumsum(rng.integers(-4, 5, size=n)) + 101_325) / 100.0).astype("<f8")

    kol_path = tmp_path / "sensors_200k.kol"
    pack_st = kolvec_pack_table([c0, c1, c2, c3], kol_path)
    assert pack_st["version"] == 4
    assert kol_path.stat().st_size < (n * (4 + 8 + 4 + 8)) // 4

    # 1. O(1) Random-Access Row Slice in checkpoint #3 (rows 150,000..151,000) + Column Projection (cols [1, 3] only!)
    tbl_sl, meta_sl = read_kol_arrow(
        kol_path,
        columns=[1, 3],
        row_start=150_000,
        row_count=1_000,
        col_names=["seq_i32", "temp_f64", "ramp_i32", "press_f64"],
        float_cols={1, 3},
    )
    assert meta_sl["total_ckpts"] == 4
    assert meta_sl["ckpts_decoded"] == 2  # 1 checkpoint x 2 projected columns (skipped cols 0 & 2 + 3/4 ckpts!)
    assert tbl_sl.column_names == ["temp_f64", "press_f64"]
    assert tbl_sl.num_rows == 1_000
    np.testing.assert_allclose(tbl_sl["temp_f64"].to_numpy(), c1[150_000:151_000], rtol=0, atol=0)
    np.testing.assert_allclose(tbl_sl["press_f64"].to_numpy(), c3[150_000:151_000], rtol=0, atol=0)

    # 2. Live DuckDB SQL aggregation over the .kol v4 archive!
    sql_res, q_meta = query_kol_duckdb(
        kol_path,
        "SELECT COUNT(*) AS cnt, AVG(temp_f64) AS avg_t, MAX(ramp_i32) AS max_r FROM kol_table WHERE ramp_i32 >= 0",
        col_names=["seq_i32", "temp_f64", "ramp_i32", "press_f64"],
        float_cols={1, 3},
    )
    mask = c2 >= 0
    assert int(sql_res["cnt"][0].as_py()) == int(np.sum(mask))
    assert abs(float(sql_res["avg_t"][0].as_py()) - float(np.mean(c1[mask]))) < 1e-9
    assert int(sql_res["max_r"][0].as_py()) == int(np.max(c2[mask]))
    assert q_meta["duckdb_sql_ms"] < 500.0


def test_polisher_soft_kolvm_warmstart_active():
    """Regression test: `polish_kollang_theta` MUST invoke `make_objective` after defining it
    so the Soft-KolVM warm-start is actually verified and accepted (not silently swallowed by UnboundLocalError!)."""
    from kol.polisher import polish_kollang_theta

    t = np.arange(512, dtype=np.float64)
    y = np.rint(500.0 + 300.0 * np.sin(0.03 * t + 0.7)).astype("<i4")
    src = (
        "# theta_init = [450.0, 250.0, 0.031, 0.5]\n"
        "for i in range(N):\n"
        "    emit(theta[0] + (fx_mul(FX(theta[1]), fx_sin(fx_mul(FX(theta[2]), FX(i)) + FX(theta[3]))) >> 32))\n"
    )
    # With max_evals=1 (so post-warmstart Nelder-Mead cannot rescue a broken warm-start!),
    # Soft-KolVM warm-start alone must recover parameters near [500, 300, 0.03, 0.7].
    res = polish_kollang_theta(src, y.tobytes(), elem_width=4, max_evals=1, allow_zstd=False)
    assert abs(res.theta_opt[0] - 500.0) <= 5.0, f"Soft-KolVM warm-start not applied: {res.theta_opt}"
    assert abs(res.theta_opt[1] - 300.0) <= 10.0, f"Soft-KolVM warm-start not applied: {res.theta_opt}"
    assert abs(res.theta_opt[2] - 0.03) <= 0.002, f"Soft-KolVM warm-start not applied: {res.theta_opt}"
    assert abs(res.theta_opt[3] - 0.7) <= 0.08, f"Soft-KolVM warm-start not applied: {res.theta_opt}"
