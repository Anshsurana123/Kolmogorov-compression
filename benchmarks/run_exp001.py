"""Automated Phase 1 Benchmark & Ablation Runner (`EXP-001`).

Benchmarks gzip-9, bzip2-9, xz-9, brotli-11, zstd-19, and our fully automated Zero-AI
Phase 1 Classical KolVM compressor across all 12 files in Tiers 1–4, plus 3 built-in ablations:
  A. RANSAC/L1 vs. Naive L2 polynomial fitting on sparse-spike data
  B. Symbolic Residual Boosting (Layer 1 vs. Layer 2/3) on multi-harmonic noisy waves
  C. Cross-Channel Causal Discovery (ON vs. Single-Channel OFF) on multi-channel IoT frames

Writes immutable evidence JSON to `evidence/runs/EXP-001_phase1_baselines.json`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from generate_corpus import DATA_DIR, generate_corpus
from kol.baselines import run_all_baselines
from kol.bridge import eval_channel_bytes, kol_cli_binary_size, pack_file
from kol.compressor import compress_file_classical
from kol.solvers import (
    solve_harmonics_boosted,
    solve_i32_channel_classical,
    solve_poly_l2_naive,
    solve_poly_ransac_l1,
)


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def run_ablations() -> dict:
    ablations: dict = {}

    # Ablation A: RANSAC/L1 vs. Naive L2 on t2_unseen_poly_sparse_spikes.bin
    poly_path = DATA_DIR / "t2_unseen_poly_sparse_spikes.bin"
    poly_bytes = poly_path.read_bytes()
    poly_arr = np.frombuffer(poly_bytes, dtype="<i4")

    l2_cand = solve_poly_l2_naive(poly_arr)
    l2_stats = eval_channel_bytes(poly_bytes, 4, l2_cand.bytecode)
    l1_cands = solve_poly_ransac_l1(poly_arr)
    l1_best = min(
        (eval_channel_bytes(poly_bytes, 4, c.bytecode) | {"solver": c.solver_name} for c in l1_cands),
        key=lambda d: d["total_bytes"],
    )
    ablations["ablation_A_ransac_l1_vs_l2"] = {
        "dataset": "t2_unseen_poly_sparse_spikes.bin",
        "raw_bytes": len(poly_bytes),
        "naive_l2_total_bytes": l2_stats["total_bytes"],
        "naive_l2_exact_match_pct": l2_stats["exact_match_pct"],
        "ransac_l1_total_bytes": l1_best["total_bytes"],
        "ransac_l1_exact_match_pct": l1_best["exact_match_pct"],
        "ransac_l1_solver": l1_best["solver"],
        "size_reduction_factor": round(l2_stats["total_bytes"] / max(l1_best["total_bytes"], 1), 2),
    }

    # Ablation B: Symbolic Residual Boosting (1 layer vs. boosted layers)
    boost_results = []
    for fname in ("t2_unseen_dual_harmonic_noisy.bin", "t3_sensor_3harmonic_vibration.bin"):
        raw = (DATA_DIR / fname).read_bytes()
        arr = np.frombuffer(raw, dtype="<i4")
        layers = solve_harmonics_boosted(raw, arr, max_layers=3)
        boost_results.append(
            {
                "dataset": fname,
                "raw_bytes": len(raw),
                "layers": [
                    {
                        "solver": c.solver_name,
                        "prog_bytes": len(c.bytecode),
                        "residual_bytes": c.eval_stats["residual_bytes"],
                        "total_bytes": c.total_bytes,
                    }
                    for c in layers
                ],
                "layer1_bytes": layers[0].total_bytes if layers else len(raw),
                "final_boosted_bytes": layers[-1].total_bytes if layers else len(raw),
                "boosting_gain_factor": round(
                    layers[0].total_bytes / max(layers[-1].total_bytes, 1), 2
                )
                if layers
                else 1.0,
            }
        )
    ablations["ablation_B_symbolic_residual_boosting"] = boost_results

    # Ablation C: Cross-Channel Causal Discovery (ON vs. Independent Single-Channel OFF)
    causal_results = []
    for fname, stride in (
        ("t2_unseen_4ch_causal_telemetry.bin", 4),
        ("t3_iot_weather_station_5ch.bin", 5),
    ):
        fpath = DATA_DIR / fname
        raw = fpath.read_bytes()
        mat = np.frombuffer(raw, dtype="<i4").reshape(-1, stride)
        indep_specs = []
        causal_specs = []
        prior_arrs = []
        prior_b = []
        causal_winners = []

        for c in range(stride):
            col = np.ascontiguousarray(mat[:, c], dtype="<i4")
            cb = col.tobytes()
            # Independent (prior_arrays = empty!)
            b_indep, _ = solve_i32_channel_classical(cb, (), ())
            indep_specs.append((4, b_indep.bytecode))
            # Causal-enabled (prior_arrays = 0..c-1!)
            b_causal, _ = solve_i32_channel_classical(cb, prior_arrs, prior_b)
            causal_specs.append((4, b_causal.bytecode))
            causal_winners.append({"ch": c, "indep": b_indep.solver_name, "causal": b_causal.solver_name})
            prior_arrs.append(col)
            prior_b.append(cb)

        with tempfile.TemporaryDirectory() as tmp:
            p_indep = pack_file(fpath, Path(tmp) / "indep.kol", "stride", indep_specs)
            p_causal = pack_file(fpath, Path(tmp) / "causal.kol", "stride", causal_specs)

        causal_results.append(
            {
                "dataset": fname,
                "raw_bytes": len(raw),
                "independent_channels_bytes": p_indep["archive_bytes"],
                "cross_channel_causal_bytes": p_causal["archive_bytes"],
                "causal_savings_pct": round(
                    100.0 * (1.0 - p_causal["archive_bytes"] / p_indep["archive_bytes"]), 2
                ),
                "channel_solvers": causal_winners,
            }
        )
    ablations["ablation_C_cross_channel_causal"] = causal_results
    return ablations


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--exp-id", default="EXP-001")
    parser.add_argument("--out", default="evidence/runs/EXP-001_phase1_baselines.json")
    args = parser.parse_args()

    manifest = generate_corpus()
    cli_bytes = kol_cli_binary_size()
    results = []

    print(f"=== Running {args.exp_id}: Phase 1 Automated Classical KolVM vs. Standard Baselines ===")
    print(f"Git SHA: {_git_sha()} | C_cli_native: {cli_bytes:,} B ({cli_bytes/1024:.2f} KB)\n")
    print(
        f"{'Dataset':<36} | {'Raw(B)':>7} | {'gzip-9':>7} | {'xz-9':>7} | {'br-11':>7} | {'zstd-19':>7} | {'Kol-P1':>7} | {'vs zstd':>8} | {'Dec MB/s':>8}"
    )
    print("-" * 120)

    with tempfile.TemporaryDirectory(prefix="kol_exp001_") as tmp:
        tmp_dir = Path(tmp)
        for item in manifest:
            fname = item["filename"]
            fpath = DATA_DIR / fname
            raw = fpath.read_bytes()

            baselines = run_all_baselines(raw)
            kol_out = tmp_dir / f"{fname}.kol"
            kol_run = compress_file_classical(fpath, kol_out)
            ps = kol_run.pack_stats

            zstd_b = baselines["zstd-19"].compressed_bytes
            kol_b = ps["archive_bytes"]
            gain_vs_zstd = zstd_b / max(kol_b, 1)

            print(
                f"{fname:<36} | {len(raw):>7} | "
                f"{baselines['gzip-9'].compressed_bytes:>7} | "
                f"{baselines['xz-9'].compressed_bytes:>7} | "
                f"{baselines['brotli-11'].compressed_bytes:>7} | "
                f"{zstd_b:>7} | {kol_b:>7} | {gain_vs_zstd:>7.2f}x | {ps['decompress_mb_s']:>8.1f}"
            )

            results.append(
                {
                    "filename": fname,
                    "tier": item["tier"],
                    "description": item["description"],
                    "raw_bytes": len(raw),
                    "sha256": item["sha256"],
                    "baselines": {k: v.to_dict() for k, v in baselines.items()},
                    "kol_classical": {
                        "archive_bytes": kol_b,
                        "header_bytes": ps["header_bytes"],
                        "prog_bytes": ps["prog_bytes"],
                        "residual_bytes": ps["residual_bytes"],
                        "mode": ps["mode"],
                        "lift_mode": kol_run.lift_mode,
                        "num_channels": ps["num_channels"],
                        "codecs": ps["codecs"],
                        "ratio": round(len(raw) / max(kol_b, 1), 4),
                        "gain_vs_zstd19": round(gain_vs_zstd, 4),
                        "compress_ms": kol_run.compress_ms,
                        "decompress_ms": ps["decompress_ms"],
                        "decompress_mb_s": ps["decompress_mb_s"],
                        "early_exited": kol_run.early_exited,
                        "sha256_verified": ps["sha256_verified"],
                        "chosen_solvers": kol_run.chosen_solvers,
                    },
                }
            )

    print("\nRunning Phase 1 Built-In Ablations (A: L1 vs L2, B: Residual Boosting, C: Causal Channels)...")
    ablations = run_ablations()

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "experiment_id": args.exp_id,
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "kol_cli_binary_bytes": cli_bytes,
        "corpus_size": len(results),
        "all_sha256_verified": all(r["kol_classical"]["sha256_verified"] for r in results),
        "datasets": results,
        "ablations": ablations,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved immutable evidence to {out_path}")

    # Print ablation summary
    ab_a = ablations["ablation_A_ransac_l1_vs_l2"]
    print(
        f"  [Ablation A] L2 naive={ab_a['naive_l2_total_bytes']} B ({ab_a['naive_l2_exact_match_pct']}% exact) "
        f"vs RANSAC/L1={ab_a['ransac_l1_total_bytes']} B ({ab_a['ransac_l1_exact_match_pct']}% exact) "
        f"-> {ab_a['size_reduction_factor']}x smaller!"
    )
    for b in ablations["ablation_B_symbolic_residual_boosting"]:
        print(
            f"  [Ablation B] {b['dataset']}: Layer1={b['layer1_bytes']} B -> Boosted={b['final_boosted_bytes']} B "
            f"({b['boosting_gain_factor']}x smaller)"
        )
    for c in ablations["ablation_C_cross_channel_causal"]:
        print(
            f"  [Ablation C] {c['dataset']}: Independent={c['independent_channels_bytes']} B -> Causal={c['cross_channel_causal_bytes']} B "
            f"({c['causal_savings_pct']}% extra savings)"
        )


if __name__ == "__main__":
    main()
