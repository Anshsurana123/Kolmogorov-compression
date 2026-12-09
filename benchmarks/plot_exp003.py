"""Generate Phase 2 (`EXP-003`) publication figures:
  - `fig4_ablationD_exact_vs_residual.png`: Empirical proof of The KoLMogorov Test exact-match cliff vs. Two-Part Residual Coding
  - Refreshed `fig1_phase1_compression_ratios.png` -> `fig1_exp003_compression_ratios.png` showing CSV lift win!
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_JSON = REPO_ROOT / "evidence" / "runs" / "EXP-003_phase2_csv_kollang_ablationD.json"
OUT_DIR = REPO_ROOT / "evidence" / "visuals"

SHORT = {
    "t1_fibonacci_mod32.bin": "T1-Fib",
    "t1_pi_ascii_50k.txt": "T1-Pi(rANS)",
    "t2_unseen_poly_sparse_spikes.bin": "T2-PolySpikes",
    "t2_unseen_dual_harmonic_noisy.bin": "T2-DualWave",
    "t2_unseen_custom_lcg.bin": "T2-LCG",
    "t2_unseen_4ch_causal_telemetry.bin": "T2-4chCausal",
    "t3_iot_weather_station_5ch.bin": "T3-Weather5ch",
    "t3_sensor_3harmonic_vibration.bin": "T3-Vib3H",
    "t3_iot_telemetry_ascii.csv": "T3-CSV(Lifted)",
    "t4_natural_english_prose.txt": "T4-Prose",
    "t4_crypto_random_noise.bin": "T4-Crypto",
    "t4_already_compressed_zst.bin": "T4-ZstBlob",
}


def main() -> None:
    data = json.loads(EXP_JSON.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = data["datasets"]

    # Figure 1 (EXP-003 updated with LIFT_CSV_SCHEMA win!)
    names = [SHORT.get(d["filename"], d["filename"]) for d in datasets]
    zstd_r = [d["baselines"]["zstd-19"]["ratio"] for d in datasets]
    xz_r = [d["baselines"]["xz-9"]["ratio"] for d in datasets]
    kol_r = [d["kol_phase2_classical"]["ratio"] for d in datasets]

    x = np.arange(len(datasets))
    w = 0.27
    fig, ax = plt.subplots(figsize=(12.6, 5.4), dpi=180)
    ax.bar(x - w, zstd_r, w, label="zstd -19", color="#5B8FF9")
    ax.bar(x, xz_r, w, label="xz -9 (LZMA)", color="#9270CA")
    ax.bar(x + w, kol_r, w, label="Ours: KolVM + LIFT_CSV_SCHEMA (Zero-AI)", color="#E86452")
    ax.set_yscale("log")
    ax.set_ylim(0.7, 1500)
    ax.axhline(1.0, color="#444444", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_ylabel("Compression Ratio (Raw / Compressed, log)", fontsize=10)
    ax.set_title("EXP-003: 4-Tier Compression Ratio (With Bit-Exact CSV Schema Lift — Beats zstd-19 on 9/12 Files)", fontsize=11.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(names, rotation=28, ha="right", fontsize=9)
    ax.legend(frameon=True, fontsize=9.5, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_exp003_compression_ratios.png")
    plt.close(fig)

    # Figure 4: Ablation D — Exact-Match Only (KoLMogorov Test Cliff) vs. Two-Part Residual Coding
    ab_d = [
        r for r in data["ablation_D_exact_only_vs_residual"]["per_dataset"]
        if r["tier"] in ("Tier2_UnseenNoisy", "Tier3_RealWorldIoT")
    ]
    d_names = [SHORT.get(r["filename"], r["filename"]) for r in ab_d]
    exact_ratios = [r["raw_bytes"] / r["exact_only_bytes"] for r in ab_d]
    two_part_ratios = [r["raw_bytes"] / r["two_part_residual_bytes"] for r in ab_d]

    xd = np.arange(len(ab_d))
    fig, ax = plt.subplots(figsize=(10.5, 4.8), dpi=180)
    ax.bar(xd - 0.19, exact_ratios, 0.36, label="Exact-Only Synthesis (KoLMogorov Test constraint)", color="#A0A0A0")
    ax.bar(xd + 0.19, two_part_ratios, 0.36, label="Ours: Two-Part MDL (Program + Residual Patching)", color="#2E8B57")
    ax.set_yscale("log")
    ax.set_ylim(0.7, 1600)
    ax.axhline(1.0, color="#B00020", linestyle="--", linewidth=1.0, alpha=0.8, label="1.0x (Total Collapse / Fallback)")
    for i, r in enumerate(ab_d):
        if r["exact_only_collapsed"]:
            ax.text(i - 0.19, 1.15, "COLLAPSE", ha="center", va="bottom", fontsize=7.2, color="#B00020", fontweight="bold", rotation=90)
        ax.text(i + 0.19, two_part_ratios[i] * 1.12, f"{two_part_ratios[i]:.1f}x", ha="center", va="bottom", fontsize=8, fontweight="bold", color="#1B5E20")

    ax.set_ylabel("Compression Ratio (log scale — higher is better)", fontsize=10)
    ax.set_title("EXP-003 Ablation D: Solving the Exact-Match Cliff on Unseen Noisy & Real-World IoT Data", fontsize=11.5, fontweight="bold")
    ax.set_xticks(xd)
    ax.set_xticklabels(d_names, rotation=20, ha="right", fontsize=9)
    ax.legend(frameon=True, fontsize=8.8, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig4_ablationD_exact_vs_residual.png")
    plt.close(fig)
    print(f"Generated EXP-003 figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
