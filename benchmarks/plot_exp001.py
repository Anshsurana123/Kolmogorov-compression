"""Generate publication-grade Phase 1 benchmark & ablation plots into `evidence/visuals/`."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_JSON = REPO_ROOT / "evidence" / "runs" / "EXP-001_phase1_baselines.json"
OUT_DIR = REPO_ROOT / "evidence" / "visuals"


def main() -> None:
    data = json.loads(EXP_JSON.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = data["datasets"]

    # ==================== FIGURE 1: Log-Scale Compression Ratio Across All 4 Tiers ====================
    short_names = [
        d["filename"]
        .replace(".bin", "")
        .replace(".txt", "")
        .replace(".csv", "")
        .replace("t1_", "[T1] ")
        .replace("t2_", "[T2] ")
        .replace("t3_", "[T3] ")
        .replace("t4_", "[T4] ")
        for d in datasets
    ]
    zstd_ratios = [d["baselines"]["zstd-19"]["ratio"] for d in datasets]
    xz_ratios = [d["baselines"]["xz-9"]["ratio"] for d in datasets]
    kol_ratios = [d["kol_classical"]["ratio"] for d in datasets]

    x = np.arange(len(datasets))
    w = 0.27
    fig, ax = plt.subplots(figsize=(13, 5.6), dpi=160)
    ax.bar(x - w, zstd_ratios, w, label="zstd -19", color="#5B8FF9")
    ax.bar(x, xz_ratios, w, label="xz -9 (LZMA)", color="#9270CA")
    ax.bar(x + w, kol_ratios, w, label="Ours: Phase 1 Classical KolVM (Zero-AI)", color="#E86452")

    ax.set_yscale("log")
    ax.axhline(1.0, color="#444444", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_ylabel("Compression Ratio (Raw / Compressed, log scale — higher is better)", fontsize=10)
    ax.set_title("EXP-001: 4-Tier Compression Ratio (Including Honest Tier 1/3/4 Negative Results)", fontsize=12, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(short_names, rotation=32, ha="right", fontsize=8.5)
    ax.legend(frameon=True, fontsize=9.5)
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_phase1_compression_ratios.png")
    plt.close(fig)

    # ==================== FIGURE 2: Asymmetry Pareto (Decompression MB/s vs Ratio) ====================
    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=160)
    for d in datasets:
        tier = d["tier"]
        if tier.startswith("Tier4"):
            color, marker = "#777777", "x"
        elif tier.startswith("Tier3"):
            color, marker = "#2E8B57", "s"
        elif tier.startswith("Tier2"):
            color, marker = "#D9480F", "o"
        else:
            color, marker = "#1C7ED6", "^"

        kr = d["kol_classical"]["ratio"]
        kd = d["kol_classical"]["decompress_mb_s"]
        ax.scatter(kr, kd, c=color, marker=marker, s=75, alpha=0.9, edgecolors="black", linewidths=0.5)
        ax.annotate(
            d["filename"].split("_")[0] + "_" + d["filename"].split("_")[1],
            (kr, kd),
            textcoords="offset points",
            xytext=(5, 4),
            fontsize=7.5,
        )

    # Overlay zstd-19 mean point for reference
    mean_z_r = float(np.mean(zstd_ratios))
    mean_z_d = float(np.mean([d["baselines"]["zstd-19"]["decompress_mb_s"] for d in datasets]))
    ax.scatter(mean_z_r, mean_z_d, c="#5B8FF9", marker="D", s=110, label=f"zstd -19 mean ({mean_z_r:.2f}x, {mean_z_d:.0f} MB/s)", edgecolors="black")

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("Compression Ratio (log scale — higher is better)", fontsize=10)
    ax.set_ylabel("Zero-AI Decompression Throughput (MB/s, log scale)", fontsize=10)
    ax.set_title("EXP-001: Compression Ratio vs. Zero-AI CPU Decompression Speed", fontsize=11.5, fontweight="bold")
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=9)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_phase1_asymmetry_pareto.png")
    plt.close(fig)

    # ==================== FIGURE 3: Three Built-In Ablation Studies ====================
    ab = data["ablations"]
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.3), dpi=160)

    # Panel A: RANSAC/L1 vs Naive L2
    ab_a = ab["ablation_A_ransac_l1_vs_l2"]
    axes[0].bar(
        ["Naive L2\nLeast Squares", "Robust\nRANSAC / L1"],
        [ab_a["naive_l2_total_bytes"], ab_a["ransac_l1_total_bytes"]],
        color=["#A0A0A0", "#E86452"],
        width=0.55,
    )
    axes[0].set_title(f"Ablation A: L1 vs L2 Fitting\n({ab_a['size_reduction_factor']}x smaller)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Compressed Bytes (lower is better)")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Symbolic Residual Boosting
    ab_b = ab["ablation_B_symbolic_residual_boosting"]
    b_labels = ["T2 Dual\nHarmonic", "T3 3-Harmonic\nVibration"]
    xb = np.arange(len(ab_b))
    axes[1].bar(xb - 0.18, [r["layer1_bytes"] for r in ab_b], 0.34, label="Layer 1 Only", color="#A0A0A0")
    axes[1].bar(xb + 0.18, [r["final_boosted_bytes"] for r in ab_b], 0.34, label="Boosted (L2/L3)", color="#2E8B57")
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(b_labels)
    axes[1].set_title("Ablation B: Symbolic\nResidual Boosting", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8)
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: Cross-Channel Causal Discovery
    ab_c = ab["ablation_C_cross_channel_causal"]
    c_labels = ["T2 4-Ch\nCausal Power", "T3 5-Ch\nWeather Station"]
    xc = np.arange(len(ab_c))
    axes[2].bar(xc - 0.18, [r["independent_channels_bytes"] for r in ab_c], 0.34, label="Independent Ch.", color="#A0A0A0")
    axes[2].bar(xc + 0.18, [r["cross_channel_causal_bytes"] for r in ab_c], 0.34, label="Cross-Ch. Causal", color="#1C7ED6")
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(c_labels)
    axes[2].set_title("Ablation C: Cross-Channel\nCausal Discovery", fontsize=10, fontweight="bold")
    axes[2].legend(fontsize=8)
    axes[2].grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle("EXP-001: Component Ablation Studies (Verified Bit-Exact KolVM Bytes)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_phase1_ablations.png")
    plt.close(fig)
    print(f"Generated 3 publication figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
