"""Generate publication-grade Phase 1 benchmark & ablation plots into `evidence/visuals/`."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = REPO_ROOT / "evidence" / "visuals"

SHORT_LABELS = {
    "t1_fibonacci_mod32.bin": "T1-Fib",
    "t1_pi_ascii_50k.txt": "T1-Pi(rANS)",
    "t2_unseen_poly_sparse_spikes.bin": "T2-PolySpikes",
    "t2_unseen_dual_harmonic_noisy.bin": "T2-DualWave",
    "t2_unseen_custom_lcg.bin": "T2-LCG",
    "t2_unseen_4ch_causal_telemetry.bin": "T2-4chCausal",
    "t3_iot_weather_station_5ch.bin": "T3-Weather5ch",
    "t3_sensor_3harmonic_vibration.bin": "T3-Vib3H",
    "t3_iot_telemetry_ascii.csv": "T3-CSV(P1 gap)",
    "t4_natural_english_prose.txt": "T4-Prose",
    "t4_crypto_random_noise.bin": "T4-Crypto",
    "t4_already_compressed_zst.bin": "T4-ZstBlob",
}

PARETO_OFFSETS = {
    "t1_fibonacci_mod32.bin": (-34, -14),
    "t1_pi_ascii_50k.txt": (7, -11),
    "t2_unseen_poly_sparse_spikes.bin": (7, 4),
    "t2_unseen_dual_harmonic_noisy.bin": (8, 4),
    "t2_unseen_custom_lcg.bin": (-42, 7),
    "t2_unseen_4ch_causal_telemetry.bin": (7, -3),
    "t3_iot_weather_station_5ch.bin": (7, 4),
    "t3_sensor_3harmonic_vibration.bin": (7, -11),
    "t3_iot_telemetry_ascii.csv": (7, 6),
    "t4_natural_english_prose.txt": (7, -10),
    "t4_crypto_random_noise.bin": (8, 5),
    "t4_already_compressed_zst.bin": (8, -11),
}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="evidence/runs/EXP-002_phase1_fixed_solvers.json")
    args = parser.parse_args()
    data = json.loads((REPO_ROOT / args.input).read_text(encoding="utf-8"))
    exp_id = data.get("experiment_id", "EXP-002")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    datasets = data["datasets"]

    # ==================== FIGURE 1: Log-Scale Compression Ratio Across All 4 Tiers ====================
    bar_names = [SHORT_LABELS.get(d["filename"], d["filename"]) for d in datasets]
    zstd_ratios = [d["baselines"]["zstd-19"]["ratio"] for d in datasets]
    xz_ratios = [d["baselines"]["xz-9"]["ratio"] for d in datasets]
    kol_ratios = [d["kol_classical"]["ratio"] for d in datasets]

    x = np.arange(len(datasets))
    w = 0.27
    fig, ax = plt.subplots(figsize=(12.6, 5.4), dpi=180)
    ax.bar(x - w, zstd_ratios, w, label="zstd -19", color="#5B8FF9")
    ax.bar(x, xz_ratios, w, label="xz -9 (LZMA)", color="#9270CA")
    ax.bar(x + w, kol_ratios, w, label="Ours: Phase 1 Classical KolVM (Zero-AI)", color="#E86452")

    ax.set_yscale("log")
    ax.set_ylim(0.7, 1500)
    ax.axhline(1.0, color="#444444", linestyle="--", linewidth=0.9, alpha=0.7)
    ax.set_ylabel("Compression Ratio (Raw / Compressed, log)", fontsize=10)
    ax.set_title(
        f"{exp_id}: 4-Tier Compression Ratio (Including Honest Tier 1/3/4 Negative Results)",
        fontsize=12,
        fontweight="bold",
    )
    ax.set_xticks(x)
    ax.set_xticklabels(bar_names, rotation=28, ha="right", fontsize=9)
    ax.legend(frameon=True, fontsize=9.5, loc="upper right")
    ax.grid(axis="y", linestyle=":", alpha=0.5)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig1_phase1_compression_ratios.png")
    plt.close(fig)

    # ==================== FIGURE 2: Asymmetry Pareto (Decompression MB/s vs Ratio) ====================
    fig, ax = plt.subplots(figsize=(9.4, 5.8), dpi=180)
    tier_meta = {
        "Tier1_KnownMath": ("#1C7ED6", "^", "Ours: Tier 1 (Known Math)"),
        "Tier2_UnseenNoisy": ("#D9480F", "o", "Ours: Tier 2 (Unseen Laws + Noise)"),
        "Tier3_RealWorldIoT": ("#2E8B57", "s", "Ours: Tier 3 (Real-World IoT / CSV)"),
        "Tier4_NegativeControl": ("#666666", "X", "Ours: Tier 4 (Negative Controls)"),
    }
    seen_tiers: set[str] = set()
    for d in datasets:
        tier = d["tier"]
        color, marker, t_label = tier_meta[tier]
        kr = d["kol_classical"]["ratio"]
        kd = d["kol_classical"]["decompress_mb_s"]
        lbl = t_label if tier not in seen_tiers else None
        seen_tiers.add(tier)
        ax.scatter(kr, kd, c=color, marker=marker, s=80, alpha=0.92, edgecolors="black", linewidths=0.5, label=lbl)
        dx, dy = PARETO_OFFSETS.get(d["filename"], (6, 4))
        ax.annotate(
            SHORT_LABELS.get(d["filename"], d["filename"]),
            (kr, kd),
            textcoords="offset points",
            xytext=(dx, dy),
            fontsize=8,
        )

    # Overlay zstd-19 mean point & literature FineZip GPU decode reference (~10 MB / 4 hrs ~ 0.0007 MB/s)
    mean_z_r = float(np.mean(zstd_ratios))
    mean_z_d = float(np.mean([d["baselines"]["zstd-19"]["decompress_mb_s"] for d in datasets]))
    ax.scatter(
        mean_z_r,
        mean_z_d,
        c="#5B8FF9",
        marker="D",
        s=115,
        edgecolors="black",
        label=f"zstd -19 mean ({mean_z_r:.2f}x, {mean_z_d:.0f} MB/s)",
    )
    ax.scatter(
        6.0,
        0.0007,
        c="#A61E4D",
        marker="*",
        s=150,
        edgecolors="black",
        label="FineZip lit. ref. (GPU LLM decode ~0.0007 MB/s)",
    )

    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(0.7, 1600)
    ax.set_ylim(0.0002, 25000)
    ax.set_xlabel("Compression Ratio (log scale — higher is better)", fontsize=10)
    ax.set_ylabel("Decompression Throughput (MB/s, log scale)", fontsize=10)
    ax.set_title(
        f"{exp_id}: Compression Ratio vs. Zero-AI CPU Decompression Speed",
        fontsize=11.5,
        fontweight="bold",
    )
    ax.grid(True, which="both", linestyle=":", alpha=0.45)
    ax.legend(loc="lower right", fontsize=8.2, frameon=True)
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig2_phase1_asymmetry_pareto.png")
    plt.close(fig)

    # ==================== FIGURE 3: Three Built-In Ablation Studies ====================
    ab = data["ablations"]
    fig, axes = plt.subplots(1, 3, figsize=(13.4, 4.5), dpi=180)

    # Panel A: RANSAC/L1 vs Naive L2
    ab_a = ab["ablation_A_ransac_l1_vs_l2"]
    vals_a = [ab_a["naive_l2_total_bytes"], ab_a["ransac_l1_total_bytes"]]
    bars_a = axes[0].bar(["Naive L2\nLeast Squares", "Robust\nRANSAC / L1"], vals_a, color=["#A0A0A0", "#E86452"], width=0.52)
    for b, v in zip(bars_a, vals_a):
        axes[0].text(b.get_x() + b.get_width() / 2, v + 1800, f"{v:,} B", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    axes[0].set_ylim(0, max(vals_a) * 1.18)
    axes[0].set_title(f"Ablation A: L1 vs L2 Fitting\n({ab_a['size_reduction_factor']}x smaller)", fontsize=10, fontweight="bold")
    axes[0].set_ylabel("Compressed Bytes (lower is better)")
    axes[0].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel B: Symbolic Residual Boosting
    ab_b = ab["ablation_B_symbolic_residual_boosting"]
    b_labels = ["T2 Dual\nHarmonic", "T3 3-Harmonic\nVibration"]
    xb = np.arange(len(ab_b))
    v_b1 = [r["layer1_bytes"] for r in ab_b]
    v_b2 = [r["final_boosted_bytes"] for r in ab_b]
    b1 = axes[1].bar(xb - 0.18, v_b1, 0.34, label="Layer 1 Only", color="#A0A0A0")
    b2 = axes[1].bar(xb + 0.18, v_b2, 0.34, label="Boosted (L2/L3)", color="#2E8B57")
    for b, v in zip(b1, v_b1):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 900, f"{v:,}", ha="center", va="bottom", fontsize=7.8)
    for b, v, r in zip(b2, v_b2, ab_b):
        axes[1].text(b.get_x() + b.get_width() / 2, v + 900, f"{v:,}\n({r['boosting_gain_factor']}x)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#1B5E20")
    axes[1].set_ylim(0, max(v_b1) * 1.24)
    axes[1].set_xticks(xb)
    axes[1].set_xticklabels(b_labels)
    axes[1].set_title("Ablation B: Symbolic\nResidual Boosting", fontsize=10, fontweight="bold")
    axes[1].legend(fontsize=8, loc="upper right")
    axes[1].grid(axis="y", linestyle=":", alpha=0.5)

    # Panel C: Cross-Channel Causal Discovery
    ab_c = ab["ablation_C_cross_channel_causal"]
    c_labels = ["T2 4-Ch\nCausal Power", "T3 5-Ch\nWeather Station"]
    xc = np.arange(len(ab_c))
    v_c1 = [r["independent_channels_bytes"] for r in ab_c]
    v_c2 = [r["cross_channel_causal_bytes"] for r in ab_c]
    c1 = axes[2].bar(xc - 0.18, v_c1, 0.34, label="Independent Ch.", color="#A0A0A0")
    c2 = axes[2].bar(xc + 0.18, v_c2, 0.34, label="Cross-Ch. Causal", color="#1C7ED6")
    for b, v in zip(c1, v_c1):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 550, f"{v:,}", ha="center", va="bottom", fontsize=7.8)
    for b, v, r in zip(c2, v_c2, ab_c):
        axes[2].text(b.get_x() + b.get_width() / 2, v + 550, f"{v:,}\n(-{r['causal_savings_pct']:.1f}%)", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#0B5394")
    axes[2].set_ylim(0, max(v_c1) * 1.26)
    axes[2].set_xticks(xc)
    axes[2].set_xticklabels(c_labels)
    axes[2].set_title("Ablation C: Cross-Channel\nCausal Discovery", fontsize=10, fontweight="bold")
    axes[2].legend(fontsize=8, loc="upper right")
    axes[2].grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(f"{exp_id}: Component Ablation Studies (Verified Bit-Exact KolVM Bytes)", fontsize=12, fontweight="bold")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "fig3_phase1_ablations.png")
    plt.close(fig)
    print(f"Generated 3 polished publication figures in {OUT_DIR}")


if __name__ == "__main__":
    main()
