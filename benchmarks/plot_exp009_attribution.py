"""Generate EXP-009 publication figure (`evidence/visuals/fig7_component_attribution.png`):
Two-panel visual separating what ACTUALLY does the compression work across regimes:
  - Panel A (Genuine Third-Party Real-World Data): Compares zstd-19, Best Shuf+zstd Domain,
    Best Specialized Signal Codec (FLAC -12 / WavPack -3), Layer-2 Lift+DSP ONLY (HALT), and
    Layer-3 Full Kol (+KolVM) — showing 95.2%-100.0% comes from Lift+DSP and 0.0%-4.8% from KolVM.
  - Panel B (Algorithmic & Coupled Telemetry — Tier 1/2/2b): Shows where KolVM program synthesis
    genuinely delivers 1.26x-781x extra savings ON TOP OF Layer-2 Lift+DSP (HALT)!
"""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
EXP_JSON = REPO_ROOT / "evidence" / "runs" / "EXP-009_attribution_and_codecs.json"
OUT_PATH = REPO_ROOT / "evidence" / "visuals" / "fig7_component_attribution.png"


def main() -> None:
    data = json.loads(EXP_JSON.read_text(encoding="utf-8"))
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)

    # Panel A: Genuine Third-Party Real-World Datasets (View 1 Raw + View 2 Columnar)
    v1 = {r["name"]: r for r in data["section1_third_party_attribution"]["view1_raw_as_downloaded"]}
    v2 = {r["name"]: r for r in data["section1_third_party_attribution"]["view2_quantized_columnar"]}

    panel_a_items = [
        ("Open-Meteo\nBoston (Raw)", v1["openmeteo_boston_2025.csv"], False),
        ("MIT-BIH ECG\n650k (Raw 212)", v1["mitbih_record100.dat"], False),
        ("NOAA Buoy\n41009 (Raw)", v1["noaa_buoy_41009.txt"], False),
        ("USGS Quakes\n(Raw CSV)", v1["usgs_earthquakes_week.csv"], False),
        ("Boston Wx\n(Col i32)", v2["boston_weather_2025_i32_bin"], True),
        ("MIT-BIH 30k\n(Col i32)", v2["mitbih_rec100_30k_i32_bin"], True),
        ("NOAA Buoy\n(Col i32)", v2["noaa_buoy_41009_i32_bin"], True),
    ]

    # Plot compression ratio (Raw / Compressed, higher is better) for clarity across vastly different file sizes!
    labels_a = [lbl for lbl, _, _ in panel_a_items]
    z19_a, sig_a, halt_a, kol_a, vm_pct_a = [], [], [], [], []
    for _, r, is_v2 in panel_a_items:
        raw = r["raw_bytes"]
        z19_a.append(raw / r["l0_zstd19_bytes"])
        if is_v2:
            sig_b = r["specialized_signal_codecs"]["best_signal_codec_bytes"] or r["l1_best_shuf_domain_bytes"]
            sig_a.append(raw / sig_b)
            halt_a.append(raw / r["l2_halt_lift_dsp_cmin_bytes"])
            kol_a.append(raw / r["l3_kol_cmin_bytes"])
            vm_pct_a.append(r["vm_program_share_pct_cmin"])
        else:
            sig_b = r.get("specialized_signal_codecs", {}).get("best_signal_codec_bytes")
            sig_a.append((raw / sig_b) if sig_b else np.nan)
            halt_a.append(raw / r["l2_halt_lift_dsp_cfull_bytes"])
            kol_a.append(raw / r["l3_kol_cfull_bytes"])
            vm_pct_a.append(r["vm_program_share_pct_cfull"])

    # Panel B: Core Algorithmic / Harmonic / Causal Corpus (Tier 1/2/2b)
    s2 = {r["filename"]: r for r in data["section2_core_corpus_attribution"]}
    panel_b_specs = [
        ("T1-Fib\n(Rec2)", "t1_fibonacci_mod32.bin"),
        ("T2-LCG\n(PRNG)", "t2_unseen_custom_lcg.bin"),
        ("T2-Poly\n+Spikes", "t2_unseen_poly_sparse_spikes.bin"),
        ("T2-4ch\nCausal", "t2_unseen_4ch_causal_telemetry.bin"),
        ("T2b-Wx\n5ch", "t3_iot_weather_station_5ch.bin"),
        ("T2b-Vib\n3Harm", "t3_sensor_3harmonic_vibration.bin"),
        ("T2b-IoT\nCSV", "t3_iot_telemetry_ascii.csv"),
        ("T2-Dual\nHarm", "t2_unseen_dual_harmonic_noisy.bin"),
    ]
    labels_b = [lbl for lbl, _ in panel_b_specs]
    z19_b, sig_b_list, halt_b, kol_b, vm_gain_b = [], [], [], [], []
    for _, fn in panel_b_specs:
        r = s2[fn]
        raw = r["raw_bytes"]
        z19_b.append(raw / r["l0_zstd19_bytes"])
        sb = r.get("specialized_signal_codecs", {}).get("best_signal_codec_bytes")
        sig_b_list.append((raw / sb) if sb else np.nan)
        halt_b.append(raw / r["l2_halt_lift_dsp_cfull_bytes"])
        kol_b.append(raw / r["l3_kol_cfull_bytes"])
        vm_gain_b.append(r["kol_vs_halt_cfull"])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.4, 5.8), dpi=180)

    # --- Panel A ---
    xa = np.arange(len(labels_a))
    w = 0.20
    ax1.bar(xa - 1.5 * w, z19_a, w, label="L0: zstd -19 (blind bytes)", color="#8C9BB5")
    ax1.bar(xa - 0.5 * w, np.nan_to_num(sig_a, nan=0.0), w, label="Specialized: Best of FLAC-12 / WavPack-3", color="#F59F00")
    ax1.bar(xa + 0.5 * w, halt_a, w, label="L2: Lift + DSP ONLY (1B HALT, 0% VM)", color="#4F9CFF")
    ax1.bar(xa + 1.5 * w, kol_a, w, label="L3: Full Kol (+KolVM Programs)", color="#2ECC71")

    for i, pct in enumerate(vm_pct_a):
        top = max(halt_a[i], kol_a[i])
        tag = f"VM:+{pct:.1f}%" if pct >= 0.1 else "VM:0%"
        col = "#1B5E20" if pct >= 1.0 else "#555555"
        ax1.text(xa[i] + 1.1 * w, top + 0.55, tag, ha="center", va="bottom", fontsize=7.6, fontweight="bold", color=col)

    ax1.axvline(3.5, color="#999999", linestyle="--", linewidth=0.9, alpha=0.8)
    ax1.set_ylim(0, max(kol_a) * 1.28)
    y_top = ax1.get_ylim()[1]
    ax1.text(1.5, y_top * 0.93, "View 1: Raw Files", ha="center", fontsize=8.5, color="#444444", style="italic")
    ax1.text(5.0, y_top * 0.62, "View 2: Columnar", ha="center", fontsize=8.5, color="#444444", style="italic")
    ax1.set_title("A. Real-World Third-Party Data: Lift + Classical DSP Does 95%-100%", fontsize=10.5, fontweight="bold")
    ax1.set_ylabel("Compression Ratio (Raw / Compressed, higher = better)", fontsize=9.5)
    ax1.set_xticks(xa)
    ax1.set_xticklabels(labels_a, fontsize=8.2)
    ax1.legend(frameon=True, fontsize=7.8, loc="upper right")
    ax1.grid(axis="y", linestyle=":", alpha=0.5)

    # --- Panel B ---
    xb = np.arange(len(labels_b))
    ax2.bar(xb - 1.5 * w, z19_b, w, label="L0: zstd -19", color="#8C9BB5")
    ax2.bar(xb - 0.5 * w, np.nan_to_num(sig_b_list, nan=0.0), w, label="Specialized: Best of FLAC-12 / WavPack-3", color="#F59F00")
    ax2.bar(xb + 0.5 * w, halt_b, w, label="L2: Lift + DSP ONLY (1B HALT)", color="#4F9CFF")
    ax2.bar(xb + 1.5 * w, kol_b, w, label="L3: Full Kol (+KolVM Programs)", color="#E86452")
    ax2.set_yscale("log")
    ax2.set_ylim(0.8, 2200)

    for i, g in enumerate(vm_gain_b):
        txt = f"{g:.0f}x" if g >= 10 else f"{g:.2f}x"
        ax2.text(xb[i] + 1.5 * w, kol_b[i] * 1.15, f"+{txt}", ha="center", va="bottom", fontsize=7.8, fontweight="bold", color="#B00020")

    ax2.set_title("B. Algorithmic & Coupled Telemetry: KolVM Beats Lift+DSP by 1.26x-483x", fontsize=10.5, fontweight="bold")
    ax2.set_ylabel("Compression Ratio (log scale, higher = better)", fontsize=9.5)
    ax2.set_xticks(xb)
    ax2.set_xticklabels(labels_b, fontsize=8.2)
    ax2.legend(frameon=True, fontsize=7.8, loc="upper right")
    ax2.grid(axis="y", linestyle=":", alpha=0.5)

    fig.suptitle(
        "EXP-009 Component Attribution: Where Format Lifting + DSP Dominates vs. Where KolVM Program Synthesis Dominates",
        fontsize=12.0,
        fontweight="bold",
        y=0.99,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.95])
    fig.savefig(OUT_PATH)
    plt.close(fig)
    print(f"Saved component attribution figure to {OUT_PATH}")


if __name__ == "__main__":
    main()
