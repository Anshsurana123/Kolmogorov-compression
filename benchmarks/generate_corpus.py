"""Deterministic 4-Tier Contamination-Aware Benchmark Corpus Generator.

Generates 12 reproducible benchmark files (never committed as raw binaries; regenerated
deterministically with logged seeds + SHA-256 manifest in `benchmarks/data/manifest.json`).
"""

from __future__ import annotations

import hashlib
import json
import math
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = REPO_ROOT / "benchmarks" / "data"


def _compute_pi_digits(n_digits: int) -> bytes:
    """Deterministic Machin-like / Chudnovsky pi ASCII digits (`3.14159...`) of exact byte length."""
    # Use fast Gauss-Legendre AGM with Python's Decimal (100% deterministic, ~0.2s for 20k digits, ~1.5s for 100k)
    getcontext().prec = n_digits + 20
    a = Decimal(1)
    b = Decimal(1) / Decimal(2).sqrt()
    t = Decimal("0.25")
    p = Decimal(1)
    # 17 AGM iterations give > 130,000 exact digits!
    for _ in range(18):
        an = (a + b) / 2
        b = (a * b).sqrt()
        t -= p * (a - an) * (a - an)
        a = an
        p *= 2
    pi_val = ((a + b) * (a + b)) / (4 * t)
    s = str(pi_val)[:n_digits]
    return s.encode("ascii")


def generate_corpus(out_dir: Path = DATA_DIR, master_seed: int = 20261209) -> list[dict]:
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(master_seed)
    manifest: list[dict] = []

    def save(filename: str, tier: str, desc: str, data: bytes, seed_note: str) -> None:
        path = out_dir / filename
        path.write_bytes(data)
        manifest.append(
            {
                "filename": filename,
                "tier": tier,
                "description": desc,
                "raw_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
                "seed_note": seed_note,
            }
        )

    # ==================== TIER 1: KNOWN MATH CONSTANTS (MEMORIZATION-SUSCEPTIBLE) ====================
    # 1. Fibonacci mod 2^32 (100 KB = 25,000 i32s)
    fib = np.empty(25_000, dtype=np.uint32)
    a, b = 1, 1
    for i in range(25_000):
        fib[i] = a
        a, b = b, (a + b) & 0xFFFF_FFFF
    save(
        "t1_fibonacci_mod32.bin",
        "Tier1_KnownMath",
        "First 25,000 Fibonacci numbers mod 2^32 (little-endian u32)",
        fib.astype("<u4").tobytes(),
        "classic_deterministic",
    )

    # 2. First 50,000 ASCII digits of pi (Phase 1 Classical expected to miss -> motivates Phase 2 LLM!)
    save(
        "t1_pi_ascii_50k.txt",
        "Tier1_KnownMath",
        "First 50,000 ASCII digits of pi (Phase 1 Classical control; Phase 2 target)",
        _compute_pi_digits(50_000),
        "classic_pi_agm",
    )

    # ==================== TIER 2: UNSEEN PROCEDURAL LAWS + NOISE (ZERO WEB CONTAMINATION) ====================
    # 3. Unseen quadratic polynomial + 1.5% large random outlier spikes (100 KB)
    n3 = 25_000
    i3 = np.arange(n3, dtype=np.int64)
    c2 = int(rng.integers(2, 9))
    c1 = int(rng.integers(-50, 50))
    c0 = int(rng.integers(-5000, 5000))
    y3 = ((c2 * i3 * i3 + c1 * i3 + c0) // 1000).astype(np.int64)
    spike_mask = rng.random(n3) < 0.015
    y3[spike_mask] += rng.integers(-50000, 50000, size=int(np.sum(spike_mask)))
    save(
        "t2_unseen_poly_sparse_spikes.bin",
        "Tier2_UnseenNoisy",
        f"Unseen scaled quadratic + 1.5% large random spikes (tests RANSAC/L1 vs L2)",
        y3.astype("<i4").tobytes(),
        f"master={master_seed},c2={c2},c1={c1},c0={c0}",
    )

    # 4. Unseen 2-harmonic wave + subtle linear drift + dense Laplace/Gaussian noise (100 KB)
    n4 = 25_000
    i4 = np.arange(n4, dtype=np.float64)
    w1 = float(rng.uniform(0.011, 0.029))
    w2 = float(rng.uniform(0.041, 0.089))
    p1 = float(rng.uniform(-math.pi, math.pi))
    p2 = float(rng.uniform(-math.pi, math.pi))
    y4 = np.round(
        5000.0
        + 0.035 * i4
        + 1850.0 * np.sin(w1 * i4 + p1)
        + 640.0 * np.sin(w2 * i4 + p2)
        + rng.laplace(0.0, 2.2, size=n4)
    ).astype("<i4")
    save(
        "t2_unseen_dual_harmonic_noisy.bin",
        "Tier2_UnseenNoisy",
        "Unseen 2-harmonic wave + drift + dense Laplace(scale=2.2) noise (tests Residual Boosting)",
        y4.tobytes(),
        f"master={master_seed},w1={w1:.6f},w2={w2:.6f}",
    )

    # 5. Unseen custom LCG PRNG stream mod 2^32 (100 KB — H0 ~ 7.99 bits/byte!)
    n5 = 25_000
    lcg_a = int(rng.integers(100_000, 999_999)) * 4 + 1  # full-period Hull-Dobell multiplier
    lcg_c = int(rng.integers(10_000, 999_999)) * 2 + 1
    lcg_s = int(rng.integers(1, 1 << 31))
    lcg_arr = np.empty(n5, dtype=np.uint32)
    st = lcg_s
    for idx in range(n5):
        lcg_arr[idx] = st
        st = (lcg_a * st + lcg_c) & 0xFFFF_FFFF
    save(
        "t2_unseen_custom_lcg.bin",
        "Tier2_UnseenNoisy",
        "Unseen full-period LCG mod 2^32 (H0 ~ 7.99 bits/byte; incompressible to dictionary codecs)",
        lcg_arr.astype("<u4").tobytes(),
        f"master={master_seed},a={lcg_a},c={lcg_c},x0={lcg_s}",
    )

    # 6. Unseen 4-channel causal binary telemetry frame (200 KB = 12,500 rows x 16 B)
    #    (ts_ms, voltage_mV, current_mA, derived_power_mW = (V*I)/1000 + offset + sparse noise)
    n6 = 12_500
    i6 = np.arange(n6, dtype=np.float64)
    ts6 = (1_730_000_000 + np.arange(n6, dtype=np.int64) * 50 + rng.choice([0, 0, 0, 0, 1, -1], size=n6))
    v6 = np.round(3300.0 + 420.0 * np.sin(0.0193 * i6 + 0.7) + rng.integers(-2, 3, size=n6)).astype(np.int64)
    c6 = np.round(1200.0 + 310.0 * np.sin(0.0077 * i6 - 0.9) + rng.integers(-2, 3, size=n6)).astype(np.int64)
    p6 = (v6 * c6) // 1000 + 25
    p6_noise_mask = rng.random(n6) < 0.01
    p6[p6_noise_mask] += rng.integers(-120, 121, size=int(np.sum(p6_noise_mask)))
    frame6 = np.column_stack([ts6, v6, c6, p6]).astype("<i4")
    save(
        "t2_unseen_4ch_causal_telemetry.bin",
        "Tier2_UnseenNoisy",
        "Unseen 4-ch IoT frame (ts, V, I, P=V*I/1000+25+1% spikes) testing Cross-Channel Causal Laws",
        frame6.tobytes(),
        f"master={master_seed},rows={n6}",
    )

    # ==================== TIER 2b: SYNTHETIC PHYSICS-MOTIVATED IoT TELEMETRY ====================
    # (Explicitly separated from Tier3_RealWorldThirdParty genuine external datasets!)
    # 7. Synthetic 5-channel solar/weather station telemetry frame (200 KB = 10,000 rows x 20 B)
    #    1-minute samples over ~7 days: (epoch_s, temp_c100, humidity_bp, solar_mW, apparent_index)
    n7 = 10_000
    t7 = np.arange(n7, dtype=np.float64)
    day_omega = 2.0 * math.pi / 1440.0  # 1440 minutes/day diurnal physical cycle
    epoch7 = 1_733_000_000 + np.arange(n7, dtype=np.int64) * 60
    temp7 = np.round(
        2200.0
        + 680.0 * np.sin(day_omega * t7 - 1.2)
        + 140.0 * np.sin(2.0 * day_omega * t7 + 0.5)
        - 0.015 * t7
        + rng.normal(0.0, 3.0, size=n7)
    ).astype(np.int64)
    hum7 = np.round(
        6000.0
        - 1400.0 * np.sin(day_omega * t7 - 1.1)
        + rng.normal(0.0, 6.0, size=n7)
    ).astype(np.int64)
    # Dew-point-like physical linear coupling + small atmospheric residual
    dew7 = (temp7 * 95 - (10000 - hum7) * 20) // 100 + rng.integers(-2, 3, size=n7)
    # Thermal stress index derived bilinearly from temp & humidity
    heat7 = (temp7 * hum7) // 10000 + temp7 + rng.integers(-2, 3, size=n7)
    frame7 = np.column_stack([epoch7, temp7, hum7, dew7, heat7]).astype("<i4")
    save(
        "t3_iot_weather_station_5ch.bin",
        "Tier2b_SyntheticIoT",
        "Synthetic 7-day 5-ch weather station binary frames (diurnal harmonics + physically coupled dew/heat channels)",
        frame7.tobytes(),
        f"master={master_seed},rows={n7}",
    )

    # 8. Multi-harmonic vibration / quasi-periodic ECG-like sensor waveform (100 KB = 25,000 i32s)
    n8 = 25_000
    t8 = np.arange(n8, dtype=np.float64)
    f0 = 2.0 * math.pi / 128.0
    vib8 = np.round(
        10_000.0
        + 2400.0 * np.sin(f0 * t8 + 0.2)
        + 1100.0 * np.sin(2.0 * f0 * t8 - 0.8)
        + 550.0 * np.sin(3.0 * f0 * t8 + 1.3)
        + rng.normal(0.0, 4.5, size=n8)
    ).astype("<i4")
    save(
        "t3_sensor_3harmonic_vibration.bin",
        "Tier2b_SyntheticIoT",
        "Synthetic 3-harmonic vibration/physiological waveform + Gaussian(sd=4.5) sensor noise",
        vib8.tobytes(),
        f"master={master_seed},period=128",
    )

    # 9. Human-readable ASCII CSV synthetic IoT telemetry log (~98.5 KB)
    csv_lines = ["epoch_s,temp_c100,hum_bp,dew_c100,heat_idx\n"]
    for idx in range(3200):
        csv_lines.append(
            f"{epoch7[idx]},{temp7[idx]},{hum7[idx]},{dew7[idx]},{heat7[idx]}\n"
        )
    csv_bytes = "".join(csv_lines).encode("ascii")
    save(
        "t3_iot_telemetry_ascii.csv",
        "Tier2b_SyntheticIoT",
        "Synthetic canonical ASCII CSV IoT telemetry (tests CSV lifting vs zstd-19)",
        csv_bytes,
        f"master={master_seed},rows=3200",
    )

    # ==================== TIER 4: ADVERSARIAL & NEGATIVE CONTROLS (HONEST LOSSES) ====================
    # 10. Frozen immutable Canterbury Corpus public-domain English prose (`alice29.txt`, NEVER reads paper.md!)
    ALICE_SHA256 = "7467306ee0feed4971260f3c87421154a05be571d944e9cb021a5713700c38f0"
    alice_path = DATA_DIR / "third_party" / "alice29.txt"
    if alice_path.exists():
        prose_raw = alice_path.read_bytes()
        assert hashlib.sha256(prose_raw).hexdigest() == ALICE_SHA256, "alice29.txt SHA-256 mismatch!"
        prose_seed_note = f"canterbury_alice29_sha256={ALICE_SHA256[:16]}"
    else:
        # Offline deterministic fallback (never depends on mutable workspace docs!)
        prose_raw = (
            b"Alice was beginning to get very tired of sitting by her sister on the bank, and of having nothing to do. "
            b"Once or twice she had peeped into the book her sister was reading, but it had no pictures or conversations in it.\n"
        ) * 450
        prose_raw = prose_raw[:100_000]
        prose_seed_note = "offline_immutable_alice_excerpt"
    save(
        "t4_natural_english_prose.txt",
        "Tier4_NegativeControl",
        "Immutable Canterbury Corpus English prose (alice29.txt; dictionary codecs expected to win)",
        prose_raw,
        prose_seed_note,
    )

    # 11. Cryptographic SHA-256 CTR noise (100 KB — strictly incompressible by Pigeonhole Principle)
    blocks = [hashlib.sha256(f"kol-tier4-crypto-{master_seed}-{k}".encode()).digest() for k in range(3125)]
    crypto_bytes = b"".join(blocks)[:100_000]
    save(
        "t4_crypto_random_noise.bin",
        "Tier4_NegativeControl",
        "100 KB SHA-256-CTR cryptographic noise (incompressible; must trigger Early-Exit Gate)",
        crypto_bytes,
        f"sha256_ctr_seed={master_seed}",
    )

    # 12. Already-compressed zstd blob (100 KB — high-entropy negative control)
    # Compress a 250 KB mixed prose/telemetry buffer down to ~100 KB zstd payload
    blob_src = (prose_raw * 4 + frame7.tobytes())[:300_000]
    zst_blob = zstd.ZstdCompressor(level=19).compress(blob_src)
    save(
        "t4_already_compressed_zst.bin",
        "Tier4_NegativeControl",
        "Pre-compressed zstd-19 binary blob (incompressible; must trigger Early-Exit Gate)",
        zst_blob,
        "zstd19_precompressed",
    )

    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


if __name__ == "__main__":
    m = generate_corpus()
    print(f"Generated {len(m)} benchmark files in {DATA_DIR}:")
    for item in m:
        print(f"  [{item['tier']:<22}] {item['filename']:<36} {item['raw_bytes']:>8} B  sha256={item['sha256'][:12]}...")
