"""Seeded Proof-of-Discovery Challenge CLI (`benchmarks/challenge.py`).

Lets any skeptical reviewer pass ANY arbitrary random integer `--seed` to generate a brand-new,
never-before-seen noisy multi-channel dataset on the fly, compress it automatically against
`zstd -19`, verify 100% SHA-256 bit-exactness via our Rust zero-AI decompressor, and inspect
the discovered mathematical & causal laws — ruling out memorization on the spot.
"""

from __future__ import annotations

import argparse
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from kol.compressor import compress_file
from kol.llm_backend import create_backend


def generate_unseen_challenge(seed: int, rows: int = 8000, as_csv: bool = False) -> tuple[bytes, str]:
    rng = np.random.default_rng(seed)
    t = np.arange(rows, dtype=np.float64)
    dt = int(rng.integers(10, 200))
    t0 = int(rng.integers(1_600_000_000, 1_800_000_000))
    w1 = float(rng.uniform(0.008, 0.035))
    w2 = float(rng.uniform(0.045, 0.095))
    a1 = float(rng.uniform(400.0, 2000.0))
    a2 = float(rng.uniform(150.0, 700.0))
    p1, p2 = float(rng.uniform(-math.pi, math.pi)), float(rng.uniform(-math.pi, math.pi))
    mult_k = int(rng.integers(2, 9))
    bias_k = int(rng.integers(-500, 500))

    ts = t0 + np.arange(rows, dtype=np.int64) * dt
    sig_a = np.round(3000.0 + a1 * np.sin(w1 * t + p1) + a2 * np.sin(w2 * t + p2) + rng.integers(-2, 3, size=rows)).astype(np.int64)
    sig_b = np.round(1500.0 + 400.0 * np.sin(w1 * 0.63 * t + p2) + rng.integers(-2, 3, size=rows)).astype(np.int64)
    derived = (mult_k * sig_a * sig_b) // 10000 + bias_k
    spikes = rng.random(rows) < 0.01
    derived[spikes] += rng.integers(-300, 301, size=int(np.sum(spikes)))

    truth = (
        f"seed={seed}, dt={dt}, w1={w1:.5f}, w2={w2:.5f}, "
        f"derived=({mult_k}*ch1*ch2)//10000 + {bias_k} + 1% spikes"
    )
    if as_csv:
        lines = ["ts,sensor_a,sensor_b,derived_metric\n"]
        for i in range(rows):
            lines.append(f"{ts[i]},{sig_a[i]},{sig_b[i]},{derived[i]}\n")
        return "".join(lines).encode("ascii"), truth
    frame = np.column_stack([ts, sig_a, sig_b, derived]).astype("<i4")
    return frame.tobytes(), truth


def main() -> None:
    parser = argparse.ArgumentParser(description="Live Seeded Proof-of-Discovery Challenge")
    parser.add_argument("--seed", type=int, default=20261209, help="Any random seed")
    parser.add_argument("--rows", type=int, default=8000, help="Number of telemetry rows")
    parser.add_argument("--csv", action="store_true", help="Emit human-readable ASCII CSV instead of binary frames")
    parser.add_argument("--provider", default=None, help="Optional live LLM backend (gemini/openai/anthropic/ollama)")
    parser.add_argument("--model", default=None, help="Optional LLM model ID")
    args = parser.parse_args()

    raw, truth = generate_unseen_challenge(args.seed, rows=args.rows, as_csv=args.csv)
    zstd_bytes = len(zstd.ZstdCompressor(level=19).compress(raw))
    backend = create_backend(args.provider, args.model) if args.provider else None

    with tempfile.TemporaryDirectory(prefix="kol_challenge_") as tmp:
        ext = "csv" if args.csv else "bin"
        in_p = Path(tmp) / f"unseen_{args.seed}.{ext}"
        kol_p = Path(tmp) / f"unseen_{args.seed}.kol"
        in_p.write_bytes(raw)
        run = compress_file(in_p, kol_p, llm_backend=backend)
        ps = run.pack_stats

    print(f"=== Seeded Proof-of-Discovery Challenge (seed={args.seed}, format={'CSV' if args.csv else 'Binary'}) ===")
    print(f"Hidden Generator Ground Truth : {truth}")
    print(f"Raw Size                      : {len(raw):,} B")
    print(f"zstd -19 Baseline             : {zstd_bytes:,} B ({len(raw)/zstd_bytes:.2f}x)")
    print(
        f"Ours (.kol, lift={run.lift_mode:<6})     : {ps['archive_bytes']:,} B "
        f"({len(raw)/ps['archive_bytes']:.2f}x | {zstd_bytes/ps['archive_bytes']:.2f}x smaller than zstd -19!)"
    )
    print(f"Zero-AI Decompression Speed   : {ps['decompress_mb_s']:.1f} MB/s | SHA-256 Exact: {ps['sha256_verified']}")
    print("Discovered Per-Channel Laws:")
    for ch in run.chosen_solvers:
        print(f"  ch[{ch['ch']}]: {ch['solver']:<24} | prog={ch.get('prog_bytes',0):>3} B | res={ch.get('residual_bytes',0):>5} B | {ch['desc']}")


if __name__ == "__main__":
    main()
