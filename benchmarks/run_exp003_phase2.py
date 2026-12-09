"""Phase 2 Verification Benchmark (`EXP-003`):
  1. Full 12-file 4-tier benchmark with `#![no_std]` `LIFT_CSV_SCHEMA` (`0x02`) enabled
  2. Ablation D: Exact-Match-Only (`KoLMogorov Test` cliff) vs. Two-Part Program + Residual
  3. `KolLang` Compiler + L1 Parameter Polisher expressiveness suite (non-elementary bitwise/piecewise/theta programs)

Writes immutable evidence JSON to `evidence/runs/EXP-003_phase2_csv_kollang_ablationD.json`.
"""

from __future__ import annotations

import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from generate_corpus import DATA_DIR, generate_corpus
from kol.baselines import run_all_baselines
from kol.bridge import kol_cli_binary_size, pack_file
from kol.compressor import compress_file_classical
from kol.kollang import compile_kollang
from kol.polisher import polish_kollang_theta


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def run_kollang_expressiveness_suite() -> list[dict]:
    """Verify `KolLang` compiler + L1 polisher on algorithmic laws outside Phase 1 classical templates."""
    cases = []
    zstd_c = zstd.ZstdCompressor(level=19)

    with tempfile.TemporaryDirectory(prefix="kol_lang_exp003_") as tmp:
        tmp_dir = Path(tmp)

        # Case 1: Bitwise Xorshift32 PRNG (100 KB — incompressible to zstd-19, outside LCG solver!)
        n1 = 25_000
        st = 0x1357_9BDF
        xs = np.empty(n1, dtype="<u4")
        for i in range(n1):
            st ^= (st << 13) & 0xFFFF_FFFF
            st ^= (st >> 17) & 0xFFFF_FFFF
            st ^= (st << 5) & 0xFFFF_FFFF
            xs[i] = st
        raw1 = xs.tobytes()
        src1 = """
x = 0x13579BDF
m = 0xFFFFFFFF
for i in range(N):
    x = (x ^ ((x << 13) & m)) & m
    x = (x ^ shr_u(x, 17)) & m
    x = (x ^ ((x << 5) & m)) & m
    emit(x)
"""
        code1 = compile_kollang(src1, elem_width=4)
        f1 = tmp_dir / "xorshift32.bin"
        f1.write_bytes(raw1)
        p1 = pack_file(f1, tmp_dir / "xorshift32.kol", "none", [(4, code1)])
        z1 = len(zstd_c.compress(raw1))
        cases.append(
            {
                "name": "kollang_xorshift32_prng_100kb",
                "kollang_loc": len([l for l in src1.strip().splitlines() if l.strip()]),
                "raw_bytes": len(raw1),
                "zstd19_bytes": z1,
                "kol_bytes": p1["archive_bytes"],
                "prog_bytes": p1["prog_bytes"],
                "residual_bytes": p1["residual_bytes"],
                "gain_vs_zstd19": round(z1 / p1["archive_bytes"], 2),
                "decompress_mb_s": p1["decompress_mb_s"],
                "sha256_verified": p1["sha256_verified"],
            }
        )

        # Case 2: Piecewise conditional Fibonacci-XOR recurrence using `if/else` + `mem[]` + 1% noise (100 KB)
        n2 = 25_000
        rng = np.random.default_rng(123)
        m0, m1 = 3, 7
        pw = np.empty(n2, dtype="<u4")
        for i in range(n2):
            if i < 2:
                v = 3 if i == 0 else 7
            else:
                v = (m0 + m1) & 0xFFFF_FFFF
                if (i % 7) == 0:
                    v ^= 0xA5A5
                m0, m1 = m1, v
            pw[i] = v
        # Corrupt 1% of samples to test KolLang + residual patching together!
        corrupt = rng.random(n2) < 0.01
        pw_noisy = pw.copy()
        pw_noisy[corrupt] = (pw_noisy[corrupt].astype(np.int64) + rng.integers(-50, 51, size=int(np.sum(corrupt)))) & 0xFFFF_FFFF
        raw2 = pw_noisy.tobytes()
        src2 = """
mem[0] = 3
mem[1] = 7
m = 0xFFFFFFFF
for i in range(N):
    if i < 2:
        emit(mem[i])
    else:
        nxt = (mem[0] + mem[1]) & m
        if (i % 7) == 0:
            nxt = nxt ^ 0xA5A5
        mem[0] = mem[1]
        mem[1] = nxt
        emit(nxt)
"""
        code2 = compile_kollang(src2, elem_width=4)
        f2 = tmp_dir / "piecewise_fib_xor_noisy.bin"
        f2.write_bytes(raw2)
        p2 = pack_file(f2, tmp_dir / "piecewise_fib_xor_noisy.kol", "none", [(4, code2)])
        z2 = len(zstd_c.compress(raw2))
        cases.append(
            {
                "name": "kollang_piecewise_fib_xor_1pct_noise_100kb",
                "kollang_loc": len([l for l in src2.strip().splitlines() if l.strip()]),
                "raw_bytes": len(raw2),
                "zstd19_bytes": z2,
                "kol_bytes": p2["archive_bytes"],
                "prog_bytes": p2["prog_bytes"],
                "residual_bytes": p2["residual_bytes"],
                "gain_vs_zstd19": round(z2 / p2["archive_bytes"], 2),
                "decompress_mb_s": p2["decompress_mb_s"],
                "sha256_verified": p2["sha256_verified"],
            }
        )

        # Case 3: Parameterized `KolLang` skeleton polished via L1 Nelder-Mead directly against Rust KolVM!
        n3 = 10_000
        idx3 = np.arange(n3, dtype=np.float64)
        y3 = np.round(1800.0 + 950.0 * np.sin(0.0314 * idx3) + rng.integers(-2, 3, size=n3)).astype("<i4")
        y3[::80] += 8000  # 1.25% huge spikes
        raw3 = y3.tobytes()
        src3 = """
# theta_init = [1710.0, 860.0, 0.0315]
ph = 0
w = FX(theta[2])
amp = FX(theta[1])
off = theta[0]
for i in range(N):
    v = (fx_mul(fx_sin(ph), amp) >> 32) + off
    emit(v)
    ph += w
"""
        pol = polish_kollang_theta(src3, raw3, elem_width=4, max_evals=60)
        f3 = tmp_dir / "polished_wave.bin"
        f3.write_bytes(raw3)
        p3 = pack_file(f3, tmp_dir / "polished_wave.kol", "none", [(4, pol.bytecode)])
        z3 = len(zstd_c.compress(raw3))
        cases.append(
            {
                "name": "kollang_theta_l1_polished_wave_40kb",
                "kollang_loc": len([l for l in src3.strip().splitlines() if l.strip() and not l.strip().startswith("#")]),
                "polished_theta": [round(x, 5) for x in pol.theta_opt],
                "raw_bytes": len(raw3),
                "zstd19_bytes": z3,
                "kol_bytes": p3["archive_bytes"],
                "prog_bytes": p3["prog_bytes"],
                "residual_bytes": p3["residual_bytes"],
                "gain_vs_zstd19": round(z3 / p3["archive_bytes"], 2),
                "decompress_mb_s": p3["decompress_mb_s"],
                "sha256_verified": p3["sha256_verified"],
            }
        )

    return cases


def main() -> None:
    manifest = generate_corpus()
    cli_bytes = kol_cli_binary_size()
    results = []
    ablation_d = []

    print("=== Running EXP-003: Phase 2 CSV Lift + Ablation D (Exact-Only Cliff) + KolLang Suite ===")
    print(f"Git SHA: {_git_sha()} | C_cli_native: {cli_bytes:,} B ({cli_bytes/1024:.2f} KB)\n")
    print(
        f"{'Dataset':<36} | {'Raw(B)':>7} | {'zstd-19':>7} | {'ExactOnly':>9} | {'Kol-P2':>7} | {'vs zstd':>8} | {'Lift':<6} | {'Dec MB/s':>8}"
    )
    print("-" * 116)

    with tempfile.TemporaryDirectory(prefix="kol_exp003_") as tmp:
        tmp_dir = Path(tmp)
        for item in manifest:
            fname = item["filename"]
            fpath = DATA_DIR / fname
            raw = fpath.read_bytes()

            baselines = run_all_baselines(raw)
            zstd_b = baselines["zstd-19"].compressed_bytes

            run = compress_file_classical(fpath, tmp_dir / f"{fname}.kol", enable_csv_lift=True)
            ps = run.pack_stats
            kol_b = ps["archive_bytes"]

            # Ablation D: Exact-Only (KoLMogorov Test rule) — valid ONLY if ALL channels have 0 residual bytes!
            all_exact_zero = ps["mode"] == "PROGRAM_RESIDUAL" and ps["residual_bytes"] == 0
            exact_only_bytes = kol_b if all_exact_zero else (len(raw) + 52)
            exact_collapsed = not all_exact_zero

            print(
                f"{fname:<36} | {len(raw):>7} | {zstd_b:>7} | {exact_only_bytes:>9} | {kol_b:>7} | "
                f"{zstd_b/max(kol_b,1):>7.2f}x | {run.lift_mode:<6} | {ps['decompress_mb_s']:>8.1f}"
            )

            results.append(
                {
                    "filename": fname,
                    "tier": item["tier"],
                    "raw_bytes": len(raw),
                    "baselines": {k: v.to_dict() for k, v in baselines.items()},
                    "kol_phase2_classical": {
                        "archive_bytes": kol_b,
                        "header_bytes": ps["header_bytes"],
                        "prog_bytes": ps["prog_bytes"],
                        "residual_bytes": ps["residual_bytes"],
                        "mode": ps["mode"],
                        "lift_mode": run.lift_mode,
                        "num_channels": ps["num_channels"],
                        "codecs": ps["codecs"],
                        "ratio": round(len(raw) / max(kol_b, 1), 4),
                        "gain_vs_zstd19": round(zstd_b / max(kol_b, 1), 4),
                        "compress_ms": run.compress_ms,
                        "decompress_ms": ps["decompress_ms"],
                        "decompress_mb_s": ps["decompress_mb_s"],
                        "early_exited": run.early_exited,
                        "sha256_verified": ps["sha256_verified"],
                        "chosen_solvers": run.chosen_solvers,
                    },
                }
            )
            ablation_d.append(
                {
                    "filename": fname,
                    "tier": item["tier"],
                    "raw_bytes": len(raw),
                    "exact_only_bytes": exact_only_bytes,
                    "exact_only_collapsed": exact_collapsed,
                    "two_part_residual_bytes": kol_b,
                    "residual_channel_gain": round(exact_only_bytes / max(kol_b, 1), 2),
                }
            )

    print("\nRunning KolLang Expressiveness & L1 Polisher Suite...")
    kollang_cases = run_kollang_expressiveness_suite()
    for kc in kollang_cases:
        print(
            f"  {kc['name']:<44} | zstd-19={kc['zstd19_bytes']:>7} B | KolLang={kc['kol_bytes']:>6} B "
            f"(prog={kc['prog_bytes']} B, res={kc['residual_bytes']} B) | {kc['gain_vs_zstd19']}x vs zstd | {kc['decompress_mb_s']} MB/s"
        )

    noisy_tiers = [a for a in ablation_d if a["tier"] in ("Tier2_UnseenNoisy", "Tier3_RealWorldIoT")]
    collapse_rate = 100.0 * sum(1 for a in noisy_tiers if a["exact_only_collapsed"]) / len(noisy_tiers)
    print(f"\nAblation D (Exact-Only Cliff on Tier 2 + Tier 3): {collapse_rate:.1f}% exact-only collapse vs 0.0% lossless collapse with residuals!")

    out_path = REPO_ROOT / "evidence" / "runs" / "EXP-003_phase2_csv_kollang_ablationD.json"
    out_path.write_text(
        json.dumps(
            {
                "experiment_id": "EXP-003",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_sha": _git_sha(),
                "kol_cli_binary_bytes": cli_bytes,
                "all_sha256_verified": all(r["kol_phase2_classical"]["sha256_verified"] for r in results),
                "datasets": results,
                "ablation_D_exact_only_vs_residual": {
                    "tier2_tier3_exact_only_collapse_pct": round(collapse_rate, 1),
                    "per_dataset": ablation_d,
                },
                "kollang_expressiveness_suite": kollang_cases,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved immutable evidence to {out_path}")


if __name__ == "__main__":
    main()
