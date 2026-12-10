"""Phase 2 Live Hybrid LLM Detective Benchmark Runner (`EXP-004`).

Evaluates a REAL Cloud/Local LLM (`gemini`, `openai`, `anthropic`, `ollama`) on:
  1. Three unseen non-elementary Tier-2 challenges OUTSIDE Phase 1 Classical solver templates
     (piecewise regime-switching sensor, discontinuous modular sawtooth + spikes, bitwise XOR law + spikes)
  2. Core corpus hard targets (`t1_pi_ascii_50k.txt`, `t2_unseen_dual_harmonic_noisy.bin`)

Directly measures **Ablation E**:
  - Phase 1 Classical-Only vs. Phase 2 Hybrid LLM Detective
  - Single-Shot LLM (Round 1) vs. Closed-Loop Error Microscope Refinement (Rounds 1..K)
  - Real API latency, token count, estimated USD cost, compiler errors, and VM sandbox traps!

Refuses test doubles; logs full JSONL transcripts to `evidence/traces/` (zero API keys logged!).
"""

from __future__ import annotations

import argparse
import hashlib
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
from kol.asm import Op
from kol.baselines import run_all_baselines
from kol.bridge import eval_channel_bytes, kol_cli_binary_size, pack_file
from kol.compressor import compress_file, compress_file_classical
from kol.detective import run_llm_detective_channel
from kol.llm_backend import create_backend


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def generate_llm_non_elementary_challenges(out_dir: Path, seed: int = 20261210) -> list[dict]:
    """Generate 3 fresh unseen non-elementary datasets specifically outside Classical poly/FFT/LCG templates."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    items: list[dict] = []

    def save(fname: str, desc: str, arr_bytes: bytes) -> None:
        p = out_dir / fname
        p.write_bytes(arr_bytes)
        items.append(
            {
                "filename": fname,
                "tier": "Tier2_NonElementary_LLM",
                "description": desc,
                "raw_bytes": len(arr_bytes),
                "sha256": hashlib.sha256(arr_bytes).hexdigest(),
            }
        )

    # Challenge 1: Piecewise regime-switching sensor (off-quantile breakpoint i=3741 + dense noise)
    n = 10_000
    idx = np.arange(n, dtype=np.int64)
    y1 = np.where(idx < 3741, 1000 + 3 * idx, 25000 - 2 * (idx - 3741)) + rng.integers(-2, 3, size=n)
    save(
        "t2_llm_piecewise_regime_noisy.bin",
        "Unseen piecewise regime switch at non-quantile i=3741 + dense [-2,+2] noise (requires if/else branch)",
        y1.astype("<i4").tobytes(),
    )

    # Challenge 2: Discontinuous modular sawtooth + 1.5% random outlier spikes
    y2 = ((idx * 37) % 1000) * 5 + 200
    mask2 = rng.random(n) < 0.015
    y2[mask2] += rng.integers(-3000, 3001, size=int(np.sum(mask2)))
    save(
        "t2_llm_modular_sawtooth_spikes.bin",
        "Unseen discontinuous modular sawtooth ((i*37)%1000)*5+200 + 1.5% spikes (breaks smooth poly/FFT)",
        y2.astype("<i4").tobytes(),
    )

    # Challenge 3: Bitwise XOR structural law + 1% sparse glitches
    y3 = ((idx * 13) ^ (idx >> 2)) + 500
    mask3 = rng.random(n) < 0.01
    y3[mask3] += rng.integers(-500, 501, size=int(np.sum(mask3)))
    save(
        "t2_llm_bitwise_xor_glitches.bin",
        "Unseen bitwise law ((i*13) ^ (i>>2)) + 500 + 1% glitches (breaks poly/FFT/LCG)",
        y3.astype("<i4").tobytes(),
    )

    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live Phase 2 Iterative LLM Detective benchmark (EXP-004)")
    parser.add_argument("--provider", required=True, choices=["gemini", "openai", "anthropic", "ollama"])
    parser.add_argument("--model", default="gemini-2.5-flash-lite", help="Specific model ID / snapshot")
    parser.add_argument("--max-rounds", type=int, default=4, help="Max LLM refinement rounds per channel")
    parser.add_argument("--round1-samples", type=int, default=1, help="Optional Best-of-N sampling on Round 1")
    parser.add_argument("--thinking-budget", type=int, default=None, help="Optional Gemini thinkingBudget tokens")
    parser.add_argument("--no-cache", action="store_true", help="Disable disk cache to force live uncached API calls")
    parser.add_argument("--exp-id", default="EXP-004", help="Immutable experiment ID for JSON and trace log")
    parser.add_argument("--out", default="evidence/runs/EXP-004_llm_detective.json")
    args = parser.parse_args()

    cache_dir = None if args.no_cache else (REPO_ROOT / "evidence" / "traces" / "cache")
    backend = create_backend(
        args.provider, args.model, cache_dir=cache_dir, thinking_budget=args.thinking_budget
    )
    if backend.is_test_double:
        raise RuntimeError("Refusing to run EXP-004 with a test double!")

    core_manifest = generate_corpus()
    llm_dir = DATA_DIR / "llm_challenges"
    llm_items = generate_llm_non_elementary_challenges(llm_dir)

    # Targets: 3 non-elementary Tier-2 challenges + pi_ascii_50k (classic non-elementary sanity test)
    targets = [(llm_dir / it["filename"], it) for it in llm_items]
    for it in core_manifest:
        if it["filename"] in ("t1_pi_ascii_50k.txt",):
            targets.append((DATA_DIR / it["filename"], it))

    trace_path = REPO_ROOT / "evidence" / "traces" / f"{args.exp_id}_{backend.provider_name}_{backend.model_id.replace(':', '_')}.jsonl"
    if trace_path.exists():
        trace_path.unlink()

    results = []
    grand_usd = 0.0
    grand_tokens = 0
    total_compile_errors = 0
    total_vm_traps = 0

    print(f"=== Running {args.exp_id} Live Hybrid LLM Detective ({backend.provider_name} / {backend.model_id}, K={args.max_rounds}) ===")
    print(
        f"{'Dataset':<36} | {'Raw':>6} | {'zstd19':>6} | {'HALT':>6} | {'P1-Cls':>6} | {'R1-LLM':>6} | {'BestLLM':>7} | {'vsHALT':>6} | {'USD':>7} | {'Dec MB/s':>8}"
    )
    print("-" * 128)

    with tempfile.TemporaryDirectory(prefix="kol_exp004_") as tmp:
        tmp_dir = Path(tmp)
        for fpath, item in targets:
            fname = item["filename"]
            raw = fpath.read_bytes()
            baselines = run_all_baselines(raw)
            zstd_b = baselines["zstd-19"].compressed_bytes
            elem_width = 1 if fname.endswith(".txt") else 4

            # 0. Measure Layer-2 Zero-Program HALT baseline (1-ch lift=none + HALT + residual codecs)
            halt_ps = pack_file(fpath, tmp_dir / f"{fname}_halt.kol", "none", [(elem_width, bytes([Op.HALT]))])
            halt_bytes = int(halt_ps["archive_bytes"])

            # 1. Measure Phase 1 Classical-Only baseline on this exact file (with MDL Layout Guard)
            p1_run = compress_file_classical(fpath, tmp_dir / f"{fname}_p1.kol", enable_csv_lift=True)
            p1_bytes = p1_run.pack_stats["archive_bytes"]
            # Exact channel-only baseline bytes (fixes BUG-CODE-09 header-accounting mismatch!)
            p1_ch_bytes = int(p1_run.pack_stats["prog_bytes"]) + int(p1_run.pack_stats["residual_bytes"])

            # 2. Run Live Iterative LLM Detective directly on Channel 0 (single-channel non-elementary files)
            det = run_llm_detective_channel(
                backend=backend,
                ch_bytes=raw,
                elem_width=elem_width,
                ch_index=0,
                baseline_bytes=p1_ch_bytes,
                baseline_desc=p1_run.chosen_solvers[0]["desc"] if p1_run.chosen_solvers else "none",
                max_rounds=args.max_rounds,
                round1_samples=args.round1_samples,
                trace_log_path=trace_path,
            )

            # Single-shot Round 1 bytes vs Multi-round Best bytes (exact packed .kol size!)
            r1 = det.rounds[0] if det.rounds else None
            if r1 and r1.status == "OK" and det.round1_bytecode:
                r1_ps = pack_file(fpath, tmp_dir / f"{fname}_r1.kol", "none", [(elem_width, det.round1_bytecode)])
                r1_total = min(p1_bytes, int(r1_ps["archive_bytes"]))
            else:
                r1_total = p1_bytes
            compile_errs = sum(1 for r in det.rounds if r.status == "COMPILE_ERROR")
            vm_traps = sum(1 for r in det.rounds if r.status == "VM_TRAP")
            total_compile_errors += compile_errs
            total_vm_traps += vm_traps

            actually_improved = False
            if det.improved:
                cand_ps = pack_file(fpath, tmp_dir / f"{fname}_llm.kol", "none", [(elem_width, det.best_bytecode)])
                if cand_ps["archive_bytes"] < p1_bytes:
                    final_ps = cand_ps
                    actually_improved = True
                else:
                    final_ps = p1_run.pack_stats
            else:
                final_ps = p1_run.pack_stats

            final_b = final_ps["archive_bytes"]
            grand_usd += det.total_uncached_usd
            grand_tokens += det.total_prompt_tokens + det.total_completion_tokens + det.total_thinking_tokens

            print(
                f"{fname:<36} | {len(raw):>6} | {zstd_b:>6} | {halt_bytes:>6} | {p1_bytes:>6} | {r1_total:>6} | {final_b:>7} | "
                f"{halt_bytes/max(final_b,1):>5.2f}x | ${det.total_uncached_usd:>6.4f} | {final_ps['decompress_mb_s']:>8.1f}"
            )

            results.append(
                {
                    "filename": fname,
                    "tier": item["tier"],
                    "description": item["description"],
                    "raw_bytes": len(raw),
                    "zstd19_bytes": zstd_b,
                    "xz9_bytes": baselines["xz-9"].compressed_bytes,
                    "halt_zero_prog_bytes": halt_bytes,
                    "halt_zero_prog_codec": halt_ps["codecs"],
                    "phase1_classical_bytes": p1_bytes,
                    "phase1_classical_lift": p1_run.lift_mode,
                    "phase1_classical_solvers": [s["solver"] for s in p1_run.chosen_solvers],
                    "llm_round1_single_shot_bytes": r1_total,
                    "hybrid_final_bytes": final_b,
                    "hybrid_final_codec": final_ps["codecs"],
                    "llm_improved_over_classical": actually_improved,
                    "llm_beat_halt": bool(actually_improved and final_b < halt_bytes),
                    "llm_exact_match_pct": float(det.best_eval_stats.get("exact_match_pct", 0.0)) if actually_improved else 0.0,
                    "gain_over_halt": round(halt_bytes / max(final_b, 1), 3),
                    "gain_over_classical": round(p1_bytes / max(final_b, 1), 3),
                    "gain_vs_zstd19": round(zstd_b / max(final_b, 1), 3),
                    "prog_bytes": final_ps["prog_bytes"],
                    "residual_bytes": final_ps["residual_bytes"],
                    "decompress_mb_s": final_ps["decompress_mb_s"],
                    "sha256_verified": final_ps["sha256_verified"],
                    "rounds_run": len(det.rounds),
                    "compile_errors_caught": compile_errs,
                    "vm_traps_caught": vm_traps,
                    "prompt_tokens": det.total_prompt_tokens,
                    "completion_tokens": det.total_completion_tokens,
                    "thinking_tokens": det.total_thinking_tokens,
                    "latency_ms": round(det.total_latency_ms, 1),
                    "uncached_latency_ms": round(det.total_uncached_latency_ms, 1),
                    "estimated_usd": round(det.total_usd, 6),
                    "uncached_estimated_usd": round(det.total_uncached_usd, 6),
                    "best_kollang_source": det.best_source,
                    "round_statuses": [
                        {
                            "round": r.round_num,
                            "status": r.status,
                            "total_bytes": r.total_bytes if r.status == "OK" else None,
                            "codec": r.codec,
                            "error": r.error_msg,
                        }
                        for r in det.rounds
                    ],
                }
            )

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "experiment_id": args.exp_id,
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_sha": _git_sha(),
                "provider": backend.provider_name,
                "model_id": backend.model_id,
                "max_rounds": args.max_rounds,
                "kol_cli_binary_bytes": kol_cli_binary_size(),
                "total_tokens": grand_tokens,
                "total_estimated_usd": round(grand_usd, 6),
                "total_compile_errors_repaired": total_compile_errors,
                "total_vm_traps_caught": total_vm_traps,
                "all_sha256_verified": all(r["sha256_verified"] for r in results),
                "trace_log": str(trace_path.relative_to(REPO_ROOT)),
                "datasets": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(
        f"\nSaved EXP-004 live LLM evidence to {out_path} | "
        f"Total tokens={grand_tokens:,} | Est USD=${grand_usd:.4f} | "
        f"CompileErrs={total_compile_errors} | VMTraps={total_vm_traps}"
    )


if __name__ == "__main__":
    main()
