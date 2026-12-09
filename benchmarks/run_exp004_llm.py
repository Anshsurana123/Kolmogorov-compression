"""Phase 2 Live Hybrid LLM Detective Benchmark Runner (`EXP-004`).

Requires a real Cloud API key (`GEMINI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY`)
or local Ollama instance (`--provider ollama`). Refuses test doubles so paper metrics remain
100% scientifically authentic. Logs full round-by-round prompts, compiler repairs, VM traps,
and residual diagnostics to `evidence/traces/`.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from generate_corpus import DATA_DIR, generate_corpus
from kol.baselines import run_all_baselines
from kol.bridge import kol_cli_binary_size
from kol.compressor import compress_file
from kol.llm_backend import create_backend


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run live Phase 2 Iterative LLM Detective benchmark (EXP-004)")
    parser.add_argument("--provider", required=True, choices=["gemini", "openai", "anthropic", "ollama"])
    parser.add_argument("--model", default=None, help="Specific model ID / snapshot")
    parser.add_argument("--max-rounds", type=int, default=4, help="Max LLM refinement rounds per channel")
    parser.add_argument("--only", nargs="*", default=None, help="Optional subset of filenames to run")
    parser.add_argument("--out", default="evidence/runs/EXP-004_llm_detective.json")
    args = parser.parse_args()

    cache_dir = REPO_ROOT / "evidence" / "traces" / "cache"
    backend = create_backend(args.provider, args.model, cache_dir=cache_dir)
    if backend.is_test_double:
        raise RuntimeError("Refusing to run EXP-004 with a test double!")

    manifest = generate_corpus()
    if args.only:
        manifest = [m for m in manifest if m["filename"] in set(args.only)]

    trace_path = REPO_ROOT / "evidence" / "traces" / f"EXP-004_{backend.provider_name}_{backend.model_id.replace(':', '_')}.jsonl"
    results = []
    grand_usd = 0.0

    print(f"=== Running EXP-004 Live Hybrid LLM Detective ({backend.provider_name} / {backend.model_id}) ===")
    with tempfile.TemporaryDirectory(prefix="kol_exp004_") as tmp:
        tmp_dir = Path(tmp)
        for item in manifest:
            fname = item["filename"]
            fpath = DATA_DIR / fname
            raw = fpath.read_bytes()
            baselines = run_all_baselines(raw)
            zstd_b = baselines["zstd-19"].compressed_bytes

            run = compress_file(
                fpath,
                tmp_dir / f"{fname}.kol",
                llm_backend=backend,
                llm_max_rounds=args.max_rounds,
                trace_log_path=trace_path,
                enable_csv_lift=True,
            )
            ps = run.pack_stats
            grand_usd += run.llm_usd
            print(
                f"{fname:<36} | zstd-19={zstd_b:>7} B | Hybrid={ps['archive_bytes']:>7} B "
                f"| vs zstd={zstd_b/max(ps['archive_bytes'],1):>6.2f}x | LLM_ch={run.llm_improved_channels} | ${run.llm_usd:.4f}"
            )
            results.append(
                {
                    "filename": fname,
                    "tier": item["tier"],
                    "raw_bytes": len(raw),
                    "zstd19_bytes": zstd_b,
                    "hybrid_archive_bytes": ps["archive_bytes"],
                    "prog_bytes": ps["prog_bytes"],
                    "residual_bytes": ps["residual_bytes"],
                    "gain_vs_zstd19": round(zstd_b / max(ps["archive_bytes"], 1), 4),
                    "decompress_mb_s": ps["decompress_mb_s"],
                    "sha256_verified": ps["sha256_verified"],
                    "llm_improved_channels": run.llm_improved_channels,
                    "llm_tokens": run.llm_tokens,
                    "llm_usd": run.llm_usd,
                    "chosen_solvers": run.chosen_solvers,
                }
            )

    out_path = REPO_ROOT / args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "experiment_id": "EXP-004",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "git_sha": _git_sha(),
                "provider": backend.provider_name,
                "model_id": backend.model_id,
                "max_rounds": args.max_rounds,
                "kol_cli_binary_bytes": kol_cli_binary_size(),
                "total_estimated_usd": round(grand_usd, 6),
                "trace_log": str(trace_path.relative_to(REPO_ROOT)),
                "datasets": results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved EXP-004 evidence to {out_path} (total est. USD: ${grand_usd:.4f})")


if __name__ == "__main__":
    main()
