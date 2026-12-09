"""End-to-end automated Compressor (Phase 1 Zero-AI + Phase 2 Hybrid LLM Detective + CSV Schema Lift)."""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from kol.asm import Op
from kol.bridge import pack_file
from kol.detective import run_llm_detective_channel
from kol.lifter import detect_best_i32_stride, try_lift_ascii_csv
from kol.llm_backend import SynthesizerBackend
from kol.microscope import FileMicroscopeReport, inspect_file
from kol.solvers import SolverCandidate, solve_i32_channel_classical


@dataclass
class CompressionRun:
    input_path: str
    output_kol_path: str
    compress_ms: float
    early_exited: bool
    lift_mode: str
    num_channels: int
    chosen_solvers: list[dict]
    microscope_report: dict
    pack_stats: dict
    llm_usd: float = 0.0
    llm_tokens: int = 0
    llm_improved_channels: list[int] = field(default_factory=list)


def compress_file(
    in_path: Path,
    out_kol_path: Path,
    llm_backend: Optional[SynthesizerBackend] = None,
    llm_max_rounds: int = 4,
    trace_log_path: Optional[Path] = None,
    enable_csv_lift: bool = True,
) -> CompressionRun:
    """Automatically analyze, lift (raw/stride/CSV), synthesize KolVM bytecode (Classical + optional LLM),
    pack `.kol`, and verify bit-exact SHA-256 through the Rust `kol-cli` binary.
    """
    t0 = time.perf_counter()
    raw = in_path.read_bytes()

    # Stage 1 + 2: Early-Exit Gate & Signal/Structure Microscope
    report: FileMicroscopeReport = inspect_file(raw, detect_best_i32_stride)

    if report.early_exit_incompressible:
        pack_stats = pack_file(in_path, out_kol_path, "none", [])
        comp_ms = (time.perf_counter() - t0) * 1000.0
        return CompressionRun(
            input_path=str(in_path),
            output_kol_path=str(out_kol_path),
            compress_ms=round(comp_ms, 3),
            early_exited=True,
            lift_mode="none",
            num_channels=1,
            chosen_solvers=[{"ch": 0, "solver": "early_exit_fallback", "desc": report.early_exit_reason}],
            microscope_report=report.to_compact_dict(),
            pack_stats=pack_stats,
        )

    # Try canonical ASCII integer CSV lift (LIFT_CSV_SCHEMA = 0x02) before falling back on ASCII!
    csv_cols: Optional[list[np.ndarray]] = None
    if enable_csv_lift and report.ascii_printable_ratio >= 0.85:
        csv_cols = try_lift_ascii_csv(raw)

    total_llm_usd = 0.0
    total_llm_tokens = 0
    llm_improved: list[int] = []

    if csv_cols is not None:
        lift_mode = "csv"
        channel_arrays = csv_cols
    else:
        stride = report.detected_i32_stride
        if len(raw) % (4 * stride) != 0 or report.ascii_printable_ratio >= 0.85:
            # Byte-level channel (ASCII text / pi digits / unaligned binary)
            halt_code = bytes([Op.HALT])
            best_code = halt_code
            solver_info = {
                "ch": 0,
                "solver": "byte_rans_or_raw_fallback",
                "desc": "ASCII/unaligned -> rANS or RAW",
            }
            if llm_backend is not None:
                # Let Phase 2 LLM attempt byte-level algorithmic synthesis (e.g., digits of pi!)
                from kol.bridge import eval_channel_bytes

                base_st = eval_channel_bytes(raw, 1, halt_code)
                base_bytes = min(int(base_st["total_bytes"]), len(raw))
                det = run_llm_detective_channel(
                    backend=llm_backend,
                    ch_bytes=raw,
                    elem_width=1,
                    ch_index=0,
                    baseline_bytes=base_bytes,
                    baseline_desc="byte_rans_baseline",
                    max_rounds=llm_max_rounds,
                    trace_log_path=trace_log_path,
                )
                total_llm_usd += det.total_usd
                total_llm_tokens += det.total_prompt_tokens + det.total_completion_tokens
                if det.improved:
                    best_code = det.best_bytecode
                    llm_improved.append(0)
                    solver_info = {
                        "ch": 0,
                        "solver": f"llm_detective({llm_backend.model_id})",
                        "desc": f"Synthesized KolLang ({len(best_code)} B bytecode)",
                        "prog_bytes": len(best_code),
                        "residual_bytes": det.best_eval_stats.get("residual_bytes", -1),
                        "codec": det.best_eval_stats.get("codec", "UNKNOWN"),
                    }

            pack_stats = pack_file(in_path, out_kol_path, "none", [(1, best_code)])
            comp_ms = (time.perf_counter() - t0) * 1000.0
            return CompressionRun(
                input_path=str(in_path),
                output_kol_path=str(out_kol_path),
                compress_ms=round(comp_ms, 3),
                early_exited=False,
                lift_mode="none",
                num_channels=1,
                chosen_solvers=[solver_info],
                microscope_report=report.to_compact_dict(),
                pack_stats=pack_stats,
                llm_usd=round(total_llm_usd, 6),
                llm_tokens=total_llm_tokens,
                llm_improved_channels=llm_improved,
            )

        mat = np.frombuffer(raw, dtype="<i4").reshape(-1, stride)
        lift_mode = "stride" if stride > 1 else "none"
        channel_arrays = [np.ascontiguousarray(mat[:, c], dtype="<i4") for c in range(stride)]

    # Solve each i32 channel (Classical first -> optional Phase 2 LLM Detective refinement!)
    prior_arrays: list[np.ndarray] = []
    prior_bytes: list[bytes] = []
    specs: list[tuple[int, bytes]] = []
    chosen_info: list[dict] = []

    for c, col in enumerate(channel_arrays):
        col_bytes = col.tobytes()
        best: SolverCandidate
        best, _ = solve_i32_channel_classical(col_bytes, prior_arrays, prior_bytes)
        chosen_code = best.bytecode
        chosen_name = best.solver_name
        chosen_desc = best.description
        chosen_stats = best.eval_stats or {}

        # Invoke LLM Detective ONLY if channel is NOT already EXACT_ZERO (saves API cost!)
        if llm_backend is not None and chosen_stats.get("codec") != "EXACT_ZERO":
            det = run_llm_detective_channel(
                backend=llm_backend,
                ch_bytes=col_bytes,
                elem_width=4,
                ch_index=c,
                baseline_bytes=best.total_bytes,
                baseline_desc=best.description,
                prior_bytes=prior_bytes,
                max_rounds=llm_max_rounds,
                trace_log_path=trace_log_path,
            )
            total_llm_usd += det.total_usd
            total_llm_tokens += det.total_prompt_tokens + det.total_completion_tokens
            if det.improved:
                chosen_code = det.best_bytecode
                chosen_name = f"llm_detective({llm_backend.model_id})"
                chosen_desc = f"LLM-refined KolLang beating {best.solver_name}"
                chosen_stats = det.best_eval_stats
                llm_improved.append(c)

        specs.append((4, chosen_code))
        chosen_info.append(
            {
                "ch": c,
                "solver": chosen_name,
                "desc": chosen_desc,
                "prog_bytes": len(chosen_code),
                "residual_bytes": chosen_stats.get("residual_bytes", -1),
                "codec": chosen_stats.get("codec", "UNKNOWN"),
            }
        )
        prior_arrays.append(col)
        prior_bytes.append(col_bytes)

    pack_stats = pack_file(in_path, out_kol_path, lift_mode, specs)
    comp_ms = (time.perf_counter() - t0) * 1000.0
    return CompressionRun(
        input_path=str(in_path),
        output_kol_path=str(out_kol_path),
        compress_ms=round(comp_ms, 3),
        early_exited=False,
        lift_mode=lift_mode,
        num_channels=len(channel_arrays),
        chosen_solvers=chosen_info,
        microscope_report=report.to_compact_dict(),
        pack_stats=pack_stats,
        llm_usd=round(total_llm_usd, 6),
        llm_tokens=total_llm_tokens,
        llm_improved_channels=llm_improved,
    )


def compress_file_classical(
    in_path: Path, out_kol_path: Path, enable_csv_lift: bool = True
) -> CompressionRun:
    """Backward-compatible helper for Zero-AI Classical + CSV-lift compression."""
    return compress_file(
        in_path, out_kol_path, llm_backend=None, enable_csv_lift=enable_csv_lift
    )
