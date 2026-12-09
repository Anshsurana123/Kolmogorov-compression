"""End-to-end automated Phase 1 Zero-AI Compressor (Gate -> Lifter -> Microscope -> Classical Solvers -> Rust pack)."""

from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from kol.asm import Op
from kol.bridge import pack_file
from kol.lifter import detect_best_i32_stride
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


def compress_file_classical(in_path: Path, out_kol_path: Path) -> CompressionRun:
    """Automatically analyze, synthesize KolVM bytecode, pack `.kol`, and verify bit-exact SHA-256."""
    t0 = time.perf_counter()
    raw = in_path.read_bytes()

    # Stage 1 + 2: 2ms Early-Exit Gate & Signal/Structure Microscope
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

    # Check if file is binary i32-aligned and structured (vs. ASCII text/prose/digits in Phase 1)
    stride = report.detected_i32_stride
    if len(raw) % (4 * stride) != 0 or report.ascii_printable_ratio >= 0.85:
        # Phase 1 Classical solver does not yet handle ASCII CSV/text/pi-digits (reserved for Phase 2 LLM + CSV lift).
        # Still try a simple byte-level zero predictor (rANS alone on raw bytes) vs RAW_FALLBACK!
        halt_code = bytes([Op.HALT])
        pack_stats = pack_file(in_path, out_kol_path, "none", [(1, halt_code)])
        comp_ms = (time.perf_counter() - t0) * 1000.0
        return CompressionRun(
            input_path=str(in_path),
            output_kol_path=str(out_kol_path),
            compress_ms=round(comp_ms, 3),
            early_exited=False,
            lift_mode="none",
            num_channels=1,
            chosen_solvers=[{"ch": 0, "solver": "byte_rans_or_raw_fallback", "desc": "ASCII/unaligned -> rANS or RAW"}],
            microscope_report=report.to_compact_dict(),
            pack_stats=pack_stats,
        )

    # Lift interleaved `stride x i32` binary channels
    mat = np.frombuffer(raw, dtype="<i4").reshape(-1, stride)
    lift_mode = "stride" if stride > 1 else "none"

    prior_arrays: list[np.ndarray] = []
    prior_bytes: list[bytes] = []
    specs: list[tuple[int, bytes]] = []
    chosen_info: list[dict] = []

    for c in range(stride):
        col = np.ascontiguousarray(mat[:, c], dtype="<i4")
        col_bytes = col.tobytes()
        best: SolverCandidate
        best, _ = solve_i32_channel_classical(col_bytes, prior_arrays, prior_bytes)
        specs.append((4, best.bytecode))
        chosen_info.append(
            {
                "ch": c,
                "solver": best.solver_name,
                "desc": best.description,
                "prog_bytes": len(best.bytecode),
                "residual_bytes": best.eval_stats["residual_bytes"] if best.eval_stats else -1,
                "codec": best.eval_stats["codec"] if best.eval_stats else "UNKNOWN",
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
        num_channels=stride,
        chosen_solvers=chosen_info,
        microscope_report=report.to_compact_dict(),
        pack_stats=pack_stats,
    )
