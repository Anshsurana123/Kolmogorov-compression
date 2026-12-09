"""End-to-end automated Compressor (Zero-AI Classical + Universal Table/Binary Lifters + Hybrid LLM Detective)."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np

from kol.asm import Op
from kol.bridge import eval_channel_bytes, pack_file, predict_channel_bytes
from kol.detective import run_llm_detective_channel
from kol.lifter import (
    LiftedChannel,
    LiftedLayout,
    detect_best_i32_stride,
    detect_framed_binary_layout,
    order_channels_causally,
    try_lift_ascii_csv,
    try_lift_general_table,
)
from kol.llm_backend import SynthesizerBackend
from kol.microscope import FileMicroscopeReport, inspect_file
from kol.solvers import DTYPE_FOR_WIDTH, SolverCandidate, solve_channel_classical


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


def _residual_is_white_noise(
    ch_bytes: bytes,
    elem_width: int,
    bytecode: bytes,
    prior_bytes: list[bytes],
    eval_stats: dict,
    vm_version: int = 2,
) -> bool:
    """White-noise residual sufficiency gate (§8.6): skip expensive LLM API calls when the classical
    predictor has already stripped the deterministic signal (`res_std < 0.5 * raw_std`) AND the
    remaining residual is spectrally flat, uncorrelated white noise near its theoretical entropy floor.
    """
    if not eval_stats.get("ok"):
        return False
    if eval_stats.get("codec") == "EXACT_ZERO":
        return True
    dt = DTYPE_FOR_WIDTH.get(elem_width)
    if dt is None or elem_width == 1:
        return False
    arr = np.frombuffer(ch_bytes, dtype=dt).astype(np.float64)
    n = arr.size
    if n < 64:
        return False
    raw_std = float(np.std(arr))
    if raw_std < 1e-6:
        return True

    try:
        pred_b = predict_channel_bytes(len(ch_bytes), bytecode, prior_bytes, vm_version=vm_version)
    except Exception:
        return False
    pred = np.frombuffer(pred_b, dtype=dt).astype(np.float64)
    res = arr - pred
    res_std = float(np.std(res))
    if res_std >= 0.5 * raw_std:
        # Classical predictor didn't meaningfully strip the signal (e.g., LCG^i or complex law) -> DO call LLM!
        return False
    if res_std < 1e-9:
        return True

    # Check lag-1 autocorrelation and FFT peak SNR on residual
    win = res[: min(n, 8192)] - float(np.mean(res[: min(n, 8192)]))
    denom = float(np.dot(win, win)) + 1e-12
    acf1 = abs(float(np.dot(win[:-1], win[1:]) / denom))
    if acf1 >= 0.12:
        return False
    spec = np.abs(np.fft.rfft(win))
    spec[0] = 0.0
    fft_snr = float(np.max(spec) / (float(np.median(spec)) + 1e-9)) if spec.size > 1 else 0.0
    if fft_snr >= 8.0:
        return False

    # Check if empirical residual bytes/element is already within 15% of Gaussian entropy floor
    gauss_bits = max(0.5, 0.5 * math.log2(2.0 * math.pi * math.e * (res_std * res_std + 1e-9)))
    emp_bits = (float(eval_stats.get("residual_bytes", len(ch_bytes))) * 8.0) / float(n)
    return emp_bits <= gauss_bits * 1.35 + 0.5


def _select_layout(
    raw: bytes,
    report: FileMicroscopeReport,
    enable_csv_lift: bool,
    enable_framed_lift: bool,
    version: int,
) -> Optional[LiftedLayout]:
    """Stage 1 Structural Lifter Cascade:
    1. Global LCG32 / Rec2 / LCG64 fast path (zero overhead `none`)
    2. Canonical ASCII CSV (`csv`) if exact & identity causal order, else Universal Table (`table`)
    3. Universal Framed Binary (`framed`: WAV/NPY/BE/float/12-bit-ADC/mixed-struct/up to 32-ch)
    4. Legacy `i32` FixedStride (`stride` / `none`)
    5. Raw byte stream (`None` -> handled as byte-level channel)
    """
    n = len(raw)

    # 1. Global PRNG fast path (avoid wasting time trying table/framed lifters on pure PRNG streams!)
    if report.has_global_lcg or report.has_global_rec2:
        return LiftedLayout(
            lift_mode="none",
            schema_bytes=None,
            channels=[LiftedChannel(4, raw, True, 0, "global_u32_prng")],
            col_order=[0],
            description="Raw(1 x u32 PRNG/Rec2)",
        )
    if report.has_global_lcg64 and version >= 2:
        return LiftedLayout(
            lift_mode="none",
            schema_bytes=None,
            channels=[LiftedChannel(8, raw, True, 0, "global_u64_prng")],
            col_order=[0],
            description="Raw(1 x u64 LCG64)",
        )

    # 2. Text Table Lifters (canonical CSV `0x02` vs universal table `0x03`)
    if enable_csv_lift and report.ascii_printable_ratio >= 0.70 and b"\n" in raw:
        csv_cols = try_lift_ascii_csv(raw)
        if csv_cols is not None:
            col_bytes = [c.tobytes() for c in csv_cols]
            causal_order = order_channels_causally(col_bytes, [4] * len(csv_cols), [True] * len(csv_cols))
            if version == 1 or causal_order == list(range(len(csv_cols))):
                return LiftedLayout(
                    lift_mode="csv",
                    schema_bytes=None,
                    channels=[
                        LiftedChannel(4, col_bytes[i], True, i, f"csv_col{i}(i32)")
                        for i in range(len(csv_cols))
                    ],
                    col_order=list(range(len(csv_cols))),
                    description=f"CsvSchema({len(csv_cols)} cols)",
                )
            # Non-identity causal order (e.g., Power before Voltage/Current!) -> upgrade to GeneralTable!
            tbl = try_lift_general_table(raw)
            if tbl is not None:
                return tbl
            return LiftedLayout(
                lift_mode="csv",
                schema_bytes=None,
                channels=[
                    LiftedChannel(4, col_bytes[i], True, i, f"csv_col{i}(i32)")
                    for i in range(len(csv_cols))
                ],
                col_order=list(range(len(csv_cols))),
                description=f"CsvSchema({len(csv_cols)} cols)",
            )

        if version >= 2:
            tbl = try_lift_general_table(raw)
            if tbl is not None:
                return tbl

    # 3. Binary Framed Lifter (`0x04`: prefix/tail headers, 12-bit ADC 212, BE, floats, i16/i64, mixed structs, M<=32)
    if version >= 2 and enable_framed_lift and report.ascii_printable_ratio < 0.85:
        framed = detect_framed_binary_layout(raw)
        if framed is not None:
            return framed

    # 4. Legacy `i32` FixedStride fallback (for v1 or when FramedBinary didn't beat raw)
    stride = report.detected_i32_stride
    if n >= 16 and n % (4 * stride) == 0 and report.ascii_printable_ratio < 0.85:
        mat = np.frombuffer(raw, dtype="<i4").reshape(-1, stride)
        channels = [
            LiftedChannel(4, np.ascontiguousarray(mat[:, c], dtype="<i4").tobytes(), True, c, f"ch{c}(i32)")
            for c in range(stride)
        ]
        return LiftedLayout(
            lift_mode="stride" if stride > 1 else "none",
            schema_bytes=None,
            channels=channels,
            col_order=list(range(stride)),
            description=f"{'FixedStride' if stride > 1 else 'Raw'}({stride} x i32)",
        )

    return None


def compress_file(
    in_path: Path,
    out_kol_path: Path,
    llm_backend: Optional[SynthesizerBackend] = None,
    llm_max_rounds: int = 4,
    trace_log_path: Optional[Path] = None,
    enable_csv_lift: bool = True,
    version: int = 2,
    allow_zstd: bool = True,
    enable_framed_lift: bool = True,
) -> CompressionRun:
    """Automatically analyze, lift (raw/stride/CSV/GeneralTable/FramedBinary), synthesize KolVM bytecode
    (Classical + optional LLM), pack `.kol`, and verify bit-exact SHA-256 through Rust `kol-cli`.
    """
    t0 = time.perf_counter()
    raw = in_path.read_bytes()
    allow_v2 = version >= 2

    # Stage 1 + 2: Early-Exit Gate & Signal/Structure Microscope
    report: FileMicroscopeReport = inspect_file(raw, detect_best_i32_stride)

    if report.early_exit_incompressible:
        pack_stats = pack_file(
            in_path, out_kol_path, "none", [], version=version, allow_zstd=allow_zstd
        )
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

    total_llm_usd = 0.0
    total_llm_tokens = 0
    llm_improved: list[int] = []

    layout = _select_layout(raw, report, enable_csv_lift, enable_framed_lift, version)

    if layout is None:
        # Byte-level channel (natural prose / pi digits / unaligned binary / Wasm / JSON / PNG)
        halt_code = bytes([Op.HALT])
        best_code = halt_code
        solver_info = {
            "ch": 0,
            "solver": "byte_codec_or_zstd_fallback" if allow_zstd else "byte_rans_or_raw_fallback",
            "desc": "ASCII/unaligned -> Zstd/rANS/RAW fallback",
        }
        if llm_backend is not None:
            base_st = eval_channel_bytes(raw, 1, halt_code, allow_v2=allow_v2, allow_zstd=allow_zstd)
            base_bytes = min(int(base_st["total_bytes"]), len(raw))
            det = run_llm_detective_channel(
                backend=llm_backend,
                ch_bytes=raw,
                elem_width=1,
                ch_index=0,
                baseline_bytes=base_bytes,
                baseline_desc="byte_fallback_baseline",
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

        pack_stats = pack_file(
            in_path, out_kol_path, "none", [(1, best_code)], version=version, allow_zstd=allow_zstd
        )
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

    # Solve every lifted channel in topological causal order!
    prior_arrays: list[np.ndarray] = []
    prior_bytes: list[bytes] = []
    prior_widths: list[int] = []
    specs: list[tuple[int, bytes]] = []
    chosen_info: list[dict] = []

    for c, ch in enumerate(layout.channels):
        best: SolverCandidate
        best, _ = solve_channel_classical(
            ch.data,
            elem_width=ch.elem_width,
            prior_arrays=prior_arrays,
            prior_bytes=prior_bytes,
            prior_widths=prior_widths,
            allow_v2=allow_v2,
            allow_zstd=allow_zstd,
            is_numeric=ch.is_numeric,
        )
        chosen_code = best.bytecode
        chosen_name = best.solver_name
        chosen_desc = best.description
        chosen_stats = best.eval_stats or {}

        # Invoke LLM Detective ONLY on numeric channels not already EXACT_ZERO or white-noise sufficient!
        if (
            llm_backend is not None
            and ch.is_numeric
            and chosen_stats.get("codec") != "EXACT_ZERO"
            and not _residual_is_white_noise(
                ch.data, ch.elem_width, chosen_code, prior_bytes, chosen_stats, vm_version=version
            )
        ):
            det = run_llm_detective_channel(
                backend=llm_backend,
                ch_bytes=ch.data,
                elem_width=ch.elem_width,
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

        specs.append((ch.elem_width, chosen_code))
        chosen_info.append(
            {
                "ch": c,
                "file_col": ch.file_col,
                "elem_width": ch.elem_width,
                "col_desc": ch.desc,
                "solver": chosen_name,
                "desc": chosen_desc,
                "prog_bytes": len(chosen_code),
                "residual_bytes": chosen_stats.get("residual_bytes", -1),
                "codec": chosen_stats.get("codec", "UNKNOWN"),
            }
        )
        # Only push numeric channels with matching element layout into causal priors
        if ch.is_numeric and ch.elem_width in DTYPE_FOR_WIDTH:
            prior_arrays.append(np.frombuffer(ch.data, dtype=DTYPE_FOR_WIDTH[ch.elem_width]))
        else:
            prior_arrays.append(np.empty(0, dtype=np.int64))
        prior_bytes.append(ch.data)
        prior_widths.append(ch.elem_width)

    pack_stats = pack_file(
        in_path,
        out_kol_path,
        layout.lift_mode,
        specs,
        version=version,
        allow_zstd=allow_zstd,
        schema_bytes=layout.schema_bytes,
    )
    comp_ms = (time.perf_counter() - t0) * 1000.0
    return CompressionRun(
        input_path=str(in_path),
        output_kol_path=str(out_kol_path),
        compress_ms=round(comp_ms, 3),
        early_exited=False,
        lift_mode=layout.lift_mode,
        num_channels=len(layout.channels),
        chosen_solvers=chosen_info,
        microscope_report=report.to_compact_dict(),
        pack_stats=pack_stats,
        llm_usd=round(total_llm_usd, 6),
        llm_tokens=total_llm_tokens,
        llm_improved_channels=llm_improved,
    )


def compress_file_classical(
    in_path: Path,
    out_kol_path: Path,
    enable_csv_lift: bool = True,
    version: int = 2,
    allow_zstd: bool = True,
) -> CompressionRun:
    """Backward-compatible helper for Zero-AI Classical + Universal Lifters compression."""
    return compress_file(
        in_path,
        out_kol_path,
        llm_backend=None,
        enable_csv_lift=enable_csv_lift,
        version=version,
        allow_zstd=allow_zstd,
    )
