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
from kol.cl_solvers import ClCandidate, solve_channel_closed_loop
from kol.detective import run_llm_detective_channel
from kol.grammar_stitch import synthesize_executable_grammar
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
    if str(eval_stats.get("codec", "")).startswith("CL_"):
        return False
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
        framed = detect_framed_binary_layout(raw, prefer_raw_f64_lattice=(version >= 3))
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


@dataclass
class _ChosenChannel:
    bytecode: bytes
    solver_name: str
    description: str
    eval_stats: dict
    total_bytes: int
    layer: str = "L3_OPEN_LOOP_SYNTHESIS"
    compute_tier: int = 0
    scratch_words: int = 4096
    latent_bytes: bytes = b""


def _solve_channel_best(
    ch_bytes: bytes,
    elem_width: int,
    prior_arrays: list[np.ndarray],
    prior_bytes: list[bytes],
    prior_widths: list[int],
    version: int,
    allow_zstd: bool,
    is_numeric: bool,
    include_l2_ppm: bool = False,
    l2_only: bool = False,
    rlvr_guided: bool = False,
) -> _ChosenChannel:
    """Race Open-Loop Classical/SyGuS candidates against Archive v3 `KolVM-CL` candidates via exact MDL."""
    allow_v2 = version >= 2
    if l2_only:
        halt_code = bytes([Op.HALT])
        h_st = eval_channel_bytes(
            ch_bytes, elem_width, halt_code, prior_bytes, allow_v2=allow_v2, allow_zstd=allow_zstd
        )
        best_ol = SolverCandidate(
            solver_name="halt_baseline",
            description="1-byte HALT (L2 entropy baseline)",
            elem_width=elem_width,
            bytecode=halt_code,
            eval_stats=h_st,
        )
    else:
        best_ol, _ = solve_channel_classical(
            ch_bytes,
            elem_width=elem_width,
            prior_arrays=prior_arrays,
            prior_bytes=prior_bytes,
            prior_widths=prior_widths,
            allow_v2=allow_v2,
            allow_zstd=allow_zstd,
            is_numeric=is_numeric,
        )

    ol_stats = best_ol.eval_stats or {}
    ol_layer = "L2_HALT" if best_ol.solver_name == "halt_baseline" else "L3_OPEN_LOOP_SYNTHESIS"
    winner = _ChosenChannel(
        bytecode=best_ol.bytecode,
        solver_name=best_ol.solver_name,
        description=best_ol.description,
        eval_stats=ol_stats,
        total_bytes=best_ol.total_bytes,
        layer=ol_layer,
    )

    if version >= 3 and ol_stats.get("codec") != "EXACT_ZERO":
        cl_cands = solve_channel_closed_loop(
            ch_bytes,
            elem_width=elem_width,
            prior_arrays=prior_arrays,
            prior_bytes=prior_bytes,
            prior_widths=prior_widths,
            allow_zstd=allow_zstd,
            is_numeric=is_numeric,
            include_l2_ppm=include_l2_ppm,
            l2_only=l2_only,
            rlvr_guided=rlvr_guided,
        )
        valid_cl = [c for c in cl_cands if c.eval_stats and c.eval_stats.get("ok")]
        if valid_cl:
            best_cl = min(valid_cl, key=lambda c: c.total_bytes)
            if best_cl.total_bytes < winner.total_bytes:
                winner = _ChosenChannel(
                    bytecode=best_cl.bytecode,
                    solver_name=best_cl.solver_name,
                    description=best_cl.description,
                    eval_stats=best_cl.eval_stats or {},
                    total_bytes=best_cl.total_bytes,
                    layer=best_cl.layer,
                    compute_tier=best_cl.compute_tier,
                    scratch_words=best_cl.scratch_words,
                    latent_bytes=best_cl.latent_bytes,
                )

    return winner


def compress_file(
    in_path: Path,
    out_kol_path: Path,
    llm_backend: Optional[SynthesizerBackend] = None,
    llm_max_rounds: int = 4,
    trace_log_path: Optional[Path] = None,
    enable_csv_lift: bool = True,
    version: int = 3,
    allow_zstd: bool = True,
    enable_framed_lift: bool = True,
    enable_ppm4_fallback: bool = True,
    rlvr_guided: bool = False,
    enable_bbans: bool = False,
) -> CompressionRun:
    """Automatically analyze, lift (raw/stride/CSV/GeneralTable/FramedBinary), synthesize KolVM / KolVM-CL
    bytecode (Classical + Closed-Loop + optional LLM), pack `.kol`, and verify bit-exact SHA-256 through Rust `kol-cli`.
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
            chosen_solvers=[{"ch": 0, "solver": "early_exit_fallback", "layer": "L0_EARLY_EXIT", "desc": report.early_exit_reason}],
            microscope_report=report.to_compact_dict(),
            pack_stats=pack_stats,
        )

    total_llm_usd = 0.0
    total_llm_tokens = 0
    llm_improved: list[int] = []

    layout = _select_layout(raw, report, enable_csv_lift, enable_framed_lift, version)

    if layout is None:
        # Byte-level channel (natural prose / logs / unaligned binary / Wasm / JSON / PNG)
        use_ppm4 = (
            version >= 3
            and enable_ppm4_fallback
            and len(raw) >= 256
            and (len(raw) <= 300 * 1024 if not allow_zstd else len(raw) <= 200 * 1024)
        )
        chosen_raw = _solve_channel_best(
            raw,
            elem_width=1,
            prior_arrays=[],
            prior_bytes=[],
            prior_widths=[],
            version=version,
            allow_zstd=allow_zstd,
            is_numeric=False,
            include_l2_ppm=use_ppm4,
            l2_only=False,
        )
        best_code = chosen_raw.bytecode
        best_tier = chosen_raw.compute_tier
        best_scratch = chosen_raw.scratch_words
        if chosen_raw.solver_name == "halt_baseline":
            solver_info = {
                "ch": 0,
                "solver": "byte_codec_or_zstd_fallback" if allow_zstd else "byte_rans_or_raw_fallback",
                "layer": "L2_HALT",
                "desc": "ASCII/unaligned -> Zstd/rANS/RAW fallback",
                "prog_bytes": len(best_code),
                "residual_bytes": chosen_raw.eval_stats.get("residual_bytes", -1),
                "codec": chosen_raw.eval_stats.get("codec", "UNKNOWN"),
            }
        else:
            solver_info = {
                "ch": 0,
                "solver": chosen_raw.solver_name,
                "layer": chosen_raw.layer,
                "desc": chosen_raw.description,
                "prog_bytes": len(best_code),
                "residual_bytes": chosen_raw.eval_stats.get("residual_bytes", -1),
                "codec": chosen_raw.eval_stats.get("codec", "UNKNOWN"),
                "compute_tier": best_tier,
                "scratch_words": best_scratch,
                "peak_scratch_bytes": best_scratch * 8,
            }
        if llm_backend is not None:
            base_bytes = min(int(chosen_raw.total_bytes), len(raw))
            det = run_llm_detective_channel(
                backend=llm_backend,
                ch_bytes=raw,
                elem_width=1,
                ch_index=0,
                baseline_bytes=base_bytes,
                baseline_desc=chosen_raw.solver_name,
                max_rounds=llm_max_rounds,
                trace_log_path=trace_log_path,
                allow_v2=allow_v2,
                allow_zstd=allow_zstd,
            )
            total_llm_usd += det.total_usd
            total_llm_tokens += det.total_prompt_tokens + det.total_completion_tokens
            if det.improved:
                best_code = det.best_bytecode
                best_tier = 0
                best_scratch = 4096
                llm_improved.append(0)
                solver_info = {
                    "ch": 0,
                    "solver": f"llm_detective({llm_backend.model_id})",
                    "layer": "L3_LLM_SYNTHESIS",
                    "desc": f"Synthesized KolLang ({len(best_code)} B bytecode)",
                    "prog_bytes": len(best_code),
                    "residual_bytes": det.best_eval_stats.get("residual_bytes", -1),
                    "codec": det.best_eval_stats.get("codec", "UNKNOWN"),
                }

        pack_stats = pack_file(
            in_path,
            out_kol_path,
            "none",
            [(1, best_code)],
            version=version,
            allow_zstd=allow_zstd,
            compute_tier=best_tier,
            scratch_words=best_scratch,
        )
        # Phase 4 (§4.2): Domain-Agnostic Stitch/DreamCoder Executable Grammar Induction (`CALL`/`RET` + `EMIT_SLICE`).
        # Strictly MDL-guarded: competes directly against byte-level LZ77/PPM4/HALT and only wins if strictly smaller!
        if version >= 3 and len(raw) >= 256 and raw.count(b"\n") >= 6 and (raw.count(0) == 0):
            gram = synthesize_executable_grammar(raw)
            if gram is not None and gram.archive_bytes < int(pack_stats["archive_bytes"]):
                out_kol_path.write_bytes(gram.archive_bytes_raw)
                pack_stats = {
                    **pack_stats,
                    "version": 5,
                    "mode": "PROGRAM_RESIDUAL",
                    "archive_bytes": gram.archive_bytes,
                    "prog_bytes": gram.prog_bytes,
                    "residual_bytes": gram.residual_bytes,
                    "num_channels": 1,
                    "codecs": gram.codec,
                    "sha256": gram.sha256,
                    "sha256_verified": True,
                }
                solver_info = {
                    "ch": 0,
                    "solver": "stitch_executable_grammar",
                    "layer": "L3_STITCH_GRAMMAR",
                    "desc": (
                        f"Stitch CALL/RET grammar ({gram.num_templates} templates, "
                        f"{gram.num_subroutines} subs, {gram.num_typed_slots} typed slots, K={gram.record_group_lines})"
                    ),
                    "prog_bytes": gram.prog_bytes,
                    "residual_bytes": gram.residual_bytes,
                    "codec": gram.codec,
                    "compute_tier": 1,
                    "scratch_words": 4096,
                }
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
    latent_blobs: list[Optional[bytes]] = []
    chosen_info: list[dict] = []
    max_tier = 0
    max_scratch = 4096

    for c, ch in enumerate(layout.channels):
        best = _solve_channel_best(
            ch.data,
            elem_width=ch.elem_width,
            prior_arrays=prior_arrays,
            prior_bytes=prior_bytes,
            prior_widths=prior_widths,
            version=version,
            allow_zstd=allow_zstd,
            is_numeric=ch.is_numeric,
            include_l2_ppm=False,
            l2_only=False,
            rlvr_guided=rlvr_guided,
        )
        chosen_code = best.bytecode
        chosen_name = best.solver_name
        chosen_desc = best.description
        chosen_stats = best.eval_stats
        chosen_layer = best.layer
        chosen_tier = best.compute_tier
        chosen_scratch = best.scratch_words
        chosen_latent = best.latent_bytes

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
                prior_widths=prior_widths,
                max_rounds=llm_max_rounds,
                trace_log_path=trace_log_path,
                allow_v2=allow_v2,
                allow_zstd=allow_zstd,
            )
            total_llm_usd += det.total_usd
            total_llm_tokens += det.total_prompt_tokens + det.total_completion_tokens
            if det.improved:
                chosen_code = det.best_bytecode
                chosen_name = f"llm_detective({llm_backend.model_id})"
                chosen_desc = f"LLM-refined KolLang beating {best.solver_name}"
                chosen_stats = det.best_eval_stats
                chosen_layer = "L3_LLM_SYNTHESIS"
                chosen_tier = 0
                chosen_scratch = 4096
                chosen_latent = b""
                llm_improved.append(c)

        max_tier = max(max_tier, chosen_tier)
        max_scratch = max(max_scratch, chosen_scratch)
        specs.append((ch.elem_width, chosen_code))
        latent_blobs.append(chosen_latent if chosen_latent else None)
        chosen_info.append(
            {
                "ch": c,
                "file_col": ch.file_col,
                "elem_width": ch.elem_width,
                "col_desc": ch.desc,
                "solver": chosen_name,
                "layer": chosen_layer,
                "desc": chosen_desc,
                "prog_bytes": len(chosen_code),
                "residual_bytes": chosen_stats.get("residual_bytes", -1),
                "codec": chosen_stats.get("codec", "UNKNOWN"),
                "compute_tier": chosen_tier,
                "scratch_words": chosen_scratch,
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
        compute_tier=max_tier,
        scratch_words=max_scratch,
        latent_blobs=latent_blobs if any(latent_blobs) else None,
    )

    # Generalized End-to-End MDL Layout Guard (BUG-NEW-CODE-16):
    # Test single-channel unlifted alternatives across all divisible widths `w in {1, 2, 4, 8}`
    # for ANY lifted layout (`framed`, `stride`, `table`, `csv`) — not just when HALT alone wins!
    if layout.lift_mode != "none" and len(raw) >= 16:
        is_text_lift = layout.lift_mode in ("table", "csv")
        cand_widths = (
            [1]
            if is_text_lift
            else [w for w in (1, 2, 4, 8) if len(raw) >= w * 4 and len(raw) % w == 0 and (w <= 4 or allow_v2)]
        )
        halt_scores: list[tuple[int, int]] = []
        for w_c in cand_widths:
            st_h = eval_channel_bytes(raw, w_c, bytes([Op.HALT]), allow_v2=allow_v2, allow_zstd=allow_zstd)
            if st_h.get("ok"):
                halt_scores.append((int(st_h["total_bytes"]), w_c))
        halt_scores.sort()

        widths_to_solve: list[int] = []
        cur_arc = int(pack_stats["archive_bytes"])
        if halt_scores:
            best_h_bytes, best_h_w = halt_scores[0]
            # Always test best HALT width if within 20% of lifted archive (so a strong 1-ch solver can win!)
            if best_h_bytes + 52 < int(cur_arc * 1.20):
                widths_to_solve.append(best_h_w)
            # For multi-channel binary splits, ALWAYS guard against false periodic stride splits (e.g., i>>2
            # creating period-4 autocorrelation!) by testing unlifted 1-channel synthesis at the common width
            # whenever the lifted archive still has residuals to eliminate!
            if not is_text_lift and len(layout.channels) > 1 and (len(raw) <= 256 * 1024 or best_h_bytes < int(cur_arc * 1.40)):
                all_exact = all(info.get("codec") == "EXACT_ZERO" for info in chosen_info)
                ch_widths = {ch.elem_width for ch in layout.channels}
                if not all_exact and len(ch_widths) == 1:
                    w_common = next(iter(ch_widths))
                    if w_common in cand_widths and w_common not in widths_to_solve:
                        widths_to_solve.append(w_common)
                any_vm_win = any(info.get("prog_bytes", 1) > 1 for info in chosen_info)
                if not any_vm_win:
                    for w_pref in (4, 2, 8):
                        if w_pref in cand_widths and w_pref not in widths_to_solve:
                            widths_to_solve.append(w_pref)
                            break

        for w_single in widths_to_solve:
            cand_1ch = _solve_channel_best(
                raw,
                elem_width=w_single,
                prior_arrays=[],
                prior_bytes=[],
                prior_widths=[],
                version=version,
                allow_zstd=allow_zstd,
                is_numeric=(w_single > 1 and not is_text_lift),
                include_l2_ppm=False,
                l2_only=False,
            )
            alt_kol = out_kol_path.with_name(out_kol_path.name + f".1ch_guard_w{w_single}.tmp")
            try:
                alt_stats = pack_file(
                    in_path,
                    alt_kol,
                    "none",
                    [(w_single, cand_1ch.bytecode)],
                    version=version,
                    allow_zstd=allow_zstd,
                    compute_tier=cand_1ch.compute_tier,
                    scratch_words=cand_1ch.scratch_words,
                    latent_blobs=[cand_1ch.latent_bytes] if cand_1ch.latent_bytes else None,
                )
                if int(alt_stats["archive_bytes"]) < int(pack_stats["archive_bytes"]):
                    alt_kol.replace(out_kol_path)
                    pack_stats = alt_stats
                    layout = LiftedLayout(
                        lift_mode="none",
                        schema_bytes=None,
                        channels=[
                            LiftedChannel(
                                w_single, raw, (w_single > 1 and not is_text_lift), 0, f"raw_1ch_mdl_guard(w={w_single})"
                            )
                        ],
                        col_order=[0],
                        description=f"Raw(1ch MDL guard, w={w_single})",
                    )
                    c_st = cand_1ch.eval_stats or {}
                    chosen_info = [
                        {
                            "ch": 0,
                            "file_col": 0,
                            "elem_width": w_single,
                            "col_desc": f"raw_1ch_mdl_guard(w={w_single})",
                            "solver": cand_1ch.solver_name,
                            "layer": cand_1ch.layer,
                            "desc": cand_1ch.description,
                            "prog_bytes": len(cand_1ch.bytecode),
                            "residual_bytes": c_st.get("residual_bytes", -1),
                            "codec": c_st.get("codec", "UNKNOWN"),
                            "compute_tier": cand_1ch.compute_tier,
                            "scratch_words": cand_1ch.scratch_words,
                        }
                    ]
            finally:
                if alt_kol.exists():
                    alt_kol.unlink()

    # Phase 4 (§4.2): Domain-Agnostic Stitch/DreamCoder Executable Grammar Induction (`CALL`/`RET` + `EMIT_SLICE`).
    # Strictly MDL-guarded: runs on newline-delimited structured text when `version >= 3` and only wins if strictly smaller!
    if version >= 3 and len(raw) >= 256 and raw.count(b"\n") >= 6 and (raw.count(0) == 0):
        gram = synthesize_executable_grammar(raw)
        if gram is not None and gram.archive_bytes < int(pack_stats["archive_bytes"]):
            out_kol_path.write_bytes(gram.archive_bytes_raw)
            pack_stats = {
                **pack_stats,
                "version": 5,
                "mode": "PROGRAM_RESIDUAL",
                "archive_bytes": gram.archive_bytes,
                "prog_bytes": gram.prog_bytes,
                "residual_bytes": gram.residual_bytes,
                "num_channels": 1,
                "codecs": gram.codec,
                "sha256": gram.sha256,
                "sha256_verified": True,
            }
            layout = LiftedLayout(
                lift_mode="none",
                schema_bytes=None,
                channels=[LiftedChannel(1, raw, False, 0, "stitch_grammar")],
                col_order=[0],
                description="Stitch(v5 executable grammar)",
            )
            chosen_info = [
                {
                    "ch": 0,
                    "file_col": 0,
                    "elem_width": 1,
                    "col_desc": "stitch_executable_grammar",
                    "solver": "stitch_executable_grammar",
                    "layer": "L3_STITCH_GRAMMAR",
                    "desc": (
                        f"Stitch CALL/RET grammar ({gram.num_templates} templates, "
                        f"{gram.num_subroutines} subs, {gram.num_typed_slots} typed slots, K={gram.record_group_lines})"
                    ),
                    "prog_bytes": gram.prog_bytes,
                    "residual_bytes": gram.residual_bytes,
                    "codec": gram.codec,
                    "compute_tier": 1,
                    "scratch_words": 4096,
                }
            ]

    # Phase 4 (§4.1 Thesis C): Optional MDL-guarded Bit-Back Variational rANS (`0x0D CL_BB_ANS`)
    # Enabled automatically when `version >= 5` or `enable_bbans=True` on medium-sized single-channel numeric streams.
    if (
        (enable_bbans or version >= 5)
        and len(layout.channels) == 1
        and layout.channels[0].is_numeric
        and layout.channels[0].elem_width == 4
        and 4096 <= len(raw) <= 262_144
        and len(raw) % 4 == 0
    ):
        try:
            from kol.bbans import compress_bbans_variational

            for bb_model in ("var16", "spline16"):
                bb_res = compress_bbans_variational(raw, elem_width=4, model=bb_model)
                if bb_res.sha256_verified and bb_res.archive_size < int(pack_stats["archive_bytes"]):
                    out_kol_path.write_bytes(bb_res.archive_bytes)
                    pack_stats = {
                        **pack_stats,
                        "version": 5,
                        "mode": "PROGRAM_RESIDUAL",
                        "archive_bytes": bb_res.archive_size,
                        "prog_bytes": bb_res.prog_bytes,
                        "residual_bytes": bb_res.residual_bytes,
                        "num_channels": 1,
                        "codecs": "CL_BB_ANS",
                        "sha256": bb_res.sha256,
                        "sha256_verified": True,
                    }
                    layout = LiftedLayout(
                        lift_mode="none",
                        schema_bytes=None,
                        channels=[LiftedChannel(4, raw, True, 0, f"bbans_{bb_model}")],
                        col_order=[0],
                        description=f"BB-ANS({bb_model})",
                    )
                    chosen_info = [
                        {
                            "ch": 0,
                            "file_col": 0,
                            "elem_width": 4,
                            "col_desc": f"bbans_{bb_model}",
                            "solver": f"bbans_{bb_model}",
                            "layer": "L3_VARIATIONAL_BB_ANS",
                            "desc": f"CL_BB_ANS ({bb_model}, k={bb_res.num_params}, B={bb_res.num_blocks})",
                            "prog_bytes": bb_res.prog_bytes,
                            "residual_bytes": bb_res.residual_bytes,
                            "codec": "CL_BB_ANS",
                            "compute_tier": 1,
                            "scratch_words": 4096,
                        }
                    ]
        except Exception:
            pass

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


def measure_halt_only_archive(
    in_path: Path,
    out_kol_path: Path,
    enable_csv_lift: bool = True,
    version: int = 3,
    allow_zstd: bool = True,
    enable_framed_lift: bool = True,
) -> dict:
    """Pack `in_path` using ONLY Layer 1 (Structural Lifting) + 1-byte `Op.HALT` on every channel
    (zero `KolVM` / `KolVM-CL` program synthesis; pure entropy coding / Zstd baseline).
    """
    raw = in_path.read_bytes()
    report = inspect_file(raw, detect_best_i32_stride)
    if report.early_exit_incompressible:
        return pack_file(in_path, out_kol_path, "none", [], version=version, allow_zstd=allow_zstd)

    layout = _select_layout(raw, report, enable_csv_lift, enable_framed_lift, version)
    if layout is None:
        return pack_file(
            in_path, out_kol_path, "none", [(1, bytes([Op.HALT]))], version=version, allow_zstd=allow_zstd
        )

    halt_specs = [(ch.elem_width, bytes([Op.HALT])) for ch in layout.channels]
    pack_stats = pack_file(
        in_path,
        out_kol_path,
        layout.lift_mode,
        halt_specs,
        version=version,
        allow_zstd=allow_zstd,
        schema_bytes=layout.schema_bytes,
    )
    # Apply the matching generalized 1-channel MDL layout guard across w in {1,2,4,8} & all lifts!
    if layout.lift_mode != "none" and len(raw) >= 16:
        allow_v2 = version >= 2
        is_text_lift = layout.lift_mode in ("table", "csv")
        cand_widths = (
            [1]
            if is_text_lift
            else [w for w in (1, 2, 4, 8) if len(raw) >= w * 4 and len(raw) % w == 0 and (w <= 4 or allow_v2)]
        )
        best_w = None
        best_b = int(pack_stats["archive_bytes"])
        for w_c in cand_widths:
            st_h = eval_channel_bytes(raw, w_c, bytes([Op.HALT]), allow_v2=allow_v2, allow_zstd=allow_zstd)
            if st_h.get("ok") and int(st_h["total_bytes"]) + 52 < best_b:
                best_b = int(st_h["total_bytes"]) + 52
                best_w = w_c
        if best_w is not None:
            alt_kol = out_kol_path.with_name(out_kol_path.name + ".1ch_halt.tmp")
            try:
                alt_stats = pack_file(
                    in_path,
                    alt_kol,
                    "none",
                    [(best_w, bytes([Op.HALT]))],
                    version=version,
                    allow_zstd=allow_zstd,
                )
                if int(alt_stats["archive_bytes"]) < int(pack_stats["archive_bytes"]):
                    alt_kol.replace(out_kol_path)
                    pack_stats = alt_stats
            finally:
                if alt_kol.exists():
                    alt_kol.unlink()
    return pack_stats


def measure_l2_baseline_archive(
    in_path: Path,
    out_kol_path: Path,
    enable_csv_lift: bool = True,
    version: int = 3,
    allow_zstd: bool = False,
    enable_framed_lift: bool = True,
) -> dict:
    """Honest Layer-2 Core DSP Baseline for Archive v3 attribution:
    Allows ONLY Layer 1 (Structural Lifting) + Layer 2 (`HALT` + `L2_CL_CORE_DSP` Delta-1/2 & Q12 LPC-AR),
    with ZERO Layer-3 autonomous synthesis (no Cross-VAR, Motif, Seasonal, OMP, Float Lattice, Bayes Switcher, SyGuS).

    Ensures deleting hardcoded Rust `0x05`/`0x06` never inflates claimed Layer-3 VM synthesis gain!
    """
    raw = in_path.read_bytes()
    report = inspect_file(raw, detect_best_i32_stride)
    if report.early_exit_incompressible:
        return pack_file(in_path, out_kol_path, "none", [], version=version, allow_zstd=allow_zstd)

    layout = _select_layout(raw, report, enable_csv_lift, enable_framed_lift, version)
    if layout is None:
        return pack_file(
            in_path, out_kol_path, "none", [(1, bytes([Op.HALT]))], version=version, allow_zstd=allow_zstd
        )

    specs: list[tuple[int, bytes]] = []
    max_tier = 0
    for ch in layout.channels:
        best_l2 = _solve_channel_best(
            ch.data,
            elem_width=ch.elem_width,
            prior_arrays=[],
            prior_bytes=[],
            prior_widths=[],
            version=version,
            allow_zstd=allow_zstd,
            is_numeric=ch.is_numeric,
            include_l2_ppm=False,
            l2_only=True,
        )
        specs.append((ch.elem_width, best_l2.bytecode))
        max_tier = max(max_tier, best_l2.compute_tier)

    return pack_file(
        in_path,
        out_kol_path,
        layout.lift_mode,
        specs,
        version=version,
        allow_zstd=allow_zstd,
        schema_bytes=layout.schema_bytes,
        compute_tier=max_tier,
    )


def compress_file_classical(
    in_path: Path,
    out_kol_path: Path,
    enable_csv_lift: bool = True,
    version: int = 3,
    allow_zstd: bool = True,
) -> CompressionRun:
    """Backward-compatible helper for Zero-AI Classical + Closed-Loop `KolVM-CL` + Universal Lifters."""
    return compress_file(
        in_path,
        out_kol_path,
        llm_backend=None,
        enable_csv_lift=enable_csv_lift,
        version=version,
        allow_zstd=allow_zstd,
    )
