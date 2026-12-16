"""EXP-024: Phase 4.3 Beyond-Storage Capabilities Benchmark.

Measures & verifies all three beyond-storage pillars on real Archive v5 binaries:
  1. §4.3.1 Zero-Decompression Analytical Pushdown Queries:
       - `SUM`, `AVG`, `MIN`, `MAX`, `COUNT` + exact `|r_t| > 5σ` anomaly detection
         on both `SPARSE_RLE_PATCH` (`O(|E|)` fast-path) and closed-loop `KolVM-CL` streams.
       - `O(1)` checkpointed point lookup (`SELECT x WHERE t = ...`) on a 16 MiB chunked archive.
  2. §4.3.2 Progressive Lossy-to-Lossless Streaming:
       - Stage 0 (program-only structural preview, 0 residual bytes) -> 10% -> 25% -> 50% -> 75% -> 100%
         (`100%` SHA-256 bit-exact), tracking bytes transmitted, RMSE, PSNR (dB), and exact-match %.
  3. §4.3.3 Conditional Kolmogorov Delta Archiving `K(y | x)` (`MODE_CONDITIONAL_DELTA = 0x04`):
       - Nonlinear / recalibrated / fine-tuned generative diffs (`lora_ckpt_i16`, `satellite_grid_i32`,
         `sensor_recal_nl_i32`, `genomics_ref_u8`) vs `zstd -19`, `zstd -19 --patch-from`, and `bsdiff` proxy.
       - Cryptographic base integrity tests (`BaseRequired` & `BaseChecksumMismatch`).
"""

from __future__ import annotations

import hashlib
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from kol.arrow_duckdb import build_kolvec_delta1_prog
from kol.asm import Op, encode_u64
from kol.grammar_stitch import V5LabelAsm
from kol.bridge import (
    decode_progressive,
    decompress_file,
    find_kol_cli,
    pack_file,
    pushdown_point,
    pushdown_query,
)
from kol.compressor import compress_file
from kol.conditional_delta import synthesize_conditional_delta


def _psnr_db(ref: np.ndarray, approx: np.ndarray) -> float | None:
    diff = ref.astype(np.float64) - approx.astype(np.float64)
    mse = float(np.mean(diff * diff))
    if mse == 0.0:
        return None  # infinite / exact
    peak = float(np.max(np.abs(ref.astype(np.float64))))
    if peak == 0.0:
        peak = 1.0
    return round(20.0 * math.log10(peak / math.sqrt(mse)), 2)


def _rmse(ref: np.ndarray, approx: np.ndarray) -> float:
    diff = ref.astype(np.float64) - approx.astype(np.float64)
    return round(math.sqrt(float(np.mean(diff * diff))), 4)


def run_part1_pushdown_queries() -> dict[str, Any]:
    print("\n--- Part 1: §4.3.1 Zero-Decompression Analytical Pushdown Queries ---")
    rng = np.random.default_rng(20260405)
    out: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="kol_exp024_q_") as d:
        tp = Path(d)

        # A. Sparse-patch O(|E|) fast-path: 50,000 i32 linear ramp + 12 injected >8-sigma faults
        n = 50_000
        y_sparse = (1000 + 3 * np.arange(n, dtype=np.int64)).astype(np.int32)
        fault_positions = [1200, 5432, 9999, 14200, 18765, 23456, 27890, 31000, 36543, 41234, 45678, 49123]
        for idx_i, pos in enumerate(fault_positions):
            y_sparse[pos] += 5000 if (idx_i % 2 == 0) else -4500
        raw_sparse = y_sparse.astype("<i4").tobytes()
        in_sp = tp / "sparse_faults.bin"
        kol_sp = tp / "sparse_faults.v5.kol"
        in_sp.write_bytes(raw_sparse)
        # Program: emit linear ramp 1000 + 3*i (i32)
        pb = V5LabelAsm()
        pb.imm(0, 1000).imm(1, 3).imm(2, n).imm(3, 1)
        pb.label("lp").jz(2, "done")
        pb.raw(Op.EMIT_I32LE, 0).op3(Op.ADD, 0, 0, 1).op3(Op.SUB, 2, 2, 3).jmp("lp")
        pb.label("done").halt()
        st_sp = pack_file(in_sp, kol_sp, "none", [(4, pb.build())], version=5, allow_zstd=False)
        assert st_sp["sha256_verified"]

        t0 = time.perf_counter()
        q_sp = pushdown_query(kol_sp, channel=0, k_sigma=5.0, max_anomalies=64)
        q_sp_ms = (time.perf_counter() - t0) * 1000.0
        assert int(q_sp["count"]) == n
        assert int(q_sp["sum"]) == int(np.sum(y_sparse, dtype=np.int64))
        assert int(q_sp["min"]) == int(np.min(y_sparse))
        assert int(q_sp["max"]) == int(np.max(y_sparse))
        det_idx = sorted(int(a["index"]) for a in q_sp["anomalies"])
        assert det_idx == sorted(fault_positions), f"Mismatch anomalies: {det_idx} vs {fault_positions}"
        out["sparse_patch_fastpath"] = {
            "raw_bytes": len(raw_sparse),
            "archive_bytes": int(st_sp["archive_bytes"]),
            "codecs": st_sp["codecs"],
            "fast_path": bool(q_sp.get("fast_path", False)),
            "count": int(q_sp["count"]),
            "sum_exact_match": True,
            "min_exact_match": True,
            "max_exact_match": True,
            "injected_anomalies": len(fault_positions),
            "detected_anomalies": len(det_idx),
            "precision_recall_exact": True,
            "query_ms": round(q_sp_ms, 3),
            "full_decompress_ms": round(float(st_sp["decompress_ms"]), 3),
        }
        print(
            f"  [Sparse O(|E|)] {len(raw_sparse)} -> {st_sp['archive_bytes']} B ({st_sp['codecs']}), "
            f"fast_path={q_sp.get('fast_path')}, anomalies={len(det_idx)}/{len(fault_positions)} EXACT, "
            f"SUM/MIN/MAX/COUNT=EXACT, query={q_sp_ms:.2f} ms"
        )

        # B. Closed-loop KolVM-CL single-pass streaming query tap (damped sine + noise + 6 spikes)
        n_cl = 16_384
        t_arr = np.arange(n_cl, dtype=np.float64)
        sig_cl = np.round(2000.0 * np.sin(2.0 * math.pi * t_arr / 64.0) + rng.normal(0, 3.0, n_cl)).astype(np.int32)
        cl_spikes = [1024, 3333, 6789, 9876, 12345, 15000]
        for k_i, pos in enumerate(cl_spikes):
            sig_cl[pos] += 400 if (k_i % 2 == 0) else -420
        in_cl = tp / "cl_anomalies.bin"
        kol_cl = tp / "cl_anomalies.v5.kol"
        in_cl.write_bytes(sig_cl.astype("<i4").tobytes())
        st_cl = compress_file(in_cl, kol_cl, allow_zstd=False).pack_stats
        assert st_cl["sha256_verified"]
        t0 = time.perf_counter()
        q_cl = pushdown_query(kol_cl, channel=0, k_sigma=6.0, max_anomalies=64)
        q_cl_ms = (time.perf_counter() - t0) * 1000.0
        assert int(q_cl["count"]) == n_cl
        assert int(q_cl["sum"]) == int(np.sum(sig_cl, dtype=np.int64))
        assert int(q_cl["min"]) == int(np.min(sig_cl))
        assert int(q_cl["max"]) == int(np.max(sig_cl))
        det_cl = {int(a["index"]) for a in q_cl["anomalies"]}
        # In AR(k) closed-loop, a spike at t can also trigger a small echo at t+1..t+2; verify 100% recall of injected spikes!
        recalled = sum(1 for p in cl_spikes if p in det_cl)
        assert recalled == len(cl_spikes), f"Missed spikes: {cl_spikes} vs {sorted(det_cl)}"
        out["closed_loop_streaming_tap"] = {
            "raw_bytes": len(sig_cl) * 4,
            "archive_bytes": int(st_cl["archive_bytes"]),
            "codecs": st_cl["codecs"],
            "count": int(q_cl["count"]),
            "sum_exact_match": True,
            "min_exact_match": True,
            "max_exact_match": True,
            "injected_anomalies": len(cl_spikes),
            "recalled_anomalies": recalled,
            "total_flagged_events": len(det_cl),
            "query_ms": round(q_cl_ms, 3),
        }
        print(
            f"  [Closed-Loop Tap] {len(sig_cl)*4} -> {st_cl['archive_bytes']} B ({st_cl['codecs']}), "
            f"recalled={recalled}/{len(cl_spikes)} spikes, SUM/MIN/MAX/COUNT=EXACT, query={q_cl_ms:.2f} ms"
        )

        # C. O(1) Checkpointed Point Lookup on 16 MiB KolVec Archive (`SELECT x WHERE t = ...`)
        n_big = 4 * 1024 * 1024  # 4,194,304 i32 elements = 16 MiB -> 64 checkpoints of 65,536 elems!
        y_big = (100000 + 7 * np.arange(n_big, dtype=np.int64) + (np.arange(n_big, dtype=np.int64) % 97)).astype(np.int32)
        raw_big = y_big.astype("<i4").tobytes()
        in_big = tp / "telemetry_16mib.bin"
        kol_big = tp / "telemetry_16mib.v5.kol"
        in_big.write_bytes(raw_big)
        # 6-byte KolVec SIMD bytecode: VFIR Delta-1 + VLOOP_END + HALT -> automatic 64 x 65,536-elem O(1) checkpoints!
        vec_prog = build_kolvec_delta1_prog()
        st_big = pack_file(in_big, kol_big, "none", [(4, vec_prog)], version=5, allow_zstd=False)
        assert st_big["sha256_verified"]
        full_dec_ms = float(st_big["decompress_ms"])

        # Measure O(1) point lookups across beginning, middle, and tail (decoding ONLY 1 of 64 checkpoints!)
        point_checks = []
        for target_t in [0, 500_000, 2_097_152, 3_999_999]:
            t0 = time.perf_counter()
            pt = pushdown_point(kol_big, index=target_t, channel=0)
            pt_ms = (time.perf_counter() - t0) * 1000.0
            expected = int(y_big[target_t])
            assert int(pt["value"]) == expected, f"Point lookup mismatch at t={target_t}: {pt} vs {expected}"
            assert int(pt["ckpts_decoded"]) == 1 and int(pt["total_ckpts"]) == 64
            point_checks.append({
                "index": target_t,
                "value": expected,
                "exact_match": True,
                "ckpts_decoded": int(pt["ckpts_decoded"]),
                "total_ckpts": int(pt["total_ckpts"]),
                "rust_lookup_ms": round(float(pt.get("elapsed_ms", pt_ms)), 4),
                "wall_ms": round(pt_ms, 3),
            })
        avg_rust_ms = sum(p["rust_lookup_ms"] for p in point_checks) / len(point_checks)
        out["o1_checkpoint_point_lookup_16mib"] = {
            "raw_bytes": n_big * 4,
            "archive_bytes": int(st_big["archive_bytes"]),
            "codecs": st_big["codecs"],
            "checkpoint_elems": 65_536,
            "total_ckpts": 64,
            "ckpts_decoded_per_query": 1,
            "full_16mib_decompress_ms": round(full_dec_ms, 3),
            "avg_rust_point_lookup_ms": round(avg_rust_ms, 4),
            "speedup_vs_full_decode": round(full_dec_ms / max(0.001, avg_rust_ms), 2),
            "lookups": point_checks,
        }
        print(
            f"  [O(1) Point 16 MiB] {n_big*4/(1024*1024):.0f} MiB -> {st_big['archive_bytes']} B ({st_big['codecs']}, 1/64 ckpts), "
            f"avg point lookup={avg_rust_ms:.3f} ms vs full decode={full_dec_ms:.2f} ms "
            f"({full_dec_ms / max(0.001, avg_rust_ms):.1f}x faster, 4/4 EXACT)"
        )
    return out


def run_part2_progressive_streaming() -> dict[str, Any]:
    print("\n--- Part 2: §4.3.2 Progressive Lossy-to-Lossless Streaming ---")
    rng = np.random.default_rng(20260406)
    out: dict[str, Any] = {}

    with tempfile.TemporaryDirectory(prefix="kol_exp024_p_") as d:
        tp = Path(d)
        # Workload 1: True wire-progressive SparseRlePatch telemetry (linear trajectory + 60 localized faults)
        # Uses SPARSE_RLE_PATCH so BOTH Stage 0 and Stages 10..75 decode strictly from truncated wire prefixes!
        n = 16_384
        y_sp = (5000 + 2 * np.arange(n, dtype=np.int64)).astype(np.int32)
        burst_pos = rng.choice(n, size=60, replace=False)
        y_sp[burst_pos] += rng.integers(-800, 800, size=60).astype(np.int32)
        in_sp = tp / "prog_sparse.bin"
        kol_sp = tp / "prog_sparse.v5.kol"
        in_sp.write_bytes(y_sp.astype("<i4").tobytes())
        pb = V5LabelAsm()
        pb.imm(0, 5000).imm(1, 2).imm(2, n).imm(3, 1)
        pb.label("lp").jz(2, "done")
        pb.raw(Op.EMIT_I32LE, 0).op3(Op.ADD, 0, 0, 1).op3(Op.SUB, 2, 2, 3).jmp("lp")
        pb.label("done").halt()
        st_sp = pack_file(in_sp, kol_sp, "none", [(4, pb.build())], version=5, allow_zstd=False)

        # Workload 2: Noisy harmonic oscillator (Stage 0 = true wire-progressive program preview;
        # Stages 10..75 on monolithic rANS = honest post-decode bit-plane preview requiring full residual)
        t = np.arange(n, dtype=np.float64)
        y_osc = np.round(4000.0 * np.sin(2.0 * math.pi * t / 128.0) + rng.normal(0, 45.0, n)).astype(np.int32)
        in_osc = tp / "prog_osc.bin"
        kol_osc = tp / "prog_osc.v5.kol"
        in_osc.write_bytes(y_osc.astype("<i4").tobytes())
        st_osc = compress_file(in_osc, kol_osc, allow_zstd=False).pack_stats

        for label, kol_path, ref_arr, st in [
            ("sparse_fault_telemetry_i32", kol_sp, y_sp, st_sp),
            ("harmonic_oscillator_i32", kol_osc, y_osc, st_osc),
        ]:
            raw_bytes = ref_arr.astype("<i4").tobytes()
            ref_sha = hashlib.sha256(raw_bytes).hexdigest()
            full_arc_bytes = kol_path.read_bytes()
            stages = []
            for pct in [0, 10, 25, 50, 75, 100]:
                dec_f = tp / f"{label}_{pct}.bin"
                t0 = time.perf_counter()
                meta = decode_progressive(kol_path, pct, dec_f)
                ms = (time.perf_counter() - t0) * 1000.0
                got_bytes = dec_f.read_bytes()
                got_arr = np.frombuffer(got_bytes, dtype="<i4")
                exact_pct = round(100.0 * float(np.mean(got_arr == ref_arr)), 2)
                sha_exact = hashlib.sha256(got_bytes).hexdigest() == ref_sha
                bytes_tx = int(meta["bytes_transmitted"])
                wire_prog = bool(meta["wire_progressive"])
                # Prove genuine wire truncation: if `wire_progressive` is True (and pct < 100),
                # decoding ONLY `&archive[..bytes_tx]` MUST produce identical bytes without reading the rest!
                wire_trunc_verified = False
                if wire_prog and pct < 100:
                    trunc_kol = tp / f"{label}_{pct}_trunc.kol"
                    trunc_out = tp / f"{label}_{pct}_trunc.bin"
                    trunc_kol.write_bytes(full_arc_bytes[:bytes_tx])
                    decode_progressive(trunc_kol, pct, trunc_out)
                    assert trunc_out.read_bytes() == got_bytes, (
                        f"Wire-truncation mismatch on {label} pct={pct} bytes_tx={bytes_tx}!"
                    )
                    wire_trunc_verified = True
                elif pct == 100:
                    assert sha_exact, f"Stage 100 must be 100% SHA-256 bit-exact for {label}!"
                    wire_trunc_verified = True
                stages.append({
                    "residual_pct": pct,
                    "bytes_transmitted": bytes_tx,
                    "wire_progressive": wire_prog,
                    "wire_truncation_verified": wire_trunc_verified,
                    "rmse": _rmse(ref_arr, got_arr),
                    "psnr_db": _psnr_db(ref_arr, got_arr),
                    "exact_elems_pct": exact_pct,
                    "sha256_exact": sha_exact,
                    "decode_ms": round(ms, 3),
                })
            stage0_bytes = int(stages[0]["bytes_transmitted"])
            out[label] = {
                "raw_bytes": len(raw_bytes),
                "archive_bytes": int(st["archive_bytes"]),
                "prog_bytes": int(st["prog_bytes"]),
                "residual_bytes": int(st["residual_bytes"]),
                "codecs": st["codecs"],
                "stage0_preview_bytes": stage0_bytes,
                "stage0_bandwidth_gain_vs_raw": round(len(raw_bytes) / max(1, stage0_bytes), 1),
                "all_stages_wire_progressive": all(s["wire_progressive"] for s in stages),
                "stages": stages,
            }
            print(
                f"  [{label}] codec={st['codecs']} Stage0={stage0_bytes} B ({len(raw_bytes)/stage0_bytes:.0f}x preview gain, "
                f"wire_trunc_ok={stages[0]['wire_truncation_verified']}, PSNR={stages[0]['psnr_db']} dB) -> "
                f"Stage50(tx={stages[3]['bytes_transmitted']} B, wire={stages[3]['wire_progressive']}, PSNR={stages[3]['psnr_db']} dB) -> "
                f"Stage100(tx={stages[-1]['bytes_transmitted']} B, RMSE={stages[-1]['rmse']}, SHA256={stages[-1]['sha256_exact']})"
            )
    return out


def run_part3_conditional_delta() -> dict[str, Any]:
    print("\n--- Part 3: §4.3.3 Conditional Kolmogorov Delta Archiving K(y | x) ---")
    rng = np.random.default_rng(20260407)
    workloads: list[tuple[str, bytes, bytes, int]] = []

    # 1. LoRA / LLM Weight Checkpoint Fine-Tuning (65,536 i16 weights = 128 KiB):
    #    y = round(1.015 * x + rank-4 low-rank delta + tiny quantization noise)
    n_w = 65_536
    x_w = np.round(rng.normal(0, 4000, n_w)).clip(-30000, 30000).astype(np.int16)
    u = rng.normal(0, 12.0, (256, 4))
    v = rng.normal(0, 12.0, (4, 256))
    lora_delta = (u @ v).reshape(-1)
    y_w = np.round(1.015 * x_w.astype(np.float64) + lora_delta + rng.normal(0, 1.5, n_w)).clip(-32768, 32767).astype(np.int16)
    workloads.append(("lora_ckpt_i16", x_w.astype("<i2").tobytes(), y_w.astype("<i2").tobytes(), 2))

    # 2. Daily Satellite Grid Telemetry (32,768 i32 samples = 128 KiB):
    #    y = shifted + scaled + smoothly drifted next-day measurement
    n_sat = 32_768
    t_s = np.arange(n_sat, dtype=np.float64)
    x_sat = np.round(50000.0 + 12000.0 * np.sin(t_s / 180.0) + 4000.0 * np.cos(t_s / 43.0) + rng.normal(0, 50.0, n_sat)).astype(np.int32)
    y_sat = np.round(1.03 * np.roll(x_sat, 3) - 850.0 + rng.normal(0, 2.0, n_sat)).astype(np.int32)
    workloads.append(("satellite_grid_i32", x_sat.astype("<i4").tobytes(), y_sat.astype("<i4").tobytes(), 4))

    # 3. Nonlinear Sensor Recalibration Drift (32,768 i32 samples = 128 KiB):
    #    y = round(x + 0.00004 * x^2 + 0.08 * x - 120 + noise)
    x_cal = np.round(rng.normal(0, 3000, n_sat)).astype(np.int32)
    y_cal = np.round(x_cal + 0.08 * x_cal + 0.00004 * (x_cal.astype(np.float64) ** 2) - 120.0 + rng.normal(0, 1.5, n_sat)).astype(np.int32)
    workloads.append(("sensor_recal_nl_i32", x_cal.astype("<i4").tobytes(), y_cal.astype("<i4").tobytes(), 4))

    # 4. Reference-Guided Genomics Alignment (32,768 bp u8 = 32 KiB, 0.4% SNPs)
    bases = np.frombuffer(b"ACGT", dtype=np.uint8)
    x_gen = bases[rng.integers(0, 4, size=32_768)]
    y_gen = x_gen.copy()
    snp_mask = rng.random(32_768) < 0.004
    y_gen[snp_mask] = bases[rng.integers(0, 4, size=int(np.sum(snp_mask)))]
    workloads.append(("genomics_ref_u8", x_gen.tobytes(), y_gen.tobytes(), 1))

    rows = []
    tamper_tests_passed = False
    with tempfile.TemporaryDirectory(prefix="kol_exp024_cd_") as d:
        tp = Path(d)
        for name, x_bytes, y_bytes, ew in workloads:
            x_f = tp / f"{name}.base.bin"
            y_f = tp / f"{name}.target.bin"
            kol_f = tp / f"{name}.delta.v5.kol"
            x_f.write_bytes(x_bytes)
            y_f.write_bytes(y_bytes)

            cd_res = synthesize_conditional_delta(y_bytes, x_bytes, elem_width=ew, allow_zstd=False)
            kol_f.write_bytes(cd_res.archive_bytes)
            # Verify bit-exact decompression WITH base
            dec_f = tp / f"{name}.dec.bin"
            t_d0 = time.perf_counter()
            decompress_file(kol_f, dec_f, base_path=x_f)
            dec_ms = (time.perf_counter() - t_d0) * 1000.0
            assert dec_f.read_bytes() == y_bytes

            # Run cryptographic tamper tests once on first workload
            if not tamper_tests_passed:
                cli = str(find_kol_cli())
                r_no_base = subprocess.run([cli, "decompress", str(kol_f), str(tp / "fail1.bin")], capture_output=True, text=True)
                assert r_no_base.returncode != 0 and "BaseRequired" in (r_no_base.stderr + r_no_base.stdout)
                bad_x = bytearray(x_bytes)
                bad_x[0] ^= 0x01
                bad_x_f = tp / "bad_base.bin"
                bad_x_f.write_bytes(bytes(bad_x))
                r_bad = subprocess.run(
                    [cli, "decompress", "--base", str(bad_x_f), str(kol_f), str(tp / "fail2.bin")],
                    capture_output=True,
                    text=True,
                )
                assert r_bad.returncode != 0 and "BaseChecksumMismatch" in (r_bad.stderr + r_bad.stdout)
                tamper_tests_passed = True

            # Baselines: standalone zstd-19, zstd-19 --patch-from (prefix dict), bsdiff-style bytewise sub + zstd-19
            z19 = len(zstd.ZstdCompressor(level=19).compress(y_bytes))
            zdict = zstd.ZstdCompressionDict(x_bytes, dict_type=zstd.DICT_TYPE_RAWCONTENT)
            z_patch = len(zstd.ZstdCompressor(level=19, dict_data=zdict).compress(y_bytes))
            byte_diff = ((np.frombuffer(y_bytes, dtype=np.uint8).astype(np.int16) - np.frombuffer(x_bytes, dtype=np.uint8).astype(np.int16)) & 0xFF).astype(np.uint8).tobytes()
            bsdiff_proxy = len(zstd.ZstdCompressor(level=19).compress(byte_diff))
            best_ext = min(z19, z_patch, bsdiff_proxy)

            row = {
                "dataset": name,
                "raw_bytes": len(y_bytes),
                "elem_width": ew,
                "kol_delta_bytes": int(cd_res.delta_kol_bytes),
                "prog_bytes": int(cd_res.prog_bytes),
                "residual_bytes": int(cd_res.residual_bytes),
                "chosen_model": cd_res.law_name,
                "law_desc": cd_res.law_desc,
                "codecs": cd_res.codec,
                "ratio": round(len(y_bytes) / int(cd_res.delta_kol_bytes), 2),
                "zstd_19": z19,
                "zstd_19_patch_from": z_patch,
                "bsdiff_proxy": bsdiff_proxy,
                "best_ext": best_ext,
                "vs_zstd_patch_from": round(z_patch / int(cd_res.delta_kol_bytes), 2),
                "vs_best_ext": round(best_ext / int(cd_res.delta_kol_bytes), 2),
                "decompress_ms": round(dec_ms, 3),
                "sha256": cd_res.sha256_y,
                "sha256_verified": True,
            }
            rows.append(row)
            print(
                f"  [{name:20s}] {len(y_bytes):7d} -> {row['kol_delta_bytes']:6d} B ({row['chosen_model']:15s}) | "
                f"z19={z19:6d}, z_patch={z_patch:6d} ({row['vs_zstd_patch_from']:.2f}x), "
                f"bsdiff_px={bsdiff_proxy:6d} | vs_best={row['vs_best_ext']:.2f}x"
            )

    return {
        "workloads": rows,
        "cryptographic_base_traps": {
            "missing_base_rejected_with_BaseRequired": tamper_tests_passed,
            "tampered_1bit_base_rejected_with_BaseChecksumMismatch": tamper_tests_passed,
        },
        "geo_mean_vs_zstd_patch_from": round(
            math.exp(sum(math.log(r["vs_zstd_patch_from"]) for r in rows) / len(rows)), 3
        ),
    }


def main() -> None:
    print("=== EXP-024: Phase 4.3 Beyond-Storage Capabilities ===")
    results: dict[str, Any] = {
        "experiment": "EXP-024",
        "title": "Phase 4.3 Beyond-Storage Capabilities (Pushdown Queries, Progressive Streaming, Conditional Delta K(y|x))",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "part1_pushdown_queries": run_part1_pushdown_queries(),
        "part2_progressive_streaming": run_part2_progressive_streaming(),
        "part3_conditional_delta": run_part3_conditional_delta(),
    }
    out_path = ROOT / "evidence/runs/EXP-024_phase4_beyond_storage.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path}")


if __name__ == "__main__":
    main()
