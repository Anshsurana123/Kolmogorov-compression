"""EXP-027: Encoder Wall-Clock Cost, Multi-MB Real-World Scale, and Real-World Archive v5 Extensions.

Directly addresses the three academic-venue evaluation gaps without touching or overwriting the
immutable frozen `EXP-017` (`f382352`) record:
  - Part A — Encoder Wall-Clock Cost & Throughput Table:
      Re-runs the 7 blind held-out files (`EXP-017` corpus, 8.8 KB–342.7 KB) plus core
      `third_party/` real-world files (`openmeteo_boston_2025.csv`, `noaa_buoy_41009.txt`,
      `usgs_earthquakes_week.csv`, `mitbih_record100.dat` 1.95 MB) under the current encoder,
      recording end-to-end encode wall-clock time (s / KB/s), native decode MB/s, Wasm32 parity
      & MB/s, alongside `zstd -19` and `Pcodec` encode/decode wall-clock times.
      (Also confirms whether archive byte counts match frozen `EXP-017`!)
  - Part B — Multi-MB Real-World Scale (`1.2 MB – 10.9 MB` unmodified public third-party datasets):
      Evaluates genuine multi-year ERA5 weather, Honolulu marine waves, Tokyo air quality, USGS
      2025 earthquakes, and additional full PhysioNet MIT-BIH ECG records (`101.dat`, `103.dat`,
      1.95 MB each) using `KolVec v4` (columnar SIMD128) and scalar `KolVM-CL v3` (`C_min`,
      zero Zstd) vs `Pcodec`, `zstd -19`, and `Parquet (zstd-19)` (for multi-column `f64`), with
      full encode/decode wall-clock times and Wasm32 SHA-256 verification.
  - Part C — Real-World Evaluation of Previously Synthetic-Only Archive v5 Extensions:
      1. Stitch `CALL`/`RET` grammars on genuine real-world logs/NDJSON/FASTQ (Loghub OpenStack,
         HDFS, Apache, USGS GeoJSON NDJSON, NOAA SF Tides NDJSON, nf-core SARS-CoV-2 FASTQ) vs
         `zstd -19`, `brotli -11`, `xz -9`.
      2. `BB-ANS` (`0x0D CL_BB_ANS`) on genuine real-world integer-quantized signals (MIT-BIH
         ECG, ERA5 Boston temp/pressure, NOAA SF tides) vs exact `--no-bitback` Two-Part MDL and
         `zstd -19` / `brotli -11` / `Pcodec`.
      3. Conditional Delta `K(y | x)` (`0x04 MODE_CONDITIONAL_DELTA`) on genuine real-world paired
         signals (MIT-BIH lead0->lead1, ERA5 Boston->NYC temp & pressure, Boston 2024->2025 temp,
         Pacific wave->swell height) vs `zstd -19`, `zstd -19 --patch-from`, and byte-diff proxy.
      4. `EXP-018` frozen 29.8K-param RLVR-LoRA policy router evaluated strictly zero-shot
         (no retraining!) on genuine real-world lifted channels vs exhaustive 12-family Rust
         `kol-cli eval` oracle (comparing `use_lora=True` vs `use_lora=False` SFT base).

Preserves every negative result and honest loss verbatim. Saves immutable JSON log to
`evidence/runs/EXP-027_scale_and_timing.json`.
"""

from __future__ import annotations

import hashlib
import json
import lzma
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import brotli
import numpy as np
import pcodec
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from kol.arrow_duckdb import kolvec_pack_table, read_kol_arrow
from kol.asm import Op
from kol.bbans import compress_bbans_variational
from kol.bridge import decompress_file, eval_channel_bytes
from kol.compressor import compress_file
from kol.conditional_delta import synthesize_conditional_delta
from kol.grammar_stitch import synthesize_executable_grammar
from kol.lifter import try_lift_general_table
from kol.rlvr_synthesizer import (
    DEFAULT_WEIGHTS_PATH,
    N_FAMILIES,
    PROGRAM_FAMILIES,
    extract_microscope_features,
    get_frozen_rlvr_policy,
)
from kol.solvers.cl_bayesian import _try_online_bayesian_switcher
from kol.solvers.cl_common import ClCandidate, _fit_lpc_q12_py, _score_cl
from kol.solvers.cl_core_dsp import emit_cl_delta, emit_cl_lpc_ar
from kol.solvers.cl_float_lattice import _try_bijective_and_transcendental_f64
from kol.solvers.cl_multichannel import _try_cross_channel_var_and_motif
from kol.solvers.cl_seasonal import _try_seasonal_zero_gate_and_nonlinear
from kol.sygus import solve_sygus_channel

BLIND_DIR = ROOT / "benchmarks" / "data" / "blind_heldout"
TP_DIR = ROOT / "benchmarks" / "data" / "third_party"
SCALE_DIR = ROOT / "benchmarks" / "data" / "exp027_scale"
OUT_JSON = ROOT / "evidence" / "runs" / "EXP-027_scale_and_timing.json"


def verify_wasm32(kol_path: Path, expected_sha256: str, use_full: bool = False) -> dict[str, Any]:
    cmd = ["node", str(ROOT / "web" / "verify_kol_wasm.mjs"), str(kol_path), expected_sha256]
    if use_full:
        cmd.append("full")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "error": (proc.stderr or proc.stdout)[:400]}


def wasm_simd_bench(kol_path: Path, expected_sha: str) -> dict[str, Any]:
    js = r"""
const fs = require('fs');
const crypto = require('crypto');
const { performance } = require('perf_hooks');
const [wasmPath, kolPath, expSha] = process.argv.slice(1);
(async () => {
  const wb = fs.readFileSync(wasmPath);
  const kb = fs.readFileSync(kolPath);
  const { instance } = await WebAssembly.instantiate(wb, {});
  const ex = instance.exports;
  let p = ex.kol_prepare_input(kb.length);
  new Uint8Array(ex.memory.buffer, p, kb.length).set(kb);
  const tSha0 = performance.now();
  const rcFull = ex.kol_decompress(128 * 1024 * 1024);
  const e2eMs = performance.now() - tSha0;
  const outLen = ex.kol_out_len();
  const outBuf = Buffer.from(new Uint8Array(ex.memory.buffer, ex.kol_out_ptr(), outLen));
  const sha = crypto.createHash('sha256').update(outBuf).digest('hex');
  const shaOk = (rcFull === 0 && sha === expSha);
  let bestMs = 1e9;
  if (shaOk) {
    p = ex.kol_prepare_input(kb.length);
    new Uint8Array(ex.memory.buffer, p, kb.length).set(kb);
    ex.kol_bench_decode_only(128 * 1024 * 1024);
    for (let i = 0; i < 3; i++) {
      p = ex.kol_prepare_input(kb.length);
      new Uint8Array(ex.memory.buffer, p, kb.length).set(kb);
      const t0 = performance.now();
      const rc = ex.kol_bench_decode_only(128 * 1024 * 1024);
      const dt = performance.now() - t0;
      if (rc === 0 && dt < bestMs) bestMs = dt;
    }
  }
  const mb = outLen / (1024 * 1024);
  console.log(JSON.stringify({
    ok: shaOk,
    wasm_e2e_ms: Number(e2eMs.toFixed(3)),
    wasm_e2e_mb_s: shaOk && e2eMs > 0 ? Number((mb / (e2eMs / 1000)).toFixed(2)) : 0,
    wasm_pure_mb_s: shaOk && bestMs < 1e8 && bestMs > 0 ? Number((mb / (bestMs / 1000)).toFixed(2)) : 0,
  }));
})().catch(e => { console.log(JSON.stringify({ok: false, error: String(e)})); process.exit(1); });
"""
    wasm_min = ROOT / "web" / "kol_wasm.wasm"
    proc = subprocess.run(["node", "-e", js, str(wasm_min), str(kol_path), expected_sha], capture_output=True, text=True)
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "error": (proc.stderr or proc.stdout)[:400]}


def bench_zstd19(raw: bytes) -> dict[str, Any]:
    cctx = zstd.ZstdCompressor(level=19)
    dctx = zstd.ZstdDecompressor()
    t0 = time.perf_counter()
    comp = cctx.compress(raw)
    enc_ms = (time.perf_counter() - t0) * 1000.0
    t1 = time.perf_counter()
    dec = dctx.decompress(comp)
    dec_ms = (time.perf_counter() - t1) * 1000.0
    assert dec == raw
    mb = len(raw) / (1024.0 * 1024.0)
    return {
        "bytes": len(comp),
        "encode_ms": round(enc_ms, 3),
        "decode_ms": round(dec_ms, 3),
        "decode_mb_s": round(mb / max(dec_ms / 1000.0, 1e-9), 2),
    }


def bench_pcodec(cols: list[np.ndarray]) -> dict[str, Any]:
    cfg = pcodec.ChunkConfig()
    blobs: list[bytes] = []
    raw_bytes = sum(int(c.nbytes) for c in cols)
    t0 = time.perf_counter()
    for c in cols:
        blobs.append(pcodec.standalone.simple_compress(np.ascontiguousarray(c), cfg))
    enc_ms = (time.perf_counter() - t0) * 1000.0
    best_dec_ms = 1e9
    for _ in range(3):
        t1 = time.perf_counter()
        for b in blobs:
            _ = pcodec.standalone.simple_decompress(b)
        dt = (time.perf_counter() - t1) * 1000.0
        if dt < best_dec_ms:
            best_dec_ms = dt
    mb = raw_bytes / (1024.0 * 1024.0)
    return {
        "bytes": sum(len(b) for b in blobs),
        "encode_ms": round(enc_ms, 3),
        "decode_ms": round(best_dec_ms, 3),
        "decode_mb_s": round(mb / max(best_dec_ms / 1000.0, 1e-9), 2),
    }


def decode_mitbih_212(raw: bytes) -> tuple[np.ndarray, np.ndarray]:
    """Decode MIT-BIH 212 format (3 bytes -> two signed 12-bit samples)."""
    n_pairs = len(raw) // 3
    b = np.frombuffer(raw[: n_pairs * 3], dtype=np.uint8).reshape(n_pairs, 3).astype(np.int32)
    s0 = b[:, 0] | ((b[:, 1] & 0x0F) << 8)
    s1 = b[:, 2] | ((b[:, 1] & 0xF0) << 4)
    s0 = np.where(s0 >= 2048, s0 - 4096, s0).astype("<i2")
    s1 = np.where(s1 >= 2048, s1 - 4096, s1).astype("<i2")
    return s0, s1


def run_part_a_timing() -> dict[str, Any]:
    print("\n=== Part A: Encoder Wall-Clock Cost (7 Blind Held-Out + Core Third-Party) ===", flush=True)
    exp017 = json.loads((ROOT / "evidence" / "runs" / "EXP-017_v05_blind_heldout.json").read_text(encoding="utf-8"))
    exp017_by_id = {r["id"]: r for r in exp017["results"]}
    manifest = json.loads((BLIND_DIR / "manifest.json").read_text(encoding="utf-8"))

    blind_rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="kol_exp027_a_") as td:
        tp = Path(td)
        for item in manifest:
            fp = BLIND_DIR / item["file"]
            raw = fp.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            out_kol = tp / f"{item['id']}.v3.kol"

            t0 = time.perf_counter()
            run = compress_file(fp, out_kol, version=3, allow_zstd=False)
            enc_s = time.perf_counter() - t0
            arc_b = int(run.pack_stats["archive_bytes"])
            w_res = verify_wasm32(out_kol, sha)
            assert w_res.get("ok"), f"Wasm32 parity failed on {item['id']}: {w_res}"

            z_res = bench_zstd19(raw)
            dt = "<f8" if item["dtype"] == "f64" else "<i4"
            arr = np.frombuffer(raw, dtype=dt)
            if len(item["shape"]) == 2:
                mat = arr.reshape(item["shape"][0], item["shape"][1])
                cols = [np.ascontiguousarray(mat[:, c]) for c in range(item["shape"][1])]
            else:
                cols = [np.ascontiguousarray(arr)]
            p_res = bench_pcodec(cols)
            ref_b = int(exp017_by_id[item["id"]]["v05_c_min_bytes"])

            row = {
                "id": item["id"],
                "raw_bytes": len(raw),
                "kol_v3_bytes": arc_b,
                "exp017_frozen_bytes": ref_b,
                "delta_vs_exp017_bytes": arc_b - ref_b,
                "kol_encode_s": round(enc_s, 3),
                "kol_encode_kb_s": round((len(raw) / 1024.0) / max(enc_s, 1e-9), 2),
                "kol_native_decode_mb_s": round(float(run.pack_stats["decompress_mb_s"]), 2),
                "kol_wasm32_mb_s": w_res.get("wasm_mb_s"),
                "wasm32_ok": True,
                "zstd19_bytes": z_res["bytes"],
                "zstd19_encode_ms": z_res["encode_ms"],
                "pcodec_bytes": p_res["bytes"],
                "pcodec_encode_ms": p_res["encode_ms"],
                "pcodec_decode_mb_s": p_res["decode_mb_s"],
                "ratio_vs_raw": round(len(raw) / arc_b, 3),
                "ratio_vs_zstd19": round(z_res["bytes"] / arc_b, 3),
                "ratio_vs_pcodec": round(p_res["bytes"] / arc_b, 3),
                "encode_slowdown_vs_pcodec": round((enc_s * 1000.0) / max(p_res["encode_ms"], 1e-6), 1),
                "chosen_solvers": [s.get("solver") for s in run.chosen_solvers],
            }
            blind_rows.append(row)
            print(
                f"  [blind] {item['id']:28s} | {len(raw):>7,} B -> {arc_b:>7,} B (d17={arc_b-ref_b:+d}) "
                f"| enc={enc_s:6.2f}s ({row['kol_encode_kb_s']:6.1f} KB/s) | pco_enc={p_res['encode_ms']:6.2f}ms "
                f"| z19_enc={z_res['encode_ms']:6.1f}ms | dec={row['kol_native_decode_mb_s']:5.2f} MB/s",
                flush=True,
            )

        # Core third-party files (including 1.95 MB MIT-BIH 100)
        tp_specs = [
            ("openmeteo_boston_2025.csv", "table_csv"),
            ("usgs_earthquakes_week.csv", "table_csv"),
            ("noaa_buoy_41009.txt", "table_fw"),
            ("mitbih_record100.dat", "ecg_212"),
        ]
        tp_rows: list[dict[str, Any]] = []
        for fname, kind in tp_specs:
            fp = TP_DIR / fname
            if not fp.exists():
                continue
            raw = fp.read_bytes()
            sha = hashlib.sha256(raw).hexdigest()
            out_kol = tp / f"{fname}.v3.kol"
            t0 = time.perf_counter()
            run = compress_file(fp, out_kol, version=3, allow_zstd=False, enable_ppm4_fallback=False)
            enc_s = time.perf_counter() - t0
            arc_b = int(run.pack_stats["archive_bytes"])
            w_res = verify_wasm32(out_kol, sha)
            assert w_res.get("ok"), f"Wasm32 parity failed on {fname}: {w_res}"
            z_res = bench_zstd19(raw)
            row = {
                "file": fname,
                "kind": kind,
                "raw_bytes": len(raw),
                "kol_v3_cmin_bytes": arc_b,
                "ratio_vs_raw": round(len(raw) / arc_b, 3),
                "zstd19_bytes": z_res["bytes"],
                "ratio_vs_zstd19": round(z_res["bytes"] / arc_b, 3),
                "kol_encode_s": round(enc_s, 3),
                "kol_encode_kb_s": round((len(raw) / 1024.0) / max(enc_s, 1e-9), 2),
                "zstd19_encode_ms": z_res["encode_ms"],
                "kol_native_decode_mb_s": round(float(run.pack_stats["decompress_mb_s"]), 2),
                "kol_wasm32_mb_s": w_res.get("wasm_mb_s"),
                "wasm32_ok": True,
                "lift_mode": run.lift_mode,
                "num_channels": run.num_channels,
            }
            tp_rows.append(row)
            print(
                f"  [tp]    {fname:28s} | {len(raw):>9,} B -> {arc_b:>7,} B ({row['ratio_vs_zstd19']:.2f}x z19) "
                f"| enc={enc_s:6.2f}s ({row['kol_encode_kb_s']:6.1f} KB/s) | dec={row['kol_native_decode_mb_s']:5.2f} MB/s",
                flush=True,
            )

    return {"blind_heldout": blind_rows, "third_party_core": tp_rows}


def run_part_b_scale() -> dict[str, Any]:
    print("\n=== Part B: Multi-MB Real-World Scale (KolVec v4 & KolVM-CL v3 vs Pcodec / Parquet / zstd-19) ===", flush=True)
    if not (SCALE_DIR / "manifest.json").exists():
        raise FileNotFoundError("Run benchmarks/fetch_exp027_realworld_scale.py first.")
    manifest = json.loads((SCALE_DIR / "manifest.json").read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in manifest}

    numeric_rows: list[dict[str, Any]] = []
    ecg_rows: list[dict[str, Any]] = []
    table_rows: list[dict[str, Any]] = []

    with tempfile.TemporaryDirectory(prefix="kol_exp027_b_") as td:
        tp = Path(td)
        for item_id in (
            "era5_boston_26yr_6ch_f64",
            "pacific_marine_4yr_5ch_f64",
            "tokyo_aq_3yr_6ch_f64",
            "usgs_earthquakes_2025_4ch_f64",
        ):
            item = by_id.get(item_id)
            if not item:
                continue
            fp = SCALE_DIR / item["file"]
            raw = fp.read_bytes()
            sha = item["sha256"]
            nrows, ncols = item["shape"]
            mat = np.frombuffer(raw, dtype="<f8").reshape(nrows, ncols)
            cols = [np.ascontiguousarray(mat[:, c]) for c in range(ncols)]

            z_res = bench_zstd19(raw)
            p_res = bench_pcodec(cols)

            # Parquet v2 (zstd-19)
            pq_path = tp / f"{item_id}.parquet"
            pa_tbl = pa.Table.from_arrays([pa.array(c) for c in cols], names=[f"c{i}" for i in range(ncols)])
            t_pq0 = time.perf_counter()
            pq.write_table(pa_tbl, pq_path, compression="zstd", compression_level=19)
            pq_enc_ms = (time.perf_counter() - t_pq0) * 1000.0
            pq_bytes = pq_path.stat().st_size

            # KolVec v4 (columnar SIMD128, zero Zstd)
            kv_path = tp / f"{item_id}.v4.kol"
            t_kv0 = time.perf_counter()
            kv_meta = kolvec_pack_table(cols, kv_path, allow_zstd=False)
            kv_enc_s = time.perf_counter() - t_kv0
            kv_bytes = kv_path.stat().st_size
            # Verify native round-trip + O(1) slice on 1,000 rows near 80%
            dec_kv = tp / f"{item_id}.v4.dec"
            t_kd0 = time.perf_counter()
            decompress_file(kv_path, dec_kv)
            kv_dec_ms = (time.perf_counter() - t_kd0) * 1000.0
            assert dec_kv.read_bytes() == raw
            sl_start = min(max(0, int(nrows * 0.8)), max(0, nrows - 1000))
            sl_len = min(1000, nrows - sl_start)
            sl_tbl, sl_meta = read_kol_arrow(
                kv_path,
                columns=[0],
                row_start=sl_start,
                row_count=sl_len,
                col_names=[f"c{i}" for i in range(ncols)],
                float_cols=set(range(ncols)),
            )
            np.testing.assert_allclose(sl_tbl["c0"].to_numpy(), cols[0][sl_start : sl_start + sl_len], rtol=0, atol=0)
            w_kv = wasm_simd_bench(kv_path, sha)
            assert w_kv.get("ok"), f"Wasm32 parity failed on {item_id}.v4.kol: {w_kv}"

            # Also run scalar KolVM-CL v3 on <= 3 MB datasets (or all; check runtime!)
            v3_info: dict[str, Any] | None = None
            if len(raw) <= 3_500_000:
                v3_path = tp / f"{item_id}.v3.kol"
                t_v3 = time.perf_counter()
                v3_run = compress_file(fp, v3_path, version=3, allow_zstd=False, enable_ppm4_fallback=False)
                v3_enc_s = time.perf_counter() - t_v3
                v3_b = int(v3_run.pack_stats["archive_bytes"])
                w_v3 = verify_wasm32(v3_path, sha)
                assert w_v3.get("ok"), f"Wasm32 parity failed on {item_id}.v3.kol"
                v3_info = {
                    "bytes": v3_b,
                    "encode_s": round(v3_enc_s, 3),
                    "encode_kb_s": round((len(raw) / 1024.0) / max(v3_enc_s, 1e-9), 2),
                    "native_decode_mb_s": round(float(v3_run.pack_stats["decompress_mb_s"]), 2),
                    "wasm32_mb_s": w_v3.get("wasm_mb_s"),
                    "ratio_vs_pcodec": round(p_res["bytes"] / v3_b, 3),
                    "ratio_vs_zstd19": round(z_res["bytes"] / v3_b, 3),
                }

            mb = len(raw) / (1024.0 * 1024.0)
            row = {
                "id": item_id,
                "domain": item["domain"],
                "provenance": "real_third_party",
                "shape": [nrows, ncols],
                "raw_bytes": len(raw),
                "raw_mb": round(mb, 2),
                "sha256": sha,
                "kolvec_v4": {
                    "bytes": kv_bytes,
                    "ratio_vs_raw": round(len(raw) / kv_bytes, 3),
                    "encode_s": round(kv_enc_s, 3),
                    "encode_mb_s": round(mb / max(kv_enc_s, 1e-9), 2),
                    "native_e2e_mb_s": round(mb / max(kv_dec_ms / 1000.0, 1e-9), 2),
                    "wasm_pure_mb_s": w_kv["wasm_pure_mb_s"],
                    "wasm_e2e_mb_s": w_kv["wasm_e2e_mb_s"],
                    "o1_slice_1k_ms": sl_meta["elapsed_ms"],
                    "ratio_vs_pcodec": round(p_res["bytes"] / kv_bytes, 3),
                    "ratio_vs_parquet": round(pq_bytes / kv_bytes, 3),
                    "ratio_vs_zstd19": round(z_res["bytes"] / kv_bytes, 3),
                    "wasm32_ok": True,
                },
                "kolvm_cl_v3": v3_info,
                "pcodec": p_res,
                "parquet_zstd19": {"bytes": pq_bytes, "encode_ms": round(pq_enc_ms, 2)},
                "zstd19": z_res,
            }
            numeric_rows.append(row)
            v3_str = (
                f" | v3={v3_info['bytes']:,}B ({v3_info['ratio_vs_pcodec']:.2f}x pco, {v3_info['encode_s']:.1f}s)"
                if v3_info
                else ""
            )
            print(
                f"  [scale] {item_id:30s} | {mb:5.2f} MB | v4={kv_bytes:>9,} B "
                f"(enc={kv_enc_s:5.2f}s, {row['kolvec_v4']['ratio_vs_pcodec']:.2f}x pco, "
                f"{row['kolvec_v4']['ratio_vs_parquet']:.2f}x pq, wasm={w_kv['wasm_pure_mb_s']:.0f} MB/s, "
                f"slice={sl_meta['elapsed_ms']:.2f}ms){v3_str}",
                flush=True,
            )

        # Raw 6-year CSV (era5_boston_6yr_raw_csv)
        csv_item = by_id.get("era5_boston_6yr_raw_csv")
        if csv_item:
            fp = SCALE_DIR / csv_item["file"]
            raw = fp.read_bytes()
            sha = csv_item["sha256"]
            out_kol = tp / "era5_csv.v3.kol"
            t0 = time.perf_counter()
            run = compress_file(fp, out_kol, version=3, allow_zstd=False, enable_ppm4_fallback=False)
            enc_s = time.perf_counter() - t0
            arc_b = int(run.pack_stats["archive_bytes"])
            w_res = verify_wasm32(out_kol, sha)
            assert w_res.get("ok")
            z_res = bench_zstd19(raw)
            row = {
                "id": csv_item["id"],
                "raw_bytes": len(raw),
                "raw_mb": round(len(raw) / (1024.0 * 1024.0), 2),
                "kol_v3_cmin_bytes": arc_b,
                "ratio_vs_raw": round(len(raw) / arc_b, 3),
                "zstd19_bytes": z_res["bytes"],
                "ratio_vs_zstd19": round(z_res["bytes"] / arc_b, 3),
                "kol_encode_s": round(enc_s, 3),
                "kol_encode_kb_s": round((len(raw) / 1024.0) / max(enc_s, 1e-9), 2),
                "zstd19_encode_ms": z_res["encode_ms"],
                "kol_native_decode_mb_s": round(float(run.pack_stats["decompress_mb_s"]), 2),
                "kol_wasm32_mb_s": w_res.get("wasm_mb_s"),
                "wasm32_ok": True,
            }
            table_rows.append(row)
            print(
                f"  [csv]   {csv_item['id']:30s} | {row['raw_mb']:5.2f} MB -> {arc_b:>9,} B "
                f"({row['ratio_vs_zstd19']:.2f}x z19, enc={enc_s:.1f}s)",
                flush=True,
            )

        # Additional full 1.95 MB PhysioNet MIT-BIH ECG records (101, 103)
        for item_id in ("mitbih_record101_dat", "mitbih_record103_dat"):
            item = by_id.get(item_id)
            if not item:
                continue
            fp = SCALE_DIR / item["file"]
            raw = fp.read_bytes()
            sha = item["sha256"]
            out_kol = tp / f"{item_id}.v3.kol"
            t0 = time.perf_counter()
            run = compress_file(fp, out_kol, version=3, allow_zstd=False, enable_ppm4_fallback=False)
            enc_s = time.perf_counter() - t0
            arc_b = int(run.pack_stats["archive_bytes"])
            w_res = verify_wasm32(out_kol, sha)
            assert w_res.get("ok")
            z_res = bench_zstd19(raw)
            # Also Pcodec on unpacked 2x i16 ECG leads
            s0, s1 = decode_mitbih_212(raw)
            p_res = bench_pcodec([s0, s1])
            row = {
                "id": item_id,
                "raw_bytes": len(raw),
                "kol_v3_cmin_bytes": arc_b,
                "ratio_vs_raw": round(len(raw) / arc_b, 3),
                "zstd19_bytes": z_res["bytes"],
                "pcodec_i16_unpacked_bytes": p_res["bytes"],
                "ratio_vs_zstd19": round(z_res["bytes"] / arc_b, 3),
                "ratio_vs_pcodec": round(p_res["bytes"] / arc_b, 3),
                "kol_encode_s": round(enc_s, 3),
                "kol_encode_kb_s": round((len(raw) / 1024.0) / max(enc_s, 1e-9), 2),
                "kol_native_decode_mb_s": round(float(run.pack_stats["decompress_mb_s"]), 2),
                "kol_wasm32_mb_s": w_res.get("wasm_mb_s"),
                "wasm32_ok": True,
                "chosen_solvers": [s.get("solver") for s in run.chosen_solvers],
            }
            ecg_rows.append(row)
            print(
                f"  [ecg]   {item_id:30s} | {len(raw):>9,} B -> {arc_b:>7,} B "
                f"({row['ratio_vs_zstd19']:.2f}x z19, {row['ratio_vs_pcodec']:.2f}x pco, enc={enc_s:.1f}s)",
                flush=True,
            )

    return {"numeric_f64": numeric_rows, "tables": table_rows, "ecg_records": ecg_rows}


def run_part_c_stitch() -> list[dict[str, Any]]:
    print("\n=== Part C1: Stitch CALL/RET on Real-World Structured Text ===", flush=True)
    manifest = json.loads((SCALE_DIR / "manifest.json").read_text(encoding="utf-8"))
    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="kol_exp027_st_") as td:
        tp = Path(td)
        for item in manifest:
            if item["category"] != "real_text":
                continue
            fp = SCALE_DIR / item["file"]
            raw = fp.read_bytes()
            sha = item["sha256"]
            z_res = bench_zstd19(raw)
            t_br = time.perf_counter()
            br11 = len(brotli.compress(raw, quality=11))
            br_ms = (time.perf_counter() - t_br) * 1000.0
            xz9 = len(lzma.compress(raw, preset=9))

            t_st = time.perf_counter()
            try:
                cand = synthesize_executable_grammar(raw)
                st_err = None
            except Exception as e:
                cand = None
                st_err = str(e)[:200]
            st_s = time.perf_counter() - t_st

            rec: dict[str, Any] = {
                "id": item["id"],
                "domain": item["domain"],
                "provenance": "real_third_party",
                "raw_bytes": len(raw),
                "zstd19_bytes": z_res["bytes"],
                "brotli11_bytes": br11,
                "xz9_bytes": xz9,
                "zstd19_encode_ms": z_res["encode_ms"],
                "brotli11_encode_ms": round(br_ms, 2),
                "stitch_encode_s": round(st_s, 3),
                "stitch_matched": cand is not None,
                "stitch_error": st_err,
            }
            if cand is not None:
                kol_f = tp / f"{item['id']}.stitch.kol"
                kol_f.write_bytes(cand.archive_bytes_raw)
                dec_f = tp / f"{item['id']}.dec"
                t_d = time.perf_counter()
                decompress_file(kol_f, dec_f)
                dec_ms = (time.perf_counter() - t_d) * 1000.0
                assert dec_f.read_bytes() == raw, f"Stitch round-trip mismatch on {item['id']}"
                w_res = verify_wasm32(kol_f, sha)
                assert w_res.get("ok"), f"Stitch Wasm32 parity failed on {item['id']}: {w_res}"
                sb = len(cand.archive_bytes_raw)
                rec.update({
                    "stitch_bytes": sb,
                    "prog_bytes": int(cand.prog_bytes),
                    "residual_bytes": int(cand.residual_bytes),
                    "num_templates": int(cand.num_templates),
                    "num_subroutines": int(cand.num_subroutines),
                    "num_typed_slots": int(cand.num_typed_slots),
                    "ratio_vs_raw": round(len(raw) / sb, 3),
                    "ratio_vs_zstd19": round(z_res["bytes"] / sb, 3),
                    "ratio_vs_brotli11": round(br11 / sb, 3),
                    "ratio_vs_xz9": round(xz9 / sb, 3),
                    "decode_ms": round(dec_ms, 3),
                    "wasm32_ok": True,
                })
                print(
                    f"  [stitch] {item['id']:30s} | {len(raw):>8,} B -> {sb:>7,} B "
                    f"(vs z19={rec['ratio_vs_zstd19']:.3f}x, br11={rec['ratio_vs_brotli11']:.3f}x, "
                    f"enc={st_s:.2f}s, tpl={cand.num_templates}, subs={cand.num_subroutines})",
                    flush=True,
                )
            else:
                print(
                    f"  [stitch] {item['id']:30s} | {len(raw):>8,} B -> NO MATCH "
                    f"(enc={st_s:.2f}s, err={st_err})",
                    flush=True,
                )
            rows.append(rec)
    return rows


def run_part_c_bbans() -> list[dict[str, Any]]:
    print("\n=== Part C2: BB-ANS (0x0D) on Real-World Signals ===", flush=True)
    cases: list[tuple[str, str, np.ndarray, str]] = []
    # MIT-BIH 100 ECG ch0 (4,096 samples = 16 KiB i32)
    s0, _ = decode_mitbih_212((TP_DIR / "mitbih_record100.dat").read_bytes())
    cases.append(("mitbih100_ch0_4k", "MIT-BIH 100 ECG lead 0 (4,096 i32)", s0[:4096].astype("<i4"), "var16"))
    cases.append(("mitbih100_ch0_4k_sp", "MIT-BIH 100 ECG lead 0 (4,096 i32)", s0[:4096].astype("<i4"), "spline16"))
    # NOAA SF Tides (4,096 samples, scaled x1000 mm -> exact integer i32)
    noaa_f = np.frombuffer((BLIND_DIR / "02_noaa_sf_tidal_water_level_f64.bin").read_bytes(), dtype="<f8")
    cases.append(("noaa_sf_tides_4k_mm", "NOAA SF 6-min tide mm (4,096 i32)", np.round(noaa_f[:4096] * 1000).astype("<i4"), "var16"))
    cases.append(("noaa_sf_tides_4k_sp", "NOAA SF 6-min tide mm (4,096 i32)", np.round(noaa_f[:4096] * 1000).astype("<i4"), "spline16"))
    # Open-Meteo Boston temp (4,096 samples x10)
    bos_p = SCALE_DIR / "era5_boston_26yr_6ch_f64.bin"
    if bos_p.exists():
        bos = np.frombuffer(bos_p.read_bytes(), dtype="<f8").reshape(-1, 6)
        cases.append(("era5_boston_temp_4k", "ERA5 Boston hourly temp*10 (4,096 i32)", np.round(bos[-4096:, 0] * 10).astype("<i4"), "var16"))
        cases.append(("era5_boston_press_4k", "ERA5 Boston hourly press*10 (4,096 i32)", np.round(bos[-4096:, 3] * 10).astype("<i4"), "var16"))
        cases.append(("era5_boston_temp_4k_sp", "ERA5 Boston hourly temp*10 (4,096 i32)", np.round(bos[-4096:, 0] * 10).astype("<i4"), "spline16"))

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="kol_exp027_bb_") as td:
        tp = Path(td)
        for cid, dom, arr, model_name in cases:
            raw = arr.astype("<i4").tobytes()
            sha = hashlib.sha256(raw).hexdigest()
            z_res = bench_zstd19(raw)
            p_res = bench_pcodec([arr.astype("<i4")])
            t0 = time.perf_counter()
            res = None
            failed_scales: list[int] = []
            for ps in (2, 4, 8, 16, 32):
                try:
                    cand_r = compress_bbans_variational(raw, elem_width=4, model=model_name, post_scales=(ps,))  # type: ignore[arg-type]
                    if res is None or cand_r.bbans_bytes < res.bbans_bytes:
                        res = cand_r
                except Exception:
                    failed_scales.append(ps)
            enc_s = time.perf_counter() - t0
            if res is None:
                rows.append({
                    "id": cid, "domain": dom, "model": model_name, "provenance": "real_third_party",
                    "raw_bytes": len(raw), "encode_s": round(enc_s, 3), "failed_post_scales": failed_scales,
                    "ok": False, "zstd19_bytes": z_res["bytes"], "pcodec_bytes": p_res["bytes"],
                })
                print(f"  [bbans]  {cid:22s} ({model_name:8s}) | FAILED all scales {failed_scales}", flush=True)
                continue
            assert res.sha256 == sha
            kol_f = tp / f"{cid}.bbans.kol"
            kol_f.write_bytes(res.archive_bytes)
            w_res = verify_wasm32(kol_f, sha)
            assert w_res.get("ok"), f"BB-ANS Wasm32 parity failed on {cid}: {w_res}"
            row = {
                "id": cid,
                "domain": dom,
                "model": model_name,
                "provenance": "real_third_party",
                "raw_bytes": len(raw),
                "bbans_bytes": int(res.bbans_bytes),
                "two_part_bytes": int(res.two_part_bytes),
                "net_bitback_saved_bytes": int(res.bitback_saved_bytes),
                "net_bitback_saved_pct": round(100.0 * int(res.bitback_saved_bytes) / max(1, int(res.two_part_bytes)), 2),
                "post_scale": int(res.post_scale),
                "failed_post_scales": failed_scales,
                "encode_s": round(enc_s, 3),
                "zstd19_bytes": z_res["bytes"],
                "pcodec_bytes": p_res["bytes"],
                "ratio_vs_zstd19": round(z_res["bytes"] / int(res.bbans_bytes), 3),
                "ratio_vs_pcodec": round(p_res["bytes"] / int(res.bbans_bytes), 3),
                "wasm32_ok": True,
                "ok": True,
            }
            rows.append(row)
            print(
                f"  [bbans]  {cid:22s} ({model_name:8s}) | bb={row['bbans_bytes']:>6,} vs 2p={row['two_part_bytes']:>6,} "
                f"(net={row['net_bitback_saved_bytes']:+4d} B) | z19={z_res['bytes']:>6,} pco={p_res['bytes']:>6,} "
                f"| enc={enc_s:.2f}s",
                flush=True,
            )
    return rows


def run_part_c_cond_delta() -> list[dict[str, Any]]:
    print("\n=== Part C3: Conditional Delta K(y|x) (0x04) on Real-World Paired Signals ===", flush=True)
    pairs: list[tuple[str, str, bytes, bytes, int]] = []
    # 1. MIT-BIH 100 lead0 -> lead1 (32,768 i16 = 64 KiB)
    s0, s1 = decode_mitbih_212((TP_DIR / "mitbih_record100.dat").read_bytes())
    pairs.append(("mitbih100_lead0_to_lead1", "MIT-BIH 100 ECG lead 0 -> lead 1 (32k i16)", s0[:32768].tobytes(), s1[:32768].tobytes(), 2))
    # 2. Kraken XBT/USD open -> close (721 i32 scaled x10)
    kr = np.frombuffer((BLIND_DIR / "03_kraken_xbtusd_ohlc_4ch_f64.bin").read_bytes(), dtype="<f8").reshape(-1, 4)
    pairs.append((
        "kraken_open_to_close",
        "Kraken XBT/USD 5m open -> close *10 (721 i32)",
        np.round(kr[:, 0] * 10).astype("<i4").tobytes(),
        np.round(kr[:, 3] * 10).astype("<i4").tobytes(),
        4,
    ))
    # 3. ERA5 Boston -> NYC 2024-2025 hourly temp & pressure (i32 *10)
    bos_p = SCALE_DIR / "era5_boston_26yr_6ch_f64.bin"
    nyc_p = SCALE_DIR / "era5_nyc_2yr_6ch_f64.bin"
    if bos_p.exists() and nyc_p.exists():
        bos = np.frombuffer(bos_p.read_bytes(), dtype="<f8").reshape(-1, 6)
        nyc = np.frombuffer(nyc_p.read_bytes(), dtype="<f8").reshape(-1, 6)
        n = min(len(nyc), len(bos), 17544)
        bos_tail = bos[-n:]
        nyc_tail = nyc[-n:]
        pairs.append((
            "era5_bos_to_nyc_temp",
            f"ERA5 2024-25 Boston -> NYC temp*10 ({n} i32)",
            np.round(bos_tail[:, 0] * 10).astype("<i4").tobytes(),
            np.round(nyc_tail[:, 0] * 10).astype("<i4").tobytes(),
            4,
        ))
        pairs.append((
            "era5_bos_to_nyc_press",
            f"ERA5 2024-25 Boston -> NYC press*10 ({n} i32)",
            np.round(bos_tail[:, 3] * 10).astype("<i4").tobytes(),
            np.round(nyc_tail[:, 3] * 10).astype("<i4").tobytes(),
            4,
        ))
        # Also Boston 2024 -> 2025 temp (8,760 i32)
        pairs.append((
            "era5_bos_2024_to_2025_temp",
            "ERA5 Boston 2024 -> 2025 temp*10 (8,760 i32)",
            np.round(bos[-17520:-8760, 0] * 10).astype("<i4").tobytes(),
            np.round(bos[-8760:, 0] * 10).astype("<i4").tobytes(),
            4,
        ))
    # 4. Pacific Marine wave_height -> swell_wave_height (i32 *100)
    mar_p = SCALE_DIR / "pacific_marine_4yr_5ch_f64.bin"
    if mar_p.exists():
        mar = np.frombuffer(mar_p.read_bytes(), dtype="<f8").reshape(-1, 5)
        n = min(len(mar), 32768)
        pairs.append((
            "pacific_wave_to_swell",
            f"Pacific Marine wave -> swell height*100 ({n} i32)",
            np.round(mar[:n, 0] * 100).astype("<i4").tobytes(),
            np.round(mar[:n, 2] * 100).astype("<i4").tobytes(),
            4,
        ))

    rows: list[dict[str, Any]] = []
    with tempfile.TemporaryDirectory(prefix="kol_exp027_cd_") as td:
        tp = Path(td)
        for pid, dom, xb, yb, ew in pairs:
            xf = tp / f"{pid}.x"
            kf = tp / f"{pid}.v5.kol"
            df = tp / f"{pid}.dec"
            xf.write_bytes(xb)
            t0 = time.perf_counter()
            res = synthesize_conditional_delta(yb, xb, elem_width=ew, allow_zstd=False)
            enc_s = time.perf_counter() - t0
            kf.write_bytes(res.archive_bytes)
            t_d = time.perf_counter()
            decompress_file(kf, df, base_path=xf)
            dec_ms = (time.perf_counter() - t_d) * 1000.0
            assert df.read_bytes() == yb

            z19 = len(zstd.ZstdCompressor(level=19).compress(yb))
            zdict = zstd.ZstdCompressionDict(xb, dict_type=zstd.DICT_TYPE_RAWCONTENT)
            z_patch = len(zstd.ZstdCompressor(level=19, dict_data=zdict).compress(yb))
            bdiff = ((np.frombuffer(yb, dtype=np.uint8).astype(np.int16) - np.frombuffer(xb, dtype=np.uint8).astype(np.int16)) & 0xFF).astype(np.uint8).tobytes()
            bsdiff_px = len(zstd.ZstdCompressor(level=19).compress(bdiff))
            kb = int(res.delta_kol_bytes)
            row = {
                "id": pid,
                "domain": dom,
                "provenance": "real_third_party",
                "raw_bytes": len(yb),
                "elem_width": ew,
                "kol_delta_bytes": kb,
                "chosen_model": res.law_name,
                "codec": res.codec,
                "encode_s": round(enc_s, 3),
                "decode_ms": round(dec_ms, 3),
                "zstd19_bytes": z19,
                "zstd19_patch_from_bytes": z_patch,
                "bsdiff_proxy_bytes": bsdiff_px,
                "ratio_vs_zstd_patch": round(z_patch / kb, 3),
                "ratio_vs_best_ext": round(min(z19, z_patch, bsdiff_px) / kb, 3),
                "native_sha256_ok": True,
            }
            rows.append(row)
            print(
                f"  [cdelta] {pid:26s} | {len(yb):>7,} -> {kb:>6,} B ({res.law_name:14s}) "
                f"| z_patch={z_patch:>6,} ({row['ratio_vs_zstd_patch']:.2f}x) | best_ext={min(z19,z_patch,bsdiff_px):>6,} "
                f"({row['ratio_vs_best_ext']:.2f}x) | enc={enc_s:.2f}s",
                flush=True,
            )
    return rows


def _eval_family_on_channel(
    ch_bytes: bytes, w: int, prior_arrays: list[np.ndarray], prior_bytes: list[bytes], fam_id: int, halt_bytes: int
) -> tuple[bool, int]:
    dt = {1: np.uint8, 2: "<i2", 4: "<i4", 8: "<i8"}[w]
    arr = np.frombuffer(ch_bytes, dtype=dt)
    p_widths = [int(pa.dtype.itemsize) for pa in prior_arrays]
    cands: list[ClCandidate] = []
    try:
        if fam_id == 0:
            bc = emit_cl_delta(1, w, vol_mode="rice")
            cands.append(_score_cl(ch_bytes, ClCandidate("d1", "d1", w, bc), allow_zstd=False))
        elif fam_id == 1:
            coeffs = _fit_lpc_q12_py(arr, 2, diff_mode=False, robust=False)
            if coeffs:
                bc = emit_cl_lpc_ar(coeffs, w, vol_mode="rice")
                cands.append(_score_cl(ch_bytes, ClCandidate("ar2", "ar2", w, bc), allow_zstd=False))
        elif fam_id == 2:
            coeffs = _fit_lpc_q12_py(arr, 4, diff_mode=False, robust=True)
            if coeffs:
                bc = emit_cl_lpc_ar(coeffs, w, vol_mode="buckets")
                cands.append(_score_cl(ch_bytes, ClCandidate("ar4", "ar4", w, bc), allow_zstd=False))
        elif fam_id in (3, 4, 6):
            cands.extend(_try_seasonal_zero_gate_and_nonlinear(ch_bytes, arr, w, prior_arrays, prior_bytes, p_widths, False))
        elif fam_id in (5, 7):
            cands.extend(_try_cross_channel_var_and_motif(ch_bytes, arr, w, prior_arrays, prior_bytes, p_widths, False))
        elif fam_id in (8, 9):
            cands.extend(_try_bijective_and_transcendental_f64(ch_bytes, False))
        elif fam_id == 10:
            cands.extend(_try_online_bayesian_switcher(ch_bytes, arr, w, prior_bytes, False))
        elif fam_id == 11:
            sc_list = solve_sygus_channel(
                ch_bytes, arr, elem_width=w, prior_arrays=prior_arrays, prior_bytes=prior_bytes,
                allow_v2=True, allow_zstd=False, time_budget_ms=40.0,
            )
            valid_sc = [sc for sc in sc_list if sc.eval_stats and sc.eval_stats.get("ok")]
            return (True, int(min(sc.total_bytes for sc in valid_sc))) if valid_sc else (False, halt_bytes + 64)
    except Exception:
        return False, halt_bytes + 64
    valid = [c for c in cands if c.eval_stats and c.eval_stats.get("ok")]
    if not valid:
        return False, halt_bytes + 64
    return True, int(min(c.total_bytes for c in valid))


def run_part_c_router() -> dict[str, Any]:
    print("\n=== Part C4: EXP-018 Frozen 29.8K-Param Policy Router (Zero-Shot on Real Channels) ===", flush=True)
    pol = get_frozen_rlvr_policy(DEFAULT_WEIGHTS_PATH)
    assert pol is not None, f"Missing policy weights at {DEFAULT_WEIGHTS_PATH}"

    # Collect genuine real-world channels (capped to first 2,048 elements for fast exhaustive 12-family oracle)
    channels: list[tuple[str, bytes, int, list[np.ndarray], list[bytes]]] = []
    manifest = json.loads((BLIND_DIR / "manifest.json").read_text(encoding="utf-8"))
    for item in manifest:
        raw = (BLIND_DIR / item["file"]).read_bytes()
        w = 8 if item["dtype"] == "f64" else 4
        dt = "<f8" if w == 8 else "<i4"
        arr = np.frombuffer(raw, dtype=dt)
        if len(item["shape"]) == 2:
            mat = arr.reshape(item["shape"][0], item["shape"][1])
            p_arrs: list[np.ndarray] = []
            p_bytes: list[bytes] = []
            for c in range(item["shape"][1]):
                col = np.ascontiguousarray(mat[: min(2048, len(mat)), c])
                col_int = col.view("<i8") if w == 8 else col
                channels.append((f"{item['id']}:c{c}", col.tobytes(), w, list(p_arrs), list(p_bytes)))
                p_arrs.append(col_int)
                p_bytes.append(col.tobytes())
        else:
            col = np.ascontiguousarray(arr[: min(2048, len(arr))])
            channels.append((f"{item['id']}:c0", col.tobytes(), w, [], []))

    # Add MIT-BIH 100 & 101 2-ch ECG + Open-Meteo Boston lifted channels
    s0, s1 = decode_mitbih_212((TP_DIR / "mitbih_record100.dat").read_bytes())
    channels.append(("mitbih100:c0", s0[:2048].tobytes(), 2, [], []))
    channels.append(("mitbih100:c1", s1[:2048].tobytes(), 2, [s0[:2048]], [s0[:2048].tobytes()]))
    om_raw = (TP_DIR / "openmeteo_boston_2025.csv").read_bytes()
    om_lift = try_lift_general_table(om_raw)
    if om_lift:
        p_arrs, p_bytes = [], []
        for idx, ch in enumerate(om_lift.channels):
            if ch.elem_width in (2, 4, 8):
                dt = {2: "<i2", 4: "<i4", 8: "<i8"}[ch.elem_width]
                arr = np.frombuffer(ch.data, dtype=dt)[:2048]
                channels.append((f"openmeteo_boston:c{idx}", arr.tobytes(), ch.elem_width, list(p_arrs), list(p_bytes)))
                p_arrs.append(arr)
                p_bytes.append(arr.tobytes())

    oracle_rows: list[dict[str, Any]] = []
    for cid, ch_b, w, p_arrs, p_bytes in channels:
        feats = extract_microscope_features(ch_b, w, prior_arrays=p_arrs)
        st_h = eval_channel_bytes(ch_b, w, bytes([Op.HALT]), allow_zstd=False)
        halt_b = int(st_h.get("total_bytes", len(ch_b) + 64))
        fam_scores: dict[int, tuple[bool, int]] = {}
        for fid in range(N_FAMILIES):
            fam_scores[fid] = _eval_family_on_channel(ch_b, w, p_arrs, p_bytes, fid, halt_b)
        best_b = min(b for _, b in fam_scores.values())
        oracle_fams = [fid for fid, (ok, b) in fam_scores.items() if ok and b == best_b]
        oracle_rows.append({
            "id": cid, "elem_width": w, "raw_bytes": len(ch_b), "halt_bytes": halt_b,
            "feats": feats, "fam_scores": fam_scores, "oracle_bytes": best_b, "oracle_fams": oracle_fams,
        })

    def score_mode(use_lora: bool) -> dict[str, Any]:
        top1 = top3 = valid1 = 0
        overheads_top1: list[float] = []
        overheads_top3: list[float] = []
        t0 = time.perf_counter()
        for r in oracle_rows:
            props = pol.propose_top_k(r["feats"], k=3, use_lora=use_lora)
            fids = [PROGRAM_FAMILIES.index(p[0]) for p in props]
            ok1, b1 = r["fam_scores"][fids[0]]
            b3 = min(r["fam_scores"][f][1] for f in fids)
            if ok1:
                valid1 += 1
            if fids[0] in r["oracle_fams"]:
                top1 += 1
            if any(f in r["oracle_fams"] for f in fids):
                top3 += 1
            overheads_top1.append(100.0 * (b1 - r["oracle_bytes"]) / max(1, r["oracle_bytes"]))
            overheads_top3.append(100.0 * (b3 - r["oracle_bytes"]) / max(1, r["oracle_bytes"]))
        ms_per_ch = ((time.perf_counter() - t0) * 1000.0) / max(1, len(oracle_rows))
        n = len(oracle_rows)
        return {
            "num_channels": n,
            "top1_exact_hits": top1,
            "top1_exact_pct": round(100.0 * top1 / max(1, n), 1),
            "top3_exact_hits": top3,
            "top3_exact_pct": round(100.0 * top3 / max(1, n), 1),
            "top1_rust_valid_pct": round(100.0 * valid1 / max(1, n), 1),
            "median_top1_overhead_vs_oracle_pct": round(float(np.median(overheads_top1)), 2),
            "median_top3_overhead_vs_oracle_pct": round(float(np.median(overheads_top3)), 2),
            "mean_top3_overhead_vs_oracle_pct": round(float(np.mean(overheads_top3)), 2),
            "infer_ms_per_ch": round(ms_per_ch, 3),
        }

    sft_res = score_mode(use_lora=False)
    lora_res = score_mode(use_lora=True)
    print(
        f"  [router] n={lora_res['num_channels']} real ch | SFT top1={sft_res['top1_exact_pct']}% top3={sft_res['top3_exact_pct']}% "
        f"(med top3 overhead={sft_res['median_top3_overhead_vs_oracle_pct']}%) | "
        f"RLVR-LoRA top1={lora_res['top1_exact_pct']}% top3={lora_res['top3_exact_pct']}% "
        f"(med top3 overhead={lora_res['median_top3_overhead_vs_oracle_pct']}%, {lora_res['infer_ms_per_ch']} ms/ch)",
        flush=True,
    )
    return {
        "weights_path": str(DEFAULT_WEIGHTS_PATH.relative_to(ROOT)).replace("\\", "/"),
        "note": "Zero-shot evaluation of frozen synthetic-trained router on real-world lifted channels (first 2,048 elems/ch).",
        "sft_base_no_lora": sft_res,
        "rlvr_lora": lora_res,
    }


def _backfill_part_b_wasm_pure(part_b: dict[str, Any]) -> None:
    manifest = json.loads((SCALE_DIR / "manifest.json").read_text(encoding="utf-8"))
    by_id = {m["id"]: m for m in manifest}
    with tempfile.TemporaryDirectory(prefix="kol_exp027_bw_") as td:
        tp = Path(td)
        for row in part_b.get("numeric_f64", []):
            kv = row.get("kolvec_v4", {})
            if kv.get("wasm_pure_mb_s", 0) > 0:
                continue
            item = by_id[row["id"]]
            raw = (SCALE_DIR / item["file"]).read_bytes()
            nrows, ncols = item["shape"]
            mat = np.frombuffer(raw, dtype="<f8").reshape(nrows, ncols)
            cols = [np.ascontiguousarray(mat[:, c]) for c in range(ncols)]
            kp = tp / f"{row['id']}.v4.kol"
            kolvec_pack_table(cols, kp, allow_zstd=False)
            w = wasm_simd_bench(kp, item["sha256"])
            assert w.get("ok"), f"Wasm32 parity failed on {row['id']}: {w}"
            kv["wasm_pure_mb_s"] = w["wasm_pure_mb_s"]
            kv["wasm_e2e_mb_s"] = w["wasm_e2e_mb_s"]
            print(f"  [wasm-backfill] {row['id']:30s} | pure={w['wasm_pure_mb_s']} MB/s e2e={w['wasm_e2e_mb_s']} MB/s", flush=True)


def main() -> None:
    resume = "--resume" in sys.argv[1:]
    t_all = time.perf_counter()
    git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if resume and OUT_JSON.exists():
        payload = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        payload["git_sha"] = git_sha
    else:
        payload = {
            "experiment_id": "EXP-027",
            "title": "Encoder Wall-Clock Cost, Multi-MB Real-World Scale & Real-World Archive v5 Extension Evaluation",
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "git_sha": git_sha,
            "part_a_encoder_timing": {},
            "part_b_realworld_scale": {},
            "part_c_realworld_extensions": {},
        }

    def flush_json() -> None:
        payload["timestamp_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        payload["total_benchmark_wall_s"] = round(time.perf_counter() - t_all, 2)
        OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if not payload.get("part_a_encoder_timing"):
        payload["part_a_encoder_timing"] = run_part_a_timing()
        flush_json()
    if not payload.get("part_b_realworld_scale"):
        payload["part_b_realworld_scale"] = run_part_b_scale()
        flush_json()
    else:
        _backfill_part_b_wasm_pure(payload["part_b_realworld_scale"])
        flush_json()
    ext = payload.setdefault("part_c_realworld_extensions", {})
    if not ext.get("stitch_real_text"):
        ext["stitch_real_text"] = run_part_c_stitch()
        flush_json()
    if not ext.get("bbans_real_signals"):
        ext["bbans_real_signals"] = run_part_c_bbans()
        flush_json()
    if not ext.get("conditional_delta_real_pairs"):
        ext["conditional_delta_real_pairs"] = run_part_c_cond_delta()
        flush_json()
    if not ext.get("rlvr_router_zero_shot_real"):
        ext["rlvr_router_zero_shot_real"] = run_part_c_router()
        flush_json()
    print(f"\nSaved -> {OUT_JSON} (total {payload['total_benchmark_wall_s']}s)", flush=True)


if __name__ == "__main__":
    main()
