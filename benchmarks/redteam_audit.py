"""Exhaustive Red-Team Breakage, Security PoC, and Strong Domain Baseline Audit (EXP-006).

Empirically reproduces every discovered failure mode, code bug, security panic,
real-world data format crash, and strong-domain-baseline comparison (Columnar Delta + zstd,
Byte-Shuffle + zstd, AR/LPC + zstd) to ground `failed.md` in 100% verified measurements.
"""

from __future__ import annotations

import hashlib
import io
import json
import math
import struct
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from generate_corpus import DATA_DIR, generate_corpus
from kol.asm import Op, emit_poly_i32, encode_u64
from kol.bridge import eval_channel_bytes, find_kol_cli
from kol.compressor import compress_file_classical
from kol.disasm import disassemble_kolvm
from kol.kollang import KolCompileError, compile_kollang
from kol.lifter import detect_best_i32_stride, try_lift_ascii_csv
from kol.microscope import inspect_file
from kol.polisher import polish_kollang_theta
from kol.solvers import _fft_dominant_harmonic, solve_i32_channel_classical

ZSTD19 = zstd.ZstdCompressor(level=19)


def _zstd_len(b: bytes) -> int:
    return len(ZSTD19.compress(b))


def _byte_shuffle(b: bytes, width: int = 4) -> bytes:
    if len(b) % width != 0:
        return b
    arr = np.frombuffer(b, dtype=np.uint8).reshape(-1, width)
    return np.ascontiguousarray(arr.T).tobytes()


def _delta_i32(arr: np.ndarray, order: int = 1) -> bytes:
    x = arr.astype(np.int32)
    for _ in range(order):
        if x.size == 0:
            break
        first = x[:1]
        diffs = (x[1:].astype(np.int64) - x[:-1].astype(np.int64)).astype(np.int32)
        x = np.concatenate([first, diffs])
    return x.astype("<i4").tobytes()


def _columnar_delta_zstd(raw: bytes, cols: int, order: int, shuffle: bool = False) -> int:
    """Measure a trivial ~10-line columnar deinterleave + integer delta + zstd-19 baseline (+8 B metadata)."""
    arr = np.frombuffer(raw, dtype="<i4").reshape(-1, cols)
    parts = []
    for c in range(cols):
        d = _delta_i32(arr[:, c], order=order)
        if shuffle:
            d = _byte_shuffle(d, 4)
        parts.append(d)
    payload = b"".join(parts)
    return _zstd_len(payload) + 8


def _lpc_ar4_zstd(arr: np.ndarray) -> int:
    """Measure a classic order-4 integer LPC / AR predictor + byte-shuffle + zstd-19 (+40 B header)."""
    f = arr.astype(np.float64)
    n = f.size
    if n < 16:
        return _zstd_len(arr.tobytes())
    # Fit 4-tap AR on first 4096 samples via least squares
    m = min(n, 4096)
    X = np.column_stack([f[3 : m - 1], f[2 : m - 2], f[1 : m - 3], f[0 : m - 4]])
    y = f[4:m]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    # Quantize to Q12 fixed-point integers for deterministic bit-exact reconstruction
    q = np.round(coef * 4096.0).astype(np.int64)
    x64 = arr.astype(np.int64)
    pred = np.zeros(n, dtype=np.int64)
    pred[:4] = x64[:4]
    pred[4:] = (q[0] * x64[3:-1] + q[1] * x64[2:-2] + q[2] * x64[1:-3] + q[3] * x64[:-4]) >> 12
    res = (x64 - pred).astype(np.int32)
    return _zstd_len(_byte_shuffle(res.astype("<i4").tobytes(), 4)) + 40


def _parquet_zstd_bytes(cols: list[np.ndarray]) -> int:
    """Measure real Apache Parquet v2 (DELTA_BINARY_PACKED + ZSTD-19) file size in bytes."""
    table = pa.table({f"c{i}": pa.array(c) for i, c in enumerate(cols)})
    buf = io.BytesIO()
    pq.write_table(
        table,
        buf,
        compression="zstd",
        compression_level=19,
        data_page_version="2.0",
        use_dictionary=False,
    )
    return buf.tell()


def part_a_strong_domain_baselines() -> list[dict]:
    """Benchmark our own 12-file corpus against strong domain baselines omitted from EXP-001/003."""
    manifest = generate_corpus()
    exp3_path = REPO_ROOT / "evidence" / "runs" / "EXP-003_phase2_csv_kollang_ablationD.json"
    exp3 = {d["filename"]: d for d in json.loads(exp3_path.read_text(encoding="utf-8"))["datasets"]}

    rows = []
    for item in manifest:
        fname = item["filename"]
        raw = (DATA_DIR / fname).read_bytes()
        z_raw = _zstd_len(raw)
        kol_b = exp3[fname]["kol_phase2_classical"]["archive_bytes"]

        entry: dict = {
            "filename": fname,
            "raw_bytes": len(raw),
            "zstd19_raw_bytes": z_raw,
            "kol_p2_bytes": kol_b,
        }

        csv_cols = try_lift_ascii_csv(raw)
        if csv_cols is not None:
            # Columnar CSV lift + Delta1/Delta2/LPC + zstd-19 & Parquet v2 (plus header bytes)
            hdr_len = raw.find(b"\n") + 1
            col_d1 = b"".join(_byte_shuffle(_delta_i32(c, 1), 4) for c in csv_cols)
            col_d2 = b"".join(_byte_shuffle(_delta_i32(c, 2), 4) for c in csv_cols)
            col_lpc = sum(_lpc_ar4_zstd(c) for c in csv_cols)
            entry["byte_shuffle4_zstd"] = _zstd_len(_byte_shuffle(raw, 4))
            entry["col_delta1_shuffle_zstd"] = _zstd_len(col_d1) + hdr_len + 16
            entry["col_delta2_shuffle_zstd"] = _zstd_len(col_d2) + hdr_len + 16
            entry["col_lpc4_shuffle_zstd"] = col_lpc + hdr_len + 16
            entry["parquet_v2_zstd19"] = _parquet_zstd_bytes(csv_cols)
        elif len(raw) % 4 == 0 and not fname.endswith(".txt"):
            stride = detect_best_i32_stride(raw)
            mat = np.frombuffer(raw, dtype="<i4").reshape(-1, stride)
            cols = [np.ascontiguousarray(mat[:, c], dtype="<i4") for c in range(stride)]
            entry["detected_stride"] = stride
            entry["byte_shuffle4_zstd"] = _zstd_len(_byte_shuffle(raw, 4))
            entry["col_delta1_zstd"] = _columnar_delta_zstd(raw, stride, order=1, shuffle=False)
            entry["col_delta1_shuffle_zstd"] = _columnar_delta_zstd(raw, stride, order=1, shuffle=True)
            entry["col_delta2_shuffle_zstd"] = _columnar_delta_zstd(raw, stride, order=2, shuffle=True)
            entry["col_lpc4_shuffle_zstd"] = sum(_lpc_ar4_zstd(c) for c in cols)
            entry["parquet_v2_zstd19"] = _parquet_zstd_bytes(cols)
        else:
            entry["byte_shuffle4_zstd"] = None
            entry["col_delta1_shuffle_zstd"] = None
            entry["col_delta2_shuffle_zstd"] = None
            entry["col_lpc4_shuffle_zstd"] = None
            entry["parquet_v2_zstd19"] = None

        candidates = [
            v
            for k, v in entry.items()
            if k in (
                "zstd19_raw_bytes",
                "byte_shuffle4_zstd",
                "col_delta1_shuffle_zstd",
                "col_delta2_shuffle_zstd",
                "col_lpc4_shuffle_zstd",
                "parquet_v2_zstd19",
            )
            and v is not None
        ]
        best_domain = min(candidates)
        entry["best_simple_domain_baseline_bytes"] = best_domain
        entry["kol_beats_best_domain"] = kol_b < best_domain
        entry["kol_vs_best_domain_ratio"] = round(best_domain / max(kol_b, 1), 3)
        rows.append(entry)
    return rows


def part_b_concrete_bugs_and_security_pocs() -> list[dict]:
    """Reproduce concrete code bugs, semantic mismatches, and release-mode panic PoCs."""
    findings = []
    cli = find_kol_cli()

    # B1: archive.rs:685 unchecked `pos + prog_len` integer overflow panic in RELEASE kol-cli!
    with tempfile.TemporaryDirectory(prefix="kol_poc_") as tmp:
        poc_path = Path(tmp) / "poc_overflow_64.kol"
        # Valid 52-byte header: KOL1, v1, mode=1(ProgramResidual), lift=0(None), num_ch=1, orig_size=16, sha(32)+res(4)
        hdr = bytearray(b"KOL1" + bytes([1, 1, 0, 1]) + struct.pack("<Q", 16) + bytes(36))
        # Channel 0: ch_len=16, elem_width=1, codec=0, prog_len = u64::MAX - 10 (wraps pos+prog_len < archive.len()!)
        body = bytearray()
        body.extend(encode_u64(16))
        body.extend(bytes([1, 0]))
        body.extend(encode_u64((1 << 64) - 11))  # 10-byte LEB128
        body.extend(bytes(32))  # padding so archive.len() > wrapped value
        poc_path.write_bytes(bytes(hdr + body))

        proc = subprocess.run([str(cli), "inspect", str(poc_path)], capture_output=True, text=True)
        panicked = ("panicked at" in proc.stderr) or (proc.returncode not in (0, 1))
        findings.append(
            {
                "id": "BUG-SEC-01",
                "title": "Release-mode PANIC DoS via unchecked `pos + prog_len` overflow in archive.rs:685",
                "poc_bytes": len(hdr) + len(body),
                "exit_code": proc.returncode,
                "panicked": panicked,
                "stderr_snippet": proc.stderr.strip()[:300],
            }
        )

        # B1b: Same unchecked overflow on 32-bit WebAssembly (`kol_wasm.wasm`) with prog_len = 0xFFFF_FFF0!
        poc_wasm_path = Path(tmp) / "poc_overflow_wasm32.kol"
        body32 = bytearray()
        body32.extend(encode_u64(16))
        body32.extend(bytes([1, 0]))
        body32.extend(encode_u64(0xFFFF_FFF0))  # 5-byte LEB128, fits in u32 on wasm32!
        body32.extend(bytes(64))
        poc_wasm_path.write_bytes(bytes(hdr + body32))

        node_script = f"""
import fs from 'node:fs';
const wasm = fs.readFileSync({json.dumps(str(REPO_ROOT / 'web' / 'kol_wasm.wasm'))});
const poc = fs.readFileSync({json.dumps(str(poc_wasm_path))});
const {{ instance }} = await WebAssembly.instantiate(wasm, {{}});
const ex = instance.exports;
const ptr = ex.kol_prepare_input(poc.length);
new Uint8Array(ex.memory.buffer, ptr, poc.length).set(poc);
try {{
  const rc = ex.kol_decompress(1024 * 1024);
  const meta = new TextDecoder().decode(new Uint8Array(ex.memory.buffer, ex.kol_meta_ptr(), ex.kol_meta_len()));
  console.log(JSON.stringify({{ trapped: false, rc, meta }}));
}} catch (e) {{
  console.log(JSON.stringify({{ trapped: true, error: String(e) }}));
}}
"""
        proc_w = subprocess.run(["node", "--input-type=module", "-e", node_script], capture_output=True, text=True)
        w_out = json.loads(proc_w.stdout.strip()) if proc_w.stdout.strip().startswith("{") else {"raw": proc_w.stdout + proc_w.stderr}
        findings.append(
            {
                "id": "BUG-SEC-02",
                "title": "Wasm runtime TRAP/PANIC DoS via unchecked `pos + prog_len` 32-bit wrap in kol_wasm.wasm",
                "poc_bytes": len(hdr) + len(body32),
                "wasm_result": w_out,
            }
        )

        # B2: vm.rs:491 unchecked `off + 4` 32-bit overflow in READ_CH_I32LE on kol_wasm.wasm!
        # Craft 2-channel FixedStride archive: ch0 = 4 bytes (HALT), ch1 reads ch0[0x3FFF_FFFF]!
        # On wasm32: elem=0x3FFF_FFFF -> off=0xFFFF_FFFC -> off+4 wraps to 0 <= ch.len(4) -> ch[off] PANICS!
        ch1_code = bytearray()
        ch1_code.extend(bytes([Op.LOAD_IMM, 1]) + encode_u64(0x3FFF_FFFF * 2))  # zigzag(0x3FFF_FFFF) = 2 * val
        ch1_code.extend(bytes([Op.READ_CH_I32LE, 2, 0, 1, Op.HALT]))
        hdr2 = bytearray(b"KOL1" + bytes([1, 1, 1, 2]) + struct.pack("<Q", 8) + bytes(36))
        b2 = bytearray()
        # ch0: len=4, width=4, codec=0(EXACT_ZERO), prog=[HALT], res=[]
        b2.extend(encode_u64(4) + bytes([4, 0]) + encode_u64(1) + bytes([Op.HALT]) + encode_u64(0))
        # ch1: len=4, width=4, codec=0, prog=ch1_code, res=[]
        b2.extend(encode_u64(4) + bytes([4, 0]) + encode_u64(len(ch1_code)) + ch1_code + encode_u64(0))
        poc_vm_wasm = Path(tmp) / "poc_vm_readch_wasm32.kol"
        poc_vm_wasm.write_bytes(bytes(hdr2 + b2))

        node_script2 = f"""
import fs from 'node:fs';
const wasm = fs.readFileSync({json.dumps(str(REPO_ROOT / 'web' / 'kol_wasm.wasm'))});
const poc = fs.readFileSync({json.dumps(str(poc_vm_wasm))});
const {{ instance }} = await WebAssembly.instantiate(wasm, {{}});
const ex = instance.exports;
const ptr = ex.kol_prepare_input(poc.length);
new Uint8Array(ex.memory.buffer, ptr, poc.length).set(poc);
try {{
  const rc = ex.kol_decompress(1024 * 1024);
  const meta = new TextDecoder().decode(new Uint8Array(ex.memory.buffer, ex.kol_meta_ptr(), ex.kol_meta_len()));
  console.log(JSON.stringify({{ trapped: false, rc, meta }}));
}} catch (e) {{
  console.log(JSON.stringify({{ trapped: true, error: String(e) }}));
}}
"""
        proc_w2 = subprocess.run(["node", "--input-type=module", "-e", node_script2], capture_output=True, text=True)
        w2_out = json.loads(proc_w2.stdout.strip()) if proc_w2.stdout.strip().startswith("{") else {"raw": proc_w2.stdout + proc_w2.stderr}
        findings.append(
            {
                "id": "BUG-SEC-03",
                "title": "Wasm runtime TRAP/PANIC DoS via unchecked `off + 4` in READ_CH_I32LE (vm.rs:491)",
                "poc_bytes": len(hdr2) + len(b2),
                "wasm_result": w2_out,
            }
        )

    # B4: solvers.py:567 crash on 1..3 element i32 channel
    try:
        solve_i32_channel_classical(struct.pack("<3i", 10, 20, 30))
        b4_err = "NO_ERROR"
    except Exception as e:
        b4_err = f"{type(e).__name__}: {e}"
    findings.append(
        {
            "id": "BUG-CODE-01",
            "title": "solve_i32_channel_classical crashes with ValueError on 1..3 element i32 channel (solvers.py:567)",
            "reproduced": "ValueError" in b4_err,
            "error": b4_err,
        }
    )

    # B5: asm.py do-while trap on 0-byte channel
    st_empty = eval_channel_bytes(b"", 4, emit_poly_i32(0, 1))
    findings.append(
        {
            "id": "BUG-CODE-02",
            "title": "All asm.py recipe emitters use do-while loops and trap OutputLimitExceeded on 0-byte channels",
            "reproduced": not st_empty.get("ok", False),
            "vm_result": st_empty,
        }
    )

    # B6: kollang.py:471 broken elem_width=2 (i16) emission
    code_w2 = compile_kollang("for i in range(N):\n    emit(i)\n", elem_width=2)
    st_w2 = eval_channel_bytes(struct.pack("<8h", *range(8)), 2, code_w2)
    findings.append(
        {
            "id": "BUG-CODE-03",
            "title": "KolLang accepts elem_width=2 (i16) but emits 4-byte EMIT_I32LE, trapping OutputLimitExceeded (kollang.py:471)",
            "reproduced": not st_w2.get("ok", False),
            "vm_result": st_w2,
        }
    )

    # B7: Negative // and % semantic mismatch + Euclidean identity violation
    code_div = compile_kollang("a = -7\nb = 2\nemit(a // b)\nemit(a % b)\n", elem_width=4)
    from kol.bridge import predict_channel_bytes

    pred_div = struct.unpack("<2i", predict_channel_bytes(8, code_div))
    findings.append(
        {
            "id": "BUG-CODE-04",
            "title": "KolLang/KolVM breaks Python `//` floor-div AND Euclidean identity `(a//b)*b + (a%b) == a` on negatives",
            "python_expected": (-7 // 2, -7 % 2),
            "kolvm_actual": list(pred_div),
            "reconstructed_sum": pred_div[0] * 2 + pred_div[1],
            "reproduced": (pred_div[0] * 2 + pred_div[1]) != -7,
        }
    )

    # B8: kollang.py:523 permanent register leak across sequential for-loops
    src_leak = "\n".join([f"for i in range(5):\n    x = i + {k}" for k in range(11)]) + "\nemit(x)\n"
    try:
        compile_kollang(src_leak, elem_width=4)
        b8_err = "NO_ERROR"
    except KolCompileError as e:
        b8_err = str(e)
    findings.append(
        {
            "id": "BUG-CODE-05",
            "title": "Sequential `for` loops permanently leak `__stop_k` registers until hitting 11-reg ceiling (kollang.py:523)",
            "reproduced": "Too many live scalar variables" in b8_err,
            "error": b8_err,
        }
    )

    # B9: polisher.py:68 Nelder-Mead dead-zone on integer theta[k] initialized at 0 or small ints
    target_lin = np.array([7 * i + 5 for i in range(2000)], dtype="<i4").tobytes()
    src_theta = "# theta_init = [0, 0]\nfor i in range(N):\n    emit(theta[0] * i + theta[1])\n"
    pol = polish_kollang_theta(src_theta, target_lin, elem_width=4, max_evals=45)
    findings.append(
        {
            "id": "BUG-CODE-06",
            "title": "Nelder-Mead polisher completely freezes on integer `theta[k]` due to rounding flat plateau (polisher.py:68)",
            "true_theta": [7, 5],
            "init_theta": [0, 0],
            "polished_theta": [round(x, 6) for x in pol.theta_opt],
            "exact_match_pct": pol.eval_stats.get("exact_match_pct"),
            "reproduced": pol.eval_stats.get("exact_match_pct", 0) < 5.0,
        }
    )

    # B10: solvers.py:208 Large-N (>350k samples) FFT main-lobe bracket excludes true omega!
    n_big = 400_000
    w_true = 0.01234567
    t_big = np.arange(n_big, dtype=np.float64)
    sig_big = np.round(2000.0 * np.sin(w_true * t_big + 0.4) + 5000.0).astype("<i4")
    h_big = _fft_dominant_harmonic(sig_big.astype(np.float64))
    w_est = h_big[1] if h_big else None
    phase_drift_rad = abs(w_est - w_true) * n_big if w_est is not None else None
    findings.append(
        {
            "id": "BUG-CODE-07",
            "title": "FFT main-lobe bracket uses `max(n, win_n)` instead of `win_n`, excluding true frequency for N > 350k (solvers.py:208)",
            "n_samples": n_big,
            "true_omega": w_true,
            "estimated_omega": round(w_est, 9) if w_est is not None else None,
            "end_of_file_phase_drift_rad": round(phase_drift_rad, 3) if phase_drift_rad is not None else None,
            "reproduced": (phase_drift_rad is not None and phase_drift_rad > 1.0),
        }
    )

    # B11: residual.rs 1-symbol constant non-zero delta test in rANS
    pred_zero = bytes(4000)
    target_const5 = np.full(1000, 5, dtype="<i4").tobytes()
    st_const5 = eval_channel_bytes(target_const5, 4, bytes([Op.HALT]))
    findings.append(
        {
            "id": "CHECK-RANS-01",
            "title": "1-symbol constant non-zero residual (`d[i] = 5` everywhere, freq=4096) in rANS",
            "vm_result": st_const5,
        }
    )

    # B12: disasm.py crashes on truncated bytecode
    try:
        disassemble_kolvm(b"\x01\x00")
        b12_err = "NO_ERROR"
    except Exception as e:
        b12_err = f"{type(e).__name__}: {e}"
    findings.append(
        {
            "id": "BUG-CODE-08",
            "title": "disassemble_kolvm crashes with unhandled exception on truncated bytecode (disasm.py:63-103)",
            "reproduced": b12_err != "NO_ERROR",
            "error": b12_err,
        }
    )

    return findings


def part_c_realworld_and_hostile_scenarios() -> list[dict]:
    """Run 24 realistic third-party-like and hostile failure scenarios through compress_file_classical vs zstd-19."""
    rng = np.random.default_rng(777777)
    n = 10_000
    idx = np.arange(n, dtype=np.int64)
    t = idx.astype(np.float64)

    scenarios: list[tuple[str, str, bytes]] = []

    # 1. Empty 0-byte file
    scenarios.append(("01_empty_0bytes", "Edge", b""))
    # 2. Tiny 12-byte (3 i32s) file
    scenarios.append(("02_tiny_12bytes_3i32", "Edge", struct.pack("<3i", 10, 20, 30)))

    # 3-9. Real-world CSV dialect failures (LIFT_CSV_SCHEMA breaks!)
    rows_f = ["ts,temp_c,hum_pct\n"] + [
        f"{1733000000 + i*60},{22.0 + 6.5*math.sin(i*0.01):.2f},{60.0 - 12.0*math.sin(i*0.01):.1f}\n"
        for i in range(2500)
    ]
    scenarios.append(("03_csv_floats_decimal", "CSV_Format", "".join(rows_f).encode("ascii")))

    rows_iso = ["timestamp,temp_c100,hum_bp\n"] + [
        f"2026-03-{(i//1440)+1:02d}T{(i%1440)//60:02d}:{i%60:02d}:00Z,{int(round(2200+650*math.sin(i*0.01)))},{int(round(6000-1200*math.sin(i*0.01)))}\n"
        for i in range(2500)
    ]
    scenarios.append(("04_csv_iso8601_timestamps", "CSV_Format", "".join(rows_iso).encode("ascii")))

    rows_ms = ["epoch_ms,val\n"] + [f"{1733745123000 + i*1000},{100 + i*3}\n" for i in range(3000)]
    scenarios.append(("05_csv_unix_ms_i64_overflow", "CSV_Format", "".join(rows_ms).encode("ascii")))

    rows_utf8 = ["epoch_s,temp (°C)\n"] + [f"{1733000000 + i*60},{2200 + i}\n" for i in range(3000)]
    scenarios.append(("06_csv_utf8_degree_header", "CSV_Format", "".join(rows_utf8).encode("utf-8")))

    rows_semi = ["epoch_s;temp_c100;hum_bp\n"] + [f"{1733000000 + i*60};{2200 + i};{6000 - i}\n" for i in range(2500)]
    scenarios.append(("07_csv_semicolon_delimiter", "CSV_Format", "".join(rows_semi).encode("ascii")))

    rows_nan = ["epoch_s,temp_c100\n"] + [
        f"{1733000000 + i*60},{'' if i == 500 else (2200 + i)}\n" for i in range(3000)
    ]
    scenarios.append(("08_csv_single_missing_cell", "CSV_Format", "".join(rows_nan).encode("ascii")))

    rows_lead0 = ["sensor_id,val\n"] + [f"007,{1000 + i*5}\n" for i in range(3000)]
    scenarios.append(("09_csv_leading_zero_id", "CSV_Format", "".join(rows_lead0).encode("ascii")))

    # 10. Reversed-column causal CSV: Power BEFORE Voltage & Current!
    v_rev = np.round(3300 + 400 * np.sin(0.02 * t[:2500]) + rng.integers(-2, 3, size=2500)).astype(np.int64)
    i_rev = np.round(1200 + 300 * np.sin(0.008 * t[:2500]) + rng.integers(-2, 3, size=2500)).astype(np.int64)
    p_rev = (v_rev * i_rev) // 1000 + 25
    rows_rev = ["power_mW,voltage_mV,current_mA\n"] + [
        f"{p_rev[k]},{v_rev[k]},{i_rev[k]}\n" for k in range(2500)
    ]
    scenarios.append(("10_csv_reversed_causal_order", "DAG_Order", "".join(rows_rev).encode("ascii")))

    # 11a & 11b. Binary file with 44-byte WAV header (4-byte aligned) and 46-byte header (unaligned)
    clean_sine_i32 = np.round(5000 + 2000 * np.sin(0.02 * t)).astype("<i4").tobytes()
    wav_hdr_44 = b"RIFF" + struct.pack("<I", len(clean_sine_i32) + 36) + b"WAVEfmt " + bytes(28)
    scenarios.append(("11a_binary_44B_header_aligned_sine", "Binary_Format", wav_hdr_44 + clean_sine_i32))
    scenarios.append(("11b_binary_46B_header_unaligned_sine", "Binary_Format", wav_hdr_44 + b"\x00\x00" + clean_sine_i32))

    # 12. 16-bit PCM audio waveform (`i16`)
    pcm16 = np.round(12000 * np.sin(0.05 * t) + 3000 * np.sin(0.15 * t) + rng.normal(0, 3, size=n)).astype("<i2")
    scenarios.append(("12_audio_i16_pcm_20kb", "Binary_Format", pcm16.tobytes()))

    # 13 & 14. IEEE-754 float32 & float64 clean sine wave
    f32_sine = (50.0 + 20.0 * np.sin(0.02 * t)).astype("<f4")
    f64_sine = (50.0 + 20.0 * np.sin(0.02 * t)).astype("<f8")
    scenarios.append(("13_ieee754_float32_sine", "Binary_Format", f32_sine.tobytes()))
    scenarios.append(("14_ieee754_float64_sine", "Binary_Format", f64_sine.tobytes()))

    # 15. Big-endian `>i4` exact linear ramp
    be_ramp = (1000 + idx * 17).astype(">i4")
    scenarios.append(("15_big_endian_i32_linear_ramp", "Binary_Format", be_ramp.tobytes()))

    # 16. Mixed-width telemetry struct `(i64 ts_ms, i16 temp, u8 status, f32 volts)` (15 B/row)
    mixed_buf = bytearray()
    for k in range(3000):
        mixed_buf.extend(struct.pack("<qhb f".replace(" ", ""), 1733745123000 + k * 1000, 2200 + (k % 100), 1, 3.3 + 0.1 * math.sin(k * 0.02)))
    scenarios.append(("16_mixed_struct_15B_rows", "Binary_Format", bytes(mixed_buf)))

    # 17. 8-channel binary `i32` telemetry (`M = 8 > max_channels = 6`)
    cols8 = [
        (1733000000 + idx[:5000] * 60),
        np.round(2000 + 500 * np.sin(0.01 * t[:5000])).astype(np.int64),
        np.round(3000 + 400 * np.sin(0.02 * t[:5000])).astype(np.int64),
        np.round(4000 + 300 * np.sin(0.03 * t[:5000])).astype(np.int64),
        (500 + idx[:5000] * 2),
        (9000 - idx[:5000] * 3),
        np.round(1500 + 250 * np.cos(0.015 * t[:5000])).astype(np.int64),
        (idx[:5000] * 5 + 42),
    ]
    mat8 = np.column_stack(cols8).astype("<i4")
    scenarios.append(("17_8channel_binary_i32_frame", "Lifter_Limit", mat8.tobytes()))

    # 18. Non-stationary frequency chirp
    chirp = np.round(5000 + 2000 * np.sin((0.005 + 0.000002 * t) * t)).astype("<i4")
    scenarios.append(("18_nonstationary_freq_chirp", "Signal_Limit", chirp.tobytes()))

    # 19. Non-stationary cold-front regime step shift
    step_sig = np.where(idx < 5000, 2000 + 2 * idx, 18000 - 3 * (idx - 5000)) + rng.integers(-2, 3, size=n)
    scenarios.append(("19_nonstationary_regime_switch", "Signal_Limit", step_sig.astype("<i4").tobytes()))

    # 20. Damped exponential decay oscillation
    damped = np.round(5000 + 4000 * np.exp(-t / 1500.0) * np.sin(0.04 * t)).astype("<i4")
    scenarios.append(("20_damped_exponential_osc", "Signal_Limit", damped.tobytes()))

    # 21. Single-sample packet drop at i=5000 in clean sine wave (phase desync!)
    sine_drop = np.round(5000 + 2000 * np.sin(0.05 * np.where(idx < 5000, t, t + 1.0))).astype("<i4")
    scenarios.append(("21_single_packet_drop_phase_desync", "Signal_Limit", sine_drop.tobytes()))

    # 22a. LCG with 1 corrupted sample at i=0!
    lcg_arr = np.empty(n, dtype=np.uint32)
    st = 0x12345678
    for k in range(n):
        lcg_arr[k] = st
        st = (1664525 * st + 1013904223) & 0xFFFF_FFFF
    lcg_arr[0] ^= 1  # single 1-bit corruption at index 0!
    scenarios.append(("22a_lcg_single_bitflip_at_idx0", "Solver_Fragility", lcg_arr.astype("<u4").tobytes()))

    # 22b. Even Fibonacci (`2 * Fib(n) mod 2^32`) -> det is always even!
    efib = np.empty(n, dtype=np.uint32)
    a, b = 2, 2
    for k in range(n):
        efib[k] = a
        a, b = b, (a + b) & 0xFFFF_FFFF
    scenarios.append(("22b_even_fibonacci_2x_mod32", "Solver_Fragility", efib.astype("<u4").tobytes()))

    # 22c. 64-bit LCG (high entropy -> triggers false 2ms Early-Exit Gate!)
    lcg64 = np.empty(n // 2, dtype=np.uint64)
    st64 = 0x123456789ABCDEF1
    for k in range(n // 2):
        lcg64[k] = st64
        st64 = (6364136223846793005 * st64 + 1442695040888963407) & 0xFFFF_FFFF_FFFF_FFFF
    scenarios.append(("22c_lcg_64bit_false_early_exit", "EarlyExit_FalsePos", lcg64.astype("<u8").tobytes()))

    # 23. Real non-synthetic files already on disk (Wasm binary, JSON, Rust code, PNG)
    real_files = [
        ("23a_real_wasm_binary", "Real_File", REPO_ROOT / "web" / "kol_wasm.wasm"),
        ("23b_real_json_evidence", "Real_File", REPO_ROOT / "evidence" / "runs" / "EXP-003_phase2_csv_kollang_ablationD.json"),
        ("23c_real_rust_source", "Real_File", REPO_ROOT / "crates" / "kol-core" / "src" / "vm.rs"),
        ("23d_real_png_figure", "Real_File", REPO_ROOT / "evidence" / "visuals" / "fig1_compression_ratio_log.png"),
    ]
    for label, cat, rpath in real_files:
        if rpath.exists():
            scenarios.append((label, cat, rpath.read_bytes()))

    results = []
    with tempfile.TemporaryDirectory(prefix="kol_redteam_") as tmp:
        tmp_dir = Path(tmp)
        for name, category, data in scenarios:
            in_p = tmp_dir / f"{name}.bin"
            out_p = tmp_dir / f"{name}.kol"
            in_p.write_bytes(data)
            z_b = _zstd_len(data)
            try:
                run = compress_file_classical(in_p, out_p, enable_csv_lift=True)
                kol_b = run.pack_stats["archive_bytes"]
                mode = run.pack_stats["mode"]
                lift = run.lift_mode
                solver = run.chosen_solvers[0]["solver"] if run.chosen_solvers else "none"
                early = run.early_exited
                verdict = "WIN" if kol_b < z_b else "LOSS"
                results.append(
                    {
                        "name": name,
                        "category": category,
                        "raw_bytes": len(data),
                        "zstd19_bytes": z_b,
                        "kol_bytes": kol_b,
                        "kol_vs_zstd": round(kol_b / max(z_b, 1), 2),
                        "verdict": verdict,
                        "mode": mode,
                        "lift": lift,
                        "early_exited": early,
                        "ch0_solver": solver,
                        "error": None,
                    }
                )
            except Exception as e:
                results.append(
                    {
                        "name": name,
                        "category": category,
                        "raw_bytes": len(data),
                        "zstd19_bytes": z_b,
                        "kol_bytes": None,
                        "kol_vs_zstd": None,
                        "verdict": "CRASH",
                        "mode": None,
                        "lift": None,
                        "early_exited": None,
                        "ch0_solver": None,
                        "error": f"{type(e).__name__}: {e}",
                    }
                )
    return results


def main() -> None:
    print("=== Running EXP-006 Exhaustive Red-Team Audit & Strong Domain Baselines ===")
    part_a = part_a_strong_domain_baselines()
    print("\n--- PART A: Strong Domain Baselines on Our OWN 12-File Corpus ---")
    print(f"{'Dataset':<36} | {'zstd19':>7} | {'ColD1+S':>7} | {'ColD2+S':>7} | {'LPC4+S':>7} | {'Parquet':>7} | {'Kol-P2':>7} | {'Kol vs BestDom'}")
    print("-" * 124)
    for r in part_a:
        fmt = lambda v: f"{v:>7}" if v is not None else "    n/a"
        print(
            f"{r['filename']:<36} | {r['zstd19_raw_bytes']:>7} | {fmt(r.get('col_delta1_shuffle_zstd'))} | "
            f"{fmt(r.get('col_delta2_shuffle_zstd'))} | {fmt(r.get('col_lpc4_shuffle_zstd'))} | "
            f"{fmt(r.get('parquet_v2_zstd19'))} | {r['kol_p2_bytes']:>7} | "
            f"{'WIN ' + str(r['kol_vs_best_domain_ratio']) + 'x' if r['kol_beats_best_domain'] else 'LOSS ' + str(r['kol_vs_best_domain_ratio']) + 'x'}"
        )

    part_b = part_b_concrete_bugs_and_security_pocs()
    print("\n--- PART B: Concrete Code Bugs & Security Panic PoCs ---")
    for f in part_b:
        print(f"  [{f['id']}] {f['title']}")
        for k, v in f.items():
            if k not in ("id", "title"):
                print(f"      {k}: {v}")

    part_c = part_c_realworld_and_hostile_scenarios()
    print("\n--- PART C: 28 Real-World & Hostile Failure Scenarios ---")
    print(f"{'Scenario':<38} | {'Category':<18} | {'Raw':>7} | {'zstd19':>7} | {'Kol':>7} | {'Kol/zstd':>8} | {'Verdict':<7} | {'Lift/Solver'}")
    print("-" * 130)
    for r in part_c:
        kb = f"{r['kol_bytes']:>7}" if r["kol_bytes"] is not None else "  CRASH"
        kr = f"{r['kol_vs_zstd']:>7.2f}x" if r["kol_vs_zstd"] is not None else "    n/a"
        detail = r["error"][:45] if r["error"] else f"{r['lift']}/{r['ch0_solver']}"
        print(
            f"{r['name']:<38} | {r['category']:<18} | {r['raw_bytes']:>7} | {r['zstd19_bytes']:>7} | "
            f"{kb} | {kr} | {r['verdict']:<7} | {detail}"
        )

    out_path = REPO_ROOT / "evidence" / "runs" / "EXP-006_redteam_failures.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "experiment_id": "EXP-006",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "part_a_strong_domain_baselines": part_a,
                "part_b_concrete_bugs_and_security_pocs": part_b,
                "part_c_realworld_and_hostile_scenarios": part_c,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved immutable red-team audit report to {out_path}")


if __name__ == "__main__":
    main()
