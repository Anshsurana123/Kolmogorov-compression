"""Phase 4 (v2.0: The Executable-Data Frontier) Comprehensive End-to-End Test Suite.

Covers every Phase 4 & Executive Verdict deliverable:
  1. Thesis C: `0x0D CL_BB_ANS` (Bit-Back Variational Algorithmic Compression) strict positive net savings
  2. Stitch Executable Grammars (`CALL`/`RET`/`EMIT_SLICE`) beating `zstd -19` under zero-Zstd `$C_minimal$`
  3. Zero-Decompression Pushdown Queries (`SUM/MIN/MAX/COUNT`, `O(|E|)` sparse anomalies, `O(1)` point lookup)
  4. Progressive Lossy-to-Lossless Streaming (Stage 0 -> Stage 100 monotonic RMSE & SHA-256 bit-exact)
  5. Conditional Kolmogorov Delta Archiving `K(y | x)` (`0x04 MODE_CONDITIONAL_DELTA`) + tamper traps
  6. Static AST Zero-Domain-Template Audit across ALL modules in `python/kol/`
  7. Architectural Invariant Audit (`C_wasm_minimal < 100 KiB`, `#![no_std]`, `#![forbid(unsafe_code)]`, zero FPU)
"""

from __future__ import annotations

import ast
import hashlib
import json
import math
import re
import subprocess
import sys
from pathlib import Path

import numpy as np
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from kol.asm import Asm, Op
from kol.bbans import compress_bbans_variational
from kol.bridge import find_kol_cli, pack_file
from kol.compressor import compress_file
from kol.conditional_delta import synthesize_conditional_delta
from kol.grammar_stitch import synthesize_executable_grammar


def test_phase4_bbans_positive_net_bitback_savings(tmp_path: Path):
    """Thesis C: `0x0D CL_BB_ANS` beats exact `--no-bitback` Two-Part MDL across spline16, var16, and micro_inr."""
    cli = find_kol_cli()
    rng = np.random.default_rng(2026)
    n = 4096
    t = np.arange(n, dtype=np.float64)
    # 32 blocks (block_elems=128) cleanly amortizing `post_prog` across all 3 variational models
    sig = np.round(500.0 * np.sin(0.03 * t) + 180.0 * np.cos(0.08 * t) + rng.normal(0, 8.0, size=n)).astype("<i4")
    raw = sig.tobytes()

    total_saved = 0
    for model in ("spline16", "var16", "micro_inr"):
        res = compress_bbans_variational(raw, elem_width=4, model=model)
        assert res.archive_bytes[4] == 5
        assert res.bitback_saved_bytes > 0, f"{model} failed strict positive net bit-back: {res}"
        total_saved += res.bitback_saved_bytes

        kpath = tmp_path / f"{model}.kol"
        dpath = tmp_path / f"{model}.out"
        kpath.write_bytes(res.archive_bytes)
        subprocess.run([str(cli), "decompress", str(kpath), str(dpath)], check=True)
        assert dpath.read_bytes() == raw
        assert hashlib.sha256(dpath.read_bytes()).hexdigest() == res.sha256

    assert total_saved > 100


def test_phase4_stitch_executable_grammar_beats_zstd19(tmp_path: Path):
    """Phase 4.2: Autonomous zero-Zstd `$C_minimal$` Stitch grammar (`CALL`/`RET`/`EMIT_SLICE`) beats `zstd -19`."""
    cli = find_kol_cli()
    zctx = zstd.ZstdCompressor(level=19)

    # 1. Structured NDJSON telemetry
    ndjson = "".join(
        f'{{"ts":"2026-06-01T{i // 3600:02d}:{(i // 60) % 60:02d}:{i % 60:02d}Z",'
        f'"svc":"gateway","region":"us-east-1","status":200,"lat_ms":{15 + (i % 11)},"bytes":{1024 + (i % 5) * 64}}}\n'
        for i in range(400)
    ).encode("utf-8")
    # 2. Structured XML telemetry
    xml = (
        "<records>\n"
        + "".join(
            f'  <event id="{1000 + i}" node="srv-{i % 4:02d}" temp="{210 + (i % 7)}" ok="true"/>\n'
            for i in range(300)
        )
        + "</records>\n"
    ).encode("utf-8")
    # 3. 4-line grouped FASTQ-like structured records with realistic base & Phred quality variation
    rng = np.random.default_rng(11)
    ref = "".join(rng.choice(list("ACGT"), size=160))
    fq_lines = []
    for i in range(400):
        pos = int(rng.integers(0, 60))
        read = list(ref[pos : pos + 100])
        for _ in range(int(rng.integers(1, 4))):
            m = int(rng.integers(0, 100))
            read[m] = rng.choice(["A", "C", "G", "T"])
        qual = "".join(chr(max(33, min(73, 71 - j // 5 + int(rng.integers(-2, 3))))) for j in range(100))
        fq_lines.append(f"@SEQ_{10000 + i} lane=1 pos={pos}\n{''.join(read)}\n+\n{qual}\n")
    fastq = "".join(fq_lines).encode("ascii")

    for name, payload in [("ndjson", ndjson), ("xml", xml), ("fastq", fastq)]:
        p_in = tmp_path / f"{name}.dat"
        p_kol = tmp_path / f"{name}.kol"
        p_out = tmp_path / f"{name}.dec"
        p_in.write_bytes(payload)
        compress_file(p_in, p_kol, version=5, allow_zstd=False)
        arc = p_kol.read_bytes()
        assert arc[4] == 5, f"{name} did not select Archive v5"
        z19_len = len(zctx.compress(payload))
        assert len(arc) < z19_len, f"{name}: kol={len(arc)} B >= zstd-19={z19_len} B"

        subprocess.run([str(cli), "decompress", str(p_kol), str(p_out)], check=True)
        assert p_out.read_bytes() == payload

        # Confirm Stitch standalone produces subroutines (`CALL`/`RET`)
        g = synthesize_executable_grammar(payload)
        assert g is not None and g.num_subroutines >= 1


def test_phase4_pushdown_queries_and_o1_point_lookup(tmp_path: Path):
    """Phase 4.3.1: Zero-decompression pushdown queries (`SUM/MIN/MAX/COUNT`, `O(|E|)` anomalies, `O(1)` lookup)."""
    cli = find_kol_cli()

    # 1. Sparse O(|E|) anomaly fast-path (10,000 i32 linear ramp + 8 injected faults)
    n = 10_000
    arr = (1000 + np.arange(n, dtype="<i4") * 3).astype("<i4")
    fault_indices = [100, 1200, 2500, 3800, 5000, 6400, 7777, 9123]
    for k, idx in enumerate(fault_indices):
        arr[idx] += (5000 + k * 250) * (1 if k % 2 == 0 else -1)

    p_in = tmp_path / "sparse.bin"
    p_kol = tmp_path / "sparse.kol"
    p_in.write_bytes(arr.tobytes())
    a = Asm()
    a.out_count(0, 1, 4)
    def body(b: Asm) -> None:
        b.load_imm(2, 0).load_imm(3, 1).load_imm(4, 1000).load_imm(5, 3)
        lp = b.pos
        b.emit_i32le(4).alu3(Op.ADD, 4, 4, 5).alu3(Op.ADD, 2, 2, 3)
        b.alu3(Op.CMP_LT, 6, 2, 0).jnz_back_to(6, lp)
    prog = a.build_with_zero_guard(0, body)
    pack_file(p_in, p_kol, "none", [(4, prog)], version=5, allow_zstd=False)

    q_out = subprocess.run(
        [str(cli), "query", str(p_kol), "0", "3000", "32"],
        check=True, capture_output=True, text=True,
    ).stdout
    q = json.loads(q_out)
    assert q["fast_path"] is True or q["fast_path"] == 1
    assert q["count"] == n
    assert q["sum"] == int(arr.astype(np.int64).sum())
    assert q["min"] == int(arr.min())
    assert q["max"] == int(arr.max())
    detected = sorted(an["index"] for an in q["anomalies"])
    assert detected == fault_indices

    pt_out = subprocess.run(
        [str(cli), "point", str(p_kol), "0", "5000"],
        check=True, capture_output=True, text=True,
    ).stdout
    pt = json.loads(pt_out)
    assert pt["value"] == int(arr[5000])


def test_phase4_progressive_monotonic_psnr_and_stage100_bitexact(tmp_path: Path):
    """Phase 4.3.2: Progressive decoding yields tiny Stage-0 preview, monotonic RMSE, and Stage-100 SHA-256 exactness."""
    cli = find_kol_cli()
    rng = np.random.default_rng(33)
    n = 4096
    t = np.arange(n, dtype=np.float64)
    arr = np.round(10_000.0 + 3000.0 * np.sin(0.02 * t) + rng.normal(0, 25.0, size=n)).astype("<i4")
    p_in = tmp_path / "prog_sig.bin"
    p_kol = tmp_path / "prog_sig.kol"
    p_in.write_bytes(arr.tobytes())
    compress_file(p_in, p_kol, version=5, allow_zstd=False)

    rmses: list[float] = []
    for stage in (0, 25, 50, 75, 100):
        out_f = tmp_path / f"stage_{stage}.bin"
        subprocess.run(
            [str(cli), "progressive", str(p_kol), str(stage), str(out_f)],
            check=True, capture_output=True, text=True,
        )
        dec = np.frombuffer(out_f.read_bytes(), dtype="<i4")
        assert len(dec) == n
        rmse = float(np.sqrt(np.mean((dec.astype(np.float64) - arr.astype(np.float64)) ** 2)))
        rmses.append(rmse)
        if stage == 100:
            assert rmse == 0.0
            assert hashlib.sha256(out_f.read_bytes()).digest() == hashlib.sha256(arr.tobytes()).digest()

    # Strictly non-increasing RMSE across progressive refinement stages
    for a_r, b_r in zip(rmses, rmses[1:]):
        assert b_r <= a_r + 1e-6, f"RMSE regressed across stages: {rmses}"


def test_phase4_conditional_delta_and_crypto_traps(tmp_path: Path):
    """Phase 4.3.3: `K(y | x)` nonlinear generative delta + cryptographic `BaseRequired` / `BaseChecksumMismatch`."""
    cli = find_kol_cli()
    rng = np.random.default_rng(77)
    n = 2048
    x = rng.integers(-200, 201, size=n, dtype="<i4")
    # Nonlinear quadratic recalibration: y = (x^2 + 30*x + 500) // 10 + tiny noise
    y = ((x.astype(np.int64) ** 2 + 30 * x.astype(np.int64) + 500) // 10 + rng.integers(-2, 3, size=n)).astype("<i4")

    res = synthesize_conditional_delta(y.tobytes(), x.tobytes(), elem_width=4, allow_zstd=False)
    assert res.archive_bytes[4] == 5 and res.archive_bytes[5] == 4
    assert res.law_name == "cond_quadratic"

    px = tmp_path / "base_x.bin"
    pk = tmp_path / "delta.kol"
    po = tmp_path / "dec_y.bin"
    px.write_bytes(x.tobytes())
    pk.write_bytes(res.archive_bytes)

    # 1. Valid base -> SHA-256 bit-exact reconstruction
    subprocess.run([str(cli), "decompress", str(pk), str(po), "--base", str(px)], check=True)
    assert po.read_bytes() == y.tobytes()

    # 2. Missing base -> must trap with BaseRequired
    r_miss = subprocess.run([str(cli), "decompress", str(pk), str(po)], capture_output=True, text=True)
    assert r_miss.returncode != 0 and "BaseRequired" in (r_miss.stderr + r_miss.stdout)

    # 3. 1-bit tampered base -> must trap with BaseChecksumMismatch
    bad = bytearray(x.tobytes())
    bad[17] ^= 0x80
    pbad = tmp_path / "bad_x.bin"
    pbad.write_bytes(bytes(bad))
    r_bad = subprocess.run(
        [str(cli), "decompress", str(pk), str(po), "--base", str(pbad)],
        capture_output=True, text=True,
    )
    assert r_bad.returncode != 0 and "BaseChecksumMismatch" in (r_bad.stderr + r_bad.stdout)


def test_phase4_zero_domain_template_ast_audit():
    """Zero-Domain-Template Law: AST audit verifying ZERO domain-named functions/classes/variables
    or domain-branching string literals anywhere in `python/kol/` (including all Phase 4 modules!)."""
    forbidden_tokens = {
        "ecg", "mitbih", "mit_bih", "weather", "openmeteo", "open_meteo",
        "prose", "alice", "shakespeare", "chudnovsky", "pi_digits", "machin",
        "fastq", "openstack", "k8s", "kubernetes", "lora_ckpt", "satellite",
    }
    kol_dir = REPO_ROOT / "python" / "kol"
    py_files = sorted(kol_dir.rglob("*.py"))
    assert len(py_files) >= 10

    violations: list[str] = []
    for pyf in py_files:
        tree = ast.parse(pyf.read_text(encoding="utf-8"), filename=str(pyf))
        # Collect docstring node IDs so prose docstrings aren't flagged as executable branches
        docstring_ids: set[int] = set()
        for node in ast.walk(tree):
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                if (
                    node.body
                    and isinstance(node.body[0], ast.Expr)
                    and isinstance(node.body[0].value, ast.Constant)
                    and isinstance(node.body[0].value.value, str)
                ):
                    docstring_ids.add(id(node.body[0].value))

        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                low = node.name.lower()
                for tok in forbidden_tokens:
                    if tok in low:
                        violations.append(f"{pyf.name}:{node.lineno} def/class `{node.name}` matches `{tok}`")
            elif isinstance(node, ast.Name):
                low = node.id.lower()
                for tok in forbidden_tokens:
                    if low == tok or f"_{tok}" in low or f"{tok}_" in low:
                        violations.append(f"{pyf.name}:{node.lineno} identifier `{node.id}` matches `{tok}`")
            elif isinstance(node, ast.Compare):
                # Check string literals inside comparisons (e.g. `if ext == ".fastq":`)
                for sub in ast.walk(node):
                    if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and id(sub) not in docstring_ids:
                        low = sub.value.lower()
                        for tok in forbidden_tokens:
                            if tok in low:
                                violations.append(f"{pyf.name}:{node.lineno} compare literal `{sub.value}` matches `{tok}`")

    assert not violations, "Zero-Domain-Template Law violated:\n" + "\n".join(violations)


def test_phase4_architectural_invariants_wasm_under_100kib_no_std_no_unsafe_zero_fpu():
    """Executive Verdict Gates: `C_wasm_minimal < 100 KiB`, `#![no_std]`, `#![forbid(unsafe_code)]`, zero FPU."""
    wasm_min = REPO_ROOT / "web" / "kol_wasm.wasm"
    assert wasm_min.exists(), "web/kol_wasm.wasm missing"
    size_bytes = wasm_min.stat().st_size
    assert size_bytes < 102_400, f"C_wasm_minimal = {size_bytes} B >= 100 KiB (102,400 B)!"

    core_lib = (REPO_ROOT / "crates" / "kol-core" / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "#![no_std]" in core_lib
    assert "#![forbid(unsafe_code)]" in core_lib

    # Verify zero floating-point types/casts (`f32`/`f64`) across ALL decoder Rust modules in `kol-core/src`
    # (only encoder-only `#[cfg(feature = "zstd-codec")]` Levinson-Durbin LPC fitting in `residual/lpc_zstd.rs` uses f64)
    fpu_re = re.compile(r"\b(f32|f64)\b")
    for rs in sorted((REPO_ROOT / "crates" / "kol-core" / "src").rglob("*.rs")):
        if rs.name == "tests.rs":
            continue
        txt = rs.read_text(encoding="utf-8")
        non_test = txt.split("#[cfg(test)]")[0]
        # Strip `#[cfg(feature = "zstd-codec")]` host-only encoder functions (never compiled into Wasm/minimal decoder)
        if rs.name in ("residual.rs", "lpc_zstd.rs"):
            non_test = re.sub(
                r'#\[cfg\(feature = "zstd-codec"\)\]\s*fn fit_(?:diff_)?lpc_q12[\s\S]*?\n\}',
                "",
                non_test,
            )
        non_test = re.sub(r"//.*", "", non_test)
        m = fpu_re.search(non_test)
        assert m is None, f"FPU type `{m.group(0)}` found in decoder code of {rs}"

    wasm_lib = (REPO_ROOT / "crates" / "kol-wasm" / "src" / "lib.rs").read_text(encoding="utf-8")
    assert "#![deny(unsafe_code)]" in wasm_lib
    assert "unsafe {" not in wasm_lib and "unsafe fn" not in wasm_lib
