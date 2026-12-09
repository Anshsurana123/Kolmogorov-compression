"""Comprehensive Phase 2 unit & integration tests:
  - KolLang AST -> KolVM bytecode compiler (loops, if/else, mem[], CORDIC FX, causal ch(), errors)
  - L1 Parameter Polisher directly against Rust KolVM
  - Bytecode Disassembler
  - Closed-loop Iterative Detective self-repair (compile error -> VM trap -> residual refinement)
  - End-to-end bit-exact ASCII CSV lifting (LIFT_CSV_SCHEMA = 0x02) beating zstd -19!
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from kol.bridge import eval_channel_bytes, predict_channel_bytes
from kol.compressor import compress_file_classical
from kol.detective import run_llm_detective_channel
from kol.disasm import disassemble_kolvm
from kol.kollang import KolCompileError, compile_kollang
from kol.llm_backend import ScriptedTestBackend
from kol.polisher import polish_kollang_theta


def test_kollang_piecewise_conditional_and_scratchpad_mem():
    # Piecewise chaotic/alternating law with `if/else` and `mem[]` scratchpad (non-polynomial!)
    src = """
mem[0] = 1
mem[1] = 1
for i in range(N):
    if i < 2:
        emit(mem[i])
    else:
        nxt = (mem[0] + mem[1]) & 0xFFFFFFFF
        if (i % 5) == 0:
            nxt = nxt ^ 7
        mem[0] = mem[1]
        mem[1] = nxt
        emit(nxt)
"""
    code = compile_kollang(src, elem_width=4)
    asm_text = disassemble_kolvm(code)
    assert "MEM_STORE" in asm_text and "EMIT_I32LE" in asm_text and "HALT" in asm_text

    # Compare KolVM execution bit-for-bit against Python ground truth!
    n = 500
    m0, m1 = 1, 1
    expected = []
    for i in range(n):
        if i < 2:
            expected.append(1)
        else:
            nxt = (m0 + m1) & 0xFFFFFFFF
            if i % 5 == 0:
                nxt ^= 7
            m0, m1 = m1, nxt
            expected.append(nxt)
    exp_bytes = np.array(expected, dtype="<u4").tobytes()
    pred_bytes = predict_channel_bytes(len(exp_bytes), code)
    assert pred_bytes == exp_bytes


def test_kollang_compile_error_has_repair_hint():
    bad_src = "import math\nfor i in range(N):\n    emit(1.5)\n"
    with pytest.raises(KolCompileError) as exc_info:
        compile_kollang(bad_src, elem_width=4)
    assert "Line 1" in str(exc_info.value)


def test_kollang_theta_l1_polisher_recovers_noisy_wave():
    # Generate noisy sine wave: 1000 + 500*sin(0.05*i) + sparse outliers
    n = 1500
    idx = np.arange(n, dtype=np.float64)
    rng = np.random.default_rng(7)
    y = np.round(1000.0 + 500.0 * np.sin(0.05 * idx) + rng.integers(-1, 2, size=n)).astype("<i4")
    y[::100] += 5000  # 1% huge outliers (L1 polisher should ignore!)
    raw = y.tobytes()

    # Slightly perturbed initial guesses in `# theta_init`
    skeleton = """
# theta_init = [950.0, 440.0, 0.0502]
ph = 0
w = FX(theta[2])
amp = FX(theta[1])
off = theta[0]
for i in range(N):
    v = (fx_mul(fx_sin(ph), amp) >> 32) + off
    emit(v)
    ph += w
"""
    res = polish_kollang_theta(skeleton, raw, elem_width=4, max_evals=60)
    assert res.eval_stats["ok"] is True
    assert res.eval_stats["total_bytes"] < len(raw) // 6


def test_iterative_detective_self_repair_loop(tmp_path: Path):
    # Target: exact linear ramp y[i] = 11*i + 5 (1000 i32s = 4000 B)
    n = 1000
    raw = (np.arange(n, dtype="<i4") * 11 + 5).tobytes()

    # Scripted 4-round LLM trace proving EVERY recovery path:
    #   Round 1: invalid float -> KolCompileError
    #   Round 2: divide-by-zero -> KolVM VmError::DivideByZero trap
    #   Round 3: approximate slope 10 -> OK, Error Microscope feeds drift
    #   Round 4: exact slope 11 + 5 -> EXACT_ZERO win!
    scripted = ScriptedTestBackend(
        [
            "```kollang\nfor i in range(N):\n    emit(11.5)\n```",
            "```kollang\nz = 0\nfor i in range(N):\n    emit(i // z)\n```",
            "```kollang\nv = 5\nfor i in range(N):\n    emit(v)\n    v += 10\n```",
            "```kollang\nv = 5\nfor i in range(N):\n    emit(v)\n    v += 11\n```",
        ]
    )
    trace_file = tmp_path / "trace.jsonl"
    out = run_llm_detective_channel(
        backend=scripted,
        ch_bytes=raw,
        elem_width=4,
        ch_index=0,
        baseline_bytes=2000,
        baseline_desc="dummy_baseline",
        max_rounds=4,
        trace_log_path=trace_file,
    )
    assert out.improved is True
    assert [r.status for r in out.rounds] == ["COMPILE_ERROR", "VM_TRAP", "OK", "OK"]
    assert out.best_eval_stats["codec"] == "EXACT_ZERO"
    assert out.best_total_bytes < 80
    assert trace_file.exists()


def test_end_to_end_csv_schema_lift_beats_zstd(tmp_path: Path):
    rows = 2000
    t = np.arange(rows, dtype=np.float64)
    rng = np.random.default_rng(99)
    ts = 1_733_000_000 + np.arange(rows, dtype=np.int64) * 60
    temp = np.round(2200 + 600 * np.sin(0.015 * t) + rng.integers(-2, 3, size=rows)).astype(np.int64)
    hum = np.round(5500 - 900 * np.sin(0.015 * t) + rng.integers(-3, 4, size=rows)).astype(np.int64)
    heat = (temp * hum) // 10000 + temp + rng.integers(-1, 2, size=rows)

    csv_text = "ts,temp,hum,heat\n" + "".join(
        f"{ts[i]},{temp[i]},{hum[i]},{heat[i]}\n" for i in range(rows)
    )
    raw = csv_text.encode("ascii")
    f_in = tmp_path / "telemetry.csv"
    f_kol = tmp_path / "telemetry.kol"
    f_in.write_bytes(raw)

    run = compress_file_classical(f_in, f_kol, enable_csv_lift=True)
    zstd_sz = len(zstd.ZstdCompressor(level=19).compress(raw))

    assert run.lift_mode == "csv"
    assert run.pack_stats["sha256_verified"] is True
    assert run.pack_stats["archive_bytes"] < zstd_sz // 2
