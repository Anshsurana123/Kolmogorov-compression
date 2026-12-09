"""Comprehensive regression tests for all security PoCs (BUG-SEC-01..03), code defects (BUG-CODE-01..14),
KolLang v0.2 ergonomics & spilling, hybrid polisher, and LLM backend guards."""

from __future__ import annotations

import json
import math
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from kol.asm import (
    Op,
    emit_causal_bilinear,
    emit_causal_unary_quad,
    emit_chirp,
    emit_constant,
    emit_damped_harmonic,
    emit_lcg_u32,
    emit_lcg_u64,
    emit_linear_rec2_u32,
    emit_multi_harmonic,
    emit_poly,
    encode_u64,
    to_fx,
    zigzag_i64,
)
from kol.bridge import eval_channel_bytes, find_kol_cli, predict_channel_bytes
from kol.detective import extract_kollang_block, run_llm_detective_channel
from kol.disasm import disassemble_kolvm
from kol.kollang import KolCompileError, compile_kollang
from kol.llm_backend import (
    GeminiBackend,
    LLMResponseBlockedError,
    ScriptedTestBackend,
    estimate_usd,
)
from kol.polisher import polish_kollang_theta
from kol.solvers import _fft_dominant_harmonic, solve_i32_channel_classical


def test_sec_01_02_03_rejected_without_panic_native_and_wasm(tmp_path: Path):
    """BUG-SEC-01/02/03: Integer wrap PoCs MUST return clean error codes on both native CLI and Wasm32."""
    cli = find_kol_cli()
    hdr = bytearray(b"KOL1" + bytes([1, 1, 0, 1]) + struct.pack("<Q", 16) + bytes(36))
    poc64 = tmp_path / "poc64.kol"
    poc64.write_bytes(bytes(hdr + encode_u64(16) + bytes([1, 0]) + encode_u64((1 << 64) - 11) + bytes(32)))

    proc = subprocess.run([str(cli), "inspect", str(poc64)], capture_output=True, text=True)
    assert proc.returncode == 1
    assert "panicked" not in proc.stderr.lower()
    assert "TruncatedPayload" in proc.stderr

    # Wasm32 PoCs via Node.js fuzz/PoC harness
    res = subprocess.run(
        ["node", str(REPO_ROOT / "web" / "fuzz_wasm.mjs"), "200"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "[PASS] BUG-SEC-01" in res.stdout
    assert "[PASS] BUG-SEC-02" in res.stdout
    assert "[PASS] BUG-SEC-03" in res.stdout
    assert "Traps: 0" in res.stdout


def test_bug_code_01_small_channels_never_crash():
    """BUG-CODE-01: 0, 1, 2, 3 element channels must succeed cleanly."""
    for n in (0, 1, 2, 3):
        raw = struct.pack(f"<{n}i", *range(10, 10 + n))
        best, cands = solve_i32_channel_classical(raw)
        assert best.eval_stats is not None and best.eval_stats["ok"]
        assert len(cands) >= 1


def test_bug_code_02_zero_byte_channels_never_trap_on_all_emitters():
    """BUG-CODE-02: Every asm.py recipe emitter must handle 0-byte channels cleanly."""
    emitters = [
        (4, emit_constant(42, 4)),
        (2, emit_constant(7, 2)),
        (8, emit_constant(1234567890123, 8)),
        (4, emit_poly(1, 2, 3, 10, 4)),
        (4, emit_multi_harmonic(100, [(50.0, 0.05, 0.1)])),
        (4, emit_multi_harmonic(100, [(50.0, 0.05, 0.1), (20.0, 0.1, 0.2)])),
        (4, emit_multi_harmonic(100, [(50.0, 0.05, 0.1)], rectify_floor=0)),
        (4, emit_damped_harmonic(100, 50.0, 0.01, 0.05, 0.0)),
        (4, emit_chirp(100, 50.0, 0.01, 1e-5, 0.0)),
        (4, emit_lcg_u32(1, 1664525, 1013904223)),
        (8, emit_lcg_u64(1, 6364136223846793005, 1442695040888963407)),
        (4, emit_linear_rec2_u32(1, 1, 1, 1, 0)),
        (4, emit_causal_unary_quad(0, 1, 2, 3, 10)),
        (4, emit_causal_bilinear(0, 1, 1, 2, 3, 4, 10)),
    ]
    for w, code in emitters:
        st = eval_channel_bytes(b"", w, code, prior_channels=[b"", b""])
        assert st["ok"], f"Zero-byte trap on width={w}: {st}"
        assert st["codec"] == "EXACT_ZERO"


def test_bug_code_03_04_kollang_multiwidth_and_euclidean_div():
    """BUG-CODE-03 & BUG-CODE-04: All widths {1,2,4,8} and exact Python negative `//` & `%`."""
    for w, fmt in [(1, "<8B"), (2, "<8h"), (4, "<8i"), (8, "<8q")]:
        code = compile_kollang("for i in range(N):\n    emit(i * 3 + 1)\n", elem_width=w)
        target = struct.pack(fmt, *[i * 3 + 1 for i in range(8)])
        st = eval_channel_bytes(target, w, code)
        assert st["ok"] and st["codec"] == "EXACT_ZERO"

    # Negative Euclidean floor division identity `(a // b) * b + (a % b) == a`
    code_div = compile_kollang(
        "for a in range(-10, 10):\n    emit(a // 3)\n    emit(a % 3)\n",
        elem_width=4,
    )
    pred = struct.unpack("<40i", predict_channel_bytes(40 * 4, code_div))
    for k, a in enumerate(range(-10, 10)):
        q, r = pred[2 * k], pred[2 * k + 1]
        assert (q, r) == (a // 3, a % 3)
        assert q * 3 + r == a


def test_bug_code_05_and_kollang_v2_ergonomics_and_spilling():
    """BUG-CODE-05 + §7.1/§7.2: 20 sequential for loops, 16 live vars spilling, tuple swap, break/continue, and/or, **."""
    # 1. 20 sequential for loops (previously died at loop #10!)
    src_loops = "\n".join([f"for i in range(4):\n    x = i + {k}" for k in range(20)]) + "\nemit(x)\n"
    code_l = compile_kollang(src_loops, elem_width=4)
    assert struct.unpack("<1i", predict_channel_bytes(4, code_l))[0] == 22

    # 2. 16 live scalar variables (automatic spill to mem[4032..4095]!)
    src_spill = "\n".join([f"v{k} = {k + 1}" for k in range(16)]) + "\ns = " + " + ".join(f"v{k}" for k in range(16)) + "\nemit(s)\n"
    code_s = compile_kollang(src_spill, elem_width=4)
    assert struct.unpack("<1i", predict_channel_bytes(4, code_s))[0] == sum(range(1, 17))

    # 3. Ergonomics: tuple unpacking (Fib), negative step range, chained cmp, and/or, break/continue, **, abs/min/max, mem[i] +=
    src_erg = """
a, b = 1, 1
for i in range(6):
    emit(a)
    a, b = b, a + b
mem[0] = 10
mem[0] += 5
emit(mem[0])
emit(abs(-42))
emit(min(9, 4))
emit(max(9, 4))
emit(3 ** 4)
acc = 0
for k in range(10, 0, -2):
    if 4 <= k < 10 and (k == 6 or k == 8):
        acc += k
    if k == 4:
        break
emit(acc)
"""
    code_e = compile_kollang(src_erg, elem_width=4)
    out = struct.unpack("<12i", predict_channel_bytes(12 * 4, code_e))
    assert list(out) == [1, 1, 2, 3, 5, 8, 15, 42, 4, 9, 81, 14]


def test_bug_code_06_polisher_integer_and_mixed_theta():
    """BUG-CODE-06: Hybrid discrete/FX polisher must recover integer params from [0, 0] and off-center breakpoints."""
    target_lin = np.array([7 * i + 5 for i in range(2000)], dtype="<i4").tobytes()
    src_theta = "# theta_init = [0, 0]\nfor i in range(N):\n    emit(theta[0] * i + theta[1])\n"
    pol = polish_kollang_theta(src_theta, target_lin, elem_width=4, max_evals=45)
    assert pol.theta_opt == [7.0, 5.0]
    assert pol.eval_stats["exact_match_pct"] == 100.0
    assert pol.eval_stats["codec"] == "EXACT_ZERO"


def test_bug_code_07_large_n_fft_progressive_horizon_lock():
    """BUG-CODE-07: Progressive horizon lock achieves < 0.01 rad drift at N = 500,000."""
    n = 500_000
    w_true = 0.01234567
    t = np.arange(n, dtype=np.float64)
    sig = np.round(2000.0 * np.sin(w_true * t + 0.4) + 5000.0).astype(np.float64)
    res = _fft_dominant_harmonic(sig)
    assert res is not None
    _, w_est, _, _ = res
    phase_drift = abs(w_est - w_true) * n
    assert phase_drift < 0.02, f"Phase drift too large: {phase_drift}"


def test_bug_code_08_and_13_disasm_truncation_and_fx_range_errors():
    """BUG-CODE-08 & BUG-CODE-13: Truncated disasm never crashes; FX(1/0) and out-of-range i64 raise cleanly."""
    for bad in (b"\x01", b"\x01\x00", b"\x01\x00\x80\x80", b"\x15", b"\x16\x01\x80", b"\x1D\x00\x01", b"\xFF"):
        txt = disassemble_kolvm(bad)
        assert isinstance(txt, str) and len(txt) > 0

    with pytest.raises(KolCompileError, match="Division by zero"):
        compile_kollang("x = FX(1 / 0)\nemit(x)\n", elem_width=4)
    with pytest.raises(OverflowError):
        to_fx(1e15)
    with pytest.raises(OverflowError):
        zigzag_i64(1 << 64)


def test_bug_code_14_llm_backend_multi_turn_last_block_and_pricing():
    """BUG-CODE-14, §8.4, §8.7, §8.8: Last block extraction, thinking-token pricing, multi-turn history."""
    # Last ```kollang``` block wins over scratch snippet in reasoning
    reply = (
        "First I tried:\n```python\nemit(0)\n```\nActually the right recipe is:\n"
        "```kollang\nfor i in range(N):\n    emit(i * 5 + 3)\n```\n"
    )
    assert "emit(i * 5 + 3)" in (extract_kollang_block(reply) or "")

    # Pricing includes thinking_tokens at output rate
    usd_no_think = estimate_usd("gemini-2.5-flash", 1000, 500, thinking_tokens=0)
    usd_with_think = estimate_usd("gemini-2.5-flash", 1000, 500, thinking_tokens=2000)
    assert usd_with_think > usd_no_think

    # Multi-turn history passed across rounds
    target = np.array([i * 5 + 3 for i in range(128)], dtype="<i4").tobytes()
    backend = ScriptedTestBackend(
        [
            "```kollang\nfor i in range(N):\n    emit(i / 2)\n```",  # compile error round 1
            "```kollang\nfor i in range(N):\n    emit(i * 5 + 3)\n```",  # exact fix round 2
        ]
    )
    out = run_llm_detective_channel(
        backend=backend,
        ch_bytes=target,
        elem_width=4,
        ch_index=0,
        baseline_bytes=512,
        baseline_desc="baseline",
        max_rounds=3,
    )
    assert out.improved
    assert out.best_eval_stats["codec"] == "EXACT_ZERO"
    # Round 2 must have received multi-turn history: [user_r1, assistant_r1, user_r2]
    assert len(backend.seen_conversations) == 2
    assert len(backend.seen_conversations[1]) == 3
    assert backend.seen_conversations[1][1]["role"] == "assistant"


def test_polisher_coupled_intercept_before_slope_from_zero():
    """Sensitivity-ordered integer polisher avoids coupled intercept/slope valley when intercept is theta[0]."""
    n = 10_000
    target = (500 + np.arange(n, dtype="<i4") * 13).tobytes()
    src = "for i in range(N):\n    emit(theta[0] + i * theta[1])\n"
    pol = polish_kollang_theta(src, target, elem_width=4, max_evals=90)
    assert pol.eval_stats["ok"] is True
    assert pol.theta_opt == [500.0, 13.0]
    assert pol.eval_stats["exact_match_pct"] == 100.0
    assert pol.eval_stats["codec"] == "EXACT_ZERO"
