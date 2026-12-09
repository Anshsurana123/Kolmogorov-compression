"""Unit & integration tests for Phase 1 Python->Rust KolVM automated pipeline."""

from __future__ import annotations

import hashlib
import math
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from kol.compressor import compress_file_classical
from kol.lifter import detect_best_i32_stride
from kol.microscope import try_detect_lcg_u32, try_detect_rec2_u32


def test_lcg_and_rec2_detectors():
    # Unseen custom LCG
    st = 0x9E37_79B9
    a, c = 1103515245, 12345
    seq = []
    for _ in range(100):
        seq.append(st)
        st = (a * st + c) & 0xFFFF_FFFF
    got = try_detect_lcg_u32(np.array(seq, dtype=np.uint32))
    assert got == (0x9E37_79B9, a, c)

    # Fibonacci mod 2^32
    fib = [1, 1]
    for _ in range(98):
        fib.append((fib[-1] + fib[-2]) & 0xFFFF_FFFF)
    got_f = try_detect_rec2_u32(np.array(fib, dtype=np.uint32))
    assert got_f == (1, 1, 1, 1, 0)


def test_stride_detector_recovers_3ch_binary_frame():
    n = 2000
    i = np.arange(n, dtype=np.int32)
    ch0 = 1_700_000_000 + i * 100
    ch1 = (1000.0 * np.sin(0.03 * i) + 2500.0).astype(np.int32)
    ch2 = ((ch1.astype(np.int64) * ch1.astype(np.int64)) // 1000).astype(np.int32)
    raw = np.column_stack([ch0, ch1, ch2]).astype("<i4").tobytes()
    assert detect_best_i32_stride(raw) == 3


def test_end_to_end_automated_causal_and_boosting(tmp_path: Path):
    # 2-harmonic wave + dense noise -> should compress >5x automatically & SHA-256 bit-exact!
    rng = np.random.default_rng(42)
    n = 4000
    idx = np.arange(n, dtype=np.float64)
    sig = (
        4000
        + 1500 * np.sin(0.0173 * idx + 0.4)
        + 600 * np.sin(0.0519 * idx - 1.1)
        + rng.integers(-3, 4, size=n)
    ).astype("<i4")
    f_in = tmp_path / "dual_wave.bin"
    f_kol = tmp_path / "dual_wave.kol"
    f_in.write_bytes(sig.tobytes())

    run = compress_file_classical(f_in, f_kol)
    assert run.pack_stats["sha256_verified"] is True
    assert run.pack_stats["archive_bytes"] < len(sig.tobytes()) // 5
    assert "boost" in run.chosen_solvers[0]["solver"]


def test_early_exit_crypto_random(tmp_path: Path):
    # High-entropy SHA-256 CTR stream -> must early-exit with exact +52 B overhead!
    chunks = [hashlib.sha256(f"blk-{i}".encode()).digest() for i in range(400)]
    raw = b"".join(chunks)
    f_in = tmp_path / "crypto.bin"
    f_kol = tmp_path / "crypto.kol"
    f_in.write_bytes(raw)

    run = compress_file_classical(f_in, f_kol)
    assert run.early_exited is True
    assert run.pack_stats["mode"] == "RAW_FALLBACK"
    assert run.pack_stats["archive_bytes"] == len(raw) + 52
