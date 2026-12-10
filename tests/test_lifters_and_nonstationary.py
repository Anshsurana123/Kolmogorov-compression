"""End-to-end tests for Universal Table/Binary Lifters, Non-Stationary Solvers, and Solver Resilience.

Verifies bit-exact SHA-256 reconstruction AND strict compression improvement over `zstd -19` across
every real-world dialect & hostile scenario cataloged in `failed.md`!
"""

from __future__ import annotations

import math
import struct
import sys
from pathlib import Path

import numpy as np
import pytest
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from kol.compressor import compress_file_classical

ZSTD19 = zstd.ZstdCompressor(level=19)


def _assert_beats_zstd(tmp_path: Path, name: str, raw: bytes, allow_zstd: bool = True) -> dict:
    p_in = tmp_path / f"{name}.in"
    p_kol = tmp_path / f"{name}.kol"
    p_in.write_bytes(raw)
    run = compress_file_classical(p_in, p_kol, enable_csv_lift=True, allow_zstd=allow_zstd)
    assert run.pack_stats["sha256_verified"] is True
    z_b = len(ZSTD19.compress(raw))
    kol_b = run.pack_stats["archive_bytes"]
    assert kol_b < z_b, f"{name}: Kol ({kol_b} B) failed to beat zstd-19 ({z_b} B)"
    return run.pack_stats


def test_realworld_table_dialects_and_reversed_causal_dag(tmp_path: Path):
    """Covers floats, ISO-8601, i64 ms, UTF-8 headers, semicolon, missing cells, leading zeros, fixed-ws, reversed DAG."""
    n = 1500
    t = np.arange(n, dtype=np.float64)
    rng = np.random.default_rng(123)

    # 1. Floats + ISO-8601 + UTF-8 header + missing cell
    from datetime import datetime, timedelta

    t0 = datetime(2026, 4, 1, 0, 0)
    rows = ["# weather export\ntime,temp (°C),hum (%)\n"]
    for i in range(n):
        ts = (t0 + timedelta(hours=i)).strftime("%Y-%m-%dT%H:%M")
        temp = "" if i == 333 else f"{21.0 + 6.0 * math.sin(i * 0.02):.1f}"
        hum = f"{55.0 - 10.0 * math.sin(i * 0.02):.1f}"
        rows.append(f"{ts},{temp},{hum}\n")
    _assert_beats_zstd(tmp_path, "utf8_iso_float_missing", "".join(rows).encode("utf-8"), allow_zstd=False)

    # 2. Semicolon + 64-bit Unix ms + leading-zero sensor ID
    rows_semi = ["id;epoch_ms;val\n"] + [f"007;{1733745123000 + i * 1000};{500 + i * 3}\n" for i in range(n)]
    _assert_beats_zstd(tmp_path, "semi_i64_lead0", "".join(rows_semi).encode("ascii"), allow_zstd=False)

    # 3. Fixed-width whitespace-aligned table with frequent '  MM' (NOAA style)
    rows_ws = ["#YY  MM DD hh mm  WSPD  GST\n"]
    for i in range(n):
        wspd = 5.0 + 2.0 * math.sin(i * 0.03)
        gst = "  MM" if (i % 6 != 0) else f"{wspd + 1.2:4.1f}"
        rows_ws.append(f"2026 04 {(i // 144) + 1:02d} {(i % 144) // 6:02d} {(i % 6) * 10:02d} {wspd:5.1f} {gst:>4}\n")
    _assert_beats_zstd(tmp_path, "noaa_fixed_ws", "".join(rows_ws).encode("ascii"), allow_zstd=False)

    # 4. Reversed causal column order: Power BEFORE Voltage & Current
    v = np.round(3300 + 400 * np.sin(0.02 * t) + rng.integers(-2, 3, size=n)).astype(np.int64)
    cur = np.round(1200 + 300 * np.sin(0.008 * t) + rng.integers(-2, 3, size=n)).astype(np.int64)
    p = (v * cur) // 1000 + 25
    rows_rev = ["power_mW,voltage_mV,current_mA\n"] + [f"{p[k]},{v[k]},{cur[k]}\n" for k in range(n)]
    st = _assert_beats_zstd(tmp_path, "reversed_causal", "".join(rows_rev).encode("ascii"), allow_zstd=False)
    assert st["archive_bytes"] < 2500


def test_framed_binary_wav_be_float_mixed_struct_and_12bit_adc(tmp_path: Path):
    """Covers 44B/46B headers, i16 PCM, f32/f64, Big-Endian, 15B mixed struct, 8-ch frame, 12-bit ADC 212."""
    n = 4000
    idx = np.arange(n, dtype=np.int64)
    t = idx.astype(np.float64)
    rng = np.random.default_rng(456)

    # 1. 44B and 46B WAV-like headers
    sine = np.round(5000 + 2000 * np.sin(0.02 * t)).astype("<i4").tobytes()
    hdr44 = b"RIFF" + struct.pack("<I", len(sine) + 36) + b"WAVEfmt " + bytes(28)
    assert _assert_beats_zstd(tmp_path, "wav_44", hdr44 + sine, allow_zstd=False)["archive_bytes"] < 600
    assert _assert_beats_zstd(tmp_path, "wav_46", hdr44 + b"\x00\x00" + sine, allow_zstd=False)["archive_bytes"] < 1200

    # 2. 16-bit PCM, IEEE-754 f32 & f64, Big-Endian i32
    pcm16 = np.round(12000 * np.sin(0.05 * t) + rng.normal(0, 3, size=n)).astype("<i2").tobytes()
    _assert_beats_zstd(tmp_path, "pcm16", pcm16, allow_zstd=False)
    _assert_beats_zstd(tmp_path, "f32_sine", (50.0 + 20.0 * np.sin(0.02 * t)).astype("<f4").tobytes())
    _assert_beats_zstd(tmp_path, "f64_sine", (50.0 + 20.0 * np.sin(0.02 * t)).astype("<f8").tobytes())
    assert _assert_beats_zstd(tmp_path, "be_ramp", (1000 + idx * 17).astype(">i4").tobytes(), allow_zstd=False)["archive_bytes"] < 250

    # 3. Mixed 15-byte struct (i64, i16, u8, f32)
    mixed = bytearray()
    for k in range(2000):
        mixed.extend(struct.pack("<qhbf", 1733745123000 + k * 1000, 2200 + (k % 100), 1, 3.3 + 0.1 * math.sin(k * 0.02)))
    _assert_beats_zstd(tmp_path, "mixed_15b", bytes(mixed))

    # 4. 12-bit signed ADC packed pairs (MIT-BIH 212 format)
    s0 = np.round(200 * np.sin(0.05 * t) + rng.integers(-2, 3, size=n)).astype(np.int32)
    s1 = np.round(-150 * np.sin(0.05 * t) + rng.integers(-2, 3, size=n)).astype(np.int32)
    packed212 = bytearray()
    for a, b in zip(s0, s1):
        ua, ub = int(a) & 0xFFF, int(b) & 0xFFF
        packed212.extend([ua & 0xFF, ((ua >> 8) & 0xF) | (((ub >> 8) & 0xF) << 4), ub & 0xFF])
    _assert_beats_zstd(tmp_path, "adc_212", bytes(packed212), allow_zstd=False)


def test_nonstationary_signals_and_solver_resilience(tmp_path: Path):
    """Covers chirp, regime switch (i=3741), damped exp, packet drop, LCG bitflip@0, even Fib, LCG-64."""
    n = 6000
    idx = np.arange(n, dtype=np.int64)
    t = idx.astype(np.float64)
    rng = np.random.default_rng(789)

    # Chirp, off-quantile regime switch, damped exp, single packet drop
    chirp = np.round(5000 + 2000 * np.sin((0.005 + 0.000002 * t) * t)).astype("<i4").tobytes()
    _assert_beats_zstd(tmp_path, "chirp", chirp, allow_zstd=False)

    regime = (np.where(idx < 2241, 2000 + 2 * idx, 18000 - 3 * (idx - 2241)) + rng.integers(-2, 3, size=n)).astype("<i4").tobytes()
    _assert_beats_zstd(tmp_path, "regime_switch", regime, allow_zstd=False)

    damped = np.round(5000 + 4000 * np.exp(-t / 1200.0) * np.sin(0.04 * t)).astype("<i4").tobytes()
    assert _assert_beats_zstd(tmp_path, "damped_exp", damped, allow_zstd=False)["archive_bytes"] < 400

    pdrop = np.round(5000 + 2000 * np.sin(0.05 * np.where(idx < 2741, t, t + 1.0))).astype("<i4").tobytes()
    assert _assert_beats_zstd(tmp_path, "packet_drop", pdrop, allow_zstd=False)["archive_bytes"] < 500

    # LCG with bitflip at i=0, even Fibonacci, 64-bit LCG
    lcg = np.empty(n, dtype=np.uint32)
    st = 0x12345678
    for k in range(n):
        lcg[k] = st
        st = (1664525 * st + 1013904223) & 0xFFFF_FFFF
    lcg[0] ^= 1
    assert _assert_beats_zstd(tmp_path, "lcg_flip0", lcg.astype("<u4").tobytes(), allow_zstd=False)["archive_bytes"] < 250

    efib = np.empty(n, dtype=np.uint32)
    a, b = 2, 2
    for k in range(n):
        efib[k] = a
        a, b = b, (a + b) & 0xFFFF_FFFF
    assert _assert_beats_zstd(tmp_path, "even_fib", efib.astype("<u4").tobytes(), allow_zstd=False)["archive_bytes"] < 250

    lcg64 = np.empty(n // 2, dtype=np.uint64)
    s64 = 0x123456789ABCDEF1
    for k in range(n // 2):
        lcg64[k] = s64
        s64 = (6364136223846793005 * s64 + 1442695040888963407) & 0xFFFF_FFFF_FFFF_FFFF
    assert _assert_beats_zstd(tmp_path, "lcg64", lcg64.astype("<u8").tobytes(), allow_zstd=False)["archive_bytes"] < 250


def test_mdl_layout_guard_prevents_false_multichannel_split_on_bitwise_xor(tmp_path: Path):
    """Verify the End-to-End MDL Layout Guard stops heuristic multi-channel binary splitting
    from degrading 1-channel periodic bitwise streams (`(i*13) ^ (i>>2) + 500 + 1% glitches`,
    which previously falsely split into 4 channels at 2,811 B vs 2,094 B 1-ch HALT)."""
    from kol.compressor import measure_halt_only_archive

    rng = np.random.default_rng(20261210)
    n = 10_000
    idx = np.arange(n, dtype=np.int64)
    y = ((idx * 13) ^ (idx >> 2)) + 500
    mask = rng.random(n) < 0.01
    y[mask] += rng.integers(-500, 501, size=int(np.sum(mask)))
    raw = y.astype("<i4").tobytes()

    p_in = tmp_path / "bitwise_xor.bin"
    p_kol = tmp_path / "bitwise_xor.kol"
    p_halt = tmp_path / "bitwise_xor_halt.kol"
    p_in.write_bytes(raw)

    run = compress_file_classical(p_in, p_kol, enable_csv_lift=False, allow_zstd=True)
    halt_st = measure_halt_only_archive(p_in, p_halt, enable_csv_lift=False, allow_zstd=True)

    assert run.pack_stats["sha256_verified"] is True
    assert halt_st["sha256_verified"] is True
    # Must NOT suffer the pre-fix 2,811 B 4-channel regression; strictly <= 1-ch HALT!
    assert run.pack_stats["archive_bytes"] <= halt_st["archive_bytes"]
    assert run.pack_stats["archive_bytes"] <= 2150
    assert run.num_channels == 1
