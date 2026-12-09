"""Build compact showcase `.kol` samples (including real malicious zip-bomb `.kol` attacks!)
for the zero-server "Kolmogorov X-Ray" browser app (`web/samples/`) and Wasm parity check.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
from pathlib import Path

import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from generate_corpus import DATA_DIR, generate_corpus
from kol.asm import Asm, Op, encode_u64
from kol.compressor import compress_file_classical

SAMPLES_DIR = REPO_ROOT / "web" / "samples"


def build_infinite_loop_attack_kol() -> bytes:
    """Craft a valid-header malicious `.kol` archive whose KolVM program is an infinite `JMP 0` loop."""
    # Program: 0000: JMP -2 (infinite loop!)
    pb = Asm()
    start = pb.pos
    # JMP back to start
    pb.code.append(Op.JMP)
    pb.code.append(0x03)  # ZigZag(-2) = 3 -> jumps back to byte 0 infinitely!
    code = pb.build()

    out = bytearray()
    out.extend(b"KOL1")
    out.append(0x01)  # version
    out.append(0x01)  # MODE_PROGRAM_RESIDUAL
    out.append(0x00)  # LIFT_NONE
    out.append(0x01)  # 1 channel
    out.extend(struct.pack("<Q", 64))  # claims 64 bytes
    out.extend(b"\x00" * 32)  # dummy sha
    out.extend(struct.pack("<I", 0))  # lift_param
    # Channel 0 block
    out.extend(encode_u64(64))  # ch_len
    out.append(1)  # elem_width
    out.append(0)  # EXACT_ZERO
    out.extend(encode_u64(len(code)))
    out.extend(code)
    out.extend(encode_u64(0))  # 0 residual bytes
    return bytes(out)


def build_100gb_zipbomb_header_kol() -> bytes:
    """Craft a 52-byte forged `.kol` archive claiming a 100 GB uncompressed payload."""
    out = bytearray()
    out.extend(b"KOL1")
    out.append(0x01)
    out.append(0x00)  # RAW_FALLBACK
    out.append(0x00)
    out.append(0x01)
    out.extend(struct.pack("<Q", 100 * 1024 * 1024 * 1024))  # 100 GB DoS claim!
    out.extend(b"\x00" * 32)
    out.extend(struct.pack("<I", 0))
    return bytes(out)


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    generate_corpus()
    zstd_c = zstd.ZstdCompressor(level=19)

    showcase = [
        ("t2_unseen_4ch_causal_telemetry.bin", "Tier 2: Unseen 4-Ch Causal Telemetry (200 KB)"),
        ("t3_iot_telemetry_ascii.csv", "Tier 3: Human-Readable IoT CSV (98.5 KB)"),
        ("t3_iot_weather_station_5ch.bin", "Tier 3: 5-Ch Weather Station Binary (200 KB)"),
        ("t2_unseen_custom_lcg.bin", "Tier 2: Unseen LCG PRNG (100 KB)"),
        ("t2_unseen_dual_harmonic_noisy.bin", "Tier 2: Noisy Dual Harmonic Wave (100 KB)"),
        ("t4_crypto_random_noise.bin", "Tier 4: Honest Negative Control — Crypto Noise (100 KB)"),
    ]

    manifest = []
    for fname, title in showcase:
        src = DATA_DIR / fname
        raw = src.read_bytes()
        kol_name = Path(fname).stem + ".kol"
        kol_path = SAMPLES_DIR / kol_name
        run = compress_file_classical(src, kol_path, enable_csv_lift=True)
        z_sz = len(zstd_c.compress(raw))
        manifest.append(
            {
                "title": title,
                "kol_file": kol_name,
                "original_name": fname,
                "is_attack": False,
                "raw_bytes": len(raw),
                "zstd19_bytes": z_sz,
                "archive_bytes": run.pack_stats["archive_bytes"],
                "expected_sha256": hashlib.sha256(raw).hexdigest(),
                "lift_mode": run.lift_mode,
                "solvers": run.chosen_solvers,
            }
        )

    # Add two real adversarial security demos!
    inf_kol = build_infinite_loop_attack_kol()
    (SAMPLES_DIR / "attack_infinite_loop.kol").write_bytes(inf_kol)
    manifest.append(
        {
            "title": "ATTACK: Infinite-Loop Halting Bomb (.kol)",
            "kol_file": "attack_infinite_loop.kol",
            "original_name": "malicious.bin",
            "is_attack": True,
            "raw_bytes": 64,
            "zstd19_bytes": 64,
            "archive_bytes": len(inf_kol),
            "expected_sha256": "",
            "lift_mode": "none",
            "solvers": [],
        }
    )

    bomb_kol = build_100gb_zipbomb_header_kol()
    (SAMPLES_DIR / "attack_100gb_header_bomb.kol").write_bytes(bomb_kol)
    manifest.append(
        {
            "title": "ATTACK: Forged 100 GB Zip-Bomb Header (.kol)",
            "kol_file": "attack_100gb_header_bomb.kol",
            "original_name": "bomb.bin",
            "is_attack": True,
            "raw_bytes": 100 * 1024 * 1024 * 1024,
            "zstd19_bytes": 0,
            "archive_bytes": len(bomb_kol),
            "expected_sha256": "",
            "lift_mode": "none",
            "solvers": [],
        }
    )

    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Built {len(manifest)} showcase + attack `.kol` samples in {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
