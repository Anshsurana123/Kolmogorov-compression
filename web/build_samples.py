"""Build showcase `.kol` samples (including real third-party ERA5 weather + 5 real security attack PoCs!)
for the zero-server "Kolmogorov X-Ray" browser app (`web/samples/`) and Wasm parity check.
"""

from __future__ import annotations

import hashlib
import json
import struct
import sys
import tempfile
from pathlib import Path

import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from generate_corpus import DATA_DIR, generate_corpus
from kol.asm import Asm, Op, encode_u64
from kol.compressor import compress_file_classical, measure_halt_only_archive

SAMPLES_DIR = REPO_ROOT / "web" / "samples"
THIRD_PARTY_DIR = REPO_ROOT / "benchmarks" / "data" / "third_party"


def build_infinite_loop_attack_kol() -> bytes:
    """Valid-header malicious `.kol` archive whose KolVM program is an infinite `JMP -2` loop."""
    pb = Asm()
    pb.code.append(Op.JMP)
    pb.code.append(0x03)  # ZigZag(-2) = 3 -> jumps back to byte 0 infinitely
    code = pb.build()

    out = bytearray()
    out.extend(b"KOL1")
    out.extend(bytes([1, 1, 0, 1]))
    out.extend(struct.pack("<Q", 64))
    out.extend(bytes(36))
    out.extend(encode_u64(64))
    out.extend(bytes([1, 0]))
    out.extend(encode_u64(len(code)))
    out.extend(code)
    out.extend(encode_u64(0))
    return bytes(out)


def build_100gb_zipbomb_header_kol() -> bytes:
    """52-byte forged `.kol` archive claiming a 100 GB uncompressed payload."""
    out = bytearray(b"KOL1" + bytes([1, 0, 0, 1]))
    out.extend(struct.pack("<Q", 100 * 1024 * 1024 * 1024))
    out.extend(bytes(36))
    return bytes(out)


def build_overflow_64_poc_kol() -> bytes:
    """BUG-SEC-01 regression PoC: 64-bit `pos + prog_len` varint wrap attack."""
    hdr = bytearray(b"KOL1" + bytes([1, 1, 0, 1]) + struct.pack("<Q", 16) + bytes(36))
    body = bytearray()
    body.extend(encode_u64(16))
    body.extend(bytes([1, 0]))
    body.extend(encode_u64((1 << 64) - 11))
    body.extend(bytes(32))
    return bytes(hdr + body)


def build_overflow_wasm32_poc_kol() -> bytes:
    """BUG-SEC-02 regression PoC: 32-bit Wasm `pos + prog_len` wrap (`0xFFFF_FFF0`)."""
    hdr = bytearray(b"KOL1" + bytes([1, 1, 0, 1]) + struct.pack("<Q", 16) + bytes(36))
    body = bytearray()
    body.extend(encode_u64(16))
    body.extend(bytes([1, 0]))
    body.extend(encode_u64(0xFFFF_FFF0))
    body.extend(bytes(64))
    return bytes(hdr + body)


def build_readch_wasm32_poc_kol() -> bytes:
    """BUG-SEC-03 regression PoC: 32-bit Wasm `READ_CH_I32LE` offset wrap (`0x3FFF_FFFF`)."""
    ch1_code = bytearray()
    ch1_code.extend(bytes([Op.LOAD_IMM, 1]) + encode_u64(0x3FFF_FFFF * 2))
    ch1_code.extend(bytes([Op.READ_CH_I32LE, 2, 0, 1, Op.HALT]))
    hdr = bytearray(b"KOL1" + bytes([1, 1, 1, 2]) + struct.pack("<Q", 8) + bytes(36))
    body = bytearray()
    body.extend(encode_u64(4) + bytes([4, 0]) + encode_u64(1) + bytes([Op.HALT]) + encode_u64(0))
    body.extend(encode_u64(4) + bytes([4, 0]) + encode_u64(len(ch1_code)) + ch1_code + encode_u64(0))
    return bytes(hdr + body)


def main() -> None:
    SAMPLES_DIR.mkdir(parents=True, exist_ok=True)
    generate_corpus()
    zstd_c = zstd.ZstdCompressor(level=19)

    # Load optional EXP-009 specialized codec numbers (FLAC -12 / WavPack -3) if already generated
    exp9_path = REPO_ROOT / "evidence" / "runs" / "EXP-009_attribution_and_codecs.json"
    exp9_sig: dict[str, tuple[str, int]] = {}
    if exp9_path.exists():
        e9 = json.loads(exp9_path.read_text(encoding="utf-8"))
        for r in e9.get("section1_third_party_attribution", {}).get("view2_quantized_columnar", []):
            sig = r.get("specialized_signal_codecs") or {}
            wv = sig.get("best_wavpack3_bytes")
            fl = sig.get("best_flac12_bytes")
            if wv or fl:
                cands = [(v, lbl) for v, lbl in ((fl, "FLAC -12"), (wv, "WavPack -3")) if v is not None]
                best_v, best_l = min(cands)
                if r["name"] == "mitbih_rec100_30k_i32_bin":
                    exp9_sig["mitbih_rec100_30k_212.kol"] = (best_l, best_v)
                elif r["name"] == "boston_weather_2025_i32_bin":
                    exp9_sig["openmeteo_boston_2025_cmin.kol"] = (f"{best_l} (6ch PCM)", best_v)
                    exp9_sig["openmeteo_boston_2025_cfull.kol"] = (f"{best_l} (6ch PCM)", best_v)
        for r in e9.get("section2_core_corpus_attribution", []):
            sig = r.get("specialized_signal_codecs") or {}
            wv = sig.get("best_wavpack3_bytes")
            fl = sig.get("best_flac12_bytes")
            if wv or fl:
                cands = [(v, lbl) for v, lbl in ((fl, "FLAC -12"), (wv, "WavPack -3")) if v is not None]
                best_v, best_l = min(cands)
                stem = r["filename"].rsplit(".", 1)[0] + ".kol"
                exp9_sig[stem] = (best_l, best_v)

    showcase: list[tuple[Path, str, str, bool]] = []
    # Real genuine third-party weather CSV (both C_minimal zero-Zstd AND C_full!)
    om_path = THIRD_PARTY_DIR / "openmeteo_boston_2025.csv"
    if om_path.exists():
        showcase.append((om_path, "openmeteo_boston_2025_cmin.kol", "Tier 3 (Real 3rd-Party): Open-Meteo Boston 2025 CSV (C_minimal, 403 KB)", False))
        showcase.append((om_path, "openmeteo_boston_2025_cfull.kol", "Tier 3 (Real 3rd-Party): Open-Meteo Boston 2025 CSV (C_full, 403 KB)", True))

    # Genuine 0%-VM third-party hospital ECG (first 30k 2-ch 12-bit 212 frames = 90 KB raw!)
    ecg_path = THIRD_PARTY_DIR / "mitbih_record100.dat"
    tmp_dir_obj = tempfile.TemporaryDirectory(prefix="kol_samples_tmp_")
    tmp_dir = Path(tmp_dir_obj.name)
    if ecg_path.exists():
        ecg_30k = tmp_dir / "mitbih_rec100_30k_212.dat"
        ecg_30k.write_bytes(ecg_path.read_bytes()[:90_000])
        showcase.append((ecg_30k, "mitbih_rec100_30k_212.kol", "Tier 3 (Real 3rd-Party, L3 KolVM-CL): PhysioNet MIT-BIH ECG 212 (90 KB)", False))

    showcase.extend(
        [
            (DATA_DIR / "t2_unseen_4ch_causal_telemetry.bin", "t2_unseen_4ch_causal_telemetry.kol", "Tier 2: Unseen 4-Ch Causal Telemetry (200 KB)", False),
            (DATA_DIR / "t3_iot_telemetry_ascii.csv", "t3_iot_telemetry_ascii.kol", "Tier 2b: Synthetic IoT CSV (98.5 KB)", False),
            (DATA_DIR / "t3_iot_weather_station_5ch.bin", "t3_iot_weather_station_5ch.kol", "Tier 2b: 5-Ch Weather Station Binary (200 KB)", False),
            (DATA_DIR / "t2_unseen_custom_lcg.bin", "t2_unseen_custom_lcg.kol", "Tier 2: Unseen LCG PRNG (100 KB)", False),
            (DATA_DIR / "t2_unseen_dual_harmonic_noisy.bin", "t2_unseen_dual_harmonic_noisy.kol", "Tier 2: Noisy Dual Harmonic Wave (100 KB)", False),
            (DATA_DIR / "t4_crypto_random_noise.bin", "t4_crypto_random_noise.kol", "Tier 4: Honest Negative Control — Crypto Noise (100 KB)", False),
        ]
    )

    manifest = []
    for src, kol_name, title, allow_zstd in showcase:
        raw = src.read_bytes()
        kol_path = SAMPLES_DIR / kol_name
        run = compress_file_classical(src, kol_path, enable_csv_lift=True, allow_zstd=allow_zstd)
        halt_st = measure_halt_only_archive(src, tmp_dir / f"{kol_name}.halt", enable_csv_lift=True, allow_zstd=allow_zstd)
        arc_b = int(run.pack_stats["archive_bytes"])
        halt_b = int(halt_st["archive_bytes"])
        vm_save = max(0, halt_b - arc_b)
        vm_pct = round(100.0 * vm_save / max(halt_b, 1), 2)
        z_sz = len(zstd_c.compress(raw))
        spec_lbl, spec_b = exp9_sig.get(kol_name, ("", 0))
        manifest.append(
            {
                "title": title,
                "kol_file": kol_name,
                "original_name": src.name,
                "is_attack": False,
                "requires_zstd": allow_zstd,
                "raw_bytes": len(raw),
                "zstd19_bytes": z_sz,
                "archive_bytes": arc_b,
                "halt_only_bytes": halt_b,
                "vm_program_savings_bytes": vm_save,
                "vm_program_share_pct": vm_pct,
                "specialized_baseline_label": spec_lbl,
                "specialized_baseline_bytes": spec_b,
                "expected_sha256": hashlib.sha256(raw).hexdigest(),
                "lift_mode": run.lift_mode,
                "solvers": run.chosen_solvers,
            }
        )
    tmp_dir_obj.cleanup()

    attacks = [
        ("attack_infinite_loop.kol", "ATTACK: Infinite-Loop Halting Bomb (.kol)", build_infinite_loop_attack_kol(), 64),
        ("attack_100gb_header_bomb.kol", "ATTACK: Forged 100 GB Zip-Bomb Header (.kol)", build_100gb_zipbomb_header_kol(), 100 * 1024**3),
        ("attack_overflow_64.kol", "ATTACK: BUG-SEC-01 64-bit Varint Slice Wrap (.kol)", build_overflow_64_poc_kol(), 16),
        ("attack_overflow_wasm32.kol", "ATTACK: BUG-SEC-02 Wasm32 Varint Slice Wrap (.kol)", build_overflow_wasm32_poc_kol(), 16),
        ("attack_readch_wasm32.kol", "ATTACK: BUG-SEC-03 Wasm32 READ_CH Offset Wrap (.kol)", build_readch_wasm32_poc_kol(), 8),
    ]
    for fname, title, blob, raw_sz in attacks:
        (SAMPLES_DIR / fname).write_bytes(blob)
        manifest.append(
            {
                "title": title,
                "kol_file": fname,
                "original_name": "malicious.bin",
                "is_attack": True,
                "requires_zstd": False,
                "raw_bytes": raw_sz,
                "zstd19_bytes": 0,
                "archive_bytes": len(blob),
                "expected_sha256": "",
                "lift_mode": "none",
                "solvers": [],
            }
        )

    (SAMPLES_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"Built {len(manifest)} showcase + attack `.kol` samples in {SAMPLES_DIR}")


if __name__ == "__main__":
    main()
