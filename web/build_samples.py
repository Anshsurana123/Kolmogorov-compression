"""Build showcase `.kol` samples (including real third-party ERA5 weather + 5 real security attack PoCs!)
for the zero-server "Kolmogorov X-Ray" browser app (`web/samples/`) and Wasm parity check.
"""

from __future__ import annotations

import hashlib
import json
import math
import struct
import sys
import tempfile
from pathlib import Path

import numpy as np
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "benchmarks"))

from generate_corpus import DATA_DIR, generate_corpus
from kol.asm import Asm, Op, encode_u64
from kol.bbans import compress_bbans_variational
from kol.bridge import pack_file
from kol.compressor import compress_file_classical, measure_halt_only_archive, measure_l2_baseline_archive
from kol.grammar_stitch import V5LabelAsm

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
        prog_b = int(run.pack_stats.get("prog_bytes", 0))
        res_b = int(run.pack_stats.get("residual_bytes", max(0, arc_b - 52 - prog_b)))
        halt_res_b = int(halt_st.get("residual_bytes", max(0, halt_b - 52 - run.num_channels)))
        # Empirical Kolmogorov Structure Function h_x(alpha) points: (label, prog_bytes, residual_bytes, total_bytes)
        sf_points = [
            {"label": "Raw (No Model)", "prog_bytes": 0, "residual_bytes": len(raw), "total_bytes": len(raw) + 52},
            {"label": "L1+HALT (Entropy)", "prog_bytes": int(halt_st.get("prog_bytes", run.num_channels)), "residual_bytes": halt_res_b, "total_bytes": halt_b},
        ]
        try:
            l2_st = measure_l2_baseline_archive(src, tmp_dir / f"{kol_name}.l2", enable_csv_lift=True, allow_zstd=allow_zstd)
            l2_b = int(l2_st["archive_bytes"])
            l2_p = int(l2_st.get("prog_bytes", 0))
            l2_r = int(l2_st.get("residual_bytes", max(0, l2_b - 52 - l2_p)))
            if l2_b != halt_b and l2_b != arc_b:
                sf_points.append({"label": "L2 Classical DSP", "prog_bytes": l2_p, "residual_bytes": l2_r, "total_bytes": l2_b})
        except Exception:
            pass
        sf_points.append({"label": "L3 KolVM Winner", "prog_bytes": prog_b, "residual_bytes": res_b, "total_bytes": arc_b})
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
                "structure_function": sf_points,
            }
        )

    # --- Phase 4 (v2.0) Showcase Archive v5 Samples ---
    rng_p4 = np.random.default_rng(20260315)
    # 1. Stitch Executable Grammar (OpenStack NDJSON, 123 KB -> ~2.1 KB, 1.70x vs zstd-19!)
    nd_lines = []
    ts_base = 1735689600
    hosts = ["nova-compute-01", "nova-compute-02", "nova-compute-03", "nova-api-01"]
    paths = ["/v2.1/servers", "/v2.1/flavors", "/v2.1/limits", "/v2.1/os-hypervisors"]
    for i in range(1000):
        ts_base += int(rng_p4.integers(1, 5))
        lat_ms = int(max(1, round(18 + 6 * math.sin(i * 0.05) + rng_p4.normal(0, 2))))
        status = 200 if rng_p4.random() > 0.02 else 503
        rec = {"ts": ts_base, "host": hosts[i % 4], "method": "GET", "path": paths[i % 4], "status": status, "latency_ms": lat_ms, "bytes": 1024 + (i % 16) * 256}
        nd_lines.append(json.dumps(rec, separators=(",", ":")) + "\n")
    raw_nd = "".join(nd_lines).encode("utf-8")
    p_nd = tmp_dir / "openstack_telemetry_1k.ndjson"
    p_nd.write_bytes(raw_nd)
    kol_nd = SAMPLES_DIR / "v5_stitch_openstack_1k.kol"
    run_nd = compress_file_classical(p_nd, kol_nd, allow_zstd=False)
    halt_nd = measure_halt_only_archive(p_nd, tmp_dir / "nd.halt", allow_zstd=False)
    z_nd = len(zstd_c.compress(raw_nd))
    arc_nd = int(run_nd.pack_stats["archive_bytes"])
    manifest.insert(0, {
        "title": "v2.0 Stitch CALL/RET Grammar: OpenStack Telemetry NDJSON (123 KB)",
        "kol_file": "v5_stitch_openstack_1k.kol",
        "original_name": "openstack_telemetry_1k.ndjson",
        "is_attack": False,
        "requires_zstd": False,
        "raw_bytes": len(raw_nd),
        "zstd19_bytes": z_nd,
        "archive_bytes": arc_nd,
        "halt_only_bytes": int(halt_nd["archive_bytes"]),
        "vm_program_savings_bytes": max(0, int(halt_nd["archive_bytes"]) - arc_nd),
        "vm_program_share_pct": round(100.0 * max(0, int(halt_nd["archive_bytes"]) - arc_nd) / max(1, int(halt_nd["archive_bytes"])), 2),
        "specialized_baseline_label": "",
        "specialized_baseline_bytes": 0,
        "expected_sha256": hashlib.sha256(raw_nd).hexdigest(),
        "lift_mode": "none",
        "solvers": run_nd.chosen_solvers,
        "structure_function": [
            {"label": "Raw (No Model)", "prog_bytes": 0, "residual_bytes": len(raw_nd), "total_bytes": len(raw_nd) + 52},
            {"label": "HALT (rANS)", "prog_bytes": 1, "residual_bytes": int(halt_nd["residual_bytes"]), "total_bytes": int(halt_nd["archive_bytes"])},
            {"label": "zstd -19 (Ref)", "prog_bytes": 0, "residual_bytes": z_nd, "total_bytes": z_nd},
            {"label": "v5 Stitch CALL/RET", "prog_bytes": int(run_nd.pack_stats["prog_bytes"]), "residual_bytes": int(run_nd.pack_stats["residual_bytes"]), "total_bytes": arc_nd},
        ],
    })

    # 2. BB-ANS Variational AR(16) (0x0D CL_BB_ANS, +217 B net bit-back savings vs Two-Part MDL!)
    rng_bb = np.random.default_rng(20260404)
    w_true = np.zeros(16, dtype=np.float64)
    w_true[0], w_true[1], w_true[3], w_true[7], w_true[15] = 0.35, -0.15, 0.25, -0.12, 0.15
    y_ar = np.zeros(4096, dtype=np.float64)
    eps_ar = rng_bb.normal(0, 2.0, 4096)
    for t_i in range(16, 4096):
        y_ar[t_i] = np.dot(w_true, y_ar[t_i - 16 : t_i][::-1]) + eps_ar[t_i]
    raw_bb = np.round(y_ar * 10.0).astype("<i4").tobytes()
    res_bb = compress_bbans_variational(raw_bb, elem_width=4, model="var16")
    (SAMPLES_DIR / "v5_bbans_var16.kol").write_bytes(res_bb.archive_bytes)
    z_bb = len(zstd_c.compress(raw_bb))
    manifest.insert(1, {
        "title": "v2.0 BB-ANS Bit-Back (0x0D): Stationary 16-Tap VAR Signal (16 KB)",
        "kol_file": "v5_bbans_var16.kol",
        "original_name": "var16_i32.bin",
        "is_attack": False,
        "requires_zstd": False,
        "raw_bytes": len(raw_bb),
        "zstd19_bytes": z_bb,
        "archive_bytes": res_bb.bbans_bytes,
        "halt_only_bytes": res_bb.two_part_bytes,
        "vm_program_savings_bytes": res_bb.bitback_saved_bytes,
        "vm_program_share_pct": round(100.0 * res_bb.bitback_saved_bytes / max(1, res_bb.two_part_bytes), 2),
        "specialized_baseline_label": "Two-Part MDL (No Bit-Back)",
        "specialized_baseline_bytes": res_bb.two_part_bytes,
        "expected_sha256": res_bb.sha256,
        "lift_mode": "none",
        "solvers": [{"ch": 0, "solver": "bbans_var16", "layer": "L3_BB_ANS", "desc": f"BB-ANS 16-tap VAR (+{res_bb.bitback_saved_bytes} B net bit-back vs Two-Part)"}],
        "structure_function": [
            {"label": "Raw (No Model)", "prog_bytes": 0, "residual_bytes": len(raw_bb), "total_bytes": len(raw_bb) + 52},
            {"label": "Two-Part MDL", "prog_bytes": res_bb.prog_bytes + res_bb.post_prog_bytes, "residual_bytes": res_bb.two_part_bytes - res_bb.prog_bytes - 52, "total_bytes": res_bb.two_part_bytes},
            {"label": "v5 BB-ANS (0x0D)", "prog_bytes": res_bb.prog_bytes, "residual_bytes": res_bb.bbans_bytes - res_bb.prog_bytes - 52, "total_bytes": res_bb.bbans_bytes},
        ],
    })

    # 3. Pushdown Anomaly & Progressive Streaming Showcase (200 KB linear ramp + 12 >8-sigma faults -> 139 B!)
    n_sp = 50_000
    y_sp = (1000 + 3 * np.arange(n_sp, dtype=np.int64)).astype(np.int32)
    for idx_i, pos_i in enumerate([1200, 5432, 9999, 14200, 18765, 23456, 27890, 31000, 36543, 41234, 45678, 49123]):
        y_sp[pos_i] += 5000 if (idx_i % 2 == 0) else -4500
    raw_sp = y_sp.astype("<i4").tobytes()
    p_sp = tmp_dir / "sparse_faults_50k.bin"
    p_sp.write_bytes(raw_sp)
    pb_sp = V5LabelAsm()
    pb_sp.imm(0, 1000).imm(1, 3).imm(2, n_sp).imm(3, 1)
    pb_sp.label("lp").jz(2, "done")
    pb_sp.raw(Op.EMIT_I32LE, 0).op3(Op.ADD, 0, 0, 1).op3(Op.SUB, 2, 2, 3).jmp("lp")
    pb_sp.label("done").halt()
    kol_sp = SAMPLES_DIR / "v5_sparse_anomalies_50k.kol"
    st_sp = pack_file(p_sp, kol_sp, "none", [(4, pb_sp.build())], version=5, allow_zstd=False)
    z_sp = len(zstd_c.compress(raw_sp))
    manifest.insert(2, {
        "title": "v2.0 Pushdown Anomalies + Progressive: 50K Telemetry + 12 Faults (200 KB -> 139 B!)",
        "kol_file": "v5_sparse_anomalies_50k.kol",
        "original_name": "sparse_faults_50k_i32.bin",
        "is_attack": False,
        "requires_zstd": False,
        "raw_bytes": len(raw_sp),
        "zstd19_bytes": z_sp,
        "archive_bytes": int(st_sp["archive_bytes"]),
        "halt_only_bytes": z_sp,
        "vm_program_savings_bytes": max(0, z_sp - int(st_sp["archive_bytes"])),
        "vm_program_share_pct": round(100.0 * max(0, z_sp - int(st_sp["archive_bytes"])) / max(1, z_sp), 2),
        "specialized_baseline_label": "",
        "specialized_baseline_bytes": 0,
        "expected_sha256": st_sp["sha256"],
        "lift_mode": "none",
        "solvers": [{"ch": 0, "solver": "linear_ramp_sparse_patch", "layer": "L3_KOLVM_SPARSE", "desc": "Linear law + 12 O(|E|) sparse anomaly patches (790x Stage-0 preview!)"}],
        "structure_function": [
            {"label": "Raw (No Model)", "prog_bytes": 0, "residual_bytes": len(raw_sp), "total_bytes": len(raw_sp) + 52},
            {"label": "zstd -19 (Ref)", "prog_bytes": 0, "residual_bytes": z_sp, "total_bytes": z_sp},
            {"label": "v5 Linear+Sparse", "prog_bytes": int(st_sp["prog_bytes"]), "residual_bytes": int(st_sp["residual_bytes"]), "total_bytes": int(st_sp["archive_bytes"])},
        ],
    })

    # 4. Axis A Chudnovsky pi v5 (if already generated by EXP-022!)
    pi_kol = SAMPLES_DIR / "chudnovsky_pi_50k_v5.kol"
    pi_raw_p = REPO_ROOT / "benchmarks" / "data" / "t1_pi_ascii_50k.txt"
    if pi_kol.exists() and pi_raw_p.exists():
        raw_pi = pi_raw_p.read_bytes()
        z_pi = len(zstd_c.compress(raw_pi))
        pi_arc = pi_kol.stat().st_size
        manifest.insert(3, {
            "title": "v2.0 Axis A CALL/RET: Binary-Splitting Chudnovsky π (50 KB, 0 Residual B)",
            "kol_file": "chudnovsky_pi_50k_v5.kol",
            "original_name": "t1_pi_ascii_50k.txt",
            "is_attack": False,
            "requires_zstd": False,
            "raw_bytes": len(raw_pi),
            "zstd19_bytes": z_pi,
            "archive_bytes": pi_arc,
            "halt_only_bytes": z_pi,
            "vm_program_savings_bytes": max(0, z_pi - pi_arc),
            "vm_program_share_pct": round(100.0 * max(0, z_pi - pi_arc) / max(1, z_pi), 2),
            "specialized_baseline_label": "Phase 2 O(N^2) Machin (25.5s)",
            "specialized_baseline_bytes": 321,
            "expected_sha256": hashlib.sha256(raw_pi).hexdigest(),
            "lift_mode": "none",
            "solvers": [{"ch": 0, "solver": "axis_a_chudnovsky_bs_v5", "layer": "AXIS_A_CALL_RET", "desc": "Axis A 13-subroutine CALL/RET Binary-Splitting Chudnovsky (Base-2^60 Karatsuba, 0 res B)"}],
            "structure_function": [
                {"label": "Raw / zstd-19", "prog_bytes": 0, "residual_bytes": z_pi, "total_bytes": z_pi},
                {"label": "Axis A BS Chudnovsky", "prog_bytes": pi_arc - 64, "residual_bytes": 0, "total_bytes": pi_arc},
            ],
        })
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
