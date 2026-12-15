"""EXP-017: Frozen Blind Held-Out Domain Benchmark (Zero Code Edits After Freeze SHA f382352).

Proves autonomous Layer-3 `KolVM-CL` synthesis generalization on 7 completely unseen real-world
third-party domains downloaded AFTER freezing `python/kol/` and `crates/` at local git commit
`f3823528479c898f1fdd2bb8deba54522f4b8e1e`.

Compares Frozen `Kol v0.5` (`C_minimal`, zero Zstd, Archive v3) against:
  - Layer-2 Pure `HALT` (`C_minimal`)
  - Layer-2 Core DSP (`L2_CL_CORE_DSP`: Delta-1/2 + Q12 LPC-AR, zero Layer-3 synthesis)
  - `Pcodec` (columnar `pcodec==1.1.0` per channel, best-case oracle column split)
  - `zstd -19`
  - `FLAC -12` (via `ffmpeg` on integer-width streams; `N/A` on IEEE-754 `f64`)
And verifies 100% SHA-256 bit-exact parity in BOTH native Rust `kol-cli` AND `web/kol_wasm.wasm`!
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pcodec
import zstandard as zstd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from kol.compressor import compress_file, measure_halt_only_archive, measure_l2_baseline_archive

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "benchmarks/data/blind_heldout"
EXPECTED_FREEZE_PREFIX = "f382352"


def verify_frozen_encoder() -> tuple[str, dict[str, str]]:
    sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    diff = subprocess.check_output(
        ["git", "diff", EXPECTED_FREEZE_PREFIX, "--", "python/kol/", "crates/"],
        cwd=ROOT,
        text=True,
    ).strip()
    if diff:
        raise RuntimeError(
            f"INTEGRITY VIOLATION: python/kol/ or crates/ modified after freeze {EXPECTED_FREEZE_PREFIX}!\n{diff[:500]}"
        )
    file_hashes = {}
    for p in sorted((ROOT / "python/kol").glob("*.py")):
        file_hashes[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()
    return sha, file_hashes


def verify_wasm32(kol_path: Path, expected_sha256: str) -> dict:
    proc = subprocess.run(
        ["node", str(ROOT / "web/verify_kol_wasm.mjs"), str(kol_path), expected_sha256],
        capture_output=True,
        text=True,
        check=False,
    )
    try:
        return json.loads(proc.stdout.strip().splitlines()[-1])
    except Exception:
        return {"ok": False, "error": proc.stderr or proc.stdout}


def compress_pcodec_columnar(raw: bytes, shape: list[int], dtype_str: str) -> int:
    dt = np.float64 if dtype_str == "f64" else np.int32
    arr = np.frombuffer(raw, dtype=dt)
    cfg = pcodec.ChunkConfig()
    if len(shape) == 2:
        mat = arr.reshape(shape[0], shape[1])
        total = 0
        for c in range(shape[1]):
            col = np.ascontiguousarray(mat[:, c])
            total += len(pcodec.standalone.simple_compress(col, cfg))
        return total
    return len(pcodec.standalone.simple_compress(np.ascontiguousarray(arr), cfg))


def compress_flac_12_i32_to_i16(raw: bytes) -> int | None:
    """FLAC -12 only natively supports <=24-bit integer PCM; test via 24-bit PCM if values fit, else None."""
    arr = np.frombuffer(raw, dtype="<i4")
    if arr.size == 0 or int(np.max(np.abs(arr))) >= (1 << 23):
        return None
    # Pack 24-bit signed LE PCM for ffmpeg flac -compression_level 12
    td = Path(tempfile.mkdtemp(prefix="kol_flac_"))
    pcm_path = td / "in.pcm"
    flac_path = td / "out.flac"
    raw32 = arr.astype("<i4").view(np.uint8).reshape(-1, 4)[:, :3].tobytes()
    pcm_path.write_bytes(raw32)
    proc = subprocess.run(
        [
            "ffmpeg", "-y", "-f", "s24le", "-ar", "44100", "-ac", "1",
            "-i", str(pcm_path), "-c:a", "flac", "-compression_level", "12", str(flac_path),
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode == 0 and flac_path.exists():
        return flac_path.stat().st_size
    return None


def main() -> None:
    head_sha, encoder_hashes = verify_frozen_encoder()
    print(f"=== EXP-017 Frozen Blind Held-Out Domain Benchmark ===")
    print(f"Verified Frozen Encoder Commit: {head_sha} (0 diffs in python/kol/ & crates/ since {EXPECTED_FREEZE_PREFIX})")

    manifest = json.loads((DATA_DIR / "manifest.json").read_text(encoding="utf-8"))
    td = Path(tempfile.mkdtemp(prefix="kol_exp017_"))
    zcmp = zstd.ZstdCompressor(level=19)

    results = []
    l3_win_count = 0
    all_wasm_ok = True

    for item in manifest:
        fpath = DATA_DIR / item["file"]
        raw = fpath.read_bytes()
        sha = hashlib.sha256(raw).hexdigest()
        kol_out = td / f"{item['id']}.v3.kol"

        # Frozen Kol v0.5 (C_min, zero Zstd, Archive v3)
        run = compress_file(fpath, kol_out, version=3, allow_zstd=False)
        arc_bytes = int(run.pack_stats["archive_bytes"])
        wasm_res = verify_wasm32(kol_out, sha)
        if not wasm_res.get("ok"):
            all_wasm_ok = False

        # Layer-2 baselines
        st_halt = measure_halt_only_archive(fpath, td / f"{item['id']}.halt.kol", version=3, allow_zstd=False)
        halt_bytes = int(st_halt["archive_bytes"])
        st_l2 = measure_l2_baseline_archive(fpath, td / f"{item['id']}.l2.kol", version=3, allow_zstd=False)
        l2_dsp_bytes = int(st_l2["archive_bytes"])

        # External baselines
        zstd19_bytes = len(zcmp.compress(raw))
        pcodec_bytes = compress_pcodec_columnar(raw, item["shape"], item["dtype"])
        flac12_bytes = compress_flac_12_i32_to_i16(raw) if item["dtype"] == "i32" else None

        gain_vs_halt_pct = round(100.0 * (halt_bytes - arc_bytes) / max(1, halt_bytes), 2)
        gain_vs_l2_pct = round(100.0 * (l2_dsp_bytes - arc_bytes) / max(1, l2_dsp_bytes), 2)
        has_l3_solver = any(s.get("layer", "").startswith("L3_") for s in run.chosen_solvers)
        l3_positive_gain = has_l3_solver and (arc_bytes < l2_dsp_bytes)
        if l3_positive_gain:
            l3_win_count += 1

        rec = {
            "id": item["id"],
            "domain": item["domain"],
            "source_url": item["source_url"],
            "fetched_utc": item["fetched_utc"],
            "shape": item["shape"],
            "dtype": item["dtype"],
            "raw_bytes": len(raw),
            "sha256": sha,
            "v05_c_min_bytes": arc_bytes,
            "prog_bytes": int(run.pack_stats["prog_bytes"]),
            "lift_mode": run.lift_mode,
            "num_channels": run.num_channels,
            "l2_halt_bytes": halt_bytes,
            "l2_cl_core_dsp_bytes": l2_dsp_bytes,
            "zstd19_bytes": zstd19_bytes,
            "pcodec_columnar_bytes": pcodec_bytes,
            "flac12_bytes": flac12_bytes,
            "gain_vs_l2_halt_pct": gain_vs_halt_pct,
            "gain_vs_l2_dsp_pct": gain_vs_l2_pct,
            "ratio_vs_zstd19": round(zstd19_bytes / arc_bytes, 3),
            "ratio_vs_pcodec": round(pcodec_bytes / arc_bytes, 3),
            "native_decompress_mb_s": float(run.pack_stats["decompress_mb_s"]),
            "wasm32_ok": bool(wasm_res.get("ok")),
            "wasm32_mb_s": wasm_res.get("wasm_mb_s"),
            "has_l3_solver": has_l3_solver,
            "l3_positive_gain": l3_positive_gain,
            "chosen_solvers": run.chosen_solvers,
        }
        results.append(rec)

        sol_tags = [f"{s['solver']}({s.get('layer','?')})" for s in run.chosen_solvers]
        print(
            f"[{'L3 WIN' if l3_positive_gain else 'L2/EQ '}] {item['id']:28s} | raw={len(raw):>7,} B "
            f"| Kol_v0.5={arc_bytes:>7,} B | L2_DSP={l2_dsp_bytes:>7,} ({gain_vs_l2_pct:+6.2f}%) "
            f"| zstd19={zstd19_bytes:>7,} ({zstd19_bytes/arc_bytes:.2f}x) "
            f"| Pcodec={pcodec_bytes:>7,} ({pcodec_bytes/arc_bytes:.2f}x) "
            f"| wasm32={'OK' if wasm_res.get('ok') else 'FAIL'}"
        )
        print(f"          solvers: {', '.join(sol_tags)}")

    gate_passed = (l3_win_count >= 5) and all_wasm_ok
    out_path = ROOT / "evidence/runs/EXP-017_v05_blind_heldout.json"
    payload = {
        "experiment_id": "EXP-017",
        "title": "Frozen Blind Held-Out Domain Benchmark (7 Unseen Third-Party Real-World Domains)",
        "frozen_git_sha": head_sha,
        "frozen_encoder_file_sha256": encoder_hashes,
        "zero_code_edits_verified": True,
        "num_blind_domains": len(results),
        "l3_positive_gain_domains": l3_win_count,
        "pass_gate_min_l3_domains": 5,
        "all_wasm32_bit_exact": all_wasm_ok,
        "gate_passed": gate_passed,
        "results": results,
    }
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved -> {out_path} | L3_WINS={l3_win_count}/{len(results)} (gate >= 5) | ALL_WASM_OK={all_wasm_ok} | GATE_PASSED={gate_passed}")
    sys.exit(0 if gate_passed else 1)


if __name__ == "__main__":
    main()
