"""EXP-023: Phase 4.1 (BB-ANS Bit-Back Coding) & Phase 4.2 (Stitch Executable Grammars).

Measures:
  Part A (§4.1 Thesis C):
    - `0x0D CL_BB_ANS` bit-back coding inside `#![no_std]` Rust `kol-core` across 3 parameter-heavy
      models (`spline16`, `var16`, `micro_inr` 2-layer integer ReLU MLP with on-VM backprop `post_prog`).
    - Exact apples-to-apples ablation vs `--no-bitback` Two-Part MDL (identical prior/model/posterior,
      bit5 disables bit-back pop/push) proving strict net bit-back compression savings on real `.kol` v5 archives.
  Part B (§4.2 Executable Grammars):
    - Autonomous Stitch anti-unification + `CALL`/`RET` + `EMIT_SLICE` subroutine library extraction
      under pure zero-Zstd `C_minimal` across NDJSON (`openstack_telemetry_1k.ndjson`), FASTQ
      (`genomics_reads_600.fastq`), nested Kubernetes JSON, XML telemetry, and HTML tables vs
      `zstd -19`, `brotli -11`, `xz -9`, and `Kol v1.0` (prior v3 without Stitch).
"""

from __future__ import annotations

import hashlib
import json
import lzma
import math
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

import brotli
import numpy as np
import zstandard as zstd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "python"))

from kol.bbans import compress_bbans_variational
from kol.compressor import compress_file
from kol.grammar_stitch import synthesize_executable_grammar


def external_baselines(raw: bytes) -> dict[str, int]:
    z19 = len(zstd.ZstdCompressor(level=19).compress(raw))
    br11 = len(brotli.compress(raw, quality=11))
    xz9 = len(lzma.compress(raw, preset=9))
    return {
        "zstd_19": z19,
        "brotli_11": br11,
        "xz_9": xz9,
        "best_ext": min(z19, br11, xz9),
    }


def make_bbans_datasets() -> dict[str, tuple[np.ndarray, Any]]:
    rng = np.random.default_rng(20260404)
    n = 4096
    # 1. 16-knot piecewise-linear trajectory per block (medium-noise Fisher regime sigma=24)
    y_spline = np.zeros(n, dtype=np.int32)
    for b in range(n // 128):
        knots = rng.integers(-600, 600, size=17)
        xs = np.linspace(0, 16, 128, endpoint=False)
        idx = np.clip(xs.astype(int), 0, 15)
        frac = xs - idx
        seg = (1.0 - frac) * knots[idx] + frac * knots[idx + 1] + rng.normal(0, 24.0, 128)
        y_spline[b * 128 : (b + 1) * 128] = np.round(seg).astype(np.int32)

    # 2. Stationary 16-tap AR(16) process
    w_true = np.zeros(16, dtype=np.float64)
    w_true[0] = 0.35
    w_true[1] = -0.15
    w_true[3] = 0.25
    w_true[7] = -0.12
    w_true[15] = 0.15
    y_ar = np.zeros(n, dtype=np.float64)
    eps = rng.normal(0, 2.0, n)
    for t in range(16, n):
        y_ar[t] = np.dot(w_true, y_ar[t - 16 : t][::-1]) + eps[t]
    y_var16 = np.round(y_ar * 10.0).astype(np.int32)

    # 3. Nonlinear periodic + sawtooth harmonic signal for 2-layer ReLU Micro-INR
    t_idx = np.arange(n, dtype=np.float64)
    p = (t_idx % 256.0) / 256.0
    sig = 600.0 * np.sin(2.0 * math.pi * p) + 320.0 * np.cos(4.0 * math.pi * p) + 180.0 * np.abs(2.0 * p - 1.0)
    y_inr = np.round(sig + rng.normal(0, 4.0, n)).astype(np.int32)

    return {
        "bbans_spline16_i32": (y_spline, "spline16"),
        "bbans_var16_i32": (y_var16, "var16"),
        "bbans_micro_inr_i32": (y_inr, "micro_inr"),
    }


def make_grammar_datasets() -> dict[str, bytes]:
    data: dict[str, bytes] = {}
    # Exact EXP-020 deterministic generators for genomics_reads_600.fastq & openstack_telemetry_1k.ndjson
    rng = np.random.default_rng(20260315)
    bases = np.array(list("ACGT"))
    fq_lines = []
    ref_genome = bases[rng.integers(0, 4, size=600)]
    for rid in range(600):
        pos = int(rng.integers(0, 480))
        read = ref_genome[pos : pos + 100].copy()
        muts = rng.random(100) < 0.015
        read[muts] = bases[rng.integers(0, 4, size=int(np.sum(muts)))]
        q_vals = np.clip(np.round(39 - 0.06 * np.arange(100) + rng.normal(0, 1.2, 100)), 2, 41).astype(np.int32)
        q_str = "".join(chr(33 + int(q)) for q in q_vals)
        fq_lines.append(f"@SEQ_ID_{rid:06d} length=100\n{''.join(read)}\n+\n{q_str}\n")
    data["genomics_reads_600.fastq"] = "".join(fq_lines).encode("ascii")

    nd_lines = []
    ts_base = 1735689600
    hosts = ["nova-compute-01", "nova-compute-02", "nova-compute-03", "nova-api-01"]
    paths = ["/v2.1/servers", "/v2.1/flavors", "/v2.1/limits", "/v2.1/os-hypervisors"]
    for i in range(1000):
        ts_base += int(rng.integers(1, 5))
        lat_ms = int(max(1, round(18 + 6 * math.sin(i * 0.05) + rng.normal(0, 2))))
        status = 200 if rng.random() > 0.02 else 503
        rec = {
            "ts": ts_base,
            "host": hosts[i % len(hosts)],
            "method": "GET",
            "path": paths[i % len(paths)],
            "status": status,
            "latency_ms": lat_ms,
            "bytes": 1024 + (i % 16) * 256,
        }
        nd_lines.append(json.dumps(rec, separators=(",", ":")) + "\n")
    data["openstack_telemetry_1k.ndjson"] = "".join(nd_lines).encode("utf-8")

    # Nested Kubernetes JSON pod telemetry
    pods = []
    nodes = ["node-us-east-1a", "node-us-east-1b", "node-us-east-1c", "node-us-west-2a"]
    phases = ["Running", "Running", "Running", "Pending"]
    for i in range(400):
        pod = (
            f'{{"apiVersion":"v1","kind":"PodEvent","metadata":{{"name":"api-worker-{i:04d}",'
            f'"namespace":"prod-core","uid":"7f9a-{1000+i:04d}-b4c2"}},'
            f'"spec":{{"nodeName":"{nodes[i % 4]}","cpuMillicores":{120 + (i * 7) % 380},'
            f'"memMiB":{256 + (i * 13) % 512}}},"status":{{"phase":"{phases[i % 4]}",'
            f'"restarts":{i % 3},"latencyUs":{840 + (i * 17) % 240},"ts":{1710000000 + i * 5}}}}}\n'
        )
        pods.append(pod)
    data["k8s_nested_json_400.ndjson"] = "".join(pods).encode("utf-8")

    # Structured XML telemetry
    xml_rows = []
    reg = ["NA-EAST", "EU-WEST", "AP-SOUTH"]
    for i in range(350):
        xml_rows.append(
            f'<reading id="{i:05d}" region="{reg[i % 3]}"><temp>{2100 + (i * 3) % 180}</temp>'
            f'<pressure>{101300 + (i * 11) % 90}</pressure><status>OK</status></reading>\n'
        )
    data["xml_telemetry_350.xml"] = "".join(xml_rows).encode("utf-8")

    # Structured HTML table report
    html_rows = []
    tiers = ["gold", "silver", "bronze"]
    for i in range(400):
        html_rows.append(
            f'<tr><td class="id">{10000 + i}</td><td class="tier">{tiers[i % 3]}</td>'
            f'<td class="val">{4500 + (i * 19) % 700}</td><td class="delta">{-15 + (i % 31)}</td></tr>\n'
        )
    data["html_table_400.html"] = "".join(html_rows).encode("utf-8")
    return data


def main() -> None:
    print("=== EXP-023: Phase 4.1 BB-ANS & Phase 4.2 Stitch Executable Grammars ===")
    results: dict[str, Any] = {
        "experiment": "EXP-023",
        "title": "Phase 4.1 BB-ANS Bit-Back Coding & Phase 4.2 Stitch Executable Grammars",
        "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "bbans_results": [],
        "grammar_results": [],
    }

    # --- Part A: BB-ANS vs exact --no-bitback Two-Part MDL ---
    print("\n--- Part A: §4.1 BB-ANS (0x0D CL_BB_ANS) vs Exact Two-Part MDL ---")
    for name, (arr, model_name) in make_bbans_datasets().items():
        raw = arr.astype("<i4").tobytes()
        ext = external_baselines(raw)
        t0 = time.perf_counter()
        res = compress_bbans_variational(raw, elem_width=4, model=model_name)
        assert res.sha256 == hashlib.sha256(raw).hexdigest()
        # Time clean Rust decompression on the final BB-ANS archive
        with tempfile.TemporaryDirectory() as d:
            tp = Path(d)
            kol_f = tp / f"{name}.bbans.kol"
            kol_f.write_bytes(res.archive_bytes)
            from kol.bridge import decompress_file
            t_dec0 = time.perf_counter()
            decompress_file(kol_f, tp / "dec.bin")
            dec_ms = (time.perf_counter() - t_dec0) * 1000.0
            assert (tp / "dec.bin").read_bytes() == raw
        net_saved = int(res.bitback_saved_bytes)
        row = {
            "dataset": name,
            "model": model_name,
            "num_params": res.num_params,
            "num_blocks": res.num_blocks,
            "post_scale": res.post_scale,
            "raw_bytes": len(raw),
            "bbans_bytes": int(res.bbans_bytes),
            "two_part_bytes": int(res.two_part_bytes),
            "net_bitback_saved_bytes": net_saved,
            "net_bitback_saved_pct": round(100.0 * net_saved / max(1, int(res.two_part_bytes)), 2),
            "theoretical_hq_saved_bytes": res.theoretical_hq_saved_bytes,
            "prog_bytes": int(res.prog_bytes),
            "post_prog_bytes": int(res.post_prog_bytes),
            "ratio": round(len(raw) / int(res.bbans_bytes), 3),
            "vs_best_ext": round(ext["best_ext"] / int(res.bbans_bytes), 3),
            "decompress_ms": round(dec_ms, 3),
            "codecs": "CL_BB_ANS",
            "sha256": res.sha256,
            "sha256_verified": True,
            "baselines": ext,
        }
        results["bbans_results"].append(row)
        print(
            f"  {name:22s}: BB-ANS={row['bbans_bytes']:5d} B vs TwoPart={row['two_part_bytes']:5d} B "
            f"(+{net_saved:3d} B saved, {row['ratio']:.2f}x, {row['vs_best_ext']:.2f}x vs best ext={ext['best_ext']} B) "
            f"dec={row['decompress_ms']:.2f} ms"
        )

    # --- Part B: Stitch Executable Grammars (zero-Zstd C_minimal) ---
    print("\n--- Part B: §4.2 Stitch Executable Grammars (CALL/RET + EMIT_SLICE, zero-Zstd C_minimal) ---")
    for name, raw in make_grammar_datasets().items():
        ext = external_baselines(raw)
        with tempfile.TemporaryDirectory() as d:
            tp = Path(d)
            in_f = tp / name
            out_v5 = tp / f"{name}.v5.kol"
            in_f.write_bytes(raw)
            run = compress_file(in_f, out_v5, allow_zstd=False)
            st = run.pack_stats
            assert st["sha256_verified"]
            assert st["sha256"] == hashlib.sha256(raw).hexdigest()
            assert st["mode"] == "PROGRAM_RESIDUAL"
            # Measure true Stitch v5 decompression time directly via Rust kol-cli!
            from kol.bridge import decompress_file
            t_d0 = time.perf_counter()
            decompress_file(out_v5, tp / "dec_v5.bin")
            dec_v5_ms = (time.perf_counter() - t_d0) * 1000.0
            assert (tp / "dec_v5.bin").read_bytes() == raw
            # Also inspect Stitch candidate directly for subroutine count / slot metadata
            cand = synthesize_executable_grammar(raw)
            row = {
                "dataset": name,
                "raw_bytes": len(raw),
                "kol_v5_bytes": int(st["archive_bytes"]),
                "prog_bytes": int(st["prog_bytes"]),
                "residual_bytes": int(st["residual_bytes"]),
                "version": int(st["version"]),
                "mode": st["mode"],
                "codecs": st["codecs"],
                "family": run.chosen_solvers[0].get("solver", "stitch_executable_grammar") if run.chosen_solvers else "stitch_executable_grammar",
                "ratio": round(len(raw) / int(st["archive_bytes"]), 2),
                "vs_zstd19": round(ext["zstd_19"] / int(st["archive_bytes"]), 3),
                "vs_brotli11": round(ext["brotli_11"] / int(st["archive_bytes"]), 3),
                "vs_xz9": round(ext["xz_9"] / int(st["archive_bytes"]), 3),
                "vs_best_ext": round(ext["best_ext"] / int(st["archive_bytes"]), 3),
                "decompress_ms": round(dec_v5_ms, 3),
                "stitch_meta": {
                    "num_subroutines": int(cand.num_subroutines) if cand else 0,
                    "num_typed_slots": int(cand.num_typed_slots) if cand else 0,
                    "num_records": int(cand.num_records) if cand else 0,
                    "record_group_lines": int(cand.record_group_lines) if cand else 1,
                },
                "sha256": st["sha256"],
                "sha256_verified": True,
                "baselines": ext,
            }
            results["grammar_results"].append(row)
            print(
                f"  {name:30s}: {len(raw):7d} -> {row['kol_v5_bytes']:6d} B ({row['ratio']:5.1f}x) | "
                f"z19={ext['zstd_19']:6d} ({row['vs_zstd19']:.2f}x) | br11={ext['brotli_11']:6d} ({row['vs_brotli11']:.2f}x) | "
                f"xz9={ext['xz_9']:6d} ({row['vs_xz9']:.2f}x) | prog={row['prog_bytes']} B dec={row['decompress_ms']:.2f} ms"
            )

    # Summary checks
    all_bbans_positive = all(r["net_bitback_saved_bytes"] > 0 for r in results["bbans_results"])
    all_grammar_beat_zstd_br = all(
        r["vs_zstd19"] > 1.0 and r["vs_brotli11"] > 1.0 for r in results["grammar_results"]
    )
    results["summary"] = {
        "all_bbans_positive_net_savings": all_bbans_positive,
        "total_bbans_net_saved_bytes": sum(r["net_bitback_saved_bytes"] for r in results["bbans_results"]),
        "all_grammar_beat_zstd19_and_brotli11": all_grammar_beat_zstd_br,
        "grammar_geo_mean_vs_zstd19": round(
            math.exp(sum(math.log(r["vs_zstd19"]) for r in results["grammar_results"]) / len(results["grammar_results"])),
            3,
        ),
        "grammar_geo_mean_vs_brotli11": round(
            math.exp(sum(math.log(r["vs_brotli11"]) for r in results["grammar_results"]) / len(results["grammar_results"])),
            3,
        ),
    }

    out_path = ROOT / "evidence/runs/EXP-023_phase4_bbans_and_grammar.json"
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved -> {out_path}")
    print("SUMMARY:", json.dumps(results["summary"], indent=2))
    assert all_bbans_positive, "BB-ANS must achieve strict positive net savings on all 3 models!"
    assert all_grammar_beat_zstd_br, "Stitch grammar must beat zstd-19 and brotli-11 on all 5 structured datasets!"


if __name__ == "__main__":
    main()
