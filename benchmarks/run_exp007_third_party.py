"""EXP-007: Genuine Third-Party Real-World IoT / Weather / ECG / Seismic Benchmark.

Downloads small (<2 MB total), publicly available, official third-party datasets:
  1. Open-Meteo ERA5 Real Weather Archive (Boston/Cambridge MA, full year 2025, 8,760 hourly rows x 6 vars)
  2. PhysioNet MIT-BIH Arrhythmia Database (Record 100 — real 2-channel 360 Hz human hospital ECG)
  3. NOAA NDBC Ocean Weather Buoy (Station 41009, Cape Canaveral, FL — live 45-day met/ocean IoT telemetry)
  4. USGS Real-Time Global Earthquake Catalog (7-day seismic sensor CSV feed)

Evaluates BOTH:
  - View 1 (Raw As-Downloaded): exact third-party file fed straight into `Kol` vs `zstd-19`, `xz-9`, `brotli-11`.
  - View 2 (Clean Integer-Quantized Columnar View — giving `Kol` its BEST possible shot on real physics!):
    races `Kol` against `zstd-19`, `Byte-Shuffle+zstd`, `Col-Delta1+Shuffle+zstd`, `Col-Delta2+Shuffle+zstd`,
    `LPC(AR-4)+Shuffle+zstd`, and `Apache Parquet v2 (DELTA_BINARY_PACKED + ZSTD-19)`.

Saves immutable evidence to `evidence/runs/EXP-007_third_party_realworld.json`.
"""

from __future__ import annotations

import csv
import hashlib
import io
import json
import sys
import tempfile
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

import brotli
import lzma
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from kol.compressor import compress_file_classical

THIRD_PARTY_DIR = REPO_ROOT / "benchmarks" / "data" / "third_party"
ZSTD19 = zstd.ZstdCompressor(level=19)


def _download(url: str, dest: Path, timeout_s: int = 30) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    req = urllib.request.Request(url, headers={"User-Agent": "KolmogorovCompressorBenchmark/0.1"})
    with urllib.request.urlopen(req, timeout=timeout_s) as resp:
        data = resp.read()
    dest.write_bytes(data)
    return dest


def _zstd_len(b: bytes) -> int:
    return len(ZSTD19.compress(b))


def _byte_shuffle(b: bytes, width: int = 4) -> bytes:
    if len(b) % width != 0:
        return b
    arr = np.frombuffer(b, dtype=np.uint8).reshape(-1, width)
    return np.ascontiguousarray(arr.T).tobytes()


def _delta_i32(arr: np.ndarray, order: int = 1) -> bytes:
    x = arr.astype(np.int32)
    for _ in range(order):
        if x.size == 0:
            break
        first = x[:1]
        diffs = (x[1:].astype(np.int64) - x[:-1].astype(np.int64)).astype(np.int32)
        x = np.concatenate([first, diffs])
    return x.astype("<i4").tobytes()


def _lpc_ar4_zstd(arr: np.ndarray) -> int:
    f = arr.astype(np.float64)
    n = f.size
    if n < 16:
        return _zstd_len(arr.tobytes())
    m = min(n, 8192)
    X = np.column_stack([f[3 : m - 1], f[2 : m - 2], f[1 : m - 3], f[0 : m - 4]])
    y = f[4:m]
    coef, *_ = np.linalg.lstsq(X, y, rcond=None)
    q = np.round(coef * 4096.0).astype(np.int64)
    x64 = arr.astype(np.int64)
    pred = np.zeros(n, dtype=np.int64)
    pred[:4] = x64[:4]
    pred[4:] = (q[0] * x64[3:-1] + q[1] * x64[2:-2] + q[2] * x64[1:-3] + q[3] * x64[:-4]) >> 12
    res = (x64 - pred).astype(np.int32)
    return _zstd_len(_byte_shuffle(res.astype("<i4").tobytes(), 4)) + 40


def _parquet_v2_zstd(cols: list[np.ndarray]) -> int:
    table = pa.table({f"c{i}": pa.array(c) for i, c in enumerate(cols)})
    buf = io.BytesIO()
    pq.write_table(
        table,
        buf,
        compression="zstd",
        compression_level=19,
        data_page_version="2.0",
        use_dictionary=False,
    )
    return buf.tell()


def _decode_mitbih_212(raw_212: bytes, max_samples: int = 30_000) -> tuple[np.ndarray, np.ndarray]:
    """Decode PhysioNet MIT-BIH standard 212 format (2 x 12-bit signed ADC channels packed in 3 bytes)."""
    n_triplets = min(len(raw_212) // 3, max_samples)
    ch0 = np.empty(n_triplets, dtype=np.int32)
    ch1 = np.empty(n_triplets, dtype=np.int32)
    b = np.frombuffer(raw_212[: n_triplets * 3], dtype=np.uint8).reshape(-1, 3)
    b0 = b[:, 0].astype(np.int32)
    b1 = b[:, 1].astype(np.int32)
    b2 = b[:, 2].astype(np.int32)
    s0 = b0 | ((b1 & 0x0F) << 8)
    s1 = b2 | ((b1 & 0xF0) << 4)
    # 12-bit two's complement sign extension
    s0 = np.where(s0 >= 2048, s0 - 4096, s0)
    s1 = np.where(s1 >= 2048, s1 - 4096, s1)
    ch0[:] = s0
    ch1[:] = s1
    return ch0, ch1


def _bench_raw_file(name: str, source_url: str, path: Path) -> dict:
    raw = path.read_bytes()
    z_b = _zstd_len(raw)
    xz_b = len(lzma.compress(raw, preset=9))
    br_b = len(brotli.compress(raw, quality=11))
    with tempfile.TemporaryDirectory(prefix="kol_tp_raw_") as tmp:
        out_kol = Path(tmp) / f"{name}.kol"
        run = compress_file_classical(path, out_kol, enable_csv_lift=True)
        kol_b = run.pack_stats["archive_bytes"]
        return {
            "name": name,
            "view": "raw_as_downloaded",
            "source_url": source_url,
            "raw_bytes": len(raw),
            "sha256": hashlib.sha256(raw).hexdigest(),
            "zstd19_bytes": z_b,
            "xz9_bytes": xz_b,
            "brotli11_bytes": br_b,
            "kol_bytes": kol_b,
            "kol_vs_zstd19": round(z_b / max(kol_b, 1), 3),
            "kol_beats_zstd19": kol_b < z_b,
            "lift_mode": run.lift_mode,
            "mode": run.pack_stats["mode"],
            "early_exited": run.early_exited,
            "ch0_solver": run.chosen_solvers[0]["solver"] if run.chosen_solvers else "none",
            "decompress_mb_s": run.pack_stats["decompress_mb_s"],
            "compress_ms": run.compress_ms,
        }


def _bench_quantized_i32_table(
    name: str,
    source_desc: str,
    col_names: list[str],
    cols: list[np.ndarray],
    also_csv: bool = False,
) -> list[dict]:
    """Benchmark clean integer-quantized columnar representation of genuine 3rd-party data."""
    mat = np.column_stack([c.astype("<i4") for c in cols])
    raw_bin = mat.tobytes()
    out_entries = []

    # Binary fixed-stride view
    z_raw = _zstd_len(raw_bin)
    shuf_z = _zstd_len(_byte_shuffle(raw_bin, 4))
    d1_z = _zstd_len(b"".join(_byte_shuffle(_delta_i32(c, 1), 4) for c in cols)) + 8
    d2_z = _zstd_len(b"".join(_byte_shuffle(_delta_i32(c, 2), 4) for c in cols)) + 8
    lpc_z = sum(_lpc_ar4_zstd(c) for c in cols)
    pq_z = _parquet_v2_zstd(cols)
    best_dom = min(z_raw, shuf_z, d1_z, d2_z, lpc_z, pq_z)

    with tempfile.TemporaryDirectory(prefix="kol_tp_bin_") as tmp:
        in_p = Path(tmp) / f"{name}.bin"
        out_p = Path(tmp) / f"{name}.kol"
        in_p.write_bytes(raw_bin)
        run = compress_file_classical(in_p, out_p, enable_csv_lift=False)
        kol_b = run.pack_stats["archive_bytes"]
        out_entries.append(
            {
                "name": f"{name}_i32_bin",
                "view": "quantized_i32_binary",
                "source_desc": source_desc,
                "columns": col_names,
                "rows": int(mat.shape[0]),
                "raw_bytes": len(raw_bin),
                "zstd19_raw_bytes": z_raw,
                "byte_shuffle4_zstd": shuf_z,
                "col_delta1_shuffle_zstd": d1_z,
                "col_delta2_shuffle_zstd": d2_z,
                "col_lpc4_shuffle_zstd": lpc_z,
                "parquet_v2_zstd19": pq_z,
                "best_domain_baseline_bytes": best_dom,
                "kol_bytes": kol_b,
                "kol_vs_zstd19": round(z_raw / max(kol_b, 1), 3),
                "kol_vs_best_domain": round(best_dom / max(kol_b, 1), 3),
                "kol_beats_zstd19": kol_b < z_raw,
                "kol_beats_best_domain": kol_b < best_dom,
                "lift_mode": run.lift_mode,
                "num_channels": run.num_channels,
                "codecs": run.pack_stats["codecs"],
                "solvers": [f"ch{s['ch']}:{s['solver']}" for s in run.chosen_solvers],
                "decompress_mb_s": run.pack_stats["decompress_mb_s"],
                "compress_ms": run.compress_ms,
            }
        )

    # Canonical integer CSV view (gives LIFT_CSV_SCHEMA its best possible chance on real data!)
    if also_csv:
        lines = [",".join(col_names) + "\n"]
        for r in range(mat.shape[0]):
            lines.append(",".join(str(int(mat[r, c])) for c in range(mat.shape[1])) + "\n")
        raw_csv = "".join(lines).encode("ascii")
        hdr_len = raw_csv.find(b"\n") + 1
        z_csv = _zstd_len(raw_csv)
        d1_csv = _zstd_len(b"".join(_byte_shuffle(_delta_i32(c, 1), 4) for c in cols)) + hdr_len + 16
        d2_csv = _zstd_len(b"".join(_byte_shuffle(_delta_i32(c, 2), 4) for c in cols)) + hdr_len + 16
        lpc_csv = sum(_lpc_ar4_zstd(c) for c in cols) + hdr_len + 16
        best_dom_csv = min(z_csv, d1_csv, d2_csv, lpc_csv, pq_z)

        with tempfile.TemporaryDirectory(prefix="kol_tp_csv_") as tmp:
            in_p = Path(tmp) / f"{name}.csv"
            out_p = Path(tmp) / f"{name}.kol"
            in_p.write_bytes(raw_csv)
            run = compress_file_classical(in_p, out_p, enable_csv_lift=True)
            kol_b = run.pack_stats["archive_bytes"]
            out_entries.append(
                {
                    "name": f"{name}_canonical_i32_csv",
                    "view": "quantized_canonical_i32_csv",
                    "source_desc": source_desc,
                    "columns": col_names,
                    "rows": int(mat.shape[0]),
                    "raw_bytes": len(raw_csv),
                    "zstd19_raw_bytes": z_csv,
                    "byte_shuffle4_zstd": None,
                    "col_delta1_shuffle_zstd": d1_csv,
                    "col_delta2_shuffle_zstd": d2_csv,
                    "col_lpc4_shuffle_zstd": lpc_csv,
                    "parquet_v2_zstd19": pq_z,
                    "best_domain_baseline_bytes": best_dom_csv,
                    "kol_bytes": kol_b,
                    "kol_vs_zstd19": round(z_csv / max(kol_b, 1), 3),
                    "kol_vs_best_domain": round(best_dom_csv / max(kol_b, 1), 3),
                    "kol_beats_zstd19": kol_b < z_csv,
                    "kol_beats_best_domain": kol_b < best_dom_csv,
                    "lift_mode": run.lift_mode,
                    "num_channels": run.num_channels,
                    "codecs": run.pack_stats["codecs"],
                    "solvers": [f"ch{s['ch']}:{s['solver']}" for s in run.chosen_solvers],
                    "decompress_mb_s": run.pack_stats["decompress_mb_s"],
                    "compress_ms": run.compress_ms,
                }
            )

    return out_entries


def main() -> None:
    print("=== EXP-007: Downloading & Benchmarking Genuine Third-Party IoT / Weather / ECG / Seismic Data ===")
    raw_results = []
    quant_results = []
    download_errors = []

    # 1. REAL WEATHER: Open-Meteo ERA5 Boston/Cambridge MA full year 2025 (8,760 hourly rows x 6 vars)
    url_weather = (
        "https://archive-api.open-meteo.com/v1/archive"
        "?latitude=42.3601&longitude=-71.0589"
        "&start_date=2025-01-01&end_date=2025-12-31"
        "&hourly=temperature_2m,relative_humidity_2m,dew_point_2m,surface_pressure,shortwave_radiation,wind_speed_10m"
        "&format=csv"
    )
    try:
        p_weather = _download(url_weather, THIRD_PARTY_DIR / "openmeteo_boston_2025.csv")
        print(f"[OK] Open-Meteo ERA5 Boston 2025 Weather CSV: {p_weather.stat().st_size:,} B")
        raw_results.append(_bench_raw_file("openmeteo_boston_2025_raw_csv", url_weather, p_weather))

        # Parse real hourly measurements into clean fixed-point integer columns
        lines = p_weather.read_text(encoding="utf-8").splitlines()
        # Open-Meteo CSV has 3 metadata lines before the hourly header starting with "time,"
        hdr_idx = next(i for i, ln in enumerate(lines) if ln.startswith("time,"))
        reader = csv.reader(lines[hdr_idx + 1 :])
        ts_idx, temp_c10, hum_pct, dew_c10, press_p10, rad_wm2 = [], [], [], [], [], []
        for idx_r, row in enumerate(reader):
            if len(row) < 7 or any(x == "" for x in row[1:7]):
                continue
            ts_idx.append(1735689600 + idx_r * 3600)
            temp_c10.append(int(round(float(row[1]) * 10)))
            hum_pct.append(int(round(float(row[2]))))
            dew_c10.append(int(round(float(row[3]) * 10)))
            press_p10.append(int(round(float(row[4]) * 10)))
            rad_wm2.append(int(round(float(row[5]))))
        quant_results.extend(
            _bench_quantized_i32_table(
                "real_weather_boston_2025_6ch",
                "Open-Meteo ERA5 Boston 2025 (8,760 hourly rows: epoch, temp*10, hum, dew*10, pressure*10, solar)",
                ["epoch_s", "temp_c10", "hum_pct", "dew_c10", "press_hpa10", "solar_wm2"],
                [
                    np.array(ts_idx, dtype="<i4"),
                    np.array(temp_c10, dtype="<i4"),
                    np.array(hum_pct, dtype="<i4"),
                    np.array(dew_c10, dtype="<i4"),
                    np.array(press_p10, dtype="<i4"),
                    np.array(rad_wm2, dtype="<i4"),
                ],
                also_csv=True,
            )
        )
    except Exception as e:
        download_errors.append({"dataset": "openmeteo_boston_2025", "error": str(e)})
        print(f"[ERR] Open-Meteo Weather: {e}")

    # 2. REAL HOSPITAL ECG: PhysioNet MIT-BIH Arrhythmia Database Record 100 (2-ch 360 Hz 12-bit ADC)
    url_ecg = "https://physionet.org/files/mitdb/1.0.0/100.dat"
    try:
        p_ecg = _download(url_ecg, THIRD_PARTY_DIR / "mitbih_record100.dat")
        print(f"[OK] PhysioNet MIT-BIH Record 100 ECG (.dat): {p_ecg.stat().st_size:,} B")
        raw_results.append(_bench_raw_file("mitbih_rec100_raw_212_dat", url_ecg, p_ecg))

        # Decode first 30,000 samples (~83 seconds at 360 Hz) -> 2-channel i32 (240 KB) & 1-channel MLII (120 KB)
        ch0_ecg, ch1_ecg = _decode_mitbih_212(p_ecg.read_bytes(), max_samples=30_000)
        quant_results.extend(
            _bench_quantized_i32_table(
                "real_ecg_mitbih100_2ch_30k",
                "PhysioNet MIT-BIH Record 100 (30,000 samples @ 360 Hz, 2 leads MLII + V5 exact 12-bit ADC)",
                ["mlii_adc", "v5_adc"],
                [ch0_ecg, ch1_ecg],
                also_csv=False,
            )
        )
        quant_results.extend(
            _bench_quantized_i32_table(
                "real_ecg_mitbih100_mlii_1ch_30k",
                "PhysioNet MIT-BIH Record 100 Lead MLII (30,000 samples @ 360 Hz exact 12-bit ADC)",
                ["mlii_adc"],
                [ch0_ecg],
                also_csv=False,
            )
        )
    except Exception as e:
        download_errors.append({"dataset": "mitbih_record100", "error": str(e)})
        print(f"[ERR] PhysioNet MIT-BIH ECG: {e}")

    # 3. REAL OCEAN IoT BUOY: NOAA NDBC Station 41009 (Cape Canaveral, FL — live 45-day telemetry)
    url_buoy = "https://www.ndbc.noaa.gov/data/realtime2/41009.txt"
    try:
        p_buoy = _download(url_buoy, THIRD_PARTY_DIR / "noaa_buoy_41009.txt")
        print(f"[OK] NOAA NDBC Ocean Buoy 41009 (.txt): {p_buoy.stat().st_size:,} B")
        raw_results.append(_bench_raw_file("noaa_buoy_41009_raw_txt", url_buoy, p_buoy))

        # Parse valid active numeric columns (wspd*10, gust*10, pres*10, air_temp*10, dewpoint*10)
        # Note: WTMP (col 14) is offline ('MM') on Station 41009 — a classic real-world IoT sensor outage!
        buoy_lines = [ln for ln in p_buoy.read_text(encoding="utf-8", errors="ignore").splitlines() if not ln.startswith("#")]
        # Columns: YY MM DD hh mm WDIR WSPD GST  WVHT DPD APD MWD  PRES  ATMP WTMP DEWP
        # Indices:  0  1  2  3  4    5    6   7     8   9  10  11    12    13   14   15
        wspd, gst, pres, atmp, dewp = [], [], [], [], []
        for ln in reversed(buoy_lines):  # chronological order!
            parts = ln.split()
            if len(parts) < 16:
                continue
            if any(parts[c] == "MM" for c in (6, 7, 12, 13, 15)):
                continue
            try:
                w = int(round(float(parts[6]) * 10))
                g = int(round(float(parts[7]) * 10))
                pr = int(round(float(parts[12]) * 10))
                at = int(round(float(parts[13]) * 10))
                dw = int(round(float(parts[15]) * 10))
                wspd.append(w)
                gst.append(g)
                pres.append(pr)
                atmp.append(at)
                dewp.append(dw)
            except ValueError:
                continue
        if len(wspd) >= 200:
            quant_results.extend(
                _bench_quantized_i32_table(
                    "real_iot_noaa_buoy41009_5ch",
                    f"NOAA NDBC Buoy 41009 ({len(wspd)} chronological 10-min rows: wspd*10, gust*10, pres*10, atmp*10, dewp*10)",
                    ["wspd_10", "gust_10", "pres_hpa10", "atmp_c10", "dewp_c10"],
                    [
                        np.array(wspd, dtype="<i4"),
                        np.array(gst, dtype="<i4"),
                        np.array(pres, dtype="<i4"),
                        np.array(atmp, dtype="<i4"),
                        np.array(dewp, dtype="<i4"),
                    ],
                    also_csv=True,
                )
            )
    except Exception as e:
        download_errors.append({"dataset": "noaa_buoy_41009", "error": str(e)})
        print(f"[ERR] NOAA Buoy 41009: {e}")

    # 4. REAL SEISMIC IoT FEED: USGS 7-Day Global Earthquake Catalog CSV
    url_usgs = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_week.csv"
    try:
        p_usgs = _download(url_usgs, THIRD_PARTY_DIR / "usgs_earthquakes_week.csv")
        print(f"[OK] USGS 7-Day Global Earthquake CSV: {p_usgs.stat().st_size:,} B")
        raw_results.append(_bench_raw_file("usgs_earthquakes_week_raw_csv", url_usgs, p_usgs))
    except Exception as e:
        download_errors.append({"dataset": "usgs_earthquakes_week", "error": str(e)})
        print(f"[ERR] USGS Earthquakes: {e}")

    print("\n=== VIEW 1: RAW AS-DOWNLOADED THIRD-PARTY FILES (Kol vs Standard Codecs) ===")
    print(f"{'Dataset':<34} | {'Raw(B)':>8} | {'zstd19':>8} | {'xz-9':>8} | {'brotli':>8} | {'Kol(B)':>8} | {'vs zstd':>7} | {'Lift/Solver'}")
    print("-" * 124)
    for r in raw_results:
        print(
            f"{r['name']:<34} | {r['raw_bytes']:>8} | {r['zstd19_bytes']:>8} | {r['xz9_bytes']:>8} | "
            f"{r['brotli11_bytes']:>8} | {r['kol_bytes']:>8} | {r['kol_vs_zstd19']:>6.2f}x | {r['lift_mode']}/{r['ch0_solver']}"
        )

    print("\n=== VIEW 2: CLEAN INTEGER-QUANTIZED REAL THIRD-PARTY DATA (Kol vs Strong Domain Baselines) ===")
    print(
        f"{'Dataset':<36} | {'Raw':>7} | {'zstd19':>7} | {'ColD1+S':>7} | {'ColD2+S':>7} | {'LPC4+S':>7} | {'Parquet':>7} | {'Kol':>7} | {'vs BestDom'}"
    )
    print("-" * 126)
    for r in quant_results:
        print(
            f"{r['name']:<36} | {r['raw_bytes']:>7} | {r['zstd19_raw_bytes']:>7} | "
            f"{r['col_delta1_shuffle_zstd']:>7} | {r['col_delta2_shuffle_zstd']:>7} | "
            f"{r['col_lpc4_shuffle_zstd']:>7} | {r['parquet_v2_zstd19']:>7} | "
            f"{r['kol_bytes']:>7} | {'WIN ' if r['kol_beats_best_domain'] else 'LOSS '}{r['kol_vs_best_domain']:.2f}x"
        )
        print(f"    -> Kol lift={r['lift_mode']}, codecs={r['codecs']}, solvers={r['solvers']}")

    out_path = REPO_ROOT / "evidence" / "runs" / "EXP-007_third_party_realworld.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps(
            {
                "experiment_id": "EXP-007",
                "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                "download_errors": download_errors,
                "view1_raw_as_downloaded": raw_results,
                "view2_quantized_real_third_party": quant_results,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"\nSaved immutable third-party benchmark evidence to {out_path}")


if __name__ == "__main__":
    main()
