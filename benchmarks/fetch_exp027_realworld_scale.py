"""Fetch genuine, unmodified public third-party datasets for EXP-027
(larger multi-MB scale + real-world structured text for Stitch + paired signals for Conditional Delta).

All files are written under gitignored `benchmarks/data/exp027_scale/` alongside
`manifest.json` containing exact `source_url`, `fetched_utc`, `sha256`, `raw_bytes`, and `provenance`.
"""

from __future__ import annotations

import csv
import datetime as dt
import gzip
import hashlib
import io
import json
import urllib.request
from pathlib import Path
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "benchmarks" / "data" / "exp027_scale"
OUT_DIR.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "KolmogorovCompressorResearch/2.0 (academic-benchmark)"}


def fetch_bytes(url: str, timeout: int = 60) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def save_entry(
    manifest: list[dict[str, Any]],
    *,
    item_id: str,
    category: str,
    domain: str,
    filename: str,
    raw: bytes,
    source_urls: list[str],
    fetched_utc: str,
    dtype: str = "bytes",
    shape: list[int] | None = None,
    notes: str = "",
) -> Path:
    p = OUT_DIR / filename
    p.write_bytes(raw)
    rec: dict[str, Any] = {
        "id": item_id,
        "category": category,
        "domain": domain,
        "provenance": "real_third_party",
        "source_urls": source_urls,
        "fetched_utc": fetched_utc,
        "file": filename,
        "dtype": dtype,
        "shape": shape if shape is not None else [len(raw)],
        "raw_bytes": len(raw),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }
    if notes:
        rec["notes"] = notes
    manifest.append(rec)
    print(f"[OK] {item_id:34s} | {len(raw):>10,} B | shape={rec['shape']} | sha={rec['sha256'][:12]}")
    return p


def fetch_openmeteo_archive(
    lat: float, lon: float, start_year: int, end_year: int, vars_list: list[str], chunk_years: int = 5
) -> tuple[np.ndarray, list[str]]:
    rows: list[list[float]] = []
    urls: list[str] = []
    vstr = ",".join(vars_list)
    for y0 in range(start_year, end_year + 1, chunk_years):
        y1 = min(end_year, y0 + chunk_years - 1)
        url = (
            f"https://archive-api.open-meteo.com/v1/archive?"
            f"latitude={lat}&longitude={lon}&start_date={y0}-01-01&end_date={y1}-12-31"
            f"&hourly={vstr}&timezone=UTC"
        )
        urls.append(url)
        data = json.loads(fetch_bytes(url, timeout=90).decode("utf-8"))["hourly"]
        n = len(data[vars_list[0]])
        for i in range(n):
            vals = [data[k][i] for k in vars_list]
            if all(v is not None for v in vals):
                rows.append([float(v) for v in vals])
    return np.array(rows, dtype="<f8"), urls


def main() -> None:
    manifest: list[dict[str, Any]] = []
    ts = dt.datetime.now(dt.timezone.utc).isoformat()
    wx_vars = [
        "temperature_2m",
        "relative_humidity_2m",
        "dew_point_2m",
        "surface_pressure",
        "wind_speed_10m",
        "shortwave_radiation",
    ]

    # 1. Multi-year Open-Meteo ERA5 Boston Hourly (2000-2025, 6-ch f64, ~10.9 MB)
    try:
        arr_bos, urls_bos = fetch_openmeteo_archive(42.3601, -71.0589, 2000, 2025, wx_vars, chunk_years=5)
        save_entry(
            manifest,
            item_id="era5_boston_26yr_6ch_f64",
            category="scale_numeric",
            domain="Meteorology / ERA5 Reanalysis (Boston 2000-2025 hourly, 6-ch f64)",
            filename="era5_boston_26yr_6ch_f64.bin",
            raw=arr_bos.tobytes(),
            source_urls=urls_bos,
            fetched_utc=ts,
            dtype="f64",
            shape=list(arr_bos.shape),
        )
    except Exception as e:
        print(f"[SKIP] era5_boston_26yr_6ch_f64: {e}")

    # 2. Multi-year Open-Meteo ERA5 Boston raw CSV (2020-2025, ~2.3 MB)
    try:
        url_csv = (
            "https://archive-api.open-meteo.com/v1/archive?"
            "latitude=42.3601&longitude=-71.0589&start_date=2020-01-01&end_date=2025-12-31"
            f"&hourly={','.join(wx_vars)}&timezone=UTC&format=csv"
        )
        raw_csv = fetch_bytes(url_csv, timeout=90)
        save_entry(
            manifest,
            item_id="era5_boston_6yr_raw_csv",
            category="scale_table",
            domain="Meteorology / ERA5 Reanalysis (Boston 2020-2025 hourly, raw CSV)",
            filename="era5_boston_2020_2025.csv",
            raw=raw_csv,
            source_urls=[url_csv],
            fetched_utc=ts,
            dtype="text",
        )
    except Exception as e:
        print(f"[SKIP] era5_boston_6yr_raw_csv: {e}")

    # 3. Open-Meteo ERA5 NYC 2024-2025 (paired with Boston 2024-2025 for Conditional Delta!)
    try:
        arr_nyc, urls_nyc = fetch_openmeteo_archive(40.7128, -74.0060, 2024, 2025, wx_vars, chunk_years=2)
        save_entry(
            manifest,
            item_id="era5_nyc_2yr_6ch_f64",
            category="delta_pair",
            domain="Meteorology / ERA5 Reanalysis (NYC 2024-2025 hourly, 6-ch f64)",
            filename="era5_nyc_2yr_6ch_f64.bin",
            raw=arr_nyc.tobytes(),
            source_urls=urls_nyc,
            fetched_utc=ts,
            dtype="f64",
            shape=list(arr_nyc.shape),
        )
    except Exception as e:
        print(f"[SKIP] era5_nyc_2yr_6ch_f64: {e}")

    # 4. Open-Meteo Marine Hourly Waves (Honolulu, 2022-2025, 5-ch f64, ~1.4 MB)
    try:
        m_vars = [
            "wave_height",
            "wave_period",
            "swell_wave_height",
            "wind_wave_height",
            "sea_surface_temperature",
        ]
        m_rows: list[list[float]] = []
        m_urls: list[str] = []
        for y in (2022, 2023, 2024, 2025):
            url = (
                f"https://marine-api.open-meteo.com/v1/marine?"
                f"latitude=21.3069&longitude=-157.8583&start_date={y}-01-01&end_date={y}-12-31"
                f"&hourly={','.join(m_vars)}&timezone=UTC"
            )
            m_urls.append(url)
            h = json.loads(fetch_bytes(url, timeout=90).decode("utf-8"))["hourly"]
            for i in range(len(h[m_vars[0]])):
                vals = [h[k][i] for k in m_vars]
                if all(v is not None for v in vals):
                    m_rows.append([float(v) for v in vals])
        arr_m = np.array(m_rows, dtype="<f8")
        save_entry(
            manifest,
            item_id="pacific_marine_4yr_5ch_f64",
            category="scale_numeric",
            domain="Physical Oceanography (Honolulu Pacific 2022-2025 hourly, 5-ch f64)",
            filename="pacific_marine_4yr_5ch_f64.bin",
            raw=arr_m.tobytes(),
            source_urls=m_urls,
            fetched_utc=ts,
            dtype="f64",
            shape=list(arr_m.shape),
        )
    except Exception as e:
        print(f"[SKIP] pacific_marine_4yr_5ch_f64: {e}")

    # 5. Open-Meteo Air Quality (Tokyo, 2023-2025, 6-ch f64, ~1.2 MB)
    try:
        aq_vars = ["pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide", "ozone", "uv_index"]
        aq_rows: list[list[float]] = []
        aq_urls: list[str] = []
        for y in (2023, 2024, 2025):
            url = (
                f"https://air-quality-api.open-meteo.com/v1/air-quality?"
                f"latitude=35.6895&longitude=139.6917&start_date={y}-01-01&end_date={y}-12-31"
                f"&hourly={','.join(aq_vars)}&timezone=UTC"
            )
            aq_urls.append(url)
            h = json.loads(fetch_bytes(url, timeout=90).decode("utf-8"))["hourly"]
            for i in range(len(h[aq_vars[0]])):
                vals = [h[k][i] for k in aq_vars]
                if all(v is not None for v in vals):
                    aq_rows.append([float(v) for v in vals])
        arr_aq = np.array(aq_rows, dtype="<f8")
        save_entry(
            manifest,
            item_id="tokyo_aq_3yr_6ch_f64",
            category="scale_numeric",
            domain="Atmospheric Chemistry (Tokyo 2023-2025 hourly, 6-ch f64)",
            filename="tokyo_aq_3yr_6ch_f64.bin",
            raw=arr_aq.tobytes(),
            source_urls=aq_urls,
            fetched_utc=ts,
            dtype="f64",
            shape=list(arr_aq.shape),
        )
    except Exception as e:
        print(f"[SKIP] tokyo_aq_3yr_6ch_f64: {e}")

    # 6. PhysioNet MIT-BIH additional full records (101.dat, 103.dat, 1.95 MB each)
    for rec_id in ("101", "103"):
        try:
            url = f"https://physionet.org/files/mitdb/1.0.0/{rec_id}.dat"
            raw = fetch_bytes(url, timeout=60)
            save_entry(
                manifest,
                item_id=f"mitbih_record{rec_id}_dat",
                category="scale_ecg",
                domain=f"Biomedical ECG (PhysioNet MIT-BIH Record {rec_id}, unmodified 212 format)",
                filename=f"mitbih_record{rec_id}.dat",
                raw=raw,
                source_urls=[url],
                fetched_utc=ts,
                dtype="fmt212",
                shape=[len(raw) // 3, 2],
            )
        except Exception as e:
            print(f"[SKIP] mitbih_record{rec_id}_dat: {e}")

    # 7. USGS Global Earthquakes 2025 (4-ch f64, ~2-3 MB across 4 quarters)
    try:
        eq_rows: list[list[float]] = []
        eq_urls: list[str] = []
        quarters = [
            ("2025-01-01", "2025-03-31"),
            ("2025-04-01", "2025-06-30"),
            ("2025-07-01", "2025-09-30"),
            ("2025-10-01", "2025-12-31"),
        ]
        for s_d, e_d in quarters:
            url = (
                f"https://earthquake.usgs.gov/fdsnws/event/1/query?"
                f"format=csv&starttime={s_d}&endtime={e_d}&minmagnitude=1.0&limit=20000"
            )
            eq_urls.append(url)
            txt = fetch_bytes(url, timeout=90).decode("utf-8")
            for r in list(csv.reader(io.StringIO(txt)))[1:]:
                if len(r) >= 5 and all(r[k] != "" for k in (1, 2, 3, 4)):
                    eq_rows.append([float(r[1]), float(r[2]), float(r[3]), float(r[4])])
        arr_eq = np.array(eq_rows, dtype="<f8")
        save_entry(
            manifest,
            item_id="usgs_earthquakes_2025_4ch_f64",
            category="scale_numeric",
            domain="Seismology (USGS 2025 global M>=1.0, lat/lon/depth/mag, 4-ch f64)",
            filename="usgs_earthquakes_2025_4ch_f64.bin",
            raw=arr_eq.tobytes(),
            source_urls=eq_urls,
            fetched_utc=ts,
            dtype="f64",
            shape=list(arr_eq.shape),
        )
    except Exception as e:
        print(f"[SKIP] usgs_earthquakes_2025_4ch_f64: {e}")

    # 8. Real-world structured text for Stitch CALL/RET evaluation
    loghub_files = [
        ("loghub_openstack_2k", "OpenStack/OpenStack_2k.log", "Cloud System Logs (Loghub OpenStack 2k real log)"),
        ("loghub_hdfs_2k", "HDFS/HDFS_2k.log", "Distributed FS Logs (Loghub HDFS 2k real log)"),
        ("loghub_apache_2k", "Apache/Apache_2k.log", "Web Server Logs (Loghub Apache 2k real log)"),
    ]
    for lid, rel, dom in loghub_files:
        try:
            url = f"https://raw.githubusercontent.com/logpai/loghub/master/{rel}"
            raw = fetch_bytes(url, timeout=60)
            save_entry(
                manifest,
                item_id=lid,
                category="real_text",
                domain=dom,
                filename=Path(rel).name,
                raw=raw,
                source_urls=[url],
                fetched_utc=ts,
                dtype="text",
            )
        except Exception as e:
            print(f"[SKIP] {lid}: {e}")

    # 9. Real USGS GeoJSON -> NDJSON (one compact JSON feature per line, unmodified fields)
    try:
        url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.geojson"
        gj = json.loads(fetch_bytes(url, timeout=90).decode("utf-8"))
        feats = gj.get("features", [])
        # Keep first 1500 features for tractable Stitch + full NDJSON check
        nd_full = ("\n".join(json.dumps(f, separators=(",", ":")) for f in feats[:1500]) + "\n").encode("utf-8")
        save_entry(
            manifest,
            item_id="usgs_geojson_1500_ndjson",
            category="real_text",
            domain="Geospatial JSON/NDJSON (USGS all_month.geojson, first 1,500 features as NDJSON)",
            filename="usgs_geojson_1500.ndjson",
            raw=nd_full,
            source_urls=[url],
            fetched_utc=ts,
            dtype="text",
        )
    except Exception as e:
        print(f"[SKIP] usgs_geojson_1500_ndjson: {e}")

    # 10. Real NOAA CO-OPS 6-min raw JSON -> NDJSON (1 month, 7,440 compact JSON rows)
    try:
        url = (
            "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?"
            "begin_date=20250101&end_date=20250131&station=9414290&product=water_level"
            "&datum=MLLW&time_zone=gmt&units=metric&format=json"
        )
        rows = json.loads(fetch_bytes(url, timeout=60).decode("utf-8"))["data"]
        nd = ("\n".join(json.dumps(r, separators=(",", ":")) for r in rows) + "\n").encode("utf-8")
        save_entry(
            manifest,
            item_id="noaa_sf_tides_jan2025_ndjson",
            category="real_text",
            domain="Telemetry NDJSON (NOAA CO-OPS SF 9414290 Jan 2025 6-min JSON rows)",
            filename="noaa_sf_tides_jan2025.ndjson",
            raw=nd,
            source_urls=[url],
            fetched_utc=ts,
            dtype="text",
        )
    except Exception as e:
        print(f"[SKIP] noaa_sf_tides_jan2025_ndjson: {e}")

    # 11. Real public Illumina FASTQ (nf-core SARS-CoV-2 test_1.fastq.gz, gunzipped)
    try:
        url = "https://raw.githubusercontent.com/nf-core/test-datasets/modules/data/genomics/sarscov2/illumina/fastq/test_1.fastq.gz"
        raw_gz = fetch_bytes(url, timeout=90)
        raw_fq = gzip.decompress(raw_gz)
        save_entry(
            manifest,
            item_id="nfcore_sarscov2_illumina_fastq",
            category="real_text",
            domain="Genomics FASTQ (nf-core SARS-CoV-2 real Illumina paired-end reads R1)",
            filename="nfcore_sarscov2_test_1.fastq",
            raw=raw_fq,
            source_urls=[url],
            fetched_utc=ts,
            dtype="text",
        )
    except Exception as e:
        print(f"[SKIP] nfcore_sarscov2_illumina_fastq: {e}")

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nSaved {len(manifest)} EXP-027 datasets -> {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
