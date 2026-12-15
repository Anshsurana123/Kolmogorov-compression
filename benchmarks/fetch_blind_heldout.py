"""Fetch completely unseen third-party blind held-out datasets AFTER freezing the v0.5 encoder at git SHA f382352.
Saves raw API responses + canonical binary arrays + provenance metadata under benchmarks/data/blind_heldout/.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import io
import json
import urllib.request
from pathlib import Path

import numpy as np

OUT_DIR = Path(__file__).resolve().parents[1] / "benchmarks/data/blind_heldout"
OUT_DIR.mkdir(parents=True, exist_ok=True)
UA = {"User-Agent": "KolmogorovCompressorResearch/0.5 (academic-benchmark)"}


def fetch_bytes(url: str, timeout: int = 30) -> bytes:
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def main() -> None:
    manifest = []
    ts = dt.datetime.now(dt.timezone.utc).isoformat()

    # 1. NOAA SWPC Solar Wind Magnetometer (Heliophysics / Space Weather)
    try:
        url = "https://services.swpc.noaa.gov/products/solar-wind/mag-7-day.json"
        raw = fetch_bytes(url)
        rows = json.loads(raw.decode("utf-8"))
        # Header: ['time_tag', 'bx_gsm', 'by_gsm', 'bz_gsm', 'lon_gsm', 'lat_gsm', 'bt']
        clean = []
        for r in rows[1:]:
            if all(r[k] is not None for k in range(1, 7)):
                clean.append([float(r[k]) for k in range(1, 7)])
        arr = np.array(clean, dtype="<f8")
        p = OUT_DIR / "01_noaa_swpc_solar_wind_mag_6ch_f64.bin"
        p.write_bytes(arr.tobytes())
        manifest.append({
            "id": "01_noaa_swpc_solar_wind_mag",
            "domain": "Heliophysics / Space Weather (DSCOVR L1 Magnetometer 6-ch f64)",
            "source_url": url,
            "fetched_utc": ts,
            "file": p.name,
            "shape": list(arr.shape),
            "dtype": "f64",
            "raw_bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
        print(f"[OK] 01 NOAA SWPC Solar Wind Mag: shape={arr.shape}, {p.stat().st_size:,} B")
    except Exception as e:
        print(f"[SKIP] 01 NOAA SWPC: {e}")

    # 2. NOAA CO-OPS Tidal Water Level (Oceanography — San Francisco Station 9414290, 6-min)
    try:
        url = (
            "https://api.tidesandcurrents.noaa.gov/api/prod/datagetter?"
            "begin_date=20250101&end_date=20250131&station=9414290&product=water_level"
            "&datum=MLLW&time_zone=gmt&units=metric&format=json"
        )
        raw = fetch_bytes(url)
        data = json.loads(raw.decode("utf-8"))["data"]
        vals = [float(d["v"]) for d in data if d.get("v")]
        arr = np.array(vals, dtype="<f8")
        p = OUT_DIR / "02_noaa_sf_tidal_water_level_f64.bin"
        p.write_bytes(arr.tobytes())
        manifest.append({
            "id": "02_noaa_sf_tidal_water_level",
            "domain": "Oceanography / Astronomical Tides (NOAA SF 6-min Water Level f64)",
            "source_url": url,
            "fetched_utc": ts,
            "file": p.name,
            "shape": [int(arr.size)],
            "dtype": "f64",
            "raw_bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
        print(f"[OK] 02 NOAA SF Tides: shape={arr.shape}, {p.stat().st_size:,} B")
    except Exception as e:
        print(f"[SKIP] 02 NOAA Tides: {e}")

    # 3. Financial Market OHLC Candles (Kraken Public API XBTUSD 5-min candles)
    try:
        url = "https://api.kraken.com/0/public/OHLC?pair=XBTUSD&interval=5"
        raw = fetch_bytes(url)
        obj = json.loads(raw.decode("utf-8"))["result"]
        pair_key = next(k for k in obj.keys() if k != "last")
        rows = obj[pair_key]
        # [time, open, high, low, close, vwap, volume, count]
        arr = np.array([[float(r[1]), float(r[2]), float(r[3]), float(r[4])] for r in rows], dtype="<f8")
        p = OUT_DIR / "03_kraken_xbtusd_ohlc_4ch_f64.bin"
        p.write_bytes(arr.tobytes())
        manifest.append({
            "id": "03_kraken_xbtusd_ohlc",
            "domain": "Financial Markets (Kraken XBT/USD 5-min OHLC 4-ch f64)",
            "source_url": url,
            "fetched_utc": ts,
            "file": p.name,
            "shape": list(arr.shape),
            "dtype": "f64",
            "raw_bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
        print(f"[OK] 03 Kraken XBT/USD OHLC: shape={arr.shape}, {p.stat().st_size:,} B")
    except Exception as e:
        print(f"[SKIP] 03 Kraken OHLC: {e}")

    # 4. USGS 30-Day Global Earthquake Catalog (Seismology)
    try:
        url = "https://earthquake.usgs.gov/earthquakes/feed/v1.0/summary/all_month.csv"
        raw = fetch_bytes(url)
        rdr = list(csv.reader(io.StringIO(raw.decode("utf-8"))))
        # cols: time(0), latitude(1), longitude(2), depth(3), mag(4)
        clean = []
        for r in rdr[1:]:
            if len(r) >= 5 and all(r[k] != "" for k in (1, 2, 3, 4)):
                clean.append([float(r[1]), float(r[2]), float(r[3]), float(r[4])])
        arr = np.array(clean, dtype="<f8")
        p = OUT_DIR / "04_usgs_earthquakes_30d_4ch_f64.bin"
        p.write_bytes(arr.tobytes())
        manifest.append({
            "id": "04_usgs_earthquakes_30d",
            "domain": "Seismology (USGS 30-Day Global Earthquakes lat/lon/depth/mag 4-ch f64)",
            "source_url": url,
            "fetched_utc": ts,
            "file": p.name,
            "shape": list(arr.shape),
            "dtype": "f64",
            "raw_bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
        print(f"[OK] 04 USGS Earthquakes: shape={arr.shape}, {p.stat().st_size:,} B")
    except Exception as e:
        print(f"[SKIP] 04 USGS Earthquakes: {e}")

    # 5. Atmospheric Chemistry / Air Quality (Tokyo — PM10, PM2.5, CO, NO2, O3, UV)
    try:
        url = (
            "https://air-quality-api.open-meteo.com/v1/air-quality?"
            "latitude=35.6895&longitude=139.6917&hourly=pm10,pm2_5,carbon_monoxide,"
            "nitrogen_dioxide,ozone,uv_index&past_days=92"
        )
        raw = fetch_bytes(url)
        h = json.loads(raw.decode("utf-8"))["hourly"]
        keys = ["pm10", "pm2_5", "carbon_monoxide", "nitrogen_dioxide", "ozone", "uv_index"]
        n = len(h[keys[0]])
        clean = []
        for i in range(n):
            vals = [h[k][i] for k in keys]
            if all(v is not None for v in vals):
                clean.append([float(v) for v in vals])
        arr = np.array(clean, dtype="<f8")
        p = OUT_DIR / "05_tokyo_air_quality_6ch_f64.bin"
        p.write_bytes(arr.tobytes())
        manifest.append({
            "id": "05_tokyo_air_quality",
            "domain": "Atmospheric Chemistry / Air Quality (Tokyo 92d 6-ch f64)",
            "source_url": url,
            "fetched_utc": ts,
            "file": p.name,
            "shape": list(arr.shape),
            "dtype": "f64",
            "raw_bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
        print(f"[OK] 05 Tokyo Air Quality: shape={arr.shape}, {p.stat().st_size:,} B")
    except Exception as e:
        print(f"[SKIP] 05 Tokyo Air Quality: {e}")

    # 6. Marine Wave / Swell Physics (Honolulu Pacific — 5-ch f64)
    try:
        url = (
            "https://marine-api.open-meteo.com/v1/marine?"
            "latitude=21.3069&longitude=-157.8583&hourly=wave_height,wave_period,"
            "swell_wave_height,wind_wave_height,sea_surface_temperature&past_days=92"
        )
        raw = fetch_bytes(url)
        h = json.loads(raw.decode("utf-8"))["hourly"]
        keys = ["wave_height", "wave_period", "swell_wave_height", "wind_wave_height", "sea_surface_temperature"]
        n = len(h[keys[0]])
        clean = []
        for i in range(n):
            vals = [h[k][i] for k in keys]
            if all(v is not None for v in vals):
                clean.append([float(v) for v in vals])
        arr = np.array(clean, dtype="<f8")
        p = OUT_DIR / "06_pacific_marine_waves_5ch_f64.bin"
        p.write_bytes(arr.tobytes())
        manifest.append({
            "id": "06_pacific_marine_waves",
            "domain": "Physical Oceanography / Wave Superposition (Honolulu Pacific 5-ch f64)",
            "source_url": url,
            "fetched_utc": ts,
            "file": p.name,
            "shape": list(arr.shape),
            "dtype": "f64",
            "raw_bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
        print(f"[OK] 06 Pacific Marine Waves: shape={arr.shape}, {p.stat().st_size:,} B")
    except Exception as e:
        print(f"[SKIP] 06 Pacific Marine Waves: {e}")

    # 7. Hydrology / Danube River Discharge (GloFAS daily 2020-2025, f64)
    try:
        url = (
            "https://flood-api.open-meteo.com/v1/flood?"
            "latitude=48.2082&longitude=16.3738&daily=river_discharge"
            "&start_date=2016-01-01&end_date=2025-12-31"
        )
        raw = fetch_bytes(url)
        vals = [float(v) for v in json.loads(raw.decode("utf-8"))["daily"]["river_discharge"] if v is not None]
        arr = np.array(vals, dtype="<f8")
        p = OUT_DIR / "07_danube_river_discharge_f64.bin"
        p.write_bytes(arr.tobytes())
        manifest.append({
            "id": "07_danube_river_discharge",
            "domain": "Hydrology (Danube River 10-Year Daily Discharge f64)",
            "source_url": url,
            "fetched_utc": ts,
            "file": p.name,
            "shape": [int(arr.size)],
            "dtype": "f64",
            "raw_bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
        print(f"[OK] 07 Danube River Discharge: shape={arr.shape}, {p.stat().st_size:,} B")
    except Exception as e:
        print(f"[SKIP] 07 Danube River Discharge: {e}")

    # 8. Web Traffic / Wikimedia Daily Pageviews (en.wikipedia Main_Page 2020-2025, i32)
    try:
        url = (
            "https://wikimedia.org/api/rest_v1/metrics/pageviews/per-article/"
            "en.wikipedia/all-access/all-agents/Main_Page/daily/20200101/20251231"
        )
        raw = fetch_bytes(url)
        items = json.loads(raw.decode("utf-8"))["items"]
        arr = np.array([int(it["views"]) for it in items], dtype="<i4")
        p = OUT_DIR / "08_wikipedia_mainpage_views_i32.bin"
        p.write_bytes(arr.tobytes())
        manifest.append({
            "id": "08_wikipedia_mainpage_views",
            "domain": "Web Traffic Telemetry (Wikimedia Main_Page Daily Views 2020-2025 i32)",
            "source_url": url,
            "fetched_utc": ts,
            "file": p.name,
            "shape": [int(arr.size)],
            "dtype": "i32",
            "raw_bytes": p.stat().st_size,
            "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
        })
        print(f"[OK] 08 Wikipedia Pageviews: shape={arr.shape}, {p.stat().st_size:,} B")
    except Exception as e:
        print(f"[SKIP] 08 Wikipedia Pageviews: {e}")

    (OUT_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\nFetched {len(manifest)} blind held-out domains -> {OUT_DIR / 'manifest.json'}")


if __name__ == "__main__":
    main()
