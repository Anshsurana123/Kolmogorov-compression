# Release & Milestone History (`CHANGELOG.md`)

Detailed technical progression of **The Kolmogorov File Compressor** across Phase 2 (`v0.5`), Phase 3 (`v1.0`), and Phase 4 (`v2.0`), with all metrics synced to immutable JSON logs in `evidence/runs/`.

---

## `v2.0.3`: Remaining Modularization & `EXP-027` Scale, Timing & Real-World Extension Audit

* **Remaining Monolith Splits (zero behavior change, full API re-exports preserved):**
  * `crates/kol-core/src/kolvec.rs` (1,833 lines) → `crates/kol-core/src/kolvec/` (`mod.rs`, `rans8.rs`, `bitpack.rs`, `exec.rs`, `encode.rs`, 281–520 lines each).
  * `python/kol/solvers/classical.py` (1,404 lines) → `python/kol/solvers/classical/` (`__init__.py`, `common.py`, `poly_periodic.py`, `harmonics.py`, `causal.py`, `dispatch.py`, 29–575 lines).
  * `python/kol/microscope.py` (1,244 lines) → `python/kol/microscope/` (`__init__.py`, `algebraic.py`, `spectral.py`, `info_theory.py`, `panel.py`, 39–410 lines).
  * `python/kol/lifter.py` (1,237 lines) → `python/kol/lifter/` (`__init__.py`, `types.py`, `table.py`, `binary.py`, 41–556 lines).
  * Fresh un-remapped Wasm32 rebuild (`+simd128`, `wasm-opt -Oz`) confirmed at `99,726 B` (`97.39 KiB < 100 KiB`) minimal / `177,434 B` (`173.28 KiB`) full (+357 B / +319 B strictly from longer submodule panic-location path strings); committed `web/*.wasm` remain at the `EXP-025b`/`EXP-026`-audited `--remap-path-prefix` builds (`99,369 B` / `177,115 B`).
* **`EXP-027` Encoder Wall-Clock Cost, Multi-MB Scale & Real-World Extensions (`benchmarks/run_exp027_scale_and_timing.py`, `evidence/runs/EXP-027_scale_and_timing.json`):**
  * **Blind timing:** `7/7` `EXP-017` blind files match frozen `f382352` byte counts (`Δ = 0 B`); scalar `KolVM-CL v3` encodes in `0.88–7.14 s` (`1.7–79.2 KB/s`) vs. `Pcodec` `0.39–5.72 ms` (`739×–13,009×` slower) and `zstd-19` `1.0–176.3 ms`.
  * **Multi-MB real-world `f64` (`1.03–10.43 MiB`):** `KolVec v4` beats `Pcodec` (`1.07×–1.08×`) and `Parquet (zstd-19)` (`1.32×–1.87×`) on **`3/4`** (`era5_boston_26yr` `10.43 MiB → 904,507 B` in `0.71 s`; `pacific_marine_4yr` `39,434 B`; `tokyo_aq_3yr` `137,660 B`, with `v3` at `1.20×–1.21×` vs `Pcodec`) at `1.7×–8.0×` faster encode than `zstd-19`, `106.7–114.7 MB/s` pure Wasm32 SIMD128, and `0.59–2.59 ms` $O(1)$ slice; honest loss on `usgs_earthquakes_2025` (`2.44 MiB`, `0.50×` v4 / `0.65×` v3 vs `Pcodec`). Also verified `era5_boston_6yr_raw_csv` (`2.31 MiB → 202,379 B`, `2.58×` vs `zstd-19`, `44.4 s`) and `mitbih_record101/103.dat` (`1.95 MB` each, `1.08×`/`1.12×` vs unpacked `Pcodec`, `41.1`/`56.2 s`).
  * **Real-world Archive v5 extensions:** Conditional Delta wins **`5/6`** vs `zstd --patch-from` (geomean `1.393×`, up to `1.96×`; `0.86×` on Kraken); `BB-ANS` achieves **`6/7`** positive net bit-back (`+556 B` net, `2/7` beat `zstd-19`, `0/7` beat standalone `Pcodec`); Stitch wins **`0/6`** vs `zstd-19` on real Loghub/FASTQ/NDJSON (`4/6` matched at `0.30×–0.97×`, `2/6` `NO MATCH`); frozen `EXP-018` router scores `61.3%` top-1 / `67.7%` top-3 zero-shot on 31 real channels (`0.0%` median, `210.4%` mean top-3 overhead, no gain over SFT base).

---

## Phase 4 (`v2.0`): Archive v5, Executable-Data Extensions & v2.0 Verification Audit (`EXP-022`–`EXP-026`)

Building on `v0.5` (`KolVM-CL`) and `v1.0` (`Track 3A` + `Track 3B`), **`v2.0` (Archive v5)** passed every gate of the automated **v2.0 Verification Audit** (`EXP-026`: `"all_gates_passed": true`) while **shrinking** `$C_{\text{wasm\_minimal}}$` by **`-2,039 B`** down to **`99,369 B` (`97.04 KiB < 100 KiB`)** (`$C_{\text{wasm\_full}} = 177,115\text{ B}$ / `172.96 KiB`):

| Phase 4 Capability | Mechanism (`Archive v5`, `#![no_std]`, Zero-FPU) | Verified Headline Result (`EXP-022`–`EXP-026`) |
| :--- | :--- | :--- |
| **Thesis C — `BB-ANS` Bit-Back (`0x0D`)** | Bijective LIFO 12-bit `RansStack` + base-15 `DiscreteLaplace` (`bbans.rs`) | **`+645 B` total strict positive net bit-back** across synthetic `spline16` (`+312 B`), `var16` (`+217 B`, `4.26×`, `1.15×` vs best ext), `micro_inr` (`+116 B`) vs exact `--no-bitback` Two-Part MDL (`EXP-023`) |
| **Stitch Executable Grammars (`CALL`/`RET`)** | `0x40..=0x43` bounded subroutines + domain-agnostic Stitch (`grammar_stitch.py`) | **5/5 zero-Zstd `$C_{\text{min}}$` wins** on synthetic structured text (`FASTQ` `1.38×`, OpenStack `NDJSON` `1.70×`, K8s `JSON` `3.90×`, `XML` `2.12×`, `HTML` `3.66×`) — **geomean `2.345×` smaller than `zstd-19` & `2.119×` smaller than `brotli-11`** (`EXP-023`) |
| **Axis A Chudnovsky $\pi$ (`CALL`/`RET`)** | 13-subroutine Base-$2^{60}$ Karatsuba + Karp-Markstein Newton (strictly outside `python/kol/`) | **`6,510 B`** (`0` residual B, `100%` `SHA-256` exact native & Wasm32): **`2.48×` fewer ops** (`589.3M` vs `1.46B` Machin), **`2.62×` faster native** (`9.73 s`), **`3.21×` faster Wasm32** (`9.44 s`; honest Tier-2 Levin-$Kt$ Pareto point, `tier1_500b_aspirational_met: false`, `EXP-022`) |
| **Zero-Decompression Pushdown Queries** | `O(|E|)` sparse fast-path + closed-loop tap + 64K checkpoint point lookup (`query.rs`) | **`12/12` exact anomalies** (`200 KB -> 139 B`), exact `SUM/MIN/MAX/COUNT`, **`131.66×` faster `O(1)` 16 MiB point lookup** (`1.206 ms` vs `158.76 ms`, `1/64` checkpoints, `4/4` exact, `EXP-024`) |
| **Progressive Lossy→Lossless Streaming** | Sign-magnitude `active_bits` bit-plane refinement + wire truncation (`progressive.rs`) | True wire-truncated Stage-0 previews: **`712.3×` (`92 B`) / `417.4×` (`157 B`)** (`wire_truncation_verified: true`); full byte-prefix progressive `SPARSE_RLE_PATCH` (`92 -> 298 B`, PSNR `63.13 -> 68.15 -> ∞ dB`) + honestly flagged monolithic rANS bit-plane preview (`wire_progressive: false` on Stages `1..99`) -> Stage-100 `SHA-256` exact (`EXP-024`) |
| **Conditional Delta $K(y \mid x)$ (`0x04`)** | Nonlinear `y = f(x) + r` + cryptographic `SHA-256(x)` binding (`conditional_delta.py`) | **`1.34×`** (`lora_ckpt_i16`), **`1.38×`** (`satellite_grid_i32`), **`2.37×`** (`sensor_recal_nl_i32`) vs `zstd --patch-from` on synthetic workloads (geomean `1.309×`, honest `0.67×` on `genomics_ref_u8`), `BaseRequired` & `BaseChecksumMismatch` traps verified (`EXP-024`) |
| **Empirical Structure Function Explorer** | Live Wasm32 SVG $h_x(\alpha)$ Pareto + `kol_query` + `kol_progressive` (`web/index.html`) | Verified live in Chromium (`0` console/page errors; `evidence/visuals/fig11`–`fig12`) |

### Phase 4 Verification Summary (`EXP-025a/b`, `EXP-026`)
* **Dual Transparent Decompressor Footprint:**
  * `$C_{\text{wasm\_minimal}} = 99,369\text{ B}$` (`97.04 KiB < 100 KiB`, `-2,039 B` vs `v1.0`, `web/kol_wasm.wasm`, `+simd128`): pure `#![no_std]`, zero-Zstd, zero-FPU, zero-`unsafe` universal decompressor supporting 100% of Archive v1–v5 (`KolVM-CL`, 64-lane `KolVec` at `192.0–370.3 MB/s` Wasm32 SIMD128 pure decode, `CALL`/`RET`/`EMIT_SLICE`, `0x0D CL_BB_ANS`, `0x04 MODE_CONDITIONAL_DELTA`, 64K checkpoints, `GeneralTable`, `FramedBinary`, `SHA-256`, bounded disassembler).
  * `$C_{\text{wasm\_full}} = 177,115\text{ B}$` (`172.96 KiB`, `web/kol_wasm_full.wasm`, `+simd128`): adds pure-Rust `#![no_std]` `ruzstd` (`ModDeltaZstd`/`ZstdFallback`) plus `explorer` analytics (`kol_query`, `kol_progressive`).
* **Test & Fuzz Verification:** **31/31** Rust `std+parallel` + **30/30** Rust `--no-default-features` + **59/59** `pytest` (including full Archive v1–v5 clean-room independent Python spec decoder, 1,000-program `KolLang` differential fuzz, `Soft-KolVM` warm-start test, and AST Zero-Domain-Template audit across `python/kol/`), **200,000 native** (`165,140/s`, `18/18` canonical checks, `0` panics) + **100,000 dual-Wasm32 fuzzing** (`0` Wasm traps, `0` RAM violations, `11/11` PoCs incl. 4 v5 traps, `1.63 MiB` peak RAM), **18/18 Wasm32 parity (`ALL_PASSED=true`)**, and **`EXP-026` v2.0 Verification Audit (`"all_gates_passed": true`)**.

---

## Phase 3 (`v1.0`): Neuro-Symbolic Synthesis (`3A`) + `KolVec` SIMD128 Storage (`3B`)

Building on the `v0.5` closed-loop foundation (`EXP-016`, `EXP-017`), **`v1.0` (Archive v4)** broke the ~20 MB/s scalar VM dispatch ceiling while separating both research tracks cleanly (`ADR-005`):

* **Track 3A (`Thesis A` — Automated Closed-Loop Program Synthesis, `EXP-018` & `EXP-020`):**
  * **`Soft-KolVM` (`python/kol/soft_vm.py`):** Differentiable exact MDL entropy + smooth $L_0$ autodiff optimizing 6-param harmonics (`11,343 -> 892` in `104.9 ms`) and 141-param Q12 2-layer ReLU micro-MLPs (`bpe 4.93 -> 1.20` in `209.7 ms`), plus Online Leaky-Bayes 0-changepoint switching (**`3,579 B`** on 2-regime noisy telemetry, beating the `3,964 B` prototype).
  * **Equality-Saturation E-Graph Minifier (`python/kol/egraph.py`):** Shrinks `KolLang` bytecode by **`23.47%–50.38%`** bit-exactly (`alice29.txt`: `44,834 B -> 44,802 B`).
  * **Compact 29.8K-Param Policy Router (`EXP-018`, `$0.00`):** CPU Rank-8 LoRA policy router routing across **12 `KolVM-CL` solver families** on **84 synthetic training / 36 validation episodes** (`1,160` unique Rust `kol-cli eval` runs; `W_base` SHA-256 frozen; val `top1: 75.0% -> 80.56%`, **`top3: 94.44% -> 97.22%`**, `rust_valid: 91.67% -> 100.0%`, mean verifiable MDL reward `0.0505 -> 0.0705` / `+0.0200` delta, `0.25 ms/ch`).
  * **Frozen Blind Held-Out Validation (`EXP-020`, `$0.00`):** **`6 / 7` L3 wins** (`+37.17%` to `+87.48%`), **Wilcoxon `p = 0.0156 < 0.05`**, `7 / 7` Wasm32 `SHA-256` exact; **§3.3 Modern Workloads** beat `Pcodec` (`1.120×`) on real 6-month 4-ch ERA5 `f64` grids (`12,374 B`, `real_third_party`) and beat `zstd-19`/`brotli-11`/`xz-9` on synthetic BF16 LLM weights (`175,607 B`, within `0.8%` of `DFloat11`/`ZipNN`, `synthetic_fixture`).
* **Track 3B (`Thesis B` — High-Speed Self-Decoding Executable Storage, `EXP-019`):**
  * **`KolVec` Archive v4 (`crates/kol-core/src/kolvec/`):** `#![no_std]` + `#![forbid(unsafe_code)]` 64-lane block-vector opcodes (`0x30..=0x3B`), 8-way interleaved rANS (`0x0B`), 64-element bitpacking (`0x0C`), and 64K State Checkpoints — inside `$C_{\text{wasm\_minimal}} = 99,369\text{ B}$` (`97.04 KiB < 100 KiB`).
  * **Throughput (16 MiB streams):** **`752.5–1,422.4 MB/s`** pure native AVX2+parallel (`178.6–280.9 MB/s` e2e w/ software `SHA-256` on non-SHA-NI CPU) and **`192.0–370.3 MB/s`** Wasm32 SIMD128 (`100%` Native === Wasm32 `SHA-256` exact).
  * **Pareto & Lakehouse Integration (`python/kol/arrow_duckdb.py`):** Across 6 real multi-channel physical corpora, scalar **`KolVM-CL v3`** beats `Pcodec` on **`5 / 6`** (`1.002×–1.110×`), while SIMD **`KolVec v4`** directly beats `Pcodec` on **`1 / 6`** (`pacific_marine_waves`: **`3,936 B`** vs `Pcodec` `4,819 B`, `1.224×`) and trades ~3%–12% size on the other 5 for GB/s vectorized decode + 64K random access. On a 500K-row (12 MiB) Arrow/DuckDB table, `kol_v4` is **`5.31×` smaller** than Parquet (`zstd-19`) with **`4.66 ms`** `$O(1)$` 1K-row 2-col slicing (`2/8` checkpoints) and **`9.05 ms`** exact DuckDB SQL queries.

---

## Phase 2 (`v0.5`): Closed-Loop `KolVM-CL` Breakthrough & Blind Held-Out Validation (`EXP-016` & `EXP-017`)

In `v0.3`, `KolVM`'s open-loop batch `EMIT` contract prevented synthesized programs from conditioning on true past values $x_{<t}$, leaving stochastic real-world data (`MIT-BIH ECG`, decimal IEEE-754 floats, English prose) stuck at 0% VM gain. **`v0.5` (`KolVM-CL`, Archive v3)** upgraded `KolVM` into a streaming closed-loop coroutine VM, **deleted** hardcoded `DELTA_ZIGZAG_RANS (0x05)` & `LPC_AR_ZIGZAG_RANS (0x06)` from Rust `residual` (shrinking `$C_{\text{wasm\_minimal}}$` by `-1,296 B` to `82,397 B / 80.47 KiB`), and replaced domain templates with de-guiltified domain-agnostic synthesizers (AST-audited for zero domain-named branches):

### Headline Zero-Zstd `$C_{\text{minimal}}$` Results (`EXP-016` & `EXP-016c`, 100% Native & Wasm32 `SHA-256` Exact)

| Workload | Raw Size | Strong External Baseline | **L2: CL Core DSP (`Delta/LPC`)** | **L3: `Kol` v0.5 (`$C_{\text{min}}$`, 0 Zstd)** | **Ratio vs. External** | Axis / Layer Classification & Disclosure |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| **`mitbih_record100.dat`** (ECG 212) | 1,950,000 B | 662,726 B *(FLAC -12)* | 573,842 B | **563,485 B** | **1.176×** | **Axis B / L3** (`cl_bayesian_switcher` + Huber cross-VAR; `-53.8 KB` vs v0.2; `0.56 MB/s` native / `0.50 MB/s` Wasm32) |
| **`boston_weather_2025_i32`** (6-ch) | 210,240 B | 32,655 B *(v0.3 `$C_{\text{full}}$` Zstd)* / 39,056 B *(WV-3)* | 34,712 B | **30,765 B** | **1.061×** *(vs Zstd)* / **1.270×** *(vs WV-3)* | **Axis B / L3** (autonomous Log-Link `fx_exp` OMP + seasonal `L=[24,48]` zero-gate; beats v0.3 `$C_{\text{full}}$` without Zstd) |
| **`real_openmeteo_temp_f64`** | 70,080 B | 5,891 B *(ALP+Zstd)* | 31,780 B | **5,828 B** | **1.011×** | **Axis B / L3** (pure-int `MUL_HI_U` rational lattice + `STEP_LATENT` + $E_{\text{exc}}$; `6.84 MB/s` native) |
| **`real_openmeteo_pressure_f64`** | 70,080 B | 5,334 B *(ALP+Zstd)* | 25,931 B | **5,026 B** | **1.061×** | **Axis B / L3** (pure-int `MUL_HI_U` rational lattice; `0` exceptions; `6.71 MB/s` native) |
| **`synth_transcendental_sine_f64`** | 80,000 B | 73,815 B *(ALP+Zstd)* | 51,726 B | **8,323 B** | **8.869×** | **Axis B / L3** (10-term Q1.62 `MUL_HI_S` minimax sine, `<= 96` ULPs; `2.67 MB/s` native) |
| **`t2_piecewise_6regime_noisy`** | 48,000 B | — | 5,079 B | **4,684 B** | **+7.78% vs L2** | **Axis B / L3** (Kalman-Bayes 6-regime online switcher, **0 stored changepoints**) |
| **`t2_llm_bitwise_xor_glitches`** | 40,000 B | 13,117 B *(zstd -19)* / 2,088 B *(Gemini)* | 10,179 B | **472 B** | **27.79×** | **Axis B / L3** (`$0` OE-SyGuS; `25.3 MB/s` native) |
| **`t2_llm_modular_sawtooth`** | 40,000 B | 2,941 B *(zstd -19)* / 1,238 B *(Gemini)* | 1,880 B | **541 B** | **5.44×** | **Axis B / L3** (`$0` OE-SyGuS; `24.3 MB/s` native) |
| **`alice29.txt`** (Canterbury prose) | 152,089 B | 46,487 B *(brotli -11)* | — | **44,834 B** | **1.037×** | **Strictly `L2_UNIVERSAL_BYTECODE_FALLBACK`** (bounded-RAM PPM-4 via `STEP_DIST`; `594.1 KiB` RAM = `4.00×`; `0.02 MB/s` native / `0.011 MB/s` Wasm32) |
| **`t1_pi_ascii_50k.txt`** ($\pi$ digits) | 50,000 B | 20,866 B *(Kol v0.2)* | — | **451 B** | **46.27×** *(vs v0.2)* | **Strictly Axis A (ISA Expressiveness Upper Bound)** (`388 B` Base-$10^{14}$ Machin, `0` residual, `56.0 KiB` RAM, Tier 2 archival `~1.46B` ops; zero $\pi$-check in `python/kol/`) |

### Frozen Blind Held-Out Domain Validation (`EXP-017` — Encoder Frozen at Git SHA `f382352`, Zero Code Edits)

After committing & freezing the entire `v0.5` encoder at commit `f3823528479c898f1fdd2bb8deba54522f4b8e1e` (0 diffs in `python/kol/` & `crates/`), we downloaded **7 completely unseen third-party domains** and ran the frozen encoder with **zero code edits**:

| Unseen Blind Held-Out Domain | Raw Size | `zstd -19` | Columnar `Pcodec` | `L2_CL_CORE_DSP` | **Frozen `Kol` v0.5 (`$C_{\text{min}}$`)** | **L3 Gain vs L2** | **vs `Pcodec`** | Wasm32 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `02_noaa_sf_tidal_water_level` (Oceanography) | 59,520 B | 16,703 B | 5,865 B | 44,451 B | **5,564 B** | **+87.48%** | **1.05× WIN** | `OK` |
| `03_kraken_xbtusd_ohlc` (Financial Markets) | 23,072 B | 7,067 B | 4,976 B | 10,930 B | **4,483 B** | **+58.98%** | **1.11× WIN** | `OK` |
| `06_pacific_marine_waves` (Marine Physics) | 95,040 B | 12,643 B | 4,819 B | 25,959 B | **4,808 B** | **+81.48%** | **1.00× WIN** | `OK` |
| `07_danube_river_discharge` (Hydrology) | 29,224 B | 8,265 B | 7,905 B | 22,222 B | **7,654 B** | **+65.56%** | **1.03× WIN** | `OK` |
| `05_tokyo_air_quality` (Atm. Chemistry) | 111,744 B | 24,349 B | 13,005 B | 43,388 B | **13,149 B** | **+69.69%** | 0.99× | `OK` |
| `04_usgs_earthquakes_30d` (Seismology) | 342,688 B | 137,844 B | 124,482 B | 317,102 B | **199,230 B** | **+37.17%** | 0.62× *(honest loss)* | `OK` |
| `08_wikipedia_mainpage_views` (Web Traffic) | 8,768 B | 7,566 B | 6,324 B | 6,460 B | **6,460 B** | 0.00% *(L2)* | 0.98× | `OK` |

---

## Reproducing Full Phase 4 Experiments (`EXP-022`–`EXP-026`)

```bash
PYTHONPATH=python uv run python benchmarks/run_exp022_phase4_chudnovsky_tier1.py
PYTHONPATH=python uv run python benchmarks/run_exp023_phase4_bbans_and_grammar.py
PYTHONPATH=python uv run python benchmarks/run_exp024_phase4_beyond_storage.py
./target/release/kol-cli fuzz 200000 --out evidence/runs/EXP-025a_v20_native_fuzz_200k.json
node web/fuzz_wasm.mjs 50000 --out evidence/runs/EXP-025b_v20_wasm_fuzz_100k.json
node web/verify_wasm_parity.mjs
PYTHONPATH=python uv run python benchmarks/run_exp026_executive_verdict_audit.py
```
