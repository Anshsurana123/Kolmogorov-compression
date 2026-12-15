# Exhaustive Red-Team Audit, Failures, Bugs & Limitations (`failed.md`)

> [!IMPORTANT]
> **Historical Status vs. Live Post-v0.2 Audit:**
> - **Round 1 (Sections 1–9 below, pre-v0.2 `EXP-006`/`EXP-007`):** Preserved append-only as historical engineering evidence. All 11 pre-v0.2 security/code bugs (`BUG-SEC-01`–`03`, `BUG-CODE-01`–`14`) were remediated in **v0.2** (`EXP-008`, `EXP-005b`), flipping third-party View 1 from `0/4` → `4/4` wins and View 2 from `0/6` → `4/4` wins (with `EXP-009` subsequently isolating that 95.2%–100.0% of real-world third-party compression came from Layers 1+2 Lift+DSP rather than Layer-3 `KolVM`).
> - **Round 2 (Section 10 below, post-v0.2 `EXP-010`, 2026-12-10 — REMEDIATED in `v0.3`):** A brand-new adversarial audit of `v0.2` uncovered **10 reproducible security, compiler, spec, and performance defects** (including a **61-byte Wasm32 OOM trap** and **silent `KolLang` register-clobbering miscompilation**) that bypassed v0.2's 19/19 Rust tests, 24/24 Python tests, and 200k native / 10k Wasm fuzzers (`EXP-010_post_v02_round2_audit.json`). **All 10/10 defects were remediated and verified in `v0.3`** (`EXP-011`: `0/10` reproduced; `EXP-012`/`EXP-012b`: 200k native + 100k dual-Wasm32 fuzz = `0` panics/traps/RAM violations; `0/1,000` `KolLang` differential miscompilations; 25/25 `std` + 24/24 `no_std` Rust + 39/39 `pytest` PASS).

> [!CAUTION]
> **#1 CRITICAL REALITY CHECK (HISTORICAL ROUND 1, PRE-v0.2) — SELF-GENERATED DATA ONLY (HOME-FIELD ADVANTAGE):**
> Up through commit `e0b3eda` (`EXP-000` through `EXP-004b`, `paper.md` v0.5), **100% of our benchmark datasets (15/15 files across Tiers 1–4 + LLM challenges) were generated or authored by ourselves** (`benchmarks/generate_corpus.py`, `benchmarks/run_exp004_llm.py`, `benchmarks/challenge.py`). Even the datasets labeled **"Tier 3: Real-World IoT Telemetry"** (`t3_iot_weather_station_5ch.bin`, `t3_sensor_3harmonic_vibration.bin`, `t3_iot_telemetry_ascii.csv`) were **synthetic Python simulations** written using `sin()`, linear ramps, and `V*I/1000`—the exact mathematical families our own solvers search for! Even `t4_natural_english_prose.txt` was concatenated from our own workspace Markdown files rather than a third-party corpus (Canterbury/Silesia).
>
> **This system is currently engineered and validated ONLY for our own synthetic data—NOT arbitrary third-party real-world files.** When we downloaded **4 genuine third-party datasets** in `EXP-007` (Open-Meteo ERA5 Boston 2025 Weather, PhysioNet MIT-BIH Record 100 Hospital ECG, NOAA Ocean Buoy 41009, USGS 7-Day Earthquakes), our compressor scored:
> - **0 / 4 WINS** on raw as-downloaded third-party files (`1.54×` to `4.28×` **worse** than `zstd -19`!).
> - **0 / 6 WINS** against simple strong domain baselines (`Columnar Delta-1 + Byte-Shuffle + zstd -19` and `LPC(AR-4) + Byte-Shuffle + zstd -19`) **even after we manually cleaned and integer-quantized the third-party data** into `Kol`'s ideal `i32` columnar format!

---

## Audit Metadata & Reproducible Proof Scripts

Every bug, crash, panic, security vulnerability, and benchmark loss cataloged below was **empirically reproduced and logged** (zero speculation, zero fabricated numbers):
- **Strong Domain Baselines + 12 Bug/Security PoCs + 28 Hostile Scenarios (`EXP-006`):** [`benchmarks/redteam_audit.py`](benchmarks/redteam_audit.py) → [`evidence/runs/EXP-006_redteam_failures.json`](evidence/runs/EXP-006_redteam_failures.json)
- **Genuine Third-Party Weather / ECG / Ocean Buoy / Seismic Benchmark (`EXP-007`):** [`benchmarks/run_exp007_third_party.py`](benchmarks/run_exp007_third_party.py) → [`evidence/runs/EXP-007_third_party_realworld.json`](evidence/runs/EXP-007_third_party_realworld.json)
- **Live LLM Failure Traces (`EXP-004`, `EXP-004b`):** [`evidence/runs/EXP-004_llm_detective.json`](evidence/runs/EXP-004_llm_detective.json), [`evidence/runs/EXP-004b_llm_detective_v2.json`](evidence/runs/EXP-004b_llm_detective_v2.json)

**Summary Tally of Discovered Problems:**
- **4** Home-field / benchmark-validity / third-party reality failures (`CRITICAL`)
- **3** Exploitable release-mode **PANIC / Wasm-TRAP DoS vulnerabilities** that bypassed our 100k fuzzer (`CRITICAL`)
- **1** `4×–5×` memory amplification DoS flaw (`HIGH`)
- **14** Concrete code, compiler, math, polisher, and accounting bugs (`HIGH` / `MEDIUM`)
- **28** Real-world data-format, signal-modeling, and solver-fragility failure scenarios (`HIGH`)
- **6** Fundamental `KolVM` ISA, fuel, scratchpad, and scaling limits (`HIGH`)
- **8** Live LLM Detective & Error Microscope failures (`HIGH`)
- **9** Fuzzer, spec, paper, documentation, reproducibility, and Web UI contradictions (`MEDIUM`)

---

## 1. Benchmark Bias & Third-Party Real-World Failure (`CRITICAL`)

### 1.1 Zero Third-Party Data in All Prior Benchmarks (`EXP-000`–`EXP-004b`)
- **Where:** `benchmarks/generate_corpus.py:42-265`, `benchmarks/run_exp004_llm.py:47-96`, `benchmarks/challenge.py:27-57`.
- **The Problem:** Every single file in our 12-file corpus and 3-file LLM suite was generated by our own scripts:
  - `t3_iot_weather_station_5ch.bin` & `t3_iot_telemetry_ascii.csv` are labeled `"Tier3_RealWorldIoT"` in `paper.md` Table 1 & §5.2, yet they were synthesized from exact stationary sinusoids (`day_omega = 2*pi/1440`) + i.i.d. Gaussian noise + exact bilinear formulas (`(temp*hum)//10000 + temp`)—an exact 1-to-1 match with `solvers.py`!
  - Even `t4_natural_english_prose.txt` is our own workspace Markdown (`LITERATURE.md`, `paper.md`, `THEORY.md`), NOT a standard third-party corpus (Canterbury/Calgary/Silesia).
  - Even `benchmarks/challenge.py` ("Live Seeded Proof-of-Discovery Challenge") only randomizes coefficients inside the exact 3 templates our classical solvers already implement (`linear ts`, `2-sine sum`, `bilinear product`). It rules out *memorization of constants*, NOT *model-family overfitting*!
  - In `run_exp004_llm.py:69`, `t2_llm_piecewise_regime_noisy.bin` puts its regime jump at `i = 5000 = N // 2`, while `detective.py:147-151` specifically slices `mid = n // 2; arr[mid-4 : mid+6]`—accidentally hand-delivering the exact breakpoint to the LLM (and even with that unintentional hint, Flash-Lite still missed it!).

### 1.2 Live Third-Party Benchmark Wipeout (`EXP-007`: Genuine Public Weather, ECG, Ocean Buoy & Seismic Data)
We downloaded 4 genuine, small public third-party files (`benchmarks/run_exp007_third_party.py`):
1. **Open-Meteo ERA5 Historical Weather Archive** (Boston/Cambridge MA, full year 2025, 8,760 hourly rows × 6 physical channels): `403,464 B` CSV
2. **PhysioNet MIT-BIH Arrhythmia Database Record 100** (real 2-lead 360 Hz hospital ECG, format 212): `1,950,000 B` `.dat`
3. **NOAA NDBC Ocean Weather Buoy 41009** (Cape Canaveral FL, 45-day live 10-min telemetry, 6,430 rows): `604,420 B` `.txt`
4. **USGS Real-Time Global Earthquake Catalog** (7-day global seismic feed): `502,638 B` CSV

#### View 1 — Raw As-Downloaded Third-Party Files (**0 / 4 Wins — Complete Collapse**):
| Real Third-Party File | Raw (B) | `zstd -19` | `xz -9` | `brotli -11` | **Our `Kol`** | `Kol` vs `zstd` | Root Cause of Failure |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :--- |
| **Open-Meteo Boston 2025 Weather CSV** | 403,464 | **95,678** | 73,800 | 80,854 | 184,278 | **0.52× (1.93× worse)** | 3 metadata preamble lines + UTF-8 `°C`/`W/m²` header + ISO-8601 timestamps + float decimals broke `LIFT_CSV_SCHEMA` → bare Order-0 byte rANS |
| **PhysioNet MIT-BIH Rec 100 ECG (`.dat`)** | 1,950,000 | **974,577** | 835,328 | 892,390 | 1,504,642 | **0.65× (1.54× worse)** | 12-bit bit-packed MIT-BIH Format 212 (`3 bytes = 2 samples`) is invisible to `M × i32` stride detector → `poly_const` + Order-0 rANS |
| **NOAA Ocean Buoy 41009 (`.txt`)** | 604,420 | **50,116** | 43,192 | 48,912 | 214,726 | **0.23× (4.28× worse)** | Space-delimited `#` headers + floats + `MM` missing-sensor flags (`WTMP` offline!) + `+1.4` signs broke CSV lifter → `4.28×` worse than `zstd` |
| **USGS 7-Day Global Earthquakes CSV** | 502,638 | **128,264** | 117,420 | 118,795 | 309,236 | **0.41× (2.41× worse)** | Mixed ISO timestamps, floats, quoted place names, empty cells broke CSV lifter → `2.41×` worse than `zstd` |

#### View 2 — Manually Cleaned & Integer-Quantized Third-Party Columns (**0 / 6 Wins vs. Simple Domain Baselines!**):
Even after we **manually parsed, dropped `MM`/missing rows, and quantized** the real third-party files into clean `i32` columns (giving `Kol` its absolute best-case input):

| Clean Real Third-Party Dataset | Raw (B) | Raw `zstd -19` | `Parquet v2 ZSTD-19` | `Col Delta1 + Shuf + zstd` | `Col Delta2 + Shuf + zstd` | `Col LPC4 + Shuf + zstd` | **Our `Kol`** | `Kol` vs Raw `zstd` | `Kol` vs Best Domain |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Boston 2025 Weather (6-ch `i32` bin)** | 210,240 | 79,662 | 73,467 | 33,414 | 34,405 | **32,480** | 40,972 | WIN 1.94× | **LOSS 0.79×** |
| **Boston 2025 Weather (6-ch canonical CSV)** | 265,499 | 79,148 | 73,467 | 33,477 | 34,468 | **32,551** | 41,032 | WIN 1.93× | **LOSS 0.79×** |
| **MIT-BIH Rec 100 ECG (2-ch 30k `i32` bin)** | 240,000 | 51,209 | 47,834 | **38,506** | 40,481 | 39,258 | 47,413 | WIN 1.08× | **LOSS 0.81×** |
| **MIT-BIH Rec 100 ECG (1-ch MLII `i32` bin)** | 120,000 | 23,431 | 24,271 | **19,292** | 20,062 | 19,807 | 23,433 | TIE 1.00× | **LOSS 0.81×** |
| **NOAA Buoy 41009 (5-ch `i32` bin)** | 124,600 | 20,046 | 18,339 | **15,016** | 16,203 | 16,329 | 23,323 | **LOSS 0.86×** | **LOSS 0.64×** |
| **NOAA Buoy 41009 (5-ch canonical CSV)** | 128,400 | 19,487 | 18,339 | **15,069** | 16,256 | 16,390 | 23,373 | **LOSS 0.83×** | **LOSS 0.65×** |

**The Deep Scientific Discovery Exposed by `EXP-007` (Why Real Physics Broke Our Assumptions):**
1. **What actually worked on real data:** On real 2025 Boston weather, `Kol` genuinely discovered `harmonic_boost_L2` (seasonal + diurnal temperature cycles) AND autonomously discovered the real thermodynamic coupling `dew_point ≈ f(temp, humidity)` (`causal_bi_ch1_ch2_s1000`), beating raw `zstd -19` (`1.94×`) and **Apache Parquet v2 (`1.79×`)**.
2. **Why `Kol` STILL lost to simple `Delta-1 / LPC4 + Byte-Shuffle + zstd` by 19–36% on EVERY single real third-party dataset:**
   - **Autocorrelated Non-Stationary Residuals (The #1 Theoretical Blind Spot!):** In synthetic datasets (`generate_corpus.py`), we added *i.i.d.* white noise (`rng.normal`, `rng.laplace`). In real weather (3-day cold fronts, barometric pressure walks, passing storms), real ocean buoys (wind gusts), and real human ECG (heart-rate variability / irregular R-R beat intervals), **residuals $r_t = x_t - \hat{x}_t$ are strongly temporally autocorrelated ($r_t \approx r_{t-1}$)**!
   - Because our `MOD_ZIGZAG_RANS` is a **memoryless Order-0 coder**, it pays the full marginal entropy of a `-8°C` cold front **72 hours in a row**, whereas trivial `Delta-1` (`x[t] - x[t-1]`) or `LPC(4)` collapses persistent weather fronts, barometric walks, and smooth ECG deflections immediately!
   - Real solar radiation (`ch5` in Boston weather) is a **rectified half-wave `max(0, sin(...))`** modulated by clouds—not a global sine—so `Kol` fell back to `poly_quad_ransac_s1`!
   - Real barometric pressure (`ch4`) and buoy wind speed/gusts (`ch0`, `ch1`) have no global periodic equation—they are stochastic AR(1)/random-walk processes—so `Kol` fell back to `poly_const`!

### 1.3 Weak Baselines on Our OWN 12-File Corpus (`EXP-006` Part A)
In `EXP-001`–`EXP-003` and `paper.md` Table 2, we ONLY compared numeric binary arrays against byte-level dictionary codecs (`gzip`, `bzip2`, `xz`, `brotli`, `zstd -19`), omitting trivial 10-line numeric domain baselines (`Delta-1/2 + Byte-Shuffle + zstd`, `LPC4 + Byte-Shuffle + zstd`, and `Apache Parquet v2`). When we tested them in `EXP-006` Part A on **our own synthetic corpus**:

| Our Synthetic Dataset | Raw `zstd -19` | `Parquet v2 ZSTD-19` | `Col Delta1 + Shuf + zstd` | `Col Delta2 + Shuf + zstd` | `Col LPC4 + Shuf + zstd` | **Our `Kol-P2`** | Claimed vs `zstd` | **Honest vs Best Domain** |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| `t1_fibonacci_mod32.bin` | 100,012 | 100,499 | 65,207 | 65,207 | 94,174 | **132** | 757.7× | **WIN 494.0×** |
| `t2_unseen_custom_lcg.bin` | 100,012 | 100,499 | 58,298 | 51,095 | 100,052 | **125** | 800.1× | **WIN 408.8×** |
| **`t2_unseen_poly_sparse_spikes.bin`** | 39,773 | 40,415 | 5,839 | **4,987** | 14,178 | 5,467 | 7.28× | **LOSS 0.91× (`Delta2` beats us!)** |
| `t2_unseen_dual_harmonic_noisy.bin` | 31,279 | 32,325 | 23,034 | 19,832 | 18,956 | **11,690** | 2.68× | **WIN 1.62×** *(cut from 2.68×!)* |
| `t2_unseen_4ch_causal_telemetry.bin` | 60,010 | 58,570 | 28,756 | 32,196 | 28,216 | **11,531** | 5.20× | **WIN 2.45×** *(cut from 5.20×!)* |
| `t3_iot_weather_station_5ch.bin` | 62,203 | 57,804 | 32,310 | 34,696 | 30,955 | **17,326** | 3.59× | **WIN 1.79×** *(cut from 3.59×!)* |
| `t3_sensor_3harmonic_vibration.bin` | 25,694 | 26,468 | 25,310 | 22,355 | 21,757 | **13,621** | 1.89× | **WIN 1.60×** *(cut from 1.89×!)* |
| `t3_iot_telemetry_ascii.csv` | 19,383 | 19,362 | 10,373 | 11,230 | 10,202 | **6,144** | 3.15× | **WIN 1.66×** *(cut from 3.15×!)* |

- **Embarrassing Catch:** On `t2_unseen_poly_sparse_spikes.bin`, where we touted a **7.28×** victory over `zstd -19`, a 5-line **`Delta-2 + Byte-Shuffle + zstd -19`** (`4,987 B`) actually **BEATS our entire Kolmogorov pipeline (`5,467 B`) by 9%**! Why? Because the second finite difference of any quadratic is a constant $2c_2$ with zero integer-division rounding error, and `zstd` compresses the sparse spikes better than our Order-0 rANS!
- On every noisy multi-harmonic/IoT synthetic file, a simple `LPC(4) + Shuffle + zstd` baseline **cuts our claimed compression advantage roughly in half** (`3.59× → 1.79×`, `5.20× → 2.45×`, `2.68× → 1.62×`, `3.15× → 1.66×`).

### 1.4 Small Corpus Size & Single-Seed Statistical Blindness
- Every benchmark file in `EXP-001`–`EXP-003` is tiny (`36 KB – 200 KB`), fitting entirely inside L1/L2 CPU cache and masking RAM amplification, subprocess latency, and long-horizon drift.
- All results in `EXP-001`–`EXP-003` come from **one single random seed** (`20261209`) with zero multi-seed variance or confidence intervals.

---

## 2. Exploitable Security & DoS Vulnerabilities (`CRITICAL` / `HIGH`)

> [!WARNING]
> **These 3 panic bugs directly violate `CLM-001` and `THREAT_MODEL.md` ("Zero Panics on Untrusted Inputs"), and ALL THREE escaped our 100,000-input `EXP-005` fuzzer!**

### 2.1 `[BUG-SEC-01]` Release-Mode Panic Crash on Native `kol-cli` via Unchecked `pos + prog_len` Overflow (`CRITICAL`)
- **Location:** `crates/kol-core/src/archive.rs:685` (and identical bugs at lines `612`, `624`, `695`!).
- **Code:**
  ```rust
  if pos + prog_len > archive.len() { return Err(ArchiveError::TruncatedPayload); }
  let prog_bytes = &archive[pos..pos + prog_len];
  ```
- **Exploit & Verified PoC (`EXP-006`):** A **97-byte** malicious `.kol` archive encodes `prog_len = u64::MAX - 10` (a 10-byte LEB128 varint). On 64-bit release builds, `usize::try_from` succeeds, and `pos + prog_len` (`65 + (u64::MAX - 10)`) **wraps around to `54`**, bypassing `54 > 97` (`false`) and crashing line 688:
  ```text
  thread 'main' panicked at crates\kol-core\src\archive.rs:688:42:
  slice index starts at 65 but ends at 54
  (exit code 3221226505)
  ```
- **Same unchecked arithmetic pattern exists at:** `archive.rs:612` (`pos + original_size`), `archive.rs:624` (`pos + hdr_len + 2`), `archive.rs:685` (`pos + prog_len`), `archive.rs:695` (`pos + res_len`), `residual.rs:444` (`pos + 2`), `residual.rs:449` (`pos + active * 3 + 4`). All must use `checked_add`.

### 2.2 `[BUG-SEC-02]` 32-Bit WebAssembly Runtime Trap DoS + Permanent Browser Tab Poisoning (`CRITICAL`)
- **Location:** `crates/kol-core/src/archive.rs:685, 695` + `crates/kol-wasm/src/lib.rs:22, 48` + `web/index.html:150`.
- **Exploit & Verified PoC (`EXP-006`):** On `wasm32`, `usize` is 32 bits (`u32::MAX`). A **124-byte** `.kol` file with 5-byte varint `prog_len = 0xFFFF_FFF0` wraps `pos + prog_len` on `wasm32` and crashes `web/kol_wasm.wasm` with **`RuntimeError: unreachable`**.
- **Cascading Browser DoS:** `kol-wasm` holds global state in `static STATE: SyncCell(RefCell<WasmState>)` using `borrow_mut()`, and `web/index.html:150` has **no `try/catch`** around `kol_decompress()`. Because Wasm aborts on panic without dropping `RefMut`, **one 124-byte malicious drop permanently kills the entire Wasm instance and freezes the browser app until full reload!**

### 2.3 `[BUG-SEC-03]` 32-Bit WebAssembly Panic via Unchecked `off + 4` in `READ_CH_I32LE` (`CRITICAL`)
- **Location:** `crates/kol-core/src/vm.rs:491`.
- **Code:**
  ```rust
  let off = elem.checked_mul(4).ok_or(VmError::InvalidChannelAccess)?;
  if off + 4 > ch.len() { return Err(VmError::InvalidChannelAccess); }
  let val = i32::from_le_bytes([ch[off], ch[off + 1], ch[off + 2], ch[off + 3]]);
  ```
- **Exploit & Verified PoC (`EXP-006`):** A **75-byte** `.kol` file executes `READ_CH_I32LE` with `elem = 0x3FFF_FFFF`. On 32-bit Wasm, `elem.checked_mul(4)` succeeds (`off = 0xFFFF_FFFC`), then `off + 4` **wraps to `0`**, bypassing `0 > ch.len()` (`false`) and panicking on `ch[0xFFFF_FFFC]` with **`RuntimeError: unreachable`**!

### 2.4 `4×` to `5×` Memory Amplification Attack Under `LIFT_CSV_SCHEMA` (`HIGH`)
- **Location:** `crates/kol-core/src/archive.rs:657-673` & `738`.
- **Problem:** For `LIFT_CSV_SCHEMA`, `max_ch_total = original_size.saturating_mul(4)`. A tiny ~200-byte malicious `.kol` archive declaring `original_size = 64 MiB` (`<= max_output_bytes`) can force the decoder to allocate **`256 MiB` (`4×` caller's safety ceiling!)** inside `decoded_channels` BEFORE `unlift_csv_schema` runs—and then `unlift_csv_schema` allocates another `64 MiB` (`320 MiB = 5×` peak RAM!).
- Even for normal `LIFT_FIXED_STRIDE` archives, peak RAM is always **≥ 2×–3×** `original_size` (`decoded_channels` + `reconstructed` + rANS `sym_stream`/`deltas`), with zero streaming support.

### 2.5 Why Our 100,000-Input Fuzzer (`EXP-005`) Missed All Three Panics (`HIGH`)
- **Location:** `crates/kol-cli/src/main.rs:815-988`.
- **Three Fuzzer Blind Spots:**
  1. **Not coverage-guided:** Uses naive random bit-flips (`XorShift64`), NOT libFuzzer/`cargo-fuzz`/AFL++, so it has near-zero probability of synthesizing a 5-byte or 10-byte LEB128 near `usize::MAX` at the exact `prog_len` offset.
  2. **Zero cross-channel fuzzing:** Part 2 (`main.rs:968`) passes `&[]` (empty `prior_channels`) to `execute_vm`, so `READ_CH_U8` and `READ_CH_I32LE` ALWAYS bail on line 472/485 and NEVER test the indexing math!
  3. **Missing seed coverage:** The 3 fuzz seeds (`main.rs:820-857`) contain **zero `LIFT_FIXED_STRIDE` archives, zero `MOD_ZIGZAG_RANS` payloads, and zero `SPARSE_RLE_PATCH` payloads** (all 3 seeds are `EXACT_ZERO` or `RAW_FALLBACK`)! Thus `decode_mod_zigzag_rans`, `decode_sparse_rle`, and `unlift_fixed_stride` were barely fuzzed at all!

### 2.6 Minor Security & Memory Hygiene Issues
- **`crates/kol-wasm/src/lib.rs:20`:** Uses `unsafe impl Sync for SyncCell {}` despite docs emphasizing zero `unsafe` (only `kol-core` has `#![forbid(unsafe_code)]`; `kol-wasm` also links `std` rather than `#![no_std]`).
- **`crates/kol-wasm/src/lib.rs:39-103`:** `in_buf` and `out_buf` never shrink (`shrink_to_fit()` never called, and `in_buf` stays allocated after decompression); Wasm linear memory permanently stays at high-water mark.
- **`crates/kol-core/src/archive.rs:584-605`:** Header bytes `48..52` (`lift_param`) are completely ignored and unvalidated during decompression—arbitrary hidden data can be smuggled inside valid archives without failing verification (unless covered? Wait: SHA-256 hashes output, NOT header bytes `48..52`! So an attacker can mutate header bytes `48..52` on any valid `.kol` file and `decompress()` STILL returns `SHA-256 VERIFIED`!).

---

## 3. Concrete Code, Compiler, Math & Accounting Bugs (`HIGH` / `MEDIUM`)

All bugs below were verified live in `EXP-006` or code inspection:

| ID | Severity | Location | Verified Bug & Measured Behavior |
| :--- | :---: | :--- | :--- |
| **`BUG-CODE-01`** | `HIGH` | `python/kol/solvers.py:567` | **`ValueError: min() arg is an empty sequence` crash** whenever `solve_i32_channel_classical` receives a 1–3 element `i32` channel (`4, 8, 12 B`), because all solvers skip `n < 4` and `min(scored)` crashes on an empty list. |
| **`BUG-CODE-02`** | `MEDIUM` | `python/kol/asm.py:157-358` | **Every recipe emitter uses a do-while loop** (emits before checking `i < N`), trapping `Vm(OutputLimitExceeded)` on any 0-byte channel. |
| **`BUG-CODE-03`** | `HIGH` | `python/kol/kollang.py:118, 471` & `vm.rs` | **`elem_width = 2` (`i16`) is completely broken:** `KolLang` accepts `elem_width=2` and shifts `N` by 1, but `KolVM` has NO `EMIT_I16LE`/`READ_CH_I16LE` opcodes, so `emit(x)` emits 4-byte `EMIT_I32LE` and immediately traps `Vm(OutputLimitExceeded)`. |
| **`BUG-CODE-04`** | `HIGH` | `crates/kol-core/src/vm.rs:304` & `kollang.py:302` | **Broken negative division & broken Euclidean identity:** `KolLang` maps Python `//` (floor toward $-\infty$) to Rust `saturating_div` (truncate toward $0$), while `%` uses Euclidean `rem_euclid` (always $\ge 0$). Verified: `-7 // 2 = -3`, `-7 % 2 = 1`, so `(-3)*2 + 1 = -5 != -7`! |
| **`BUG-CODE-05`** | `HIGH` | `python/kol/kollang.py:523` | **Permanent register leak in `for` loops:** Every `for` loop allocates a fresh `__stop_{label_counter}` user register and NEVER frees it. Just 10–11 sequential trivial loops crash compilation (`Too many live scalar variables (max 11)`). |
| **`BUG-CODE-06`** | `HIGH` | `python/kol/polisher.py:68-73` | **Nelder-Mead polisher freezes on integer `theta[k]`:** Default simplex perturbation (`+5%` or `+0.00025` at `0`) rounds right back to the original integer inside `kollang.py:257`, creating a 100% flat plateau. Verified: `init=[0, 0]` on `y=7*i+5` returned `polished=[0.0, 0.0]` (`0.0%` exact!). |
| **`BUG-CODE-07`** | `HIGH` | `python/kol/solvers.py:208` | **Large-$N$ FFT bracket excludes true frequency:** `half_lobe` uses `max(n, win_n)` instead of `win_n` (`65,536`). For $N = 1{,}000{,}000$ samples with a mid-bin frequency (`w = 0.0239792356`), the search bracket excludes the true $\omega$, causing **12.598 rad (2.00 full cycles!)** of phase drift by end of file! |
| **`BUG-CODE-08`** | `MEDIUM` | `python/kol/disasm.py:63-103` | **`disassemble_kolvm` crashes with unhandled `ValueError`/`IndexError`** on truncated bytecode (no bounds checks before indexing `code[pc]`). |
| **`BUG-CODE-09`** | `HIGH` | `benchmarks/run_exp004_llm.py:157` | **61-byte header accounting bug causes false-positive LLM "win":** Compares `st["total_bytes"]` (`prog + res`, NO header) against `p1_bytes` (WITH 61 B header). On `t1_pi_ascii_50k.txt` in `EXP-004`, `emit(51)` (`20,833 B` raw < `20,868 B` archive) was falsely flagged `llm_improved_over_classical: true`, **making the final archive 26 bytes WORSE (`20,868 B → 20,894 B`)!** |
| **`BUG-CODE-10`** | `HIGH` | `crates/kol-cli/src/main.rs:529, 550, 711` | **Hardcoded 64 MiB file-size wall:** `DecompressLimits::default().max_output_bytes = 64 MiB` with NO `--max-output` CLI flag. `kol-cli pack`, `inspect`, and `decompress` **cannot process ANY file $> 64$ MiB**! |
| **`BUG-CODE-11`** | `MEDIUM` | `python/kol/solvers.py:394, 435, 486` | **Causal solver `//` vs truncating `DIV` mismatch:** Unlike `solve_poly_ransac_l1` (which uses `np.trunc`), `solve_causal_channel` uses Python `//` to score integer formulas, off by 1 on negative channel values. |
| **`BUG-CODE-12`** | `MEDIUM` | `crates/kol-core/src/vm.rs:138, 148, 182` | **Silent `I32F32` overflow & phase drift:** `fx_mul` silently wraps if $|a \cdot b| \ge 2^{31}$ (e.g., $46{,}341^2$ overflows `I32F32`!); `fx_div` silently truncates `i128 as i64`; `FX_TAU` integer rounding causes linear phase drift at huge angles ($> 10^8$ cycles). |
| **`BUG-CODE-13`** | `MEDIUM` | `python/kol/asm.py:62, 243` & `kollang.py:375` | **Silent `i64` constant wrapping + harmonic floor bias:** `zigzag_i64` silently wraps constants $> 2^{63}-1$ (e.g., `FX(3e9)`); `emit_multi_harmonic_i32` uses arithmetic right shift (`floor`), introducing systematic `-0.5` quantization bias; `FX(...)` swallows `KolCompileError` into runtime `<< 32`. |
| **`BUG-CODE-14`** | `MEDIUM` | `python/kol/bridge.py:48, 69` & `llm_backend.py:145-151` | **Windows CLI arg limit & API parsing bugs:** Passing bytecode as a hex CLI argument breaks on Windows (`WinError 206`) if bytecode exceeds ~15 KB; `GeminiBackend` crashes with `KeyError` on safety-blocked responses, hardcodes Flash-Lite pricing (`$0.10/$0.40`) even for Pro models, and **omits `thoughtsTokenCount` from USD cost** (under-reporting cost on thinking models!). |

---

## 4. Real-World Data Formats Where Lifting & Compression Break (`HIGH`)

Tested live in `EXP-006` Part C (28 scenarios, **22/27 losses vs. `zstd -19`!**) and `EXP-007`:

### 4.1 `LIFT_CSV_SCHEMA` Rejects Almost Every Real-World CSV on Earth (`7/7` Losses, `3.14×–4.41×` Worse than `zstd -19`)
`crates/kol-core/src/archive.rs:66-196` and `python/kol/lifter.py:10-81` ONLY accept pure canonical ASCII signed 32-bit integers separated by `,`. Any of the following instantly disables CSV lifting and dumps the entire file into Order-0 byte rANS:

| Real-World CSV Pattern | Raw (B) | `zstd -19` | `Kol` (B) | `Kol / zstd` | Exact Reason Rejected |
| :--- | ---: | ---: | ---: | :---: | :--- |
| Floating-point decimals (`23.47,61.2`) | 55,018 | 7,923 | 24,868 | **3.14× worse** | Non-digit `.` rejected |
| ISO-8601 timestamps (`2026-03-01T00:00:00Z`) | 77,527 | 8,188 | 36,071 | **4.41× worse** | Non-integer string rejected |
| 64-bit Unix ms timestamps (`1733745123000`) | 56,713 | 5,847 | 23,835 | **4.08× worse** | Overflows `i32` (`> 2,147,483,647` — also breaks Year-2038 seconds!) |
| UTF-8 unit in header (`temp (°C)`, `W/m²`, UTF-8 BOM) | 48,019 | 4,778 | 20,568 | **4.30× worse** | `data.decode("ascii")` throws `UnicodeDecodeError` |
| European `;` or TSV `\t` delimiter | 52,525 | 7,237 | 22,878 | **3.16× worse** | `lift_csv_schema` hardcodes `b','` even though decoder reads `delimiter` byte! |
| **1 single missing cell** / `NaN` / `NULL` / `MM` in 3,000 rows | 48,014 | 5,789 | 20,531 | **3.55× worse** | Empty token fails integer parse; **entire file falls back** |
| Leading-zero ID (`007`, zip code), `+` sign, whitespace (`1, 2`), quotes (`"123"`), `>64` cols, `<4` rows | 28,214 | 2,995 | 11,253 | **3.76× worse** | Rejected by strict canonical round-trip check |

### 4.2 Binary Formats Where `LIFT_FIXED_STRIDE` & Classical Solvers Break
- **Any Binary File With a Header (`.wav`, `.bmp`, `.npy`, `.fits`, `.pcap`, `.parquet`, `.elf`):**
  - 44-byte `.wav`-like header prepended to a 100% clean sine wave (`11a`): `Kol` got `18,083 B` vs `zstd` `8,586 B` (**2.11× worse**) because header bytes corrupted alignment/fit!
  - 46-byte unaligned header (`11b`, `len % 4 != 0`): `Kol` got `22,827 B` vs `zstd` `8,581 B` (**2.66× worse**) because `compressor.py:83` skips ALL classical solvers whenever `len(raw) % 4 != 0`!
- **Big-Endian Binary (`>i4` — Network, DICOM, FITS, Java):** Clean big-endian linear ramp (`15`) lost **1.86×** (`22,581 B` vs `12,118 B`) because all solvers assume little-endian `<i4`!
- **Mixed-Width Structs (`(i64, i16, u8, f32)` — Real Embedded/CAN-Bus Telemetry):** Lost **1.93×** (`42,969 B` vs `22,207 B`); `lifter.py` only searches uniform `M × i32` frames!
- **More Than 6 Channels (`M > 6`):** 8-channel clean `i32` frame (`17`) lost **2.02×** (`88,929 B` vs `43,939 B`) because `detect_best_i32_stride` caps `max_channels = 6`!
- **Zero Non-`i32` Classical Solvers:** Literally ZERO classical solvers exist for `u8` (images/text), `i16` (16-bit PCM audio), `i64`/`u64` (64-bit timestamps/counters), `f32`/`f64` (IEEE-754 floats — notice on `12`/`13`/`14`, `Kol` beat raw `zstd` ONLY marginally by treating floats/i16 as accidental `i32`s, losing badly to float/audio codecs like ALP, Gorilla, or FLAC!).
- **Missing `MODE_ZSTD_FALLBACK` (`0x02`) & `MOD_DELTA_ZSTD` (`0x04`):** Promised in `spec/FORMAT.md` and `DECISIONS.md` ADR-004, still unimplemented! Consequently, **every non-numeric real file loses massively to `zstd -19`**:
  - Real `web/kol_wasm.wasm` binary (`23a`): `37,770 B` vs `18,392 B` (**2.05× worse**)
  - Real JSON evidence file (`23b`): `21,293 B` vs `3,775 B` (**5.64× worse**)
  - Real Rust `vm.rs` source (`23c`): `11,966 B` vs `4,214 B` (**2.84× worse**)
  - English prose (`t4_natural_english_prose.txt`): `67,271 B` vs `37,442 B` (**1.80× worse**)
- **Tiny & Empty Files:** 0-byte file (`01`) expands to `52 B` (vs `9 B` `zstd`); 12-byte file (`02`) expands to `64 B` (vs `21 B` `zstd`).

---

## 5. Signal-Modeling, Causal & Algorithmic Blind Spots (`HIGH`)

1. **Non-Stationary Signals Break Global Laws (`EXP-006` Part C & `EXP-007`):**
   - **Frequency chirp (`18`):** `18,122 B` vs `zstd` `12,648 B` (**1.43× worse**).
   - **Regime step switch / cold front (`19`):** `13,903 B` vs `zstd` `10,072 B` (**1.38× worse**).
   - **Damped exponential oscillation (`20`):** `14,445 B` vs `zstd` `12,761 B` (**1.13× worse**).
   - **No change-point detection, no piecewise segmentation, no Parameter Keyframes, no AR/ARIMA/Kalman local predictors, no 2D spatial predictors (images), no `max(0, x)` / square / triangle / sawtooth wave templates.**
2. **Phase-Desync Catastrophe on 1-Sample Drop/Insertion (`21`):**
   - Dropping a single packet at `i = 5000` shifts the entire second half by 1 sample. Global `y(i)` predictors pay residual errors on **all 5,000 subsequent samples** unless an edit-synchronized `SKIP/INS` patch op is added (`paper.md` §7.1 mentions this as future work, currently absent).
3. **Fixed Column Order Breaks Causal Discovery (`10_csv_reversed_causal_order`):**
   - `KolVM` enforces `ch_idx < current_ch`, and `compressor.py` NEVER reorders columns topologically! When `Power` appears in Column 0 *before* `Voltage` (Col 1) and `Current` (Col 2), `solve_causal_channel` **completely misses `Power = V * I / 1000`** (`5,091 B` via 3-harmonic fallback instead of ~`2,500 B`).
4. **Cross-Channel Noise Propagation:**
   - `READ_CH_*` reads noisy reconstructed `prior_channels[j]`, NOT denoised predictions $\hat{x}^{(j)}$. If Channel 0 has measurement noise independent of Channel 1, causal reads amplify noise on Channel 1.
5. **Brittle Classical Solvers (`22a`, `22b`, `22c`):**
   - **`try_detect_lcg_u32` (`microscope.py:61`):** Takes `x0 = u[0]` blindly; 1 bitflip at `i = 0` (`22a`) kills LCG detection completely (only accidentally rescued by `rec2_u32` on clean subsequent samples!). Only handles modulus $2^{32}$—completely misses glibc ($2^{31}$), MINSTD ($2^{31}-1$), xorshift, PCG, and 64-bit LCGs!
   - **`try_detect_rec2_u32` (`microscope.py:94, 109`):** Requires 100% zero-noise prefix AND an odd 2×2 determinant. Even Fibonacci `2 * Fib(n) mod 2^32` (`22b`) always has even determinants → **complete miss (`40,052 B`, `1.00×`)**!
   - **False-Positive Early-Exit Gate (`microscope.py:296`, `22c`):** A 64-bit LCG has $H_0 > 7.95$ and isn't a 32-bit LCG, so the 2 ms Early-Exit Gate **falsely classifies a 100% deterministic PRNG as incompressible (`40,052 B`)** and blocks both classical solvers and the LLM!
   - **Hardcoded Power-of-10 Denominators (`solvers.py:137, 389, 424, 477`):** Causal solver only checks `scale ∈ {1, 100, 1000, 10000}` (not even `10`, `2`, `4`, `12`, `60`, `256`, `1024`, or `3600`!).
   - **`detect_best_i32_stride` (`lifter.py:124-134`):** Only measures `d1`/`d2` smoothness—completely blind to **interleaved LCGs or fast high-frequency sine waves** where `d1`/`d2` are large both interleaved and separated.
6. **Suboptimal Static Order-0 rANS Residual Coder (`residual.rs`):**
   - No temporal delta/context coding of residuals (the #1 reason `Kol` lost `EXP-007`!).
   - Mixes multi-byte LEB128 low bytes and high continuation bytes into ONE single Order-0 table instead of separating byte planes!
   - Table overhead up to `770 B` per channel; `encode_best_residual` wastes compute running all 3 encoders even on incompressible channels.

---

## 6. Fundamental `KolVM` Architecture, Expressiveness & Performance Limits (`HIGH`)

1. **Iconic Algorithms (Like 50,000 Digits of $\pi$) Are Mathematically Impossible in `KolVM` v0.1 Default Limits!**
   - **Location:** `crates/kol-core/src/vm.rs:118-126`.
   - **Math:** Default fuel is strictly linear: $F_{\max}(N) = 64N + 100{,}000$ (`3,300,000` instructions for `50,000` bytes), and scratchpad is hard-capped at `4,096` words (32 KB).
   - A Rabinowitz-Wagon base-10 $\pi$ spigot for $N = 50{,}000$ digits requires $\lfloor 10N/3 \rfloor \approx 166{,}667$ scratchpad words (**40× larger than `max_scratch_words = 4,096`**) and $O(N^2) \approx 2.5 \times 10^9$ inner-loop iterations (**>10,000× larger than `max_fuel = 3.3M`**)!
   - Even BBP base-16 hexadecimal digits require $O(N^2 \log N)$ steps, and Chudnovsky requires arbitrary-precision bigints (`> 20,000` words).
   - **Honest Admission:** Our own intro pitch mentions computing digits of $\pi$—yet `t1_pi_ascii_50k.txt` **cannot physically run a $\pi$ generator inside `KolVM` v0.1 without raising scratchpad/fuel limits by 40×–10,000×** (which in turn weakens DoS bounds!).
2. **No Streaming / No Chunking / No Random Access:**
   - Must load entire file + all `decoded_channels` into RAM simultaneously (2×–5× peak RAM). Cannot compress/decompress a 10 GB log file on an 8 GB machine or seek to sample `i = 500,000` without executing from `i = 0`.
3. **10×–100× Slower Decompression Than `zstd` on Harmonic Signals:**
   - `KolVM` decodes multi-harmonic waves at **`6.1–15.5 MB/s`** (vs `zstd -19` at **`150–1,000+ MB/s`**) because every sample runs a bytecode switch-loop + 32-step software CORDIC + `MEM_LOAD` per harmonic (`asm.py:241, 247`—note `asm.py:201` docstring falsely claims "zero scratchpad overhead!").
4. **Slow Compression-Time Subprocess Bottleneck (`bridge.py`):**
   - Every candidate evaluation (`solvers.py`) and every Nelder-Mead step (`polisher.py`, 45 evals!) spawns a fresh `kol-cli.exe` OS process and creates/deletes temp files on disk instead of using an in-process PyO3/CFFI binding!
5. **Missing VM Primitives for General Data:**
   - No `EMIT_I16LE`, `EMIT_I64LE`, `READ_CH_I16LE`, `READ_CH_I64LE`, `FX_EXP`, `FX_LN`, `ABS`, `MIN`, `MAX`, or fast deterministic LUT trig.
6. **Zero Non-Windows-x86 Hardware Verification (`CLM-003` Overstatement):**
   - `THREAT_MODEL.md:15` claims parity across Windows x86-64, Linux x86-64, ARM64, and `wasm32`, yet we have **ONLY tested Windows x86-64 + `wasm32` (Node/Chromium on the same Windows machine)**—zero ARM64 (Apple Silicon / Raspberry Pi) or Linux CI run!

---

## 7. `KolLang` Compiler & Parameter Polisher Limitations (`MEDIUM` / `HIGH`)

1. **Missing Basic Python Features Cause High LLM Compile-Error Rates (`kollang.py`):**
   - Unsupported: `and`/`or` (`ast.BoolOp`), `break`, `continue`, `abs()`, `min()`, `max()`, `**` power, helper functions (`def`), tuples/multiple assignment (`a, b = b, a + b`!), negative-step `range(n-1, -1, -1)`, `mem[i] += 1`, chained comparisons (`0 <= x < 10`).
2. **No Register Spilling:** Hard 11-variable ceiling (`MAX_USER_REGS = 11`) combined with `BUG-CODE-05` (`for`-loop `__stop` leak) frequently breaks non-trivial multi-state algorithms.
3. **`_assemble_ir` Unverified Convergence (`kollang.py:575`):** Runs a fixed 16-pass loop without checking `if changed: raise KolCompileError`—could silently emit corrupted jump offsets on pathological oscillating jump lengths.
4. **1024-Sample Prefix Blindness in Polisher (`polisher.py:49`):**
   - `polish_kollang_theta` evaluates Nelder-Mead ONLY on the first `1024` elements!
   - Any parameter controlling a regime after `i = 1024` (like `i >= 5000` in `t2_llm_piecewise_regime_noisy.bin`) receives **zero optimization signal**.
   - Polishing a wave frequency $\omega$ on only `1024` samples leaves $\sim 10^{-4}$ rad/sample error, causing **2.5+ radians of phase drift** by sample `25,000`!
5. **No Multi-Start / Hybrid Integer+Continuous Polishing:** Nelder-Mead fails on integer slots (`BUG-CODE-06`) and gets trapped in local minima on discontinuous functions (`%`, `^`, `if/else` thresholds).

---

## 8. Live LLM Detective Failure Modes & Economics (`HIGH`)

Proven directly in `EXP-004` (`evidence/runs/EXP-004_llm_detective.json`) and `EXP-004b` (`evidence/runs/EXP-004b_llm_detective_v2.json`) using live `gemini-3.5-flash-lite`:

1. **Error Microscope Iterative Refinement NEVER Improved Over Round 1 (`0 / 32` Live Rounds!):**
   - Across ALL 8 live dataset runs (4 in `EXP-004`, 4 in `EXP-004b`, 32 total LLM calls):
     - The **only** genuine win (`t2_llm_modular_sawtooth_spikes`: `14,948 B → 1,549 B`) happened in **Round 1 single-shot**! In Rounds 2, 3, and 4, Error Microscope feedback actually caused the LLM to **regress** (`1,489 B → 15,231 B → 22,492 B → 17,954 B`)!
     - On `t1_pi_ascii_50k`, the apparent Round 3 "improvement" was actually `BUG-CODE-09` (header accounting bug, +26 B worse!).
     - Thus **Ablation E currently proves single-shot synthesis worked once, NOT that iterative Error Microscope self-refinement beats single-shot on real LLMs!**
2. **Severe Stochastic Run-to-Run Variance (Non-Reproducible Compression Ratios):**
   - On `t2_llm_modular_sawtooth_spikes.bin`, the exact same model (`gemini-3.5-flash-lite`, `temperature=0.2`) achieved `1,549 B` in `EXP-004` and **completely missed (`17,953 B` → fell back to `14,948 B`)** in `EXP-004b`!
   - Without Best-of-$N$ sampling or stronger reasoning models / LoRA fine-tuning, LLM compression quality is a coin flip.
3. **3 / 4 Non-Elementary Targets Completely Missed Even on Our Own Synthetic Challenges:**
   - Failed to synthesize: `t2_llm_piecewise_regime_noisy.bin` (despite `mid` breakpoint appearing in dossier!), `t2_llm_bitwise_xor_glitches.bin`, and `t1_pi_ascii_50k.txt` (impossible in `KolVM` v0.1 anyway; §6.1).
4. **Stateless Single-Turn Memory Loss (`detective.py:201`):**
   - Rounds 2..4 only send the immediately preceding round's code, NOT multi-turn conversation history—so Round 3 forgets what failed in Round 1 and oscillates.
5. **54-Sample Dossier Blindness (`detective.py:146-183`):**
   - Shows only 54 scalar samples out of 10,000–100,000+ elements, AND skips ALL `stats` and `prior_head_8` whenever `elem_width != 4` (`detective.py:168`)!
6. **Wasteful LLM Triggering (`compressor.py:159`):**
   - Triggers LLM API calls on ANY channel that isn't `EXACT_ZERO`—even when classical solvers already captured 100% of the physics and the remaining residual is pure white Gaussian noise!
7. **Fragile Code Extraction (`detective.py:49`):**
   - Always grabs the *first* fenced block (`re.search`), breaking if the LLM writes a markdown/JSON scratch block before its `kollang` block.
8. **Severe Latency Asymmetry & Incomplete Cost Accounting:**
   - 4 LLM rounds take **10–113 seconds** for a single 40 KB file (`~0.35–4 KB/s` compression speed—**10,000×–100,000× slower** than `zstd`!).
   - Warm SHA-256 disk cache (`llm_backend.py:65`) reports `latency_ms = 0.0, estimated_usd = 0.0`, risking silently distorted metrics if re-run without clearing cache.

---

## 9. Spec, Paper, Documentation, Reproducibility & Web UI Contradictions (`MEDIUM`)

1. **Non-Reproducible Corpus Mutation (`benchmarks/generate_corpus.py:231-235`):**
   - `t4_natural_english_prose.txt` (and `t4_already_compressed_zst.bin`) dynamically read the live mutable `paper.md` / `LITERATURE.md`! Editing `paper.md` silently mutates those benchmark files and their `SHA-256` hashes (`EXP-003`: `zstd = 36,769 B` vs `EXP-006`: `zstd = 37,442 B`)!
2. **`spec/FORMAT.md` Diverges From Actual Rust Binary Format:**
   - `spec/FORMAT.md:70` omits the leading `out_len: varint_u64` and the multi-byte LEB128 transform inside `MOD_ZIGZAG_RANS` (`residual.rs:285-395`)—any independent decoder implemented from `spec/FORMAT.md` will fail!
   - `spec/FORMAT.md:79` falsely claims `LIFT_FIXED_STRIDE` supports trailing tail bytes for non-divisible sizes (`archive.rs` strictly rejects `len % stride != 0`!).
   - `spec/FORMAT.md:18, 53` list `0x02 MODE_ZSTD_FALLBACK` and `0x04 MOD_DELTA_ZSTD` as Phase 1 features—still unimplemented!
3. **Stale & Contradictory Claims in `paper.md`, `THEORY.md`, `THREAT_MODEL.md`, `README.md`:**
   - `paper.md:119, 120, 126, 182, 235, 252-263`: Still contain leftover `[TBD]`, `[PENDING: Phase 3]`, `[STATUS: DRAFT]`, and `[PENDING]` cells in Table 2 despite the dashboard marking all sections `EVIDENCE-LOCKED`!
   - `paper.md:188`: Claims default `max_output_bytes` is `256 MB` (actual code in `archive.rs` is `64 MiB`!).
   - `paper.md:237`: Claims Table 1 corpus total is `1.38 MB` (actual sum of the 4 rows is `1,284,634 B = 1.28 MB / 1.225 MiB`!).
   - `paper.md:243` & `§7.2`: Calls synthetic Python data `"Real-World IoT Telemetry"`!
   - `THEORY.md:32, 34, 56` & `THREAT_MODEL.md:27`: Say `"28 General-Purpose Opcodes"` (actual: **31**) and claim we use `fixed` + `cordic` crates and `CORDIC sqrt` (actual: custom pure-integer CORDIC + `u128` bit-by-bit `isqrt`, zero `fixed`/`cordic` crates!).
   - `README.md:41`: Says `11` Rust tests (actual: `12`).
   - Repository has **no `LICENSE` file**.
4. **Web App (`web/index.html`) Gaps & Misleading Label:**
   - Line 102 claims **"Disassembled KolVM Bytecode / Reconstructed Preview"**—**false!** Neither `kol-wasm` nor `web/index.html` disassembles bytecode! Presets only display static solver descriptions from `manifest.json`, and dropped `.kol` files only show raw hex/ASCII output.
   - Missing `try/catch` around `kol_decompress()` (causes permanent tab death on `BUG-SEC-02`/`03`), uses `innerHTML` with JSON strings, leaks `URL.createObjectURL` blobs, hardcodes `64 MiB` limit, and cannot compress files in-browser.
5. **Benchmark Timing Asymmetry (`kol-cli` vs `baselines.py`):**
   - `kol-cli` measures tight in-process Rust loops while `baselines.py` measures Python-to-C wrapper overhead, with no CPU pinning or cold-cache testing on large (>10 MB) files.

---

## 10. Round-2 Post-v0.2 Adversarial Audit (`EXP-010`, 2026-12-10 — REMEDIATED IN `v0.3`)

> **Historical Audit Snapshot (`EXP-010`):** [`benchmarks/redteam_audit_v2_round2.py`](benchmarks/redteam_audit_v2_round2.py) → [`evidence/runs/EXP-010_post_v02_round2_audit.json`](evidence/runs/EXP-010_post_v02_round2_audit.json) (`10 / 10` defects reproduced on v0.2 `HEAD`).
>
> **v0.3 Remediation Verification (`EXP-011`, `EXP-012`, `EXP-012b`, `EXP-015` — 2026-12-10):** **ALL 12/12 items below (`BUG-NEW-SEC-04..09`, `BUG-NEW-COMP-01`, `BUG-NEW-SPEC-01..03`, `BUG-NEW-CODE-15/16`, `PERF-BUG-01`, `TEST-BLIND-01`) are FIXED & VERIFIED:**
> - [`evidence/runs/EXP-011_v03_round2_remediation_audit.json`](evidence/runs/EXP-011_v03_round2_remediation_audit.json): **`0 / 10` defects reproduced** (`BUG-NEW-SEC-06` 250 MiB Wasm = `trapped: false`, `251.3 MiB`; `BUG-NEW-COMP-01` = 5/5 exact + `0/1000` differential miscompilations in `tests/test_kollang_differential.py`; `BUG-NEW-SEC-07` rejected; `BUG-NEW-SPEC-01` 0 errors; `BUG-NEW-SEC-08` `disasm_json_bytes: 2`; `BUG-NEW-SEC-04/05/09` all rejected; `BUG-NEW-CODE-15` `[3.0, 7.0]` 100% exact; `PERF-BUG-01` `21,382 B` beating ZigZag-Zstd `21,595 B`).
> - [`evidence/runs/EXP-012_v03_security_fuzz.json`](evidence/runs/EXP-012_v03_security_fuzz.json) & [`evidence/runs/EXP-012b_v03_wasm32_fuzz.json`](evidence/runs/EXP-012b_v03_wasm32_fuzz.json): **200,000 native (`% 0x2A`, 13/13 canonical checks) + 50,000 `kol_wasm.wasm` + 50,000 `kol_wasm_full.wasm` fuzz inputs = `0` panics, `0` Wasm traps, `0` RAM violations (`1.63 MiB` peak vs `17.00 MiB` cap), `0` silent bypasses**.
> - **25/25 Rust `std` + 24/24 Rust `--no-default-features` + 39/39 `pytest` PASS.** The original historical `EXP-010` table is preserved verbatim below for audit traceability.

| ID | Severity | Location | Live Reproduced PoC Result (`EXP-010`) |
| :--- | :---: | :--- | :--- |
| **`BUG-NEW-SEC-06`** | **CRITICAL** | `crates/kol-core/src/residual.rs:456-717`, `archive.rs:1106-1116` | **61-byte `.kol` v2 archive crashes `web/kol_wasm.wasm` with `RuntimeError: unreachable` (OOM trap)** at `original_size = 250 MiB` (`<= 256 MiB` default limit!) via **17×–25× peak RAM amplification** (`Vec<u64>` + `Vec<i64>` allocated for `elem_width=1`; `2,177.4 MiB` at `128 MiB` declared, trap at `2,251.4 MiB` for `250 MiB`). Falsifies `CLM-001` ("0 Wasm traps") and `THREAT_MODEL.md` Goal 3. |
| **`BUG-NEW-COMP-01`** | **CRITICAL** | `python/kol/kollang.py:210-212, 453-487, 571-576` | **Silent register-clobbering miscompilation** on `x = expr(..., x)` for non-spilled `x` (`r0..r10`). Verified: `x=10; y=3; x = y + x` → emits **`6`** (expected `13`); `a=100; a = 500 - a` → emits **`0`** (expected `400`); LCG `s = 1664525*s + 1013904223` → emits **`1403473928`** (expected `1025555898`); `m = min(k, m)` → emits **`99`** (expected `5`); `c = (5 < c)` → emits **`0`** (expected `1`). Directly sabotaged LLM recurrences in `EXP-004`–`EXP-004e`. |
| **`BUG-NEW-SEC-07`** | **HIGH** | `crates/kol-core/src/archive.rs:928-966` | **859.7× `ChunkedStream` Algorithmic Fuel Amplification DoS** (scales `>100,000×`). Verified: `152,110 B` archive declaring `original_size = 2,000 B` (normal budget `228,000`) with 2,000 zero-byte burn chunks executed **`196,006,000` VM instructions** in `1,194 ms` and exited `0` (`SHA-256 VERIFIED`). |
| **`BUG-NEW-SPEC-01..03`** | **HIGH** | `spec/FORMAT.md:50, 53, 102` vs `residual.rs:614-646`, `archive.rs:502-600, 902-978` | **Wire-format spec drift crashes clean-room decoder (`test_format_spec_independent_decoder.py`).** `SPLIT_ESCAPE_RANS` (`elem_width > 1`) writes `ov_mode: u8` with no `esc_len` (and omits `tag_len` for `elem_width == 1`); verified `IndexError: index out of range` whenever `|delta| >= 128`. `MODE_ZSTD_FALLBACK` (no `zstd_len`, returns `UnsupportedMode(2)`) and `MODE_CHUNKED_STREAM` (upfront index table, not interleaved) also diverge from `FORMAT.md`. |
| **`BUG-NEW-SEC-08`** | **HIGH** | `crates/kol-wasm/src/lib.rs:214`, `table.rs:991-995` | **Pre-limit Disassembler Allocation + 64-Col `GeneralTable` Exception Amplification.** Verified: `50,059 B` archive declaring `100 GB` (`max_output_bytes = 1024`) was rejected (`OutputLimitExceeded`), yet `kol-wasm` still allocated **`640,002 B`** (`12.8×`) of disasm JSON first. `table.rs` grants *each* of 64 columns `expected_len * 2 + 1024` (up to `128×` + `32 B/row` tuple overhead). |
| **`BUG-NEW-SEC-04`** | **MEDIUM** | `crates/kol-core/src/archive.rs:908-913`, `residual.rs:314-333, 1080-1109` | **Trailing-bytes smuggling in `MODE_ZSTD_FALLBACK` & `MOD_DELTA_ZSTD`.** `ruzstd::StreamingDecoder` never enforces EOF; verified appending **`3,600` arbitrary bytes** to a `116 B` archive exited `0` (`SHA-256 VERIFIED`). |
| **`BUG-NEW-SEC-05`** | **MEDIUM** | `crates/kol-core/src/archive.rs:979, 1227` | **Ignored extra channels (`num_channels > 1`) in `LiftMode::None`.** Verified 10-channel archive with smuggled bytecode payloads exited `0` (`SHA-256 VERIFIED`). |
| **`BUG-NEW-SEC-09`** | **MEDIUM** | `crates/kol-core/src/table.rs:165-175, 1021-1081` | **`GeneralTable` unused descriptor / `RawStringCol` tail / exception-row smuggling.** Verified smuggled `[0xAB, 0xFF, 0xCD]` descriptor bytes + `"XYZ!"` channel tail exited `0` (`SHA-256 VERIFIED`). |
| **`BUG-NEW-CODE-15`** | **HIGH** | `python/kol/polisher.py:76` | **Mixed-width `prior_bytes` truncation trap.** Slices `prior_bytes` with `horizon_elems * elem_width` instead of `prior_widths[k]`; verified `i16` channel reading `i64` prior (`N = 25,000`) freezes `theta_opt` at `[0.0, 0.0]` (`0.0%` exact vs. `[3.0, 7.0]`). |
| **`BUG-NEW-CODE-16`** | **MEDIUM** | `python/kol/compressor.py:256, 332, 387-440`, `kollang.py:40-41` | **Encoder wiring & spill-guard gaps:** `compressor.py` omits `prior_widths`, `allow_v2`, `allow_zstd` when calling `run_llm_detective_channel`; MDL Layout Guard only checks `w in {1, 4}` on `framed`/`stride`; `kollang.py` does not guard `mem[4032..4095]` against user writes corrupting spilled scalars. |
| **`PERF-BUG-01`** | **HIGH** | `crates/kol-core/src/residual.rs:422, 778, 976-1065, 1144` | **`MOD_DELTA_ZSTD` omits ZigZag before Byte-Shuffle+Zstd:** Verified **`17.61%` wasted bytes** (`26,212 B → 21,595 B`) on smooth walks; LPC fits only first 16,384 samples & orders `{2, 4}` (decoder supports `1..=8`); rANS frequency scaling decrements `argmax` instead of min-KL. |
| **`TEST-BLIND-01`** | **MEDIUM** | `crates/kol-cli/src/main.rs:1474, 1523-1539`, `web/fuzz_wasm.mjs:14` | **Fuzzer blind spots:** Native fuzzer masks opcodes `% 0x20` (missing v0.2 `0x20..=0x28`), ignores smuggling bypasses where `decoded == orig_raw`, and `web/fuzz_wasm.mjs` never fuzzes `kol_wasm_full.wasm` (`ruzstd`). |

*(Positive verification in `EXP-010`: all four Q64 trig/log constants in `crates/kol-core/src/vm.rs` verified at exact `0`-ULP error.)*
