# The Kolmogorov File Compressor

> **A unified 80.5 KiB `#![no_std]` WebAssembly/native lossless decompressor (`KolVM-CL` Archive v3) combining (1) format-aware structural lifting, (2) closed-loop coroutine program synthesis (`STEP_PRED`, `STEP_LATENT`, `STEP_DIST`, `MUL_HI_S/U`, `BIT_LEN`), and (3) zero-cost vectorized OE-SyGuS + 10-instrument microscope — with hardcoded Rust DSP (`0x05`/`0x06`) deleted, strict Axis A / Axis B honesty, and frozen blind held-out validation (`EXP-016`, `EXP-017`).**

---

## Phase 2 (`v0.5`) Breakthrough: Shattering the Open-Loop Bottleneck (`EXP-016` & `EXP-017`)

In `v0.3`, `KolVM`'s open-loop batch `EMIT` contract prevented synthesized programs from conditioning on true past values $x_{<t}$, leaving stochastic real-world data (`MIT-BIH ECG`, decimal IEEE-754 floats, English prose) stuck at 0% VM gain. **`v0.5` (`KolVM-CL`, Archive v3)** upgrades `KolVM` into a streaming closed-loop coroutine VM, **deletes** hardcoded `DELTA_ZIGZAG_RANS (0x05)` & `LPC_AR_ZIGZAG_RANS (0x06)` from Rust `residual.rs` (shrinking `$C_{\text{wasm\_minimal}}$` by **`-1,296 B`** to **`82,397 B / 80.47 KiB`**!), and replaces all domain templates with de-guiltified domain-agnostic synthesizers (AST-audited for zero domain-named branches):

### Headline Zero-Zstd `$C_{\text{minimal}}$` Results (`EXP-016` & `EXP-016c`, 100% Native & Wasm32 `SHA-256` Exact)

| Workload | Raw Size | Strong External Baseline | **L2: CL Core DSP (`Delta/LPC`)** | **L3: `Kol` v0.5 (`$C_{\text{min}}$`, 0 Zstd)** | **Ratio vs. External** | Axis / Layer Classification & Honest Disclosure |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| **`mitbih_record100.dat`** (ECG 212) | 1,950,000 B | 662,726 B *(FLAC -12)* | 573,842 B | **563,485 B** | **1.176×** | **Axis B / L3** (`cl_bayesian_switcher` + Huber cross-VAR; `-53.8 KB` vs v0.2; `0.56 MB/s` native / `0.50 MB/s` Wasm32) |
| **`boston_weather_2025_i32`** (6-ch) | 210,240 B | 32,655 B *(v0.3 `$C_{\text{full}}$` Zstd)* / 39,056 B *(WV-3)* | 34,712 B | **30,765 B** | **1.061×** *(vs Zstd)* / **1.270×** *(vs WV-3)* | **Axis B / L3** (autonomous Log-Link `fx_exp` OMP + seasonal `L=[24,48]` zero-gate; **beats v0.3 `$C_{\text{full}}$` WITHOUT Zstd!**) |
| **`real_openmeteo_temp_f64`** | 70,080 B | 5,891 B *(ALP+Zstd)* | 31,780 B | **5,828 B** | **1.011×** | **Axis B / L3** (pure-int `MUL_HI_U` rational lattice + `STEP_LATENT` + $E_{\text{exc}}$; `6.84 MB/s` native) |
| **`real_openmeteo_pressure_f64`** | 70,080 B | 5,334 B *(ALP+Zstd)* | 25,931 B | **5,026 B** | **1.061×** | **Axis B / L3** (pure-int `MUL_HI_U` rational lattice; `0` exceptions; `6.71 MB/s` native) |
| **`synth_transcendental_sine_f64`** | 80,000 B | 73,815 B *(ALP+Zstd)* | 51,726 B | **8,323 B** | **8.869×** | **Axis B / L3** (10-term Q1.62 `MUL_HI_S` minimax sine, `<= 96` ULPs; `2.67 MB/s` native) |
| **`t2_piecewise_6regime_noisy`** | 48,000 B | — | 5,079 B | **4,684 B** | **+7.78% vs L2** | **Axis B / L3** (Kalman-Bayes 6-regime online switcher, **0 stored changepoints**) |
| **`t2_llm_bitwise_xor_glitches`** | 40,000 B | 13,117 B *(zstd -19)* / 2,088 B *(Gemini)* | 10,179 B | **472 B** | **27.79×** | **Axis B / L3** (`$0` OE-SyGuS; `25.3 MB/s` native) |
| **`t2_llm_modular_sawtooth`** | 40,000 B | 2,941 B *(zstd -19)* / 1,238 B *(Gemini)* | 1,880 B | **541 B** | **5.44×** | **Axis B / L3** (`$0` OE-SyGuS; `24.3 MB/s` native) |
| **`alice29.txt`** (Canterbury prose) | 152,089 B | 46,487 B *(brotli -11)* | — | **44,834 B** | **1.037×** | **Strictly `L2_UNIVERSAL_BYTECODE_FALLBACK`** (bounded-RAM PPM-4 via `STEP_DIST`; `594.1 KiB` RAM = `4.00×`; `0.02 MB/s` native / `0.011 MB/s` Wasm32) |
| **`t1_pi_ascii_50k.txt`** ($\pi$ digits) | 50,000 B | 20,866 B *(Kol v0.2)* | — | **451 B** | **46.27×** *(vs v0.2)* | **Strictly Axis A (ISA Expressiveness Upper Bound)** (`388 B` Base-$10^{14}$ Machin, `0` residual, `56.0 KiB` RAM, Tier 2 archival `~1.46B` ops; **ZERO $\pi$-check in `python/kol/`**) |

### Frozen Blind Held-Out Domain Validation (`EXP-017` — Encoder Frozen at Git SHA `f382352`, Zero Code Edits)

After committing & freezing the entire `v0.5` encoder at local commit `f3823528479c898f1fdd2bb8deba54522f4b8e1e` (0 diffs in `python/kol/` & `crates/`), we downloaded **7 completely unseen third-party domains** and ran the frozen encoder with **zero code edits**:

| Unseen Blind Held-Out Domain | Raw Size | `zstd -19` | Columnar `Pcodec` | `L2_CL_CORE_DSP` | **Frozen `Kol` v0.5 (`$C_{\text{min}}$`)** | **L3 Gain vs L2** | **vs `Pcodec`** | Wasm32 |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: |
| `02_noaa_sf_tidal_water_level` (Oceanography) | 59,520 B | 16,703 B | 5,865 B | 44,451 B | **5,564 B** | **+87.48%** | **1.05× WIN** | `OK` |
| `03_kraken_xbtusd_ohlc` (Financial Markets) | 23,072 B | 7,067 B | 4,976 B | 10,930 B | **4,483 B** | **+58.98%** | **1.11× WIN** | `OK` |
| `06_pacific_marine_waves` (Marine Physics) | 95,040 B | 12,643 B | 4,819 B | 25,959 B | **4,808 B** | **+81.48%** | **1.00× WIN** | `OK` |
| `07_danube_river_discharge` (Hydrology) | 29,224 B | 8,265 B | 7,905 B | 22,222 B | **7,654 B** | **+65.56%** | **1.03× WIN** | `OK` |
| `05_tokyo_air_quality` (Atm. Chemistry) | 111,744 B | 24,349 B | 13,005 B | 43,388 B | **13,149 B** | **+69.69%** | 0.99× | `OK` |
| `04_usgs_earthquakes_30d` (Seismology) | 342,688 B | 137,844 B | 124,482 B | 317,102 B | **199,230 B** | **+37.17%** | 0.62× *(honest loss)* | `OK` |
| `08_wikipedia_mainpage_views` (Web Traffic) | 8,768 B | 7,566 B | 6,324 B | 6,460 B | **6,460 B** | 0.00% *(L2)* | 0.98× | `OK` |

**Result:** **`6 / 7` blind held-out domains** achieved positive Layer-3 autonomous `KolVM-CL` synthesis gains (`+37.17%` to `+87.48%` over `L2_CL_CORE_DSP`), beating `zstd -19` on `6 / 7` and beating columnar `Pcodec` on **`4 / 7`**, with **`7 / 7` 100% `SHA-256` Wasm32 parity**.

---

## What Remains Unsolved (Honest Scope Boundaries)

True general Kolmogorov compression remains uncomputable:
* **Unstructured prose (`alice29.txt`) & generic binaries (`.wasm`, `.json`, `.rs`):** Our bounded-RAM PPM-4 beats `brotli -11` under `$C_{\text{min}}$`, but is a Layer-2 universal statistical fallback (~100× slower than `brotli -11`), NOT autonomous discovery of English grammar.
* **Algorithmic $\pi$ (`t1_pi_ascii_50k.txt`):** The `451 B` archive proves **Axis A** ISA expressiveness only; zero autonomous Axis B synthesizer discovers Machin/Chudnovsky from raw digits.
* **Heterogeneous multi-precision floats (`04_usgs_earthquakes_30d`) & Scalar VM throughput:** Folding 4 heterogeneous float columns into 1 lattice lost to columnar `Pcodec` (`0.62×`); scalar VM dispatch decodes at `0.5–28 MB/s` vs `Pcodec`/`zstd` (`160+ MB/s`) — motivating Phase 3 (`KolVec` SIMD128 & `Soft-KolVM` / MDL-RLVR).

---

## Project Status (`v0.5` Phase 2 `KolVM-CL` Archive v3)

* **Dual Transparent Decompressor Footprint (Smaller Than v0.3 Despite Full `KolVM-CL`!):**
  * **`$C_{\text{wasm\_minimal}} = 82{,}397\text{ B}$ (`80.47 KiB`, `-1,296 B` vs v0.3, `web/kol_wasm.wasm`):** Pure `#![no_std]`, zero-Zstd, zero-`unsafe` WebAssembly universal decompressor (47-op `KolVM-CL`, LUT-Taylor/CORDIC math, `GeneralTable`, `FramedBinary`, in-place streaming rANS + closed-loop `CL_ADAPTIVE_RICE_RANS`/`CL_MULTI_CTX_RANS`/`CL_RANGE_DIST`, Compute Tiers `0/1/2`, bounded bytecode disassembler, `SHA-256`).
  * **`$C_{\text{wasm\_full}} = 145{,}949\text{ B}$ (`142.53 KiB`, `-1,367 B` vs v0.3, `web/kol_wasm_full.wasm`):** Adds pure-Rust `#![no_std]` `ruzstd` for ZigZag `ModDeltaZstd` (`0..=8`) and strict-EOF `ZstdFallback`.
* **Verification:** **26/26 Rust `std` + 25/25 Rust `--no-default-features` + 44/44 `pytest`** (including clean-room Archive v1/v2/v3 spec decoder, 1,000-program `KolLang` differential fuzz, AST Zero-Domain-Template audit), **200k native (`% 0x30`, `15/15` canonical) + 100k dual-Wasm32 fuzzing** (`0` panics, `0` traps, `1.63 MiB` peak RAM), and **14/14 Wasm32 parity (`ALL_PASSED=true`)**.

---

## Research & Engineering Documentation Map

| File | Purpose |
| :--- | :--- |
| `paper.md` | **Living Research Paper (`v0.8`, `EVIDENCE-LOCKED`)** with 3-layer attribution, 52 verified citations, Round-2 hardening & `$0`-cost SyGuS |
| `LITERATURE.md` | Prior art survey through late 2026 (5-island taxonomy: `ZPAQ`, `AnyBlox`, `F3`, `Pcodec`, lossless INRs, `TSCom-Bench`, `BB-ANS`, etc.) & BibTeX |
| `CLAIMS_MATRIX.md` | 1-to-1 mapping from every headline claim (`CLM-001`–`CLM-012`) to immutable evidence in `evidence/runs/` |
| `EXPERIMENTS.md` | Structured experiment & ablation registry (`EXP-000` through `EXP-015`, `EXP-004e`, `EXP-005b`) |
| `THEORY.md` | Two-part MDL bit accounting, dual $C_{\text{minimal}}/C_{\text{full}}$, 41-opcode registry, $Kt$ wall & 3-layer attribution |
| `THREAT_MODEL.md` | Sandbox security invariants, Round-1 & Round-2 fixes (`EXP-010`→`EXP-011`), 200k native + 100k dual-Wasm32 fuzzing |
| `BENCHMARK_PROTOCOL.md` | 4-tier contamination-aware protocol + Axis 5 mandatory `HALT`/specialized-codec attribution |
| `DECISIONS.md` | Architecture Decision Records (ADRs 001–004) |
| `DEVLOG.md` | Chronological lab notebook (iterations, bugs, red-team remediation, attribution audit) |
| `failed.md` | **Immutable Pre-v0.2 Red-Team Audit:** Historical `EXP-006`/`EXP-007` failures & PoCs |
| `PROPOSED_SOLUTION.md` | Historical Day-1 pre-implementation blueprint (archived with explicit reality-divergence notes) |
| `spec/FORMAT.md` | Exact byte-level `.kol` v1 & v2 binary archive specification (clean-room verified) |
| `AI_DEV_AUDIT.md` | Explicit audit trail of AI collaboration during development |
| `future.md` | Phased synthesis roadmap & post-v1.0 research extensions |

---

## Quickstart (Rust Core, Python Pipeline, Attribution Suite & Wasm X-Ray)

```bash
# 1. Build release Rust zero-AI decompressor & verify all 25 std / 24 no_std VM + security tests
cargo test --workspace
cargo test -p kol-core --no-default-features
cargo build --release -p kol-cli

# 2. Sync Python env & run all 39 pytest suites (1,000-program KolLang diff-fuzz, SyGuS, 10-instrument microscope, full clean-room spec decoder)
uv sync
uv run pytest -v

# 3. Reproduce EXP-011 (Round-2 audit: 0/10 defects reproduced) & EXP-015 ($0-cost SyGuS + 10-instrument microscope)
uv run python benchmarks/redteam_audit_v2_round2.py --exp-id EXP-011 --out evidence/runs/EXP-011_v03_round2_remediation_audit.json
uv run python benchmarks/run_exp015_v03_sygus_and_microscope.py

# 4. Run 200,000-input native fuzzer (EXP-012) & 50,000 x 2 dual-Wasm32 fuzzing (EXP-012b) + Wasm parity
cargo run --release -p kol-cli -- fuzz 200000 --out evidence/runs/EXP-012_v03_security_fuzz.json
node web/verify_wasm_parity.mjs
node web/fuzz_wasm.mjs 50000 --out evidence/runs/EXP-012b_v03_wasm32_fuzz.json

# 6. Launch the zero-server "Kolmogorov X-Ray" WebAssembly browser demo (with live Layer Attribution!)
uv run python -m http.server 8765 --directory web
# Open http://127.0.0.1:8765/ in your browser!
```
