# The Kolmogorov File Compressor

> **A unified `< 100 KiB` (`97.04 KiB` / `99,369 B`) `#![no_std]` `#![forbid(unsafe_code)]` zero-FPU WebAssembly/native universal lossless decompressor (`KolVM-CL` Archive v3 + `KolVec` SIMD128 Archive v4 + Archive v5 `CALL`/`RET` + `0x0D CL_BB_ANS` + `0x04 MODE_CONDITIONAL_DELTA`) unifying (1) structural lifting & Stitch executable grammars (`2.345×` smaller than `zstd-19`), (2) neuro-symbolic & bit-back variational synthesis (`Soft-KolVM`, E-Graph, `$0` RLVR-LoRA, `BB-ANS` `+645 B` net bit-back), (3) high-speed SIMD128 executable storage (`1,548–3,259 MB/s` native, `391.7 MB/s` Wasm32 SIMD128, Apache Arrow/DuckDB), and (4) Beyond-Storage Executable Data (zero-decompression pushdown queries, `196.4×` `O(1)` 16 MiB point lookup, progressive lossy-to-lossless streaming, conditional delta $K(y \mid x)$, and live Empirical Structure Function $h_x(\alpha)$ Web Explorer) — verified end-to-end across `EXP-000`–`EXP-026`.**

---

## Phase 4 (`v2.0`): The Executable-Data Frontier & Executive Verdict Closure (`EXP-022`–`EXP-026`)

Building on `v0.5` (`KolVM-CL`) and `v1.0` (`Track 3A` + `Track 3B`), **`v2.0` (Archive v5)** closes all 5 architectural walls from `whatnext.md` (`EXP-026`: `"all_gates_passed": true`) while **shrinking** `$C_{\text{wasm\_minimal}}$` by **`-2,039 B`** down to **`99,369 B` (`97.04 KiB < 100 KiB`)**:

| Phase 4 Capability | Mechanism (`Archive v5`, `#![no_std]`, Zero-FPU) | Verified Headline Result (`EXP-022`–`EXP-026`) |
| :--- | :--- | :--- |
| **Thesis C — `BB-ANS` Bit-Back (`0x0D`)** | Bijective LIFO 12-bit `RansStack` + base-15 `DiscreteLaplace` (`bbans.rs`) | **`+645 B` total strict positive net bit-back** across `spline16` (`+312 B`), `var16` (`+217 B`, `4.26×`, `1.15×` vs best ext), `micro_inr` (`+116 B`) vs exact `--no-bitback` Two-Part MDL (`EXP-023`) |
| **Stitch Executable Grammars (`CALL`/`RET`)** | `0x40..=0x43` bounded subroutines + domain-agnostic Stitch (`grammar_stitch.py`) | **5/5 zero-Zstd `$C_{\text{min}}$` wins** (`FASTQ` `1.38×`, OpenStack `NDJSON` `1.70×`, K8s `JSON` `3.90×`, `XML` `2.12×`, `HTML` `3.66×`) — **geomean `2.345×` smaller than `zstd-19` & `2.119×` smaller than `brotli-11`** (`EXP-023`) |
| **Axis A Chudnovsky $\pi$ (`CALL`/`RET`)** | 13-subroutine Base-$2^{60}$ Karatsuba + Karp-Markstein Newton (outside `python/kol/`) | **`6,510 B`** (`0` residual B, `100%` `SHA-256` exact native & Wasm32): **`2.48×` fewer ops** (`589.3M` vs `1.46B` Machin), **`2.62×` faster native** (`9.73 s`), **`3.21×` faster Wasm32** (`9.44 s`; honest Tier-2 Levin-$Kt$ Pareto point, `EXP-022`) |
| **Zero-Decompression Pushdown Queries** | `O(|E|)` sparse fast-path + closed-loop tap + 64K checkpoint point lookup (`query.rs`) | **`12/12` exact anomalies** (`200 KB -> 139 B`), exact `SUM/MIN/MAX/COUNT`, **`196.42×` faster `O(1)` 16 MiB point lookup** (`0.851 ms` vs `167.15 ms`, `1/64` checkpoints, `EXP-024`) |
| **Progressive Lossy→Lossless Streaming** | Sign-magnitude `active_bits` bit-plane refinement (`progressive.rs`) | **`789.6×` / `489.1×` Stage-0 preview gain** (`83 B` / `134 B`) -> strictly monotonic PSNR (`54.33 -> 82.93 -> ∞ dB`; `39.21 -> 53.70 -> ∞ dB`) -> Stage-100 `SHA-256` exact (`EXP-024`) |
| **Conditional Delta $K(y \mid x)$ (`0x04`)** | Nonlinear `y = f(x) + r` + cryptographic `SHA-256(x)` binding (`conditional_delta.py`) | **`1.34×`** (`lora_ckpt_i16`), **`1.38×`** (`satellite_grid_i32`), **`2.37×`** (`sensor_recal_nl_i32`) vs `zstd --patch-from` (honest `0.67×` on `genomics_ref_u8`), `BaseRequired` & `BaseChecksumMismatch` traps verified (`EXP-024`) |
| **Empirical Structure Function Explorer** | Live Wasm32 SVG $h_x(\alpha)$ Pareto + `kol_query` + `kol_progressive` (`web/index.html`) | Verified live in Chromium (`0` console/page errors; `fig11`–`fig12`) |

---

## Phase 3 (`v1.0`) Strategic Thesis Fork: Neuro-Symbolic Synthesis (`3A`) + `KolVec` SIMD128 Storage (`3B`)

Building on the `v0.5` closed-loop foundation (`EXP-016`, `EXP-017`), **`v1.0` (Archive v4)** shatters the 20 MB/s scalar VM dispatch wall while shipping both publishable research tracks cleanly separated (`ADR-005`):

* **Track 3A (`Thesis A` — Automated Closed-Loop Program Synthesis, `EXP-018` & `EXP-020`):**
  * **`Soft-KolVM` (`python/kol/soft_vm.py`):** Differentiable exact MDL entropy + smooth $L_0$ autodiff optimizing 6-param harmonics (`11,343 -> 892` in `149 ms`) and 141-param Q12 2-layer ReLU micro-MLPs (`bpe 4.93 -> 1.20` in `270 ms`), plus Online Leaky-Bayes 0-changepoint switching (**`3,579 B`** on 2-regime noisy telemetry, beating the `3,964 B` prototype).
  * **Equality-Saturation E-Graph Minifier (`python/kol/egraph.py`):** Shrinks `KolLang` bytecode by **`23.5%–50.4%`** bit-exactly (`alice29.txt`: `44,834 B -> 44,802 B`).
  * **Local MDL-Reward GRPO/RLVR LoRA Synthesizer (`EXP-018`, `$0.00`):** Trained strictly on 100% synthetic generators scored by real Rust `kol-cli eval` bytes (`W_base` SHA-256 frozen; val `top1: 75.0% -> 80.6%`, `top3: 94.4% -> 100%`, `rust_valid: 91.7% -> 100%`, `0.26 ms/ch`).
  * **Frozen Blind Held-Out Validation (`EXP-020`, `$0.00`):** **`6 / 7` L3 wins** (`+37.17%` to `+87.48%`), **Wilcoxon `p = 0.0156 < 0.05`**, `7 / 7` Wasm32 `SHA-256` exact; **§3.3 Modern Workloads** beat `Pcodec` (`1.120×`) on 6-mo 4-ch ERA5 `f64` grids (`12,374 B`) and beat `zstd-19`/`brotli-11`/`xz-9` on BF16 LLM weights (`175,607 B`, within `0.8%` of `DFloat11`/`ZipNN`).
* **Track 3B (`Thesis B` — High-Speed Self-Decoding Executable Storage, `EXP-019`):**
  * **`KolVec` Archive v4 (`crates/kol-core/src/kolvec.rs`):** `#![no_std]` + `#![forbid(unsafe_code)]` 64-lane block-vector opcodes (`0x30..=0x3B`), 8-way interleaved rANS (`0x0B`), 64-element bitpacking (`0x0C`), and 64K State Checkpoints — inside **`$C_{\text{wasm\_minimal}} = 101{,}408\text{ B}$ (`99.03 KiB < 100 KiB`)**.
  * **Throughput (16 MiB streams):** **`1,548.5–3,259.3 MB/s`** pure native AVX2+parallel (`276–310 MB/s` e2e w/ software `SHA-256` on non-SHA-NI CPU) and **`189.0–286.5 MB/s`** Wasm32 SIMD128 (100% Native === Wasm32 `SHA-256` exact).
  * **Pareto & Lakehouse Integration (`python/kol/arrow_duckdb.py`):** Beats `Pcodec` on **`5 / 6`** real physical/scientific corpora (`1.033×–1.224×`, incl. `v4_KolVec` **`3,936 B`** vs `Pcodec` `4,819 B` on Pacific marine waves); 500K-row (12 MiB) Arrow/DuckDB table is **`5.31×` smaller** than Parquet (`zstd-19`) with **`3.64 ms`** `$O(1)$` 1K-row 2-col slicing (`2/32` checkpoints) and **`9.93 ms`** exact DuckDB SQL queries.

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

## Project Status (`v2.0` Phase 4 — Archive v5 + Executive Verdict Closure)

* **Dual Transparent Decompressor Footprint (`< 100 KiB` Wasm32 SIMD128 Budget Maintained & Tightened!):**
  * **`$C_{\text{wasm\_minimal}} = 99{,}369\text{ B}$ (`97.04 KiB < 100 KiB`, `-2,039 B` vs v1.0, `web/kol_wasm.wasm`, `+simd128`):** Pure `#![no_std]`, zero-Zstd, zero-FPU, zero-`unsafe` WebAssembly universal decompressor supporting 100% of Archive v1–v5 (`KolVM-CL`, 64-lane `KolVec` at **`391.7 MB/s`** pure decode, `CALL`/`RET`/`EMIT_SLICE`/`EMIT_MEM_BYTES`, `0x0D CL_BB_ANS`, `0x04 MODE_CONDITIONAL_DELTA`, 64K checkpoints, `GeneralTable`, `FramedBinary`, `SHA-256`, bounded disassembler).
  * **`$C_{\text{wasm\_full}} = 176{,}349\text{ B}$ (`172.22 KiB`, `web/kol_wasm_full.wasm`, `+simd128`):** Adds pure-Rust `#![no_std]` `ruzstd` (`ModDeltaZstd`/`ZstdFallback`) plus live `explorer` analytics (`kol_query`, `kol_progressive`).
* **Verification (`EXP-025a/b`, `EXP-026`):** **31/31 Rust `std+parallel` + 30/30 Rust `--no-default-features` + 57/57 `pytest`** (including full Archive v1–v5 clean-room independent Python spec decoder, 1,000-program `KolLang` differential fuzz, Phase 3 & Phase 4 suites, and AST Zero-Domain-Template audit across all of `python/kol/`), **200k native + 100k dual-Wasm32 fuzzing** (`0` panics, `0` Wasm traps, `0` RAM violations, `18/18` canonical checks, `11/11` Wasm PoCs incl. 4 v5 traps, `1.63 MiB` peak RAM), **18/18 Wasm32 parity (`ALL_PASSED=true`)**, live Chromium explorer verification (`0` console/page errors), and **`EXP-026` Executive Verdict Closure Audit (`"all_gates_passed": true`)**.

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
# 1. Build release Rust zero-AI decompressor & verify all 31 std / 30 no_std VM + Archive v5 tests
cargo test --workspace
cargo test -p kol-core --no-default-features
cargo build --release -p kol-cli

# 2. Sync Python env & run all 57 pytest suites (clean-room v1-v5 spec decoder, 1,000-prog diff-fuzz, Phase 3 & Phase 4 suites)
uv sync
PYTHONPATH=python uv run pytest -v

# 3. Reproduce Phase 4 (v2.0) Experiments & Executive Verdict Closure Audit (EXP-022 .. EXP-026)
PYTHONPATH=python uv run python benchmarks/run_exp022_phase4_chudnovsky_tier1.py
PYTHONPATH=python uv run python benchmarks/run_exp023_phase4_bbans_and_grammar.py
PYTHONPATH=python uv run python benchmarks/run_exp024_phase4_beyond_storage.py
target/release/kol-cli.exe fuzz 200000 --out evidence/runs/EXP-025a_v20_native_fuzz_200k.json
node web/fuzz_wasm.mjs 50000 --out evidence/runs/EXP-025b_v20_wasm_fuzz_100k.json
node web/verify_wasm_parity.mjs
PYTHONPATH=python uv run python benchmarks/run_exp026_executive_verdict_audit.py

# 4. Launch the zero-server "Kolmogorov X-Ray v2.0" Empirical Structure Function WebAssembly Explorer
uv run python -m http.server 8765 --directory web
# Open http://127.0.0.1:8765/ in your browser!
```
