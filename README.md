# The Kolmogorov File Compressor

> **A unified 79.6 KiB `#![no_std]` WebAssembly/native lossless decompressor combining (1) format-aware structural lifting, (2) FLAC/WavPack-style predictive DSP residual coding, and (3) sandboxed two-part MDL program synthesis (`KolVM` v0.2) — with full empirical attribution (`EXP-009`) showing exactly which layer does the work.**

---

## What This Project Actually Solves (and What Remains Unsolved)

True Kolmogorov compression—automatically discovering the shortest general program reproducing an arbitrary unknown file—is uncomputable, and even time-bounded $Kt(x)$ synthesis remains intractable in general. **This project does NOT solve general Kolmogorov compression:**
* **Unstructured prose (`alice29.txt`), compiled `.wasm`, JSON, Rust source:** Pure `$C_{\text{minimal}}$` loses (`0.53×` vs. `brotli -11` on `alice29.txt`); `$C_{\text{full}}$` punts to `ZSTD_FALLBACK` (`zstd -19 + 52 B`).
* **50,000 digits of $\pi$ (`t1_pi_ascii_50k.txt`):** Never synthesizes a spigot algorithm (blocked by both search intractability and DoS-safe linear fuel/scratchpad caps); settles at the $\log_2 10$ Shannon bound (`20,866 B`, `0%` VM).
* **Decimal-origin raw IEEE-754 `f64` floats (`Open-Meteo` temp/pressure):** Specialized **`ALP` (SIGMOD '24)** beats `Kol` by **`2.1×–2.3×`** (`5,334–5,891 B` vs. `12,316–12,427 B`).
* **Lightweight LLM Detective (`gemini-3.5-flash-lite`, `EXP-004`–`EXP-004e`):** Narrow, stochastic gains on small synthetic 1D rules (multi-turn `EXP-004e` improved `modular_sawtooth` from `1,391 B → 1,238 B`, `1.12×` over `HALT`), but failed to synthesize nested bitwise XOR or $\pi$.

### Where Each Layer Actually Does the Work (`EXP-009`, 100% `SHA-256` Bit-Exact)

| Workload Regime | Blind `zstd -19` | Specialized Codec (`FLAC-12` / `WavPack-3` / `D1+ZZ+Shuf+z19`) | **L2: Lift + DSP ONLY (`HALT`, 0% VM)** | **L3: Full `Kol` (+`KolVM`)** | **Exact `KolVM` Share** | What Actually Did the Work? |
| :--- | ---: | ---: | ---: | ---: | :---: | :--- |
| **Algorithmic & Coupled Telemetry (`Tier 1/2/2b`)** | | | | | | |
| `t1_fibonacci_mod32` (100 KB) | 100,012 B | 101,355 B *(WV-3)* | 65,262 B | **135 B** | **483.4× over L2** | **Layer 3 `KolVM`** (`rec2_u32` bytecode) |
| `t2_unseen_custom_lcg` (100 KB) | 100,012 B | 100,893 B *(WV-3)* | 51,150 B | **128 B** | **399.6× over L2** | **Layer 3 `KolVM`** (`lcg_u32` bytecode) |
| `t2_unseen_poly_spikes` (100 KB) | 39,773 B | 25,679 B *(WV-3)* | 5,041 B | **2,096 B** | **2.40× over L2** | **Layer 3 `KolVM`** (RANSAC $L_1$ quad) |
| `t2_unseen_4ch_causal` (200 KB) | 60,010 B | 45,218 B *(WV-3)* | 21,706 B | **11,669 B** | **1.86× over L2** | **Layer 3 `KolVM`** (harmonics + `V*I` causal) |
| `t3_sensor_3harmonic` (100 KB) | 25,694 B | 18,183 B *(WV-3)* | 18,193 B | **13,582 B** | **1.34× over L2** | **Layer 3 `KolVM`** (3-layer boosted FFT) |
| **Genuine Real-World Third-Party Data (`Tier 3`)** | | | | | | |
| `openmeteo_boston_2025.csv` (403 KB raw) | 95,678 B | — | 35,040 B | **33,414 B** | **+4.64%** (+1,626 B) | **95.4% Lift + LPC/Zstd**, **+4.6% causal `dew=f(T,H)`** |
| `boston_weather_2025` (210 KB col `i32`) | 60,294 B | 36,546 B *(D1+ZZ)* / 39,056 B *(WV-3)* | 36,021 B *($C_{\text{min}}$)* | **34,345 B** *($C_{\text{min}}$)* | **+4.65%** (+1,676 B) | **95.3% LPC+rANS**, **+4.7% causal `dew=f(T,H)`** (`1.14×–1.19×` vs. `WV-3`) |
| `mitbih_record100.dat` (1.95 MB ECG 212) | 974,577 B | 662,726 B *(FLAC-12)* / 679,051 B *(WV-3)* | **617,340 B** | **617,340 B** | **0.00%** (0 B) | **100% `BitPack12LePair` Lift + `DELTA_ZIGZAG_RANS`** (`1.07×` vs. `FLAC-12`) |
| `mitbih_rec100_30k` (240 KB col `i32`) | 51,209 B | 28,755 B *(D1+ZZ)* / 31,077 B *(WV-3)* | **28,696 B** | **28,696 B** | **0.00%** (0 B) | **100% `DELTA_ZIGZAG_RANS`** (`1.08×` vs. `WV-3`; 59 B from `D1+ZZ+Shuf+z19`) |
| `noaa_buoy_41009.txt` (604 KB raw / 125 KB col) | 50,116 / 17,326 B | 9,542 B *(D1+ZZ)* / 15,975 B *(WV-3)* | 24,754 / **8,271 B** | **24,701** / **8,271 B** | **+0.21% / 0.00%** | **99.8%–100% Lift + Delta/LPC+rANS** |
| `usgs_earthquakes_week.csv` (503 KB raw) | 128,264 B | — | 105,060 B | **104,596 B** | **+0.44%** (+464 B) | **99.6% `GeneralTable` Lift + `MOD_DELTA_ZSTD`** |

---

## Project Status (`v0.2` + `EXP-009` Attribution Audit)

* **Dual Transparent Decompressor Footprint:**
  * **`$C_{\text{wasm\_minimal}} = 81{,}517\text{ B}$ (`79.61 KiB`, `web/kol_wasm.wasm`):** Pure `#![no_std]`, zero-Zstd, zero-`unsafe` WebAssembly universal decompressor (41-op `KolVM` v0.2, pure-integer LUT-Taylor/CORDIC math, `GeneralTable`, `FramedBinary`, 7 pure residual decoders, live bytecode disassembler, `SHA-256`).
  * **`$C_{\text{wasm\_full}} = 145{,}090\text{ B}$ (`141.69 KiB`, `web/kol_wasm_full.wasm`):** Adds pure-Rust `#![no_std]` `ruzstd` for `ModDeltaZstd` and `ZstdFallback` (`zstd-19 + 52 B` worst-case ceiling).
* **Systems, Security & Reproducibility Verification:**
  * **Zero-Panic Sandbox Hardening (`EXP-005b`):** **19/19 Rust tests** (`std` & `--no-default-features`), **24/24 Python `pytest` tests** (including clean-room `spec/FORMAT.md` decoder and End-to-End MDL Layout Guard), **200,000 native fuzz inputs** (845.2 ms, 0 panics) + **10,000 Wasm32 fuzz inputs** (0 traps), and **9/9 x86-vs-Wasm `SHA-256` parity + 5/5 attack PoCs trapped**.
  * **10 MB Scale & Fair Decode (`EXP-008`):** Compresses 10 MB 5-ch synthetic weather telemetry to `835,111 B` (**3.60× smaller than `zstd -19`**) under pure `$C_{\text{minimal}}$`, decoding at **19.98 MB/s** in-memory with `SHA-256` (vs. `137.4 MB/s` for `zstd -19` + `SHA-256`).
  * **License & CI:** MIT License (`LICENSE`) with cross-platform GitHub Actions CI (`.github/workflows/ci.yml` across Ubuntu, macOS, Windows).

---

## Research & Engineering Documentation Map

| File | Purpose |
| :--- | :--- |
| `paper.md` | **Living Research Paper (`v0.7`, `EVIDENCE-LOCKED`)** with explicit 3-layer attribution + specialized codecs |
| `LITERATURE.md` | Prior art survey through late 2026 (OpenZL, FLAC, WavPack, ALP, KoLMogorov Test, Brevis) & BibTeX |
| `CLAIMS_MATRIX.md` | 1-to-1 mapping from every headline claim (`CLM-001`–`CLM-011`) to immutable evidence in `evidence/runs/` |
| `EXPERIMENTS.md` | Structured experiment & ablation registry (`EXP-000` through `EXP-009`, `EXP-004e`, `EXP-005b`) |
| `THEORY.md` | Two-part MDL bit accounting, dual $C_{\text{minimal}}/C_{\text{full}}$, 41-opcode registry, $Kt$ wall & 3-layer attribution |
| `THREAT_MODEL.md` | Sandbox security invariants, red-team `BUG-SEC-01..03` fixes, 200k native + 10k Wasm32 fuzzing |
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
# 1. Build release Rust zero-AI decompressor & verify all 19 VM + security tests (std & no_std)
cargo test --workspace
cargo test -p kol-core --no-default-features
cargo build --release -p kol-cli

# 2. Sync Python env & run all 24 pytest suites (security, lifters, MDL layout guard, clean-room spec decoder)
uv sync
uv run pytest -v

# 3. Reproduce EXP-009 (4-layer attribution, FLAC -12, WavPack -3, ALP floats, ZigZag isolation) + Fig 7
uv run python benchmarks/run_exp009_attribution_and_codecs.py
uv run python benchmarks/plot_exp009_attribution.py

# 4. Reproduce EXP-008 (frozen 12-file corpus + 4 genuine 3rd-party datasets + 28 scenarios + 5-seed + 10 MB)
uv run python benchmarks/run_exp008_v2_comprehensive.py

# 5. Run 200,000-input native fuzzer (EXP-005b) & verify 9/9 x86-vs-Wasm parity + 10,000 Wasm32 fuzz inputs
cargo run --release -p kol-cli -- fuzz 200000 --out evidence/runs/EXP-005b_security_fuzz_v2.json
node web/verify_wasm_parity.mjs
node web/fuzz_wasm.mjs 10000

# 6. Launch the zero-server "Kolmogorov X-Ray" WebAssembly browser demo (with live Layer Attribution!)
uv run python -m http.server 8765 --directory web
# Open http://127.0.0.1:8765/ in your browser!
```
