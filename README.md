# The Kolmogorov File Compressor

[![CI](https://github.com/Anshsurana123/Kolmogorov-compression/actions/workflows/ci.yml/badge.svg?branch=main)](https://github.com/Anshsurana123/Kolmogorov-compression/actions/workflows/ci.yml) [![Live Wasm32 Demo](https://img.shields.io/badge/Live_Demo-Wasm32_X--Ray-22d3ee?logo=webassembly)](https://anshsurana123.github.io/Kolmogorov-compression/) [![Release](https://img.shields.io/github/v/release/Anshsurana123/Kolmogorov-compression)](https://github.com/Anshsurana123/Kolmogorov-compression/releases/latest) [![Paper PDF](https://img.shields.io/badge/Paper-4--Page_PDF-b31b1b)](paper/kolmogorov_file_compressor.pdf) [![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

**Live Demo:** [https://anshsurana123.github.io/Kolmogorov-compression/](https://anshsurana123.github.io/Kolmogorov-compression/) — zero-server Rust/Wasm32 X-Ray & Structure Function Explorer (runs 100% client-side; no clone required).

**The Kolmogorov File Compressor (`v2.0`)** is a verified research prototype of an asymmetric lossless compressor and executable-data engine that ships tiny deterministic programs plus compact residuals instead of raw compressed bytes. Every `.kol` archive (v1–v5) decompresses bit-exactly (`SHA-256`-verified) inside a single **`97.04 KiB` (`99,369 B < 100 KiB`) `#![no_std]` `#![forbid(unsafe_code)]` zero-FPU WebAssembly/native virtual machine** with zero external compression libraries (`C_wasm_minimal`, alongside an optional `172.96 KiB` / `177,115 B` `C_wasm_full` build adding `#![no_std]` `ruzstd` and interactive explorer queries). Offline synthesis discovers mathematical, physical, causal, or grammar structure at compression time while receivers execute only bounded, sandboxed integer bytecode (`KolVM-CL` + 64-lane `KolVec` SIMD128)—verified across 7 frozen blind held-out real-world domains (`EXP-017`), 300,000 native + Wasm32 fuzz inputs (`EXP-025a/b`), and an automated **v2.0 Verification Audit** (`EXP-026`: `"all_gates_passed": true`).

[![Kolmogorov X-Ray v2.0 Live WebAssembly Structure Function & Beyond-Storage Explorer](evidence/visuals/fig11_xray_v20_structure_function.png)](https://anshsurana123.github.io/Kolmogorov-compression/)
*Live zero-server WebAssembly X-Ray ([try it live](https://anshsurana123.github.io/Kolmogorov-compression/) · `web/index.html`): inspects two-part MDL byte breakdown, empirical Kolmogorov Structure Function $h_x(\alpha)$, wire-progressive streaming, and zero-decompression pushdown anomaly queries inside Chromium.*

---

## Headline Verified Results

All numbers below trace 1-to-1 to immutable logs in `evidence/runs/` and `CLAIMS_MATRIX.md` (100% native x86-64 & Wasm32 `SHA-256` bit-exact):

| Benchmark / Capability | Provenance | Baseline Comparison | `Kol` Result (Zero-Zstd `$C_{\text{min}}$`) | Evidence |
| :--- | :--- | :--- | :--- | :---: |
| **Frozen Blind Held-Out (7 unseen domains)** | Real 3rd-party (zero code edits after `f382352`) | `L2_CL_CORE_DSP`, `zstd-19`, `Pcodec` | **`6 / 7` L3 wins** (`+37.2%` to `+87.5%` vs L2, Wilcoxon $p = 0.0156 < 0.05$); beats `zstd-19` on `6/7`, beats `Pcodec` on **`4/7`** (e.g. NOAA tides `1.05×`, Kraken BTC/USD `1.11×`) | `EXP-017`, `EXP-020` |
| **Honest Blind Loss: USGS Earthquakes (`4-ch f64`)** | Real 3rd-party (`04_usgs_earthquakes_30d`) | `Pcodec` (`124,482 B`), `zstd-19` (`137,844 B`) | **`199,230 B`** (**`0.62×` vs `Pcodec`**, honest loss from 1-ch heterogeneous lattice fold; still `+37.2%` vs L2 DSP) | `EXP-017` |
| **Zero-Zstd Real-World Signals** | Real 3rd-party (`MIT-BIH ECG`, `Open-Meteo`) | `FLAC -12`, `WavPack -3`, `ALP + Zstd` | MIT-BIH `1.95 MB`: **`563,485 B` (`1.18×` vs `FLAC-12`)**; Boston Weather: **`30,765 B` (`1.27×` vs `WV-3`)**; ERA5 4-ch `f64`: **`12,374 B` (`1.12×` vs `Pcodec`)** | `EXP-016`, `EXP-020` |
| **`KolVec` SIMD128 Storage & Lakehouse** | 16 MiB streams + 500K-row Arrow/DuckDB | `Pcodec`, `Parquet (zstd-19)` | **`752.5–1,422.4 MB/s`** native / **`192.0–370.3 MB/s`** Wasm32 SIMD128 pure decode; **`5.31×`** smaller than Parquet (`4.66 ms` $O(1)$ slice, **`131.66×`** 16 MiB point lookup) | `EXP-019`, `EXP-024` |
| **Stitch `CALL`/`RET` Grammars & `BB-ANS` (`0x0D`)** | Synthetic structured text (5) & variational models (3) | `zstd -19`, `brotli -11`, exact `--no-bitback` MDL | Stitch: **geomean `2.345×` vs `zstd-19` & `2.119×` vs `brotli-11`** (5/5 wins, zero Zstd); `BB-ANS`: **`+645 B` strict positive net bit-back** (3/3 models) | `EXP-023` |
| **Compact 29.8K-Param Policy Router** | 84 train / 36 val synthetic episodes (12 families) | SFT baseline (scored by Rust `kol-cli eval`, `$0`) | Val `top1`: `75.0% -> 80.6%`, **`top3`: `94.4% -> 97.2%`**, `rust_valid`: `91.7% -> 100.0%`, MDL reward `+0.0200` (`0.25 ms/ch`) | `EXP-018` |
| **TCB Footprint, Fuzzing & Parity** | 200k native + 100k dual-Wasm32 fuzz + 18 samples | Security / determinism gates (`EXP-026`) | **`C_wasm_minimal = 99,369 B` (`97.04 KiB < 100 KiB`)**, **`C_wasm_full = 177,115 B` (`172.96 KiB`)**; **`0` panics, `0` Wasm traps, `1.63 MiB` peak RAM, `18/18` parity** | `EXP-025a/b`, `EXP-026` |

![EXP-009 Component Attribution: Lift+DSP vs KolVM Program Synthesis](evidence/visuals/fig7_component_attribution.png)
*Empirical layer attribution (`EXP-009` / `EXP-014`): isolating where Layer-1 Format Lifting + Layer-2 Classical DSP does the work vs. where Layer-3 `KolVM` synthesis delivers `1.21×–483×` marginal gains (before closed-loop `KolVM-CL` in `v0.5` unlocked `6/7` blind real-world L3 wins).*

---

## What Remains Unsolved (Honest Scope Boundaries)

True general Kolmogorov compression remains uncomputable, and our evaluation deliberately preserves negative results and tight scope boundaries:

* **Unstructured prose (`alice29.txt`) & generic binaries (`.wasm`, `.json`, `.rs`):** Our bounded-RAM PPM-4 bytecode beats `brotli -11` under `$C_{\text{min}}$` (`44,802 B` vs `46,487 B`), but is strictly classified as **`L2_UNIVERSAL_BYTECODE_FALLBACK`** (~100× slower than `brotli -11`, `594.1 KiB` RAM)—not autonomous discovery of English grammar. Generic binaries fall back to `zstd -19 + 52 B` under `$C_{\text{full}}`.
* **Algorithmic $\pi$ (`t1_pi_ascii_50k.txt`):** The `451 B` Machin (`EXP-016c`) and `6,510 B` `CALL`/`RET` Binary-Splitting Chudnovsky (`EXP-022`, `2.48×` fewer ops, still Tier 2) archives live strictly outside `python/kol/` and prove **Axis A** ISA expressiveness only; zero autonomous Axis B synthesizer discovers $\pi$ spigots from raw digits.
* **Heterogeneous multi-precision floats & size-vs-speed Pareto:** Folding 4 heterogeneous float columns into 1 lattice lost to columnar `Pcodec` on blind `04_usgs_earthquakes_30d` (`0.62×`, `EXP-017`). Across 6 real physical corpora (`EXP-019`), scalar `KolVM-CL v3` beats `Pcodec` in size on `5/6` (`0.5–7 MB/s`), while SIMD `KolVec v4` directly beats `Pcodec` on `1/6` (`pacific_marine_waves`, `1.224×`) and trades ~3%–12% size on the other 5 for GB/s vectorized decode + 64K random access.
* **Synthetic fixtures & compact CPU router scope:** While `Open-Meteo`, `PhysioNet MIT-BIH`, `NOAA`, `USGS`, `ERA5`, `alice29.txt`, and all 7 blind domains (`EXP-017`) are unmodified third-party data, the Stitch, `BB-ANS`, Conditional Delta, and BF16/FASTQ/NDJSON suites are explicitly tagged `synthetic_fixture` workloads. Likewise, `EXP-018` is a compact 29.8K-param CPU policy router across 12 solver families on 84 train / 36 val synthetic episodes—not a GPU-trained 3B–7B generative LLM.

---

## Quickstart

```bash
# 1. Verify Rust core (31 std / 30 #![no_std] tests) & build release CLI
cargo test --workspace && cargo test -p kol-core --no-default-features && cargo build --release -p kol-cli

# 2. Run all 59 Python tests (clean-room v1-v5 spec decoder, 1,000-prog diff-fuzz, AST audit)
uv sync && PYTHONPATH=python uv run pytest -v

# 3. Run native fuzzer, Wasm32 parity verifier, and v2.0 Verification Audit (EXP-026)
./target/release/kol-cli fuzz 20000 && node web/verify_wasm_parity.mjs && PYTHONPATH=python uv run python benchmarks/run_exp026_executive_verdict_audit.py

# 4. Launch the zero-server WebAssembly X-Ray & Structure Function Explorer (http://127.0.0.1:8765/)
uv run python -m http.server 8765 --directory web
```

---

## Documentation & Research Artifacts

| File | Purpose |
| :--- | :--- |
| `paper.md` | **Full Research Paper (`v2.0`)** covering theory, `.kol` v1–v5 architecture, 4-layer attribution, blind held-out evaluation, security audits & 52 verified citations (4-page PDF summary in `paper/kolmogorov_file_compressor.pdf`) |
| `CHANGELOG.md` | Full milestone history across Phase 2 (`v0.5` `KolVM-CL`), Phase 3 (`v1.0` Track 3A/3B `KolVec`), and Phase 4 (`v2.0` Archive v5 `BB-ANS`, Stitch & Beyond-Storage) |
| `CLAIMS_MATRIX.md` | 1-to-1 traceability from every headline claim (`CLM-001`–`CLM-025`) to exact reproduction commands & immutable logs in `evidence/runs/` |
| `EXPERIMENTS.md` | Structured experiment & ablation registry (`EXP-000`–`EXP-026`, `EXP-004e`, `EXP-005b`) |
| `DECISIONS.md` | Architecture Decision Records (`ADR-001`–`ADR-006`) |
| `spec/FORMAT.md` | Exact byte-level `.kol` v1–v5 binary archive specification (independently verified by `tests/test_format_spec_independent_decoder.py`) |
| `THEORY.md` | Two-part MDL bit accounting, dual $C_{\text{minimal}}/C_{\text{full}}$, 63-opcode registry, Levin-$Kt$ boundaries & `BB-ANS` ELBO |
| `THREAT_MODEL.md` | Sandbox security invariants, Round-1 & Round-2 red-team fixes (`EXP-006`→`008`, `EXP-010`→`011`), and 300k native+Wasm32 fuzz log |
| `LITERATURE.md` | Prior art survey through late 2026 (5-island taxonomy: `ZPAQ`, `AnyBlox`, `F3`, `Pcodec`, lossless INRs, `TSCom-Bench`, `BB-ANS`, `Stitch`) & BibTeX |
| `BENCHMARK_PROTOCOL.md` | 4-tier contamination-aware protocol + mandatory `HALT`/specialized-codec layer attribution |
