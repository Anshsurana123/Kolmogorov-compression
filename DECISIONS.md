# Architecture Decision Records (`DECISIONS.md`)

> **Rule:** Every major architectural fork is recorded here with its constraints, rejected alternatives, and conditions under which we would revisit it.

---

## ADR-001: Hybrid Rust Core (`#![no_std]`) + Python Orchestration Split
* **Date:** 2026-12-09
* **Status:** Accepted
* **Context:** We need (a) a blazing-fast, tiny, memory-safe, cross-platform deterministic decompressor (`KolVM` + residual decoders) that also compiles to WebAssembly, and (b) rapid iteration for signal analysis (FFT/RANSAC/L1 fitting), LLM API synthesis loops, dataset generation, and paper plots.
* **Decision:**
  * **Rust (`crates/kol-core`, `crates/kol-cli`):** Deterministic `#![no_std]` VM (`KolVM`), `.kol` binary format encoder/decoder, residual codecs, `SHA-256` verification, and future WebAssembly target.
  * **Python (Phase 1+):** Deterministic Signal Microscope, RANSAC/L1 numerical parameter polishing, pluggable LLM Detective loop, 4-tier benchmark harness, and paper plotting scripts—invoking the compiled Rust core directly.
* **Rejected Alternatives:**
  * *Pure Python:* Too slow for VM execution/MDL scoring over millions of bytes, ~100 MB runtime violates small fixed constant $C$, cannot compile to lightweight Wasm, unsafe `eval()` sandbox.
  * *Pure Rust for everything:* Slows down prompt experimentation, SciPy/RANSAC numerical optimization prototyping, and matplotlib paper figure generation without accelerating LLM API latency.
* **Trade-Offs:** Requires maintaining a clean CLI/JSON or PyO3 boundary between Python and Rust. Revisit PyO3 bindings if subprocess invocation overhead becomes measurable during inner-loop parameter fitting.

---

## ADR-002: Pluggable LLM Synthesizer Interface (Starting with Cloud API)
* **Date:** 2026-12-09
* **Status:** Accepted
* **Context:** Phase 2 introduces an LLM-guided synthesis loop. Relying on a single hardcoded vendor risks API deprecation, cost spikes, or reproducibility failures.
* **Decision:** Build a thin `SynthesizerBackend` interface supporting both **Cloud APIs** (Gemini / OpenAI / Anthropic via environment variables—never hardcoded secrets) and **Local Open-Weights** (Ollama / OpenAI-compatible local endpoints such as Qwen-Coder / DeepSeek-Coder). Start Phase 2 experiments with Cloud API models while logging exact model ID, snapshot date, temperature, token usage, and USD cost into `evidence/traces/` and `evidence/env.txt`.
* **Rejected Alternatives:**
  * *Training a custom model from scratch:* Infeasible in a 2–3 month timeline and distracts from the core compression thesis (see `EXP-018` for our compact 29.8K-param CPU policy router over 12 solver families).
  * *Hardcoding one vendor SDK:* Hurts reproducibility and prevents ablation across model scales.

---

## ADR-003: Flagship Tier-3 Real-World Domain — Scientific / IoT Sensor Telemetry & Derived Columns
* **Date:** 2026-12-09
* **Status:** Accepted
* **Context:** To prove real-world value beyond synthetic math constants (Tier 1) and freshly generated synthetic laws (Tier 2), we need a concrete, public real-world Tier-3 benchmark where algorithmic structure, physical noise, and cross-channel relationships naturally coexist.
* **Decision:** Target **Scientific / IoT Sensor Telemetry & Multi-Channel Time-Series with Derived Columns** (both structured CSV and fixed-width binary frames) as our flagship Tier-3 showcase, supplemented by standard subsets of the Canterbury/Silesia corpora (for honest comparisons on general data) and Tier-4 negative controls.
* **Why This Domain:** Directly stresses every novel mechanism in our system—CORDIC periodic waves, RANSAC/L1 noise-robust fitting, Symbolic Residual Boosting, Multi-Modal Residual Coding, and **Cross-Channel Causal Laws** (`Power ≈ V * I`, `DewPoint = f(Temp, Humidity)`, etc.).

---

## ADR-004: Pure `#![no_std]` Core Decompressor ($C_{\text{minimal}}$) With Optional `zstd` Module
* **Date:** 2026-12-09
* **Status:** Accepted
* **Context:** In algorithmic compression (Kolmogorov complexity / Hutter Prize), the size of the fixed decompressor binary ($C$) must stay tiny and transparent so reviewers cannot accuse us of hiding complexity in external libraries.
* **Decision:** Keep `crates/kol-core` strictly `#![no_std]` (+ `alloc`), containing `KolVM`, `fixed::I32F32` + `cordic` deterministic math, `EXACT_ZERO`, `SPARSE_RLE_PATCH`, `MOD_ZIGZAG_RANS` (inline ~120-line byte-aligned rANS), `RAW_MOD_DELTA`, and `SHA-256`. Keep optional `zstd` fallback/residual codec behind a Cargo feature flag (`zstd-codec`) in higher layers so we always measure and report **both** $C_{\text{minimal}}$ (pure zero-external-C-dependency core) and $C_{\text{full}}$ (with `zstd` fallback).
* **Trade-Offs:** Writing our own compact rANS coder requires rigorous unit/fuzz testing against edge-case symbol distributions, but keeps the WebAssembly and native core decompressor remarkably small and auditable.

---

## ADR-005: Phase 3 (`v1.0`) Strategic Thesis Fork — Track 3A (Autonomous Synthesis) vs. Track 3B (High-Speed Executable Storage)
* **Date:** 2026-12-15
* **Status:** Accepted
* **Context:** After `v0.3` security hardening and `v0.5` (`KolVM-CL`) shattered the open-loop/additive bottleneck, bolting every research direction into one blurry manuscript would dilute both ML/synthesis and database-systems claims.
* **Decision:** Treat `v0.5` (`KolVM-CL`) as the shared substrate and cleanly fork `v1.0` into two orthogonal, independently benchmarked flagship tracks (while reserving `Thesis C` — Bit-Back Variational Algorithmic Compression `BB-ANS` — for Phase 4 `v2.0`):
  * **Track 3A (`Thesis A` — Automated Closed-Loop Program Synthesis, *ICML / NeurIPS / ICLR / DCC*):** Focuses on domain-agnostic discovery of stateful `KolVM-CL` programs via `Soft-KolVM` (differentiable MDL + $L_0$ relaxation), Online Leaky-Bayes Expert Switching (0 changepoint bits), Equality Saturation E-Graph bytecode minification, Residual-Feedback 10-Instrument LLM refinement, and a **Compact 29.8K-Param Policy Router (`EXP-018`, routing across 12 solver families on 84 synthetic train / 36 val episodes)** (`EXP-018`, `EXP-020`), validated on frozen blind held-out domains with paired Wilcoxon significance (`p = 0.0156 < 0.05`).
  * **Track 3B (`Thesis B` — High-Speed Self-Decoding Executable Storage, *SIGMOD / VLDB / Systems*):** Focuses on structured numeric/scientific/columnar data via Archive v4 **`KolVec`** (64-lane SIMD ISA + 8-way interleaved rANS + block-adaptive bitpacking + zero-FPU `VSTEP_LATENT_F64` + 64K state checkpoints for multi-core parallel decode and $O(1)$ random-access slicing) plugged into **Apache Arrow / DuckDB** (`EXP-019`), competing head-to-head against `Pcodec`, `ALP`, `Sprintz`, `Parquet`, `AnyBlox`, and `F3` while maintaining `#![forbid(unsafe_code)]` and `$C_{\text{wasm\_minimal}} < 100\text{ KiB}$` (`99.03 KiB`).
* **Trade-Offs:** Keeping `KolVec` (`0x04`) and `KolVM-CL` (`0x03`) inside one `< 100 KiB` Wasm binary requires strict size discipline (`opt-level = "z"`, shared compact rANS tables, zero `core::fmt`), but guarantees one universal zero-AI verifier for both tracks.

---

## ADR-006: Phase 4 (`v2.0`) — Archive v5 (`CALL`/`RET` + `0x0D CL_BB_ANS` + `0x04 MODE_CONDITIONAL_DELTA`) & Explorer Feature Split (`$C_{\text{wasm\_minimal}} < 100\text{ KiB}$`)
* **Date:** 2026-12-16
* **Status:** Accepted
* **Context:** Completing the `v2.0` Verification Audit & Phase 4 (Archive v5) required adding (1) bounded subroutine instructions (`0x40 CALL`, `0x41 RET`, `0x42 EMIT_SLICE`, `0x43 EMIT_MEM_BYTES`, call-stack depth capped at 16 with zero heap), (2) **Thesis C** (`0x0D CL_BB_ANS` bijective LIFO rANS stack inside `#![no_std]` zero-FPU Rust), (3) **Conditional Kolmogorov Delta Archiving** (`0x04 MODE_CONDITIONAL_DELTA`, cryptographically binding external base $x$ via `SHA-256(x)` + `base_size`), and (4) **Beyond-Storage** zero-decompression pushdown queries (`kol_query`) + progressive lossy-to-lossless streaming (`kol_progressive`) — ALL while strictly honoring the **`$C_{\text{wasm\_minimal}} < 100\text{ KiB}$` (`< 102,400 B`)** universal decompressor budget!
* **Decision:**
  1. Keep 100% of Archive v1–v5 decompression (`KolVM-CL`, `KolVec SIMD128`, `CALL`/`RET`/`EMIT_SLICE`, `0x0D CL_BB_ANS`, `0x04 MODE_CONDITIONAL_DELTA`, `GeneralTable`, `FramedBinary`, `SHA-256`, `disasm`) inside default **`web/kol_wasm.wasm` (`$C_{\text{wasm\_minimal}}$`)**.
  2. Place optional interactive analytics exports (`kol_query`, `kol_progressive`) behind the `explorer` Cargo feature (auto-enabled by `zstd-decode` in `web/kol_wasm_full.wasm`), and compact `kolvec.rs` (`0x32..=0x36` unified ALU loop + `chunks_exact` zero-panic LE helpers) + `wasm-opt -Oz` + `--remap-path-prefix` so **`$C_{\text{wasm\_minimal}} = 99{,}369\text{ B}$ (`97.04 KiB < 100 KiB`)** — actually **`-2,039 B` smaller than v1.0's `101,408 B`** while sustaining **`192.0–370.3 MB/s`** Wasm32 SIMD128 `KolVec` pure decode (`EXP-019`)!
  3. Enforce sign-magnitude bit-plane quantization over each channel's active dynamic range (`active_bits`) in `progressive.rs`, preventing two's-complement arithmetic shift distortion on negative residuals and guaranteeing strictly monotonic PSNR from Stage `0%` (program-only preview) to Stage `100%` (`SHA-256` bit-exact).
  4. Keep Axis A Binary-Splitting Chudnovsky $\pi$ (`EXP-022`, 13 `CALL`/`RET` subroutines, base-$2^{60}$ Karatsuba + Karp-Markstein Newton) strictly outside `python/kol/` and transparently report its exact Levin-$Kt$ Pareto point (`6,510 B`, `589.3M` ops, `9.73 s` native / `9.44 s` Wasm32, `2.48×` fewer ops & `3.21×` faster Wasm32 than Phase 2 Machin).
* **Trade-Offs:** Putting `kol_query`/`kol_progressive` in `C_wasm_full` (`177,115 B / 172.96 KiB`) means the browser explorer (`web/index.html`) backs interactive query/progressive sliders via `kol_wasm_full.wasm` even when the user toggles `C_minimal` for zero-Zstd decompression verification, while preserving an ultra-auditable `< 100 KiB` zero-Zstd TCB for pure decompression.
