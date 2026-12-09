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
  * *Training a custom model from scratch:* Infeasible in a 2–3 month timeline and distracts from the core compression thesis (see `future.md` Approach 3 for optional Phase 2 LoRA fine-tuning).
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
