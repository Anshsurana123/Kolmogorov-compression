# The Kolmogorov File Compressor

> **Stop storing data as raw bytes—store it as the tiny deterministic recipe that creates the data, plus compressed residuals for real-world noise.**

An asymmetric lossless compression research project grounded in **Two-Part Minimum Description Length (MDL)** and **Resource-Bounded Kolmogorov Complexity**:
* **Compress Once (AI + Classical Symbolic Search):** Analyze file structure, synthesize compact *approximate* generative programs (including cross-channel causal laws), polish constants via L1/RANSAC, and encode exact residuals.
* **Decompress Anywhere With Zero AI:** Every `.kol` archive unpacks bit-for-bit (`SHA-256` verified) inside a tiny, memory-safe, fuel-metered `#![no_std]` Rust virtual machine (`KolVM`) with deterministic integer + `I32F32` fixed-point + CORDIC math.

---

## Project Status
* **Current Phase:** Phase 1 Complete (`EXP-002`, commit `3db3246`) → Preparing Phase 2 (`KolLang` Compiler + Iterative LLM Detective Loop).
* **Completed:** Prior art deep research (`LITERATURE.md`), architecture blueprint (`PROPOSED_SOLUTION.md`), ADRs (`DECISIONS.md`), binary spec (`spec/FORMAT.md`), `#![no_std]` Rust `KolVM` v0.1 (`EXP-000`), and Automated Phase 1 Zero-AI Pipeline (`Microscope`, `Lifter`, `Classical Solvers` with RANSAC/L1 + Symbolic Residual Boosting + Cross-Channel Causal Discovery, 12-file 4-tier benchmark & 3 ablations in `EXP-001`/`EXP-002`).
* **Experimental / In Progress:** Phase 2 (`KolLang` parser/compiler, pluggable Cloud/Local LLM Iterative MDL Detective Loop, ASCII CSV lifting, optional `MODE_ZSTD_FALLBACK`) and Phase 4 (randomized fuzzing + WebAssembly "Kolmogorov X-Ray" browser demo).

---

## Research & Engineering Documentation Map

| File | Purpose |
| :--- | :--- |
| `paper.md` | **Living Research Paper** + Multi-Session AI Continuation Guide |
| `LITERATURE.md` | Prior art survey through late 2026, failure modes, theoretical limits & BibTeX |
| `PROPOSED_SOLUTION.md` | Full out-of-the-box system blueprint & 12-week roadmap |
| `DECISIONS.md` | Architecture Decision Records (ADRs & engineering trade-offs) |
| `DEVLOG.md` | Chronological lab notebook (iterations, bugs, failed assumptions) |
| `EXPERIMENTS.md` | Structured experiment & ablation registry (`EXP-000`, `EXP-001`, …) |
| `THEORY.md` | Two-part MDL bit accounting, fixed VM constant $C$, opcode registry & No-Oracle Rule |
| `THREAT_MODEL.md` | Sandbox security invariants (FORCEDENTRY / zip-bomb defense) & determinism guarantees |
| `BENCHMARK_PROTOCOL.md` | 4-tier contamination-aware evaluation corpus (Scientific/IoT Telemetry hero domain) |
| `AI_DEV_AUDIT.md` | Explicit audit trail of AI collaboration during development |
| `CLAIMS_MATRIX.md` | 1-to-1 mapping from paper/resume claims to immutable evidence in `evidence/` |
| `spec/FORMAT.md` | Exact byte-level `.kol` v1 binary archive specification |
| `future.md` | Phased synthesis roadmap & post-v1.0 research extensions |

---

## Quickstart (Phase 0 Rust Core + Phase 1 Automated Pipeline & Benchmarks)

```bash
# 1. Build release Rust zero-AI decompressor & verify all 11 VM + security tests
cargo test --workspace && cargo build --release -p kol-cli

# 2. Run Phase 0 proof-of-life selftest (EXP-000)
cargo run --release -p kol-cli -- selftest

# 3. Sync Python env, run Phase 1 pytest suite, and reproduce EXP-002 4-tier benchmarks + paper figures
uv sync
uv run pytest -v
uv run python benchmarks/run_exp001.py --exp-id EXP-002 --out evidence/runs/EXP-002_phase1_fixed_solvers.json
uv run python benchmarks/plot_exp001.py --input evidence/runs/EXP-002_phase1_fixed_solvers.json
```
