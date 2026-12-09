# The Kolmogorov File Compressor

> **Stop storing data as raw bytes—store it as the tiny deterministic recipe that creates the data, plus compressed residuals for real-world noise.**

An asymmetric lossless compression research project grounded in **Two-Part Minimum Description Length (MDL)** and **Resource-Bounded Kolmogorov Complexity**:
* **Compress Once (AI + Classical Symbolic Search):** Analyze file structure, synthesize compact *approximate* generative programs (including cross-channel causal laws), polish constants via L1/RANSAC, and encode exact residuals.
* **Decompress Anywhere With Zero AI:** Every `.kol` archive unpacks bit-for-bit (`SHA-256` verified) inside a tiny, memory-safe, fuel-metered `#![no_std]` Rust virtual machine (`KolVM`) with deterministic integer + `I32F32` fixed-point + CORDIC math.

---

## Project Status
* **Current Phase:** Phase 0 — Deterministic `KolVM` v0.1, `.kol` v1 binary format, `#![no_std]` residual codecs, and adversarial sandbox tests.
* **Completed:** Prior art deep research (`LITERATURE.md`), architecture blueprint (`PROPOSED_SOLUTION.md`), ADRs (`DECISIONS.md`), binary spec (`spec/FORMAT.md`), `KolVM` v0.1 & Phase 0 proof-of-life (`EXP-000`).
* **Experimental / In Progress:** Phase 1 (Structural Channel Lifter, Deterministic Microscope, Classical Non-AI Solvers, 4-Tier Benchmark Suite) and Phase 2 (`KolLang` compiler + Iterative LLM Detective Loop).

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

## Quickstart (Phase 0 — Rust Core)

```bash
# Run all deterministic VM, residual codec, round-trip, and security/zip-bomb tests
cargo test

# Run Phase 0 proof-of-life benchmark and emit JSON evidence
cargo run --release -p kol-cli -- selftest
```
