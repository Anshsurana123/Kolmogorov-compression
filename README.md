# The Kolmogorov File Compressor

> **Stop storing data as raw bytes—store it as the tiny deterministic recipe that creates the data, plus compressed residuals for real-world noise.**

An asymmetric lossless compression research project grounded in **Two-Part Minimum Description Length (MDL)** and **Resource-Bounded Kolmogorov Complexity**:
* **Compress Once (AI + Classical Symbolic Search):** Analyze file structure, synthesize compact *approximate* generative programs (including cross-channel causal laws), polish constants via L1/RANSAC, and encode exact residuals.
* **Decompress Anywhere With Zero AI:** Every `.kol` archive unpacks bit-for-bit (`SHA-256` verified) inside a tiny, memory-safe, fuel-metered `#![no_std]` Rust virtual machine (`KolVM`) with deterministic integer + `I32F32` fixed-point + CORDIC math.

---

## Project Status
* **Current Phase:** Phase 2 Infrastructure Complete (`EXP-003`, commit `14c113a`) → Ready for Live LLM Runs (`EXP-004`) & Phase 4 (Fuzzing + WebAssembly X-Ray Demo).
* **Completed:** Prior art deep research (`LITERATURE.md`), architecture blueprint (`PROPOSED_SOLUTION.md`), ADRs (`DECISIONS.md`), `.kol` v1 spec (`spec/FORMAT.md`), `#![no_std]` Rust `KolVM` v0.1 + `LIFT_CSV_SCHEMA` (`EXP-000`), Automated Zero-AI Pipeline + Ablations A/B/C (`EXP-001`/`EXP-002`), and Phase 2 `KolLang` compiler + L1 polisher + disassembler + pluggable Cloud/Local LLM Detective loop + Seeded Challenge CLI + Ablation D (`EXP-003`).
* **Experimental / Next:** Live `EXP-004` LLM synthesis run (supply `GEMINI_API_KEY` / `OPENAI_API_KEY` / `ANTHROPIC_API_KEY` or local `ollama`), Phase 4 randomized fuzzing + Linux/Wasm cross-platform determinism check, and WebAssembly "Kolmogorov X-Ray" browser demo.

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

# 3. Sync Python env, run full test suite (9 tests), and reproduce EXP-003 (CSV lift + Ablation D + KolLang)
uv sync
uv run pytest -v
uv run python benchmarks/run_exp003_phase2.py
uv run python benchmarks/plot_exp003.py

# 4. Run live Seeded Proof-of-Discovery Challenge with ANY random seed!
uv run python benchmarks/challenge.py --seed 424242 --csv

# 5. Run live Phase 2 Iterative LLM Detective benchmark (EXP-004 — requires API key or Ollama)
#    Set GEMINI_API_KEY, OPENAI_API_KEY, ANTHROPIC_API_KEY, or run local `ollama`:
uv run python benchmarks/run_exp004_llm.py --provider gemini --model gemini-2.5-flash
```
