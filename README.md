# The Kolmogorov File Compressor

> **Stop storing data as raw bytes—store it as the tiny deterministic recipe that creates the data, plus compressed residuals for real-world noise.**

An asymmetric lossless compression research project grounded in **Two-Part Minimum Description Length (MDL)** and **Resource-Bounded Kolmogorov Complexity**:
* **Compress Once (AI + Classical Symbolic Search):** Analyze file structure, synthesize compact *approximate* generative programs (including cross-channel causal laws), polish constants via L1/RANSAC, and encode exact residuals.
* **Decompress Anywhere With Zero AI:** Every `.kol` archive unpacks bit-for-bit (`SHA-256` verified) inside a tiny, memory-safe, fuel-metered `#![no_std]` Rust virtual machine (`KolVM`) with deterministic integer + `I32F32` fixed-point + CORDIC math.

---

## Project Status
* **Current Phase:** Phase 4 Complete (`EXP-004`/`004b`/`EXP-005` + 52.04 KB WebAssembly Core + Live "Kolmogorov X-Ray" Browser Demo, commit `45cbb1e`) → Ready for Phase 5 (LaTeX Paper Export & ≤2-Min Demo Video).
* **Completed:** Prior art deep research (`LITERATURE.md`), architecture blueprint (`PROPOSED_SOLUTION.md`), ADRs (`DECISIONS.md`), `.kol` v1 spec (`spec/FORMAT.md`), `#![no_std]` Rust `KolVM` v0.1 + `LIFT_CSV_SCHEMA` (`EXP-000`), Automated Zero-AI Pipeline + Ablations A–D (`EXP-001`–`EXP-003`), Live Gemini 3.5 Flash Lite Detective Benchmarks (`EXP-004`/`004b`), 100k-input adversarial security fuzzer (`EXP-005`), **52.04 KB `kol_wasm.wasm`**, Node x86-vs-Wasm bit-exact parity proof, and live **Kolmogorov X-Ray** zero-server browser app (`web/`).
* **Next (Phase 5):** Export `paper.md` (`v0.5`) to a 4-page 2-column LaTeX PDF (`paper/main.tex`) and record the ≤2-minute unedited admissions/portfolio demo video.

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
| `failed.md` | **Exhaustive Red-Team Audit:** 3rd-party benchmark failures (`EXP-007`), security panic PoCs (`EXP-006`), bugs & limitations |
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
uv run python benchmarks/run_exp004_llm.py --provider gemini --model gemini-3.5-flash-lite

# 6. Run 100,000-input adversarial security fuzzer (EXP-005) & x86-vs-Wasm bit-exact parity check
cargo run --release -p kol-cli -- fuzz 100000 --out evidence/runs/EXP-005_security_fuzz.json
cargo build --release -p kol-wasm --target wasm32-unknown-unknown
node web/verify_wasm_parity.mjs

# 7. Launch the zero-server "Kolmogorov X-Ray" WebAssembly browser demo (52.04 KB .wasm!)
uv run python -m http.server 8765 --directory web
# Open http://127.0.0.1:8765/ in your browser!
```
