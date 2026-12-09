# The Kolmogorov File Compressor

> **Stop storing data as raw bytes—store it as the tiny deterministic recipe that creates the data, plus compressed residuals for real-world noise.**

An asymmetric lossless compression research project grounded in **Two-Part Minimum Description Length (MDL)** and **Resource-Bounded Kolmogorov Complexity**:
* **Compress Once (Classical Symbolic Search + Optional AI Detective):** Automatically lift binary frames, 12-bit ECG streams, IEEE-754 floats, CSVs, and fixed-width scientific tables into typed channels; discover compact *approximate* generative programs (polynomials, multi-harmonics, chirps, damped waves, regime switches, 32/64-bit recurrences, and topologically reordered cross-channel causal laws); and encode exact residuals with predictive AR/delta/Zstd codecs.
* **Decompress Anywhere With Zero AI:** Every `.kol` (v1 & v2) archive unpacks bit-for-bit (`SHA-256` verified) inside a tiny, memory-safe, zero-`unsafe`, fuel-metered `#![no_std]` Rust virtual machine (`KolVM` v0.2) with deterministic integer + `I32F32` fixed-point LUT/CORDIC math.

---

## Project Status (v0.2 — Red-Team Remediated & Real-World Validated)

* **Current Milestone:** **v0.2 Complete (`EXP-008`, `EXP-005b`)** — Every security panic (`BUG-SEC-01`–`03`), code/compiler/polisher bug (`BUG-CODE-01`–`14`), and third-party real-world failure exposed in our red-team audit (`failed.md`, `EXP-006`, `EXP-007`) has been resolved and verified.
* **Dual Transparent Decompressor Footprint:**
  * **$C_{\text{wasm\_minimal}} = 81{,}517\text{ B}$ (`79.61 KiB`, `web/kol_wasm.wasm`):** Pure `#![no_std]`, zero-Zstd, zero-`unsafe` WebAssembly universal decompressor (41-op `KolVM` v0.2, `GeneralTable`, `FramedBinary`, 7 pure residual decoders, live bytecode disassembler, `SHA-256`).
  * **$C_{\text{wasm\_full}} = 145{,}090\text{ B}$ (`141.69 KiB`, `web/kol_wasm_full.wasm`):** Adds pure-Rust `#![no_std]` `ruzstd` for `ModDeltaZstd` and `ZstdFallback` (`zstd-19 + 52 B` ceiling on prose/generic binaries).
* **Verified Headline Results (`EXP-008`, `EXP-005b`, `wasm_parity_report.json`):**
  * **Genuine Third-Party Public Data (`Tier3_RealWorldThirdParty`, 3.30 MiB across Open-Meteo ERA5 Boston Weather, PhysioNet MIT-BIH Record 100 ECG, NOAA Buoy 41009, USGS 7-Day Earthquakes):** Flipped `EXP-007`'s 0/4 losses into **4/4 WINS over `zstd -19`, `xz -9`, and `brotli -11`** (`1.23×–2.86×` vs `zstd-19` under `$C_{\text{full}}$`; **3/4** even under pure `$C_{\text{minimal}}$`) at **16.4–19.7 MB/s** decode; **4/4 WINS (`1.28×–1.65×`)** over `Col-Delta-1/2+Shuf+zstd`, `LPC4+Shuf+zstd`, and `Apache Parquet v2` on quantized columnar views **even under pure `$C_{\text{minimal}}$`**.
  * **Frozen 12-File 4-Tier Corpus:** **9/9 structured files beat every baseline** (including `Col-Delta`, `LPC4`, `Parquet v2`) even under `$C_{\text{minimal}}$` (`1.02×–483.01×` vs best baseline; `1.05×–781.34×` vs `zstd-19`), with Canterbury `alice29.txt` bounded at `zstd-19 + 52 B` under `$C_{\text{full}}$`.
  * **10 MB Scale & Fair Decode:** Compresses 10 MB 5-ch weather telemetry to `835,111 B` (**3.60× smaller than `zstd -19`**) using pure `$C_{\text{minimal}}$`, decoding at **19.98 MB/s** in-memory with `SHA-256` (vs `137.4 MB/s` for `zstd -19` + `SHA-256`).
  * **Security & Parity:** **19/19 Rust tests** (`std` & `--no-default-features`), **23/23 Python `pytest` tests** (including clean-room `spec/FORMAT.md` decoder), **200,000 native fuzz inputs** (845.2 ms, 0 panics) + **10,000 Wasm32 fuzz inputs** (0 traps), and **8/8 x86-vs-Wasm `SHA-256` parity + 5/5 attack PoCs trapped**.
* **License & CI:** MIT License (`LICENSE`) with cross-platform GitHub Actions CI (`.github/workflows/ci.yml` across Ubuntu, macOS, Windows).

---

## Research & Engineering Documentation Map

| File | Purpose |
| :--- | :--- |
| `paper.md` | **Living Research Paper (`v0.6`, `EVIDENCE-LOCKED`)** + Multi-Session AI Continuation Guide |
| `LITERATURE.md` | Prior art survey through late 2026, failure modes, theoretical limits & BibTeX |
| `PROPOSED_SOLUTION.md` | Full out-of-the-box system blueprint & 12-week roadmap |
| `DECISIONS.md` | Architecture Decision Records (ADRs 001–004 & engineering trade-offs) |
| `DEVLOG.md` | Chronological lab notebook (iterations, bugs, failed assumptions, v0.2 remediation) |
| `EXPERIMENTS.md` | Structured experiment & ablation registry (`EXP-000` through `EXP-008`) |
| `THEORY.md` | Two-part MDL bit accounting, dual $C_{\text{minimal}}/C_{\text{full}}$, 41-opcode registry & $Kt$ wall |
| `THREAT_MODEL.md` | Sandbox security invariants, red-team `BUG-SEC-01..03` fixes, 200k native + 10k Wasm32 fuzzing |
| `BENCHMARK_PROTOCOL.md` | 4-tier contamination-aware evaluation corpus + genuine third-party datasets |
| `AI_DEV_AUDIT.md` | Explicit audit trail of AI collaboration during development |
| `CLAIMS_MATRIX.md` | 1-to-1 mapping from every headline claim to immutable evidence in `evidence/runs/` |
| `failed.md` | **Immutable Pre-v0.2 Red-Team Audit:** Historical `EXP-006`/`EXP-007` failures & PoCs (resolved in `EXP-008`) |
| `spec/FORMAT.md` | Exact byte-level `.kol` v1 & v2 binary archive specification (clean-room verified) |
| `future.md` | Phased synthesis roadmap & post-v1.0 research extensions |

---

## Quickstart (Rust Core, Python Pipeline, Benchmarks & Wasm X-Ray)

```bash
# 1. Build release Rust zero-AI decompressor & verify all 19 VM + security tests (std & no_std)
cargo test --workspace
cargo test -p kol-core --no-default-features
cargo build --release -p kol-cli

# 2. Sync Python env & run all 23 pytest suites (security, lifters, non-stationary, clean-room spec decoder)
uv sync
uv run pytest -v

# 3. Reproduce EXP-008 (frozen 12-file corpus + 4 genuine 3rd-party datasets + 28 red-team scenarios + 5-seed + 10 MB)
uv run python benchmarks/run_exp008_v2_comprehensive.py

# 4. Run 200,000-input native fuzzer (EXP-005b) & build both WebAssembly decompressors
cargo run --release -p kol-cli -- fuzz 200000 --out evidence/runs/EXP-005b_security_fuzz_v2.json
cargo build --release -p kol-wasm --target wasm32-unknown-unknown
cargo build --release -p kol-wasm --target wasm32-unknown-unknown --features zstd-codec
cp target/wasm32-unknown-unknown/release/kol_wasm.wasm web/kol_wasm_full.wasm  # (copy minimal before full)

# 5. Verify 8/8 x86-vs-Wasm SHA-256 parity + 5/5 attack traps + 10,000-input Wasm32 fuzzer
node web/verify_wasm_parity.mjs
node web/fuzz_wasm.mjs 10000

# 6. Launch the zero-server "Kolmogorov X-Ray" WebAssembly browser demo (79.61 KiB minimal / 141.69 KiB full)
uv run python -m http.server 8765 --directory web
# Open http://127.0.0.1:8765/ in your browser!
```
