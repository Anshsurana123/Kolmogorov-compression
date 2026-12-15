# Contamination-Aware 4-Tier Benchmark Protocol (`BENCHMARK_PROTOCOL.md`)

> **Core Scientific Rule:** Never test only on memorized public constants (like $\pi$ or `enwik9`). Every benchmark run must separate pretraining-memorizable constants from freshly seeded unseen laws, real-world telemetry, and incompressible negative controls.

---

## 1. The Four Dataset Tiers

| Tier | Name | Dataset Composition | Scientific Role |
| :--- | :--- | :--- | :--- |
| **Tier 1** | Known Mathematical Sanity Checks | First $10^5$–$10^6$ digits of $\pi$, $e$, primes, Fibonacci | Classic baseline sanity checks (**explicitly labeled memorization-susceptible**). |
| **Tier 2** | **Unseen Procedural Laws + Noise** | Locally generated with fresh random seeds/coefficients (never published): (a) multi-harmonic waves + Gaussian noise, (b) polynomials + 2–5% sparse spike corruptions, (c) custom LCG/LFSR streams, (d) multi-channel sensor frames with derived algebraic columns (`Power = V*I/1000 + noise`). | **Primary proof of genuine algorithmic discovery** without LLM pretraining memorization. |
| **Tier 3** | **Real-World Hero Domain: Scientific / IoT Telemetry + Standard Corpora** | Public IoT/weather/ECG sensor CSVs & binary frames containing periodic physical laws + derived columns (e.g., DewPoint, Power, Vector Magnitude), PLUS standard Canterbury/Silesia slices for honest general-purpose comparisons. | Tests real-world utility, structural channel lifting, and residual noise tolerance (ADR-003). |
| **Tier 4** | Adversarial & Negative Controls | Cryptographic RNG (`urandom`), pre-compressed `.zst`/`.jpg`, encrypted blobs, tiny `<256 B` files, and unstructured English prose. | Verifies Pigeonhole Principle compliance, Early-Exit Gate cost (\$0), bounded fallback overhead (+52 B max), and honest failure reporting. |

---

## 2. Five Mandatory Reporting Axes

Every experiment (`EXP-XXX`) logged in `EXPERIMENTS.md` and `evidence/runs/` MUST report:
1. **Bit-Budget Breakdown:** `raw_bytes`, `total_kol_bytes` (`header + schema + bytecode + residual`), ratio vs. `gzip -9`, `bzip2 -9`, `xz -9`, `brotli -11`, `zstd -19`, and **Ours (Classical Non-AI Baseline)**, alongside dual fixed decompressor constants $C_{\text{wasm\_minimal}}$ and $C_{\text{wasm\_full}}$.
2. **Asymmetry Profile:** Compression time (ms/s), LLM calls & USD API cost (if any), vs. **Zero-AI Decompression time (ms), throughput (MB/s), and peak RAM (MB)**.
3. **100% Bit-Exact Verification:** `SHA-256(original) == SHA-256(decompressed)` pass/fail (any failure halts the run and logs a bug).
4. **Environment & Seed Reproducibility:** Git commit SHA, `evidence/env.txt` fingerprint, exact random seeds, and exact prompt version / LLM model snapshot ID.
5. **Component Attribution & Specialized Domain Codecs (`EXP-009` Rule):** Every multi-layer benchmark MUST report:
   * **Layer-2 Zero-Program Control (`HALT` + Lift + Residual Codecs ONLY):** Separates bytes saved by format lifting + classical DSP (`Delta`/`LPC-AR` + ZigZag + rANS) from marginal bytes saved by `KolVM` program synthesis (`vm_program_savings_bytes` and `vm_program_share_pct`).
   * **Specialized Lossless Domain Baselines:** Compare lifted numeric/signal channels against real **`FLAC -12`**, **`WavPack -3`** (integer signals), **`ALP`** (IEEE-754 floats), **`ZigZag + Zstd`** (isolating ZigZag + rANS vs. byte-shuffle + Zstd), and—as standard external evaluation references in Phase 2/3 (`v0.5+`)—**`Pcodec` (`pco`)**, **`ZPAQ`**, **`Sprintz`**, **`Chimp128`**, **`Elf`**, and multi-domain time-series suites (**`TSCom-Bench`** ICLR '26 & **`Matt et al.`** ETH Zürich '25). Never claim victory over blind byte-stream codecs (`zstd -19`, `xz -9`) without showing the narrowed margin against domain-specialized codecs!
