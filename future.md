# Future Directions & Synthesis Approaches

This document tracks the candidate "AI Detective" paradigms for **The Kolmogorov File Compressor**, why we sequence them in phases, and what future extensions will strengthen the research paper and ablations.

---

## Core Design Principle
Regardless of which synthesis approach discovers the recipe at compression time, **decompression always remains 100% zero-AI, deterministic, and sandboxed**:

$$L_{\text{total}}(x) = L(\text{header}) + L(\text{compressed program } p) + L(\text{compressed residual } r \mid p)$$

---

## Phased Synthesis Approaches

### Approach 1 — Classical & Symbolic Search (Non-AI Baseline) `[Phase 1: Build First]`
* **Mechanism:** Deterministic, zero-LLM pattern detectors and program search over our restricted VM/DSL (e.g., polynomial/linear regression, FFT dominant-frequency extraction, linear recurrence & LFSR solvers, delta/stride predictors, lightweight evolutionary/genetic programming).
* **Why it matters:**
  * Serves as a fast, zero-cost baseline and fallback before invoking any LLM.
  * Essential for the paper's **ablation study**—isolates exactly where an LLM adds compression gain versus where cheap classical math already suffices.
* **Limitations:** Struggles with compositional, branching, or hybrid structural rules that require high-level algorithmic insight rather than curve fitting.

### Approach 2 — Pretrained LLM + Iterative MDL Feedback Loop `[Phase 1: Core Research Engine]`
* **Mechanism:** Wrap an existing pretrained coding LLM (via API or local open-weights models such as Qwen-Coder / DeepSeek-Coder) in a closed-loop synthesis engine:
  1. Extract compact statistical diagnostics from the input file (prefix/slice samples, byte histograms, byte-diff distributions, autocorrelation, FFT peaks, entropy estimates).
  2. Prompt the LLM to emit candidate generator programs in our deterministic VM/DSL.
  3. Execute each candidate inside the fuel-capped sandbox and compute exact two-part MDL cost $L(p) + L(r \mid p)$.
  4. Feed structured diagnostics of the largest residual errors back to the LLM to iteratively refine the program (or abort to standard `zstd` fallback if no net savings occur).
* **Why it matters:**
  * Avoids wasting 2–3 months pretraining a model from scratch, focusing effort on the novel architecture, deterministic VM, MDL math, and rigorous benchmarks against `zstd -19` and neural compressors like DeepMind's *Language Modeling Is Compression*.
  * Directly evaluates whether general code-generating models can perform **amortized asymmetric compression** (expensive compress once, millisecond CPU-only zero-AI decompress forever).
* **Limitations:** API latency/cost (or local GPU requirements) at compression time; risk of memorization on classic datasets (mitigated via our Tier-2 unseen procedural benchmark).

### Approach 3 — Fine-Tuned Small Specialist Synthesizer (LoRA) `[Phase 2: Stretch Goal]`
* **Mechanism:** Generate a synthetic training dataset of `(file statistical summary → verified minimal DSL program)` pairs using our Tier-2 procedural benchmark generator and verified successful synthesis traces. Fine-tune a compact open-weights coding model (e.g., 1.5B–7B parameters via LoRA on Colab/Kaggle/local GPU) specifically to target our VM's DSL.
* **Why it matters:**
  * Enables a three-way paper comparison: **Non-AI Symbolic Baseline** vs. **Prompted General Frontier LLM** vs. **Small Local Fine-Tuned Specialist**.
  * Eliminates ongoing API costs and proves the synthesizer can run locally while dramatically improving syntax validity and DSL efficiency.
* **Prerequisites:** Only start after the VM, archive format, benchmark suite, and Approaches 1 & 2 are complete and verified end-to-end.

---

## Alternative / Related Paradigm (For Literature Comparison & Potential Baseline)

### Implicit Neural Representations (INR) / Per-File Tiny Neural Overfitting
* **Mechanism:** Train a tiny neural network (e.g., SIREN or small MLP) per file to memorize/approximate the data, quantize its weights, and store `weights + compressed residual` as the archive.
* **Comparison to Our Symbolic Program Approach:**
  * **Where INR shines:** Smooth, continuous signals (images, audio, 3D fields).
  * **Where Synthesized Bytecode/Programs shine:** Algorithmic, discrete, discontinuous, and structured data (mathematical constants, recurrences, PRNG/LFSR streams, structured telemetry/logs) where a 30-byte loop beats a 5 KB neural network by orders of magnitude—and remains human-inspectable.
* **Future Work Idea:** Include a small INR baseline in the evaluation (or Related Work) to clearly map which data regimes favor symbolic program synthesis vs. neural weight overfitting.

---

## Additional Future Research Extensions (Post-v1.0)
* **Hybrid Chunking / Multi-Law Archives:** Partition heterogeneous files into segments where each segment gets its own tiny recipe (or raw/`zstd` fallback) instead of forcing one global law across the whole file.
* **Library Learning (DreamCoder-Style Opcode Discovery):** Analyze common sub-programs discovered across a corpus to design an empirically optimal v2 VM instruction set—carefully documenting the resulting change to the fixed interpreter size $C$.
* **Browser-Based Zero-Install Decompressor (Rust → WebAssembly):** Compile the deterministic Rust VM to Wasm so reviewers and users can drop any `.kol` archive into a webpage and verify bit-exact decompression live in-browser.
* **Entropy Coding Upgrades for Residuals:** Benchmark `zstd` residuals against custom arithmetic coding / rANS tuned specifically to sparse or Laplace-distributed prediction errors.
