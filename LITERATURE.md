# Prior Art, Failure Modes, and Theoretical Limits (`LITERATURE.md`)

> **Purpose:** Comprehensive deep-research map of what has already been built in algorithmic, neural, program-synthesis, and predictive-residual lossless compression (through late 2026), where existing systems fail, what theoretical/security walls constrain the problem, and the exact defensible research gap targeted by **The Kolmogorov File Compressor**.
>
> **Status:** Initial deep research complete (2026-12-09). Update this file whenever new baselines are benchmarked or new papers are added to `paper.md`.

---

## 1. Executive Summary: The Landscape & The Exact Research Gap

Attempts to push lossless data compression beyond dictionary copy-paste (`gzip`, `zstd`, `lzma`) have split into **four disconnected islands**, each blocked by a severe wall:

1. **Context-Mixing & Neural Arithmetic Coding** (*cmix*, *NNCP*, *Delétang et al. ICLR 2024*, *LLMZip*, *FineZip*, *ts_zip*):
   * **Strength:** State-of-the-art compression ratios on natural text and cross-modal corpora.
   * **Fatal Failure Point:** **Symmetric decompression cost** + **floating-point fragility**. Anyone decompressing a file needs the exact same giant model (up to 70B parameters / 10–32 GB RAM / high-end GPU) and bit-identical floating-point execution, or arithmetic decoding desynchronizes and corrupts the file. Furthermore, on small-to-medium files, the model weights themselves dwarf the compressed payload.
2. **Exact Code-Generation Compression** (*The KoLMogorov Test / SeqCoder*, Yoran et al., arXiv:2503.13992, 2025):
   * **Strength:** Directly uses LLMs to write tiny self-contained programs, achieving zero-AI decompression on clean synthetic rules.
   * **Fatal Failure Point:** **The Exact-Match Cliff.** Because it demands 100% exact program reproduction with *no residual error channel*, flagship models (GPT-4o, Llama-3.1-405B) and even fine-tuned `SeqCoder-8B` collapse on noisy real-world data (88%–99% of audio-MFCC test cases fail within the first 16 characters).
3. **Domain-Specific Programmatic / Graph / Predictive-Residual Codecs** (*Brevis* arXiv:2608.02162, *Meta OpenZL*, *ALP*, *FLAC*, *PNG*):
   * **Strength:** Fast, deterministic, safe, zero-AI decompression using structured pipelines or model-plus-residual encoding.
   * **Fatal Failure Point:** **Fixed predictor families or narrow domains.** *Brevis* targets neural network tensors via bounded A* over reversible tensor ops; *OpenZL* relies on human-authored layout schemas (SDDL) and fixed codec graphs; *ALP*/*FLAC* hardcode numerical predictors. None can autonomously discover an arbitrary hidden mathematical or algorithmic law from opaque files.
4. **Overfitted Per-File Neural Codecs & Symbolic Regression** (*COIN*, *COOL-CHIC*, *PySR*, *LLM-SR*):
   * **Strength:** Per-file adaptation with lightweight decoding (*COOL-CHIC* uses ~1,000–2,000 MACs/pixel) or closed-form equation discovery (*PySR*, *LLM-SR*).
   * **Fatal Failure Point:** **Lossy only.** Weight quantization noise and MLP spectral bias prevent bit-exact lossless recovery in INRs; symbolic regression stops at curve fitting without binary packaging, residual entropy coding, or a deterministic sandboxed VM.

### The Defensible Research Gap We Target
**The Kolmogorov File Compressor** bridges these islands via **Two-Part MDL Program Synthesis with Sandboxed Zero-AI Decompression**:
$$L_{\text{total}}(x) = L(\text{header}) + L(\text{compressed program } p) + L(\text{compressed residual } r \mid p)$$
* **Eliminates *Delétang et al. / FineZip*'s decompression wall:** AI/search runs *only* at compression time; decompression runs in milliseconds on any CPU (or WebAssembly in a browser) with zero AI and a tiny fixed VM interpreter $C$.
* **Eliminates *The KoLMogorov Test*'s exact-match cliff:** Synthesized programs only need to capture the *dominant* structure (e.g., 80%–99% accuracy); an entropy-coded residual channel absorbs noise and exceptions for **100% bit-exact lossless reconstruction**.
* **Addresses *FORCEDENTRY / Zip Bomb* security risks by design:** Programs execute inside a memory-safe, zero-syscall, fuel-metered, strictly deterministic VM with automatic fallback to `zstd`/raw storage whenever $L(p) + L(r \mid p)$ fails to beat standard baselines.

---

## 2. Prior Art Taxonomy & Comparative Matrix

| System / Paper | Category | Core Mechanism | Zero-AI Fast Decompress? | Lossless Bit-Exact? | Handles Noisy Real-World Data? | Discovers Arbitrary Math/Algo Laws? | Primary Failure Point / Limit |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`zstd -19` / `xz` / `Brotli`** | Classical dictionary & entropy | LZ77/LZMA + FSE/range coding | Yes (100+ MB/s) | Yes | Yes | **No** | Blind to generative rules ($\pi$, PRNGs, recurrences, signals). |
| **`cmix` / `fx2-cmix-T`** (Knoll; Ivanov, 2026) | Context mixing (Hutter Prize) | Thousands of bit-level models + neural mixer (~100.4 MB on 1 GB `enwik9`) | **No** (hours, 10–32 GB RAM) | Yes | Yes | Limited (statistical) | Symmetric multi-hour CPU & ~10+ GB RAM cost just to unzip. |
| **LMiC** (Delétang et al., ICLR 2024) | Pretrained LLM + arithmetic coding | Chinchilla 70B next-token probs → arithmetic coder | **No** (70B GPU required) | Yes | Yes | Implicitly (via weights) | Model weights dwarf small files; slow; context-window cap; pretraining overlap. |
| **`LLMZip`** (Valmeekam et al., 2023) & **`FineZip`** (Mittu et al., 2024) | Off-the-shelf / LoRA LLM + arithmetic coding | LLaMA token rank / dynamic context + LoRA online memorization | **No** (GPU required) | Yes | Yes | Implicitly | Extreme latency (`LLMZip`: ~9.5 days/10 MB; `FineZip`: ~4 hrs/10 MB); FP non-determinism risk. |
| **`NNCP` / `ts_zip`** (Bellard) | Online neural / LLM arithmetic coding | Custom online Transformer/LSTM (`NNCP`) or GPU LLM (`ts_zip`, ~1 MB/s on RTX 4090) | **No** (GPU/heavy CPU) | Yes | Yes | Limited | Requires heavy compute and exact hardware/software determinism to decode. |
| **KoLMogorov Test / `SeqCoder`** (Yoran et al., 2025) | Exact LLM code synthesis | LLM emits shortest program reproducing exact target sequence | **Yes** | Only when exact (often fails) | **No** (collapses) | Yes (on synthetic) | **No residual channel:** 88%–99% early-prefix failure on noisy real-world sequences (audio MFCCs, text). |
| **`Brevis`** (Shi et al., 2026) | Program synthesis for ML tensors | Typed reversible-op DSL + learned prior + bounded A* search | **Yes** (multi-GB/s) | Yes | Tensors only | No (tensor layouts only) | Restricted to ML model checkpoints; A* search time explodes with higher expansion budgets. |
| **Meta `OpenZL`** (2025) | Format-aware codec DAG | Self-describing DAG of typed codecs + universal decoder + SDDL schemas | **Yes** | Yes | Structured formats | No (fixed codec ops) | Requires human-specified layout schemas (SDDL); does not synthesize new mathematical laws. |
| **`ALP`** (Afroozeh et al., SIGMOD 2024) / **FLAC** / **WavPack** | Predictive + residual codecs | Fixed numerical/audio predictors (PseudoDecimals / LPC / LMS) + Rice/rANS/exception coding | **Yes** (SIMD / fast CPU) | Yes | Domain-specific | **No** | Predictor family is hardcoded per modality (floats/audio); zero cross-channel algebraic synthesis. |
| **`COIN`** (Dupont et al., 2021) / **`COOL-CHIC`** (Ladune et al., 2023–25) | Overfitted per-file neural codec (INR) | Per-file tiny MLP (+ latent grid in COOL-CHIC) trained via SGD | Tiny neural decode (~1–2k MACs/px) | **No** (lossy) | Images / video | Smooth fields only | Quantization noise + spectral bias block lossless bit-exact discrete recovery; slow per-file SGD encode. |
| **`Sequitur` / `Re-Pair`** (1997 / 2000) | Grammar compression | Infers context-free grammar (straight-line program) of repeated digrams | **Yes** | Yes | Yes | **No** | Captures concatenation copy-paste only; zero arithmetic/control-flow expressiveness. |
| **`PySR`** (Cranmer, 2023) / **`LLM-SR`** (Shojaee et al., 2024) | Symbolic regression | Evolutionary search or LLM equation skeletons + BFGS constant fitting | N/A (equation only) | **No** (lossy fit) | Noisy scientific tables | Yes (equations) | No binary archive spec, no lossless residual patching, no sandboxed VM; combinatorial/token limits. |
| **BDM / CTM** (Zenil et al.) | AIT complexity estimator | Precomputed small-TM output frequency tables + block decomposition | N/A (estimator) | N/A | N/A | Small blocks only | Estimates $K(x)$ for small grids/strings; cannot act as a general MB-scale lossless file compressor. |
| **Ours: The Kolmogorov File Compressor** | **Three-layer MDL: Lifting + Classical DSP + Sandboxed VM Synthesis** | **Auto-inferred schema lift + FLAC-style Delta/LPC+rANS + classical symbolic/causal solvers + optional MDL-guarded LLM (`KolLang` → `KolVM`) + fallback** | **Yes** (CPU/Wasm, 7–116 MB/s) | **Yes** (100% SHA-256 verified) | **Yes (95–100% via Lift+DSP on stochastic signals; +4.8% causal VM on weather)** | **Restricted families + stochastic LLM trials (does NOT solve general $K(x)/Kt(x)$)** | General program discovery (prose, binaries, $\pi$) remains unsolved; narrow margin (`1.07×–1.19×`) vs. FLAC/WavPack on pure stochastic signals; ALP wins on decimal IEEE-754 floats. |

---

## 3. Deep Dive by Research Area & Documented Failure Points

### 3.1 Theoretical Foundations & Hard Mathematical Limits
Any credible Kolmogorov-inspired compression paper must explicitly respect four theorems from Algorithmic Information Theory (AIT) and Information Theory:

1. **Uncomputability of $K(x)$ (Kolmogorov 1965; Solomonoff 1964; Chaitin 1966; Li & Vitányi):**
   * No algorithm can compute $K(x)$ or guarantee finding the shortest program for an arbitrary string $x$ (reducible to the Halting Problem / Berry's Paradox).
   * **Implication for our paper:** We never claim to compute true $K(x)$. We compute a **strict upper bound** on **resource-bounded / time-bounded Kolmogorov complexity** ($K^t(x)$, closely related to Levin's complexity $Kt(x) = \min_p \{|p| + \log t(p)\}$) within a fixed deterministic virtual machine $U$.
2. **The Invariance Theorem & The Additive Constant $C$ ("The No-Oracle Trap"):**
   * $K_U(x) \le K_{U'}(x) + C_{U,U'}$ holds asymptotically, *but* for finite real-world files, $C$ (the size of the universal decompressor / VM) is everything!
   * **Failure Point in Amateur Work:** Smuggling file-specific knowledge into the decompressor (e.g., adding a `generate_pi()` opcode or shipping a 200 MB standard library) artificially shrinks the archive while cheating on total description length.
   * **Our Mitigation:** Keep the VM runtime $C$ tiny, fixed, general-purpose, and explicitly reported in every table (following the Hutter Prize discipline where $S_{\text{total}} = S_{\text{decompressor}} + S_{\text{archive}}$ is tracked transparently).
3. **The Pigeonhole Principle / Incompressibility Theorem:**
   * Out of $2^n$ binary strings of length $n$, at most $2^{n-k} - 1$ strings can be compressed by $k$ or more bits. Therefore, **at least $1 - 2^{-k}$ of all possible files cannot be compressed by even $k$ bits** by *any* lossless compressor—including an infinitely intelligent AI.
   * **Implication:** High-entropy files (encrypted blobs, cryptographic RNG, already-compressed media) *must* expand slightly under any universal format. Our archive header therefore includes a 1-bit/1-byte **passthrough / `zstd` fallback mode** so worst-case expansion is bounded by a tiny constant header (e.g., $\le 8\text{–}32$ bytes), never catastrophic blowup.
4. **Two-Part Minimum Description Length (MDL) Principle (Rissanen 1978; Grünwald 2007):**
   * Formalizes our exact optimization objective: pick hypothesis (program) $p$ minimizing $L(p) + L(x \mid p)$, where $L(x \mid p)$ is the encoded residual $r = x \ominus \text{VM}(p)$. Overfitting (writing a bloated program that memorizes noise) increases $L(p)$ faster than it reduces $L(r \mid p)$ and is automatically rejected by the MDL objective.

---

### 3.2 Neural & LLM Arithmetic Coding Compressors (The Symmetric Decompression Wall)
* **Delétang et al. (ICLR 2024, arXiv:2309.10668) — *"Language Modeling Is Compression"*:**
  * Demonstrated that foundation LLMs (Chinchilla 70B) paired with arithmetic coding act as strong general-purpose compressors—even outperforming PNG on ImageNet patches and FLAC on LibriSpeech audio via zero-shot in-context learning.
  * **Documented Failure Points:**
    1. **Adjusted Compression Rate Collapse:** When model weight storage is counted against compressed output, larger models *worsen* net compression on small-to-medium datasets because weight size dominates.
    2. **Context Window Ceiling:** Fixed context lengths (e.g., 2,048–4,096 tokens) block exploiting global long-range structure across megabytes.
    3. **Prohibitive Compute & Symmetric Decode:** Decompression requires running the exact same massive forward pass per token.
    4. **Pretraining Contamination:** Strong `enwik9` scores partially reflect overlap with web-scale pretraining corpora.
* **`LLMZip` (Valmeekam et al., 2023, arXiv:2306.04050) & `FineZip` (Mittu et al., 2024, arXiv:2409.17141):**
  * `LLMZip` used LLaMA token rank probabilities + arithmetic coding, achieving strong ratios but taking **~9.5 days to compress 10 MB** (LLaMA3-8B) due to sequential sliding-window autoregressive calls.
  * `FineZip` introduced LoRA-based online memorization + dynamic batched context sizing, yielding a **~54× speedup**—yet 10 MB still takes **~4 hours** and still requires a GPU + LLM weights for decompression.
* **`NNCP` & `ts_zip` (Fabrice Bellard) and `cmix` / Hutter Prize (`fx2-cmix-T`, July 2026):**
  * `ts_zip` achieves ~1 MB/s text compression *only* on flagship GPUs (e.g., RTX 4090) and requires the LLM to decompress.
  * Hutter Prize leaders (`starlit` 115.3 MB in 2021 → `fx2-cmix` 110.8 MB in 2024 → `fx2-cmix-T` 100.4 MB in July 2026, ~0.80 bpc on 1 GB `enwik9`) rely on symmetric context mixing under strict `<10 GB` RAM and single-core multi-dozen-hour runtime limits—meaning unpacking takes hours and gigabytes of RAM.
* **The GPU/Floating-Point Non-Determinism Catastrophe:**
  * Arithmetic coding requires bit-identical probability distributions $P(x_t \mid x_{<t})$ during both compression and decompression. Across different GPU architectures, CUDA/driver versions, Tensor Core reductions, or fast-math flags, tiny 1-ULP floating-point shifts cause the arithmetic decoder's interval to diverge, **corrupting every subsequent byte of the file**.

---

### 3.3 Exact Program-Synthesis Compression & Why *The KoLMogorov Test* Fails on Real Data
* **Yoran et al. (March 2025, arXiv:2503.13992) — *"The KoLMogorov Test: Compression by Code Generation"*:**
  * Authors: Ori Yoran, Kunhao Zheng, Fabian Gloeckle, Jonas Gehring, Gabriel Synnaeve, Taco Cohen.
  * Evaluated GPT-4o, Llama-3.1-405B, and fine-tuned **SeqCoder-8B** on generating the shortest program that *identically* reproduces raw sequences (synthetic programs, DNA, text, audio MFCCs).
  * **Crucial Documented Failure Points:**
    1. **Near-Zero Real-World Accuracy:** Flagship models struggle severely on non-synthetic data.
    2. **Early-Prefix Breakdown:** On audio-MFCC sequences, **88%–99% of generated programs introduce an error within the very first 16 characters**—causing total failure under exact-match evaluation.
    3. **Chunking & Indexing Bugs:** When LLMs attempt to factor sequences into loops/chunks, off-by-one and boundary-merging errors break exact reconstruction.
    4. **Synthetic-to-Real Generalization Gap:** Even specialized `SeqCoder-8B` (which achieved ~0.38 compression rate on synthetic distributions, beating `gzip` and LMiC) failed to generalize to messy real-world sequences.
  * **Direct Takeaway for Our Paper:** Exact-only code generation has a **brittle 0/1 cliff**. Real-world data is almost always `Structured Law + Noise/Exceptions`. Adding a residual coding channel converts a binary pass/fail cliff into a **smooth, continuous MDL optimization surface** where even an 80%-accurate program yields immediate lossless bit savings!

---

### 3.4 Domain-Specific Program Synthesis, Graph Codecs, INRs & Symbolic Regression
* **`Brevis` — *"Lossless Tensor Compression as Program Synthesis"* (Shi et al., August 2026, arXiv:2608.02162):**
  * Synthesizes self-contained programs in a typed reversible-operator DSL via a checkpoint-specific learned production prior + bounded A* search; achieves ~34% storage reduction on 10 LLM/audio/image checkpoints with multi-GB/s decompression.
  * **Documented Limitations:** (1) Narrowly scoped to ML tensor checkpoints; (2) A* search time explodes exponentially if search expansion budgets increase (jumping from seconds to >1,000 s on large shards), forcing tight 1-expansion limits; (3) Performance degrades if layers deviate from the preliminary sample used to learn the prior.
* **Meta `OpenZL` (2025):**
  * Represents compression as a self-describing DAG of typed codecs decoded by a single universal decoder, using a declarative schema language (SDDL).
  * **Relation & Distinction:** Our Stage-1 lifters (`GeneralTable`, `FramedBinary`) occupy the **same format-aware typed-column lifting paradigm** as OpenZL and Apache Parquet (parsing CSV timestamps, fixed-width tables, and packed 12-bit binary records into typed columns before coding). Unlike OpenZL's human-authored SDDL schemas, our lifters auto-infer schemas and integrate an embedded 41-opcode sandboxed VM for cross-channel algebraic and algorithmic predictors—while openly acknowledging that lifting alone is classical format-aware compression, not general Kolmogorov discovery.
* **`ALP` (Afroozeh, Kuffó, Boncz, SIGMOD 2024) & Classical Predictive-Residual Codecs (`FLAC`, `WavPack`, `PNG`, `Gorilla`, `Chimp`):**
  * Prove the power of **Model + Exception/Residual** lossless design (`ALP` maps decimal-origin IEEE-754 floats to exact scaled integers via `(e, f)` + exception patches; `FLAC` and `WavPack` pair integer LPC/LMS predictors with Golomb-Rice/entropy residual coding).
  * **Relation & Distinction:** Our Layer-2 residual codecs (`DELTA_ZIGZAG_RANS`, `LPC_AR_ZIGZAG_RANS`) use the **same classical DSP math** as FLAC/WavPack (Q12 integer LPC + ZigZag + Order-0 rANS). As `EXP-009` demonstrates empirically, on pure stochastic real-world waveforms (ECG, buoy wind), this Layer-2 DSP engine accounts for 95%–100% of compression and yields only a modest `1.07×–1.19×` margin over real `FLAC -12`/`WavPack -3` (while `ALP` beats our float-sortable lifter on decimal-origin IEEE-754 floats). Our embedded `KolVM` layer adds decisive gains specifically when explicit algorithmic, harmonic, or cross-channel causal structure exists.
* **`COIN` (Dupont et al., 2021) & `COOL-CHIC` (Ladune et al., 2023–2025):**
  * Prove the viability of **asymmetric per-file overfitting** (expensive encode once, ultra-lightweight ~1,000–2,000 MACs/pixel decode).
  * **Limitation:** Fundamentally lossy due to MLP spectral bias and weight quantization errors; trying to push MSE to exact zero for lossless discrete bytes inflates weight bitrates beyond uncompressed size.
* **`DreamCoder` (Ellis et al., PLDI 2021), `Stitch` (Bowers et al., POPL 2023), `Sequitur` (1997), `Re-Pair` (2000):**
  * `DreamCoder`/`Stitch` solve library learning (compressing *programs*, not arbitrary binary files); `Sequitur`/`Re-Pair` build hierarchical string grammars (concatenation only, blind to arithmetic/mathematical structure).
* **`PySR` (Cranmer, 2023) & `LLM-SR` (Shojaee et al., 2024):**
  * Show that combining **LLM structural priors** with **fast numerical optimization** (or evolutionary search in `LLM-PySR`) dramatically beats blind genetic programming on equation discovery—an insight we directly adopt in our hybrid Phase 1 architecture!
  * **Limitations:** Designed for lossy scientific curve fitting, not bit-exact lossless file archiving; also highlight **recitation vs. genuine discovery** risk on textbook benchmarks, validating our Tier-2 unseen procedural benchmark requirement.

---

## 4. Systems, Security & Practical Engineering Failure Modes

If you embed executable recipes inside compressed files, systems reviewers will immediately check whether you solved these **four real-world failure modes**:

### 4.1 Code-in-Archive Exploits: The *FORCEDENTRY* Lesson (CVE-2021-30860)
* In 2021, Google Project Zero (Ian Beer & Samuel Groß) revealed that NSO Group's **FORCEDENTRY** zero-click iOS exploit weaponized **JBIG2**—an image *compression* format—by chaining ~70,000 logical bitmap refinement segments (`AND`/`OR`/`XOR`) to construct a **Turing-complete virtual CPU inside the image decoder**, escaping Apple's BlastDoor sandbox.
* **Design Mandate:** Never run raw Python `eval()`, native machine code, or unrestricted Turing-complete scripts during decompression! Our decompressor must execute a **tiny, memory-safe bytecode VM (or Wasm sandbox)** with:
  * Zero system calls, zero filesystem/network I/O, zero dynamic host pointers.
  * Strict **instruction/fuel metering** (hard step ceiling proportional to declared output size) to defeat infinite loops and algorithmic DoS.
  * Strict **memory & output-size caps** enforced before allocation.

### 4.2 Decompression Bombs (*A Better Zip Bomb*, Fifield, WOOT 2019)
* David Fifield demonstrated a **non-recursive 10 MB DEFLATE zip bomb expanding to 281 TB** by overlapping headers onto shared kernels. In a Kolmogorov compressor, a 20-byte `for` loop can trivially output terabytes!
* **Design Mandate:** Header must declare `original_size` upfront; the VM enforces hard `max_output_bytes` and `max_fuel_steps` limits passed by the caller, aborting cleanly before allocating or emitting runaway streams.

### 4.3 Cross-Platform Floating-Point Drift
* Standard `sin()`, `cos()`, `exp()`, `pow()`, and fused multiply-add (FMA) instructions can differ in the least-significant bit across x86-64 vs. ARM64, glibc vs. musl vs. MSVC `libm`, or compiler optimization levels.
* Because residual patching computes `original[i] = predicted[i] ^ residual[i]` (or `+ residual[i] mod 256`), **a single 1-bit drift anywhere in `predicted` silently corrupts the restored file**.
* **Design Mandate:** Base VM v1 on **exact wrapping integer / fixed-point arithmetic** (or deterministic software-emulated IEEE-754 / deterministic WebAssembly profile without host `libm` calls), backed by a mandatory **`SHA-256` integrity checksum** in the archive header checked on every decompression.

### 4.4 The Compression Economics & Memorization Traps
* **Search Cost vs. Storage Savings:** Spending \$0.10 and 60 seconds of LLM calls to save 4 KB on a throwaway file is useless. Our paper must explicitly position the **deployment regime** where asymmetric compression makes economic sense: *write-once, read-millions* (archival scientific datasets, firmware/telemetry distribution, edge/IoT payloads, procedural assets).
* **Memorization Confounding:** Benchmarks on $\pi$ or `enwik9` alone do not prove pattern discovery. We must explicitly separate **Tier 1 (Known Constants)** from **Tier 2 (Freshly Seeded Unseen Procedural Rules + Noise)**, **Tier 3 (Real-World Empirical Data)**, and **Tier 4 (Incompressible Negative Controls)**.

---

## 5. Starter Bibliography (BibTeX Seed for `paper.md` / LaTeX Export)

```bibtex
@article{kolmogorov1965three,
  title={Three approaches to the quantitative definition of information},
  author={Kolmogorov, Andrei N.},
  journal={Problems of Information Transmission},
  volume={1},
  number={1},
  pages={1--7},
  year={1965}
}

@article{rissanen1978modeling,
  title={Modeling by shortest data description},
  author={Rissanen, Jorma},
  journal={Automatica},
  volume={14},
  number={5},
  pages={465--471},
  year={1978}
}

@book{li2008introduction,
  title={An Introduction to Kolmogorov Complexity and Its Applications},
  author={Li, Ming and Vit{\'a}nyi, Paul},
  edition={3rd},
  year={2008},
  publisher={Springer}
}

@inproceedings{deletang2024language,
  title={Language Modeling Is Compression},
  author={Del{\'e}tang, Gr{\'e}goire and Ruoss, Anian and Duquenne, Paul-Ambroise and Catt, Elliot and Genewein, Tim and Mattern, Christopher and Grau-Moya, Jordi and Wenliang, Li Kevin and Aitchison, Matthew and Orseau, Laurent and Hutter, Marcus and Veness, Joel},
  booktitle={International Conference on Learning Representations (ICLR)},
  year={2024},
  eprint={2309.10668},
  archivePrefix={arXiv}
}

@article{valmeekam2023llmzip,
  title={LLMZip: Lossless Text Compression using Large Language Models},
  author={Valmeekam, Chandra Shekhara Kaushik and Narayanan, Krishna and Kalathil, Dileep and Chamberland, Jean-Francois and Shakkottai, Srinivas},
  journal={arXiv preprint arXiv:2306.04050},
  year={2023}
}

@article{mittu2024finezip,
  title={FineZip: Pushing the Limits of Large Language Models for Practical Lossless Text Compression},
  author={Mittu, Fazal and Bu, Yihuan and Gupta, Akshat and Devireddy, Ashok and Ozdarendeli, Alp Eren and Singh, Anant and Anumanchipalli, Gopala},
  journal={arXiv preprint arXiv:2409.17141},
  year={2024}
}

@article{yoran2025kolmogorov,
  title={The KoLMogorov Test: Compression by Code Generation},
  author={Yoran, Ori and Zheng, Kunhao and Gloeckle, Fabian and Gehring, Jonas and Synnaeve, Gabriel and Cohen, Taco},
  journal={arXiv preprint arXiv:2503.13992},
  year={2025}
}

@article{shi2026brevis,
  title={Lossless Tensor Compression as Program Synthesis},
  author={Shi, Jieke and He, Junda and Jiang, Wenjia and Sun, Weifeng and Pan, Shidong and Sun, Zhensu and Yang, Chengran and Zhang, Peixin and Jia, Yifan and Yang, Zhou and Hoang, Thong and Xu, Xiwei and Xing, Zhenchang and Lo, David},
  journal={arXiv preprint arXiv:2608.02162},
  year={2026}
}

@article{afroozeh2023alp,
  title={ALP: Adaptive Lossless Floating-Point Compression},
  author={Afroozeh, Azim and Kuff{\'o}, Leonardo and Boncz, Peter},
  journal={Proceedings of the ACM on Management of Data (PACMMOD / SIGMOD '24)},
  volume={1},
  number={4},
  year={2023}
}

@article{nevillmanning1997sequitur,
  title={Identifying Hierarchical Structure in Sequences: A Linear-Time Algorithm},
  author={Nevill-Manning, Craig G. and Witten, Ian H.},
  journal={Journal of Artificial Intelligence Research (JAIR)},
  volume={7},
  pages={67--82},
  year={1997}
}

@article{larsson2000repair,
  title={Off-line Dictionary-Based Compression},
  author={Larsson, N. Jesper and Moffat, Alistair},
  journal={Proceedings of the IEEE},
  volume={88},
  number={11},
  pages={1722--1732},
  year={2000}
}

@article{zenil2018bdm,
  title={A Decomposition Method for Global Evaluation of Shannon Entropy and Local Estimations of Algorithmic Complexity},
  author={Zenil, Hector and Hern{\'a}ndez-Orozco, Santiago and Kiani, Narsis A. and Soler-Toscano, Fernando and Rueda-Toicen, Antonio and Tegn{\'e}r, Jesper},
  journal={Entropy},
  volume={20},
  number={8},
  pages={605},
  year={2018}
}

@misc{meta2025openzl,
  title={OpenZL: Format-Aware Compression Framework},
  author={{Meta}},
  howpublished={\url{https://openzl.org}},
  year={2025}
}

@misc{bellard_nncp,
  title={NNCP and ts\_zip: Lossless Data Compression with Neural Networks},
  author={Bellard, Fabrice},
  howpublished={\url{https://bellard.org/nncp/}},
  year={2024}
}

@misc{hutterprize2026,
  title={The Hutter Prize: Human Knowledge Compression Contest (cmix / fx2-cmix-T records)},
  author={Hutter, Marcus and Knoll, Byron and Ivanov, Vladimir},
  howpublished={\url{http://prize.hutter1.net/}},
  year={2026}
}

@inproceedings{ladune2023coolchic,
  title={COOL-CHIC: Coordinate-based Low Complexity Hierarchical Image Codec},
  author={Ladune, Th{\'e}o and Philippe, Pierrick and Henry, F{\'e}lix and Clare, Gordon and Leguay, Thomas},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  year={2023}
}

@inproceedings{dupont2021coin,
  title={COIN: COmpression with Implicit Neural representations},
  author={Dupont, Emilien and Goli{\'n}ski, Adam and Alizadeh, Milad and Teh, Yee Whye and Doucet, Arnaud},
  booktitle={ICLR Workshop on Neural Compression},
  year={2021}
}

@inproceedings{ellis2021dreamcoder,
  title={DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning},
  author={Ellis, Kevin and Wong, Catherine and Nye, Maxwell and Sabl{\'e}-Meyer, Mathias and Morales, Lucas and Hewitt, Luke and Cary, Luc and Solar-Lezama, Armando and Tenenbaum, Joshua B.},
  booktitle={Proceedings of the 42nd ACM SIGPLAN International Conference on Programming Language Design and Implementation (PLDI)},
  year={2021}
}

@article{bowers2023stitch,
  title={Top-Down Synthesis for Library Learning},
  author={Bowers, Matthew and Olausson, Theo X. and Wong, Lionel and Grand, Gabriel and Tenenbaum, Joshua B. and Ellis, Kevin and Solar-Lezama, Armando},
  journal={Proceedings of the ACM on Programming Languages (POPL)},
  volume={7},
  year={2023}
}

@article{cranmer2023pysr,
  title={Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl},
  author={Cranmer, Miles},
  journal={arXiv preprint arXiv:2305.01582},
  year={2023}
}

@article{shojaee2024llmsr,
  title={LLM-SR: Scientific Equation Discovery via Programming with Large Language Models},
  author={Shojaee, Parshin and Meidani, Kazem and Gupta, Shashank and Farimani, Amir Barati and Reddy, Chandan K.},
  journal={arXiv preprint arXiv:2404.18400},
  year={2024}
}

@inproceedings{fifield2019zipbomb,
  title={A better zip bomb},
  author={Fifield, David},
  booktitle={13th USENIX Workshop on Offensive Technologies (WOOT)},
  year={2019}
}

@misc{projectzero2021forcedentry,
  title={A deep dive into an NSO zero-click iMessage exploit: Remote Code Execution (FORCEDENTRY / CVE-2021-30860)},
  author={Beer, Ian and Gro{\ss}, Samuel},
  howpublished={Google Project Zero Technical Blog},
  year={2021}
}
```
