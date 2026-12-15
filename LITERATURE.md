# Prior Art, Failure Modes, and Theoretical Limits (`LITERATURE.md`)

> **Purpose:** Comprehensive deep-research map of what has already been built in algorithmic, neural, program-synthesis, and predictive-residual lossless compression (through late 2026), where existing systems fail, what theoretical/security walls constrain the problem, and the exact defensible research gap targeted by **The Kolmogorov File Compressor**.
>
> **Status:** Phase 0 pre-publication literature audit complete (2026-12-10; all 2025–2026 references primary-source verified). Update this file whenever new baselines are benchmarked or new papers are added to `paper.md`.

---

## 1. Executive Summary: The Landscape & The Exact Research Gap

Attempts to push lossless data compression beyond dictionary copy-paste (`gzip`, `zstd`, `lzma`) have split into **five disconnected islands**, each blocked by a distinct wall:

1. **Context-Mixing, Self-Describing Bytecode VMs & Neural Arithmetic Coding** (*ZPAQ/ZPAQL*, *cmix*, *NNCP*, *Delétang et al. ICLR 2024*, *LLMZip*, *FineZip*, *ts_zip*):
   * **Strength:** State-of-the-art compression ratios on natural text and cross-modal corpora; *ZPAQ/ZPAQL* (Mahoney, 2009–2016) pioneered self-describing lossless archives embedding a deterministic bytecode VM (`HCOMP`/`PCOMP`) with closed-loop per-byte context hashing and x86-64 JIT execution.
   * **Fatal Failure Point:** For neural arithmetic coders, **symmetric decompression cost** + **floating-point fragility** (requiring the exact giant model up to 70B params / 10–32 GB RAM / GPU and bit-identical FP execution). For *ZPAQ/ZPAQL*, models are **hand-authored per-bit context-mixing configs** targeting general text/binaries rather than automated algebraic, scientific, or cross-channel causal program synthesis.
2. **Exact Code-Generation Compression** (*The KoLMogorov Test / SeqCoder*, Yoran et al., arXiv:2503.13992, 2025):
   * **Strength:** Directly uses LLMs to write tiny self-contained programs, achieving zero-AI decompression on clean synthetic rules.
   * **Fatal Failure Point:** **The Exact-Match Cliff.** Because it demands 100% exact program reproduction with *no residual error channel*, flagship models (GPT-4o, Llama-3.1-405B) and even fine-tuned `SeqCoder-8B` collapse on noisy real-world data (88%–99% of audio-MFCC test cases fail within the first 16 characters).
3. **Executable Columnar Storage, Synthesized Codecs & Specialized Numeric Pipelines** (*AnyBlox* PVLDB '25, *F3* PACMMOD '25/SIGMOD '26, *Synthesized Data Compression* arXiv:2610.09913, *Brevis* arXiv:2608.02162, *Pcodec* arXiv:2502.06112, *Meta OpenZL*, *ALP*, *Sprintz*, *Chimp128*, *Elf*, *BUFF*, *Gorilla*, *FLAC*, *WavPack*):
   * **Strength:** Multi-GB/s zero-AI deterministic decompression using embedded WebAssembly decoders (*AnyBlox*, *F3*), agent-synthesized AVX-512 columnar codecs (*Iachnyk et al.*, up to 13 GB/s), latent numeric decompositions (*Pcodec*'s `IntMult`/`FloatMult` + optimal binning + tANS), or fixed domain pipelines (*OpenZL*, *ALP*, *FLAC*).
   * **Fatal Failure Point:** *AnyBlox* and *F3* rely on host Wasmtime/columnar query runtimes rather than a self-contained tiny fixed universal constant $C$, while *Pcodec*, *ALP*, *OpenZL*, and *FLAC* fix their predictor families per modality (no cross-channel symbolic synthesis). Conversely, compared to *AnyBlox*/*F3*/*Iachnyk et al.*/*Pcodec*, `Kol` v0.2's scalar bytecode VM (~20 MB/s) exposes a major **50×–650× decode-throughput gap** and an **open-loop batch execution glass ceiling**.
4. **Overfitted Per-File Neural Codecs (Lossy & Strictly Lossless INRs) & Symbolic Regression** (*COIN*, *COOL-CHIC*, *N-O Cool-chic* arXiv:2607.13723; strictly lossless *FNLIC* CVPR '25, *Bit-Plane Lossless INR* CVPR '25, *LINR-PCGC* ICCV '25, *Lossless-INR* IEEE VIS '26; *PySR*, *LLM-SR*):
   * **Strength:** Per-file adaptation with lightweight decoding; recent 2025–2026 lossless INR works (*FNLIC*, *Bit-Plane Lossless INR*, *LINR-PCGC*, *Lossless-INR*) **refute the outdated assumption that INRs are inherently lossy**, proving strictly bit-exact discrete recovery via fitted latent-variable distributions or per-bit-plane classification (while *N-O Cool-chic* tackles fast encoding amortization for lossy overfitted INRs via learned inference). Symbolic regression (*PySR*, *LLM-SR*) and e-graph + LLM optimizers (*LGuess* arXiv:2511.00403, *EggMind* arXiv:2604.17364) discover interpretable closed-form expressions.
   * **Fatal Failure Point:** Lossless INRs represent data as *dense differentiable neural weights* (costly on sharp discrete/algorithmic laws and still slow to overfit per file), whereas `Kol` searches *sparse symbolic + hybrid bytecode programs* (10×–100× smaller model descriptions on structured algebraic laws, exact zero-residual regime). Symbolic regression alone stops at curve fitting without binary archive packaging, residual entropy coding, or a deterministic sandboxed VM.
5. **Lossless LLM Weight Compressors & Time-Series Evaluation Suites** (*ZipNN* IEEE CLOUD '25, *DFloat11* NeurIPS '25, *ZipServ* ASPLOS '26; *Matt et al.* ETH Zürich arXiv:2510.07015, *TSCom-Bench* ICLR '26 arXiv:2509.21002):
   * **Strength:** Exploit IEEE-754/BF16 exponent redundancy for hardware-aware lossless model serving (*DFloat11*, *ZipServ*) and systematically benchmark 30+ lossless time-series codecs and neural backbones across domains (*Matt et al.*, *TSCom-Bench*).
   * **Fatal Failure Point:** Narrowly tailored to tensor floating-point formats or evaluation suites rather than a unified general-purpose self-describing executable archive.

### Executive Verdict on `Kol` v0.2's Architectural Bottleneck
Adversarial inspection of `Kol` v0.2 alongside *ZPAQL*, *AnyBlox*, *F3*, *Pcodec*, and *Iachnyk et al.* exposes **the single structural bottleneck behind `Kol` v0.2's real-world glass ceiling** (where Layer-3 VM synthesis contributed 0.00% on MIT-BIH ECG and NOAA View 2, and lost to `ALP` on decimal floats and to `zstd -19`/`brotli -11` on prose under $C_{\text{minimal}}$):
> **`KolVM` v0.2 is an *open-loop batch generator* that only outputs additive point predictions $\hat{x}_t$ into a homoscedastic Order-0 entropy coder.**

Because `execute_vm` finishes before residual decoding begins, programs never observe true decoded $x_t$ online and cannot emit causal predictive scale/context $\hat{\sigma}_t$ or bijective transforms—locking `Kol` v0.2 out of closed-loop adaptive filtering (like *ZPAQL*), heteroscedastic coding, $O(1)$-RAM streaming, and non-additive float lattices (like *Pcodec*/*ALP*). Phase 1 (`v0.3`) hardens all security/compiler/spec defects and introduces zero-cost grammar-driven SyGuS + a 10-instrument microscope on `.kol` v2, setting up closed-loop `KolVM-CL` and vectorized storage in Phases 2–3.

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
| **`ZPAQ` / `ZPAQL`** (Mahoney, 2009–2016) | Self-describing bytecode VM archive | Embedded `HCOMP`/`PCOMP` bytecode VM + closed-loop per-byte context hashes → adaptive bit mixer + x86-64 JIT (~80–120 KB `libzpaq`) | **Yes** (5–80 MB/s via x86 JIT) | Yes | Yes | Hand-authored configs only | **True historical ancestor of `Kol`.** Targets per-bit adaptive context mixing via manual configs rather than automated algebraic/causal program synthesis. |
| **`AnyBlox`** (Gienieczko et al., PVLDB 2025) | Self-decoding columnar datasets | Bundles portable WebAssembly decoders alongside columnar blocks; zero-copy Arrow integration in DuckDB/Spark/Umbra | **Yes** (GB/s SIMD + JIT) | Yes | Columnar analytics | External custom decoders | Requires host Wasmtime runtime; validates embedded executable decoders and exposes `Kol` v0.2's scalar VM throughput gap. |
| **`F3`** (Zeng, McKinney, Patel, Pavlo, Zhang, PACMMOD '25 / SIGMOD '26) | Extensible open columnar file format | Self-describing FlatBuffers layout embedding KB-scale WebAssembly decoders for arbitrary encodings | **Yes** (GB/s vectorized) | Yes | Columnar analytics | External custom decoders | Solves format ossification via Wasm host runtime; complements `Kol`'s autonomous program synthesis. |
| **Synthesized Data Compression** (Iachnyk et al., arXiv:2610.09913, Oct 2026) | Agent-synthesized per-dataset codecs | AI coding agents synthesize custom dataset-specific C/SIMD codecs embedded in self-describing formats (*AnyBlox*/*F3*) | **Yes** (up to **13 GB/s** AVX-512) | Yes | Structured tables | **Yes** (agent-synthesized) | Closest 2026 competitor to `Kol`'s LLM-synthesis thesis; ~650× faster decode than `Kol` v0.2's scalar VM via vectorized codegen. |
| **`Pcodec` (`pco`)** (Loncaric et al., arXiv:2502.06112, 2025) | Numerical sequence codec (Rust) | Latent decomposition (`IntMult`/`FloatMult`/`FloatQuant` + GCD) + delta + optimal binning + tANS (~150 KB Rust) | **Yes** (1–4 GiB/s) | Yes | Numeric / float / time-series | **No** (fixed latent modes) | Strongest modern Rust numeric/float baseline; generalizes `ALP` decimal scaling automatically without a VM. |
| **`ALP`** (Afroozeh et al., SIGMOD 2024) / **`Sprintz`** / **`Chimp128`** / **`Elf`** / **`BUFF`** / **`Gorilla`** / **`FLAC`** / **`WavPack`** | Predictive + residual numeric/audio codecs | Fixed numerical/float/audio predictors (PseudoDecimals, XOR bit-erasure, bitpacking, LPC/LMS) + Rice/rANS/exception coding | **Yes** (SIMD / fast CPU) | Yes | Domain-specific | **No** | Predictor family is hardcoded per modality (floats/time-series/audio); zero cross-channel algebraic synthesis. |
| **`ZipNN`** ('24) / **`DFloat11`** (NeurIPS '25) / **`ZipServ`** (ASPLOS '26) | Lossless LLM weight compression | Exponent entropy coding / dynamic-length float packing + hardware-aware GPU decompression for BF16/FP16 weights | **Yes** (GB/s GPU/CPU) | Yes | Neural weights | **No** (weight-specific) | Specialized for neural tensor floating-point distributions; orthogonal benchmark class for future `Kol` evaluation. |
| **Lossless INRs:** **`FNLIC`** (CVPR '25), **Bit-Plane INR** (CVPR '25), **`LINR-PCGC`** (ICCV '25), **`Lossless-INR`** (IEEE VIS '26) | Strictly lossless overfitted neural codecs | Quantized tiny per-file neural nets / per-bit-plane binary classifiers / fitted latent priors + residual entropy coding | Tiny neural decode (~10–100 MB/s) | **Yes** (bit-exact!) | Images, audio, point clouds, 3D volumes | Smooth/volumetric fields | **Refutes "INRs are lossy-only."** Dense differentiable programs; slow per-file fitting & larger model size on sparse discrete laws vs. symbolic bytecode. |
| **Lossy INRs:** **`COIN`** ('21), **`COOL-CHIC`** ('23), **`N-O Cool-chic`** (arXiv:2607.13723, '26) | Overfitted / amortized lossy INR codecs | Per-file tiny MLP + latent grid (`COOL-CHIC`); learned inference encoder (`N-O Cool-chic`, 1000× faster encode) | Tiny neural decode (~1–2k MACs/px) | **No** (lossy) | Images / video | Smooth fields only | `N-O Cool-chic` resolves slow per-file SGD encoding amortization for lossy INRs; strictly distinct from the lossless INR papers above. |
| **E-Graph + LLM Synthesis:** **`LGuess`** (arXiv:2511.00403, '25) / **`EggMind`** (arXiv:2604.17364, '26) | Equality saturation + LLM optimization | LLM-guided rewrite checkpoints & EqSat strategy synthesis over e-graphs | N/A (compiler pass) | Semantics-preserving | Programs / IR | Rewrite optimization | Directly applicable to shrinking `KolVM` bytecode description length $L(p)$ and non-elementary synthesis. |
| **Time-Series Suites:** **`Matt et al.`** (ETH Zürich, arXiv:2510.07015, '25) / **`TSCom-Bench`** (ICLR '26, arXiv:2509.21002) | Systematic lossless TS benchmarks | Evaluates 30+ transform+entropy pipelines and neural TS backbones via NLL/arithmetic coding across multi-domain corpora | Various | Yes | Time series | Evaluation benchmark | Essential external benchmark suites (`Sprintz`, `Chimp128`, `Elf`, `Pcodec`, `BUFF`, `Gorilla`) beyond small 4-file studies. |
| **AIT / MDL & Deep Learning Theory:** **Vereshchagin-Vitányi** ('04), **Willems CTW** ('95), **Townsend `BB-ANS`** ('19), **Shaw et al.** (ICLR '26), **Urdshals et al.** ('25) | Algorithmic complexity, Prequential/Variational MDL & SLT | Kolmogorov Structure Function $h_x(\alpha)$, Prequential/NML regret, Bit-Back coding, Transformer Kolmogorov objectives, RLCT | Theoretical / Variational | Yes (for `BB-ANS`/CTW) | General | Theoretical foundation | Exposes Two-Part MDL's $O(\frac{k}{2}\log N)$ parameter penalty and provides the math for closed-loop prequential & Bit-Back compression. |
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
4. **Beyond Two-Part MDL — Prequential MDL, NML Regret, Bit-Back Coding & Kolmogorov Structure Function (Rissanen 1978, 1984; Willems et al. 1995; Vereshchagin & Vitányi 2004; Grünwald 2007; Townsend et al. 2019; Shaw et al. ICLR 2026; Urdshals et al. 2025):**
   * Naive Two-Part MDL ($L(p) + L(x \mid p)$) formalizes `Kol` v0.2's optimization objective and prevents overfitting, *but* incurs an unavoidable $O(\frac{k}{2}\log N)$ parameter-encoding penalty and cannot leverage sequential online adaptation.
   * **Prequential MDL** (Rissanen 1984) and **Context Tree Weighting** (Willems et al. 1995) eliminate separate parameter headers via sequential online prediction; **Bit-Back Coding (`BB-ANS`)** (Townsend et al. ICLR 2019) amortizes continuous parameter cost down to $D_{\text{KL}}(q(\theta \mid x)\,\|\,p(\theta))$; the **Kolmogorov Structure Function** $h_x(\alpha)$ (Kolmogorov 1974; Vereshchagin & Vitányi 2004) characterizes minimal sufficient statistics separating structure from randomness; and recent AI-compression theory (**Shaw et al.** ICLR 2026, `arXiv:2509.22445`; **Urdshals et al.** 2025, `arXiv:2510.12077`) links Kolmogorov description length and Singular Learning Theory's Real Log Canonical Threshold (RLCT) to why concise discrete programs outperform black-box networks in low-$K$ regimes (detailed in `THEORY.md`).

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
* **`ZPAQ` / `ZPAQL` (Matt Mahoney, 2009–2016) — The True Historical Ancestor of Self-Describing Bytecode-VM Archives:**
  * `ZPAQ` pioneered self-describing lossless archives embedding a deterministic, sandboxed bytecode VM (`ZPAQL`: `HCOMP` context-hash program + `PCOMP` post-processor) directly inside the compressed stream, backed by an adaptive bit-level context mixer and an x86-64 JIT compiler (~80–120 KB `libzpaq`, 5–80 MB/s).
  * **Relation & Clean Differentiation:** We explicitly credit `ZPAQ`/`ZPAQL` as the earliest self-describing VM archive format; `Kol` is **not** the first archive to embed a deterministic bytecode VM. The distinction is architectural and algorithmic: `ZPAQL` executes hand-authored per-bit context-mixing configs optimized for general text/binary streams, whereas `Kol` targets **automated algebraic, scientific, and neuro-symbolic program synthesis** with explicit WebAssembly $C_{\text{minimal}}$/$C_{\text{full}}$ accounting and typed structural lifting. Crucially, `ZPAQL`'s **closed-loop execution** (feeding each decoded byte back into VM context state) reveals the exact open-loop architectural bottleneck of `Kol` v0.2 that motivates Phase 2 (`KolVM-CL`).
* **Self-Decoding Columnar Formats & Agent-Synthesized Codecs (`AnyBlox` PVLDB 2025, `F3` PACMMOD 2025 / SIGMOD 2026, *The Case for Synthesized Data Compression* `arXiv:2610.09913` Oct 2026):**
  * **`AnyBlox`** (Gienieczko et al., PVLDB 2025 Best Research Paper) and **`F3`** (Zeng, McKinney, Patel, Pavlo, Zhang, PACMMOD 2025 / SIGMOD 2026 Best Paper Honorable Mention) embed portable WebAssembly decoders inside columnar files to eliminate format ossification across DuckDB, Spark, and Arrow at **GB/s vectorized throughput**.
  * **Iachnyk et al. (`arXiv:2610.09913`, Oct 2026)** is the closest 2026 systems competitor to `Kol`'s synthesis thesis: AI coding agents synthesize custom per-dataset C/AVX-512 codecs embedded in `AnyBlox`/`F3`-style self-describing files, achieving **~2×** better compression than general-purpose baselines at up to **13 GB/s** decompression.
  * **Direct Takeaway:** These systems validate `Kol`'s core bet (executable decoders inside self-describing archives) while exposing `Kol` v0.2's primary systems limitation: **~20 MB/s scalar bytecode interpretation vs. 1–13 GB/s vectorized Wasm/SIMD decoders**, motivating block-vectorized SIMD execution in future work.
* **`Pcodec` (`pco`, Loncaric et al., `arXiv:2502.06112`, 2025), Time-Series Benchmarks (`Matt et al.` ETH Zürich `arXiv:2510.07015`, `TSCom-Bench` ICLR 2026 `arXiv:2509.21002`), and Specialized Float/TS Codecs (`ALP`, `Sprintz`, `Chimp128`, `Elf`, `BUFF`, `Gorilla`, `FLAC`, `WavPack`):**
  * **`Pcodec`** (MIT-licensed Rust, ~150 KB, 1–4 GiB/s) is the strongest modern lossless numeric/float/time-series baseline, automatically discovering latent `IntMult`/`FloatMult`/`FloatQuant` scaling (generalizing `ALP`'s decimal scaling) followed by delta coding, optimal binning, and tANS.
  * **`Matt et al.` (`arXiv:2510.07015`)** and **`TSCom-Bench` (Wan et al., ICLR 2026, `arXiv:2509.21002`)** provide comprehensive multi-domain lossless time-series benchmarks spanning 30+ algorithms (`Sprintz` IMWUT '18, `Gorilla` VLDB '15, `BUFF` VLDB '21, `Chimp128` VLDB '22, `Elf` PVLDB '23, `ALP` SIGMOD '24, `Pcodec`) and neural backbones—establishing the external evaluation standard beyond small 4-file studies.
  * **Relation & Distinction:** Our Layer-2 residual codecs (`DELTA_ZIGZAG_RANS`, `LPC_AR_ZIGZAG_RANS`) implement the **same classical DSP math** as FLAC/WavPack (Q12 integer LPC + ZigZag + Order-0 rANS). As `EXP-009` demonstrates empirically, on pure stochastic real-world waveforms (ECG, buoy wind), this Layer-2 DSP engine accounts for 95%–100% of compression and yields only a modest `1.07×–1.19×` margin over real `FLAC -12`/`WavPack -3` (while `ALP` beats our float-sortable lifter by `2.1×–2.3×` on decimal-origin IEEE-754 floats). Our embedded `KolVM` layer adds decisive gains specifically when explicit algorithmic, harmonic, or cross-channel causal structure exists.
* **Lossless Neural Weight Compression (`ZipNN` `arXiv:2411.05239` / IEEE CLOUD '25, `DFloat11` `arXiv:2504.11651` / NeurIPS '25, `ZipServ` `arXiv:2603.17435` / ASPLOS '26) & `Brevis` (`arXiv:2608.02162`):**
  * `ZipNN`, `DFloat11`, and `ZipServ` achieve fast lossless compression of BF16/FP16 neural network checkpoints via exponent entropy coding and dynamic-length float representations, while **`Brevis`** (Shi et al., Aug 2026, `arXiv:2608.02162`) synthesizes reversible-operator DSL programs via bounded A* search for ML tensor checkpoints (~33.9% storage reduction across 2.13 TB, 6.61 GB/s decompression; constrained by narrow tensor scope and exponential A* search cost beyond tight expansion budgets).
* **Meta `OpenZL` (2025):**
  * Represents compression as a self-describing DAG of typed codecs decoded by a single universal decoder, using a declarative schema language (SDDL).
  * **Relation & Distinction:** Our Stage-1 lifters (`GeneralTable`, `FramedBinary`) occupy the **same format-aware typed-column lifting paradigm** as OpenZL and Apache Parquet (parsing CSV timestamps, fixed-width tables, and packed 12-bit binary records into typed columns before coding). Unlike OpenZL's human-authored SDDL schemas, our lifters auto-infer schemas and integrate an embedded 41-opcode sandboxed VM for cross-channel algebraic and algorithmic predictors—while openly acknowledging that lifting alone is classical format-aware compression, not general Kolmogorov discovery.
* **Strictly Lossless INRs (`FNLIC` CVPR '25, `Bit-Plane Lossless INR` CVPR '25, `LINR-PCGC` ICCV '25, `Lossless-INR` IEEE VIS '26) vs. Lossy Overfitted INRs (`COIN`, `COOL-CHIC`, `N-O Cool-chic` `arXiv:2607.13723`):**
  * **Correction of Prior Assumption:** Earlier neural-codec literature (`COIN` Dupont et al. 2021; `COOL-CHIC` Ladune et al. 2023) targeted lossy continuous media, and `N-O Cool-chic` (Blard et al., `arXiv:2607.13723`, 2026) accelerates encoding of *lossy* overfitted INRs by ~1,000× via a learned inference encoder. However, **2025–2026 research has decisively refuted the claim that INRs are fundamentally lossy**: **`FNLIC`** (Zhang et al., CVPR 2025) fits per-image latent-variable probability models for lossless image compression; **Han et al.** (CVPR 2025) achieve strictly lossless 2D image and 16-bit audio INRs via bit-plane decomposition; **`LINR-PCGC`** (Huang et al., ICCV 2025, `arXiv:2507.15686`) introduces lossless INR point-cloud geometry compression; and **`Lossless-INR`** (Tang et al., IEEE VIS 2026, `arXiv:2607.18150`) achieves zero-bit-error 3D volumetric scientific INRs.
  * **Reframed Distinction:** Lossless INRs are *dense differentiable two-part MDL programs* suited to smooth high-dimensional spatial/volumetric fields, whereas `Kol` searches *sparse symbolic and hybrid integer bytecode programs*—delivering 10×–100× smaller model descriptions, exact zero-residual recovery, and deterministic human-readable scientific/algorithmic laws on structured telemetry and discrete recurrences.
* **E-Graph + LLM Program Optimization (`LGuess` `arXiv:2511.00403`, `EggMind` `arXiv:2604.17364`), Library Learning (`DreamCoder`, `Stitch`), Grammar Coding (`Sequitur`, `Re-Pair`) & Symbolic Regression (`PySR`, `LLM-SR`):**
  * `LGuess` (Peng et al., 2025) and `EggMind` (Yin et al., 2026) combine equality saturation (e-graphs) with LLM guidance to guarantee semantics-preserving rewrites—a natural mechanism for future `KolVM` bytecode minification ($L(p)$ reduction).
  * `DreamCoder` (Ellis et al., PLDI 2021) and `Stitch` (Bowers et al., POPL 2023) solve library learning over programs; `Sequitur` (1997) and `Re-Pair` (2000) build concatenation-only string grammars.
  * `PySR` (Cranmer, 2023) and `LLM-SR` (Shojaee et al., 2024) pair structural priors with numerical optimization for lossy curve fitting without binary archive packaging, residual entropy coding, or a sandboxed VM, and highlight recitation vs. genuine discovery risk on textbook benchmarks.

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

@misc{mahoney2009zpaq,
  title={The ZPAQ Open Standard Format for Highly Compressed Data (Level 1 \& Level 2, ZPAQL Specification)},
  author={Mahoney, Matt},
  howpublished={\url{https://mattmahoney.net/dc/zpaq.html}},
  year={2009--2016}
}

@article{gienieczko2025anyblox,
  title={AnyBlox: A Framework for Self-Decoding Datasets},
  author={Gienieczko, Mateusz and Kuschewski, Maximilian and Neumann, Thomas and Leis, Viktor and Giceva, Jana},
  journal={Proceedings of the VLDB Endowment (PVLDB)},
  volume={18},
  number={11},
  pages={4017--4031},
  year={2025}
}

@article{zeng2025f3,
  title={F3: The Open-Source Data File Format for the Future},
  author={Zeng, Xinyu and Meng, Ruijun and Prammer, Martin and McKinney, Wes and Patel, Jignesh M. and Pavlo, Andrew and Zhang, Huanchen},
  journal={Proceedings of the ACM on Management of Data (PACMMOD / SIGMOD '26)},
  volume={3},
  number={4},
  articleno={245},
  doi={10.1145/3749163},
  year={2025}
}

@article{iachnyk2026synthesized,
  title={The Case for Synthesized Data Compression},
  author={Iachnyk, Ivan and Stoian, Mihail and Neubauer, Luisa and Marcus, Ryan and Kipf, Andreas},
  journal={arXiv preprint arXiv:2610.09913},
  year={2026}
}

@article{loncaric2025pcodec,
  title={Pcodec: Better Compression for Numerical Sequences},
  author={Loncaric, Martin and Jeppesen, Niels and Zinberg, Ben},
  journal={arXiv preprint arXiv:2502.06112},
  year={2025}
}

@inproceedings{zhang2025fnlic,
  title={Fitted Neural Lossless Image Compression},
  author={Zhang, Zhe and Chen, Zhenzhong and Liu, Shan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={23249--23258},
  year={2025}
}

@inproceedings{han2025bitplaneinr,
  title={Towards Lossless Implicit Neural Representation via Bit Plane Decomposition},
  author={Han, Woo Kyoung and Lee, Byeonghun and Cho, Hyunmin and Im, Sunghoon and Jin, Kyong Hwan},
  booktitle={Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition (CVPR)},
  pages={2269--2278},
  year={2025}
}

@inproceedings{huang2025linrpcgc,
  title={LINR-PCGC: Lossless Implicit Neural Representations for Point Cloud Geometry Compression},
  author={Huang, Wenjie and Yang, Qi and Xia, Shuting and Huang, He and Xu, Yiling and Li, Zhu},
  booktitle={Proceedings of the IEEE/CVF International Conference on Computer Vision (ICCV)},
  pages={28577--28586},
  eprint={2507.15686},
  archivePrefix={arXiv},
  year={2025}
}

@article{tang2026losslessinr,
  title={Lossless-INR: Lossless Volumetric Implicit Neural Representations},
  author={Tang, Kaiyuan and Burke, Daniel and Wang, Chaoli},
  journal={IEEE VIS / arXiv preprint arXiv:2607.18150},
  year={2026}
}

@article{blard2026nocoolchic,
  title={N-O Cool-chic: Reconcile Fast Encoding with Lightweight Decoding for Neural Image Compression},
  author={Blard, Th{\'e}ophile and Ladune, Th{\'e}o and Philippe, Pierrick and Jiang, Xiaoran and D{\'e}forges, Olivier},
  journal={arXiv preprint arXiv:2607.13723},
  year={2026}
}

@inproceedings{hershcovitch2025zipnn,
  title={ZipNN: Lossless Compression for AI Models},
  author={Hershcovitch, Moshik and Wood, Andrew and Choshen, Leshem and Girmonsky, Guy and Leibovitz, Roy and Ozeri, Or and Ennmouri, Ilias and Malka, Michal and Chin, Sang and Sundararaman, Swaminathan and Harnik, Danny},
  booktitle={IEEE International Conference on Cloud Computing (CLOUD)},
  eprint={2411.05239},
  archivePrefix={arXiv},
  year={2025}
}

@inproceedings{zhang2025dfloat11,
  title={70\% Size, 100\% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11)},
  author={Zhang, Tianyi and Hariri, Mohsen and Zhong, Shaochen and Chaudhary, Vipin and Sui, Yang and Hu, Xia and Shrivastava, Anshumali},
  booktitle={Advances in Neural Information Processing Systems (NeurIPS)},
  eprint={2504.11651},
  archivePrefix={arXiv},
  year={2025}
}

@inproceedings{fan2026zipserv,
  title={ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression},
  author={Fan, Ruibo and Yu, Xiangrui and Pan, Xinglin and Li, Zeyu and Luo, Weile and Wang, Qiang and Wang, Wei and Chu, Xiaowen},
  booktitle={Proceedings of the ACM International Conference on Architectural Support for Programming Languages and Operating Systems (ASPLOS)},
  eprint={2603.17435},
  archivePrefix={arXiv},
  year={2026}
}

@article{matt2025timeseries,
  title={Lossless Compression of Time Series Data: A Comparative Study},
  author={Matt, Jonas G. and Huang, Pengcheng and Maag, Balz},
  journal={arXiv preprint arXiv:2510.07015},
  year={2025}
}

@inproceedings{wan2026tscombench,
  title={Lossless Compression: A New Benchmark for Time Series Model Evaluation},
  author={Wan, Meng and Tian, Benxi and Wang, Jue and Hui, Cui and Nie, Ningming and Liu, Tiantian and Wang, Zongguo and Rongqiang, Cao and Shi, Peng and Wang, Yangang},
  booktitle={International Conference on Learning Representations (ICLR)},
  eprint={2509.21002},
  archivePrefix={arXiv},
  year={2026}
}

@article{blalock2018sprintz,
  title={Sprintz: Time Series Compression for the Internet of Things},
  author={Blalock, Davis and Madden, Samuel and Guttag, John},
  journal={Proceedings of the ACM on Interactive, Mobile, Wearable and Ubiquitous Technologies (IMWUT)},
  volume={2},
  number={3},
  year={2018}
}

@article{pelkonen2015gorilla,
  title={Gorilla: A Fast, Scalable, In-Memory Time Series Database},
  author={Pelkonen, Tuomas and Franklin, Scott and Cavallaro, Paul and Huang, Qi and Meza, Justin and Teller, Justin and Veeraraghavan, Kaushik},
  journal={Proceedings of the VLDB Endowment (PVLDB)},
  volume={8},
  number={12},
  pages={1816--1827},
  year={2015}
}

@article{liu2021buff,
  title={Decomposed Bounded Floats for Fast Compression and Queries},
  author={Liu, Chunwei and Jiang, Hao and Paparrizos, John and Elmore, Aaron J.},
  journal={Proceedings of the VLDB Endowment (PVLDB)},
  volume={14},
  number={11},
  pages={2586--2598},
  year={2021}
}

@article{liakos2022chimp,
  title={Chimp: Efficient Lossless Floating Point Compression for Time Series},
  author={Liakos, Panagiotis and Papakonstantinopoulou, Katia and Kotidis, Yannis},
  journal={Proceedings of the VLDB Endowment (PVLDB)},
  volume={15},
  number={11},
  pages={3058--3070},
  year={2022}
}

@article{li2023elf,
  title={Elf: Erasing-Based Lossless Floating-Point Compression},
  author={Li, Ruiyuan and Li, Zheng and Wu, Yi and Chen, Chao and Zheng, Yu},
  journal={Proceedings of the VLDB Endowment (PVLDB)},
  volume={16},
  number={7},
  pages={1763--1776},
  year={2023}
}

@article{peng2025lguess,
  title={LGuess: Equality Saturation Guided by Large Language Models},
  author={Peng, Wentao and Ji, Ruyi and Xiong, Yingfei},
  journal={arXiv preprint arXiv:2511.00403},
  year={2025}
}

@article{yin2026eggmind,
  title={EggMind: LLM-Guided Strategy Synthesis for Scalable Equality Saturation},
  author={Yin, Chenyun and Xiao, Youwei and Luo, Yuze and Zou, Yuyang and Liang, Yun},
  journal={arXiv preprint arXiv:2604.17364},
  year={2026}
}

@article{rissanen1984universal,
  title={Universal Coding, Information, Prediction, and Estimation},
  author={Rissanen, Jorma},
  journal={IEEE Transactions on Information Theory},
  volume={30},
  number={4},
  pages={629--636},
  year={1984}
}

@book{grunwald2007mdl,
  title={The Minimum Description Length Principle},
  author={Gr{\"u}nwald, Peter D.},
  publisher={MIT Press},
  year={2007}
}

@article{willems1995ctw,
  title={The Context-Tree Weighting Method: Basic Properties},
  author={Willems, Frans M. J. and Shtarkov, Yuri M. and Tjalkens, Tjalling J.},
  journal={IEEE Transactions on Information Theory},
  volume={41},
  number={3},
  pages={653--664},
  year={1995}
}

@article{vereshchagin2004structure,
  title={Kolmogorov's Structure Functions and Model Selection},
  author={Vereshchagin, Nikolai K. and Vit{\'a}nyi, Paul M. B.},
  journal={IEEE Transactions on Information Theory},
  volume={50},
  number={12},
  pages={3265--3290},
  year={2004}
}

@inproceedings{townsend2019bbans,
  title={Practical Lossless Compression with Latent Variables using Bits Back Coding},
  author={Townsend, James and Bird, Thomas and Barber, David},
  booktitle={International Conference on Learning Representations (ICLR)},
  eprint={1901.04866},
  archivePrefix={arXiv},
  year={2019}
}

@inproceedings{shaw2026bridging,
  title={Bridging Kolmogorov Complexity and Deep Learning: Asymptotically Optimal Description Length Objectives for Transformers},
  author={Shaw, Peter and Cohan, James and Eisenstein, Jacob and Toutanova, Kristina},
  booktitle={International Conference on Learning Representations (ICLR)},
  eprint={2509.22445},
  archivePrefix={arXiv},
  year={2026}
}

@article{urdshals2025compressibility,
  title={Compressibility Measures Complexity: Minimum Description Length Meets Singular Learning Theory},
  author={Urdshals, Einar and Lau, Edmund and Hoogland, Jesse and van Wingerden, Stan and Murfet, Daniel},
  journal={arXiv preprint arXiv:2510.12077},
  year={2025}
}
```
