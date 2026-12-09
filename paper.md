<!-- ====================================================================== -->
<!-- META_GUIDE_START: Strip everything down to META_GUIDE_END on LaTeX/PDF export -->
<!-- ====================================================================== -->

# Editorial & Multi-Session AI Continuation Guide (`paper.md`)

> **READ THIS FIRST (Humans & Future AI Sessions):**
> This file is a **living research paper** for **The Kolmogorov File Compressor**, designed to evolve cleanly alongside implementation over 2–3 months and later export into a crisp **2–4 page CS research paper** (LaTeX / PDF) for university admissions (e.g., MIT Maker Portfolio, research supplements) and/or a workshop preprint.
>
> **If you are a new AI session opening this workspace**, follow the boot protocol and rules below *before* editing a single line of the paper.

---

## 1. Boot Protocol for Any New AI Session

Before editing `paper.md`, read existing workspace files in this exact order (skip any file that has not been created yet):
1. `paper.md` — Read this Continuation Guide, the **Section Status Dashboard**, and the **Revision Changelog** at the bottom.
2. `LITERATURE.md` — Verified prior art, failure modes, theoretical limits, and BibTeX citations.
3. `PROPOSED_SOLUTION.md` — Out-of-the-box system blueprint (7 breakthroughs, `KolLang`/`KolVM` design, walkthroughs, 12-week roadmap).
4. `future.md` — Phased synthesis roadmap (Classical baseline → Pretrained LLM loop → Optional LoRA specialist).
5. `DECISIONS.md` — Architecture Decision Records (trade-offs, VM/language choices, residual codec choices).
6. `DEVLOG.md` — Chronological build notes, bugs, and failed iterations.
7. `EXPERIMENTS.md` & `evidence/runs/` — Raw, immutable benchmark outputs (`EXP-001`, `EXP-002`, …).
8. `CLAIMS_MATRIX.md` & `spec/FORMAT.md` — Verified claim-to-evidence links and binary format specs.

After reading, tell the user which **Project Phase** the paper is currently in and which specific section(s) you plan to update based on newly completed evidence.

---

## 2. Non-Negotiable Scientific & Admissions Integrity Rules

1. **Zero Fabricated Metrics:** Never invent, estimate, or round up numbers (compression ratios, latency, API costs, RAM usage, pass rates). Every unmeasured slot MUST stay tagged as `[PENDING: EXP-XXX]` or `[TBD: Phase N]`.
2. **Trace Every Number to Immutable Evidence:** Every number written into Section 5 or the Abstract MUST cite its exact experiment ID and raw log path (e.g., `evidence/runs/EXP-004_summary.json`) plus the Git commit SHA in `EXPERIMENTS.md` / `CLAIMS_MATRIX.md`.
3. **Honest Two-Part MDL Accounting:** Always report total archive size as `header + compressed program + compressed residual`—never program size alone—and always report the fixed decompressor VM size $C$ separately.
4. **No-Oracle Enforcement:** Never add dataset-specific opcodes (e.g., `pi_digits()`) to inflate benchmarks. If a new general-purpose opcode is added to the VM, document its justification in `DECISIONS.md` and update $C$ in `paper.md`.
5. **Preserve Negative Results:** Never hide datasets where `zstd -19` beats our compressor. Move losing cases and broken hypotheses straight into **Section 6 (Failure Modes & Limitations)**—admissions faculty actively look for honest failure analysis.
6. **Separate Memorization from Discovery:** Never report Tier-1 known constants ($\pi$, $e$) as proof of general pattern discovery without pairing them with Tier-2 unseen procedural benchmarks.
7. **Keep It Tight (Target: 2–4 Pages Final):** Aim for **2,800–3,800 words** of dense, jargon-free CS prose + **4–5 high-signal figures/tables**. Cut fluff and hype adjectives ("revolutionary", "ultra-fast", "game-changing").
8. **Always Update the Dashboard & Changelog:** Every time you edit a paper section, update its status in Section 3 below and append a one-line entry to the **Paper Revision Changelog** at the bottom of this file.

---

## 3. Section Status Dashboard

> **Status Legend:** `SKELETON` (placeholders only) | `DRAFT` (prose written, needs code/results) | `EVIDENCE-LOCKED` (backed by raw logs in `evidence/runs/`) | `FINAL` (polished & verified for export)

| Section | Current Status | Depends On Milestone | Target Word Budget |
| :--- | :--- | :--- | :--- |
| **Abstract** | `SKELETON` | Phase 3–4 complete (write last!) | 150–200 words |
| **1. Introduction & Motivation** | `DRAFT` | Lock final contribution bullets in Phase 4 | 400–500 words |
| **2. Theoretical Foundations & Formulation** | `DRAFT` (constant $C$ measured) | Lock final Wasm $C_{\text{wasm}}$ & optional `zstd` $C_{\text{full}}$ | 400–500 words |
| **3. Related Work & Exact Gap** | `DRAFT` (citations verified) | Re-check if new 2026–2027 baselines added | 500–650 words |
| **4. System Architecture & Method** | `DRAFT` (§4.1–§4.2 `EVIDENCE-LOCKED`; §4.3–§4.4 `SKELETON`) | Phase 1 (Microscope + Classical) + Phase 2 (`KolLang` + AI Loop) | 700–900 words |
| **5. Experimental Protocol & Evaluation** | `SKELETON` | Phase 1 (Baselines) + Phase 3 (4-Tier Suite & Ablations) | 700–900 words |
| **6. Security, Failure Modes & Limitations** | `SKELETON` | Phase 3–4 (Fuzzing, determinism tests, losing datasets) | 400–500 words |
| **7. Future Work & Conclusion** | `DRAFT` | Lock after Phase 4 results | 250–350 words |

---

## 4. Milestone-Triggered Editing Playbook ("When X Happens → Edit Y")

Use this trigger map so the paper stays continuously up to date without rewriting from scratch at the end:

| Project Milestone Completed | Exact Sections of `paper.md` to Update | Required Artifacts / Inputs Before Editing |
| :--- | :--- | :--- |
| **Phase 0: Deterministic VM & `.kol` Spec** | Fill **§4.1 (Deterministic Sandboxed VM)**, **§4.2 (Binary Archive Format)**, and update fixed constant $C$ in **§2.2**. | `spec/FORMAT.md`, `THREAT_MODEL.md`, `DECISIONS.md` (ADR-001/002), compiled VM binary size. |
| **Phase 1: Residual Codec & Classical Non-AI Baseline** | Fill **§4.3 (Residual Patching & Fallback)**, **§4.4.1 (Classical Symbolic Baseline)**, and populate the Classical Baseline + standard compressor columns (`gzip`, `xz`, `brotli`, `zstd -19`) in **Table 2 (§5.2)**. | `EXPERIMENTS.md` (`EXP-001+`), raw JSON logs in `evidence/runs/`, 100% `SHA-256` round-trip pass logs. |
| **Phase 2: LLM Iterative MDL Detective Loop** | Fill **§4.4.2 (Statistical Profiler & Iterative LLM Synthesis)**, add **Figure 1 (End-to-End Architecture Diagram)**, and record exact model ID, prompt version, and token/cost budget in **§5.1**. | `prompts/v*.md`, `evidence/traces/`, `evidence/env.txt`, `AI_DEV_AUDIT.md`. |
| **Phase 3: Full 4-Tier Benchmark & Ablation Suite** | Populate **Tables 1–4 (§5.1–§5.4)** with verified numbers; embed **Figure 2 (Compression vs. Decompression Asymmetry Pareto Plot)** and **Figure 3 (MDL Breakdown: Header vs. Program vs. Residual)**. | All 4 dataset tiers (Tier 1–4) executed on identical hardware; ablation JSON logs in `evidence/runs/`. |
| **Phase 4: Security Fuzzing, Cross-Platform Determinism & Negative Results** | Fill **§6.1 (Sandbox & Zip-Bomb Defense Evaluation)**, **§6.2 (Cross-Platform Bit-Exactness Verification)**, and **§6.3 (Where Our Method Loses & Economic Regime)**. | Fuzz test logs (infinite loops, OOM attempts), x86 vs. ARM / Windows vs. Linux `SHA-256` check logs, failing dataset traces. |
| **Phase 5: Final Polish, LaTeX Export & Portfolio Extraction** | Rewrite **Abstract** and **§7 Conclusion** using only `EVIDENCE-LOCKED` metrics; audit every claim against `CLAIMS_MATRIX.md`; strip `META_GUIDE`; export to 2-column LaTeX (`paper/main.tex`). | All sections `EVIDENCE-LOCKED`; `CLAIMS_MATRIX.md` 100% checked; ≤2-min demo video recorded. |

---

## 5. Checklist for Converting `paper.md` → Admissions / Workshop Deliverables

* **2–4 Page Research Paper (PDF):** Strip the `META_GUIDE` block, convert Markdown + BibTeX from `LITERATURE.md` to IEEE/ACM/arXiv 2-column LaTeX, verify every table fits column width cleanly.
* **MIT Maker Portfolio / Research Supplement:** Pull the evolution story (Attempt 1 failures → final architecture) from `DEVLOG.md` + `evidence/visuals/`, pair with Figure 1, Figure 2, and a ≤2-minute unedited demo showing compression + instant zero-AI decompression + `SHA-256` match.
* **1-Page Resume:** Extract 2–3 crisp metric bullets *strictly* from `EVIDENCE-LOCKED` rows in Section 5 (never from `DRAFT` text).

<!-- ====================================================================== -->
<!-- META_GUIDE_END                                                         -->
<!-- ====================================================================== -->

# Amortized Algorithmic Compression: Two-Part MDL Program Synthesis with Sandboxed Zero-AI Decompression

**Author:** `[Your Name]`  
**Date:** `[Living Draft — Started December 2026]`  
**Repository & Reproducibility Artifacts:** `[GitHub URL — Add when public]`  
**Live Browser Decompressor (Wasm):** `[URL — Optional Phase 2+]`

---

## Abstract

> `[STATUS: SKELETON — Write final abstract ONLY after Phase 3–4 benchmarks are locked in evidence/runs/.]`

Classical lossless compressors (`zstd`, `lzma`, `brotli`) exploit surface-level byte repetition but cannot discover underlying mathematical or generative laws. Conversely, recent Large Language Model (LLM) compressors paired with arithmetic coding (*Delétang et al., 2024; FineZip, 2024*) achieve strong compression ratios across modalities, but require multi-gigabyte neural models, GPU compute, and fragile floating-point determinism *at decompression time*. Recent exact code-generation approaches (*The KoLMogorov Test, 2025*) remove the neural decompressor but collapse on noisy real-world files because they require 100% exact program reproduction without an error channel.

In this work, we present **The Kolmogorov File Compressor**, an asymmetric lossless compression framework grounded in two-part Minimum Description Length (MDL). At compression time, a hybrid classical-and-LLM synthesis engine analyzes file statistics and iteratively synthesizes a compact *approximate* generative program targeting a tiny, deterministic, fuel-metered bytecode virtual machine (fixed size $C = \text{[TBD]}$ KB). Deviations between the generated prediction and the original bytes are stored via an entropy-coded residual stream, guaranteeing 100% bit-exact lossless reconstruction (`SHA-256` verified) while automatically falling back to standard compression whenever no net MDL savings exist. Across a four-tier benchmark explicitly separating known constants, freshly seeded unseen procedural laws with noise, real-world structured data, and incompressible negative controls, our system achieves `[PENDING: EXP-XXX]` compression relative to `zstd -19` on `[PENDING: target tiers]` while decompressing at `[PENDING: MB/s]` with zero AI, `[PENDING: RAM]` memory, and provable termination bounds—while transparently documenting where dictionary codecs still dominate.

---

## 1. Introduction

> `[STATUS: DRAFT — Re-verify contribution bullets against CLAIMS_MATRIX.md in Phase 4.]`

Lossless data compression underpins modern storage, networking, and scientific archiving, yet mainstream compressors—such as `DEFLATE` (`gzip`), `LZMA` (`xz`), `Brotli`, and `Zstandard` (`zstd`)—operate almost exclusively on surface-level statistical redundancy: matching copied substrings and assigning shorter prefix codes to frequent symbols. When a file is generated by a concise mathematical, algorithmic, or procedural rule whose byte stream appears statistically uniform (e.g., digits of $\pi$, deterministic chaotic recurrences, structured telemetry obeying physical equations, or pseudorandom/procedural tables), dictionary compressors fail to shrink it meaningfully.

In principle, Algorithmic Information Theory defines the ultimate compression limit via **Kolmogorov complexity** $K(x)$: the length of the shortest program that outputs $x$ and halts [Kolmogorov, 1965; Li & Vitányi, 2008]. Although $K(x)$ is uncomputable, two recent waves of research have attempted to approximate it with neural networks—and hit opposite walls:

1. **The Symmetric Decompression Wall (Neural Arithmetic Coding):** Delétang et al. [2024] showed that foundation LLMs paired with arithmetic coding act as powerful general-purpose compressors, and systems like `NNCP`, `ts_zip`, `LLMZip` [Valmeekam et al., 2023], and `FineZip` [Mittu et al., 2024] demonstrated strong text compression ratios. However, anyone opening the archive must run the *exact same multi-gigabyte model* with bit-identical floating-point execution—costing hours per 10 MB on consumer hardware or requiring flagship GPUs just to unzip a file.
2. **The Exact-Match Cliff (Pure Code-Generation Compression):** Yoran et al. [2025] introduced *The KoLMogorov Test*, prompting code-generating LLMs (and fine-tuned `SeqCoder-8B`) to write the shortest program that reproduces a sequence directly. While eliminating neural decompression on synthetic rules, demanding 100% exact program output causes near-total collapse on noisy real-world sequences (88%–99% of audio-MFCC test cases fail within the first 16 characters).

**Our Core Thesis:** Practical algorithmic compression should be **asymmetric and two-part**. Intelligence (classical symbolic search + iterative LLM program synthesis) is spent *once* at compression time to discover an *approximate* generative law $p$; an entropy-coded residual stream $r$ absorbs real-world noise and exceptions; and decompression executes $p$ inside a tiny, strictly deterministic, fuel-metered sandbox with **zero AI**.

### Contributions
1. **Two-Part MDL Program-Synthesis Architecture:** A unified lossless compression pipeline combining statistical profiling, classical symbolic detectors, and an iterative LLM feedback loop that optimizes exact two-part bit length $L(\text{header}) + L(p) + L(r \mid p)$ with automatic fallback.
2. **Safe, Deterministic Zero-AI Decompressor & Archive Format:** A self-contained binary format (`.kol`) and memory-safe, zero-syscall, fuel-metered virtual machine (fixed size $C = \text{[TBD]}$) engineered to eliminate both floating-point cross-platform drift and executable-archive vulnerabilities (e.g., *FORCEDENTRY* / zip bombs).
3. **Contamination-Aware 4-Tier Evaluation & Honest Negative Results:** A reproducible benchmark protocol distinguishing pretraining-memorizable constants (Tier 1) from freshly generated unseen algorithmic laws with noise (Tier 2), real-world empirical data (Tier 3), and incompressible negative controls (Tier 4), evaluated across size, compression-vs-decompression asymmetry, and ablations (`[PENDING: Phase 3]`).

---

## 2. Theoretical Background & Problem Formulation

> `[STATUS: DRAFT — Fill exact VM constant C and finalize residual group operator in Phase 0–1.]`

### 2.1 From Uncomputable $K(x)$ to Resource-Bounded Two-Part MDL
Let $x \in \{0,1\}^{8N}$ be an input file of $N$ bytes, and let $U$ be a fixed deterministic virtual machine (our decompressor). True Kolmogorov complexity $K_U(x) = \min \{|p| : U(p) = x\}$ is uncomputable [Kolmogorov, 1965]. Following Levin's time-bounded complexity $Kt(x)$ and Rissanen's two-part Minimum Description Length (MDL) principle [Rissanen, 1978], we instead seek a fuel-bounded program $p$ (executing within at most $T_{\max}(N)$ VM steps) that produces an approximate byte stream $\hat{x} = U(p, N)$ minimizing total archive bit-length:

$$L_{\text{total}}(x; p) = L_{\text{hdr}} + L_{\text{prog}}(p) + L_{\text{res}}\!\big(x \ominus \hat{x}\big)$$

where:
* $L_{\text{hdr}}$ is the fixed archive header overhead (magic bytes, format version, $N$, mode flag, `SHA-256` checksum, and section lengths),
* $L_{\text{prog}}(p)$ is the encoded byte size of the synthesized VM bytecode $p$ (compressed if beneficial),
* $r = x \ominus \hat{x}$ is an invertible byte-wise residual transform (e.g., bitwise XOR $x_i \oplus \hat{x}_i$ or modular arithmetic difference $(x_i - \hat{x}_i) \bmod 256$), and
* $L_{\text{res}}(r)$ is the compressed length of the residual stream under a fast deterministic entropy/dictionary backend (e.g., `zstd` or rANS).

Reconstruction is guaranteed bit-exact for *any* fuel-terminating program $p$, because:
$$x = \hat{x} \oplus r \quad \text{(or } (\hat{x}_i + r_i) \bmod 256\text{)}$$
even if $\hat{x}$ predicts only a fraction of $x$ accurately.

### 2.2 Honest Accounting of the Additive Constant $C$ & The No-Oracle Rule
Because $K_U(x)$ depends on the choice of universal machine $U$, hiding dataset-specific logic inside $U$ invalidates compression comparisons. We enforce two strict accounting invariants throughout this work:
1. **Explicit Constant Reporting:** We report the compiled size of our deterministic decompressor alongside all archive measurements (mirroring Hutter Prize discipline). As of Phase 0 (`EXP-000`, commit `3b830e7`), our stripped native Windows x86-64 CLI decompressor (`kol-cli.exe`, containing `KolVM`, CORDIC math, rANS + Sparse RLE residual decoders, and `SHA-256`) compiles to **$C_{\text{cli\_native}} = 199,680$ bytes (195.00 KB)**, while the core `#![no_std]` library (`kol-core`) takes only a single external dependency (`sha2`). Pure `wasm32` core size $C_{\text{wasm}}$ will be reported separately once compiled.
2. **No-Oracle Rule:** The VM instruction set contains only general-purpose arithmetic, bitwise, control-flow, memory, and standard recurrence/signal primitives (`[ref: THEORY.md]`). No dataset-specific constants or built-in generators (e.g., built-in $\pi$ or domain templates) are permitted.

### 2.3 Incompressibility Bound & Mandatory Fallback
By the Pigeonhole Principle, for any lossless encoder, at least $1 - 2^{-k}$ of all $N$-byte files cannot be compressed by $k$ bits. When input data is encrypted, cryptographic noise, or already entropy-coded, no short program $p$ can reduce $L_{\text{res}}(x \ominus \hat{x})$ enough to pay for $L_{\text{prog}}(p)$. Our archive format therefore defines a fallback mode (`MODE_ZSTD` / `MODE_RAW`) selected whenever:
$$\min_{p} L_{\text{total}}(x; p) \ge \min\!\big(L_{\text{hdr}} + L_{\text{zstd}}(x),\; L_{\text{hdr}} + |x|\big)$$
bounding worst-case expansion on incompressible data to a constant $L_{\text{hdr}}$ bytes.

---

## 3. Related Work & The Exact Research Gap

> `[STATUS: DRAFT — Grounded in verified citations from LITERATURE.md. Update only if adding newly discovered papers.]`

Prior work attempting to surpass classical dictionary compression falls into four main families, each leaving a distinct gap that motivates our system (summarized in `LITERATURE.md`).

### 3.1 Context-Mixing and Neural Arithmetic Coding
Statistical context-mixing engines such as `cmix` and its Hutter Prize derivatives (`starlit`, `fx-cmix`, and `fx2-cmix-T`, which reached 100.4 MB on the 1 GB `enwik9` corpus in July 2026) achieve extraordinary text ratios (~0.80 bpc) but impose symmetric multi-hour CPU execution and ~10–32 GB RAM requirements for decompression.

Recently, **Language Modeling Is Compression** [Delétang et al., ICLR 2024] demonstrated that foundation LLMs (Chinchilla 70B) paired with arithmetic coding compress text, images, and audio competitively—yet explicitly documented three walls: (i) when model weights are counted in the *adjusted compression rate*, giant models lose on small/medium files; (ii) finite context windows limit long-range structure; and (iii) compute/energy cost is prohibitive. Practical LLM compressors such as `LLMZip` [Valmeekam et al., 2023] (~9.5 days per 10 MB), `FineZip` [Mittu et al., 2024] (~54× faster via LoRA online memorization and dynamic context sizing, yet still ~4 hours per 10 MB), and Fabrice Bellard's `NNCP` and `ts_zip` (~1 MB/s on an RTX 4090) all retain **symmetric neural decompression** and face severe **floating-point non-determinism** hazards: minor GPU/CUDA rounding shifts desynchronize arithmetic decoding and corrupt the file. Our design breaks this symmetry by moving AI strictly to compression time.

### 3.2 Direct Code-Generation Compression
Closest to our philosophy, **The KoLMogorov Test** [Yoran et al., 2025] prompts LLMs (GPT-4o, Llama-3.1-405B) and a fine-tuned specialist (`SeqCoder-8B`) to output the shortest program reproducing a sequence directly. Crucially, while `SeqCoder-8B` beat `gzip` on synthetic rule distributions (~0.38 compression rate), flagship models and `SeqCoder` alike **collapsed on noisy real-world sequences** (with 88%–99% of audio-MFCC test cases introducing errors within the first 16 characters) and struggled with loop/chunk boundary bugs. Because our framework pairs synthesized programs with an entropy-coded residual channel, imperfect recipes still yield strictly lossless compression and provide smooth MDL feedback for iterative search.

### 3.3 Domain-Specific Program Synthesis, Graph Codecs & Predictive-Residual Schemes
Several modern systems achieve fast zero-AI lossless decompression via structured pipelines: **Brevis** [Shi et al., 2026] synthesizes reversible-operator DSL programs via bounded A* search for ML model checkpoints (~34% reduction, multi-GB/s decode), but is specialized to tensor layouts and experiences exponential search-time growth beyond tiny expansion budgets. **Meta OpenZL** [2025] embeds a self-describing DAG of typed codecs inside each archive for universal decoding, but relies on human-authored layout schemas (SDDL) rather than autonomous rule discovery. Classical predictive-residual codecs—such as **ALP** for IEEE-754 doubles [Afroozeh et al., SIGMOD 2024], `FLAC`, `PNG`, and grammar compressors (`Sequitur`, `Re-Pair`)—rely on fixed predictor families or exact string concatenation. By contrast, we synthesize *per-file algorithmic predictors* inside a general-purpose VM.

### 3.4 Overfitted Per-File Neural Codecs & Symbolic Regression
Overfitted neural codecs like **COIN** [Dupont et al., 2021] and **COOL-CHIC** [Ladune et al., 2023] demonstrate the power of asymmetric per-file optimization with lightweight decoding (~1,000–2,000 MACs/pixel), but target *lossy* continuous media; MLP spectral bias and weight quantization hinder exact lossless discrete recovery. Symbolic regression frameworks like **PySR** [Cranmer, 2023] and **LLM-SR** [Shojaee et al., 2024] show that pairing LLM structural priors with fast numerical fitting vastly outperforms blind evolutionary search—an insight we adapt—yet stop at lossy equations without binary archiving, residual coding, or sandboxed execution.

### 3.5 Security of Executable Archive Formats
Embedding computation inside compressed formats carries well-documented security risks: **FORCEDENTRY** (`CVE-2021-30860`) [Beer & Groß, 2021] chained ~70,000 JBIG2 compression refinement segments to build a Turing-complete virtual CPU inside a PDF image decoder for a zero-click exploit, while Fifield [2019] demonstrated a non-recursive 10 MB zip bomb expanding to 281 TB. Unlike ad-hoc script execution, we design our decompressor around strict memory isolation, zero syscalls, deterministic integer/fixed-point execution, and hard fuel/output ceilings.

---

## 4. System Architecture & Method

> `[STATUS: §4.1–§4.2 EVIDENCE-LOCKED (EXP-000, commit 3b830e7); §4.3–§4.4 SKELETON pending Phases 1–2. Add Figure 1 from evidence/visuals/.]`

### 4.1 Deterministic Sandboxed Virtual Machine (`KolVM` v0.1)
To eliminate both floating-point cross-platform drift and executable-archive security flaws (*FORCEDENTRY* / zip bombs), we implemented `KolVM` inside `crates/kol-core` as a strictly `#![no_std]`, `#![forbid(unsafe_code)]` register virtual machine in Rust with zero OS syscalls, zero host FFI, and only `sha2` as an external crate dependency (`EXP-000`, commit `3b830e7`):
* **Architecture & ISA:** 16 signed 64-bit registers (`r0..r15`), a bounded scratchpad (`max_scratch_words = 4,096`, 32 KB), and **31 general-purpose opcodes** (`0x00..=0x1E`, full table in `THEORY.md`) covering wrapping integer arithmetic, bitwise ops, signed/Euclidean div-mod, conditional jumps, scratchpad memory, `EMIT_U8`/`EMIT_I32LE`, and **DAG-enforced cross-channel causal reads** (`READ_CH_U8`, `READ_CH_I32LE`, which strictly trap if a program attempts to read `ch_idx >= current_channel`).
* **Bit-Exact Non-FPU Fixed-Point Math (`I32F32`):** All non-linear math (`FX_MUL`, `FX_DIV`, `FX_SIN`, `FX_COS`, `FX_SQRT`) executes via pure integer `i64`/`i128`/`u128` arithmetic—using exact quadrant range-reduction into $[-\pi/2, \pi/2]$ paired with a 32-iteration integer CORDIC table (verified $< 64$ ULPs, i.e., $< 1.5 \times 10^{-8}$ error) and bit-by-bit integer `isqrt`. Zero hardware FPU or host `libm` calls are invoked, ensuring identical output across x86-64, ARM64, and `wasm32`.
* **Fuel & Output Safety Bounds:** Every executed instruction decrements a caller-bounded fuel counter (default $F_{\max}(N) = 64N + 100{,}000$), trapping infinite loops cleanly with `VmError::OutOfFuel`. Output writes are checked against exact declared channel lengths (`VmError::OutputLimitExceeded`), and archive headers exceeding caller `max_output_bytes` (default 256 MB) are rejected *before* allocation.

### 4.2 Self-Contained Binary Archive Format (`.kol` v1)
Each `.kol` v1 archive (`spec/FORMAT.md`) begins with a **fixed 52-byte little-endian header**: 4-byte magic (`KOL1`), 1-byte version (`0x01`), 1-byte mode (`0x00 MODE_RAW_FALLBACK`, `0x01 MODE_PROGRAM_RESIDUAL`; `0x02 MODE_ZSTD_FALLBACK` reserved for Phase 1), 1-byte structural lift ID (`0x00 LIFT_NONE`, `0x01 LIFT_FIXED_STRIDE`), 1-byte channel count $M \in [1, 64]$, 8-byte `original_size`, **32-byte `SHA-256` integrity digest**, and 4-byte lift metadata.
* Under `MODE_RAW_FALLBACK`, raw original bytes immediately follow the header (exact worst-case expansion **+52 bytes** on incompressible inputs, verified in `EXP-000`).
* Under `MODE_PROGRAM_RESIDUAL`, $M$ sequential channel blocks store `channel_len`, `elem_width` (1, 2, or 4 bytes), `residual_codec_id`, `KolVM` bytecode, and encoded residual payload. Channels decode in strict ascending order so Channel $c$ may predict directly from bit-exact reconstructed Channels $0 \dots c-1$. After unlifting, `SHA-256(output)` is unconditionally verified against the header digest.

### 4.3 Residual Encoding & Fallback Selection
In Phase 0 (`EXP-000`), `kol-core` races four `#![no_std]` deterministic residual codecs per channel and embeds the strictly smallest payload:
1. `0x00 EXACT_ZERO`: 0 residual bytes when prediction matches bit-for-bit.
2. `0x01 SPARSE_RLE_PATCH`: varint `(zero_run, zigzag_delta)` pairs optimal for ultra-sparse diverse outliers.
3. `0x02 MOD_ZIGZAG_RANS`: modular element deltas mapped via ZigZag (and LEB128 for 16/32-bit widths) into a compact `#![no_std]` byte-aligned rANS coder (scale $2^{12} = 4096$, bounded pre-allocation cap).
4. `0x03 RAW_MOD_DELTA`: raw fallback for tiny channels.
* `[TBD: Phase 1 — Add optional 0x04 MOD_DELTA_ZSTD and MODE_ZSTD_FALLBACK behind feature flag, and benchmark all residual codecs against zstd -19 across Tiers 1–4.]`

### 4.4 The Asymmetric "AI Detective" Synthesis Pipeline
> `[Figure 1 Placeholder — evidence/visuals/fig1_architecture.png: Left side = Offline Compressor (Profiler → Classical Baseline → Iterative LLM Synthesizer ↔ Sandboxed VM + MDL Scorer → Residual Coder); Right side = Zero-AI Decompressor (.kol → Fuel-Metered VM + Residual Patcher → SHA-256 Verified Output).]`

#### 4.4.1 Statistical Profiler
* `[TBD: Phase 2 — Describe compact features extracted from raw input before prompting: byte histogram, Shannon entropy, lag-k autocorrelation, dominant FFT frequencies, finite-difference order decay, periodicity/stride detection, and structured prefix/middle/tail hex/numeric slices.]`

#### 4.4.2 Phase 1 Classical Symbolic Baseline (Non-AI)
* `[TBD: Phase 1 — Describe deterministic, zero-LLM predictors (constant/linear/polynomial fit, linear recurrence/LFSR detection, periodic/FFT template) that run in milliseconds and serve both as a fast initial guess and as the non-AI ablation baseline.]`

#### 4.4.3 Phase 2 Iterative LLM MDL Feedback Loop
* `[TBD: Phase 2 — Document exact synthesis loop: Candidate generation (prompt vX) → VM syntax/fuel check → Exact MDL cost L(p) + L(r | p) → Residual error diagnostics (top mismatch indices, residual histogram, local drift) → Iterative refinement for K rounds → Best-of-K selection vs. fallback.]`

---

## 5. Experimental Setup & Evaluation

> `[STATUS: SKELETON — Populate strictly from immutable JSON/CSV logs in evidence/runs/. Never paste unverified estimates.]`

### 5.1 Experimental Environment & 4-Tier Contamination-Aware Benchmark
* **Hardware & Toolchain Fingerprint:** `[PENDING: copy exact summary from evidence/env.txt — CPU, RAM, OS, Rust/Python versions, zstd/xz/brotli versions, exact LLM model ID & snapshot date]`
* **Baselines Compared:** `gzip -9`, `bzip2 -9`, `xz -9`, `brotli -11`, `zstd -19`, **Ours (Classical Non-AI Baseline)**, **Ours (Full Hybrid AI + Residual)**, and (where applicable) literature reference numbers for neural/LLM compressors.

**Table 1: Four-Tier Evaluation Corpus (Separating Memorization from Genuine Discovery)**

| Tier | Category | Example Files / Generators | Purpose in Evaluation | Total Size | Dataset Script / Checksum |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Tier 1** | Known Mathematical Constants | Digits of $\pi$, $e$, primes, Fibonacci | Sanity check *(explicitly flagged as memorization-susceptible)* | `[PENDING]` | `[PENDING]` |
| **Tier 2** | **Unseen Procedural Laws + Noise** | Freshly seeded recurrences, custom LFSRs, multi-sine + sparse bit-flips, piecewise polynomials + Gaussian noise | **Primary proof of genuine rule discovery** (zero web contamination) | `[PENDING]` | `[PENDING]` |
| **Tier 3** | Real-World Structured Data | Sensor/weather telemetry, ECG/waveforms, structured logs, Silesia/Canterbury subsets | Evaluates real-world applicability + residual tolerance | `[PENDING]` | `[PENDING]` |
| **Tier 4** | Adversarial & Negative Controls | Cryptographic RNG, pre-compressed `.zst`/`.jpg`, unstructured natural prose | Verifies theoretical limits, honest failure cases, and minimal fallback overhead | `[PENDING]` | `[PENDING]` |

### 5.2 Primary Compression Ratio & MDL Bit-Budget Results

**Table 2: Total Compressed Size (Bytes) & Compression Ratio vs. Standard Baselines** *(Fixed VM Size $C = \text{[TBD]}$ bytes reported separately)*

| Dataset (Tier) | Raw (B) | `gzip -9` | `xz -9` | `zstd -19` | `brotli -11` | Ours: Classical | **Ours: Full (Hdr + Prog + Res)** | Gain vs `zstd -19` | `SHA-256` Exact? | Evidence ID |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `[PENDING: Tier 1]` | — | — | — | — | — | — | — | — | — | `EXP-XXX` |
| `[PENDING: Tier 2]` | — | — | — | — | — | — | — | — | — | `EXP-XXX` |
| `[PENDING: Tier 3]` | — | — | — | — | — | — | — | — | — | `EXP-XXX` |
| `[PENDING: Tier 4]` | — | — | — | — | — | — | — | — | — | `EXP-XXX` |

> `[Figure 2 Placeholder — evidence/visuals/fig2_mdl_breakdown.png: Stacked bar chart showing Header vs. Program vs. Residual bytes across Tiers 1–4 compared to zstd -19.]`

### 5.3 Compression vs. Decompression Asymmetry (Pareto Frontier)

**Table 3: Asymmetric Compute, Latency, Memory & Cost Breakdown**

| Method | Compress Time | Compress API / Compute Cost | Decompress Time | Decompress Throughput | Decompress Peak RAM | Requires GPU / AI to Unzip? | Evidence ID |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `zstd -19` | `[PENDING]` | \$0 | `[PENDING]` | `[PENDING]` | `[PENDING]` | No | `EXP-XXX` |
| Ours (Classical) | `[PENDING]` | \$0 | `[PENDING]` | `[PENDING]` | `[PENDING]` | No | `EXP-XXX` |
| Ours (Hybrid AI) | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | `[PENDING]` | **No** | `EXP-XXX` |
| `FineZip` *(lit. ref.)* | ~4 hrs / 10 MB | GPU compute | Symmetric (GPU) | — | Multi-GB VRAM | **Yes** | Mittu et al. [2024] |

> `[Figure 3 Placeholder — evidence/visuals/fig3_asymmetry_pareto.png: Log-scale scatter plot of Decompression Throughput vs. Compression Ratio across baselines and our system.]`

### 5.4 Ablation Studies

**Table 4: Component Ablation on Tier-2 (Unseen Noisy Laws) & Tier-3 (Real-World Data)**

| Ablation Variant | Avg Ratio (Tier 2) | Avg Ratio (Tier 3) | Exact-Match Collapse Rate | Key Finding | Evidence ID |
| :--- | :---: | :---: | :---: | :--- | :---: |
| Exact Synthesis Only (No Residuals, *KoLMogorov Test* style) | `[PENDING]` | `[PENDING]` | `[PENDING]` | Quantifies exact-match cliff | `EXP-XXX` |
| Single-Shot LLM + Residuals (No Iterative Feedback) | `[PENDING]` | `[PENDING]` | 0% (lossless) | Measures value of MDL feedback loop | `EXP-XXX` |
| Raw Hex Prefix Only (No Statistical Profiler) | `[PENDING]` | `[PENDING]` | 0% (lossless) | Measures value of FFT/diff/autocorr stats | `EXP-XXX` |
| XOR Residual vs. Modular Delta Residual | `[PENDING]` | `[PENDING]` | 0% (lossless) | Compares residual sparsity/entropy | `EXP-XXX` |
| Classical Symbolic Baseline Only (No LLM) | `[PENDING]` | `[PENDING]` | 0% (lossless) | Isolates LLM's net contribution | `EXP-XXX` |

---

## 6. Security Analysis, Failure Modes & Limitations

> `[STATUS: SKELETON — Populate honestly after Phase 3–4 fuzzing, cross-platform tests, and error analysis.]`

### 6.1 Sandbox Security & Resource-Exhaustion Evaluation
* `[PENDING: Phase 4 — Report results of adversarial test suite: infinite-loop programs caught by fuel metering, OOM allocations blocked, invalid opcode rejection, and non-recursive output-bomb tests enforcing header max_output_bytes.]`

### 6.2 Cross-Platform Bit-Exact Determinism Verification
* `[PENDING: Phase 4 — Report byte-for-byte SHA-256 verification across OS/CPU targets (e.g., Windows x86-64, Linux x86-64, ARM64 / Wasm browser runtime) and document any determinism bugs discovered and fixed during development.]`

### 6.3 Negative Results: Where Our Approach Loses
* `[PENDING: Phase 3–4 — Explicitly document datasets where zstd -19 / xz -9 / brotli -11 beat our compressor (e.g., unstructured natural English prose, encrypted files, heterogeneous binary blobs without global mathematical laws, tiny files < 1 KB where header + program overhead dominates). Show exact fallback overhead in bytes.]`

### 6.4 Synthesis Cost, Memorization Bias & Practical Deployment Regime
* **Economic Regime:** Because offline synthesis incurs seconds of compute and/or API cost, our approach is *not* a replacement for real-time streaming compressors (`lz4`, `zstd -3`). It targets **write-once, read-many** regimes (scientific dataset publishing, archival storage, firmware/edge distribution, procedural assets) where storage/bandwidth savings amortize over thousands of zero-AI decompressions.
* **VM Expressiveness Ceiling ($C$):** Files whose true generative law requires primitives outside our fixed VM ISA cannot be expressed concisely without inflating $C$.
* **AI Synthesis Failure Modes:** `[PENDING: Phase 2–4 — Categorize actual LLM failure modes observed in evidence/traces/: syntax errors, fuel timeouts, off-by-one indexing drift, overfitting noise, and memorization bias on Tier 1 vs. Tier 2.]`

---

## 7. Future Work & Conclusion

> `[STATUS: DRAFT — Finalize Conclusion once Phase 4 results are locked. Full roadmap tracked in future.md.]`

### 7.1 Future Work
1. **Fine-Tuned Local Specialist Synthesizer (LoRA):** Train a compact 1.5B–7B coding model on synthetic `(file statistics → verified VM program)` traces from Tier 2 to eliminate API cost and compare local specialist vs. frontier LLM synthesis (`future.md`, Approach 3).
2. **Hybrid Multi-Law Chunking:** Segment heterogeneous files so each chunk selects its own local recipe or standard `zstd` fallback rather than forcing one global formula.
3. **Zero-Install WebAssembly Decompressor:** Compile the deterministic Rust VM to Wasm for instant browser-based verification and inspection.
4. **Comparison Against Overfitted Neural Codecs (INR):** Empirically map the boundary where symbolic bytecode outperforms tiny per-file neural networks (`COOL-CHIC` / `COIN` + residuals) across discrete vs. continuous modalities.

### 7.2 Conclusion
`[PENDING: Phase 5 — 1 crisp paragraph summarizing verified results, honest boundaries, and why two-part MDL program synthesis + sandboxed zero-AI decompression opens a practical middle ground between classical byte zippers and neural arithmetic coding.]`

---

## 8. References

*Detailed annotations and BibTeX entries are maintained in `LITERATURE.md`.*

1. Afroozeh, A., Kuffó, L., & Boncz, P. (2023/2024). *ALP: Adaptive Lossless Floating-Point Compression.* Proc. ACM Management of Data (PACMMOD Vol. 1, No. 4 / SIGMOD '24).
2. Beer, I., & Groß, S. (2021). *A deep dive into an NSO zero-click iMessage exploit: Remote Code Execution (FORCEDENTRY / CVE-2021-30860).* Google Project Zero.
3. Bellard, F. *NNCP & ts_zip: Lossless Data Compression with Neural Networks.* (`bellard.org/nncp/`).
4. Bowers, M., et al. (2023). *Top-Down Synthesis for Library Learning (Stitch).* Proc. ACM Programming Languages (POPL).
5. Cranmer, M. (2023). *Interpretable Machine Learning for Science with PySR and SymbolicRegression.jl.* arXiv:2305.01582.
6. Delétang, G., et al. (2024). *Language Modeling Is Compression.* International Conference on Learning Representations (ICLR), arXiv:2309.10668.
7. Dupont, E., et al. (2021). *COIN: COmpression with Implicit Neural representations.* ICLR Workshop on Neural Compression.
8. Ellis, K., et al. (2021). *DreamCoder: Bootstrapping Inductive Program Synthesis with Wake-Sleep Library Learning.* PLDI.
9. Fifield, D. (2019). *A better zip bomb.* 13th USENIX Workshop on Offensive Technologies (WOOT).
10. Hutter Prize / `cmix` & `fx2-cmix-T` (Knoll; Ivanov, 2026). *Human Knowledge Compression Contest.* (`prize.hutter1.net`).
11. Kolmogorov, A. N. (1965). *Three approaches to the quantitative definition of information.* Problems of Information Transmission, 1(1), 1–7.
12. Ladune, T., et al. (2023). *COOL-CHIC: Coordinate-based Low Complexity Hierarchical Image Codec.* ICCV.
13. Larsson, N. J., & Moffat, A. (2000). *Off-line Dictionary-Based Compression (Re-Pair).* Proceedings of the IEEE, 88(11), 1722–1732.
14. Li, M., & Vitányi, P. (2008). *An Introduction to Kolmogorov Complexity and Its Applications* (3rd ed.). Springer.
15. Meta (2025). *OpenZL: Format-Aware Compression Framework.* (`openzl.org`).
16. Mittu, F., et al. (2024). *FineZip: Pushing the Limits of Large Language Models for Practical Lossless Text Compression.* arXiv:2409.17141.
17. Nevill-Manning, C. G., & Witten, I. H. (1997). *Identifying Hierarchical Structure in Sequences: A Linear-Time Algorithm (Sequitur).* JAIR, 7, 67–82.
18. Rissanen, J. (1978). *Modeling by shortest data description.* Automatica, 14(5), 465–471.
19. Shi, J., et al. (2026). *Lossless Tensor Compression as Program Synthesis (Brevis).* arXiv:2608.02162.
20. Shojaee, P., et al. (2024). *LLM-SR: Scientific Equation Discovery via Programming with Large Language Models.* arXiv:2404.18400.
21. Valmeekam, C. S. K., et al. (2023). *LLMZip: Lossless Text Compression using Large Language Models.* arXiv:2306.04050.
22. Yoran, O., Zheng, K., Gloeckle, F., Gehring, J., Synnaeve, G., & Cohen, T. (2025). *The KoLMogorov Test: Compression by Code Generation.* arXiv:2503.13992.
23. Zenil, H., et al. (2018). *A Decomposition Method for Global Evaluation of Shannon Entropy and Local Estimations of Algorithmic Complexity (BDM).* Entropy, 20(8), 605.

---

## Appendix: Paper Revision Changelog

> **Rule for Future Sessions:** Append one concise line here after every edit to `paper.md`.

| Version | Date | Author / Session | Summary of Changes | Evidence Linked |
| :--- | :--- | :--- | :--- | :--- |
| `v0.1` | 2026-12-09 | Initial Setup & Deep Research | Created living paper skeleton, multi-session AI continuation guide, milestone editing playbook, theoretical formulation (§2), verified 2026 Related Work (§3), and 4-tier evaluation tables (§5). | `LITERATURE.md`, `future.md` |
| `v0.1.1` | 2026-12-09 | Architecture Brainstorm | Added `PROPOSED_SOLUTION.md` (7 architectural breakthroughs, `KolVM`/`KolLang` blueprint, 12-week plan) to the AI Session Boot Protocol; §4 remains `SKELETON` pending ADR lock-in (`DECISIONS.md`). | `PROPOSED_SOLUTION.md` |
| `v0.2` | 2026-12-09 | Phase 0 Build & Verification | Locked §2.2 fixed constant $C_{\text{cli\_native}} = 199,680$ B and populated §4.1–§4.3 (`KolVM` v0.1, `.kol` v1 spec, 4 `#![no_std]` residual codecs) backed by verified `EXP-000` (commit `3b830e7`). | `evidence/runs/EXP-000_phase0_vm.json` |
