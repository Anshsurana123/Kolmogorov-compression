<!-- ====================================================================== -->
<!-- META_GUIDE_START: Strip everything down to META_GUIDE_END on LaTeX/PDF export -->
<!-- ====================================================================== -->

# Editorial & Multi-Session AI Continuation Guide (`paper.md`)

> **READ THIS FIRST (Humans & Future AI Sessions):**
> This file is a **living research paper** for **The Kolmogorov File Compressor**, designed to evolve cleanly alongside implementation and export into a crisp **4-page CS research paper** (LaTeX / PDF) for university admissions (e.g., MIT Maker Portfolio, research supplements) and/or a workshop preprint.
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
7. `EXPERIMENTS.md` & `evidence/runs/` — Raw, immutable benchmark outputs (`EXP-000` through `EXP-008`, `EXP-005b`).
8. `CLAIMS_MATRIX.md`, `failed.md` & `spec/FORMAT.md` — Verified claim-to-evidence links, historical pre-v0.2 red-team audit (`EXP-006`, `EXP-007`), and clean-room verified `.kol` v1/v2 binary format specs.

After reading, tell the user which **Project Phase** the paper is currently in and which specific section(s) you plan to update based on newly completed evidence.

---

## 2. Non-Negotiable Scientific & Admissions Integrity Rules

1. **Zero Fabricated Metrics:** Never invent, estimate, or round up numbers (compression ratios, latency, API costs, RAM usage, pass rates). Every unmeasured slot MUST stay tagged until executed.
2. **Trace Every Number to Immutable Evidence:** Every number written into Section 5 or the Abstract MUST cite its exact experiment ID and raw log path (e.g., `evidence/runs/EXP-008_v2_comprehensive.json`) plus the Git commit SHA in `EXPERIMENTS.md` / `CLAIMS_MATRIX.md`.
3. **Honest Two-Part MDL Accounting:** Always report total archive size as `header + schema/lift + compressed program + compressed residual`—never program size alone—and always report both fixed decompressor sizes ($C_{\text{wasm\_minimal}}$ and $C_{\text{wasm\_full}}$) separately.
4. **No-Oracle Enforcement:** Never add dataset-specific opcodes (e.g., `pi_digits()`) to inflate benchmarks. Every VM opcode and lifter primitive must be general-purpose and documented in `THEORY.md` / `DECISIONS.md`.
5. **Preserve Negative Results:** Never hide datasets where `zstd -19` or `brotli -11` beats our compressor. Document losing cases and historical red-team failures straight in **Section 6 (Security Analysis, Failure Modes & Limitations)**—reviewers and admissions faculty actively look for honest failure analysis.
6. **Separate Memorization, Synthetic Telemetry, and Genuine Real-World Data:** Never conflate Tier 1 known constants ($\pi$, Fibonacci), Tier 2b synthetic IoT simulations, and Tier 3 genuine third-party public datasets (`Open-Meteo`, `PhysioNet MIT-BIH`, `NOAA`, `USGS`).
7. **Keep It Tight (Target: 4 Pages Final):** Dense, jargon-free CS prose + high-signal figures/tables; zero hype adjectives.
8. **Always Update the Dashboard & Changelog:** Every time you edit a paper section, update its status in Section 3 below and append a one-line entry to the **Paper Revision Changelog** at the bottom of this file.

---

## 3. Section Status Dashboard

> **Status Legend:** `SKELETON` (placeholders only) | `DRAFT` (prose written, needs code/results) | `EVIDENCE-LOCKED` (backed by raw logs in `evidence/runs/`) | `FINAL` (polished & verified for export)

| Section | Current Status | Depends On Milestone | Target Word Budget |
| :--- | :--- | :--- | :--- |
| **Abstract** | `EVIDENCE-LOCKED` | All v0.2 metrics verified (`EXP-000`–`EXP-008`, `EXP-005b`) | 180–240 words |
| **1. Introduction & Motivation** | `EVIDENCE-LOCKED` | All contributions verified in `CLAIMS_MATRIX.md` (`CLM-001`–`CLM-010`) | 400–500 words |
| **2. Theoretical Foundations & Formulation** | `EVIDENCE-LOCKED` | Dual $C_{\text{wasm\_minimal}} = 79.61$ KiB / $C_{\text{wasm\_full}} = 141.69$ KiB locked | 400–500 words |
| **3. Related Work & Exact Gap** | `EVIDENCE-LOCKED` | 23 verified citations through late 2026 (`LITERATURE.md`) | 500–650 words |
| **4. System Architecture & Method** | `EVIDENCE-LOCKED` | `KolVM` v0.2, `.kol` v1/v2, universal lifters, 8 residual codecs, `KolLang` v0.2 | 800–1,000 words |
| **5. Experimental Protocol & Evaluation** | `EVIDENCE-LOCKED` | 12-file frozen corpus + 4 genuine 3rd-party datasets + 5-seed + 10 MB + Ablations A–E | 900–1,100 words |
| **6. Security, Failure Modes & Limitations** | `EVIDENCE-LOCKED` | Red-team `BUG-SEC-01..03` fixes, 200k native + 10k Wasm32 fuzz, honest losses | 500–650 words |
| **7. Future Work & Conclusion** | `EVIDENCE-LOCKED` | Ready for LaTeX conversion (`paper/main.tex`) & demo recording | 250–350 words |

---

## 4. Milestone-Triggered Editing Playbook ("When X Happens → Edit Y")

| Project Milestone Completed | Exact Sections of `paper.md` to Update | Required Artifacts / Inputs Before Editing |
| :--- | :--- | :--- |
| **Phase 0–2: VM, Classical, CSV & LLM Loop** | §4.1–§4.4, §5.1–§5.4 (`EXP-000`–`EXP-004b`) | `EXP-000`–`EXP-004b`, `spec/FORMAT.md`, `DECISIONS.md` |
| **Phase 4: Wasm Core & Initial Security Fuzzing** | §2.2, §6.1–§6.2 (`EXP-005`) | `EXP-005_security_fuzz.json`, `wasm_parity_report.json` |
| **Red-Team Audit & v0.2 Remediation (`EXP-006`–`EXP-008`, `EXP-005b`)** | All sections (`v0.6`): dual $C$, universal lifters, AR/delta/Zstd residuals, genuine Tier-3 3rd-party benchmarks, 5-seed variance, 10 MB scaling, 200k+10k fuzzing | `failed.md`, `EXP-006`, `EXP-007`, `EXP-008_v2_comprehensive.json`, `EXP-005b_security_fuzz_v2.json`, `wasm_parity_report.json` |
| **LaTeX Export & Portfolio Deliverables** | Strip `META_GUIDE`, export to 2-column LaTeX (`paper/main.tex`) | All sections `EVIDENCE-LOCKED`; `CLAIMS_MATRIX.md` 100% verified |

---

## 5. Checklist for Converting `paper.md` → Admissions / Workshop Deliverables

* **4-Page Research Paper (PDF):** Strip the `META_GUIDE` block, convert Markdown + BibTeX from `LITERATURE.md` to IEEE/ACM/arXiv 2-column LaTeX, verify every table fits column width cleanly.
* **MIT Maker Portfolio / Research Supplement:** Highlight the authentic engineering arc (`EXP-000` → `EXP-006`/`EXP-007` self-inflicted red-team failure audit → `EXP-008`/`EXP-005b` real-world turnaround) from `DEVLOG.md` + `evidence/visuals/`, paired with the zero-server Wasm X-Ray demo (`web/index.html`).
* **1-Page Resume:** Extract 2–3 crisp metric bullets *strictly* from `VERIFIED` rows in `CLAIMS_MATRIX.md`.

<!-- ====================================================================== -->
<!-- META_GUIDE_END                                                         -->
<!-- ====================================================================== -->

# Amortized Algorithmic Compression: Two-Part MDL Program Synthesis with Sandboxed Zero-AI Decompression

**Author:** Ansh (Independent Research Project)  
**Version:** `v0.6` (`EVIDENCE-LOCKED`, December 2026)  
**Reproducibility & Artifacts:** Full Rust/Python/WebAssembly codebase, `.kol` v1/v2 specification, clean-room decoder, and immutable JSON logs (`evidence/runs/EXP-000`–`EXP-008`, `EXP-005b`) included in workspace.

---

## Abstract

> `[STATUS: EVIDENCE-LOCKED — v0.6, backed by EXP-000 through EXP-008 & EXP-005b.]`

Classical lossless compressors (`zstd`, `lzma`, `brotli`) exploit surface-level byte repetition but cannot discover underlying mathematical or physical generating laws. Conversely, neural arithmetic coders (*Delétang et al., 2024; FineZip, 2024*) require multi-gigabyte models, GPU compute, and fragile floating-point determinism *at decompression time*, while exact code-generation approaches (*The KoLMogorov Test, 2025*) collapse on noisy empirical data because they lack an error channel.

We present **The Kolmogorov File Compressor** (`v0.2`), an asymmetric lossless compression framework grounded in two-part Minimum Description Length (MDL). Offline, a deterministic Signal Microscope, universal `#![no_std]` structural lifters (`GeneralTable` for CSV/TSV/semicolon/fixed-width tables with decimals, ISO-8601 timestamps, and sparse missing sentinels; `FramedBinary` for prefixed headers, Big-Endian, IEEE-754 floats, mixed-width structs, and 12-bit packed ECG frames), classical stationary and non-stationary symbolic solvers (RANSAC/$L_1$ polynomials, progressive horizon-locking multi-harmonic boosting, chirps, damped waves, regime switches, 32/64-bit 2-adic recurrences, and topologically reordered cross-channel causal laws), and an optional closed-loop LLM synthesizer (`KolLang` → `KolVM`) discover compact *approximate* generative programs. Deviations are compressed by racing eight `#![no_std]` residual codecs—including split-escape rANS, delta-ZigZag rANS, DC-invariant differential LPC-AR rANS, and optional Zstd residual/fallback—guaranteeing 100% bit-exact `SHA-256` reconstruction inside a memory-safe, zero-`unsafe`, fuel-metered virtual machine (`KolVM` v0.2). We report dual transparent WebAssembly footprints: **$C_{\text{wasm\_minimal}} = 81{,}517$ bytes (79.61 KiB)** for pure zero-Zstd decoding and **$C_{\text{wasm\_full}} = 145{,}090$ bytes (141.69 KiB)** including pure-Rust `ruzstd`. After a self-conducted red-team audit (`EXP-006`/`EXP-007`) exposed three panic PoCs and 0/4 raw wins on third-party public datasets, our v0.2 architecture achieves **9/9 structured wins** on the frozen 12-file corpus (**1.02×–483.01×** over the strongest of `zstd-19`, `xz-9`, `brotli-11`, `Col-Delta-1/2+Shuf+zstd`, `LPC4+Shuf+zstd`, and `Parquet v2` even under pure $C_{\text{minimal}}$), **4/4 raw wins** on genuine third-party public data (`Open-Meteo` weather, `PhysioNet MIT-BIH` ECG, `NOAA` ocean buoy, `USGS` earthquakes: **1.23×–2.86× vs. `zstd-19`**, **1.12×–2.21× vs. `xz-9`** at **16.4–19.7 MB/s** under $C_{\text{full}}$, and **4/4 columnar wins of 1.28×–1.65×** over domain baselines even under pure $C_{\text{minimal}}$), **3.60×** savings over `zstd-19` at 10 MB scale, **0 panics across 200,000 native + 10,000 Wasm32 fuzz inputs**, and honest negative results on prose, text-heavy raw CSVs under $C_{\text{minimal}}$, and lightweight-LLM synthesis limits.

---

## 1. Introduction

> `[STATUS: EVIDENCE-LOCKED — Every contribution below maps 1-to-1 to VERIFIED claims CLM-001..CLM-010 in CLAIMS_MATRIX.md.]`

Lossless data compression underpins modern storage, networking, and scientific archiving, yet mainstream compressors—such as `DEFLATE` (`gzip`), `LZMA` (`xz`), `Brotli`, and `Zstandard` (`zstd`)—operate almost exclusively on surface-level statistical redundancy: matching copied substrings and assigning shorter prefix codes to frequent symbols. When a file is generated by a concise mathematical, algorithmic, or physical rule whose byte stream exhibits high surface entropy or long-range nonlinear structure (e.g., deterministic chaotic recurrences, multi-harmonic telemetry, coupled physical channels, or scientific tables), dictionary compressors fail to approach the true generating complexity.

In principle, Algorithmic Information Theory defines the ultimate lossless limit via **Kolmogorov complexity** $K(x)$: the length of the shortest program that outputs $x$ and halts [Kolmogorov, 1965; Li & Vitányi, 2008]. Although $K(x)$ is uncomputable, two recent waves of neural research have attempted to approximate it—and hit opposite walls:

1. **The Symmetric Decompression Wall (Neural Arithmetic Coding):** Delétang et al. [2024] showed that foundation LLMs paired with arithmetic coding act as powerful general-purpose compressors, and systems like `NNCP`, `ts_zip`, `LLMZip` [Valmeekam et al., 2023], and `FineZip` [Mittu et al., 2024] demonstrated strong text compression ratios. However, anyone opening the archive must run the *exact same multi-gigabyte model* with bit-identical floating-point execution—costing hours per 10 MB on consumer hardware or requiring flagship GPUs just to unzip a file.
2. **The Exact-Match Cliff (Pure Code-Generation Compression):** Yoran et al. [2025] introduced *The KoLMogorov Test*, prompting code-generating LLMs (and fine-tuned `SeqCoder-8B`) to write the shortest program reproducing a sequence directly. While eliminating neural decompression on synthetic rules, demanding 100% exact program output causes near-total collapse on noisy real-world sequences (88%–99% of audio-MFCC test cases fail within the first 16 characters).

**Our Core Thesis:** Practical algorithmic compression should be **asymmetric and two-part**. Intelligence (universal structural lifting + classical symbolic search + optional iterative LLM program synthesis) is spent *once* at compression time to discover an *approximate* generative law $p$; a multi-modal predictive residual stream $r$ absorbs real-world noise, autocorrelation, and exceptions; and decompression executes $p$ inside a tiny, strictly deterministic, fuel-metered sandbox with **zero AI**.

### Contributions
1. **Two-Part MDL Program-Synthesis & Universal-Lifting Architecture (`CLM-004`, `CLM-005`, `CLM-008`, `CLM-009`):** A unified lossless compression pipeline combining `#![no_std]` universal table and binary lifters (`GeneralTable`, `FramedBinary`), stationary and non-stationary symbolic solvers with topological cross-channel causal discovery, a `KolLang` v0.2 compiler + galloping L1 polisher + iterative LLM loop, and an 8-codec predictive residual racer (`SplitEscapeRans`, `DeltaZigZagRans`, DC-invariant `LpcArZigZagRans`, optional `ModDeltaZstd`).
2. **Safe, Deterministic Zero-AI Decompressor with Dual Transparent Footprint Accounting (`CLM-001`, `CLM-002`, `CLM-003`):** A self-contained `.kol` v1/v2 binary format (independently verified by a clean-room Python decoder) and a zero-`unsafe`, zero-syscall, fuel- and memory-metered `#![no_std]` virtual machine (`KolVM` v0.2) compiling to **$C_{\text{wasm\_minimal}} = 81{,}517$ bytes (79.61 KiB)** without Zstd and **$C_{\text{wasm\_full}} = 145{,}090$ bytes (141.69 KiB)** with pure-Rust `ruzstd`, hardened to 0 panics across **200,000 native + 10,000 Wasm32 fuzz inputs**.
3. **Contamination-Aware Evaluation Across Frozen Synthetic & Genuine Third-Party Real-World Data (`CLM-004`, `CLM-008`, `CLM-010`):** A reproducible benchmark strictly separating Tier-1 known constants, Tier-2 unseen noisy laws, Tier-2b synthetic IoT telemetry, **Tier-3 genuine third-party public datasets** (`Open-Meteo`, `PhysioNet MIT-BIH`, `NOAA`, `USGS`), and Tier-4 negative controls (Canterbury `alice29.txt`, cryptographic noise), evaluated against strong domain baselines (`Col-Delta-1/2+Shuf+zstd`, `LPC4+Shuf+zstd`, `Apache Parquet v2`), 5-seed variance, 10 MB apples-to-apples `SHA-256` decode scaling, and transparent failure analysis.

---

## 2. Theoretical Background & Problem Formulation

> `[STATUS: EVIDENCE-LOCKED — Dual additive constants C_minimal / C_full and Levin Kt wall aligned with THEORY.md and EXP-008.]`

### 2.1 From Uncomputable $K(x)$ to Resource-Bounded Two-Part MDL
Let $x \in \{0,1\}^{8N}$ be an input file of $N$ bytes, and let $U$ be a fixed deterministic virtual machine (our decompressor). True Kolmogorov complexity $K_U(x) = \min \{|p| : U(p) = x\}$ is uncomputable [Kolmogorov, 1965]. Following Levin's time-bounded complexity $Kt(x) = \min_p \{|p| + \log_2 t(p)\}$ and Rissanen's two-part Minimum Description Length (MDL) principle [Rissanen, 1978], we instead seek a fuel-bounded program $p$ (executing within at most $T_{\max}(N)$ VM steps) paired with an optional invertible structural lift $\Phi$ producing channels $\{x^{(c)}\}_{c=0}^{M-1}$ and approximate predictions $\hat{x}^{(c)} = U(p_c, x^{(0 \dots c-1)})$ that minimize exact total archive bit-length:

$$L_{\text{total}}(x; \Phi, p) = L_{\text{hdr}} + L_{\text{lift}}(\Phi) + \sum_{c=0}^{M-1} \Big(L_{\text{prog}}(p_c) + L_{\text{res}}\!\big(x^{(c)} \ominus \hat{x}^{(c)}\big)\Big)$$

where:
* $L_{\text{hdr}}$ is the fixed 52-byte archive header overhead (magic bytes, format version, mode flag, structural lift ID, channel count $M$, `original_size`, 32-byte `SHA-256` digest, and lift metadata),
* $L_{\text{lift}}(\Phi)$ is the encoded structural schema (e.g., table header/column types/sparse cell exceptions or binary header/endianness/float-bit layout; 0 bytes when unlifted),
* $L_{\text{prog}}(p_c)$ is the encoded byte size of channel $c$'s `KolVM` bytecode,
* $r^{(c)} = x^{(c)} \ominus \hat{x}^{(c)}$ is the exact element-wise modular residual $(x^{(c)}_i - \hat{x}^{(c)}_i) \bmod 2^{8w_c}$ for element width $w_c \in \{1, 2, 4, 8\}$ bytes, and
* $L_{\text{res}}(r^{(c)})$ is the smallest encoded residual length across our deterministic residual codec suite.

Reconstruction is guaranteed bit-exact for *any* fuel-terminating program $p$, because $x^{(c)}_i = (\hat{x}^{(c)}_i + r^{(c)}_i) \bmod 2^{8w_c}$ and $x = \Phi^{-1}(x^{(0)}, \dots, x^{(M-1)})$, even when $\hat{x}^{(c)}$ captures only the coarse trend or causal structure of $x^{(c)}$.

### 2.2 Dual Additive-Constant Accounting ($C_{\text{minimal}}$ vs. $C_{\text{full}}$) & The No-Oracle Rule
Because $K_U(x)$ depends on the universal machine $U$, hiding either dataset-specific oracles *or* undisclosed general-purpose compressors inside $U$ distorts MDL accounting. Following Hutter Prize discipline and ADR-004 (`DECISIONS.md`), we enforce two strict invariants:

1. **Dual Explicit Constant Reporting (`EXP-008`, `wasm_parity_report.json`):** We compile and benchmark *two* standalone zero-`unsafe` WebAssembly universal decompressors from the same `#![no_std]` Rust core:
   * **$C_{\text{wasm\_minimal}} = 81{,}517$ bytes (79.61 KiB, `web/kol_wasm.wasm`):** Zero external compression libraries—contains only 41-op `KolVM` v0.2, fixed-point LUT/Taylor trig + CORDIC/`exp`/`ln`/`isqrt`, `GeneralTable` + `FramedBinary` unlifters, 7 pure residual decoders (rANS, split-escape, delta-rANS, LPC-AR rANS, sparse RLE), live bytecode disassembler, and compact software `SHA-256`.
   * **$C_{\text{wasm\_full}} = 145{,}090$ bytes (141.69 KiB, `web/kol_wasm_full.wasm`):** Adds the pure-Rust `#![no_std]` `ruzstd` decoder (+63.57 KiB) to unlock `ModDeltaZstd (0x07)` and `ZstdFallback (0x02)`—still over **$100{,}000\times$ smaller** than an 8B neural compressor's weights. The full Windows x86-64 native CLI (`kol-cli.exe`, bundling packer, persistent RPC worker, native `zstd`, and 200k fuzzer) measures $C_{\text{cli\_native}} = 713{,}216$ bytes.
2. **No-Oracle Rule & Levin $Kt$ Wall (`THEORY.md`):** The 41-opcode ISA contains only general-purpose integer, bitwise, control-flow, memory, fixed-point math, and DAG-guarded channel-read primitives—zero dataset constants or domain templates. Furthermore, linear decode-time fuel limits $T_{\max}(N) = O(N)$ deliberately enforce a resource-bounded $Kt$ wall: quadratic-time spigot programs (e.g., $O(N^2)$ digits of $\pi$) cannot execute within interactive decompression budgets without violating zip-bomb defenses.

### 2.3 Incompressibility Bound & Mandatory Fallback
By the Pigeonhole Principle, for any lossless encoder, at least $1 - 2^{-k}$ of all $N$-byte files cannot be compressed by $k$ bits. Whenever no lifted program beats raw or fallback coding:
$$\min_{\Phi, p} L_{\text{total}}(x; \Phi, p) \ge \min\!\big(L_{\text{hdr}} + L_{\text{zstd}}(x),\; L_{\text{hdr}} + |x|\big)$$
our encoder deterministically selects `MODE_ZSTD_FALLBACK` (under $C_{\text{full}}$, bounding arbitrary unstructured data to `zstd -19 + 52 B`) or `MODE_RAW_FALLBACK` (bounding incompressible random/encrypted blobs to exact `+52 B`).

---

## 3. Related Work & The Exact Research Gap

> `[STATUS: EVIDENCE-LOCKED — Grounded in 23 verified citations from LITERATURE.md.]`

Prior work attempting to surpass classical dictionary compression falls into four main families, each leaving a distinct gap that motivates our system (summarized in `LITERATURE.md`).

### 3.1 Context-Mixing and Neural Arithmetic Coding
Statistical context-mixing engines such as `cmix` and its Hutter Prize derivatives (`starlit`, `fx-cmix`, and `fx2-cmix-T`, which reached 100.4 MB on the 1 GB `enwik9` corpus in July 2026) achieve extraordinary text ratios (~0.80 bpc) but impose symmetric multi-hour CPU execution and ~10–32 GB RAM requirements for decompression.

Recently, **Language Modeling Is Compression** [Delétang et al., ICLR 2024] demonstrated that foundation LLMs (Chinchilla 70B) paired with arithmetic coding compress text, images, and audio competitively—yet explicitly documented three walls: (i) when model weights are counted in the *adjusted compression rate*, giant models lose on small/medium files; (ii) finite context windows limit long-range structure; and (iii) compute/energy cost is prohibitive. Practical LLM compressors such as `LLMZip` [Valmeekam et al., 2023] (~9.5 days per 10 MB), `FineZip` [Mittu et al., 2024] (~54× faster via LoRA online memorization and dynamic context sizing, yet still ~4 hours per 10 MB), and Fabrice Bellard's `NNCP` and `ts_zip` (~1 MB/s on an RTX 4090) all retain **symmetric neural decompression** and face severe **floating-point non-determinism** hazards: minor GPU/CUDA rounding shifts desynchronize arithmetic decoding and corrupt the file. Our design breaks this symmetry by moving search/AI strictly to compression time.

### 3.2 Direct Code-Generation Compression
Closest to our philosophy, **The KoLMogorov Test** [Yoran et al., 2025] prompts LLMs (GPT-4o, Llama-3.1-405B) and a fine-tuned specialist (`SeqCoder-8B`) to output the shortest program reproducing a sequence directly. Crucially, while `SeqCoder-8B` beat `gzip` on synthetic rule distributions (~0.38 compression rate), flagship models and `SeqCoder` alike **collapsed on noisy real-world sequences** (with 88%–99% of audio-MFCC test cases introducing errors within the first 16 characters) and struggled with loop/chunk boundary bugs. Because our framework pairs synthesized programs with a multi-modal predictive residual channel, imperfect recipes still yield strictly lossless compression and provide smooth MDL feedback for iterative search.

### 3.3 Domain-Specific Program Synthesis, Graph Codecs & Predictive-Residual Schemes
Several modern systems achieve fast zero-AI lossless decompression via structured pipelines: **Brevis** [Shi et al., 2026] synthesizes reversible-operator DSL programs via bounded A* search for ML model checkpoints (~34% reduction, multi-GB/s decode), but is specialized to tensor layouts and experiences exponential search-time growth beyond tiny expansion budgets. **Meta OpenZL** [2025] embeds a self-describing DAG of typed codecs inside each archive for universal decoding, but relies on human-authored layout schemas (SDDL) rather than autonomous rule discovery. Classical predictive-residual codecs—such as **ALP** for IEEE-754 doubles [Afroozeh et al., SIGMOD 2024], `FLAC`, `PNG`, `Apache Parquet v2`, and grammar compressors (`Sequitur`, `Re-Pair`)—rely on fixed predictor families or exact string concatenation. By contrast, we combine universal structural lifting with *per-file algorithmic predictors* and predictive AR/delta residual coding inside a single 79.61 KiB VM.

### 3.4 Overfitted Per-File Neural Codecs & Symbolic Regression
Overfitted neural codecs like **COIN** [Dupont et al., 2021] and **COOL-CHIC** [Ladune et al., 2023] demonstrate the power of asymmetric per-file optimization with lightweight decoding (~1,000–2,000 MACs/pixel), but target *lossy* continuous media; MLP spectral bias and weight quantization hinder exact lossless discrete recovery. Symbolic regression frameworks like **PySR** [Cranmer, 2023] and **LLM-SR** [Shojaee et al., 2024] show that pairing LLM structural priors with fast numerical fitting vastly outperforms blind evolutionary search—an insight we adapt—yet stop at lossy equations without binary archiving, residual coding, or sandboxed execution.

### 3.5 Security of Executable Archive Formats
Embedding computation inside compressed formats carries well-documented security risks: **FORCEDENTRY** (`CVE-2021-30860`) [Beer & Groß, 2021] chained ~70,000 JBIG2 compression refinement segments to build a Turing-complete virtual CPU inside a PDF image decoder for a zero-click exploit, while Fifield [2019] demonstrated a non-recursive 10 MB zip bomb expanding to 281 TB. Unlike ad-hoc script execution, we design our decompressor around strict memory isolation, zero `unsafe` Rust, zero syscalls, checked arithmetic, deterministic fixed-point execution, and hard fuel/output/RAM ceilings.

---

## 4. System Architecture & Method

> `[STATUS: EVIDENCE-LOCKED — v0.2 complete across crates/kol-core, kol-wasm, kol-cli, and python/kol/ (19 Rust + 22 Python tests passing).]`

### 4.1 Deterministic Sandboxed Virtual Machine (`KolVM` v0.2)
To eliminate both floating-point cross-platform drift and executable-archive security flaws (*FORCEDENTRY* / zip bombs), `KolVM` v0.2 (`crates/kol-core/src/vm.rs`) is implemented as a strictly `#![no_std]`, `#![forbid(unsafe_code)]` register VM in Rust (with `#![deny(unsafe_code)]` and zero `unsafe` blocks in `crates/kol-wasm/src/lib.rs`), zero OS syscalls, and zero host FFI:
* **Architecture & 41-Opcode ISA:** 16 signed 64-bit registers (`r0..r15`), a bounded scratchpad (`max_scratch_words = 4,096`, 32 KiB), and **41 general-purpose opcodes** (`0x00..=0x28`, full table in `THEORY.md`) covering wrapping integer arithmetic, bitwise ops, truncating and Euclidean div-mod (`DIV_EUCLID`), `ABS`/`MIN`/`MAX`, conditional jumps, scratchpad memory, multi-width `EMIT_{U8,I16LE,I32LE,I64LE}`, and **DAG-enforced cross-channel causal reads** (`READ_CH_{U8,I16LE,I32LE,I64LE}`, strictly trapping if `ch_idx >= current_channel` or if `checked_add` bounds fail).
* **Fast Bit-Exact Non-FPU Fixed-Point Math (`I32F32`):** All non-linear math (`FX_MUL`, `FX_DIV`, `FX_SIN`, `FX_COS`, `FX_SQRT`, `FX_EXP`, `FX_LN`) executes in pure integer `i64`/`i128`/`u128` arithmetic with zero hardware FPU or host `libm` calls. In v0.2, trig functions were upgraded from 32-step CORDIC to 96-bit `Q64` range reduction + a `[u32; 256]` quarter-wave sine LUT + 2nd-order Taylor interpolation—cutting error to **$< 22$ ULPs** while accelerating harmonic decompression **~12×** identically on x86-64, ARM64, and `wasm32`.
* **Fuel, Output & Total-Memory Bounds:** Every instruction decrements a caller-bounded fuel counter (default $F_{\max}(N) = 64N + 100{,}000$), trapping infinite loops cleanly (`VmError::OutOfFuel`). Archive headers exceeding caller `max_output_bytes` (default **256 MiB** = `268,435,456 B`) or `DecompressLimits.max_total_memory_bytes` (default 512 MiB) are rejected *before* allocation, and every slice read uses checked `take_slice` / `checked_add` arithmetic. A zero-`core::fmt`, panic-free `#![no_std]` disassembler (`disasm.rs`) renders live VM bytecode inside the browser X-Ray inspector.

### 4.2 Self-Contained Binary Archive Format (`.kol` v1 & v2)
`.kol` archives (`spec/FORMAT.md`, independently verified by our clean-room Python decoder in `tests/test_format_spec_independent_decoder.py`) maintain full backward compatibility with v1 (`0x01`) while adding v2 (`0x02`) universal lifting and fallback modes behind a fixed **52-byte little-endian header** (`KOL1` magic, version, mode, lift ID, channel count $M \in [1, 64]$, `original_size`, 32-byte `SHA-256` digest, and 4-byte lift metadata):
* **Archive Modes:** `0x00 RAW_FALLBACK` (+52 B exact cap), `0x01 PROGRAM_RESIDUAL`, `0x02 ZSTD_FALLBACK` (v2, pure-Rust `ruzstd` decode, exact `zstd -19 + 52 B` cap on unstructured inputs), and `0x03 CHUNKED_STREAM` (v2, independent multi-chunk decompression for huge or heterogeneous files).
* **Universal `#![no_std]` Structural Lifters:**
  * `0x01 LIFT_FIXED_STRIDE` & `0x02 LIFT_CSV_SCHEMA` (v1 backward-compatible).
  * `0x03 LIFT_GENERAL_TABLE` (`table.rs`, v2): Handles arbitrary UTF-8 comment/metadata preambles, quoted CSVs, `;`/`\t`/`|` delimiters, and fixed-width space-aligned scientific tables (e.g., NOAA buoy files). Supports typed columns (`Int32`, `Int64`, `FixedDec32`, `FixedDec64`, calendar-exact Howard Hinnant `Iso8601Ts`, and `RawStringCol`), topological column decoding order `col_order` (solving reversed causal column layouts!), and mode-2 `common_tok + RLE + compact rANS` sparse cell exceptions for `NaN`/`MM`/blank sentinels (which shrank NOAA buoy's exception table from `35,834 B → 6,682 B`).
  * `0x04 LIFT_FRAMED_BINARY` (`framed.rs`, v2): Handles arbitrary prefix/tail headers (e.g., 44B/46B WAV headers, `.npy` headers), Big-Endian fields, bijective IEEE-754 float-sortable mapping for `f32`/`f64`, heterogeneous mixed-width structs (`widths ∈ {1,2,4,8}`), `BitPack12LePair` (for 12-bit signed packed medical ECG streams like PhysioNet MIT-BIH 212 format), and topological `col_order`.

### 4.3 Multi-Modal Predictive Residual Suite (8 `#![no_std]` Codecs)
Our red-team audit (`EXP-007`) proved that real-world physical signals (hourly weather, ECG heartbeats, ocean swells) leave *autocorrelated* residuals after parametric macro-law subtraction, where memoryless Order-0 rANS loses to `Delta+zstd` and `LPC4+zstd`. In v0.2, `crates/kol-core/src/residual.rs` races up to **eight** `#![no_std]` residual codecs per channel across all element widths $w \in \{1, 2, 4, 8\}$ and embeds the strictly smallest payload:
1. `0x00 EXACT_ZERO`: 0 bytes when prediction matches bit-for-bit.
2. `0x01 SPARSE_RLE_PATCH`: varint `(zero_run, zigzag_delta)` pairs for ultra-sparse diverse outliers.
3. `0x02 MOD_ZIGZAG_RANS`: inline byte-aligned Order-0 rANS over ZigZag/LEB128 modular deltas.
4. `0x03 RAW_MOD_DELTA`: raw fallback for tiny channels.
5. `0x04 SPLIT_ESCAPE_RANS`: splits small deltas `[-127..127]` into a single rANS byte stream with an escaped overflow stream—eliminating LEB128 multi-byte overhead on heavy-tailed noise.
6. `0x05 DELTA_ZIGZAG_RANS`: 1st- or 2nd-order finite-difference pre-filter + Split-Escape rANS (captures smooth residual autocorrelation with zero Zstd dependency!).
7. `0x06 LPC_AR_ZIGZAG_RANS`: integer Q12 order-$p$ ($p \in \{1 \dots 8\}$) autoregressive predictor (racing direct Yule-Walker and DC-invariant differential LPC with `i128` accumulation so $\sum q_k = 4096$ identically) + Split-Escape rANS—critical for beating `LPC4+Shuf+zstd` under pure $C_{\text{minimal}}$.
8. `0x07 MOD_DELTA_ZSTD` *(optional `$C_{\text{full}}$` feature)*: races 5 byte-level pre-filters (raw, delta-1, delta-2, byte-shuffle, delta-1+byte-shuffle) followed by Zstd compression, decoded via pure-Rust `#![no_std]` `ruzstd`.

### 4.4 Asymmetric Offline Synthesis Pipeline (`python/kol/` + Persistent Rust Worker)
To eliminate per-candidate subprocess overhead, `kol-cli worker` runs as a persistent binary-framed RPC daemon (`python/kol/bridge.py`), evaluating hundreds of candidate bytecode programs in milliseconds:
* **Microscope, Lifter Auto-Detection & Topological Causal Ordering (`microscope.py`, `lifter.py`):** Runs RANSAC 2-adic `lcg_u32` (surviving single-element bitflips), `rec2_u32` (handling even-scaled recurrences like $2 \cdot \text{Fib}$), and `lcg_u64` *before* the 2 ms high-entropy Early-Exit Gate. Binary channel detection uses empirical bit-length cost $\text{mean}(\log_2(|d|+1))$ guarded by a spectral energy-ratio check (`top3_low / tot_e > 0.60`, eliminating false harmonic locks on interleaved frames) and head-outlier prefix detection; multi-column tables and binaries are topologically reordered via `order_channels_causally` so dependent columns decode *after* their drivers regardless of file column order.
* **Stationary & Non-Stationary Classical Solvers (`solvers.py`):** Unified across all widths $w \in \{1, 2, 4, 8\}$: 3-pt RANSAC normalized-$u$ polynomials, progressive 3× horizon-locking FFT harmonics (tight unimodal $\pm 0.45 \cdot 2\pi/h_{\text{cur}}$ bracket eliminating phase drift even at $N = 400{,}000$), up to 3-layer Symbolic Residual Boosting, broadened causal cross-channel laws (denominators $1 \dots 10{,}000$), plus five non-stationary solvers: **quadratic-phase chirp**, **2-segment piecewise linear**, **exponentially damped harmonic**, **packet-drop phase-jump harmonic**, and **periodic modular sawtooth**. A white-noise residual sufficiency gate halts unnecessary searches early.
* **`KolLang` v0.2 Compiler, Galloping L1 Polisher & Multi-Turn LLM Detective (`kollang.py`, `polisher.py`, `llm_backend.py`, `detective.py`):** `KolLang` v0.2 compiles Pythonic control flow, `mem[idx]`, `FX(...)` intrinsics (`fx_sin`, `fx_cos`, `fx_sqrt`, `fx_exp`, `fx_ln`), `abs`/`min`/`max`, Euclidean `//`, `elem_width ∈ {1,2,4,8}`, and transparent register spilling to `mem[4032..4095]` (up to 75 live scalar variables) into `KolVM` bytecode. Free slots `theta[k]` are tuned via bottom-up galloping discrete coordinate search for integer parameters (fixing Nelder-Mead plateau freezing) paired with non-degenerate Nelder-Mead for continuous `FX(theta[k])`. The multi-turn LLM Detective (`generate_chat`, Prompt `v2.0`) maintains full repair history with pinned best-so-far code, worst-64 mismatch windows, accurate `thinking_tokens` billing, and strict MDL gating.

---

## 5. Experimental Setup & Evaluation

> `[STATUS: EVIDENCE-LOCKED — Backed by EXP-002, EXP-003, EXP-004/004b, EXP-005b, EXP-006, EXP-007, and EXP-008.]`

### 5.1 Experimental Environment & Two-Part Benchmark Suite
* **Hardware & Toolchain Fingerprint (`evidence/env.txt`):** Windows 11 (`NT 10.0.26300`), Intel Core i7-10610U @ 1.80 GHz (8 logical cores), 15.78 GB RAM, `rustc 1.97.1`, Python 3.11.15 (`uv 0.11.9`), `numpy 2.4.6`, `scipy 1.17.1`, `zstandard 0.26.0`, `brotli 1.2.1`, `pyarrow`, Node `v24.13.0`.
* **Strong General & Domain Baselines:** In addition to `zstd -19`, `xz -9`, and `brotli -11`, we evaluate against strong columnar/signal baselines introduced after our red-team audit (`EXP-006`/`007`): **Columnar Delta-1 + Byte-Shuffle + `zstd -19`**, **Columnar Delta-2 + Byte-Shuffle + `zstd -19`**, **Columnar LPC-4 + Byte-Shuffle + `zstd -19`**, and **Apache Parquet v2 (`zstd -19`)**. Every archive is `SHA-256` round-trip verified.
* **Contamination & Self-Reference Hygiene:** In v0.2, we froze `t4_natural_english_prose.txt` to the immutable Canterbury Corpus `alice29.txt` (`152,089 B`, removing the self-referential `paper.md` slice), relabeled our 3 synthetic IoT files strictly as `Tier2b_SyntheticIoT`, and evaluated 4 **genuine third-party public datasets** (`Tier3_RealWorldThirdParty`, totaling `3.30 MiB`).

**Table 1: Complete 16-File Evaluation Suite (`4,810,400 B` = `4.59 MiB` Total: 12 Frozen Core Files + 4 Genuine Third-Party Real-World Files)**

| Tier | Category | Datasets in Suite | Scientific Role | Total Size |
| :--- | :--- | :--- | :--- | ---: |
| **Tier 1** | Known Mathematical Constants | `t1_fibonacci_mod32.bin`, `t1_pi_ascii_50k.txt` | Sanity checks & Levin $Kt$ wall demonstration | 150,000 B |
| **Tier 2** | **Unseen Procedural Laws + Noise** | `t2_unseen_poly_sparse_spikes.bin`, `t2_unseen_dual_harmonic_noisy.bin`, `t2_unseen_custom_lcg.bin`, `t2_unseen_4ch_causal_telemetry.bin` | Primary proof of zero-contamination rule discovery (seed `20261209` + 5-seed variance) | 500,000 B |
| **Tier 2b** | **Synthetic IoT Telemetry** *(relabeled)* | `t3_iot_weather_station_5ch.bin`, `t3_sensor_3harmonic_vibration.bin`, `t3_iot_telemetry_ascii.csv` | Controlled multi-channel diurnal, harmonic & canonical CSV benchmarks | 398,559 B |
| **Tier 4** | Adversarial & Negative Controls | `t4_natural_english_prose.txt` (`alice29.txt`), `t4_crypto_random_noise.bin`, `t4_already_compressed_zst.bin` | Immutable prose negative control, Pigeonhole compliance & Early-Exit Gate | 301,319 B |
| **Subtotal** | **12-File Frozen Core Corpus** | `benchmarks/generate_corpus.py` (`EXP-008` Section 1) | Controlled cross-tier & domain-baseline comparison | **1,349,878 B** *(1.29 MiB)* |
| **Tier 3** | **Genuine Real-World Third-Party Data** | `openmeteo_boston_2025.csv` (403 KB), `mitbih_record100.dat` (1.95 MB), `noaa_buoy_41009.txt` (604 KB), `usgs_earthquakes_week.csv` (503 KB) | Unmodified official external meteorological, medical ECG, ocean buoy & seismic datasets (`EXP-008` Section 2) | **3,460,522 B** *(3.30 MiB)* |

### 5.2 Core Corpus Results vs. Strong Domain Baselines (`EXP-008` Section 1)

**Table 2a: Frozen 12-File Core Corpus (`EXP-008`, 12/12 `SHA-256` Bit-Exact; Dual $C_{\text{wasm\_minimal}} = 79.61$ KiB / $C_{\text{wasm\_full}} = 141.69$ KiB Reported Separately)**

| Dataset | Raw (B) | `zstd -19` | `xz -9` | Best Domain Baseline\* | **Kol $C_{\text{min}}$** (79.6 KiB) | **Kol $C_{\text{full}}$** (141.7 KiB) | $C_{\text{min}}$ / $C_{\text{full}}$ vs. Best Base | $C_{\text{full}}$ vs. `zstd -19` | Decode (MB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `[T1] fibonacci_mod32` | 100,000 | 100,012 | 100,064 | 65,207 *(D1+S)* | **135** | **135** | **483.01× / 483.01×** | **740.83×** | 43.6 |
| `[T1] pi_ascii_50k` | 50,000 | 21,963 | 21,956 | 21,246 *(br-11)* | **20,866** | **20,866** | **1.02× / 1.02×** | **1.05×** | 26.9 |
| `[T2] poly_sparse_spikes` | 100,000 | 39,773 | 30,652 | 4,987 *(D2+S)* | **4,700** | **2,096** | **1.06× / 2.38×** | **18.98×** | 21.4 |
| `[T2] dual_harmonic_noisy` | 100,000 | 31,279 | 28,508 | 18,956 *(LPC4)* | **11,604** | **11,604** | **1.63× / 1.63×** | **2.70×** | 7.3 |
| `[T2] unseen_custom_lcg` | 100,000 | 100,012 | 100,064 | 51,095 *(D2+S)* | **128** | **128** | **399.18× / 399.18×** | **781.34×** | 43.9 |
| `[T2] 4ch_causal_telemetry` | 200,000 | 60,010 | 47,704 | 28,216 *(LPC4)* | **11,669** | **11,669** | **2.42× / 2.42×** | **5.14×** | 20.4 |
| `[T2b] iot_weather_5ch` | 200,000 | 62,203 | 47,016 | 30,955 *(LPC4)* | **18,014** | **18,014** | **1.72× / 1.72×** | **3.45×** | 15.1 |
| `[T2b] sensor_3harmonic` | 100,000 | 25,694 | 18,396 | 18,396 *(xz-9)* | **13,582** | **13,582** | **1.35× / 1.35×** | **1.89×** | 7.5 |
| `[T2b] iot_telemetry.csv` | 98,559 | 19,383 | 17,260 | 10,202 *(LPC4)* | **6,292** | **6,292** | **1.62× / 1.62×** | **3.08×** | 13.9 |
| `[T4] alice29.txt` *(prose)* | 152,089 | 49,211 | 48,492 | 46,487 *(br-11)* | 87,114 *(loss)* | 49,263 *(zstd+52B)* | 0.53× / 0.94× | 1.00× | 38.3 |
| `[T4] crypto_random` | 100,000 | 100,012 | 100,064 | 100,005 *(br-11)* | **100,052** | **100,052** | 1.00× / 1.00× | 1.00× (+52 B) | 115.9 |
| `[T4] compressed_zst` | 49,230 | 49,240 | 49,292 | 49,234 *(br-11)* | **49,282** | **49,282** | 1.00× / 1.00× | 1.00× (+52 B) | 76.8 |

*\*Best Domain Baseline is the minimum size across `zstd -19`, `xz -9`, `brotli -11`, `Col-Delta-1+Shuf+zstd` (D1+S), `Col-Delta-2+Shuf+zstd` (D2+S), `Col-LPC4+Shuf+zstd` (LPC4), and `Apache Parquet v2 (zstd -19)`. Even pure `$C_{\text{minimal}}$` wins **9/9 structured datasets**, including overturning the `EXP-006` loss on `poly_sparse_spikes` (`5,467 B → 4,700 B` under $C_{\text{min}}$; `2,096 B` under $C_{\text{full}}$).*

### 5.3 Genuine Third-Party Real-World Validation (`EXP-007` → `EXP-008` Section 2)

Our pre-v0.2 red-team benchmark (`EXP-007`) evaluated four unmodified official third-party public datasets and exposed **0/4 raw wins** and **0/6 columnar wins** against `Col-Delta-1/LPC4+Shuf+zstd`. Table 2b reports the post-remediation `EXP-008` turnaround across both unmodified raw files (View 1) and clean quantized columnar binaries/CSVs (View 2):

**Table 2b: Genuine Third-Party Public Datasets (`Tier3_RealWorldThirdParty`, 100% `SHA-256` Bit-Exact)**

| Dataset & View | Raw (B) | Pre-Fix `EXP-007` | `zstd -19` | Best Competing Baseline\* | **Kol $C_{\text{min}}$** (79.6 KiB) | **Kol $C_{\text{full}}$** (141.7 KiB) | Gain vs. `zstd -19` ($C_{\text{full}}$) | Gain vs. Best Baseline ($C_{\text{min}}$ / $C_{\text{full}}$) | Decode (MB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **View 1: Raw As-Downloaded** | | | | | | | | | |
| `openmeteo_boston_2025.csv` | 403,464 | 258,283 *(loss)* | 95,678 | 73,800 *(xz-9)* | **34,882** | **33,414** | **2.86×** | **2.12× / 2.21×** | 16.5 |
| `mitbih_record100.dat` *(12-bit ECG)* | 1,950,000 | 1,497,507 *(loss)* | 974,577 | 835,328 *(xz-9)* | **617,340** | **617,340** | **1.58×** | **1.35× / 1.35×** | 16.9 |
| `noaa_buoy_41009.txt` *(fixed-width)* | 604,420 | 214,321 *(loss)* | 50,116 | 43,192 *(xz-9)* | **46,248** | **24,701** | **2.03×** | 0.93× / **1.75×** | 16.4 |
| `usgs_earthquakes_week.csv` | 502,638 | 316,389 *(loss)* | 128,264 | 117,420 *(xz-9)* | 191,908 *(loss)* | **104,596** | **1.23×** | 0.61× / **1.12×** | 19.7 |
| **View 2: Clean Quantized Columnar** | | | | | | | | | |
| `boston_weather_2025_i32_bin` (6ch) | 210,240 | 53,015 *(loss)* | 60,294 | 43,961 *(D1+S)* | **34,345** | **32,877** | **1.83×** | **1.28× / 1.34×** | 33.2 |
| `boston_weather_2025_i32_csv` (6ch) | 205,436 | 53,163 *(loss)* | 73,402 | 43,996 *(D1+S)* | **34,377** | **32,909** | **2.23×** | **1.28× / 1.34×** | 22.1 |
| `mitbih_rec100_30k_i32_bin` (2ch) | 240,000 | 51,148 *(loss)* | 51,209 | 38,506 *(D1+S)* | **28,696** | **28,696** | **1.78×** | **1.34× / 1.34×** | 40.3 |
| `noaa_buoy_41009_i32_bin` (5ch) | 125,320 | 21,368 *(loss)* | 17,326 | 13,669 *(D1+S)* | **8,271** | **8,271** | **2.09×** | **1.65× / 1.65×** | 32.3 |

*\*View 1 compares against `zstd-19`, `xz-9`, and `brotli-11`; View 2 compares against `zstd-19`, `Col-Delta-1+Shuf+zstd`, `Col-Delta-2+Shuf+zstd`, `Col-LPC4+Shuf+zstd`, and `Apache Parquet v2 (zstd-19)`. Notice that on View 2, **pure `$C_{\text{minimal}}$` (zero Zstd!) beats every specialized columnar baseline on 4/4 real-world datasets by 1.28×–1.65×**, driven by discovered cross-channel physical laws (e.g., Boston dew point from temperature + humidity) plus `#![no_std]` `LPC_AR_ZIGZAG_RANS` and `DELTA_ZIGZAG_RANS`.*

### 5.4 Asymmetry, 10 MB Scaling & Fair Apples-to-Apples Decode Timing

To address the `EXP-006` fairness critique (comparing `Kol` with `SHA-256` verification against raw `zstd` without `SHA-256`), `EXP-008` Section 5 benchmarks a **10,000,000-byte (10 MB)** 5-channel weather telemetry stream where *both* compressors perform full in-memory decompression plus `SHA-256` verification on identical hardware:

**Table 3: Asymmetric Compute, 10 MB Scaling & Fair `SHA-256` Decode Comparison**

| Method | 10 MB Size (B) | Compress Time | API Cost | Fair In-Mem Decode + `SHA-256` | Requires GPU / AI to Unzip? | Evidence ID |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `zstd -19` | 3,002,776 | 5.65 s *(10 MB)* | \$0 | **137.4 MB/s** *(69.4 ms)* | No | `EXP-008` §5 |
| **Ours: Zero-AI `Kol` v0.2 ($C_{\text{min}}$)** | **835,111 (3.60× smaller)** | 19.82 s *(10 MB)* | **\$0** | **19.98 MB/s** *(18.3 MB/s CLI e2e)* | **No (79.61 KiB Wasm)** | `EXP-008` §5 |
| **Ours: Live Hybrid LLM (`gemini-3.5-flash-lite`)** | 1,549 B *(40 KB sawtooth)* | ~20–45 s *(4 rounds)* | **\$0.0006** | **26.1 MB/s** *(zero-AI `KolVM`)* | **No (79.61 KiB Wasm)** | `EXP-004` |
| `FineZip` *(lit. ref.)* | — | ~4 hrs / 10 MB | GPU | ~0.0007 MB/s *(symmetric GPU)* | **Yes (Multi-GB LLM)** | Mittu et al. [2024] |

### 5.5 Ablation Studies & 5-Seed Statistical Variance

**Table 4: Component Ablations (`EXP-002`–`EXP-004b`) & 5-Seed Variance (`EXP-008` §4, Seeds `20261209..20261213`)**

| Study / Dataset | Baseline / Disabled Variant | Full Enabled Variant | Measured Gain / 5-Seed Stability | Evidence ID |
| :--- | :---: | :---: | :---: | :---: |
| **A. Robust RANSAC/$L_1$ vs. Naive $L_2$** (`poly_spikes`) | 72,214 B (0.0% exact) | **5,407 B** (47.3% exact) | **13.36× smaller** | `EXP-002` |
| **B. Symbolic Residual Boosting** (`dual`/`3harmonic`) | 38,922 B / 41,079 B (L1) | **11,629 B / 13,560 B** (L2/L3) | **3.35× / 3.03× smaller** | `EXP-002` |
| **C. Cross-Channel Causal Discovery** (`4ch`/`weather_5ch`) | 23,852 B / 22,558 B (Indep.) | **11,531 B / 17,326 B** (Causal) | **-51.66% / -23.19%** | `EXP-002` |
| **D. Exact Synthesis Only vs. Residuals** (7 Tier-2/2b files) | **85.7% collapse** (6/7 → `1.00×`) | **0.0% collapse** | Eliminates *KoLMogorov Test* cliff (`fig4`) | `EXP-003` |
| **E1. Live LLM vs. Classical** (`EXP-004` sawtooth / `EXP-004c` 3/3 Tier-2) | 14,948 B (v0.1 P1) / v0.2 P1 (3,079 / 1,391 / 2,811 B) | **1,549 B** (`EXP-004`); **3,073 / 1,182 / 2,092 B** (`EXP-004c`, \$0.0048) | **9.65× over v0.1 P1**; **3/3 beats v0.2 P1 & `zstd-19` (`2.49×–6.27×`)** | `EXP-004`, `EXP-004c` |
| **E2. DSL Ergonomics & Thinking Ablation** (`gemini-3.5-flash-lite`) | 10 compile errs (`EXP-004`) / `thinkingBudget=2048` (\$0.0102, `EXP-004d`) | **1 err (`EXP-004b`/`004c`), 0 errs (`EXP-004d`)**; non-thinking \$0.0048 | **-90–100% compile errs**; bounded thinking 2× cost w/o gain on Lite | `EXP-004b`–`004d` |
| **F. 5-Seed Variance (`poly_spikes`)** | — | `2,194.6 ± 68.4 B` | **19.48 ± 1.30×** vs. `zstd -19` | `EXP-008` §4 |
| **F. 5-Seed Variance (`dual_harmonic` / `3harmonic`)** | — | `11,596 ± 20 B` / `13,604 ± 14 B` | **2.66 ± 0.08×** / **1.88 ± 0.01×** vs. `zstd -19` | `EXP-008` §4 |
| **F. 5-Seed Variance (`custom_lcg`)** | — | `128.2 ± 0.4 B` | **780.13 ± 2.42×** vs. `zstd -19` | `EXP-008` §4 |
| **F. 5-Seed Variance (`4ch_causal` / `weather_5ch`)** | — | `11,417 ± 265 B` / `18,311 ± 897 B` | **5.37 ± 0.18×** / **3.33 ± 0.19×** vs. `zstd -19` | `EXP-008` §4 |

> **`KolLang` Expressiveness Verification (`EXP-003`, `EXP-008`):** `KolLang` compiles 7–12 LoC non-elementary programs (`xorshift32` PRNG: `537.7×` vs. `zstd -19`; piecewise `if/else` + `mem[]` Fibonacci-XOR + 1% noise: `126.6×`; L1-polished `theta[]` wave: `2.46×`), and the v0.2 bottom-up galloping integer polisher recovers discrete `theta = [7, 5]` from `[0, 0]` at **100.0% exact match** (`BUG-CODE-06` resolved).

---

## 6. Security Analysis, Failure Modes & Limitations

> `[STATUS: EVIDENCE-LOCKED — Backed by EXP-006 (red-team PoCs), EXP-005b (200k native + 10k Wasm32 fuzz), EXP-008, and wasm_parity_report.json.]`

### 6.1 Red-Team Vulnerability Disclosure, Fixes & 200k+10k Fuzzing (`EXP-006` → `EXP-005b`)
During our red-team audit (`failed.md`, `EXP-006`), we deliberately attacked our own v0.1 release decompressor and uncovered **three genuine release-mode panic DoS vulnerabilities** that had escaped our earlier 100k fuzzer (`EXP-005`) because the v0.1 fuzzer lacked targeted boundary varints and live `prior_channels`:
* `BUG-SEC-01` (97 B `.kol`): unchecked `pos + prog_len` overflow in `archive.rs` panicked release `kol-cli` (`index out of bounds`).
* `BUG-SEC-02` (124 B `.kol`): unchecked `pos + prog_len` 32-bit `usize` wrap trapped `kol_wasm.wasm` (`RuntimeError: unreachable`).
* `BUG-SEC-03` (75 B `.kol`): unchecked `off + 4` in `READ_CH_I32LE` (`vm.rs`) trapped `kol_wasm.wasm` when `prior_channels` was non-empty.

**Remediation & Upgraded Verification (`EXP-005b`, `EXP-008` §3):** We replaced all unchecked slice indexing with checked `take_slice` / `checked_add`, added `DecompressLimits.max_total_memory_bytes`, eliminated every `unsafe` block in `crates/kol-wasm` (`#![deny(unsafe_code)]` via `thread_local! { RefCell }` + buffer shrinking), and expanded our fuzzer to 11 valid v1+v2 seeds plus boundary LEB128 varints, header smuggling, and live `prior_channels`:
* **Native 200,000-Input Fuzzer (`EXP-005b`, seed `0x20261209CAFEBABE`):** 100,000 mutated v1/v2 `.kol` archives + 100,000 random `KolVM` bytecode blobs executed in **845.2 ms (236,620 inputs/sec)** with **0 panics, 0 hangs, and 0 silent checksum bypasses**.
* **Wasm32 10,000-Input Fuzzer (`web/fuzz_wasm.mjs 10000`):** All 3 `BUG-SEC-01..03` PoCs returned clean JSON error codes (`TruncatedPayload`, `Vm(InvalidChannelAccess)`) plus **10,000/10,000 mutated Wasm32 inputs executed with 0 Wasm traps**.
* **Post-Red-Team Regression Sweep (`EXP-008` §3):** Across all **11 concrete red-team security/code/compiler/polisher bugs** (`BUG-SEC-01`–`03`, `BUG-CODE-01`–`08`), **0/11 reproduce** (including `0.0 rad` FFT phase drift at $N = 400{,}000$). Across the **28 hostile & real-world format/signal scenarios** (`EXP-006` Part C), wins jumped from `5/28` to **23/28 WINS with 0 crashes**—covering all 7 real CSV dialects, reversed causal columns, 44B/46B binary headers, `i16` PCM, `f32`/`f64`, Big-Endian, mixed 15B structs, 8-channel frames, chirps, regime switches, damped waves, packet-drop phase jumps, 1-bitflip LCG, even Fibonacci, and 64-bit LCG.

### 6.2 Cross-Platform Determinism & Clean-Room Specification Verification
* **x86-64 vs. `wasm32` Bit-Exact Parity (`wasm_parity_report.json`):** All **8/8 showcase `.kol` archives**—including genuine `openmeteo_boston_2025.csv` in both `$C_{\text{wasm\_minimal}}$` (`34,882 B`) and `$C_{\text{wasm\_full}}$` (`33,414 B`)—achieved **100% bit-identical `SHA-256` digests** between native Windows x86-64 Rust and Node v24.13.0 `wasm32` (3.5–93.6 MB/s Wasm), while **5/5 adversarial attack archives** (`infinite_loop`, `100gb_header_bomb`, `overflow_64`, `overflow_wasm32`, `readch_wasm32`) trapped cleanly in **0.006–2.53 ms**.
* **Clean-Room Spec & Test Suites:** **19/19 Rust tests** pass under both `std` and `--no-default-features` (`#![no_std]`), and **23/23 Python `pytest` tests** pass—including a clean-room Python decoder (`tests/test_format_spec_independent_decoder.py`) written directly from `spec/FORMAT.md` that verifies v1/v2 wire exactness without calling `kol-cli`.

### 6.3 Honest Negative Results & Boundaries (`EXP-008`)
Transparent evaluation across all 16 corpus files and 28 red-team scenarios highlights five sharp boundaries:
1. **Unstructured Natural Prose (`alice29.txt`, 152,089 B):** Pure `$C_{\text{minimal}}$` (zero Zstd) yields `87,114 B` vs. `46,487 B` (`brotli -11`, `0.53×` loss). Under `$C_{\text{full}}$`, `ZSTD_FALLBACK` cleanly bounds prose to `49,263 B` (`zstd -19 + 52 B`, `0.94×` vs. `brotli -11`), confirming that programmatic synthesis offers no advantage over dictionary/context coding on prose.
2. **Text-Heavy Raw Tables Under Pure `$C_{\text{minimal}}$` (`usgs_earthquakes_week.csv`):** Free-form string columns (seismic location names, event IDs) lack a dictionary coder in `$C_{\text{minimal}}$` (`191,908 B` vs. `128,264 B` `zstd -19`, `0.67×` loss). Enabling `$C_{\text{full}}$` flips USGS into a **1.23× win over `zstd -19`** (`104,596 B`, beating `xz -9` by `1.12×`).
3. **Generic Non-Telemetry Binaries & Tiny Files:** The remaining 5/28 red-team losses are structurally expected: tiny 0 B and 12 B inputs (52 B header floor) and generic `.wasm`, `.json`, and `.rs` files bounded at `1.00×–1.01×` (`zstd -19 + 52 B`).
4. **Levin $Kt$ Wall (`t1_pi_ascii_50k.txt`):** High-complexity mathematical constants whose shortest exact algorithms require $O(N^2)$ arithmetic cannot satisfy linear decode-time fuel limits; `SplitEscapeRans` settles at the $\log_2 10$ Shannon bound (`20,866 B`, `1.02×` vs. `brotli -11`).
5. **Decode Throughput Trade-Off:** At 10 MB scale, fair `SHA-256`-verified decoding runs at **19.98 MB/s** vs. **137.4 MB/s** for `zstd -19` (~6.9× slower CPU decode in exchange for a **3.60×** archive size reduction).

### 6.4 Synthesis Cost, Practical Deployment Regime & Live LLM Ceiling
* **Economic Regime:** Because offline lifting and symbolic search incur seconds of CPU time (19.8 s on 10 MB vs. 5.65 s for `zstd -19`), our method is *not* a drop-in replacement for real-time streaming compressors (`lz4`, `zstd -3`). It targets **write-once, read-many** regimes (scientific data archives, meteorological/medical/IoT repositories, edge telemetry distribution) where 1.3×–3.6× smaller archives amortize over many zero-AI decompressions.
* **Observed Live LLM Performance & Limits (`EXP-004`–`EXP-004d`, `gemini-3.5-flash-lite`):** Across four live runs totaling \$0.0211, `gemini-3.5-flash-lite` proved autonomous discovery on discontinuous modular sawtooths (`EXP-004`: `1,549 B` = **9.65× over v0.1 Classical** for \$0.0006) and, under our v0.2 multi-turn Prompt `v2.0` + sensitivity-ordered polisher + white-noise early-stop (`EXP-004c`, \$0.0048, 1 compile error, 0 VM traps), beat v0.2 Classical, `zstd -19`, AND `xz -9` on **3/3 non-elementary Tier-2 challenges** (off-quantile `i = 3741` piecewise regime solved in 1 round for \$0.0002 at `3,073 B` = **3.41×** vs `zstd-19`; modular sawtooth `1,182 B` = **2.49×**; bitwise XOR `2,092 B` = **6.27×**, `1.34×` over Classical). A paired thinking-budget ablation (`EXP-004d`, `--thinking-budget 2048`, \$0.0102 with **14,343 `thinking_tokens`** billed at output rate, **0 compile errors**, **0 VM traps**, 1 transient read timeout gracefully recovered) confirmed MDL guard safety and spotted the `^ (i // 4)` XOR term via `centered_xor_residual_24`, yet empirically revealed that lightweight Flash-Lite still suffers stochastic variance across runs, misplaces `+ 500` inside `^`, and doubles cost under bounded thinking without surpassing non-thinking `EXP-004c`—motivating stronger reasoning models or fine-tuned local LoRA specialists.

---

## 7. Future Work & Conclusion

> `[STATUS: EVIDENCE-LOCKED — v0.6 ready for 2-column LaTeX export (paper/main.tex) and demo recording.]`

### 7.1 Future Work
1. **Fine-Tuned Local Specialist Synthesizer (LoRA):** Train a compact 1.5B–7B coding model on synthetic `(Microscope Dossier → verified KolLang)` traces to eliminate lightweight-LLM sampling variance and cloud API cost (`future.md` Approach 3).
2. **Edit-Synchronized Residual Streams for Semi-Structured Logs:** Add optional `SKIP`/`INS` synchronization tokens so variable-length system logs and JSON records benefit from programmatic template synthesis.
3. **Continuous Coverage-Guided Fuzzing:** Integrate `cargo-fuzz` / AFL++ / OSS-Fuzz targets alongside our deterministic 200k native and 10k Wasm32 fuzzers for long-horizon hardening.
4. **Empirical Crossover with Overfitted Neural Codecs (INR):** Map the exact data-regime boundary where symbolic `KolVM` bytecode beats per-file neural predictors (`COOL-CHIC` / `COIN` + residuals) across discrete telemetry versus continuous high-dimensional media.

### 7.2 Conclusion
We demonstrated that lossless algorithmic compression need not choose between the blind substring matching of classical dictionary coders and the multi-gigabyte symmetric GPU decompression wall of neural arithmetic coding—nor accept fragility on real-world third-party files. By pairing `#![no_std]` universal table and binary lifters (`GeneralTable`, `FramedBinary`), stationary and non-stationary symbolic synthesis with topological cross-channel causal discovery, optional iterative LLM `KolLang` synthesis, and an 8-codec predictive residual racer inside a zero-`unsafe`, fuel- and memory-metered virtual machine (**$C_{\text{wasm\_minimal}} = 79.61$ KiB**, **$C_{\text{wasm\_full}} = 141.69$ KiB**), **The Kolmogorov File Compressor** eliminates the exact-match cliff of pure code-generation compression (85.7% collapse → 0.0%), beats `zstd -19`, `xz -9`, `brotli -11`, `Col-Delta`, `LPC4`, and `Apache Parquet v2` across **9/9 structured core workloads** and **4/4 genuine third-party scientific, medical, ocean-buoy, and seismic datasets** (`1.23×–2.86×` raw vs. `zstd -19`; `1.28×–1.65×` columnar vs. strongest domain baselines even under zero-Zstd $C_{\text{minimal}}$), shrinks 10 MB telemetry **3.60× smaller than `zstd -19`**, withstands **200,000 native + 10,000 Wasm32 adversarial fuzz inputs with zero panics**, and unpacks bit-for-bit anywhere with zero AI.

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
| `v0.3` | 2026-12-09 | Phase 1 Automation, Baselines & Ablations | Updated $C_{\text{cli\_native}} = 210{,}432$ B; populated §4.4.1–§4.4.2 (Microscope, Lifter, Classical Solvers), §5.1–§5.4 (12-file 4-tier Table 1–4 verified vs. `gzip/xz/brotli/zstd-19` + Ablations A/B/C), and §6.1/§6.3 honest negative results backed by `EXP-001` (`8626380`) & `EXP-002` (`3db3246`). | `evidence/runs/EXP-002_phase1_fixed_solvers.json`, `evidence/visuals/fig1–fig3` |
| `v0.4` | 2026-12-09 | Phase 2 `LIFT_CSV_SCHEMA`, `KolLang`, Detective & Ablation D | Updated $C_{\text{cli\_native}} = 216{,}576$ B; locked §4.2 CSV lift & §4.4.3 `KolLang` + L1 polisher + pluggable Iterative LLM loop; updated Table 2 (`t3_iot_telemetry_ascii.csv`: `42,993 B → 6,144 B`, 3.15× vs `zstd-19`), locked Ablation D (`85.7%` exact-only collapse vs `0.0%`), added `KolLang` expressiveness metrics (`EXP-003`, `14c113a`). | `evidence/runs/EXP-003_phase2_csv_kollang_ablationD.json`, `fig1_exp003`, `fig4` |
| `v0.5` | 2026-12-09 | Live Gemini `EXP-004`/`004b` & Phase 4 Fuzzing/Wasm/X-Ray | Locked Abstract, Conclusion, exact **$C_{\text{wasm}} = 53{,}287$ B (52.04 KB)**, live `gemini-3.5-flash-lite` results (`EXP-004`/`004b`, `6557078`), 100k adversarial security fuzzer (`EXP-005`, 0 panics, `45cbb1e`), 6/6 x86-vs-Wasm `SHA-256` parity, and live Kolmogorov X-Ray browser demo screenshots (`fig5`–`fig6`). | `EXP-004`, `EXP-004b`, `EXP-005`, `wasm_parity_report.json`, `fig5`–`fig6` |
| `v0.5.1` | 2026-12-09 | Red-Team Audit & 3rd-Party Reality Check (`EXP-006`, `EXP-007`) | Added `failed.md` to AI Boot Protocol documenting home-field synthetic bias, 3 verified release-mode security panic PoCs (`BUG-SEC-01`–`03`), 14 code/compiler/polisher bugs, strong domain baselines (`Delta+zstd`, `LPC4+zstd`, `Parquet v2`), and first genuine 3rd-party real-world benchmark (`EXP-007`: 0/4 raw wins, 0/6 wins vs `Delta1/LPC4+zstd`). | `failed.md`, `EXP-006`, `EXP-007` |
| `v0.6` | 2026-12-09 | Full v0.2 Remediation & Real-World Validation (`EXP-008`, `EXP-005b`) | Removed all placeholder and draft tags; fixed Table 1 sums (`1.29 MiB` frozen core + `3.30 MiB` genuine Tier-3 = `4.59 MiB`) and `256 MiB` limit; relabeled synthetic IoT as `Tier2b_SyntheticIoT` and froze prose to Canterbury `alice29.txt`; reported dual **$C_{\text{wasm\_minimal}} = 81{,}517$ B (79.61 KiB)** / **$C_{\text{wasm\_full}} = 145{,}090$ B (141.69 KiB)**; added Table 2a strong domain baselines (9/9 wins), Table 2b genuine 3rd-party real-world turnaround (**4/4 raw wins** & **4/4 columnar wins** even under $C_{\text{minimal}}$), Table 3 10 MB fair `SHA-256` decode scaling (**3.60×** vs `zstd-19`, 19.98 vs 137.4 MB/s), Table 4 5-seed variance, and §6.1 `BUG-SEC-01..03` disclosure + 200k native / 10k Wasm32 fuzzing + 23/28 red-team recovery + clean-room spec verification. | `EXP-008_v2_comprehensive.json`, `EXP-005b_security_fuzz_v2.json`, `wasm_parity_report.json` |
| `v0.6.1` | 2026-12-09 | Live v0.2 Gemini 3.5 Flash Lite Reruns (`EXP-004c`, `EXP-004d`) | Added live v0.2 multi-turn `gemini-3.5-flash-lite` results (`EXP-004c`: **3/3 Tier-2 wins** over v0.2 Classical & `zstd-19` at `2.49×–6.27×` for \$0.0048, 1-round off-quantile `i=3741` early-stop; `EXP-004d`: paired `--thinking-budget 2048` ablation billing 14,343 `thinking_tokens`, **0 compile errors**, **0 VM traps**, timeout recovery) and updated test count to **23/23 `pytest`**. | `EXP-004c_llm_detective_v3_flash_lite.json`, `EXP-004d_llm_detective_v3_flash_lite_thinking.json` |
