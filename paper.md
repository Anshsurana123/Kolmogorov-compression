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
| **Abstract** | `EVIDENCE-LOCKED` | All v2.0 (`EXP-000`–`EXP-026`) `KolVM-CL`, `KolVec`, `BB-ANS`, Stitch, & Beyond-Storage metrics verified | 220–280 words |
| **1. Introduction & Motivation** | `EVIDENCE-LOCKED` | Explicit scope boundary + 3-layer attribution + 5-wall closure verified (`CLM-001`–`CLM-025`) | 450–550 words |
| **2. Theoretical Foundations & Formulation** | `EVIDENCE-LOCKED` | Dual $C_{\text{wasm\_minimal}} = 97.04$ KiB (`99,369 B < 100 KiB`) / $C_{\text{wasm\_full}} = 172.22$ KiB (`176,349 B`) + closed-loop `KolVM-CL` + `BB-ANS` ELBO locked | 400–500 words |
| **3. Related Work & Exact Gap** | `EVIDENCE-LOCKED` | 52 primary-source verified citations incl. `ZPAQ`/`ZPAQL`, `AnyBlox`, `F3`, `Iachnyk et al.`, `Pcodec`, lossless INRs, `TSCom-Bench`, `LGuess`/`EggMind`, `Shaw et al.`, `Stitch`, `BB-ANS` (`LITERATURE.md`) | 550–700 words |
| **4. System Architecture & Method** | `EVIDENCE-LOCKED` | `.kol` v1–v5 (`KolVM-CL`, `KolVec` SIMD128, `CALL`/`RET`/`EMIT_SLICE`, `0x0D CL_BB_ANS`, `0x04 MODE_CONDITIONAL_DELTA`, Pushdown Queries, Progressive Streaming) | 800–1,000 words |
| **5. Experimental Protocol & Evaluation** | `EVIDENCE-LOCKED` | `EXP-000`–`EXP-026` (all 5 walls closed: `EXP-016`–`020` Track 3A/3B + `EXP-022`–`024` Phase 4 `v2.0` + `EXP-026` Executive Verdict Closure) | 1,000–1,300 words |
| **6. Security, Failure Modes & Limitations** | `EVIDENCE-LOCKED` | Round-1 + Round-2 + v2.0 200k native (`EXP-025a`) + 100k dual-Wasm32 (`EXP-025b`) fuzz, 18/18 parity, clean-room v1–v5 decoder, honest Levin-$Kt$ & `genomics_ref_u8` boundaries | 600–750 words |
| **7. Future Work & Conclusion** | `EVIDENCE-LOCKED` | Phase 3 (`v1.0`) & Phase 4 (`v2.0`) complete (`EXP-026` `"all_gates_passed": true`); ready for 2-column LaTeX export (`paper/main.tex`) | 250–350 words |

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

# The Kolmogorov File Compressor: Unified `< 100 KiB` Sandboxed Executable Data (`KolVM-CL`, `KolVec` SIMD128, `BB-ANS`, and Stitch Grammars)

**Author:** Ansh (Independent Research Project)  
**Version:** `v2.0` (`EVIDENCE-LOCKED`, December 2026)  
**Reproducibility & Artifacts:** Full Rust/Python/WebAssembly codebase, `.kol` v1–v5 specification, full clean-room v1–v5 independent decoder, live Wasm32 Structure Function Explorer, and immutable JSON logs (`evidence/runs/EXP-000`–`EXP-026`, `EXP-004e`, `EXP-005b`) included in workspace.

---

## Abstract

> `[STATUS: EVIDENCE-LOCKED — v0.8, backed by EXP-000 through EXP-015, EXP-004e & EXP-005b.]`

True Kolmogorov compression—automatically discovering the shortest general program reproducing an arbitrary unknown file—is uncomputable, and even time-bounded $Kt(x)$ synthesis has an intractable search space. We do **not** claim to solve that general problem: on natural English prose (`alice29.txt`), compiled binaries, source code, and 50,000 digits of $\pi$, our system still falls back to dictionary coding (`zstd -19 + 52 B`) or the $\log_2 10$ Shannon limit. Instead, we present **The Kolmogorov File Compressor (`v0.3`)** as a unified, zero-`unsafe`, `#![no_std]` WebAssembly/native universal decompressor (**$C_{\text{wasm\_minimal}} = 83{,}693$ B / 81.73 KiB** pure zero-Zstd; **$C_{\text{wasm\_full}} = 147{,}316$ B / 143.86 KiB** with pure-Rust `ruzstd`) that integrates **three cleanly separated lossless compression layers** under strict two-part Minimum Description Length (MDL) accounting—and we **empirically isolate which layer actually does the work** (`EXP-009`, `EXP-014`):

1. **Layer 1 (Format-Aware Structural Lifting):** Auto-inferred `#![no_std]` `GeneralTable` (CSVs, ISO-8601 timestamps, decimals, fixed-width buoy tables, canonical exception-omitted columns with RLE cell patches) and `FramedBinary` (prefix headers, Big-Endian, float-sortable IEEE-754, mixed structs, 12-bit packed ECG pairs)—the same typed-schema paradigm as Meta's OpenZL and Apache Parquet.
2. **Layer 2 (Classical Predictive DSP Residual Coding):** Pure-integer `#![no_std]` in-place streaming ($O(1)$-RAM) `DELTA_ZIGZAG_RANS`, DC-invariant `LPC_AR_ZIGZAG_RANS` (strided 65k fitting, orders `{2,4,6,8}`), `SPLIT_ESCAPE_RANS` with pure-integer min-KL rANS frequency scaling, and optional ZigZag byte-shuffled `MOD_DELTA_ZSTD` (`0..=8`).
3. **Layer 3 (Sandboxed Two-Part MDL Program Synthesis):** A 10-instrument mathematical microscope (WHT, Berlekamp-Massey, Matrix Pencil, LLL/Diff-GCD, Transfer Entropy DAG, Bit/Byte-Plane MI, Wrap-Jump, Volatility Contrast), classical symbolic/causal solvers, **domain-agnostic zero-cost vectorized bottom-up observational-equivalence SyGuS**, and an optional MDL-guarded LLM (`KolLang` v0.3 → 41-op `KolVM` bytecode, verified to `0/1,000` differential miscompilations).

Nested 4-layer attribution (`EXP-009`, `EXP-014`) exposes a sharp regime boundary that prevents conflating classical engineering with program discovery. On **genuine third-party real-world datasets** (`Open-Meteo` weather, `PhysioNet MIT-BIH` ECG, `NOAA` buoy, `USGS` earthquakes), **Layers 1 + 2 perform 95.3%–100.0% of the compression work** (`1.23×–2.75×` vs. blind byte-stream `zstd -19`, including a `-47.0%` raw NOAA Buoy `$C_{\text{min}}$` cut to `24,498 B` beating `xz-9` without Zstd, narrowing to **`1.07×–1.14×`** against specialized **`FLAC -12`** and **`WavPack -3`**, while losing **`0.43×–0.47×`** to **`ALP`** on decimal-origin raw IEEE-754 `f64` columns). Layer 3 (`KolVM` programs) contributes **`0.00%`** on MIT-BIH ECG (the open-loop batch generator bottleneck), `+0.11%–0.54%` on NOAA/USGS, and **`+4.68%`** on columnar Boston weather (`dew ≈ f(temp, hum)`). Conversely, on **algorithmic, bitwise, periodic, and causally coupled telemetry** (Tier 1/2/2b & `EXP-015`), Layer 3 delivers **`1.21×–483.4×` ($C_{\text{full}}$) savings *beyond* Layers 1 + 2**, with zero-cost vectorized SyGuS autonomously compressing `bitwise_xor` (`471 B`, `27.85×` vs. `zstd-19`, `4.43×` smaller than live `gemini-3.5-flash-lite` in `72.9 ms`) and `modular_sawtooth` (`540 B`, `5.45×` vs. `zstd-19`, `2.29×` smaller than live Gemini in `21.8 ms`). After a second self-inflicted red-team audit (`EXP-010` → `EXP-011`, **`0/10` defects reproduced**), the decompressor decodes 10 MB telemetry **+40.1% faster** (`28.0 MB/s`) and withstands **200,000 native + 100,000 dual-Wasm32 fuzz inputs with zero panics, zero traps, and `1.63 MiB` peak Wasm RAM**.

---

## 1. Introduction

> `[STATUS: EVIDENCE-LOCKED — Every contribution below maps 1-to-1 to VERIFIED claims CLM-001..CLM-012 in CLAIMS_MATRIX.md.]`

Lossless data compression underpins modern storage, networking, and scientific archiving, yet mainstream compressors—such as `DEFLATE` (`gzip`), `LZMA` (`xz`), `Brotli`, and `Zstandard` (`zstd`)—operate almost exclusively on surface-level statistical redundancy: matching copied substrings and assigning shorter prefix codes to frequent symbols. When a file is generated by a concise mathematical, algorithmic, or physical rule whose byte stream exhibits high surface entropy or long-range nonlinear structure (e.g., deterministic chaotic recurrences, multi-harmonic telemetry, coupled physical channels, or scientific tables), dictionary compressors fail to approach the true generating complexity.

In principle, Algorithmic Information Theory defines the ultimate lossless limit via **Kolmogorov complexity** $K(x)$: the length of the shortest program that outputs $x$ and halts [Kolmogorov, 1965; Li & Vitányi, 2008]. Although $K(x)$ is uncomputable, two recent waves of neural research have attempted to approximate it—and hit opposite walls:

1. **The Symmetric Decompression Wall (Neural Arithmetic Coding):** Delétang et al. [2024] showed that foundation LLMs paired with arithmetic coding act as powerful general-purpose compressors, and systems like `NNCP`, `ts_zip`, `LLMZip` [Valmeekam et al., 2023], and `FineZip` [Mittu et al., 2024] demonstrated strong text compression ratios. However, anyone opening the archive must run the *exact same multi-gigabyte model* with bit-identical floating-point execution—costing hours per 10 MB on consumer hardware or requiring flagship GPUs just to unzip a file.
2. **The Exact-Match Cliff (Pure Code-Generation Compression):** Yoran et al. [2025] introduced *The KoLMogorov Test*, prompting code-generating LLMs (and fine-tuned `SeqCoder-8B`) to write the shortest program reproducing a sequence directly. While eliminating neural decompression on synthetic rules, demanding 100% exact program output causes near-total collapse on noisy real-world sequences (88%–99% of audio-MFCC test cases fail within the first 16 characters).

**Our Core Thesis & Explicit Scope Boundary:** Rather than claiming to solve uncomputable general Kolmogorov compression—where arbitrary unknown files (natural language, compiled binaries, digits of $\pi$) still hit the $K(x)/Kt(x)$ wall—we build and rigorously dissect an **asymmetric, three-layer unified compressor** combining (1) format-aware structural lifting, (2) FLAC/WavPack-style predictive DSP residual coding, and (3) sandboxed two-part MDL program synthesis (`KolVM`) inside one tiny, deterministic, zero-AI universal decompressor. Crucially, we treat **component attribution** as a primary scientific obligation: separating exactly where classical lifting + DSP does the work from where embedded program synthesis genuinely surpasses classical DSP and specialized domain codecs.

### Contributions
1. **Three-Layer Unified Architecture, Zero-Cost SyGuS & Empirical Attribution Map (`CLM-004`, `CLM-005`, `CLM-008`, `CLM-011`, `CLM-012`):** A unified lossless pipeline combining `#![no_std]` auto-inferred format lifters (`GeneralTable`, `FramedBinary`), an 8-codec in-place streaming ($O(1)$-RAM) predictive DSP residual racer (`SplitEscapeRans`, `DeltaZigZagRans`, strided 65k orders `{2,4,6,8}` DC-invariant `LpcArZigZagRans`, pure-integer min-KL rANS scaling, optional ZigZag `ModDeltaZstd` filters `0..=8`), a **10-instrument mathematical microscope**, domain-agnostic **zero-cost vectorized bottom-up OE-SyGuS**, and classical + optional MDL-guarded LLM `KolVM` synthesis—paired with a 4-layer attribution ablation (`EXP-009`, `EXP-014`) separating Lift, DSP (`HALT`), and `KolVM` synthesis on every workload.
2. **Safe, Deterministic Zero-AI Decompressor with Dual Transparent Footprint Accounting (`CLM-001`, `CLM-002`, `CLM-003`, `CLM-006`):** A self-contained `.kol` v1/v2 binary format (fully verified across all 4 modes, 5 lifters, 8 codecs, and 41 opcodes by a clean-room Python decoder) and a zero-`unsafe`, zero-syscall, fuel- and memory-metered `#![no_std]` virtual machine (`KolVM` v0.3) compiling to **$C_{\text{wasm\_minimal}} = 83{,}693$ bytes (81.73 KiB)** without Zstd and **$C_{\text{wasm\_full}} = 147{,}316$ bytes (143.86 KiB)** with pure-Rust `ruzstd`, hardened across two adversarial red-team audits (`EXP-006`→`EXP-008`, `EXP-010`→`EXP-011` `0/10` defects reproduced) to 0 panics across **200,000 native + 100,000 dual-Wasm32 fuzz inputs** (`1.63 MiB` peak Wasm RAM), **0/1,000 `KolLang` differential miscompilations**, and **9/9 x86-vs-Wasm `SHA-256` parity**.
3. **Contamination-Aware Evaluation Against Specialized Signal & Float Codecs (`CLM-007`, `CLM-008`, `CLM-010`, `CLM-011`, `CLM-012`):** Evaluation across 12 frozen synthetic/negative-control files, 3 hard non-elementary SyGuS/LLM challenges (+ 3 unseen OOD formulas), and 4 genuine third-party public datasets (`Open-Meteo`, `PhysioNet MIT-BIH`, `NOAA`, `USGS`) against blind codecs (`zstd-19`, `xz-9`, `brotli-11`), columnar baselines (`Col-Delta+Shuf+zstd`, `Col-Delta+ZigZag+Shuf+zstd`, `LPC4`, `Parquet v2`), and real specialized codecs (**`FLAC -12`**, **`WavPack -3`**, and **`ALP`**), documenting both decisive `KolVM`/SyGuS wins and honest losses/limits.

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

1. **Dual Explicit Constant Reporting (`EXP-013`, `wasm_parity_report.json`):** We compile and benchmark *two* standalone zero-`unsafe` WebAssembly universal decompressors from the same `#![no_std]` Rust core:
   * **$C_{\text{wasm\_minimal}} = 83{,}693$ bytes (81.73 KiB, `web/kol_wasm.wasm`):** Zero external compression libraries—contains only 41-op `KolVM` v0.2, fixed-point LUT/Taylor trig + CORDIC/`exp`/`ln`/`isqrt`, `GeneralTable` + `FramedBinary` unlifters, 7 in-place streaming $O(1)$-RAM pure residual decoders (rANS, split-escape, delta-rANS, LPC-AR rANS, sparse RLE), bounded live bytecode disassembler, and compact software `SHA-256`.
   * **$C_{\text{wasm\_full}} = 147{,}316$ bytes (143.86 KiB, `web/kol_wasm_full.wasm`):** Adds the pure-Rust `#![no_std]` `ruzstd` decoder (+63.62 KiB) to unlock ZigZag byte-shuffled `ModDeltaZstd (0x07, filters 0..=8)` and strict-EOF `ZstdFallback (0x02)`—still over **$100{,}000\times$ smaller** than an 8B neural compressor's weights. The full Windows x86-64 native CLI (`kol-cli.exe`, bundling packer, persistent RPC worker, native `zstd`, and 200k fuzzer) measures $C_{\text{cli\_native}} = 720{,}896$ bytes.
2. **No-Oracle Rule & Levin $Kt$ Wall (`THEORY.md`):** The 41-opcode ISA contains only general-purpose integer, bitwise, control-flow, memory, fixed-point math, and DAG-guarded channel-read primitives—zero dataset constants or domain templates. Furthermore, linear decode-time fuel limits $T_{\max}(N) = O(N)$ deliberately enforce a resource-bounded $Kt$ wall: quadratic-time spigot programs (e.g., $O(N^2)$ digits of $\pi$) cannot execute within interactive decompression budgets without violating zip-bomb defenses.

### 2.3 Incompressibility Bound & Mandatory Fallback
By the Pigeonhole Principle, for any lossless encoder, at least $1 - 2^{-k}$ of all $N$-byte files cannot be compressed by $k$ bits. Whenever no lifted program beats raw or fallback coding:
$$\min_{\Phi, p} L_{\text{total}}(x; \Phi, p) \ge \min\!\big(L_{\text{hdr}} + L_{\text{zstd}}(x),\; L_{\text{hdr}} + |x|\big)$$
our encoder deterministically selects `MODE_ZSTD_FALLBACK` (under $C_{\text{full}}$, bounding arbitrary unstructured data to `zstd -19 + 52 B`) or `MODE_RAW_FALLBACK` (bounding incompressible random/encrypted blobs to exact `+52 B`).

### 2.4 Beyond Two-Part MDL & The Open-Loop Batch Bottleneck
While Two-Part MDL ($L(p) + L(r)$) yields a clean, exact optimization objective, it carries two well-known information-theoretic and architectural limits analyzed in `THEORY.md`:
1. **Parameter Penalty vs. Prequential MDL & Bit-Back Coding:** Explicit encoding of $k$ parameters in $p$ incurs an $O\!\left(\frac{k}{2}\log_2 N\right)$ penalty (matching minimax NML regret [Grünwald, 2007]). **Prequential MDL** [Rissanen, 1984] and **Context Tree Weighting (CTW)** [Willems et al., 1995] avoid static model headers via sequential online prediction $L_{\text{preq}} = \sum_t -\log_2 P(x_t \mid x_{<t})$, while **Bit-Back Coding (`BB-ANS`)** [Townsend et al., ICLR 2019] amortizes latent-parameter bits down to $D_{\text{KL}}(q(\theta \mid x)\,\|\,p(\theta))$. The **Kolmogorov Structure Function** $h_x(\alpha)$ [Vereshchagin & Vitányi, 2004] characterizes the exact complexity-randomness Pareto knee separating meaningful structure from noise, and recent Kolmogorov–deep-learning and Singular Learning Theory bridges [Shaw et al., ICLR 2026; Urdshals et al., 2025] explain why concise discrete programs outperform over-parameterized black-box models in low-$K$ regimes while gradient optimizers struggle to find them from random initialization.
2. **Open-Loop Batch Execution Bottleneck:** Because `KolVM` executes to completion before residual coding begins—emitting only additive point predictions $\hat{x}_t$ into a homoscedastic Order-0 coder—embedded programs cannot observe true decoded samples $x_t$ online, emit local volatility contexts $\hat{\sigma}_t$, or express bijective non-additive transforms. This single structural constraint explains why Layer-3 VM share drops to `0.00%` on stochastic hospital ECG (`EXP-009`) and why decimal-origin floats lose to `ALP`, directly motivating closed-loop predictive execution (`KolVM-CL`) in Phase 2 (`whatnext.md`).

---

## 3. Related Work & The Exact Research Gap

> `[STATUS: EVIDENCE-LOCKED — Grounded in 52 primary-source verified citations from LITERATURE.md (Phase 0 positioning audit complete).]`

Prior work attempting to surpass classical dictionary compression spans five families, each illuminating a concrete gap or trade-off relative to our system (full taxonomy in `LITERATURE.md`).

### 3.1 Self-Describing Bytecode VMs, Context-Mixing & Neural Arithmetic Coding
**`ZPAQ` / `ZPAQL`** [Mahoney, 2009–2016] is the true historical ancestor of `Kol`: it pioneered self-describing lossless archives embedding a deterministic, sandboxed bytecode VM (`HCOMP`/`PCOMP`, ~80–120 KB `libzpaq`, 5–80 MB/s via x86-64 JIT) with closed-loop per-byte context hashing feeding an adaptive bit mixer. We explicitly differentiate `Kol` from `ZPAQ`: `ZPAQL` executes hand-authored per-bit context-mixing configs for general text/binaries, whereas `Kol` targets **automated algebraic, scientific, and neuro-symbolic program synthesis** with typed structural lifting and explicit WebAssembly $C_{\text{minimal}}$/$C_{\text{full}}$ accounting—while recognizing `ZPAQL`'s closed-loop design as the exact missing architectural ingredient behind `Kol` v0.2's open-loop ceiling.

Pure statistical context-mixing engines such as `cmix` and its Hutter Prize derivatives (`starlit`, `fx-cmix`, and `fx2-cmix-T`, which reached 100.4 MB on the 1 GB `enwik9` corpus in July 2026) achieve extraordinary text ratios (~0.80 bpc) but impose symmetric multi-hour CPU execution and ~10–32 GB RAM requirements for decompression. Similarly, **Language Modeling Is Compression** [Delétang et al., ICLR 2024] demonstrated that foundation LLMs (Chinchilla 70B) paired with arithmetic coding compress text, images, and audio competitively—yet documented severe weight-overhead, context-window, and compute walls. Practical LLM compressors such as `LLMZip` [Valmeekam et al., 2023] (~9.5 days per 10 MB), `FineZip` [Mittu et al., 2024] (~4 hours per 10 MB via LoRA), and Fabrice Bellard's `NNCP` and `ts_zip` (~1 MB/s on an RTX 4090) all retain **symmetric neural decompression** and **floating-point non-determinism** hazards where 1-ULP GPU shifts desynchronize arithmetic decoding. Our design breaks this symmetry by moving search/AI strictly to compression time.

### 3.2 Direct Code-Generation Compression & Synthesized Codecs
Closest in philosophy, **The KoLMogorov Test** [Yoran et al., 2025] prompts LLMs (GPT-4o, Llama-3.1-405B) and a fine-tuned specialist (`SeqCoder-8B`) to output the shortest program reproducing a sequence directly, but collapses on noisy real-world sequences (88%–99% of audio-MFCC cases fail within 16 characters) due to the absence of a residual channel. More recently, **The Case for Synthesized Data Compression** [Iachnyk et al., `arXiv:2610.09913`, Oct 2026] uses AI coding agents to synthesize custom per-dataset C/AVX-512 columnar codecs embedded in self-describing files, reaching up to **13 GB/s** decompression (~2× over general-purpose codecs). While Iachnyk et al. validate our synthesis-plus-embedded-decoder bet, their vectorized native/SIMD execution exposes a ~**650× decode-throughput gap** against `Kol` v0.2's ~20 MB/s scalar VM.

### 3.3 Executable Columnar Formats, Numeric/Time-Series Codecs & Lossless Model Storage
Modern columnar storage frameworks—**`AnyBlox`** [Gienieczko et al., PVLDB 2025, Best Research Paper] and **`F3`** [Zeng, McKinney, Patel, Pavlo, Zhang, PACMMOD '25 / SIGMOD '26]—embed portable WebAssembly decoders directly inside data files for GB/s DuckDB/Spark/Arrow scanning, solving format ossification via host Wasm runtimes (whereas `Kol` ships a single self-contained 80 KiB universal VM without relying on an external Wasmtime host). For structured ML checkpoints, **`Brevis`** [Shi et al., `arXiv:2608.02162`, 2026] synthesizes reversible-operator DSL programs via bounded A* (~33.9% storage reduction, 6.61 GB/s decode), alongside specialized BF16/FP16 lossless weight codecs **`ZipNN`** [Hershcovitch et al., 2025], **`DFloat11`** [Zhang et al., NeurIPS 2025], and **`ZipServ`** [Fan et al., ASPLOS 2026]. **Meta OpenZL** [2025] embeds a self-describing DAG of typed codecs configured via human-authored SDDL schemas.

For numeric and time-series data, **`Pcodec` (`pco`)** [Loncaric et al., `arXiv:2502.06112`, 2025] represents the strongest modern Rust baseline (~150 KB, 1–4 GiB/s), combining automatic latent decompositions (`IntMult`/`FloatMult`/`FloatQuant`), deltas, optimal binning, and tANS—joining **`ALP`** [Afroozeh et al., SIGMOD 2024], **`Sprintz`** [Blalock et al., 2018], **`Gorilla`** [Pelkonen et al., 2015], **`BUFF`** [Liu et al., 2021], **`Chimp128`** [Liakos et al., 2022], **`Elf`** [Li et al., 2023], **`FLAC`**, **`WavPack`**, `Apache Parquet v2`, and grammar coders (`Sequitur`, `Re-Pair`). Comprehensive multi-domain time-series evaluation suites (**`Matt et al.`** ETH Zürich, `arXiv:2510.07015`; **`TSCom-Bench`**, Wan et al., ICLR 2026, `arXiv:2509.21002`) benchmark 30+ such pipelines and neural backbones. **Relation to our layers:** Our Stage-1 lifters occupy the same typed-schema paradigm as OpenZL/Parquet (auto-inferred, `#![no_std]` compact), while our Stage-2 residual codecs use FLAC/WavPack-style integer LPC + ZigZag + rANS. Our contribution is unifying both with sandboxed `KolVM` synthesis and empirically isolating Layer 3 vs. Layers 1+2 (`EXP-009`).

### 3.4 Lossless & Lossy Overfitted INRs, E-Graphs & Symbolic Regression
Early overfitted Implicit Neural Representations (**`COIN`** [Dupont et al., 2021], **`COOL-CHIC`** [Ladune et al., 2023]) targeted lossy media, and **`N-O Cool-chic`** [Blard et al., `arXiv:2607.13723`, 2026] achieves ~1,000× faster encoding of *lossy* overfitted INRs via learned inference. Crucially, **2025–2026 works proved strictly lossless INRs are achievable**: **`FNLIC`** [Zhang et al., CVPR 2025] overfits per-image latent-variable distributions, **Han et al.** [CVPR 2025] achieve lossless 2D image and 16-bit audio INRs via bit-plane decomposition, **`LINR-PCGC`** [Huang et al., ICCV 2025] compresses point-cloud geometry losslessly, and **`Lossless-INR`** [Tang et al., IEEE VIS 2026] achieves zero-bit-error 3D volumetric INRs. Rather than claiming INRs are inherently lossy, we distinguish *dense differentiable programs* (lossless INRs, excelling on smooth high-dimensional fields) from *sparse symbolic + integer bytecode programs* (`Kol`, delivering 10×–100× smaller model descriptions and exact zero-residual laws on discrete/algebraic signals). For symbolic search and program optimization, **`PySR`** [Cranmer, 2023] and **`LLM-SR`** [Shojaee et al., 2024] guide equation discovery (without lossless binary archiving), while e-graph + LLM optimizers **`LGuess`** [Peng et al., `arXiv:2511.00403`, 2025] and **`EggMind`** [Yin et al., `arXiv:2604.17364`, 2026] offer semantics-preserving bytecode minification paths.

### 3.5 Security of Executable Archive Formats
Embedding computation inside compressed formats carries well-documented security risks: **FORCEDENTRY** (`CVE-2021-30860`) [Beer & Groß, 2021] chained ~70,000 JBIG2 compression refinement segments to build a Turing-complete virtual CPU inside a PDF image decoder for a zero-click exploit, while Fifield [2019] demonstrated a non-recursive 10 MB zip bomb expanding to 281 TB. Unlike ad-hoc script execution, we design our decompressor around strict memory isolation, zero `unsafe` Rust, zero syscalls, checked arithmetic, deterministic fixed-point execution, and hard fuel/output/RAM ceilings.

---

## 4. System Architecture & Method

> `[STATUS: EVIDENCE-LOCKED — v0.3 complete across crates/kol-core, kol-wasm, kol-cli, and python/kol/ (25 std / 24 no_std Rust tests + 39 pytest suites passing).]`

### 4.1 Deterministic Sandboxed Virtual Machine (`KolVM` v0.2 / Hardened v0.3)
To eliminate both floating-point cross-platform drift and executable-archive security flaws (*FORCEDENTRY* / zip bombs), `KolVM` (`crates/kol-core/src/vm.rs`) is implemented as a strictly `#![no_std]`, `#![forbid(unsafe_code)]` register VM in Rust (with `#![deny(unsafe_code)]` and zero `unsafe` blocks in `crates/kol-wasm/src/lib.rs`), zero OS syscalls, and zero host FFI:
* **Architecture & 41-Opcode ISA:** 16 signed 64-bit registers (`r0..r15`), a bounded scratchpad (`max_scratch_words = 4,096`, 32 KiB), and **41 general-purpose opcodes** (`0x00..=0x28`, full table in `THEORY.md`) covering wrapping integer arithmetic, bitwise ops, truncating and Euclidean div-mod (`DIV_EUCLID`), `ABS`/`MIN`/`MAX`, conditional jumps, scratchpad memory, multi-width `EMIT_{U8,I16LE,I32LE,I64LE}`, and **DAG-enforced cross-channel causal reads** (`READ_CH_{U8,I16LE,I32LE,I64LE}`, strictly trapping if `ch_idx >= current_channel` or if `checked_add` bounds fail).
* **Fast Bit-Exact Non-FPU Fixed-Point Math (`I32F32`):** All non-linear math (`FX_MUL`, `FX_DIV`, `FX_SIN`, `FX_COS`, `FX_SQRT`, `FX_EXP`, `FX_LN`) executes in pure integer `i64`/`i128`/`u128` arithmetic with zero hardware FPU or host `libm` calls. Trig functions use 96-bit `Q64` range reduction (verified 0-ULP exact in `EXP-010`/`EXP-011`) + a `[u32; 256]` quarter-wave sine LUT + 2nd-order Taylor interpolation—cutting error to **$< 22$ ULPs** while accelerating harmonic decompression **~12×** identically on x86-64, ARM64, and `wasm32`.
* **Fuel, Output & Total-Memory Bounds (`v0.3` Hardened):** Every instruction decrements a caller-bounded fuel counter (default $F_{\max}(N) = 64N + 100{,}000$), trapping infinite loops cleanly (`VmError::OutOfFuel`). In v0.3, `ChunkedStream` shares ONE cumulative `remaining_fuel` budget across all sub-chunks and rejects empty chunks; `vm.rs` uses `try_reserve_exact` to prevent power-of-two Vec over-allocation; `kol-wasm` runs `decompress(...)` BEFORE bounded disassembly (`<= 4,096` insns/ch, skipped on header/limit rejections); and archive headers exceeding `max_output_bytes` (default **256 MiB**) or `max_total_memory_bytes` (default 512 MiB, including one shared cumulative 64-col table exception budget) are rejected *before* allocation.

### 4.2 Self-Contained Binary Archive Format (`.kol` v1 & v2)
`.kol` archives (`spec/FORMAT.md`, fully verified across all 4 modes, 5 lifters, 8 residual codecs, and 41 opcodes by `tests/test_format_spec_independent_decoder.py`) maintain full backward compatibility with v1 (`0x01`) while adding v2 (`0x02`) universal lifting and fallback modes behind a fixed **52-byte little-endian header** (`KOL1` magic, version, mode, lift ID, channel count $M \in [1, 64]$, `original_size`, 32-byte `SHA-256` digest, and 4-byte lift metadata):
* **Archive Modes & Canonical Strictness (`v0.3`):** `0x00 RAW_FALLBACK` (+52 B exact cap), `0x01 PROGRAM_RESIDUAL` (strictly requiring `num_channels == 1` when `lift == LIFT_NONE`), `0x02 ZSTD_FALLBACK` (v2, direct Zstd frame bytes via pure-Rust `ruzstd` with strict EOF trailing-byte rejection and bounded window size), and `0x03 CHUNKED_STREAM` (v2, upfront `(c_len, r_len)` index table with cumulative fuel accounting and empty-chunk rejection).
* **Universal `#![no_std]` Structural Lifters:**
  * `0x01 LIFT_FIXED_STRIDE` & `0x02 LIFT_CSV_SCHEMA` (v1 backward-compatible).
  * `0x03 LIFT_GENERAL_TABLE` (`table.rs`, v2/v0.3): Handles arbitrary UTF-8 comment/metadata preambles, quoted CSVs, `;`/`\t`/`|` delimiters, and fixed-width space-aligned scientific tables (e.g., NOAA buoy files). Supports typed columns (`Int32`, `Int64`, `FixedDec32`, `FixedDec64`, calendar-exact Howard Hinnant `Iso8601Ts`, and `RawStringCol`), topological column decoding order `col_order`, and mode-2 `common_tok + RLE + compact rANS` sparse cell exceptions. In v0.3, `table.rs` strictly rejects non-zero reserved descriptor bits, unconsumed `RawStringCol`/exception bytes, and **omits exception rows from numeric channels (`n_valid = n_rows - n_exc`)**—eliminating smuggling AND cutting raw `noaa_buoy_41009.txt` under `$C_{\text{min}}$` by **-47.0%** (`46,248 → 24,498 B`).
  * `0x04 LIFT_FRAMED_BINARY` (`framed.rs`, v2): Handles arbitrary prefix/tail headers (e.g., 44B/46B WAV headers, `.npy` headers), Big-Endian fields, bijective IEEE-754 float-sortable mapping for `f32`/`f64`, heterogeneous mixed-width structs (`widths ∈ {1,2,4,8}`), `BitPack12LePair` (for 12-bit signed packed medical ECG streams like PhysioNet MIT-BIH 212 format), and topological `col_order`.

### 4.3 Multi-Modal In-Place Streaming Predictive Residual Suite (8 `#![no_std]` Codecs)
Our red-team audit (`EXP-007`) proved that real-world physical signals leave *autocorrelated* residuals after parametric macro-law subtraction, while Round-2 (`EXP-010`) exposed 17×–25× peak RAM amplification when decoding into intermediate `Vec<u64>`/`Vec<i64>` buffers. In `v0.3`, `crates/kol-core/src/residual.rs` decodes **all eight** `#![no_std]` residual codecs strictly **in-place onto `pred: &mut [u8]`** via a constant-memory streaming `RansDecoder` (`Box<[u8; 4096]>`) and fixed 8-element stack ring buffers (`1×` RAM + **+40.1%** 10 MB decode speedup!), using pure-integer Padé `[1/1]` min-KL rANS frequency scaling:
1. `0x00 EXACT_ZERO`: 0 bytes when prediction matches bit-for-bit.
2. `0x01 SPARSE_RLE_PATCH`: varint `(zero_run, zigzag_delta)` pairs applied directly in-place.
3. `0x02 MOD_ZIGZAG_RANS`: inline byte-aligned streaming Order-0 rANS over ZigZag/LEB128 modular deltas.
4. `0x03 RAW_MOD_DELTA`: raw fallback for tiny channels (pre-checked length before VM alloc).
5. `0x04 SPLIT_ESCAPE_RANS`: splits small deltas `[-127..127]` into a single streaming rANS byte stream with an escaped overflow stream (`ov_mode ∈ {0, 1, 2}` for `elem_width > 1`).
6. `0x05 DELTA_ZIGZAG_RANS`: 1st- or 2nd-order finite-difference pre-filter + Split-Escape rANS.
7. `0x06 LPC_AR_ZIGZAG_RANS`: integer Q12 order-$p$ ($p \in \{1 \dots 8\}$) autoregressive predictor (in v0.3 fitting across **16 strided 4,096-sample windows = 65,536 samples** and racing orders `{2, 4, 6, 8}` for both direct Yule-Walker and DC-invariant differential LPC with `i128` accumulation so $\sum q_k = 4096$ identically) + Split-Escape rANS.
8. `0x07 MOD_DELTA_ZSTD` *(optional `$C_{\text{full}}$` feature)*: races **9** byte-level pre-filters—backward-compatible `0..=4` plus v0.3 **ZigZag byte-shuffled filters `5..=8`** (raw/delta-1/delta-2/LPC4/8 ZigZag+Shuffle, eliminating the `17.61%` sign-plane waste of `PERF-BUG-01`)—decoded via strict-EOF, window-bounded `#![no_std]` `ruzstd`.

### 4.4 Asymmetric Offline Synthesis Pipeline (`python/kol/` + Persistent Rust Worker)
To eliminate per-candidate subprocess overhead, `kol-cli worker` runs as a persistent binary-framed RPC daemon (`python/kol/bridge.py`), evaluating hundreds of candidate bytecode programs in milliseconds:
* **10-Instrument Mathematical Microscope, Lifter Auto-Detection, Generalized MDL Layout Guard & Causal Ordering (`microscope.py`, `lifter.py`, `compressor.py`):** Runs RANSAC 2-adic `lcg_u32`, `rec2_u32`, and `lcg_u64` *before* the 2 ms high-entropy Early-Exit Gate, and provides a full **10-instrument diagnostic panel**: (1) finite-difference/ACF stats, (2) FFT peaks, (3) **Fast Walsh-Hadamard Transform (WHT)** & shift-XOR smoothness ratios, (4) **Berlekamp-Massey** over $\mathbb{F}_2$ and $\mathbb{Z}/2^{32}\mathbb{Z}$, (5) **Matrix Pencil / ESPRIT** super-resolution $(\omega_k, \alpha_k)$ poles, (6) **LLL integer-relation** & **Difference-GCD** lattice detection, (7) **Directed Transfer Entropy** causal DAG ordering, (8) **Bit/Byte-Plane & Stride MI**, (9) **Wrap-Jump modulus/step** detection, and (10) **Changepoint & local volatility contrast**. A **Generalized End-to-End MDL Layout Guard** checks single-channel alternatives across all divisible widths $w \in \{1, 2, 4, 8\}$ and all lift modes (`framed`, `stride`, `table`, `csv`).
* **Stationary, Non-Stationary & Zero-Cost Vectorized OE-SyGuS Solvers (`solvers.py`, `sygus.py`):** Combines 3-pt RANSAC normalized-$u$ polynomials, progressive 3× horizon-locking FFT harmonics, 3-layer Symbolic Residual Boosting, broadened causal cross-channel laws, five non-stationary solvers (chirp, 2-segment piecewise, damped harmonic, phase-jump, periodic mod), AND v0.3's **domain-agnostic Vectorized Bottom-Up Observational-Equivalence SyGuS (`sygus.py`)**—evaluating ASTs over `{i, prior[k], microscope_consts, +, -, *, //, %, ^, &, |, <<, >>, abs, neg}` up to depth $D \le 4$ on a 256-sample head+span probe with equivalence-class pruning, affine/XOR offset absorption, and loop-invariant constant-hoisted `KolVM` bytecode emission (`< 125 ms`, `$0.00` LLM cost).
* **`KolLang` v0.3 Compiler, Mixed-Width Galloping L1 Polisher & Multi-Turn LLM Detective (`kollang.py`, `polisher.py`, `llm_backend.py`, `detective.py`):** `KolLang` v0.3 compiles Pythonic control flow, `mem[idx]`, `FX(...)` intrinsics, `abs`/`min`/`max`, Euclidean `//`, `elem_width ∈ {1,2,4,8}`, and transparent register spilling to `mem[4032..4095]` (guarded both at compile time and dynamically at runtime against user `mem[]` overwrite, `BUG-NEW-CODE-16c`) with safe temp-register evaluation fixing `BUG-NEW-COMP-01` (**0/1,000 differential miscompilations**). Free slots `theta[k]` are tuned via mixed-width-aware (`prior_widths` fixed, `BUG-NEW-CODE-15`) bottom-up galloping coordinate search + Nelder-Mead. The multi-turn LLM Detective (`generate_chat`, Prompt `v2.0`) receives full 10-instrument diagnostics, explicit `prior_widths`/`allow_v2`/`allow_zstd` flags, pinned best-so-far code, worst-64 mismatch windows, and strict MDL gating.

---

## 5. Experimental Setup & Evaluation

> `[STATUS: EVIDENCE-LOCKED — Backed by EXP-002–EXP-015 (v0.3 refreshed in EXP-011, EXP-012/012b, EXP-013, EXP-014, EXP-015).]`

### 5.1 Experimental Environment & Two-Part Benchmark Suite
* **Hardware & Toolchain Fingerprint (`evidence/env.txt`):** Windows 11 (`NT 10.0.26300`), Intel Core i7-10610U @ 1.80 GHz (8 logical cores), 15.78 GB RAM, `rustc 1.97.1`, Python 3.11.15 (`uv 0.11.9`), `numpy 2.4.6`, `scipy 1.17.1`, `zstandard 0.26.0`, `brotli 1.2.1`, `pyarrow`, Node `v24.13.0`, `ffmpeg` (`FLAC` / `WavPack`).
* **Strong General, Columnar & Specialized Baselines:** In addition to `zstd -19`, `xz -9`, and `brotli -11`, we evaluate against strong columnar/signal baselines (`EXP-006`–`EXP-009`): **Columnar Delta-1/2 + Byte-Shuffle + `zstd -19`**, **Columnar Delta-1 + ZigZag + Byte-Shuffle + `zstd -19`**, **Columnar LPC-4 + Byte-Shuffle + `zstd -19`**, **Apache Parquet v2 (`zstd -19`)**, **`FLAC -12`**, **`WavPack -3`**, **`ALP`** (SIGMOD '24 PseudoDecimal reference), and our own Layer-2 **`HALT` (Lift + DSP ONLY)** control. Every archive is `SHA-256` round-trip verified.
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

### 5.2 Core Corpus Results vs. Strong Domain Baselines (`EXP-013` Section 1)

**Table 2a: Frozen 12-File Core Corpus (`EXP-013` v0.3, 12/12 `SHA-256` Bit-Exact; Dual $C_{\text{wasm\_minimal}} = 81.73$ KiB / $C_{\text{wasm\_full}} = 143.86$ KiB Reported Separately)**

| Dataset | Raw (B) | `zstd -19` | `xz -9` | Best Domain Baseline\* | **Kol $C_{\text{min}}$** (81.7 KiB) | **Kol $C_{\text{full}}$** (143.9 KiB) | $C_{\text{min}}$ / $C_{\text{full}}$ vs. Best Base | $C_{\text{full}}$ vs. `zstd -19` | Decode (MB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | ---: | ---: |
| `[T1] fibonacci_mod32` | 100,000 | 100,012 | 100,064 | 65,207 *(D1+S)* | **135** | **135** | **483.01× / 483.01×** | **740.83×** | 39.8 |
| `[T1] pi_ascii_50k` | 50,000 | 21,963 | 21,956 | 21,246 *(br-11)* | **20,866** | **20,866** | **1.02× / 1.02×** | **1.05×** | 28.4 |
| `[T2] poly_sparse_spikes` | 100,000 | 39,773 | 30,652 | 4,987 *(D2+S)* | **4,700** | **2,096** | **1.06× / 2.38×** | **18.98×** | 25.6 |
| `[T2] dual_harmonic_noisy` | 100,000 | 31,279 | 28,508 | 18,956 *(LPC4)* | **11,604** | **11,604** | **1.63× / 1.63×** | **2.70×** | 9.0 |
| `[T2] unseen_custom_lcg` | 100,000 | 100,012 | 100,064 | 51,095 *(D2+S)* | **128** | **128** | **399.18× / 399.18×** | **781.34×** | 46.4 |
| `[T2] 4ch_causal_telemetry` | 200,000 | 60,010 | 47,704 | 28,216 *(LPC4)* | **11,669** *(10,112 E14)* | **11,669** *(10,112 E14)* | **2.42× / 2.42×** | **5.14×** | 18.7 |
| `[T2b] iot_weather_5ch` | 200,000 | 62,203 | 47,016 | 30,955 *(LPC4)* | **17,946** | **17,946** | **1.73× / 1.73×** | **3.47×** | 15.9 |
| `[T2b] sensor_3harmonic` | 100,000 | 25,694 | 18,396 | 18,396 *(xz-9)* | **13,582** | **13,582** | **1.35× / 1.35×** | **1.89×** | 6.2 |
| `[T2b] iot_telemetry.csv` | 98,559 | 19,383 | 17,260 | 10,202 *(LPC4)* | **6,275** | **6,237** | **1.63× / 1.64×** | **3.11×** | 12.1 |
| `[T4] alice29.txt` *(prose)* | 152,089 | 49,211 | 48,492 | 46,487 *(br-11)* | 87,113 *(loss)* | 49,263 *(zstd+52B)* | 0.53× / 0.94× | 1.00× | 34.6 |
| `[T4] crypto_random` | 100,000 | 100,012 | 100,064 | 100,005 *(br-11)* | **100,052** | **100,052** | 1.00× / 1.00× | 1.00× (+52 B) | 96.9 |
| `[T4] compressed_zst` | 49,230 | 49,240 | 49,292 | 49,234 *(br-11)* | **49,282** | **49,282** | 1.00× / 1.00× | 1.00× (+52 B) | 97.6 |

*\*Best Domain Baseline is the minimum size across `zstd -19`, `xz -9`, `brotli -11`, `Col-Delta-1+Shuf+zstd` (D1+S), `Col-Delta-2+Shuf+zstd` (D2+S), `Col-LPC4+Shuf+zstd` (LPC4), and `Apache Parquet v2 (zstd -19)`. Even pure `$C_{\text{minimal}}$` wins **9/9 structured datasets**.*

### 5.3 Genuine Third-Party Real-World Validation (`EXP-007` → `EXP-013` Section 2)

Our pre-v0.2 red-team benchmark (`EXP-007`) evaluated four unmodified official third-party public datasets and exposed **0/4 raw wins** and **0/6 columnar wins** against `Col-Delta-1/LPC4+Shuf+zstd`. Table 2b reports the post-remediation `EXP-013` (v0.3) results across both unmodified raw files (View 1) and clean quantized columnar binaries/CSVs (View 2):

**Table 2b: Genuine Third-Party Public Datasets (`Tier3_RealWorldThirdParty`, `EXP-013` v0.3, 100% `SHA-256` Bit-Exact)**

| Dataset & View | Raw (B) | Pre-Fix `EXP-007` | `zstd -19` | Best Competing Baseline\* | **Kol $C_{\text{min}}$** (81.7 KiB) | **Kol $C_{\text{full}}$** (143.9 KiB) | Gain vs. `zstd -19` ($C_{\text{full}}$) | Gain vs. Best Baseline ($C_{\text{min}}$ / $C_{\text{full}}$) | Decode (MB/s) |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | ---: |
| **View 1: Raw As-Downloaded** | | | | | | | | | |
| `openmeteo_boston_2025.csv` | 403,464 | 258,283 *(loss)* | 95,678 | 73,800 *(xz-9)* | **36,502** | **34,811** | **2.75×** | **2.02× / 2.12×** | 12.7 |
| `mitbih_record100.dat` *(12-bit ECG)* | 1,950,000 | 1,497,507 *(loss)* | 974,577 | 835,328 *(xz-9)* | **617,298** | **617,298** | **1.58×** | **1.35× / 1.35×** | **32.5** |
| `noaa_buoy_41009.txt` *(fixed-width)* | 604,420 | 214,321 *(loss)* | 50,116 | 43,192 *(xz-9)* | **24,498** *(-47%!)* | **23,336** | **2.15×** | **1.76× / 1.85×** | 21.4 |
| `usgs_earthquakes_week.csv` | 502,638 | 316,389 *(loss)* | 128,264 | 117,420 *(xz-9)* | 191,271 *(loss)* | **104,020** | **1.23×** | 0.61× / **1.13×** | 24.2 |
| **View 2: Clean Quantized Columnar** | | | | | | | | | |
| `boston_weather_2025_i32_bin` (6ch) | 210,240 | 53,015 *(loss)* | 60,294 | 43,961 *(D1+S)* | **34,346** | **32,655** | **1.85×** | **1.28× / 1.35×** | 25.8 |
| `boston_weather_2025_i32_csv` (6ch) | 205,436 | 53,163 *(loss)* | 73,402 | 43,996 *(D1+S)* | **34,391** | **32,700** | **2.24×** | **1.28× / 1.35×** | 11.0 |
| `mitbih_rec100_30k_i32_bin` (2ch) | 240,000 | 51,148 *(loss)* | 51,209 | 38,506 *(D1+S)* | **28,695** | **28,695** | **1.78×** | **1.34× / 1.34×** | 39.2 |
| `noaa_buoy_41009_i32_bin` (5ch) | 125,320 | 21,368 *(loss)* | 17,326 | 13,669 *(D1+S)* | **8,211** | **8,211** | **2.11×** | **1.67× / 1.67×** | 28.2 |

*\*View 1 compares against blind byte-stream codecs (`zstd-19`, `xz-9`, `brotli-11`); View 2 compares against `zstd-19`, `Col-Delta-1/2+Shuf+zstd`, `Col-LPC4+Shuf+zstd`, and `Apache Parquet v2 (zstd-19)`. **Critical Attribution Warning (`EXP-009` / `EXP-014`, §5.4):** **95.3%–100.0% of these third-party gains come from Layer 1 format lifting + Layer 2 classical DSP (`LPC_AR_ZIGZAG_RANS` / `DELTA_ZIGZAG_RANS`)**—and notice in v0.3 that omitting exception rows in `GeneralTable` (`BUG-NEW-SEC-09`) cut raw `noaa_buoy_41009.txt` under pure `$C_{\text{min}}$` by **-47.0%** (`46,248 → 24,498 B`, now beating `xz-9` `1.76×` without Zstd!) while in-place streaming nearly doubled `mitbih_record100.dat` decode speed (`16.9 → 32.5 MB/s`), at the honest cost of row-index misalignment on `openmeteo_boston_2025.csv`'s `18` `"-0.0"` exception cells (whereas View 2 `boston_weather_2025_i32_bin` preserves full `+4.68%` causal `dew = f(temp, hum)`).*

### 5.4 Component Attribution, Specialized Signal/Float Codecs & Zero-Cost SyGuS (`EXP-009`, `EXP-014`, `EXP-015`)

To prevent any conflation between format-aware lifting, classical FLAC/WavPack-style DSP, and embedded `KolVM` program synthesis, **`EXP-009` / `EXP-014`** (`evidence/runs/EXP-014_v03_attribution_and_codecs.json`, `evidence/visuals/fig7_component_attribution.png`) evaluates four nested layers across all 16 files alongside real `SHA-256`-verified **`FLAC -12`**, **`WavPack -3`** (via `ffmpeg`), **`ALP` PseudoDecimal** [Afroozeh et al., 2024], and **`Delta-1 + ZigZag + Byte-Shuffle + zstd-19`**, while **`EXP-015`** benchmarks zero-cost vectorized OE-SyGuS:

**Table 2c: 4-Layer Component Attribution, Zero-Cost SyGuS & Specialized Signal Codecs (`EXP-014` & `EXP-015`, 100% `SHA-256` Bit-Exact)**

| Dataset & Regime | `zstd -19` | `D1+ZZ+Shuf+z19`\* | Best of `FLAC-12` / `WavPack-3` / `EXP-004e` | **L2: Lift+DSP ONLY (`HALT`, 0% VM)** | **L3: Full `Kol` v0.3 (+`KolVM` / SyGuS)** | **Marginal `KolVM` Gain** | `Kol` vs. Competing |
| :--- | ---: | ---: | ---: | ---: | ---: | :---: | :---: |
| **Regime A: Algorithmic, Bitwise & Coupled Telemetry** *(Layer 3 `KolVM`/SyGuS dominates)* | | | | | | | |
| `[T1] fibonacci_mod32` | 100,012 | — | 101,355 *(WV)* | 65,262 *(100,052 $C_{\text{min}}$)* | **135** | **483.4×** *(741× $C_{\text{min}}$)* | **750.8×** |
| `[T2] unseen_custom_lcg` | 100,012 | — | 100,893 *(WV)* | 51,150 *(100,052 $C_{\text{min}}$)* | **128** | **399.6×** *(782× $C_{\text{min}}$)* | **788.2×** |
| `[T2] llm_bitwise_xor` *(40 KB, `$0` SyGuS)* | 13,117 | — | 2,088 *(EXP-004e LLM)* | 1,632 | **471** *($C_{\text{min}}$, 72.9 ms)* | **3.46×** *(60.4 MB/s)* | **4.43× vs. LLM** |
| `[T2] llm_modular_sawtooth` *(40 KB, `$0` SyGuS)* | 2,941 | — | 1,238 *(EXP-004e LLM)* | 1,147 | **540** *($C_{\text{min}}$, 21.8 ms)* | **2.12×** *(49.3 MB/s)* | **2.29× vs. LLM** |
| `[T2] poly_sparse_spikes` | 39,773 | — | 25,679 *(WV)* | 4,288 | **2,096** *(4,700 $C_{\text{min}}$)* | **2.05×** | **12.25×** |
| `[T2] 4ch_causal_telemetry` | 60,010 | — | 45,218 *(WV)* | 20,341 | **10,112** | **2.01×** *(+10,229 B)* | **4.47×** |
| `[T2b] iot_weather_5ch` | 62,203 | — | 44,217 *(WV)* | 22,946 | **17,946** | **1.28×** *(+5,000 B)* | **2.46×** |
| `[T2b] sensor_3harmonic` | 25,694 | — | 18,183 *(WV)* | 16,893 | **13,582** | **1.24×** *(+3,311 B)* | **1.34×** |
| `[T2b] iot_telemetry.csv` | 19,383 | — | 14,799 *(WV)* | 7,740 | **6,237** | **1.24×** *(+1,503 B)* | **2.37×** |
| `[T2] dual_harmonic_noisy` | 31,279 | — | 15,475 *(WV)* | 14,056 | **11,604** | **1.21×** *(+2,452 B)* | **1.33×** |
| **Regime B: Genuine Third-Party Real-World Data** *(Layers 1+2 Lift+DSP do 95.3%–100.0%)* | | | | | | | |
| `[T3-V1] openmeteo_boston.csv` | 95,678 | — | — | 34,789 *(36,480 $C_{\text{min}}$)* | **34,811** *(36,502 $C_{\text{min}}$)* | **0.00%** *(exc-row align)* | — |
| `[T3-V1] mitbih_rec100.dat` *(650k)* | 974,577 | — | 662,726 *(FLAC)* | **617,298** | **617,298** | **0.00%** *(0 B; 0/2 ch)* | **1.07×** |
| `[T3-V1] noaa_buoy_41009.txt` | 50,116 | — | — | 23,362 *(24,498 $C_{\text{min}}$)* | **23,336** *(24,498 $C_{\text{min}}$)* | **+0.11%** *(+26 B; 2/19 ch)* | — |
| `[T3-V1] usgs_earthquakes.csv` | 128,264 | — | — | 104,590 *(191,271 $C_{\text{min}}$)* | **104,020** *(191,271 $C_{\text{min}}$)* | **+0.54%** *(+570 B; 2/22 ch)* | — |
| `[T3-V2] boston_weather (6ch)` | 60,294 | 36,546 | 39,056 *(WV)* | 36,031 $C_{\text{min}}$ | **34,346** $C_{\text{min}}$ / **32,655** | **+4.68%** *(+1,685 B)* | **1.14× / 1.20×** |
| `[T3-V2] mitbih_rec100_30k (2ch)` | 51,209 | **28,755** | 31,077 *(WV)* | **28,695** | **28,695** | **0.00%** *(0 B; 0/2 ch)* | **1.08×** |
| `[T3-V2] noaa_buoy_41009 (5ch)` | 17,326 | 9,542 | 15,975 *(WV)* | 8,255 | **8,211** | **+0.53%** *(+44 B)* | **1.95×**\*\* |
| **Regime C: Unstructured Prose, High-$Kt$ Constants & Random** *(0% `KolVM`)* | | | | | | | |
| `[T1/T4] pi_50k / alice29 / rnd` | 21,963 / 49,211 | — | — | 20,866 / 49,263 | 20,866 / 49,263 | **0.00%** *(0 B)* | — |

*\*`D1+ZZ+Shuf+z19` isolates why `EXP-008` beat two's-complement `Col-Delta1+Shuf+zstd` by `1.28×–1.65×`: negative two's-complement `i32` deltas (`-1 = 0xFFFFFFFF`) pollute high byte planes with random `0x00`/`0xFF` flips. Adding a single unsigned ZigZag step drops `Col-Delta1+Shuf+zstd` by **1.20×–1.43×** (`43,961→36,546 B` on Boston weather; `38,506→28,755 B` on MIT-BIH 30k—within **60 B / 0.2%** of `Kol L2 = 28,695 B`; `13,669→9,542 B` on NOAA).*  
*\*\*On short 6,266-row NOAA buoy streams, `WavPack` (`15,975 B`) and `FLAC` (`22,427 B`) incur per-block audio framing overhead; against `D1+ZZ+Shuf+z19` (`9,542 B`), `Kol` (`8,211 B`) leads by `1.16×`.*

**IEEE-754 Float Comparison vs. `ALP` (SIGMOD '24) (`EXP-014` §4, 100% `SHA-256` Exact):** On raw IEEE-754 `f64` arrays extracted from real decimal-origin third-party sensors (`Open-Meteo` Boston `temperature_2m` and `surface_pressure`, `70,080 B` each), **`ALP` decisively beats `Kol` by `2.1×–2.3×`** (`ALP_Delta_Zstd = 5,891 B / 5,334 B` and canonical `ALP_FOR_BitPack = 9,866 B / 9,823 B` vs. `Kol = 12,427 B / 12,316 B` `ZSTD_FALLBACK`), because `FramedBinary(float_sortable)` operates on noisy binary mantissas rather than recovering exact decimal integers (`e=1, f=0`, `0.0%–0.2%` exceptions). On unsorted `USGS` `f64` depth (`20,296 B`), `ALP` also edges `Kol` (`7,880 B` vs. `8,226 B`, `0.96×`), while on unsorted `USGS` latitude `Kol` (`ZSTD_FALLBACK = 11,942 B`) beats `ALP` (`14,296 B`, `1.20×`). Conversely, on transcendental full-mantissa `f32`/`f64` sine waves (`50 + 20*sin(0.02*t)`), where `ALP` hits `100.0%` exceptions on `f64`, **`Kol` beats `ALP` by `1.70×`** (`10,333 B` vs. `17,577 B` on `f32`; `43,319 B` vs. `73,815 B` on `f64`).

### 5.5 Asymmetry, 10 MB Scaling & Fair Apples-to-Apples Decode Timing

To address the `EXP-006` fairness critique (comparing `Kol` with `SHA-256` verification against raw `zstd` without `SHA-256`), `EXP-013` Section 5 benchmarks a **10,000,000-byte (10 MB)** 5-channel weather telemetry stream where *both* compressors perform full in-memory decompression plus `SHA-256` verification on identical hardware:

**Table 3: Asymmetric Compute, 10 MB Scaling & Fair `SHA-256` Decode Comparison (`EXP-013` §5 & `EXP-015`)**

| Method | Size (B) | Compress Time | API Cost | Fair In-Mem Decode + `SHA-256` | Requires GPU / AI to Unzip? | Evidence ID |
| :--- | ---: | :---: | :---: | :---: | :---: | :---: |
| `zstd -19` | 3,002,776 *(10 MB)* | 4.34 s *(10 MB)* | \$0 | **162.1 MB/s** *(58.9 ms)* | No | `EXP-013` §5 |
| **Ours: Zero-AI `Kol` v0.3 ($C_{\text{min}}$)** | **835,108 (3.60× smaller)** | 43.99 s *(10 MB)* | **\$0** | **28.0 MB/s** *(+40% vs. v0.2; 26.8 MB/s CLI e2e)* | **No (81.73 KiB Wasm)** | `EXP-013` §5 |
| **Ours: `$0` Vectorized OE-SyGuS ($C_{\text{min}}$)** | **471 B / 540 B** *(40 KB xor/sawtooth)* | **72.9 / 21.8 ms** | **\$0** | **60.4 / 49.3 MB/s** *(zero-AI `KolVM`)* | **No (81.73 KiB Wasm)** | `EXP-015` |
| **Ours: Live Hybrid LLM (`gemini-3.5-flash-lite`)** | 1,238 B *(40 KB sawtooth)* | ~6–45 s *(4 rounds)* | **\$0.0017** | **26.7 MB/s** *(zero-AI `KolVM`)* | **No (81.73 KiB Wasm)** | `EXP-004e` |
| `FineZip` *(lit. ref.)* | — | ~4 hrs / 10 MB | GPU | ~0.0007 MB/s *(symmetric GPU)* | **Yes (Multi-GB LLM)** | Mittu et al. [2024] |

### 5.6 Ablation Studies & 5-Seed Statistical Variance

**Table 4: Component Ablations (`EXP-002`–`EXP-015`) & 5-Seed Variance (`EXP-013` §4, Seeds `20261209..20261213`)**

| Study / Dataset | Baseline / Disabled Variant | Full Enabled Variant | Measured Gain / 5-Seed Stability | Evidence ID |
| :--- | :---: | :---: | :---: | :---: |
| **A. Robust RANSAC/$L_1$ vs. Naive $L_2$** (`poly_spikes`) | 72,214 B (0.0% exact) | **5,407 B** (47.3% exact) | **13.36× smaller** | `EXP-002` |
| **B. Symbolic Residual Boosting** (`dual`/`3harmonic`) | 38,922 B / 41,079 B (L1) | **11,629 B / 13,560 B** (L2/L3) | **3.35× / 3.03× smaller** | `EXP-002` |
| **C. Cross-Channel Causal Discovery** (`4ch`/`weather_5ch`) | 23,852 B / 22,558 B (Indep.) | **11,531 B / 17,326 B** (Causal) | **-51.66% / -23.19%** | `EXP-002` |
| **D. Exact Synthesis Only vs. Residuals** (7 Tier-2/2b files) | **85.7% collapse** (6/7 → `1.00×`) | **0.0% collapse** | Eliminates *KoLMogorov Test* cliff (`fig4`) | `EXP-003` |
| **E. `$0` Vectorized SyGuS vs. Live LLM** (`EXP-004e` → `EXP-015`) | `EXP-004e` Gemini (`2,088 / 1,238 B`, \$0.0050) | **471 B / 540 B** (`$0.00`, `72.9 / 21.8 ms`) | **4.43× / 2.29× smaller than live Gemini**; **3/3 unseen OOD wins** (`42.8×`, `16.8×`, `386.4×`) | `EXP-004e`, `EXP-015` |
| **F. 4-Layer Attribution (`HALT` vs. `KolVM`)** (`EXP-014`) | L2 Lift+DSP ONLY (`HALT`) | L3 Full `Kol` (+`KolVM`/SyGuS) | **1.21×–483.4×** on Tier 1/2/2b; **+0.00%–4.68%** on Tier-3 real-world (`fig7`) | `EXP-014` |
| **G. 5-Seed Variance (`poly_spikes` / `custom_lcg`)** | — | `2,194.6 ± 68.4 B` / `128.2 ± 0.4 B` | **19.48 ± 1.30×** / **780.13 ± 2.42×** vs. `zstd -19` | `EXP-013` §4 |
| **G. 5-Seed Variance (`dual_harmonic` / `3harmonic`)** | — | `11,596 ± 20 B` / `13,604 ± 14 B` | **2.66 ± 0.08×** / **1.88 ± 0.01×** vs. `zstd -19` | `EXP-013` §4 |
| **G. 5-Seed Variance (`4ch_causal` / `weather_5ch`)** | — | `10,145.6 ± 33.8 B` / `18,256 ± 866 B` | **6.04 ± 0.16×** / **3.34 ± 0.19×** vs. `zstd -19` | `EXP-013` §4 |

> **`KolLang` Expressiveness Verification (`EXP-003`, `EXP-008`):** `KolLang` compiles 7–12 LoC non-elementary programs (`xorshift32` PRNG: `537.7×` vs. `zstd -19`; piecewise `if/else` + `mem[]` Fibonacci-XOR + 1% noise: `126.6×`; L1-polished `theta[]` wave: `2.46×`), and the v0.2 bottom-up galloping integer polisher recovers discrete `theta = [7, 5]` from `[0, 0]` at **100.0% exact match** (`BUG-CODE-06` resolved).

### 5.6 Phase 2 (`v0.5`) Closed-Loop `KolVM-CL` Turnaround, Axis A Expressiveness & Frozen Blind Held-Out Validation (`EXP-016`, `EXP-016a/b/c`, `EXP-017`)
Upgrading `KolVM` from an open-loop batch generator to a closed-loop streaming coroutine VM (`KolVM-CL`, Archive v3: `MUL_HI_S`, `MUL_HI_U`, `STEP_PRED`, `STEP_LATENT`, `STEP_DIST`, `BIT_LEN`, Compute Tiers `0/1/2`, and 3 `#![no_std]` streaming closed-loop codecs `0x08`/`0x09`/`0x0A`) allowed us to **delete** hardcoded `DELTA_ZIGZAG_RANS (0x05)` and `LPC_AR_ZIGZAG_RANS (0x06)` from `#![no_std]` `residual.rs`—**shrinking both Wasm32 binaries below v0.3** (`$C_{\text{wasm\_minimal}} = 82{,}397$ B / `80.47 KiB`, `-1,296 B`; `$C_{\text{wasm\_full}} = 145{,}949$ B / `142.53 KiB`, `-1,367 B`) while passing 200k native (`% 0x30`, `15/15` canonical checks, `623.8 ms`, `0` panics) + 100k dual-Wasm32 fuzz inputs (`14/14` PoCs, `0` traps, `1.63 MiB` peak RAM) and 14/14 Wasm32 parity (`EXP-016a`/`EXP-016b`).

* **De-Guiltified Zero-Zstd `$C_{\text{minimal}}$` Headline Turnaround (`EXP-016`, 10/10 PASS, 100% Native & Wasm32 `SHA-256` Exact, Zero Domain-Named Branches AST-Audited):**
  * `mitbih_record100.dat` (`1.95 MB`): **`563,485 B`** (`1.176×` vs `FLAC -12`, `-53.8 KB` / `+8.7%` below v0.2's hardcoded Rust LPC, `+1.80%` over `L2_CL_CORE_DSP`, `0.56 MB/s` native / `0.50 MB/s` Wasm32).
  * `boston_weather_2025_i32_bin` (`210,240 B`): **`30,765 B`** under pure `$C_{\text{min}}$` (beating v0.3 `$C_{\text{full}}$` Zstd `32,655 B` by `1.061×` WITHOUT Zstd, `+11.37%` over `L2_CL_CORE_DSP` via autonomous Log-Link `fx_exp` OMP & seasonal `L=[24,48]` zero-gate, `4.78 MB/s` native / `3.20 MB/s` Wasm32).
  * Raw IEEE-754 `f64` floats vs `ALP` (SIGMOD '24), zero hardcoded ALP, zero Zstd: `real_openmeteo_temp_f64` **`5,828 B`** (`1.011×` vs `ALP+Zstd = 5,891 B`), `real_openmeteo_pressure_f64` **`5,026 B`** (`1.061×` vs `ALP+Zstd = 5,334 B`) via pure-integer `MUL_HI_U` lattices (`6.7–6.8 MB/s` native), and `synth_transcendental_sine_f64` **`8,323 B`** (**`8.869×`** vs `ALP+Zstd = 73,815 B` via 10-term Q1.62 `MUL_HI_S` minimax sine).
  * 6-regime unknown-changepoint signal (`t2_piecewise_6regime_noisy.bin`): **`4,684 B`** (`+7.78%` vs `L2_CL_CORE_DSP = 5,079 B`) via `cl_kalman_bayes_switcher` with **0 stored changepoints**.
  * **Honest Resource-Disclosed Non-L3 Benchmarks:** `alice29.txt` (`152,089 B`) compresses to **`44,834 B`** (`1.037×` vs `brotli -11 = 46,487 B`) under `$C_{\text{min}}$` via bounded-RAM arena-linked PPM-4 (`594.1 KiB = 4.00×` RAM, `0.02 MB/s` native / `0.011 MB/s` Wasm32) — strictly classified **`L2_UNIVERSAL_BYTECODE_FALLBACK`** (never L3 discovery). On `t1_pi_ascii_50k.txt` (`EXP-016c`), a standalone `388 B` base-$10^{14}$ Machin `KolVM-CL` program (ZERO $\pi$-check in `python/kol/`) achieves **`451 B`** (`0` residual, `110.86×` raw, `46.27×` vs v0.2, `56.0 KiB` RAM, Tier 2 archival `~1.46B` ops, `30.3s` Wasm32 `SHA-256` exact) — strictly classified **Axis A (ISA Expressiveness Upper Bound)**.
* **Frozen Blind Held-Out Domain Validation (`EXP-017`, Commit `f382352`, Zero Code Edits):** Freezing the entire `v0.5` encoder at local git SHA `f3823528479c898f1fdd2bb8deba54522f4b8e1e` before downloading 7 completely unseen third-party domains (`NOAA SF tides`, `Kraken BTC/USD OHLC`, `USGS 30d quakes`, `Tokyo air quality`, `Pacific marine waves`, `Danube hydrology`, `Wikimedia pageviews`) yielded **`6 / 7` Layer-3 autonomous `KolVM-CL` wins** (`+37.17%` to `+87.48%` over `L2_CL_CORE_DSP`), beating `zstd -19` on `6 / 7` (`1.08×–3.00×`) and beating columnar **`Pcodec`** on **`4 / 7`** (`1.03×–1.11×` on tides, BTC/USD OHLC, marine waves, river discharge; `0.98×–0.99×` on air quality & pageviews; honest `0.62×` loss on 4-ch heterogeneous-precision USGS earthquakes), with **`7 / 7` 100% `SHA-256` Wasm32 parity**.

---

## 6. Security Analysis, Failure Modes & Limitations

> `[STATUS: EVIDENCE-LOCKED — Backed by EXP-006/EXP-010 (Round-1 & Round-2 PoCs), EXP-011 (0/10 reproduced), EXP-012/012b (200k native + 100k dual-Wasm32 fuzz), EXP-013, EXP-014, EXP-015, and wasm_parity_report.json.]`

### 6.1 Red-Team Vulnerability Disclosure, Fixes & 200k+10k Fuzzing (`EXP-006` → `EXP-005b`)
During our red-team audit (`failed.md`, `EXP-006`), we deliberately attacked our own v0.1 release decompressor and uncovered **three genuine release-mode panic DoS vulnerabilities** that had escaped our earlier 100k fuzzer (`EXP-005`) because the v0.1 fuzzer lacked targeted boundary varints and live `prior_channels`:
* `BUG-SEC-01` (97 B `.kol`): unchecked `pos + prog_len` overflow in `archive.rs` panicked release `kol-cli` (`index out of bounds`).
* `BUG-SEC-02` (124 B `.kol`): unchecked `pos + prog_len` 32-bit `usize` wrap trapped `kol_wasm.wasm` (`RuntimeError: unreachable`).
* `BUG-SEC-03` (75 B `.kol`): unchecked `off + 4` in `READ_CH_I32LE` (`vm.rs`) trapped `kol_wasm.wasm` when `prior_channels` was non-empty.

**Remediation & Upgraded Verification (`EXP-005b`, `EXP-008` §3):** We replaced all unchecked slice indexing with checked `take_slice` / `checked_add`, added `DecompressLimits.max_total_memory_bytes`, eliminated every `unsafe` block in `crates/kol-wasm` (`#![deny(unsafe_code)]` via `thread_local! { RefCell }` + buffer shrinking), and expanded our fuzzer to 11 valid v1+v2 seeds plus boundary LEB128 varints, header smuggling, and live `prior_channels`:
* **Native 200,000-Input Fuzzer (`EXP-005b`, seed `0x20261209CAFEBABE`):** 100,000 mutated v1/v2 `.kol` archives + 100,000 random `KolVM` bytecode blobs executed in **845.2 ms (236,620 inputs/sec)** with **0 panics, 0 hangs, and 0 silent checksum bypasses**.
* **Wasm32 10,000-Input Fuzzer (`web/fuzz_wasm.mjs 10000`):** All 3 `BUG-SEC-01..03` PoCs returned clean JSON error codes (`TruncatedPayload`, `Vm(InvalidChannelAccess)`) plus **10,000/10,000 mutated Wasm32 inputs executed with 0 Wasm traps**.
* **Post-Red-Team Regression Sweep (`EXP-008` §3 & `EXP-013` §3):** Across all **11 Round-1 bugs** (`BUG-SEC-01`–`03`, `BUG-CODE-01`–`08`), **0/11 reproduce**; across **28 hostile/real-world scenarios**, **23/28 WIN with 0 crashes**.
* **Round-2 Adversarial Audit & v0.3 Hardening (`EXP-010` → `EXP-011`, `EXP-012`, `EXP-012b`):** A second aggressive internal red-team pass (`EXP-010`, `failed.md` §10) uncovered 10 further defects that escaped v0.2's tests—most critically a **61-byte 250 MiB Wasm32 OOM trap (`BUG-NEW-SEC-06`)** caused by 17×–25× intermediate residual allocations, **silent `KolLang` self-referential register clobbering (`BUG-NEW-COMP-01`)**, an **859.7× `ChunkedStream` fuel DoS (`BUG-NEW-SEC-07`)**, pre-limit disassembler & 64-column table exception amplification (`BUG-NEW-SEC-08`), 3 canonical smuggling bypasses (`BUG-NEW-SEC-04/05/09`), spec/clean-room drift (`BUG-NEW-SPEC-01..03`), mixed-width polisher truncation (`BUG-NEW-CODE-15`), `17.61%` wasted bytes in `MOD_DELTA_ZSTD` (`PERF-BUG-01`), and fuzzer blind spots (`TEST-BLIND-01`). In `v0.3`, **all 10/10 defects were remediated (`EXP-011`: `0/10` reproduced)**:
  * **In-Place Streaming Residual Decoders:** Reduced peak RAM from `17×–25×` to `1×` (`251.3 MiB` at `250 MiB` declared in Wasm32, `0` traps) while boosting 10 MB decode throughput **+40.1%** (`19.98 → 28.0 MB/s`, `EXP-013`).
  * **300,000-Input Dual-Platform Fuzzing (`EXP-012`, `EXP-012b`):** Native 200k fuzzer upgraded to `% 0x2A` (covering all 41 v0.2 opcodes) + 13/13 canonical smuggling assertions (**`512.8 ms`, `389,983/s`, 0 panics, 0 bypasses**); Wasm32 fuzzer expanded to **50,000 minimal + 50,000 full (`ruzstd`) inputs + 7/7 PoCs each** with strict RAM ceiling assertion (**0 traps, 0 RAM violations, `1.63 MiB` peak RAM vs. `17.00 MiB` cap**).
  * **Differential Compiler & Full Clean-Room Verification:** `tests/test_kollang_differential.py` verifies **0/1,000 randomized self-referential `KolLang` miscompilations** plus compile-time & runtime `mem[4032..4095]` spill-slot traps; **25/25 Rust `std`**, **24/24 Rust `--no-default-features`**, and **39/39 `pytest`** pass, including full clean-room decoding of all 4 archive modes, 5 lifters, 8 residual codecs, and 41 opcodes.
  * **Zero-Cost Vectorized SyGuS & 10-Instrument Microscope (`EXP-015`):** On the `EXP-004e` challenges, domain-agnostic vectorized SyGuS (`$0.00` LLM cost, `< 75 ms`) autonomously achieves **`471 B`** (`27.85×` vs. `zstd-19`, `4.43×` smaller than `EXP-004e` live Gemini, `60.4 MB/s` decode) on `bitwise_xor` and **`540 B`** (`5.45×` vs. `zstd-19`, `2.29×` smaller than live Gemini, `49.3 MB/s` decode) on `modular_sawtooth`, plus 3/3 unseen out-of-distribution formulas (`42.8×`, `16.8×`, cross-channel `386.4×` at 100.0% exact). Deterministic replay confirms **0/13** logged `EXP-004e` Gemini programs suffered `BUG-NEW-COMP-01` clobbering.
  * **Honest `GeneralTable` Exception-Omission Tradeoff (`EXP-013`/`EXP-014`):** Omitting exception rows (`n_valid = n_rows - n_exc`) eliminates numeric-channel smuggling and slashes raw `noaa_buoy_41009.txt` under `$C_{\text{min}}$` by **-47.0%** (`46,248 → 24,498 B`), but on raw `openmeteo_boston_2025.csv` (which contains `18` `"-0.0"` cells in `temp` and `10` in `dew`), unequal valid lengths shift row indices and disable View 1 cross-channel causal reads (`34,811 B`), whereas View 2 (`boston_weather_2025_i32_bin`, 0 exceptions) retains full `+4.68%` causal VM savings (`34,346 B` `$C_{\text{min}}$`, `32,655 B` `$C_{\text{full}}$`).

### 6.2 Cross-Platform Determinism & Clean-Room Specification Verification
* **x86-64 vs. `wasm32` Bit-Exact Parity (`wasm_parity_report.json`):** All **9/9 showcase `.kol` archives**—including genuine `openmeteo_boston_2025.csv` in both `$C_{\text{wasm\_minimal}}$` (`36,502 B`) and `$C_{\text{wasm\_full}}$` (`34,811 B`) and genuine 0%-VM `mitbih_rec100_30k_212.dat` (`90,000 B → 28,707 B`, 21.6 MB/s Wasm)—achieved **100% bit-identical `SHA-256` digests** between native Windows x86-64 Rust and Node v24.13.0 `wasm32` (**7.8–186.0 MB/s** Wasm), while **5/5 adversarial attack archives** (`infinite_loop`, `100gb_header_bomb`, `overflow_64`, `overflow_wasm32`, `readch_wasm32`) trapped cleanly in **0.005–1.29 ms**.
* **Clean-Room Spec & Test Suites:** **25/25 Rust `std` tests** and **24/24 Rust `--no-default-features` (`#![no_std]`) tests** pass, and **39/39 Python `pytest` suites** pass—including a full v1/v2 clean-room Python decoder (`tests/test_format_spec_independent_decoder.py`) covering all 4 modes, 5 lifters, 8 residual codecs, and 41 opcodes, a **1,000-program `KolLang` differential fuzzer** (`0` miscompilations), and 10-instrument microscope / SyGuS OOD tests.

### 6.3 Honest Negative Results, Standing $K(x)/Kt(x)$ Wall & Boundaries (`EXP-008`, `EXP-009`)
Transparent evaluation across all 16 corpus files, specialized codecs, and 28 red-team scenarios highlights seven sharp boundaries confirming that **the general Kolmogorov compression wall remains standing**:
1. **Unstructured Natural Prose (`alice29.txt`, 152,089 B):** Pure `$C_{\text{minimal}}$` (zero Zstd) loses badly (`87,114 B` vs. `46,487 B` `brotli -11`, `0.53×`). Under `$C_{\text{full}}$`, `ZSTD_FALLBACK` merely punts to `zstd -19 + 52 B` (`49,263 B`, `0.94×` vs. `brotli -11`).
2. **Real-World Stochastic Signals Are 95.2%–100.0% Lift + Classical DSP (`EXP-009`):** On `mitbih_record100.dat` ECG and `noaa_buoy_41009` View 2, `KolVM` synthesis contributes **`0.00%`** (`HALT` on every channel); on `noaa_buoy` View 1 and `usgs_earthquakes`, it contributes only `0.21%–0.44%`. Against specialized signal codecs (`FLAC -12`, `WavPack -3`), our margin shrinks sharply to **`1.07×–1.19×`**, and fixing `Col-Delta1+Shuf+zstd` with 1-line ZigZag brings it within **`0.2%–15%`** of our Layer-2 DSP engine (`28,755 B` vs. `28,696 B` on MIT-BIH 30k).
3. **Decimal-Origin Raw IEEE-754 Floats Lose to `ALP` (`EXP-009` §4):** On raw IEEE-754 `f64` arrays from real `Open-Meteo` weather (`70,080 B`), `ALP` (`5,334–5,891 B`) beats `Kol` (`12,316–12,427 B` `ZSTD_FALLBACK`) by **`2.1×–2.3×`** because `FramedBinary(float_sortable)` does not invert decimal-to-binary IEEE-754 scaling.
4. **Text-Heavy Raw Tables Under Pure `$C_{\text{minimal}}$` (`usgs_earthquakes_week.csv`):** Free-form string columns lack a dictionary coder in `$C_{\text{minimal}}$` (`191,908 B` vs. `128,264 B` `zstd -19`, `0.67×` loss); `$C_{\text{full}}$` wins `1.23×` via per-column `MOD_DELTA_ZSTD`.
5. **Generic Non-Telemetry Binaries & Tiny Files:** Generic `.wasm`, `.json`, and `.rs` files all fall back to `zstd -19 + 52 B` (`1.00×–1.01×`), and 0 B / 12 B inputs hit the 52 B header floor.
6. **Levin $Kt$ Wall (`t1_pi_ascii_50k.txt`):** Neither classical solvers nor live LLMs synthesize a $\pi$ spigot, and $O(N^2)$ spigots violate linear DoS-safe fuel (`64N + 100k`) and `4,096`-word scratchpad bounds; `SplitEscapeRans` settles at the $\log_2 10$ Shannon bound (`20,866 B`, `0%` VM).
7. **Decode Throughput Trade-Off:** At 10 MB scale (`EXP-013`), fair `SHA-256`-verified decoding runs at **28.0 MB/s** (+40.1% faster than v0.2's 19.98 MB/s via in-place streaming) vs. **162.1 MB/s** for `zstd -19` (~5.8× slower CPU decode in exchange for a **3.60×** archive size reduction on structured telemetry).

### 6.4 Synthesis Cost, Practical Deployment Regime & Live LLM Ceiling (`EXP-004`–`EXP-004e`)
* **Economic Regime:** Because offline lifting and symbolic search incur seconds of CPU time (19.8 s on 10 MB vs. 5.65 s for `zstd -19`), our method targets **write-once, read-many** structured telemetry/scientific archives rather than real-time streaming (`lz4`, `zstd -3`).
* **Critical Audit & Live Post-Fix Re-Verification (`EXP-004`–`EXP-004e`, `gemini-3.5-flash-lite`):** Across five live runs totaling **\$0.0261**, honest inspection reveals narrow, stochastic LLM gains—not general program discovery:
  * **Pre-Fix `EXP-004c` Artifact Exposed & Resolved (`EXP-009` §5):** Our audit discovered that `EXP-004c`'s apparent `1.34×` LLM win on `t2_llm_bitwise_xor_glitches.bin` (`2,811 B → 2,092 B`) was actually caused by a false 4-channel split in pre-fix Classical (`2,811 B` vs. `2,094 B` 1-channel `HALT`); Flash-Lite emitted only a plain linear ramp `i * theta[0] + 500` (never synthesizing `^`) and beat 1-channel `HALT` by just 2 B. Adding our **End-to-End MDL Layout Guard** dropped post-fix Classical to **`2,088 B`** (beating `EXP-004c`'s LLM by 4 B). Similarly, on `t2_llm_piecewise_regime_noisy.bin`, v0.2 Classical already solved the `i = 3741` switch (`3,079 B`), so the LLM improved bytecode compactness by 6 B (`3,073 B`, `1.002×`, `1.515×` over `HALT = 4,655 B`).
  * **Post-Fix Live `EXP-004e` (`--no-cache`, \$0.0050, 45,958 tok, 0 compile errors, 0 VM traps, 100% `SHA-256` exact):** Against the fixed baselines (`HALT` / `P1-Cls`), multi-turn Error Microscope refinement genuinely improved over Round 1 on `t2_llm_modular_sawtooth_spikes.bin` (`R1 = 1,391 B → R3 = 1,238 B`, **`1.124×`** over `HALT`/`P1-Cls`, `2.376×` vs. `zstd-19`, via an approximate nested-modulo recipe + `MOD_DELTA_ZSTD`), matched `3,073 B` in 1 round on `piecewise_regime` (\$0.0002), and cleanly held at `2,088 B` (`bitwise_xor`) and `20,866 B` (`pi_ascii_50k`) via strict MDL gating. Paired with `EXP-004` (`1,549 B` exact sawtooth = `9.65×` over v0.1 Classical) and `EXP-004d` (`--thinking-budget 2048`, \$0.0102, 14,343 `thinking_tokens`, 2× cost without beating non-thinking), the empirical lesson is unambiguous: **lightweight prompted LLMs do not reliably solve general Kolmogorov synthesis**, motivating stronger reasoning models or specialized LoRA training while making our classical-first + strict MDL guard essential.

---

## 7. Phase 3 (`v1.0`), Phase 4 (`v2.0`: The Executable-Data Frontier) & Conclusion

> `[STATUS: EVIDENCE-LOCKED — v2.0 complete (EXP-018 through EXP-026, all 5 architectural walls CLOSED); ready for 2-column LaTeX export (paper/main.tex).]`

### 7.1 Phase 3 (`v1.0`) & Phase 4 (`v2.0`) Executive Verdict Closure (`EXP-018`–`EXP-026`)
Extending the `v0.5` (`KolVM-CL`) substrate across Phases 3 and 4 closed all five standing architectural walls from our mid-project audit while maintaining a single `< 100 KiB` zero-Zstd, `#![no_std]`, `#![forbid(unsafe_code)]`, zero-FPU WebAssembly decompressor (**`$C_{\text{wasm\_minimal}} = 99{,}369$ B / `97.04 KiB`**; `$C_{\text{wasm\_full}} = 176{,}349$ B / `172.22 KiB` adding `ruzstd` + live `kol_query` / `kol_progressive`):
1. **Neuro-Symbolic Synthesis (`Track 3A`, `EXP-018`, `EXP-020`):** `Soft-KolVM` autodiff (smooth $L_0$ + exact MDL entropy), Online Leaky-Bayes switching (`3,579 B` with 0 changepoints), E-Graph bytecode minification (`-23.5%` to `-50.4%` bit-exact), and a local `$0` MDL-GRPO/RLVR LoRA policy (val `top1: 75.0% -> 80.6%`, `top3: 94.4% -> 100%`) achieved **`6/7` frozen blind held-out L3 wins (`Wilcoxon p = 0.0156 < 0.05`)** and beat `Pcodec` (`1.120×`) on 6-month 4-ch ERA5 `f64` grids (`12,374 B`).
2. **High-Speed SIMD128 Vectorized Storage (`Track 3B`, `EXP-019`):** Archive v4 `KolVec` (64-lane block opcodes, 8-way interleaved rANS, 64K checkpoints) shattered the scalar 20 MB/s wall — reaching **`1,548.5–3,259.3 MB/s`** native AVX2+parallel and **`391.7 MB/s`** Wasm32 SIMD128 pure decode (`web/kol_wasm.wasm`), beating `Pcodec` on `5/6` physical corpora and shrinking a 500K-row Arrow/DuckDB table **`5.31×`** below Parquet (`zstd-19`) with `3.64 ms` `$O(1)$` slicing.
3. **Thesis C — Bit-Back Variational Algorithmic Compression (`0x0D CL_BB_ANS`, `EXP-023`):** Our `#![no_std]` zero-FPU bijective LIFO 12-bit rANS stack (`bbans.rs`) achieved strict positive net bit-back savings over exact `--no-bitback` Two-Part MDL on all 3 models (`+312 B` `spline16`, `+217 B` `var16` at `4.26×`, `+116 B` `micro_inr` -> **`+645 B` total net bit-back**).
4. **Executable Grammars (`CALL`/`RET`/`EMIT_SLICE` + Stitch) & Axis A Chudnovsky (`EXP-022`, `EXP-023`):** Autonomous zero-Zstd `$C_{\text{min}}$` Stitch anti-unification (`grammar_stitch.py`, AST-audited zero domain templates) beat BOTH `zstd -19` (**geomean `2.345×`**) and `brotli -11` (**geomean `2.119×`**) on 5/5 structured text workloads (`FASTQ`, OpenStack `NDJSON`, K8s `JSON`, `XML`, `HTML`). Strictly outside `python/kol/` (Axis A), a 13-subroutine `CALL`/`RET` Base-$2^{60}$ Binary-Splitting Chudnovsky program cut `t1_pi_ascii_50k.txt` ops **`2.48×`** (`589.3M` vs `1.46B` Machin), native runtime **`2.62×`** (`9.73 s`), and Wasm32 runtime **`3.21×`** (`9.44 s`, `0 B` residual, `100%` `SHA-256` exact), while honestly documenting its Tier-2 Levin-$Kt$ Pareto point (`6,510 B` vs Machin's `321 B`).
5. **Beyond-Storage Executable Data (`EXP-024`, `fig11`–`fig12`):** Zero-decompression pushdown queries delivered `12/12` `O(|E|)` sparse anomalies (`200 KB -> 139 B`), exact `SUM/MIN/MAX/COUNT`, and **`196.42×` faster `O(1)` 16 MiB point lookup** (`0.851 ms` vs `167.15 ms`, `1/64` checkpoints); progressive lossy-to-lossless streaming yielded **`789.6×` / `489.1×`** Stage-0 previews with strictly monotonic PSNR to Stage-100 `SHA-256` exactness; Conditional Delta $K(y \mid x)$ (`0x04 MODE_CONDITIONAL_DELTA`) beat `zstd --patch-from` by **`1.34×–2.37×`** (geomean `1.309×`, honest `0.67×` on `genomics_ref_u8`) with cryptographic `BaseRequired`/`BaseChecksumMismatch` traps; and the live Empirical Structure Function Explorer ($h_x(\alpha)$, `web/index.html`) passed live Chromium verification with `0` console/page errors.

### 7.2 Conclusion
We built, hardened across two self-inflicted adversarial audits (`EXP-006`→`EXP-008`, `EXP-010`→`EXP-011`), and elevated through Archive v5 **The Kolmogorov File Compressor (`v2.0`)** — a single **`97.04 KiB` (`99,369 B < 100 KiB`)** `#![no_std]`, `#![forbid(unsafe_code)]`, zero-FPU WebAssembly/native universal decompressor that unifies closed-loop coroutine synthesis (`KolVM-CL`), 64-lane SIMD128 storage (`KolVec`), bijective bit-back variational coding (`CL_BB_ANS`), Stitch `CALL`/`RET` executable grammars, and four beyond-storage executable-data capabilities (pushdown queries, progressive streaming, conditional delta archiving $K(y \mid x)$, and live $h_x(\alpha)$ exploration). Verified by **31/31** Rust `std`, **30/30** Rust `#![no_std]`, **57/57** `pytest` (including a full clean-room Archive v1–v5 independent Python spec decoder and AST Zero-Domain-Template audit), **200,000 native + 100,000 dual-Wasm32 fuzz inputs** (`EXP-025a/b`: `0` panics, `0` Wasm traps, `0` RAM violations, `18/18` canonical checks, `11/11` PoCs), **18/18 Wasm32 parity (`ALL_PASSED=true`)**, and the automated Executive Verdict Closure Audit (`EXP-026`: `"all_gates_passed": true`), the system empirically demonstrates practical, safe, auditable executable data while rigorously preserving honest theoretical boundaries on uncomputable $K(x)$ and Levin-$Kt$ trade-offs.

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
24. Blalock, D., Madden, S., & Guttag, J. (2018). *Sprintz: Time Series Compression for the Internet of Things.* Proc. ACM IMWUT, 2(3).
25. Blard, T., Ladune, T., Philippe, P., Jiang, X., & Déforges, O. (2026). *N-O Cool-chic: Reconcile Fast Encoding with Lightweight Decoding for Neural Image Compression.* arXiv:2607.13723.
26. Fan, R., et al. (2026). *ZipServ: Fast and Memory-Efficient LLM Inference with Hardware-Aware Lossless Compression.* ASPLOS '26, arXiv:2603.17435.
27. Gienieczko, M., Kuschewski, M., Neumann, T., Leis, V., & Giceva, J. (2025). *AnyBlox: A Framework for Self-Decoding Datasets.* PVLDB, 18(11), 4017–4031.
28. Grünwald, P. D. (2007). *The Minimum Description Length Principle.* MIT Press.
29. Han, W. K., Lee, B., Cho, H., Im, S., & Jin, K. H. (2025). *Towards Lossless Implicit Neural Representation via Bit Plane Decomposition.* CVPR, 2269–2278.
30. Hershcovitch, M., et al. (2025). *ZipNN: Lossless Compression for AI Models.* IEEE CLOUD, arXiv:2411.05239.
31. Huang, W., Yang, Q., Xia, S., Huang, H., Xu, Y., & Li, Z. (2025). *LINR-PCGC: Lossless Implicit Neural Representations for Point Cloud Geometry Compression.* ICCV, 28577–28586, arXiv:2507.15686.
32. Iachnyk, I., Stoian, M., Neubauer, L., Marcus, R., & Kipf, A. (2026). *The Case for Synthesized Data Compression.* arXiv:2610.09913.
33. Li, R., Li, Z., Wu, Y., Chen, C., & Zheng, Y. (2023). *Elf: Erasing-Based Lossless Floating-Point Compression.* PVLDB, 16(7), 1763–1776.
34. Liakos, P., Papakonstantinopoulou, K., & Kotidis, Y. (2022). *Chimp: Efficient Lossless Floating Point Compression for Time Series.* PVLDB, 15(11), 3058–3070.
35. Liu, C., Jiang, H., Paparrizos, J., & Elmore, A. J. (2021). *Decomposed Bounded Floats for Fast Compression and Queries (BUFF).* PVLDB, 14(11), 2586–2598.
36. Loncaric, M., Jeppesen, N., & Zinberg, B. (2025). *Pcodec: Better Compression for Numerical Sequences.* arXiv:2502.06112.
37. Mahoney, M. (2009–2016). *The ZPAQ Open Standard Format for Highly Compressed Data (ZPAQL).* (`mattmahoney.net/dc/zpaq.html`).
38. Matt, J. G., Huang, P., & Maag, B. (2025). *Lossless Compression of Time Series Data: A Comparative Study.* arXiv:2510.07015.
39. Pelkonen, T., et al. (2015). *Gorilla: A Fast, Scalable, In-Memory Time Series Database.* PVLDB, 8(12), 1816–1827.
40. Peng, W., Ji, R., & Xiong, Y. (2025). *LGuess: Equality Saturation Guided by Large Language Models.* arXiv:2511.00403.
41. Rissanen, J. (1984). *Universal Coding, Information, Prediction, and Estimation.* IEEE Trans. Information Theory, 30(4), 629–636.
42. Shaw, P., Cohan, J., Eisenstein, J., & Toutanova, K. (2026). *Bridging Kolmogorov Complexity and Deep Learning: Asymptotically Optimal Description Length Objectives for Transformers.* ICLR, arXiv:2509.22445.
43. Tang, K., Burke, D., & Wang, C. (2026). *Lossless-INR: Lossless Volumetric Implicit Neural Representations.* IEEE VIS, arXiv:2607.18150.
44. Townsend, J., Bird, T., & Barber, D. (2019). *Practical Lossless Compression with Latent Variables using Bits Back Coding (BB-ANS).* ICLR, arXiv:1901.04866.
45. Urdshals, E., Lau, E., Hoogland, J., van Wingerden, S., & Murfet, D. (2025). *Compressibility Measures Complexity: Minimum Description Length Meets Singular Learning Theory.* arXiv:2510.12077.
46. Vereshchagin, N. K., & Vitányi, P. M. B. (2004). *Kolmogorov's Structure Functions and Model Selection.* IEEE Trans. Information Theory, 50(12), 3265–3290.
47. Wan, M., et al. (2026). *Lossless Compression: A New Benchmark for Time Series Model Evaluation (TSCom-Bench).* ICLR, arXiv:2509.21002.
48. Willems, F. M. J., Shtarkov, Y. M., & Tjalkens, T. J. (1995). *The Context-Tree Weighting Method: Basic Properties.* IEEE Trans. Information Theory, 41(3), 653–664.
49. Yin, C., Xiao, Y., Luo, Y., Zou, Y., & Liang, Y. (2026). *EggMind: LLM-Guided Strategy Synthesis for Scalable Equality Saturation.* arXiv:2604.17364.
50. Zeng, X., Meng, R., Prammer, M., McKinney, W., Patel, J. M., Pavlo, A., & Zhang, H. (2025/2026). *F3: The Open-Source Data File Format for the Future.* PACMMOD 3(4), Art. 245 (SIGMOD '26), DOI 10.1145/3749163.
51. Zhang, T., et al. (2025). *70% Size, 100% Accuracy: Lossless LLM Compression for Efficient GPU Inference via Dynamic-Length Float (DFloat11).* NeurIPS, arXiv:2504.11651.
52. Zhang, Z., Chen, Z., & Liu, S. (2025). *Fitted Neural Lossless Image Compression (FNLIC).* CVPR, 23249–23258.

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
| `v0.7` | 2026-12-10 | Scientific Attribution Audit, Specialized Codecs (`EXP-009`), MDL Layout Guard & Live Post-Fix `EXP-004e` | Reframed title, Abstract, §1, §3.3, §5.4 (new Table 2c + `fig7`), §6.3, §6.4 & §7.2 to separate **Layer 1 Format Lifting**, **Layer 2 Classical DSP (`HALT`)**, and **Layer 3 `KolVM` Synthesis** explicitly; added `SHA-256`-verified **`FLAC -12`**, **`WavPack -3`**, **`ALP`** (SIGMOD '24), and **`Delta1+ZigZag+Shuf+z19`** isolation; disclosed 95.2%–100.0% Lift+DSP attribution on real-world third-party files (`1.07×–1.19×` vs. `FLAC`/`WavPack`, `0.43×–0.47×` loss to `ALP` on decimal `f64`) vs. `1.26×–483×` `KolVM` wins over Lift+DSP on algorithmic/coupled telemetry; fixed pre-fix 4-channel split bug on `bitwise_xor` (`2,811 B → 2,088 B`) with End-to-End MDL Layout Guard (**24/24 `pytest`**, **9/9 Wasm parity**); logged live post-fix `EXP-004e` (`gemini-3.5-flash-lite`, \$0.0050, 0 compile errs, 0 VM traps, multi-turn R3 win on `modular_sawtooth` `1,391→1,238 B`). | `EXP-009_attribution_and_codecs.json`, `EXP-004e_llm_detective_postfix_flash_lite.json`, `fig7_component_attribution.png`, `wasm_parity_report.json` |
| `v0.8` | 2026-12-10 | Phase 0 Literature Closure & Phase 1 (`v0.3`) Hardening, Zero-Cost SyGuS, and 10-Instrument Microscope (`EXP-011`–`EXP-015`) | Independently verified 29 new primary-source references (52 total refs in §8; added §2.4 open-loop & prequential MDL analysis, §3.1–§3.4 5-island taxonomy incl. `ZPAQ`/`AnyBlox`/`F3`/`Pcodec`/lossless INRs/`TSCom-Bench`/`BB-ANS`, retracted outdated INR lossy-only claim); updated dual footprint to **$C_{\text{wasm\_minimal}} = 83{,}693$ B (81.73 KiB)** / **$C_{\text{wasm\_full}} = 147{,}316$ B (143.86 KiB)**; logged Round-2 remediation (`EXP-011`: **0/10** defects reproduced), **300,000 adversarial fuzz inputs** (`EXP-012` 200k native `% 0x2A` + `EXP-012b` 50k×2 dual-Wasm32, 0 traps, `1.63 MiB` peak RAM), **0/1,000** `KolLang` differential miscompilations, **+40.1%** 10 MB decode speedup (`28.0 MB/s`, `EXP-013`), **-47.0%** raw NOAA Buoy `$C_{\text{min}}$` cut (`46,248 → 24,498 B`), `$0`-cost vectorized SyGuS (`EXP-015`: `471 B` bitwise XOR & `540 B` modular sawtooth beating live Gemini by `4.43×`/`2.29×` + 3/3 OOD wins), and honest `GeneralTable` `"-0.0"` exception-row alignment tradeoff (`EXP-014`). | `EXP-011`, `EXP-012`, `EXP-012b`, `EXP-013`, `EXP-014`, `EXP-015`, `wasm_parity_report.json` |
| `v0.9` | 2026-12-15 | Phase 2 (`v0.5`) `KolVM-CL` Archive v3, Zero-Zstd `$C_{\text{min}}$` Turnaround & Frozen Blind Held-Out Validation (`EXP-016`, `EXP-016a/b/c`, `EXP-017`) | Added §5.6 and updated Title/§7.1/§7.2 for `KolVM-CL` Archive v3 (`STEP_PRED`, `STEP_LATENT`, `STEP_DIST`, `MUL_HI_S/U`, `BIT_LEN`, Compute Tiers `0/1/2`, closed-loop codecs `0x08`/`0x09`/`0x0A`); deleted hardcoded Rust `0x05`/`0x06` shrinking **$C_{\text{wasm\_minimal}} = 82{,}397$ B (`80.47 KiB`, `-1,296 B` vs v0.3)** and **$C_{\text{wasm\_full}} = 145{,}949$ B (`-1,367 B`)**; logged `EXP-016` 10/10 zero-Zstd `$C_{\text{min}}$` wins (`mitbih` `563,485 B` = `1.176×` vs `FLAC-12`; `boston_weather` `30,765 B` beating v0.3 `$C_{\text{full}}$` Zstd without Zstd; `temp_f64`/`pressure_f64`/`sine_f64` beating `ALP+Zstd` by `1.011×`/`1.061×`/`8.869×`; `6-regime` Bayes switcher `4,684 B` with 0 changepoints), strictly labeled `alice29.txt` (`44,834 B` = `1.037×` vs `brotli-11`, `L2_UNIVERSAL_BYTECODE_FALLBACK`, `594.1 KiB` RAM, `0.02 MB/s`) and `t1_pi_ascii_50k.txt` (`451 B`, `EXP-016c`, Axis A Expressiveness, zero $\pi$-check in encoder), and logged **Frozen Blind Held-Out Domain Benchmark (`EXP-017`, commit `f382352`, zero code edits: `6/7` L3 wins, `4/7` beats `Pcodec`, `7/7` Wasm32 exact)**. | `EXP-016`, `EXP-016a`, `EXP-016b`, `EXP-016c`, `EXP-017`, `wasm_parity_report.json` |
| `v2.0` | 2026-12-16 | Phase 3 (`v1.0`) + Phase 4 (`v2.0`: The Executable-Data Frontier) & Executive Verdict Closure (`EXP-018`–`EXP-026`) | Updated Dashboard, Title, §7.1, and §7.2 for Archive v4 (`KolVec` SIMD128 + 64K checkpoints + Arrow/DuckDB, `1,548–3,259 MB/s` native, `391.7 MB/s` Wasm32 SIMD128) and Archive v5 (`CALL`/`RET`/`EMIT_SLICE` + `0x0D CL_BB_ANS` `+645 B` net bit-back + Stitch grammars geomean `2.345×` vs `zstd-19` & `2.119×` vs `brotli-11` + Axis A Chudnovsky `2.48×` fewer ops / `3.21×` faster Wasm32 + Beyond-Storage pushdown `196.42×` `O(1)` lookup, progressive `789.6×` preview, conditional delta $K(y \mid x)$ `1.34×–2.37×` vs `zstd --patch-from`, live Chromium-verified $h_x(\alpha)$ explorer); tightened **$C_{\text{wasm\_minimal}} = 99{,}369$ B (`97.04 KiB < 100 KiB`)** / **$C_{\text{wasm\_full}} = 176{,}349$ B (`172.22 KiB`)**; verified **300k dual fuzzing (`0` panics/`0` traps)**, **18/18 Wasm parity**, clean-room v1–v5 decoder, **31+30 Rust / 57 pytest**, and **`EXP-026` Executive Verdict Closure (`"all_gates_passed": true`)**. | `EXP-018`–`EXP-026`, `wasm_parity_report.json`, `fig11`–`fig12` |
