# Proposed Solution & Out-of-the-Box System Blueprint (`PROPOSED_SOLUTION.md`)

> **Purpose:** Initial Day-1 technical architecture proposal for **The Kolmogorov File Compressor**, engineered to address failure modes documented in `LITERATURE.md` (*Delétang et al.*, *FineZip*, *The KoLMogorov Test*, *Brevis*, *OpenZL*, and *FORCEDENTRY*).
>
> **Status:** **Historical Pre-Implementation Blueprint (Archived for Provenance).** For the verified `v0.2` implementation and empirical reality check—including where reality diverged from this Day-1 blueprint—see `paper.md` (`v0.7`), `THEORY.md`, `EXP-008`, and `EXP-009`. Specifically:
> 1. **Walkthrough B ($\pi$ spigot) did NOT achieve `EXACT_ZERO`:** Under linear DoS-safe fuel bounds ($F_{\max} = 64N + 100{,}000$) and bounded scratchpad (`4,096` words), $O(N^2)$ $\pi$ spigots hit the Levin $Kt$ wall, and neither classical solvers nor lightweight LLMs synthesized one (`t1_pi_ascii_50k.txt` settles at the $\log_2 10$ Shannon bound via `SplitEscapeRans`).
> 2. **Real-world third-party data (`Open-Meteo`, `MIT-BIH ECG`, `NOAA`, `USGS`) proved 95.2%–100.0% Format Lifting + Classical DSP (`Delta`/`LPC-AR` + ZigZag + rANS):** Global closed-form `KolVM` programs contribute `0.00%` on ECG/buoy View 2 and `+4.64%–4.85%` on Boston weather via cross-channel causal coupling (`dew ≈ f(temp, hum)`), while dominating (`1.26×–781×` over Lift+DSP) on algorithmic, harmonic, and causally coupled telemetry (`EXP-009`).
> 3. **Dual compiled Wasm footprints** landed at `79.61 KiB` ($C_{\text{wasm\_minimal}}$, zero-Zstd) and `141.69 KiB` ($C_{\text{wasm\_full}}$, with pure-Rust `ruzstd`), using pure self-contained integer LUT-Taylor/CORDIC Rust rather than external `fixed`/`cordic` crates.

---

## 1. Why the Naive Implementation Fails (And What We Do Differently)

If someone naively builds "AI writes a Python loop + XOR with `zstd`," it collapses immediately for **five predictable reasons**:

| Naive Failure Mode | Why It Breaks | Our Architectural Countermeasure |
| :--- | :--- | :--- |
| **1. Blind Hex Dumping** | Pasting 500 raw bytes into an LLM tells it nothing about endianness, floats, 2D strides, FFT harmonics, or cross-column laws. | **The Signal & Structure Microscope (§3.3):** Deterministic 50 ms diagnostic probes (FFT, finite diffs, autocorrelation, Berlekamp-Massey, cross-channel correlation) give the LLM a crisp ~500-token lab report. |
| **2. The Exact-Match Cliff** *(KoLMogorov Test failure)* | Real data has noise. One mismatch breaks exact-only synthesis; naive `L2` fitting gets pulled off exact laws by 5% outliers. | **Skeleton + RANSAC/L1 Polishing (§3.4) + Multi-Modal Residual Coding (§3.6):** Snap onto the exact underlying law so 90–99% of residuals become literal `0x00`, then entropy-code the rest losslessly. |
| **3. Monolithic Single-Law Fallacy** | Real files (CSVs, telemetry frames, binary records) mix text headers, timestamps, sensor waves, and derived columns. | **Structural Channel Lifting + Cross-Channel Causal Recipes (§3.1):** De-interleave into typed channels and let Channel $k$'s recipe compute directly from already-decoded Channels $0 \dots k-1$! |
| **4. Phase Drift & Desync** | A single inserted byte or slight frequency drift misaligns every remaining byte, turning pointwise residuals into pure noise. | **Parameter Keyframes ("I-Frames for Math") & Symbolic Residual Boosting (§3.5–§3.6):** Re-anchor local phase/offset checkpoints periodically and peel off secondary structure layer by layer. |
| **5. Bloat, Floating-Point Drift & Security** *(FORCEDENTRY / Zip Bombs)* | Running Python `eval()` needs a ~100 MB runtime ($C$ explodes), allows RCE, and suffers `libm` float drift across CPUs. | **Compiler-in-Compressor, Micro-VM-in-Decompressor (`KolVM`, §3.2):** Tiny `#![no_std]` Rust bytecode VM (<50 KB native / <30 KB Wasm), pure integer + `I32F32` fixed-point + software CORDIC math, zero syscalls, hard fuel/memory caps. |

---

## 2. High-Level System Architecture

```mermaid
flowchart LR
    subgraph OFFLINE["OFFLINE COMPRESSOR (Write Once — Python Orchestrator + Rust Core)"]
        IN["Input File x (N bytes)"] --> GATE["2ms Compressibility & Early-Exit Gate"]
        GATE -- "Encrypted / Random / Tiny" --> FB["Direct Fallback (MODE_ZSTD / MODE_RAW)"]
        GATE -- "Structured Signal Detected" --> LIFT["Stage 1: Structural Channel Lifter (Raw / Strided / Columnar / Bitplane)"]
        LIFT --> MICRO["Stage 2: Deterministic Signal & Structure Microscope"]
        MICRO --> CLASS["Stage 3a: Classical Non-AI Solvers (RANSAC Poly, FFT, LCG/LFSR, Cross-Col)"]
        MICRO --> LLM["Stage 3b: Iterative LLM Detective (Parameterized KolLang Skeletons)"]
        CLASS --> POLISH["L1 / RANSAC Constant Polisher"]
        LLM --> POLISH
        POLISH --> COMP["KolLang to Bit-Packed KolVM Bytecode Compiler"]
        COMP --> SCORE["Sandboxed KolVM + Multi-Codec Residual Racer (Exact MDL Scorer)"]
        SCORE -- "Residual still structured? (Error Microscope)" --> LLM
        SCORE -- "MDL(p, r) beats zstd" --> PACK["Pack .kol Archive (Header + SHA-256 + Bytecode + Winning Residual)"]
        SCORE -- "No net gain" --> FB
        FB --> PACK
    end

    subgraph ZEROAI["ZERO-AI DECOMPRESSOR (Read Millions — Tiny no_std Rust / Wasm, Fixed C under 50 KB)"]
        ARC[".kol Archive"] --> HDR["Verify Header, Mode Flag & Enforce max_output_bytes"]
        HDR -- "Fallback Mode" --> DEC_FB["zstd / Raw Passthrough"]
        HDR -- "Program Mode" --> VM["Fuel-Metered Deterministic KolVM (Integer + I32F32 + CORDIC)"]
        VM --> PATCH["Invert Residual Codec (Exact / Sparse-RLE / ZigZag-rANS / Delta-zstd)"]
        PATCH --> UNLIFT["Inverse Channel Unlifter"]
        UNLIFT --> SHA["Mandatory SHA-256 Bit-Exact Check"]
        DEC_FB --> SHA
        SHA --> OUT["Bit-Exact Original File x"]
    end
```

---

## 3. Seven Out-of-the-Box Architectural Breakthroughs

### Breakthrough 1: De-Interleave First, Then Synthesize **Cross-Channel Causal Laws**
Standard compressors (`zstd`, `xz`) see a mixed binary/CSV file as flat byte soup. Even modern columnar codecs (`ALP`, `Gorilla`, `OpenZL`) compress each column independently using fixed transforms.

We introduce a **two-level structural + causal DAG**:
1. **Stage 1 — Lossless Structural Channel Lifter:** Automatically tests whether the input file cleanly splits into typed parallel channels via reversible transforms (e.g., delimiter/schema-templated CSV rows, fixed-stride binary structs, IEEE-754 exponent/mantissa bitplane splitting, or 2D row/column grids). If no clean split reduces entropy, the file stays as a single 1D byte/word channel.
2. **Stage 2 — Cross-Channel Causal Recipes:** Inside `KolVM`, Channel $k$'s synthesized program can read already-decoded values `ch[0][i], ..., ch[k-1][i]`!
   * **Why this is huge on real Tier-3 data:** Real telemetry, financial logs, databases, and physics simulations are packed with derived relationships—`Power ≈ Voltage * Current`, `Altitude = f(Pressure)`, `Total = Qty * UnitPrice`, `CRC = hash(Payload)`, `Green ≈ 0.98 * Red + offset`.
   * Instead of storing Channel $k$, the compressor discovers the causal equation linking it to earlier channels, compresses it to a **12–25 byte VM recipe + tiny quantization residuals**, and reconstructs every bit losslessly!

---

### Breakthrough 2: Dual-Layer **"Compiler-in-Compressor, Micro-VM-in-Decompressor"** (`KolLang` → `KolVM`)
LLMs are great at writing clean high-level expressions and awful at hand-assembling compact binary opcodes. Conversely, shipping Python or JavaScript inside a decompressor destroys both MDL constant $C$ and sandbox security.

We split authoring and execution cleanly:
* **Authoring Layer (`KolLang`, Compressor-Side Only):** A tiny, human-readable Pythonic DSL with parameterized constants (`theta[0]`), loops, integer/fixed-point arithmetic, state variables, and channel reads.
  ```python
  # Example KolLang recipe synthesized for Channel 2 (Derived Power Sensor)
  # theta[] fitted automatically by Rust/SciPy L1 optimizer, NOT guessed by LLM!
  for i in range(N):
      v = ch(0, i)          # Already-decoded Voltage channel (I32F32)
      c = ch(1, i)          # Already-decoded Current channel (I32F32)
      wave = theta[0] * sin(theta[1] * i + theta[2])
      emit(round_i32(v * c * theta[3] + wave + theta[4]))
  ```
* **Execution Layer (`KolVM`, Decompressor-Side):** A **<50 KB `#![no_std]` Rust register/stack bytecode VM** (compiling to both native CLI and a **<30 KB WebAssembly module** via `opt-level = "z"`, `lto = true`, `wasm-opt -Oz`):
  * **Bit-Exact Determinism Everywhere:** Built exclusively on wrapping `i64`/`u64` integer math + **`fixed` (`I32F32`)** + **`cordic` (`sin`, `cos`, `sin_cos`, `atan2`, `sqrt`)** crates (`#![no_std]`, zero host `libm`, zero FMA hardware variance across x86-64, ARM64, Windows, Linux, and browser Wasm).
  * **Ultra-Dense Bytecode Packing:** `KolLang` compiles to compact prefix/varint bytecode (`KolIR`), shrinking program size $L_{\text{prog}}(p)$ by 4–8× versus raw ASCII code.
  * **Hard Security Invariants (Defeating *FORCEDENTRY* & Zip Bombs):**
    * Zero syscalls, zero I/O, zero dynamic heap allocation inside VM execution.
    * Fixed register bank (e.g., 16 × `i64` registers) + bounded scratch memory (e.g., max 64 KB ring buffer for recurrences/state).
    * **Strict Fuel Metering:** Every executed instruction decrements a fuel counter initialized to $F_{\max}(N) = \min(64 \cdot N + 10^5,\; F_{\text{cap}})$. Any infinite loop or runaway computation traps cleanly in microseconds.
    * **No-Oracle Rule Enforced:** Strictly ~28 general-purpose opcodes (arithmetic, bitwise, modular, `I32F32` fixed-point mul/div, CORDIC trig/sqrt, bounded loops, conditional select, scratchpad read/write, prior-channel read, `EMIT`). Zero dataset-specific built-ins.

---

### Breakthrough 3: **The Signal & Structure Microscope** (Instrument-Guided Detective)
Instead of feeding raw hex bytes to an LLM, we run a fast (~10–50 ms), deterministic **Diagnostic Microscope** first:
1. **Compressibility Early-Exit Gate (2 ms):** Computes Shannon byte entropy $H_0$, bigram entropy $H_1$, lag autocorrelation peak, and `zstd -3` ratio. If $H_0 > 7.98$ bits/byte *and* zero spectral/autocorrelation/recurrence peaks exist (e.g., encrypted blobs, compressed media, `/dev/urandom`), **immediately short-circuit to `MODE_RAW`/`MODE_ZSTD` at \$0 API cost!**
2. **Structural & Type Probes:** Detects ASCII vs. binary, CSV/JSON/record delimiters, repeating byte strides (lags $1 \dots 4096$), endianness, and candidate numeric dtypes (`u8`, `i16`, `i32`, `f32`, `f64`).
3. **Mathematical Law Probes:**
   * **Finite-Difference Order Decay ($\Delta^1 \dots \Delta^4$):** If $\text{std}(\Delta^k) \approx 0$, immediately flags a degree-$(k-1)$ polynomial!
   * **FFT Top-$K$ Spectral Peaks:** Extracts exact dominant frequencies, amplitudes, and phases.
   * **Linear Recurrence & LFSR Solver (Berlekamp-Massey / Hankel Matrix Rank):** Instantly identifies linear congruential generators (LCGs), LFSRs, and Fibonacci-style recurrences.
   * **Cross-Channel Mutual Information & Correlation Matrix:** Flags which channels predict which other channels (linearly or nonlinearly).
4. **Compact LLM Dossier (~400–600 tokens):** Feeds this structured lab report + stratified data snippets (head, middle, tail, and largest-anomaly windows) to the LLM Detective—giving it *mathematical vision* over megabyte files without blowing up token limits.

---

### Breakthrough 4: **Skeleton-First Synthesis + Sparsity-Aware (RANSAC / L1) Constant Polishing**
LLMs are strong at structural reasoning and weak at guessing exact numerical constants (`0.0174532925`, `1664525`, `3.14159265`).
* The LLM emits a **parameterized `KolLang` skeleton** containing placeholder parameters `theta[0..m]`.
* Our fast local optimizer solves for $\theta^*$ using **RANSAC + L1 (Least Absolute Deviations) / Huber optimization** (plus discrete integer lattice search for modular/LCG parameters).
* **Why L1/RANSAC instead of standard L2 MSE?**
  * Suppose 95% of samples obey $y_i = 7i + 13$ *exactly* and 5% are corrupted sensor spikes (`+9999`).
  * L2 least squares gets pulled off the exact line → **0% exact zero residuals** (high entropy!).
  * RANSAC + L1 ignores the 5% spikes and snaps directly onto `7i + 13` → **95% of residuals become exact `0x00`**, collapsing compressed residual size drastically!
* Finally, parameters $\theta^*$ are quantized directly into `KolVM`'s exact `I32F32` / `i64` representation **before** computing the final residual—so encoder and decoder predictions are 100% bit-identical.

---

### Breakthrough 5: **Symbolic Residual Boosting** (Compositional Layer-by-Layer Compression)
Real signals are rarely a single clean formula; they are compositions (e.g., *linear drift + diurnal sine wave + periodic square pulse + noise*). Forcing one LLM pass to guess the entire composite equation fails.

Instead, we run **Greedy MDL Symbolic Residual Boosting**:
1. **Layer 1:** Synthesize $p^{(1)}$ capturing the loudest pattern → compute residual $r^{(1)} = x \ominus U(p^{(1)})$.
2. **Error Microscope on $r^{(1)}$:** Re-run FFT, finite-diff, and anomaly probes directly *on the residual $r^{(1)}$*! Once the primary trend is removed, hidden secondary harmonics, step shifts, or cross-channel leaks pop out cleanly.
3. **Layer 2:** Synthesize a tiny corrective program $p^{(2)}$ predicting $r^{(1)}$ → accept **if and only if**:
   $$L_{\text{prog}}(p^{(1)}) + L_{\text{prog}}(p^{(2)}) + L_{\text{res}}(r^{(2)}) < L_{\text{prog}}(p^{(1)}) + L_{\text{res}}(r^{(1)})$$
4. **Stop Condition:** Halt automatically after at most $K_{\max}$ rounds (e.g., $K_{\max} = 4$) or the first round yielding $<1\%$ net MDL savings. Because every accepted step strictly lowers total verified archive size, **boosting can never worsen compression**.

---

### Breakthrough 6: **Multi-Modal Residual Codec Racer + "Math Keyframes"**
Different error patterns have radically different entropy structures. Instead of hardcoding `XOR + zstd`, our compressor races **4 tiny `#![no_std]` deterministic residual codecs** (taking <5 ms) and writes the winning 1-byte `residual_codec_id` in the `.kol` header:

| Codec ID | Transform + Entropy Coder | When It Dominates |
| :--- | :--- | :--- |
| `0x00` **`EXACT_ZERO`** | 0 bytes stored! | Exact algorithmic files ($\pi$, clean PRNG/LFSR, noiseless math). |
| `0x01` **`SPARSE_RLE_PATCH`** | Elias-Gamma / Varint run-lengths between non-zero indices + ZigZag error values. | 90%–99.9% exact matches with occasional glitches or bit-flips (beats `zstd` massively on sparse spikes!). |
| `0x02` **`MOD_ZIGZAG_RANS`** | Modular arithmetic delta $(x_i - \hat{x}_i) \bmod 2^w$ → ZigZag mapping (`0, -1, +1, -2, +2 → 0, 1, 2, 3, 4`) → ~120-line `#![no_std]` byte-aligned **rANS** coder. | Dense, small zero-centered Gaussian/Laplace sensor noise (avoids `XOR`'s bit-flip penalty on `-1 = 0xFF`). |
| `0x03` **`MOD_DELTA_ZSTD`** | Modular delta stream passed to `zstd`. | Residuals that still retain repetitive dictionary/substring structure. |

* **Anti-Phase-Drift "Parameter Keyframes" (I-Frames for Math!):** For long real-world time series whose frequency/offset drifts slowly over time, a single global parameter vector $\theta$ slowly falls out of phase. By allowing a recipe to consume a compact **block-keyframe parameter stream** (re-anchoring $\theta$ every $B$ samples, delta-coded between blocks), a tiny 20-byte formula tracks drifting real-world sensors over millions of samples without losing synchronization!
* *(Stretch Innovation for Phase 2)*: **Edit-Anchored Residual Patching (`SKIP`/`INS`/`DEL`)** for variable-length text/log streams where single-byte insertions would otherwise shift every downstream byte out of alignment.

---

### Breakthrough 7: **"Kolmogorov X-Ray" Browser Wasm Inspector & Seeded Discovery Challenge**
To make the project unforgettable for university admissions committees and technical reviewers:
1. **Zero-Install Browser Demo (`Kolmogorov X-Ray`):** Compile the `#![no_std]` Rust `KolVM` + residual decoder directly to WebAssembly (<40 KB `.wasm`). Anyone can drag-and-drop a `.kol` file (or click preloaded Tier 1/2/3/4 examples—including a **live failing case** and a **live malicious zip-bomb `.kol`!**) and inspect:
   * The human-readable decompiled `KolLang` law discovered for that file,
   * Live prediction-vs-residual error heatmap,
   * Real-time fuel usage bar (watching the zip-bomb get trapped cleanly in <1 ms!),
   * Byte-size comparison bar vs. `zstd -19` and a green **`SHA-256` Bit-Exact Match** badge—all running 100% locally in-browser with zero AI and zero server calls.
2. **Live Seeded Proof-of-Discovery CLI (`kol challenge --seed <ANY_INT>`):** Any skeptical reviewer can pass a brand-new random seed; the CLI generates an unseen noisy procedural/multi-channel file on the fly and runs the compressor live—definitively separating genuine algorithmic discovery from LLM pretraining memorization.

---

## 4. Three Concrete End-to-End Walkthroughs

### Walkthrough A (Tier 2 — Unseen Multi-Channel Noisy Telemetry, 2.0 MB)
* **Input:** 100,000 rows of binary sensor frames `(timestamp_i32, voltage_i32, current_i32, power_i32, temp_i32)` generated with a fresh secret seed, where `power ≈ voltage * current / 1000 + small_noise`, `temp` follows a dual-harmonic sine + 2% random sensor spike corruptions.
* **`zstd -19` baseline:** Struggles (~1.1–1.4 MB) because values change continuously every row and cross-column products aren't repeated substrings.
* **Our Pipeline:**
  1. **Channel Lifter** detects 20-byte fixed record stride → splits into 5 × `i32` channels.
  2. **Microscope** spots: `ch0` has $\Delta^2 \approx 0$ (linear clock); `ch1`/`ch2` have strong FFT peaks; `ch3` has 0.999 nonlinear correlation with `ch1 * ch2`; `ch4` has 2 FFT harmonics + outlier spikes.
  3. **Synthesis + RANSAC/L1 Polishing + Residual Boosting:**
     * `ch0`: 10-byte linear ramp + `SPARSE_RLE_PATCH` for clock jitter.
     * `ch1`, `ch2`: 24-byte CORDIC sine recipes + `MOD_ZIGZAG_RANS` for noise.
     * `ch3`: **14-byte Cross-Channel Causal Recipe `emit((ch(1, i) * ch(2, i)) / 1000)`** + tiny rounding residual!
     * `ch4`: Layer 1 primary harmonic (RANSAC ignores the 2% spikes!) + Layer 2 secondary harmonic via Residual Boosting + `SPARSE_RLE_PATCH` for the 2% spikes.
  4. **Decompression:** Runs in ~8 ms on CPU/Wasm with zero AI, passes `SHA-256` bit-for-bit.

### Walkthrough B (Tier 1 — Mathematical Constant Sanity Check: 1,000,000 Digits of $\pi$)
* **Note:** Explicitly categorized under **Tier 1 (Memorization-Susceptible)** in our paper—never presented as standalone proof of unseen discovery!
* **Pipeline:** A compact integer spigot / Machin-formula `KolVM` recipe (~80–150 bytes of bytecode) generates digits deterministically using wrapping/big-int-emulated arithmetic in scratch memory, paired with `EXACT_ZERO` (0 residual bytes).
* **Key Research Honesty Check:** Because generating 1M digits of $\pi$ takes $O(N^2)$ with a naive spigot or $O(N \log^2 N)$ with binary splitting, fuel consumption $F(N)$ is explicitly measured—demonstrating Levin's time-bounded complexity trade-off ($Kt(x) = |p| + \log t(p)$) right inside our paper!

### Walkthrough C (Tier 4 — Honest Negative Control: 2.0 MB Encrypted / Random File)
* **Input:** AES-encrypted payload or `os.urandom(2_000_000)`.
* **Pipeline:**
  1. **2 ms Early-Exit Gate** measures $H_0 = 7.9998$ bits/byte, zero autocorrelation, flat FFT spectrum.
  2. **Skips LLM synthesis completely** (\$0 API cost, 2 ms total compression time!).
  3. Emits `.kol` header (`MODE_RAW`) + raw bytes → exact expansion is **only the fixed header size** (~48 bytes, i.e., **+0.0024% overhead**), proving strict theoretical compliance with the Pigeonhole Principle.

---

## 5. Risk Analysis & Engineering Mitigations

| Risk / Failure Mode | Severity | Concrete Mitigation |
| :--- | :---: | :--- |
| **Scope Creep (Trying to build all 7 breakthroughs at once before anything works)** | Critical | Enforce strict **MVP-First Phases (Weeks 1–8)**; ship working bit-exact compression on Week 2 before adding any LLM or Wasm UI! |
| **LLM Hallucinates Invalid `KolLang` Syntax or Loops Forever** | High | Tiny, rigid `KolLang` grammar (~10 constructs) + clear compiler error messages fed back in the synthesis loop + strict fuel trap in `KolVM`. |
| **Fixed-Point (`I32F32`) Overflow or Range Limits on Huge Floats** | Medium | Support both exact `i64` integer mode and `I32F32` fixed-point mode; use bitplane/exponent splitting (`ALP`-style PseudoDecimals) for IEEE-754 `f64` channels. |
| **Residual Coder Bloat Inflates Decompressor Constant $C$** | Medium | Keep `KolVM` + `SPARSE_RLE` + `MOD_ZIGZAG_RANS` 100% pure `#![no_std]` Rust (~1,000 LoC, <50 KB). Report $C_{\text{core}}$ (pure `KolVM` + rANS) and $C_{\text{full}}$ (with optional `zstd` fallback) transparently! |
| **API Cost Blowup During Benchmarking** | Medium | Run Classical Baseline first + Early-Exit Gate + cache every Microscope/LLM trace by `(file_sha256, prompt_version)` + cap iterations at $K \le 5$ using fast, low-cost coding models (or local Ollama/Qwen-Coder). |

---

## 6. Realistic 12-Week Execution Roadmap (Tied to `paper.md` Milestones)

### Core MVP (Weeks 1–8 — Everything Needed for a Rock-Solid Research Paper)
* **Weeks 1–2 (Phase 0 — Foundations & Safety First):**
  * Initialize Git repo + Day-1 docs (`DEVLOG.md`, `DECISIONS.md`, `THEORY.md`, `THREAT_MODEL.md`, `spec/FORMAT.md`, `evidence/`).
  * Build **`KolVM` v1** in `#![no_std]` Rust (`i64` + `fixed::I32F32` + `cordic`, fuel meter, memory cap) + `.kol` binary encoder/decoder + mandatory `SHA-256` verification.
  * Prove bit-exact round-trip compression manually with handwritten recipes + pass initial adversarial zip-bomb / infinite-loop unit tests.
  * *Update `paper.md` §2.2, §4.1, §4.2.*
* **Weeks 3–4 (Phase 1 — Residual Racer, Channel Lifter & Classical Non-AI Baseline):**
  * Implement the **4-Codec Residual Racer** (`EXACT_ZERO`, `SPARSE_RLE_PATCH`, `MOD_ZIGZAG_RANS`, `MOD_DELTA_ZSTD`) + `MODE_ZSTD`/`MODE_RAW` fallback.
  * Build **Stage-1 Channel Lifter** (1D numeric/byte + fixed-stride struct + CSV columnar) and **Deterministic Microscope** + **Early-Exit Gate**.
  * Implement **Classical Non-AI Solvers** (RANSAC/L1 polynomial, FFT harmonics, LCG/linear recurrence, cross-channel linear/quadratic predictor) + **Tier 1–4 Dataset Generators** + automated baseline harness (`gzip -9`, `xz -9`, `brotli -11`, `zstd -19`).
  * *Update `paper.md` §4.3, §4.4.1–§4.4.2, and first columns of Table 2.*
* **Weeks 5–6 (Phase 2 — `KolLang` Compiler, LLM Detective Loop & Symbolic Residual Boosting):**
  * Build `KolLang` → `KolIR` compiler + **L1/RANSAC Constant Polisher**.
  * Wire up the **Iterative LLM Detective Loop** (versioned prompts in `prompts/`, full trace logging in `evidence/traces/`, Error Microscope feedback, and Greedy MDL Residual Boosting up to $K$ layers).
  * Verify strict monotonic MDL improvement and log broken AI attempts in `AI_DEV_AUDIT.md` & `DEVLOG.md`.
  * *Update `paper.md` §4.4.3 and draft Figure 1.*
* **Weeks 7–8 (Phase 3 & 4 — Full Benchmarks, Ablations, Security Fuzzing & Negative Results):**
  * Run full reproducible benchmark suite across all 4 tiers; save immutable JSON outputs to `evidence/runs/` and hardware/model snapshot to `evidence/env.txt`.
  * Execute **all 5 Ablation Studies** (Table 4 in `paper.md`: No-Residual *KoLMogorov Test* mode, Single-Shot vs. Iterative, Raw Hex vs. Microscope, XOR vs. Modular Delta, Classical-Only vs. Hybrid LLM).
  * Run **Adversarial Fuzz Suite** (malformed `.kol` headers, infinite loops, OOM bombs) + **Cross-Platform Determinism Check** (Windows native vs. Linux/WSL vs. Wasm `SHA-256` parity).
  * Generate paper charts (`fig1`–`fig3`) into `evidence/visuals/`.
  * *Lock `paper.md` §5 and §6.*

### High-Impact Differentiators & Final Polish (Weeks 9–12 — Stretch + Submissions)
* **Weeks 9–10 (Differentiator Sprint — Pick 1 or 2 based on progress):**
  * **Priority A (Highest Admissions Impact):** Compile `KolVM` to WebAssembly and ship the **"Kolmogorov X-Ray" Live Web Demo** + `kol challenge --seed` CLI.
  * **Priority B (Highest Paper Depth):** Add **Parameter Keyframes (Anti-Drift)** and/or **Fine-Tuned Local LoRA Specialist** (`future.md` Approach 3) for a 3-way synthesis comparison table.
* **Weeks 11–12 (Phase 5 — Paper Lock, LaTeX Export & Portfolio Package):**
  * Lock Abstract & Conclusion in `paper.md`; verify every metric in `CLAIMS_MATRIX.md`.
  * Strip `META_GUIDE`, convert `paper.md` + `LITERATURE.md` BibTeX to a polished 4-page 2-column IEEE/ACM/arXiv PDF.
  * Record the **≤2-minute unedited demo video** (showing live compression, zero-AI decompression, `SHA-256` match, negative control fallback, and zip-bomb defense).

---

## 7. Key Architectural Choices to Confirm Before Day-1 Coding

Once you review this blueprint, we will lock these four decisions into `DECISIONS.md` (ADRs 001–004) and scaffold the codebase:

1. **Repo Split (ADR-001):** Hybrid **Rust core (`kol-vm`, `kol-format`, `kol-residual`, `wasm` target)** + **Python orchestration (`microscope`, `polisher`, `llm-detective`, `benchmarks`, `plots`)** (connected via PyO3 or fast CLI subprocess)? *(Recommended)*
2. **Primary LLM Backend for Phase 2 (ADR-002):** Cloud API (e.g., Gemini / Claude / GPT coding models), local open-weights (e.g., Ollama + Qwen2.5-Coder / DeepSeek-Coder), or a pluggable provider interface supporting both? *(Pluggable interface strongly recommended for reproducibility & cost control!)*
3. **Target Real-World Tier-3 Hero Domain (ADR-003):** Alongside synthetic Tier 2 and standard Canterbury/Silesia subsets, which real-world structured data domain excites you most to showcase deep wins on—**(a) Scientific/IoT Sensor Telemetry & Time-Series**, **(b) Tabular/Financial/CSV Datasets with Derived Columns**, or **(c) Structured System/Network Logs & Binary Frames**?
4. **Core VM Constant $C$ Packaging (ADR-004):** Keep the core decompressor (`KolVM` + `SPARSE_RLE` + `MOD_ZIGZAG_RANS` + `SHA-256`) 100% pure `#![no_std]` Rust with optional `zstd` fallback as a separate module so we can report **both** $C_{\text{minimal}}$ (<50 KB!) and $C_{\text{with-zstd}}$ cleanly? *(Recommended)*
