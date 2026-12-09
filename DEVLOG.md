# Engineering Lab Notebook (`DEVLOG.md`)

> **Rule:** Append-only chronological record of iterations, broken assumptions, bugs, failed experiments, and redesigns. Never erase failures—they are primary evidence of authentic engineering.

---

## Entry 001 — 2026-12-09 — Project Kickoff, Literature Surprise & Phase 0 Launch
* **What happened before writing any code:**
  * Conducted a full prior-art deep dive (`LITERATURE.md`) through late 2026. Major discovery: **The KoLMogorov Test** (Yoran et al., arXiv:2503.13992, 2025) already attempted direct LLM code-generation compression and hit an **exact-match cliff** on noisy real-world data (88%–99% of audio-MFCC cases fail in the first 16 characters!). Meanwhile, **Brevis** (arXiv:2608.02162, 2026) used program synthesis strictly for ML tensors, and **Delétang et al. / FineZip** suffered symmetric GPU decompression bottlenecks.
  * This sharpened our exact thesis: **Two-Part MDL Program Synthesis (approximate recipe + multi-modal residual patching) + Cross-Channel Causal Laws + `#![no_std]` deterministic sandboxed `KolVM`**.
* **Key Day-1 Design Realizations:**
  * Originally considered raw Python or floating-point math inside the decompressor—immediately rejected after reviewing **FORCEDENTRY (`CVE-2021-30860`)** (Turing-complete JBIG2 exploit) and IEEE-754 `libm` cross-platform rounding drift.
  * Locked ADRs 001–004 in `DECISIONS.md`: Rust `#![no_std]` core (`KolVM` + `fixed::I32F32` + `cordic` + inline byte-aligned rANS + `SHA-256`) paired with Python orchestration for Phase 1–2.
* **Environment check:** `rustc 1.97.1`, `Python 3.13.7`, `uv 0.11.9`, `Node v24.13.0` present; `zstd` CLI not on PATH (will use Python `zstandard` + optional Rust `zstd` feature in Phase 1).
* **Next Step:** Build `crates/kol-core` (`KolVM` v0.1 + `.kol` v1 format + residual codecs + adversarial sandbox tests) and `crates/kol-cli`, run `EXP-000`, and log exact compiled decompressor size $C_{\text{minimal}}$.

---

## Entry 002 — 2026-12-09 — Phase 0 Complete (`EXP-000`, Commit `3b830e7`) & Two Real Day-1 Findings
* **What we built:** Implemented `crates/kol-core` (`#![no_std]`, `#![forbid(unsafe_code)]`, single external dependency `sha2`) with 31 deterministic `KolVM` opcodes (`0x00..=0x1E`), pure-integer `I32F32` 32-step CORDIC + bit-exact `isqrt`, 4-codec residual racer (`EXACT_ZERO`, `SPARSE_RLE_PATCH`, inline byte-aligned `MOD_ZIGZAG_RANS`, `RAW_MOD_DELTA`), fixed-stride multi-channel lifting with DAG-enforced cross-channel causal reads, and `.kol` v1 archive format + `crates/kol-cli`.
* **Real Bug #1 Caught During Build (CORDIC Constant Drift):**
  * Initial `CORDIC_ATAN_TABLE` and $K_{32}$ gain constant contained small manual rounding errors from $k = 4$ onward (`268_086_437` vs exact `268_086_748`, $K_{32} = 2\_608\_131\_377$ vs `2_608_131_496`).
  * `test_cordic_and_fx_determinism_golden_vectors` caught the drift immediately on `fx_sin_cos(0)`. Verified all 32 entries via Python `round(math.atan(2**-k) * 2**32)` and locked golden assertions to $< 64$ ULPs ($< 1.5 \times 10^{-8}$ error in `I32F32`).
* **Real Surprise #2 (Multi-Codec Racer Beat Our Intuition):**
  * On a 100 KB linear ramp with 2% identical outlier spikes (`+12345`), we assumed `SPARSE_RLE_PATCH` would win. Instead, our inline `MOD_ZIGZAG_RANS` over LEB128-encoded ZigZag `i32` deltas compressed it to **1,452 bytes (68.87×)**—strictly beating `SPARSE_RLE_PATCH` because rANS codes 98%-zero streams at ~0.03 bits/sample plus a tiny repeated-spike frequency table! `SPARSE_RLE_PATCH` instead wins on ultra-sparse (<0.5%) spikes with diverse unique amplitudes (verified by dedicated unit test).
* **Real Security Hardening Catch:**
  * Added an explicit `max_out_bytes` cap inside `rans_decode_bytes` *before* allocating output vectors so a crafted `.kol` file with a forged rANS payload length cannot trigger an OOM bomb.
* **Measured Phase 0 Results (`EXP-000`, `evidence/runs/EXP-000_phase0_vm.json`):**
  * Stripped native Windows release executable (`kol-cli.exe`): **199,680 bytes (195.00 KB)**.
  * 11/11 unit tests + 6/6 adversarial security traps PASSED (`infinite_loop_fuel_trap`, `output_bomb_trap`, `forged_100gb_header_rejected`, `future_channel_dag_trap`, `oob_scratchpad_trap`, `bitflip_sha256_detected`).
  * Zero-AI decompression throughput: **20.4–153.3 MB/s** across workloads; 120 KB 3-channel causal IoT telemetry frame compressed to **3,502 bytes (34.27×)** at **29.5 MB/s** (`SHA-256` bit-exact); 100 KB LCG pseudorandom stream compressed to **127 bytes (787.40×)** at **70.0 MB/s**; 100 KB incompressible random noise fell back cleanly to **100,052 bytes (+52 B exact header overhead)**.
* **Next Step (Phase 1):** Build the Python + Rust benchmark harness (`gzip -9`, `xz -9`, `brotli -11`, `zstd -19` via `zstandard`), 4-Tier Dataset Generators, Deterministic Signal & Structure Microscope, Early-Exit Gate, and Classical Non-AI Solvers (RANSAC/L1 poly, FFT harmonics, LCG/recurrence, cross-channel predictor).
