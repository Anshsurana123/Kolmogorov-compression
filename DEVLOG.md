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
