# Development AI Collaboration Audit Trail (`AI_DEV_AUDIT.md`)

> **Important Distinction:** This file tracks how **AI assisted during software engineering & research preparation** (for admissions authenticity and transparency). Runtime synthesis prompts and LLM compression traces used *inside the compressor algorithm itself* are tracked separately in `prompts/` and `evidence/traces/`.

---

## Log

| Date | Development Area | Where AI Accelerated Work | Human Direction, Verification & Overrides |
| :--- | :--- | :--- | :--- |
| 2026-12-09 | Research Framing & Literature Survey | Ran multi-query prior-art survey covering 2023–2026 papers (*Delétang et al.*, *FineZip*, *The KoLMogorov Test*, *Brevis*, *OpenZL*, *ALP*, *COOL-CHIC*, *FORCEDENTRY*) and synthesized `LITERATURE.md` & `paper.md`. | User directed focus specifically toward a university-admissions research paper with reproducible evidence, asked critical architectural questions (Rust vs. Python speed trade-off; whether model training is needed), requested `future.md` and `paper.md` multi-session handoff protocol, and locked ADRs 001–004 (IoT/Scientific telemetry hero domain, pluggable LLM backend, `#![no_std]` Rust core). |
| 2026-12-09 | Phase 0 Core Scaffolding (`KolVM` v0.1, commit `3b830e7`) | Co-authored `#![no_std]` Rust `KolVM`, `.kol` v1 archive codec, inline byte-aligned rANS & sparse RLE codecs, and `kol-cli` `EXP-000` runner. | **Concrete AI error caught & fixed:** Initial AI-generated `CORDIC_ATAN_TABLE` and `CORDIC_K32` had manual rounding drift starting at $k=4$ (`268_086_437` vs exact `268_086_748`), caught immediately by `test_cordic_and_fx_determinism_golden_vectors` and replaced with exact Python-computed constants. Also added `max_out_bytes` pre-allocation cap in `rans_decode_bytes` to prevent forged-length OOM bombs, and verified 11/11 unit tests + 6/6 adversarial security traps (`EXP-000`). |
