# Structured Experiment & Ablation Registry (`EXPERIMENTS.md`)

> **Rule:** Every benchmark or verification run gets an immutable ID (`EXP-000`, `EXP-001`, …) and writes raw JSON/CSV output to `evidence/runs/`. Never overwrite old runs; append new rows.

| ID | Date | Git SHA | Hypothesis / Goal | Dataset / Suite | Key Metric Summary | Verdict | Raw Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `EXP-000` | 2026-12-09 | `3b830e7` | Phase 0 Proof-of-Life: Verify `KolVM` v0.1 bit-exactness, 4-codec residual racer, cross-channel causal compression, adversarial sandbox traps, and measure fixed constant $C_{\text{cli\_native}}$. | 6 workloads (100–120 KB: exact linear, 2%-spike ramp, dense-noise CORDIC sine, LCG PRNG, 3-ch causal IoT frame, 100 KB random negative control) + 6 security traps | `C_cli_native = 199,680 B (195 KB)`; 11/11 unit tests & 6/6 security traps PASS; 100% `SHA-256` exact; **11.19×** noisy sine (20.4 MB/s), **34.27×** 3-ch causal IoT (29.5 MB/s), **787.40×** LCG PRNG (70.0 MB/s), **+52 B** random fallback (153.3 MB/s). | `PASSED` | `evidence/runs/EXP-000_phase0_vm.json` |
