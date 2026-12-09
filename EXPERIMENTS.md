# Structured Experiment & Ablation Registry (`EXPERIMENTS.md`)

> **Rule:** Every benchmark or verification run gets an immutable ID (`EXP-000`, `EXP-001`, …) and writes raw JSON/CSV output to `evidence/runs/`. Never overwrite old runs; append new rows.

| ID | Date | Git SHA | Hypothesis / Goal | Dataset / Suite | Key Metric Summary | Verdict | Raw Evidence |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `EXP-000` | 2026-12-09 | `[PENDING]` | Phase 0 Proof-of-Life: Verify `KolVM` v0.1 bit-exactness, 4-codec residual racer, cross-channel causal compression, adversarial sandbox traps, and measure fixed constant $C_{\text{minimal}}$. | 6 synthetic proof-of-life workloads (linear, noisy CORDIC sine, LCG, 2-ch causal telemetry, sparse-corrupted ramp, random negative control) + 6 security trap tests | `[PENDING: Run cargo run --release -p kol-cli -- selftest]` | `IN_PROGRESS` | `evidence/runs/EXP-000_phase0_vm.json` |
