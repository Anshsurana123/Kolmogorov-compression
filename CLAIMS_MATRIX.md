# Claims-to-Evidence Traceability Matrix (`CLAIMS_MATRIX.md`)

> **Ironclad Rule:** No headline metric or capability claim may enter the final Abstract, 1-Page Resume, or Maker Portfolio unless its status below is `VERIFIED` and linked to an exact reproduction command + immutable output in `evidence/`.

| Claim ID | Claim Statement | Status | Reproduction Command | Raw Evidence File | Known Caveat / Boundary |
| :--- | :--- | :---: | :--- | :--- | :--- |
| `CLM-001` | `KolVM` v0.1 executes deterministically with `#![forbid(unsafe_code)]`, `#![no_std]`, zero syscalls, and traps infinite loops, zip-bombs, OOB memory, future-channel reads, and 1-bit archive corruptions. | `PENDING` | `cargo test --workspace` | `evidence/runs/EXP-000_phase0_vm.json` | Phase 0 unit tests; full randomized fuzzing scheduled for Phase 4. |
| `CLM-002` | Fixed minimal decompressor constant $C_{\text{minimal}}$ measured directly from stripped release binary size. | `PENDING` | `cargo build --release -p kol-cli` | `evidence/runs/EXP-000_phase0_vm.json` | Native CLI includes CLI wrapper overhead; Wasm core size will also be measured separately. |
| `CLM-003` | Cross-channel causal recipes + multi-modal residual coding (`EXACT_ZERO`, `SPARSE_RLE_PATCH`, `MOD_ZIGZAG_RANS`) achieve 100% bit-exact (`SHA-256`) lossless compression on structured noisy and derived-column streams. | `PENDING` | `cargo run --release -p kol-cli -- selftest` | `evidence/runs/EXP-000_phase0_vm.json` | Phase 0 uses hand-assembled recipes; automated classical + LLM synthesis benchmarked in Phases 1–3. |
| `CLM-004` | Automated hybrid compressor beats `zstd -19` on Tier-2 unseen noisy procedural laws and Tier-3 scientific/IoT telemetry while decompressing with zero AI. | `NOT_STARTED` | `[TBD: Phase 3 benchmark script]` | `[TBD: EXP-003+]` | Expected to lose on Tier-4 random/encrypted/prose data (graceful fallback). |
