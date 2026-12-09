# Sandbox Security & Determinism Threat Model (`THREAT_MODEL.md`)

> **Motivation:** Executing code embedded inside untrusted compressed archives has a notorious CVE history—most famously **FORCEDENTRY (`CVE-2021-30860`)**, where attackers chained ~70,000 JBIG2 compression segments to build a Turing-complete virtual CPU inside an image decoder, and **Fifield (WOOT 2019)**'s 10 MB → 281 TB non-recursive zip bomb. Every decompression invariant below is verified by automated adversarial tests in `crates/kol-core`.

---

## 1. Threat Model

**Adversary Capability:** An attacker crafts an arbitrary malicious `.kol` file (fuzzed headers, infinite-loop bytecode, runaway output loops, out-of-bounds memory/channel indices, malformed rANS frequency tables, or 1-bit silent corruption) and feeds it to a victim's zero-AI decompressor.

**Security Goals:**
1. **Zero Arbitrary Code Execution (No Sandbox Escape):** Decoding an untrusted `.kol` archive MUST NEVER execute native machine code, invoke OS syscalls, perform filesystem/network I/O, or dereference unchecked pointers.
2. **Guaranteed Termination (Defeating the Halting Problem):** Every `.kol` archive MUST terminate within strict caller-configurable CPU fuel bounds.
3. **Bounded Memory & Output (Defeating Zip Bombs):** Memory allocation and emitted output bytes MUST NEVER exceed explicit caller limits (`max_output_bytes`, `max_scratch_words`).
4. **Cross-Platform Bit-Exact Determinism & Integrity:** A valid `.kol` file MUST decode to the exact same bit sequence on Windows x86-64, Linux x86-64, macOS/Linux ARM64, and `wasm32-unknown-unknown`, verified against its embedded `SHA-256` digest.

---

## 2. Hard Invariants Enforced by `KolVM` v0.1

| Threat | Mechanism Enforced in `crates/kol-core` | Test Coverage |
| :--- | :--- | :--- |
| **Arbitrary Code Execution / Memory Corruption** | Pure safe Rust (`#![forbid(unsafe_code)]`, `#![no_std]`), zero syscalls, zero FFI, explicit bounds checks on all register/bytecode/scratchpad accesses. | `test_invalid_opcode_traps`, `test_oob_memory_traps`, `test_truncated_bytecode_traps` |
| **Infinite Loops / Algorithmic DoS** | Every executed instruction decrements a deterministic `fuel: u64` budget (`default_fuel(N) = min(64 * N + 100_000, caller_max_fuel)`). At `fuel == 0`, VM immediately returns `Err(VmError::OutOfFuel)`. | `test_infinite_loop_trapped_by_fuel` |
| **Zip Bombs / Memory Exhaustion** | Caller passes `DecompressLimits { max_output_bytes, max_fuel, max_scratch_words }`. Header `original_size` is rejected *before* allocation if `> max_output_bytes`; `EMIT_*` traps immediately if output exceeds target channel length. | `test_output_bomb_trapped`, `test_header_size_limit_rejected` |
| **Forward/Cyclic Channel Reads** | `READ_CH_*` strictly validates `ch_idx < current_channel_index` and byte bounds; cycles are structurally impossible (DAG guarantee). | `test_future_channel_read_traps` |
| **Floating-Point Cross-Platform Drift** | Zero `f32`/`f64` instructions in `KolVM`. All arithmetic uses wrapping `i64` + `fixed::types::I32F32` + `#![no_std]` `cordic` (`sin`, `cos`, `sqrt`). | `test_cordic_determinism_golden_vectors` |
| **Silent Corruption / Bit-Flip Tampering** | Global 32-byte `SHA-256` checksum over exact reconstructed bytes is checked unconditionally before returning decompressed data. | `test_bitflip_detected_by_sha256` |

---

## 3. Sandbox Failure & Fuzz Log

*(Append every real crash, hang, or AI-generated broken program caught by the sandbox here!)*

| Date | Source | Malicious / Broken Input | Expected Defense | Result |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-09 | Phase 0 Unit Tests + `EXP-000` (`3b830e7`) | Infinite `JMP 0` loop, runaway `EMIT` output bomb, forged 100 GB header DoS, OOB scratchpad load, future-channel read, invalid opcode `0xFF`, 1-bit `SHA-256` corruption | Clean `Err(...)` trap, zero panics, zero OOM | **6/6 PASS** (`evidence/runs/EXP-000_phase0_vm.json`) |
| 2026-12-09 | Phase 4 100k Randomized Fuzzer (`EXP-005`, `45cbb1e`) | 50,000 mutated/truncated/forged `.kol` archives + 50,000 random `KolVM` bytecode blobs (seed `0x20261209CAFEBABE`) | 0 panics, 0 hangs, 0 silent checksum bypasses | **100,000/100,000 PASS in 73.5 ms (1.36M/s)** (`evidence/runs/EXP-005_security_fuzz.json`) |
| 2026-12-09 | Phase 4 Live WebAssembly Browser & Node Sandbox (`45cbb1e`) | Crafted `attack_infinite_loop.kol` & `attack_100gb_header_bomb.kol` executed inside 52.04 KB `kol_wasm.wasm` | Immediate deterministic trap inside browser/Node Wasm | **2/2 TRAPPED** (`Vm(OutOfFuel)` in 1.07–1.40 ms; `OutputLimitExceeded` in 0.09 ms — `wasm_parity_report.json`, `fig5`) |
