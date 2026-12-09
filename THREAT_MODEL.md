# Sandbox Security & Determinism Threat Model (`THREAT_MODEL.md`)

> **Motivation:** Executing code embedded inside untrusted compressed archives has a notorious CVE history—most famously **FORCEDENTRY (`CVE-2021-30860`)**, where attackers chained ~70,000 JBIG2 compression segments to build a Turing-complete virtual CPU inside an image decoder, and **Fifield (WOOT 2019)**'s 10 MB → 281 TB non-recursive zip bomb. Every decompression invariant below is verified by automated adversarial tests in `crates/kol-core`, `web/fuzz_wasm.mjs`, and `tests/test_security_and_edge_cases.py`.

---

## 1. Threat Model

**Adversary Capability:** An attacker crafts an arbitrary malicious `.kol` file (fuzzed headers, 32-bit/64-bit integer-wrap varints, infinite-loop bytecode, runaway output loops, CSV/table memory-amplification bombs, out-of-bounds memory/channel indices, malformed rANS/Zstd streams, header byte smuggling, or 1-bit silent corruption) and feeds it to a victim's zero-AI decompressor.

**Security Goals:**
1. **Zero Arbitrary Code Execution & Zero Panics:** Decoding any untrusted `.kol` archive MUST NEVER execute native machine code, invoke OS syscalls, perform filesystem/network I/O, dereference unchecked pointers, OR panic/trap in release mode on either 64-bit native CPUs or 32-bit WebAssembly (`wasm32`).
2. **Guaranteed Termination (Defeating the Halting Problem):** Every `.kol` archive MUST terminate within strict caller-configurable CPU fuel bounds.
3. **Bounded Memory & Output (Defeating Zip Bombs & Amplification):** Both final output length AND peak cumulative channel/schema memory MUST NEVER exceed explicit caller limits (`max_output_bytes`, `max_total_memory_bytes`, `max_scratch_words`).
4. **Cross-Platform Bit-Exact Determinism & Integrity:** A valid `.kol` file MUST decode to the exact same bit sequence across Windows x86-64, Linux x86-64, macOS ARM64, and `wasm32-unknown-unknown`, verified unconditionally against its embedded `SHA-256` digest.

---

## 2. Hard Invariants Enforced by `KolVM` v0.1 & v0.2

| Threat | Mechanism Enforced in `crates/kol-core` & `crates/kol-wasm` | Verification Coverage |
| :--- | :--- | :--- |
| **Arbitrary Code Execution / Memory Corruption** | Pure safe Rust (`#![forbid(unsafe_code)]`, `#![no_std]` in `kol-core`; `#![deny(unsafe_code)]` with zero `unsafe {}` blocks/impls and safe `thread_local! { RefCell }` in `kol-wasm`), zero syscalls, zero C FFI. | `test_oob_memory_and_invalid_opcode_trap`, CI across Ubuntu/macOS/Windows |
| **32-bit & 64-bit Slice/Offset Overflow DoS (`BUG-SEC-01/02/03`)** | Every archive/table/framed/rANS slice advance uses checked `take_slice` (`pos.checked_add(len)` + `.get(pos..end)`). Every `EMIT_*` and `READ_CH_*` uses `checked_mul`/`checked_add` + `.get(off..end)`. | `test_sec_01_02_unchecked_varint_slice_overflow_rejected`, `test_sec_03_read_ch_i32le_offset_overflow_rejected`, `web/fuzz_wasm.mjs` |
| **Infinite Loops / Algorithmic DoS** | Every executed instruction decrements a deterministic `fuel: u64` budget (`default_fuel(N) = min(64 * N + 100_000, caller_max_fuel)`). At `fuel == 0`, VM immediately returns `Err(VmError::OutOfFuel)`. | `test_infinite_loop_trapped_by_fuel`, `attack_infinite_loop.kol` |
| **Zip Bombs & CSV/Table Memory Amplification** | `DecompressLimits { max_output_bytes (default 256 MiB), max_total_memory_bytes (default 2*N + 4 MiB), max_fuel_per_channel, max_scratch_words }`. Tight per-row lower bounds (`2*M` bytes/row for CSV, `M` bytes/row for GeneralTable) + exact channel length validation + bounded `ruzstd` decompression + capped initial VM buffer allocation (`min(N, 64 KiB)`). | `test_header_size_limit_rejected_before_allocation`, `test_csv_memory_amplification_and_header_smuggling_rejected`, `test_output_bomb_trapped` |
| **Unverified Header Byte Smuggling** | Header bytes `48..52` (`lift_param`) MUST equal `M * 4` for `FixedStride` and MUST be `0` for all other modes/lifts; unused flag bits MUST be `0`; trailing bytes MUST be rejected. | `test_csv_memory_amplification_and_header_smuggling_rejected` |
| **Forward/Cyclic Channel Reads** | `READ_CH_*` strictly validates `ch_idx < current_channel_index` and byte bounds; cycles are structurally impossible (DAG guarantee). | `test_future_channel_read_traps` |
| **Floating-Point Cross-Platform Drift** | Zero `f32`/`f64` instructions in `KolVM`. All arithmetic uses pure self-contained integer Rust (`i64`/`i128` wrapping/saturating, 32-step CORDIC in v1, 96-bit `Q64` reduction + LUT-Taylor/Horner in v2, `isqrt` on `u128`). | `test_cordic_and_fx_determinism_golden_vectors`, `test_v2_opcodes_...`, `web/verify_wasm_parity.mjs` |
| **Silent Corruption / Bit-Flip Tampering** | Global 32-byte `SHA-256` checksum over exact reconstructed bytes is checked unconditionally before returning decompressed data. | `test_bitflip_detected_by_sha256` |

---

## 3. Sandbox Failure, Red-Team Disclosure & Fuzz Log

*(Every real bug found during internal red-team audits and every fuzzing campaign is recorded transparently below.)*

| Date | Source | Malicious / Broken Input | Expected Defense | Result |
| :--- | :--- | :--- | :--- | :--- |
| 2026-12-09 | Phase 0 Unit Tests (`EXP-000`, `3b830e7`) | Infinite `JMP 0` loop, runaway `EMIT`, 100 GB header bomb, OOB scratchpad, future-channel read, invalid opcode `0xFF`, 1-bit `SHA-256` corruption | Clean `Err(...)` trap, zero panics | **6/6 PASS** (`evidence/runs/EXP-000_phase0_vm.json`) |
| 2026-12-09 | Phase 4 100k Fuzzer (`EXP-005`, `45cbb1e`) | 50k mutated `.kol` v1 archives + 50k random bytecodes | 0 panics, 0 bypasses | **100,000/100,000 PASS** (note: single-seed corpus missed 3 boundary-varint wraps found below!) |
| 2026-12-09 | **Red-Team Audit (`EXP-006`, `failed.md`)** | Crafted boundary varints `u64::MAX - 10` (`BUG-SEC-01`), `0xFFFF_FFF0` on Wasm32 (`BUG-SEC-02`), `READ_CH_I32LE` index `0x3FFF_FFFF` on Wasm32 (`BUG-SEC-03`), 4×–5× CSV RAM amplification, unverified `lift_param` smuggling | Clean `Err(...)` without panic/trap | **FOUND & FIXED in v0.2:** Replaced all unchecked `pos + len` / `off + 4` with checked `take_slice` / `checked_add`, added `max_total_memory_bytes` & tight CSV/table row bounds, removed `unsafe impl Sync` from `kol-wasm` |
| 2026-12-09 | **v0.2 200k Multi-Seed Fuzzer (`EXP-005b`)** | 100k mutated `.kol` v1/v2 archives (11 seeds covering `ExactZero`, `SparseRle`, `rANS`, `FixedStride`, `CsvSchema`, `GeneralTable` RLE, `FramedBinary` BE/float/12-bit 212, `ZstdFallback`, `ChunkedStream`, boundary LEB128 varints) + 100k random VM bytecodes with live `prior_channels` | 0 panics, 0 hangs, 0 silent checksum bypasses | **200,000/200,000 PASS in 845.2 ms (236,620/s)** (`evidence/runs/EXP-005b_security_fuzz_v2.json`) |
| 2026-12-09 | **v0.2 32-Bit Wasm Security Suite (`web/fuzz_wasm.mjs` + `verify_wasm_parity.mjs`)** | All 5 crafted attack PoCs (`attack_infinite_loop`, `attack_100gb_header_bomb`, `attack_overflow_64`, `attack_overflow_wasm32`, `attack_readch_wasm32`) + 10,000 boundary-mutated `.kol` inputs executed inside `wasm32` (`C_minimal = 81,517 B` & `C_full = 145,090 B`) | Clean error return (`rc = -1`), 0 Wasm traps | **5/5 PoCs TRAPPED + 10,000/10,000 Wasm32 inputs: 0 traps** (`evidence/runs/wasm_parity_report.json`) |
