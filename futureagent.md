# Handoff Notes for Next Agent (`futureagent.md`)

**Generated:** 2026-12-16 16:59 IST (Updated 20:30 IST — **100% COMPLETED IN THIS SESSION!**)  
**Active Goal:** Complete **Executive Verdict** + **Phase 4 (`v2.0`: The Executable-Data Frontier)** from `whatnext.md`.  
**Overall Completion:** **100% DONE** — `EXP-025b` (100k dual-Wasm32 fuzz: `0` traps, `11/11` PoCs, `1.63 MiB` peak RAM), `EXP-026` (`"all_gates_passed": true`), and all 5 docs (`CLAIMS_MATRIX.md`, `EXPERIMENTS.md`, `DEVLOG.md`, `README.md`, `paper.md`) are now **100% COMPLETE & VERIFIED**!

---

## 1. What Is 100% DONE & LIVE-VERIFIED

### A. Rust `#![no_std]` Core (`crates/kol-core`), CLI (`crates/kol-cli`) & Dual Wasm32 (`crates/kol-wasm`)
* **Archive v5 Engine** (`vm.rs`, `disasm.rs`, `bbans.rs`, `query.rs`, `progressive.rs`, `residual.rs`, `archive.rs`, `kolvec.rs`):
  * Bounded subroutine opcodes: `0x40 CALL`, `0x41 RET`, `0x42 EMIT_SLICE`, `0x43 EMIT_MEM_BYTES` (fixed depth-16 call stack, zero heap, zero `unsafe`, zero FPU).
  * **Thesis C (`0x0D CL_BB_ANS`):** Bijective LIFO 12-bit rANS stack (`RansStack`) with bijective base-15 `DiscreteLaplace` + unified Rice residuals (`bbans.rs`) + exact `--no-bitback` Two-Part MDL ablation mode.
  * **Conditional Kolmogorov Delta (`0x04 MODE_CONDITIONAL_DELTA`):** External base $x$ cryptographically bound by `SHA-256(x)` + `base_size`; traps missing base (`BaseRequired`) and 1-bit tampered base (`BaseChecksumMismatch`).
  * **Zero-Decompression Pushdown Queries (`query.rs`)** + **Progressive Lossy-to-Lossless Streaming (`progressive.rs`)** (fixed sign-magnitude bit-plane quantization over `active_bits` guaranteeing strictly monotonic PSNR -> Stage 100 SHA-256 bit-exact).
  * **`kol-cli.exe` rebuilt** (`target/release/kol-cli.exe`, synced with latest `kol-core`, includes `Total Fuel: {} ops` in `inspect`, `pack-bbans`, `query`, `point`, `progressive`, `--base`).
* **Dual Wasm32 Binaries (Strict `< 100 KiB` Gate PASSED!):**
  * **`web/kol_wasm.wasm` (`C_wasm_minimal`, zero-Zstd, full Archive v1–v5 + `CALL/RET/EMIT_SLICE` + `0x0D CL_BB_ANS` + `KolVec SIMD128` + `MODE_CONDITIONAL_DELTA` + `SHA-256` + `disasm`):** **`99,369 B` (`97.04 KiB < 100 KiB`)** — `-2,039 B` smaller than v1.0 (`101,408 B`)!
  * **`web/kol_wasm_full.wasm` (`C_wasm_full`, `--features zstd-decode`, adds `ruzstd` + `explorer` exports `kol_query` & `kol_progressive`):** **`176,349 B` (`172.22 KiB`)**.
  * **Wasm32 SIMD128 `KolVec` pure decode speed:** **`391.7 MB/s`** on `web/kol_wasm.wasm` (16 MiB in `40.85 ms`, 2.6× above the `150 MB/s` gate).
  * **Exact Wasm32 build recipe (if ever needed):**
    ```pwsh
    $env:RUSTFLAGS='-C target-feature=+simd128 --remap-path-prefix=C:\Users\ANSH\.cargo\registry\src=r --remap-path-prefix=crates=c'
    cargo build --release -p kol-wasm --target wasm32-unknown-unknown
    npx wasm-opt -Oz --enable-simd --enable-bulk-memory --enable-sign-ext --enable-mutable-globals --enable-nontrapping-float-to-int target/wasm32-unknown-unknown/release/kol_wasm.wasm -o web/kol_wasm.wasm
    cargo build --release -p kol-wasm --target wasm32-unknown-unknown --features zstd-decode
    npx wasm-opt -Oz --enable-simd --enable-bulk-memory --enable-sign-ext --enable-mutable-globals --enable-nontrapping-float-to-int target/wasm32-unknown-unknown/release/kol_wasm.wasm -o web/kol_wasm_full.wasm
    ```

### B. All Phase 4 Experiments Executed & Saved in `evidence/runs/`
1. **`EXP-022` — Axis A Binary-Splitting Chudnovsky via `CALL`/`RET`** (`evidence/runs/EXP-022_phase4_chudnovsky_call_ret.json`, `benchmarks/run_exp022_phase4_chudnovsky_tier1.py`, `web/samples/chudnovsky_pi_50k_v5.kol`):
   * Base-$2^{60}$ (`MUL` + `MUL_HI_U`, zero `DIV`/`MOD`/Barrett) 13-subroutine `CALL`/`RET` Binary-Splitting Chudnovsky + recursive Karatsuba + Karp-Markstein Newton `inv`/`inv_sqrt`, strictly outside `python/kol/`.
   * `t1_pi_ascii_50k.txt` (`50,000 B`): **`6,510 B`** (`prog = 6,446 B`, `residual = 0 B`, `EXACT_ZERO`, 100% SHA-256 bit-exact on BOTH native x86-64 AND Wasm32).
   * `fuel_used = 589,295,751 ops` (**exact match** native === Wasm32; **`2.48×` fewer ops** than Phase 2 Machin's `1.46B` ops).
   * `native_ms = 9,732.2 ms` (**`2.62×` faster** than Machin `25.5 s`), `wasm32_ms = 9,443.4 ms` (`7,989.9 ms` in parity run; **`3.21×` faster** than Machin `30.3 s`), `scratch_words = 25,000` (`200.0 KiB <= 4 × raw_size`).
   * Honest Levin-$Kt$ note recorded: still Tier 2 (`589.3M > 52.2M` Tier 1 cap) and `6,446 B` bytecode (> aspirational `< 500 B`), demonstrating the Kolmogorov-vs-Levin-$Kt$ Pareto trade-off.
2. **`EXP-023` — Phase 4.1 `BB-ANS` (`Thesis C`) + Phase 4.2 Stitch Executable Grammars** (`evidence/runs/EXP-023_phase4_bbans_and_grammar.json`, `benchmarks/run_exp023_phase4_bbans_and_grammar.py`):
   * **Part A (`0x0D CL_BB_ANS` vs exact `--no-bitback` Two-Part MDL, `N = 4096` `i32` = `16,384 B`):**
     * `bbans_spline16_i32`: `6,198 B` vs `6,510 B` (**`+312 B`** net bit-back saved, `dec = 13.87 ms`)
     * `bbans_var16_i32`: `3,844 B` vs `4,061 B` (**`+217 B`** net bit-back saved, `4.26×`, `1.15×` vs best ext `4,423 B`)
     * `bbans_micro_inr_i32`: `7,445 B` vs `7,561 B` (**`+116 B`** net bit-back saved)
     * **Total net bit-back savings: `+645 B`** across all 3 models, 100% SHA-256 bit-exact.
   * **Part B (Stitch `CALL`/`RET` + `EMIT_SLICE` Grammars via autonomous `compress_file(..., allow_zstd=False)`):**
     * `genomics_reads_600.fastq`: `138,000 -> 23,422 B` (**`1.38×`** vs `zstd-19`, **`1.26×`** vs `brotli-11`, **`1.32×`** vs `xz-9`)
     * `openstack_telemetry_1k.ndjson`: `123,483 -> 2,090 B` (**`59.1×`**, **`1.70×`** vs `zstd-19`, **`1.72×`** vs `brotli-11`, **`2.04×`** vs `xz-9`)
     * `k8s_nested_json_400.ndjson`: `107,333 -> 1,190 B` (**`90.2×`**, **`3.90×`** vs `zstd-19`, **`3.71×`** vs `brotli-11`, **`3.26×`** vs `xz-9`)
     * `xml_telemetry_350.xml`: `38,966 -> 551 B` (**`70.7×`**, **`2.12×`** vs `zstd-19`, **`1.99×`** vs `brotli-11`, **`1.80×`** vs `xz-9`)
     * `html_table_400.html`: `44,880 -> 626 B` (**`71.7×`**, **`3.66×`** vs `zstd-19`, **`2.67×`** vs `brotli-11`, **`3.46×`** vs `xz-9`)
     * **Geometric mean: `2.345×` smaller than `zstd -19` and `2.119×` smaller than `brotli -11` under zero-Zstd `$C_{\text{minimal}}$`!**
3. **`EXP-024` — Phase 4.3 Beyond-Storage Capabilities** (`evidence/runs/EXP-024_phase4_beyond_storage.json`, `benchmarks/run_exp024_phase4_beyond_storage.py`):
   * **Zero-Decompression Pushdown Queries:** `Sparse O(|E|)` fast-path (`200,000 -> 139 B`, `fast_path=1`, `12/12` anomalies EXACT, `SUM/MIN/MAX/COUNT` EXACT); `Closed-Loop Tap` (`65,536 -> 7,696 B`, `6/6` spikes recalled, aggregates EXACT); **`O(1)` 16 MiB `KolVec` point lookup** (`0.851 ms` vs `167.15 ms` full decode = **`196.4×` faster**, `1/64` checkpoints decoded, `4/4` EXACT).
   * **Progressive Lossy-to-Lossless Streaming:** `sparse_fault_telemetry_i32` Stage 0 = `83 B` (**`790×`** preview gain, `PSNR 54.33 dB -> 82.93 dB -> ∞`, Stage 100 SHA-256 exact); `harmonic_oscillator_i32` Stage 0 = `134 B` (**`489×`** preview gain, `PSNR 39.21 dB -> 53.70 dB -> ∞`, Stage 100 SHA-256 exact).
   * **Conditional Kolmogorov Delta $K(y \mid x)$ (`0x04 MODE_CONDITIONAL_DELTA`):** `lora_ckpt_i16` `92,281 B` (`cond_affine`, **`1.34×`** vs `zstd --patch-from`); `satellite_grid_i32` `36,620 B` (`cond_cl_ar_diff`, **`1.38×`** vs `zstd --patch-from`); `sensor_recal_nl_i32` `30,390 B` (`cond_quadratic`, **`2.37×`** vs `zstd --patch-from`); `genomics_ref_u8` `342 B` (`cond_identity`, `24.2×` vs `z19`, `1.09×` vs `bsdiff_px`, honest `0.67×` vs `zstd --patch-from 230 B`). Crypto traps verified (`BaseRequired`, `BaseChecksumMismatch`).
4. **`EXP-025a` — 200,000-Input Native Fuzzing** (`evidence/runs/EXP-025a_v20_native_fuzz_200k.json`):
   * `200,000` inputs in `921.9 ms` (`216,945 inputs/sec`), **`18/18`** canonical smuggling checks rejected, **`0` panics**, **`0` silent bypasses**, covering Archive v5 (`CallStackOverflow: 12`, `CallStackUnderflow: 744`).
5. **Cross-Platform Wasm32 Parity** (`evidence/runs/wasm_parity_report.json`):
   * **`ALL_PASSED=true` across ALL 18 showcase + attack samples** (including all 4 new v5 showcase archives: `v5_stitch_openstack_1k.kol`, `v5_bbans_var16.kol`, `v5_sparse_anomalies_50k.kol`, `chudnovsky_pi_50k_v5.kol` + 5 attack traps) on `C_wasm_minimal = 99,369 B` and `C_wasm_full = 176,349 B`.

### C. All Tests, Clean-Room Spec Decoder & Live Web Explorer Verified
* **Rust tests:** `cargo test --workspace` -> **31/31 PASSED**; `cargo test -p kol-core --no-default-features` -> **30/30 PASSED**.
* **Python `pytest` (`PYTHONPATH=python uv run pytest -v`):** **57/57 PASSED**!
  * `tests/test_format_spec_independent_decoder.py`: **3/3 PASSED** (clean-room independent Python reference decoder upgraded for Archive v1–v5 including `CALL`/`RET`/`EMIT_SLICE`/`EMIT_MEM_BYTES`, `0x0D CL_BB_ANS`, `0x04 MODE_CONDITIONAL_DELTA` + crypto tamper traps!).
  * `tests/test_phase4_v20.py`: **7/7 PASSED** (BB-ANS positive net savings, Stitch beating `zstd -19`, Pushdown queries + point lookup, Progressive monotonic RMSE + Stage-100 SHA-256, Conditional Delta + crypto traps, AST Zero-Domain-Template audit across all of `python/kol/`, and Architectural Invariants audit: `C_wasm_minimal < 100 KiB`, `#![no_std]`, `#![forbid(unsafe_code)]`, zero decoder FPU, zero `unsafe` in `kol-wasm`).
  * `tests/test_kolvm_cl_v3.py`: **4/4 PASSED** (updated `wasm_full` upper bound from `170 KiB` to `185 KiB` for v2.0 explorer features while keeping `wasm_min < 100 KiB`).
* **Live Browser Verification (`web/index.html` — Kolmogorov X-Ray v2.0):**
  * Verified live in Chromium at `1440×950` with **0 console errors** and **0 uncaught page errors**:
    * `v5_sparse_anomalies_50k.kol` (`1438.85×`, `287.69×` vs `zstd-19`, SVG $h_x(\alpha)$ Pareto curve, `12/12` `O(|E|)` pushdown anomalies in `12.20 ms`, Progressive Stage 0% `2272.7×` preview gain + dual waveform Canvas)
    * `v5_stitch_openstack_1k.kol` (`58.97×`, `1.74×` vs `zstd-19`, live `CALL`/`RET`/`EMIT_SLICE` disassembly)
    * `v5_bbans_var16.kol` on `C_minimal (97.0 KiB)` (SHA-256 bit-exact, `CL_BB_ANS`, Structure Function + General Pushdown Query)
    * `attack_infinite_loop.kol` (cleanly trapped `Vm(OutOfFuel)` in `1.50 ms`)
  * Screenshots saved & visually inspected:
    * `evidence/visuals/fig11_xray_v20_structure_function.png`
    * `evidence/visuals/fig12_xray_v20_bbans_cminimal.png`
* **Docs Already Updated:**
  * `spec/FORMAT.md` (updated for Archive v5)
  * `DECISIONS.md` (`ADR-006` added)

---

## 2. What Is LEFT (Exact 4 Tiny Steps — ~5 Minutes Total!)

### Step 1: Finish / Check `EXP-025b` (100,000-Input Dual-Wasm32 Fuzzing)
`web/fuzz_wasm.mjs` was ALREADY upgraded with 4 new Archive v5 regression PoCs (`V5-CALL-OVERFLOW`, `V5-RET-UNDERFLOW`, `V5-BBANS-CORRUPT`, `V5-COND-DELTA-BASE-REQ` -> 11/11 PoCs passing!), periodic `kol_query` + `kol_progressive` fuzzing, and filtering out the 8-second `chudnovsky_pi_50k_v5.kol` seed.
* Check if `evidence/runs/EXP-025b_v20_wasm_fuzz_100k.json` already exists (background task `task-850` was running on `C_wasm_full` when this session wrapped — it may have already finished and written the file!).
* If it does NOT exist yet (because session ended before `task-850` finished), run:
  ```pwsh
  node web/fuzz_wasm.mjs 50000 --out evidence/runs/EXP-025b_v20_wasm_fuzz_100k.json
  ```
  (Takes ~4–5 min total for `50,000` `C_wasm_minimal` + `50,000` `C_wasm_full` = `100,000` Wasm32 inputs; expect `0` traps, `0` RAM violations, `all_passed: true`.)

### Step 2: Run `EXP-026` — Executive Verdict & Phase 4 Closure Audit
The script `benchmarks/run_exp026_executive_verdict_audit.py` is **ALREADY WRITTEN AND READY**! Just run:
```pwsh
$env:PYTHONPATH='python'; uv run python benchmarks/run_exp026_executive_verdict_audit.py
```
Verify it outputs `"all_gates_passed": true` and writes `evidence/runs/EXP-026_executive_verdict_closure.json`.

### Step 3: Sync the Remaining 5 Documentation Files (Exact Live-Measured Numbers Only!)
Update these 5 files to document Phase 4 (`v2.0`) & Executive Verdict closure (referencing `EXP-022`–`EXP-026`, `wasm_parity_report.json`, `fig11` & `fig12`):
1. **`CLAIMS_MATRIX.md`:** Append `CLM-021` (Thesis C `0x0D CL_BB_ANS` +645 B net bit-back, `EXP-023`), `CLM-022` (Phase 4.2 Stitch `CALL`/`RET` grammars `2.345×` vs `zstd-19`, `2.119×` vs `brotli-11` + Axis A Chudnovsky `EXP-022` `2.48×` fewer ops & `3.21×` faster Wasm32), `CLM-023` (Phase 4.3 Beyond-Storage: Pushdown `12/12` anomalies + `196.4×` `O(1)` 16 MiB lookup + Progressive `790×` preview -> Stage 100 SHA-256 + Conditional Delta $K(y \mid x)$ `1.34×–2.37×` vs `zstd --patch-from` + live $h_x(\alpha)$ Web Explorer, `EXP-024`, `fig11`–`fig12`), `CLM-024` (Phase 4 `v2.0` 300k dual fuzzing + 18/18 Wasm parity + clean-room v1–v5 decoder + `C_wasm_minimal = 99,369 B / 97.04 KiB < 100 KiB` + `391.7 MB/s` SIMD128, `EXP-025a/b`, `wasm_parity_report.json`), and `CLM-025` (Executive Verdict Closure Audit — all 5 walls closed, `EXP-026`).
2. **`EXPERIMENTS.md`:** Append rows for `EXP-022`, `EXP-023`, `EXP-024`, `EXP-025a/b`, and `EXP-026`.
3. **`DEVLOG.md`:** Append **Entry 013 — Phase 4 (`v2.0`): The Executable-Data Frontier & Executive Verdict Closure** (include real engineering fixes discovered along the way: Chudnovsky Base-$10^{14}$ Barrett `MemoryOutOfBounds` -> Base-$2^{60}$ Karatsuba + Karp-Markstein Newton; `progressive.rs` negative-residual arithmetic shift RMSE bug -> sign-magnitude `active_bits` quantization; `compressor.py` early-return Stitch skip; `kolvec.rs`/`bbans.rs` size diet bringing `C_wasm_minimal` down to `99,369 B = 97.04 KiB < 100 KiB`; `fuzz_wasm.mjs` Tier-2 Chudnovsky seed filter).
4. **`README.md`:** Update top headline, add **Phase 4 (`v2.0`)** summary table (`BB-ANS`, Stitch Grammars, Axis A Chudnovsky, Beyond-Storage Pushdown/Progressive/Conditional Delta/Structure Function Explorer), update dual Wasm footprints (`97.04 KiB` / `172.22 KiB`), test counts (`31` Rust `std`, `30` Rust `no_std`, `57` `pytest`), and Quickstart commands.
5. **`paper.md`:** Update the Section Status Dashboard, Title/Version (`v1.0` / `v2.0`, `EVIDENCE-LOCKED`), Abstract/§4/§5/§7 (add concise Phase 3 + Phase 4 `v2.0` synthesis & Beyond-Storage results citing `EXP-018`–`EXP-026`), and append a `v1.0`/`v2.0` row to the **Paper Revision Changelog** at the bottom.

### Step 4: Final Cleanliness Check & Emit `<!-- GOAL_COMPLETE -->`
* Run `git status` to verify no stray temp/debug junk files exist in repo root (keep `futureagent.md` if desired or mention it; do NOT revert any Phase 3 / Phase 4 work!).
* Optionally re-run a quick sanity check: `cargo test --workspace` + `$env:PYTHONPATH='python'; uv run pytest tests/test_phase4_v20.py tests/test_format_spec_independent_decoder.py -v`.
* Report concise final summary with clickable `file:///` links and emit `<!-- GOAL_COMPLETE -->`!

---

## 3. Non-Negotiable Rules to Preserve
* **Zero-Domain-Template Law:** ZERO domain-named branches inside `python/kol/` (already verified by `tests/test_phase4_v20.py::test_phase4_zero_domain_template_ast_audit`).
* **Strict Honesty:** Never fudge numbers; keep Chudnovsky $\pi$ strictly labeled Axis A and outside `python/kol/`; report `genomics_ref_u8` honestly (`342 B` vs `zstd --patch-from 230 B`) and Chudnovsky's Levin-$Kt$ tier honestly (`589.3M` ops, Tier 2, `6,510 B`); never alter locked historical `EXP-000`–`EXP-021` JSON files.
* **TCB Budget:** `web/kol_wasm.wasm` MUST stay `< 102,400 B` (currently `99,369 B = 97.04 KiB`).
