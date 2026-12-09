/**
 * Cross-Platform Bit-Exact Determinism Verifier (Windows x86-64 Native vs. WebAssembly `wasm32`).
 *
 * Tests BOTH:
 *   1. `web/kol_wasm.wasm`      (`C_wasm_minimal`, pure `#![no_std]` zero-Zstd!)
 *   2. `web/kol_wasm_full.wasm` (`C_wasm_full`, pure `#![no_std]` + `ruzstd` ADR-004!)
 * Verifies 100% SHA-256 parity against native x86-64 ground truth, real bytecode disassembly exports,
 * AND proves both Wasm builds cleanly trap all 5 adversarial security attack PoCs!
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wasmMinPath = path.join(__dirname, "kol_wasm.wasm");
const wasmFullPath = path.join(__dirname, "kol_wasm_full.wasm");
const samplesDir = path.join(__dirname, "samples");
const manifestPath = path.join(samplesDir, "manifest.json");

const wasmMinBytes = fs.readFileSync(wasmMinPath);
const wasmFullBytes = fs.existsSync(wasmFullPath) ? fs.readFileSync(wasmFullPath) : null;

async function instantiateWasm(bytes) {
  const { instance } = await WebAssembly.instantiate(bytes, {});
  return instance.exports;
}

function runWasmDecompress(exports, archiveBytes, maxOut = 256 * 1024 * 1024) {
  const inPtr = exports.kol_prepare_input(archiveBytes.length);
  new Uint8Array(exports.memory.buffer, inPtr, archiveBytes.length).set(archiveBytes);

  const t0 = performance.now();
  const rc = exports.kol_decompress(maxOut);
  const dtMs = performance.now() - t0;

  const metaPtr = exports.kol_meta_ptr();
  const metaLen = exports.kol_meta_len();
  const metaText = new TextDecoder().decode(new Uint8Array(exports.memory.buffer, metaPtr, metaLen));
  const meta = JSON.parse(metaText);

  let disasm = [];
  if (exports.kol_disasm_ptr && exports.kol_disasm_len) {
    const dLen = exports.kol_disasm_len();
    if (dLen > 0) {
      disasm = JSON.parse(new TextDecoder().decode(new Uint8Array(exports.memory.buffer, exports.kol_disasm_ptr(), dLen)));
    }
  }

  let output = null;
  if (rc === 0) {
    const outPtr = exports.kol_out_ptr();
    const outLen = exports.kol_out_len();
    output = Buffer.from(new Uint8Array(exports.memory.buffer, outPtr, outLen));
  }
  return { rc, dtMs, meta, disasm, output };
}

const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
let allPassed = true;
const parityResults = [];

const exMin = await instantiateWasm(wasmMinBytes);
const exFull = wasmFullBytes ? await instantiateWasm(wasmFullBytes) : null;

console.log(
  `=== Cross-Platform Determinism Check: Native x86-64 vs. Wasm32 ` +
  `(C_minimal=${wasmMinBytes.length.toLocaleString()} B | C_full=${wasmFullBytes ? wasmFullBytes.length.toLocaleString() : "n/a"} B) ===`
);

for (const entry of manifest) {
  const kolBytes = fs.readFileSync(path.join(samplesDir, entry.kol_file));

  if (entry.is_attack) {
    const resMin = runWasmDecompress(exMin, kolBytes);
    const trappedMin = resMin.rc !== 0 && resMin.meta.ok === false;
    let trappedFull = true;
    if (exFull) {
      const resFull = runWasmDecompress(exFull, kolBytes);
      trappedFull = resFull.rc !== 0 && resFull.meta.ok === false;
    }
    const trapped = trappedMin && trappedFull;
    console.log(`  [ATTACK ${trapped ? "TRAPPED" : "FAILED "}] ${entry.kol_file.padEnd(36)} -> ${resMin.meta.error} (${resMin.dtMs.toFixed(2)} ms)`);
    if (!trapped) allPassed = false;
    parityResults.push({
      file: entry.kol_file,
      type: "adversarial_trap",
      trapped,
      error: resMin.meta.error,
      wasm_ms: Number(resMin.dtMs.toFixed(3)),
    });
    continue;
  }

  const useFullOnly = Boolean(entry.requires_zstd);
  const targetEx = useFullOnly ? exFull : exMin;
  if (!targetEx) {
    console.log(`  [SKIP] ${entry.kol_file} requires kol_wasm_full.wasm`);
    continue;
  }

  const res = runWasmDecompress(targetEx, kolBytes);
  const nodeSha = res.output ? crypto.createHash("sha256").update(res.output).digest("hex") : "";
  let exactParity =
    res.rc === 0 &&
    res.meta.ok === true &&
    nodeSha === entry.expected_sha256 &&
    res.meta.sha256 === entry.expected_sha256;

  // Also cross-verify non-zstd archives in C_full!
  if (!useFullOnly && exFull) {
    const res2 = runWasmDecompress(exFull, kolBytes);
    const sha2 = res2.output ? crypto.createHash("sha256").update(res2.output).digest("hex") : "";
    if (res2.rc !== 0 || sha2 !== entry.expected_sha256) exactParity = false;
  }

  const hasDisasm = res.meta.mode !== "PROGRAM_RESIDUAL" || (res.disasm.length === res.meta.num_channels && res.disasm[0].includes(": "));
  if (!hasDisasm) exactParity = false;

  const mbps = (entry.raw_bytes / (1024 * 1024)) / Math.max(res.dtMs / 1000, 1e-9);
  const eng = useFullOnly ? "C_full" : "C_min ";
  console.log(
    `  [${exactParity ? "EXACT MATCH" : "MISMATCH   "}] [${eng}] ${entry.kol_file.padEnd(36)} | ` +
    `${entry.raw_bytes.toString().padStart(7)} B -> ${kolBytes.length.toString().padStart(6)} B | ` +
    `Wasm ${res.dtMs.toFixed(2).padStart(6)} ms (${mbps.toFixed(1).padStart(5)} MB/s) | disasm_ch=${res.disasm.length} | sha256=${nodeSha.slice(0, 12)}...`
  );
  if (!exactParity) allPassed = false;
  parityResults.push({
    file: entry.kol_file,
    engine: useFullOnly ? "C_wasm_full" : "C_wasm_minimal",
    type: "bit_exact_parity",
    raw_bytes: entry.raw_bytes,
    archive_bytes: kolBytes.length,
    native_x86_sha256: entry.expected_sha256,
    wasm32_sha256: nodeSha,
    bit_exact_match: exactParity,
    disasm_channels: res.disasm.length,
    wasm_ms: Number(res.dtMs.toFixed(3)),
    wasm_mb_s: Number(mbps.toFixed(2)),
    total_fuel: res.meta.total_fuel,
  });
}

const outPath = path.join(__dirname, "..", "evidence", "runs", "wasm_parity_report.json");
fs.writeFileSync(
  outPath,
  JSON.stringify(
    {
      wasm_minimal_bytes: wasmMinBytes.length,
      wasm_minimal_kib: Number((wasmMinBytes.length / 1024).toFixed(2)),
      wasm_full_bytes: wasmFullBytes ? wasmFullBytes.length : null,
      wasm_full_kib: wasmFullBytes ? Number((wasmFullBytes.length / 1024).toFixed(2)) : null,
      wasm_binary_bytes: wasmMinBytes.length,
      wasm_binary_kb: Number((wasmMinBytes.length / 1024).toFixed(2)),
      node_version: process.version,
      all_passed: allPassed,
      results: parityResults,
    },
    null,
    2
  )
);
console.log(`\nWrote Wasm parity report to ${outPath} | ALL_PASSED=${allPassed}`);
if (!allPassed) process.exit(1);
