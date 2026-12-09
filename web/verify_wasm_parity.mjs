/**
 * Cross-Platform Bit-Exact Determinism Verifier (Windows x86-64 Native vs. WebAssembly `wasm32`).
 *
 * Loads our pure `#![no_std]` `web/kol_wasm.wasm` inside Node.js, decompresses every `.kol`
 * archive in `web/samples/manifest.json` (CORDIC waves, 4-ch/5-ch causal IoT, CSV-lifted telemetry,
 * LCG PRNG, negative controls), verifies 100% identical SHA-256 against native x86-64 ground truth,
 * AND proves the Wasm sandbox traps malicious infinite-loop and 100GB forged-header zip bombs!
 */

import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = path.join(__dirname, "kol_wasm.wasm");
const samplesDir = path.join(__dirname, "samples");
const manifestPath = path.join(samplesDir, "manifest.json");

const wasmBytes = fs.readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const exports = instance.exports;

function runWasmDecompress(archiveBytes, maxOut = 64 * 1024 * 1024) {
  const inPtr = exports.kol_prepare_input(archiveBytes.length);
  new Uint8Array(exports.memory.buffer, inPtr, archiveBytes.length).set(archiveBytes);

  const t0 = performance.now();
  const rc = exports.kol_decompress(maxOut);
  const dtMs = performance.now() - t0;

  const metaPtr = exports.kol_meta_ptr();
  const metaLen = exports.kol_meta_len();
  const metaText = new TextDecoder().decode(new Uint8Array(exports.memory.buffer, metaPtr, metaLen));
  const meta = JSON.parse(metaText);

  let output = null;
  if (rc === 0) {
    const outPtr = exports.kol_out_ptr();
    const outLen = exports.kol_out_len();
    output = Buffer.from(new Uint8Array(exports.memory.buffer, outPtr, outLen));
  }
  return { rc, dtMs, meta, output };
}

const manifest = JSON.parse(fs.readFileSync(manifestPath, "utf8"));
const parityResults = [];
let allPassed = true;

console.log(`=== Cross-Platform Determinism Check: Native x86-64 vs. WebAssembly (${wasmBytes.length.toLocaleString()} B .wasm) ===`);
for (const entry of manifest) {
  const kolBytes = fs.readFileSync(path.join(samplesDir, entry.kol_file));
  if (entry.is_attack) {
    const res = runWasmDecompress(kolBytes);
    const trapped = res.rc !== 0 && res.meta.ok === false;
    console.log(`  [ATTACK ${trapped ? "TRAPPED" : "FAILED"}] ${entry.kol_file} -> ${res.meta.error} (${res.dtMs.toFixed(2)} ms)`);
    if (!trapped) allPassed = false;
    parityResults.push({
      file: entry.kol_file,
      type: "adversarial_trap",
      trapped,
      error: res.meta.error,
      wasm_ms: Number(res.dtMs.toFixed(3)),
    });
    continue;
  }

  const res = runWasmDecompress(kolBytes);
  const nodeSha = res.output ? crypto.createHash("sha256").update(res.output).digest("hex") : "";
  const exactParity = res.rc === 0 && res.meta.ok === true && nodeSha === entry.expected_sha256 && res.meta.sha256 === entry.expected_sha256;
  const mbps = (entry.raw_bytes / (1024 * 1024)) / Math.max(res.dtMs / 1000, 1e-9);
  console.log(
    `  [${exactParity ? "EXACT MATCH" : "MISMATCH   "}] ${entry.kol_file.padEnd(38)} | ` +
    `${entry.raw_bytes.toString().padStart(7)} B -> ${kolBytes.length.toString().padStart(6)} B | ` +
    `Wasm ${res.dtMs.toFixed(2).padStart(6)} ms (${mbps.toFixed(1).padStart(5)} MB/s) | sha256=${nodeSha.slice(0, 12)}...`
  );
  if (!exactParity) allPassed = false;
  parityResults.push({
    file: entry.kol_file,
    type: "bit_exact_parity",
    raw_bytes: entry.raw_bytes,
    archive_bytes: kolBytes.length,
    native_x86_sha256: entry.expected_sha256,
    wasm32_sha256: nodeSha,
    bit_exact_match: exactParity,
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
      wasm_binary_bytes: wasmBytes.length,
      wasm_binary_kb: Number((wasmBytes.length / 1024).toFixed(2)),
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
