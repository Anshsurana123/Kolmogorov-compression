/**
 * Batch Wasm32 Bit-Exact Verifier for arbitrary `.kol` archives against `web/kol_wasm.wasm` (C_minimal).
 * Usage: node web/verify_kol_wasm.mjs <kol_path> <expected_sha256> [full]
 */
import crypto from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const kolPath = process.argv[2];
const expectedSha = process.argv[3] || "";
const useFull = process.argv[4] === "full";

if (!kolPath) {
  console.error("Usage: node web/verify_kol_wasm.mjs <kol_path> <expected_sha256> [full]");
  process.exit(2);
}

const wasmPath = path.join(__dirname, useFull ? "kol_wasm_full.wasm" : "kol_wasm.wasm");
const wasmBytes = fs.readFileSync(wasmPath);
const kolBytes = fs.readFileSync(kolPath);

const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const ex = instance.exports;
const inPtr = ex.kol_prepare_input(kolBytes.length);
new Uint8Array(ex.memory.buffer, inPtr, kolBytes.length).set(kolBytes);

const t0 = performance.now();
const rc = ex.kol_decompress(256 * 1024 * 1024);
const dtMs = performance.now() - t0;

const metaText = new TextDecoder().decode(
  new Uint8Array(ex.memory.buffer, ex.kol_meta_ptr(), ex.kol_meta_len())
);
const meta = JSON.parse(metaText);

let sha = "";
let outLen = 0;
if (rc === 0) {
  outLen = ex.kol_out_len();
  const outBuf = Buffer.from(new Uint8Array(ex.memory.buffer, ex.kol_out_ptr(), outLen));
  sha = crypto.createHash("sha256").update(outBuf).digest("hex");
}

const ok = rc === 0 && meta.ok === true && (!expectedSha || (sha === expectedSha && meta.sha256 === expectedSha));
const mbS = dtMs > 0 && outLen > 0 ? (outLen / (1024 * 1024)) / (dtMs / 1000) : 0;

console.log(
  JSON.stringify({
    ok,
    rc,
    wasm_binary: path.basename(wasmPath),
    wasm_bytes: wasmBytes.length,
    out_bytes: outLen,
    sha256: sha,
    wasm_ms: Number(dtMs.toFixed(3)),
    wasm_mb_s: Number(mbS.toFixed(3)),
    error: meta.error || null,
  })
);
process.exit(ok ? 0 : 1);
