/**
 * 32-Bit WebAssembly Adversarial Security Fuzzer & Regression PoC Verifier (`web/fuzz_wasm.mjs`).
 *
 * Specifically targets 32-bit `usize` wrap-around bugs (like BUG-SEC-01/02/03) directly inside
 * `web/kol_wasm.wasm`, proving 0 WebAssembly RuntimeError traps across all PoCs + 10,000 mutated inputs!
 */

import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const wasmPath = path.join(__dirname, "kol_wasm.wasm");
const samplesDir = path.join(__dirname, "samples");

const wasmBytes = fs.readFileSync(wasmPath);
const { instance } = await WebAssembly.instantiate(wasmBytes, {});
const ex = instance.exports;

function encodeU64(val) {
  let v = BigInt(val);
  const out = [];
  while (true) {
    let b = Number(v & 0x7fn);
    v >>= 7n;
    if (v !== 0n) b |= 0x80;
    out.push(b);
    if (v === 0n) break;
  }
  return Uint8Array.from(out);
}

function concatBytes(...arrs) {
  const total = arrs.reduce((s, a) => s + a.length, 0);
  const out = new Uint8Array(total);
  let off = 0;
  for (const a of arrs) {
    out.set(a, off);
    off += a.length;
  }
  return out;
}

function u64le(val) {
  const b = new Uint8Array(8);
  new DataView(b.buffer).setBigUint64(0, BigInt(val), true);
  return b;
}

function runDecompress(bytes, maxOut = 1024 * 1024) {
  const ptr = ex.kol_prepare_input(bytes.length);
  new Uint8Array(ex.memory.buffer, ptr, bytes.length).set(bytes);
  const rc = ex.kol_decompress(maxOut);
  const metaText = new TextDecoder().decode(
    new Uint8Array(ex.memory.buffer, ex.kol_meta_ptr(), ex.kol_meta_len())
  );
  return { rc, meta: JSON.parse(metaText) };
}

// Deterministic xorshift32 PRNG for reproducible fuzzing
let seed = 0x20261209;
function nextU32() {
  seed ^= (seed << 13) >>> 0;
  seed ^= seed >>> 17;
  seed ^= (seed << 5) >>> 0;
  return seed >>> 0;
}

// 1. Explicit Regression PoCs (BUG-SEC-01, BUG-SEC-02, BUG-SEC-03, CSV memory bomb, Header smuggling)
const hdrBase = concatBytes(
  new TextEncoder().encode("KOL1"),
  Uint8Array.from([1, 1, 0, 1]),
  u64le(16),
  new Uint8Array(36)
);
const pocSec01 = concatBytes(
  hdrBase,
  encodeU64(16),
  Uint8Array.from([1, 0]),
  encodeU64((1n << 64n) - 11n),
  new Uint8Array(32)
);
const pocSec02 = concatBytes(
  hdrBase,
  encodeU64(16),
  Uint8Array.from([1, 0]),
  encodeU64(0xfffffff0n),
  new Uint8Array(64)
);
const ch1Code = concatBytes(
  Uint8Array.from([0x01, 1]),
  encodeU64(0x3fffffffn * 2n),
  Uint8Array.from([0x1d, 2, 0, 1, 0x00])
);
const pocSec03 = concatBytes(
  new TextEncoder().encode("KOL1"),
  Uint8Array.from([1, 1, 1, 2]),
  u64le(8),
  new Uint8Array(32),
  Uint8Array.from([8, 0, 0, 0]),
  encodeU64(4),
  Uint8Array.from([4, 0]),
  encodeU64(1),
  Uint8Array.from([0x00]),
  encodeU64(0),
  encodeU64(4),
  Uint8Array.from([4, 0]),
  encodeU64(ch1Code.length),
  ch1Code,
  encodeU64(0)
);

const pocs = [
  { name: "BUG-SEC-01 (u64 wrap prog_len)", data: pocSec01 },
  { name: "BUG-SEC-02 (wasm32 u32 wrap prog_len)", data: pocSec02 },
  { name: "BUG-SEC-03 (wasm32 READ_CH_I32LE off+4 wrap)", data: pocSec03 },
];

console.log("=== 32-Bit WebAssembly Security Regression & Fuzz Suite ===");
let wasmTraps = 0;
for (const p of pocs) {
  try {
    const res = runDecompress(p.data);
    if (res.rc === 0 || res.meta.ok) {
      throw new Error(`PoC ${p.name} unexpectedly succeeded!`);
    }
    console.log(`  [PASS] ${p.name} -> cleanly rejected (${res.meta.error})`);
  } catch (err) {
    wasmTraps++;
    console.error(`  [FAIL TRAP] ${p.name} -> ${err}`);
  }
}

// 2. Load real `.kol` seeds from web/samples/ and run 10,000 boundary-mutated Wasm32 fuzz inputs
const seeds = [];
if (fs.existsSync(samplesDir)) {
  for (const f of fs.readdirSync(samplesDir)) {
    if (f.endsWith(".kol")) {
      seeds.push(new Uint8Array(fs.readFileSync(path.join(samplesDir, f))));
    }
  }
}
if (seeds.length === 0) seeds.push(pocSec01, pocSec02, pocSec03);

const boundaryVarints = [
  Uint8Array.from([0xff, 0xff, 0xff, 0xff, 0x0f]),
  Uint8Array.from([0xf0, 0xff, 0xff, 0xff, 0x0f]),
  Uint8Array.from([0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0x01]),
  Uint8Array.from([0xfe, 0xff, 0xff, 0xff, 0x07]),
];

const iters = Number(process.argv[2] || 10000);
const t0 = performance.now();
const errHist = {};
for (let i = 0; i < iters; i++) {
  const base = seeds[nextU32() % seeds.length];
  let mut = new Uint8Array(base);
  const strat = nextU32() % 6;
  if (strat === 0 && mut.length > 0) {
    const flips = 1 + (nextU32() % 4);
    for (let k = 0; k < flips; k++) {
      const p = nextU32() % mut.length;
      mut[p] ^= 1 << (nextU32() % 8);
    }
  } else if (strat === 1 && mut.length > 0) {
    mut = mut.slice(0, nextU32() % mut.length);
  } else if (strat === 2 && mut.length > 52) {
    const p = 52 + (nextU32() % (mut.length - 52));
    const bv = boundaryVarints[nextU32() % boundaryVarints.length];
    const head = mut.slice(0, p);
    const tail = mut.slice(Math.min(mut.length, p + bv.length));
    mut = concatBytes(head, bv, tail, new Uint8Array(64));
  } else if (strat === 3 && mut.length >= 52) {
    mut[48 + (nextU32() % 4)] ^= 0x55;
  } else if (strat === 4) {
    const len = nextU32() % 180;
    mut = new Uint8Array(len);
    for (let k = 0; k < len; k++) mut[k] = nextU32() & 0xff;
  } else if (mut.length >= 16) {
    mut.set(u64le((BigInt(nextU32()) << 32n) | BigInt(nextU32())), 8);
  }

  try {
    const res = runDecompress(mut, 256 * 1024);
    const tag = res.meta.ok ? "OkValid" : String(res.meta.error).split("(")[0].split(" ")[0];
    errHist[tag] = (errHist[tag] || 0) + 1;
  } catch (err) {
    wasmTraps++;
    console.error(`  [TRAP @ iter ${i}] ${err}`);
    break;
  }
}

const dtMs = performance.now() - t0;
console.log(
  `Wasm32 Fuzz: ${iters.toLocaleString()} inputs in ${dtMs.toFixed(1)} ms (${Math.round(
    iters / (dtMs / 1000)
  ).toLocaleString()} inputs/s) | Traps: ${wasmTraps}`
);
console.log("Trap histogram:", errHist);
if (wasmTraps > 0) process.exit(1);
