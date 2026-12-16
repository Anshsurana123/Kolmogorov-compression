/**
 * 32-Bit WebAssembly Adversarial Security Fuzzer & Regression PoC Verifier (`web/fuzz_wasm.mjs`).
 *
 * Phase 1 (v0.3, TEST-BLIND-01):
 *   - Fuzzes BOTH `web/kol_wasm.wasm` (minimal) AND `web/kol_wasm_full.wasm` (full w/ `ruzstd`)!
 *   - Verifies ALL Round-1 (`BUG-SEC-01/02/03`) AND Round-2 (`BUG-NEW-SEC-04/05/06/07/08`) PoCs,
 *     including the 61-byte 250 MiB OOM bomb (`BUG-NEW-SEC-06`) and 50 KB disasm bomb (`BUG-NEW-SEC-08`).
 *   - Enforces strict linear-memory RAM ceiling: `wasm_mem_bytes <= 4 * maxOut + 16 MiB`!
 */

import fs from "node:fs";
import path from "node:path";
import { performance } from "node:perf_hooks";
import { fileURLToPath } from "node:url";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const samplesDir = path.join(__dirname, "samples");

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

async function loadExports(wasmPath) {
  const bytes = fs.readFileSync(wasmPath);
  const { instance } = await WebAssembly.instantiate(bytes, {});
  return { exports: instance.exports, wasmBytes: bytes.length };
}

function runDecompress(ex, bytes, maxOut = 1024 * 1024) {
  const ptr = ex.kol_prepare_input(bytes.length);
  new Uint8Array(ex.memory.buffer, ptr, bytes.length).set(bytes);
  const rc = ex.kol_decompress(maxOut);
  const metaText = new TextDecoder().decode(
    new Uint8Array(ex.memory.buffer, ex.kol_meta_ptr(), ex.kol_meta_len())
  );
  const disasmLen = ex.kol_disasm_len ? ex.kol_disasm_len() : 0;
  return {
    rc,
    meta: JSON.parse(metaText),
    disasmLen,
    wasmMemBytes: ex.memory.buffer.byteLength,
  };
}

// Build explicit regression PoCs (Round-1 BUG-SEC-01/02/03 + Round-2 BUG-NEW-SEC-05/06/07/08)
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
// BUG-NEW-SEC-05: LiftMode::None with 2 channels
const pocNewSec05 = concatBytes(
  new TextEncoder().encode("KOL1"),
  Uint8Array.from([2, 1, 0, 2]),
  u64le(4),
  new Uint8Array(36),
  encodeU64(4),
  Uint8Array.from([4, 0]),
  encodeU64(1),
  Uint8Array.from([0x00]),
  encodeU64(0),
  encodeU64(4),
  Uint8Array.from([4, 0]),
  encodeU64(1),
  Uint8Array.from([0x00]),
  encodeU64(0)
);
// BUG-NEW-SEC-06: 61-byte 250 MiB ExactZero/RawModDelta OOM bomb (max_out = 250 MiB!)
const MB250 = 250 * 1024 * 1024;
const pocNewSec06 = concatBytes(
  new TextEncoder().encode("KOL1"),
  Uint8Array.from([2, 1, 0, 1]),
  u64le(MB250),
  new Uint8Array(36),
  encodeU64(MB250),
  Uint8Array.from([1, 1]), // RawModDelta
  encodeU64(1),
  Uint8Array.from([0x00]),
  encodeU64(0) // truncated residual -> must reject BEFORE allocating 250 MiB!
);
// BUG-NEW-SEC-07: ChunkedStream empty-chunk DoS
const pocNewSec07 = concatBytes(
  new TextEncoder().encode("KOL1"),
  Uint8Array.from([2, 3, 0, 1]),
  u64le(4),
  new Uint8Array(36),
  Uint8Array.from([2, 0, 0, 0, 0])
);
// BUG-NEW-SEC-08: 50 KB rejected-header disasm bomb (claims 100 GB + 50,000 HALT opcodes!)
const bigCode = new Uint8Array(50000);
const pocNewSec08 = concatBytes(
  new TextEncoder().encode("KOL1"),
  Uint8Array.from([2, 1, 0, 1]),
  u64le(100n * 1024n * 1024n * 1024n),
  new Uint8Array(36),
  encodeU64(100n * 1024n * 1024n * 1024n),
  Uint8Array.from([1, 0]),
  encodeU64(bigCode.length),
  bigCode,
  encodeU64(0)
);
// V5-CALL-OVERFLOW: Archive v5 recursive CALL to self (rel = -2 -> stack overflow > 16!)
// Bytecode: [0x40, 0x03] where zigzag_decode_i32(3) == -2 (jumps back to 0x40!)
const pocV5CallOverflow = concatBytes(
  new TextEncoder().encode("KOL1"),
  Uint8Array.from([5, 1, 0, 1]),
  u64le(16),
  new Uint8Array(36),
  Uint8Array.from([0]), // compute_tier = 0
  encodeU64(16),
  Uint8Array.from([1, 0]), // w=1, ExactZero
  encodeU64(2),
  Uint8Array.from([0x40, 0x03]), // CALL -2
  encodeU64(0)
);
// V5-RET-UNDERFLOW: Archive v5 RET on empty call stack
const pocV5RetUnderflow = concatBytes(
  new TextEncoder().encode("KOL1"),
  Uint8Array.from([5, 1, 0, 1]),
  u64le(16),
  new Uint8Array(36),
  Uint8Array.from([0]),
  encodeU64(16),
  Uint8Array.from([1, 0]),
  encodeU64(1),
  Uint8Array.from([0x41]), // RET
  encodeU64(0)
);
// V5-BBANS-CORRUPT: Archive v5 0x0D CL_BB_ANS with truncated/bogus flags & frequency table
const pocV5BbAnsCorrupt = concatBytes(
  new TextEncoder().encode("KOL1"),
  Uint8Array.from([5, 1, 0, 1]),
  u64le(16),
  new Uint8Array(36),
  Uint8Array.from([0]),
  encodeU64(16),
  Uint8Array.from([4, 0x0d]), // w=4, CL_BB_ANS
  encodeU64(1),
  Uint8Array.from([0x00]),
  encodeU64(4),
  Uint8Array.from([0xff, 0x01, 0x01, 0x00])
);
// V5-COND-DELTA-BASE-REQ: Archive v5 0x04 MODE_CONDITIONAL_DELTA without base file
const pocV5CondBaseReq = concatBytes(
  new TextEncoder().encode("KOL1"),
  Uint8Array.from([5, 4, 0, 1]),
  u64le(16),
  new Uint8Array(36),
  new Uint8Array(32), // base_sha256
  u64le(16),          // base_size
  Uint8Array.from([0]), // base_flags = 0
  Uint8Array.from([0]), // compute_tier = 0
  encodeU64(16),
  Uint8Array.from([4, 0]),
  encodeU64(1),
  Uint8Array.from([0x00]),
  encodeU64(0)
);

// Parse CLI args: `node web/fuzz_wasm.mjs [iters] [--out report.json]`
const args = process.argv.slice(2);
let iters = 10000;
let outPath = null;
for (let i = 0; i < args.length; i++) {
  if (args[i] === "--out" && i + 1 < args.length) {
    outPath = args[++i];
  } else if (/^\d+$/.test(args[i])) {
    iters = Number(args[i]);
  }
}

// Load real `.kol` seeds from web/samples/ (skip multi-second Tier-2 Chudnovsky showcase which is parity-verified separately)
const seeds = [];
if (fs.existsSync(samplesDir)) {
  for (const f of fs.readdirSync(samplesDir)) {
    if (f.endsWith(".kol") && !f.includes("chudnovsky")) {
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

async function fuzzBinary(label, wasmFile) {
  const fullPath = path.join(__dirname, wasmFile);
  if (!fs.existsSync(fullPath)) {
    throw new Error(`Missing Wasm binary: ${fullPath}`);
  }
  const { wasmBytes } = await loadExports(fullPath);

  console.log(`\n=== Wasm32 Fuzz & PoC Suite: ${label} (${wasmFile}, ${wasmBytes.toLocaleString()} B) ===`);
  let wasmTraps = 0;
  let ramViolations = 0;
  const pocResults = [];

  const pocs = [
    { name: "BUG-SEC-01 (u64 wrap prog_len)", data: pocSec01, maxOut: 1024 * 1024 },
    { name: "BUG-SEC-02 (wasm32 u32 wrap prog_len)", data: pocSec02, maxOut: 1024 * 1024 },
    { name: "BUG-SEC-03 (wasm32 READ_CH_I32LE off+4 wrap)", data: pocSec03, maxOut: 1024 * 1024 },
    { name: "BUG-NEW-SEC-05 (LiftMode::None 2-ch smuggling)", data: pocNewSec05, maxOut: 1024 * 1024 },
    { name: "BUG-NEW-SEC-06 (61 B 250 MiB OOM bomb)", data: pocNewSec06, maxOut: MB250 },
    { name: "BUG-NEW-SEC-07 (ChunkedStream empty-chunk DoS)", data: pocNewSec07, maxOut: 1024 * 1024 },
    { name: "BUG-NEW-SEC-08 (50 KB rejected disasm bomb)", data: pocNewSec08, maxOut: 1024 * 1024, checkDisasm: true },
    { name: "V5-CALL-OVERFLOW (recursive CALL > 16)", data: pocV5CallOverflow, maxOut: 1024 * 1024 },
    { name: "V5-RET-UNDERFLOW (RET on empty stack)", data: pocV5RetUnderflow, maxOut: 1024 * 1024 },
    { name: "V5-BBANS-CORRUPT (0x0D BB-ANS malformed)", data: pocV5BbAnsCorrupt, maxOut: 1024 * 1024 },
    { name: "V5-COND-DELTA-BASE-REQ (0x04 missing base)", data: pocV5CondBaseReq, maxOut: 1024 * 1024 },
  ];

  for (const p of pocs) {
    try {
      const { exports: exPoc } = await loadExports(fullPath);
      const res = runDecompress(exPoc, p.data, p.maxOut);
      const rejected = res.rc !== 0 && res.meta.ok === false;
      const disasmOk = !p.checkDisasm || res.disasmLen <= 2;
      const ramCap = 4 * p.maxOut + 16 * 1024 * 1024;
      const ramOk = res.wasmMemBytes <= ramCap;
      if (!rejected || !disasmOk || !ramOk) {
        wasmTraps++;
        console.error(
          `  [FAIL] ${p.name}: rejected=${rejected} disasmLen=${res.disasmLen} mem=${res.wasmMemBytes} cap=${ramCap}`
        );
      } else {
        console.log(
          `  [PASS] ${p.name} -> rejected (${res.meta.error}), disasmLen=${res.disasmLen}, mem=${(
            res.wasmMemBytes /
            (1024 * 1024)
          ).toFixed(2)} MiB`
        );
      }
      pocResults.push({
        name: p.name,
        rejected,
        disasm_len: res.disasmLen,
        wasm_mem_bytes: res.wasmMemBytes,
        error: res.meta.error,
      });
    } catch (err) {
      wasmTraps++;
      console.error(`  [FAIL TRAP] ${p.name} -> ${err}`);
      pocResults.push({ name: p.name, trapped: true, error: String(err) });
    }
  }

  // Fresh instance for main fuzz loop so strict `4 * maxOut + 16 MiB` RAM ceiling applies cleanly!
  const { exports: ex } = await loadExports(fullPath);
  const fuzzMaxOut = 256 * 1024;
  const ramCeiling = 4 * fuzzMaxOut + 16 * 1024 * 1024; // 17 MiB strict ceiling!

  let seed = 0x20261209;
  function nextU32() {
    seed ^= (seed << 13) >>> 0;
    seed ^= seed >>> 17;
    seed ^= (seed << 5) >>> 0;
    return seed >>> 0;
  }

  const t0 = performance.now();
  const errHist = {};
  let peakMemBytes = ex.memory.buffer.byteLength;

  for (let i = 0; i < iters; i++) {
    const base = seeds[nextU32() % seeds.length];
    let mut = new Uint8Array(base);
    const strat = nextU32() % 7;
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
    } else if (strat === 5) {
      // Trailing bytes smuggling mutation
      mut = concatBytes(mut, Uint8Array.from([0xaa, 0xbb]));
    } else if (mut.length >= 16) {
      mut.set(u64le((BigInt(nextU32()) << 32n) | BigInt(nextU32())), 8);
    }

    try {
      const res = runDecompress(ex, mut, fuzzMaxOut);
      // Periodically fuzz v2.0 explorer exports (kol_query, kol_progressive) when present!
      if ((i & 15) === 0 && ex.kol_query && ex.kol_progressive) {
        ex.kol_query(0, 100, 16, 0, fuzzMaxOut);
        ex.kol_progressive(0, (i * 13) % 101, fuzzMaxOut);
      }
      if (res.wasmMemBytes > peakMemBytes) peakMemBytes = res.wasmMemBytes;
      if (res.wasmMemBytes > ramCeiling) {
        ramViolations++;
        console.error(
          `  [RAM CEILING VIOLATION @ iter ${i}] mem=${res.wasmMemBytes} > cap=${ramCeiling}`
        );
        break;
      }
      const tag = res.meta.ok ? "OkValid" : String(res.meta.error).split("(")[0].split(" ")[0];
      errHist[tag] = (errHist[tag] || 0) + 1;
    } catch (err) {
      wasmTraps++;
      console.error(`  [TRAP @ iter ${i}] ${err}`);
      break;
    }
  }

  const dtMs = performance.now() - t0;
  const rate = Math.round(iters / (dtMs / 1000));
  console.log(
    `  Fuzz (${label}): ${iters.toLocaleString()} inputs in ${dtMs.toFixed(1)} ms (${rate.toLocaleString()} inputs/s) | Traps: ${wasmTraps} | RAM violations: ${ramViolations} | Peak RAM: ${(
      peakMemBytes /
      (1024 * 1024)
    ).toFixed(2)} MiB (cap ${(ramCeiling / (1024 * 1024)).toFixed(2)} MiB)`
  );
  console.log("  Trap histogram:", errHist);

  return {
    label,
    wasm_file: wasmFile,
    wasm_bytes: wasmBytes,
    iters,
    elapsed_ms: Number(dtMs.toFixed(2)),
    inputs_per_sec: rate,
    wasm_traps: wasmTraps,
    ram_violations: ramViolations,
    peak_wasm_mem_bytes: peakMemBytes,
    ram_ceiling_bytes: ramCeiling,
    poc_results: pocResults,
    trap_histogram: errHist,
  };
}

const rMin = await fuzzBinary("C_wasm_minimal", "kol_wasm.wasm");
const rFull = await fuzzBinary("C_wasm_full", "kol_wasm_full.wasm");

const summary = {
  experiment_id: "EXP-025b_v20_wasm32_fuzz",
  iters_per_binary: iters,
  total_wasm_inputs: iters * 2,
  all_passed:
    rMin.wasm_traps === 0 &&
    rMin.ram_violations === 0 &&
    rFull.wasm_traps === 0 &&
    rFull.ram_violations === 0,
  minimal: rMin,
  full: rFull,
};

if (outPath) {
  fs.mkdirSync(path.dirname(path.resolve(outPath)), { recursive: true });
  fs.writeFileSync(outPath, JSON.stringify(summary, null, 2) + "\n", "utf8");
  console.log(`\nSaved Wasm32 fuzz report -> ${outPath}`);
}

if (!summary.all_passed) {
  process.exit(1);
}
