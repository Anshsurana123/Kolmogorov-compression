"""EXP-010: Post-v0.2 Round-2 Adversarial Security, Compiler, Spec, and Codec Audit.

Reproduces and logs all newly discovered post-v0.2 defects that currently pass the
existing 19/19 Rust tests, 24/24 Python tests, 200k native fuzzer, and 10k Wasm fuzzer:
  - BUG-NEW-SEC-06: 61-byte archive -> 17x RAM amplification (2.13 GiB for 128 MiB) &
                    Wasm32 OOM `RuntimeError: unreachable` trap at 250 MiB (<= 256 MiB limit!)
  - BUG-NEW-COMP-01: Silent KolLang register-clobbering miscompilation on `x = expr(..., x)`
  - BUG-NEW-SEC-07: 860x+ ChunkedStream algorithmic fuel amplification DoS via 0-byte chunks
  - BUG-NEW-SPEC-01: spec/FORMAT.md & clean-room decoder crash on SPLIT_ESCAPE_RANS (|delta| >= 128)
  - BUG-NEW-SEC-08: kol-wasm disassembler executes BEFORE max_output_bytes check (640 KB JSON alloc on rejected 100 GB bomb)
  - BUG-NEW-SEC-04: Trailing-bytes smuggling accepted in MODE_ZSTD_FALLBACK
  - BUG-NEW-SEC-05: Multi-channel (num_channels > 1) smuggling accepted in LiftMode::None
  - BUG-NEW-SEC-09: GeneralTable unused descriptor bytes + RawStringCol tail smuggling
  - BUG-NEW-CODE-15: polisher.py mixed-width prior_bytes truncation trap
  - PERF-BUG-01: MOD_DELTA_ZSTD missing ZigZag sign-plane mapping (-17.6% wasted bytes)
  - Positive check: Q64 trig/log constants exact 0-ULP verification

Saves immutable JSON to `evidence/runs/EXP-010_post_v02_round2_audit.json`.
"""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from decimal import Decimal, getcontext
from pathlib import Path

import numpy as np
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))
sys.path.insert(0, str(REPO_ROOT / "tests"))

from kol.asm import Op, encode_i64, encode_u64
from kol.bridge import eval_channel_bytes, find_kol_cli, pack_file, predict_channel_bytes
from kol.kollang import compile_kollang
from kol.polisher import polish_kollang_theta
from test_format_spec_independent_decoder import decode_kol_independent


def _git_sha() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True).strip()
    except Exception:
        return "unknown"


def check_bug_new_comp_01_kollang_clobber() -> dict:
    """BUG-NEW-COMP-01: Silent KolLang register-clobbering miscompilation on `x = expr(..., x)`."""
    src = """
x = 10
y = 3
x = y + x
emit(x)
a = 100
a = 500 - a
emit(a)
s = 7
s = 1664525 * s + 1013904223
emit(s)
m = 5
k = 99
m = min(k, m)
emit(m)
"""
    code = compile_kollang(src, elem_width=4)
    actual = [int(v) for v in np.frombuffer(predict_channel_bytes(16, code, vm_version=2), dtype="<i4")]
    exp_lcg = int(np.int32((1664525 * 7 + 1013904223) & 0xFFFFFFFF))
    expected = [13, 400, exp_lcg, 5]

    src_cmp = "c = 10\nc = (5 < c)\nemit(c)\n"
    actual_cmp = int(np.frombuffer(predict_channel_bytes(4, compile_kollang(src_cmp, elem_width=4), vm_version=2), dtype="<i4")[0])

    return {
        "bug_id": "BUG-NEW-COMP-01",
        "severity": "CRITICAL",
        "reproduced": (actual != expected) or (actual_cmp != 1),
        "cases": {
            "x = y + x (3+10)": {"expected": 13, "actual": actual[0]},
            "a = 500 - a (500-100)": {"expected": 400, "actual": actual[1]},
            "s = 1664525*s + 1013904223": {"expected": exp_lcg, "actual": actual[2]},
            "m = min(k, m) (min(99,5))": {"expected": 5, "actual": actual[3]},
            "c = (5 < c) (5<10)": {"expected": 1, "actual": actual_cmp},
        },
    }


def check_bug_new_sec_06_wasm32_oom_trap() -> dict:
    """BUG-NEW-SEC-06: 61-byte archive triggers 17x RAM amplification & Wasm32 OOM trap inside 256 MiB limit."""
    node_js = """
import fs from "node:fs";
const { instance } = await WebAssembly.instantiate(fs.readFileSync(process.argv[2]), {});
const ex = instance.exports;
const arc = fs.readFileSync(process.argv[3]);
const ptr = ex.kol_prepare_input(arc.length);
new Uint8Array(ex.memory.buffer, ptr, arc.length).set(arc);
try {
  const rc = ex.kol_decompress(256 * 1024 * 1024);
  const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(ex.memory.buffer, ex.kol_meta_ptr(), ex.kol_meta_len())));
  console.log(JSON.stringify({ trapped: false, rc, error: meta.error ?? null, wasm_mem_mib: +(ex.memory.buffer.byteLength / 1048576).toFixed(1) }));
} catch (e) {
  console.log(JSON.stringify({ trapped: true, error: String(e), wasm_mem_mib: +(ex.memory.buffer.byteLength / 1048576).toFixed(1) }));
}
"""
    wasm_path = REPO_ROOT / "web" / "kol_wasm.wasm"
    trials = {}
    with tempfile.TemporaryDirectory(prefix="kol_exp010_oom_") as td:
        js_p = Path(td) / "test_oom.mjs"
        js_p.write_text(node_js, encoding="utf-8")
        for mib in (128, 250):
            orig = mib * 1024 * 1024
            arc = bytes(
                bytearray(b"KOL1")
                + bytearray([2, 1, 0, 1])
                + struct.pack("<Q", orig)
                + (b"\x00" * 32)
                + struct.pack("<I", 0)
                + encode_u64(orig)
                + bytes([1, 1])  # elem_width=1, SPARSE_RLE_PATCH
                + encode_u64(1)
                + b"\x00"  # HALT
                + encode_u64(0)
            )
            arc_p = Path(td) / f"oom_{mib}mib.kol"
            arc_p.write_bytes(arc)
            proc = subprocess.run(["node", str(js_p), str(wasm_path), str(arc_p)], capture_output=True, text=True, timeout=60)
            parsed = json.loads(proc.stdout.strip()) if proc.stdout.strip() else {"trapped": True, "stderr": proc.stderr[:300]}
            trials[f"declared_{mib}mib"] = {
                "poc_archive_bytes": len(arc),
                "caller_max_output_mib": 256,
                **parsed,
            }

    return {
        "bug_id": "BUG-NEW-SEC-06",
        "severity": "CRITICAL",
        "reproduced": bool(trials["declared_250mib"].get("trapped")) and (trials["declared_128mib"].get("wasm_mem_mib", 0) > 2000),
        "trials": trials,
    }


def check_bug_new_sec_07_chunked_fuel_dos() -> dict:
    """BUG-NEW-SEC-07: ChunkedStream 860x+ VM fuel amplification via zero-byte burn chunks."""
    sub_code = bytearray([0x01, 0]) + bytearray(encode_i64(49_000)) + bytearray([0x01, 1]) + bytearray(encode_i64(1))
    lp = len(sub_code)
    sub_code.extend([0x04, 0, 0, 1])  # SUB r0, r0, r1
    sub_code.extend([0x17, 0])  # JNZ r0, rel
    rel = lp - (len(sub_code) + 1)
    zz = ((rel << 1) ^ (rel >> 31)) & 0xFFFFFFFF
    sub_code.extend(encode_u64(zz))
    sub_code.append(0x00)  # HALT

    empty_sha = hashlib.sha256(b"").digest()
    sub_arc = bytes(
        bytearray(b"KOL1")
        + bytearray([2, 1, 0, 1])
        + struct.pack("<Q", 0)
        + empty_sha
        + struct.pack("<I", 0)
        + encode_u64(0)
        + bytes([1, 0])
        + encode_u64(len(sub_code))
        + sub_code
        + encode_u64(0)
    )

    num_burn = 2000
    raw_tail = b"A" * 2000
    tail_sha = hashlib.sha256(raw_tail).digest()
    raw_sub = bytes(
        bytearray(b"KOL1") + bytearray([2, 0, 0, 1]) + struct.pack("<Q", len(raw_tail)) + tail_sha + struct.pack("<I", 0) + raw_tail
    )

    outer = bytearray(b"KOL1") + bytearray([2, 3, 0, 1]) + struct.pack("<Q", len(raw_tail)) + tail_sha + struct.pack("<I", 0)
    outer.extend(encode_u64(num_burn + 1))
    for _ in range(num_burn):
        outer.extend(encode_u64(len(sub_arc)))
        outer.extend(encode_u64(0))
    outer.extend(encode_u64(len(raw_sub)))
    outer.extend(encode_u64(len(raw_tail)))
    for _ in range(num_burn):
        outer.extend(sub_arc)
    outer.extend(raw_sub)

    cli = find_kol_cli()
    with tempfile.TemporaryDirectory(prefix="kol_exp010_fuel_") as td:
        p_kol = Path(td) / "fuel_amp.kol"
        p_out = Path(td) / "out.bin"
        p_kol.write_bytes(bytes(outer))
        t0 = time.perf_counter()
        proc = subprocess.run([str(cli), "decompress", str(p_kol), str(p_out)], capture_output=True, text=True)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        normal_budget = 64 * len(raw_tail) + 100_000
        exec_ops = num_burn * 98_003
        return {
            "bug_id": "BUG-NEW-SEC-07",
            "severity": "HIGH",
            "reproduced": proc.returncode == 0 and p_out.read_bytes() == raw_tail,
            "archive_bytes": len(outer),
            "declared_orig_bytes": len(raw_tail),
            "normal_fuel_budget": normal_budget,
            "actual_vm_instructions_executed": exec_ops,
            "amplification_factor": round(exec_ops / normal_budget, 1),
            "decompress_ms": round(dt_ms, 2),
            "cli_returncode": proc.returncode,
        }


def check_bug_new_spec_01_cleanroom_crash() -> dict:
    """BUG-NEW-SPEC-01: spec/FORMAT.md & independent clean-room decoder crash on SPLIT_ESCAPE_RANS with |delta| >= 128."""
    with tempfile.TemporaryDirectory(prefix="kol_exp010_spec_") as td:
        p_in = Path(td) / "escapes.bin"
        p_kol = Path(td) / "escapes.kol"
        rng = np.random.default_rng(42)
        arr = np.cumsum(rng.integers(-300, 301, size=2000)).astype("<i4")
        p_in.write_bytes(arr.tobytes())
        st = pack_file(p_in, p_kol, "none", [(4, bytes([Op.HALT]))], version=2, allow_zstd=False)
        arc = p_kol.read_bytes()
        try:
            decode_kol_independent(arc)
            crashed, err = False, ""
        except Exception as exc:
            crashed, err = True, f"{type(exc).__name__}: {exc}"
        return {
            "bug_id": "BUG-NEW-SPEC-01",
            "severity": "HIGH",
            "reproduced": crashed,
            "codec_used": st["codecs"],
            "cleanroom_error": err,
        }


def check_bug_new_sec_08_wasm_disasm_before_limits() -> dict:
    """BUG-NEW-SEC-08: kol-wasm disassembles 50 KB bytecode into 640 KB JSON BEFORE rejecting 100 GB header limit."""
    prog_spam = b"\x00" * 50_000
    arc = bytes(
        bytearray(b"KOL1")
        + bytearray([2, 1, 0, 1])
        + struct.pack("<Q", 100 * 1024**3)
        + (b"\x00" * 32)
        + struct.pack("<I", 0)
        + encode_u64(16)
        + bytes([1, 0])
        + encode_u64(len(prog_spam))
        + prog_spam
        + encode_u64(0)
    )
    js = """
import fs from "node:fs";
const { instance } = await WebAssembly.instantiate(fs.readFileSync(process.argv[2]), {});
const ex = instance.exports;
const arc = fs.readFileSync(process.argv[3]);
const ptr = ex.kol_prepare_input(arc.length);
new Uint8Array(ex.memory.buffer, ptr, arc.length).set(arc);
const rc = ex.kol_decompress(1024);
const meta = JSON.parse(new TextDecoder().decode(new Uint8Array(ex.memory.buffer, ex.kol_meta_ptr(), ex.kol_meta_len())));
console.log(JSON.stringify({ rc, error: meta.error, disasm_json_bytes: ex.kol_disasm_len() }));
"""
    with tempfile.TemporaryDirectory(prefix="kol_exp010_disasm_") as td:
        p_arc = Path(td) / "disasm.kol"
        p_js = Path(td) / "run.mjs"
        p_arc.write_bytes(arc)
        p_js.write_text(js, encoding="utf-8")
        proc = subprocess.run(["node", str(p_js), str(REPO_ROOT / "web" / "kol_wasm.wasm"), str(p_arc)], capture_output=True, text=True, timeout=30)
        res = json.loads(proc.stdout.strip())
        return {
            "bug_id": "BUG-NEW-SEC-08",
            "severity": "HIGH",
            "reproduced": res["rc"] == -1 and res["disasm_json_bytes"] > 500_000,
            "input_bytes": len(arc),
            "caller_max_output_bytes": 1024,
            **res,
        }


def check_bug_new_sec_04_05_09_smuggling() -> dict:
    """BUG-NEW-SEC-04, 05, 09: Trailing-bytes / extra-channel / GeneralTable metadata smuggling bypasses."""
    cli = find_kol_cli()
    out: dict = {}

    with tempfile.TemporaryDirectory(prefix="kol_exp010_smug_") as td:
        tmp = Path(td)

        # SEC-04: MODE_ZSTD_FALLBACK trailing bytes
        raw = b"The quick brown fox jumps over the lazy dog. " * 200
        p_in = tmp / "prose.txt"
        p_kol = tmp / "prose.kol"
        p_smug = tmp / "prose_smug.kol"
        p_out = tmp / "prose_out.txt"
        p_in.write_bytes(raw)
        pack_file(p_in, p_kol, "none", [], version=2, allow_zstd=True)
        arc = p_kol.read_bytes()
        payload = b"SECRET_SMUGGLED_PAYLOAD_" * 150
        p_smug.write_bytes(arc + payload)
        proc = subprocess.run([str(cli), "decompress", str(p_smug), str(p_out)], capture_output=True, text=True)
        out["BUG_NEW_SEC_04_zstd_trailing_smuggling"] = {
            "reproduced": proc.returncode == 0 and p_out.read_bytes() == raw,
            "original_arc_bytes": len(arc),
            "smuggled_extra_bytes": len(payload),
            "cli_returncode": proc.returncode,
        }

        # SEC-05: LiftMode::None num_channels=10 smuggling
        raw_n = b"Hello world 1234"
        sha_n = hashlib.sha256(raw_n).digest()
        body = bytearray() + encode_u64(len(raw_n)) + bytes([1, 3]) + encode_u64(1) + b"\x00" + encode_u64(len(raw_n)) + raw_n
        hidden = b"\x00HIDDEN_CHANNEL_SMUGGLED_DATA_XYZ"
        for _ in range(9):
            body.extend(encode_u64(0) + bytes([1, 0]) + encode_u64(len(hidden)) + hidden + encode_u64(0))
        arc_n = bytes(bytearray(b"KOL1") + bytearray([2, 1, 0, 10]) + struct.pack("<Q", len(raw_n)) + sha_n + struct.pack("<I", 0) + body)
        p_k5 = tmp / "none10.kol"
        p_o5 = tmp / "none10.bin"
        p_k5.write_bytes(arc_n)
        proc5 = subprocess.run([str(cli), "decompress", str(p_k5), str(p_o5)], capture_output=True, text=True)
        out["BUG_NEW_SEC_05_lift_none_multichannel_smuggling"] = {
            "reproduced": proc5.returncode == 0 and p_o5.read_bytes() == raw_n,
            "num_channels_accepted": 10,
            "cli_returncode": proc5.returncode,
        }

        # SEC-09: GeneralTable unused metadata + RawStringCol tail smuggling
        raw_t = b"h\na\nb\n"
        sha_t = hashlib.sha256(raw_t).digest()
        schema = bytearray() + encode_u64(2) + b"h\n" + encode_u64(2) + bytes([2, ord(","), 0, 5, 0xAB, 0xFF, 0xCD]) + encode_u64(0)
        ch0 = b"a\x00b\x00XYZ!"
        arc_t = bytes(
            bytearray(b"KOL1")
            + bytearray([2, 1, 3, 1])
            + struct.pack("<Q", len(raw_t))
            + sha_t
            + struct.pack("<I", 0)
            + schema
            + encode_u64(len(ch0))
            + bytes([1, 3])
            + encode_u64(1)
            + b"\x00"
            + encode_u64(len(ch0))
            + ch0
        )
        p_k9 = tmp / "tbl_smug.kol"
        p_o9 = tmp / "tbl_out.txt"
        p_k9.write_bytes(arc_t)
        proc9 = subprocess.run([str(cli), "decompress", str(p_k9), str(p_o9)], capture_output=True, text=True)
        out["BUG_NEW_SEC_09_table_metadata_and_tail_smuggling"] = {
            "reproduced": proc9.returncode == 0 and p_o9.read_bytes() == raw_t,
            "smuggled_descriptor_bytes": [0xAB, 0xFF, 0xCD],
            "smuggled_rawstr_tail": "XYZ!",
            "cli_returncode": proc9.returncode,
        }

    return out


def check_bug_new_code_15_polisher_mixed_prior() -> dict:
    """BUG-NEW-CODE-15: polisher.py truncates mixed-width prior_bytes using target elem_width."""
    n = 25_000
    ch0 = np.arange(n, dtype="<i8").tobytes()
    ch1 = (np.arange(n, dtype="<i2") * 3 + 7).tobytes()
    src = "# theta_init = [0, 0]\nfor i in range(N):\n    emit(ch_i64(0, i) * theta[0] + theta[1])\n"
    res = polish_kollang_theta(src, ch1, elem_width=2, prior_bytes=[ch0], max_evals=40)
    return {
        "bug_id": "BUG-NEW-CODE-15",
        "severity": "HIGH",
        "reproduced": res.theta_opt != [3.0, 7.0],
        "expected_theta": [3.0, 7.0],
        "actual_theta_opt": res.theta_opt,
        "exact_match_pct": res.eval_stats.get("exact_match_pct"),
    }


def check_perf_bug_01_mod_delta_zstd_no_zigzag() -> dict:
    """PERF-BUG-01: MOD_DELTA_ZSTD packs raw signed two's-complement deltas without ZigZag."""
    rng = np.random.default_rng(2026)
    n = 30_000
    arr = np.cumsum(rng.integers(-25, 26, size=n, dtype=np.int32), dtype=np.int32)
    d1 = np.empty(n, dtype=np.int32)
    d1[0] = arr[0]
    d1[1:] = arr[1:] - arr[:-1]
    z_signed = len(zstd.ZstdCompressor(level=19).compress(d1.view(np.uint8).reshape(n, 4).T.tobytes()))
    zz = ((d1.astype(np.int64) << 1) ^ (d1.astype(np.int64) >> 31)).astype(np.uint32)
    z_zz = len(zstd.ZstdCompressor(level=19).compress(zz.view(np.uint8).reshape(n, 4).T.tobytes()))
    st_rust = eval_channel_bytes(arr.tobytes(), 4, bytes([Op.HALT]), allow_v2=True, allow_zstd=True)
    rust_bytes = int(st_rust.get("residual_bytes", 10**9))
    return {
        "bug_id": "PERF-BUG-01",
        "severity": "HIGH",
        "reproduced": rust_bytes > z_zz + 256,
        "signed_d1_shuf_zstd19_bytes": z_signed,
        "zigzag_d1_shuf_zstd19_bytes": z_zz,
        "savings_pct": round((1.0 - z_zz / z_signed) * 100.0, 2),
        "rust_eval_codec": st_rust.get("codec"),
        "rust_eval_bytes": rust_bytes,
    }


def check_q64_constants_positive_audit() -> dict:
    """Positive check: verify vm.rs Q64 math constants are exact to 0 ULPs."""
    getcontext().prec = 50
    pi_dec = Decimal("3.14159265358979323846264338327950288419716939937510")
    ln2_dec = Decimal("0.69314718055994530941723212145817656807550013436025")
    diffs = {
        "FX_TAU_Q64_ulp_diff": 115_904_311_329_233_965_478 - int((Decimal(2) * pi_dec * (Decimal(2) ** 64)).to_integral_value()),
        "FX_PI_Q64_ulp_diff": 57_952_155_664_616_982_739 - int((pi_dec * (Decimal(2) ** 64)).to_integral_value()),
        "FX_LN2_Q64_ulp_diff": 12_786_308_645_202_655_660 - int((ln2_dec * (Decimal(2) ** 64)).to_integral_value()),
        "SIN_LUT_STEP_Q64_ulp_diff": 113_187_804_032_455_044 - int(((pi_dec / Decimal(512)) * (Decimal(2) ** 64)).to_integral_value()),
    }
    return {"all_exact_zero_ulp": all(v == 0 for v in diffs.values()), **diffs}


def main() -> None:
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "evidence" / "runs" / "EXP-010_post_v02_round2_audit.json")
    ap.add_argument("--exp-id", default="EXP-010")
    args = ap.parse_args()

    smug = check_bug_new_sec_04_05_09_smuggling()
    report = {
        "experiment_id": args.exp_id,
        "title": "Post-v0.2 Round-2 Adversarial Security, Compiler, Spec, and Codec Audit",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": _git_sha(),
        "checks": {
            "BUG_NEW_SEC_06_wasm32_oom_trap": check_bug_new_sec_06_wasm32_oom_trap(),
            "BUG_NEW_COMP_01_kollang_clobber": check_bug_new_comp_01_kollang_clobber(),
            "BUG_NEW_SEC_07_chunked_fuel_dos": check_bug_new_sec_07_chunked_fuel_dos(),
            "BUG_NEW_SPEC_01_cleanroom_crash": check_bug_new_spec_01_cleanroom_crash(),
            "BUG_NEW_SEC_08_wasm_disasm_before_limits": check_bug_new_sec_08_wasm_disasm_before_limits(),
            **smug,
            "BUG_NEW_CODE_15_polisher_mixed_prior": check_bug_new_code_15_polisher_mixed_prior(),
            "PERF_BUG_01_mod_delta_zstd_no_zigzag": check_perf_bug_01_mod_delta_zstd_no_zigzag(),
        },
        "positive_audits": {
            "q64_vm_constants": check_q64_constants_positive_audit(),
        },
    }
    reproduced_count = sum(1 for v in report["checks"].values() if v.get("reproduced"))
    report["summary"] = {
        "total_defect_checks": len(report["checks"]),
        "total_reproduced": reproduced_count,
    }

    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {out_path} ({reproduced_count}/{len(report['checks'])} defects reproduced)")
    print(json.dumps(report["summary"], indent=2))


if __name__ == "__main__":
    main()
