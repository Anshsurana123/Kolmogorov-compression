"""Phase 2 Closed-Loop Multi-Turn Iterative LLM Detective Engine with Error Microscope & Trace Logging."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from kol.bridge import predict_channel_bytes
from kol.kollang import KolCompileError, extract_theta_spec
from kol.llm_backend import LLMResponseBlockedError, SynthesizerBackend
from kol.microscope import profile_channel, run_10_instrument_panel
from kol.polisher import polish_kollang_theta

PROMPT_VERSION = "v3.0"
_DTYPE_FOR_WIDTH = {1: np.uint8, 2: "<i2", 4: "<i4", 8: "<i8"}

SYSTEM_PROMPT = """You are the Offline Algorithmic Detective inside The Kolmogorov File Compressor.
Given statistical diagnostics and sample slices of a data channel, write the SHORTEST deterministic
`KolLang` v0.2 program that approximates (or exactly reproduces) the channel. You do NOT need 100%
perfection on noisy data—capturing 85-99% of the structure lets our residual entropy coder shrink
the archive far below zstd -19.

KolLang v0.2 RULES (compiled to our 16-register #![no_std] Rust KolVM v0.2):
1. NO imports, NO floats outside FX(...), NO lists/dicts/functions/strings.
2. Signed 64-bit integer scalar variables (11 fast registers + automatic spill up to 75 vars).
   Use `mem[idx]` (0..4031) for arrays/state. Tuple unpacking (`a, b = b, a + b`) is supported!
3. Built-in `N` equals the exact element count (`elem_width` in `{1, 2, 4, 8}`).
4. Emit elements with `emit(val)` (matches channel width), or `emit_u8/emit_i16/emit_i32/emit_i64`.
5. Control flow: `for i in range(start, stop[, +/-step]):`, `while cond:`, `if / elif / else`,
   `break`, `continue`, `and`, `or`, `not`, chained comparisons (`0 <= x < 10`).
6. Operators: `+`, `-`, `*`, `//` (exact Python Euclidean floor div), `%`, `**` (const int power 0..16),
   `&`, `|`, `^`, `<<`, `>>`, `<`, `<=`, `>`, `>=`, `==`, `!=`, plus `abs(x)`, `min(a, b)`, `max(a, b)`.
7. Deterministic I32F32 fixed-point math (scale = 2^32):
   - Constant float -> fixed-point: `FX(0.025)` or `FX(theta[0])`; runtime int -> fixed-point: `FX(i)`
   - Ops: `fx_mul(a, b)`, `fx_div(a, b)`, `fx_sin(a)`, `fx_cos(a)`, `fx_sqrt(a)`, `fx_exp(a)`, `fx_ln(a)`
   - Fixed-point back to integer: `val >> 32`
8. Parameterized Skeletons (encouraged for curves/piecewise regimes):
   - Use `theta[0]`, `theta[1]`, ... (integers) or `FX(theta[k])` (fixed-point floats) with
     `# theta_init = [v0, v1, ...]`
   - Our hybrid discrete/Nelder-Mead L1 optimizer automatically polishes BOTH integer AND FX slots!
9. Cross-Channel Causal Reads: `ch(k, i)` reads already-decoded prior channel `k` (`0 <= k < cur_ch`),
   or explicit `ch_u8/ch_i16/ch_i32/ch_i64(k, i)`.

OUTPUT FORMAT:
Give a concise 1-2 sentence hypothesis followed by your final fenced code block:
```kollang
...
```"""


def extract_kollang_block(text: str) -> Optional[str]:
    """Extract the LAST ```kollang (or ```python/py/untagged) fenced block from LLM output (§8.7).

    Prefers explicit ```kollang blocks over generic blocks so scratch reasoning snippets never hijack
    the final synthesized program!
    """
    explicit = re.findall(r"```kollang\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if explicit:
        return explicit[-1].strip()
    generic = re.findall(r"```(?:python|py)?\s*\n(.*?)```", text, flags=re.DOTALL | re.IGNORECASE)
    if generic:
        return generic[-1].strip()
    return None


def _error_microscope_summary(
    target_bytes: bytes,
    pred_bytes: bytes,
    elem_width: int,
) -> dict:
    dtype = _DTYPE_FOR_WIDTH[elem_width]
    t = np.frombuffer(target_bytes, dtype=dtype).astype(np.int64)
    p = np.frombuffer(pred_bytes, dtype=dtype).astype(np.int64)
    diff = t - p
    abs_diff = np.abs(diff)
    exact_pct = float(np.mean(diff == 0) * 100.0) if diff.size else 100.0
    mad = float(np.median(abs_diff)) if diff.size else 0.0
    std = float(np.std(diff)) if diff.size else 0.0

    # Residual FFT peak SNR & lag-1 autocorrelation
    res_fft_snr = 0.0
    res_lag1_acf = 0.0
    mean_abs_err = float(np.mean(abs_diff)) if diff.size else 0.0
    if diff.size >= 32 and std > 1e-6:
        win = diff[: min(diff.size, 8192)].astype(np.float64)
        win -= float(np.mean(win))
        spec = np.abs(np.fft.rfft(win))
        spec[0] = 0.0
        res_fft_snr = float(np.max(spec) / (np.median(spec) + 1e-9))
        denom = float(np.dot(win[:-1], win[:-1]))
        if denom > 1e-9:
            res_lag1_acf = float(np.dot(win[:-1], win[1:]) / denom)

    # Worst contiguous 64-element residual window (§8.5 — exposes localized regime breaks / packet drops!)
    worst_window: Optional[dict] = None
    if diff.size >= 64 and float(np.max(abs_diff)) > 0:
        blk = 64
        n_blks = diff.size // blk
        blk_means = np.mean(abs_diff[: n_blks * blk].reshape(n_blks, blk), axis=1)
        w_idx = int(np.argmax(blk_means))
        w_start = w_idx * blk
        w_end = min(diff.size, w_start + blk)
        worst_window = {
            "range": [w_start, w_end],
            "mean_abs_err": round(float(blk_means[w_idx]), 2),
            "samples": [
                {"i": int(w_start + k), "actual": int(t[w_start + k]), "pred": int(p[w_start + k]), "delta": int(diff[w_start + k])}
                for k in range(min(8, w_end - w_start))
            ],
        }

    # Top-6 largest mismatch locations
    top_idxs = np.argsort(abs_diff)[-6:][::-1]
    mismatches = [
        {"i": int(idx), "actual": int(t[idx]), "pred": int(p[idx]), "delta": int(diff[idx])}
        for idx in top_idxs
        if abs_diff[idx] > 0
    ]
    out = {
        "exact_match_pct": round(exact_pct, 2),
        "residual_mad": round(mad, 2),
        "residual_mean_abs": round(mean_abs_err, 2),
        "residual_std": round(std, 2),
        "residual_lag1_acf": round(res_lag1_acf, 4),
        "residual_fft_snr": round(res_fft_snr, 1),
        "first_24_residuals": [int(x) for x in diff[:24]],
        "largest_mismatches": mismatches,
    }
    # Dual group-operator diagnostic (paper §2.1): expose centered bitwise XOR residual
    # `(actual - actual[0]) ^ (pred - pred[0])` when arithmetic residuals are non-zero!
    if exact_pct < 50.0 and elem_width in (2, 4, 8) and t.size >= 16:
        t0, p0 = int(t[0]), int(p[0])
        out["centered_xor_residual_24"] = [
            int((int(t[k]) - t0) ^ (int(p[k]) - p0)) for k in range(min(24, t.size))
        ]
    if worst_window is not None:
        out["worst_64_window"] = worst_window

    # Phase 3 Track 3A: Residual-Feedback 10-Instrument Mathematical Diagnostic Panel on r^(k) = x - x_hat^(k)!
    # Feeds WHT, Berlekamp-Massey, Matrix Pencil, Diff-GCD/LLL, Wrap-Jumps, Bit-Plane MI & Volatility Contrast
    # of the *residual* back to the LLM rather than raw samples.
    if diff.size >= 32 and std > 1e-6:
        try:
            res_panel = run_10_instrument_panel(diff, elem_width=elem_width)
            out["residual_10_instrument_panel"] = {
                "wht_peak_snr": res_panel["inst3_wht_bitwise"]["wht_peak_snr"],
                "best_shift_xor_k": res_panel["inst3_wht_bitwise"]["best_shift_xor_k"],
                "best_shift_xor_ratio": res_panel["inst3_wht_bitwise"]["best_shift_xor_ratio"],
                "bm_f2_complexity": res_panel["inst4_berlekamp_massey"]["f2_lsb"]["linear_complexity"],
                "bm_z32_order": res_panel["inst4_berlekamp_massey"]["z32_order"],
                "matrix_pencil_poles": res_panel["inst5_matrix_pencil_poles"][:2],
                "diff_gcd": res_panel["inst6_lll_gcd_lattice"]["diff_gcd"],
                "wrap_step": res_panel["inst9_wrap_jumps"]["dominant_step"],
                "wrap_modulus": res_panel["inst9_wrap_jumps"]["wrap_modulus"],
                "bit_active_count": res_panel["inst8_bit_byte_plane_mi"]["active_bit_count"],
                "local_volatility_contrast": res_panel["inst10_changepoints_volatility"]["local_volatility_contrast"],
            }
        except Exception:
            pass
    return out


@dataclass
class RoundTrace:
    round_num: int
    status: str  # "OK" | "NO_CODE_BLOCK" | "COMPILE_ERROR" | "VM_TRAP" | "BLOCKED"
    source: str
    theta_opt: list[float]
    prog_bytes: int
    residual_bytes: int
    total_bytes: int
    codec: str
    error_msg: str
    error_microscope: dict
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    estimated_usd: float
    thinking_tokens: int = 0
    uncached_estimated_usd: float = 0.0
    uncached_latency_ms: float = 0.0


@dataclass
class DetectiveOutcome:
    improved: bool
    best_source: str
    best_bytecode: bytes
    best_total_bytes: int
    best_eval_stats: dict
    total_prompt_tokens: int
    total_completion_tokens: int
    total_usd: float
    total_latency_ms: float
    rounds: list[RoundTrace] = field(default_factory=list)
    total_thinking_tokens: int = 0
    total_uncached_usd: float = 0.0
    total_uncached_latency_ms: float = 0.0
    round1_bytecode: bytes = b""


def run_llm_detective_channel(
    backend: SynthesizerBackend,
    ch_bytes: bytes,
    elem_width: int,
    ch_index: int,
    baseline_bytes: int,
    baseline_desc: str,
    prior_bytes: Sequence[bytes] = (),
    prior_widths: Optional[Sequence[int]] = None,
    max_rounds: int = 4,
    allow_residuals: bool = True,
    trace_log_path: Optional[Path] = None,
    round1_samples: int = 1,
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> DetectiveOutcome:
    """Closed-loop multi-turn iterative MDL synthesis for one channel (`elem_width in {1,2,4,8}`)."""
    dtype = _DTYPE_FOR_WIDTH[elem_width]
    arr = np.frombuffer(ch_bytes, dtype=dtype)
    n = int(arr.size)

    mid = n // 2
    q1, q3 = n // 4, (3 * n) // 4
    head_s = [int(x) for x in arr[:24]]
    q1_s = [int(x) for x in arr[max(0, q1 - 2) : min(n, q1 + 4)]]
    mid_s = [int(x) for x in arr[max(0, mid - 4) : min(n, mid + 6)]]
    q3_s = [int(x) for x in arr[max(0, q3 - 2) : min(n, q3 + 4)]]
    tail_s = [int(x) for x in arr[max(0, n - 8) :]]

    prof = profile_channel(ch_index, arr, elem_width=elem_width)
    # Also check XOR-with-index signal (`arr[i] ^ i`) for bitwise/PRNG^counter hints!
    xor_d1_ratio = 1.0
    if n >= 32 and elem_width in (2, 4, 8):
        sub_i = np.arange(min(n, 2048), dtype=np.int64)
        sub_a = arr[: sub_i.size].astype(np.int64)
        raw_d1 = float(np.median(np.abs(np.diff(sub_a)))) + 1.0
        xor_d1 = float(np.median(np.abs(np.diff(sub_a ^ sub_i)))) + 1.0
        xor_d1_ratio = round(xor_d1 / raw_d1, 4)

    p_widths = list(prior_widths) if prior_widths is not None else [elem_width] * len(prior_bytes)
    prior_arrs = [
        np.frombuffer(pb, dtype=_DTYPE_FOR_WIDTH.get(pw, np.uint8))
        for pb, pw in zip(prior_bytes, p_widths)
    ]
    panel = run_10_instrument_panel(arr, elem_width=elem_width, prior_arrays=prior_arrs)

    dossier: dict = {
        "ch_index": ch_index,
        "elem_width": elem_width,
        "N": n,
        "num_prior_channels": len(prior_bytes),
        "phase1_classical_target_bytes": baseline_bytes,
        "phase1_classical_desc": baseline_desc,
        "head_i0_23": head_s,
        f"q1_i{max(0, q1-2)}": q1_s,
        f"mid_i{max(0, mid-4)}": mid_s,
        f"q3_i{max(0, q3-2)}": q3_s,
        f"tail_i{max(0, n-8)}": tail_s,
        "stats": {
            "range": [prof.min_val, prof.max_val],
            "std": round(prof.std, 2),
            "d1_med": round(prof.diff1_median, 2),
            "d1_mad": round(prof.diff1_mad, 2),
            "d2_mad": round(prof.diff2_mad, 2),
            "lag1_acf": round(prof.lag1_acf, 3),
            "fft_snr": round(prof.fft_peak_snr, 1),
            "fft_top_freqs": prof.fft_top_freqs,
            "change_points": prof.change_points,
            "mod_period": prof.mod_period,
            "xor_idx_d1_ratio": xor_d1_ratio,
            "wht_snr": panel["inst3_wht_bitwise"]["wht_peak_snr"],
            "best_shift_xor_k": panel["inst3_wht_bitwise"]["best_shift_xor_k"],
            "best_shift_xor_ratio": panel["inst3_wht_bitwise"]["best_shift_xor_ratio"],
            "bm_f2_complexity": panel["inst4_berlekamp_massey"]["f2_lsb"]["linear_complexity"],
            "bm_z32_order": panel["inst4_berlekamp_massey"]["z32_order"],
            "matrix_pencil_poles": panel["inst5_matrix_pencil_poles"][:2],
            "diff_gcd": panel["inst6_lll_gcd_lattice"]["diff_gcd"],
            "wrap_step": panel["inst9_wrap_jumps"]["dominant_step"],
            "wrap_modulus": panel["inst9_wrap_jumps"]["wrap_modulus"],
            "bit_active_count": panel["inst8_bit_byte_plane_mi"]["active_bit_count"],
            "local_volatility_contrast": panel["inst10_changepoints_volatility"]["local_volatility_contrast"],
        },
    }
    if prior_bytes:
        dossier["prior_head_8"] = [[int(x) for x in pa[:8]] for pa in prior_arrs]
        if panel["inst6_lll_gcd_lattice"]["cross_channel_int_relation"] is not None:
            dossier["stats"]["cross_channel_int_relation"] = panel["inst6_lll_gcd_lattice"][
                "cross_channel_int_relation"
            ]

    best_total = baseline_bytes
    best_code = b""
    best_src = ""
    best_stats: dict = {}
    round1_code = b""
    improved = False

    traces: list[RoundTrace] = []
    tot_pt = tot_ct = tot_tt = 0
    tot_usd = tot_ms = tot_uncached_usd = tot_uncached_ms = 0.0
    vm_ver = 2 if allow_v2 else 1

    round1_msg = (
        f"ROUND 1 — Discover a compact KolLang v0.2 recipe for Channel {ch_index} "
        f"(elem_width={elem_width}, beat {baseline_bytes} bytes if possible).\n"
        f"Channel Microscope Dossier:\n```json\n{json.dumps(dossier, indent=2)}\n```"
    )
    messages: list[dict[str, str]] = [{"role": "user", "content": round1_msg}]

    for r in range(1, max_rounds + 1):
        # Optional Best-of-N sampling on Round 1 (§8.2)
        n_samples = max(1, round1_samples) if (r == 1 and not backend.is_test_double) else 1
        best_r_tuple = None
        last_resp_text = ""

        for s_idx in range(n_samples):
            temp = 0.2 if n_samples == 1 else (0.15 + 0.2 * s_idx)
            try:
                resp = backend.generate_chat(SYSTEM_PROMPT, messages, temperature=temp)
            except LLMResponseBlockedError as be:
                tr = RoundTrace(
                    r, "BLOCKED", "", [], 0, 0, 10**12, "", str(be), {}, 0, 0, 0.0, 0.0
                )
                traces.append(tr)
                continue
            except RuntimeError as re_err:
                tr = RoundTrace(
                    r, "API_ERROR", "", [], 0, 0, 10**12, "", str(re_err)[:300], {}, 0, 0, 0.0, 0.0
                )
                traces.append(tr)
                continue

            tot_pt += resp.prompt_tokens
            tot_ct += resp.completion_tokens
            tot_tt += resp.thinking_tokens
            tot_usd += resp.estimated_usd
            tot_ms += resp.latency_ms
            tot_uncached_usd += resp.uncached_estimated_usd
            tot_uncached_ms += resp.uncached_latency_ms
            last_resp_text = resp.text

            src = extract_kollang_block(resp.text)
            if not src:
                tr = RoundTrace(
                    r, "NO_CODE_BLOCK", "", [], 0, 0, 10**12, "", "No ```kollang``` code block returned",
                    {}, resp.prompt_tokens, resp.completion_tokens, resp.latency_ms, resp.estimated_usd,
                    resp.thinking_tokens, resp.uncached_estimated_usd, resp.uncached_latency_ms,
                )
                traces.append(tr)
                if best_r_tuple is None:
                    best_r_tuple = (10**12, tr, None, resp.text)
                continue

            try:
                indices, _, _ = extract_theta_spec(src)
                polished = polish_kollang_theta(
                    src,
                    ch_bytes,
                    elem_width=elem_width,
                    prior_bytes=prior_bytes,
                    prior_widths=prior_widths,
                    max_evals=90 if indices else 1,
                    allow_v2=allow_v2,
                    allow_zstd=allow_zstd,
                )
            except KolCompileError as ce:
                tr = RoundTrace(
                    r, "COMPILE_ERROR", src, [], 0, 0, 10**12, "", str(ce), {},
                    resp.prompt_tokens, resp.completion_tokens, resp.latency_ms, resp.estimated_usd,
                    resp.thinking_tokens, resp.uncached_estimated_usd, resp.uncached_latency_ms,
                )
                traces.append(tr)
                if best_r_tuple is None:
                    best_r_tuple = (10**12, tr, None, resp.text)
                continue

            st = polished.eval_stats
            if not st.get("ok"):
                err_msg = str(st.get("error", "Unknown VM error"))
                tr = RoundTrace(
                    r, "VM_TRAP", src, polished.theta_opt, len(polished.bytecode), 0, 10**12, "", err_msg, {},
                    resp.prompt_tokens, resp.completion_tokens, resp.latency_ms, resp.estimated_usd,
                    resp.thinking_tokens, resp.uncached_estimated_usd, resp.uncached_latency_ms,
                )
                traces.append(tr)
                if best_r_tuple is None:
                    best_r_tuple = (10**12, tr, None, resp.text)
                continue

            effective_total = int(st["total_bytes"])
            if not allow_residuals and st.get("codec") != "EXACT_ZERO":
                effective_total = len(ch_bytes) + 10**6

            pred_bytes = predict_channel_bytes(len(ch_bytes), polished.bytecode, prior_bytes, vm_version=vm_ver)
            err_diag = _error_microscope_summary(ch_bytes, pred_bytes, elem_width)

            tr = RoundTrace(
                round_num=r,
                status="OK",
                source=src,
                theta_opt=[round(x, 6) for x in polished.theta_opt],
                prog_bytes=int(st["prog_bytes"]),
                residual_bytes=int(st["residual_bytes"]),
                total_bytes=int(st["total_bytes"]),
                codec=str(st["codec"]),
                error_msg="",
                error_microscope=err_diag,
                prompt_tokens=resp.prompt_tokens,
                completion_tokens=resp.completion_tokens,
                latency_ms=resp.latency_ms,
                estimated_usd=resp.estimated_usd,
                thinking_tokens=resp.thinking_tokens,
                uncached_estimated_usd=resp.uncached_estimated_usd,
                uncached_latency_ms=resp.uncached_latency_ms,
            )
            traces.append(tr)

            if effective_total < best_total:
                best_total = effective_total
                best_code = polished.bytecode
                best_src = src
                best_stats = st
                improved = True

            if best_r_tuple is None or effective_total < best_r_tuple[0]:
                best_r_tuple = (effective_total, tr, polished, resp.text)

            if st.get("codec") == "EXACT_ZERO":
                break

        if best_stats.get("codec") == "EXACT_ZERO":
            break

        if r == 1 and best_r_tuple is not None and best_r_tuple[2] is not None:
            round1_code = best_r_tuple[2].bytecode

        # White-Noise Residual Early-Stop Gate: stop spending LLM rounds once residual is
        # statistically indistinguishable from i.i.d. bounded white noise or sparse random spikes.
        if (
            improved
            and best_r_tuple is not None
            and best_r_tuple[1].status == "OK"
            and best_r_tuple[0] == best_total
        ):
            em = best_r_tuple[1].error_microscope
            snr = float(em.get("residual_fft_snr", 99.0))
            acf = abs(float(em.get("residual_lag1_acf", 1.0)))
            epct = float(em.get("exact_match_pct", 0.0))
            rmad = float(em.get("residual_mad", 99.0))
            rmean = float(em.get("residual_mean_abs", 99.0))
            w_mean = float((em.get("worst_64_window") or {}).get("mean_abs_err", 999.0))
            sparse_random_only = epct >= 98.0 and rmad == 0.0 and snr < 6.0 and acf < 0.05
            dense_iid_only = rmad <= 2.0 and snr < 6.0 and acf < 0.05 and w_mean <= max(1.6 * rmean, rmean + 1.0)
            if sparse_random_only or dense_iid_only:
                break

        # Append assistant response & build next multi-turn feedback message (§8.4)
        if best_r_tuple is None:
            messages.append({"role": "user", "content": f"ROUND {r+1}: Previous response was blocked/empty. Emit a clean ```kollang``` block."})
            continue

        _, win_tr, _, win_text = best_r_tuple
        messages.append({"role": "assistant", "content": win_text or last_resp_text})

        if win_tr.status == "NO_CODE_BLOCK":
            next_msg = "Your previous reply had no ```kollang``` code block. Emit ONLY a valid ```kollang``` program."
        elif win_tr.status == "COMPILE_ERROR":
            next_msg = (
                f"ROUND {r+1} REPAIR — Your KolLang failed to compile:\n{win_tr.error_msg}\n"
                f"Fix the compiler error and return a valid ```kollang``` program."
            )
        elif win_tr.status == "VM_TRAP":
            next_msg = (
                f"ROUND {r+1} REPAIR — Your program trapped in KolVM sandbox: {win_tr.error_msg}.\n"
                f"Check loop bounds, division by zero, scratchpad range [0..4031], and channel indices."
            )
        else:
            pin_note = ""
            if improved and best_src and best_src != win_tr.source:
                pin_note = (
                    f"\nBest recipe so far ({best_total} B — do NOT regress past this):\n"
                    f"```kollang\n{best_src}\n```\n"
                )
            next_msg = (
                f"ROUND {r+1} ERROR MICROSCOPE — Your round-{r} recipe scored {win_tr.total_bytes} B "
                f"(prog={win_tr.prog_bytes} B, res={win_tr.residual_bytes} B, codec={win_tr.codec}; "
                f"best to beat: {best_total} B).\n"
                f"Polished theta: {win_tr.theta_opt}\n"
                f"Residual Diagnostics:\n```json\n{json.dumps(win_tr.error_microscope, indent=2)}\n```"
                f"{pin_note}\n"
                f"Refine the KolLang program to reduce total MDL bytes (inspect worst_64_window, regime breaks, modulo, drift, "
                f"and centered_xor_residual_24 = (actual - actual[0]) ^ (pred - pred[0]); if centered_xor_residual_24 follows a "
                f"pattern g(i), try ((pred - base) ^ g(i)) + base)."
            )
        messages.append({"role": "user", "content": next_msg})

    if trace_log_path is not None:
        trace_log_path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "prompt_version": PROMPT_VERSION,
            "provider": backend.provider_name,
            "model_id": backend.model_id,
            "ch_index": ch_index,
            "elem_width": elem_width,
            "baseline_bytes": baseline_bytes,
            "best_total_bytes": best_total,
            "improved": improved,
            "total_usd": round(tot_usd, 6),
            "total_uncached_usd": round(tot_uncached_usd, 6),
            "total_thinking_tokens": tot_tt,
            "rounds": [t.__dict__ for t in traces],
        }
        with trace_log_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")

    return DetectiveOutcome(
        improved=improved,
        best_source=best_src,
        best_bytecode=best_code,
        best_total_bytes=best_total,
        best_eval_stats=best_stats,
        total_prompt_tokens=tot_pt,
        total_completion_tokens=tot_ct,
        total_usd=round(tot_usd, 6),
        total_latency_ms=round(tot_ms, 2),
        rounds=traces,
        total_thinking_tokens=tot_tt,
        total_uncached_usd=round(tot_uncached_usd, 6),
        total_uncached_latency_ms=round(tot_uncached_ms, 2),
        round1_bytecode=round1_code,
    )
