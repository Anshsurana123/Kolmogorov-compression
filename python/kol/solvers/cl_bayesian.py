"""Closed-loop online Bayesian & Kalman-Bayes regime switcher (zero stored changepoints)."""

from __future__ import annotations

from typing import Sequence

import numpy as np

from kol.asm import Asm, Op, encode_i32
from kol.kollang import compile_kollang
from kol.solvers.classical import DTYPE_FOR_WIDTH
from kol.solvers.cl_common import ClCandidate, _score_cl


def _try_online_bayesian_switcher(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int,
    prior_bytes: Sequence[bytes],
    allow_zstd: bool,
) -> list[ClCandidate]:
    """Meta-Synthesized Online Bayesian Expert Switcher (De-Guiltified Prototype 6 — 0 changepoint bits!).

    Samples K local windows, discovers which distinct local causal predictor laws exist in the file
    (e.g., constant hold, linear extrapolation, damped velocity, quadratic, or local-window linear slopes),
    tunes leaky-Bayes forgetting rate alpha, and emits a self-contained `KolVM-CL` switcher.
    """
    n = arr.size
    if n < 256:
        return []
    af = arr.astype(np.float64)

    # Check non-stationarity across K=12 local windows before spending effort
    k_win = 12
    wlen = min(256, n // k_win)
    if wlen < 24:
        return []
    # Candidate meta-pool of local causal laws (evaluated on each window):
    #   E0: zero-hold        p = y1
    #   E1: linear extrap    p = 2*y1 - y2
    #   E2: damped velocity  p = y1 + ((y1 - y2) >> 1)
    #   E3: quadratic extrap p = 3*y1 - 3*y2 + y3
    #   Plus local-window discovered constant slopes: y1 + m_k!
    win_slopes: list[int] = []
    win_best_generic: set[int] = set()
    for w in range(k_win):
        st = (w * (n - wlen)) // max(1, k_win - 1)
        seg = af[st : st + wlen]
        y1 = seg[2:-1]
        y2 = seg[1:-2]
        y3 = seg[:-3]
        yt = seg[3:]
        errs = [
            float(np.mean(np.abs(yt - y1))),
            float(np.mean(np.abs(yt - (2.0 * y1 - y2)))),
            float(np.mean(np.abs(yt - (y1 + 0.5 * (y1 - y2))))),
            float(np.mean(np.abs(yt - (3.0 * y1 - 3.0 * y2 + y3)))),
        ]
        win_best_generic.add(int(np.argmin(errs)))
        med_d1 = int(round(float(np.median(np.diff(seg)))))
        win_slopes.append(med_d1)

    # Cluster distinct slopes discovered across windows (at least 2 distinct regimes!)
    distinct_slopes: list[int] = []
    for sl in sorted(win_slopes):
        if not distinct_slopes or abs(sl - distinct_slopes[-1]) >= max(1, int(0.15 * abs(sl))):
            distinct_slopes.append(sl)

    if len(win_best_generic) < 2 and len(distinct_slopes) < 2:
        return []

    # Build the meta-synthesized expert pool (up to 4 distinct local laws discovered on THIS file!)
    experts: list[tuple[str, str]] = []  # (name, kollang_expr)
    if len(distinct_slopes) >= 2:
        # Use up to 3 discovered local slope experts + adaptive linear extrapolation
        # Pick the 3 most frequent/representative distinct slopes
        chosen_slopes = distinct_slopes[:3] if len(distinct_slopes) <= 3 else [
            distinct_slopes[0],
            distinct_slopes[len(distinct_slopes) // 2],
            distinct_slopes[-1],
        ]
        for idx_s, sl in enumerate(chosen_slopes):
            experts.append((f"slope({sl})", f"y1 + ({sl})"))
        experts.append(("lin", "2 * y1 - y2"))
    else:
        experts = [
            ("hold", "y1"),
            ("lin", "2 * y1 - y2"),
            ("damp", "y1 + ((y1 - y2) >> 1)"),
            ("quad", "3 * y1 - 3 * y2 + y3"),
        ]

    # Estimate scale for Bayes likelihood sensitivity (robust to additive white noise!)
    d2_mad = max(1, int(round(float(np.median(np.abs(np.diff(af[: min(n, 4096)], n=2)))))))
    base_shift = max(1, d2_mad.bit_length())
    m_exp = len(experts)

    # Emit unrolled zero-spill Leaky-Bayes Online Expert Switcher in KolVM-CL (3x faster, fits Tier 0!)
    cands: list[ClCandidate] = []
    for leak_shift, esh in ((3, base_shift), (4, base_shift + 1)):
        floor_w = max(1, 4096 >> (leak_shift + 2))
        lines = ["y1 = 0", "y2 = 0", "y3 = 0", "v = 4"]
        for j in range(m_exp):
            lines.append(f"mem[{j}] = {4096 // m_exp}")
        lines.append("for i in range(N):")
        for j, (_, expr) in enumerate(experts):
            lines.append(f"    mem[{8 + j}] = {expr}")
        lines.append("    if i < 3:")
        lines.append("        pred = y1")
        lines.append("    else:")
        lines.append("        num = mem[0] * mem[8]")
        lines.append("        den = mem[0]")
        for j in range(1, m_exp):
            lines.append(f"        num += mem[{j}] * mem[{8 + j}]")
            lines.append(f"        den += mem[{j}]")
        lines.append("        pred = (num + (den >> 1)) // max(1, den)")
        lines.append("    y0 = step_pred(pred, v)")
        lines.append("    v = (v * 3 + abs(y0 - pred)) >> 2")
        lines.append("    if i >= 3:")
        lines.append("        den = 0")
        for j in range(m_exp):
            lines.append(f"        num = max(1, mem[{j}] >> min(8, abs(y0 - mem[{8 + j}]) >> {esh}))")
            lines.append(f"        mem[{j}] = num")
            lines.append("        den += num")
        lines.append("        den = max(1, den)")
        for j in range(m_exp):
            lines.append(f"        mem[{j}] = max({floor_w}, (mem[{j}] * 4096) // den)")
        lines.append("    y3 = y2")
        lines.append("    y2 = y1")
        lines.append("    y1 = y0")

        try:
            bc = compile_kollang("\n".join(lines), elem_width=elem_width)
            tier = 1 if elem_width <= 2 else 0
            cand = _score_cl(
                ch_bytes,
                ClCandidate(
                    solver_name=f"cl_bayesian_switcher_a{1 << leak_shift}",
                    description=f"CL Meta-Synthesized Online Bayes Switcher({[e[0] for e in experts]}, alpha=1/{1<<leak_shift})",
                    elem_width=elem_width,
                    bytecode=bc,
                    layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                    compute_tier=tier,
                ),
                prior_bytes=prior_bytes,
                allow_zstd=allow_zstd,
            )
            cands.append(cand)
        except Exception:
            pass

    # Also test ultra-compact pure-Asm Kalman-smoothed Bayesian switcher (~260 B bytecode, 0 changepoints!)
    # Supports up to 6 discovered local regimes and snaps cleanly across regime jumps.
    if len(distinct_slopes) >= 2:
        if len(distinct_slopes) <= 6:
            k_slopes = distinct_slopes
        else:
            idxs = np.linspace(0, len(distinct_slopes) - 1, 6, dtype=int)
            k_slopes = [distinct_slopes[int(ix)] for ix in idxs]
        ms = len(k_slopes)
        sh_err = base_shift + 4

        def _kb_if_else(a_out: Asm, r_cond: int, then_fn, else_fn) -> None:
            tb = Asm()
            then_fn(tb)
            eb = Asm()
            else_fn(eb)
            ebb = eb.build()
            tb.code.append(Op.JMP)
            tb.code.extend(encode_i32(len(ebb)))
            tbb = tb.build()
            a_out.code.append(Op.JZ)
            a_out.code.append(r_cond)
            a_out.code.extend(encode_i32(len(tbb)))
            a_out.code.extend(tbb)
            a_out.code.extend(ebb)

        a_kb = Asm()
        a_kb.out_count(1, 15, elem_width)  # r1 = N

        def _kb_body(b: Asm) -> None:
            b.load_imm(0, 0).load_imm(2, ms).load_imm(3, 4)
            b.load_imm(11, 1).load_imm(12, 8).load_imm(13, 16).load_imm(14, 24)
            # Init weights mem[0..ms-1] = 4096 // ms and slopes mem[24+j] = sl*16
            b.load_imm(4, 0).load_imm(9, 4096 // ms)
            lp_init = b.pos
            b.unary(Op.MEM_STORE, 4, 9).alu3(Op.ADD, 4, 4, 11).alu3(Op.CMP_LT, 15, 4, 2).jnz_back_to(15, lp_init)
            for j_idx, sl in enumerate(k_slopes):
                b.load_imm(10, 24 + j_idx).load_imm(9, sl * 16).unary(Op.MEM_STORE, 10, 9)

            lp_i = b.pos
            # Pass 1: compute weighted prediction pred = (num + (den<<3)) // max(1, den<<4)
            b.load_imm(5, 0).load_imm(6, 0).load_imm(4, 0)
            lp1 = b.pos
            b.alu3(Op.ADD, 10, 4, 12).unary(Op.MEM_LOAD, 8, 10)   # r8 = s[j]
            b.alu3(Op.ADD, 10, 4, 14).unary(Op.MEM_LOAD, 9, 10)   # r9 = slope[j]
            b.alu3(Op.ADD, 8, 8, 9)                               # r8 = pj = s[j] + slope[j]
            b.alu3(Op.ADD, 10, 4, 13).unary(Op.MEM_STORE, 10, 8)  # mem[16+j] = pj
            b.unary(Op.MEM_LOAD, 9, 4)                            # r9 = w[j]
            b.alu3(Op.MUL, 8, 9, 8).alu3(Op.ADD, 5, 5, 8).alu3(Op.ADD, 6, 6, 9)
            b.alu3(Op.ADD, 4, 4, 11).alu3(Op.CMP_LT, 15, 4, 2).jnz_back_to(15, lp1)

            b.load_imm(15, 3).alu3(Op.SHL, 9, 6, 15).alu3(Op.ADD, 5, 5, 9)
            b.load_imm(15, 4).alu3(Op.SHL, 6, 6, 15).alu3(Op.MAX, 6, 6, 11)
            b.alu3(Op.DIV_EUCLID, 8, 5, 6)  # r8 = pred

            # Coroutine step_pred(pred=r8, ctx=r3) -> r7 = y0
            b.alu3(Op.STEP_PRED, 7, 8, 3)
            # v = (v*3 + abs(y0 - pred)) >> 2
            b.alu3(Op.SUB, 9, 7, 8).unary(Op.ABS, 9, 9)
            b.load_imm(15, 3).alu3(Op.MUL, 3, 3, 15).alu3(Op.ADD, 3, 3, 9)
            b.load_imm(15, 2).alu3(Op.SHR, 3, 3, 15)

            # r7 = y0 << 4; r5 = jump_thresh = max(128, v << 6)
            b.load_imm(15, 4).alu3(Op.SHL, 7, 7, 15)
            b.load_imm(15, 6).alu3(Op.SHL, 5, 3, 15).load_imm(15, 128).alu3(Op.MAX, 5, 5, 15)

            # Pass 2: update Kalman states s[j] and Bayes weights w[j]
            b.load_imm(6, 0).load_imm(4, 0)
            lp2 = b.pos
            b.alu3(Op.ADD, 10, 4, 13).unary(Op.MEM_LOAD, 9, 10)   # r9 = pj = mem[16+j]
            b.alu3(Op.SUB, 8, 7, 9)                               # r8 = err = (y0<<4) - pj
            b.unary(Op.ABS, 15, 8)                                # r15 = |err|
            # Check i == 0 or |err| > thresh
            b.alu3(Op.CMP_LT, 10, 5, 15)                          # r10 = (thresh < |err|)
            b.load_imm(15, 0).alu3(Op.CMP_EQ, 15, 0, 15).alu3(Op.OR, 10, 10, 15)

            def _reset_st(t: Asm) -> None:
                t.alu3(Op.ADD, 10, 4, 12).unary(Op.MEM_STORE, 10, 7)

            def _smooth_st(e: Asm) -> None:
                e.load_imm(15, 3).alu3(Op.SHR, 15, 8, 15).alu3(Op.ADD, 9, 9, 15)
                e.alu3(Op.ADD, 10, 4, 12).unary(Op.MEM_STORE, 10, 9)

            _kb_if_else(b, 10, _reset_st, _smooth_st)
            # Weight decay: sh = min(8, |err| >> sh_err); wj = max(1, w[j] >> sh)
            b.unary(Op.ABS, 8, 8).load_imm(15, sh_err).alu3(Op.SHR, 8, 8, 15).alu3(Op.MIN, 8, 8, 12)
            b.unary(Op.MEM_LOAD, 9, 4).alu3(Op.SHR, 9, 9, 8).alu3(Op.MAX, 9, 9, 11)
            b.unary(Op.MEM_STORE, 4, 9).alu3(Op.ADD, 6, 6, 9)
            b.alu3(Op.ADD, 4, 4, 11).alu3(Op.CMP_LT, 15, 4, 2).jnz_back_to(15, lp2)

            # Pass 3: renormalize weights w[j] = max(32, (w[j] * 4096) // max(1, den))
            b.alu3(Op.MAX, 6, 6, 11).load_imm(4, 0)
            lp3 = b.pos
            b.unary(Op.MEM_LOAD, 9, 4).load_imm(15, 12).alu3(Op.SHL, 9, 9, 15)
            b.alu3(Op.DIV_EUCLID, 9, 9, 6).load_imm(15, 32).alu3(Op.MAX, 9, 9, 15)
            b.unary(Op.MEM_STORE, 4, 9)
            b.alu3(Op.ADD, 4, 4, 11).alu3(Op.CMP_LT, 15, 4, 2).jnz_back_to(15, lp3)

            b.alu3(Op.ADD, 0, 0, 11).alu3(Op.CMP_LT, 15, 0, 1).jnz_back_to(15, lp_i)

        try:
            bc_k = a_kb.build_with_zero_guard(1, _kb_body)
            cand_k = _score_cl(
                ch_bytes,
                ClCandidate(
                    solver_name="cl_kalman_bayes_switcher",
                    description=f"CL Meta-Synthesized Kalman-Bayes Switcher(slopes={k_slopes}, 0 changepoints)",
                    elem_width=elem_width,
                    bytecode=bc_k,
                    layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                    compute_tier=1,
                ),
                prior_bytes=prior_bytes,
                allow_zstd=allow_zstd,
            )
            cands.append(cand_k)
        except Exception:
            pass

        # Phase 3 Track 3A: Soft-KolVM-tuned leaky-Bayes Online Expert Switcher (optimizes alpha,
        # likelihood scale, Kalman smoothing & jump reset threshold directly on prequential MDL!)
        try:
            from kol.soft_vm import emit_tuned_kalman_bayes_cl, soft_tune_online_bayes_switcher

            tuned_cfg = soft_tune_online_bayes_switcher(arr, k_slopes)
            bc_tuned = emit_tuned_kalman_bayes_cl(elem_width, tuned_cfg)
            cand_tuned = _score_cl(
                ch_bytes,
                ClCandidate(
                    solver_name="cl_soft_bayes_switcher",
                    description=(
                        f"CL Soft-KolVM Leaky-Bayes Switcher(slopes={tuned_cfg.slopes}, "
                        f"alpha=1/{1<<tuned_cfg.alpha_shift}, k_sh={tuned_cfg.kalman_shift}, 0 changepoints)"
                    ),
                    elem_width=elem_width,
                    bytecode=bc_tuned,
                    layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                    compute_tier=1,
                ),
                prior_bytes=prior_bytes,
                allow_zstd=allow_zstd,
            )
            cands.append(cand_tuned)
        except Exception:
            pass
    return cands
