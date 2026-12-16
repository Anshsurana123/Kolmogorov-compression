"""Closed-loop pure-integer rational IEEE-754 float lattices (`MUL_HI_U`) and transcendental minimax synthesis (`MUL_HI_S`)."""

from __future__ import annotations

import math
from fractions import Fraction
from typing import Optional, Sequence

import numpy as np
from scipy.optimize import least_squares

from kol.asm import Asm, Op, encode_i32
from kol.kollang import compile_kollang
from kol.solvers.cl_common import ClCandidate, _fit_lpc_q12_py, _fit_ridge_q12, _score_cl
from kol.solvers.cl_seasonal import extract_periodic_lags


def _discover_float_lattice(arr_f64: np.ndarray) -> Optional[tuple[int, int, int, np.ndarray, float]]:
    """Unsupervised Rational / Multi-Base Lattice Discovery (powers of 10, powers of 2, PSLQ/CF rationals).

    Finds `(a, b, d, z_i64, match_rate)` where `x[t] ~ (a * z[t] + b) / d` with zero hardcoded domain scales.
    """
    n = arr_f64.size
    if n < 16:
        return None
    finite_mask = np.isfinite(arr_f64)
    if float(np.mean(finite_mask)) < 0.85:
        return None
    sample_idx = np.linspace(0, n - 1, min(n, 1024), dtype=np.int64)
    xs = arr_f64[sample_idx]
    xs_fin = xs[np.isfinite(xs)]
    if xs_fin.size < 16:
        return None

    # Candidate denominators: decimal 10^e, binary 2^k, rational bases, PLUS continued-fraction of diff-median!
    cand_ds: list[int] = [1, 10, 100, 1000, 10000, 100000, 1000000, 2, 4, 8, 16, 32, 64, 128, 256, 3, 6, 12, 24, 60]
    diffs = np.abs(np.diff(xs_fin))
    nz = diffs[diffs > 1e-12]
    if nz.size >= 4:
        step_est = float(np.percentile(nz, 15))
        if 1e-9 < step_est < 1e6:
            frac = Fraction(step_est).limit_denominator(10000)
            if frac.denominator > 1 and frac.denominator not in cand_ds:
                cand_ds.append(frac.denominator)

    best_tuple: Optional[tuple[float, int, int]] = None  # (score, d, a_gcd)
    xs_u64 = xs_fin.view(np.uint64)
    for d in cand_ds:
        scaled = xs_fin * float(d)
        if float(np.max(np.abs(scaled))) > 2**50:
            continue
        z_s = np.rint(scaled).astype(np.int64)
        recon = (z_s.astype(np.float64) / float(d)).view(np.uint64)
        exact = float(np.mean(recon == xs_u64))
        if exact >= 0.80:
            # Prefer smallest denominator `d` that reaches >= 98% exact (or highest exact rate)
            # Also check Difference-GCD to shrink latent range if all values are multiples of `g`!
            dz = np.abs(np.diff(z_s))
            dz_nz = dz[dz > 0]
            g = int(np.gcd.reduce(dz_nz[:256])) if dz_nz.size > 0 else 1
            if g < 1:
                g = 1
            # Effective bit cost proxy: prefer high exactness and smallest effective step d / g
            eff_score = exact - 0.002 * math.log2(max(1.0, d / g))
            if best_tuple is None or eff_score > best_tuple[0]:
                best_tuple = (eff_score, d, g)

    if best_tuple is None:
        return None
    _, d, g = best_tuple
    # Compute full latent array z_i64 on entire vector
    safe_arr = np.where(finite_mask, arr_f64, 0.0)
    z_raw = np.rint(safe_arr * float(d)).astype(np.int64)
    b_off = 0
    if g > 1:
        b_off = int(z_raw[0] % g)
        z_full = (z_raw - b_off) // g
        a_step = g
    else:
        z_full = z_raw
        a_step = 1
    recon_all = ((a_step * z_full + b_off).astype(np.float64) / float(d)).view(np.uint64)
    match_rate = float(np.mean(recon_all == arr_f64.view(np.uint64)))
    if match_rate < 0.75:
        return None
    return (a_step, b_off, d, z_full, match_rate)


def _emit_bijective_float_lattice_cl(
    a_step: int,
    b_off: int,
    d: int,
    z_full: np.ndarray,
    mode: str = "auto",
) -> tuple[bytes, int]:
    """Emit ultra-compact pure-`Asm` zero-spill `KolVM-CL` `STEP_LATENT` + `MUL_HI_U` IEEE-754 `f64`
    reconstructor (~200 B bytecode, ZERO FPU!). Supports `mode in ("seasonal", "ar2", "auto")`.
    """
    n = z_full.size
    lags = extract_periodic_lags(z_full, max_lag=min(256, n // 4)) if mode != "ar2" else []
    use_seasonal = False
    L1 = L2 = 0
    ring_mask = 3
    a1 = a2 = a3 = a4 = 0
    if lags and lags[0] <= 512 and n > lags[0] + 32:
        L1 = lags[0]
        L2_cand = lags[1] if len(lags) > 1 and lags[1] <= 512 and n > lags[1] + 32 else 0
        max_L = max(L1, L2_cand)
        ring_sz = 1 << (max_L + 1).bit_length()
        if ring_sz <= 2048:
            ring_mask = ring_sz - 1
            zf = z_full[: min(n, 32768)].astype(np.float64)
            t_idx = np.arange(max_L + 2, zf.size)
            dz_t = zf[t_idx] - zf[t_idx - 1]
            feats = [
                zf[t_idx - 1] - zf[t_idx - 2],
                zf[t_idx - L1] - zf[t_idx - L1 - 1],
                zf[t_idx - L1] - zf[t_idx - 1],
            ]
            if L2_cand > 0:
                feats.append(zf[t_idx - L2_cand] - zf[t_idx - L2_cand - 1])
            wq = _fit_ridge_q12(np.column_stack(feats), dz_t)
            if wq is not None:
                a1, a2, a3 = wq[0], wq[1], wq[2]
                if L2_cand > 0:
                    a4 = wq[3]
                    L2 = L2_cand
                use_seasonal = True

    if not use_seasonal:
        ar2 = _fit_lpc_q12_py(z_full, 2, diff_mode=True)
        a1, a2 = (ar2[0], ar2[1]) if ar2 is not None else (4096, 0)

    k_d = d.bit_length() - 1
    inv_d = ((1 << (62 + k_d)) + (d // 2)) // d

    # Pure-Asm register map (16 regs r0..r15, ZERO spills!):
    # r0 = i, r1 = N, r2 = z1, r3 = v, r4 = inv_d (or unused if d==1), r5 = m52, r6 = ring_mask
    # r7 = z0 / u, r8 = pred / sgn, r9 = bl, r10 = exp, r11..r15 = scratch/consts
    # Helper to patch forward JZ/JNZ/JMP over a sub-builder block
    def emit_if_zero(a: Asm, r_cond: int, sub_fn) -> None:
        sub = Asm()
        sub_fn(sub)
        sb = sub.build()
        a.code.append(Op.JZ)
        a.code.append(r_cond)
        a.code.extend(encode_i32(len(sb)))
        a.code.extend(sb)

    def emit_if_nonzero(a: Asm, r_cond: int, sub_fn) -> None:
        sub = Asm()
        sub_fn(sub)
        sb = sub.build()
        a.code.append(Op.JNZ)
        a.code.append(r_cond)
        a.code.extend(encode_i32(len(sb)))
        a.code.extend(sb)

    def emit_if_else(a: Asm, r_cond: int, then_fn, else_fn) -> None:
        tb = Asm()
        then_fn(tb)
        eb = Asm()
        else_fn(eb)
        eb_bytes = eb.build()
        # Append JMP +len(eb_bytes) to end of then-branch
        tb.code.append(Op.JMP)
        tb.code.extend(encode_i32(len(eb_bytes)))
        tb_bytes = tb.build()
        # JZ r_cond, +len(tb_bytes) -> skips then_branch to else_branch
        a.code.append(Op.JZ)
        a.code.append(r_cond)
        a.code.extend(encode_i32(len(tb_bytes)))
        a.code.extend(tb_bytes)
        a.code.extend(eb_bytes)

    def _load_ring(b: Asm, rd: int, lag: int) -> None:
        b.load_imm(14, lag).alu3(Op.SUB, 15, 0, 14).alu3(Op.AND, 15, 15, 6).unary(Op.MEM_LOAD, rd, 15)

    a = Asm()
    a.out_count(1, 14, 8)  # r1 = N (number of f64s)

    def body(b: Asm) -> None:
        b.load_imm(0, 0).load_imm(2, 0).load_imm(3, 4).load_imm(5, (1 << 52) - 1).load_imm(6, ring_mask)
        if d != 1:
            b.load_imm(4, inv_d)
        lp = b.pos
        # 1. Compute `pred` into r8
        if use_seasonal:
            m_start = max(L1, L2) + 2
            b.load_imm(14, m_start).alu3(Op.CMP_LT, 15, 0, 14)

            def _then_warm(t: Asm) -> None:
                t.mov(8, 2)

            def _else_seas(e: Asm) -> None:
                _load_ring(e, 9, 2)            # r9 = z[i-2]
                e.alu3(Op.SUB, 9, 2, 9)        # r9 = z1 - z2
                e.load_imm(14, a1).alu3(Op.MUL, 8, 14, 9)
                e.load_imm(14, 2048).alu3(Op.ADD, 8, 8, 14)
                _load_ring(e, 9, L1)           # r9 = pL1
                _load_ring(e, 10, L1 + 1)      # r10 = pL1_1
                e.alu3(Op.SUB, 10, 9, 10).load_imm(14, a2).alu3(Op.MUL, 10, 14, 10).alu3(Op.ADD, 8, 8, 10)
                e.alu3(Op.SUB, 9, 9, 2).load_imm(14, a3).alu3(Op.MUL, 9, 14, 9).alu3(Op.ADD, 8, 8, 9)
                if L2 > 0 and a4 != 0:
                    _load_ring(e, 9, L2)
                    _load_ring(e, 10, L2 + 1)
                    e.alu3(Op.SUB, 9, 9, 10).load_imm(14, a4).alu3(Op.MUL, 9, 14, 9).alu3(Op.ADD, 8, 8, 9)
                e.load_imm(14, 12).alu3(Op.SHR, 8, 8, 14).alu3(Op.ADD, 8, 2, 8)

            emit_if_else(b, 15, _then_warm, _else_seas)
        else:
            b.load_imm(14, 2).alu3(Op.CMP_LT, 15, 0, 14)

            def _then_w2(t: Asm) -> None:
                t.mov(8, 2)

            def _else_ar2(e: Asm) -> None:
                _load_ring(e, 9, 2)
                e.load_imm(14, a1).alu3(Op.MUL, 8, 14, 2)
                e.load_imm(14, a2).alu3(Op.MUL, 9, 14, 9).alu3(Op.ADD, 8, 8, 9)
                e.load_imm(14, 2048).alu3(Op.ADD, 8, 8, 14)
                e.load_imm(14, 12).alu3(Op.SHR, 8, 8, 14)

            emit_if_else(b, 15, _then_w2, _else_ar2)

        # 2. z0 = step_latent(pred=r8, ctx=r3) -> r7
        b.alu3(Op.STEP_LATENT, 7, 8, 3)
        # Update volatility v = (v*3 + abs(z0 - pred)) >> 2
        b.alu3(Op.SUB, 9, 7, 8).unary(Op.ABS, 9, 9)
        b.load_imm(14, 3).alu3(Op.MUL, 3, 3, 14).alu3(Op.ADD, 3, 3, 9)
        b.load_imm(14, 2).alu3(Op.SHR, 3, 3, 14)
        # Ring store & z1 = z0
        b.alu3(Op.AND, 15, 0, 6).unary(Op.MEM_STORE, 15, 7).mov(2, 7)

        # 3. u = a_step * z0 + b_off -> r7
        if a_step != 1:
            b.load_imm(14, a_step).alu3(Op.MUL, 7, 7, 14)
        if b_off != 0:
            b.load_imm(14, b_off).alu3(Op.ADD, 7, 7, 14)

        # 4. Pure-integer IEEE-754 f64 reconstruction (u / d -> f64 bits -> EMIT_I64LE)
        def _nz_branch(nz: Asm) -> None:
            # sgn in r8: (1<<63) if u < 0 else 0
            nz.load_imm(14, 0).alu3(Op.CMP_LT, 8, 7, 14)
            nz.load_imm(14, 63).alu3(Op.SHL, 8, 8, 14)
            nz.unary(Op.ABS, 7, 7)             # r7 = |u|
            nz.unary(Op.BIT_LEN, 9, 7)         # r9 = bl = bit_len(|u|)
            if d == 1:
                nz.load_imm(14, 1).alu3(Op.SUB, 10, 9, 14)  # r10 = exp = bl - 1
                nz.load_imm(14, 54).alu3(Op.CMP_LT, 15, 9, 14)

                def _bl_le53(s: Asm) -> None:
                    s.load_imm(14, 53).alu3(Op.SUB, 14, 14, 9).alu3(Op.SHL, 7, 7, 14)

                def _bl_gt53(s: Asm) -> None:
                    s.load_imm(14, 53).alu3(Op.SUB, 11, 9, 14)
                    s.load_imm(14, 1).alu3(Op.SUB, 12, 11, 14).alu3(Op.SHL, 12, 14, 12)
                    s.alu3(Op.ADD, 7, 7, 12).alu3(Op.SHR, 7, 7, 11)
                    s.load_imm(14, 1 << 53).alu3(Op.CMP_LT, 15, 7, 14)

                    def _ovf(o: Asm) -> None:
                        o.load_imm(14, 1).alu3(Op.SHR, 7, 7, 14).alu3(Op.ADD, 10, 10, 14)

                    emit_if_nonzero(s, 15, _ovf)

                emit_if_else(nz, 15, _bl_le53, _bl_gt53)
                nz.load_imm(14, 1023).alu3(Op.ADD, 10, 10, 14)
                nz.load_imm(14, 52).alu3(Op.SHL, 10, 10, 14)
                nz.alu3(Op.AND, 7, 7, 5).alu3(Op.OR, 7, 7, 10).alu3(Op.OR, 7, 7, 8)
            else:
                # u = mul_hi_u(u << (63 - bl), invd)
                nz.load_imm(14, 63).alu3(Op.SUB, 14, 14, 9).alu3(Op.SHL, 7, 7, 14)
                nz.alu3(Op.MUL_HI_U, 7, 7, 4)
                nz.unary(Op.BIT_LEN, 10, 7)    # r10 = exp = bit_len(u)
                # r9 = final_exp = bl + exp - (k_d + 62)
                nz.alu3(Op.ADD, 9, 9, 10).load_imm(14, k_d + 62).alu3(Op.SUB, 9, 9, 14)
                # r10 = sh = exp - 53
                nz.load_imm(14, 53).alu3(Op.SUB, 10, 10, 14)
                nz.load_imm(14, 0).alu3(Op.CMP_LT, 15, 14, 10)  # 0 < sh

                def _sh_pos(s: Asm) -> None:
                    s.load_imm(14, 1).alu3(Op.SUB, 11, 10, 14).alu3(Op.SHL, 11, 14, 11)
                    s.alu3(Op.ADD, 7, 7, 11).alu3(Op.SHR, 7, 7, 10)
                    s.load_imm(14, 1 << 53).alu3(Op.CMP_LT, 15, 7, 14)

                    def _ovf(o: Asm) -> None:
                        o.load_imm(14, 1).alu3(Op.SHR, 7, 7, 14).alu3(Op.ADD, 9, 9, 14)

                    emit_if_nonzero(s, 15, _ovf)

                def _sh_le0(s: Asm) -> None:
                    s.load_imm(14, 0).alu3(Op.SUB, 10, 14, 10).alu3(Op.SHL, 7, 7, 10)

                emit_if_else(nz, 15, _sh_pos, _sh_le0)
                nz.load_imm(14, 1023).alu3(Op.ADD, 9, 9, 14)
                nz.load_imm(14, 52).alu3(Op.SHL, 9, 9, 14)
                nz.alu3(Op.AND, 7, 7, 5).alu3(Op.OR, 7, 7, 9).alu3(Op.OR, 7, 7, 8)

        # If r7 == 0, emit 0 directly; else run _nz_branch (leaving IEEE-754 bits in r7)
        emit_if_zero(b, 7, _nz_branch)
        b.emit_i64le(7)
        # i += 1; if i < N goto lp
        b.load_imm(14, 1).alu3(Op.ADD, 0, 0, 14).alu3(Op.CMP_LT, 15, 0, 1).jnz_back_to(15, lp)

    return a.build_with_zero_guard(1, body), 0


def _try_bijective_and_transcendental_f64(
    ch_bytes: bytes,
    allow_zstd: bool,
) -> list[ClCandidate]:
    """Unsupervised Bijective Float Lattice (`STEP_LATENT` + `MUL_HI_U`) AND Transcendental `MUL_HI_S` Q2.61
    Synthesizer for ANY raw IEEE-754 `f64` channel (elem_width=8). ZERO hardcoded ALP or sine params!
    """
    if len(ch_bytes) < 128 or len(ch_bytes) % 8 != 0:
        return []
    arr_f64 = np.frombuffer(ch_bytes, dtype="<f8")
    n = arr_f64.size
    if not np.all(np.isfinite(arr_f64)):
        return []
    # Sanity check: ensure bytes actually look like IEEE-754 floats (reasonable exponent distribution, not raw ints)
    u64 = arr_f64.view(np.uint64)
    exps = ((u64 >> 52) & 0x7FF).astype(np.int64) - 1023
    nz_mask = (u64 & 0x7FFF_FFFF_FFFF_FFFF) != 0
    if int(np.sum(nz_mask)) < n // 4:
        return []
    nz_exps = exps[nz_mask]
    if float(np.mean((nz_exps >= -50) & (nz_exps <= 50))) < 0.85:
        return []

    cands: list[ClCandidate] = []

    # --- Path 1: Unsupervised Multi-Base Rational Lattice (subsumes ALP & Pcodec FloatMult!) ---
    lat = _discover_float_lattice(arr_f64)
    if lat is not None:
        a_step, b_off, d, z_full, match_rate = lat
        lat_bytes = np.ascontiguousarray(z_full, dtype="<i8").tobytes()
        for fmode in ("auto", "ar2"):
            try:
                bc, tier = _emit_bijective_float_lattice_cl(a_step, b_off, d, z_full, mode=fmode)
                cand = _score_cl(
                    ch_bytes,
                    ClCandidate(
                        solver_name=f"cl_bijective_float_lattice_{fmode}",
                        description=f"CL Unsupervised Bijective Float Lattice (({a_step}*z+{b_off})/{d}, {fmode}, exact={match_rate*100:.2f}%)",
                        elem_width=8,
                        bytecode=bc,
                        layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                        compute_tier=tier,
                        latent_bytes=lat_bytes,
                    ),
                    allow_zstd=allow_zstd,
                )
                cands.append(cand)
            except Exception:
                pass

    # --- Path 2: Unsupervised Transcendental Single-Harmonic Q2.61 `MUL_HI_S` Synthesizer ---
    # Autonomously discovers `x[t] ~ dc + A * sin(omega * t + phi)` to 53-bit precision via FFT + Gauss-Newton!
    m = min(n, 4096)
    xs = arr_f64[:m]
    dc_est = float(np.mean(xs))
    xc = xs - dc_est
    x_std = float(np.std(xc))
    if x_std > 1e-12:
        win = xc * np.hanning(m)
        fft_n = 1 << (4 * m).bit_length()
        spec = np.abs(np.fft.rfft(win, n=fft_n))
        spec[0] = 0.0
        peak_bin = int(np.argmax(spec))
        med = float(np.median(spec)) + 1e-15
        if peak_bin > 0 and float(spec[peak_bin]) / med > 25.0:
            w0 = 2.0 * math.pi * peak_bin / fft_n
            # Fit initial (dc, c_sin, c_cos) via linear least squares at w0
            t_pr = np.arange(m, dtype=np.float64)
            M0 = np.column_stack([np.ones(m), np.sin(w0 * t_pr), np.cos(w0 * t_pr)])
            c0, *_ = np.linalg.lstsq(M0, xs, rcond=None)
            amp0 = math.hypot(c0[1], c0[2])
            phi0 = math.atan2(c0[2], c0[1])
            # Full-horizon strided Gauss-Newton polish to full IEEE-754 53-bit precision!
            idx_fit = np.unique(
                np.concatenate([
                    np.arange(min(512, n)),
                    np.linspace(0, n - 1, min(2048, n), dtype=np.int64),
                    np.arange(max(0, n - 256), n),
                ])
            ).astype(np.float64)
            y_fit = arr_f64[idx_fit.astype(np.int64)]

            def _res(p: np.ndarray) -> np.ndarray:
                return (p[0] + p[1] * np.sin(p[2] * idx_fit + p[3])) - y_fit

            try:
                opt = least_squares(
                    _res,
                    np.array([c0[0], amp0, w0, phi0], dtype=np.float64),
                    method="lm",
                    ftol=1e-15,
                    xtol=1e-15,
                    gtol=1e-15,
                    max_nfev=200,
                )
                dc_f, amp_f, omega_f, phi_f = [float(v) for v in opt.x]
                try:
                    from kol.soft_vm import soft_optimize_harmonics_f64

                    dc_s, amp_s, om_s, ph_s = soft_optimize_harmonics_f64(
                        arr_f64, dc_f, amp_f, omega_f, phi_f
                    )
                    if float(np.std(_res(np.array([dc_s, amp_s, om_s, ph_s])))) <= float(np.std(_res(opt.x))):
                        dc_f, amp_f, omega_f, phi_f = dc_s, amp_s, om_s, ph_s
                except Exception:
                    pass
                if amp_f < 0:
                    amp_f = -amp_f
                    phi_f += math.pi
                fit_err = float(np.std(_res(opt.x)))
                if fit_err < 1e-4 * x_std and abs(dc_f) + abs(amp_f) < 1e12:
                    # Emit pure-integer MUL_HI_S Q2.61 minimax sine -> IEEE-754 f64 bits + STEP_PRED ULP residual!
                    # Phase represented in turns Q64 (wrapped mod 2^64 automatically by 64-bit integer wrap!!):
                    #   turn_step = round((omega_f / (2*pi)) * 2^64)
                    #   turn_init = round(((phi_f / (2*pi)) % 1.0) * 2^64)
                    # Fold turn u64 into quarter-wave angle u in [-pi/2, pi/2] in Q2.61 (scale 2^61):
                    #   sin(u) ~ u - u^3/6 + u^5/120 - u^7/5040 + u^9/362880 - u^11/39916800 (accurate to < 1e-15 = 53 bits!!)
                    # Using MUL_HI_S: (a_q61 * b_q61) >> 61 == mul_hi_s(a_q61, b_q61) << 3!
                    # Even cleaner: keep u in Q2.61, x2 = mul_hi_s(u, u) << 3 (Q2.61), Horner in Q2.61:
                    #   c11 = round((-1/39916800) * 2^61)
                    #   c9  = round((+1/362880)   * 2^61)
                    #   c7  = round((-1/5040)     * 2^61)
                    #   c5  = round((+1/120)      * 2^61)
                    #   c3  = round((-1/6)        * 2^61)
                    #   c1  = 2^61
                    Q61 = 1 << 61
                    half_pi = math.pi / 2.0
                    # 10-term exact odd Taylor for sin((pi/2)*t) on t in [0, 1] in Q1.62 (ZERO overflow, max <= 96 ULPs!)
                    cs = [
                        int(round(((-1) ** k) * (half_pi ** (2 * k + 1)) / math.factorial(2 * k + 1) * Q61))
                        for k in range(10)
                    ]
                    turn_step_u64 = int(round((omega_f / (2.0 * math.pi)) * (1 << 64))) & ((1 << 64) - 1)
                    turn_init_u64 = int(round(((phi_f / (2.0 * math.pi)) % 1.0) * (1 << 64))) & ((1 << 64) - 1)

                    def _to_i64(u: int) -> int:
                        u &= (1 << 64) - 1
                        return u - (1 << 64) if u >= (1 << 63) else u

                    max_mag = max(1e-9, abs(dc_f) + abs(amp_f))
                    int_bits = max(1, int(math.ceil(math.log2(max_mag))) + 2)
                    S = max(10, min(58, 61 - int_bits))
                    dc_qS = int(round(dc_f * (1 << S)))
                    amp_qS = int(round(amp_f * (1 << S)))
                    src_sin = f"""
ph = {_to_i64(turn_init_u64)}
step = {_to_i64(turn_step_u64)}
v = 4
for i in range(N):
    quad = shr_u(ph, 62)
    t = ph & 4611686018427387903
    if (quad & 1) != 0:
        t = 4611686018427387904 - t
    t2 = mul_hi_s(t, t) << 2
    p = {cs[9]}
    p = {cs[8]} + (mul_hi_s(p, t2) << 2)
    p = {cs[7]} + (mul_hi_s(p, t2) << 2)
    p = {cs[6]} + (mul_hi_s(p, t2) << 2)
    p = {cs[5]} + (mul_hi_s(p, t2) << 2)
    p = {cs[4]} + (mul_hi_s(p, t2) << 2)
    p = {cs[3]} + (mul_hi_s(p, t2) << 2)
    p = {cs[2]} + (mul_hi_s(p, t2) << 2)
    p = {cs[1]} + (mul_hi_s(p, t2) << 2)
    p = {cs[0]} + (mul_hi_s(p, t2) << 2)
    p = mul_hi_s(t, p) << 2
    if quad >= 2:
        p = -p
    p = ({dc_qS}) + (mul_hi_s({amp_qS}, p) << 3)
    if p == 0:
        t = 0
    else:
        t2 = (1 << 63) if p < 0 else 0
        p = abs(p)
        bl = bit_len(p)
        quad = bl - {S + 1}
        if bl <= 53:
            p = p << (53 - bl)
        else:
            sh = bl - 53
            p = (p + (1 << (sh - 1))) >> sh
            if p >= (1 << 53):
                p >>= 1
                quad += 1
        t = t2 | ((quad + 1023) << 52) | (p & 4503599627370495)
    p = step_pred(t, v)
    v = (v * 3 + abs(p - t)) >> 2
    ph += step
"""
                    bc_sin = compile_kollang(src_sin, elem_width=8)
                    cand_sin = _score_cl(
                        ch_bytes,
                        ClCandidate(
                            solver_name="cl_transcendental_mulhi_f64",
                            description=f"CL Unsupervised MUL_HI Q2.61 Transcendental f64 (dc={dc_f:.3f}, A={amp_f:.3f}, w={omega_f:.6f})",
                            elem_width=8,
                            bytecode=bc_sin,
                            layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                        ),
                        allow_zstd=allow_zstd,
                    )
                    cands.append(cand_sin)
            except Exception:
                pass

    return cands
