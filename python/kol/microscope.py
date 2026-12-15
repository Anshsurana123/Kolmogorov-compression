"""Stage 2: Deterministic 10-Instrument Signal & Structure Microscope + 2ms Early-Exit Gate.

10-Instrument Mathematical Diagnostic Panel:
  1. Core Finite-Difference, Volatility & Lag-1 Autocorrelation Profile
  2. Fourier Spectral Peak & SNR Analyzer (rfft)
  3. Fast Walsh-Hadamard Transform (WHT) & Dyadic Shift-XOR Smoothness Ratio
  4. Berlekamp-Massey over F_2 (minimal LFSR) & Z/2^32Z Linear Recurrence Order
  5. Matrix Pencil / ESPRIT Super-Resolution Frequency & Damping Poles (e^{-a*t} cos(w*t + phi))
  6. LLL Integer-Relation Lattice Reduction & Robust Difference-GCD Lattice Detector
  7. Directed Transfer Entropy (TE) & Conditional Mutual Information Causal DAG
  8. Bit-Plane & Byte-Plane Mutual Information Matrix + Hidden Byte-Stride Periodicity
  9. Modulo / Wrap-Jump & Periodic Sawtooth Step Detector (recovers arbitrary M & step a)
 10. Changepoint & Local Regime Volatility Contrast Profile
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Optional, Sequence

import numpy as np


def shannon_entropy_bytes(data: bytes) -> float:
    if not data:
        return 0.0
    arr = np.frombuffer(data, dtype=np.uint8)
    counts = np.bincount(arr, minlength=256)
    probs = counts[counts > 0] / arr.size
    return float(-np.sum(probs * np.log2(probs)))


def _solve_lcg_mod_pow2(u_vals: np.ndarray, bits: int) -> Optional[tuple[int, int, int]]:
    """RANSAC + 2-adic exact solver for `x[i+1] = (a * x[i] + c) mod 2^bits`.

    Survives sparse bitflips (including corruption at index 0!) by scanning candidate anchors
    and backtracking `x0` when `a` is odd.
    """
    n_u = u_vals.size
    if n_u < 6:
        return None
    m = 1 << bits
    mask = m - 1
    u = [int(v) & mask for v in u_vals[: min(n_u, 64)]]
    lim = len(u)

    # Scan candidate anchor indices so a bitflip at i=0 doesn't break detection (22a).
    for start in range(min(32, lim - 3)):
        d0 = (u[start + 1] - u[start]) & mask
        d1 = (u[start + 2] - u[start + 1]) & mask
        if d0 == 0:
            continue
        tz = (d0 & -d0).bit_length() - 1
        if tz >= min(16, bits - 4):
            continue
        if (d1 & ((1 << tz) - 1)) != 0:
            continue

        red_mod = m >> tz
        d0_odd = d0 >> tz
        d1_red = d1 >> tz
        a_base = (d1_red * pow(d0_odd, -1, red_mod)) % red_mod

        limit_k = min(1 << tz, 64)
        for k in range(limit_k):
            a = (a_base + k * red_mod) & mask
            c = (u[start + 1] - a * u[start]) & mask

            # Fast check on next element after anchor before full scan
            if start + 3 < lim and ((a * u[start + 2] + c) & mask) != u[start + 3]:
                continue

            # Backtrack x0 if anchor started after index 0
            if start == 0:
                x0 = u[0]
            elif (a & 1) == 1:
                a_inv = pow(a, -1, m)
                st_b = u[start]
                for _ in range(start):
                    st_b = ((st_b - c) * a_inv) & mask
                x0 = st_b
            else:
                x0 = u[0]

            # Verify forward over the full 64-element window
            st = x0
            matches = 0
            for idx in range(lim):
                if st == u[idx]:
                    matches += 1
                st = (a * st + c) & mask
            if matches >= max(6, int(0.85 * lim)):
                return (x0, a, c)
    return None


def try_detect_lcg_u32(vals: np.ndarray) -> Optional[tuple[int, int, int]]:
    """Fast (<0.3 ms) RANSAC + 2-adic exact solver for `x[i+1] = (a * x[i] + c) mod 2^32`."""
    return _solve_lcg_mod_pow2(vals.astype(np.uint64), 32)


def try_detect_lcg_u32_ext(vals: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    """Detect 32-bit LCG mod 2^32 OR 31-bit LCG mod 2^31 (glibc), returning `(x0, a, c, mask)`."""
    res32 = _solve_lcg_mod_pow2(vals.astype(np.uint64), 32)
    if res32 is not None:
        return (res32[0], res32[1], res32[2], 0xFFFF_FFFF)
    # Check 31-bit modulus if all sampled elements fit in 0..2^31-1
    sample = vals[: min(vals.size, 64)].astype(np.uint64) & 0xFFFF_FFFF
    if sample.size >= 6 and int(np.max(sample)) < (1 << 31):
        res31 = _solve_lcg_mod_pow2(sample, 31)
        if res31 is not None:
            return (res31[0], res31[1], res31[2], 0x7FFF_FFFF)
    return None


def try_detect_lcg_u64(vals: np.ndarray) -> Optional[tuple[int, int, int]]:
    """Fast RANSAC + 2-adic exact solver for `x[i+1] = (a * x[i] + c) mod 2^64`."""
    return _solve_lcg_mod_pow2(vals.astype(np.uint64), 64)


def _signed_mod(v: int, mod: int) -> int:
    v %= mod
    return v - mod if v > (mod // 2) else v


def try_detect_rec2_u32(vals: np.ndarray) -> Optional[tuple[int, int, int, int, int]]:
    """Fast RANSAC + 2-adic exact solver for order-2 recurrence `x[i] = (alpha*x[i-1] + beta*x[i-2] + gamma) mod 2^32`.

    Handles BOTH odd and even determinants (e.g., `2 * Fib(n) mod 2^32` where `det` is divisible by 4!)
    and survives corrupted prefix samples.
    """
    if vals.size < 8:
        return None
    m = 1 << 32
    mask = m - 1
    u = [int(v) & mask for v in vals[: min(vals.size, 48)].astype(np.uint64)]
    lim = len(u)

    def _verify_and_backtrack(start: int, alpha: int, beta: int, gamma: int) -> Optional[tuple[int, int, int, int, int]]:
        # Backtrack (x0, x1) from (u[start], u[start+1]) if start > 0 and beta is odd
        if start == 0:
            x0, x1 = u[0], u[1]
        elif (beta & 1) == 1:
            b_inv = pow(beta & mask, -1, m)
            p2, p1 = u[start], u[start + 1]
            for _ in range(start):
                prev = ((p1 - alpha * p2 - gamma) * b_inv) & mask
                p1, p2 = p2, prev
            x0, x1 = p2, p1
        else:
            x0, x1 = u[0], u[1]

        p2, p1 = x0, x1
        matches = (1 if p2 == u[0] else 0) + (1 if p1 == u[1] else 0)
        for idx in range(2, lim):
            nxt = (alpha * p1 + beta * p2 + gamma) & mask
            if nxt == u[idx]:
                matches += 1
            p2, p1 = p1, nxt
        if matches >= max(6, int(0.85 * lim)):
            return (x0, x1, int(alpha), int(beta), int(gamma))
        return None

    # 1. Homogeneous (gamma = 0) with 2-adic determinant reduction
    for start in range(min(16, lim - 4)):
        a11, a12, b1 = u[start + 1], u[start], u[start + 2]
        a21, a22, b2 = u[start + 2], u[start + 1], u[start + 3]
        det = (a11 * a22 - a12 * a21) & mask
        if det == 0:
            continue
        tz = (det & -det).bit_length() - 1
        if tz > 12:
            continue
        num_a = (b1 * a22 - a12 * b2) & mask
        num_b = (a11 * b2 - b1 * a21) & mask
        if (num_a & ((1 << tz) - 1)) != 0 or (num_b & ((1 << tz) - 1)) != 0:
            continue
        red_mod = m >> tz
        inv_det = pow(det >> tz, -1, red_mod)
        a_base = ((num_a >> tz) * inv_det) % red_mod
        b_base = ((num_b >> tz) * inv_det) % red_mod

        # Try canonical minimal-magnitude signed solution first (handles even Fib immediately!)
        res = _verify_and_backtrack(start, _signed_mod(a_base, red_mod), _signed_mod(b_base, red_mod), 0)
        if res is not None:
            return res
        # For small 2-adic valuation (tz <= 3), test all modular lifts
        if 0 < tz <= 3:
            step_lim = 1 << tz
            for ka in range(step_lim):
                alpha = _signed_mod(a_base + ka * red_mod, m)
                for kb in range(step_lim):
                    beta = _signed_mod(b_base + kb * red_mod, m)
                    res = _verify_and_backtrack(start, alpha, beta, 0)
                    if res is not None:
                        return res

    # 2. Affine recurrences via first differences (eliminating gamma) with 2-adic reduction
    diffs = [(u[i + 1] - u[i]) & mask for i in range(lim - 1)]
    for start in range(min(10, len(diffs) - 4)):
        a11, a12, b1 = diffs[start + 1], diffs[start], diffs[start + 2]
        a21, a22, b2 = diffs[start + 2], diffs[start + 1], diffs[start + 3]
        det = (a11 * a22 - a12 * a21) & mask
        if det == 0:
            continue
        tz = (det & -det).bit_length() - 1
        if tz > 12:
            continue
        num_a = (b1 * a22 - a12 * b2) & mask
        num_b = (a11 * b2 - b1 * a21) & mask
        if (num_a & ((1 << tz) - 1)) != 0 or (num_b & ((1 << tz) - 1)) != 0:
            continue
        red_mod = m >> tz
        inv_det = pow(det >> tz, -1, red_mod)
        alpha = _signed_mod(((num_a >> tz) * inv_det) % red_mod, red_mod)
        beta = _signed_mod(((num_b >> tz) * inv_det) % red_mod, red_mod)
        gamma = _signed_mod((u[start + 2] - alpha * u[start + 1] - beta * u[start]) & mask, m)
        res = _verify_and_backtrack(start, alpha, beta, gamma)
        if res is not None:
            return res

    return None


def _detect_change_points(f: np.ndarray, max_points: int = 3) -> list[int]:
    """Fast O(N) sliding-slope / sliding-mean change-point detector (returns candidate indices)."""
    n = f.size
    if n < 128:
        return []
    # Work on decimated window if very large
    step = max(1, n // 4096)
    s = f[::step]
    m = s.size
    if m < 64:
        return []
    w = max(16, min(64, m // 12))
    # Compare local mean AND local slope before vs after index i
    d1 = np.diff(s)
    cs_v = np.concatenate([[0.0], np.cumsum(s)])
    cs_d = np.concatenate([[0.0], np.cumsum(d1)])
    # Mean jump score
    left_v = (cs_v[w : m - w] - cs_v[: m - 2 * w]) / float(w)
    right_v = (cs_v[2 * w : m] - cs_v[w : m - w]) / float(w)
    jump_v = np.abs(right_v - left_v)
    std_v = float(np.std(s)) + 1e-9
    # Slope jump score
    m_d = d1.size
    left_d = (cs_d[w : m_d - w] - cs_d[: m_d - 2 * w]) / float(w)
    right_d = (cs_d[2 * w : m_d] - cs_d[w : m_d - w]) / float(w)
    jump_d = np.abs(right_d - left_d)
    mad_d = float(np.median(np.abs(d1 - np.median(d1)))) + 1e-6

    score = np.maximum(jump_v[: jump_d.size] / std_v, jump_d / (6.0 * mad_d + 1e-6))
    med_sc = float(np.median(score)) + 1e-6
    peaks: list[int] = []
    work = score.copy()
    for _ in range(max_points):
        k = int(np.argmax(work))
        if work[k] < max(2.0, 5.0 * med_sc):
            break
        orig_idx = int((k + w) * step)
        peaks.append(orig_idx)
        lo = max(0, k - 2 * w)
        hi = min(work.size, k + 2 * w)
        work[lo:hi] = 0.0
    peaks.sort()
    return peaks


def _detect_mod_period(arr: np.ndarray) -> Optional[int]:
    """Detect exact or near-exact periodic wrap/modulo period P in 2..=512 (e.g., `2200 + i % 100`)."""
    n = arr.size
    if n < 32:
        return None
    sub = arr[: min(n, 2048)].astype(np.int64)
    if int(np.min(sub)) == int(np.max(sub)):
        return None
    # Check candidate periods where sub[p:] == sub[:-p] holds for >= 95% of entries
    max_p = min(512, sub.size // 3)
    for p in range(2, max_p + 1):
        eq = int(np.sum(sub[p:] == sub[:-p]))
        if eq >= int(0.95 * (sub.size - p)):
            return p
    return None


# ==================== INSTRUMENTS 3..10 (PHASE 1 / v0.3) ====================


def walsh_hadamard_spectrum(arr: np.ndarray, max_pow2: int = 512) -> dict:
    """Instrument 3: Fast Walsh-Hadamard Transform (WHT) & Dyadic Shift-XOR Smoothness Ratio.

    Exposes XOR/bitwise/dyadic spectral laws invisible in Fourier space (`O(L log L)` vectorized).
    """
    n = int(arr.size)
    if n < 16:
        return {
            "wht_peak_snr": 0.0,
            "wht_top_sequencies": [],
            "best_shift_xor_k": None,
            "best_shift_xor_ratio": 1.0,
        }
    # Largest power of 2 <= min(n, max_pow2)
    L = 1 << (min(n, max_pow2).bit_length() - 1)
    x = arr[:L].astype(np.float64)
    x = x - float(np.mean(x))
    wht_snr = 0.0
    top_seq: list[tuple[int, float]] = []
    if float(np.std(x)) > 1e-9:
        h = x.copy()
        step = 1
        while step < L:
            h2 = h.reshape(-1, 2 * step)
            a = h2[:, :step].copy()
            b = h2[:, step:].copy()
            h2[:, :step] = a + b
            h2[:, step:] = a - b
            step <<= 1
        mag = np.abs(h) / float(L)
        mag[0] = 0.0
        med = float(np.median(mag)) + 1e-9
        peak_k = int(np.argmax(mag))
        wht_snr = float(mag[peak_k] / med)
        for k in np.argsort(mag)[-3:][::-1]:
            if int(k) > 0 and mag[k] > 0:
                top_seq.append((int(k), round(float(mag[k]), 3)))

    # Domain-agnostic dyadic shift-XOR smoothness diagnostic: compare MAD(d1((x - x0) ^ (i >> k))) vs MAD(d1(x))
    m = min(n, 2048)
    sub_i = np.arange(m, dtype=np.int64)
    sub_x = arr[:m].astype(np.int64)
    base_d1 = np.diff(sub_x)
    base_mad = float(np.median(np.abs(base_d1 - np.median(base_d1)))) + 1.0
    # Also test centered (sub_x - sub_x[0]) so additive offsets do not obscure bitwise XOR carries!
    x0 = int(sub_x[0])
    centered = sub_x - x0
    best_k: Optional[int] = None
    best_ratio = 1.0
    for k in range(0, 9):
        sh = sub_i >> k
        for cand_x in (sub_x ^ sh, centered ^ sh):
            cd = np.diff(cand_x)
            cmad = float(np.median(np.abs(cd - np.median(cd)))) + 1.0
            ratio = cmad / base_mad
            if ratio < best_ratio:
                best_ratio = ratio
                best_k = k

    return {
        "wht_peak_snr": round(wht_snr, 2),
        "wht_top_sequencies": top_seq,
        "best_shift_xor_k": best_k,
        "best_shift_xor_ratio": round(best_ratio, 4),
    }


def berlekamp_massey_f2(bits: Sequence[int]) -> dict:
    """Instrument 4a: Exact Berlekamp-Massey over GF(2) returning minimal LFSR complexity & feedback taps."""
    s = [int(b) & 1 for b in bits]
    n = len(s)
    if n < 8:
        return {"linear_complexity": 0, "taps": [], "verified_exact_pct": 0.0, "is_low_order_lfsr": False}

    # Fit on prefix of length <= 192, verify on remainder (or full sequence)
    fit_n = min(n, 192)
    c = [0] * fit_n
    b = [0] * fit_n
    c[0] = 1
    b[0] = 1
    L = 0
    m = -1
    for i in range(fit_n):
        d = s[i]
        for j in range(1, L + 1):
            d ^= c[j] & s[i - j]
        if d == 1:
            t = c.copy()
            shift = i - m
            for j in range(fit_n - shift):
                c[j + shift] ^= b[j]
            if 2 * L <= i:
                L = i + 1 - L
                m = i
                b = t
    taps = [j for j in range(1, L + 1) if c[j] == 1]

    # Verify generated bitstream across full `s`
    exact = L
    if L == 0:
        exact = sum(1 for v in s if v == 0)
    else:
        for i in range(L, n):
            pred = 0
            for t_idx in taps:
                pred ^= s[i - t_idx]
            if pred == s[i]:
                exact += 1
    exact_pct = (100.0 * exact / n) if n > 0 else 0.0
    is_lfsr = (1 <= L <= min(32, fit_n // 3)) and (exact_pct >= 98.0)
    return {
        "linear_complexity": int(L),
        "taps": taps[:16],
        "verified_exact_pct": round(exact_pct, 2),
        "is_low_order_lfsr": is_lfsr,
    }


def berlekamp_massey_z32_order(arr: np.ndarray, max_order: int = 4) -> dict:
    """Instrument 4b: Minimal linear recurrence order over Z/2^32Z (generalizing LCG/Rec2 up to order 4) + F_2 LSB."""
    n = int(arr.size)
    if n < 12:
        return {"z32_order": None, "f2_lsb": berlekamp_massey_f2([])}

    # Check F_2 Berlekamp-Massey on LSBs of first 256 elements (or bit-plane with highest variance)
    sub = arr[: min(n, 256)].astype(np.int64)
    lsb_bits = [int(v & 1) for v in sub]
    f2_res = berlekamp_massey_f2(lsb_bits)
    # If LSB is trivial (all 0/1), probe lowest non-constant bit-plane
    if f2_res["linear_complexity"] <= 1 and n >= 16:
        for bp in range(1, 16):
            bp_bits = [int((int(v) >> bp) & 1) for v in sub]
            if len(set(bp_bits)) == 2:
                f2_res = berlekamp_massey_f2(bp_bits)
                f2_res["bit_plane"] = bp
                break

    # Check exact order-1 (LCG) and order-2 (Rec2) first, then order 3..max_order via integer Hankel nullspace
    u32 = (arr[: min(n, 64)].astype(np.int64) & 0xFFFF_FFFF).astype(np.uint32)
    z32_order: Optional[int] = None
    if try_detect_lcg_u32_ext(u32) is not None:
        z32_order = 1
    elif try_detect_rec2_u32(u32) is not None:
        z32_order = 2
    elif n >= 20:
        # Check exact integer linear recurrence x[t] = sum_{k=1..d} a_k x[t-k] (mod 2^32) for d = 3..max_order
        # using floating-point least-squares on signed values + exact mod 2^32 verification
        xs = arr[: min(n, 48)].astype(np.float64)
        u_list = [int(v) & 0xFFFF_FFFF for v in arr[: min(n, 48)].astype(np.int64)]
        for d in range(3, max_order + 1):
            rows = min(24, len(xs) - d)
            if rows <= d + 2:
                break
            H = np.column_stack([xs[d - k : d - k + rows] for k in range(1, d + 1)])
            rhs = xs[d : d + rows]
            try:
                coef, *_ = np.linalg.lstsq(H, rhs, rcond=None)
            except np.linalg.LinAlgError:
                continue
            ci = [int(round(float(v))) for v in coef]
            if all(abs(c) <= 10000 for c in ci) and any(c != 0 for c in ci):
                matches = 0
                total_chk = len(u_list) - d
                for t in range(d, len(u_list)):
                    pred = sum(ci[k] * u_list[t - 1 - k] for k in range(d)) & 0xFFFF_FFFF
                    if pred == u_list[t]:
                        matches += 1
                if matches >= max(6, int(0.90 * total_chk)):
                    z32_order = d
                    break

    return {"z32_order": z32_order, "f2_lsb": f2_res}


def matrix_pencil_poles(arr: np.ndarray, max_samples: int = 96, max_poles: int = 4) -> list[dict]:
    """Instrument 5: Matrix Pencil / ESPRIT super-resolution frequency & damping estimator.

    Recovers continuous frequencies `omega` and exponential damping rates `alpha`
    for sums of damped sinusoids `e^{-alpha * t} cos(omega * t + phi)`, breaking FFT bin-leakage limits.
    """
    n = int(arr.size)
    if n < 24:
        return []
    m = min(n, max_samples)
    y = arr[:m].astype(np.float64)
    y = y - float(np.mean(y))
    std = float(np.std(y))
    if std < 1e-9:
        return []
    y = y / std

    L = max(6, min(m // 3, 28))
    rows = m - L
    if rows <= L:
        return []
    # Build (rows x (L+1)) Hankel matrix
    idx = np.arange(rows)[:, None] + np.arange(L + 1)[None, :]
    H = y[idx]
    try:
        U, s, _ = np.linalg.svd(H, full_matrices=False)
    except np.linalg.LinAlgError:
        return []
    if s.size == 0 or s[0] < 1e-9:
        return []

    # Determine signal subspace rank M (up to 2 * max_poles for complex conjugate pairs)
    rank = int(np.sum(s > 0.03 * s[0]))
    rank = max(1, min(rank, 2 * max_poles, rows - 2, L - 1))
    Us = U[:, :rank]
    U1 = Us[:-1, :]
    U2 = Us[1:, :]
    try:
        psi, *_ = np.linalg.lstsq(U1, U2, rcond=None)
        eigvals = np.linalg.eigvals(psi)
    except np.linalg.LinAlgError:
        return []

    poles: list[dict] = []
    seen_omegas: list[float] = []
    for z in eigvals:
        mag = float(abs(z))
        if not (0.2 < mag < 5.0):
            continue
        omega = float(abs(math.atan2(z.imag, z.real)))
        alpha = float(-math.log(mag))
        # Deduplicate conjugate pairs (same |omega|, alpha)
        if any(abs(omega - w0) < 1e-3 for w0 in seen_omegas):
            continue
        seen_omegas.append(omega)
        poles.append({"omega": round(omega, 6), "alpha": round(alpha, 6), "radius": round(mag, 5)})
    poles.sort(key=lambda p: abs(p["alpha"]))
    return poles[:max_poles]


def lll_reduce(basis: np.ndarray, delta: float = 0.75, max_iters: int = 200) -> np.ndarray:
    """Instrument 6a: Textbook Lenstra-Lenstra-Lovász (LLL) lattice basis reduction (`delta = 3/4`).

    Each row of `basis` is a basis vector in R^d; returns reduced integer/float basis.
    """
    B = np.array(basis, dtype=np.float64, copy=True)
    m = B.shape[0]
    if m <= 1:
        return B

    def _gram_schmidt(mat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        ortho = np.zeros_like(mat)
        mu = np.eye(m, dtype=np.float64)
        norms = np.zeros(m, dtype=np.float64)
        for i in range(m):
            v = mat[i].copy()
            for j in range(i):
                if norms[j] > 1e-18:
                    mu[i, j] = float(np.dot(mat[i], ortho[j]) / norms[j])
                    v = v - mu[i, j] * ortho[j]
            ortho[i] = v
            norms[i] = float(np.dot(v, v))
        return ortho, mu, norms

    ortho, mu, norms = _gram_schmidt(B)
    k = 1
    iters = 0
    while k < m and iters < max_iters:
        iters += 1
        # Size-reduce B[k] against B[j] for j = k-1 .. 0
        for j in range(k - 1, -1, -1):
            if abs(mu[k, j]) > 0.5:
                q = round(float(mu[k, j]))
                if q != 0:
                    B[k] -= q * B[j]
                    ortho, mu, norms = _gram_schmidt(B)
        # Lovász condition
        if norms[k] >= (delta - mu[k, k - 1] ** 2) * norms[k - 1]:
            k += 1
        else:
            B[[k, k - 1]] = B[[k - 1, k]]
            ortho, mu, norms = _gram_schmidt(B)
            k = max(k - 1, 1)
    return B


def detect_diff_gcd_lattice(arr: np.ndarray) -> dict:
    """Instrument 6b: Robust Difference-GCD & Rational Scaling Lattice detector (discovers `IntMult` lattices)."""
    n = int(arr.size)
    if n < 8:
        return {"diff_gcd": 1, "inlier_frac": 0.0, "suggested_lattice_scale": None}
    sub = arr[: min(n, 4096)].astype(np.int64)
    diffs = np.abs(np.diff(sub))
    nz = diffs[diffs > 0]
    if nz.size == 0:
        return {"diff_gcd": 0, "inlier_frac": 1.0, "suggested_lattice_scale": None}

    # Exact GCD across all non-zero diffs
    exact_gcd = int(np.gcd.reduce(nz))
    if exact_gcd > 1:
        return {"diff_gcd": exact_gcd, "inlier_frac": 1.0, "suggested_lattice_scale": exact_gcd}

    # Robust GCD: check if >= 90% of non-zero differences share a common factor (survives sparse exceptions!)
    # Sample pairwise GCDs of adjacent non-zero differences to discover dominant divisor
    sample_nz = nz[: min(nz.size, 512)]
    cand_gcds: dict[int, int] = {}
    for k in range(sample_nz.size - 1):
        g = math.gcd(int(sample_nz[k]), int(sample_nz[k + 1]))
        if 2 <= g <= 100000:
            cand_gcds[g] = cand_gcds.get(g, 0) + 1
    best_g = 1
    best_frac = 0.0
    for g in sorted(cand_gcds, key=lambda x: (-cand_gcds[x], -x))[:6]:
        frac = float(np.mean((nz % g) == 0))
        if frac >= 0.90 and (frac > best_frac or (abs(frac - best_frac) < 1e-6 and g > best_g)):
            best_g = g
            best_frac = frac
    return {
        "diff_gcd": best_g,
        "inlier_frac": round(best_frac, 4),
        "suggested_lattice_scale": best_g if best_g > 1 else None,
    }


def detect_integer_relations(values: Sequence[float], scale: float = 1e6, max_coeff: int = 200) -> Optional[list[int]]:
    """Instrument 6c: PSLQ/LLL-style integer linear relation finder for `[v_0, v_1, ..., v_{k-1}]`.

    Finds small non-zero integer vector `c` with `sum(c_i * v_i) ~ 0` via LLL reduction on `[I_k | round(scale * v)]`.
    """
    k = len(values)
    if k < 2 or k > 8:
        return None
    vec = np.array(values, dtype=np.float64)
    if not np.all(np.isfinite(vec)) or float(np.max(np.abs(vec))) < 1e-12:
        return None
    vec = vec / float(np.max(np.abs(vec)))
    B = np.zeros((k, k + 1), dtype=np.float64)
    for i in range(k):
        B[i, i] = 1.0
        B[i, k] = round(float(vec[i]) * scale)
    R = lll_reduce(B)
    for row in R:
        coeffs = [int(round(float(x))) for x in row[:k]]
        if any(c != 0 for c in coeffs) and all(abs(c) <= max_coeff for c in coeffs):
            err = abs(float(np.dot(coeffs, vec)))
            if err < 1e-4:
                # Normalize sign so first non-zero coefficient is positive
                for c in coeffs:
                    if c != 0:
                        if c < 0:
                            coeffs = [-x for x in coeffs]
                        break
                return coeffs
    return None


def _discretize_bins(arr: np.ndarray, n_bins: int = 16) -> np.ndarray:
    f = arr.astype(np.float64)
    lo, hi = float(np.min(f)), float(np.max(f))
    if hi - lo < 1e-12:
        return np.zeros(f.size, dtype=np.int32)
    # Quantile-spaced edges preserve resolution even with outliers
    qs = np.linspace(0.0, 1.0, n_bins + 1)
    edges = np.unique(np.quantile(f, qs))
    if edges.size <= 2:
        return np.zeros(f.size, dtype=np.int32)
    return np.clip(np.searchsorted(edges[1:-1], f, side="right"), 0, edges.size - 2).astype(np.int32)


def _discrete_entropy(codes: np.ndarray) -> float:
    if codes.size == 0:
        return 0.0
    _, counts = np.unique(codes, return_counts=True)
    p = counts / float(codes.size)
    return float(-np.sum(p * np.log2(p)))


def compute_transfer_entropy_dag(cols: Sequence[np.ndarray], n_bins: int = 12, max_rows: int = 4096) -> dict:
    """Instrument 7: Directed Transfer Entropy & Conditional Mutual Information Causal DAG.

    Computes pairwise lag-1 Transfer Entropy `TE(i -> j) = I(X_{j,t}; X_{i,t-1} | X_{j,t-1})`
    and contemporaneous conditional entropy asymmetry `H(X_j | X_i)` vs `H(X_i | X_j)` to propose
    an optimal causal DAG column ordering independent of CSV/file column order.
    """
    m = len(cols)
    if m <= 1:
        return {"te_matrix": [[0.0]] if m == 1 else [], "directed_edges": [], "suggested_dag_order": list(range(m))}

    min_len = min(int(c.size) for c in cols)
    if min_len < 16:
        return {
            "te_matrix": [[0.0] * m for _ in range(m)],
            "directed_edges": [],
            "suggested_dag_order": list(range(m)),
        }
    step = max(1, min_len // max_rows)
    binned = [_discretize_bins(c[:min_len:step], n_bins=n_bins) for c in cols]
    B = n_bins + 1

    # Single-variable entropies H(X_i) and lag-1 conditional H(X_{i,t} | X_{i,t-1})
    H_self = [_discrete_entropy(b) for b in binned]
    H_y_given_ypast: list[float] = []
    for b in binned:
        yp = b[:-1]
        yc = b[1:]
        H_y_given_ypast.append(_discrete_entropy(yc * B + yp) - _discrete_entropy(yp))

    te_mat = [[0.0] * m for _ in range(m)]
    mi_mat = [[0.0] * m for _ in range(m)]
    edges: list[dict] = []

    for i in range(m):
        xi_p = binned[i][:-1]
        for j in range(m):
            if i == j:
                continue
            yj_p = binned[j][:-1]
            yj_c = binned[j][1:]
            # TE(i -> j) = H(Y_t | Y_{t-1}) - H(Y_t | Y_{t-1}, X_{t-1})
            joint_past = yj_p * B + xi_p
            joint_all = yj_c * (B * B) + joint_past
            h_cond = _discrete_entropy(joint_all) - _discrete_entropy(joint_past)
            te = max(0.0, H_y_given_ypast[j] - h_cond)
            te_mat[i][j] = round(te, 4)

            # Contemporaneous MI(i; j)
            h_ij = _discrete_entropy(binned[i] * B + binned[j])
            mi = max(0.0, H_self[i] + H_self[j] - h_ij)
            mi_mat[i][j] = round(mi, 4)

    # Net directed influence score: out_te - in_te (drivers have high net outgoing TE / lower conditional uncertainty)
    net_drive = [0.0] * m
    for i in range(m):
        for j in range(i + 1, m):
            net_te = te_mat[i][j] - te_mat[j][i]
            if abs(net_te) > 0.02:
                src, dst = (i, j) if net_te > 0 else (j, i)
                edges.append({"src": src, "dst": dst, "net_te": round(abs(net_te), 4), "mi": mi_mat[i][j]})
                net_drive[src] += abs(net_te)
                net_drive[dst] -= abs(net_te)

    # Topological order: strongest net causal drivers first (tie-break by lower self-entropy then original index)
    suggested_order = sorted(range(m), key=lambda idx: (-round(net_drive[idx], 3), round(H_y_given_ypast[idx], 2), idx))
    return {
        "te_matrix": te_mat,
        "directed_edges": edges,
        "suggested_dag_order": suggested_order,
    }


def bit_byte_plane_mi(arr: np.ndarray, elem_width: int = 4) -> dict:
    """Instrument 8a: Bit-Plane & Byte-Plane Entropy + Mutual Information Matrix."""
    n = int(arr.size)
    if n < 8:
        return {"byte_plane_entropy": [], "byte_plane_mi_max": 0.0, "active_bit_count": 0, "constant_bit_count": 0}
    sub = arr[: min(n, 4096)]
    raw = sub.tobytes()
    mat = np.frombuffer(raw, dtype=np.uint8).reshape(-1, elem_width)

    byte_ent = [round(shannon_entropy_bytes(mat[:, b].tobytes()), 3) for b in range(elem_width)]
    max_mi = 0.0
    if elem_width >= 2:
        # Pairwise byte-plane MI (downsampled to 16 nibble-bins for exact unbiased MI)
        qmat = (mat >> 4).astype(np.int32)
        q_ent = [_discrete_entropy(qmat[:, b]) for b in range(elem_width)]
        for a in range(elem_width):
            for b in range(a + 1, elem_width):
                h_ab = _discrete_entropy(qmat[:, a] * 16 + qmat[:, b])
                mi = max(0.0, q_ent[a] + q_ent[b] - h_ab)
                if mi > max_mi:
                    max_mi = mi

    # Bit-plane activity across all 8*elem_width bits
    u_dtype = {1: np.uint8, 2: "<u2", 4: "<u4", 8: "<u8"}[elem_width]
    uvals = np.frombuffer(raw, dtype=u_dtype)
    or_all = int(np.bitwise_or.reduce(uvals))
    and_all = int(np.bitwise_and.reduce(uvals))
    varying_mask = or_all ^ and_all
    active_bits = bin(varying_mask).count("1")
    const_bits = elem_width * 8 - active_bits
    return {
        "byte_plane_entropy": byte_ent,
        "byte_plane_mi_max": round(max_mi, 4),
        "active_bit_count": active_bits,
        "constant_bit_count": const_bits,
    }


def byte_stride_mi(raw_bytes: bytes, max_stride: int = 16) -> dict:
    """Instrument 8b: Hidden Byte-Stride Mutual Information across misaligned raw binary blobs."""
    n = len(raw_bytes)
    if n < 64:
        return {"best_stride": 1, "best_stride_mi": 0.0}
    sub = np.frombuffer(raw_bytes[: min(n, 4096)], dtype=np.uint8)
    # 16-bin quantized bytes so MI estimation on 4096 samples has negligible finite-sample bias
    q = (sub >> 4).astype(np.int32)
    h0 = _discrete_entropy(q)
    best_s = 1
    best_mi = 0.0
    for s in range(1, min(max_stride + 1, q.size // 8)):
        a = q[:-s]
        b = q[s:]
        mi = max(0.0, h0 + h0 - _discrete_entropy(a * 16 + b))
        if mi > best_mi:
            best_mi = mi
            best_s = s
    return {"best_stride": best_s, "best_stride_mi": round(best_mi, 4)}


def detect_wrap_jumps(arr: np.ndarray) -> dict:
    """Instrument 9: Modulo / Wrap-Jump & Periodic Step Detector.

    Recovers arbitrary non-integer-period modular sawtooth laws `y[i] = offset + (a * i) % M`
    even with sparse outlier spikes by pairing the dominant linear step `s_dom` with opposite-sign wrap jumps `j_wrap`,
    yielding exact modulus `M = abs(s_dom - j_wrap)` in O(N) time with zero domain hardcoding.
    """
    n = int(arr.size)
    if n < 24:
        return {"dominant_step": None, "wrap_modulus": None, "wrap_count": 0}
    sub = arr[: min(n, 4096)].astype(np.int64)
    d1 = np.diff(sub)
    if d1.size < 16:
        return {"dominant_step": None, "wrap_modulus": None, "wrap_count": 0}

    # Find dominant non-zero step (mode of d1)
    vals, counts = np.unique(d1, return_counts=True)
    order = np.argsort(counts)[::-1]
    dom_step = int(vals[order[0]])
    dom_frac = float(counts[order[0]]) / float(d1.size)

    wrap_mod: Optional[int] = None
    wrap_count = 0
    if dom_step != 0 and dom_frac >= 0.45:
        # Look for opposite-sign jumps matching a consistent wrap offset `j_wrap`
        opp = d1[d1 < 0] if dom_step > 0 else d1[d1 > 0]
        if opp.size >= 2:
            ovals, ocounts = np.unique(opp, return_counts=True)
            best_o = int(np.argmax(ocounts))
            j_wrap = int(ovals[best_o])
            j_cnt = int(ocounts[best_o])
            cand_m = abs(dom_step - j_wrap)
            # Confirm consistent wrap jumps (either exact mode >= 2 or tight cluster >= 2)
            if cand_m > abs(dom_step) and (j_cnt >= 2 or float(np.mean(np.abs(opp - j_wrap) <= 2)) >= 0.5):
                wrap_mod = cand_m
                wrap_count = int(opp.size)

    return {
        "dominant_step": dom_step if dom_frac >= 0.30 else None,
        "dominant_step_frac": round(dom_frac, 4),
        "wrap_modulus": wrap_mod,
        "wrap_count": wrap_count,
    }


def local_volatility_contrast(arr: np.ndarray, n_blocks: int = 16) -> float:
    """Instrument 10b: Block-wise local volatility contrast `max(blk_MAD) / (Q25(blk_MAD) + 1.0)`.

    Uses the 25th-percentile block MAD as baseline so both localized bursts AND 50/50 two-regime
    quiet-vs-active volatility transitions produce large contrast ratios while stationary noise stays ~1-2.
    """
    n = int(arr.size)
    if n < 64:
        return 1.0
    sub = arr[: min(n, 16384)].astype(np.float64)
    d1 = np.diff(sub)
    blk = max(4, d1.size // n_blocks)
    nb = d1.size // blk
    if nb < 4:
        return 1.0
    mat = d1[: nb * blk].reshape(nb, blk)
    meds = np.median(mat, axis=1, keepdims=True)
    mads = np.median(np.abs(mat - meds), axis=1)
    q25_mad = float(np.percentile(mads, 25))
    max_mad = float(np.max(mads))
    if max_mad <= 1e-9:
        return 1.0
    return round(max_mad / (q25_mad + 1.0), 2)


def run_10_instrument_panel(
    arr: np.ndarray,
    elem_width: int = 4,
    prior_arrays: Sequence[np.ndarray] = (),
    raw_bytes: Optional[bytes] = None,
) -> dict:
    """Execute the complete 10-Instrument Mathematical Diagnostic Panel on a numeric channel."""
    prof = profile_channel(0, arr, elem_width=elem_width)
    wht = walsh_hadamard_spectrum(arr)
    bm = berlekamp_massey_z32_order(arr)
    poles = matrix_pencil_poles(arr)
    gcd_lat = detect_diff_gcd_lattice(arr)
    bp_mi = bit_byte_plane_mi(arr, elem_width=elem_width)
    wraps = detect_wrap_jumps(arr)
    vol_contrast = local_volatility_contrast(arr)

    # Instrument 6c + 7 when prior channels exist
    te_dag: Optional[dict] = None
    int_rel: Optional[list[int]] = None
    if prior_arrays:
        cols = [p for p in prior_arrays if p.size == arr.size] + [arr]
        if len(cols) >= 2:
            te_dag = compute_transfer_entropy_dag(cols)
            # Check LLL cross-channel linear relation on sampled mean-removed projections
            if len(cols) <= 6 and arr.size >= 16:
                sample_t = min(arr.size, 64)
                mat = np.column_stack([c[:sample_t].astype(np.float64) for c in cols])
                try:
                    _, _, vt = np.linalg.svd(mat - np.mean(mat, axis=0), full_matrices=False)
                    null_v = vt[-1]
                    int_rel = detect_integer_relations(list(null_v))
                except np.linalg.LinAlgError:
                    int_rel = None

    panel: dict = {
        "inst1_stats_acf": {
            "range": [prof.min_val, prof.max_val],
            "std": round(prof.std, 2),
            "d1_med": round(prof.diff1_median, 2),
            "d1_mad": round(prof.diff1_mad, 2),
            "d2_mad": round(prof.diff2_mad, 2),
            "lag1_acf": round(prof.lag1_acf, 3),
            "zero_frac": round(prof.zero_frac, 4),
        },
        "inst2_fft": {
            "fft_snr": round(prof.fft_peak_snr, 2),
            "fft_top_freqs": prof.fft_top_freqs,
        },
        "inst3_wht_bitwise": wht,
        "inst4_berlekamp_massey": bm,
        "inst5_matrix_pencil_poles": poles,
        "inst6_lll_gcd_lattice": {
            **gcd_lat,
            "cross_channel_int_relation": int_rel,
        },
        "inst7_transfer_entropy_dag": te_dag,
        "inst8_bit_byte_plane_mi": {
            **bp_mi,
            "raw_stride_mi": byte_stride_mi(raw_bytes) if raw_bytes is not None else None,
        },
        "inst9_wrap_jumps": {
            **wraps,
            "exact_mod_period": prof.mod_period,
        },
        "inst10_changepoints_volatility": {
            "change_points": prof.change_points,
            "local_volatility_contrast": vol_contrast,
        },
    }
    return panel


@dataclass
class ChannelProfile:
    index: int
    count: int
    min_val: int
    max_val: int
    mean: float
    std: float
    diff1_median: float
    diff1_mad: float
    diff2_mad: float
    fft_peak_snr: float
    fft_top_freqs: list[tuple[float, float]] = field(default_factory=list)
    has_lcg: bool = False
    has_rec2: bool = False
    has_lcg64: bool = False
    elem_width: int = 4
    lag1_acf: float = 0.0
    zero_frac: float = 0.0
    change_points: list[int] = field(default_factory=list)
    mod_period: Optional[int] = None
    # v0.3 10-Instrument summary fields
    wht_peak_snr: float = 0.0
    best_shift_xor_k: Optional[int] = None
    best_shift_xor_ratio: float = 1.0
    wrap_modulus: Optional[int] = None
    diff_gcd: int = 1
    local_volatility_contrast: float = 1.0


@dataclass
class FileMicroscopeReport:
    raw_bytes: int
    byte_entropy: float
    ascii_printable_ratio: float
    early_exit_incompressible: bool
    early_exit_reason: str
    detected_i32_stride: int
    has_global_lcg: bool
    has_global_rec2: bool
    has_global_lcg64: bool = False
    channel_profiles: list[ChannelProfile] = field(default_factory=list)
    cross_channel_corrs: dict[str, float] = field(default_factory=dict)

    def to_compact_dict(self) -> dict:
        """Compact ~400-token structured dossier ready for both logging and Phase 2 LLM prompts."""
        return {
            "raw_bytes": self.raw_bytes,
            "byte_entropy": round(self.byte_entropy, 4),
            "ascii_printable_ratio": round(self.ascii_printable_ratio, 4),
            "early_exit": self.early_exit_incompressible,
            "early_exit_reason": self.early_exit_reason,
            "detected_i32_stride": self.detected_i32_stride,
            "has_global_lcg": self.has_global_lcg,
            "has_global_rec2": self.has_global_rec2,
            "has_global_lcg64": self.has_global_lcg64,
            "channels": [
                {
                    "ch": p.index,
                    "w": p.elem_width,
                    "n": p.count,
                    "range": [p.min_val, p.max_val],
                    "std": round(p.std, 2),
                    "d1_med": round(p.diff1_median, 2),
                    "d1_mad": round(p.diff1_mad, 2),
                    "d2_mad": round(p.diff2_mad, 2),
                    "acf1": round(p.lag1_acf, 3),
                    "fft_snr": round(p.fft_peak_snr, 2),
                    "lcg": p.has_lcg,
                    "lcg64": p.has_lcg64,
                    "rec2": p.has_rec2,
                    "cps": p.change_points,
                    "mod_p": p.mod_period,
                    "wht_snr": p.wht_peak_snr,
                    "xor_sh_k": p.best_shift_xor_k,
                    "wrap_m": p.wrap_modulus,
                    "d_gcd": p.diff_gcd,
                    "vol_c": p.local_volatility_contrast,
                }
                for p in self.channel_profiles
            ],
            "cross_corrs": {k: round(v, 4) for k, v in self.cross_channel_corrs.items()},
        }


def profile_channel(ch_idx: int, arr: np.ndarray, elem_width: int = 4) -> ChannelProfile:
    """Profile any numeric channel with `elem_width in {1, 2, 4, 8}`."""
    n = int(arr.size)
    if n == 0:
        return ChannelProfile(ch_idx, 0, 0, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, elem_width=elem_width)

    f = arr.astype(np.float64)
    d1 = np.diff(f)
    d2 = np.diff(d1) if d1.size > 1 else np.array([0.0])
    d1_med = float(np.median(d1)) if d1.size else 0.0
    d1_mad = float(np.median(np.abs(d1 - d1_med))) if d1.size else 0.0
    d2_med = float(np.median(d2)) if d2.size else 0.0
    d2_mad = float(np.median(np.abs(d2 - d2_med))) if d2.size else 0.0

    # Lag-1 autocorrelation
    lag1_acf = 0.0
    win_acf = f[: min(n, 8192)]
    if win_acf.size >= 8 and float(np.std(win_acf)) > 1e-9:
        c = win_acf - float(np.mean(win_acf))
        denom = float(np.dot(c, c))
        if denom > 1e-12:
            lag1_acf = float(np.dot(c[:-1], c[1:]) / denom)

    # Zero / floor fraction
    min_val = int(np.min(arr))
    max_val = int(np.max(arr))
    zero_frac = float(np.mean(arr == 0))

    # FFT SNR on centered sample window (up to 16384 points for speed)
    win = f[: min(n, 16384)] - float(np.mean(f[: min(n, 16384)]))
    fft_snr = 0.0
    top_freqs: list[tuple[float, float]] = []
    if win.size >= 32 and float(np.std(win)) > 1e-9:
        spec = np.abs(np.fft.rfft(win))
        spec[0] = 0.0
        med_spec = float(np.median(spec)) + 1e-9
        peak_idx = int(np.argmax(spec))
        fft_snr = float(spec[peak_idx] / med_spec)
        top_idxs = np.argsort(spec)[-3:][::-1]
        for idx in top_idxs:
            if idx > 0:
                omega = 2.0 * math.pi * float(idx) / float(win.size)
                amp = 2.0 * float(spec[idx]) / float(win.size)
                top_freqs.append((round(omega, 6), round(amp, 2)))

    has_lcg = False
    has_rec2 = False
    has_lcg64 = False
    if elem_width == 4:
        u32_view = arr.astype("<i4", copy=False).view(np.uint32)
        has_lcg = try_detect_lcg_u32_ext(u32_view) is not None
        has_rec2 = try_detect_rec2_u32(u32_view) is not None
    elif elem_width == 8:
        u64_view = arr.astype("<i8", copy=False).view(np.uint64)
        has_lcg64 = try_detect_lcg_u64(u64_view) is not None

    wht_info = walsh_hadamard_spectrum(arr, max_pow2=256)
    wrap_info = detect_wrap_jumps(arr)
    gcd_info = detect_diff_gcd_lattice(arr)
    vol_c = local_volatility_contrast(arr)

    return ChannelProfile(
        index=ch_idx,
        count=n,
        min_val=min_val,
        max_val=max_val,
        mean=float(np.mean(f)),
        std=float(np.std(f)),
        diff1_median=d1_med,
        diff1_mad=d1_mad,
        diff2_mad=d2_mad,
        fft_peak_snr=fft_snr,
        fft_top_freqs=top_freqs,
        has_lcg=has_lcg,
        has_rec2=has_rec2,
        has_lcg64=has_lcg64,
        elem_width=elem_width,
        lag1_acf=lag1_acf,
        zero_frac=zero_frac,
        change_points=_detect_change_points(f),
        mod_period=_detect_mod_period(arr),
        wht_peak_snr=float(wht_info["wht_peak_snr"]),
        best_shift_xor_k=wht_info["best_shift_xor_k"],
        best_shift_xor_ratio=float(wht_info["best_shift_xor_ratio"]),
        wrap_modulus=wrap_info["wrap_modulus"],
        diff_gcd=int(gcd_info["diff_gcd"]),
        local_volatility_contrast=vol_c,
    )


def profile_i32_channel(ch_idx: int, arr: np.ndarray) -> ChannelProfile:
    """Backward-compatible wrapper for 32-bit channels."""
    return profile_channel(ch_idx, arr, elem_width=4)


def inspect_file(data: bytes, detect_stride_fn) -> FileMicroscopeReport:
    """Run the 2ms Early-Exit Gate + full Signal & Structure Microscope on opaque bytes."""
    n = len(data)
    h0 = shannon_entropy_bytes(data)
    arr_u8 = np.frombuffer(data, dtype=np.uint8)
    printable = int(np.sum(((arr_u8 >= 32) & (arr_u8 <= 126)) | (arr_u8 == 10) | (arr_u8 == 13) | (arr_u8 == 9)))
    ascii_ratio = printable / max(n, 1)

    if n < 64:
        return FileMicroscopeReport(
            raw_bytes=n,
            byte_entropy=h0,
            ascii_printable_ratio=ascii_ratio,
            early_exit_incompressible=True,
            early_exit_reason="too_small_for_header_amortization",
            detected_i32_stride=1,
            has_global_lcg=False,
            has_global_rec2=False,
        )

    # IMPORTANT: Check LCG32, Rec2, AND LCG64 BEFORE high-entropy early exit!
    # A PRNG/Fibonacci stream has H0 ~ 7.99 bits/byte yet compresses >400x-700x!
    has_lcg = False
    has_rec2 = False
    has_lcg64 = False
    if n % 4 == 0:
        u32_all = np.frombuffer(data, dtype="<u4")
        has_lcg = try_detect_lcg_u32_ext(u32_all) is not None
        has_rec2 = try_detect_rec2_u32(u32_all) is not None
    if not (has_lcg or has_rec2) and n % 8 == 0:
        u64_all = np.frombuffer(data, dtype="<u8")
        has_lcg64 = try_detect_lcg_u64(u64_all) is not None

    if has_lcg or has_rec2:
        prof = profile_channel(0, np.frombuffer(data, dtype="<i4"), elem_width=4)
        return FileMicroscopeReport(
            raw_bytes=n,
            byte_entropy=h0,
            ascii_printable_ratio=ascii_ratio,
            early_exit_incompressible=False,
            early_exit_reason="none",
            detected_i32_stride=1,
            has_global_lcg=has_lcg,
            has_global_rec2=has_rec2,
            has_global_lcg64=False,
            channel_profiles=[prof],
        )

    if has_lcg64:
        prof = profile_channel(0, np.frombuffer(data, dtype="<i8"), elem_width=8)
        return FileMicroscopeReport(
            raw_bytes=n,
            byte_entropy=h0,
            ascii_printable_ratio=ascii_ratio,
            early_exit_incompressible=False,
            early_exit_reason="none",
            detected_i32_stride=1,
            has_global_lcg=False,
            has_global_rec2=False,
            has_global_lcg64=True,
            channel_profiles=[prof],
        )

    # High-entropy gate: check byte FFT AND byte lag autocorrelation + multi-channel LCG before early exit!
    if h0 > 7.95:
        sample = arr_u8[: min(n, 8192)].astype(np.float64) - 127.5
        spec = np.abs(np.fft.rfft(sample))
        spec[0] = 0.0
        snr = float(np.max(spec) / (np.median(spec) + 1e-9)) if spec.size > 1 else 0.0
        # Also check interleaved LCG stride M=2..4 (high-entropy multi-channel PRNG)
        interleaved_lcg = False
        if n % 4 == 0:
            u32_all = np.frombuffer(data, dtype="<u4")
            for m in (2, 3, 4):
                if u32_all.size >= 32 * m and u32_all.size % m == 0:
                    if try_detect_lcg_u32_ext(u32_all[::m]) is not None:
                        interleaved_lcg = True
                        break
        # Check lag autocorrelation at common record strides (1, 2, 3, 4, 8)
        max_lag_corr = 0.0
        s_norm = float(np.dot(sample, sample)) + 1e-9
        for lag in (1, 2, 3, 4, 8):
            if sample.size > lag + 16:
                c = abs(float(np.dot(sample[:-lag], sample[lag:]) / s_norm))
                if c > max_lag_corr:
                    max_lag_corr = c
        if snr < 12.0 and not interleaved_lcg and max_lag_corr < 0.08:
            return FileMicroscopeReport(
                raw_bytes=n,
                byte_entropy=h0,
                ascii_printable_ratio=ascii_ratio,
                early_exit_incompressible=True,
                early_exit_reason=f"high_entropy_flat_spectrum(H0={h0:.4f},snr={snr:.1f})",
                detected_i32_stride=1,
                has_global_lcg=False,
                has_global_rec2=False,
            )

    # Detect best i32 multi-channel stride automatically
    stride = detect_stride_fn(data)
    profiles: list[ChannelProfile] = []
    cross_corrs: dict[str, float] = {}
    if n % (4 * stride) == 0 and ascii_ratio < 0.85:
        mat = np.frombuffer(data, dtype="<i4").reshape(-1, stride)
        for c in range(stride):
            profiles.append(profile_channel(c, mat[:, c], elem_width=4))
        if stride > 1:
            sub = mat[: min(mat.shape[0], 4096)].astype(np.float64)
            for i in range(stride):
                for j in range(i + 1, stride):
                    si, sj = float(np.std(sub[:, i])), float(np.std(sub[:, j]))
                    if si > 1e-9 and sj > 1e-9:
                        corr = float(np.corrcoef(sub[:, i], sub[:, j])[0, 1])
                        if abs(corr) > 0.35:
                            cross_corrs[f"ch{i}_ch{j}"] = corr

    return FileMicroscopeReport(
        raw_bytes=n,
        byte_entropy=h0,
        ascii_printable_ratio=ascii_ratio,
        early_exit_incompressible=False,
        early_exit_reason="none",
        detected_i32_stride=stride,
        has_global_lcg=False,
        has_global_rec2=False,
        has_global_lcg64=False,
        channel_profiles=profiles,
        cross_channel_corrs=cross_corrs,
    )
