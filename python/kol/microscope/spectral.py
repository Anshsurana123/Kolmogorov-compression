"""WHT, Berlekamp-Massey, Matrix Pencil poles, and LLL/Diff-GCD lattice probes."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from .algebraic import try_detect_lcg_u32_ext, try_detect_rec2_u32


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
