"""Transfer entropy DAG, bit/byte-plane MI, stride MI, wrap jumps, and volatility probes."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from .algebraic import shannon_entropy_bytes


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
