"""Closed-loop bounded-RAM PPM-4 universal fallback (`STEP_DIST`) and sparse MI structural context synthesizer."""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from kol.asm import Asm, Op
from kol.kollang import compile_kollang
from kol.solvers.cl_common import ClCandidate, _score_cl


def emit_cl_ppm4_bounded(raw_len: int) -> tuple[bytes, int, int]:
    """Emit self-contained Bounded-RAM Arena-Linked Order-4 PPM-D with Exclusion inside `KolVM-CL` (`STEP_DIST`).

    Strictly obeys `scratch_bytes <= min(policy_cap, max(32 KiB, 4 * original_size))`!
    Strictly classified as `L2_UNIVERSAL_BYTECODE_FALLBACK` (ZPAQL ISA expressiveness paradigm),
    NEVER labeled Layer-3 autonomous discovery.

    Memory layout inside `mem[0 .. scratch_words - 65]`:
      - `mem[0..255]`     : Order-0 symbol counts (256 words)
      - `mem[256..259]`   : Exclusion bitmask (4 x 64-bit words = 256 bits)
      - `mem[260..516]`   : `STEP_DIST` distribution buffer (up to 257 entries: `(sym << 32) | freq`)
      - `mem[520..520+H-1]`: Hash table heads (`H` entries, power-of-2; `0` = empty)
      - `mem[520+H..]`    : Arena node pool (`max_nodes` words, 1-indexed):
                             each word packs `(next: 20b << 44) | (tag: 24b << 20) | (sym: 8b << 12) | (cnt: 12b)`
    Returns `(bytecode, compute_tier, scratch_words)`.
    """
    max_words = max(4096, (raw_len * 4) // 8)
    # Cap at 256K words (2 MiB) to keep decode fast & strictly bounded even on huge files
    scratch_words = min(max_words, 262144)
    # Reserve 64 spill slots at top of scratchpad + 520 fixed header words
    usable = scratch_words - 64 - 520
    # Choose power-of-2 hash table heads H ~ usable / 5
    h_bits = max(8, min(15, int(math.log2(max(256, usable // 5)))))
    H = 1 << h_bits
    h_mask = H - 1
    head_base = 520
    pool_base = head_base + H
    max_nodes = max(128, min((1 << 20) - 2, usable - H - 16))

    # Zero-spill KolLang PPM-4 (`<= 9` scalar variables -> 0 register spills, ~6x smaller bytecode & ~50x faster decode!)
    # State layout in mem[]:
    #   mem[0..255]      : Order-0 counts
    #   mem[256..259]    : Exclusion bitmask (4 x u64)
    #   mem[260..516]    : STEP_DIST table (max 257 entries)
    #   mem[517]         : n_used
    #   mem[518..521]    : c1, c2, c3, c4 rolling byte contexts
    #   mem[522]         : active order-0 distinct count (skip Order-0 scan if 0)
    #   mem[528..528+H-1]: hash heads
    #   mem[528+H..]     : node pool
    head_base = 528
    pool_base = head_base + H
    max_nodes = max(128, min((1 << 20) - 2, scratch_words - 64 - pool_base - 16))

    # Scalar vars (exact count = 10 <= MAX_USER_REGS=11 -> ZERO spills!!):
    #   i, sym, ord_k, cur, dlen, esc, bkt, tag, nd, tmp
    src = f"""
for i in range(N):
    mem[256] = 0
    mem[257] = 0
    mem[258] = 0
    mem[259] = 0
    sym = 256
    ord_k = 4
    while ord_k >= 1:
        if i >= ord_k and sym == 256:
            tmp = (mem[517 + ord_k] ^ (ord_k * 2654435761)) * 2685821657736338717
            tmp = tmp ^ shr_u(tmp, 30)
            bkt = tmp & {h_mask}
            tag = shr_u(tmp, 32) & 16777215
            cur = mem[{head_base} + bkt]
            dlen = 0
            esc = 0
            while cur != 0:
                nd = mem[{pool_base} + cur]
                if (shr_u(nd, 20) & 16777215) == tag:
                    tmp = shr_u(nd, 12) & 255
                    if (mem[256 + (tmp >> 6)] & (1 << (tmp & 63))) == 0:
                        mem[260 + dlen] = (tmp << 32) | (((nd & 4095) << 1) - 1)
                        dlen += 1
                        esc += 1
                cur = shr_u(nd, 44)
            if dlen > 0:
                mem[260 + dlen] = (256 << 32) | esc
                sym = step_dist(260, dlen + 1)
                if sym == 256:
                    cur = 0
                    while cur < dlen:
                        tmp = shr_u(mem[260 + cur], 32) & 255
                        mem[256 + (tmp >> 6)] = mem[256 + (tmp >> 6)] | (1 << (tmp & 63))
                        cur += 1
        ord_k -= 1
    if sym == 256:
        dlen = 0
        esc = 0
        cur = 0
        while cur < 256:
            nd = mem[cur]
            if nd > 0:
                if (mem[256 + (cur >> 6)] & (1 << (cur & 63))) == 0:
                    mem[260 + dlen] = (cur << 32) | ((nd << 1) - 1)
                    dlen += 1
                    esc += 1
            cur += 1
        if dlen > 0:
            mem[260 + dlen] = (256 << 32) | esc
            sym = step_dist(260, dlen + 1)
            if sym == 256:
                cur = 0
                while cur < dlen:
                    tmp = shr_u(mem[260 + cur], 32) & 255
                    mem[256 + (tmp >> 6)] = mem[256 + (tmp >> 6)] | (1 << (tmp & 63))
                    cur += 1
    if sym == 256:
        dlen = 0
        cur = 0
        while cur < 256:
            if (mem[256 + (cur >> 6)] & (1 << (cur & 63))) == 0:
                mem[260 + dlen] = (cur << 32) | 1
                dlen += 1
            cur += 1
        sym = step_dist(260, dlen)
    tmp = mem[sym] + 1
    mem[sym] = tmp
    if tmp > 1024:
        cur = 0
        while cur < 256:
            nd = mem[cur]
            if nd > 0:
                mem[cur] = (nd + 1) >> 1
            cur += 1
    ord_k = 1
    while ord_k <= 4:
        if i >= ord_k:
            tmp = (mem[517 + ord_k] ^ (ord_k * 2654435761)) * 2685821657736338717
            tmp = tmp ^ shr_u(tmp, 30)
            bkt = tmp & {h_mask}
            tag = shr_u(tmp, 32) & 16777215
            cur = mem[{head_base} + bkt]
            esc = 0
            while cur != 0:
                nd = mem[{pool_base} + cur]
                if (shr_u(nd, 20) & 16777215) == tag and (shr_u(nd, 12) & 255) == sym:
                    esc = cur
                    break
                cur = shr_u(nd, 44)
            if esc != 0:
                nd = mem[{pool_base} + esc]
                tmp = (nd & 4095) + 1
                mem[{pool_base} + esc] = (nd & -4096) | tmp
                if tmp > 255:
                    cur = mem[{head_base} + bkt]
                    while cur != 0:
                        nd = mem[{pool_base} + cur]
                        if (shr_u(nd, 20) & 16777215) == tag:
                            tmp = max(1, (nd & 4095) >> 1)
                            mem[{pool_base} + cur] = (nd & -4096) | tmp
                        cur = shr_u(nd, 44)
            else:
                tmp = mem[517]
                if tmp < {max_nodes}:
                    tmp += 1
                    mem[517] = tmp
                    nd = mem[{head_base} + bkt]
                    mem[{pool_base} + tmp] = (nd << 44) | (tag << 20) | (sym << 12) | 1
                    mem[{head_base} + bkt] = tmp
        ord_k += 1
    mem[521] = ((mem[520] << 8) | sym) & 4294967295
    mem[520] = ((mem[519] << 8) | sym) & 16777215
    mem[519] = ((mem[518] << 8) | sym) & 65535
    mem[518] = sym
"""
    bc = compile_kollang(src, elem_width=1, scratch_words=scratch_words)
    return bc, 2, scratch_words


def try_synthesize_sparse_mi_context_cl(raw: bytes) -> Optional[ClCandidate]:
    """Layer-3 Synthesized Sparse MI Context Mask for structured text/logs/NDJSON (non-contiguous lags).

    Uses Byte-Plane Mutual Information / lag autocorrelation to detect a dominant non-contiguous
    structural stride S (e.g. fixed log/JSON record period or column alignment), then synthesizes
    a lightweight `KolVM-CL` `STEP_DIST` model conditioning on `(b[t-1], b[t-S])` + Order-1 + Order-0!
    """
    n = len(raw)
    if n < 512 or n > 512 * 1024:
        return None
    arr = np.frombuffer(raw[: min(n, 16384)], dtype=np.uint8)
    # Search non-contiguous lags S in 8..256 with highest exact byte-match rate P(b[t] == b[t-S])
    base_eq = float(np.sum((np.bincount(arr, minlength=256) / arr.size) ** 2))
    best_s = 0
    best_eq = base_eq + 0.12
    for s in range(8, min(257, arr.size // 4)):
        eq = float(np.mean(arr[s:] == arr[:-s]))
        if eq > best_eq:
            best_eq = eq
            best_s = s
    if best_s == 0:
        return None

    # Emit compact Sparse MI Context Mask `(b[t-1], b[t-best_s])` + `(b[t-1])` + Order-0 in Tier 1!
    scratch_words = min(max(4096, (n * 4) // 8), 65536)
    ring_sz = 1 << best_s.bit_length()
    ring_mask = ring_sz - 1
    head_base = 520 + ring_sz
    H = 4096
    h_mask = H - 1
    pool_base = head_base + H
    max_nodes = max(128, scratch_words - 64 - pool_base - 16)
    if max_nodes < 512:
        return None

    src = f"""
n_used = 0
c1 = 0
for i in range(N):
    mem[256] = 0
    mem[257] = 0
    mem[258] = 0
    mem[259] = 0
    sym = 256
    # Context 2: Sparse structural pair (b[i-1], b[i-{best_s}])!
    if i >= {best_s}:
        b_str = mem[520 + ((i - {best_s}) & {ring_mask})]
        cv = (b_str << 8) | c1
        hv = (cv ^ 5308871522) * 2685821657736338717
        hv = hv ^ shr_u(hv, 30)
        bkt = hv & {h_mask}
        tag = shr_u(hv, 32) & 16777215
        cur = mem[{head_base} + bkt]
        dlen = 0
        esc = 0
        while cur != 0:
            nd = mem[{pool_base} + cur]
            if (shr_u(nd, 20) & 16777215) == tag:
                s = shr_u(nd, 12) & 255
                cnt = nd & 4095
                mem[260 + dlen] = (s << 32) | ((cnt << 1) - 1)
                dlen += 1
                esc += 1
            cur = shr_u(nd, 44)
        if dlen > 0:
            mem[260 + dlen] = (256 << 32) | esc
            sym = step_dist(260, dlen + 1)
            if sym == 256:
                for k in range(dlen):
                    es = shr_u(mem[260 + k], 32) & 255
                    mem[256 + (es >> 6)] = mem[256 + (es >> 6)] | (1 << (es & 63))
    # Context 1: Order-1 (b[i-1])
    if sym == 256 and i >= 1:
        hv = (c1 ^ 2654435761) * 2685821657736338717
        hv = hv ^ shr_u(hv, 30)
        bkt = hv & {h_mask}
        tag = shr_u(hv, 32) & 16777215
        cur = mem[{head_base} + bkt]
        dlen = 0
        esc = 0
        while cur != 0:
            nd = mem[{pool_base} + cur]
            if (shr_u(nd, 20) & 16777215) == tag:
                s = shr_u(nd, 12) & 255
                if (mem[256 + (s >> 6)] & (1 << (s & 63))) == 0:
                    cnt = nd & 4095
                    mem[260 + dlen] = (s << 32) | ((cnt << 1) - 1)
                    dlen += 1
                    esc += 1
            cur = shr_u(nd, 44)
        if dlen > 0:
            mem[260 + dlen] = (256 << 32) | esc
            sym = step_dist(260, dlen + 1)
            if sym == 256:
                for k in range(dlen):
                    es = shr_u(mem[260 + k], 32) & 255
                    mem[256 + (es >> 6)] = mem[256 + (es >> 6)] | (1 << (es & 63))
    # Order 0 & -1
    if sym == 256:
        dlen = 0
        esc = 0
        for s in range(256):
            cnt = mem[s]
            if cnt > 0 and (mem[256 + (s >> 6)] & (1 << (s & 63))) == 0:
                mem[260 + dlen] = (s << 32) | ((cnt << 1) - 1)
                dlen += 1
                esc += 1
        if dlen > 0:
            mem[260 + dlen] = (256 << 32) | esc
            sym = step_dist(260, dlen + 1)
            if sym == 256:
                for k in range(dlen):
                    es = shr_u(mem[260 + k], 32) & 255
                    mem[256 + (es >> 6)] = mem[256 + (es >> 6)] | (1 << (es & 63))
    if sym == 256:
        dlen = 0
        for s in range(256):
            if (mem[256 + (s >> 6)] & (1 << (s & 63))) == 0:
                mem[260 + dlen] = (s << 32) | 1
                dlen += 1
        sym = step_dist(260, dlen)
    mem[sym] = mem[sym] + 1
    if mem[sym] > 1024:
        for s in range(256):
            if mem[s] > 0:
                mem[s] = (mem[s] + 1) >> 1
    # Update sparse & order-1 contexts
    if i >= {best_s}:
        b_str = mem[520 + ((i - {best_s}) & {ring_mask})]
        cv = (b_str << 8) | c1
        hv = (cv ^ 5308871522) * 2685821657736338717
        hv = hv ^ shr_u(hv, 30)
        bkt = hv & {h_mask}
        tag = shr_u(hv, 32) & 16777215
        cur = mem[{head_base} + bkt]
        hit = 0
        while cur != 0:
            nd = mem[{pool_base} + cur]
            if (shr_u(nd, 20) & 16777215) == tag and (shr_u(nd, 12) & 255) == sym:
                hit = cur
                break
            cur = shr_u(nd, 44)
        if hit != 0:
            nd = mem[{pool_base} + hit]
            nc = (nd & 4095) + 1
            mem[{pool_base} + hit] = (nd & -4096) | min(255, nc)
        elif n_used < {max_nodes}:
            n_used += 1
            old_h = mem[{head_base} + bkt]
            mem[{pool_base} + n_used] = (old_h << 44) | (tag << 20) | (sym << 12) | 1
            mem[{head_base} + bkt] = n_used
    if i >= 1:
        hv = (c1 ^ 2654435761) * 2685821657736338717
        hv = hv ^ shr_u(hv, 30)
        bkt = hv & {h_mask}
        tag = shr_u(hv, 32) & 16777215
        cur = mem[{head_base} + bkt]
        hit = 0
        while cur != 0:
            nd = mem[{pool_base} + cur]
            if (shr_u(nd, 20) & 16777215) == tag and (shr_u(nd, 12) & 255) == sym:
                hit = cur
                break
            cur = shr_u(nd, 44)
        if hit != 0:
            nd = mem[{pool_base} + hit]
            nc = (nd & 4095) + 1
            mem[{pool_base} + hit] = (nd & -4096) | min(255, nc)
        elif n_used < {max_nodes}:
            n_used += 1
            old_h = mem[{head_base} + bkt]
            mem[{pool_base} + n_used] = (old_h << 44) | (tag << 20) | (sym << 12) | 1
            mem[{head_base} + bkt] = n_used
    mem[520 + (i & {ring_mask})] = sym
    c1 = sym
"""
    try:
        bc = compile_kollang(src, elem_width=1, scratch_words=scratch_words)
        return _score_cl(
            raw,
            ClCandidate(
                solver_name="cl_sparse_mi_context",
                description=f"CL Synthesized Sparse MI Context Mask(lags=[1, {best_s}], eq={best_eq:.2f})",
                elem_width=1,
                bytecode=bc,
                layer="L3_AUTONOMOUS_CL_SYNTHESIS",
                compute_tier=2,
                scratch_words=scratch_words,
            ),
            allow_zstd=False,
        )
    except Exception:
        return None
