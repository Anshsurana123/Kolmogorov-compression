"""Shared candidate container, scoring, and helper emitters for classical solvers."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from kol.asm import FX_HALF, Asm, Op, encode_i32, to_fx
from kol.bridge import eval_channel_bytes

DTYPE_FOR_WIDTH = {1: np.uint8, 2: "<i2", 4: "<i4", 8: "<i8"}
CAUSAL_DENOMS = (1, 2, 4, 8, 10, 12, 16, 60, 100, 256, 1000, 1024, 3600, 10000)


@dataclass
class SolverCandidate:
    solver_name: str
    description: str
    elem_width: int
    bytecode: bytes
    eval_stats: Optional[dict] = None

    @property
    def total_bytes(self) -> int:
        if self.eval_stats and self.eval_stats.get("ok"):
            return int(self.eval_stats["total_bytes"])
        return 10**12

def _head_tail_indices(n: int, max_pts: int = 3072) -> np.ndarray:
    """Sample dense head + stride middle + tail so frequency/slope estimates never drift over N."""
    if n <= max_pts:
        return np.arange(n, dtype=np.int64)
    head_n = min(1200, max_pts // 3)
    tail_n = min(600, max_pts // 5)
    mid_n = max(1, max_pts - head_n - tail_n)
    head = np.arange(0, head_n, dtype=np.int64)
    tail = np.arange(n - tail_n, n, dtype=np.int64)
    mid = np.linspace(head_n, n - tail_n - 1, mid_n, dtype=np.int64)
    return np.unique(np.concatenate([head, mid, tail]))

def _fx_safe(offset: float, amp: float = 0.0) -> bool:
    """Ensure offset and amplitude fit cleanly inside signed I32F32 (`|v| < 2^30`)."""
    return math.isfinite(offset) and math.isfinite(amp) and abs(offset) < (1 << 30) and abs(amp) < (1 << 30)

def _score_candidate(
    ch_bytes: bytes,
    cand: SolverCandidate,
    prior_bytes: Sequence[bytes] = (),
    allow_v2: bool = True,
    allow_zstd: bool = True,
) -> SolverCandidate:
    cand.eval_stats = eval_channel_bytes(
        ch_bytes,
        cand.elem_width,
        cand.bytecode,
        prior_bytes,
        allow_v2=allow_v2,
        allow_zstd=allow_zstd,
    )
    return cand

def _emit_piecewise_linear(
    segments: Sequence[tuple[int, int, int]],  # [(end_idx_excl, slope, intercept), ...]
    elem_width: int = 4,
) -> bytes:
    """Emit piecewise linear `y[i] = m_s * i + b_s` across 2..=3 segments (compact register-only)."""
    # For 2 segments split at `t1`: `y[i] = m1*i + b1` if `i < t1` else `m2*i + b2`
    a = Asm()
    a.out_count(0, 1, elem_width)  # r0 = N

    def body(b: Asm) -> None:
        b.load_imm(1, 0)  # i
        b.load_imm(2, 1)  # const 1
        # Emit sequential loops for each segment: `for i in prev..min(end_s, N)`
        prev = 0
        for seg_idx, (end_s, slope, intercept) in enumerate(segments):
            is_last = seg_idx == len(segments) - 1
            if is_last:
                b.mov(3, 0)  # seg_end = N
            else:
                b.load_imm(3, end_s)
                b.alu3(Op.MIN, 3, 3, 0)
            # Skip segment if i >= seg_end
            b.alu3(Op.CMP_LT, 7, 1, 3)
            # Compute y_cur = slope * prev + intercept (recurrence y += slope!)
            seg_body = Asm()
            seg_body.load_imm(4, slope * prev + intercept)
            seg_body.load_imm(5, slope)
            lp = seg_body.pos
            seg_body.emit_elem(4, elem_width)
            seg_body.alu3(Op.ADD, 4, 4, 5)
            seg_body.alu3(Op.ADD, 1, 1, 2)
            seg_body.alu3(Op.CMP_LT, 7, 1, 3)
            seg_body.jnz_back_to(7, lp)
            sb = seg_body.build()
            b.code.append(Op.JZ)
            b.code.append(7)
            b.code.extend(encode_i32(len(sb)))
            b.code.extend(sb)
            prev = end_s

    return a.build_with_zero_guard(0, body)

def _emit_phase_jump_harmonic(
    offset: int,
    amp: float,
    omega: float,
    phi_left: float,
    t_drop: int,
    delta_phi: float,
    elem_width: int = 4,
) -> bytes:
    """Emit 1-harmonic wave with an exact phase step `delta_phi` at index `t_drop` (packet drop)."""
    a = Asm()
    a.out_count(0, 1, elem_width)  # r0 = N

    def body(b: Asm) -> None:
        b.load_imm(1, 0)  # i
        b.load_imm(2, (offset << 32) + FX_HALF)
        b.load_imm(3, to_fx(phi_left))  # phase
        b.load_imm(4, to_fx(omega))  # d_phase
        b.load_imm(5, to_fx(amp))
        b.load_imm(6, t_drop)
        b.load_imm(7, to_fx(delta_phi))
        b.load_imm(8, 32)
        b.load_imm(9, 1)
        lp = b.pos
        # if i == t_drop: phase += delta_phi
        b.alu3(Op.CMP_EQ, 12, 1, 6)
        b.code.append(Op.JZ)
        b.code.append(12)
        b.code.extend(encode_i32(4))  # skip single 4-byte ADD(3, 3, 7)
        b.alu3(Op.ADD, 3, 3, 7)
        b.unary(Op.FX_SIN, 10, 3)
        b.alu3(Op.FX_MUL, 10, 10, 5)
        b.alu3(Op.ADD, 10, 10, 2)
        b.alu3(Op.SHR, 10, 10, 8)
        b.emit_elem(10, elem_width)
        b.alu3(Op.ADD, 3, 3, 4)
        b.alu3(Op.ADD, 1, 1, 9)
        b.alu3(Op.CMP_LT, 13, 1, 0)
        b.jnz_back_to(13, lp)

    return a.build_with_zero_guard(0, body)

def _emit_mod_affine(base: int, slope: int, period: int, elem_width: int = 4) -> bytes:
    """Emit periodic sawtooth `y[i] = base + slope * (i % period)`."""
    a = Asm()
    a.out_count(0, 1, elem_width)  # r0 = N

    def body(b: Asm) -> None:
        b.load_imm(1, 0)  # i
        b.load_imm(2, base)
        b.load_imm(3, slope)
        b.load_imm(4, period)
        b.load_imm(5, 1)
        lp = b.pos
        b.alu3(Op.MOD, 6, 1, 4)
        if slope != 1:
            b.alu3(Op.MUL, 6, 6, 3)
        b.alu3(Op.ADD, 6, 6, 2)
        b.emit_elem(6, elem_width)
        b.alu3(Op.ADD, 1, 1, 5)
        b.alu3(Op.CMP_LT, 7, 1, 0)
        b.jnz_back_to(7, lp)

    return a.build_with_zero_guard(0, body)
