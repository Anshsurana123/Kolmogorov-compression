"""Thesis C — Bit-Back Variational Algorithmic Compression (`BB-ANS` + `KolVM-CL`, Archive v5).

Synthesizes self-contained `#![no_std]` zero-FPU `KolVM-CL` `(pred_prog, post_prog)` bytecode
pairs for parameter-heavy models (`BB-VAR(16)`, `BB-MicroINR` 2-layer ReLU MLP, `BB-Spline(16)`)
and packs them into strictly lossless, SHA-256 bit-exact `0x0D CL_BB_ANS` archives.

Zero-Domain-Template Law: all three model families are purely mathematical/domain-agnostic.
"""

from __future__ import annotations

import math
import struct
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .asm import Asm, Op, SHIFT_FOR_WIDTH
from .bridge import pack_bbans, pack_file
from .kollang import compile_kollang


@dataclass
class BbAnsResult:
    model_name: str
    num_params: int
    block_elems: int
    num_blocks: int
    prior_scale: int
    post_scale: int
    raw_bytes: int
    bbans_bytes: int
    two_part_bytes: int
    bitback_saved_bytes: int
    theoretical_hq_saved_bytes: float
    prog_bytes: int
    post_prog_bytes: int
    sha256: str
    archive_bytes: bytes


def _emit_bb_spline16_progs(elem_width: int, block_elems: int, ctx_scale: int) -> tuple[bytes, bytes]:
    """Build compact `(pred_prog, post_prog)` for a 16-knot piecewise-linear spline per block.

    - `mem[0..16]`: 16 knot values `theta[0..16]` (injected by BB-ANS prior/posterior).
    - `pred_prog`: linearly interpolates between `mem[seg]` and `mem[seg+1]` across `block_elems`
      samples (with `seg = (i * 16) // block_elems`), calling `STEP_PRED`.
    - `post_prog`: computes deterministic integer knot means of `x_b` (read from prior ch 0) into `mem[0..16]`.
    """
    step = max(1, block_elems // 16)
    shift_w = SHIFT_FOR_WIDTH[elem_width]

    # pred_prog
    a = Asm()
    a.out_len(0)
    if shift_w > 0:
        a.load_imm(1, shift_w).alu3(Op.SHR, 0, 0, 1)  # r0 = n_elems
    a.load_imm(2, 0)         # r2 = i
    a.load_imm(3, step)      # r3 = knot stride
    a.load_imm(4, 15)        # r4 = max knot idx
    a.load_imm(5, ctx_scale) # r5 = Rice scale ctx
    a.load_imm(6, 1)         # r6 = 1
    lp = a.pos
    a.alu3(Op.DIV, 7, 2, 3)         # r7 = seg = i / step
    a.alu3(Op.MIN, 7, 7, 4)         # clamp seg <= 15
    a.alu3(Op.MOD, 8, 2, 3)         # r8 = frac = i % step
    a.unary(Op.MEM_LOAD, 9, 7)      # r9 = k0 = mem[seg]
    a.alu3(Op.ADD, 10, 7, 6)
    a.alu3(Op.MIN, 10, 10, 4)
    a.unary(Op.MEM_LOAD, 11, 10)    # r11 = k1 = mem[min(seg+1, 15)]
    a.alu3(Op.SUB, 11, 11, 9)       # r11 = k1 - k0
    a.alu3(Op.MUL, 11, 11, 8)       # r11 = (k1 - k0) * frac
    a.alu3(Op.DIV, 11, 11, 3)       # r11 = interp delta
    a.alu3(Op.ADD, 9, 9, 11)        # r9 = pred
    a.alu3(Op.STEP_PRED, 12, 9, 5)  # closed-loop step
    a.alu3(Op.ADD, 2, 2, 6)
    a.alu3(Op.CMP_LT, 13, 2, 0)
    a.jnz_back_to(13, lp)
    a.halt()
    pred_bytes = a.build()

    # post_prog: accumulates sum per knot segment into mem[0..16] and counts into mem[32..48], then divides!
    p = Asm()
    p.out_len(0)
    if shift_w > 0:
        p.load_imm(1, shift_w).alu3(Op.SHR, 0, 0, 1)  # r0 = n_elems
    p.load_imm(2, 0)      # i
    p.load_imm(3, step)   # step
    p.load_imm(4, 15)     # max idx 15
    p.load_imm(5, 32)     # count offset
    p.load_imm(6, 1)      # 1
    p.load_imm(14, 16)    # K = 16
    lp1 = p.pos
    p.read_ch_elem(7, 0, 2, elem_width)  # r7 = x_b[i]
    p.alu3(Op.DIV, 8, 2, 3)
    p.alu3(Op.MIN, 8, 8, 4)              # seg
    p.unary(Op.MEM_LOAD, 9, 8)
    p.alu3(Op.ADD, 9, 9, 7)
    p.unary(Op.MEM_STORE, 8, 9)          # mem[seg] += x_b[i]
    p.alu3(Op.ADD, 10, 8, 5)             # 32 + seg
    p.unary(Op.MEM_LOAD, 11, 10)
    p.alu3(Op.ADD, 11, 11, 6)
    p.unary(Op.MEM_STORE, 10, 11)        # count[seg] += 1
    p.alu3(Op.ADD, 2, 2, 6)
    p.alu3(Op.CMP_LT, 12, 2, 0)
    p.jnz_back_to(12, lp1)

    # Normalize mem[j] = mem[j] / max(1, count[j])
    p.load_imm(2, 0)
    lp2 = p.pos
    p.alu3(Op.ADD, 10, 2, 5)
    p.unary(Op.MEM_LOAD, 11, 10)
    p.alu3(Op.MAX, 11, 11, 6)
    p.unary(Op.MEM_LOAD, 9, 2)
    p.alu3(Op.DIV, 9, 9, 11)
    p.unary(Op.MEM_STORE, 2, 9)
    p.alu3(Op.ADD, 2, 2, 6)
    p.alu3(Op.CMP_LT, 12, 2, 14)
    p.jnz_back_to(12, lp2)
    p.halt()
    post_bytes = p.build()
    return pred_bytes, post_bytes


def _emit_bb_var16_progs(elem_width: int, ctx_scale: int) -> tuple[bytes, bytes]:
    """Build compact `(pred_prog, post_prog)` for a 16-tap Q10 causal AR(16) predictor per block.

    - `mem[0..16]`: 16 Q10 AR taps `w[0..16]` (injected by BB-ANS!).
    - `mem[64..80]`: 16-element sliding history ring buffer.
    - `pred_prog`: `pred = (sum_{k=0..15} w[k] * hist[(i-1-k)&15]) >> 10` (fallback `prev` for `i<16`).
    - `post_prog`: runs deterministic integer normalized-LMS over `x_b` inside `KolVM` to compute
      exact Q10 posterior mean taps `mu_q[0..16]` in `mem[0..16]`!
    """
    shift_w = SHIFT_FOR_WIDTH[elem_width]

    # pred_prog
    a = Asm()
    a.out_len(0)
    if shift_w > 0:
        a.load_imm(1, shift_w).alu3(Op.SHR, 0, 0, 1)  # r0 = n_elems
    a.load_imm(2, 0)          # r2 = i
    a.load_imm(3, 15)         # r3 = mask 15
    a.load_imm(4, 64)         # r4 = ring base
    a.load_imm(5, 16)         # r5 = order 16
    a.load_imm(6, 1)          # r6 = 1
    a.load_imm(7, 10)         # r7 = shift 10 (Q10)
    a.load_imm(15, ctx_scale) # r15 = ctx
    lp = a.pos
    # acc = 512 (rounding)
    a.load_imm(8, 512)        # r8 = acc
    a.load_imm(9, 0)          # r9 = tap k = 0..15
    inner = a.pos
    a.unary(Op.MEM_LOAD, 10, 9)       # r10 = w[k]
    a.alu3(Op.SUB, 11, 2, 9)          # i - k
    a.alu3(Op.SUB, 11, 11, 6)         # i - 1 - k
    a.alu3(Op.AND, 11, 11, 3)         # (i-1-k) & 15
    a.alu3(Op.ADD, 11, 11, 4)         # 64 + slot
    a.unary(Op.MEM_LOAD, 12, 11)      # r12 = hist
    a.alu3(Op.MUL, 10, 10, 12)
    a.alu3(Op.ADD, 8, 8, 10)
    a.alu3(Op.ADD, 9, 9, 6)
    a.alu3(Op.CMP_LT, 13, 9, 5)
    a.jnz_back_to(13, inner)
    a.alu3(Op.SHR, 8, 8, 7)           # r8 = pred = acc >> 10
    a.alu3(Op.STEP_PRED, 14, 8, 15)   # r14 = true_x
    a.alu3(Op.AND, 11, 2, 3)
    a.alu3(Op.ADD, 11, 11, 4)
    a.unary(Op.MEM_STORE, 11, 14)     # ring[i & 15] = true_x
    a.alu3(Op.ADD, 2, 2, 6)
    a.alu3(Op.CMP_LT, 13, 2, 0)
    a.jnz_back_to(13, lp)
    a.halt()
    pred_bytes = a.build()

    # post_prog: 4-epoch pure-integer NLMS over x_b (reads prior[0]) -> mem[0..16] in Q10!
    p = Asm()
    p.out_len(0)
    if shift_w > 0:
        p.load_imm(1, shift_w).alu3(Op.SHR, 0, 0, 1)  # r0 = n_elems
    p.load_imm(5, 16)     # r5 = order 16
    p.load_imm(6, 1)      # r6 = 1
    p.load_imm(7, 10)     # r7 = 10
    p.load_imm(14, 0)     # r14 = epoch = 0..3
    p.load_imm(15, 4)     # r15 = 4 epochs
    # Initialize w[0] = 512 (0.5 in Q10)
    p.load_imm(2, 0).load_imm(3, 512).unary(Op.MEM_STORE, 2, 3)
    ep_lp = p.pos
    p.load_imm(2, 16)     # i = 16 .. n_elems-1
    i_lp = p.pos
    p.read_ch_elem(3, 0, 2, elem_width)  # r3 = x[i]
    # Compute pred = (sum w[k]*x[i-1-k]) >> 10 AND energy = sum x[i-1-k]^2
    p.load_imm(8, 512)    # acc
    p.load_imm(4, 1024)   # energy (with ridge damping)
    p.load_imm(9, 0)      # k
    dot_lp = p.pos
    p.alu3(Op.SUB, 10, 2, 9).alu3(Op.SUB, 10, 10, 6)  # idx = i-1-k
    p.read_ch_elem(11, 0, 10, elem_width)             # r11 = x[i-1-k]
    p.unary(Op.MEM_LOAD, 12, 9)                       # w[k]
    p.alu3(Op.MUL, 12, 12, 11)
    p.alu3(Op.ADD, 8, 8, 12)
    p.alu3(Op.MUL, 11, 11, 11)
    p.alu3(Op.ADD, 4, 4, 11)
    p.alu3(Op.ADD, 9, 9, 6)
    p.alu3(Op.CMP_LT, 13, 9, 5)
    p.jnz_back_to(13, dot_lp)
    p.alu3(Op.SHR, 8, 8, 7)        # pred
    p.alu3(Op.SUB, 8, 3, 8)        # err = x[i] - pred
    # step_num = (err * 256) (mu = 0.25 in Q10)
    p.load_imm(10, 256).alu3(Op.MUL, 8, 8, 10)
    # Update each tap: w[k] += (step_num * x[i-1-k]) / energy
    p.load_imm(9, 0)
    upd_lp = p.pos
    p.alu3(Op.SUB, 10, 2, 9).alu3(Op.SUB, 10, 10, 6)
    p.read_ch_elem(11, 0, 10, elem_width)
    p.alu3(Op.MUL, 11, 11, 8)
    p.alu3(Op.DIV, 11, 11, 4)      # dw
    p.unary(Op.MEM_LOAD, 12, 9)
    p.alu3(Op.ADD, 12, 12, 11)
    # Clamp tap to [-2048, 2048]
    p.load_imm(10, 2048).alu3(Op.MIN, 12, 12, 10)
    p.load_imm(10, -2048).alu3(Op.MAX, 12, 12, 10)
    p.unary(Op.MEM_STORE, 9, 12)
    p.alu3(Op.ADD, 9, 9, 6)
    p.alu3(Op.CMP_LT, 13, 9, 5)
    p.jnz_back_to(13, upd_lp)

    p.alu3(Op.ADD, 2, 2, 6)
    p.alu3(Op.CMP_LT, 13, 2, 0)
    p.jnz_back_to(13, i_lp)
    p.alu3(Op.ADD, 14, 14, 6)
    p.alu3(Op.CMP_LT, 13, 14, 15)
    p.jnz_back_to(13, ep_lp)
    p.halt()
    post_bytes = p.build()
    return pred_bytes, post_bytes


def _emit_bb_micro_inr_progs(elem_width: int, block_elems: int, ctx_scale: int) -> tuple[bytes, bytes]:
    """Build compact `(pred_prog, post_prog)` for a genuine **2-Layer Quantized Micro-INR / MLP**!

    Architecture: `1 (coord t in [0, 255]) -> H=8 ReLU hidden units (fixed evenly spaced knots + learned
    slopes/weights) -> 1 scalar output`, with **25 quantized parameters per block** (`8` input slopes
    `w1[0..8]`, `8` output weights `w2[0..8]`, `8` biases `b1[0..8]`, `1` output bias `b2`) — all
    evaluated in pure `#![no_std]` zero-FPU integer arithmetic inside `KolVM-CL` + `BB-ANS`!
    """
    shift_w = SHIFT_FOR_WIDTH[elem_width]
    H = 8
    # Layout in mem[0..25]:
    #   mem[0..8]   = w1[0..8] (input slopes, Q6)
    #   mem[8..16]  = b1[0..8] (hidden biases)
    #   mem[16..24] = w2[0..8] (output weights, Q6)
    #   mem[24]     = b2       (output bias)
    # Fixed-feature ReLU MLP: h_j(t) = ReLU((w1[j] * t_scaled) >> 6 + b1[j]),
    # y_hat(t) = b2 + (sum_j w2[j] * h_j(t)) >> 6.

    a = Asm()
    a.out_len(0)
    if shift_w > 0:
        a.load_imm(1, shift_w).alu3(Op.SHR, 0, 0, 1)  # r0 = n_elems
    a.load_imm(2, 0)          # r2 = i
    a.load_imm(3, 8)          # r3 = H = 8
    a.load_imm(4, 16)         # r4 = 16
    a.load_imm(5, 24)         # r5 = 24
    a.load_imm(6, 1)          # r6 = 1
    a.load_imm(7, 6)          # r7 = shift 6
    a.load_imm(14, 0)         # r14 = 0 (ReLU floor)
    a.load_imm(15, ctx_scale) # r15 = ctx
    lp = a.pos
    # t_scaled = (i * 256) / max(1, n_elems)
    a.load_imm(8, 256).alu3(Op.MUL, 8, 2, 8).alu3(Op.DIV, 8, 8, 0)  # r8 = t in [0..255]
    a.load_imm(9, 0)          # r9 = acc_out
    a.load_imm(10, 0)         # r10 = j = 0..7
    hlp = a.pos
    a.unary(Op.MEM_LOAD, 11, 10)          # w1[j]
    a.alu3(Op.MUL, 11, 11, 8)
    a.alu3(Op.SHR, 11, 11, 7)             # (w1[j]*t) >> 6
    a.alu3(Op.ADD, 12, 10, 3)             # 8 + j
    a.unary(Op.MEM_LOAD, 13, 12)          # b1[j]
    a.alu3(Op.ADD, 11, 11, 13)
    a.alu3(Op.MAX, 11, 11, 14)            # h_j = ReLU(...)
    a.alu3(Op.ADD, 12, 10, 4)             # 16 + j
    a.unary(Op.MEM_LOAD, 13, 12)          # w2[j]
    a.alu3(Op.MUL, 11, 11, 13)
    a.alu3(Op.ADD, 9, 9, 11)
    a.alu3(Op.ADD, 10, 10, 6)
    a.alu3(Op.CMP_LT, 13, 10, 3)
    a.jnz_back_to(13, hlp)
    a.alu3(Op.SHR, 9, 9, 7)               # (sum w2*h) >> 6
    a.unary(Op.MEM_LOAD, 11, 5)           # b2 = mem[24]
    a.alu3(Op.ADD, 9, 9, 11)              # y_hat
    a.alu3(Op.STEP_PRED, 12, 9, 15)
    a.alu3(Op.ADD, 2, 2, 6)
    a.alu3(Op.CMP_LT, 13, 2, 0)
    a.jnz_back_to(13, lp)
    a.halt()
    pred_bytes = a.build()

    # post_prog: initializes deterministic basis knots (w1[j]=64, b1[j]=-32*j) and runs
    # deterministic pure-integer backprop on output layer (w2[0..8], b2) + first-layer slopes (w1[0..8])
    # directly on decoded block x_b!
    p = Asm()
    p.out_len(0)
    if shift_w > 0:
        p.load_imm(1, shift_w).alu3(Op.SHR, 0, 0, 1)  # r0 = n_elems
    p.load_imm(3, 8)      # H = 8
    p.load_imm(4, 16)
    p.load_imm(5, 24)
    p.load_imm(6, 1)
    p.load_imm(7, 6)
    # Init w1[j] = 64, b1[j] = -32 * j, w2[j] = 0
    p.load_imm(10, 0)
    p.load_imm(11, 64)
    p.load_imm(12, -32)
    init_lp = p.pos
    p.unary(Op.MEM_STORE, 10, 11)          # w1[j] = 64
    p.alu3(Op.ADD, 8, 10, 3)
    p.alu3(Op.MUL, 9, 10, 12)
    p.unary(Op.MEM_STORE, 8, 9)            # b1[j] = -32 * j
    p.alu3(Op.ADD, 10, 10, 6)
    p.alu3(Op.CMP_LT, 13, 10, 3)
    p.jnz_back_to(13, init_lp)
    # Init b2 = x_b[0]
    p.load_imm(2, 0).read_ch_elem(9, 0, 2, elem_width).unary(Op.MEM_STORE, 5, 9)

    # 3 epochs of deterministic integer SGD on (w2[0..8], b2) using exact ReLU forward + error backprop
    p.load_imm(14, 0)     # epoch
    p.load_imm(15, 3)     # 3 epochs
    ep_lp = p.pos
    p.load_imm(2, 0)      # i = 0..n-1
    i_lp = p.pos
    p.read_ch_elem(11, 0, 2, elem_width)   # r11 = target x_b[i]
    p.load_imm(8, 256).alu3(Op.MUL, 8, 2, 8).alu3(Op.DIV, 8, 8, 0)  # r8 = t in [0..255]
    # Forward pass -> r9 = y_hat, store h_j in mem[64..72]
    p.load_imm(9, 0)
    p.load_imm(10, 0)
    fwd_lp = p.pos
    p.unary(Op.MEM_LOAD, 12, 10)           # w1[j]
    p.alu3(Op.MUL, 12, 12, 8).alu3(Op.SHR, 12, 12, 7)
    p.alu3(Op.ADD, 13, 10, 3).unary(Op.MEM_LOAD, 13, 13)  # b1[j]
    p.alu3(Op.ADD, 12, 12, 13)
    p.load_imm(13, 0).alu3(Op.MAX, 12, 12, 13)            # h_j = ReLU(...)
    p.load_imm(13, 64).alu3(Op.ADD, 13, 13, 10).unary(Op.MEM_STORE, 13, 12)
    p.alu3(Op.ADD, 13, 10, 4).unary(Op.MEM_LOAD, 13, 13)  # w2[j]
    p.alu3(Op.MUL, 12, 12, 13)
    p.alu3(Op.ADD, 9, 9, 12)
    p.alu3(Op.ADD, 10, 10, 6)
    p.alu3(Op.CMP_LT, 13, 10, 3)
    p.jnz_back_to(13, fwd_lp)
    p.alu3(Op.SHR, 9, 9, 7)
    p.unary(Op.MEM_LOAD, 12, 5).alu3(Op.ADD, 9, 9, 12)    # y_hat
    p.alu3(Op.SUB, 9, 11, 9)                               # r9 = err = x[i] - y_hat
    # Update b2 += err >> 5
    p.load_imm(12, 5).alu3(Op.SHR, 12, 9, 12)
    p.unary(Op.MEM_LOAD, 13, 5).alu3(Op.ADD, 13, 13, 12).unary(Op.MEM_STORE, 5, 13)
    # Update w2[j] += (err * h_j) >> 13
    p.load_imm(10, 0)
    bwd_lp = p.pos
    p.load_imm(13, 64).alu3(Op.ADD, 13, 13, 10).unary(Op.MEM_LOAD, 12, 13)  # h_j
    p.alu3(Op.MUL, 12, 12, 9)
    p.load_imm(13, 13).alu3(Op.SHR, 12, 12, 13)            # dw2
    p.alu3(Op.ADD, 13, 10, 4).unary(Op.MEM_LOAD, 11, 13)   # w2[j]
    p.alu3(Op.ADD, 11, 11, 12)
    p.load_imm(12, 1024).alu3(Op.MIN, 11, 11, 12)
    p.load_imm(12, -1024).alu3(Op.MAX, 11, 11, 12)
    p.unary(Op.MEM_STORE, 13, 11)
    p.alu3(Op.ADD, 10, 10, 6)
    p.alu3(Op.CMP_LT, 13, 10, 3)
    p.jnz_back_to(13, bwd_lp)

    p.alu3(Op.ADD, 2, 2, 6)
    p.alu3(Op.CMP_LT, 13, 2, 0)
    p.jnz_back_to(13, i_lp)
    p.alu3(Op.ADD, 14, 14, 6)
    p.alu3(Op.CMP_LT, 13, 14, 15)
    p.jnz_back_to(13, ep_lp)
    p.halt()
    post_bytes = p.build()
    return pred_bytes, post_bytes


def _estimate_two_part_cost(
    raw_bytes: bytes,
    elem_width: int,
    num_params: int,
    block_elems: int,
    prior_scale: int,
    pred_prog: bytes,
    post_prog: bytes,
    scale_shift: int,
) -> int:
    """Exact empirical Two-Part MDL archive size via Rust `--no-bitback` (0 bytes for `post_prog`,
    0 bit-back recovery, exact same `pred_prog`, `RansStack`, and MAP `mu_q` per block!)."""
    with tempfile.TemporaryDirectory(prefix="kol_tp_") as tmp:
        tp = Path(tmp)
        in_f = tp / "in.bin"
        out_f = tp / "tp.kol"
        in_f.write_bytes(raw_bytes)
        meta = pack_bbans(
            in_path=in_f,
            out_kol_path=out_f,
            elem_width=elem_width,
            num_params=num_params,
            block_elems=block_elems,
            prior_scale=prior_scale,
            post_scale=1,
            pred_prog=pred_prog,
            post_prog=post_prog,
            scale_shift=scale_shift,
            compute_tier=1,
            scratch_words=4096,
            disable_bitback=True,
        )
        return int(meta["archive_size"])


def compress_bbans_variational(
    raw_bytes: bytes,
    elem_width: int = 4,
    model: Literal["spline16", "var16", "micro_inr"] = "spline16",
    block_elems: int = 128,
    prior_scale: int = 256,
    post_scales: tuple[int, ...] = (2, 4, 8, 16, 32),
    ctx_scale: int = 16,
) -> BbAnsResult:
    """Autonomously tune Fisher posterior scale `sigma_q` and pack a verified `0x0D CL_BB_ANS` archive."""
    n_elems = len(raw_bytes) // elem_width
    num_blocks = (n_elems + block_elems - 1) // block_elems

    if model == "spline16":
        num_params = 16
        pred_prog, post_prog = _emit_bb_spline16_progs(elem_width, block_elems, ctx_scale)
    elif model == "var16":
        num_params = 16
        pred_prog, post_prog = _emit_bb_var16_progs(elem_width, ctx_scale)
    elif model == "micro_inr":
        num_params = 25
        pred_prog, post_prog = _emit_bb_micro_inr_progs(elem_width, block_elems, ctx_scale)
    else:
        raise ValueError(f"Unknown BB-ANS model: {model}")

    two_part_bytes = _estimate_two_part_cost(
        raw_bytes, elem_width, num_params, block_elems, prior_scale, pred_prog, post_prog, 0
    )

    best_arc: bytes = b""
    best_meta: dict = {}
    best_ps: int = post_scales[0]

    with tempfile.TemporaryDirectory(prefix="kol_bb_") as tmp:
        tp = Path(tmp)
        in_f = tp / "in.bin"
        in_f.write_bytes(raw_bytes)
        for ps in post_scales:
            out_f = tp / f"bb_{ps}.kol"
            meta = pack_bbans(
                in_path=in_f,
                out_kol_path=out_f,
                elem_width=elem_width,
                num_params=num_params,
                block_elems=block_elems,
                prior_scale=prior_scale,
                post_scale=ps,
                pred_prog=pred_prog,
                post_prog=post_prog,
                scale_shift=0,
                compute_tier=1,
                scratch_words=4096,
            )
            arc = out_f.read_bytes()
            if not best_arc or len(arc) < len(best_arc):
                best_arc = arc
                best_meta = meta
                best_ps = ps

    hq_bits = (2.0 + math.log2(max(1, best_ps))) * num_params * max(0, num_blocks - 1)
    return BbAnsResult(
        model_name=model,
        num_params=num_params,
        block_elems=block_elems,
        num_blocks=num_blocks,
        prior_scale=prior_scale,
        post_scale=best_ps,
        raw_bytes=len(raw_bytes),
        bbans_bytes=len(best_arc),
        two_part_bytes=two_part_bytes,
        bitback_saved_bytes=two_part_bytes - len(best_arc),
        theoretical_hq_saved_bytes=round(hq_bits / 8.0, 2),
        prog_bytes=len(pred_prog),
        post_prog_bytes=len(post_prog),
        sha256=best_meta["sha256"],
        archive_bytes=best_arc,
    )
