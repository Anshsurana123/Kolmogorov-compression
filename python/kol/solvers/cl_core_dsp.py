"""Layer-2 closed-loop core DSP bytecode emitters (Delta-1/2 and Q12 LPC-AR(p))."""

from __future__ import annotations

from typing import Sequence

from kol.asm import Asm, Op, encode_i32
from kol.kollang import compile_kollang


def emit_cl_delta(order: int, elem_width: int, vol_mode: str = "none") -> bytes:
    """Emit compact closed-loop Delta-1 or Delta-2 `KolVM-CL` bytecode (replaces deleted Rust 0x05)."""
    if order == 1:
        if vol_mode == "rice":
            src = """
p = 0
v = 4
for i in range(N):
    x = step_pred(p, v)
    d = abs(x - p)
    v = (v * 3 + d) >> 2
    p = x
"""
        elif vol_mode == "buckets":
            src = """
p = 0
v = 4
for i in range(N):
    ctx = min(7, bit_len(v))
    x = step_pred(p, ctx)
    d = abs(x - p)
    v = (v * 3 + d) >> 2
    p = x
"""
        else:
            src = """
p = 0
for i in range(N):
    p = step_pred(p, 0)
"""
    else:
        if vol_mode == "rice":
            src = """
p1 = 0
p2 = 0
v = 4
for i in range(N):
    pred = p1 if i < 2 else 2 * p1 - p2
    x = step_pred(pred, v)
    v = (v * 3 + abs(x - pred)) >> 2
    p2 = p1
    p1 = x
"""
        elif vol_mode == "buckets":
            src = """
p1 = 0
p2 = 0
v = 4
for i in range(N):
    pred = p1 if i < 2 else 2 * p1 - p2
    ctx = min(7, bit_len(v))
    x = step_pred(pred, ctx)
    v = (v * 3 + abs(x - pred)) >> 2
    p2 = p1
    p1 = x
"""
        else:
            src = """
p1 = 0
p2 = 0
for i in range(N):
    pred = p1 if i < 2 else 2 * p1 - p2
    x = step_pred(pred, 0)
    p2 = p1
    p1 = x
"""
    return compile_kollang(src, elem_width=elem_width)


def emit_cl_lpc_ar(coeffs_q12: Sequence[int], elem_width: int, vol_mode: str = "buckets") -> bytes:
    """Emit compact closed-loop Q12 AR(p) `KolVM-CL` bytecode (replaces deleted Rust 0x06)."""
    p = len(coeffs_q12)
    lines = []
    if p <= 4:
        # Unrolled register-only ring for speed & tiny bytecode!
        for k in range(1, p + 1):
            lines.append(f"y{k} = 0")
        if vol_mode != "none":
            lines.append("v = 4")
        lines.append("for i in range(N):")
        terms = " + ".join(f"({int(coeffs_q12[k])}) * y{k + 1}" for k in range(p))
        lines.append(f"    pred = y1 if i < {p} else (2048 + {terms}) >> 12")
        if vol_mode == "buckets":
            lines.append("    ctx = min(7, bit_len(v))")
            lines.append("    x = step_pred(pred, ctx)")
            lines.append("    v = (v * 3 + abs(x - pred)) >> 2")
        elif vol_mode == "rice":
            lines.append("    x = step_pred(pred, v)")
            lines.append("    v = (v * 3 + abs(x - pred)) >> 2")
        else:
            lines.append("    x = step_pred(pred, 0)")
        for k in range(p, 1, -1):
            lines.append(f"    y{k} = y{k - 1}")
        lines.append("    y1 = x")
    else:
        # Ring buffer in mem[0..7] for order 5..8
        for k, c in enumerate(coeffs_q12):
            lines.append(f"mem[{8 + k}] = {int(c)}")
        if vol_mode != "none":
            lines.append("v = 4")
        lines.append("y1 = 0")
        lines.append("for i in range(N):")
        lines.append(f"    if i < {p}:")
        lines.append("        pred = y1")
        lines.append("    else:")
        lines.append("        acc = 2048")
        lines.append(f"        for k in range({p}):")
        lines.append("            acc += mem[8 + k] * mem[(i - 1 - k) & 7]")
        lines.append("        pred = acc >> 12")
        if vol_mode == "buckets":
            lines.append("    ctx = min(7, bit_len(v))")
            lines.append("    x = step_pred(pred, ctx)")
            lines.append("    v = (v * 3 + abs(x - pred)) >> 2")
        elif vol_mode == "rice":
            lines.append("    x = step_pred(pred, v)")
            lines.append("    v = (v * 3 + abs(x - pred)) >> 2")
        else:
            lines.append("    x = step_pred(pred, 0)")
        lines.append("    mem[i & 7] = x")
        lines.append("    y1 = x")
    return compile_kollang("\n".join(lines), elem_width=elem_width)
