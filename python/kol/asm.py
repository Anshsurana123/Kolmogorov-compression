"""Exact 1-to-1 Python assembler for KolVM v0.1 & v0.2 bytecode (`crates/kol-core/src/vm.rs`)."""

from __future__ import annotations

from enum import IntEnum
from typing import Sequence

FX_ONE: int = 1 << 32
FX_HALF: int = 1 << 31
I64_MIN: int = -(1 << 63)
I64_MAX: int = (1 << 63) - 1


class Op(IntEnum):
    HALT = 0x00
    LOAD_IMM = 0x01
    MOV = 0x02
    ADD = 0x03
    SUB = 0x04
    MUL = 0x05
    DIV = 0x06
    MOD = 0x07
    AND = 0x08
    OR = 0x09
    XOR = 0x0A
    SHL = 0x0B
    SHR = 0x0C
    SHR_U = 0x0D
    FX_MUL = 0x0E
    FX_DIV = 0x0F
    FX_SIN = 0x10
    FX_COS = 0x11
    FX_SQRT = 0x12
    CMP_LT = 0x13
    CMP_EQ = 0x14
    JMP = 0x15
    JZ = 0x16
    JNZ = 0x17
    MEM_LOAD = 0x18
    MEM_STORE = 0x19
    EMIT_U8 = 0x1A
    EMIT_I32LE = 0x1B
    READ_CH_U8 = 0x1C
    READ_CH_I32LE = 0x1D
    OUT_LEN = 0x1E
    # KolVM v0.2 general-purpose opcodes
    DIV_EUCLID = 0x1F
    EMIT_I16LE = 0x20
    EMIT_I64LE = 0x21
    READ_CH_I16LE = 0x22
    READ_CH_I64LE = 0x23
    ABS = 0x24
    MIN = 0x25
    MAX = 0x26
    FX_EXP = 0x27
    FX_LN = 0x28
    # KolVM-CL v0.5 closed-loop & wide-arithmetic opcodes
    MUL_HI_S = 0x29
    MUL_HI_U = 0x2A
    STEP_PRED = 0x2B
    STEP_LATENT = 0x2C
    STEP_DIST = 0x2D
    BIT_LEN = 0x2E
    # KolVM v2.0 (Archive v5) executable-grammar & subroutine opcodes
    CALL = 0x40
    RET = 0x41
    EMIT_SLICE = 0x42
    EMIT_MEM_BYTES = 0x43


EMIT_OP_FOR_WIDTH = {
    1: Op.EMIT_U8,
    2: Op.EMIT_I16LE,
    4: Op.EMIT_I32LE,
    8: Op.EMIT_I64LE,
}

READ_CH_OP_FOR_WIDTH = {
    1: Op.READ_CH_U8,
    2: Op.READ_CH_I16LE,
    4: Op.READ_CH_I32LE,
    8: Op.READ_CH_I64LE,
}

SHIFT_FOR_WIDTH = {1: 0, 2: 1, 4: 2, 8: 3}


def encode_u64(val: int) -> bytes:
    if val < 0:
        raise ValueError("encode_u64 requires non-negative integer")
    out = bytearray()
    while True:
        b = val & 0x7F
        val >>= 7
        if val:
            b |= 0x80
        out.append(b)
        if not val:
            break
    return bytes(out)


def zigzag_i64(v: int) -> int:
    if v < I64_MIN or v > I64_MAX:
        raise OverflowError(f"i64 immediate out of range [-2^63, 2^63-1]: {v}")
    return ((v << 1) ^ (v >> 63)) & ((1 << 64) - 1)


def zigzag_i32(v: int) -> int:
    if v < -(1 << 31) or v > (1 << 31) - 1:
        raise OverflowError(f"i32 immediate out of range: {v}")
    return ((v << 1) ^ (v >> 31)) & ((1 << 32) - 1)


def encode_i64(val: int) -> bytes:
    return encode_u64(zigzag_i64(val))


def encode_i32(val: int) -> bytes:
    return encode_u64(zigzag_i32(val))


def to_fx(x: float) -> int:
    """Convert Python float to exact `I32F32` integer representation (range-checked)."""
    v = int(round(x * FX_ONE))
    if v < I64_MIN or v > I64_MAX:
        raise OverflowError(f"FX({x}) overflows signed I32F32 range")
    return v


class Asm:
    """Compact KolVM bytecode builder with safe forward & backward jump support."""

    def __init__(self) -> None:
        self.code = bytearray()

    @property
    def pos(self) -> int:
        return len(self.code)

    def halt(self) -> Asm:
        self.code.append(Op.HALT)
        return self

    def load_imm(self, rd: int, imm: int) -> Asm:
        self.code.append(Op.LOAD_IMM)
        self.code.append(rd)
        self.code.extend(encode_i64(imm))
        return self

    def mov(self, rd: int, rs: int) -> Asm:
        self.code.extend((Op.MOV, rd, rs))
        return self

    def alu3(self, op: Op, rd: int, ra: int, rb: int) -> Asm:
        self.code.extend((op, rd, ra, rb))
        return self

    def unary(self, op: Op, rd: int, ra: int) -> Asm:
        self.code.extend((op, rd, ra))
        return self

    def emit_u8(self, rs: int) -> Asm:
        self.code.extend((Op.EMIT_U8, rs))
        return self

    def emit_i16le(self, rs: int) -> Asm:
        self.code.extend((Op.EMIT_I16LE, rs))
        return self

    def emit_i32le(self, rs: int) -> Asm:
        self.code.extend((Op.EMIT_I32LE, rs))
        return self

    def emit_i64le(self, rs: int) -> Asm:
        self.code.extend((Op.EMIT_I64LE, rs))
        return self

    def emit_elem(self, rs: int, elem_width: int) -> Asm:
        self.code.extend((EMIT_OP_FOR_WIDTH[elem_width], rs))
        return self

    def read_ch_u8(self, rd: int, ch_idx: int, r_pos: int) -> Asm:
        self.code.extend((Op.READ_CH_U8, rd, ch_idx, r_pos))
        return self

    def read_ch_i16le(self, rd: int, ch_idx: int, r_elem: int) -> Asm:
        self.code.extend((Op.READ_CH_I16LE, rd, ch_idx, r_elem))
        return self

    def read_ch_i32le(self, rd: int, ch_idx: int, r_elem: int) -> Asm:
        self.code.extend((Op.READ_CH_I32LE, rd, ch_idx, r_elem))
        return self

    def read_ch_i64le(self, rd: int, ch_idx: int, r_elem: int) -> Asm:
        self.code.extend((Op.READ_CH_I64LE, rd, ch_idx, r_elem))
        return self

    def read_ch_elem(self, rd: int, ch_idx: int, r_elem: int, elem_width: int) -> Asm:
        self.code.extend((READ_CH_OP_FOR_WIDTH[elem_width], rd, ch_idx, r_elem))
        return self

    def out_len(self, rd: int) -> Asm:
        self.code.extend((Op.OUT_LEN, rd))
        return self

    def out_count(self, rd: int, tmp: int, elem_width: int) -> Asm:
        """Load element count `N = OUT_LEN >> shift(elem_width)` into `rd`."""
        self.out_len(rd)
        sh = SHIFT_FOR_WIDTH[elem_width]
        if sh > 0:
            self.load_imm(tmp, sh).alu3(Op.SHR, rd, rd, tmp)
        return self

    def jnz_back_to(self, rs: int, target_pos: int) -> Asm:
        self.code.append(Op.JNZ)
        self.code.append(rs)
        base = len(self.code)
        rel = target_pos - (base + 1)
        while True:
            enc = encode_i32(rel)
            new_rel = target_pos - (base + len(enc))
            if new_rel == rel:
                self.code.extend(enc)
                break
            rel = new_rel
        return self

    def jmp_back_to(self, target_pos: int) -> Asm:
        self.code.append(Op.JMP)
        base = len(self.code)
        rel = target_pos - (base + 1)
        while True:
            enc = encode_i32(rel)
            new_rel = target_pos - (base + len(enc))
            if new_rel == rel:
                self.code.extend(enc)
                break
            rel = new_rel
        return self

    def call_back_to(self, target_pos: int) -> Asm:
        self.code.append(Op.CALL)
        base = len(self.code)
        rel = target_pos - (base + 1)
        while True:
            enc = encode_i32(rel)
            new_rel = target_pos - (base + len(enc))
            if new_rel == rel:
                self.code.extend(enc)
                break
            rel = new_rel
        return self

    def ret(self) -> Asm:
        self.code.append(Op.RET)
        return self

    def emit_slice(self, data: bytes) -> Asm:
        self.code.append(Op.EMIT_SLICE)
        self.code.extend(encode_u64(len(data)))
        self.code.extend(data)
        return self

    def emit_mem_bytes(self, r_ptr: int, r_len: int) -> Asm:
        self.code.extend((Op.EMIT_MEM_BYTES, r_ptr, r_len))
        return self

    def build_with_zero_guard(self, count_reg: int, body_builder) -> bytes:
        """Prefix a `JZ count_reg, end` guard around a loop body so 0-byte channels never trap (BUG-CODE-02)."""
        body = Asm()
        body_builder(body)
        body_bytes = body.build()
        # JZ count_reg, +len(body_bytes) lands right on trailing HALT!
        self.code.append(Op.JZ)
        self.code.append(count_reg)
        self.code.extend(encode_i32(len(body_bytes)))
        self.code.extend(body_bytes)
        self.halt()
        return self.build()

    def build(self) -> bytes:
        return bytes(self.code)


# ==================== REUSABLE GENERAL-PURPOSE RECIPE EMITTERS ====================


def emit_constant(val: int, elem_width: int = 4) -> bytes:
    a = Asm()
    a.out_count(0, 1, elem_width)  # r0 = N
    def body(b: Asm) -> None:
        b.load_imm(2, 0).load_imm(3, val).load_imm(4, 1)
        lp = b.pos
        b.emit_elem(3, elem_width).alu3(Op.ADD, 2, 2, 4).alu3(Op.CMP_LT, 5, 2, 0).jnz_back_to(5, lp)
    return a.build_with_zero_guard(0, body)


def emit_constant_i32(val: int) -> bytes:
    return emit_constant(val, elem_width=4)


def emit_poly(c0: int, c1: int, c2: int = 0, div_scale: int = 1, elem_width: int = 4) -> bytes:
    """Emit `y[i] = (c0 + c1*i + c2*i^2) // div_scale` using exact Euclidean division."""
    a = Asm()
    a.out_count(0, 1, elem_width)  # r0 = count
    def body(b: Asm) -> None:
        b.load_imm(2, 0)  # r2 = i
        b.load_imm(3, c0)
        b.load_imm(4, c1)
        if c2 != 0:
            b.load_imm(5, c2)
        if div_scale != 1:
            b.load_imm(6, div_scale)
        b.load_imm(7, 1)
        lp = b.pos
        if c2 == 0 and div_scale == 1:
            b.emit_elem(3, elem_width).alu3(Op.ADD, 3, 3, 4)
        elif c2 == 0:
            b.alu3(Op.MUL, 8, 4, 2).alu3(Op.ADD, 8, 8, 3).alu3(Op.DIV_EUCLID, 8, 8, 6)
            b.emit_elem(8, elem_width)
        else:
            b.alu3(Op.MUL, 8, 5, 2)
            b.alu3(Op.ADD, 8, 8, 4)
            b.alu3(Op.MUL, 8, 8, 2)
            b.alu3(Op.ADD, 8, 8, 3)
            if div_scale != 1:
                b.alu3(Op.DIV_EUCLID, 8, 8, 6)
            b.emit_elem(8, elem_width)
        b.alu3(Op.ADD, 2, 2, 7).alu3(Op.CMP_LT, 9, 2, 0).jnz_back_to(9, lp)
    return a.build_with_zero_guard(0, body)


def emit_poly_i32(c0: int, c1: int, c2: int = 0, div_scale: int = 1) -> bytes:
    return emit_poly(c0, c1, c2, div_scale, elem_width=4)


def emit_multi_harmonic(
    offset: int,
    harmonics: Sequence[tuple[float, float, float]],
    linear_slope_fx: int = 0,
    elem_width: int = 4,
    rectify_floor: int | None = None,
) -> bytes:
    """Emit 1..=3 superimposed deterministic harmonics + optional linear trend + optional floor clamp.

    - 1 or 2 harmonics run 100% register-resident (zero scratchpad MEM_LOAD overhead!).
    - Adds `FX_HALF = 2^31` before `>> 32` for unbiased nearest-integer rounding (BUG-CODE-13).
    - Zero-guarded so 0-byte channels never trap (BUG-CODE-02).
    """
    k_count = len(harmonics)
    if not (1 <= k_count <= 3):
        raise ValueError("Supports 1..=3 harmonics")

    a = Asm()
    a.out_count(0, 1, elem_width)  # r0 = N

    def body(b: Asm) -> None:
        # Common setup:
        # r0 = N, r1 = i, r2 = offset_fx (= (offset << 32) + FX_HALF for single-shift rounding!),
        # r3 = linear_slope_fx, r4 = 32, r5 = 1
        b.load_imm(1, 0)
        b.load_imm(2, (offset << 32) + FX_HALF)
        if linear_slope_fx != 0:
            b.load_imm(3, linear_slope_fx)
        b.load_imm(4, 32)
        b.load_imm(5, 1)

        if k_count == 1:
            # 100% register-only: r6=phase, r7=omega, r8=amp
            amp, omega, phi = harmonics[0]
            b.load_imm(6, to_fx(phi))
            b.load_imm(7, to_fx(omega))
            b.load_imm(8, to_fx(amp))
            if rectify_floor is not None:
                b.load_imm(12, rectify_floor)
            lp = b.pos
            b.unary(Op.FX_SIN, 10, 6)
            b.alu3(Op.FX_MUL, 10, 10, 8)
            b.alu3(Op.ADD, 9, 2, 10)
            if linear_slope_fx != 0:
                b.alu3(Op.MUL, 11, 3, 1).alu3(Op.ADD, 9, 9, 11)
            b.alu3(Op.SHR, 9, 9, 4)
            if rectify_floor is not None:
                b.alu3(Op.MAX, 9, 9, 12)
            b.emit_elem(9, elem_width)
            b.alu3(Op.ADD, 6, 6, 7)
            b.alu3(Op.ADD, 1, 1, 5)
            b.alu3(Op.CMP_LT, 13, 1, 0)
            b.jnz_back_to(13, lp)
            return

        if k_count == 2 and rectify_floor is None and linear_slope_fx == 0:
            # 100% register-only 2-harmonic fast path (zero MEM_LOAD!):
            # r6=ph0, r7=w0, r8=a0, r9=ph1, r10=w1, r11=a1, r12/r13/r14 temps
            (a0, w0, p0), (a1, w1, p1) = harmonics[0], harmonics[1]
            b.load_imm(6, to_fx(p0)).load_imm(7, to_fx(w0)).load_imm(8, to_fx(a0))
            b.load_imm(9, to_fx(p1)).load_imm(10, to_fx(w1)).load_imm(11, to_fx(a1))
            lp = b.pos
            b.unary(Op.FX_SIN, 12, 6).alu3(Op.FX_MUL, 12, 12, 8).alu3(Op.ADD, 12, 12, 2)
            b.unary(Op.FX_SIN, 13, 9).alu3(Op.FX_MUL, 13, 13, 11).alu3(Op.ADD, 12, 12, 13)
            b.alu3(Op.SHR, 12, 12, 4)
            b.emit_elem(12, elem_width)
            b.alu3(Op.ADD, 6, 6, 7)
            b.alu3(Op.ADD, 9, 9, 10)
            b.alu3(Op.ADD, 1, 1, 5)
            b.alu3(Op.CMP_LT, 14, 1, 0)
            b.jnz_back_to(14, lp)
            return

        # General 2..=3 harmonic path with phases in r6..r8, omegas in mem[0..k], amps in mem[3..3+k]
        for k, (amp, omega, phi) in enumerate(harmonics):
            b.load_imm(6 + k, to_fx(phi))
            b.load_imm(14, k).load_imm(15, to_fx(omega))
            b.code.extend((Op.MEM_STORE, 14, 15))
            b.load_imm(14, 3 + k).load_imm(15, to_fx(amp))
            b.code.extend((Op.MEM_STORE, 14, 15))
        if rectify_floor is not None:
            b.load_imm(14, 6).load_imm(15, rectify_floor)
            b.code.extend((Op.MEM_STORE, 14, 15))

        lp = b.pos
        if linear_slope_fx != 0:
            b.alu3(Op.MUL, 9, 3, 1).alu3(Op.ADD, 9, 9, 2)
        else:
            b.mov(9, 2)
        for k in range(k_count):
            r_ph = 6 + k
            b.unary(Op.FX_SIN, 10, r_ph)
            b.load_imm(14, 3 + k)
            b.code.extend((Op.MEM_LOAD, 11, 14))
            b.alu3(Op.FX_MUL, 10, 10, 11)
            b.alu3(Op.ADD, 9, 9, 10)
            b.load_imm(14, k)
            b.code.extend((Op.MEM_LOAD, 12, 14))
            b.alu3(Op.ADD, r_ph, r_ph, 12)
        b.alu3(Op.SHR, 9, 9, 4)
        if rectify_floor is not None:
            b.load_imm(14, 6)
            b.code.extend((Op.MEM_LOAD, 12, 14))
            b.alu3(Op.MAX, 9, 9, 12)
        b.emit_elem(9, elem_width)
        b.alu3(Op.ADD, 1, 1, 5)
        b.alu3(Op.CMP_LT, 13, 1, 0)
        b.jnz_back_to(13, lp)

    return a.build_with_zero_guard(0, body)


def emit_multi_harmonic_i32(
    offset: int,
    harmonics: Sequence[tuple[float, float, float]],
    linear_slope_fx: int = 0,
) -> bytes:
    return emit_multi_harmonic(offset, harmonics, linear_slope_fx, elem_width=4)


def emit_damped_harmonic(
    offset: int,
    amp: float,
    decay: float,
    omega: float,
    phi: float,
    elem_width: int = 4,
) -> bytes:
    """Emit `y[i] = round(offset + amp * exp(-decay * i) * sin(omega * i + phi))` via FX_EXP + FX_SIN."""
    a = Asm()
    a.out_count(0, 1, elem_width)

    def body(b: Asm) -> None:
        b.load_imm(1, 0)  # i
        b.load_imm(2, (offset << 32) + FX_HALF)
        b.load_imm(3, to_fx(phi))  # phase
        b.load_imm(4, to_fx(omega))  # d_phase
        b.load_imm(5, 0)  # exponent = -decay * i
        b.load_imm(6, to_fx(-decay))  # d_exp
        b.load_imm(7, to_fx(amp))
        b.load_imm(8, 32)
        b.load_imm(9, 1)
        lp = b.pos
        b.unary(Op.FX_EXP, 10, 5)  # exp(-decay*i)
        b.unary(Op.FX_SIN, 11, 3)  # sin(phase)
        b.alu3(Op.FX_MUL, 10, 10, 11)
        b.alu3(Op.FX_MUL, 10, 10, 7)
        b.alu3(Op.ADD, 10, 10, 2)
        b.alu3(Op.SHR, 10, 10, 8)
        b.emit_elem(10, elem_width)
        b.alu3(Op.ADD, 3, 3, 4)
        b.alu3(Op.ADD, 5, 5, 6)
        b.alu3(Op.ADD, 1, 1, 9)
        b.alu3(Op.CMP_LT, 12, 1, 0)
        b.jnz_back_to(12, lp)

    return a.build_with_zero_guard(0, body)


def emit_chirp(
    offset: int,
    amp: float,
    w0: float,
    alpha: float,
    phi: float,
    elem_width: int = 4,
) -> bytes:
    """Emit quadratic-phase frequency chirp `y[i] = round(offset + amp * sin(phi + w0*i + alpha*i^2))`."""
    # Phase recurrence: ph[0] = phi, dph[0] = w0 + alpha, ph[i+1] = ph[i] + dph[i], dph[i+1] = dph[i] + 2*alpha
    a = Asm()
    a.out_count(0, 1, elem_width)

    def body(b: Asm) -> None:
        b.load_imm(1, 0)  # i
        b.load_imm(2, (offset << 32) + FX_HALF)
        b.load_imm(3, to_fx(phi))
        b.load_imm(4, to_fx(w0 + alpha))
        b.load_imm(5, to_fx(2.0 * alpha))
        b.load_imm(6, to_fx(amp))
        b.load_imm(7, 32)
        b.load_imm(8, 1)
        lp = b.pos
        b.unary(Op.FX_SIN, 9, 3)
        b.alu3(Op.FX_MUL, 9, 9, 6)
        b.alu3(Op.ADD, 9, 9, 2)
        b.alu3(Op.SHR, 9, 9, 7)
        b.emit_elem(9, elem_width)
        b.alu3(Op.ADD, 3, 3, 4)
        b.alu3(Op.ADD, 4, 4, 5)
        b.alu3(Op.ADD, 1, 1, 8)
        b.alu3(Op.CMP_LT, 10, 1, 0)
        b.jnz_back_to(10, lp)

    return a.build_with_zero_guard(0, body)


def emit_lcg_u32(x0: int, a_mul: int, c_inc: int, modulus_mask: int = 0xFFFF_FFFF) -> bytes:
    """Emit `x[0] = x0; x[i] = (a * x[i-1] + c) & modulus_mask` (supports mod 2^32 and mod 2^31)."""
    a = Asm()
    a.out_count(0, 1, 4)

    def body(b: Asm) -> None:
        b.load_imm(2, 0)
        b.load_imm(3, x0 & modulus_mask)
        b.load_imm(4, a_mul & modulus_mask)
        b.load_imm(5, c_inc & modulus_mask)
        b.load_imm(6, modulus_mask)
        b.load_imm(7, 1)
        lp = b.pos
        b.emit_i32le(3)
        b.alu3(Op.MUL, 3, 3, 4)
        b.alu3(Op.ADD, 3, 3, 5)
        b.alu3(Op.AND, 3, 3, 6)
        b.alu3(Op.ADD, 2, 2, 7)
        b.alu3(Op.CMP_LT, 8, 2, 0)
        b.jnz_back_to(8, lp)

    return a.build_with_zero_guard(0, body)


def emit_lcg_u64(x0: int, a_mul: int, c_inc: int) -> bytes:
    """Emit 64-bit wrapping LCG `x[i] = (a * x[i-1] + c) mod 2^64` via `EMIT_I64LE`."""
    def to_s64(u: int) -> int:
        u &= (1 << 64) - 1
        return u - (1 << 64) if u >= (1 << 63) else u

    a = Asm()
    a.out_count(0, 1, 8)

    def body(b: Asm) -> None:
        b.load_imm(2, 0)
        b.load_imm(3, to_s64(x0))
        b.load_imm(4, to_s64(a_mul))
        b.load_imm(5, to_s64(c_inc))
        b.load_imm(6, 1)
        lp = b.pos
        b.emit_i64le(3)
        b.alu3(Op.MUL, 3, 3, 4)
        b.alu3(Op.ADD, 3, 3, 5)
        b.alu3(Op.ADD, 2, 2, 6)
        b.alu3(Op.CMP_LT, 7, 2, 0)
        b.jnz_back_to(7, lp)

    return a.build_with_zero_guard(0, body)


def emit_linear_rec2_u32(x0: int, x1: int, alpha: int, beta: int, gamma: int = 0) -> bytes:
    """Emit order-2 linear recurrence mod 2^32: `x[i] = (alpha*x[i-1] + beta*x[i-2] + gamma) mod 2^32`."""
    a = Asm()
    a.out_count(0, 1, 4)

    def body(b: Asm) -> None:
        b.load_imm(2, 0)
        b.load_imm(3, x0 & 0xFFFF_FFFF)
        b.load_imm(4, x1 & 0xFFFF_FFFF)
        b.load_imm(5, alpha)
        b.load_imm(6, beta)
        b.load_imm(7, gamma)
        b.load_imm(8, 0xFFFF_FFFF)
        b.load_imm(9, 1)
        lp = b.pos
        b.emit_i32le(3)
        b.alu3(Op.MUL, 10, 4, 5)
        b.alu3(Op.MUL, 11, 3, 6)
        b.alu3(Op.ADD, 10, 10, 11)
        if gamma != 0:
            b.alu3(Op.ADD, 10, 10, 7)
        b.alu3(Op.AND, 10, 10, 8)
        b.mov(3, 4).mov(4, 10)
        b.alu3(Op.ADD, 2, 2, 9)
        b.alu3(Op.CMP_LT, 12, 2, 0)
        b.jnz_back_to(12, lp)

    return a.build_with_zero_guard(0, body)


def emit_causal_unary_quad(
    src_ch: int,
    a_c: int,
    b_c: int,
    d_c: int,
    div_scale: int,
    elem_width: int = 4,
    src_width: int = 4,
) -> bytes:
    """Emit `y[i] = (a_c * ch[src]^2 + b_c * ch[src] + d_c) // div_scale` (Euclidean)."""
    a = Asm()
    a.out_count(0, 1, elem_width)

    def body(b: Asm) -> None:
        b.load_imm(2, 0)
        b.load_imm(3, a_c)
        b.load_imm(4, b_c)
        b.load_imm(5, d_c)
        b.load_imm(6, div_scale)
        b.load_imm(7, 1)
        lp = b.pos
        b.read_ch_elem(8, src_ch, 2, src_width)
        if a_c == 0:
            b.alu3(Op.MUL, 9, 8, 4).alu3(Op.ADD, 9, 9, 5)
        else:
            b.alu3(Op.MUL, 9, 8, 3).alu3(Op.ADD, 9, 9, 4).alu3(Op.MUL, 9, 9, 8).alu3(Op.ADD, 9, 9, 5)
        if div_scale != 1:
            b.alu3(Op.DIV_EUCLID, 9, 9, 6)
        b.emit_elem(9, elem_width)
        b.alu3(Op.ADD, 2, 2, 7).alu3(Op.CMP_LT, 10, 2, 0).jnz_back_to(10, lp)

    return a.build_with_zero_guard(0, body)


def emit_causal_unary_quad_i32(src_ch: int, a_c: int, b_c: int, d_c: int, div_scale: int) -> bytes:
    return emit_causal_unary_quad(src_ch, a_c, b_c, d_c, div_scale, elem_width=4, src_width=4)


def emit_causal_bilinear(
    ch_a: int,
    ch_b: int,
    c_ab: int,
    c_a: int,
    c_b: int,
    c_0: int,
    div_scale: int,
    elem_width: int = 4,
    width_a: int = 4,
    width_b: int = 4,
) -> bytes:
    """Emit `y[i] = (c_ab * ch[a]*ch[b] + c_a * ch[a] + c_b * ch[b] + c_0) // div_scale` (Euclidean)."""
    a = Asm()
    a.out_count(0, 1, elem_width)

    def body(b: Asm) -> None:
        b.load_imm(2, 0)
        b.load_imm(3, c_ab)
        b.load_imm(4, c_a)
        b.load_imm(5, c_b)
        b.load_imm(6, c_0)
        b.load_imm(7, div_scale)
        b.load_imm(8, 1)
        lp = b.pos
        b.read_ch_elem(9, ch_a, 2, width_a)
        b.read_ch_elem(10, ch_b, 2, width_b)
        b.mov(11, 6)
        if c_ab != 0:
            b.alu3(Op.MUL, 12, 9, 10).alu3(Op.MUL, 12, 12, 3).alu3(Op.ADD, 11, 11, 12)
        if c_a != 0:
            b.alu3(Op.MUL, 12, 9, 4).alu3(Op.ADD, 11, 11, 12)
        if c_b != 0:
            b.alu3(Op.MUL, 12, 10, 5).alu3(Op.ADD, 11, 11, 12)
        if div_scale != 1:
            b.alu3(Op.DIV_EUCLID, 11, 11, 7)
        b.emit_elem(11, elem_width)
        b.alu3(Op.ADD, 2, 2, 8).alu3(Op.CMP_LT, 13, 2, 0).jnz_back_to(13, lp)

    return a.build_with_zero_guard(0, body)


def emit_causal_bilinear_i32(
    ch_a: int, ch_b: int, c_ab: int, c_a: int, c_b: int, c_0: int, div_scale: int
) -> bytes:
    return emit_causal_bilinear(ch_a, ch_b, c_ab, c_a, c_b, c_0, div_scale, elem_width=4)
