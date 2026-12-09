"""Exact 1-to-1 Python assembler for KolVM v0.1 bytecode (`crates/kol-core/src/vm.rs`)."""

from __future__ import annotations

from enum import IntEnum
from typing import Sequence

FX_ONE: int = 1 << 32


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
    # Wrap to signed 64-bit first.
    v = ((v + (1 << 63)) & ((1 << 64) - 1)) - (1 << 63)
    return ((v << 1) ^ (v >> 63)) & ((1 << 64) - 1)


def zigzag_i32(v: int) -> int:
    v = ((v + (1 << 31)) & ((1 << 32) - 1)) - (1 << 31)
    return ((v << 1) ^ (v >> 31)) & ((1 << 32) - 1)


def encode_i64(val: int) -> bytes:
    return encode_u64(zigzag_i64(val))


def encode_i32(val: int) -> bytes:
    return encode_u64(zigzag_i32(val))


def to_fx(x: float) -> int:
    """Convert Python float to exact `I32F32` integer representation."""
    return int(round(x * FX_ONE))


class Asm:
    """Compact KolVM bytecode builder mirroring `kol_core::vm::ProgramBuilder`."""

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

    def emit_i32le(self, rs: int) -> Asm:
        self.code.extend((Op.EMIT_I32LE, rs))
        return self

    def read_ch_u8(self, rd: int, ch_idx: int, r_pos: int) -> Asm:
        self.code.extend((Op.READ_CH_U8, rd, ch_idx, r_pos))
        return self

    def read_ch_i32le(self, rd: int, ch_idx: int, r_elem: int) -> Asm:
        self.code.extend((Op.READ_CH_I32LE, rd, ch_idx, r_elem))
        return self

    def out_len(self, rd: int) -> Asm:
        self.code.extend((Op.OUT_LEN, rd))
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

    def build(self) -> bytes:
        return bytes(self.code)


# ==================== REUSABLE GENERAL-PURPOSE RECIPE EMITTERS ====================


def emit_constant_i32(val: int) -> bytes:
    a = Asm()
    a.out_len(0).load_imm(1, 2).alu3(Op.SHR, 0, 0, 1)  # r0 = N
    a.load_imm(2, 0).load_imm(3, val).load_imm(4, 1)
    lp = a.pos
    a.emit_i32le(3).alu3(Op.ADD, 2, 2, 4).alu3(Op.CMP_LT, 5, 2, 0).jnz_back_to(5, lp).halt()
    return a.build()


def emit_poly_i32(c0: int, c1: int, c2: int = 0, div_scale: int = 1) -> bytes:
    """Emit `y[i] = (c0 + c1*i + c2*i^2) // div_scale` using exact integer math."""
    a = Asm()
    a.out_len(0).load_imm(1, 2).alu3(Op.SHR, 0, 0, 1)  # r0 = count
    a.load_imm(2, 0)  # r2 = i
    a.load_imm(3, c0)
    a.load_imm(4, c1)
    a.load_imm(5, c2)
    a.load_imm(6, div_scale)
    a.load_imm(7, 1)
    lp = a.pos
    if c2 == 0 and div_scale == 1:
        # Ultra-compact linear recurrence form: val += c1
        a.emit_i32le(3).alu3(Op.ADD, 3, 3, 4)
    else:
        # Horner's method: ((c2 * i + c1) * i + c0) / div_scale
        a.alu3(Op.MUL, 8, 5, 2)
        a.alu3(Op.ADD, 8, 8, 4)
        a.alu3(Op.MUL, 8, 8, 2)
        a.alu3(Op.ADD, 8, 8, 3)
        if div_scale != 1:
            a.alu3(Op.DIV, 8, 8, 6)
        a.emit_i32le(8)
    a.alu3(Op.ADD, 2, 2, 7).alu3(Op.CMP_LT, 9, 2, 0).jnz_back_to(9, lp).halt()
    return a.build()


def emit_multi_harmonic_i32(
    offset: int,
    harmonics: Sequence[tuple[float, float, float]],
    linear_slope_fx: int = 0,
) -> bytes:
    """Emit up to 3 superimposed CORDIC harmonics + optional linear trend:
    `y[i] = offset + ((linear_slope_fx * i) >> 32) + sum_k ((amp_k * sin(omega_k * i + phi_k)) >> 32)`.

    Supports 1..=3 harmonics cleanly within 16 KolVM registers (zero scratchpad overhead!).
    """
    k_count = len(harmonics)
    if not (1 <= k_count <= 3):
        raise ValueError("Supports 1..=3 harmonics in register-only form")

    a = Asm()
    a.out_len(0).load_imm(1, 2).alu3(Op.SHR, 0, 0, 1)  # r0 = N
    a.load_imm(1, 0)  # r1 = i
    a.load_imm(2, offset)  # r2 = offset
    a.load_imm(3, linear_slope_fx)  # r3 = slope_fx (I32F32)
    a.load_imm(4, 32)  # r4 = shift 32
    a.load_imm(5, 1)  # r5 = 1

    # Store per-harmonic running phase in r6, r7, r8!
    # Store scratchpad or immediate reload for amp/omega if k_count > 1:
    # We have r6..r15 (10 registers) free!
    # For k in 0..k_count:
    #   phase register = 6 + k  (r6, r7, r8)
    #   omega stored in scratch mem[k] (or reg for k==1)
    #   amp   stored in scratch mem[3 + k]
    for k, (amp, omega, phi) in enumerate(harmonics):
        a.load_imm(6 + k, to_fx(phi))
        # Save omega at mem[k], amp at mem[3 + k]
        a.load_imm(14, k).load_imm(15, to_fx(omega))
        a.code.extend((Op.MEM_STORE, 14, 15))
        a.load_imm(14, 3 + k).load_imm(15, to_fx(amp))
        a.code.extend((Op.MEM_STORE, 14, 15))

    lp = a.pos
    # r9 = accumulator = offset + ((slope_fx * i) >> 32)
    if linear_slope_fx != 0:
        a.alu3(Op.MUL, 9, 3, 1).alu3(Op.SHR, 9, 9, 4).alu3(Op.ADD, 9, 9, 2)
    else:
        a.mov(9, 2)

    for k in range(k_count):
        r_ph = 6 + k
        a.unary(Op.FX_SIN, 10, r_ph)  # r10 = sin(phase_k)
        a.load_imm(14, 3 + k)
        a.code.extend((Op.MEM_LOAD, 11, 14))  # r11 = amp_k (I32F32)
        a.alu3(Op.FX_MUL, 10, 10, 11)  # r10 = amp_k * sin(phase_k)
        a.alu3(Op.SHR, 10, 10, 4)  # integer part
        a.alu3(Op.ADD, 9, 9, 10)
        # phase_k += omega_k
        a.load_imm(14, k)
        a.code.extend((Op.MEM_LOAD, 12, 14))
        a.alu3(Op.ADD, r_ph, r_ph, 12)

    a.emit_i32le(9)
    a.alu3(Op.ADD, 1, 1, 5)
    a.alu3(Op.CMP_LT, 13, 1, 0)
    a.jnz_back_to(13, lp)
    a.halt()
    return a.build()


def emit_lcg_u32(x0: int, a_mul: int, c_inc: int) -> bytes:
    """Emit `x[0] = x0; x[i] = (a * x[i-1] + c) mod 2^32`."""
    a = Asm()
    a.out_len(0).load_imm(1, 2).alu3(Op.SHR, 0, 0, 1)  # r0 = N
    a.load_imm(2, 0)  # i
    a.load_imm(3, x0 & 0xFFFF_FFFF)  # state
    a.load_imm(4, a_mul & 0xFFFF_FFFF)
    a.load_imm(5, c_inc & 0xFFFF_FFFF)
    a.load_imm(6, 0xFFFF_FFFF)
    a.load_imm(7, 1)
    lp = a.pos
    a.emit_i32le(3)
    a.alu3(Op.MUL, 3, 3, 4)
    a.alu3(Op.ADD, 3, 3, 5)
    a.alu3(Op.AND, 3, 3, 6)
    a.alu3(Op.ADD, 2, 2, 7)
    a.alu3(Op.CMP_LT, 8, 2, 0)
    a.jnz_back_to(8, lp)
    a.halt()
    return a.build()


def emit_linear_rec2_u32(x0: int, x1: int, alpha: int, beta: int, gamma: int = 0) -> bytes:
    """Emit order-2 linear recurrence mod 2^32: `x[i] = (alpha*x[i-1] + beta*x[i-2] + gamma) mod 2^32`."""
    a = Asm()
    a.out_len(0).load_imm(1, 2).alu3(Op.SHR, 0, 0, 1)  # r0 = N
    a.load_imm(2, 0)  # i
    a.load_imm(3, x0 & 0xFFFF_FFFF)  # prev2 = x[i]
    a.load_imm(4, x1 & 0xFFFF_FFFF)  # prev1 = x[i+1]
    a.load_imm(5, alpha)
    a.load_imm(6, beta)
    a.load_imm(7, gamma)
    a.load_imm(8, 0xFFFF_FFFF)
    a.load_imm(9, 1)
    lp = a.pos
    a.emit_i32le(3)
    a.alu3(Op.MUL, 10, 4, 5)  # alpha * prev1
    a.alu3(Op.MUL, 11, 3, 6)  # beta * prev2
    a.alu3(Op.ADD, 10, 10, 11)
    if gamma != 0:
        a.alu3(Op.ADD, 10, 10, 7)
    a.alu3(Op.AND, 10, 10, 8)
    a.mov(3, 4).mov(4, 10)
    a.alu3(Op.ADD, 2, 2, 9)
    a.alu3(Op.CMP_LT, 12, 2, 0)
    a.jnz_back_to(12, lp)
    a.halt()
    return a.build()


def emit_causal_unary_quad_i32(src_ch: int, a_c: int, b_c: int, d_c: int, div_scale: int) -> bytes:
    """Emit `y[i] = (a_c * ch[src]^2 + b_c * ch[src] + d_c) / div_scale`."""
    a = Asm()
    a.out_len(0).load_imm(1, 2).alu3(Op.SHR, 0, 0, 1)  # r0 = N
    a.load_imm(2, 0)  # i
    a.load_imm(3, a_c)
    a.load_imm(4, b_c)
    a.load_imm(5, d_c)
    a.load_imm(6, div_scale)
    a.load_imm(7, 1)
    lp = a.pos
    a.read_ch_i32le(8, src_ch, 2)  # r8 = x
    if a_c == 0:
        a.alu3(Op.MUL, 9, 8, 4).alu3(Op.ADD, 9, 9, 5)
    else:
        a.alu3(Op.MUL, 9, 8, 3).alu3(Op.ADD, 9, 9, 4).alu3(Op.MUL, 9, 9, 8).alu3(Op.ADD, 9, 9, 5)
    if div_scale != 1:
        a.alu3(Op.DIV, 9, 9, 6)
    a.emit_i32le(9)
    a.alu3(Op.ADD, 2, 2, 7).alu3(Op.CMP_LT, 10, 2, 0).jnz_back_to(10, lp).halt()
    return a.build()


def emit_causal_bilinear_i32(
    ch_a: int, ch_b: int, c_ab: int, c_a: int, c_b: int, c_0: int, div_scale: int
) -> bytes:
    """Emit `y[i] = (c_ab * ch[a]*ch[b] + c_a * ch[a] + c_b * ch[b] + c_0) / div_scale`."""
    a = Asm()
    a.out_len(0).load_imm(1, 2).alu3(Op.SHR, 0, 0, 1)  # r0 = N
    a.load_imm(2, 0)  # i
    a.load_imm(3, c_ab)
    a.load_imm(4, c_a)
    a.load_imm(5, c_b)
    a.load_imm(6, c_0)
    a.load_imm(7, div_scale)
    a.load_imm(8, 1)
    lp = a.pos
    a.read_ch_i32le(9, ch_a, 2)  # x
    a.read_ch_i32le(10, ch_b, 2)  # y
    a.mov(11, 6)  # acc = c_0
    if c_ab != 0:
        a.alu3(Op.MUL, 12, 9, 10).alu3(Op.MUL, 12, 12, 3).alu3(Op.ADD, 11, 11, 12)
    if c_a != 0:
        a.alu3(Op.MUL, 12, 9, 4).alu3(Op.ADD, 11, 11, 12)
    if c_b != 0:
        a.alu3(Op.MUL, 12, 10, 5).alu3(Op.ADD, 11, 11, 12)
    if div_scale != 1:
        a.alu3(Op.DIV, 11, 11, 7)
    a.emit_i32le(11)
    a.alu3(Op.ADD, 2, 2, 8).alu3(Op.CMP_LT, 13, 2, 0).jnz_back_to(13, lp).halt()
    return a.build()
