"""Human-readable disassembler for `KolVM` v0.1 bytecode (for inspection, logs, and X-Ray demo)."""

from __future__ import annotations

from kol.asm import FX_ONE, Op


def _decode_u64(data: bytes, pos: int) -> tuple[int, int]:
    result = 0
    shift = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return result, pos
        shift += 7
    raise ValueError("Truncated varint")


def _decode_i64(data: bytes, pos: int) -> tuple[int, int]:
    u, pos = _decode_u64(data, pos)
    v = (u >> 1) ^ -(u & 1)
    return v, pos


def disassemble_kolvm(code: bytes) -> str:
    """Decode raw `KolVM` bytecode into clean, offset-annotated assembly lines."""
    lines: list[str] = []
    pc = 0
    alu3_names = {
        Op.ADD: "ADD",
        Op.SUB: "SUB",
        Op.MUL: "MUL",
        Op.DIV: "DIV",
        Op.MOD: "MOD",
        Op.AND: "AND",
        Op.OR: "OR",
        Op.XOR: "XOR",
        Op.SHL: "SHL",
        Op.SHR: "SHR",
        Op.SHR_U: "SHR_U",
        Op.FX_MUL: "FX_MUL",
        Op.FX_DIV: "FX_DIV",
        Op.CMP_LT: "CMP_LT",
        Op.CMP_EQ: "CMP_EQ",
    }
    unary_names = {Op.FX_SIN: "FX_SIN", Op.FX_COS: "FX_COS", Op.FX_SQRT: "FX_SQRT"}

    while pc < len(code):
        start = pc
        op_b = code[pc]
        pc += 1
        try:
            op = Op(op_b)
        except ValueError:
            lines.append(f"{start:04d}: INVALID_OP 0x{op_b:02X}")
            break

        if op == Op.HALT:
            lines.append(f"{start:04d}: HALT")
        elif op == Op.LOAD_IMM:
            rd = code[pc]
            pc += 1
            imm, pc = _decode_i64(code, pc)
            fx_hint = f"  # FX={imm / FX_ONE:.5f}" if abs(imm) >= (1 << 24) and abs(imm) < (1 << 50) else ""
            lines.append(f"{start:04d}: LOAD_IMM r{rd}, {imm}{fx_hint}")
        elif op == Op.MOV:
            rd, rs = code[pc], code[pc + 1]
            pc += 2
            lines.append(f"{start:04d}: MOV r{rd}, r{rs}")
        elif op in alu3_names:
            rd, ra, rb = code[pc], code[pc + 1], code[pc + 2]
            pc += 3
            lines.append(f"{start:04d}: {alu3_names[op]} r{rd}, r{ra}, r{rb}")
        elif op in unary_names:
            rd, ra = code[pc], code[pc + 1]
            pc += 2
            lines.append(f"{start:04d}: {unary_names[op]} r{rd}, r{ra}")
        elif op == Op.JMP:
            rel, pc = _decode_i64(code, pc)
            lines.append(f"{start:04d}: JMP {pc + rel:04d} (rel {rel:+d})")
        elif op in (Op.JZ, Op.JNZ):
            rs = code[pc]
            pc += 1
            rel, pc = _decode_i64(code, pc)
            nm = "JZ" if op == Op.JZ else "JNZ"
            lines.append(f"{start:04d}: {nm} r{rs}, {pc + rel:04d} (rel {rel:+d})")
        elif op in (Op.MEM_LOAD, Op.MEM_STORE):
            r1, r2 = code[pc], code[pc + 1]
            pc += 2
            nm = "MEM_LOAD" if op == Op.MEM_LOAD else "MEM_STORE"
            lines.append(f"{start:04d}: {nm} r{r1}, r{r2}")
        elif op in (Op.EMIT_U8, Op.EMIT_I32LE, Op.OUT_LEN):
            r1 = code[pc]
            pc += 1
            nm = {Op.EMIT_U8: "EMIT_U8", Op.EMIT_I32LE: "EMIT_I32LE", Op.OUT_LEN: "OUT_LEN"}[op]
            lines.append(f"{start:04d}: {nm} r{r1}")
        elif op in (Op.READ_CH_U8, Op.READ_CH_I32LE):
            rd, ch_idx, r_pos = code[pc], code[pc + 1], code[pc + 2]
            pc += 3
            nm = "READ_CH_U8" if op == Op.READ_CH_U8 else "READ_CH_I32LE"
            lines.append(f"{start:04d}: {nm} r{rd}, ch[{ch_idx}], r{r_pos}")

    return "\n".join(lines)
