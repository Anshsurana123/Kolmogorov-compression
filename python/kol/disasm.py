"""Panic-free human-readable disassembler for `KolVM` v0.1 & v0.2 bytecode (41 opcodes)."""

from __future__ import annotations

from kol.asm import FX_ONE, Op


def _decode_u64(data: bytes, pos: int) -> tuple[int, int] | None:
    result = 0
    shift = 0
    while pos < len(data):
        b = data[pos]
        pos += 1
        if shift == 63 and (b & 0xFE) != 0:
            return None
        result |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            return result, pos
        shift += 7
        if shift > 63:
            return None
    return None


def _decode_i64(data: bytes, pos: int) -> tuple[int, int] | None:
    res = _decode_u64(data, pos)
    if res is None:
        return None
    u, next_pos = res
    v = (u >> 1) ^ -(u & 1)
    return v, next_pos


def disassemble_kolvm(code: bytes) -> str:
    """Decode raw `KolVM` bytecode safely without raising on truncated/malformed input."""
    lines: list[str] = []
    pc = 0
    n = len(code)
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
        Op.DIV_EUCLID: "DIV_EUCLID",
        Op.MIN: "MIN",
        Op.MAX: "MAX",
        Op.MUL_HI_S: "MUL_HI_S",
        Op.MUL_HI_U: "MUL_HI_U",
        Op.STEP_PRED: "STEP_PRED",
        Op.STEP_LATENT: "STEP_LATENT",
        Op.STEP_DIST: "STEP_DIST",
    }
    unary_names = {
        Op.FX_SIN: "FX_SIN",
        Op.FX_COS: "FX_COS",
        Op.FX_SQRT: "FX_SQRT",
        Op.ABS: "ABS",
        Op.FX_EXP: "FX_EXP",
        Op.FX_LN: "FX_LN",
        Op.BIT_LEN: "BIT_LEN",
    }
    single_reg_names = {
        Op.EMIT_U8: "EMIT_U8",
        Op.EMIT_I16LE: "EMIT_I16LE",
        Op.EMIT_I32LE: "EMIT_I32LE",
        Op.EMIT_I64LE: "EMIT_I64LE",
        Op.OUT_LEN: "OUT_LEN",
    }
    read_ch_names = {
        Op.READ_CH_U8: "READ_CH_U8",
        Op.READ_CH_I16LE: "READ_CH_I16LE",
        Op.READ_CH_I32LE: "READ_CH_I32LE",
        Op.READ_CH_I64LE: "READ_CH_I64LE",
    }

    while pc < n:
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
            if pc >= n:
                lines.append(f"{start:04d}: LOAD_IMM <TRUNCATED>")
                break
            rd = code[pc]
            pc += 1
            dec = _decode_i64(code, pc)
            if dec is None:
                lines.append(f"{start:04d}: LOAD_IMM r{rd}, <TRUNCATED_VARINT>")
                break
            imm, pc = dec
            fx_hint = f"  # FX={imm / FX_ONE:.5f}" if abs(imm) >= (1 << 24) and abs(imm) < (1 << 50) else ""
            lines.append(f"{start:04d}: LOAD_IMM r{rd}, {imm}{fx_hint}")
        elif op == Op.MOV:
            if pc + 2 > n:
                lines.append(f"{start:04d}: MOV <TRUNCATED>")
                break
            rd, rs = code[pc], code[pc + 1]
            pc += 2
            lines.append(f"{start:04d}: MOV r{rd}, r{rs}")
        elif op in alu3_names:
            if pc + 3 > n:
                lines.append(f"{start:04d}: {alu3_names[op]} <TRUNCATED>")
                break
            rd, ra, rb = code[pc], code[pc + 1], code[pc + 2]
            pc += 3
            lines.append(f"{start:04d}: {alu3_names[op]} r{rd}, r{ra}, r{rb}")
        elif op in unary_names:
            if pc + 2 > n:
                lines.append(f"{start:04d}: {unary_names[op]} <TRUNCATED>")
                break
            rd, ra = code[pc], code[pc + 1]
            pc += 2
            lines.append(f"{start:04d}: {unary_names[op]} r{rd}, r{ra}")
        elif op == Op.JMP:
            dec = _decode_i64(code, pc)
            if dec is None:
                lines.append(f"{start:04d}: JMP <TRUNCATED_VARINT>")
                break
            rel, pc = dec
            lines.append(f"{start:04d}: JMP {pc + rel:04d} (rel {rel:+d})")
        elif op in (Op.JZ, Op.JNZ):
            nm = "JZ" if op == Op.JZ else "JNZ"
            if pc >= n:
                lines.append(f"{start:04d}: {nm} <TRUNCATED>")
                break
            rs = code[pc]
            pc += 1
            dec = _decode_i64(code, pc)
            if dec is None:
                lines.append(f"{start:04d}: {nm} r{rs}, <TRUNCATED_VARINT>")
                break
            rel, pc = dec
            lines.append(f"{start:04d}: {nm} r{rs}, {pc + rel:04d} (rel {rel:+d})")
        elif op in (Op.MEM_LOAD, Op.MEM_STORE):
            nm = "MEM_LOAD" if op == Op.MEM_LOAD else "MEM_STORE"
            if pc + 2 > n:
                lines.append(f"{start:04d}: {nm} <TRUNCATED>")
                break
            r1, r2 = code[pc], code[pc + 1]
            pc += 2
            lines.append(f"{start:04d}: {nm} r{r1}, r{r2}")
        elif op in single_reg_names:
            if pc >= n:
                lines.append(f"{start:04d}: {single_reg_names[op]} <TRUNCATED>")
                break
            r1 = code[pc]
            pc += 1
            lines.append(f"{start:04d}: {single_reg_names[op]} r{r1}")
        elif op in read_ch_names:
            if pc + 3 > n:
                lines.append(f"{start:04d}: {read_ch_names[op]} <TRUNCATED>")
                break
            rd, ch_idx, r_pos = code[pc], code[pc + 1], code[pc + 2]
            pc += 3
            lines.append(f"{start:04d}: {read_ch_names[op]} r{rd}, ch[{ch_idx}], r{r_pos}")

    return "\n".join(lines)
