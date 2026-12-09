//! Panic-free, zero-`core::fmt` `#![no_std]` disassembler for `KolVM` v0.1 & v0.2 bytecode (41 opcodes).

use alloc::string::String;

use crate::varint::{decode_i32, decode_i64};

fn push_u64(out: &mut String, mut v: u64) {
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut n = 0usize;
    while v > 0 {
        buf[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        out.push(buf[n] as char);
    }
}

fn push_i64(out: &mut String, v: i64) {
    if v < 0 {
        out.push('-');
        push_u64(out, v.unsigned_abs());
    } else {
        push_u64(out, v as u64);
    }
}

fn push_signed_i32(out: &mut String, v: i32) {
    if v >= 0 {
        out.push('+');
        push_u64(out, v as u64);
    } else {
        out.push('-');
        push_u64(out, v.unsigned_abs() as u64);
    }
}

fn push_padded_u64(out: &mut String, mut v: u64, width: usize) {
    let mut buf = [b'0'; 20];
    let mut n = 0usize;
    while v > 0 || n < width {
        buf[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        out.push(buf[n] as char);
    }
}

fn push_addr_prefix(out: &mut String, addr: usize) {
    if !out.is_empty() {
        out.push('\n');
    }
    push_padded_u64(out, addr as u64, 4);
    out.push_str(": ");
}

fn push_reg(out: &mut String, r: u8) {
    out.push('r');
    push_u64(out, r as u64);
}

fn push_hex2(out: &mut String, b: u8) {
    const HEX: &[u8; 16] = b"0123456789ABCDEF";
    out.push(HEX[(b >> 4) as usize] as char);
    out.push(HEX[(b & 0x0F) as usize] as char);
}

fn alu3_name(op: u8) -> Option<&'static str> {
    match op {
        0x03 => Some("ADD"),
        0x04 => Some("SUB"),
        0x05 => Some("MUL"),
        0x06 => Some("DIV"),
        0x07 => Some("MOD"),
        0x08 => Some("AND"),
        0x09 => Some("OR"),
        0x0A => Some("XOR"),
        0x0B => Some("SHL"),
        0x0C => Some("SHR"),
        0x0D => Some("SHR_U"),
        0x0E => Some("FX_MUL"),
        0x0F => Some("FX_DIV"),
        0x13 => Some("CMP_LT"),
        0x14 => Some("CMP_EQ"),
        0x1F => Some("DIV_EUCLID"),
        0x25 => Some("MIN"),
        0x26 => Some("MAX"),
        _ => None,
    }
}

fn unary_name(op: u8) -> Option<&'static str> {
    match op {
        0x10 => Some("FX_SIN"),
        0x11 => Some("FX_COS"),
        0x12 => Some("FX_SQRT"),
        0x24 => Some("ABS"),
        0x27 => Some("FX_EXP"),
        0x28 => Some("FX_LN"),
        _ => None,
    }
}

/// Disassemble `KolVM` bytecode safely without ever panicking or invoking `core::fmt`.
#[inline(never)]
pub fn disassemble_bytecode(code: &[u8]) -> String {
    let mut out = String::with_capacity(code.len().saturating_mul(6));
    let mut pc = 0usize;

    while pc < code.len() {
        let start = pc;
        let op = code[pc];
        pc += 1;
        push_addr_prefix(&mut out, start);

        if op == 0x00 {
            out.push_str("HALT");
            continue;
        }
        if op == 0x01 {
            let Some(&rd) = code.get(pc) else {
                out.push_str("LOAD_IMM <TRUNCATED>");
                break;
            };
            pc += 1;
            out.push_str("LOAD_IMM ");
            push_reg(&mut out, rd);
            out.push_str(", ");
            match decode_i64(code, &mut pc) {
                Ok(imm) => {
                    push_i64(&mut out, imm);
                    let mag = imm.unsigned_abs();
                    if mag >= (1u64 << 24) && mag < (1u64 << 50) {
                        let whole = mag >> 32;
                        let frac = ((mag & 0xFFFF_FFFF) * 100_000 + (1u64 << 31)) >> 32;
                        let (w, f) = if frac >= 100_000 { (whole + 1, 0) } else { (whole, frac) };
                        out.push_str("  # FX=");
                        if imm < 0 {
                            out.push('-');
                        }
                        push_u64(&mut out, w);
                        out.push('.');
                        push_padded_u64(&mut out, f, 5);
                    }
                }
                Err(_) => {
                    out.push_str("<TRUNCATED_VARINT>");
                    break;
                }
            }
            continue;
        }
        if op == 0x02 {
            let Some(args) = code.get(pc..pc.saturating_add(2)) else {
                out.push_str("MOV <TRUNCATED>");
                break;
            };
            pc += 2;
            out.push_str("MOV ");
            push_reg(&mut out, args[0]);
            out.push_str(", ");
            push_reg(&mut out, args[1]);
            continue;
        }
        if let Some(nm) = alu3_name(op) {
            out.push_str(nm);
            let Some(args) = code.get(pc..pc.saturating_add(3)) else {
                out.push_str(" <TRUNCATED>");
                break;
            };
            pc += 3;
            out.push(' ');
            push_reg(&mut out, args[0]);
            out.push_str(", ");
            push_reg(&mut out, args[1]);
            out.push_str(", ");
            push_reg(&mut out, args[2]);
            continue;
        }
        if let Some(nm) = unary_name(op) {
            out.push_str(nm);
            let Some(args) = code.get(pc..pc.saturating_add(2)) else {
                out.push_str(" <TRUNCATED>");
                break;
            };
            pc += 2;
            out.push(' ');
            push_reg(&mut out, args[0]);
            out.push_str(", ");
            push_reg(&mut out, args[1]);
            continue;
        }
        if op == 0x15 {
            out.push_str("JMP ");
            match decode_i32(code, &mut pc) {
                Ok(rel) => {
                    let target = (pc as isize).saturating_add(rel as isize);
                    if target < 0 {
                        push_i64(&mut out, target as i64);
                    } else {
                        push_padded_u64(&mut out, target as u64, 4);
                    }
                    out.push_str(" (rel ");
                    push_signed_i32(&mut out, rel);
                    out.push(')');
                }
                Err(_) => {
                    out.push_str("<TRUNCATED_VARINT>");
                    break;
                }
            }
            continue;
        }
        if op == 0x16 || op == 0x17 {
            out.push_str(if op == 0x16 { "JZ " } else { "JNZ " });
            let Some(&rs) = code.get(pc) else {
                out.push_str("<TRUNCATED>");
                break;
            };
            pc += 1;
            push_reg(&mut out, rs);
            out.push_str(", ");
            match decode_i32(code, &mut pc) {
                Ok(rel) => {
                    let target = (pc as isize).saturating_add(rel as isize);
                    if target < 0 {
                        push_i64(&mut out, target as i64);
                    } else {
                        push_padded_u64(&mut out, target as u64, 4);
                    }
                    out.push_str(" (rel ");
                    push_signed_i32(&mut out, rel);
                    out.push(')');
                }
                Err(_) => {
                    out.push_str("<TRUNCATED_VARINT>");
                    break;
                }
            }
            continue;
        }
        if op == 0x18 || op == 0x19 {
            out.push_str(if op == 0x18 { "MEM_LOAD " } else { "MEM_STORE " });
            let Some(args) = code.get(pc..pc.saturating_add(2)) else {
                out.push_str("<TRUNCATED>");
                break;
            };
            pc += 2;
            push_reg(&mut out, args[0]);
            out.push_str(", ");
            push_reg(&mut out, args[1]);
            continue;
        }
        if matches!(op, 0x1A | 0x1B | 0x1E | 0x20 | 0x21) {
            out.push_str(match op {
                0x1A => "EMIT_U8 ",
                0x1B => "EMIT_I32LE ",
                0x1E => "OUT_LEN ",
                0x20 => "EMIT_I16LE ",
                0x21 => "EMIT_I64LE ",
                _ => unreachable!(),
            });
            let Some(&r1) = code.get(pc) else {
                out.push_str("<TRUNCATED>");
                break;
            };
            pc += 1;
            push_reg(&mut out, r1);
            continue;
        }
        if matches!(op, 0x1C | 0x1D | 0x22 | 0x23) {
            out.push_str(match op {
                0x1C => "READ_CH_U8 ",
                0x1D => "READ_CH_I32LE ",
                0x22 => "READ_CH_I16LE ",
                0x23 => "READ_CH_I64LE ",
                _ => unreachable!(),
            });
            let Some(args) = code.get(pc..pc.saturating_add(3)) else {
                out.push_str("<TRUNCATED>");
                break;
            };
            pc += 3;
            push_reg(&mut out, args[0]);
            out.push_str(", ch[");
            push_u64(&mut out, args[1] as u64);
            out.push_str("], ");
            push_reg(&mut out, args[2]);
            continue;
        }

        out.push_str("INVALID_OP 0x");
        push_hex2(&mut out, op);
        break;
    }

    out
}
