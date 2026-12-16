//! Panic-free, zero-`core::fmt` `#![no_std]` disassembler for `KolVM` v0.1 & v0.2 bytecode (41 opcodes).

use alloc::string::String;

use crate::varint::{decode_i32, decode_i64, decode_u64};

#[inline(never)]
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

#[inline(never)]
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

#[inline(never)]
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
        0x29 => Some("MUL_HI_S"),
        0x2A => Some("MUL_HI_U"),
        0x2B => Some("STEP_PRED"),
        0x2C => Some("STEP_LATENT"),
        0x2D => Some("STEP_DIST"),
        _ => None,
    }
}

fn reg2_name(op: u8) -> Option<&'static str> {
    match op {
        0x02 => Some("MOV"),
        0x10 => Some("FX_SIN"),
        0x11 => Some("FX_COS"),
        0x12 => Some("FX_SQRT"),
        0x18 => Some("MEM_LOAD"),
        0x19 => Some("MEM_STORE"),
        0x24 => Some("ABS"),
        0x27 => Some("FX_EXP"),
        0x28 => Some("FX_LN"),
        0x2E => Some("BIT_LEN"),
        0x43 => Some("EMIT_MEM_BYTES"),
        _ => None,
    }
}

#[inline(never)]
fn push_rel_jump(code: &[u8], pc: &mut usize, out: &mut String) -> bool {
    match decode_i32(code, pc) {
        Ok(rel) => {
            let target = (*pc as isize).saturating_add(rel as isize);
            if target < 0 {
                push_i64(out, target as i64);
            } else {
                push_padded_u64(out, target as u64, 4);
            }
            out.push_str(" (rel ");
            push_signed_i32(out, rel);
            out.push(')');
            true
        }
        Err(_) => {
            out.push_str("<TRUNCATED_VARINT>");
            false
        }
    }
}

/// Disassemble `KolVM` bytecode safely without ever panicking or invoking `core::fmt`,
/// bounded to at most `max_insns` instructions to prevent output memory amplification.
#[inline(never)]
pub fn disassemble_bytecode_bounded(code: &[u8], max_insns: usize) -> (String, usize) {
    let cap_hint = code
        .len()
        .min(max_insns.saturating_mul(4))
        .saturating_mul(6)
        .min(64 * 1024);
    let mut out = String::with_capacity(cap_hint);
    let mut pc = 0usize;
    let mut insns = 0usize;

    while pc < code.len() {
        if insns >= max_insns {
            if !out.is_empty() {
                out.push('\n');
            }
            out.push_str("... <TRUNCATED: MAX_INSNS>");
            break;
        }
        insns += 1;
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
        if let Some(nm) = reg2_name(op) {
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
        if op == 0x15 || op == 0x40 {
            out.push_str(if op == 0x15 { "JMP " } else { "CALL " });
            if !push_rel_jump(code, &mut pc, &mut out) {
                break;
            }
            continue;
        }
        if op == 0x41 {
            out.push_str("RET");
            continue;
        }
        if op == 0x42 {
            out.push_str("EMIT_SLICE ");
            match decode_u64(code, &mut pc) {
                Ok(slen_u64) => {
                    let slen = usize::try_from(slen_u64).unwrap_or(usize::MAX);
                    push_u64(&mut out, slen_u64);
                    let Some(end_pc) = pc.checked_add(slen) else {
                        out.push_str(" <TRUNCATED>");
                        break;
                    };
                    let Some(sl) = code.get(pc..end_pc) else {
                        out.push_str(" <TRUNCATED>");
                        break;
                    };
                    pc = end_pc;
                    out.push_str(" \"");
                    for &b in sl.iter().take(24) {
                        if (0x20..=0x7E).contains(&b) && b != b'"' && b != b'\\' {
                            out.push(b as char);
                        } else {
                            out.push('.');
                        }
                    }
                    if sl.len() > 24 {
                        out.push_str("...");
                    }
                    out.push('"');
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
            if !push_rel_jump(code, &mut pc, &mut out) {
                break;
            }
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
        // --- KolVec v4 64-lane SIMD opcodes (0x30..=0x3B) ---
        if matches!(op, 0x30..=0x3B) {
            out.push_str(match op {
                0x30 => "VLOAD_IOTA",
                0x31 => "VBROADCAST",
                0x32 => "VADD",
                0x33 => "VSUB",
                0x34 => "VMUL",
                0x35 => "VSHIFT",
                0x36 => "VBITOP",
                0x37 => "VFIR",
                0x38 => "VREAD_CH",
                0x39 => "VSTEP_PRED",
                0x3A => "VSTEP_LATENT_F64",
                _ => "VLOOP_END",
            });
            let skip: usize = match op {
                0x31 | 0x39 => 2,
                0x30 | 0x32 | 0x33 | 0x34 | 0x35 | 0x38 => 3,
                0x36 => 4,
                0x3A => 5,
                0x37 => {
                    if let Some(&fl) = code.get(pc + 1) {
                        pc += 2;
                        if fl == 2 {
                            if let Some(&ord) = code.get(pc) {
                                pc = pc.saturating_add(2);
                                if decode_i64(code, &mut pc).is_err() { break; }
                                for _ in 0..ord {
                                    pc = pc.saturating_add(2);
                                    if pc > code.len() || decode_i64(code, &mut pc).is_err() { pc = code.len(); break; }
                                }
                            } else { break; }
                        } else if fl == 3 {
                            if let Some(&ord) = code.get(pc) {
                                pc = pc.saturating_add(2 + (ord as usize) * 2);
                            } else { break; }
                        }
                        continue;
                    } else { break; }
                }
                _ => {
                    out.push(' ');
                    if !push_rel_jump(code, &mut pc, &mut out) { break; }
                    continue;
                }
            };
            if let Some(a) = code.get(pc..pc.saturating_add(skip)) {
                pc += skip;
                out.push_str(" v");
                push_u64(&mut out, a[0] as u64);
            } else { break; }
            continue;
        }

        out.push_str("INVALID_OP 0x");
        push_hex2(&mut out, op);
        break;
    }

    (out, insns)
}

/// Disassemble `KolVM` bytecode safely without ever panicking or invoking `core::fmt` (capped at 4,096 instructions).
pub fn disassemble_bytecode(code: &[u8]) -> String {
    disassemble_bytecode_bounded(code, 4096).0
}
