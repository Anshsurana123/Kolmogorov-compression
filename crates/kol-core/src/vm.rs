//! Deterministic, fuel-metered `#![no_std]` bytecode virtual machine (`KolVM` v0.1).
//!
//! Security & Determinism Guarantees:
//! - `#![forbid(unsafe_code)]`, zero OS syscalls, zero FPU/host-`libm` calls.
//! - Fixed 16 x `i64` registers + bounded scratchpad + strict instruction fuel counter.
//! - All fixed-point (`I32F32`) trig and sqrt operations use pure integer CORDIC / bit-exact `isqrt`.
//! - Cross-channel reads (`READ_CH_*`) strictly enforce DAG ordering (`ch_idx < current_channel`).

use alloc::vec;
use alloc::vec::Vec;

use crate::varint::{decode_i32, decode_i64, encode_i32, encode_i64};

pub const NUM_REGS: usize = 16;

/// `I32F32` fixed-point scale ($2^{32}$).
pub const FX_ONE: i64 = 1i64 << 32;
pub const FX_FRAC_PI_2: i64 = 6_746_518_852; // round(pi/2 * 2^32)
pub const FX_PI: i64 = 13_493_037_705; // round(pi * 2^32)
pub const FX_TAU: i64 = 26_986_075_409; // round(2*pi * 2^32)

/// CORDIC gain $K_{32} = \prod_{k=0}^{31} (1 + 2^{-2k})^{-1/2} \cdot 2^{32}$ (exact rounded).
const CORDIC_K32: i64 = 2_608_131_496;

/// Precomputed exact `round(atan(2^-k) * 2^32)` for k = 0..32 (verified via Python math.atan).
const CORDIC_ATAN_TABLE: [i64; 32] = [
    3_373_259_426, // k=0  atan(1)
    1_991_351_318, // k=1  atan(1/2)
    1_052_175_346, // k=2  atan(1/4)
    534_100_635,   // k=3
    268_086_748,   // k=4
    134_174_063,   // k=5
    67_103_403,    // k=6
    33_553_749,    // k=7
    16_777_131,    // k=8
    8_388_597,     // k=9
    4_194_303,     // k=10
    2_097_152,     // k=11
    1_048_576,     // k=12
    524_288,       // k=13
    262_144,       // k=14
    131_072,       // k=15
    65_536,        // k=16
    32_768,        // k=17
    16_384,        // k=18
    8_192,         // k=19
    4_096,         // k=20
    2_048,         // k=21
    1_024,         // k=22
    512,           // k=23
    256,           // k=24
    128,           // k=25
    64,            // k=26
    32,            // k=27
    16,            // k=28
    8,             // k=29
    4,             // k=30
    2,             // k=31
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    Halt = 0x00,
    LoadImm = 0x01,
    Mov = 0x02,
    Add = 0x03,
    Sub = 0x04,
    Mul = 0x05,
    Div = 0x06,
    Mod = 0x07,
    And = 0x08,
    Or = 0x09,
    Xor = 0x0A,
    Shl = 0x0B,
    Shr = 0x0C,
    ShrU = 0x0D,
    FxMul = 0x0E,
    FxDiv = 0x0F,
    FxSin = 0x10,
    FxCos = 0x11,
    FxSqrt = 0x12,
    CmpLt = 0x13,
    CmpEq = 0x14,
    Jmp = 0x15,
    Jz = 0x16,
    Jnz = 0x17,
    MemLoad = 0x18,
    MemStore = 0x19,
    EmitU8 = 0x1A,
    EmitI32Le = 0x1B,
    ReadChU8 = 0x1C,
    ReadChI32Le = 0x1D,
    OutLen = 0x1E,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmError {
    InvalidOpcode(u8),
    InvalidRegister(u8),
    TruncatedBytecode,
    OutOfFuel,
    OutputLimitExceeded,
    JumpOutOfBounds,
    DivideByZero,
    DomainError,
    MemoryOutOfBounds,
    InvalidChannelAccess,
}

#[derive(Debug, Clone, Copy)]
pub struct VmLimits {
    pub max_fuel: u64,
    pub max_scratch_words: usize,
}

impl VmLimits {
    pub fn default_for_output(target_output_bytes: usize) -> Self {
        let fuel = (target_output_bytes as u64)
            .saturating_mul(64)
            .saturating_add(100_000);
        Self {
            max_fuel: fuel,
            max_scratch_words: 4096, // 32 KB max scratchpad
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmOutcome {
    pub output: Vec<u8>,
    pub fuel_used: u64,
}

/// Pure integer `I32F32` multiply.
#[inline]
pub fn fx_mul(a: i64, b: i64) -> i64 {
    (((a as i128) * (b as i128)) >> 32) as i64
}

/// Pure integer `I32F32` divide (traps on zero).
#[inline]
pub fn fx_div(a: i64, b: i64) -> Result<i64, VmError> {
    if b == 0 {
        return Err(VmError::DivideByZero);
    }
    let num = (a as i128) << 32;
    Ok((num / (b as i128)) as i64)
}

/// Bit-exact `I32F32` square root using integer square root over `u128`.
pub fn fx_sqrt(a: i64) -> Result<i64, VmError> {
    if a < 0 {
        return Err(VmError::DomainError);
    }
    if a == 0 {
        return Ok(0);
    }
    let n: u128 = (a as u128) << 32;
    // Bit-by-bit exact integer square root (deterministic across all CPUs).
    let mut x = n;
    let mut c: u128 = 0;
    let mut d: u128 = 1u128 << 126;
    while d > x {
        d >>= 2;
    }
    while d != 0 {
        if x >= c + d {
            x -= c + d;
            c = (c >> 1) + d;
        } else {
            c >>= 1;
        }
        d >>= 2;
    }
    Ok(c as i64)
}

/// Pure integer 32-iteration CORDIC returning `(sin(angle), cos(angle))` in `I32F32`.
pub fn fx_sin_cos(angle: i64) -> (i64, i64) {
    // Reduce into [0, 2*pi), then [-pi, pi).
    let mut rem = angle.rem_euclid(FX_TAU);
    if rem >= FX_PI {
        rem -= FX_TAU;
    }

    // Fold into [-pi/2, pi/2] with exact quadrant sign tracking.
    let mut cos_neg = false;
    let z_init = if rem > FX_FRAC_PI_2 {
        cos_neg = true;
        FX_PI - rem
    } else if rem < -FX_FRAC_PI_2 {
        cos_neg = true;
        -FX_PI - rem
    } else {
        rem
    };

    let mut x: i64 = CORDIC_K32;
    let mut y: i64 = 0;
    let mut z: i64 = z_init;

    for (k, &atan_k) in CORDIC_ATAN_TABLE.iter().enumerate() {
        let dx = y >> k;
        let dy = x >> k;
        if z >= 0 {
            x -= dx;
            y += dy;
            z -= atan_k;
        } else {
            x += dx;
            y -= dy;
            z += atan_k;
        }
    }

    let cos_val = if cos_neg { -x } else { x };
    (y, cos_val)
}

#[inline]
fn read_u8(code: &[u8], pc: &mut usize) -> Result<u8, VmError> {
    if *pc >= code.len() {
        return Err(VmError::TruncatedBytecode);
    }
    let b = code[*pc];
    *pc += 1;
    Ok(b)
}

#[inline]
fn read_reg(code: &[u8], pc: &mut usize) -> Result<usize, VmError> {
    let r = read_u8(code, pc)?;
    if (r as usize) >= NUM_REGS {
        return Err(VmError::InvalidRegister(r));
    }
    Ok(r as usize)
}

/// Execute `bytecode` inside the deterministic fuel-metered sandbox.
///
/// * `target_output_bytes`: hard ceiling on emitted bytes (padded with `0x00` if VM halts early).
/// * `prior_channels`: already-decoded channels `0..current_ch` available to `READ_CH_*`.
pub fn execute_vm(
    bytecode: &[u8],
    target_output_bytes: usize,
    prior_channels: &[Vec<u8>],
    limits: VmLimits,
) -> Result<VmOutcome, VmError> {
    let mut regs = [0i64; NUM_REGS];
    let mut mem = vec![0i64; limits.max_scratch_words];
    let mut output = Vec::with_capacity(target_output_bytes);
    let mut pc: usize = 0;
    let mut fuel_left: u64 = limits.max_fuel;

    while pc < bytecode.len() {
        if fuel_left == 0 {
            return Err(VmError::OutOfFuel);
        }
        fuel_left -= 1;

        let op = bytecode[pc];
        pc += 1;

        match op {
            0x00 => break, // HALT
            0x01 => {
                // LOAD_IMM rd, varint_s64
                let rd = read_reg(bytecode, &mut pc)?;
                let imm = decode_i64(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                regs[rd] = imm;
            }
            0x02 => {
                // MOV rd, rs
                let rd = read_reg(bytecode, &mut pc)?;
                let rs = read_reg(bytecode, &mut pc)?;
                regs[rd] = regs[rs];
            }
            0x03 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = regs[ra].wrapping_add(regs[rb]);
            }
            0x04 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = regs[ra].wrapping_sub(regs[rb]);
            }
            0x05 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = regs[ra].wrapping_mul(regs[rb]);
            }
            0x06 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                if regs[rb] == 0 {
                    return Err(VmError::DivideByZero);
                }
                regs[rd] = regs[ra].saturating_div(regs[rb]);
            }
            0x07 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                if regs[rb] == 0 {
                    return Err(VmError::DivideByZero);
                }
                regs[rd] = regs[ra].rem_euclid(regs[rb]);
            }
            0x08 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = regs[ra] & regs[rb];
            }
            0x09 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = regs[ra] | regs[rb];
            }
            0x0A => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = regs[ra] ^ regs[rb];
            }
            0x0B => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = regs[ra].wrapping_shl((regs[rb] as u32) & 63);
            }
            0x0C => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = regs[ra].wrapping_shr((regs[rb] as u32) & 63);
            }
            0x0D => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = ((regs[ra] as u64).wrapping_shr((regs[rb] as u32) & 63)) as i64;
            }
            0x0E => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = fx_mul(regs[ra], regs[rb]);
            }
            0x0F => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = fx_div(regs[ra], regs[rb])?;
            }
            0x10 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                regs[rd] = fx_sin_cos(regs[ra]).0;
            }
            0x11 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                regs[rd] = fx_sin_cos(regs[ra]).1;
            }
            0x12 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                regs[rd] = fx_sqrt(regs[ra])?;
            }
            0x13 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = if regs[ra] < regs[rb] { 1 } else { 0 };
            }
            0x14 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ra = read_reg(bytecode, &mut pc)?;
                let rb = read_reg(bytecode, &mut pc)?;
                regs[rd] = if regs[ra] == regs[rb] { 1 } else { 0 };
            }
            0x15 => {
                // JMP rel_s32
                let rel = decode_i32(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                let target = (pc as isize)
                    .checked_add(rel as isize)
                    .ok_or(VmError::JumpOutOfBounds)?;
                if target < 0 || (target as usize) > bytecode.len() {
                    return Err(VmError::JumpOutOfBounds);
                }
                pc = target as usize;
            }
            0x16 => {
                // JZ rs, rel_s32
                let rs = read_reg(bytecode, &mut pc)?;
                let rel = decode_i32(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                if regs[rs] == 0 {
                    let target = (pc as isize)
                        .checked_add(rel as isize)
                        .ok_or(VmError::JumpOutOfBounds)?;
                    if target < 0 || (target as usize) > bytecode.len() {
                        return Err(VmError::JumpOutOfBounds);
                    }
                    pc = target as usize;
                }
            }
            0x17 => {
                // JNZ rs, rel_s32
                let rs = read_reg(bytecode, &mut pc)?;
                let rel = decode_i32(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                if regs[rs] != 0 {
                    let target = (pc as isize)
                        .checked_add(rel as isize)
                        .ok_or(VmError::JumpOutOfBounds)?;
                    if target < 0 || (target as usize) > bytecode.len() {
                        return Err(VmError::JumpOutOfBounds);
                    }
                    pc = target as usize;
                }
            }
            0x18 => {
                // MEM_LOAD rd, r_addr
                let rd = read_reg(bytecode, &mut pc)?;
                let r_addr = read_reg(bytecode, &mut pc)?;
                let idx = usize::try_from(regs[r_addr]).map_err(|_| VmError::MemoryOutOfBounds)?;
                if idx >= mem.len() {
                    return Err(VmError::MemoryOutOfBounds);
                }
                regs[rd] = mem[idx];
            }
            0x19 => {
                // MEM_STORE r_addr, r_val
                let r_addr = read_reg(bytecode, &mut pc)?;
                let r_val = read_reg(bytecode, &mut pc)?;
                let idx = usize::try_from(regs[r_addr]).map_err(|_| VmError::MemoryOutOfBounds)?;
                if idx >= mem.len() {
                    return Err(VmError::MemoryOutOfBounds);
                }
                mem[idx] = regs[r_val];
            }
            0x1A => {
                // EMIT_U8 rs
                let rs = read_reg(bytecode, &mut pc)?;
                if output.len() >= target_output_bytes {
                    return Err(VmError::OutputLimitExceeded);
                }
                output.push((regs[rs] & 0xFF) as u8);
            }
            0x1B => {
                // EMIT_I32LE rs
                let rs = read_reg(bytecode, &mut pc)?;
                if output.len() + 4 > target_output_bytes {
                    return Err(VmError::OutputLimitExceeded);
                }
                output.extend_from_slice(&(regs[rs] as i32).to_le_bytes());
            }
            0x1C => {
                // READ_CH_U8 rd, ch_idx, r_pos
                let rd = read_reg(bytecode, &mut pc)?;
                let ch_idx = read_u8(bytecode, &mut pc)? as usize;
                let r_pos = read_reg(bytecode, &mut pc)?;
                let ch = prior_channels
                    .get(ch_idx)
                    .ok_or(VmError::InvalidChannelAccess)?;
                let pos =
                    usize::try_from(regs[r_pos]).map_err(|_| VmError::InvalidChannelAccess)?;
                let b = *ch.get(pos).ok_or(VmError::InvalidChannelAccess)?;
                regs[rd] = b as i64;
            }
            0x1D => {
                // READ_CH_I32LE rd, ch_idx, r_elem
                let rd = read_reg(bytecode, &mut pc)?;
                let ch_idx = read_u8(bytecode, &mut pc)? as usize;
                let r_elem = read_reg(bytecode, &mut pc)?;
                let ch = prior_channels
                    .get(ch_idx)
                    .ok_or(VmError::InvalidChannelAccess)?;
                let elem =
                    usize::try_from(regs[r_elem]).map_err(|_| VmError::InvalidChannelAccess)?;
                let off = elem
                    .checked_mul(4)
                    .ok_or(VmError::InvalidChannelAccess)?;
                if off + 4 > ch.len() {
                    return Err(VmError::InvalidChannelAccess);
                }
                let val = i32::from_le_bytes([ch[off], ch[off + 1], ch[off + 2], ch[off + 3]]);
                regs[rd] = val as i64;
            }
            0x1E => {
                // OUT_LEN rd
                let rd = read_reg(bytecode, &mut pc)?;
                regs[rd] = target_output_bytes as i64;
            }
            other => return Err(VmError::InvalidOpcode(other)),
        }
    }

    if output.len() < target_output_bytes {
        output.resize(target_output_bytes, 0);
    }

    Ok(VmOutcome {
        output,
        fuel_used: limits.max_fuel - fuel_left,
    })
}

/// Helper builder for emitting compact, verified `KolVM` bytecode programmatically.
#[derive(Default)]
pub struct ProgramBuilder {
    code: Vec<u8>,
}

impl ProgramBuilder {
    pub fn new() -> Self {
        Self { code: Vec::new() }
    }

    pub fn pos(&self) -> usize {
        self.code.len()
    }

    pub fn halt(&mut self) -> &mut Self {
        self.code.push(Opcode::Halt as u8);
        self
    }

    pub fn load_imm(&mut self, rd: u8, imm: i64) -> &mut Self {
        self.code.push(Opcode::LoadImm as u8);
        self.code.push(rd);
        encode_i64(imm, &mut self.code);
        self
    }

    pub fn mov(&mut self, rd: u8, rs: u8) -> &mut Self {
        self.code.extend_from_slice(&[Opcode::Mov as u8, rd, rs]);
        self
    }

    pub fn alu3(&mut self, op: Opcode, rd: u8, ra: u8, rb: u8) -> &mut Self {
        self.code.extend_from_slice(&[op as u8, rd, ra, rb]);
        self
    }

    pub fn unary(&mut self, op: Opcode, rd: u8, ra: u8) -> &mut Self {
        self.code.extend_from_slice(&[op as u8, rd, ra]);
        self
    }

    pub fn emit_u8(&mut self, rs: u8) -> &mut Self {
        self.code.extend_from_slice(&[Opcode::EmitU8 as u8, rs]);
        self
    }

    pub fn emit_i32le(&mut self, rs: u8) -> &mut Self {
        self.code.extend_from_slice(&[Opcode::EmitI32Le as u8, rs]);
        self
    }

    pub fn read_ch_u8(&mut self, rd: u8, ch_idx: u8, r_pos: u8) -> &mut Self {
        self.code
            .extend_from_slice(&[Opcode::ReadChU8 as u8, rd, ch_idx, r_pos]);
        self
    }

    pub fn read_ch_i32le(&mut self, rd: u8, ch_idx: u8, r_elem: u8) -> &mut Self {
        self.code
            .extend_from_slice(&[Opcode::ReadChI32Le as u8, rd, ch_idx, r_elem]);
        self
    }

    pub fn out_len(&mut self, rd: u8) -> &mut Self {
        self.code.extend_from_slice(&[Opcode::OutLen as u8, rd]);
        self
    }

    pub fn jmp_back_to(&mut self, target_pos: usize) -> &mut Self {
        self.code.push(Opcode::Jmp as u8);
        let mut tmp = Vec::new();
        // Fixed-point solve for exact relative offset including varint length.
        let base = self.code.len();
        let mut rel = (target_pos as isize) - ((base + 1) as isize);
        loop {
            tmp.clear();
            encode_i32(rel as i32, &mut tmp);
            let new_rel = (target_pos as isize) - ((base + tmp.len()) as isize);
            if new_rel == rel {
                break;
            }
            rel = new_rel;
        }
        self.code.extend_from_slice(&tmp);
        self
    }

    pub fn jnz_back_to(&mut self, rs: u8, target_pos: usize) -> &mut Self {
        self.code.push(Opcode::Jnz as u8);
        self.code.push(rs);
        let mut tmp = Vec::new();
        let base = self.code.len();
        let mut rel = (target_pos as isize) - ((base + 1) as isize);
        loop {
            tmp.clear();
            encode_i32(rel as i32, &mut tmp);
            let new_rel = (target_pos as isize) - ((base + tmp.len()) as isize);
            if new_rel == rel {
                break;
            }
            rel = new_rel;
        }
        self.code.extend_from_slice(&tmp);
        self
    }

    pub fn build(self) -> Vec<u8> {
        self.code
    }
}
