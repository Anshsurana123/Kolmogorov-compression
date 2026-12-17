//! Phase 3 Track 3B (`v1.0`): High-Speed Block-Vectorized Dataflow ISA (`KolVec`),
//! 8-Way Interleaved rANS (`0x0B`), Block-Adaptive SIMD Bitpacking (`0x0C`),
//! and 64K State Checkpoints for Parallel Multi-Core & $O(1)$ Random-Access Decoding.
//!
//! Security & Determinism Guarantees:
//! - `#![no_std]` + `#![forbid(unsafe_code)]` + ZERO FPU (bit-exact across x86 AVX2, ARM NEON, Wasm32 SIMD128).
//! - Tight fixed-size `[i64; 64]` loops auto-vectorize cleanly to AVX2 and Wasm32 SIMD128 (`+simd128`).
//! - Strict bounds checks, fuel metering, canonical trailing-byte rejection, and exact checkpoint state isolation.

mod bitpack;
mod encode;
mod exec;
mod rans8;

pub use bitpack::{encode_vec_bitpack_chunk, VecBitpackDec};
pub use encode::encode_kolvec_channel;
pub use exec::{decode_kolvec_channel, decode_kolvec_channel_slice, execute_kolvec_chunk};
pub use rans8::{encode_vec_rans8_chunk, VecRans8Dec};

use alloc::vec::Vec;

use crate::residual::ResidualError;
use crate::varint::{
    decode_i64, decode_u64, encode_i64, encode_u64, zigzag_decode_i16, zigzag_decode_i32,
    zigzag_decode_i64, zigzag_decode_i8, zigzag_encode_i16, zigzag_encode_i32, zigzag_encode_i64,
    zigzag_encode_i8,
};
use crate::vm::VmError;

pub const VEC_LEN: usize = 64;
pub const DEFAULT_CKPT_ELEMS: usize = 65_536;
pub const MAX_CKPTS: usize = 1_048_576;

pub(super) const RANS_SCALE_BITS: u32 = 12;
pub(super) const RANS_SCALE: u32 = 1 << RANS_SCALE_BITS;
pub(super) const RANS_L: u32 = 1 << 23;

/// `KolVec` Archive v4 opcodes (`0x30..=0x3B`), sharing `0x00 HALT` and `0x01 LOAD_IMM`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum VecOpcode {
    Halt = 0x00,
    LoadImm = 0x01,
    VLoadIota = 0x30,
    VBroadcast = 0x31,
    VAdd = 0x32,
    VSub = 0x33,
    VMul = 0x34,
    VShift = 0x35,
    VBitOp = 0x36,
    VFir = 0x37,
    VReadCh = 0x38,
    VStepPred = 0x39,
    VStepLatentF64 = 0x3A,
    VLoopEnd = 0x3B,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KolVecError {
    Vm(VmError),
    Residual(ResidualError),
    InvalidCheckpoint,
    SliceOutOfBounds,
}

impl From<VmError> for KolVecError {
    fn from(e: VmError) -> Self {
        Self::Vm(e)
    }
}

impl From<ResidualError> for KolVecError {
    fn from(e: ResidualError) -> Self {
        Self::Residual(e)
    }
}

/// Detect whether a bytecode buffer is a `KolVec` v4 block-vector program (`0x30..=0x3B` opcodes).
pub fn is_kolvec_program(code: &[u8]) -> bool {
    let mut pc = 0usize;
    while pc < code.len() {
        let op = code[pc];
        if (0x30..=0x3B).contains(&op) {
            return true;
        }
        if op == 0x01 {
            pc += 2;
            if pc > code.len() || decode_i64(code, &mut pc).is_err() {
                return false;
            }
        } else {
            return false;
        }
    }
    false
}

/// Metadata for a single 64K State Checkpoint inside a `KolVec` channel.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointEntry {
    pub elem_start: usize,
    pub elem_count: usize,
    pub stream_start: usize,
    pub stream_end: usize,
    pub carry: [i64; 8],
    pub carry_len: u8,
}

/// Parsed Checkpoint Table header for $O(1)$ random-access & parallel multi-core decoding.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CheckpointTable {
    pub ckpt_block_elems: usize,
    pub entries: Vec<CheckpointEntry>,
}

#[inline]
pub(super) fn wrap_w(v: i64, w: u8) -> i64 {
    match w {
        1 => (v as i8) as i64,
        2 => (v as i16) as i64,
        4 => (v as i32) as i64,
        _ => v,
    }
}

#[inline]
pub(super) fn zz_enc_w(v: i64, w: u8) -> u64 {
    match w {
        1 => zigzag_encode_i8(v as i8) as u64,
        2 => zigzag_encode_i16(v as i16) as u64,
        4 => zigzag_encode_i32(v as i32) as u64,
        _ => zigzag_encode_i64(v),
    }
}

#[inline]
pub(super) fn zz_dec_w(u: u64, w: u8) -> Result<i64, ResidualError> {
    match w {
        1 => {
            if u > u8::MAX as u64 {
                return Err(ResidualError::CorruptStream);
            }
            Ok(zigzag_decode_i8(u as u8) as i64)
        }
        2 => {
            if u > u16::MAX as u64 {
                return Err(ResidualError::CorruptStream);
            }
            Ok(zigzag_decode_i16(u as u16) as i64)
        }
        4 => {
            if u > u32::MAX as u64 {
                return Err(ResidualError::CorruptStream);
            }
            Ok(zigzag_decode_i32(u as u32) as i64)
        }
        8 => Ok(zigzag_decode_i64(u)),
        other => Err(ResidualError::InvalidElemWidth(other)),
    }
}

#[inline(never)]
pub(super) fn write_block_le(vals: &[i64; VEC_LEN], cnt: usize, w: u8, out: &mut [u8]) {
    let ws = w as usize;
    for (&v, ch) in vals.iter().take(cnt).zip(out.chunks_exact_mut(ws)) {
        let b = v.to_le_bytes();
        for (dst_b, src_b) in ch.iter_mut().zip(b.iter()) {
            *dst_b = *src_b;
        }
    }
}

#[inline(never)]
pub(super) fn read_block_le(src: &[u8], elem_offset: usize, cnt: usize, w: u8, dst: &mut [i64; VEC_LEN]) -> Result<(), VmError> {
    let ws = w as usize;
    let byte_start = elem_offset.checked_mul(ws).ok_or(VmError::InvalidChannelAccess)?;
    let byte_len = cnt.checked_mul(ws).ok_or(VmError::InvalidChannelAccess)?;
    let byte_end = byte_start.checked_add(byte_len).ok_or(VmError::InvalidChannelAccess)?;
    let slice = src.get(byte_start..byte_end).ok_or(VmError::InvalidChannelAccess)?;
    for (d, ch) in dst.iter_mut().take(cnt).zip(slice.chunks_exact(ws)) {
        *d = match ws {
            1 => ch[0] as i64,
            2 => i16::from_le_bytes([ch[0], ch[1]]) as i64,
            4 => i32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]) as i64,
            _ => i64::from_le_bytes([ch[0], ch[1], ch[2], ch[3], ch[4], ch[5], ch[6], ch[7]]),
        };
    }
    for d in dst.iter_mut().skip(cnt) {
        *d = 0;
    }
    Ok(())
}

/// Pure-integer, zero-FPU deterministic conversion of rational `num / den` (`den > 0`)
/// to IEEE-754 binary64 bits (round-to-nearest-ties-to-even). Bit-exact across all CPUs & Wasm32!
#[inline]
pub fn rational_to_f64_bits(num: i128, den: u64) -> u64 {
    if num == 0 || den == 0 {
        return 0;
    }
    let sign = if num < 0 { 1u64 << 63 } else { 0u64 };
    let mut a = num.unsigned_abs();
    let d = den as u128;

    // Find unbiased binary exponent e such that 2^e <= a/d < 2^(e+1)
    let bits_a = 128 - a.leading_zeros() as i32;
    let bits_d = 128 - d.leading_zeros() as i32;
    let mut e = bits_a - bits_d;
    if e >= 0 {
        if a < (d << (e as u32)) {
            e -= 1;
        }
    } else if (a << ((-e) as u32)) < d {
        e -= 1;
    }

    // Subnormal / underflow / overflow guard
    let biased_exp = e + 1023;
    if biased_exp <= 0 {
        return sign;
    }
    if biased_exp >= 2047 {
        return sign | (0x7FFu64 << 52);
    }

    // Compute 53-bit significand q = round_even((a / d) * 2^(52 - e))
    // Fast 64-bit integer path (avoids slow 128-bit software `__udivti3` on Wasm32 & x86!):
    let shift = 52 - e;
    let (mut q, rem, d_eff) = if shift >= 0 {
        let s = shift as u32;
        if s < 64 && a <= (u64::MAX as u128) && (a as u64).leading_zeros() >= s {
            let num64 = (a as u64) << s;
            ((num64 / den) as u128, (num64 % den) as u128, d)
        } else if s < 64 && a.leading_zeros() > s {
            let num_s = a << s;
            (num_s / d, num_s % d, d)
        } else {
            let q0 = a / d;
            let mut r0 = a % d;
            let mut acc = q0;
            for _ in 0..s {
                r0 <<= 1;
                acc <<= 1;
                if r0 >= d {
                    r0 -= d;
                    acc |= 1;
                }
            }
            (acc, r0, d)
        }
    } else {
        let ds = (-shift) as u32;
        if ds < 64 && a <= (u64::MAX as u128) && den.leading_zeros() >= ds {
            let d64 = den << ds;
            (((a as u64) / d64) as u128, ((a as u64) % d64) as u128, d64 as u128)
        } else if ds < 64 && d.leading_zeros() > ds {
            let d_sh = d << ds;
            (a / d_sh, a % d_sh, d_sh)
        } else {
            a >>= ds.min(127);
            (a / d, a % d, d)
        }
    };

    // IEEE-754 round-to-nearest ties-to-even
    let twice_rem = rem << 1;
    if twice_rem > d_eff || (twice_rem == d_eff && (q & 1) == 1) {
        q += 1;
    }
    let mut exp_u = biased_exp as u64;
    if q >= (1u128 << 53) {
        q >>= 1;
        exp_u += 1;
        if exp_u >= 2047 {
            return sign | (0x7FFu64 << 52);
        }
    }
    sign | (exp_u << 52) | ((q as u64) & 0x000F_FFFF_FFFF_FFFF)
}

// ==================== 3. CHECKPOINT TABLE SERIALIZATION & PARSING ====================

/// Wrap `num_ckpts` independent chunk payloads + causal carry states into one canonical
/// `KolVec` checkpointed channel payload (`0x0B` or `0x0C`).
pub fn encode_checkpointed_payload(
    ckpt_block_elems: usize,
    chunks: &[(Vec<u8>, [i64; 8], u8)],
) -> Vec<u8> {
    let mut out = Vec::new();
    encode_u64(ckpt_block_elems as u64, &mut out);
    encode_u64(chunks.len() as u64, &mut out);
    for (payload, carry, carry_len) in chunks {
        encode_u64(payload.len() as u64, &mut out);
        out.push(*carry_len);
        for k in 0..(*carry_len as usize).min(8) {
            encode_i64(carry[k], &mut out);
        }
    }
    for (payload, _, _) in chunks {
        out.extend_from_slice(payload);
    }
    out
}

/// Parse the Checkpoint Table of a `KolVec` channel in $O(\text{num\_ckpts})$ without touching payloads!
pub fn parse_checkpoint_table(
    res_bytes: &[u8],
    total_elems: usize,
) -> Result<CheckpointTable, KolVecError> {
    let mut p = 0usize;
    let ckpt_block_elems = usize::try_from(
        decode_u64(res_bytes, &mut p).map_err(|_| ResidualError::CorruptStream)?,
    )
    .map_err(|_| ResidualError::CorruptStream)?;
    let num_ckpts = usize::try_from(
        decode_u64(res_bytes, &mut p).map_err(|_| ResidualError::CorruptStream)?,
    )
    .map_err(|_| ResidualError::CorruptStream)?;

    if num_ckpts > MAX_CKPTS || (total_elems > 0 && (num_ckpts == 0 || ckpt_block_elems == 0)) {
        return Err(KolVecError::InvalidCheckpoint);
    }
    if total_elems == 0 {
        if num_ckpts != 0 || p != res_bytes.len() {
            return Err(KolVecError::InvalidCheckpoint);
        }
        return Ok(CheckpointTable {
            ckpt_block_elems,
            entries: Vec::new(),
        });
    }
    let expected_ckpts = (total_elems + ckpt_block_elems - 1) / ckpt_block_elems;
    if num_ckpts != expected_ckpts {
        return Err(KolVecError::InvalidCheckpoint);
    }

    let mut meta: Vec<(usize, [i64; 8], u8)> = Vec::with_capacity(num_ckpts.min(4096));
    let mut total_payload = 0usize;
    for _ in 0..num_ckpts {
        let clen = usize::try_from(
            decode_u64(res_bytes, &mut p).map_err(|_| ResidualError::CorruptStream)?,
        )
        .map_err(|_| ResidualError::CorruptStream)?;
        let carry_len = *res_bytes.get(p).ok_or(ResidualError::CorruptStream)?;
        p += 1;
        if carry_len > 8 {
            return Err(KolVecError::InvalidCheckpoint);
        }
        let mut carry = [0i64; 8];
        for k in 0..(carry_len as usize) {
            carry[k] = decode_i64(res_bytes, &mut p).map_err(|_| ResidualError::CorruptStream)?;
        }
        total_payload = total_payload.checked_add(clen).ok_or(ResidualError::CorruptStream)?;
        meta.push((clen, carry, carry_len));
    }

    if p.checked_add(total_payload) != Some(res_bytes.len()) {
        return Err(KolVecError::Residual(ResidualError::CorruptStream));
    }

    let mut entries = Vec::with_capacity(num_ckpts);
    let mut cur_off = p;
    for (idx, (clen, carry, carry_len)) in meta.into_iter().enumerate() {
        let elem_start = idx * ckpt_block_elems;
        let elem_count = (total_elems - elem_start).min(ckpt_block_elems);
        entries.push(CheckpointEntry {
            elem_start,
            elem_count,
            stream_start: cur_off,
            stream_end: cur_off + clen,
            carry,
            carry_len,
        });
        cur_off += clen;
    }

    Ok(CheckpointTable {
        ckpt_block_elems,
        entries,
    })
}
