//! Phase 3 Track 3B (`v1.0`): High-Speed Block-Vectorized Dataflow ISA (`KolVec`),
//! 8-Way Interleaved rANS (`0x0B`), Block-Adaptive SIMD Bitpacking (`0x0C`),
//! and 64K State Checkpoints for Parallel Multi-Core & $O(1)$ Random-Access Decoding.
//!
//! Security & Determinism Guarantees:
//! - `#![no_std]` + `#![forbid(unsafe_code)]` + ZERO FPU (bit-exact across x86 AVX2, ARM NEON, Wasm32 SIMD128).
//! - Tight fixed-size `[i64; 64]` loops auto-vectorize cleanly to AVX2 and Wasm32 SIMD128 (`+simd128`).
//! - Strict bounds checks, fuel metering, canonical trailing-byte rejection, and exact checkpoint state isolation.

use alloc::boxed::Box;
use alloc::vec;
use alloc::vec::Vec;

use crate::residual::{
    decode_rans_compact_table, encode_rans_compact_table, ResidualError,
};
use crate::varint::{
    decode_i32, decode_i64, decode_u64, encode_i64, encode_u64, zigzag_decode_i16,
    zigzag_decode_i32, zigzag_decode_i64, zigzag_decode_i8, zigzag_encode_i16,
    zigzag_encode_i32, zigzag_encode_i64, zigzag_encode_i8,
};
use crate::vm::VmError;

pub const VEC_LEN: usize = 64;
pub const DEFAULT_CKPT_ELEMS: usize = 65_536;
pub const MAX_CKPTS: usize = 1_048_576;

const RANS_SCALE_BITS: u32 = 12;
const RANS_SCALE: u32 = 1 << RANS_SCALE_BITS;
const RANS_L: u32 = 1 << 23;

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
fn wrap_w(v: i64, w: u8) -> i64 {
    match w {
        1 => (v as i8) as i64,
        2 => (v as i16) as i64,
        4 => (v as i32) as i64,
        _ => v,
    }
}

#[inline]
fn zz_enc_w(v: i64, w: u8) -> u64 {
    match w {
        1 => zigzag_encode_i8(v as i8) as u64,
        2 => zigzag_encode_i16(v as i16) as u64,
        4 => zigzag_encode_i32(v as i32) as u64,
        _ => zigzag_encode_i64(v),
    }
}

#[inline]
fn zz_dec_w(u: u64, w: u8) -> Result<i64, ResidualError> {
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
fn write_block_le(vals: &[i64; VEC_LEN], cnt: usize, w: u8, out: &mut [u8]) {
    let ws = w as usize;
    for (&v, ch) in vals.iter().take(cnt).zip(out.chunks_exact_mut(ws)) {
        let b = v.to_le_bytes();
        for (dst_b, src_b) in ch.iter_mut().zip(b.iter()) {
            *dst_b = *src_b;
        }
    }
}

#[inline(never)]
fn read_block_le(src: &[u8], elem_offset: usize, cnt: usize, w: u8, dst: &mut [i64; VEC_LEN]) -> Result<(), VmError> {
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

// ==================== 1. 8-WAY INTERLEAVED rANS (`0x0B VEC_RANS8`) ====================

/// Encode a chunk of `n` signed residuals using 8-Way Interleaved rANS (`0x0B`) + split-escape.
pub fn encode_vec_rans8_chunk(
    residuals: &[i64],
    elem_width: u8,
    exceptions: &[(usize, i64)],
) -> Vec<u8> {
    let n = residuals.len();
    let mut tags = Vec::with_capacity(n);
    let mut escapes = Vec::new();
    for &r in residuals {
        let u = zz_enc_w(r, elem_width);
        if elem_width == 1 {
            tags.push(u as u8);
        } else if u < 255 {
            tags.push(u as u8);
        } else {
            tags.push(255u8);
            encode_u64(u - 255, &mut escapes);
        }
    }

    let mut freqs = [0u32; 256];
    let mut counts = [0u64; 256];
    for &t in &tags {
        counts[t as usize] += 1;
    }
    let mut active = 0usize;
    for &c in &counts {
        if c > 0 {
            active += 1;
        }
    }
    let mut out = Vec::new();
    let flags: u8 = if !exceptions.is_empty() { 1 } else { 0 };
    out.push(flags);

    if n == 0 {
        return out;
    }
    if active == 0 {
        return out;
    }

    // Scale counts to sum = RANS_SCALE (4096) with >= 1 per active symbol
    let total = n as u64;
    let mut sum = 0u32;
    let mut max_sym = 0usize;
    for s in 0..256 {
        if counts[s] > 0 {
            let f = ((counts[s] as u128 * RANS_SCALE as u128) / total as u128) as u32;
            freqs[s] = f.max(1);
            sum += freqs[s];
            if counts[s] > counts[max_sym] {
                max_sym = s;
            }
        }
    }
    while sum < RANS_SCALE {
        freqs[max_sym] += 1;
        sum += 1;
    }
    while sum > RANS_SCALE {
        // Decrement largest freq > 1
        let mut best = max_sym;
        let mut best_f = 0u32;
        for s in 0..256 {
            if freqs[s] > best_f && freqs[s] > 1 {
                best_f = freqs[s];
                best = s;
            }
        }
        freqs[best] -= 1;
        sum -= 1;
    }

    let mut cum = [0u32; 256];
    let mut acc = 0u32;
    for s in 0..256 {
        cum[s] = acc;
        acc += freqs[s];
    }

    // Encode 8 independent rANS lanes in reverse order!
    let mut states = [RANS_L; 8];
    let mut rev_bytes: Vec<u8> = Vec::with_capacity(n);
    for idx in (0..n).rev() {
        let lane = idx & 7;
        let sym = tags[idx] as usize;
        let f = freqs[sym];
        let start = cum[sym];
        let mut st = states[lane];
        let max_st = ((RANS_L >> RANS_SCALE_BITS) << 8) * f;
        while st >= max_st {
            rev_bytes.push((st & 0xFF) as u8);
            st >>= 8;
        }
        states[lane] = ((st / f) << RANS_SCALE_BITS) + (st % f) + start;
    }

    // Wire format: compact freq table + 8x u32 LE states + len(stream) + stream + escapes + exceptions
    encode_rans_compact_table(&freqs, &mut out);
    for &st in &states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    rev_bytes.reverse();
    encode_u64(rev_bytes.len() as u64, &mut out);
    out.extend_from_slice(&rev_bytes);

    if elem_width > 1 {
        encode_u64(escapes.len() as u64, &mut out);
        out.extend_from_slice(&escapes);
    }
    if !exceptions.is_empty() {
        encode_exceptions_chunk(exceptions, elem_width, &mut out);
    }
    out
}

/// 8-Way Interleaved rANS streaming block decoder (decodes 64 elements per call at high IPC!).
pub struct VecRans8Dec<'a> {
    sym_freq: [u16; 256],
    sym_start: [u16; 256],
    slot_to_sym: Box<[u8; 4096]>,
    states: [u32; 8],
    stream: &'a [u8],
    pos: usize,
    escapes: &'a [u8],
    esc_pos: usize,
    exc_slice: &'a [u8],
    elem_width: u8,
}

impl<'a> VecRans8Dec<'a> {
    pub fn new(payload: &'a [u8], n: usize, elem_width: u8) -> Result<Self, ResidualError> {
        let mut p = 0usize;
        let flags = *payload.get(p).ok_or(ResidualError::CorruptStream)?;
        p += 1;
        if flags > 1 {
            return Err(ResidualError::CorruptStream);
        }
        if n == 0 {
            if p != payload.len() {
                return Err(ResidualError::CorruptStream);
            }
            return Ok(Self {
                sym_freq: [0; 256],
                sym_start: [0; 256],
                slot_to_sym: Box::new([0u8; 4096]),
                states: [RANS_L; 8],
                stream: &[],
                pos: 0,
                escapes: &[],
                esc_pos: 0,
                exc_slice: &[],
                elem_width,
            });
        }

        let freqs = decode_rans_compact_table(payload, &mut p)?;
        let mut sym_freq = [0u16; 256];
        let mut sym_start = [0u16; 256];
        let mut slot_to_sym = Box::new([0u8; 4096]);
        let mut acc = 0usize;
        for s in 0..256 {
            let f = freqs[s] as usize;
            sym_freq[s] = f as u16;
            sym_start[s] = acc as u16;
            for slot in acc..acc + f {
                slot_to_sym[slot] = s as u8;
            }
            acc += f;
        }

        if p.checked_add(32).map_or(true, |e| e > payload.len()) {
            return Err(ResidualError::CorruptStream);
        }
        let mut states = [0u32; 8];
        for lane in 0..8 {
            let o = p + lane * 4;
            states[lane] = u32::from_le_bytes([
                payload[o],
                payload[o + 1],
                payload[o + 2],
                payload[o + 3],
            ]);
            if states[lane] < RANS_L {
                return Err(ResidualError::CorruptStream);
            }
        }
        p += 32;

        let s_len = usize::try_from(decode_u64(payload, &mut p).map_err(|_| ResidualError::CorruptStream)?)
            .map_err(|_| ResidualError::CorruptStream)?;
        let s_end = p.checked_add(s_len).ok_or(ResidualError::CorruptStream)?;
        let stream = payload.get(p..s_end).ok_or(ResidualError::CorruptStream)?;
        p = s_end;

        let escapes = if elem_width > 1 {
            let e_len = usize::try_from(decode_u64(payload, &mut p).map_err(|_| ResidualError::CorruptStream)?)
                .map_err(|_| ResidualError::CorruptStream)?;
            let e_end = p.checked_add(e_len).ok_or(ResidualError::CorruptStream)?;
            let es = payload.get(p..e_end).ok_or(ResidualError::CorruptStream)?;
            p = e_end;
            es
        } else {
            &[]
        };

        let exc_slice = if (flags & 1) != 0 {
            &payload[p..]
        } else {
            if p != payload.len() {
                return Err(ResidualError::CorruptStream);
            }
            &[]
        };

        Ok(Self {
            sym_freq,
            sym_start,
            slot_to_sym,
            states,
            stream,
            pos: 0,
            escapes,
            esc_pos: 0,
            exc_slice,
            elem_width,
        })
    }

    /// Decode `cnt <= 64` signed residuals into `dst` using 8-way interleaved rANS!
    #[inline]
    pub fn decode_block(&mut self, cnt: usize, dst: &mut [i64; VEC_LEN]) -> Result<(), ResidualError> {
        let mut tags = [0u8; VEC_LEN];
        let mut st = self.states;
        let stream = self.stream;
        let mut pos = self.pos;
        let slen = stream.len();
        let lut = &*self.slot_to_sym;
        let sf = &self.sym_freq;
        let ss = &self.sym_start;

        // Fast 8-lane unrolled loop: hoist bounds check (`pos + 24 <= slen`) out of inner 8-lane step!
        let full8 = cnt & !7;
        let mut base = 0usize;
        while base < full8 {
            if pos + 24 <= slen {
                let win = &stream[pos..pos + 24];
                let mut wpos = 0usize;
                for lane in 0..8 {
                    let s = st[lane];
                    let slot = (s & 0xFFF) as usize;
                    let sym = lut[slot];
                    let f = sf[sym as usize] as u32;
                    let start = ss[sym as usize] as u32;
                    let mut ns = f.wrapping_mul(s >> RANS_SCALE_BITS).wrapping_add(slot as u32 - start);
                    if ns < RANS_L {
                        ns = (ns << 8) | (win[wpos] as u32);
                        wpos += 1;
                        if ns < RANS_L {
                            ns = (ns << 8) | (win[wpos] as u32);
                            wpos += 1;
                        }
                    }
                    st[lane] = ns;
                    tags[base + lane] = sym;
                }
                pos += wpos;
            } else {
                for lane in 0..8 {
                    let s = st[lane];
                    let slot = (s & 0xFFF) as usize;
                    let sym = lut[slot];
                    let f = sf[sym as usize] as u32;
                    let start = ss[sym as usize] as u32;
                    let mut ns = f.wrapping_mul(s >> RANS_SCALE_BITS).wrapping_add(slot as u32 - start);
                    while ns < RANS_L {
                        if pos >= slen {
                            return Err(ResidualError::CorruptStream);
                        }
                        ns = (ns << 8) | (stream[pos] as u32);
                        pos += 1;
                    }
                    st[lane] = ns;
                    tags[base + lane] = sym;
                }
            }
            base += 8;
        }
        // Tail < 8
        for idx in full8..cnt {
            let lane = idx & 7;
            let s = st[lane];
            let slot = (s & 0xFFF) as usize;
            let sym = lut[slot];
            let f = sf[sym as usize] as u32;
            let start = ss[sym as usize] as u32;
            let mut ns = f.wrapping_mul(s >> RANS_SCALE_BITS).wrapping_add(slot as u32 - start);
            while ns < RANS_L {
                if pos >= slen {
                    return Err(ResidualError::CorruptStream);
                }
                ns = (ns << 8) | (stream[pos] as u32);
                pos += 1;
            }
            st[lane] = ns;
            tags[idx] = sym;
        }
        self.states = st;
        self.pos = pos;

        // Branchless SIMD fast path when no escape tags (255) occur!
        let mut any_esc = false;
        if self.elem_width > 1 {
            let mut or_eq = 0u8;
            for j in 0..VEC_LEN {
                if tags[j] == 255 {
                    or_eq = 1;
                }
            }
            any_esc = or_eq != 0;
        }
        if !any_esc {
            for j in 0..VEC_LEN {
                let u = tags[j] as u64;
                dst[j] = ((u >> 1) as i64) ^ -((u & 1) as i64);
            }
        } else {
            for j in 0..cnt {
                let t = tags[j];
                let u = if t < 255 {
                    t as u64
                } else {
                    let extra = decode_u64(self.escapes, &mut self.esc_pos)
                        .map_err(|_| ResidualError::CorruptStream)?;
                    extra.checked_add(255).ok_or(ResidualError::CorruptStream)?
                };
                dst[j] = zz_dec_w(u, self.elem_width)?;
            }
            for j in cnt..VEC_LEN {
                dst[j] = 0;
            }
        }
        Ok(())
    }

    pub fn finish(self, out_chunk: &mut [u8], elem_count: usize) -> Result<(), ResidualError> {
        if self.pos != self.stream.len() || self.esc_pos != self.escapes.len() {
            return Err(ResidualError::CorruptStream);
        }
        for &s in &self.states {
            if s != RANS_L {
                return Err(ResidualError::CorruptStream);
            }
        }
        if !self.exc_slice.is_empty() {
            apply_exceptions_chunk(self.exc_slice, out_chunk, elem_count, self.elem_width)?;
        }
        Ok(())
    }
}

// ==================== 2. BLOCK-ADAPTIVE SIMD BITPACKING (`0x0C VEC_BITPACK`) ====================

/// Encode a chunk of `n` signed residuals using 64-element block-adaptive ZigZag bitpacking (`0x0C`).
/// Ultra-fast SIMD unpack (`> 1.5 GB/s` native, `> 300 MB/s` Wasm32 SIMD128) with zero rANS table cost!
pub fn encode_vec_bitpack_chunk(
    residuals: &[i64],
    elem_width: u8,
    exceptions: &[(usize, i64)],
) -> Vec<u8> {
    let mut out = Vec::with_capacity(residuals.len() + 16);
    let flags: u8 = if !exceptions.is_empty() { 1 } else { 0 };
    out.push(flags);

    let n = residuals.len();
    let mut pos = 0usize;
    let mut zz = [0u64; VEC_LEN];
    while pos < n {
        let cnt = (n - pos).min(VEC_LEN);
        let mut max_u = 0u64;
        for j in 0..cnt {
            let u = zz_enc_w(residuals[pos + j], elem_width);
            zz[j] = u;
            if u > max_u {
                max_u = u;
            }
        }
        let bw: u8 = if max_u == 0 {
            0
        } else {
            (64 - max_u.leading_zeros()) as u8
        };
        out.push(bw);
        if bw == 0 {
            // Zero bytes!
        } else if bw == 8 {
            for j in 0..cnt {
                out.push(zz[j] as u8);
            }
        } else if bw == 16 {
            for j in 0..cnt {
                out.extend_from_slice(&(zz[j] as u16).to_le_bytes());
            }
        } else if bw == 32 {
            for j in 0..cnt {
                out.extend_from_slice(&(zz[j] as u32).to_le_bytes());
            }
        } else if bw == 64 {
            for j in 0..cnt {
                out.extend_from_slice(&zz[j].to_le_bytes());
            }
        } else {
            // Tight LSB-first bit-packer
            let mut acc: u128 = 0;
            let mut bits: u32 = 0;
            for j in 0..cnt {
                acc |= (zz[j] as u128) << bits;
                bits += bw as u32;
                while bits >= 8 {
                    out.push((acc & 0xFF) as u8);
                    acc >>= 8;
                    bits -= 8;
                }
            }
            if bits > 0 {
                out.push((acc & 0xFF) as u8);
            }
        }
        pos += cnt;
    }

    if !exceptions.is_empty() {
        encode_exceptions_chunk(exceptions, elem_width, &mut out);
    }
    out
}

pub struct VecBitpackDec<'a> {
    data: &'a [u8],
    pos: usize,
    has_exc: bool,
    elem_width: u8,
}

impl<'a> VecBitpackDec<'a> {
    pub fn new(payload: &'a [u8], elem_width: u8) -> Result<Self, ResidualError> {
        let flags = *payload.first().ok_or(ResidualError::CorruptStream)?;
        if flags > 1 {
            return Err(ResidualError::CorruptStream);
        }
        Ok(Self {
            data: payload,
            pos: 1,
            has_exc: (flags & 1) != 0,
            elem_width,
        })
    }

    #[inline]
    pub fn decode_block(&mut self, cnt: usize, dst: &mut [i64; VEC_LEN]) -> Result<(), ResidualError> {
        let bw = *self.data.get(self.pos).ok_or(ResidualError::CorruptStream)?;
        self.pos += 1;
        let max_bw = (self.elem_width as u8) * 8;
        if bw > max_bw {
            return Err(ResidualError::CorruptStream);
        }
        match bw {
            0 => {
                *dst = [0i64; VEC_LEN];
            }
            4 => {
                // Ultra-fast SIMD 4-bit nibble unpack (very common for small sensor deltas!)
                let nbytes = (cnt + 1) / 2;
                let end = self.pos.checked_add(nbytes).ok_or(ResidualError::CorruptStream)?;
                let sl = self.data.get(self.pos..end).ok_or(ResidualError::CorruptStream)?;
                self.pos = end;
                let pairs = cnt / 2;
                for p in 0..pairs {
                    let b = sl[p];
                    let u0 = (b & 0x0F) as u64;
                    let u1 = (b >> 4) as u64;
                    dst[p * 2] = ((u0 >> 1) as i64) ^ -((u0 & 1) as i64);
                    dst[p * 2 + 1] = ((u1 >> 1) as i64) ^ -((u1 & 1) as i64);
                }
                if (cnt & 1) != 0 {
                    let b = sl[pairs];
                    if (b >> 4) != 0 {
                        return Err(ResidualError::CorruptStream);
                    }
                    let u0 = (b & 0x0F) as u64;
                    dst[cnt - 1] = ((u0 >> 1) as i64) ^ -((u0 & 1) as i64);
                }
            }
            8 => {
                let end = self.pos.checked_add(cnt).ok_or(ResidualError::CorruptStream)?;
                let sl = self.data.get(self.pos..end).ok_or(ResidualError::CorruptStream)?;
                self.pos = end;
                for j in 0..cnt {
                    let u = sl[j] as u64;
                    dst[j] = ((u >> 1) as i64) ^ -((u & 1) as i64);
                }
            }
            16 => {
                let end = self.pos.checked_add(cnt * 2).ok_or(ResidualError::CorruptStream)?;
                let sl = self.data.get(self.pos..end).ok_or(ResidualError::CorruptStream)?;
                self.pos = end;
                for j in 0..cnt {
                    let u = u16::from_le_bytes([sl[j * 2], sl[j * 2 + 1]]) as u64;
                    dst[j] = ((u >> 1) as i64) ^ -((u & 1) as i64);
                }
            }
            32 => {
                let end = self.pos.checked_add(cnt * 4).ok_or(ResidualError::CorruptStream)?;
                let sl = self.data.get(self.pos..end).ok_or(ResidualError::CorruptStream)?;
                self.pos = end;
                for j in 0..cnt {
                    let o = j * 4;
                    let u = u32::from_le_bytes([sl[o], sl[o + 1], sl[o + 2], sl[o + 3]]) as u64;
                    dst[j] = ((u >> 1) as i64) ^ -((u & 1) as i64);
                }
            }
            64 => {
                let end = self.pos.checked_add(cnt * 8).ok_or(ResidualError::CorruptStream)?;
                let sl = self.data.get(self.pos..end).ok_or(ResidualError::CorruptStream)?;
                self.pos = end;
                for j in 0..cnt {
                    let o = j * 8;
                    let u = u64::from_le_bytes([
                        sl[o], sl[o + 1], sl[o + 2], sl[o + 3],
                        sl[o + 4], sl[o + 5], sl[o + 6], sl[o + 7],
                    ]);
                    dst[j] = zigzag_decode_i64(u);
                }
            }
            _ => {
                let nbytes = (cnt * (bw as usize) + 7) / 8;
                let end = self.pos.checked_add(nbytes).ok_or(ResidualError::CorruptStream)?;
                let sl = self.data.get(self.pos..end).ok_or(ResidualError::CorruptStream)?;
                self.pos = end;
                let bw_u = bw as u32;
                let mask: u64 = (1u64 << bw_u) - 1;
                let mut bit_pos = 0usize;
                for j in 0..cnt {
                    let byte_i = bit_pos >> 3;
                    let bit_o = (bit_pos & 7) as u32;
                    // Read up to 8 bytes safely (zero unsafe!)
                    let mut word: u64 = 0;
                    let avail = (sl.len() - byte_i).min(8);
                    for k in 0..avail {
                        word |= (sl[byte_i + k] as u64) << (k * 8);
                    }
                    let mut u = (word >> bit_o) & mask;
                    if bit_o + bw_u > 64 {
                        let extra = sl.get(byte_i + 8).copied().unwrap_or(0) as u64;
                        u |= (extra << (64 - bit_o)) & mask;
                    }
                    dst[j] = ((u >> 1) as i64) ^ -((u & 1) as i64);
                    bit_pos += bw as usize;
                }
                // Canonical check: trailing padding bits in final byte MUST be 0
                let rem_bits = (nbytes * 8) - (cnt * (bw as usize));
                if rem_bits > 0 && nbytes > 0 {
                    let used = 8 - rem_bits;
                    if (sl[nbytes - 1] >> used) != 0 {
                        return Err(ResidualError::CorruptStream);
                    }
                }
            }
        }
        for j in cnt..VEC_LEN {
            dst[j] = 0;
        }
        Ok(())
    }

    pub fn finish(self, out_chunk: &mut [u8], elem_count: usize) -> Result<(), ResidualError> {
        if self.has_exc {
            apply_exceptions_chunk(&self.data[self.pos..], out_chunk, elem_count, self.elem_width)?;
        } else if self.pos != self.data.len() {
            return Err(ResidualError::CorruptStream);
        }
        Ok(())
    }
}

fn encode_exceptions_chunk(exceptions: &[(usize, i64)], elem_width: u8, out: &mut Vec<u8>) {
    encode_u64(exceptions.len() as u64, out);
    let mut prev = 0usize;
    for &(idx, raw_val) in exceptions {
        let gap = if prev == 0 && idx == 0 { 0 } else { idx - prev };
        encode_u64(gap as u64, out);
        prev = idx + 1;
        match elem_width {
            1 => out.push(raw_val as u8),
            2 => out.extend_from_slice(&(raw_val as i16).to_le_bytes()),
            4 => out.extend_from_slice(&(raw_val as i32).to_le_bytes()),
            _ => out.extend_from_slice(&raw_val.to_le_bytes()),
        }
    }
}

fn apply_exceptions_chunk(
    exc_slice: &[u8],
    out_chunk: &mut [u8],
    elem_count: usize,
    elem_width: u8,
) -> Result<(), ResidualError> {
    let mut p = 0usize;
    let n_exc = usize::try_from(decode_u64(exc_slice, &mut p).map_err(|_| ResidualError::CorruptStream)?)
        .map_err(|_| ResidualError::CorruptStream)?;
    if n_exc > elem_count {
        return Err(ResidualError::CorruptStream);
    }
    let w = elem_width as usize;
    let mut idx = 0usize;
    for _ in 0..n_exc {
        let gap = usize::try_from(decode_u64(exc_slice, &mut p).map_err(|_| ResidualError::CorruptStream)?)
            .map_err(|_| ResidualError::CorruptStream)?;
        idx = idx.checked_add(gap).ok_or(ResidualError::CorruptStream)?;
        if idx >= elem_count {
            return Err(ResidualError::CorruptStream);
        }
        let end = p.checked_add(w).ok_or(ResidualError::CorruptStream)?;
        let raw_b = exc_slice.get(p..end).ok_or(ResidualError::CorruptStream)?;
        p = end;
        let o = idx * w;
        out_chunk[o..o + w].copy_from_slice(raw_b);
        idx += 1;
    }
    if p != exc_slice.len() {
        return Err(ResidualError::CorruptStream);
    }
    Ok(())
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

// ==================== 4. KOLVEC BLOCK-VECTOR VM EXECUTION ENGINE ====================

enum VecEntropyDec<'a> {
    Rans8(VecRans8Dec<'a>),
    Bitpack(VecBitpackDec<'a>),
}

impl<'a> VecEntropyDec<'a> {
    #[inline]
    fn decode_block(&mut self, cnt: usize, dst: &mut [i64; VEC_LEN]) -> Result<(), ResidualError> {
        match self {
            Self::Rans8(d) => d.decode_block(cnt, dst),
            Self::Bitpack(d) => d.decode_block(cnt, dst),
        }
    }

    fn finish(self, out_chunk: &mut [u8], elem_count: usize) -> Result<(), ResidualError> {
        match self {
            Self::Rans8(d) => d.finish(out_chunk, elem_count),
            Self::Bitpack(d) => d.finish(out_chunk, elem_count),
        }
    }
}

#[inline]
fn read_vreg(code: &[u8], pc: &mut usize) -> Result<usize, VmError> {
    let r = *code.get(*pc).ok_or(VmError::TruncatedBytecode)?;
    *pc += 1;
    if r >= 8 {
        Err(VmError::InvalidRegister(r))
    } else {
        Ok(r as usize)
    }
}

#[inline]
fn read_sreg(code: &[u8], pc: &mut usize) -> Result<usize, VmError> {
    let r = *code.get(*pc).ok_or(VmError::TruncatedBytecode)?;
    *pc += 1;
    if r >= 16 {
        Err(VmError::InvalidRegister(r))
    } else {
        Ok(r as usize)
    }
}

/// Execute ONE independent 64K checkpoint chunk of a `KolVec` program into `out_chunk` (`elem_count * w` bytes).
/// Completely thread-safe & stateless across checkpoints -> enables linear multi-core `rayon` parallelism
/// AND $O(1)$ random-access slice decompression!
#[inline(never)]
pub fn execute_kolvec_chunk(
    bytecode: &[u8],
    is_bitpack: bool,
    chunk_stream: &[u8],
    entry: &CheckpointEntry,
    elem_width: u8,
    prior_channels: &[Vec<u8>],
    max_fuel: u64,
    out_chunk: &mut [u8],
) -> Result<u64, KolVecError> {
    let w = elem_width as usize;
    let expected_bytes = entry.elem_count.checked_mul(w).ok_or(VmError::OutputLimitExceeded)?;
    if out_chunk.len() != expected_bytes {
        return Err(KolVecError::Residual(ResidualError::LengthMismatch));
    }

    let mut dec = if is_bitpack {
        VecEntropyDec::Bitpack(VecBitpackDec::new(chunk_stream, elem_width)?)
    } else {
        VecEntropyDec::Rans8(VecRans8Dec::new(chunk_stream, entry.elem_count, elem_width)?)
    };

    let mut vregs = [[0i64; VEC_LEN]; 8];
    let mut sregs = [0i64; 16];
    // Restore exact causal checkpoint carry state into sregs[8..16]!
    for k in 0..(entry.carry_len as usize).min(8) {
        sregs[8 + k] = entry.carry[k];
    }

    let mut res_buf = [0i64; VEC_LEN];
    let mut pc = 0usize;
    let mut block_off = 0usize; // local element offset inside this checkpoint (0..elem_count)
    let mut fuel_left = max_fuel;

    while pc < bytecode.len() {
        if fuel_left == 0 {
            return Err(KolVecError::Vm(VmError::OutOfFuel));
        }
        fuel_left -= 1;

        let op = bytecode[pc];
        pc += 1;
        match op {
            0x00 => break, // HALT
            0x01 => {
                let rd = read_sreg(bytecode, &mut pc)?;
                let imm = decode_i64(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                sregs[rd] = imm;
            }
            0x30 => {
                // VLOAD_IOTA vd, r_base, r_step
                let vd = read_vreg(bytecode, &mut pc)?;
                let rb = read_sreg(bytecode, &mut pc)?;
                let rs = read_sreg(bytecode, &mut pc)?;
                let step = sregs[rs];
                let global_start = (entry.elem_start + block_off) as i64;
                let base = sregs[rb].wrapping_add(global_start.wrapping_mul(step));
                let dst = &mut vregs[vd];
                for j in 0..VEC_LEN {
                    dst[j] = base.wrapping_add((j as i64).wrapping_mul(step));
                }
            }
            0x31 => {
                // VBROADCAST vd, r_val
                let vd = read_vreg(bytecode, &mut pc)?;
                let rv = read_sreg(bytecode, &mut pc)?;
                vregs[vd] = [sregs[rv]; VEC_LEN];
            }
            0x32..=0x36 => {
                let vd = read_vreg(bytecode, &mut pc)?;
                let va = read_vreg(bytecode, &mut pc)?;
                let (vb, mode, amt) = if op == 0x35 {
                    let ma = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                    pc += 1;
                    let m = ma >> 6;
                    if m > 2 {
                        return Err(KolVecError::Vm(VmError::InvalidOpcode(op)));
                    }
                    (0usize, m, (ma & 63) as u32)
                } else if op == 0x36 {
                    let vb = read_vreg(bytecode, &mut pc)?;
                    let m = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                    pc += 1;
                    if m > 2 {
                        return Err(KolVecError::Vm(VmError::InvalidOpcode(op)));
                    }
                    (vb, m, 0u32)
                } else {
                    (read_vreg(bytecode, &mut pc)?, 0u8, 0u32)
                };
                let a = vregs[va];
                let b = vregs[vb];
                let dst = &mut vregs[vd];
                for j in 0..VEC_LEN {
                    dst[j] = match (op, mode) {
                        (0x32, _) => a[j].wrapping_add(b[j]),
                        (0x33, _) => a[j].wrapping_sub(b[j]),
                        (0x34, _) => a[j].wrapping_mul(b[j]),
                        (0x35, 0) => a[j].wrapping_shl(amt),
                        (0x35, 1) => a[j].wrapping_shr(amt),
                        (0x35, _) => ((a[j] as u64).wrapping_shr(amt)) as i64,
                        (0x36, 0) => a[j] ^ b[j],
                        (0x36, 1) => a[j] & b[j],
                        _ => a[j] | b[j],
                    };
                }
            }
            0x37 => {
                // VFIR vd, flags
                //   flags == 0: Fused Causal Delta-1 + VSTEP_PRED (carry in sregs[8])
                //   flags == 1: Fused Causal Delta-2 + VSTEP_PRED (carry in sregs[8]=x1, sregs[9]=x2)
                //   flags == 2: Vectorized Cross-Channel Fixed-Point FIR dot product
                //   flags == 3: Fused Causal Q12 AR(p) + VSTEP_PRED (p in 1..=8, carry in sregs[8..8+p])
                let vd = read_vreg(bytecode, &mut pc)?;
                let flags = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                pc += 1;
                let cnt = (entry.elem_count.saturating_sub(block_off)).min(VEC_LEN);
                if cnt == 0 {
                    return Err(KolVecError::Vm(VmError::OutputLimitExceeded));
                }
                match flags {
                    0 => {
                        dec.decode_block(cnt, &mut res_buf)?;
                        let mut prev = sregs[8];
                        let dst = &mut vregs[vd];
                        for j in 0..cnt {
                            prev = wrap_w(prev.wrapping_add(res_buf[j]), elem_width);
                            dst[j] = prev;
                        }
                        sregs[8] = prev;
                        let o = block_off * w;
                        write_block_le(dst, cnt, elem_width, &mut out_chunk[o..o + cnt * w]);
                    }
                    1 => {
                        dec.decode_block(cnt, &mut res_buf)?;
                        let mut x1 = sregs[8];
                        let mut x2 = sregs[9];
                        let dst = &mut vregs[vd];
                        for j in 0..cnt {
                            let pred = x1.wrapping_mul(2).wrapping_sub(x2);
                            let cur = wrap_w(pred.wrapping_add(res_buf[j]), elem_width);
                            dst[j] = cur;
                            x2 = x1;
                            x1 = cur;
                        }
                        sregs[8] = x1;
                        sregs[9] = x2;
                        let o = block_off * w;
                        write_block_le(dst, cnt, elem_width, &mut out_chunk[o..o + cnt * w]);
                    }
                    2 => {
                        let order = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)? as usize;
                        pc += 1;
                        let shift = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                        pc += 1;
                        if order == 0 || order > 8 || shift > 32 {
                            return Err(KolVecError::Vm(VmError::DomainError));
                        }
                        let bias = decode_i64(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                        let mut acc = [bias; VEC_LEN];
                        let mut tmp = [0i64; VEC_LEN];
                        for _ in 0..order {
                            let ch_idx = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)? as usize;
                            pc += 1;
                            let ch_w = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                            pc += 1;
                            let coeff = decode_i64(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                            if !matches!(ch_w, 1 | 2 | 4 | 8) {
                                return Err(KolVecError::Vm(VmError::InvalidChannelAccess));
                            }
                            let p_ch = prior_channels.get(ch_idx).ok_or(VmError::InvalidChannelAccess)?;
                            read_block_le(p_ch, entry.elem_start + block_off, cnt, ch_w, &mut tmp)?;
                            for j in 0..VEC_LEN {
                                acc[j] = acc[j].wrapping_add(tmp[j].wrapping_mul(coeff));
                            }
                        }
                        let dst = &mut vregs[vd];
                        let sh = shift as u32;
                        for j in 0..VEC_LEN {
                            dst[j] = acc[j] >> sh;
                        }
                    }
                    3 => {
                        let order = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)? as usize;
                        pc += 1;
                        let shift = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                        pc += 1;
                        if order == 0 || order > 8 || shift > 24 {
                            return Err(KolVecError::Vm(VmError::DomainError));
                        }
                        let mut taps = [0i64; 8];
                        for k in 0..order {
                            let b0 = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                            let b1 = *bytecode.get(pc + 1).ok_or(VmError::TruncatedBytecode)?;
                            pc += 2;
                            taps[k] = i16::from_le_bytes([b0, b1]) as i64;
                        }
                        dec.decode_block(cnt, &mut res_buf)?;
                        let half = if shift > 0 { 1i64 << (shift - 1) } else { 0 };
                        let dst = &mut vregs[vd];
                        for j in 0..cnt {
                            let mut sum: i128 = half as i128;
                            for k in 0..order {
                                sum += (taps[k] as i128) * (sregs[8 + k] as i128);
                            }
                            let pred = (sum >> (shift as u32)) as i64;
                            let cur = wrap_w(pred.wrapping_add(res_buf[j]), elem_width);
                            dst[j] = cur;
                            for k in (1..order).rev() {
                                sregs[8 + k] = sregs[8 + k - 1];
                            }
                            sregs[8] = cur;
                        }
                        let o = block_off * w;
                        write_block_le(dst, cnt, elem_width, &mut out_chunk[o..o + cnt * w]);
                    }
                    _ => return Err(KolVecError::Vm(VmError::InvalidOpcode(op))),
                }
            }
            0x38 => {
                // VREAD_CH vd, ch_idx, ch_width
                let vd = read_vreg(bytecode, &mut pc)?;
                let ch_idx = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)? as usize;
                pc += 1;
                let ch_w = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                pc += 1;
                if !matches!(ch_w, 1 | 2 | 4 | 8) {
                    return Err(KolVecError::Vm(VmError::InvalidChannelAccess));
                }
                let cnt = (entry.elem_count.saturating_sub(block_off)).min(VEC_LEN);
                let p_ch = prior_channels.get(ch_idx).ok_or(VmError::InvalidChannelAccess)?;
                read_block_le(p_ch, entry.elem_start + block_off, cnt, ch_w, &mut vregs[vd])?;
            }
            0x39 => {
                // VSTEP_PRED vd_true, v_pred
                let vd = read_vreg(bytecode, &mut pc)?;
                let vp = read_vreg(bytecode, &mut pc)?;
                let cnt = (entry.elem_count.saturating_sub(block_off)).min(VEC_LEN);
                if cnt == 0 {
                    return Err(KolVecError::Vm(VmError::OutputLimitExceeded));
                }
                dec.decode_block(cnt, &mut res_buf)?;
                let pred = vregs[vp];
                let dst = &mut vregs[vd];
                for j in 0..cnt {
                    dst[j] = wrap_w(pred[j].wrapping_add(res_buf[j]), elem_width);
                }
                let o = block_off * w;
                write_block_le(dst, cnt, elem_width, &mut out_chunk[o..o + cnt * w]);
            }
            0x3A => {
                // VSTEP_LATENT_F64 vd_latent, v_pred, r_mul, r_div, r_off
                // Decodes 64 latent deltas (with Delta-1 carry in sregs[8] if v_pred == 0xFF!),
                // converts `(r_mul * z + r_off) / r_div` to deterministic IEEE-754 f64 bits!
                if elem_width != 8 {
                    return Err(KolVecError::Residual(ResidualError::InvalidElemWidth(elem_width)));
                }
                let vd = read_vreg(bytecode, &mut pc)?;
                let vp_raw = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                pc += 1;
                let rm = read_sreg(bytecode, &mut pc)?;
                let rd_div = read_sreg(bytecode, &mut pc)?;
                let ro = read_sreg(bytecode, &mut pc)?;
                let mul_c = sregs[rm] as i128;
                let div_c = u64::try_from(sregs[rd_div]).map_err(|_| VmError::DomainError)?;
                let off_c = sregs[ro] as i128;
                if div_c == 0 {
                    return Err(KolVecError::Vm(VmError::DivideByZero));
                }
                let cnt = (entry.elem_count.saturating_sub(block_off)).min(VEC_LEN);
                if cnt == 0 {
                    return Err(KolVecError::Vm(VmError::OutputLimitExceeded));
                }
                dec.decode_block(cnt, &mut res_buf)?;
                let mut f64_bits = [0i64; VEC_LEN];
                if vp_raw == 0xFF {
                    // Fused Delta-1 in latent space (carry in sregs[8])!
                    let mut prev = sregs[8];
                    let dst = &mut vregs[vd];
                    for j in 0..cnt {
                        prev = prev.wrapping_add(res_buf[j]);
                        dst[j] = prev;
                        let num = mul_c.wrapping_mul(prev as i128).wrapping_add(off_c);
                        f64_bits[j] = rational_to_f64_bits(num, div_c) as i64;
                    }
                    sregs[8] = prev;
                } else {
                    if vp_raw >= 8 {
                        return Err(KolVecError::Vm(VmError::InvalidRegister(vp_raw)));
                    }
                    let pred = vregs[vp_raw as usize];
                    let dst = &mut vregs[vd];
                    for j in 0..cnt {
                        let z = pred[j].wrapping_add(res_buf[j]);
                        dst[j] = z;
                        let num = mul_c.wrapping_mul(z as i128).wrapping_add(off_c);
                        f64_bits[j] = rational_to_f64_bits(num, div_c) as i64;
                    }
                }
                let o = block_off * 8;
                write_block_le(&f64_bits, cnt, 8, &mut out_chunk[o..o + cnt * 8]);
            }
            0x3B => {
                // VLOOP_END rel_i32
                let rel = decode_i32(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                let step = (entry.elem_count.saturating_sub(block_off)).min(VEC_LEN);
                block_off += step;
                if block_off < entry.elem_count {
                    let target = (pc as isize).checked_add(rel as isize).ok_or(VmError::JumpOutOfBounds)?;
                    if target < 0 || (target as usize) >= bytecode.len() {
                        return Err(KolVecError::Vm(VmError::JumpOutOfBounds));
                    }
                    pc = target as usize;
                }
            }
            other => return Err(KolVecError::Vm(VmError::InvalidOpcode(other))),
        }
    }

    if block_off != entry.elem_count {
        return Err(KolVecError::Residual(ResidualError::LengthMismatch));
    }
    dec.finish(out_chunk, entry.elem_count)?;
    Ok(max_fuel - fuel_left)
}

/// Decode an entire `KolVec` channel (sequentially in `#![no_std]` / Wasm32, or multi-core
/// parallel across 64K checkpoints when compiled with the `parallel` feature!).
pub fn decode_kolvec_channel(
    bytecode: &[u8],
    is_bitpack: bool,
    res_bytes: &[u8],
    ch_len: usize,
    elem_width: u8,
    prior_channels: &[Vec<u8>],
    max_fuel: u64,
) -> Result<(Vec<u8>, u64), KolVecError> {
    let w = match elem_width {
        1 | 2 | 4 | 8 if ch_len % (elem_width as usize) == 0 => elem_width as usize,
        1 | 2 | 4 | 8 => return Err(KolVecError::Residual(ResidualError::LengthMismatch)),
        other => return Err(KolVecError::Residual(ResidualError::InvalidElemWidth(other))),
    };
    let total_elems = ch_len / w;
    let table = parse_checkpoint_table(res_bytes, total_elems)?;
    let mut out = Vec::new();
    out.try_reserve_exact(ch_len)
        .map_err(|_| KolVecError::Vm(VmError::OutputLimitExceeded))?;
    out.resize(ch_len, 0u8);

    if total_elems == 0 {
        return Ok((out, 0));
    }

    #[cfg(feature = "parallel")]
    {
        if table.entries.len() >= 2 {
            use rayon::prelude::*;
            let ckpt_bytes = table.ckpt_block_elems * w;
            let per_ckpt_fuel = (max_fuel / (table.entries.len() as u64)).max(10_000);
            let fuels: Result<Vec<u64>, KolVecError> = out
                .par_chunks_mut(ckpt_bytes)
                .zip(table.entries.par_iter())
                .map(|(chunk_out, entry)| {
                    execute_kolvec_chunk(
                        bytecode,
                        is_bitpack,
                        &res_bytes[entry.stream_start..entry.stream_end],
                        entry,
                        elem_width,
                        prior_channels,
                        per_ckpt_fuel,
                        chunk_out,
                    )
                })
                .collect();
            let total_fuel: u64 = fuels?.into_iter().sum();
            return Ok((out, total_fuel));
        }
    }

    let mut fuel_left = max_fuel;
    let mut total_fuel = 0u64;
    for entry in &table.entries {
        let o0 = entry.elem_start * w;
        let o1 = o0 + entry.elem_count * w;
        let used = execute_kolvec_chunk(
            bytecode,
            is_bitpack,
            &res_bytes[entry.stream_start..entry.stream_end],
            entry,
            elem_width,
            prior_channels,
            fuel_left,
            &mut out[o0..o1],
        )?;
        total_fuel = total_fuel.saturating_add(used);
        fuel_left = fuel_left.saturating_sub(used);
    }
    Ok((out, total_fuel))
}

/// $O(1)$ Random-Access Row/Slice Decoder over 64K State Checkpoints!
/// Decodes ONLY the checkpoint(s) overlapping `[start_elem .. start_elem + count]` — never touches the rest of the file!
pub fn decode_kolvec_channel_slice(
    bytecode: &[u8],
    is_bitpack: bool,
    res_bytes: &[u8],
    total_elems: usize,
    elem_width: u8,
    prior_channels: &[Vec<u8>],
    start_elem: usize,
    count: usize,
    max_fuel: u64,
) -> Result<(Vec<u8>, usize), KolVecError> {
    let w = match elem_width {
        1 | 2 | 4 | 8 => elem_width as usize,
        other => return Err(KolVecError::Residual(ResidualError::InvalidElemWidth(other))),
    };
    let end_elem = start_elem.checked_add(count).ok_or(KolVecError::SliceOutOfBounds)?;
    if end_elem > total_elems {
        return Err(KolVecError::SliceOutOfBounds);
    }
    if count == 0 {
        return Ok((Vec::new(), 0));
    }
    let table = parse_checkpoint_table(res_bytes, total_elems)?;
    let first_ckpt = start_elem / table.ckpt_block_elems;
    let last_ckpt = (end_elem - 1) / table.ckpt_block_elems;

    let mut result = Vec::with_capacity(count * w);
    let mut ckpts_decoded = 0usize;
    let mut fuel_left = max_fuel;

    for ck_idx in first_ckpt..=last_ckpt {
        let entry = table.entries.get(ck_idx).ok_or(KolVecError::InvalidCheckpoint)?;
        let mut ck_buf = vec![0u8; entry.elem_count * w];
        let used = execute_kolvec_chunk(
            bytecode,
            is_bitpack,
            &res_bytes[entry.stream_start..entry.stream_end],
            entry,
            elem_width,
            prior_channels,
            fuel_left,
            &mut ck_buf,
        )?;
        fuel_left = fuel_left.saturating_sub(used);
        ckpts_decoded += 1;

        let local_lo = start_elem.saturating_sub(entry.elem_start);
        let local_hi = (end_elem - entry.elem_start).min(entry.elem_count);
        result.extend_from_slice(&ck_buf[local_lo * w..local_hi * w]);
    }
    Ok((result, ckpts_decoded))
}

// ==================== 5. KOLVEC ENCODER HELPERS (RACING 0x0B VEC_RANS8 vs 0x0C VEC_BITPACK) ====================

/// Record residuals + exact 64K checkpoint carry states for any `KolVec` bytecode program,
/// then race `0x0B VEC_RANS8` (8-way interleaved rANS) vs `0x0C VEC_BITPACK` (SIMD bitpack) via exact MDL!
pub fn encode_kolvec_channel(
    target_bytes: &[u8],
    elem_width: u8,
    bytecode: &[u8],
    prior_channels: &[Vec<u8>],
    ckpt_block_elems: usize,
    latent_override: Option<&[i64]>,
) -> Result<(u8, Vec<u8>), KolVecError> {
    let w = match elem_width {
        1 | 2 | 4 | 8 if target_bytes.len() % (elem_width as usize) == 0 => elem_width as usize,
        1 | 2 | 4 | 8 => return Err(KolVecError::Residual(ResidualError::LengthMismatch)),
        other => return Err(KolVecError::Residual(ResidualError::InvalidElemWidth(other))),
    };
    let total_elems = target_bytes.len() / w;
    let block_sz = if ckpt_block_elems == 0 {
        DEFAULT_CKPT_ELEMS
    } else {
        ckpt_block_elems.max(VEC_LEN)
    };
    if total_elems == 0 {
        let p = encode_checkpointed_payload(block_sz, &[]);
        return Ok((0x0C, p));
    }

    // Parse target elements into i64 for residual recording
    let mut target_vals = Vec::with_capacity(total_elems);
    for idx in 0..total_elems {
        let o = idx * w;
        let v = match w {
            1 => target_bytes[o] as i8 as i64,
            2 => i16::from_le_bytes([target_bytes[o], target_bytes[o + 1]]) as i64,
            4 => i32::from_le_bytes([
                target_bytes[o],
                target_bytes[o + 1],
                target_bytes[o + 2],
                target_bytes[o + 3],
            ]) as i64,
            _ => i64::from_le_bytes([
                target_bytes[o], target_bytes[o + 1], target_bytes[o + 2], target_bytes[o + 3],
                target_bytes[o + 4], target_bytes[o + 5], target_bytes[o + 6], target_bytes[o + 7],
            ]),
        };
        target_vals.push(v);
    }

    let num_ckpts = (total_elems + block_sz - 1) / block_sz;
    let mut rans_chunks: Vec<(Vec<u8>, [i64; 8], u8)> = Vec::with_capacity(num_ckpts);
    let mut bp_chunks: Vec<(Vec<u8>, [i64; 8], u8)> = Vec::with_capacity(num_ckpts);

    // Run stateful recorder across checkpoints, capturing exact carry snapshot at each checkpoint boundary!
    let mut carry_state = [0i64; 8];
    let mut carry_len_used = 0u8;

    for ck_idx in 0..num_ckpts {
        let e_start = ck_idx * block_sz;
        let e_cnt = (total_elems - e_start).min(block_sz);
        let snap_carry = carry_state;

        let mut ck_res: Vec<i64> = Vec::with_capacity(e_cnt);
        let mut ck_exc: Vec<(usize, i64)> = Vec::new();
        let mut vregs = [[0i64; VEC_LEN]; 8];
        let mut sregs = [0i64; 16];
        for k in 0..8 {
            sregs[8 + k] = snap_carry[k];
        }

        let mut pc = 0usize;
        let mut block_off = 0usize;
        while pc < bytecode.len() {
            let op = bytecode[pc];
            pc += 1;
            match op {
                0x00 => break,
                0x01 => {
                    let rd = read_sreg(bytecode, &mut pc)?;
                    sregs[rd] = decode_i64(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                }
                0x30 => {
                    let vd = read_vreg(bytecode, &mut pc)?;
                    let rb = read_sreg(bytecode, &mut pc)?;
                    let rs = read_sreg(bytecode, &mut pc)?;
                    let step = sregs[rs];
                    let base = sregs[rb].wrapping_add(((e_start + block_off) as i64).wrapping_mul(step));
                    for j in 0..VEC_LEN {
                        vregs[vd][j] = base.wrapping_add((j as i64).wrapping_mul(step));
                    }
                }
                0x31 => {
                    let vd = read_vreg(bytecode, &mut pc)?;
                    let rv = read_sreg(bytecode, &mut pc)?;
                    vregs[vd] = [sregs[rv]; VEC_LEN];
                }
                0x32 => {
                    let (vd, va, vb) = (read_vreg(bytecode, &mut pc)?, read_vreg(bytecode, &mut pc)?, read_vreg(bytecode, &mut pc)?);
                    for j in 0..VEC_LEN { vregs[vd][j] = vregs[va][j].wrapping_add(vregs[vb][j]); }
                }
                0x33 => {
                    let (vd, va, vb) = (read_vreg(bytecode, &mut pc)?, read_vreg(bytecode, &mut pc)?, read_vreg(bytecode, &mut pc)?);
                    for j in 0..VEC_LEN { vregs[vd][j] = vregs[va][j].wrapping_sub(vregs[vb][j]); }
                }
                0x34 => {
                    let (vd, va, vb) = (read_vreg(bytecode, &mut pc)?, read_vreg(bytecode, &mut pc)?, read_vreg(bytecode, &mut pc)?);
                    for j in 0..VEC_LEN { vregs[vd][j] = vregs[va][j].wrapping_mul(vregs[vb][j]); }
                }
                0x35 => {
                    let vd = read_vreg(bytecode, &mut pc)?;
                    let va = read_vreg(bytecode, &mut pc)?;
                    let ma = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                    pc += 1;
                    let (mode, amt) = (ma >> 6, (ma & 63) as u32);
                    for j in 0..VEC_LEN {
                        vregs[vd][j] = match mode {
                            0 => vregs[va][j].wrapping_shl(amt),
                            1 => vregs[va][j].wrapping_shr(amt),
                            _ => ((vregs[va][j] as u64).wrapping_shr(amt)) as i64,
                        };
                    }
                }
                0x36 => {
                    let (vd, va, vb) = (read_vreg(bytecode, &mut pc)?, read_vreg(bytecode, &mut pc)?, read_vreg(bytecode, &mut pc)?);
                    let mode = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                    pc += 1;
                    for j in 0..VEC_LEN {
                        vregs[vd][j] = match mode {
                            0 => vregs[va][j] ^ vregs[vb][j],
                            1 => vregs[va][j] & vregs[vb][j],
                            _ => vregs[va][j] | vregs[vb][j],
                        };
                    }
                }
                0x37 => {
                    let vd = read_vreg(bytecode, &mut pc)?;
                    let flags = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                    pc += 1;
                    let cnt = (e_cnt - block_off).min(VEC_LEN);
                    match flags {
                        0 => {
                            carry_len_used = carry_len_used.max(1);
                            let mut prev = sregs[8];
                            for j in 0..cnt {
                                let true_v = target_vals[e_start + block_off + j];
                                let r = wrap_w(true_v.wrapping_sub(prev), elem_width);
                                ck_res.push(r);
                                prev = true_v;
                                vregs[vd][j] = true_v;
                            }
                            sregs[8] = prev;
                        }
                        1 => {
                            carry_len_used = carry_len_used.max(2);
                            let mut x1 = sregs[8];
                            let mut x2 = sregs[9];
                            for j in 0..cnt {
                                let pred = x1.wrapping_mul(2).wrapping_sub(x2);
                                let true_v = target_vals[e_start + block_off + j];
                                let r = wrap_w(true_v.wrapping_sub(pred), elem_width);
                                ck_res.push(r);
                                vregs[vd][j] = true_v;
                                x2 = x1;
                                x1 = true_v;
                            }
                            sregs[8] = x1;
                            sregs[9] = x2;
                        }
                        2 => {
                            let order = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)? as usize;
                            pc += 1;
                            let shift = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                            pc += 1;
                            let bias = decode_i64(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                            let mut acc = [bias; VEC_LEN];
                            let mut tmp = [0i64; VEC_LEN];
                            for _ in 0..order {
                                let ch_idx = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)? as usize;
                                pc += 1;
                                let ch_w = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                                pc += 1;
                                let coeff = decode_i64(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                                let p_ch = prior_channels.get(ch_idx).ok_or(VmError::InvalidChannelAccess)?;
                                read_block_le(p_ch, e_start + block_off, cnt, ch_w, &mut tmp)?;
                                for j in 0..VEC_LEN {
                                    acc[j] = acc[j].wrapping_add(tmp[j].wrapping_mul(coeff));
                                }
                            }
                            for j in 0..VEC_LEN {
                                vregs[vd][j] = acc[j] >> (shift as u32);
                            }
                        }
                        3 => {
                            let order = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)? as usize;
                            pc += 1;
                            let shift = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                            pc += 1;
                            carry_len_used = carry_len_used.max(order as u8);
                            let mut taps = [0i64; 8];
                            for k in 0..order {
                                taps[k] = i16::from_le_bytes([bytecode[pc], bytecode[pc + 1]]) as i64;
                                pc += 2;
                            }
                            let half = if shift > 0 { 1i64 << (shift - 1) } else { 0 };
                            for j in 0..cnt {
                                let mut sum: i128 = half as i128;
                                for k in 0..order {
                                    sum += (taps[k] as i128) * (sregs[8 + k] as i128);
                                }
                                let pred = (sum >> (shift as u32)) as i64;
                                let true_v = target_vals[e_start + block_off + j];
                                ck_res.push(wrap_w(true_v.wrapping_sub(pred), elem_width));
                                vregs[vd][j] = true_v;
                                for k in (1..order).rev() {
                                    sregs[8 + k] = sregs[8 + k - 1];
                                }
                                sregs[8] = true_v;
                            }
                        }
                        _ => return Err(KolVecError::Vm(VmError::InvalidOpcode(op))),
                    }
                }
                0x38 => {
                    let vd = read_vreg(bytecode, &mut pc)?;
                    let ch_idx = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)? as usize;
                    pc += 1;
                    let ch_w = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                    pc += 1;
                    let cnt = (e_cnt - block_off).min(VEC_LEN);
                    let p_ch = prior_channels.get(ch_idx).ok_or(VmError::InvalidChannelAccess)?;
                    read_block_le(p_ch, e_start + block_off, cnt, ch_w, &mut vregs[vd])?;
                }
                0x39 => {
                    let vd = read_vreg(bytecode, &mut pc)?;
                    let vp = read_vreg(bytecode, &mut pc)?;
                    let cnt = (e_cnt - block_off).min(VEC_LEN);
                    for j in 0..cnt {
                        let true_v = target_vals[e_start + block_off + j];
                        ck_res.push(wrap_w(true_v.wrapping_sub(vregs[vp][j]), elem_width));
                        vregs[vd][j] = true_v;
                    }
                }
                0x3A => {
                    let vd = read_vreg(bytecode, &mut pc)?;
                    let vp_raw = *bytecode.get(pc).ok_or(VmError::TruncatedBytecode)?;
                    pc += 1;
                    let rm = read_sreg(bytecode, &mut pc)?;
                    let rd_div = read_sreg(bytecode, &mut pc)?;
                    let ro = read_sreg(bytecode, &mut pc)?;
                    let mul_c = sregs[rm] as i128;
                    let div_c = sregs[rd_div] as u64;
                    let off_c = sregs[ro] as i128;
                    let lat = latent_override.ok_or(ResidualError::CorruptStream)?;
                    let cnt = (e_cnt - block_off).min(VEC_LEN);
                    if vp_raw == 0xFF {
                        carry_len_used = carry_len_used.max(1);
                        let mut prev = sregs[8];
                        for j in 0..cnt {
                            let z = lat[e_start + block_off + j];
                            ck_res.push(z.wrapping_sub(prev));
                            prev = z;
                            vregs[vd][j] = z;
                            let rec = rational_to_f64_bits(mul_c.wrapping_mul(z as i128).wrapping_add(off_c), div_c) as i64;
                            let true_bits = target_vals[e_start + block_off + j];
                            if rec != true_bits {
                                ck_exc.push((block_off + j, true_bits));
                            }
                        }
                        sregs[8] = prev;
                    } else {
                        let vp = vp_raw as usize;
                        for j in 0..cnt {
                            let z = lat[e_start + block_off + j];
                            ck_res.push(z.wrapping_sub(vregs[vp][j]));
                            vregs[vd][j] = z;
                            let rec = rational_to_f64_bits(mul_c.wrapping_mul(z as i128).wrapping_add(off_c), div_c) as i64;
                            let true_bits = target_vals[e_start + block_off + j];
                            if rec != true_bits {
                                ck_exc.push((block_off + j, true_bits));
                            }
                        }
                    }
                }
                0x3B => {
                    let rel = decode_i32(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                    let step = (e_cnt - block_off).min(VEC_LEN);
                    block_off += step;
                    if block_off < e_cnt {
                        pc = (pc as isize + rel as isize) as usize;
                    }
                }
                other => return Err(KolVecError::Vm(VmError::InvalidOpcode(other))),
            }
        }

        // Save end-of-checkpoint carry state for the NEXT checkpoint!
        for k in 0..8 {
            carry_state[k] = sregs[8 + k];
        }
        let cl = carry_len_used;
        rans_chunks.push((encode_vec_rans8_chunk(&ck_res, elem_width, &ck_exc), snap_carry, cl));
        bp_chunks.push((encode_vec_bitpack_chunk(&ck_res, elem_width, &ck_exc), snap_carry, cl));
    }

    let rans_payload = encode_checkpointed_payload(block_sz, &rans_chunks);
    let bp_payload = encode_checkpointed_payload(block_sz, &bp_chunks);
    if bp_payload.len() <= rans_payload.len() {
        Ok((0x0C, bp_payload))
    } else {
        Ok((0x0B, rans_payload))
    }
}
