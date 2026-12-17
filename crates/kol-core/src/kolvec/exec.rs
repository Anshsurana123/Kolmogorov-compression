//! `KolVec` block-vector VM execution engine and checkpointed/sliced channel decoders.

use alloc::vec;
use alloc::vec::Vec;

use super::bitpack::VecBitpackDec;
use super::rans8::VecRans8Dec;
use super::{
    parse_checkpoint_table, rational_to_f64_bits, read_block_le, wrap_w, write_block_le,
    CheckpointEntry, KolVecError, VEC_LEN,
};
use crate::residual::ResidualError;
use crate::varint::{decode_i32, decode_i64};
use crate::vm::VmError;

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
pub(super) fn read_vreg(code: &[u8], pc: &mut usize) -> Result<usize, VmError> {
    let r = *code.get(*pc).ok_or(VmError::TruncatedBytecode)?;
    *pc += 1;
    if r >= 8 {
        Err(VmError::InvalidRegister(r))
    } else {
        Ok(r as usize)
    }
}

#[inline]
pub(super) fn read_sreg(code: &[u8], pc: &mut usize) -> Result<usize, VmError> {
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
