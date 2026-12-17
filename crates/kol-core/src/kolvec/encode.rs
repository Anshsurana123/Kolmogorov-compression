//! `KolVec` encoder helpers racing `0x0B VEC_RANS8` vs `0x0C VEC_BITPACK` via exact MDL.

use alloc::vec::Vec;

use super::bitpack::encode_vec_bitpack_chunk;
use super::exec::{read_sreg, read_vreg};
use super::rans8::encode_vec_rans8_chunk;
use super::{
    encode_checkpointed_payload, rational_to_f64_bits, read_block_le, wrap_w, DEFAULT_CKPT_ELEMS,
    KolVecError, VEC_LEN,
};
use crate::residual::ResidualError;
use crate::varint::{decode_i32, decode_i64};
use crate::vm::VmError;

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
