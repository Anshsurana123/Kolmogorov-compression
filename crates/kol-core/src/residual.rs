//! Deterministic `#![no_std]` residual codecs and automatic MDL codec racer.
//!
//! Supported codecs:
//! - `0x00` `EXACT_ZERO`: 0 residual bytes when prediction matches target bit-for-bit.
//! - `0x01` `SPARSE_RLE_PATCH`: `(zero_run, zigzag_delta)` varint pairs for sparse exceptions.
//! - `0x02` `MOD_ZIGZAG_RANS`: modular ZigZag deltas (+ LEB128 for multi-byte elements) + byte-aligned rANS.
//! - `0x03` `RAW_MOD_DELTA`: uncompressed raw modular deltas (worst-case tiny-channel fallback).

use alloc::vec;
use alloc::vec::Vec;

use crate::varint::{
    decode_u64, encode_u64, zigzag_decode_i16, zigzag_decode_i32, zigzag_decode_i8,
    zigzag_encode_i16, zigzag_encode_i32, zigzag_encode_i8,
};

const RANS_SCALE_BITS: u32 = 12;
const RANS_SCALE: u32 = 1 << RANS_SCALE_BITS; // 4096
const RANS_L: u32 = 1 << 23; // 0x0080_0000

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ResidualCodec {
    ExactZero = 0x00,
    SparseRlePatch = 0x01,
    ModZigZagRans = 0x02,
    RawModDelta = 0x03,
}

impl ResidualCodec {
    pub fn from_u8(v: u8) -> Result<Self, ResidualError> {
        match v {
            0x00 => Ok(Self::ExactZero),
            0x01 => Ok(Self::SparseRlePatch),
            0x02 => Ok(Self::ModZigZagRans),
            0x03 => Ok(Self::RawModDelta),
            _ => Err(ResidualError::UnsupportedCodec(v)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ExactZero => "EXACT_ZERO",
            Self::SparseRlePatch => "SPARSE_RLE_PATCH",
            Self::ModZigZagRans => "MOD_ZIGZAG_RANS",
            Self::RawModDelta => "RAW_MOD_DELTA",
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResidualError {
    LengthMismatch,
    InvalidElemWidth(u8),
    UnsupportedCodec(u8),
    CorruptStream,
    InvalidFrequencyTable,
}

#[inline]
fn validate_width(elem_width: u8, len: usize) -> Result<usize, ResidualError> {
    match elem_width {
        1 | 2 | 4 => {
            if len % (elem_width as usize) != 0 {
                Err(ResidualError::LengthMismatch)
            } else {
                Ok(len / (elem_width as usize))
            }
        }
        other => Err(ResidualError::InvalidElemWidth(other)),
    }
}

/// Compute modular ZigZag-encoded element deltas into `u32` (supports widths 1, 2, 4).
fn compute_zigzag_deltas(
    target: &[u8],
    pred: &[u8],
    elem_width: u8,
) -> Result<Vec<u32>, ResidualError> {
    if target.len() != pred.len() {
        return Err(ResidualError::LengthMismatch);
    }
    let count = validate_width(elem_width, target.len())?;
    let mut out = Vec::with_capacity(count);
    match elem_width {
        1 => {
            for i in 0..count {
                let d = target[i].wrapping_sub(pred[i]) as i8;
                out.push(zigzag_encode_i8(d) as u32);
            }
        }
        2 => {
            for i in 0..count {
                let off = i * 2;
                let t = i16::from_le_bytes([target[off], target[off + 1]]);
                let p = i16::from_le_bytes([pred[off], pred[off + 1]]);
                out.push(zigzag_encode_i16(t.wrapping_sub(p)) as u32);
            }
        }
        4 => {
            for i in 0..count {
                let off = i * 4;
                let t = i32::from_le_bytes([
                    target[off],
                    target[off + 1],
                    target[off + 2],
                    target[off + 3],
                ]);
                let p = i32::from_le_bytes([
                    pred[off],
                    pred[off + 1],
                    pred[off + 2],
                    pred[off + 3],
                ]);
                out.push(zigzag_encode_i32(t.wrapping_sub(p)));
            }
        }
        other => return Err(ResidualError::InvalidElemWidth(other)),
    }
    Ok(out)
}

/// Apply ZigZag-encoded modular deltas onto `pred` in-place to reconstruct `target` bit-exactly.
fn apply_zigzag_deltas(
    pred: &mut [u8],
    deltas: &[u32],
    elem_width: u8,
) -> Result<(), ResidualError> {
    let count = validate_width(elem_width, pred.len())?;
    if deltas.len() != count {
        return Err(ResidualError::LengthMismatch);
    }
    match elem_width {
        1 => {
            for i in 0..count {
                if deltas[i] > u8::MAX as u32 {
                    return Err(ResidualError::CorruptStream);
                }
                let d = zigzag_decode_i8(deltas[i] as u8) as u8;
                pred[i] = pred[i].wrapping_add(d);
            }
        }
        2 => {
            for i in 0..count {
                if deltas[i] > u16::MAX as u32 {
                    return Err(ResidualError::CorruptStream);
                }
                let off = i * 2;
                let p = i16::from_le_bytes([pred[off], pred[off + 1]]);
                let d = zigzag_decode_i16(deltas[i] as u16);
                let val = p.wrapping_add(d).to_le_bytes();
                pred[off..off + 2].copy_from_slice(&val);
            }
        }
        4 => {
            for i in 0..count {
                let off = i * 4;
                let p = i32::from_le_bytes([
                    pred[off],
                    pred[off + 1],
                    pred[off + 2],
                    pred[off + 3],
                ]);
                let d = zigzag_decode_i32(deltas[i]);
                let val = p.wrapping_add(d).to_le_bytes();
                pred[off..off + 4].copy_from_slice(&val);
            }
        }
        other => return Err(ResidualError::InvalidElemWidth(other)),
    }
    Ok(())
}

/// Race all `#![no_std]` residual codecs and return the strictly smallest `(codec, payload)`.
pub fn encode_best_residual(
    target: &[u8],
    pred: &[u8],
    elem_width: u8,
) -> Result<(ResidualCodec, Vec<u8>), ResidualError> {
    let deltas = compute_zigzag_deltas(target, pred, elem_width)?;

    // Fast path: 100% exact prediction -> 0 bytes!
    if deltas.iter().all(|&d| d == 0) {
        return Ok((ResidualCodec::ExactZero, Vec::new()));
    }

    let sparse = encode_sparse_rle(&deltas);
    let rans = encode_mod_zigzag_rans(&deltas, elem_width);
    let raw = encode_raw_delta(target, pred);

    let mut best_codec = ResidualCodec::RawModDelta;
    let mut best_bytes = raw;

    if sparse.len() < best_bytes.len() {
        best_codec = ResidualCodec::SparseRlePatch;
        best_bytes = sparse;
    }
    if rans.len() < best_bytes.len() {
        best_codec = ResidualCodec::ModZigZagRans;
        best_bytes = rans;
    }

    Ok((best_codec, best_bytes))
}

/// Apply an encoded residual payload onto `pred` (in-place) to reconstruct original channel bytes.
pub fn decode_and_apply_residual(
    pred: &mut [u8],
    codec: ResidualCodec,
    payload: &[u8],
    elem_width: u8,
) -> Result<(), ResidualError> {
    let count = validate_width(elem_width, pred.len())?;
    match codec {
        ResidualCodec::ExactZero => {
            if !payload.is_empty() {
                return Err(ResidualError::CorruptStream);
            }
            Ok(())
        }
        ResidualCodec::SparseRlePatch => {
            let deltas = decode_sparse_rle(payload, count)?;
            apply_zigzag_deltas(pred, &deltas, elem_width)
        }
        ResidualCodec::ModZigZagRans => {
            let deltas = decode_mod_zigzag_rans(payload, count, elem_width)?;
            apply_zigzag_deltas(pred, &deltas, elem_width)
        }
        ResidualCodec::RawModDelta => {
            if payload.len() != pred.len() {
                return Err(ResidualError::CorruptStream);
            }
            for (p, &d) in pred.iter_mut().zip(payload.iter()) {
                *p = p.wrapping_add(d);
            }
            Ok(())
        }
    }
}

fn encode_raw_delta(target: &[u8], pred: &[u8]) -> Vec<u8> {
    target
        .iter()
        .zip(pred.iter())
        .map(|(&t, &p)| t.wrapping_sub(p))
        .collect()
}

fn encode_sparse_rle(deltas: &[u32]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut zero_run: u64 = 0;
    for &d in deltas {
        if d == 0 {
            zero_run += 1;
        } else {
            encode_u64(zero_run, &mut out);
            encode_u64(d as u64, &mut out);
            zero_run = 0;
        }
    }
    out
}

fn decode_sparse_rle(payload: &[u8], count: usize) -> Result<Vec<u32>, ResidualError> {
    let mut deltas = vec![0u32; count];
    let mut pos = 0usize;
    let mut idx = 0usize;
    while pos < payload.len() {
        let zero_run = decode_u64(payload, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
        let val = decode_u64(payload, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
        if val == 0 || val > u32::MAX as u64 {
            return Err(ResidualError::CorruptStream);
        }
        let skip = usize::try_from(zero_run).map_err(|_| ResidualError::CorruptStream)?;
        idx = idx.checked_add(skip).ok_or(ResidualError::CorruptStream)?;
        if idx >= count {
            return Err(ResidualError::CorruptStream);
        }
        deltas[idx] = val as u32;
        idx += 1;
    }
    Ok(deltas)
}

fn encode_mod_zigzag_rans(deltas: &[u32], elem_width: u8) -> Vec<u8> {
    // Convert ZigZag deltas into a compact byte stream (direct bytes for width=1, LEB128 for width=2/4).
    let mut sym_stream = Vec::with_capacity(deltas.len());
    if elem_width == 1 {
        for &d in deltas {
            sym_stream.push(d as u8);
        }
    } else {
        for &d in deltas {
            encode_u64(d as u64, &mut sym_stream);
        }
    }
    rans_encode_bytes(&sym_stream)
}

fn decode_mod_zigzag_rans(
    payload: &[u8],
    count: usize,
    elem_width: u8,
) -> Result<Vec<u32>, ResidualError> {
    let max_raw_bytes = count.saturating_mul(if elem_width == 1 { 1 } else { 5 });
    let sym_stream = rans_decode_bytes(payload, max_raw_bytes)?;
    if elem_width == 1 {
        if sym_stream.len() != count {
            return Err(ResidualError::CorruptStream);
        }
        return Ok(sym_stream.into_iter().map(|b| b as u32).collect());
    }
    let mut pos = 0usize;
    let mut deltas = Vec::with_capacity(count);
    for _ in 0..count {
        let v = decode_u64(&sym_stream, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
        if v > u32::MAX as u64 {
            return Err(ResidualError::CorruptStream);
        }
        deltas.push(v as u32);
    }
    if pos != sym_stream.len() {
        return Err(ResidualError::CorruptStream);
    }
    Ok(deltas)
}

/// Normalize symbol counts into frequencies summing strictly to `RANS_SCALE` (4096),
/// with every present symbol guaranteed `freq >= 1`.
fn build_scaled_freqs(data: &[u8]) -> ([u16; 256], [u16; 256], usize) {
    let mut counts = [0u64; 256];
    for &b in data {
        counts[b as usize] += 1;
    }
    let total = data.len() as u64;
    let mut freqs = [0u16; 256];
    let mut active = 0usize;
    let mut sum: u32 = 0;

    if total == 0 {
        return (freqs, [0u16; 256], 0);
    }

    for s in 0..256 {
        if counts[s] > 0 {
            active += 1;
            let scaled = ((counts[s] * (RANS_SCALE as u64) + total / 2) / total).max(1) as u32;
            freqs[s] = scaled as u16;
            sum += scaled;
        }
    }

    // Adjust frequencies strictly to hit exact RANS_SCALE.
    while sum > RANS_SCALE {
        let mut best_s = None;
        let mut best_f = 1u16;
        for s in 0..256 {
            if freqs[s] > best_f {
                best_f = freqs[s];
                best_s = Some(s);
            }
        }
        if let Some(s) = best_s {
            freqs[s] -= 1;
            sum -= 1;
        } else {
            break;
        }
    }
    while sum < RANS_SCALE {
        let mut best_s = 0usize;
        let mut best_c = 0u64;
        for s in 0..256 {
            if counts[s] > best_c {
                best_c = counts[s];
                best_s = s;
            }
        }
        freqs[best_s] += 1;
        sum += 1;
    }

    let mut cum = [0u16; 256];
    let mut running = 0u16;
    for s in 0..256 {
        cum[s] = running;
        running = running.wrapping_add(freqs[s]);
    }
    (freqs, cum, active)
}

/// Compact byte-aligned rANS encoder (`#![no_std]`).
pub fn rans_encode_bytes(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    encode_u64(data.len() as u64, &mut out);
    if data.is_empty() {
        return out;
    }

    let (freqs, cum, active) = build_scaled_freqs(data);
    out.extend_from_slice(&(active as u16).to_le_bytes());
    for s in 0..256 {
        if freqs[s] > 0 {
            out.push(s as u8);
            out.extend_from_slice(&freqs[s].to_le_bytes());
        }
    }

    // Encode in reverse (rANS is LIFO) so decoder reads forward.
    let mut state: u32 = RANS_L;
    let mut rev_bytes = Vec::with_capacity(data.len() / 2 + 16);
    for &b in data.iter().rev() {
        let f = freqs[b as usize] as u32;
        let c = cum[b as usize] as u32;
        let x_max = ((RANS_L >> RANS_SCALE_BITS) << 8) * f;
        while state >= x_max {
            rev_bytes.push((state & 0xFF) as u8);
            state >>= 8;
        }
        state = ((state / f) << RANS_SCALE_BITS) + (state % f) + c;
    }

    out.extend_from_slice(&state.to_le_bytes());
    out.extend(rev_bytes.into_iter().rev());
    out
}

/// Compact byte-aligned rANS decoder (`#![no_std]`) with hard `max_out_bytes` cap.
pub fn rans_decode_bytes(payload: &[u8], max_out_bytes: usize) -> Result<Vec<u8>, ResidualError> {
    let mut pos = 0usize;
    let out_len_u64 = decode_u64(payload, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
    let out_len = usize::try_from(out_len_u64).map_err(|_| ResidualError::CorruptStream)?;
    if out_len > max_out_bytes {
        return Err(ResidualError::CorruptStream);
    }
    if out_len == 0 {
        return if pos == payload.len() {
            Ok(Vec::new())
        } else {
            Err(ResidualError::CorruptStream)
        };
    }

    if pos + 2 > payload.len() {
        return Err(ResidualError::CorruptStream);
    }
    let active = u16::from_le_bytes([payload[pos], payload[pos + 1]]) as usize;
    pos += 2;
    if active == 0 || active > 256 || pos + active * 3 + 4 > payload.len() {
        return Err(ResidualError::InvalidFrequencyTable);
    }

    let mut freqs = [0u16; 256];
    let mut seen = [false; 256];
    let mut sum: u32 = 0;
    for _ in 0..active {
        let sym = payload[pos] as usize;
        let f = u16::from_le_bytes([payload[pos + 1], payload[pos + 2]]);
        pos += 3;
        if f == 0 || seen[sym] {
            return Err(ResidualError::InvalidFrequencyTable);
        }
        seen[sym] = true;
        freqs[sym] = f;
        sum += f as u32;
    }
    if sum != RANS_SCALE {
        return Err(ResidualError::InvalidFrequencyTable);
    }

    let mut cum = [0u16; 256];
    let mut slot_to_sym = [0u8; RANS_SCALE as usize];
    let mut running = 0usize;
    for s in 0..256 {
        let f = freqs[s] as usize;
        if f > 0 {
            cum[s] = running as u16;
            for slot in running..running + f {
                slot_to_sym[slot] = s as u8;
            }
            running += f;
        }
    }

    let mut state = u32::from_le_bytes([
        payload[pos],
        payload[pos + 1],
        payload[pos + 2],
        payload[pos + 3],
    ]);
    pos += 4;
    if state < RANS_L {
        return Err(ResidualError::CorruptStream);
    }

    let mut out = Vec::with_capacity(out_len);
    let mask = RANS_SCALE - 1;
    for _ in 0..out_len {
        let slot = (state & mask) as usize;
        let sym = slot_to_sym[slot];
        out.push(sym);
        let f = freqs[sym as usize] as u32;
        let c = cum[sym as usize] as u32;
        state = f * (state >> RANS_SCALE_BITS) + (slot as u32 - c);
        while state < RANS_L {
            if pos >= payload.len() {
                return Err(ResidualError::CorruptStream);
            }
            state = (state << 8) | (payload[pos] as u32);
            pos += 1;
        }
    }

    if state != RANS_L || pos != payload.len() {
        return Err(ResidualError::CorruptStream);
    }
    Ok(out)
}
