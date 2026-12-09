//! Deterministic `#![no_std]` residual codecs and automatic MDL codec racer (v1 + v2).
//!
//! Supported codecs (`elem_width` in `{1, 2, 4, 8}`):
//! - `0x00` `EXACT_ZERO`: 0 residual bytes when prediction matches target bit-for-bit.
//! - `0x01` `SPARSE_RLE_PATCH`: `(zero_run, zigzag_delta)` varint pairs for sparse exceptions.
//! - `0x02` `MOD_ZIGZAG_RANS`: modular ZigZag deltas (+ LEB128 for multi-byte elements) + byte-aligned rANS (v1 compatible).
//! - `0x03` `RAW_MOD_DELTA`: uncompressed raw modular deltas (worst-case tiny-channel fallback).
//! - `0x04` `SPLIT_ESCAPE_RANS` (v2 `#![no_std]`): separates small ZigZag symbols `< 255` from rare overflow exceptions + compact rANS tables.
//! - `0x05` `DELTA_ZIGZAG_RANS` (v2 `#![no_std]`): Order-1 or Order-2 temporal differencing on VM residuals + `SPLIT_ESCAPE_RANS`.
//! - `0x06` `LPC_AR_ZIGZAG_RANS` (v2 `#![no_std]`): Pure-integer Q12 AR(p) LPC predictor on VM residuals + `SPLIT_ESCAPE_RANS`.
//! - `0x07` `MOD_DELTA_ZSTD` (v2, feature `zstd-decode`/`zstd-codec`): Pre-filtered (shuffle/delta/LPC) residual compressed with Zstandard.

use alloc::vec;
use alloc::vec::Vec;

use crate::varint::{
    decode_u64, encode_u64, zigzag_decode_i16, zigzag_decode_i32, zigzag_decode_i64,
    zigzag_decode_i8, zigzag_encode_i16, zigzag_encode_i32, zigzag_encode_i64, zigzag_encode_i8,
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
    SplitEscapeRans = 0x04,
    DeltaZigZagRans = 0x05,
    LpcArZigZagRans = 0x06,
    ModDeltaZstd = 0x07,
}

impl ResidualCodec {
    pub fn from_u8(v: u8) -> Result<Self, ResidualError> {
        match v {
            0x00 => Ok(Self::ExactZero),
            0x01 => Ok(Self::SparseRlePatch),
            0x02 => Ok(Self::ModZigZagRans),
            0x03 => Ok(Self::RawModDelta),
            0x04 => Ok(Self::SplitEscapeRans),
            0x05 => Ok(Self::DeltaZigZagRans),
            0x06 => Ok(Self::LpcArZigZagRans),
            0x07 => Ok(Self::ModDeltaZstd),
            _ => Err(ResidualError::UnsupportedCodec(v)),
        }
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ExactZero => "EXACT_ZERO",
            Self::SparseRlePatch => "SPARSE_RLE_PATCH",
            Self::ModZigZagRans => "MOD_ZIGZAG_RANS",
            Self::RawModDelta => "RAW_MOD_DELTA",
            Self::SplitEscapeRans => "SPLIT_ESCAPE_RANS",
            Self::DeltaZigZagRans => "DELTA_ZIGZAG_RANS",
            Self::LpcArZigZagRans => "LPC_AR_ZIGZAG_RANS",
            Self::ModDeltaZstd => "MOD_DELTA_ZSTD",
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

#[derive(Debug, Clone, Copy)]
pub struct ResidualOptions {
    pub allow_v2_codecs: bool,
    pub allow_zstd: bool,
}

impl ResidualOptions {
    pub const V1: Self = Self {
        allow_v2_codecs: false,
        allow_zstd: false,
    };
    pub const V2_MINIMAL: Self = Self {
        allow_v2_codecs: true,
        allow_zstd: false,
    };
    pub const V2_FULL: Self = Self {
        allow_v2_codecs: true,
        allow_zstd: true,
    };
}

#[inline]
fn validate_width(elem_width: u8, len: usize) -> Result<usize, ResidualError> {
    match elem_width {
        1 | 2 | 4 | 8 => {
            if len % (elem_width as usize) != 0 {
                Err(ResidualError::LengthMismatch)
            } else {
                Ok(len / (elem_width as usize))
            }
        }
        other => Err(ResidualError::InvalidElemWidth(other)),
    }
}

#[inline]
fn wrap_signed(val: i64, elem_width: u8) -> i64 {
    match elem_width {
        1 => (val as i8) as i64,
        2 => (val as i16) as i64,
        4 => (val as i32) as i64,
        _ => val,
    }
}

#[inline]
fn zigzag_signed_for_width(val: i64, elem_width: u8) -> u64 {
    match elem_width {
        1 => zigzag_encode_i8(val as i8) as u64,
        2 => zigzag_encode_i16(val as i16) as u64,
        4 => zigzag_encode_i32(val as i32) as u64,
        _ => zigzag_encode_i64(val),
    }
}

#[inline]
fn unzigzag_signed_for_width(u: u64, elem_width: u8) -> Result<i64, ResidualError> {
    match elem_width {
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

/// Compute signed modular element residuals `r[i] = wrap_signed(target[i] - pred[i])`.
fn compute_signed_residuals(
    target: &[u8],
    pred: &[u8],
    elem_width: u8,
) -> Result<Vec<i64>, ResidualError> {
    if target.len() != pred.len() {
        return Err(ResidualError::LengthMismatch);
    }
    let count = validate_width(elem_width, target.len())?;
    let mut out = Vec::with_capacity(count);
    match elem_width {
        1 => {
            for i in 0..count {
                out.push((target[i].wrapping_sub(pred[i]) as i8) as i64);
            }
        }
        2 => {
            for i in 0..count {
                let off = i * 2;
                let t = i16::from_le_bytes([target[off], target[off + 1]]);
                let p = i16::from_le_bytes([pred[off], pred[off + 1]]);
                out.push(t.wrapping_sub(p) as i64);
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
                out.push(t.wrapping_sub(p) as i64);
            }
        }
        8 => {
            for i in 0..count {
                let off = i * 8;
                let t = i64::from_le_bytes([
                    target[off],
                    target[off + 1],
                    target[off + 2],
                    target[off + 3],
                    target[off + 4],
                    target[off + 5],
                    target[off + 6],
                    target[off + 7],
                ]);
                let p = i64::from_le_bytes([
                    pred[off],
                    pred[off + 1],
                    pred[off + 2],
                    pred[off + 3],
                    pred[off + 4],
                    pred[off + 5],
                    pred[off + 6],
                    pred[off + 7],
                ]);
                out.push(t.wrapping_sub(p));
            }
        }
        other => return Err(ResidualError::InvalidElemWidth(other)),
    }
    Ok(out)
}

/// Apply signed modular residuals `r[i]` onto `pred` in-place to reconstruct `target` bit-exactly.
fn apply_signed_residuals(
    pred: &mut [u8],
    residuals: &[i64],
    elem_width: u8,
) -> Result<(), ResidualError> {
    let count = validate_width(elem_width, pred.len())?;
    if residuals.len() != count {
        return Err(ResidualError::LengthMismatch);
    }
    match elem_width {
        1 => {
            for i in 0..count {
                pred[i] = pred[i].wrapping_add((residuals[i] as i8) as u8);
            }
        }
        2 => {
            for i in 0..count {
                let off = i * 2;
                let p = i16::from_le_bytes([pred[off], pred[off + 1]]);
                let val = p.wrapping_add(residuals[i] as i16).to_le_bytes();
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
                let val = p.wrapping_add(residuals[i] as i32).to_le_bytes();
                pred[off..off + 4].copy_from_slice(&val);
            }
        }
        8 => {
            for i in 0..count {
                let off = i * 8;
                let p = i64::from_le_bytes([
                    pred[off],
                    pred[off + 1],
                    pred[off + 2],
                    pred[off + 3],
                    pred[off + 4],
                    pred[off + 5],
                    pred[off + 6],
                    pred[off + 7],
                ]);
                let val = p.wrapping_add(residuals[i]).to_le_bytes();
                pred[off..off + 8].copy_from_slice(&val);
            }
        }
        other => return Err(ResidualError::InvalidElemWidth(other)),
    }
    Ok(())
}

fn signed_to_zigzag(residuals: &[i64], elem_width: u8) -> Vec<u64> {
    residuals
        .iter()
        .map(|&r| zigzag_signed_for_width(r, elem_width))
        .collect()
}

fn zigzag_to_signed(deltas: &[u64], elem_width: u8) -> Result<Vec<i64>, ResidualError> {
    let mut out = Vec::with_capacity(deltas.len());
    for &u in deltas {
        out.push(unzigzag_signed_for_width(u, elem_width)?);
    }
    Ok(out)
}

/// Bounded pure-Rust `#![no_std]` Zstandard decompression (`ruzstd`, zero `unsafe`).
#[cfg(feature = "zstd-decode")]
pub fn zstd_decompress_bounded(
    payload: &[u8],
    max_out_bytes: usize,
) -> Result<Vec<u8>, ResidualError> {
    use ruzstd::decoding::StreamingDecoder;
    use ruzstd::io::Read;

    let mut dec = StreamingDecoder::new(payload).map_err(|_| ResidualError::CorruptStream)?;
    let mut out = Vec::with_capacity(max_out_bytes.min(64 * 1024));
    let mut chunk = [0u8; 4096];
    loop {
        let n = dec
            .read(&mut chunk)
            .map_err(|_| ResidualError::CorruptStream)?;
        if n == 0 {
            break;
        }
        let next_len = out
            .len()
            .checked_add(n)
            .ok_or(ResidualError::CorruptStream)?;
        if next_len > max_out_bytes {
            return Err(ResidualError::CorruptStream);
        }
        out.extend_from_slice(&chunk[..n]);
    }
    Ok(out)
}

/// Zstandard compression (available when compiled with `zstd-codec`).
#[cfg(feature = "zstd-codec")]
pub fn zstd_compress_level(data: &[u8], level: i32) -> Result<Vec<u8>, ResidualError> {
    zstd::bulk::compress(data, level).map_err(|_| ResidualError::CorruptStream)
}

/// Race legacy v1 `#![no_std]` residual codecs and return the strictly smallest `(codec, payload)`.
pub fn encode_best_residual(
    target: &[u8],
    pred: &[u8],
    elem_width: u8,
) -> Result<(ResidualCodec, Vec<u8>), ResidualError> {
    encode_best_residual_with_options(target, pred, elem_width, ResidualOptions::V1)
}

/// Race residual codecs according to `opts` (v1, v2 `#![no_std]` minimal, or v2 full with Zstd level 19).
pub fn encode_best_residual_with_options(
    target: &[u8],
    pred: &[u8],
    elem_width: u8,
    opts: ResidualOptions,
) -> Result<(ResidualCodec, Vec<u8>), ResidualError> {
    encode_best_residual_with_level(target, pred, elem_width, opts, 19)
}

/// Race residual codecs with explicit Zstandard level (`3` for fast screening, `19` for final pack).
pub fn encode_best_residual_with_level(
    target: &[u8],
    pred: &[u8],
    elem_width: u8,
    opts: ResidualOptions,
    zstd_level: i32,
) -> Result<(ResidualCodec, Vec<u8>), ResidualError> {
    let _ = zstd_level;
    let residuals = compute_signed_residuals(target, pred, elem_width)?;
    let deltas = signed_to_zigzag(&residuals, elem_width);

    // Fast path: 100% exact prediction -> 0 bytes!
    if deltas.iter().all(|&d| d == 0) {
        return Ok((ResidualCodec::ExactZero, Vec::new()));
    }

    let raw = encode_raw_delta(target, pred);
    let mut best_codec = ResidualCodec::RawModDelta;
    let mut best_bytes = raw;

    let mut consider = |codec: ResidualCodec, cand: Vec<u8>| {
        if cand.len() < best_bytes.len() {
            best_codec = codec;
            best_bytes = cand;
        }
    };

    // Short-circuit SPARSE_RLE_PATCH if zero-rate < 35% (it can never beat dense codecs there).
    let zero_count = deltas.iter().filter(|&&d| d == 0).count();
    if deltas.is_empty() || zero_count * 100 >= deltas.len() * 35 {
        consider(ResidualCodec::SparseRlePatch, encode_sparse_rle(&deltas));
    }

    // Standard v1 MOD_ZIGZAG_RANS (fast, compact on width=1 or uniform distributions).
    consider(
        ResidualCodec::ModZigZagRans,
        encode_mod_zigzag_rans(&deltas, elem_width),
    );

    if opts.allow_v2_codecs {
        // 1. Split-Escape rANS (separates small residuals from sparse outliers + compact table).
        consider(
            ResidualCodec::SplitEscapeRans,
            encode_split_escape_rans(&deltas, elem_width),
        );

        // 2. Order-1 & Order-2 Temporal Delta + Split-Escape rANS (crushes autocorrelated fronts/walks!).
        if residuals.len() >= 8 {
            consider(
                ResidualCodec::DeltaZigZagRans,
                encode_delta_zigzag_rans(&residuals, elem_width, 1),
            );
            consider(
                ResidualCodec::DeltaZigZagRans,
                encode_delta_zigzag_rans(&residuals, elem_width, 2),
            );
        }

        // 3. Pure-integer Q12 LPC-AR(p) + Split-Escape rANS (orders 2 & 4).
        if residuals.len() >= 32 {
            for &order in &[2usize, 4usize] {
                if let Some(lpc_bytes) = encode_lpc_ar_zigzag_rans(&residuals, elem_width, order) {
                    consider(ResidualCodec::LpcArZigZagRans, lpc_bytes);
                }
            }
        }

        // 4. Optional ADR-004 MOD_DELTA_ZSTD (`$C_full$`).
        #[cfg(feature = "zstd-codec")]
        if opts.allow_zstd && !target.is_empty() {
            if let Some(z_bytes) = encode_mod_delta_zstd(&residuals, elem_width, zstd_level) {
                consider(ResidualCodec::ModDeltaZstd, z_bytes);
            }
        }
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
            let deltas = decode_sparse_rle(payload, count, elem_width)?;
            let residuals = zigzag_to_signed(&deltas, elem_width)?;
            apply_signed_residuals(pred, &residuals, elem_width)
        }
        ResidualCodec::ModZigZagRans => {
            let deltas = decode_mod_zigzag_rans(payload, count, elem_width)?;
            let residuals = zigzag_to_signed(&deltas, elem_width)?;
            apply_signed_residuals(pred, &residuals, elem_width)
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
        ResidualCodec::SplitEscapeRans => {
            let deltas = decode_split_escape_rans(payload, count, elem_width)?;
            let residuals = zigzag_to_signed(&deltas, elem_width)?;
            apply_signed_residuals(pred, &residuals, elem_width)
        }
        ResidualCodec::DeltaZigZagRans => {
            let residuals = decode_delta_zigzag_rans(payload, count, elem_width)?;
            apply_signed_residuals(pred, &residuals, elem_width)
        }
        ResidualCodec::LpcArZigZagRans => {
            let residuals = decode_lpc_ar_zigzag_rans(payload, count, elem_width)?;
            apply_signed_residuals(pred, &residuals, elem_width)
        }
        ResidualCodec::ModDeltaZstd => {
            #[cfg(feature = "zstd-decode")]
            {
                let residuals = decode_mod_delta_zstd(payload, count, elem_width)?;
                apply_signed_residuals(pred, &residuals, elem_width)
            }
            #[cfg(not(feature = "zstd-decode"))]
            {
                let _ = (payload, count);
                Err(ResidualError::UnsupportedCodec(
                    ResidualCodec::ModDeltaZstd as u8,
                ))
            }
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

fn encode_sparse_rle(deltas: &[u64]) -> Vec<u8> {
    let mut out = Vec::new();
    let mut zero_run: u64 = 0;
    for &d in deltas {
        if d == 0 {
            zero_run += 1;
        } else {
            encode_u64(zero_run, &mut out);
            encode_u64(d, &mut out);
            zero_run = 0;
        }
    }
    out
}

fn max_u64_for_width(elem_width: u8) -> u64 {
    match elem_width {
        1 => u8::MAX as u64,
        2 => u16::MAX as u64,
        4 => u32::MAX as u64,
        _ => u64::MAX,
    }
}

fn decode_sparse_rle(
    payload: &[u8],
    count: usize,
    elem_width: u8,
) -> Result<Vec<u64>, ResidualError> {
    let max_val = max_u64_for_width(elem_width);
    let mut deltas = vec![0u64; count];
    let mut pos = 0usize;
    let mut idx = 0usize;
    while pos < payload.len() {
        let zero_run = decode_u64(payload, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
        let val = decode_u64(payload, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
        if val == 0 || val > max_val {
            return Err(ResidualError::CorruptStream);
        }
        let skip = usize::try_from(zero_run).map_err(|_| ResidualError::CorruptStream)?;
        idx = idx.checked_add(skip).ok_or(ResidualError::CorruptStream)?;
        if idx >= count {
            return Err(ResidualError::CorruptStream);
        }
        deltas[idx] = val;
        idx += 1;
    }
    Ok(deltas)
}

fn encode_mod_zigzag_rans(deltas: &[u64], elem_width: u8) -> Vec<u8> {
    let mut sym_stream = Vec::with_capacity(deltas.len());
    if elem_width == 1 {
        for &d in deltas {
            sym_stream.push(d as u8);
        }
    } else {
        for &d in deltas {
            encode_u64(d, &mut sym_stream);
        }
    }
    rans_encode_bytes(&sym_stream)
}

fn decode_mod_zigzag_rans(
    payload: &[u8],
    count: usize,
    elem_width: u8,
) -> Result<Vec<u64>, ResidualError> {
    let max_per_elem = match elem_width {
        1 => 1,
        2 => 3,
        4 => 5,
        _ => 10,
    };
    let max_val = max_u64_for_width(elem_width);
    let max_raw_bytes = count.saturating_mul(max_per_elem);
    let sym_stream = rans_decode_bytes(payload, max_raw_bytes)?;
    if elem_width == 1 {
        if sym_stream.len() != count {
            return Err(ResidualError::CorruptStream);
        }
        return Ok(sym_stream.into_iter().map(|b| b as u64).collect());
    }
    let mut pos = 0usize;
    let mut deltas = Vec::with_capacity(count);
    for _ in 0..count {
        let v = decode_u64(&sym_stream, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
        if v > max_val {
            return Err(ResidualError::CorruptStream);
        }
        deltas.push(v);
    }
    if pos != sym_stream.len() {
        return Err(ResidualError::CorruptStream);
    }
    Ok(deltas)
}

// ==================== SPLIT-ESCAPE COMPACT rANS (v2 `#![no_std]`) ====================

fn encode_split_escape_rans(deltas: &[u64], elem_width: u8) -> Vec<u8> {
    if elem_width == 1 {
        let bytes: Vec<u8> = deltas.iter().map(|&d| d as u8).collect();
        return rans_encode_compact(&bytes);
    }
    let mut primary = Vec::with_capacity(deltas.len());
    let mut overflow_raw = Vec::new();
    for &d in deltas {
        if d < 255 {
            primary.push(d as u8);
        } else {
            primary.push(255u8);
            encode_u64(d - 255, &mut overflow_raw);
        }
    }
    let prim_enc = rans_encode_compact(&primary);
    let mut out = Vec::with_capacity(prim_enc.len() + overflow_raw.len() + 16);
    encode_u64(prim_enc.len() as u64, &mut out);
    out.extend_from_slice(&prim_enc);
    if overflow_raw.is_empty() {
        out.push(0u8); // no overflow stream
    } else {
        let ov_rans = rans_encode_compact(&overflow_raw);
        if ov_rans.len() < overflow_raw.len() {
            out.push(2u8); // compact rANS overflow
            out.extend_from_slice(&ov_rans);
        } else {
            out.push(1u8); // raw LEB128 overflow
            out.extend_from_slice(&overflow_raw);
        }
    }
    out
}

fn decode_split_escape_rans(
    payload: &[u8],
    count: usize,
    elem_width: u8,
) -> Result<Vec<u64>, ResidualError> {
    if elem_width == 1 {
        let bytes = rans_decode_compact(payload, count)?;
        if bytes.len() != count {
            return Err(ResidualError::CorruptStream);
        }
        return Ok(bytes.into_iter().map(|b| b as u64).collect());
    }
    let max_val = max_u64_for_width(elem_width);
    let mut pos = 0usize;
    let prim_len_u64 = decode_u64(payload, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
    let prim_len = usize::try_from(prim_len_u64).map_err(|_| ResidualError::CorruptStream)?;
    let prim_end = pos.checked_add(prim_len).ok_or(ResidualError::CorruptStream)?;
    let prim_slice = payload
        .get(pos..prim_end)
        .ok_or(ResidualError::CorruptStream)?;
    pos = prim_end;

    let primary = rans_decode_compact(prim_slice, count)?;
    if primary.len() != count {
        return Err(ResidualError::CorruptStream);
    }

    let &ov_mode = payload.get(pos).ok_or(ResidualError::CorruptStream)?;
    pos += 1;
    let ov_payload = &payload[pos..];

    let num_escapes = primary.iter().filter(|&&b| b == 255).count();
    let max_ov_bytes = num_escapes.saturating_mul(10);
    let ov_bytes: Vec<u8> = match ov_mode {
        0 => {
            if !ov_payload.is_empty() || num_escapes != 0 {
                return Err(ResidualError::CorruptStream);
            }
            Vec::new()
        }
        1 => {
            if ov_payload.len() > max_ov_bytes {
                return Err(ResidualError::CorruptStream);
            }
            ov_payload.to_vec()
        }
        2 => rans_decode_compact(ov_payload, max_ov_bytes)?,
        _ => return Err(ResidualError::CorruptStream),
    };

    let mut ov_pos = 0usize;
    let mut deltas = Vec::with_capacity(count);
    for &b in &primary {
        if b < 255 {
            deltas.push(b as u64);
        } else {
            let extra =
                decode_u64(&ov_bytes, &mut ov_pos).map_err(|_| ResidualError::CorruptStream)?;
            let val = extra.checked_add(255).ok_or(ResidualError::CorruptStream)?;
            if val > max_val {
                return Err(ResidualError::CorruptStream);
            }
            deltas.push(val);
        }
    }
    if ov_pos != ov_bytes.len() {
        return Err(ResidualError::CorruptStream);
    }
    Ok(deltas)
}

// ==================== TEMPORAL DELTA-1 / DELTA-2 CODEC (`0x05`) ====================

fn forward_delta(residuals: &[i64], elem_width: u8, order: u8) -> Vec<i64> {
    let mut cur = residuals.to_vec();
    for _ in 0..order {
        if cur.len() <= 1 {
            break;
        }
        let mut next = Vec::with_capacity(cur.len());
        next.push(cur[0]);
        for i in 1..cur.len() {
            next.push(wrap_signed(cur[i].wrapping_sub(cur[i - 1]), elem_width));
        }
        cur = next;
    }
    cur
}

fn inverse_delta(innov: &[i64], elem_width: u8, order: u8) -> Vec<i64> {
    let mut cur = innov.to_vec();
    for _ in 0..order {
        if cur.len() <= 1 {
            break;
        }
        for i in 1..cur.len() {
            cur[i] = wrap_signed(cur[i - 1].wrapping_add(cur[i]), elem_width);
        }
    }
    cur
}

fn encode_delta_zigzag_rans(residuals: &[i64], elem_width: u8, order: u8) -> Vec<u8> {
    let diff = forward_delta(residuals, elem_width, order);
    let zz = signed_to_zigzag(&diff, elem_width);
    let inner = encode_split_escape_rans(&zz, elem_width);
    let mut out = Vec::with_capacity(1 + inner.len());
    out.push(order);
    out.extend_from_slice(&inner);
    out
}

fn decode_delta_zigzag_rans(
    payload: &[u8],
    count: usize,
    elem_width: u8,
) -> Result<Vec<i64>, ResidualError> {
    let &order = payload.first().ok_or(ResidualError::CorruptStream)?;
    if order != 1 && order != 2 {
        return Err(ResidualError::CorruptStream);
    }
    let zz = decode_split_escape_rans(&payload[1..], count, elem_width)?;
    let innov = zigzag_to_signed(&zz, elem_width)?;
    Ok(inverse_delta(&innov, elem_width, order))
}

// ==================== PURE-INTEGER Q12 LPC-AR(p) CODEC (`0x06`) ====================

/// Fit quantized Q12 AR(p) coefficients via stabilized Levinson-Durbin (encoder-side only).
fn fit_lpc_q12(residuals: &[i64], order: usize) -> Option<Vec<i16>> {
    let n = residuals.len().min(16_384);
    if n <= order + 8 || order == 0 || order > 8 {
        return None;
    }
    let mut r = vec![0.0f64; order + 1];
    for lag in 0..=order {
        let mut s = 0.0f64;
        for i in lag..n {
            s += (residuals[i] as f64) * (residuals[i - lag] as f64);
        }
        r[lag] = s;
    }
    if r[0] <= 1e-6 {
        return None;
    }
    // Slight ridge stabilization guarantees positive-definite Toeplitz system.
    r[0] *= 1.00001;

    let mut a = vec![0.0f64; order + 1];
    let mut e = r[0];
    for k in 1..=order {
        let mut acc = r[k];
        for j in 1..k {
            acc -= a[j] * r[k - j];
        }
        if e.abs() < 1e-12 {
            break;
        }
        let mut ki = acc / e;
        ki = ki.clamp(-0.99, 0.99);
        let mut a_new = a.clone();
        a_new[k] = ki;
        for j in 1..k {
            a_new[j] = a[j] - ki * a[k - j];
        }
        a = a_new;
        e *= 1.0 - ki * ki;
        if e <= 1e-12 {
            break;
        }
    }

    let mut q = Vec::with_capacity(order);
    for j in 1..=order {
        let val = a[j] * 4096.0;
        if !val.is_finite() {
            return None;
        }
        let rounded = if val >= 0.0 {
            (val + 0.5) as i64
        } else {
            (val - 0.5) as i64
        };
        q.push(rounded.clamp(i16::MIN as i64, i16::MAX as i64) as i16);
    }
    Some(q)
}

/// Fit DC-invariant Q12 AR(order) coefficients by running Levinson-Durbin on first differences
/// `d[i] = x[i] - x[i-1]` (order - 1) and folding `(1 - B)` so `sum(q_k) == 4096` identically.
/// Handles huge DC offsets (e.g. barometric pressure, sortable IEEE-754 floats) with zero leakage!
fn fit_diff_lpc_q12(residuals: &[i64], order: usize) -> Option<Vec<i16>> {
    if order < 2 || order > 8 || residuals.len() <= order + 8 {
        return None;
    }
    let n = residuals.len().min(16_384);
    let mut diffs = Vec::with_capacity(n - 1);
    for i in 1..n {
        diffs.push(residuals[i].wrapping_sub(residuals[i - 1]));
    }
    let qb = fit_lpc_q12(&diffs, order - 1)?;
    let mut q = Vec::with_capacity(order);
    let q0 = 4096i32 + qb[0] as i32;
    if q0 < i16::MIN as i32 || q0 > i16::MAX as i32 {
        return None;
    }
    q.push(q0 as i16);
    for k in 1..(order - 1) {
        let qk = qb[k] as i32 - qb[k - 1] as i32;
        if qk < i16::MIN as i32 || qk > i16::MAX as i32 {
            return None;
        }
        q.push(qk as i16);
    }
    let qlast = -(qb[order - 2] as i32);
    if qlast < i16::MIN as i32 || qlast > i16::MAX as i32 {
        return None;
    }
    q.push(qlast as i16);
    Some(q)
}

fn forward_lpc_q12(residuals: &[i64], elem_width: u8, coeffs: &[i16]) -> Vec<i64> {
    let p = coeffs.len();
    let mut innov = Vec::with_capacity(residuals.len());
    for t in 0..residuals.len() {
        let pred_r = if t == 0 {
            0i64
        } else if t < p {
            residuals[t - 1]
        } else {
            let mut acc: i128 = 2048;
            for k in 0..p {
                acc += (coeffs[k] as i128) * (residuals[t - 1 - k] as i128);
            }
            wrap_signed((acc >> 12) as i64, elem_width)
        };
        innov.push(wrap_signed(residuals[t].wrapping_sub(pred_r), elem_width));
    }
    innov
}

fn inverse_lpc_q12(innov: &[i64], elem_width: u8, coeffs: &[i16]) -> Vec<i64> {
    let p = coeffs.len();
    let mut res = Vec::with_capacity(innov.len());
    for t in 0..innov.len() {
        let pred_r = if t == 0 {
            0i64
        } else if t < p {
            res[t - 1]
        } else {
            let mut acc: i128 = 2048;
            for k in 0..p {
                acc += (coeffs[k] as i128) * (res[t - 1 - k] as i128);
            }
            wrap_signed((acc >> 12) as i64, elem_width)
        };
        res.push(wrap_signed(pred_r.wrapping_add(innov[t]), elem_width));
    }
    res
}

fn encode_lpc_with_coeffs(
    residuals: &[i64],
    elem_width: u8,
    coeffs: &[i16],
) -> Vec<u8> {
    let innov = forward_lpc_q12(residuals, elem_width, coeffs);
    let zz = signed_to_zigzag(&innov, elem_width);
    let inner = encode_split_escape_rans(&zz, elem_width);
    let mut out = Vec::with_capacity(2 + coeffs.len() * 2 + inner.len());
    out.push(coeffs.len() as u8);
    out.push(12u8); // shift = 12 (Q12)
    for &c in coeffs {
        out.extend_from_slice(&c.to_le_bytes());
    }
    out.extend_from_slice(&inner);
    out
}

fn encode_lpc_ar_zigzag_rans(
    residuals: &[i64],
    elem_width: u8,
    order: usize,
) -> Option<Vec<u8>> {
    let mut best: Option<Vec<u8>> = None;
    if let Some(coeffs) = fit_lpc_q12(residuals, order) {
        best = Some(encode_lpc_with_coeffs(residuals, elem_width, &coeffs));
    }
    if let Some(d_coeffs) = fit_diff_lpc_q12(residuals, order) {
        let cand = encode_lpc_with_coeffs(residuals, elem_width, &d_coeffs);
        if best.as_ref().map_or(true, |b| cand.len() < b.len()) {
            best = Some(cand);
        }
    }
    best
}

fn decode_lpc_ar_zigzag_rans(
    payload: &[u8],
    count: usize,
    elem_width: u8,
) -> Result<Vec<i64>, ResidualError> {
    let hdr = payload.get(0..2).ok_or(ResidualError::CorruptStream)?;
    let order = hdr[0] as usize;
    let shift = hdr[1];
    if order == 0 || order > 8 || shift != 12 {
        return Err(ResidualError::CorruptStream);
    }
    let coeffs_end = 2 + order * 2;
    let coeff_bytes = payload
        .get(2..coeffs_end)
        .ok_or(ResidualError::CorruptStream)?;
    let mut coeffs = Vec::with_capacity(order);
    for k in 0..order {
        coeffs.push(i16::from_le_bytes([
            coeff_bytes[k * 2],
            coeff_bytes[k * 2 + 1],
        ]));
    }
    let zz = decode_split_escape_rans(&payload[coeffs_end..], count, elem_width)?;
    let innov = zigzag_to_signed(&zz, elem_width)?;
    Ok(inverse_lpc_q12(&innov, elem_width, &coeffs))
}

// ==================== OPTIONAL ADR-004 MOD_DELTA_ZSTD (`0x07`) ====================

#[cfg(feature = "zstd-codec")]
fn pack_signed_le(vals: &[i64], elem_width: u8, shuffle: bool) -> Vec<u8> {
    let w = elem_width as usize;
    let n = vals.len();
    let mut out = vec![0u8; n * w];
    if !shuffle || w == 1 {
        for (i, &v) in vals.iter().enumerate() {
            let b = v.to_le_bytes();
            out[i * w..i * w + w].copy_from_slice(&b[..w]);
        }
    } else {
        for (i, &v) in vals.iter().enumerate() {
            let b = v.to_le_bytes();
            for plane in 0..w {
                out[plane * n + i] = b[plane];
            }
        }
    }
    out
}

#[cfg(feature = "zstd-decode")]
fn unpack_signed_le(bytes: &[u8], count: usize, elem_width: u8, shuffle: bool) -> Result<Vec<i64>, ResidualError> {
    let w = elem_width as usize;
    if bytes.len() != count.saturating_mul(w) {
        return Err(ResidualError::CorruptStream);
    }
    let mut out = Vec::with_capacity(count);
    for i in 0..count {
        let mut buf = [0u8; 8];
        if !shuffle || w == 1 {
            buf[..w].copy_from_slice(&bytes[i * w..i * w + w]);
        } else {
            for plane in 0..w {
                buf[plane] = bytes[plane * count + i];
            }
        }
        let v = match elem_width {
            1 => (buf[0] as i8) as i64,
            2 => i16::from_le_bytes([buf[0], buf[1]]) as i64,
            4 => i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as i64,
            8 => i64::from_le_bytes(buf),
            other => return Err(ResidualError::InvalidElemWidth(other)),
        };
        out.push(v);
    }
    Ok(out)
}

#[cfg(feature = "zstd-codec")]
fn encode_mod_delta_zstd(residuals: &[i64], elem_width: u8, level: i32) -> Option<Vec<u8>> {
    // Race 5 pre-filters: 0=raw, 1=byte-shuffle, 2=delta1+shuffle, 3=delta2+shuffle, 4=lpc4+shuffle
    let mut best: Option<Vec<u8>> = None;
    let mut try_cand = |hdr: &[u8], raw_bytes: &[u8]| {
        if let Ok(comp) = zstd_compress_level(raw_bytes, level) {
            let total = hdr.len() + comp.len();
            if best.as_ref().map_or(true, |b| total < b.len()) {
                let mut v = Vec::with_capacity(total);
                v.extend_from_slice(hdr);
                v.extend_from_slice(&comp);
                best = Some(v);
            }
        }
    };

    try_cand(&[0u8], &pack_signed_le(residuals, elem_width, false));
    if elem_width > 1 {
        try_cand(&[1u8], &pack_signed_le(residuals, elem_width, true));
    }
    if residuals.len() >= 8 {
        let d1 = forward_delta(residuals, elem_width, 1);
        try_cand(&[2u8], &pack_signed_le(&d1, elem_width, elem_width > 1));
        let d2 = forward_delta(residuals, elem_width, 2);
        try_cand(&[3u8], &pack_signed_le(&d2, elem_width, elem_width > 1));
    }
    if residuals.len() >= 32 {
        for coeffs_opt in [fit_lpc_q12(residuals, 4), fit_diff_lpc_q12(residuals, 4)] {
            if let Some(coeffs) = coeffs_opt {
                let innov = forward_lpc_q12(residuals, elem_width, &coeffs);
                let mut hdr = Vec::with_capacity(10);
                hdr.push(4u8);
                hdr.push(coeffs.len() as u8);
                for &c in &coeffs {
                    hdr.extend_from_slice(&c.to_le_bytes());
                }
                try_cand(&hdr, &pack_signed_le(&innov, elem_width, elem_width > 1));
            }
        }
    }
    best
}

#[cfg(feature = "zstd-decode")]
fn decode_mod_delta_zstd(
    payload: &[u8],
    count: usize,
    elem_width: u8,
) -> Result<Vec<i64>, ResidualError> {
    let &filter = payload.first().ok_or(ResidualError::CorruptStream)?;
    let expected_raw_len = count
        .checked_mul(elem_width as usize)
        .ok_or(ResidualError::CorruptStream)?;
    let shuffle = elem_width > 1;
    match filter {
        0 => {
            let raw = zstd_decompress_bounded(&payload[1..], expected_raw_len)?;
            unpack_signed_le(&raw, count, elem_width, false)
        }
        1 => {
            let raw = zstd_decompress_bounded(&payload[1..], expected_raw_len)?;
            unpack_signed_le(&raw, count, elem_width, shuffle)
        }
        2 => {
            let raw = zstd_decompress_bounded(&payload[1..], expected_raw_len)?;
            let innov = unpack_signed_le(&raw, count, elem_width, shuffle)?;
            Ok(inverse_delta(&innov, elem_width, 1))
        }
        3 => {
            let raw = zstd_decompress_bounded(&payload[1..], expected_raw_len)?;
            let innov = unpack_signed_le(&raw, count, elem_width, shuffle)?;
            Ok(inverse_delta(&innov, elem_width, 2))
        }
        4 => {
            let &order_u8 = payload.get(1).ok_or(ResidualError::CorruptStream)?;
            let order = order_u8 as usize;
            if order == 0 || order > 8 {
                return Err(ResidualError::CorruptStream);
            }
            let end = 2 + order * 2;
            let cb = payload.get(2..end).ok_or(ResidualError::CorruptStream)?;
            let mut coeffs = Vec::with_capacity(order);
            for k in 0..order {
                coeffs.push(i16::from_le_bytes([cb[k * 2], cb[k * 2 + 1]]));
            }
            let raw = zstd_decompress_bounded(&payload[end..], expected_raw_len)?;
            let innov = unpack_signed_le(&raw, count, elem_width, shuffle)?;
            Ok(inverse_lpc_q12(&innov, elem_width, &coeffs))
        }
        _ => Err(ResidualError::CorruptStream),
    }
}

// ==================== BYTE-ALIGNED rANS (v1 STANDARD + v2 COMPACT) ====================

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

fn rans_encode_core(data: &[u8], freqs: &[u16; 256], cum: &[u16; 256], out: &mut Vec<u8>) {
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
}

fn rans_decode_core(
    payload: &[u8],
    mut pos: usize,
    out_len: usize,
    freqs: &[u16; 256],
) -> Result<Vec<u8>, ResidualError> {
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

    let state_end = pos.checked_add(4).ok_or(ResidualError::CorruptStream)?;
    let sb = payload
        .get(pos..state_end)
        .ok_or(ResidualError::CorruptStream)?;
    let mut state = u32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
    pos = state_end;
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
            let &b = payload.get(pos).ok_or(ResidualError::CorruptStream)?;
            state = (state << 8) | (b as u32);
            pos += 1;
        }
    }

    if state != RANS_L || pos != payload.len() {
        return Err(ResidualError::CorruptStream);
    }
    Ok(out)
}

/// Compact byte-aligned rANS encoder (v1 format — `#![no_std]`).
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
    rans_encode_core(data, &freqs, &cum, &mut out);
    out
}

/// Compact byte-aligned rANS decoder (v1 format — `#![no_std]`) with hard `max_out_bytes` cap.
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

    let active_end = pos.checked_add(2).ok_or(ResidualError::CorruptStream)?;
    let active_bytes = payload
        .get(pos..active_end)
        .ok_or(ResidualError::CorruptStream)?;
    let active = u16::from_le_bytes([active_bytes[0], active_bytes[1]]) as usize;
    pos = active_end;
    let table_end = active
        .checked_mul(3)
        .and_then(|n| n.checked_add(4))
        .and_then(|n| pos.checked_add(n))
        .ok_or(ResidualError::InvalidFrequencyTable)?;
    if active == 0 || active > 256 || table_end > payload.len() {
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

    rans_decode_core(payload, pos, out_len, &freqs)
}

/// v2 Compact-Header rANS encoder (uses varint frequencies & 1-byte `active - 1`, saving 30–50% table bytes).
pub fn rans_encode_compact(data: &[u8]) -> Vec<u8> {
    let mut out = Vec::new();
    encode_u64(data.len() as u64, &mut out);
    if data.is_empty() {
        return out;
    }
    let (freqs, cum, active) = build_scaled_freqs(data);
    out.push((active - 1) as u8);
    let mut prev_s: i32 = -1;
    for s in 0..256 {
        if freqs[s] > 0 {
            let gap = (s as i32 - prev_s - 1) as u8;
            out.push(gap);
            encode_u64((freqs[s] - 1) as u64, &mut out);
            prev_s = s as i32;
        }
    }
    rans_encode_core(data, &freqs, &cum, &mut out);
    out
}

/// v2 Compact-Header rANS decoder with checked arithmetic and hard `max_out_bytes` cap.
pub fn rans_decode_compact(payload: &[u8], max_out_bytes: usize) -> Result<Vec<u8>, ResidualError> {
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

    let &active_m1 = payload.get(pos).ok_or(ResidualError::InvalidFrequencyTable)?;
    pos += 1;
    let active = (active_m1 as usize) + 1;

    let mut freqs = [0u16; 256];
    let mut sum: u32 = 0;
    let mut prev_s: i32 = -1;
    for _ in 0..active {
        let &gap = payload.get(pos).ok_or(ResidualError::InvalidFrequencyTable)?;
        pos += 1;
        let sym = prev_s + 1 + (gap as i32);
        if sym >= 256 {
            return Err(ResidualError::InvalidFrequencyTable);
        }
        let fm1 = decode_u64(payload, &mut pos).map_err(|_| ResidualError::InvalidFrequencyTable)?;
        if fm1 >= RANS_SCALE as u64 {
            return Err(ResidualError::InvalidFrequencyTable);
        }
        let f = (fm1 as u16) + 1;
        freqs[sym as usize] = f;
        sum += f as u32;
        prev_s = sym;
    }
    if sum != RANS_SCALE {
        return Err(ResidualError::InvalidFrequencyTable);
    }

    rans_decode_core(payload, pos, out_len, &freqs)
}
