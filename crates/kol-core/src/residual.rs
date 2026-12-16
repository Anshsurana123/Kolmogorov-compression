//! Deterministic `#![no_std]` residual codecs and automatic MDL codec racer (v1, v2, v3 `KolVM-CL`).
//!
//! Supported codecs (`elem_width` in `{1, 2, 4, 8}`):
//! - `0x00` `EXACT_ZERO`: 0 residual bytes when prediction matches target bit-for-bit.
//! - `0x01` `SPARSE_RLE_PATCH`: `(zero_run, zigzag_delta)` varint pairs for sparse exceptions.
//! - `0x02` `MOD_ZIGZAG_RANS`: modular ZigZag deltas (+ LEB128 for multi-byte elements) + byte-aligned rANS (v1 compatible).
//! - `0x03` `RAW_MOD_DELTA`: uncompressed raw modular deltas (worst-case tiny-channel fallback).
//! - `0x04` `SPLIT_ESCAPE_RANS` (v2 `#![no_std]`): separates small ZigZag symbols `< 255` from rare overflow exceptions + compact rANS tables.
//! - (`0x05` `DELTA_ZIGZAG_RANS` & `0x06` `LPC_AR_ZIGZAG_RANS` DELETED in v0.5: replaced by 15-55 B `KolVM-CL` programs!)
//! - `0x07` `MOD_DELTA_ZSTD` (v2+, feature `zstd-decode`/`zstd-codec`): Pre-filtered residual compressed with Zstandard.
//! - `0x08` `CL_ADAPTIVE_RICE_RANS` (v3 `#![no_std]`): Zero-header 2-table 16-symbol Adaptive Heteroscedastic Rice-rANS + optional exception overlay.
//! - `0x09` `CL_MULTI_CTX_RANS` (v3 `#![no_std]`): 1..=16 context Split-Escape rANS + optional exception overlay.
//! - `0x0A` `CL_RANGE_DIST` (v3 `#![no_std]`): 32-bit carry-buffered range coder for closed-loop `STEP_DIST` probability distributions.

use alloc::boxed::Box;
#[cfg(feature = "zstd-codec")]
use alloc::vec;
use alloc::vec::Vec;

use crate::varint::{
    decode_u64, encode_u64, zigzag_decode_i16, zigzag_decode_i32, zigzag_decode_i64,
    zigzag_decode_i8, zigzag_encode_i16, zigzag_encode_i32, zigzag_encode_i64, zigzag_encode_i8,
};
use crate::vm::{StepHost, VmError};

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
    ModDeltaZstd = 0x07,
    ClAdaptiveRiceRans = 0x08,
    ClMultiCtxRans = 0x09,
    ClRangeDist = 0x0A,
    VecRans8 = 0x0B,
    VecBitpack = 0x0C,
    ClBbAns = 0x0D,
}

impl ResidualCodec {
    pub fn from_u8(v: u8) -> Result<Self, ResidualError> {
        match v {
            0x00 => Ok(Self::ExactZero),
            0x01 => Ok(Self::SparseRlePatch),
            0x02 => Ok(Self::ModZigZagRans),
            0x03 => Ok(Self::RawModDelta),
            0x04 => Ok(Self::SplitEscapeRans),
            0x07 => Ok(Self::ModDeltaZstd),
            0x08 => Ok(Self::ClAdaptiveRiceRans),
            0x09 => Ok(Self::ClMultiCtxRans),
            0x0A => Ok(Self::ClRangeDist),
            0x0B => Ok(Self::VecRans8),
            0x0C => Ok(Self::VecBitpack),
            0x0D => Ok(Self::ClBbAns),
            _ => Err(ResidualError::UnsupportedCodec(v)),
        }
    }

    pub fn is_closed_loop(self) -> bool {
        matches!(
            self,
            Self::ClAdaptiveRiceRans | Self::ClMultiCtxRans | Self::ClRangeDist
        )
    }

    pub fn is_bbans(self) -> bool {
        matches!(self, Self::ClBbAns)
    }

    pub fn is_kolvec(self) -> bool {
        matches!(self, Self::VecRans8 | Self::VecBitpack)
    }

    pub fn name(self) -> &'static str {
        match self {
            Self::ExactZero => "EXACT_ZERO",
            Self::SparseRlePatch => "SPARSE_RLE_PATCH",
            Self::ModZigZagRans => "MOD_ZIGZAG_RANS",
            Self::RawModDelta => "RAW_MOD_DELTA",
            Self::SplitEscapeRans => "SPLIT_ESCAPE_RANS",
            Self::ModDeltaZstd => "MOD_DELTA_ZSTD",
            Self::ClAdaptiveRiceRans => "CL_ADAPTIVE_RICE_RANS",
            Self::ClMultiCtxRans => "CL_MULTI_CTX_RANS",
            Self::ClRangeDist => "CL_RANGE_DIST",
            Self::VecRans8 => "VEC_RANS8",
            Self::VecBitpack => "VEC_BITPACK",
            Self::ClBbAns => "CL_BB_ANS",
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

/// Apply one signed modular residual `r` directly in-place onto `pred` at element index `idx`.
#[inline(never)]
fn add_signed_at(pred: &mut [u8], idx: usize, r: i64, elem_width: u8) {
    let w = elem_width as usize;
    let off = idx * w;
    if let Some(slot) = pred.get_mut(off..off + w) {
        let mut buf = [0u8; 8];
        buf[..w].copy_from_slice(slot);
        let sum = i64::from_le_bytes(buf).wrapping_add(r).to_le_bytes();
        slot.copy_from_slice(&sum[..w]);
    }
}

fn signed_to_zigzag(residuals: &[i64], elem_width: u8) -> Vec<u64> {
    residuals
        .iter()
        .map(|&r| zigzag_signed_for_width(r, elem_width))
        .collect()
}

/// Bounded pure-Rust `#![no_std]` Zstandard decompression (`ruzstd`, zero `unsafe`).
/// Returns `(decoded_bytes, trailing_input_bytes)` so callers can reject trailing-byte smuggling (`BUG-NEW-SEC-04`).
#[cfg(feature = "zstd-decode")]
pub fn zstd_decompress_bounded_exact(
    payload: &[u8],
    max_out_bytes: usize,
) -> Result<(Vec<u8>, usize), ResidualError> {
    use ruzstd::decoding::StreamingDecoder;
    use ruzstd::io::Read;

    let max_window = (max_out_bytes as u64)
        .checked_next_power_of_two()
        .unwrap_or(32 * 1024 * 1024)
        .clamp(128 * 1024, 32 * 1024 * 1024);
    let mut dec = StreamingDecoder::new_with_max_window_size(payload, max_window)
        .map_err(|_| ResidualError::CorruptStream)?;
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
    if !dec.decoder.is_finished() {
        return Err(ResidualError::CorruptStream);
    }
    let trailing = dec.into_inner().len();
    Ok((out, trailing))
}

/// Bounded pure-Rust `#![no_std]` Zstandard decompression rejecting any trailing bytes.
#[cfg(feature = "zstd-decode")]
pub fn zstd_decompress_bounded(
    payload: &[u8],
    max_out_bytes: usize,
) -> Result<Vec<u8>, ResidualError> {
    let (out, trailing) = zstd_decompress_bounded_exact(payload, max_out_bytes)?;
    if trailing != 0 {
        return Err(ResidualError::CorruptStream);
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

        // Hardcoded DELTA_ZIGZAG_RANS (0x05) and LPC_AR_ZIGZAG_RANS (0x06) deleted in v0.5:
        // temporal differencing & AR(p) prediction now execute inside closed-loop KolVM-CL programs!

        // 2. Optional ADR-004 MOD_DELTA_ZSTD (`$C_full$`).
        #[cfg(feature = "zstd-codec")]
        if opts.allow_zstd && !target.is_empty() {
            if let Some(z_bytes) = encode_mod_delta_zstd(&residuals, elem_width, zstd_level) {
                consider(ResidualCodec::ModDeltaZstd, z_bytes);
            }
        }
    }

    Ok((best_codec, best_bytes))
}

/// Apply an encoded open-loop residual payload onto `pred` strictly in-place with O(1) extra RAM.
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
            decode_apply_sparse_rle(pred, payload, count, elem_width)
        }
        ResidualCodec::ModZigZagRans => {
            decode_apply_mod_zigzag_rans(pred, payload, count, elem_width)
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
            decode_apply_split_escape_rans(pred, payload, count, elem_width)
        }
        ResidualCodec::ModDeltaZstd => {
            #[cfg(feature = "zstd-decode")]
            {
                decode_apply_mod_delta_zstd(pred, payload, count, elem_width)
            }
            #[cfg(not(feature = "zstd-decode"))]
            {
                let _ = (payload, count);
                Err(ResidualError::UnsupportedCodec(
                    ResidualCodec::ModDeltaZstd as u8,
                ))
            }
        }
        ResidualCodec::ClAdaptiveRiceRans
        | ResidualCodec::ClMultiCtxRans
        | ResidualCodec::ClRangeDist
        | ResidualCodec::VecRans8
        | ResidualCodec::VecBitpack
        | ResidualCodec::ClBbAns => Err(ResidualError::UnsupportedCodec(codec as u8)),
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

fn decode_apply_sparse_rle(
    pred: &mut [u8],
    payload: &[u8],
    count: usize,
    elem_width: u8,
) -> Result<(), ResidualError> {
    let max_val = max_u64_for_width(elem_width);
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
        let r = unzigzag_signed_for_width(val, elem_width)?;
        add_signed_at(pred, idx, r, elem_width);
        idx += 1;
    }
    Ok(())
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

fn decode_apply_mod_zigzag_rans(
    pred: &mut [u8],
    payload: &[u8],
    count: usize,
    elem_width: u8,
) -> Result<(), ResidualError> {
    let max_per_elem = match elem_width {
        1 => 1,
        2 => 3,
        4 => 5,
        _ => 10,
    };
    let max_val = max_u64_for_width(elem_width);
    let max_raw_bytes = count.saturating_mul(max_per_elem);
    let mut dec = RansDecoder::new_v1(payload, max_raw_bytes)?;
    if elem_width == 1 {
        if dec.remaining() != count {
            return Err(ResidualError::CorruptStream);
        }
        for i in 0..count {
            let b = dec.next_byte()?;
            let r = zigzag_decode_i8(b) as i64;
            add_signed_at(pred, i, r, 1);
        }
        return dec.finish();
    }
    for i in 0..count {
        let v = dec.decode_varint_u64()?;
        if v > max_val {
            return Err(ResidualError::CorruptStream);
        }
        let r = unzigzag_signed_for_width(v, elem_width)?;
        add_signed_at(pred, i, r, elem_width);
    }
    dec.finish()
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

enum SplitOverflow<'a> {
    None,
    Raw { data: &'a [u8], pos: usize },
    Compact(RansDecoder<'a>),
}

impl<'a> SplitOverflow<'a> {
    fn next_u64(&mut self) -> Result<u64, ResidualError> {
        match self {
            Self::None => Err(ResidualError::CorruptStream),
            Self::Raw { data, pos } => decode_u64(data, pos).map_err(|_| ResidualError::CorruptStream),
            Self::Compact(dec) => dec.decode_varint_u64(),
        }
    }

    fn finish(self) -> Result<(), ResidualError> {
        match self {
            Self::None => Ok(()),
            Self::Raw { data, pos } => {
                if pos == data.len() {
                    Ok(())
                } else {
                    Err(ResidualError::CorruptStream)
                }
            }
            Self::Compact(dec) => dec.finish(),
        }
    }
}

struct SplitEscapeStream<'a> {
    elem_width: u8,
    max_val: u64,
    primary: RansDecoder<'a>,
    ov: SplitOverflow<'a>,
}

impl<'a> SplitEscapeStream<'a> {
    fn new(payload: &'a [u8], count: usize, elem_width: u8) -> Result<Self, ResidualError> {
        let max_val = max_u64_for_width(elem_width);
        if elem_width == 1 {
            let primary = RansDecoder::new_compact(payload, count)?;
            if primary.remaining() != count {
                return Err(ResidualError::CorruptStream);
            }
            return Ok(Self {
                elem_width,
                max_val,
                primary,
                ov: SplitOverflow::None,
            });
        }
        let mut pos = 0usize;
        let prim_len_u64 = decode_u64(payload, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
        let prim_len = usize::try_from(prim_len_u64).map_err(|_| ResidualError::CorruptStream)?;
        let prim_end = pos.checked_add(prim_len).ok_or(ResidualError::CorruptStream)?;
        let prim_slice = payload
            .get(pos..prim_end)
            .ok_or(ResidualError::CorruptStream)?;
        pos = prim_end;

        let primary = RansDecoder::new_compact(prim_slice, count)?;
        if primary.remaining() != count {
            return Err(ResidualError::CorruptStream);
        }

        let &ov_mode = payload.get(pos).ok_or(ResidualError::CorruptStream)?;
        pos += 1;
        let ov_payload = &payload[pos..];
        let max_ov_bytes = count.saturating_mul(10);
        let ov = match ov_mode {
            0 => {
                if !ov_payload.is_empty() {
                    return Err(ResidualError::CorruptStream);
                }
                SplitOverflow::None
            }
            1 => {
                if ov_payload.len() > max_ov_bytes {
                    return Err(ResidualError::CorruptStream);
                }
                SplitOverflow::Raw {
                    data: ov_payload,
                    pos: 0,
                }
            }
            2 => SplitOverflow::Compact(RansDecoder::new_compact(ov_payload, max_ov_bytes)?),
            _ => return Err(ResidualError::CorruptStream),
        };

        Ok(Self {
            elem_width,
            max_val,
            primary,
            ov,
        })
    }

    #[inline]
    fn next_signed(&mut self) -> Result<i64, ResidualError> {
        let b = self.primary.next_byte()?;
        if self.elem_width == 1 {
            return Ok(zigzag_decode_i8(b) as i64);
        }
        let u = if b < 255 {
            b as u64
        } else {
            let extra = self.ov.next_u64()?;
            let val = extra.checked_add(255).ok_or(ResidualError::CorruptStream)?;
            if val > self.max_val {
                return Err(ResidualError::CorruptStream);
            }
            val
        };
        unzigzag_signed_for_width(u, self.elem_width)
    }

    fn finish(self) -> Result<(), ResidualError> {
        self.primary.finish()?;
        self.ov.finish()
    }
}

fn decode_apply_split_escape_rans(
    pred: &mut [u8],
    payload: &[u8],
    count: usize,
    elem_width: u8,
) -> Result<(), ResidualError> {
    let mut stream = SplitEscapeStream::new(payload, count, elem_width)?;
    for i in 0..count {
        let r = stream.next_signed()?;
        add_signed_at(pred, i, r, elem_width);
    }
    stream.finish()
}

// ==================== ZSTD-CODEC ONLY PRE-FILTER HELPERS (DELETED FROM MINIMAL CORE) ====================

#[cfg(feature = "zstd-codec")]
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

#[cfg(feature = "zstd-codec")]
fn fit_lpc_q12(residuals: &[i64], order: usize) -> Option<Vec<i16>> {
    let total = residuals.len();
    if total <= order + 8 || order == 0 || order > 8 {
        return None;
    }
    let mut r = vec![0.0f64; order + 1];
    if total <= 65_536 {
        for lag in 0..=order {
            let mut s = 0.0f64;
            for i in lag..total {
                s += (residuals[i] as f64) * (residuals[i - lag] as f64);
            }
            r[lag] = s;
        }
    } else {
        // 16 evenly spaced contiguous windows of 4,096 samples across the full file = 65,536 samples.
        let n_win = 16usize;
        let win_len = 4096usize;
        let span = total - win_len;
        for w in 0..n_win {
            let start = (w * span) / (n_win - 1);
            let slice = &residuals[start..start + win_len];
            for lag in 0..=order {
                let mut s = 0.0f64;
                for i in lag..win_len {
                    s += (slice[i] as f64) * (slice[i - lag] as f64);
                }
                r[lag] += s;
            }
        }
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
/// `d[i] = x[i] - x[i-1]` (order - 1) over strided full-file windows (up to 65,536 samples)
/// and folding `(1 - B)` so `sum(q_k) == 4096` identically.
#[cfg(feature = "zstd-codec")]
fn fit_diff_lpc_q12(residuals: &[i64], order: usize) -> Option<Vec<i16>> {
    let total = residuals.len();
    if order < 2 || order > 8 || total <= order + 8 {
        return None;
    }
    let sub_ord = order - 1;
    let mut r = vec![0.0f64; sub_ord + 1];
    if total <= 65_536 {
        let mut diffs = Vec::with_capacity(total - 1);
        for i in 1..total {
            diffs.push(residuals[i].wrapping_sub(residuals[i - 1]));
        }
        let qb = fit_lpc_q12(&diffs, sub_ord)?;
        return fold_diff_lpc_coeffs(&qb, order);
    } else {
        let n_win = 16usize;
        let win_len = 4096usize;
        let span = total - win_len;
        let mut diffs = vec![0i64; win_len - 1];
        for w in 0..n_win {
            let start = (w * span) / (n_win - 1);
            let slice = &residuals[start..start + win_len];
            for i in 1..win_len {
                diffs[i - 1] = slice[i].wrapping_sub(slice[i - 1]);
            }
            for lag in 0..=sub_ord {
                let mut s = 0.0f64;
                for i in lag..diffs.len() {
                    s += (diffs[i] as f64) * (diffs[i - lag] as f64);
                }
                r[lag] += s;
            }
        }
    }
    if r[0] <= 1e-6 {
        return None;
    }
    r[0] *= 1.00001;
    let mut a = vec![0.0f64; sub_ord + 1];
    let mut e = r[0];
    for k in 1..=sub_ord {
        let mut acc = r[k];
        for j in 1..k {
            acc -= a[j] * r[k - j];
        }
        if e.abs() < 1e-12 {
            break;
        }
        let ki = (acc / e).clamp(-0.99, 0.99);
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
    let mut qb = Vec::with_capacity(sub_ord);
    for j in 1..=sub_ord {
        let val = a[j] * 4096.0;
        if !val.is_finite() {
            return None;
        }
        let rounded = if val >= 0.0 {
            (val + 0.5) as i64
        } else {
            (val - 0.5) as i64
        };
        qb.push(rounded.clamp(i16::MIN as i64, i16::MAX as i64) as i16);
    }
    fold_diff_lpc_coeffs(&qb, order)
}

#[cfg(feature = "zstd-codec")]
fn fold_diff_lpc_coeffs(qb: &[i16], order: usize) -> Option<Vec<i16>> {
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

#[cfg(feature = "zstd-codec")]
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

// ==================== OPTIONAL ADR-004 MOD_DELTA_ZSTD (`0x07`) ====================

#[cfg(feature = "zstd-codec")]
fn pack_signed_le(vals: &[i64], elem_width: u8, shuffle: bool, zigzag: bool) -> Vec<u8> {
    let w = elem_width as usize;
    let n = vals.len();
    let mut out = vec![0u8; n * w];
    if !shuffle || w == 1 {
        for (i, &v) in vals.iter().enumerate() {
            let b = if zigzag {
                zigzag_signed_for_width(v, elem_width).to_le_bytes()
            } else {
                v.to_le_bytes()
            };
            out[i * w..i * w + w].copy_from_slice(&b[..w]);
        }
    } else {
        for (i, &v) in vals.iter().enumerate() {
            let b = if zigzag {
                zigzag_signed_for_width(v, elem_width).to_le_bytes()
            } else {
                v.to_le_bytes()
            };
            for plane in 0..w {
                out[plane * n + i] = b[plane];
            }
        }
    }
    out
}

#[cfg(feature = "zstd-decode")]
#[inline]
fn read_unpacked_elem(
    bytes: &[u8],
    idx: usize,
    count: usize,
    elem_width: u8,
    shuffle: bool,
    zigzag: bool,
) -> Result<i64, ResidualError> {
    let w = elem_width as usize;
    let mut buf = [0u8; 8];
    if !shuffle || w == 1 {
        buf[..w].copy_from_slice(&bytes[idx * w..idx * w + w]);
    } else {
        for plane in 0..w {
            buf[plane] = bytes[plane * count + idx];
        }
    }
    if zigzag {
        let u = match elem_width {
            1 => buf[0] as u64,
            2 => u16::from_le_bytes([buf[0], buf[1]]) as u64,
            4 => u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as u64,
            8 => u64::from_le_bytes(buf),
            other => return Err(ResidualError::InvalidElemWidth(other)),
        };
        unzigzag_signed_for_width(u, elem_width)
    } else {
        match elem_width {
            1 => Ok((buf[0] as i8) as i64),
            2 => Ok(i16::from_le_bytes([buf[0], buf[1]]) as i64),
            4 => Ok(i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]) as i64),
            8 => Ok(i64::from_le_bytes(buf)),
            other => Err(ResidualError::InvalidElemWidth(other)),
        }
    }
}

#[cfg(feature = "zstd-codec")]
fn encode_mod_delta_zstd(residuals: &[i64], elem_width: u8, level: i32) -> Option<Vec<u8>> {
    // Race 9 pre-filters:
    //   0=raw signed, 1=signed+shuffle, 2=delta1+signed+shuffle, 3=delta2+signed+shuffle, 4=lpc+signed+shuffle
    //   5=zigzag+shuffle, 6=delta1+zigzag+shuffle, 7=delta2+zigzag+shuffle, 8=lpc+zigzag+shuffle (PERF-BUG-01!)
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

    try_cand(&[0u8], &pack_signed_le(residuals, elem_width, false, false));
    if elem_width > 1 {
        try_cand(&[1u8], &pack_signed_le(residuals, elem_width, true, false));
        try_cand(&[5u8], &pack_signed_le(residuals, elem_width, true, true));
    }
    if residuals.len() >= 8 {
        let d1 = forward_delta(residuals, elem_width, 1);
        try_cand(&[2u8], &pack_signed_le(&d1, elem_width, elem_width > 1, false));
        try_cand(&[6u8], &pack_signed_le(&d1, elem_width, elem_width > 1, true));
        let d2 = forward_delta(residuals, elem_width, 2);
        try_cand(&[3u8], &pack_signed_le(&d2, elem_width, elem_width > 1, false));
        try_cand(&[7u8], &pack_signed_le(&d2, elem_width, elem_width > 1, true));
    }
    if residuals.len() >= 32 {
        for &ord in &[4usize, 8usize] {
            for coeffs_opt in [fit_lpc_q12(residuals, ord), fit_diff_lpc_q12(residuals, ord)] {
                if let Some(coeffs) = coeffs_opt {
                    let innov = forward_lpc_q12(residuals, elem_width, &coeffs);
                    let mut hdr_s = Vec::with_capacity(2 + coeffs.len() * 2);
                    hdr_s.push(4u8);
                    hdr_s.push(coeffs.len() as u8);
                    for &c in &coeffs {
                        hdr_s.extend_from_slice(&c.to_le_bytes());
                    }
                    try_cand(&hdr_s, &pack_signed_le(&innov, elem_width, elem_width > 1, false));
                    hdr_s[0] = 8u8;
                    try_cand(&hdr_s, &pack_signed_le(&innov, elem_width, elem_width > 1, true));
                }
            }
        }
    }
    best
}

#[cfg(feature = "zstd-decode")]
fn decode_apply_mod_delta_zstd(
    pred: &mut [u8],
    payload: &[u8],
    count: usize,
    elem_width: u8,
) -> Result<(), ResidualError> {
    let &filter = payload.first().ok_or(ResidualError::CorruptStream)?;
    let expected_raw_len = count
        .checked_mul(elem_width as usize)
        .ok_or(ResidualError::CorruptStream)?;
    let shuffle = elem_width > 1;
    let zigzag = matches!(filter, 5 | 6 | 7 | 8);
    match filter {
        0 | 1 | 5 => {
            let raw = zstd_decompress_bounded(&payload[1..], expected_raw_len)?;
            if raw.len() != expected_raw_len {
                return Err(ResidualError::CorruptStream);
            }
            let do_shuf = filter != 0 && shuffle;
            for i in 0..count {
                let r = read_unpacked_elem(&raw, i, count, elem_width, do_shuf, zigzag)?;
                add_signed_at(pred, i, r, elem_width);
            }
            Ok(())
        }
        2 | 3 | 6 | 7 => {
            let order: u8 = if matches!(filter, 2 | 6) { 1 } else { 2 };
            let raw = zstd_decompress_bounded(&payload[1..], expected_raw_len)?;
            if raw.len() != expected_raw_len {
                return Err(ResidualError::CorruptStream);
            }
            let mut prev1 = 0i64;
            let mut prev2 = 0i64;
            for i in 0..count {
                let innov = read_unpacked_elem(&raw, i, count, elem_width, shuffle, zigzag)?;
                let r = if i == 0 {
                    prev1 = innov;
                    prev2 = innov;
                    innov
                } else if order == 1 {
                    prev1 = wrap_signed(prev1.wrapping_add(innov), elem_width);
                    prev1
                } else {
                    prev2 = wrap_signed(prev2.wrapping_add(innov), elem_width);
                    prev1 = wrap_signed(prev1.wrapping_add(prev2), elem_width);
                    prev1
                };
                add_signed_at(pred, i, r, elem_width);
            }
            Ok(())
        }
        4 | 8 => {
            let &order_u8 = payload.get(1).ok_or(ResidualError::CorruptStream)?;
            let order = order_u8 as usize;
            if order == 0 || order > 8 {
                return Err(ResidualError::CorruptStream);
            }
            let end = 2 + order * 2;
            let cb = payload.get(2..end).ok_or(ResidualError::CorruptStream)?;
            let mut coeffs = [0i16; 8];
            for k in 0..order {
                coeffs[k] = i16::from_le_bytes([cb[k * 2], cb[k * 2 + 1]]);
            }
            let raw = zstd_decompress_bounded(&payload[end..], expected_raw_len)?;
            if raw.len() != expected_raw_len {
                return Err(ResidualError::CorruptStream);
            }
            let mut ring = [0i64; 8];
            for t in 0..count {
                let innov = read_unpacked_elem(&raw, t, count, elem_width, shuffle, zigzag)?;
                let pred_r = if t == 0 {
                    0i64
                } else if t < order {
                    ring[(t - 1) & 7]
                } else {
                    let mut acc: i128 = 2048;
                    for k in 0..order {
                        acc += (coeffs[k] as i128) * (ring[(t - 1 - k) & 7] as i128);
                    }
                    wrap_signed((acc >> 12) as i64, elem_width)
                };
                let r = wrap_signed(pred_r.wrapping_add(innov), elem_width);
                ring[t & 7] = r;
                add_signed_at(pred, t, r, elem_width);
            }
            Ok(())
        }
        _ => Err(ResidualError::CorruptStream),
    }
}

// ==================== BYTE-ALIGNED rANS (v1 STANDARD + v2 COMPACT) ====================

/// Normalize symbol counts into frequencies summing strictly to `RANS_SCALE` (4096),
/// with every present symbol guaranteed `freq >= 1`, using pure-integer `#![no_std]`
/// min-KL greedy scaling (`PERF-BUG-01`: Pade [1/1] exact `u128` cross-multiply).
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

    // Min-KL greedy decrement: pick s (freqs[s] >= 2) minimizing c_s * ln(f_s / (f_s - 1)) ~ 2*c_s / (2*f_s - 1).
    while sum > RANS_SCALE {
        let mut best_s: Option<usize> = None;
        let mut best_c: u128 = 0;
        let mut best_den: u128 = 1;
        for s in 0..256 {
            if freqs[s] >= 2 {
                let c = counts[s] as u128;
                let den = (2 * (freqs[s] as u128)) - 1;
                if best_s.is_none() || c * best_den < best_c * den {
                    best_s = Some(s);
                    best_c = c;
                    best_den = den;
                }
            }
        }
        if let Some(s) = best_s {
            freqs[s] -= 1;
            sum -= 1;
        } else {
            break;
        }
    }

    // Min-KL greedy increment: pick s (counts[s] > 0) maximizing c_s * ln((f_s + 1) / f_s) ~ 2*c_s / (2*f_s + 1).
    while sum < RANS_SCALE {
        let mut best_s: Option<usize> = None;
        let mut best_c: u128 = 0;
        let mut best_den: u128 = 1;
        for s in 0..256 {
            if counts[s] > 0 {
                let c = counts[s] as u128;
                let den = (2 * (freqs[s] as u128)) + 1;
                if best_s.is_none() || c * best_den > best_c * den {
                    best_s = Some(s);
                    best_c = c;
                    best_den = den;
                }
            }
        }
        if let Some(s) = best_s {
            freqs[s] += 1;
            sum += 1;
        } else {
            break;
        }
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

/// Shared compact gap+varint rANS frequency table encoder (used by v2/v3 rANS and v4 `VEC_RANS8`).
pub(crate) fn encode_rans_compact_table(freqs: &[u32; 256], out: &mut Vec<u8>) {
    let mut active = 0usize;
    for &f in freqs {
        if f > 0 {
            active += 1;
        }
    }
    out.push((active.saturating_sub(1)) as u8);
    let mut prev_s: i32 = -1;
    for s in 0..256 {
        let f = freqs[s];
        if f > 0 {
            out.push((s as i32 - prev_s - 1) as u8);
            encode_u64((f - 1) as u64, out);
            prev_s = s as i32;
        }
    }
}

/// Shared compact gap+varint rANS frequency table decoder (validates sum == 4096 & strict ascending symbols).
pub(crate) fn decode_rans_compact_table(
    payload: &[u8],
    pos: &mut usize,
) -> Result<[u16; 256], ResidualError> {
    let &active_m1 = payload.get(*pos).ok_or(ResidualError::InvalidFrequencyTable)?;
    *pos += 1;
    let active = (active_m1 as usize) + 1;

    let mut freqs = [0u16; 256];
    let mut sum: u32 = 0;
    let mut prev_s: i32 = -1;
    for _ in 0..active {
        let &gap = payload.get(*pos).ok_or(ResidualError::InvalidFrequencyTable)?;
        *pos += 1;
        let sym = prev_s + 1 + (gap as i32);
        if sym >= 256 {
            return Err(ResidualError::InvalidFrequencyTable);
        }
        let fm1 = decode_u64(payload, pos).map_err(|_| ResidualError::InvalidFrequencyTable)?;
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
    Ok(freqs)
}

/// Zero-amplification streaming byte-aligned rANS decoder (constant ~5 KiB state, 0 O(N) heap!).
struct RansDecoder<'a> {
    payload: &'a [u8],
    pos: usize,
    remaining: usize,
    state: u32,
    freqs: [u16; 256],
    cum: [u16; 256],
    slot_to_sym: Box<[u8; RANS_SCALE as usize]>,
}

impl<'a> RansDecoder<'a> {
    fn from_table(
        payload: &'a [u8],
        mut pos: usize,
        out_len: usize,
        freqs: [u16; 256],
    ) -> Result<Self, ResidualError> {
        let mut cum = [0u16; 256];
        let mut slot_to_sym = Box::new([0u8; RANS_SCALE as usize]);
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
        let state = if out_len == 0 {
            if pos != payload.len() {
                return Err(ResidualError::CorruptStream);
            }
            RANS_L
        } else {
            let state_end = pos.checked_add(4).ok_or(ResidualError::CorruptStream)?;
            let sb = payload
                .get(pos..state_end)
                .ok_or(ResidualError::CorruptStream)?;
            let st = u32::from_le_bytes([sb[0], sb[1], sb[2], sb[3]]);
            pos = state_end;
            if st < RANS_L {
                return Err(ResidualError::CorruptStream);
            }
            st
        };
        Ok(Self {
            payload,
            pos,
            remaining: out_len,
            state,
            freqs,
            cum,
            slot_to_sym,
        })
    }

    fn new_v1(payload: &'a [u8], max_out_bytes: usize) -> Result<Self, ResidualError> {
        let mut pos = 0usize;
        let out_len_u64 = decode_u64(payload, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
        let out_len = usize::try_from(out_len_u64).map_err(|_| ResidualError::CorruptStream)?;
        if out_len > max_out_bytes {
            return Err(ResidualError::CorruptStream);
        }
        if out_len == 0 {
            return Self::from_table(payload, pos, 0, [0u16; 256]);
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
        Self::from_table(payload, pos, out_len, freqs)
    }

    fn new_compact(payload: &'a [u8], max_out_bytes: usize) -> Result<Self, ResidualError> {
        let mut pos = 0usize;
        let out_len_u64 = decode_u64(payload, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
        let out_len = usize::try_from(out_len_u64).map_err(|_| ResidualError::CorruptStream)?;
        if out_len > max_out_bytes {
            return Err(ResidualError::CorruptStream);
        }
        if out_len == 0 {
            return Self::from_table(payload, pos, 0, [0u16; 256]);
        }
        let freqs = decode_rans_compact_table(payload, &mut pos)?;
        Self::from_table(payload, pos, out_len, freqs)
    }

    #[inline]
    fn remaining(&self) -> usize {
        self.remaining
    }

    #[inline]
    fn next_byte(&mut self) -> Result<u8, ResidualError> {
        if self.remaining == 0 {
            return Err(ResidualError::CorruptStream);
        }
        self.remaining -= 1;
        let mask = RANS_SCALE - 1;
        let slot = (self.state & mask) as usize;
        let sym = self.slot_to_sym[slot];
        let f = self.freqs[sym as usize] as u32;
        let c = self.cum[sym as usize] as u32;
        self.state = f * (self.state >> RANS_SCALE_BITS) + (slot as u32 - c);
        while self.state < RANS_L {
            let &b = self.payload.get(self.pos).ok_or(ResidualError::CorruptStream)?;
            self.state = (self.state << 8) | (b as u32);
            self.pos += 1;
        }
        Ok(sym)
    }

    #[inline]
    fn decode_varint_u64(&mut self) -> Result<u64, ResidualError> {
        let mut result: u64 = 0;
        let mut shift: u32 = 0;
        for _ in 0..10 {
            let b = self.next_byte()?;
            let low = (b & 0x7F) as u64;
            if shift == 63 && low > 1 {
                return Err(ResidualError::CorruptStream);
            }
            result |= low << shift;
            if (b & 0x80) == 0 {
                return Ok(result);
            }
            shift += 7;
        }
        Err(ResidualError::CorruptStream)
    }

    fn finish(self) -> Result<(), ResidualError> {
        if self.remaining != 0 || self.state != RANS_L || self.pos != self.payload.len() {
            return Err(ResidualError::CorruptStream);
        }
        Ok(())
    }

    fn decode_all(mut self) -> Result<Vec<u8>, ResidualError> {
        let mut out = Vec::with_capacity(self.remaining);
        while self.remaining > 0 {
            out.push(self.next_byte()?);
        }
        self.finish()?;
        Ok(out)
    }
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
    RansDecoder::new_v1(payload, max_out_bytes)?.decode_all()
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
    RansDecoder::new_compact(payload, max_out_bytes)?.decode_all()
}

// ==================== KOLVM-CL CLOSED-LOOP STREAMING CODECS (v3 `#![no_std]`) ====================

#[inline]
fn take_res_slice<'a>(
    data: &'a [u8],
    pos: &mut usize,
    len: usize,
) -> Result<&'a [u8], ResidualError> {
    let end = pos.checked_add(len).ok_or(ResidualError::CorruptStream)?;
    let slice = data.get(*pos..end).ok_or(ResidualError::CorruptStream)?;
    *pos = end;
    Ok(slice)
}

#[inline]
fn read_elem_signed_le(data: &[u8], idx: usize, elem_width: u8) -> Result<i64, ResidualError> {
    let w = elem_width as usize;
    let off = idx.checked_mul(w).ok_or(ResidualError::LengthMismatch)?;
    let end = off.checked_add(w).ok_or(ResidualError::LengthMismatch)?;
    let s = data.get(off..end).ok_or(ResidualError::LengthMismatch)?;
    Ok(match elem_width {
        1 => (s[0] as i8) as i64,
        2 => i16::from_le_bytes([s[0], s[1]]) as i64,
        4 => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64,
        8 => i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
        other => return Err(ResidualError::InvalidElemWidth(other)),
    })
}

fn encode_overflow_section(overflow_raw: &[u8], out: &mut Vec<u8>) {
    if overflow_raw.is_empty() {
        out.push(0u8);
    } else {
        let ov_rans = rans_encode_compact(overflow_raw);
        if ov_rans.len() < overflow_raw.len() {
            out.push(2u8);
            encode_u64(ov_rans.len() as u64, out);
            out.extend_from_slice(&ov_rans);
        } else {
            out.push(1u8);
            encode_u64(overflow_raw.len() as u64, out);
            out.extend_from_slice(overflow_raw);
        }
    }
}

fn parse_overflow_section<'a>(
    payload: &'a [u8],
    pos: &mut usize,
    max_ov_bytes: usize,
) -> Result<SplitOverflow<'a>, ResidualError> {
    let &ov_mode = payload.get(*pos).ok_or(ResidualError::CorruptStream)?;
    *pos += 1;
    match ov_mode {
        0 => Ok(SplitOverflow::None),
        1 | 2 => {
            let len_u64 = decode_u64(payload, pos).map_err(|_| ResidualError::CorruptStream)?;
            let len = usize::try_from(len_u64).map_err(|_| ResidualError::CorruptStream)?;
            let slice = take_res_slice(payload, pos, len)?;
            if ov_mode == 1 {
                if slice.len() > max_ov_bytes {
                    return Err(ResidualError::CorruptStream);
                }
                Ok(SplitOverflow::Raw {
                    data: slice,
                    pos: 0,
                })
            } else {
                Ok(SplitOverflow::Compact(RansDecoder::new_compact(
                    slice,
                    max_ov_bytes,
                )?))
            }
        }
        _ => Err(ResidualError::CorruptStream),
    }
}

/// Encode sparse element exception overlay `(exc_count, (index_gap, raw_elem_le)*)` for bijective `STEP_LATENT`.
pub fn encode_exception_patch(
    actual: &[u8],
    emitted: &[u8],
    elem_width: u8,
) -> Result<Vec<u8>, ResidualError> {
    if actual.len() != emitted.len() {
        return Err(ResidualError::LengthMismatch);
    }
    let count = validate_width(elem_width, actual.len())?;
    let w = elem_width as usize;
    let mut diffs: Vec<(usize, &[u8])> = Vec::new();
    for i in 0..count {
        let off = i * w;
        if actual[off..off + w] != emitted[off..off + w] {
            diffs.push((i, &actual[off..off + w]));
        }
    }
    if diffs.is_empty() {
        return Ok(Vec::new());
    }
    let mut out = Vec::with_capacity(diffs.len() * (w + 2) + 8);
    encode_u64(diffs.len() as u64, &mut out);
    let mut prev: Option<usize> = None;
    for (idx, raw) in diffs {
        let gap = match prev {
            None => idx,
            Some(p) => idx - p - 1,
        };
        encode_u64(gap as u64, &mut out);
        out.extend_from_slice(raw);
        prev = Some(idx);
    }
    Ok(out)
}

/// Apply sparse element exception overlay in-place onto `output`, strictly rejecting trailing bytes or OOB indices.
pub fn decode_apply_exception_patch(
    output: &mut [u8],
    exc_slice: &[u8],
    elem_width: u8,
) -> Result<(), ResidualError> {
    let count = validate_width(elem_width, output.len())?;
    let w = elem_width as usize;
    let mut pos = 0usize;
    let n_exc_u64 = decode_u64(exc_slice, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
    let n_exc = usize::try_from(n_exc_u64).map_err(|_| ResidualError::CorruptStream)?;
    if n_exc == 0 || n_exc > count {
        return Err(ResidualError::CorruptStream);
    }
    let mut idx = 0usize;
    for k in 0..n_exc {
        let gap_u64 = decode_u64(exc_slice, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
        let gap = usize::try_from(gap_u64).map_err(|_| ResidualError::CorruptStream)?;
        idx = if k == 0 {
            gap
        } else {
            idx.checked_add(1)
                .and_then(|v| v.checked_add(gap))
                .ok_or(ResidualError::CorruptStream)?
        };
        if idx >= count {
            return Err(ResidualError::CorruptStream);
        }
        let raw = take_res_slice(exc_slice, &mut pos, w)?;
        let off = idx * w;
        output[off..off + w].copy_from_slice(raw);
    }
    if pos != exc_slice.len() {
        return Err(ResidualError::CorruptStream);
    }
    Ok(())
}

// ---------- LSB BitWriter / BitReader for Adaptive Rice-rANS ----------

struct LsbBitWriter {
    buf: Vec<u8>,
    acc: u64,
    bits: u32,
}

impl LsbBitWriter {
    fn new() -> Self {
        Self {
            buf: Vec::new(),
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_bits(&mut self, mut val: u64, mut k: u32) {
        while k > 0 {
            let take = k.min(64 - self.bits);
            let mask = if take == 64 {
                u64::MAX
            } else {
                (1u64 << take) - 1
            };
            self.acc |= (val & mask) << self.bits;
            self.bits += take;
            val >>= take;
            k -= take;
            while self.bits >= 8 {
                self.buf.push((self.acc & 0xFF) as u8);
                self.acc >>= 8;
                self.bits -= 8;
            }
        }
    }

    fn finish(mut self) -> Vec<u8> {
        if self.bits > 0 {
            self.buf.push((self.acc & 0xFF) as u8);
        }
        self.buf
    }
}

struct LsbBitReader<'a> {
    data: &'a [u8],
    pos: usize,
    acc: u64,
    bits: u32,
}

impl<'a> LsbBitReader<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self {
            data,
            pos: 0,
            acc: 0,
            bits: 0,
        }
    }

    #[inline]
    fn read_bits(&mut self, k: u32) -> Result<u64, ResidualError> {
        if k == 0 {
            return Ok(0);
        }
        let mut out = 0u64;
        let mut out_bits = 0u32;
        let mut rem = k;
        while rem > 0 {
            if self.bits == 0 {
                let &b = self.data.get(self.pos).ok_or(ResidualError::CorruptStream)?;
                self.pos += 1;
                self.acc = b as u64;
                self.bits = 8;
            }
            let take = rem.min(self.bits);
            let mask = (1u64 << take) - 1;
            out |= (self.acc & mask) << out_bits;
            self.acc >>= take;
            self.bits -= take;
            out_bits += take;
            rem -= take;
        }
        Ok(out)
    }

    fn finish(self) -> Result<(), ResidualError> {
        if self.pos != self.data.len() || self.acc != 0 {
            return Err(ResidualError::CorruptStream);
        }
        Ok(())
    }
}

#[inline]
fn rice_k_from_ctx(ctx: i64, scale_shift: u8, direct_k: bool) -> u32 {
    let eff = (ctx.max(0) as u64) >> scale_shift;
    if direct_k {
        eff.min(62) as u32
    } else if eff <= 1 {
        0
    } else {
        (63 - eff.leading_zeros()).min(62)
    }
}

// ---------- 0x08 (CL_ADAPTIVE_RICE_RANS) & 0x09 (CL_MULTI_CTX_RANS): Unified ClRansDec ----------

pub struct ClRansDec<'a> {
    is_rice: bool,
    scale_shift: u8,
    direct_k: bool,
    has_exc: bool,
    is_latent: bool,
    elem_width: u8,
    ctxs: Vec<Option<RansDecoder<'a>>>,
    ov: SplitOverflow<'a>,
    lsb: Option<LsbBitReader<'a>>,
    exc_slice: &'a [u8],
    last_err: Option<ResidualError>,
}

#[inline(never)]
fn parse_opt_rans<'a>(
    payload: &'a [u8],
    pos: &mut usize,
    elem_count: usize,
) -> Result<Option<RansDecoder<'a>>, ResidualError> {
    let len = usize::try_from(decode_u64(payload, pos).map_err(|_| ResidualError::CorruptStream)?)
        .map_err(|_| ResidualError::CorruptStream)?;
    let slice = take_res_slice(payload, pos, len)?;
    if len == 0 {
        Ok(None)
    } else {
        Ok(Some(RansDecoder::new_compact(slice, elem_count)?))
    }
}

impl<'a> ClRansDec<'a> {
    #[inline(never)]
    pub fn new(
        is_rice: bool,
        payload: &'a [u8],
        elem_count: usize,
        elem_width: u8,
    ) -> Result<Self, ResidualError> {
        let mut pos = 0usize;
        let &flags = payload.get(pos).ok_or(ResidualError::CorruptStream)?;
        pos += 1;
        let (scale_shift, direct_k, has_exc, is_latent, num_ctx) = if is_rice {
            if (flags & 0x80) != 0 {
                return Err(ResidualError::CorruptStream);
            }
            (flags & 0x0F, (flags & 0x10) != 0, (flags & 0x20) != 0, (flags & 0x40) != 0, 2usize)
        } else {
            if (flags & 0xC0) != 0 {
                return Err(ResidualError::CorruptStream);
            }
            (0u8, false, (flags & 0x10) != 0, (flags & 0x20) != 0, ((flags & 0x0F) as usize) + 1)
        };

        let mut ctxs = Vec::with_capacity(num_ctx);
        for _ in 0..num_ctx {
            ctxs.push(parse_opt_rans(payload, &mut pos, elem_count)?);
        }
        let ov = if is_rice || is_latent || elem_width > 1 {
            parse_overflow_section(payload, &mut pos, elem_count.saturating_mul(10))?
        } else {
            SplitOverflow::None
        };
        let lsb = if is_rice {
            let lsb_len = usize::try_from(
                decode_u64(payload, &mut pos).map_err(|_| ResidualError::CorruptStream)?,
            )
            .map_err(|_| ResidualError::CorruptStream)?;
            Some(LsbBitReader::new(take_res_slice(payload, &mut pos, lsb_len)?))
        } else {
            None
        };
        let exc_slice = &payload[pos..];
        if !has_exc && !exc_slice.is_empty() {
            return Err(ResidualError::CorruptStream);
        }

        Ok(Self {
            is_rice,
            scale_shift,
            direct_k,
            has_exc,
            is_latent,
            elem_width,
            ctxs,
            ov,
            lsb,
            exc_slice,
            last_err: None,
        })
    }

    #[inline(never)]
    fn decode_next_zz(&mut self, ctx: i64) -> Result<u64, ResidualError> {
        if self.is_rice {
            let k = rice_k_from_ctx(ctx, self.scale_shift, self.direct_k);
            let idx = if k == 0 { 0 } else { 1 };
            let q_sym = self.ctxs[idx]
                .as_mut()
                .ok_or(ResidualError::CorruptStream)?
                .next_byte()?;
            if q_sym > 15 {
                return Err(ResidualError::CorruptStream);
            }
            let q: u64 = if q_sym < 15 {
                q_sym as u64
            } else {
                15u64
                    .checked_add(self.ov.next_u64()?)
                    .ok_or(ResidualError::CorruptStream)?
            };
            let rem = self.lsb.as_mut().unwrap().read_bits(k)?;
            if k > 0 && (q >> (64 - k)) != 0 {
                return Err(ResidualError::CorruptStream);
            }
            Ok((q << k) | rem)
        } else {
            let c = ctx.clamp(0, (self.ctxs.len() - 1) as i64) as usize;
            let b = self.ctxs[c]
                .as_mut()
                .ok_or(ResidualError::CorruptStream)?
                .next_byte()?;
            if (!self.is_latent && self.elem_width == 1) || b < 255 {
                Ok(b as u64)
            } else {
                255u64
                    .checked_add(self.ov.next_u64()?)
                    .ok_or(ResidualError::CorruptStream)
            }
        }
    }

    pub fn take_err(&mut self) -> Option<ResidualError> {
        self.last_err.take()
    }

    pub fn finish(self, output: &mut [u8]) -> Result<(), ResidualError> {
        for c_opt in self.ctxs {
            if let Some(d) = c_opt {
                d.finish()?;
            }
        }
        self.ov.finish()?;
        if let Some(lsb) = self.lsb {
            lsb.finish()?;
        }
        if self.has_exc {
            decode_apply_exception_patch(output, self.exc_slice, self.elem_width)?;
        }
        Ok(())
    }
}

impl<'a> StepHost for ClRansDec<'a> {
    fn step_pred(&mut self, pred: i64, ctx: i64, elem_width: u8) -> Result<i64, VmError> {
        if self.is_latent || elem_width != self.elem_width {
            return Err(VmError::DomainError);
        }
        match self.decode_next_zz(ctx).and_then(|zz| unzigzag_signed_for_width(zz, elem_width)) {
            Ok(r) => Ok(wrap_signed(pred.wrapping_add(r), elem_width)),
            Err(e) => {
                self.last_err = Some(e);
                Err(VmError::DomainError)
            }
        }
    }

    fn step_latent(&mut self, pred: i64, ctx: i64) -> Result<i64, VmError> {
        if !self.is_latent {
            return Err(VmError::DomainError);
        }
        match self.decode_next_zz(ctx) {
            Ok(zz) => Ok(pred.wrapping_add(zigzag_decode_i64(zz))),
            Err(e) => {
                self.last_err = Some(e);
                Err(VmError::DomainError)
            }
        }
    }

    fn step_dist(&mut self, _table: &[i64], _out_pos: usize) -> Result<i64, VmError> {
        Err(VmError::InvalidOpcode(0x2D))
    }
}

fn encode_cl_adaptive_rice_one(
    pairs: &[(i64, i64)],
    elem_width: u8,
    is_latent: bool,
    scale_shift: u8,
    direct_k: bool,
    exc_patch: &[u8],
) -> Vec<u8> {
    let mut t0_syms = Vec::new();
    let mut t1_syms = Vec::new();
    let mut ov_raw = Vec::new();
    let mut bw = LsbBitWriter::new();
    for &(r, ctx) in pairs {
        let zz = if is_latent {
            zigzag_encode_i64(r)
        } else {
            zigzag_signed_for_width(r, elem_width)
        };
        let k = rice_k_from_ctx(ctx, scale_shift, direct_k);
        let q = zz >> k;
        let rem = if k == 0 { 0 } else { zz & ((1u64 << k) - 1) };
        let q_sym = if q < 15 {
            q as u8
        } else {
            encode_u64(q - 15, &mut ov_raw);
            15u8
        };
        if k == 0 {
            t0_syms.push(q_sym);
        } else {
            t1_syms.push(q_sym);
        }
        if k > 0 {
            bw.write_bits(rem, k);
        }
    }
    let t0_enc = if t0_syms.is_empty() {
        Vec::new()
    } else {
        rans_encode_compact(&t0_syms)
    };
    let t1_enc = if t1_syms.is_empty() {
        Vec::new()
    } else {
        rans_encode_compact(&t1_syms)
    };
    let lsb_bytes = bw.finish();

    let has_exc = !exc_patch.is_empty();
    let flags = (scale_shift & 0x0F)
        | (if direct_k { 0x10 } else { 0 })
        | (if has_exc { 0x20 } else { 0 })
        | (if is_latent { 0x40 } else { 0 });

    let mut out = Vec::with_capacity(t0_enc.len() + t1_enc.len() + lsb_bytes.len() + exc_patch.len() + 32);
    out.push(flags);
    encode_u64(t0_enc.len() as u64, &mut out);
    out.extend_from_slice(&t0_enc);
    encode_u64(t1_enc.len() as u64, &mut out);
    out.extend_from_slice(&t1_enc);
    encode_overflow_section(&ov_raw, &mut out);
    encode_u64(lsb_bytes.len() as u64, &mut out);
    out.extend_from_slice(&lsb_bytes);
    if has_exc {
        out.extend_from_slice(exc_patch);
    }
    out
}

// ---------- 0x09: CL_MULTI_CTX_RANS Encoder ----------

fn encode_cl_multi_ctx_one(
    pairs: &[(i64, i64)],
    elem_width: u8,
    is_latent: bool,
    num_ctx: usize,
    exc_patch: &[u8],
) -> Vec<u8> {
    let k = num_ctx.clamp(1, 16);
    let mut buckets: Vec<Vec<u8>> = (0..k).map(|_| Vec::new()).collect();
    let mut ov_raw = Vec::new();
    for &(r, ctx) in pairs {
        let c = ctx.clamp(0, (k - 1) as i64) as usize;
        let zz = if is_latent {
            zigzag_encode_i64(r)
        } else {
            zigzag_signed_for_width(r, elem_width)
        };
        if !is_latent && elem_width == 1 {
            buckets[c].push(zz as u8);
        } else if zz < 255 {
            buckets[c].push(zz as u8);
        } else {
            buckets[c].push(255u8);
            encode_u64(zz - 255, &mut ov_raw);
        }
    }
    let has_exc = !exc_patch.is_empty();
    let flags = ((k - 1) as u8)
        | (if has_exc { 0x10 } else { 0 })
        | (if is_latent { 0x20 } else { 0 });
    let mut out = Vec::new();
    out.push(flags);
    for b in &buckets {
        if b.is_empty() {
            encode_u64(0, &mut out);
        } else {
            let enc = rans_encode_compact(b);
            encode_u64(enc.len() as u64, &mut out);
            out.extend_from_slice(&enc);
        }
    }
    if is_latent || elem_width > 1 {
        encode_overflow_section(&ov_raw, &mut out);
    }
    if has_exc {
        out.extend_from_slice(exc_patch);
    }
    out
}

/// Race `CL_ADAPTIVE_RICE_RANS` (`scale_shift 0..=4` + `direct_k`) vs `CL_MULTI_CTX_RANS` (`K = 1` & detected `K`)
/// over recorded closed-loop `(residual, ctx)` pairs and return the strictly smallest `(codec, payload)`.
pub fn encode_best_closed_loop(
    pairs: &[(i64, i64)],
    elem_width: u8,
    is_latent: bool,
    exc_patch: &[u8],
) -> (ResidualCodec, Vec<u8>) {
    let max_ctx = pairs
        .iter()
        .map(|&(_, c)| c)
        .max()
        .unwrap_or(0);
    let min_ctx = pairs
        .iter()
        .map(|&(_, c)| c)
        .min()
        .unwrap_or(0);

    let mut best_codec = ResidualCodec::ClMultiCtxRans;
    let mut best_bytes = encode_cl_multi_ctx_one(pairs, elem_width, is_latent, 1, exc_patch);

    let mut consider = |codec: ResidualCodec, cand: Vec<u8>| {
        if cand.len() < best_bytes.len() {
            best_codec = codec;
            best_bytes = cand;
        }
    };

    if max_ctx > 0 && max_ctx <= 15 && min_ctx >= 0 {
        let k = (max_ctx as usize + 1).clamp(2, 16);
        consider(
            ResidualCodec::ClMultiCtxRans,
            encode_cl_multi_ctx_one(pairs, elem_width, is_latent, k, exc_patch),
        );
    }

    // Adaptive Rice-rANS: try log2 scale shifts 0..=4 and direct k mode
    for shift in 0u8..=4u8 {
        consider(
            ResidualCodec::ClAdaptiveRiceRans,
            encode_cl_adaptive_rice_one(pairs, elem_width, is_latent, shift, false, exc_patch),
        );
    }
    consider(
        ResidualCodec::ClAdaptiveRiceRans,
        encode_cl_adaptive_rice_one(pairs, elem_width, is_latent, 0, true, exc_patch),
    );

    (best_codec, best_bytes)
}

// ---------- Dual-Mode Encoder Recorders for STEP_PRED & STEP_LATENT ----------

pub struct ClPredRecorder<'a> {
    target: &'a [u8],
    elem_width: u8,
    idx: usize,
    pub pairs: Vec<(i64, i64)>,
}

impl<'a> ClPredRecorder<'a> {
    pub fn new(target: &'a [u8], elem_width: u8) -> Self {
        let cap = target.len() / (elem_width as usize).max(1);
        Self {
            target,
            elem_width,
            idx: 0,
            pairs: Vec::with_capacity(cap),
        }
    }
}

impl<'a> StepHost for ClPredRecorder<'a> {
    fn step_pred(&mut self, pred: i64, ctx: i64, elem_width: u8) -> Result<i64, VmError> {
        if elem_width != self.elem_width {
            return Err(VmError::DomainError);
        }
        let true_x = read_elem_signed_le(self.target, self.idx, elem_width)
            .map_err(|_| VmError::OutputLimitExceeded)?;
        self.idx += 1;
        let r = wrap_signed(true_x.wrapping_sub(pred), elem_width);
        self.pairs.push((r, ctx));
        Ok(true_x)
    }

    fn step_latent(&mut self, _pred: i64, _ctx: i64) -> Result<i64, VmError> {
        Err(VmError::InvalidOpcode(0x2C))
    }

    fn step_dist(&mut self, _table: &[i64], _out_pos: usize) -> Result<i64, VmError> {
        Err(VmError::InvalidOpcode(0x2D))
    }
}

pub struct ClLatentRecorder<'a> {
    latent: &'a [i64],
    idx: usize,
    pub pairs: Vec<(i64, i64)>,
}

impl<'a> ClLatentRecorder<'a> {
    pub fn new(latent: &'a [i64]) -> Self {
        Self {
            latent,
            idx: 0,
            pairs: Vec::with_capacity(latent.len()),
        }
    }
}

impl<'a> StepHost for ClLatentRecorder<'a> {
    fn step_pred(&mut self, _pred: i64, _ctx: i64, _elem_width: u8) -> Result<i64, VmError> {
        Err(VmError::InvalidOpcode(0x2B))
    }

    fn step_latent(&mut self, pred: i64, ctx: i64) -> Result<i64, VmError> {
        let &true_z = self.latent.get(self.idx).ok_or(VmError::OutputLimitExceeded)?;
        self.idx += 1;
        self.pairs.push((true_z.wrapping_sub(pred), ctx));
        Ok(true_z)
    }

    fn step_dist(&mut self, _table: &[i64], _out_pos: usize) -> Result<i64, VmError> {
        Err(VmError::InvalidOpcode(0x2D))
    }
}

// ---------- 0x0A: CL_RANGE_DIST (32-bit Carry-Buffered LZMA-Style Range Coder for STEP_DIST) ----------

const RANGE_TOP: u32 = 1 << 24;

pub struct ClRangeDistEnc<'a> {
    target: &'a [u8],
    low: u64,
    range: u32,
    cache: u8,
    cache_size: u64,
    used: bool,
    out: Vec<u8>,
}

impl<'a> ClRangeDistEnc<'a> {
    pub fn new(target: &'a [u8]) -> Self {
        Self {
            target,
            low: 0,
            range: u32::MAX,
            cache: 0,
            cache_size: 1,
            used: false,
            out: Vec::with_capacity(target.len() / 2 + 16),
        }
    }

    #[inline]
    fn shift_low(&mut self) {
        if (self.low as u32) < 0xFF00_0000 || (self.low >> 32) != 0 {
            let carry = (self.low >> 32) as u8;
            let mut temp = self.cache;
            loop {
                self.out.push(temp.wrapping_add(carry));
                temp = 0xFF;
                self.cache_size -= 1;
                if self.cache_size == 0 {
                    break;
                }
            }
            self.cache = ((self.low >> 24) & 0xFF) as u8;
        }
        self.cache_size += 1;
        self.low = ((self.low as u32) << 8) as u64;
    }

    #[inline]
    fn encode_interval(&mut self, cum: u32, freq: u32, total: u32) {
        self.used = true;
        let step = self.range / total;
        self.low += (cum as u64) * (step as u64);
        self.range = freq * step;
        while self.range < RANGE_TOP {
            self.range <<= 8;
            self.shift_low();
        }
    }

    pub fn finish(mut self) -> Vec<u8> {
        if !self.used {
            return Vec::new();
        }
        for _ in 0..5 {
            self.shift_low();
        }
        self.out
    }
}

impl<'a> StepHost for ClRangeDistEnc<'a> {
    fn step_pred(&mut self, _pred: i64, _ctx: i64, _elem_width: u8) -> Result<i64, VmError> {
        Err(VmError::InvalidOpcode(0x2B))
    }

    fn step_latent(&mut self, _pred: i64, _ctx: i64) -> Result<i64, VmError> {
        Err(VmError::InvalidOpcode(0x2C))
    }

    fn step_dist(&mut self, table: &[i64], out_pos: usize) -> Result<i64, VmError> {
        let &want_b = self.target.get(out_pos).ok_or(VmError::OutputLimitExceeded)?;
        let want = want_b as u32;
        let mut total: u32 = 0;
        let mut found: Option<(u32, u32)> = None;
        let mut esc: Option<(u32, u32)> = None;
        for &w in table {
            let sym = ((w as u64) >> 32) as u32;
            let freq = (w & 0xFFFF_FFFF) as u32;
            if sym > 256 || freq == 0 {
                return Err(VmError::DomainError);
            }
            if sym == want && found.is_none() {
                found = Some((total, freq));
            } else if sym == 256 && esc.is_none() {
                esc = Some((total, freq));
            }
            total = total.checked_add(freq).ok_or(VmError::DomainError)?;
            if total > 65536 {
                return Err(VmError::DomainError);
            }
        }
        if total == 0 {
            return Err(VmError::DomainError);
        }
        if let Some((cum, freq)) = found {
            self.encode_interval(cum, freq, total);
            Ok(want as i64)
        } else if let Some((cum, freq)) = esc {
            self.encode_interval(cum, freq, total);
            Ok(256)
        } else {
            Err(VmError::DomainError)
        }
    }
}

pub struct ClRangeDistDec<'a> {
    payload: &'a [u8],
    pos: usize,
    code: u32,
    range: u32,
    started: bool,
    last_err: Option<ResidualError>,
}

impl<'a> ClRangeDistDec<'a> {
    pub fn new(payload: &'a [u8]) -> Result<Self, ResidualError> {
        if payload.is_empty() {
            return Ok(Self {
                payload,
                pos: 0,
                code: 0,
                range: u32::MAX,
                started: false,
                last_err: None,
            });
        }
        if payload.len() < 5 || payload[0] != 0 {
            return Err(ResidualError::CorruptStream);
        }
        let code = u32::from_be_bytes([payload[1], payload[2], payload[3], payload[4]]);
        Ok(Self {
            payload,
            pos: 5,
            code,
            range: u32::MAX,
            started: true,
            last_err: None,
        })
    }

    pub fn take_err(&mut self) -> Option<ResidualError> {
        self.last_err.take()
    }

    pub fn finish(self) -> Result<(), ResidualError> {
        if self.pos != self.payload.len() {
            return Err(ResidualError::CorruptStream);
        }
        Ok(())
    }
}

impl<'a> StepHost for ClRangeDistDec<'a> {
    fn step_pred(&mut self, _pred: i64, _ctx: i64, _elem_width: u8) -> Result<i64, VmError> {
        Err(VmError::InvalidOpcode(0x2B))
    }

    fn step_latent(&mut self, _pred: i64, _ctx: i64) -> Result<i64, VmError> {
        Err(VmError::InvalidOpcode(0x2C))
    }

    fn step_dist(&mut self, table: &[i64], _out_pos: usize) -> Result<i64, VmError> {
        if !self.started {
            self.last_err = Some(ResidualError::CorruptStream);
            return Err(VmError::DomainError);
        }
        let mut total: u32 = 0;
        for &w in table {
            let sym = ((w as u64) >> 32) as u32;
            let freq = (w & 0xFFFF_FFFF) as u32;
            if sym > 256 || freq == 0 {
                return Err(VmError::DomainError);
            }
            total = total.checked_add(freq).ok_or(VmError::DomainError)?;
            if total > 65536 {
                return Err(VmError::DomainError);
            }
        }
        if total == 0 {
            return Err(VmError::DomainError);
        }
        let step = self.range / total;
        let target = self.code / step;
        if target >= total {
            self.last_err = Some(ResidualError::CorruptStream);
            return Err(VmError::DomainError);
        }
        let mut cum: u32 = 0;
        for &w in table {
            let sym = ((w as u64) >> 32) as u32;
            let freq = (w & 0xFFFF_FFFF) as u32;
            if target < cum + freq {
                self.code -= cum * step;
                self.range = freq * step;
                while self.range < RANGE_TOP {
                    let Some(&b) = self.payload.get(self.pos) else {
                        self.last_err = Some(ResidualError::CorruptStream);
                        return Err(VmError::DomainError);
                    };
                    self.pos += 1;
                    self.code = (self.code << 8) | (b as u32);
                    self.range <<= 8;
                }
                return Ok(sym as i64);
            }
            cum += freq;
        }
        self.last_err = Some(ResidualError::CorruptStream);
        Err(VmError::DomainError)
    }
}
