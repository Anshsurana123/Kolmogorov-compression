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

use alloc::vec::Vec;

use crate::varint::{
    zigzag_decode_i16, zigzag_decode_i32, zigzag_decode_i64,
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


mod closed_loop;
mod codecs;
mod lpc_zstd;
mod rans;

pub use closed_loop::{
    encode_best_closed_loop, ClLatentRecorder, ClPredRecorder, ClRangeDistDec, ClRangeDistEnc,
    ClRansDec,
};
pub use codecs::{decode_apply_exception_patch, encode_exception_patch};
#[cfg(feature = "zstd-codec")]
pub use lpc_zstd::zstd_compress_level;
#[cfg(feature = "zstd-decode")]
pub use lpc_zstd::{zstd_decompress_bounded, zstd_decompress_bounded_exact};
pub use rans::{
    rans_decode_bytes, rans_decode_compact, rans_encode_bytes, rans_encode_compact,
};
pub(crate) use rans::{decode_rans_compact_table, encode_rans_compact_table};

use codecs::{
    decode_apply_mod_zigzag_rans, decode_apply_sparse_rle, decode_apply_split_escape_rans,
    encode_mod_zigzag_rans, encode_raw_delta, encode_sparse_rle, encode_split_escape_rans,
};
#[cfg(feature = "zstd-decode")]
use lpc_zstd::decode_apply_mod_delta_zstd;
#[cfg(feature = "zstd-codec")]
use lpc_zstd::encode_mod_delta_zstd;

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
