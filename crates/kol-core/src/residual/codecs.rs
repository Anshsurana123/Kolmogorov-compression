//! Core `#![no_std]` open-loop residual codecs (`RAW_MOD_DELTA`, `SPARSE_RLE_PATCH`,
//! `MOD_ZIGZAG_RANS`, `SPLIT_ESCAPE_RANS`) and exception patch overlays.

use alloc::vec::Vec;

use super::rans::{rans_encode_bytes, rans_encode_compact, RansDecoder};
use super::{add_signed_at, unzigzag_signed_for_width, validate_width, ResidualError};
use crate::varint::{decode_u64, encode_u64, zigzag_decode_i8};

pub(super) fn encode_raw_delta(target: &[u8], pred: &[u8]) -> Vec<u8> {
    target
        .iter()
        .zip(pred.iter())
        .map(|(&t, &p)| t.wrapping_sub(p))
        .collect()
}

pub(super) fn encode_sparse_rle(deltas: &[u64]) -> Vec<u8> {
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

pub(super) fn max_u64_for_width(elem_width: u8) -> u64 {
    match elem_width {
        1 => u8::MAX as u64,
        2 => u16::MAX as u64,
        4 => u32::MAX as u64,
        _ => u64::MAX,
    }
}

pub(super) fn decode_apply_sparse_rle(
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

pub(super) fn encode_mod_zigzag_rans(deltas: &[u64], elem_width: u8) -> Vec<u8> {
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

pub(super) fn decode_apply_mod_zigzag_rans(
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

pub(super) fn encode_split_escape_rans(deltas: &[u64], elem_width: u8) -> Vec<u8> {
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

pub(super) enum SplitOverflow<'a> {
    None,
    Raw { data: &'a [u8], pos: usize },
    Compact(RansDecoder<'a>),
}

impl<'a> SplitOverflow<'a> {
    pub(super) fn next_u64(&mut self) -> Result<u64, ResidualError> {
        match self {
            Self::None => Err(ResidualError::CorruptStream),
            Self::Raw { data, pos } => decode_u64(data, pos).map_err(|_| ResidualError::CorruptStream),
            Self::Compact(dec) => dec.decode_varint_u64(),
        }
    }

    pub(super) fn finish(self) -> Result<(), ResidualError> {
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

    pub(super) fn finish(self) -> Result<(), ResidualError> {
        self.primary.finish()?;
        self.ov.finish()
    }
}

pub(super) fn decode_apply_split_escape_rans(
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

#[inline]
pub(super) fn take_res_slice<'a>(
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
pub(super) fn read_elem_signed_le(data: &[u8], idx: usize, elem_width: u8) -> Result<i64, ResidualError> {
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

pub(super) fn encode_overflow_section(overflow_raw: &[u8], out: &mut Vec<u8>) {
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

pub(super) fn parse_overflow_section<'a>(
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
