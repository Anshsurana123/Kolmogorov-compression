//! Generalized Framed Binary Lifter (`LIFT_FRAMED_BINARY = 0x04`, `#![no_std]`).
//!
//! Handles arbitrary real-world scientific, audio, ADC, and telemetry binary files:
//! - Optional raw prefix header (`.wav`, `.bmp`, `.npy`, `.fits`, unaligned offsets) & trailing tail bytes
//! - Heterogeneous mixed-width record structs (`widths` in `{1, 2, 4, 8}`, up to 64 fields)
//! - Big-Endian (`BE`) byte-order reversal per field
//! - Bijective order-preserving IEEE-754 float-to-sortable-int transform (`f32`/`f64`, lossless on all bit patterns!)
//! - Universal hardware 12-bit signed ADC packed-pair layout (`3 bytes <-> 2 x i16`, e.g., MIT-BIH 212)
//! - Topological `col_order` permutation for cross-channel causal DAG discovery

use alloc::vec;
use alloc::vec::Vec;

use crate::archive::{ArchiveError, MAX_CHANNELS};
use crate::varint::{decode_u64, encode_u64};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum BinaryPackMode {
    RecordStruct = 0,
    BitPack12LePair = 1,
}

impl BinaryPackMode {
    pub fn from_u8(v: u8) -> Result<Self, ArchiveError> {
        match v {
            0 => Ok(Self::RecordStruct),
            1 => Ok(Self::BitPack12LePair),
            _ => Err(ArchiveError::InvalidHeaderField),
        }
    }
}

pub const FLAG_BIG_ENDIAN: u8 = 0x01;
pub const FLAG_FLOAT_SORTABLE: u8 = 0x02;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct FramedFieldDesc {
    pub elem_width: u8,
    pub flags: u8,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FramedBinarySchema {
    pub prefix_bytes: Vec<u8>,
    pub tail_bytes: Vec<u8>,
    pub pack_mode: BinaryPackMode,
    pub num_records: usize,
    /// Permutation mapping decoded channel index `c` -> original struct field index `col_order[c]`.
    pub col_order: Vec<u8>,
    /// Per-channel descriptors in decoded channel order `0..M-1`.
    pub fields: Vec<FramedFieldDesc>,
}

fn take_slice<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], ArchiveError> {
    let end = pos.checked_add(len).ok_or(ArchiveError::TruncatedPayload)?;
    let slice = data.get(*pos..end).ok_or(ArchiveError::TruncatedPayload)?;
    *pos = end;
    Ok(slice)
}

#[inline]
fn f32_bits_to_sortable_i32(u: u32) -> i32 {
    if (u & 0x8000_0000) == 0 {
        (u ^ 0x8000_0000) as i32
    } else {
        (!u) as i32
    }
}

#[inline]
fn sortable_i32_to_f32_bits(v: i32) -> u32 {
    let u = v as u32;
    if (u & 0x8000_0000) != 0 {
        u ^ 0x8000_0000
    } else {
        !u
    }
}

#[inline]
fn f64_bits_to_sortable_i64(u: u64) -> i64 {
    if (u & 0x8000_0000_0000_0000) == 0 {
        (u ^ 0x8000_0000_0000_0000) as i64
    } else {
        (!u) as i64
    }
}

#[inline]
fn sortable_i64_to_f64_bits(v: i64) -> u64 {
    let u = v as u64;
    if (u & 0x8000_0000_0000_0000) != 0 {
        u ^ 0x8000_0000_0000_0000
    } else {
        !u
    }
}

pub fn encode_framed_schema(schema: &FramedBinarySchema, out: &mut Vec<u8>) {
    encode_u64(schema.prefix_bytes.len() as u64, out);
    out.extend_from_slice(&schema.prefix_bytes);
    encode_u64(schema.tail_bytes.len() as u64, out);
    out.extend_from_slice(&schema.tail_bytes);
    out.push(schema.pack_mode as u8);
    encode_u64(schema.num_records as u64, out);
    for &c in &schema.col_order {
        out.push(c);
    }
    for f in &schema.fields {
        out.push(f.elem_width);
        out.push(f.flags);
    }
}

pub fn decode_framed_schema(
    data: &[u8],
    pos: &mut usize,
    num_channels: usize,
    original_size: usize,
) -> Result<FramedBinarySchema, ArchiveError> {
    if num_channels == 0 || num_channels > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(num_channels as u8));
    }
    let pre_len = usize::try_from(
        decode_u64(data, pos).map_err(|_| ArchiveError::TruncatedPayload)?,
    )
    .map_err(|_| ArchiveError::TruncatedPayload)?;
    if pre_len > original_size {
        return Err(ArchiveError::SizeMismatch);
    }
    let prefix_bytes = take_slice(data, pos, pre_len)?.to_vec();

    let tail_len = usize::try_from(
        decode_u64(data, pos).map_err(|_| ArchiveError::TruncatedPayload)?,
    )
    .map_err(|_| ArchiveError::TruncatedPayload)?;
    let pre_plus_tail = pre_len
        .checked_add(tail_len)
        .ok_or(ArchiveError::SizeMismatch)?;
    if pre_plus_tail > original_size {
        return Err(ArchiveError::SizeMismatch);
    }
    let tail_bytes = take_slice(data, pos, tail_len)?.to_vec();

    let pm_byte = take_slice(data, pos, 1)?[0];
    let pack_mode = BinaryPackMode::from_u8(pm_byte)?;
    let num_records = usize::try_from(
        decode_u64(data, pos).map_err(|_| ArchiveError::TruncatedPayload)?,
    )
    .map_err(|_| ArchiveError::TruncatedPayload)?;

    let order_slice = take_slice(data, pos, num_channels)?;
    let mut seen = [false; MAX_CHANNELS];
    let mut col_order = Vec::with_capacity(num_channels);
    for &c in order_slice {
        let cu = c as usize;
        if cu >= num_channels || seen[cu] {
            return Err(ArchiveError::InvalidHeaderField);
        }
        seen[cu] = true;
        col_order.push(c);
    }

    let mut fields = Vec::with_capacity(num_channels);
    for _ in 0..num_channels {
        let pair = take_slice(data, pos, 2)?;
        let elem_width = pair[0];
        let flags = pair[1];
        if !matches!(elem_width, 1 | 2 | 4 | 8) || (flags & !0x03) != 0 {
            return Err(ArchiveError::InvalidHeaderField);
        }
        if (flags & FLAG_FLOAT_SORTABLE) != 0 && !matches!(elem_width, 4 | 8) {
            return Err(ArchiveError::InvalidHeaderField);
        }
        fields.push(FramedFieldDesc { elem_width, flags });
    }

    let body_len = original_size - pre_plus_tail;
    match pack_mode {
        BinaryPackMode::RecordStruct => {
            let stride: usize = fields.iter().map(|f| f.elem_width as usize).sum();
            let expected_body = num_records
                .checked_mul(stride)
                .ok_or(ArchiveError::SizeMismatch)?;
            if stride == 0 || expected_body != body_len {
                return Err(ArchiveError::SizeMismatch);
            }
        }
        BinaryPackMode::BitPack12LePair => {
            if num_channels != 2
                || fields[0].elem_width != 2
                || fields[1].elem_width != 2
                || fields[0].flags != 0
                || fields[1].flags != 0
            {
                return Err(ArchiveError::InvalidHeaderField);
            }
            let expected_body = num_records
                .checked_mul(3)
                .ok_or(ArchiveError::SizeMismatch)?;
            if expected_body != body_len {
                return Err(ArchiveError::SizeMismatch);
            }
        }
    }

    Ok(FramedBinarySchema {
        prefix_bytes,
        tail_bytes,
        pack_mode,
        num_records,
        col_order,
        fields,
    })
}

/// Lift a binary file into parallel channels according to `schema` (`#![no_std]`).
pub fn lift_framed_binary(
    input: &[u8],
    schema: &FramedBinarySchema,
) -> Result<Vec<Vec<u8>>, ArchiveError> {
    let pre_len = schema.prefix_bytes.len();
    let tail_len = schema.tail_bytes.len();
    let pre_plus_tail = pre_len
        .checked_add(tail_len)
        .ok_or(ArchiveError::SizeMismatch)?;
    if pre_plus_tail > input.len()
        || &input[..pre_len] != schema.prefix_bytes.as_slice()
        || &input[input.len() - tail_len..] != schema.tail_bytes.as_slice()
    {
        return Err(ArchiveError::SizeMismatch);
    }
    let body = &input[pre_len..input.len() - tail_len];
    let m = schema.fields.len();
    if m == 0 || m > MAX_CHANNELS || schema.col_order.len() != m {
        return Err(ArchiveError::InvalidChannelCount(m as u8));
    }

    let mut file_to_ch = vec![0usize; m];
    for (ch_idx, &fc) in schema.col_order.iter().enumerate() {
        file_to_ch[fc as usize] = ch_idx;
    }

    let mut channels: Vec<Vec<u8>> = schema
        .fields
        .iter()
        .map(|f| Vec::with_capacity(schema.num_records.saturating_mul(f.elem_width as usize)))
        .collect();

    match schema.pack_mode {
        BinaryPackMode::RecordStruct => {
            let stride: usize = schema.fields.iter().map(|f| f.elem_width as usize).sum();
            if stride == 0 || body.len() != schema.num_records.saturating_mul(stride) {
                return Err(ArchiveError::SizeMismatch);
            }
            for r in 0..schema.num_records {
                let mut off = r * stride;
                for file_col in 0..m {
                    let ch_idx = file_to_ch[file_col];
                    let desc = schema.fields[ch_idx];
                    let w = desc.elem_width as usize;
                    let mut buf = [0u8; 8];
                    buf[..w].copy_from_slice(&body[off..off + w]);
                    off += w;
                    if (desc.flags & FLAG_BIG_ENDIAN) != 0 && w > 1 {
                        buf[..w].reverse();
                    }
                    if (desc.flags & FLAG_FLOAT_SORTABLE) != 0 {
                        if w == 4 {
                            let u = u32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                            let s = f32_bits_to_sortable_i32(u).to_le_bytes();
                            buf[..4].copy_from_slice(&s);
                        } else if w == 8 {
                            let u = u64::from_le_bytes(buf);
                            let s = f64_bits_to_sortable_i64(u).to_le_bytes();
                            buf.copy_from_slice(&s);
                        }
                    }
                    channels[ch_idx].extend_from_slice(&buf[..w]);
                }
            }
        }
        BinaryPackMode::BitPack12LePair => {
            if m != 2 || body.len() != schema.num_records.saturating_mul(3) {
                return Err(ArchiveError::SizeMismatch);
            }
            let c0 = file_to_ch[0];
            let c1 = file_to_ch[1];
            for r in 0..schema.num_records {
                let off = r * 3;
                let b0 = body[off] as u16;
                let b1 = body[off + 1] as u16;
                let b2 = body[off + 2] as u16;
                let raw0 = b0 | ((b1 & 0x0F) << 8);
                let raw1 = b2 | ((b1 & 0xF0) << 4);
                let s0: i16 = if raw0 >= 2048 {
                    (raw0 as i16) - 4096
                } else {
                    raw0 as i16
                };
                let s1: i16 = if raw1 >= 2048 {
                    (raw1 as i16) - 4096
                } else {
                    raw1 as i16
                };
                channels[c0].extend_from_slice(&s0.to_le_bytes());
                channels[c1].extend_from_slice(&s1.to_le_bytes());
            }
        }
    }

    Ok(channels)
}

/// Reconstruct exact original binary bytes from `FramedBinarySchema` + decoded channels (`#![no_std]`).
#[inline(never)]
pub fn unlift_framed_binary(
    schema: &FramedBinarySchema,
    channels: &[Vec<u8>],
    expected_len: usize,
) -> Result<Vec<u8>, ArchiveError> {
    let m = channels.len();
    if m == 0 || m > MAX_CHANNELS || schema.fields.len() != m || schema.col_order.len() != m {
        return Err(ArchiveError::InvalidChannelCount(m as u8));
    }
    for (ch, f) in channels.iter().zip(schema.fields.iter()) {
        let exp = schema
            .num_records
            .checked_mul(f.elem_width as usize)
            .ok_or(ArchiveError::SizeMismatch)?;
        if ch.len() != exp {
            return Err(ArchiveError::SizeMismatch);
        }
    }

    let mut file_to_ch = vec![0usize; m];
    for (ch_idx, &fc) in schema.col_order.iter().enumerate() {
        file_to_ch[fc as usize] = ch_idx;
    }

    let mut out = Vec::with_capacity(expected_len);
    out.extend_from_slice(&schema.prefix_bytes);

    match schema.pack_mode {
        BinaryPackMode::RecordStruct => {
            for r in 0..schema.num_records {
                for file_col in 0..m {
                    let ch_idx = file_to_ch[file_col];
                    let desc = schema.fields[ch_idx];
                    let w = desc.elem_width as usize;
                    let off = r * w;
                    let mut buf = [0u8; 8];
                    buf[..w].copy_from_slice(&channels[ch_idx][off..off + w]);
                    if (desc.flags & FLAG_FLOAT_SORTABLE) != 0 {
                        if w == 4 {
                            let s = i32::from_le_bytes([buf[0], buf[1], buf[2], buf[3]]);
                            let u = sortable_i32_to_f32_bits(s).to_le_bytes();
                            buf[..4].copy_from_slice(&u);
                        } else if w == 8 {
                            let s = i64::from_le_bytes(buf);
                            let u = sortable_i64_to_f64_bits(s).to_le_bytes();
                            buf.copy_from_slice(&u);
                        }
                    }
                    if (desc.flags & FLAG_BIG_ENDIAN) != 0 && w > 1 {
                        buf[..w].reverse();
                    }
                    out.extend_from_slice(&buf[..w]);
                }
            }
        }
        BinaryPackMode::BitPack12LePair => {
            let c0 = file_to_ch[0];
            let c1 = file_to_ch[1];
            for r in 0..schema.num_records {
                let off = r * 2;
                let s0 = i16::from_le_bytes([channels[c0][off], channels[c0][off + 1]]);
                let s1 = i16::from_le_bytes([channels[c1][off], channels[c1][off + 1]]);
                let u0 = (s0 as u16) & 0x0FFF;
                let u1 = (s1 as u16) & 0x0FFF;
                let b0 = (u0 & 0xFF) as u8;
                let b1 = (((u0 >> 8) & 0x0F) as u8) | ((((u1 >> 8) & 0x0F) as u8) << 4);
                let b2 = (u1 & 0xFF) as u8;
                out.push(b0);
                out.push(b1);
                out.push(b2);
            }
        }
    }

    out.extend_from_slice(&schema.tail_bytes);
    if out.len() != expected_len {
        return Err(ArchiveError::SizeMismatch);
    }
    Ok(out)
}
