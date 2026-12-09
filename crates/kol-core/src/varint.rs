//! Overflow-safe LEB128 and ZigZag variable-length integer coding (`#![no_std]`).

use alloc::vec::Vec;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VarintError {
    UnexpectedEof,
    Overflow,
}

#[inline]
pub fn zigzag_encode_i64(v: i64) -> u64 {
    ((v << 1) ^ (v >> 63)) as u64
}

#[inline]
pub fn zigzag_decode_i64(u: u64) -> i64 {
    ((u >> 1) as i64) ^ (-((u & 1) as i64))
}

#[inline]
pub fn zigzag_encode_i32(v: i32) -> u32 {
    ((v << 1) ^ (v >> 31)) as u32
}

#[inline]
pub fn zigzag_decode_i32(u: u32) -> i32 {
    ((u >> 1) as i32) ^ (-((u & 1) as i32))
}

#[inline]
pub fn zigzag_encode_i16(v: i16) -> u16 {
    ((v << 1) ^ (v >> 15)) as u16
}

#[inline]
pub fn zigzag_decode_i16(u: u16) -> i16 {
    ((u >> 1) as i16) ^ (-((u & 1) as i16))
}

#[inline]
pub fn zigzag_encode_i8(v: i8) -> u8 {
    ((v << 1) ^ (v >> 7)) as u8
}

#[inline]
pub fn zigzag_decode_i8(u: u8) -> i8 {
    ((u >> 1) as i8) ^ (-((u & 1) as i8))
}

pub fn encode_u64(mut val: u64, out: &mut Vec<u8>) {
    loop {
        let mut byte = (val & 0x7F) as u8;
        val >>= 7;
        if val != 0 {
            byte |= 0x80;
        }
        out.push(byte);
        if val == 0 {
            break;
        }
    }
}

pub fn decode_u64(data: &[u8], pos: &mut usize) -> Result<u64, VarintError> {
    let mut result: u64 = 0;
    let mut shift: u32 = 0;
    loop {
        if *pos >= data.len() {
            return Err(VarintError::UnexpectedEof);
        }
        let byte = data[*pos];
        *pos += 1;
        if shift == 63 && (byte & 0xFE) != 0 {
            return Err(VarintError::Overflow);
        }
        result |= ((byte & 0x7F) as u64) << shift;
        if (byte & 0x80) == 0 {
            return Ok(result);
        }
        shift += 7;
        if shift > 63 {
            return Err(VarintError::Overflow);
        }
    }
}

pub fn encode_i64(val: i64, out: &mut Vec<u8>) {
    encode_u64(zigzag_encode_i64(val), out);
}

pub fn decode_i64(data: &[u8], pos: &mut usize) -> Result<i64, VarintError> {
    let u = decode_u64(data, pos)?;
    Ok(zigzag_decode_i64(u))
}

pub fn encode_i32(val: i32, out: &mut Vec<u8>) {
    encode_u64(zigzag_encode_i32(val) as u64, out);
}

pub fn decode_i32(data: &[u8], pos: &mut usize) -> Result<i32, VarintError> {
    let u = decode_u64(data, pos)?;
    if u > u32::MAX as u64 {
        return Err(VarintError::Overflow);
    }
    Ok(zigzag_decode_i32(u as u32))
}
