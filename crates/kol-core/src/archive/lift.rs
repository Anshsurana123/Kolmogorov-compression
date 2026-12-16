//! Legacy v1 structural channel lifters (`LIFT_FIXED_STRIDE` and `LIFT_CSV_SCHEMA`).

use alloc::vec;
use alloc::vec::Vec;

use super::{ArchiveError, MAX_CHANNELS};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvSchema {
    pub header_bytes: Vec<u8>,
    pub delimiter: u8,
    pub crlf: bool,
    pub trailing_newline: bool,
    pub num_rows: usize,
}

fn push_i32_ascii(val: i32, out: &mut Vec<u8>) {
    if val == 0 {
        out.push(b'0');
        return;
    }
    let mut mag: u32 = if val < 0 {
        out.push(b'-');
        val.unsigned_abs()
    } else {
        val as u32
    };
    let mut buf = [0u8; 10];
    let mut n = 0usize;
    while mag > 0 {
        buf[n] = b'0' + (mag % 10) as u8;
        mag /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        out.push(buf[n]);
    }
}

fn parse_i32_ascii_strict(slice: &[u8]) -> Option<i32> {
    if slice.is_empty() {
        return None;
    }
    let (neg, digits) = if slice[0] == b'-' {
        (true, &slice[1..])
    } else {
        (false, slice)
    };
    if digits.is_empty() || (digits.len() > 1 && digits[0] == b'0') {
        return None; // Reject leading zeros so ASCII formatting stays canonically bit-exact!
    }
    let mut acc: i64 = 0;
    for &b in digits {
        if !(b'0'..=b'9').contains(&b) {
            return None;
        }
        acc = acc * 10 + (b - b'0') as i64;
        if acc > 2_147_483_648 {
            return None;
        }
    }
    let signed = if neg { -acc } else { acc };
    i32::try_from(signed).ok()
}

/// Losslessly lift an ASCII integer CSV file into `M` parallel `i32` channels + compact `CsvSchema`.
/// Guarantees 100% bit-exact reversibility by verifying round-trip byte equality before returning.
pub fn lift_csv_schema(input: &[u8], delimiter: u8) -> Result<(CsvSchema, Vec<Vec<u8>>), ArchiveError> {
    if input.is_empty() {
        return Err(ArchiveError::SizeMismatch);
    }
    let first_nl = input.iter().position(|&b| b == b'\n').ok_or(ArchiveError::SizeMismatch)?;
    let crlf = first_nl > 0 && input[first_nl - 1] == b'\r';
    let trailing_newline = *input.last().unwrap() == b'\n';

    let first_line_end = if crlf { first_nl - 1 } else { first_nl };
    let first_line = &input[..first_line_end];

    // Detect whether line 0 is a non-numeric text header or already a data row.
    let first_is_data = first_line
        .split(|&b| b == delimiter)
        .all(|tok| parse_i32_ascii_strict(tok).is_some());

    let (header_bytes, body) = if first_is_data {
        (Vec::new(), input)
    } else {
        (input[..=first_nl].to_vec(), &input[first_nl + 1..])
    };

    let body_trimmed = if trailing_newline {
        let end = body.len();
        if crlf && end >= 2 && body[end - 2] == b'\r' && body[end - 1] == b'\n' {
            &body[..end - 2]
        } else if end >= 1 && body[end - 1] == b'\n' {
            &body[..end - 1]
        } else {
            body
        }
    } else {
        body
    };
    if body_trimmed.is_empty() {
        return Err(ArchiveError::SizeMismatch);
    }

    let mut rows_parsed: Vec<Vec<i32>> = Vec::new();
    let mut num_cols: Option<usize> = None;

    let mut start = 0usize;
    while start <= body_trimmed.len() {
        let next_nl = body_trimmed[start..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|rel| start + rel);
        let (line_end, next_start) = match next_nl {
            Some(nl) => {
                let le = if crlf && nl > start && body_trimmed[nl - 1] == b'\r' {
                    nl - 1
                } else {
                    nl
                };
                (le, nl + 1)
            }
            None => (body_trimmed.len(), body_trimmed.len() + 1),
        };
        let line = &body_trimmed[start..line_end];
        let mut row = Vec::new();
        for tok in line.split(|&b| b == delimiter) {
            let v = parse_i32_ascii_strict(tok).ok_or(ArchiveError::SizeMismatch)?;
            row.push(v);
        }
        match num_cols {
            None => {
                if row.is_empty() || row.len() > MAX_CHANNELS {
                    return Err(ArchiveError::InvalidChannelCount(row.len() as u8));
                }
                num_cols = Some(row.len());
            }
            Some(m) if row.len() != m => return Err(ArchiveError::SizeMismatch),
            _ => {}
        }
        rows_parsed.push(row);
        start = next_start;
    }

    let m = num_cols.ok_or(ArchiveError::SizeMismatch)?;
    let num_rows = rows_parsed.len();
    let mut channels: Vec<Vec<u8>> = (0..m).map(|_| Vec::with_capacity(num_rows * 4)).collect();
    for row in &rows_parsed {
        for (c, &v) in row.iter().enumerate() {
            channels[c].extend_from_slice(&v.to_le_bytes());
        }
    }

    let schema = CsvSchema {
        header_bytes,
        delimiter,
        crlf,
        trailing_newline,
        num_rows,
    };

    // Strict bit-exact safety verification before approving CSV lift!
    let verify = unlift_csv_schema(&schema, &channels, input.len())?;
    if verify != input {
        return Err(ArchiveError::SizeMismatch);
    }

    Ok((schema, channels))
}

/// Reconstruct exact ASCII CSV bytes from `CsvSchema` + `M` parallel `i32` channels (`#![no_std]`).
#[inline(never)]
pub fn unlift_csv_schema(
    schema: &CsvSchema,
    channels: &[Vec<u8>],
    expected_len: usize,
) -> Result<Vec<u8>, ArchiveError> {
    let m = channels.len();
    if m == 0 || m > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(m as u8));
    }
    let ch_bytes = schema
        .num_rows
        .checked_mul(4)
        .ok_or(ArchiveError::SizeMismatch)?;
    for ch in channels {
        if ch.len() != ch_bytes {
            return Err(ArchiveError::SizeMismatch);
        }
    }

    let mut out = Vec::with_capacity(expected_len);
    out.extend_from_slice(&schema.header_bytes);
    for r in 0..schema.num_rows {
        let off = r * 4;
        for (c, ch) in channels.iter().enumerate() {
            if c > 0 {
                out.push(schema.delimiter);
            }
            let v = i32::from_le_bytes([ch[off], ch[off + 1], ch[off + 2], ch[off + 3]]);
            push_i32_ascii(v, &mut out);
            if out.len() > expected_len {
                return Err(ArchiveError::SizeMismatch);
            }
        }
        let is_last = r + 1 == schema.num_rows;
        if !is_last || schema.trailing_newline {
            if schema.crlf {
                out.push(b'\r');
            }
            out.push(b'\n');
        }
    }
    if out.len() != expected_len {
        return Err(ArchiveError::SizeMismatch);
    }
    Ok(out)
}

/// Lift fixed-stride interleaved records into parallel channels (reversible).
pub fn lift_fixed_stride(input: &[u8], widths: &[u8]) -> Result<Vec<Vec<u8>>, ArchiveError> {
    if widths.is_empty() || widths.len() > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(widths.len() as u8));
    }
    let stride: usize = widths.iter().map(|&w| w as usize).sum();
    if stride == 0 || input.len() % stride != 0 {
        return Err(ArchiveError::SizeMismatch);
    }
    let rows = input.len() / stride;
    let mut channels: Vec<Vec<u8>> = widths
        .iter()
        .map(|&w| Vec::with_capacity(rows * (w as usize)))
        .collect();

    for r in 0..rows {
        let mut off = r * stride;
        for (c, &w) in widths.iter().enumerate() {
            let wu = w as usize;
            channels[c].extend_from_slice(&input[off..off + wu]);
            off += wu;
        }
    }
    Ok(channels)
}

/// Reconstruct interleaved records from parallel channels.
#[inline(never)]
pub fn unlift_fixed_stride(
    channels: &[Vec<u8>],
    widths: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, ArchiveError> {
    if channels.len() != widths.len() || channels.is_empty() {
        return Err(ArchiveError::SizeMismatch);
    }
    let stride: usize = widths.iter().map(|&w| w as usize).sum();
    if stride == 0 || expected_len % stride != 0 {
        return Err(ArchiveError::SizeMismatch);
    }
    let rows = expected_len / stride;
    for (ch, &w) in channels.iter().zip(widths.iter()) {
        if ch.len() != rows * (w as usize) {
            return Err(ArchiveError::SizeMismatch);
        }
    }
    let mut out = vec![0u8; expected_len];
    for r in 0..rows {
        let mut out_off = r * stride;
        for (c, &w) in widths.iter().enumerate() {
            let wu = w as usize;
            let src_off = r * wu;
            out[out_off..out_off + wu].copy_from_slice(&channels[c][src_off..src_off + wu]);
            out_off += wu;
        }
    }
    Ok(out)
}
