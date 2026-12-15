//! Generalized Lossless Delimited & Fixed-Width Table Lifter (`LIFT_GENERAL_TABLE = 0x03`, `#![no_std]`).
//!
//! Handles arbitrary real-world scientific/telemetry CSV, TSV, semicolon-delimited, and fixed-width
//! space-aligned text tables (Open-Meteo ERA5, NOAA NDBC buoys, USGS earthquake catalogs, etc.):
//! - Arbitrary UTF-8 / multi-line metadata / `#`-comment preambles
//! - Quoted CSV fields containing delimiters (`"12 km SE of Foo, CA"`)
//! - Typed numeric columns (`Int32`, `Int64`, `FixedDec32`, `FixedDec64`), pure-integer `Iso8601Ts`,
//!   and `RawStringCol` text columns
//! - Zero-padded or space-padded fixed-width formatting + optional `+` sign
//! - Compact per-column sparse Cell Exception Patch Tables (`MM`, `NaN`, empty cells, non-canonical floats)
//! - Topological `col_order` permutation so cross-channel causal DAGs work regardless of file column order
//! - 100% bit-exact round-trip verification invariant!

use alloc::vec;
use alloc::vec::Vec;

use crate::archive::{ArchiveError, MAX_CHANNELS};
use crate::residual::{rans_decode_compact, rans_encode_compact};
use crate::varint::{decode_u64, encode_u64};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum TableColKind {
    Int32 = 0,
    Int64 = 1,
    FixedDec32 = 2,
    FixedDec64 = 3,
    Iso8601Ts = 4,
    RawStringCol = 5,
}

impl TableColKind {
    pub fn from_u8(v: u8) -> Result<Self, ArchiveError> {
        match v {
            0 => Ok(Self::Int32),
            1 => Ok(Self::Int64),
            2 => Ok(Self::FixedDec32),
            3 => Ok(Self::FixedDec64),
            4 => Ok(Self::Iso8601Ts),
            5 => Ok(Self::RawStringCol),
            _ => Err(ArchiveError::InvalidHeaderField),
        }
    }

    pub fn elem_width(self) -> u8 {
        match self {
            Self::Int32 | Self::FixedDec32 => 4,
            Self::Int64 | Self::FixedDec64 | Self::Iso8601Ts => 8,
            Self::RawStringCol => 1,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableColDesc {
    pub kind: TableColKind,
    /// `FixedDec`: decimal scale `1..=12`; `Iso8601Ts`: style `0=YYYY-MM-DDTHH:MM`,
    /// `1=YYYY-MM-DDTHH:MM:SSZ`, `2=YYYY-MM-DDTHH:MM:SS.fffZ`, `3=YYYY-MM-DDTHH:MM:SS`.
    pub extra1: u8,
    /// `bit0 = fixed_dp` (keep exact `scale` decimal digits), `bit1 = show_plus`, `bit2 = pad_zero` (else space).
    pub extra2: u8,
    /// `0` = unpadded; `>0` = right-align formatted token to at least `pad_width` chars.
    pub pad_width: u8,
    /// Encoded sparse cell exception patch stream for this column.
    pub exc_bytes: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GeneralTableSchema {
    pub preamble_bytes: Vec<u8>,
    pub num_rows: usize,
    pub crlf: bool,
    pub trailing_newline: bool,
    pub fixed_width_ws: bool,
    pub delimiter: u8,
    /// Permutation mapping decoded channel index `c` -> original file column index `col_order[c]`.
    pub col_order: Vec<u8>,
    /// Per-channel descriptors in decoded channel order `0..M-1`.
    pub cols: Vec<TableColDesc>,
}

fn take_slice<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], ArchiveError> {
    let end = pos.checked_add(len).ok_or(ArchiveError::TruncatedPayload)?;
    let slice = data.get(*pos..end).ok_or(ArchiveError::TruncatedPayload)?;
    *pos = end;
    Ok(slice)
}

pub fn encode_table_schema(schema: &GeneralTableSchema, out: &mut Vec<u8>) {
    encode_u64(schema.preamble_bytes.len() as u64, out);
    out.extend_from_slice(&schema.preamble_bytes);
    encode_u64(schema.num_rows as u64, out);
    let flags = (if schema.crlf { 1u8 } else { 0u8 })
        | (if schema.trailing_newline { 2u8 } else { 0u8 })
        | (if schema.fixed_width_ws { 4u8 } else { 0u8 });
    out.push(flags);
    out.push(schema.delimiter);
    for &c in &schema.col_order {
        out.push(c);
    }
    for col in &schema.cols {
        out.push(col.kind as u8);
        out.push(col.extra1);
        out.push(col.extra2);
        out.push(col.pad_width);
        encode_u64(col.exc_bytes.len() as u64, out);
        out.extend_from_slice(&col.exc_bytes);
    }
}

#[inline(never)]
pub fn decode_table_schema(
    data: &[u8],
    pos: &mut usize,
    num_channels: usize,
    original_size: usize,
) -> Result<GeneralTableSchema, ArchiveError> {
    if num_channels == 0 || num_channels > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(num_channels as u8));
    }
    let pre_len_u64 = decode_u64(data, pos).map_err(|_| ArchiveError::TruncatedPayload)?;
    let pre_len = usize::try_from(pre_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
    if pre_len > original_size {
        return Err(ArchiveError::TruncatedPayload);
    }
    let preamble_bytes = take_slice(data, pos, pre_len)?.to_vec();

    let num_rows_u64 = decode_u64(data, pos).map_err(|_| ArchiveError::TruncatedPayload)?;
    let num_rows = usize::try_from(num_rows_u64).map_err(|_| ArchiveError::TruncatedPayload)?;

    let meta2 = take_slice(data, pos, 2)?;
    let flags = meta2[0];
    let delimiter = meta2[1];
    if (flags & !0x07) != 0 {
        return Err(ArchiveError::InvalidHeaderField);
    }
    let crlf = (flags & 1) != 0;
    let trailing_newline = (flags & 2) != 0;
    let fixed_width_ws = (flags & 4) != 0;

    // Tight row-count safety bound preventing memory amplification.
    let body_bytes = original_size.saturating_sub(pre_len);
    let min_row_bytes = num_channels
        .saturating_add(if crlf { 1 } else { 0 })
        .max(1);
    let max_rows = body_bytes.saturating_add(2) / min_row_bytes;
    if num_rows == 0 || num_rows > max_rows {
        return Err(ArchiveError::SizeMismatch);
    }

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

    let mut cols = Vec::with_capacity(num_channels);
    for _ in 0..num_channels {
        let hdr4 = take_slice(data, pos, 4)?;
        let kind = TableColKind::from_u8(hdr4[0])?;
        let extra1 = hdr4[1];
        let extra2 = hdr4[2];
        let pad_width = hdr4[3];
        // Strict canonical descriptor validation (BUG-NEW-SEC-09): reject any unused/reserved bits or fields!
        let valid_desc = match kind {
            TableColKind::Int32 | TableColKind::Int64 => {
                extra1 == 0
                    && (extra2 & !0x06) == 0
                    && ((extra2 & 0x04) == 0 || pad_width > 0)
            }
            TableColKind::FixedDec32 => {
                (1..=9).contains(&extra1)
                    && (extra2 & !0x07) == 0
                    && ((extra2 & 0x04) == 0 || pad_width > 0)
            }
            TableColKind::FixedDec64 => {
                (1..=12).contains(&extra1)
                    && (extra2 & !0x07) == 0
                    && ((extra2 & 0x04) == 0 || pad_width > 0)
            }
            TableColKind::Iso8601Ts => extra1 <= 3 && extra2 == 0,
            TableColKind::RawStringCol => {
                extra1 == 0
                    && extra2 == 0
                    && if fixed_width_ws {
                        pad_width > 0
                    } else {
                        pad_width == 0
                    }
            }
        };
        if !valid_desc {
            return Err(ArchiveError::InvalidHeaderField);
        }
        let exc_len_u64 = decode_u64(data, pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        let exc_len = usize::try_from(exc_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
        let exc_bytes = take_slice(data, pos, exc_len)?.to_vec();
        cols.push(TableColDesc {
            kind,
            extra1,
            extra2,
            pad_width,
            exc_bytes,
        });
    }

    Ok(GeneralTableSchema {
        preamble_bytes,
        num_rows,
        crlf,
        trailing_newline,
        fixed_width_ws,
        delimiter,
        col_order,
        cols,
    })
}

// ==================== PURE-INTEGER CIVIL CALENDAR (HOWARD HINNANT) ====================

/// Convert civil `(y, m, d)` to days since Unix epoch `1970-01-01` (pure integer, `#![no_std]`).
fn days_from_civil(y: i64, m: u32, d: u32) -> Option<i64> {
    if !(1..=12).contains(&m) || !(1..=31).contains(&d) {
        return None;
    }
    let y_adj = if m <= 2 { y - 1 } else { y };
    let era = if y_adj >= 0 { y_adj } else { y_adj - 399 } / 400;
    let yoe = (y_adj - era * 400) as u64;
    let m_adj = if m > 2 { m - 3 } else { m + 9 } as u64;
    let doy = (153 * m_adj + 2) / 5 + (d as u64) - 1;
    let doe = yoe * 365 + yoe / 4 - yoe / 100 + doy;
    Some(era * 146_097 + (doe as i64) - 719_468)
}

/// Convert days since Unix epoch `1970-01-01` to Gregorian `(year, month, day)`.
fn civil_from_days(z: i64) -> (i64, u32, u32) {
    let z = z + 719_468;
    let era = if z >= 0 { z } else { z - 146_096 } / 146_097;
    let doe = (z - era * 146_097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36_524 - doe / 146_096) / 365;
    let y = (yoe as i64) + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = (doy - (153 * mp + 2) / 5 + 1) as u32;
    let m = (if mp < 10 { mp + 3 } else { mp - 9 }) as u32;
    let y_final = if m <= 2 { y + 1 } else { y };
    (y_final, m, d)
}

fn parse_u32_fixed(s: &[u8]) -> Option<u32> {
    let mut v = 0u32;
    for &b in s {
        if !(b'0'..=b'9').contains(&b) {
            return None;
        }
        v = v * 10 + (b - b'0') as u32;
    }
    Some(v)
}

fn push_digits_fixed(val: u64, width: usize, out: &mut Vec<u8>) {
    let mut buf = [b'0'; 20];
    let mut v = val;
    for i in (0..width).rev() {
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
    }
    out.extend_from_slice(&buf[..width]);
}

pub fn parse_iso8601(tok: &[u8], style: u8) -> Option<i64> {
    let expected_len = match style {
        0 => 16, // YYYY-MM-DDTHH:MM
        1 => 20, // YYYY-MM-DDTHH:MM:SSZ
        2 => 24, // YYYY-MM-DDTHH:MM:SS.fffZ
        3 => 19, // YYYY-MM-DDTHH:MM:SS
        _ => return None,
    };
    if tok.len() != expected_len {
        return None;
    }
    if tok[4] != b'-' || tok[7] != b'-' || tok[10] != b'T' || tok[13] != b':' {
        return None;
    }
    let y = parse_u32_fixed(&tok[0..4])? as i64;
    let mo = parse_u32_fixed(&tok[5..7])?;
    let d = parse_u32_fixed(&tok[8..10])?;
    let hh = parse_u32_fixed(&tok[11..13])? as i64;
    let mm = parse_u32_fixed(&tok[14..16])? as i64;
    if hh > 23 || mm > 59 {
        return None;
    }
    let days = days_from_civil(y, mo, d)?;
    match style {
        0 => Some(days * 1440 + hh * 60 + mm),
        1 => {
            if tok[16] != b':' || tok[19] != b'Z' {
                return None;
            }
            let ss = parse_u32_fixed(&tok[17..19])? as i64;
            if ss > 59 {
                return None;
            }
            Some(days * 86_400 + hh * 3600 + mm * 60 + ss)
        }
        2 => {
            if tok[16] != b':' || tok[19] != b'.' || tok[23] != b'Z' {
                return None;
            }
            let ss = parse_u32_fixed(&tok[17..19])? as i64;
            let ms = parse_u32_fixed(&tok[20..23])? as i64;
            if ss > 59 {
                return None;
            }
            Some((days * 86_400 + hh * 3600 + mm * 60 + ss) * 1000 + ms)
        }
        3 => {
            if tok[16] != b':' {
                return None;
            }
            let ss = parse_u32_fixed(&tok[17..19])? as i64;
            if ss > 59 {
                return None;
            }
            Some(days * 86_400 + hh * 3600 + mm * 60 + ss)
        }
        _ => None,
    }
}

pub fn format_iso8601(ticks: i64, style: u8, out: &mut Vec<u8>) {
    let (secs, ms_opt) = match style {
        0 => (ticks.saturating_mul(60), None),
        1 | 3 => (ticks, None),
        2 => (ticks.div_euclid(1000), Some(ticks.rem_euclid(1000) as u64)),
        _ => (0, None),
    };
    let days = secs.div_euclid(86_400);
    let sod = secs.rem_euclid(86_400) as u64;
    let (y, mo, d) = civil_from_days(days);
    let hh = sod / 3600;
    let mm = (sod % 3600) / 60;
    let ss = sod % 60;

    push_digits_fixed(y.max(0) as u64, 4, out);
    out.push(b'-');
    push_digits_fixed(mo as u64, 2, out);
    out.push(b'-');
    push_digits_fixed(d as u64, 2, out);
    out.push(b'T');
    push_digits_fixed(hh, 2, out);
    out.push(b':');
    push_digits_fixed(mm, 2, out);
    match style {
        0 => {}
        1 => {
            out.push(b':');
            push_digits_fixed(ss, 2, out);
            out.push(b'Z');
        }
        2 => {
            out.push(b':');
            push_digits_fixed(ss, 2, out);
            out.push(b'.');
            push_digits_fixed(ms_opt.unwrap_or(0), 3, out);
            out.push(b'Z');
        }
        3 => {
            out.push(b':');
            push_digits_fixed(ss, 2, out);
        }
        _ => {}
    }
}

// ==================== NUMERIC PARSING & FORMATTING WITH PADDING ====================

fn pow10_i64(scale: u8) -> i64 {
    let mut v = 1i64;
    for _ in 0..scale {
        v *= 10;
    }
    v
}

fn push_u64_ascii(mut v: u64, out: &mut Vec<u8>) {
    if v == 0 {
        out.push(b'0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut n = 0usize;
    while v > 0 {
        buf[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        out.push(buf[n]);
    }
}

fn format_numeric_cell(val: i64, desc: &TableColDesc, out: &mut Vec<u8>) {
    let mut tmp = Vec::with_capacity(24);
    let show_plus = (desc.extra2 & 2) != 0;
    let pad_zero = (desc.extra2 & 4) != 0;

    let neg = val < 0;
    let mag = val.unsigned_abs();
    let sign_byte: Option<u8> = if neg {
        Some(b'-')
    } else if show_plus {
        Some(b'+')
    } else {
        None
    };

    match desc.kind {
        TableColKind::Int32 | TableColKind::Int64 => {
            if let Some(sb) = sign_byte {
                if !pad_zero {
                    tmp.push(sb);
                }
            }
            push_u64_ascii(mag, &mut tmp);
        }
        TableColKind::FixedDec32 | TableColKind::FixedDec64 => {
            let scale = desc.extra1 as usize;
            let fixed_dp = (desc.extra2 & 1) != 0;
            let denom = pow10_i64(desc.extra1) as u64;
            let whole = mag / denom;
            let frac = mag % denom;
            if let Some(sb) = sign_byte {
                if !pad_zero {
                    tmp.push(sb);
                }
            }
            push_u64_ascii(whole, &mut tmp);
            if fixed_dp || frac != 0 {
                tmp.push(b'.');
                let mut fbuf = [b'0'; 16];
                let mut fv = frac;
                for i in (0..scale).rev() {
                    fbuf[i] = b'0' + (fv % 10) as u8;
                    fv /= 10;
                }
                let mut end = scale;
                if !fixed_dp {
                    while end > 0 && fbuf[end - 1] == b'0' {
                        end -= 1;
                    }
                }
                tmp.extend_from_slice(&fbuf[..end]);
            }
        }
        TableColKind::Iso8601Ts => {
            format_iso8601(val, desc.extra1, &mut tmp);
        }
        TableColKind::RawStringCol => return,
    }

    let pad_w = desc.pad_width as usize;
    if pad_zero {
        let sign_len = if sign_byte.is_some() { 1 } else { 0 };
        if let Some(sb) = sign_byte {
            out.push(sb);
        }
        let needed = pad_w.saturating_sub(tmp.len() + sign_len);
        for _ in 0..needed {
            out.push(b'0');
        }
        out.extend_from_slice(&tmp);
    } else {
        let needed = pad_w.saturating_sub(tmp.len());
        for _ in 0..needed {
            out.push(b' ');
        }
        out.extend_from_slice(&tmp);
    }
}

fn parse_cell_numeric(raw_tok: &[u8], desc: &TableColDesc) -> Option<i64> {
    let tok = if desc.pad_width > 0 && (desc.extra2 & 4) == 0 {
        // Strip leading spaces for space-padded fixed-width tables (exact formatting verified below!)
        let start = raw_tok.iter().position(|&b| b != b' ').unwrap_or(raw_tok.len());
        &raw_tok[start..]
    } else {
        raw_tok
    };
    if tok.is_empty() {
        return None;
    }

    let val: i64 = match desc.kind {
        TableColKind::Iso8601Ts => parse_iso8601(tok, desc.extra1)?,
        TableColKind::Int32 | TableColKind::Int64 => {
            let (neg, digits) = if tok[0] == b'-' {
                (true, &tok[1..])
            } else if tok[0] == b'+' {
                (false, &tok[1..])
            } else {
                (false, tok)
            };
            if digits.is_empty() {
                return None;
            }
            let mut acc: i128 = 0;
            for &b in digits {
                if !(b'0'..=b'9').contains(&b) {
                    return None;
                }
                acc = acc * 10 + (b - b'0') as i128;
                if acc > (i64::MAX as i128) + 1 {
                    return None;
                }
            }
            let signed = if neg { -acc } else { acc };
            if desc.kind == TableColKind::Int32 {
                i32::try_from(signed).ok()? as i64
            } else {
                i64::try_from(signed).ok()?
            }
        }
        TableColKind::FixedDec32 | TableColKind::FixedDec64 => {
            let scale = desc.extra1 as usize;
            let (neg, body) = if tok[0] == b'-' {
                (true, &tok[1..])
            } else if tok[0] == b'+' {
                (false, &tok[1..])
            } else {
                (false, tok)
            };
            if body.is_empty() {
                return None;
            }
            let (int_part, frac_part) = match body.iter().position(|&b| b == b'.') {
                Some(dot) => (&body[..dot], &body[dot + 1..]),
                None => (body, &[][..]),
            };
            if int_part.is_empty() || frac_part.len() > scale {
                return None;
            }
            let mut whole: i128 = 0;
            for &b in int_part {
                if !(b'0'..=b'9').contains(&b) {
                    return None;
                }
                whole = whole * 10 + (b - b'0') as i128;
                if whole > (i64::MAX as i128) {
                    return None;
                }
            }
            let mut frac: i128 = 0;
            for &b in frac_part {
                if !(b'0'..=b'9').contains(&b) {
                    return None;
                }
                frac = frac * 10 + (b - b'0') as i128;
            }
            for _ in frac_part.len()..scale {
                frac *= 10;
            }
            let denom = pow10_i64(desc.extra1) as i128;
            let mag = whole.checked_mul(denom)?.checked_add(frac)?;
            let signed = if neg { -mag } else { mag };
            if desc.kind == TableColKind::FixedDec32 {
                i32::try_from(signed).ok()? as i64
            } else {
                i64::try_from(signed).ok()?
            }
        }
        TableColKind::RawStringCol => return None,
    };

    // Strict bit-exact round-trip check on this cell! If formatting differs (e.g. "-0.0", extra space,
    // trailing zeros, missing "+"), return None so it routes cleanly into the sparse exception table.
    let mut check = Vec::with_capacity(raw_tok.len() + 4);
    format_numeric_cell(val, desc, &mut check);
    if check.as_slice() == raw_tok {
        Some(val)
    } else {
        None
    }
}

// ==================== SPARSE CELL EXCEPTION PATCH CODEC ====================

fn encode_exceptions_mode2_common_rle(excs: &[(usize, Vec<u8>)]) -> Vec<u8> {
    // Find the single most common exception token (e.g., "   MM" or "") using a tiny deterministic tally.
    let mut counts: Vec<(&[u8], usize)> = Vec::new();
    for (_, bytes) in excs.iter().take(2048) {
        if let Some(slot) = counts.iter_mut().find(|(tok, _)| *tok == bytes.as_slice()) {
            slot.1 += 1;
        } else if counts.len() < 32 {
            counts.push((bytes.as_slice(), 1));
        }
    }
    let common_tok: &[u8] = counts
        .into_iter()
        .max_by_key(|(_, c)| *c)
        .map(|(tok, _)| tok)
        .unwrap_or(&[]);

    let mut raw = Vec::new();
    encode_u64(common_tok.len() as u64, &mut raw);
    raw.extend_from_slice(common_tok);

    let mut i = 0usize;
    let mut prev_row = 0usize;
    let mut first = true;
    while i < excs.len() {
        let (row, ref bytes) = excs[i];
        let gap = if first {
            first = false;
            row
        } else {
            row - prev_row - 1
        };
        if bytes.as_slice() == common_tok {
            let mut run_len = 1usize;
            while i + run_len < excs.len()
                && excs[i + run_len].0 == row + run_len
                && excs[i + run_len].1.as_slice() == common_tok
            {
                run_len += 1;
            }
            encode_u64((gap as u64) << 1, &mut raw);
            encode_u64((run_len - 1) as u64, &mut raw);
            prev_row = row + run_len - 1;
            i += run_len;
        } else {
            encode_u64(((gap as u64) << 1) | 1, &mut raw);
            encode_u64(bytes.len() as u64, &mut raw);
            raw.extend_from_slice(bytes);
            prev_row = row;
            i += 1;
        }
    }
    let comp = rans_encode_compact(&raw);
    let mut out = Vec::with_capacity(1 + comp.len());
    out.push(2u8); // mode 2: common_tok + RLE + compact rANS
    out.extend_from_slice(&comp);
    out
}

fn encode_exceptions(excs: &[(usize, Vec<u8>)]) -> Vec<u8> {
    if excs.is_empty() {
        return Vec::new();
    }
    let mut raw = Vec::new();
    let mut prev_row = 0usize;
    for (idx, (row, bytes)) in excs.iter().enumerate() {
        let gap = if idx == 0 { *row } else { row - prev_row - 1 };
        encode_u64(gap as u64, &mut raw);
        encode_u64(bytes.len() as u64, &mut raw);
        raw.extend_from_slice(bytes);
        prev_row = *row;
    }
    let mut best = Vec::with_capacity(1 + raw.len());
    best.push(0u8); // mode 0: raw
    best.extend_from_slice(&raw);

    let comp1 = rans_encode_compact(&raw);
    if 1 + comp1.len() < best.len() {
        best = Vec::with_capacity(1 + comp1.len());
        best.push(1u8); // mode 1: compact rANS
        best.extend_from_slice(&comp1);
    }

    if excs.len() >= 4 {
        let cand2 = encode_exceptions_mode2_common_rle(excs);
        if cand2.len() < best.len() {
            best = cand2;
        }
    }
    best
}

fn charge_exc_budget(
    cost: usize,
    remaining_budget: &mut usize,
    total_limit: usize,
) -> Result<(), ArchiveError> {
    if cost > *remaining_budget {
        return Err(ArchiveError::MemoryLimitExceeded {
            required: total_limit
                .saturating_sub(*remaining_budget)
                .saturating_add(cost),
            limit: total_limit,
        });
    }
    *remaining_budget -= cost;
    Ok(())
}

fn decode_exceptions_with_budget(
    exc_bytes: &[u8],
    num_rows: usize,
    remaining_budget: &mut usize,
    total_limit: usize,
) -> Result<Vec<(usize, Vec<u8>)>, ArchiveError> {
    if exc_bytes.is_empty() {
        return Ok(Vec::new());
    }
    let mode = exc_bytes[0];
    if mode == 2 {
        let raw = rans_decode_compact(&exc_bytes[1..], *remaining_budget)?;
        let mut pos = 0usize;
        let common_len_u64 = decode_u64(&raw, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        let common_len = usize::try_from(common_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
        let common_tok = take_slice(&raw, &mut pos, common_len)?.to_vec();

        let mut out = Vec::new();
        let mut cur_row = 0usize;
        let mut first = true;
        while pos < raw.len() {
            let tag = decode_u64(&raw, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
            let is_custom = (tag & 1) != 0;
            let gap = usize::try_from(tag >> 1).map_err(|_| ArchiveError::TruncatedPayload)?;
            let row = if first {
                first = false;
                gap
            } else {
                cur_row
                    .checked_add(1)
                    .and_then(|v| v.checked_add(gap))
                    .ok_or(ArchiveError::SizeMismatch)?
            };
            if row >= num_rows {
                return Err(ArchiveError::SizeMismatch);
            }
            if !is_custom {
                let run_m1 = decode_u64(&raw, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let run_len = usize::try_from(run_m1)
                    .ok()
                    .and_then(|v| v.checked_add(1))
                    .ok_or(ArchiveError::SizeMismatch)?;
                let end_row = row.checked_add(run_len).ok_or(ArchiveError::SizeMismatch)?;
                if end_row > num_rows {
                    return Err(ArchiveError::SizeMismatch);
                }
                let per_row_cost = 32usize.saturating_add(common_tok.len());
                let total_cost = run_len.checked_mul(per_row_cost).ok_or(
                    ArchiveError::MemoryLimitExceeded {
                        required: usize::MAX,
                        limit: total_limit,
                    },
                )?;
                charge_exc_budget(total_cost, remaining_budget, total_limit)?;
                for k in 0..run_len {
                    out.push((row + k, common_tok.clone()));
                }
                cur_row = end_row - 1;
            } else {
                let len_u64 = decode_u64(&raw, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let len = usize::try_from(len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
                let cell = take_slice(&raw, &mut pos, len)?.to_vec();
                charge_exc_budget(32usize.saturating_add(cell.len()), remaining_budget, total_limit)?;
                out.push((row, cell));
                cur_row = row;
            }
        }
        return Ok(out);
    }

    let raw: Vec<u8> = match mode {
        0 => {
            if exc_bytes.len() - 1 > *remaining_budget {
                return Err(ArchiveError::MemoryLimitExceeded {
                    required: exc_bytes.len() - 1,
                    limit: total_limit,
                });
            }
            exc_bytes[1..].to_vec()
        }
        1 => rans_decode_compact(&exc_bytes[1..], *remaining_budget)?,
        _ => return Err(ArchiveError::InvalidHeaderField),
    };
    let mut out = Vec::new();
    let mut pos = 0usize;
    let mut cur_row = 0usize;
    let mut first = true;
    while pos < raw.len() {
        let gap_u64 = decode_u64(&raw, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        let len_u64 = decode_u64(&raw, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        let gap = usize::try_from(gap_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
        let len = usize::try_from(len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
        let row = if first {
            first = false;
            gap
        } else {
            cur_row
                .checked_add(1)
                .and_then(|v| v.checked_add(gap))
                .ok_or(ArchiveError::SizeMismatch)?
        };
        if row >= num_rows {
            return Err(ArchiveError::SizeMismatch);
        }
        let cell = take_slice(&raw, &mut pos, len)?.to_vec();
        charge_exc_budget(32usize.saturating_add(cell.len()), remaining_budget, total_limit)?;
        out.push((row, cell));
        cur_row = row;
    }
    Ok(out)
}

/// Decode all per-column exception tables under ONE shared cumulative memory budget
/// (eliminates 64-column `BUG-NEW-SEC-08` amplification!). Returns `(decoded_excs, bytes_charged)`.
#[inline(never)]
pub fn decode_table_exceptions(
    schema: &GeneralTableSchema,
    max_total_exc_memory: usize,
) -> Result<(Vec<Vec<(usize, Vec<u8>)>>, usize), ArchiveError> {
    let mut remaining = max_total_exc_memory;
    let mut decoded = Vec::with_capacity(schema.cols.len());
    for desc in &schema.cols {
        let ex = decode_exceptions_with_budget(
            &desc.exc_bytes,
            schema.num_rows,
            &mut remaining,
            max_total_exc_memory,
        )?;
        if ex.len() > schema.num_rows {
            return Err(ArchiveError::SizeMismatch);
        }
        decoded.push(ex);
    }
    let used = max_total_exc_memory.saturating_sub(remaining);
    Ok((decoded, used))
}

// ==================== ROW SPLITTING (QUOTED CSV & FIXED-WIDTH WS) ====================

fn split_delimited_row<'a>(line: &'a [u8], delim: u8) -> Vec<&'a [u8]> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut in_quotes = false;
    let mut i = 0usize;
    while i < line.len() {
        let b = line[i];
        if b == b'"' {
            in_quotes = !in_quotes;
        } else if b == delim && !in_quotes {
            out.push(&line[start..i]);
            start = i + 1;
        }
        i += 1;
    }
    out.push(&line[start..]);
    out
}

fn split_fixed_width_ws_row<'a>(line: &'a [u8], widths: &[u8]) -> Option<Vec<&'a [u8]>> {
    let mut out = Vec::with_capacity(widths.len());
    let mut pos = 0usize;
    for (idx, &w) in widths.iter().enumerate() {
        if idx > 0 {
            if line.get(pos) != Some(&b' ') {
                return None;
            }
            pos += 1;
        }
        let end = pos.checked_add(w as usize)?;
        if end > line.len() {
            return None;
        }
        out.push(&line[pos..end]);
        pos = end;
    }
    if pos != line.len() {
        return None;
    }
    Some(out)
}

/// Lift an arbitrary real-world delimited or fixed-width text table using a pre-inferred `GeneralTableSchema`
/// template (with empty `exc_bytes`), populating exact sparse exception tables and verifying 100% bit-exactness!
pub fn lift_general_table(
    input: &[u8],
    template: &GeneralTableSchema,
) -> Result<(GeneralTableSchema, Vec<Vec<u8>>), ArchiveError> {
    let m = template.cols.len();
    if m == 0 || m > MAX_CHANNELS || template.col_order.len() != m {
        return Err(ArchiveError::InvalidChannelCount(m as u8));
    }
    if !input.starts_with(&template.preamble_bytes) {
        return Err(ArchiveError::SizeMismatch);
    }
    let body = &input[template.preamble_bytes.len()..];
    let body_trimmed = if template.trailing_newline {
        let end = body.len();
        if template.crlf && end >= 2 && body[end - 2] == b'\r' && body[end - 1] == b'\n' {
            &body[..end - 2]
        } else if end >= 1 && body[end - 1] == b'\n' {
            &body[..end - 1]
        } else {
            return Err(ArchiveError::SizeMismatch);
        }
    } else {
        body
    };
    if body_trimmed.is_empty() {
        return Err(ArchiveError::SizeMismatch);
    }

    // Map original file column index -> channel index
    let mut file_to_ch = vec![0usize; m];
    let mut file_pad_widths = vec![0u8; m];
    for (ch_idx, &file_col) in template.col_order.iter().enumerate() {
        let fc = file_col as usize;
        if fc >= m {
            return Err(ArchiveError::InvalidHeaderField);
        }
        file_to_ch[fc] = ch_idx;
        file_pad_widths[fc] = template.cols[ch_idx].pad_width;
    }

    let mut channels: Vec<Vec<u8>> = (0..m).map(|_| Vec::new()).collect();
    let mut excs: Vec<Vec<(usize, Vec<u8>)>> = (0..m).map(|_| Vec::new()).collect();

    let mut row_idx = 0usize;
    let mut start = 0usize;
    while start <= body_trimmed.len() {
        let next_nl = body_trimmed[start..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|rel| start + rel);
        let (line_end, next_start) = match next_nl {
            Some(nl) => {
                let le = if template.crlf && nl > start && body_trimmed[nl - 1] == b'\r' {
                    nl - 1
                } else {
                    nl
                };
                (le, nl + 1)
            }
            None => (body_trimmed.len(), body_trimmed.len() + 1),
        };
        let line = &body_trimmed[start..line_end];
        let toks = if template.fixed_width_ws {
            split_fixed_width_ws_row(line, &file_pad_widths).ok_or(ArchiveError::SizeMismatch)?
        } else {
            split_delimited_row(line, template.delimiter)
        };
        if toks.len() != m {
            return Err(ArchiveError::SizeMismatch);
        }

        for (file_col, tok) in toks.iter().enumerate() {
            let ch_idx = file_to_ch[file_col];
            let desc = &template.cols[ch_idx];
            match desc.kind {
                TableColKind::RawStringCol => {
                    if tok.contains(&0u8) {
                        // RawStringCol uses 0x00 separator; route rare NUL-containing cell to exceptions
                        // and omit it from the channel stream (eliminating exception-slot smuggling).
                        excs[ch_idx].push((row_idx, tok.to_vec()));
                    } else {
                        channels[ch_idx].extend_from_slice(tok);
                        channels[ch_idx].push(0u8);
                    }
                }
                _ => {
                    if let Some(val) = parse_cell_numeric(tok, desc) {
                        match desc.kind.elem_width() {
                            4 => channels[ch_idx].extend_from_slice(&(val as i32).to_le_bytes()),
                            8 => channels[ch_idx].extend_from_slice(&val.to_le_bytes()),
                            _ => return Err(ArchiveError::InvalidHeaderField),
                        }
                    } else {
                        // Omit exception rows from numeric channel length (`n_valid = n_rows - n_exc`, BUG-NEW-SEC-09).
                        excs[ch_idx].push((row_idx, tok.to_vec()));
                    }
                }
            }
        }
        row_idx += 1;
        start = next_start;
    }

    let mut schema = template.clone();
    schema.num_rows = row_idx;
    for ch_idx in 0..m {
        schema.cols[ch_idx].exc_bytes = encode_exceptions(&excs[ch_idx]);
    }

    // Strict bit-exact safety verification!
    let verify = unlift_general_table(&schema, &channels, input.len())?;
    if verify != input {
        return Err(ArchiveError::SizeMismatch);
    }
    Ok((schema, channels))
}

/// Reconstruct exact original text table bytes from `GeneralTableSchema` + decoded channels (`#![no_std]`).
pub fn unlift_general_table(
    schema: &GeneralTableSchema,
    channels: &[Vec<u8>],
    expected_len: usize,
) -> Result<Vec<u8>, ArchiveError> {
    let exc_budget = expected_len.saturating_mul(16).saturating_add(4 * 1024 * 1024);
    let (decoded_excs, _) = decode_table_exceptions(schema, exc_budget)?;
    unlift_general_table_with_excs(schema, channels, &decoded_excs, expected_len)
}

/// Reconstruct exact original text table bytes using pre-decoded, budget-verified exception tables.
#[inline(never)]
pub fn unlift_general_table_with_excs(
    schema: &GeneralTableSchema,
    channels: &[Vec<u8>],
    decoded_excs: &[Vec<(usize, Vec<u8>)>],
    expected_len: usize,
) -> Result<Vec<u8>, ArchiveError> {
    let m = channels.len();
    if m == 0
        || m > MAX_CHANNELS
        || schema.cols.len() != m
        || schema.col_order.len() != m
        || decoded_excs.len() != m
    {
        return Err(ArchiveError::InvalidChannelCount(m as u8));
    }

    // Build file_col -> ch_idx lookup + validate exact `n_valid = num_rows - n_exc` numeric lengths
    let mut file_to_ch = vec![0usize; m];
    for (ch_idx, &fc) in schema.col_order.iter().enumerate() {
        file_to_ch[fc as usize] = ch_idx;
    }

    let mut exc_cursors: Vec<usize> = vec![0usize; m];
    let mut raw_str_pos: Vec<usize> = vec![0usize; m];
    let mut num_cursors: Vec<usize> = vec![0usize; m];

    for ch_idx in 0..m {
        let desc = &schema.cols[ch_idx];
        let w = desc.kind.elem_width() as usize;
        let n_exc = decoded_excs[ch_idx].len();
        if n_exc > schema.num_rows {
            return Err(ArchiveError::SizeMismatch);
        }
        if desc.kind != TableColKind::RawStringCol {
            let n_valid = schema.num_rows - n_exc;
            let exp_ch_len = n_valid.checked_mul(w).ok_or(ArchiveError::SizeMismatch)?;
            if channels[ch_idx].len() != exp_ch_len {
                return Err(ArchiveError::SizeMismatch);
            }
        }
    }

    let mut out = Vec::with_capacity(expected_len.min(64 * 1024));
    out.extend_from_slice(&schema.preamble_bytes);
    if out.len() > expected_len {
        return Err(ArchiveError::SizeMismatch);
    }

    let sep = if schema.fixed_width_ws {
        b' '
    } else {
        schema.delimiter
    };

    for r in 0..schema.num_rows {
        for file_col in 0..m {
            if file_col > 0 {
                out.push(sep);
            }
            let ch_idx = file_to_ch[file_col];
            let desc = &schema.cols[ch_idx];
            let exc_list = &decoded_excs[ch_idx];
            let cur = exc_cursors[ch_idx];
            let has_exc = cur < exc_list.len() && exc_list[cur].0 == r;

            if has_exc {
                out.extend_from_slice(&exc_list[cur].1);
                exc_cursors[ch_idx] = cur + 1;
            } else if desc.kind == TableColKind::RawStringCol {
                let p = raw_str_pos[ch_idx];
                let ch = &channels[ch_idx];
                let rel_nul = ch
                    .get(p..)
                    .and_then(|sl| sl.iter().position(|&b| b == 0))
                    .ok_or(ArchiveError::SizeMismatch)?;
                let cell = &ch[p..p + rel_nul];
                if schema.fixed_width_ws && cell.len() != desc.pad_width as usize {
                    return Err(ArchiveError::SizeMismatch);
                }
                raw_str_pos[ch_idx] = p + rel_nul + 1;
                out.extend_from_slice(cell);
            } else {
                let ch = &channels[ch_idx];
                let elem_idx = num_cursors[ch_idx];
                num_cursors[ch_idx] = elem_idx + 1;
                let val: i64 = match desc.kind.elem_width() {
                    4 => {
                        let off = elem_idx * 4;
                        i32::from_le_bytes([ch[off], ch[off + 1], ch[off + 2], ch[off + 3]]) as i64
                    }
                    8 => {
                        let off = elem_idx * 8;
                        i64::from_le_bytes([
                            ch[off],
                            ch[off + 1],
                            ch[off + 2],
                            ch[off + 3],
                            ch[off + 4],
                            ch[off + 5],
                            ch[off + 6],
                            ch[off + 7],
                        ])
                    }
                    _ => return Err(ArchiveError::InvalidHeaderField),
                };
                format_numeric_cell(val, desc, &mut out);
            }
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
        if out.len() > expected_len {
            return Err(ArchiveError::SizeMismatch);
        }
    }

    // Strict canonical consumption checks (BUG-NEW-SEC-09): zero unconsumed tail bytes or unused exceptions!
    for ch_idx in 0..m {
        if exc_cursors[ch_idx] != decoded_excs[ch_idx].len() {
            return Err(ArchiveError::TrailingBytes);
        }
        let desc = &schema.cols[ch_idx];
        if desc.kind == TableColKind::RawStringCol {
            if raw_str_pos[ch_idx] != channels[ch_idx].len() {
                return Err(ArchiveError::TrailingBytes);
            }
        } else {
            let consumed = num_cursors[ch_idx]
                .checked_mul(desc.kind.elem_width() as usize)
                .ok_or(ArchiveError::SizeMismatch)?;
            if consumed != channels[ch_idx].len() {
                return Err(ArchiveError::TrailingBytes);
            }
        }
    }

    if out.len() != expected_len {
        return Err(ArchiveError::SizeMismatch);
    }
    Ok(out)
}
