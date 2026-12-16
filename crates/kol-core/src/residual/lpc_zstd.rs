//! Optional Zstandard residual codec (`0x07 MOD_DELTA_ZSTD`) and `zstd-codec` / `zstd-decode` helpers.

#[cfg(feature = "zstd-codec")]
use alloc::vec;
#[cfg(any(feature = "zstd-decode", feature = "zstd-codec"))]
use alloc::vec::Vec;

#[cfg(feature = "zstd-codec")]
use super::zigzag_signed_for_width;
#[cfg(any(feature = "zstd-decode", feature = "zstd-codec"))]
use super::{add_signed_at, unzigzag_signed_for_width, wrap_signed, ResidualError};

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
pub(super) fn encode_mod_delta_zstd(residuals: &[i64], elem_width: u8, level: i32) -> Option<Vec<u8>> {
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
pub(super) fn decode_apply_mod_delta_zstd(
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
