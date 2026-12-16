//! Byte-aligned 12-bit rANS encoder and decoder (v1 standard + v2 compact header).

use alloc::boxed::Box;
use alloc::vec::Vec;

use super::{ResidualError, RANS_L, RANS_SCALE, RANS_SCALE_BITS};
use crate::varint::{decode_u64, encode_u64};

// ==================== BYTE-ALIGNED rANS (v1 STANDARD + v2 COMPACT) ====================

/// Normalize symbol counts into frequencies summing strictly to `RANS_SCALE` (4096),
/// with every present symbol guaranteed `freq >= 1`, using pure-integer `#![no_std]`
/// min-KL greedy scaling (`PERF-BUG-01`: Pade [1/1] exact `u128` cross-multiply).
pub(super) fn build_scaled_freqs(data: &[u8]) -> ([u16; 256], [u16; 256], usize) {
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

pub(super) fn rans_encode_core(data: &[u8], freqs: &[u16; 256], cum: &[u16; 256], out: &mut Vec<u8>) {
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
pub(super) struct RansDecoder<'a> {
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

    pub(super) fn new_v1(payload: &'a [u8], max_out_bytes: usize) -> Result<Self, ResidualError> {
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

    pub(super) fn new_compact(payload: &'a [u8], max_out_bytes: usize) -> Result<Self, ResidualError> {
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
    pub(super) fn remaining(&self) -> usize {
        self.remaining
    }

    #[inline]
    pub(super) fn next_byte(&mut self) -> Result<u8, ResidualError> {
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
    pub(super) fn decode_varint_u64(&mut self) -> Result<u64, ResidualError> {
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

    pub(super) fn finish(self) -> Result<(), ResidualError> {
        if self.remaining != 0 || self.state != RANS_L || self.pos != self.payload.len() {
            return Err(ResidualError::CorruptStream);
        }
        Ok(())
    }

    pub(super) fn decode_all(mut self) -> Result<Vec<u8>, ResidualError> {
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
