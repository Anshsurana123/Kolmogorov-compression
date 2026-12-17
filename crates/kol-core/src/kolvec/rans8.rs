//! 8-way interleaved 12-bit rANS (`0x0B VEC_RANS8`) with split-escape overflow coding.

use alloc::boxed::Box;
use alloc::vec::Vec;

use super::bitpack::{apply_exceptions_chunk, encode_exceptions_chunk};
use super::{zz_dec_w, zz_enc_w, RANS_L, RANS_SCALE, RANS_SCALE_BITS, VEC_LEN};
use crate::residual::{decode_rans_compact_table, encode_rans_compact_table, ResidualError};
use crate::varint::{decode_u64, encode_u64};

// ==================== 1. 8-WAY INTERLEAVED rANS (`0x0B VEC_RANS8`) ====================

/// Encode a chunk of `n` signed residuals using 8-Way Interleaved rANS (`0x0B`) + split-escape.
pub fn encode_vec_rans8_chunk(
    residuals: &[i64],
    elem_width: u8,
    exceptions: &[(usize, i64)],
) -> Vec<u8> {
    let n = residuals.len();
    let mut tags = Vec::with_capacity(n);
    let mut escapes = Vec::new();
    for &r in residuals {
        let u = zz_enc_w(r, elem_width);
        if elem_width == 1 {
            tags.push(u as u8);
        } else if u < 255 {
            tags.push(u as u8);
        } else {
            tags.push(255u8);
            encode_u64(u - 255, &mut escapes);
        }
    }

    let mut freqs = [0u32; 256];
    let mut counts = [0u64; 256];
    for &t in &tags {
        counts[t as usize] += 1;
    }
    let mut active = 0usize;
    for &c in &counts {
        if c > 0 {
            active += 1;
        }
    }
    let mut out = Vec::new();
    let flags: u8 = if !exceptions.is_empty() { 1 } else { 0 };
    out.push(flags);

    if n == 0 {
        return out;
    }
    if active == 0 {
        return out;
    }

    // Scale counts to sum = RANS_SCALE (4096) with >= 1 per active symbol
    let total = n as u64;
    let mut sum = 0u32;
    let mut max_sym = 0usize;
    for s in 0..256 {
        if counts[s] > 0 {
            let f = ((counts[s] as u128 * RANS_SCALE as u128) / total as u128) as u32;
            freqs[s] = f.max(1);
            sum += freqs[s];
            if counts[s] > counts[max_sym] {
                max_sym = s;
            }
        }
    }
    while sum < RANS_SCALE {
        freqs[max_sym] += 1;
        sum += 1;
    }
    while sum > RANS_SCALE {
        // Decrement largest freq > 1
        let mut best = max_sym;
        let mut best_f = 0u32;
        for s in 0..256 {
            if freqs[s] > best_f && freqs[s] > 1 {
                best_f = freqs[s];
                best = s;
            }
        }
        freqs[best] -= 1;
        sum -= 1;
    }

    let mut cum = [0u32; 256];
    let mut acc = 0u32;
    for s in 0..256 {
        cum[s] = acc;
        acc += freqs[s];
    }

    // Encode 8 independent rANS lanes in reverse order!
    let mut states = [RANS_L; 8];
    let mut rev_bytes: Vec<u8> = Vec::with_capacity(n);
    for idx in (0..n).rev() {
        let lane = idx & 7;
        let sym = tags[idx] as usize;
        let f = freqs[sym];
        let start = cum[sym];
        let mut st = states[lane];
        let max_st = ((RANS_L >> RANS_SCALE_BITS) << 8) * f;
        while st >= max_st {
            rev_bytes.push((st & 0xFF) as u8);
            st >>= 8;
        }
        states[lane] = ((st / f) << RANS_SCALE_BITS) + (st % f) + start;
    }

    // Wire format: compact freq table + 8x u32 LE states + len(stream) + stream + escapes + exceptions
    encode_rans_compact_table(&freqs, &mut out);
    for &st in &states {
        out.extend_from_slice(&st.to_le_bytes());
    }
    rev_bytes.reverse();
    encode_u64(rev_bytes.len() as u64, &mut out);
    out.extend_from_slice(&rev_bytes);

    if elem_width > 1 {
        encode_u64(escapes.len() as u64, &mut out);
        out.extend_from_slice(&escapes);
    }
    if !exceptions.is_empty() {
        encode_exceptions_chunk(exceptions, elem_width, &mut out);
    }
    out
}

/// 8-Way Interleaved rANS streaming block decoder (decodes 64 elements per call at high IPC!).
pub struct VecRans8Dec<'a> {
    sym_freq: [u16; 256],
    sym_start: [u16; 256],
    slot_to_sym: Box<[u8; 4096]>,
    states: [u32; 8],
    stream: &'a [u8],
    pos: usize,
    escapes: &'a [u8],
    esc_pos: usize,
    exc_slice: &'a [u8],
    elem_width: u8,
}

impl<'a> VecRans8Dec<'a> {
    pub fn new(payload: &'a [u8], n: usize, elem_width: u8) -> Result<Self, ResidualError> {
        let mut p = 0usize;
        let flags = *payload.get(p).ok_or(ResidualError::CorruptStream)?;
        p += 1;
        if flags > 1 {
            return Err(ResidualError::CorruptStream);
        }
        if n == 0 {
            if p != payload.len() {
                return Err(ResidualError::CorruptStream);
            }
            return Ok(Self {
                sym_freq: [0; 256],
                sym_start: [0; 256],
                slot_to_sym: Box::new([0u8; 4096]),
                states: [RANS_L; 8],
                stream: &[],
                pos: 0,
                escapes: &[],
                esc_pos: 0,
                exc_slice: &[],
                elem_width,
            });
        }

        let freqs = decode_rans_compact_table(payload, &mut p)?;
        let mut sym_freq = [0u16; 256];
        let mut sym_start = [0u16; 256];
        let mut slot_to_sym = Box::new([0u8; 4096]);
        let mut acc = 0usize;
        for s in 0..256 {
            let f = freqs[s] as usize;
            sym_freq[s] = f as u16;
            sym_start[s] = acc as u16;
            for slot in acc..acc + f {
                slot_to_sym[slot] = s as u8;
            }
            acc += f;
        }

        if p.checked_add(32).map_or(true, |e| e > payload.len()) {
            return Err(ResidualError::CorruptStream);
        }
        let mut states = [0u32; 8];
        for lane in 0..8 {
            let o = p + lane * 4;
            states[lane] = u32::from_le_bytes([
                payload[o],
                payload[o + 1],
                payload[o + 2],
                payload[o + 3],
            ]);
            if states[lane] < RANS_L {
                return Err(ResidualError::CorruptStream);
            }
        }
        p += 32;

        let s_len = usize::try_from(decode_u64(payload, &mut p).map_err(|_| ResidualError::CorruptStream)?)
            .map_err(|_| ResidualError::CorruptStream)?;
        let s_end = p.checked_add(s_len).ok_or(ResidualError::CorruptStream)?;
        let stream = payload.get(p..s_end).ok_or(ResidualError::CorruptStream)?;
        p = s_end;

        let escapes = if elem_width > 1 {
            let e_len = usize::try_from(decode_u64(payload, &mut p).map_err(|_| ResidualError::CorruptStream)?)
                .map_err(|_| ResidualError::CorruptStream)?;
            let e_end = p.checked_add(e_len).ok_or(ResidualError::CorruptStream)?;
            let es = payload.get(p..e_end).ok_or(ResidualError::CorruptStream)?;
            p = e_end;
            es
        } else {
            &[]
        };

        let exc_slice = if (flags & 1) != 0 {
            &payload[p..]
        } else {
            if p != payload.len() {
                return Err(ResidualError::CorruptStream);
            }
            &[]
        };

        Ok(Self {
            sym_freq,
            sym_start,
            slot_to_sym,
            states,
            stream,
            pos: 0,
            escapes,
            esc_pos: 0,
            exc_slice,
            elem_width,
        })
    }

    /// Decode `cnt <= 64` signed residuals into `dst` using 8-way interleaved rANS!
    #[inline]
    pub fn decode_block(&mut self, cnt: usize, dst: &mut [i64; VEC_LEN]) -> Result<(), ResidualError> {
        let mut tags = [0u8; VEC_LEN];
        let mut st = self.states;
        let stream = self.stream;
        let mut pos = self.pos;
        let slen = stream.len();
        let lut = &*self.slot_to_sym;
        let sf = &self.sym_freq;
        let ss = &self.sym_start;

        // Fast 8-lane unrolled loop: hoist bounds check (`pos + 24 <= slen`) out of inner 8-lane step!
        let full8 = cnt & !7;
        let mut base = 0usize;
        while base < full8 {
            if pos + 24 <= slen {
                let win = &stream[pos..pos + 24];
                let mut wpos = 0usize;
                for lane in 0..8 {
                    let s = st[lane];
                    let slot = (s & 0xFFF) as usize;
                    let sym = lut[slot];
                    let f = sf[sym as usize] as u32;
                    let start = ss[sym as usize] as u32;
                    let mut ns = f.wrapping_mul(s >> RANS_SCALE_BITS).wrapping_add(slot as u32 - start);
                    if ns < RANS_L {
                        ns = (ns << 8) | (win[wpos] as u32);
                        wpos += 1;
                        if ns < RANS_L {
                            ns = (ns << 8) | (win[wpos] as u32);
                            wpos += 1;
                        }
                    }
                    st[lane] = ns;
                    tags[base + lane] = sym;
                }
                pos += wpos;
            } else {
                for lane in 0..8 {
                    let s = st[lane];
                    let slot = (s & 0xFFF) as usize;
                    let sym = lut[slot];
                    let f = sf[sym as usize] as u32;
                    let start = ss[sym as usize] as u32;
                    let mut ns = f.wrapping_mul(s >> RANS_SCALE_BITS).wrapping_add(slot as u32 - start);
                    while ns < RANS_L {
                        if pos >= slen {
                            return Err(ResidualError::CorruptStream);
                        }
                        ns = (ns << 8) | (stream[pos] as u32);
                        pos += 1;
                    }
                    st[lane] = ns;
                    tags[base + lane] = sym;
                }
            }
            base += 8;
        }
        // Tail < 8
        for idx in full8..cnt {
            let lane = idx & 7;
            let s = st[lane];
            let slot = (s & 0xFFF) as usize;
            let sym = lut[slot];
            let f = sf[sym as usize] as u32;
            let start = ss[sym as usize] as u32;
            let mut ns = f.wrapping_mul(s >> RANS_SCALE_BITS).wrapping_add(slot as u32 - start);
            while ns < RANS_L {
                if pos >= slen {
                    return Err(ResidualError::CorruptStream);
                }
                ns = (ns << 8) | (stream[pos] as u32);
                pos += 1;
            }
            st[lane] = ns;
            tags[idx] = sym;
        }
        self.states = st;
        self.pos = pos;

        // Branchless SIMD fast path when no escape tags (255) occur!
        let mut any_esc = false;
        if self.elem_width > 1 {
            let mut or_eq = 0u8;
            for j in 0..VEC_LEN {
                if tags[j] == 255 {
                    or_eq = 1;
                }
            }
            any_esc = or_eq != 0;
        }
        if !any_esc {
            for j in 0..VEC_LEN {
                let u = tags[j] as u64;
                dst[j] = ((u >> 1) as i64) ^ -((u & 1) as i64);
            }
        } else {
            for j in 0..cnt {
                let t = tags[j];
                let u = if t < 255 {
                    t as u64
                } else {
                    let extra = decode_u64(self.escapes, &mut self.esc_pos)
                        .map_err(|_| ResidualError::CorruptStream)?;
                    extra.checked_add(255).ok_or(ResidualError::CorruptStream)?
                };
                dst[j] = zz_dec_w(u, self.elem_width)?;
            }
            for j in cnt..VEC_LEN {
                dst[j] = 0;
            }
        }
        Ok(())
    }

    pub fn finish(self, out_chunk: &mut [u8], elem_count: usize) -> Result<(), ResidualError> {
        if self.pos != self.stream.len() || self.esc_pos != self.escapes.len() {
            return Err(ResidualError::CorruptStream);
        }
        for &s in &self.states {
            if s != RANS_L {
                return Err(ResidualError::CorruptStream);
            }
        }
        if !self.exc_slice.is_empty() {
            apply_exceptions_chunk(self.exc_slice, out_chunk, elem_count, self.elem_width)?;
        }
        Ok(())
    }
}
