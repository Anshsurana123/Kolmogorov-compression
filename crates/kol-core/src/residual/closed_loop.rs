//! Archive v3+ closed-loop streaming residual codecs (`0x08 CL_ADAPTIVE_RICE_RANS`,
//! `0x09 CL_MULTI_CTX_RANS`, `0x0A CL_RANGE_DIST`) and `StepHost` adapters.

use alloc::vec::Vec;

use super::codecs::{
    decode_apply_exception_patch, encode_overflow_section, parse_overflow_section,
    read_elem_signed_le, take_res_slice, SplitOverflow,
};
use super::rans::{rans_encode_compact, RansDecoder};
use super::{
    unzigzag_signed_for_width, wrap_signed, zigzag_signed_for_width, ResidualCodec, ResidualError,
};
use crate::varint::{decode_u64, encode_u64, zigzag_decode_i64, zigzag_encode_i64};
use crate::vm::{StepHost, VmError};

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
