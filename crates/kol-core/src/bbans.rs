//! Bit-Back Variational Algorithmic Compression (`BB-ANS` + `KolVM-CL`, Codec `0x0D`, Archive v5).
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero-FPU, 100% deterministic across x86-64 and Wasm32.
//!
//! Mathematical Foundation (Townsend et al., ICLR 2019 — *Bits-Back with Asymmetric Numeral Systems*):
//! Given a parameterized `KolVM-CL` predictor `pred_prog` with `k` quantized parameters `theta[0..k]`
//! and a deterministic integer posterior estimator `post_prog` computing `(mu_q, sigma_q) = Q(x_b)`:
//! - **Encoder (blocks `B-1` down to `0`, LIFO `RansStack`):**
//!   - Block `B-1` (bootstrap): pushes residuals `r` and MAP parameters `theta` onto the stack.
//!   - Blocks `b = B-2 .. 0`:
//!     1. Runs `post_prog(x_b)` -> exact deterministic `(mu_q, sigma_q)`.
//!     2. **POPS** noisy parameters `theta_tilde ~ q(theta | x_b)` from `RansStack` (recovering `H(q)` bits!).
//!     3. Runs `pred_prog(theta_tilde)` to record causal residuals `r_0..r_{n-1}`.
//!     4. **PUSHES** `r_{n-1}..r_0` onto `RansStack` under the adaptive Rice-rANS likelihood `p(x_b | theta_tilde)`.
//!     5. **PUSHES** `theta_tilde[k-1..0]` onto `RansStack` under prior `p(theta) = DiscLaplace(0, prior_scale)`.
//! - **Decoder (blocks `0` to `B-1`, exact inverse):**
//!   - Blocks `b = 0 .. B-2`:
//!     1. **POPS** `theta_tilde[0..k]` under prior `p(theta)` into `mem[0..k]`.
//!     2. Runs `pred_prog(theta_tilde)` popping `r_0..r_{n-1}` -> reconstructs bit-exact `x_b`.
//!     3. Runs `post_prog(x_b)` -> exact same `(mu_q, sigma_q)`.
//!     4. **PUSHES** `theta_tilde[k-1..0]` back onto `RansStack` under `q(theta | x_b)`.
//!   - Block `B-1`: pops `theta` under prior `p(theta)`, decodes `x_{B-1}`, verifies final stack state == `RANS_L`
//!     and zero non-canonical trailing bytes!

use alloc::vec;
use alloc::vec::Vec;

use crate::residual::{ClPredRecorder, ResidualError};
use crate::varint::{
    decode_u64, encode_u64, zigzag_decode_i16, zigzag_decode_i32, zigzag_decode_i64,
    zigzag_decode_i8, zigzag_encode_i16, zigzag_encode_i32, zigzag_encode_i64, zigzag_encode_i8,
};
use crate::vm::{execute_vm_with_io_mem, StepHost, VmError, VmLimits};

pub const BB_RANS_SCALE_BITS: u32 = 12;
pub const BB_RANS_SCALE: u32 = 1 << BB_RANS_SCALE_BITS; // 4096
pub const BB_RANS_L: u32 = 1 << 23; // 0x0080_0000
pub const BB_MAX_PARAMS: usize = 256;
pub const BB_MAX_SCALE: u32 = 2048;

/// Exact bijective LIFO byte-renormalized 12-bit rANS stack (`state in [RANS_L, RANS_L << 8)`).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RansStack {
    pub state: u32,
    pub buf: Vec<u8>,
    pub init_pad_bytes: usize,
}

impl RansStack {
    pub fn new() -> Self {
        Self {
            state: BB_RANS_L,
            buf: Vec::new(),
            init_pad_bytes: 0,
        }
    }

    pub fn from_wire(state: u32, buf: Vec<u8>, init_pad_bytes: usize) -> Result<Self, ResidualError> {
        if state < BB_RANS_L || state >= (BB_RANS_L << 8) {
            return Err(ResidualError::CorruptStream);
        }
        Ok(Self {
            state,
            buf,
            init_pad_bytes,
        })
    }

    /// Bijective LIFO push of a symbol with cumulative interval `[start, start + freq)` in `0..4096`.
    #[inline]
    pub fn push_cdf(&mut self, start: u32, freq: u32) {
        debug_assert!(freq >= 1 && start + freq <= BB_RANS_SCALE);
        let x_max = ((BB_RANS_L >> BB_RANS_SCALE_BITS) << 8) * freq;
        while self.state >= x_max {
            self.buf.push((self.state & 0xFF) as u8);
            self.state >>= 8;
        }
        self.state = ((self.state / freq) << BB_RANS_SCALE_BITS) + (self.state % freq) + start;
    }

    /// Bijective LIFO pop for a uniform distribution over `0..n` (`1 <= n <= 2048`).
    /// During encoding (`allow_pad = true`), pulls deterministic `0x00` bytes if the initial stack is shallow.
    #[inline]
    pub fn pop_unif(&mut self, n: u32, allow_pad: bool) -> Result<u32, ResidualError> {
        if n == 0 || n > BB_MAX_SCALE {
            return Err(ResidualError::CorruptStream);
        }
        if n == 1 {
            return Ok(0);
        }
        let slot = self.state & (BB_RANS_SCALE - 1);
        let sym = ((slot + 1) * n - 1) / BB_RANS_SCALE;
        let start = (sym * BB_RANS_SCALE) / n;
        let end = ((sym + 1) * BB_RANS_SCALE) / n;
        let freq = end - start;
        self.state = freq * (self.state >> BB_RANS_SCALE_BITS) + slot - start;
        self.renorm_pop(allow_pad)?;
        Ok(sym)
    }

    /// Bijective LIFO push for a uniform distribution over `0..n` (`1 <= n <= 2048`).
    #[inline]
    pub fn push_unif(&mut self, sym: u32, n: u32) {
        debug_assert!(n >= 1 && n <= BB_MAX_SCALE && sym < n);
        if n == 1 {
            return;
        }
        let start = (sym * BB_RANS_SCALE) / n;
        let end = ((sym + 1) * BB_RANS_SCALE) / n;
        self.push_cdf(start, end - start);
    }

    /// Bijective LIFO pop from a 16-symbol frequency table (`sum == 4096`, all `freq >= 1`).
    #[inline]
    pub fn pop_table16(
        &mut self,
        freqs: &[u16; 16],
        starts: &[u16; 16],
        allow_pad: bool,
    ) -> Result<u8, ResidualError> {
        let slot = self.state & (BB_RANS_SCALE - 1);
        let mut sym = 15u8;
        for s in 0..16usize {
            let st = starts[s] as u32;
            let fr = freqs[s] as u32;
            if slot >= st && slot < st + fr {
                sym = s as u8;
                self.state = fr * (self.state >> BB_RANS_SCALE_BITS) + slot - st;
                self.renorm_pop(allow_pad)?;
                return Ok(sym);
            }
        }
        let st = starts[sym as usize] as u32;
        let fr = freqs[sym as usize] as u32;
        self.state = fr * (self.state >> BB_RANS_SCALE_BITS) + slot - st;
        self.renorm_pop(allow_pad)?;
        Ok(sym)
    }

    #[inline]
    fn renorm_pop(&mut self, allow_pad: bool) -> Result<(), ResidualError> {
        while self.state < BB_RANS_L {
            let b = match self.buf.pop() {
                Some(b) => b,
                None if allow_pad => {
                    self.init_pad_bytes += 1;
                    0u8
                }
                None => return Err(ResidualError::CorruptStream),
            };
            self.state = (self.state << 8) | (b as u32);
        }
        Ok(())
    }

    /// Geometric quotient table: `P(q) = 2^{-(q+1)}` for `q = 0..=10`, escape `q = 11` has freq `2` (`sum = 4096`).
    #[inline]
    fn geom_start_freq(q: u8) -> (u32, u32) {
        if q < 11 {
            let freq = 2048u32 >> (q as u32);
            let start = 4096 - (freq << 1);
            (start, freq)
        } else {
            (4094, 2)
        }
    }

    #[inline]
    fn pop_geom_tag(&mut self, allow_pad: bool) -> Result<u8, ResidualError> {
        let slot = self.state & (BB_RANS_SCALE - 1);
        let q: u8 = if slot >= 4094 {
            11
        } else {
            let rem = 4095 - slot; // in 2..=4095
            (11u32 - (31 - rem.leading_zeros())) as u8
        };
        let (start, freq) = Self::geom_start_freq(q);
        self.state = freq * (self.state >> BB_RANS_SCALE_BITS) + slot - start;
        self.renorm_pop(allow_pad)?;
        Ok(q)
    }

    /// Push signed `val` under zero-FPU `DiscreteLaplace(center, scale)` (`1 <= scale <= 2048`).
    #[inline(never)]
    pub fn push_laplace_i64(&mut self, val: i64, center: i64, scale: u32) {
        let s = scale.clamp(1, BB_MAX_SCALE);
        let delta = val.wrapping_sub(center);
        let u = zigzag_encode_i64(delta);
        let q = u / (s as u64);
        let r = (u % (s as u64)) as u32;
        if q >= 11 {
            // Bijective base-15 nibbles (0..14 represent digits 1..15) terminated by 15 -> 100% exact bijection!
            let mut extra = q - 11;
            let mut nibs = [0u32; 20];
            let mut n = 0usize;
            while extra > 0 {
                extra -= 1;
                nibs[n] = (extra % 15) as u32;
                extra /= 15;
                n += 1;
            }
            // Pop reads nibbles LSB-first until 15 -> push 15 first, then nibs[n-1..0]!
            self.push_unif(15, 16);
            for i in (0..n).rev() {
                self.push_unif(nibs[i], 16);
            }
        }
        self.push_unif(r, s);
        let q_tag = q.min(11) as u8;
        let (st, fr) = Self::geom_start_freq(q_tag);
        self.push_cdf(st, fr);
    }

    /// Pop signed `val` under zero-FPU `DiscreteLaplace(center, scale)` (`1 <= scale <= 2048`).
    #[inline(never)]
    pub fn pop_laplace_i64(
        &mut self,
        center: i64,
        scale: u32,
        allow_pad: bool,
    ) -> Result<i64, ResidualError> {
        let s = scale.clamp(1, BB_MAX_SCALE);
        let q_tag = self.pop_geom_tag(allow_pad)?;
        let r = self.pop_unif(s, allow_pad)?;
        let q: u64 = if q_tag < 11 {
            q_tag as u64
        } else {
            let mut extra = 0u64;
            let mut mult = 1u64;
            let mut count = 0usize;
            loop {
                let nib = self.pop_unif(16, allow_pad)?;
                if nib == 15 {
                    break;
                }
                let digit = (nib as u64) + 1;
                extra = extra
                    .checked_add(digit.checked_mul(mult).ok_or(ResidualError::CorruptStream)?)
                    .ok_or(ResidualError::CorruptStream)?;
                mult = mult.saturating_mul(15);
                count += 1;
                if count > 18 {
                    return Err(ResidualError::CorruptStream);
                }
            }
            11u64.checked_add(extra).ok_or(ResidualError::CorruptStream)?
        };
        let u = q
            .checked_mul(s as u64)
            .and_then(|v| v.checked_add(r as u64))
            .ok_or(ResidualError::CorruptStream)?;
        let delta = zigzag_decode_i64(u);
        Ok(center.wrapping_add(delta))
    }

    /// Push one adaptive-Rice residual symbol `(zz_u, k)` onto the unified LIFO stack.
    pub fn push_rice_res(&mut self, zz_u: u64, k: u32, freqs: &[u16; 16], starts: &[u16; 16]) {
        let k_c = k.min(62);
        let q = zz_u >> k_c;
        let rem = if k_c == 0 {
            0u64
        } else {
            zz_u & ((1u64 << k_c) - 1)
        };
        // Pop order: 1) q_tag (table16), 2) if q_tag==15: bijective base-15 nibbles, 3) k LSB bits (low-to-high 8-bit chunks).
        // Push order: exact reverse!
        if k_c > 0 {
            let mut chunks = [(0u32, 0u32); 8];
            let mut nc = 0usize;
            let mut rem_bits = k_c;
            let mut shift = 0u32;
            while rem_bits > 0 {
                let chunk = rem_bits.min(8);
                let v = ((rem >> shift) & ((1u64 << chunk) - 1)) as u32;
                chunks[nc] = (v, 1u32 << chunk);
                nc += 1;
                shift += chunk;
                rem_bits -= chunk;
            }
            for i in (0..nc).rev() {
                self.push_unif(chunks[i].0, chunks[i].1);
            }
        }
        if q >= 15 {
            let mut extra = q - 15;
            let mut nibs = [0u32; 20];
            let mut n = 0usize;
            while extra > 0 {
                extra -= 1;
                nibs[n] = (extra % 15) as u32;
                extra /= 15;
                n += 1;
            }
            self.push_unif(15, 16);
            for i in (0..n).rev() {
                self.push_unif(nibs[i], 16);
            }
        }
        let q_tag = q.min(15) as usize;
        self.push_cdf(starts[q_tag] as u32, freqs[q_tag] as u32);
    }

    /// Pop one adaptive-Rice residual symbol given `k` from the unified LIFO stack.
    pub fn pop_rice_res(
        &mut self,
        k: u32,
        freqs: &[u16; 16],
        starts: &[u16; 16],
    ) -> Result<u64, ResidualError> {
        let k_c = k.min(62);
        let q_tag = self.pop_table16(freqs, starts, false)?;
        let q: u64 = if q_tag < 15 {
            q_tag as u64
        } else {
            let mut extra = 0u64;
            let mut mult = 1u64;
            let mut count = 0usize;
            loop {
                let nib = self.pop_unif(16, false)?;
                if nib == 15 {
                    break;
                }
                let digit = (nib as u64) + 1;
                extra = extra
                    .checked_add(digit.checked_mul(mult).ok_or(ResidualError::CorruptStream)?)
                    .ok_or(ResidualError::CorruptStream)?;
                mult = mult.saturating_mul(15);
                count += 1;
                if count > 18 {
                    return Err(ResidualError::CorruptStream);
                }
            }
            15u64.checked_add(extra).ok_or(ResidualError::CorruptStream)?
        };
        let mut rem = 0u64;
        if k_c > 0 {
            let mut rem_bits = k_c;
            let mut shift = 0u32;
            while rem_bits > 0 {
                let chunk = rem_bits.min(8);
                let v = self.pop_unif(1u32 << chunk, false)? as u64;
                rem |= v << shift;
                shift += chunk;
                rem_bits -= chunk;
            }
        }
        Ok((q << k_c) | rem)
    }
}

#[inline]
fn ctx_to_rice_k(ctx: i64, scale_shift: u8, direct_k: bool) -> u32 {
    let eff = (ctx.max(0) as u64) >> (scale_shift & 0x0F);
    if direct_k {
        (eff as u32).min(62)
    } else if eff <= 1 {
        0
    } else {
        (63 - eff.leading_zeros()).min(62)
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
fn zigzag_for_width(val: i64, elem_width: u8) -> u64 {
    match elem_width {
        1 => zigzag_encode_i8(val as i8) as u64,
        2 => zigzag_encode_i16(val as i16) as u64,
        4 => zigzag_encode_i32(val as i32) as u64,
        _ => zigzag_encode_i64(val),
    }
}

#[inline]
fn unzigzag_for_width(u: u64, elem_width: u8) -> Result<i64, ResidualError> {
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

fn normalize_table16(counts: &[u64; 16]) -> ([u16; 16], [u16; 16]) {
    let total: u64 = counts.iter().sum::<u64>().max(1);
    let mut freqs = [1u16; 16];
    let mut sum = 0u32;
    for i in 0..16 {
        let f = (((counts[i] as u128) * (BB_RANS_SCALE as u128) + (total as u128 / 2))
            / (total as u128)) as u32;
        let fc = f.max(1).min(BB_RANS_SCALE - 15) as u16;
        freqs[i] = fc;
        sum += fc as u32;
    }
    while sum > BB_RANS_SCALE {
        let mut best = 0usize;
        for i in 1..16 {
            if freqs[i] > freqs[best] {
                best = i;
            }
        }
        if freqs[best] <= 1 {
            break;
        }
        freqs[best] -= 1;
        sum -= 1;
    }
    while sum < BB_RANS_SCALE {
        let mut best = 0usize;
        for i in 1..16 {
            if counts[i] > counts[best] {
                best = i;
            }
        }
        freqs[best] += 1;
        sum += 1;
    }
    let mut starts = [0u16; 16];
    let mut acc = 0u16;
    for i in 0..16 {
        starts[i] = acc;
        acc += freqs[i];
    }
    (freqs, starts)
}

/// Configuration for encoding a `0x0D CL_BB_ANS` variational channel.
#[derive(Debug, Clone)]
pub struct BbAnsConfig<'a> {
    pub num_params: usize,
    pub block_elems: usize,
    pub prior_scale: u32,
    pub post_scale: u32,
    pub scale_shift: u8,
    pub direct_k: bool,
    pub disable_bitback: bool,
    pub post_prog: &'a [u8],
}

/// Diagnostic metrics returned by the BB-ANS encoder for transparent empirical accounting.
#[derive(Debug, Clone, Copy, Default)]
pub struct BbAnsStats {
    pub num_blocks: usize,
    pub num_params: usize,
    pub init_pad_bytes: usize,
    pub fuel_used: u64,
    pub payload_bytes: usize,
}

fn run_posterior_vm(
    post_prog: &[u8],
    block_bytes: &[u8],
    elem_width: u8,
    prior_channels: &[Vec<u8>],
    num_params: usize,
    default_post_scale: u32,
    vm_limits: VmLimits,
) -> Result<(Vec<i64>, Vec<u32>, u64), VmError> {
    // Pass `block_bytes` as the last channel in `post_priors` (index = prior_channels.len())!
    let mut post_priors: Vec<Vec<u8>> = Vec::with_capacity(prior_channels.len() + 1);
    for p in prior_channels {
        post_priors.push(p.clone());
    }
    post_priors.push(block_bytes.to_vec());

    let mut io_mem = vec![0i64; num_params * 2];
    let outcome = execute_vm_with_io_mem(
        post_prog,
        block_bytes.len(),
        elem_width,
        &post_priors,
        vm_limits,
        5,
        None,
        &mut io_mem,
    )?;
    let mut mu = Vec::with_capacity(num_params);
    let mut sc = Vec::with_capacity(num_params);
    for j in 0..num_params {
        mu.push(io_mem[j]);
        let raw_s = io_mem[num_params + j];
        let s = if raw_s >= 1 && raw_s <= BB_MAX_SCALE as i64 {
            raw_s as u32
        } else {
            default_post_scale.clamp(1, BB_MAX_SCALE)
        };
        sc.push(s);
    }
    Ok((mu, sc, outcome.fuel_used))
}

struct BbStepDecoder<'a> {
    stack: &'a mut RansStack,
    freqs: &'a [u16; 16],
    starts: &'a [u16; 16],
    scale_shift: u8,
    direct_k: bool,
}

impl<'a> StepHost for BbStepDecoder<'a> {
    fn step_pred(&mut self, pred: i64, ctx: i64, elem_width: u8) -> Result<i64, VmError> {
        let k = ctx_to_rice_k(ctx, self.scale_shift, self.direct_k);
        let zz = self
            .stack
            .pop_rice_res(k, self.freqs, self.starts)
            .map_err(|_| VmError::DomainError)?;
        let res = unzigzag_for_width(zz, elem_width).map_err(|_| VmError::DomainError)?;
        Ok(wrap_signed(pred.wrapping_add(res), elem_width))
    }

    fn step_latent(&mut self, _pred: i64, _ctx: i64) -> Result<i64, VmError> {
        Err(VmError::InvalidOpcode(0x2C))
    }

    fn step_dist(&mut self, _dist_words: &[i64], _out_len: usize) -> Result<i64, VmError> {
        Err(VmError::InvalidOpcode(0x2D))
    }
}

/// Encode a full channel with `0x0D CL_BB_ANS` (Bit-Back Variational rANS + `KolVM-CL`).
pub fn encode_bb_ans_channel(
    ch_data: &[u8],
    elem_width: u8,
    pred_prog: &[u8],
    prior_channels: &[Vec<u8>],
    cfg: &BbAnsConfig<'_>,
    vm_limits: VmLimits,
) -> Result<(Vec<u8>, BbAnsStats), VmError> {
    let w = elem_width as usize;
    if !matches!(w, 1 | 2 | 4 | 8) || ch_data.len() % w != 0 {
        return Err(VmError::DomainError);
    }
    if cfg.num_params == 0 || cfg.num_params > BB_MAX_PARAMS || cfg.block_elems == 0 {
        return Err(VmError::DomainError);
    }
    let total_elems = ch_data.len() / w;
    if total_elems == 0 {
        return Err(VmError::DomainError);
    }
    let num_blocks = (total_elems + cfg.block_elems - 1) / cfg.block_elems;
    let prior_scale = cfg.prior_scale.clamp(1, BB_MAX_SCALE);
    let post_scale = cfg.post_scale.clamp(1, BB_MAX_SCALE);

    // Pass 1: Run deterministic posterior `post_prog` on every block and estimate optimal 16-sym Rice table.
    let mut post_results: Vec<(Vec<i64>, Vec<u32>)> = Vec::with_capacity(num_blocks);
    let mut q_counts = [0u64; 16];
    let mut total_fuel = 0u64;

    for b in 0..num_blocks {
        let start_e = b * cfg.block_elems;
        let end_e = (start_e + cfg.block_elems).min(total_elems);
        let blk = &ch_data[start_e * w..end_e * w];
        let (mu, sc, f_post) = run_posterior_vm(
            cfg.post_prog,
            blk,
            elem_width,
            prior_channels,
            cfg.num_params,
            post_scale,
            vm_limits,
        )?;
        total_fuel = total_fuel.saturating_add(f_post);

        // Estimate residual quotient frequencies using MAP `mu`
        let mut io_mem = mu.clone();
        let mut rec = ClPredRecorder::new(blk, elem_width);
        let out_est = execute_vm_with_io_mem(
            pred_prog,
            blk.len(),
            elem_width,
            prior_channels,
            vm_limits,
            5,
            Some(&mut rec),
            &mut io_mem,
        )?;
        if out_est.output.len() != blk.len() {
            return Err(VmError::OutputLimitExceeded);
        }
        for &(res, ctx) in &rec.pairs {
            let k = ctx_to_rice_k(ctx, cfg.scale_shift, cfg.direct_k);
            let zz = zigzag_for_width(res, elem_width);
            let q_tag = (zz >> k.min(62)).min(15) as usize;
            q_counts[q_tag] += 1;
        }
        post_results.push((mu, sc));
    }

    let (freqs, starts) = normalize_table16(&q_counts);

    // Pass 2: Exact LIFO BB-ANS encoding from last block `B-1` down to `0`!
    let mut stack = RansStack::new();
    for b in (0..num_blocks).rev() {
        let start_e = b * cfg.block_elems;
        let end_e = (start_e + cfg.block_elems).min(total_elems);
        let blk = &ch_data[start_e * w..end_e * w];
        let (ref mu, ref sc) = post_results[b];

        // Last block `B-1` is the bootstrap block (uses exact MAP `mu`, no bit-back pop);
        // Blocks `0..B-1` POP `theta_tilde ~ q(theta | x_b)` directly off `RansStack` (bit-back!)
        // unless `disable_bitback` is set (true Two-Part MDL ablation baseline!).
        let theta_tilde: Vec<i64> = if cfg.disable_bitback || b == num_blocks - 1 {
            mu.clone()
        } else {
            let mut th = Vec::with_capacity(cfg.num_params);
            for j in 0..cfg.num_params {
                let v = stack
                    .pop_laplace_i64(mu[j], sc[j], true)
                    .map_err(|_| VmError::DomainError)?;
                th.push(v);
            }
            th
        };

        // Run `pred_prog` with `theta_tilde` to collect exact causal residuals for this block
        let mut io_mem = theta_tilde.clone();
        let mut rec = ClPredRecorder::new(blk, elem_width);
        let outcome = execute_vm_with_io_mem(
            pred_prog,
            blk.len(),
            elem_width,
            prior_channels,
            vm_limits,
            5,
            Some(&mut rec),
            &mut io_mem,
        )?;
        if outcome.output.len() != blk.len() {
            return Err(VmError::OutputLimitExceeded);
        }
        total_fuel = total_fuel.saturating_add(outcome.fuel_used);

        // Push residuals in reverse order onto unified LIFO stack
        for &(res, ctx) in rec.pairs.iter().rev() {
            let k = ctx_to_rice_k(ctx, cfg.scale_shift, cfg.direct_k);
            let zz = zigzag_for_width(res, elem_width);
            stack.push_rice_res(zz, k, &freqs, &starts);
        }

        // Push `theta_tilde` in reverse order under prior `p(theta) = DiscLaplace(0, prior_scale)`
        for j in (0..cfg.num_params).rev() {
            stack.push_laplace_i64(theta_tilde[j], 0, prior_scale);
        }
    }

    // Serialize canonical `0x0D CL_BB_ANS` payload
    let stored_post_prog: &[u8] = if cfg.disable_bitback { &[] } else { cfg.post_prog };
    let mut out = Vec::with_capacity(64 + stored_post_prog.len() + stack.buf.len());
    let flags: u8 = (cfg.scale_shift & 0x0F)
        | if cfg.direct_k { 0x10 } else { 0 }
        | if cfg.disable_bitback { 0x20 } else { 0 };
    out.push(flags);
    encode_u64(cfg.num_params as u64, &mut out);
    encode_u64(cfg.block_elems as u64, &mut out);
    encode_u64(prior_scale as u64, &mut out);
    encode_u64(post_scale as u64, &mut out);
    encode_u64(stack.init_pad_bytes as u64, &mut out);
    // 16-symbol frequency table (encode first 15 freqs as varint(f-1); 16th implied by 4096 - sum)
    for i in 0..15 {
        encode_u64((freqs[i] - 1) as u64, &mut out);
    }
    encode_u64(stored_post_prog.len() as u64, &mut out);
    out.extend_from_slice(stored_post_prog);
    out.extend_from_slice(&stack.state.to_le_bytes());
    out.extend_from_slice(&stack.buf);

    let stats = BbAnsStats {
        num_blocks,
        num_params: cfg.num_params,
        init_pad_bytes: stack.init_pad_bytes,
        fuel_used: total_fuel,
        payload_bytes: out.len(),
    };
    Ok((out, stats))
}

/// Decode a full channel encoded with `0x0D CL_BB_ANS` (strictly canonical, zero FPU, `#![no_std]`).
#[inline(never)]
pub fn decode_bb_ans_channel(
    pred_prog: &[u8],
    res_bytes: &[u8],
    ch_len: usize,
    elem_width: u8,
    prior_channels: &[Vec<u8>],
    vm_limits: VmLimits,
) -> Result<(Vec<u8>, u64), ResidualError> {
    let w = elem_width as usize;
    if !matches!(w, 1 | 2 | 4 | 8) || ch_len % w != 0 {
        return Err(ResidualError::InvalidElemWidth(elem_width));
    }
    let total_elems = ch_len / w;
    if total_elems == 0 || res_bytes.is_empty() {
        return Err(ResidualError::CorruptStream);
    }

    let mut pos = 0usize;
    let flags = *res_bytes.get(pos).ok_or(ResidualError::CorruptStream)?;
    pos += 1;
    if (flags & !0x3F) != 0 {
        return Err(ResidualError::CorruptStream);
    }
    let scale_shift = flags & 0x0F;
    let direct_k = (flags & 0x10) != 0;
    let disable_bitback = (flags & 0x20) != 0;

    let num_params = usize::try_from(decode_u64(res_bytes, &mut pos).map_err(|_| ResidualError::CorruptStream)?)
        .map_err(|_| ResidualError::CorruptStream)?;
    let block_elems = usize::try_from(decode_u64(res_bytes, &mut pos).map_err(|_| ResidualError::CorruptStream)?)
        .map_err(|_| ResidualError::CorruptStream)?;
    let prior_scale_u64 = decode_u64(res_bytes, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
    let post_scale_u64 = decode_u64(res_bytes, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
    let init_pad_bytes = usize::try_from(decode_u64(res_bytes, &mut pos).map_err(|_| ResidualError::CorruptStream)?)
        .map_err(|_| ResidualError::CorruptStream)?;

    if num_params == 0
        || num_params > BB_MAX_PARAMS
        || block_elems == 0
        || prior_scale_u64 == 0
        || prior_scale_u64 > BB_MAX_SCALE as u64
        || post_scale_u64 == 0
        || post_scale_u64 > BB_MAX_SCALE as u64
        || init_pad_bytes > 1024
    {
        return Err(ResidualError::CorruptStream);
    }
    let prior_scale = prior_scale_u64 as u32;
    let post_scale = post_scale_u64 as u32;

    let mut freqs = [0u16; 16];
    let mut starts = [0u16; 16];
    let mut acc = 0u32;
    for i in 0..15 {
        let f_m1 = decode_u64(res_bytes, &mut pos).map_err(|_| ResidualError::CorruptStream)?;
        let f = f_m1.checked_add(1).ok_or(ResidualError::InvalidFrequencyTable)?;
        if f > BB_RANS_SCALE as u64 {
            return Err(ResidualError::InvalidFrequencyTable);
        }
        freqs[i] = f as u16;
        starts[i] = acc as u16;
        acc += f as u32;
    }
    if acc >= BB_RANS_SCALE {
        return Err(ResidualError::InvalidFrequencyTable);
    }
    freqs[15] = (BB_RANS_SCALE - acc) as u16;
    starts[15] = acc as u16;

    let post_prog_len = usize::try_from(decode_u64(res_bytes, &mut pos).map_err(|_| ResidualError::CorruptStream)?)
        .map_err(|_| ResidualError::CorruptStream)?;
    let post_end = pos.checked_add(post_prog_len).ok_or(ResidualError::CorruptStream)?;
    let post_prog = res_bytes.get(pos..post_end).ok_or(ResidualError::CorruptStream)?;
    pos = post_end;

    let st_end = pos.checked_add(4).ok_or(ResidualError::CorruptStream)?;
    let st_slice = res_bytes.get(pos..st_end).ok_or(ResidualError::CorruptStream)?;
    let init_state = u32::from_le_bytes([st_slice[0], st_slice[1], st_slice[2], st_slice[3]]);
    pos = st_end;

    let stack_buf = res_bytes.get(pos..).ok_or(ResidualError::CorruptStream)?.to_vec();
    let mut stack = RansStack::from_wire(init_state, stack_buf, init_pad_bytes)?;

    let num_blocks = (total_elems + block_elems - 1) / block_elems;
    let mut out = Vec::new();
    out.try_reserve_exact(ch_len).map_err(|_| ResidualError::CorruptStream)?;
    let mut fuel_rem = vm_limits.max_fuel;
    let mut total_fuel = 0u64;

    for b in 0..num_blocks {
        let start_e = b * block_elems;
        let end_e = (start_e + block_elems).min(total_elems);
        let blk_len = (end_e - start_e) * w;

        // 1. Pop `theta_tilde[0..num_params]` under prior `p(theta)`
        let mut theta_tilde = Vec::with_capacity(num_params);
        for _ in 0..num_params {
            theta_tilde.push(stack.pop_laplace_i64(0, prior_scale, false)?);
        }

        // 2. Run `pred_prog` popping residuals from the unified LIFO stack
        let mut io_mem = theta_tilde.clone();
        let blk_limits = VmLimits {
            max_fuel: fuel_rem,
            max_scratch_words: vm_limits.max_scratch_words,
        };
        let mut step_dec = BbStepDecoder {
            stack: &mut stack,
            freqs: &freqs,
            starts: &starts,
            scale_shift,
            direct_k,
        };
        let outcome = execute_vm_with_io_mem(
            pred_prog,
            blk_len,
            elem_width,
            prior_channels,
            blk_limits,
            5,
            Some(&mut step_dec),
            &mut io_mem,
        )
        .map_err(|_| ResidualError::CorruptStream)?;
        if outcome.output.len() != blk_len {
            return Err(ResidualError::LengthMismatch);
        }
        fuel_rem = fuel_rem.saturating_sub(outcome.fuel_used);
        total_fuel = total_fuel.saturating_add(outcome.fuel_used);

        // 3. For non-bootstrap blocks `0..num_blocks-1` when bit-back is active, compute exact
        //    deterministic posterior `Q(x_b)` and PUSH `theta_tilde` back onto `RansStack`!
        if !disable_bitback && b < num_blocks - 1 {
            let post_limits = VmLimits {
                max_fuel: fuel_rem,
                max_scratch_words: vm_limits.max_scratch_words,
            };
            let (mu, sc, f_post) = run_posterior_vm(
                post_prog,
                &outcome.output,
                elem_width,
                prior_channels,
                num_params,
                post_scale,
                post_limits,
            )
            .map_err(|_| ResidualError::CorruptStream)?;
            fuel_rem = fuel_rem.saturating_sub(f_post);
            total_fuel = total_fuel.saturating_add(f_post);

            for j in (0..num_params).rev() {
                stack.push_laplace_i64(theta_tilde[j], mu[j], sc[j]);
            }
        }

        out.extend_from_slice(&outcome.output);
    }

    // Strict canonical final state verification: zero smuggling!
    if stack.state != BB_RANS_L
        || stack.buf.len() != init_pad_bytes
        || !stack.buf.iter().all(|&b| b == 0)
    {
        return Err(ResidualError::CorruptStream);
    }

    Ok((out, total_fuel))
}
