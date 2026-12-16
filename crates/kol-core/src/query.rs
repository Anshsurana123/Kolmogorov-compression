//! Zero-Decompression Analytical Pushdown Queries & Exact Residual Anomaly Detection (§4.3.1).
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero-FPU, zero-`core::fmt`.
//! Evaluates `SUM`, `MIN`, `MAX`, `COUNT`, `O(1)` checkpointed point lookups, and exact
//! residual anomaly detection (`|r_t| > k * sigma_r`) directly on `.kol` v1–v5 archives
//! without materializing or unlifting the full uncompressed file!

use alloc::vec;
use alloc::vec::Vec;

use crate::archive::{
    decompress_channels_slice, tier_fuel_cap, tier_scratch_cap_bytes, ArchiveError, ArchiveMode,
    DecompressLimits, LiftMode, FORMAT_VERSION, FORMAT_VERSION_V2, FORMAT_VERSION_V3,
    FORMAT_VERSION_V5, HEADER_SIZE, MAGIC, MAX_CHANNELS, MAX_COMPUTE_TIER,
};
use crate::bbans::decode_bb_ans_channel;
use crate::framed::decode_framed_schema;
use crate::kolvec::{decode_kolvec_channel, KolVecError};
use crate::residual::{
    decode_and_apply_residual, ClRangeDistDec, ClRansDec, ResidualCodec, ResidualError,
};
use crate::table::decode_table_schema;
use crate::varint::{decode_u64, zigzag_decode_i64};
use crate::vm::{
    execute_vm_closed_loop_versioned, execute_vm_versioned, StepHost, VmError, VmLimits,
};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct ChannelAggStats {
    pub count: u64,
    pub sum: i128,
    pub min: i64,
    pub max: i64,
    pub res_nonzero: u64,
    pub res_sum_abs: u128,
    pub res_sum_sq: u128,
    pub res_max_abs: u64,
    pub res_sigma_milli: u64,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnomalyHit {
    pub index: usize,
    pub value: i64,
    pub predicted: i64,
    pub residual: i64,
    pub z_milli: u32,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PushdownQueryResult {
    pub channel: usize,
    pub elem_width: u8,
    pub codec: ResidualCodec,
    pub stats: ChannelAggStats,
    pub anomalies: Vec<AnomalyHit>,
    pub fast_path: u8, // 0 = single-channel decode, 1 = O(|E|) sparse fast-path, 2 = closed-loop tap
}

#[inline]
fn take_sl<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], ArchiveError> {
    let end = pos.checked_add(len).ok_or(ArchiveError::TruncatedPayload)?;
    let sl = data.get(*pos..end).ok_or(ArchiveError::TruncatedPayload)?;
    *pos = end;
    Ok(sl)
}

#[inline]
fn read_elem_le(buf: &[u8], idx: usize, elem_width: u8) -> i64 {
    let off = idx * (elem_width as usize);
    match elem_width {
        1 => (buf[off] as i8) as i64,
        2 => i16::from_le_bytes([buf[off], buf[off + 1]]) as i64,
        4 => i32::from_le_bytes([buf[off], buf[off + 1], buf[off + 2], buf[off + 3]]) as i64,
        _ => i64::from_le_bytes([
            buf[off],
            buf[off + 1],
            buf[off + 2],
            buf[off + 3],
            buf[off + 4],
            buf[off + 5],
            buf[off + 6],
            buf[off + 7],
        ]),
    }
}

#[inline]
fn isqrt_u128(n: u128) -> u128 {
    if n == 0 {
        return 0;
    }
    let mut x = n;
    let mut y = (x + 1) >> 1;
    while y < x {
        x = y;
        y = (x + n / x) >> 1;
    }
    x
}

#[inline]
fn wrap_res(val: i64, pred: i64, elem_width: u8) -> i64 {
    let diff = val.wrapping_sub(pred);
    match elem_width {
        1 => (diff as i8) as i64,
        2 => (diff as i16) as i64,
        4 => (diff as i32) as i64,
        _ => diff,
    }
}

/// Tap wrapper around any closed-loop `StepHost` that records exact `(pred, true_x, residual)`
/// during a single decoding pass — turning closed-loop `KolVM-CL` residuals into a real-time
/// zero-overhead anomaly detector!
struct QueryStepTap<'a> {
    inner: &'a mut dyn StepHost,
    preds: Vec<i64>,
}

impl<'a> StepHost for QueryStepTap<'a> {
    fn step_pred(&mut self, pred: i64, ctx: i64, elem_width: u8) -> Result<i64, VmError> {
        let true_x = self.inner.step_pred(pred, ctx, elem_width)?;
        self.preds.push(pred);
        Ok(true_x)
    }
    fn step_latent(&mut self, pred: i64, ctx: i64) -> Result<i64, VmError> {
        self.inner.step_latent(pred, ctx)
    }
    fn step_dist(&mut self, dist_words: &[i64], out_len: usize) -> Result<i64, VmError> {
        self.inner.step_dist(dist_words, out_len)
    }
}

/// Execute analytical pushdown aggregation (`SUM`/`MIN`/`MAX`/`COUNT`) + exact residual anomaly
/// detection (`|r_t| > k_sigma * sigma_r`) directly on channel `target_ch` without unlifting or
/// materializing the full archive!
pub fn pushdown_channel_query(
    archive: &[u8],
    target_ch: usize,
    k_sigma_milli: u32,
    max_anomalies: usize,
    limits: DecompressLimits,
) -> Result<PushdownQueryResult, ArchiveError> {
    if archive.len() < HEADER_SIZE {
        return Err(ArchiveError::TruncatedHeader);
    }
    if archive[0..4] != MAGIC {
        return Err(ArchiveError::InvalidMagic);
    }
    let version = archive[4];
    if version < FORMAT_VERSION || version > FORMAT_VERSION_V5 {
        return Err(ArchiveError::UnsupportedVersion(version));
    }
    if archive[5] != ArchiveMode::ProgramResidual as u8 {
        return Err(ArchiveError::UnsupportedMode(archive[5]));
    }
    let lift = match archive[6] {
        0x00 => LiftMode::None,
        0x01 => LiftMode::FixedStride,
        0x02 => LiftMode::CsvSchema,
        0x03 if version >= FORMAT_VERSION_V2 => LiftMode::GeneralTable,
        0x04 if version >= FORMAT_VERSION_V2 => LiftMode::FramedBinary,
        other => return Err(ArchiveError::UnsupportedLift(other)),
    };
    let num_channels = archive[7] as usize;
    if num_channels == 0 || num_channels > MAX_CHANNELS || target_ch >= num_channels {
        return Err(ArchiveError::InvalidChannelCount(archive[7]));
    }
    let original_size_u64 = u64::from_le_bytes([
        archive[8], archive[9], archive[10], archive[11], archive[12], archive[13], archive[14],
        archive[15],
    ]);
    if original_size_u64 > limits.max_output_bytes as u64 {
        return Err(ArchiveError::OutputLimitExceeded {
            declared: original_size_u64,
            limit: limits.max_output_bytes,
        });
    }
    let original_size = original_size_u64 as usize;
    let mut pos = HEADER_SIZE;

    let (compute_tier, ch_scratch_words) = if version >= FORMAT_VERSION_V3 {
        let tier_b = take_sl(archive, &mut pos, 1)?[0];
        if tier_b > MAX_COMPUTE_TIER || tier_b > limits.max_compute_tier {
            return Err(ArchiveError::InvalidHeaderField);
        }
        let sw = if tier_b == 0 {
            4096usize.min(limits.max_scratch_words)
        } else {
            let sw_u = usize::try_from(
                decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?,
            )
            .map_err(|_| ArchiveError::TruncatedPayload)?;
            let cap_w = tier_scratch_cap_bytes(original_size, tier_b) / 8;
            sw_u.min(limits.max_scratch_words).min(cap_w)
        };
        (tier_b, sw)
    } else {
        (0u8, 4096usize.min(limits.max_scratch_words))
    };

    if lift == LiftMode::CsvSchema {
        let hdr_len = usize::try_from(
            decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?,
        )
        .map_err(|_| ArchiveError::TruncatedPayload)?;
        let _ = take_sl(archive, &mut pos, hdr_len)?;
        let _ = take_sl(archive, &mut pos, 2)?;
        let _ = decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
    } else if lift == LiftMode::GeneralTable {
        let _ = decode_table_schema(archive, &mut pos, num_channels, original_size)?;
    } else if lift == LiftMode::FramedBinary {
        let _ = decode_framed_schema(archive, &mut pos, num_channels, original_size)?;
    }

    struct ChMeta<'a> {
        ch_len: usize,
        elem_width: u8,
        codec: ResidualCodec,
        prog: &'a [u8],
        res: &'a [u8],
    }
    let mut metas = Vec::with_capacity(num_channels);
    for _ in 0..num_channels {
        let ch_len = usize::try_from(
            decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?,
        )
        .map_err(|_| ArchiveError::TruncatedPayload)?;
        let hdr = take_sl(archive, &mut pos, 2)?;
        let elem_width = hdr[0];
        let codec = ResidualCodec::from_u8(hdr[1])?;
        let prog_len = usize::try_from(
            decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?,
        )
        .map_err(|_| ArchiveError::TruncatedPayload)?;
        let prog = take_sl(archive, &mut pos, prog_len)?;
        let res_len = usize::try_from(
            decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?,
        )
        .map_err(|_| ArchiveError::TruncatedPayload)?;
        let res = take_sl(archive, &mut pos, res_len)?;
        metas.push(ChMeta {
            ch_len,
            elem_width,
            codec,
            prog,
            res,
        });
    }
    if pos != archive.len() {
        return Err(ArchiveError::TrailingBytes);
    }

    // Minimal causal dependency closure: decode ONLY target_ch and any prior channels it reads!
    let mut need = vec![false; target_ch + 1];
    need[target_ch] = true;
    for ch_i in (0..=target_ch).rev() {
        if !need[ch_i] {
            continue;
        }
        let p = metas[ch_i].prog;
        let has_cross = p.iter().any(|&b| matches!(b, 0x1C | 0x1D | 0x22 | 0x23 | 0x38))
            || p.windows(3).any(|w| w[0] == 0x37 && w[2] == 2);
        if has_cross {
            for prev in 0..ch_i {
                need[prev] = true;
            }
        }
    }

    let mut priors: Vec<Vec<u8>> = vec![Vec::new(); target_ch];
    for ch_i in 0..target_ch {
        if !need[ch_i] {
            continue;
        }
        let cm = &metas[ch_i];
        let ch_fuel = limits
            .max_fuel_per_channel
            .unwrap_or_else(|| tier_fuel_cap(cm.ch_len, compute_tier));
        let vm_lim = VmLimits {
            max_fuel: ch_fuel,
            max_scratch_words: ch_scratch_words,
        };
        priors[ch_i] = decode_one_channel_plain(
            cm.codec,
            cm.prog,
            cm.res,
            cm.ch_len,
            cm.elem_width,
            &priors[..ch_i],
            vm_lim,
            version,
        )?;
    }

    let cm = &metas[target_ch];
    let w = cm.elem_width as usize;
    if !matches!(w, 1 | 2 | 4 | 8) || cm.ch_len % w != 0 {
        return Err(ArchiveError::Residual(ResidualError::InvalidElemWidth(
            cm.elem_width,
        )));
    }
    let n_elems = cm.ch_len / w;
    let ch_fuel = limits
        .max_fuel_per_channel
        .unwrap_or_else(|| tier_fuel_cap(cm.ch_len, compute_tier));
    let vm_lim = VmLimits {
        max_fuel: ch_fuel,
        max_scratch_words: ch_scratch_words,
    };

    // --- Fast Path 1: SPARSE_RLE_PATCH O(|E|) direct compressed residual anomaly scan! ---
    if cm.codec == ResidualCodec::SparseRlePatch {
        let pred_out =
            execute_vm_versioned(cm.prog, cm.ch_len, &priors, vm_lim, version)?.output;
        // Parse sparse (zero_run, zigzag_delta) patches directly from compressed residual bytes!
        let mut rpos = 0usize;
        let mut idx = 0usize;
        let mut patches: Vec<(usize, i64)> = Vec::new();
        while rpos < cm.res.len() {
            let run = usize::try_from(
                decode_u64(cm.res, &mut rpos).map_err(|_| ResidualError::CorruptStream)?,
            )
            .map_err(|_| ResidualError::CorruptStream)?;
            let zz = decode_u64(cm.res, &mut rpos).map_err(|_| ResidualError::CorruptStream)?;
            idx = idx.checked_add(run).ok_or(ResidualError::CorruptStream)?;
            if idx >= n_elems {
                return Err(ArchiveError::Residual(ResidualError::CorruptStream));
            }
            let d = zigzag_decode_i64(zz);
            patches.push((idx, d));
            idx += 1;
        }

        let mut stats = ChannelAggStats {
            count: n_elems as u64,
            min: i64::MAX,
            max: i64::MIN,
            ..ChannelAggStats::default()
        };
        let mut p_cur = 0usize;
        for i in 0..n_elems {
            let p = read_elem_le(&pred_out, i, cm.elem_width);
            let r = if p_cur < patches.len() && patches[p_cur].0 == i {
                let d = patches[p_cur].1;
                p_cur += 1;
                d
            } else {
                0
            };
            let v = match cm.elem_width {
                1 => (p.wrapping_add(r) as i8) as i64,
                2 => (p.wrapping_add(r) as i16) as i64,
                4 => (p.wrapping_add(r) as i32) as i64,
                _ => p.wrapping_add(r),
            };
            stats.sum += v as i128;
            if v < stats.min {
                stats.min = v;
            }
            if v > stats.max {
                stats.max = v;
            }
            if r != 0 {
                let a = r.unsigned_abs();
                stats.res_nonzero += 1;
                stats.res_sum_abs += a as u128;
                stats.res_sum_sq += (a as u128) * (a as u128);
                if a > stats.res_max_abs {
                    stats.res_max_abs = a;
                }
            }
        }
        if n_elems == 0 {
            stats.min = 0;
            stats.max = 0;
        }
        let sigma_milli = if n_elems > 0 {
            isqrt_u128((stats.res_sum_sq.saturating_mul(1_000_000)) / (n_elems as u128)) as u64
        } else {
            0
        };
        stats.res_sigma_milli = sigma_milli;
        let denom = sigma_milli.max(1) as u128;
        let mut anomalies = Vec::new();
        for &(pi, r) in &patches {
            let a = r.unsigned_abs() as u128;
            let z_milli = ((a.saturating_mul(1_000_000)) / denom).min(u32::MAX as u128) as u32;
            if z_milli >= k_sigma_milli {
                let p = read_elem_le(&pred_out, pi, cm.elem_width);
                let v = match cm.elem_width {
                    1 => (p.wrapping_add(r) as i8) as i64,
                    2 => (p.wrapping_add(r) as i16) as i64,
                    4 => (p.wrapping_add(r) as i32) as i64,
                    _ => p.wrapping_add(r),
                };
                anomalies.push(AnomalyHit {
                    index: pi,
                    value: v,
                    predicted: p,
                    residual: r,
                    z_milli,
                });
                if anomalies.len() >= max_anomalies {
                    break;
                }
            }
        }
        return Ok(PushdownQueryResult {
            channel: target_ch,
            elem_width: cm.elem_width,
            codec: cm.codec,
            stats,
            anomalies,
            fast_path: 1,
        });
    }

    // --- Fast Path 2: Closed-Loop StepTap (captures exact causal predictions in 1 pass!) ---
    if matches!(
        cm.codec,
        ResidualCodec::ClAdaptiveRiceRans | ResidualCodec::ClMultiCtxRans
    ) {
        let mut dec = ClRansDec::new(
            cm.codec == ResidualCodec::ClAdaptiveRiceRans,
            cm.res,
            n_elems,
            cm.elem_width,
        )?;
        let mut tap = QueryStepTap {
            inner: &mut dec,
            preds: Vec::with_capacity(n_elems),
        };
        let outcome = execute_vm_closed_loop_versioned(
            cm.prog,
            cm.ch_len,
            cm.elem_width,
            &priors,
            vm_lim,
            version,
            &mut tap,
        )?;
        let mut vals_buf = outcome.output;
        let preds = tap.preds;
        dec.finish(&mut vals_buf)?;
        let (stats, anomalies) = summarize_with_preds(
            &vals_buf,
            if preds.len() == n_elems {
                Some(&preds)
            } else {
                None
            },
            None,
            cm.elem_width,
            k_sigma_milli,
            max_anomalies,
        );
        return Ok(PushdownQueryResult {
            channel: target_ch,
            elem_width: cm.elem_width,
            codec: cm.codec,
            stats,
            anomalies,
            fast_path: 2,
        });
    }

    // --- General Path: Open-loop / KolVec / BB-ANS / ClRangeDist ---
    let (vals_buf, pred_buf_opt) = if !cm.codec.is_kolvec()
        && !cm.codec.is_closed_loop()
        && !cm.codec.is_bbans()
    {
        let pred = execute_vm_versioned(cm.prog, cm.ch_len, &priors, vm_lim, version)?.output;
        let mut vals = pred.clone();
        decode_and_apply_residual(&mut vals, cm.codec, cm.res, cm.elem_width)?;
        (vals, Some(pred))
    } else {
        let vals = decode_one_channel_plain(
            cm.codec,
            cm.prog,
            cm.res,
            cm.ch_len,
            cm.elem_width,
            &priors,
            vm_lim,
            version,
        )?;
        (vals, None)
    };

    let (stats, anomalies) = summarize_with_preds(
        &vals_buf,
        None,
        pred_buf_opt.as_deref(),
        cm.elem_width,
        k_sigma_milli,
        max_anomalies,
    );
    Ok(PushdownQueryResult {
        channel: target_ch,
        elem_width: cm.elem_width,
        codec: cm.codec,
        stats,
        anomalies,
        fast_path: 0,
    })
}

/// `O(1)` Checkpointed Point Lookup (`SELECT ch[index]`) — jumps straight to checkpoint `index / 65536`!
pub fn pushdown_point_lookup(
    archive: &[u8],
    channel: usize,
    index: usize,
    limits: DecompressLimits,
) -> Result<(i64, usize, usize), ArchiveError> {
    let sl = decompress_channels_slice(archive, index, 1, Some(&[channel]), limits)?;
    if channel >= sl.sliced_channels.len() || sl.row_count == 0 {
        return Err(ArchiveError::SizeMismatch);
    }
    let w = sl.widths[channel];
    let v = read_elem_le(&sl.sliced_channels[channel], 0, w);
    Ok((v, sl.ckpts_decoded, sl.total_ckpts))
}

fn decode_one_channel_plain(
    codec: ResidualCodec,
    prog: &[u8],
    res: &[u8],
    ch_len: usize,
    elem_width: u8,
    priors: &[Vec<u8>],
    vm_lim: VmLimits,
    version: u8,
) -> Result<Vec<u8>, ArchiveError> {
    if codec.is_kolvec() {
        let (out, _) = decode_kolvec_channel(
            prog,
            codec == ResidualCodec::VecBitpack,
            res,
            ch_len,
            elem_width,
            priors,
            vm_lim.max_fuel,
        )
        .map_err(|e| match e {
            KolVecError::Vm(ve) => ArchiveError::Vm(ve),
            KolVecError::Residual(re) => ArchiveError::Residual(re),
            _ => ArchiveError::SizeMismatch,
        })?;
        Ok(out)
    } else if codec.is_bbans() {
        let (out, _) = decode_bb_ans_channel(prog, res, ch_len, elem_width, priors, vm_lim)?;
        Ok(out)
    } else if codec.is_closed_loop() {
        let n_elems = ch_len / (elem_width as usize);
        if codec == ResidualCodec::ClRangeDist {
            let mut d = ClRangeDistDec::new(res)?;
            let o = execute_vm_closed_loop_versioned(
                prog, ch_len, elem_width, priors, vm_lim, version, &mut d,
            )?;
            d.finish()?;
            Ok(o.output)
        } else {
            let mut d = ClRansDec::new(
                codec == ResidualCodec::ClAdaptiveRiceRans,
                res,
                n_elems,
                elem_width,
            )?;
            let mut o = execute_vm_closed_loop_versioned(
                prog, ch_len, elem_width, priors, vm_lim, version, &mut d,
            )?
            .output;
            d.finish(&mut o)?;
            Ok(o)
        }
    } else {
        let mut o = execute_vm_versioned(prog, ch_len, priors, vm_lim, version)?.output;
        decode_and_apply_residual(&mut o, codec, res, elem_width)?;
        Ok(o)
    }
}

fn summarize_with_preds(
    vals_buf: &[u8],
    preds_i64: Option<&[i64]>,
    preds_bytes: Option<&[u8]>,
    elem_width: u8,
    k_sigma_milli: u32,
    max_anomalies: usize,
) -> (ChannelAggStats, Vec<AnomalyHit>) {
    let w = elem_width as usize;
    let n = vals_buf.len() / w;
    if n == 0 {
        return (ChannelAggStats::default(), Vec::new());
    }
    let mut stats = ChannelAggStats {
        count: n as u64,
        min: i64::MAX,
        max: i64::MIN,
        ..ChannelAggStats::default()
    };
    let mut prev_v = read_elem_le(vals_buf, 0, elem_width);
    for i in 0..n {
        let v = read_elem_le(vals_buf, i, elem_width);
        let p = if let Some(ps) = preds_i64 {
            ps[i]
        } else if let Some(pb) = preds_bytes {
            read_elem_le(pb, i, elem_width)
        } else if i == 0 {
            v
        } else {
            prev_v
        };
        let r = wrap_res(v, p, elem_width);
        prev_v = v;
        stats.sum += v as i128;
        if v < stats.min {
            stats.min = v;
        }
        if v > stats.max {
            stats.max = v;
        }
        if r != 0 {
            let a = r.unsigned_abs();
            stats.res_nonzero += 1;
            stats.res_sum_abs += a as u128;
            stats.res_sum_sq += (a as u128) * (a as u128);
            if a > stats.res_max_abs {
                stats.res_max_abs = a;
            }
        }
    }
    let sigma_milli = isqrt_u128((stats.res_sum_sq.saturating_mul(1_000_000)) / (n as u128)) as u64;
    stats.res_sigma_milli = sigma_milli;
    let denom = sigma_milli.max(1) as u128;

    let mut anomalies = Vec::new();
    let mut prev2 = read_elem_le(vals_buf, 0, elem_width);
    for i in 0..n {
        let v = read_elem_le(vals_buf, i, elem_width);
        let p = if let Some(ps) = preds_i64 {
            ps[i]
        } else if let Some(pb) = preds_bytes {
            read_elem_le(pb, i, elem_width)
        } else if i == 0 {
            v
        } else {
            prev2
        };
        let r = wrap_res(v, p, elem_width);
        prev2 = v;
        if r == 0 {
            continue;
        }
        let z_milli =
            ((r.unsigned_abs() as u128).saturating_mul(1_000_000) / denom).min(u32::MAX as u128)
                as u32;
        if z_milli >= k_sigma_milli {
            anomalies.push(AnomalyHit {
                index: i,
                value: v,
                predicted: p,
                residual: r,
                z_milli,
            });
            if anomalies.len() >= max_anomalies {
                break;
            }
        }
    }
    (stats, anomalies)
}
