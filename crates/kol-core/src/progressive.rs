//! Progressive Lossy-to-Lossless Streaming ("Kolmogorov Progressive Decoding", §4.3.2).
//!
//! Pure `#![no_std]`, `#![forbid(unsafe_code)]`, zero-FPU, zero-`core::fmt`.
//! - **Stage 0 (`residual_pct = 0`):** Transmits ONLY header + lift schema + tiny ~100 B `KolVM`
//!   program(s) (`0` residual bytes!), executing the generative law with `residual = 0` to yield an
//!   instant structural reconstruction (`< 1 ms`, massive preview bandwidth reduction).
//! - **Stages `1..=99`:** Progressively refines the reconstruction via top-K sparse patches,
//!   progressive checkpoints, or MSB-to-LSB residual bit-planes.
//! - **Stage 100 (`residual_pct >= 100`):** Full 100% `SHA-256` bit-exact lossless restoration!

use alloc::vec;
use alloc::vec::Vec;

use crate::archive::{
    decompress, tier_fuel_cap, tier_scratch_cap_bytes, unlift_fixed_stride,
    ArchiveError, ArchiveMode, CsvSchema, DecompressLimits, LiftMode, FORMAT_VERSION,
    FORMAT_VERSION_V2, FORMAT_VERSION_V3, FORMAT_VERSION_V5, HEADER_SIZE, MAGIC, MAX_CHANNELS,
    MAX_COMPUTE_TIER,
};
use crate::bbans::decode_bb_ans_channel;
use crate::framed::{decode_framed_schema, unlift_framed_binary};
use crate::kolvec::{decode_kolvec_channel_slice, parse_checkpoint_table, KolVecError};
use crate::residual::{
    decode_and_apply_residual, ClRangeDistDec, ClRansDec, ResidualCodec, ResidualError,
};
use crate::table::{decode_table_exceptions, decode_table_schema, unlift_general_table_with_excs};
use crate::varint::{decode_u64, zigzag_decode_i64};
use crate::vm::{
    execute_vm_closed_loop_versioned, execute_vm_versioned, StepHost, VmError, VmLimits,
};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ProgressiveStage {
    pub residual_pct: u8,
    pub bytes_transmitted: usize,
    pub total_archive_bytes: usize,
    pub original_size: usize,
    pub sha256_verified: bool,
    /// `true` iff this stage decodes strictly from a wire prefix of `bytes_transmitted` bytes
    /// (Stage 0 program-only, `SparseRlePatch` prefix, `KolVec` checkpoint prefix, or Stage 100).
    /// `false` for monolithic rANS/CL/BB-ANS intermediate stages `1..=99` where the full residual
    /// payload is decoded before MSB-to-LSB bit-plane visualization (`bytes_transmitted == archive.len()`).
    pub wire_progressive: bool,
    pub output: Vec<u8>,
}

/// Zero-residual closed-loop host for Stage-0 instant autonomous rollout of `KolVM-CL` programs!
struct ZeroResidualHost;

impl StepHost for ZeroResidualHost {
    fn step_pred(&mut self, pred: i64, _ctx: i64, elem_width: u8) -> Result<i64, VmError> {
        Ok(match elem_width {
            1 => (pred as i8) as i64,
            2 => (pred as i16) as i64,
            4 => (pred as i32) as i64,
            _ => pred,
        })
    }
    fn step_latent(&mut self, pred: i64, _ctx: i64) -> Result<i64, VmError> {
        Ok(pred)
    }
    fn step_dist(&mut self, dist_words: &[i64], _out_len: usize) -> Result<i64, VmError> {
        // Pick the mode (highest-frequency symbol) for zero-residual structural preview!
        let mut best_sym = 0i64;
        let mut best_f = -1i64;
        for &w in dist_words {
            let sym = (w as u64 >> 32) as i64;
            let f = (w & 0xFFFF_FFFF) as i64;
            if sym < 256 && f > best_f {
                best_f = f;
                best_sym = sym;
            }
        }
        Ok(best_sym)
    }
}

#[inline]
fn take_sl<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], ArchiveError> {
    let end = pos.checked_add(len).ok_or(ArchiveError::TruncatedPayload)?;
    let sl = data.get(*pos..end).ok_or(ArchiveError::TruncatedPayload)?;
    *pos = end;
    Ok(sl)
}

#[inline]
fn read_le(buf: &[u8], off: usize, w: u8) -> i64 {
    match w {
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
fn write_le(buf: &mut [u8], off: usize, w: u8, val: i64) {
    match w {
        1 => buf[off] = (val as i8) as u8,
        2 => buf[off..off + 2].copy_from_slice(&(val as i16).to_le_bytes()),
        4 => buf[off..off + 4].copy_from_slice(&(val as i32).to_le_bytes()),
        _ => buf[off..off + 8].copy_from_slice(&val.to_le_bytes()),
    }
}

/// Apply sign-magnitude MSB-to-LSB bit-plane quantization over the channel's active dynamic range
/// `active_bits = ceil(log2(max(|r|) + 1))`, guaranteeing monotonically decreasing RMSE from 0% -> 100%.
fn apply_bitplane_refinement(pred: &[u8], full: &[u8], elem_width: u8, pct: u8) -> Vec<u8> {
    let w = elem_width as usize;
    let n = full.len() / w;
    let mut max_abs = 0u64;
    for i in 0..n {
        let off = i * w;
        let r = read_le(full, off, elem_width).wrapping_sub(read_le(pred, off, elem_width));
        let a = r.unsigned_abs();
        if a > max_abs {
            max_abs = a;
        }
    }
    let active_bits = (64 - max_abs.leading_zeros()).max(1);
    let keep_bits = ((active_bits * (pct as u32) + 50) / 100).clamp(1, active_bits);
    let drop_bits = active_bits - keep_bits;
    let mut out = vec![0u8; full.len()];
    for i in 0..n {
        let off = i * w;
        let p = read_le(pred, off, elem_width);
        let f = read_le(full, off, elem_width);
        let r = f.wrapping_sub(p);
        let q_r = if drop_bits == 0 {
            r
        } else if drop_bits >= 64 {
            0
        } else {
            // Sign-magnitude truncation toward zero: |r - q_r| <= |r| always holds!
            let mag = (r.unsigned_abs() >> drop_bits) << drop_bits;
            if r < 0 {
                -(mag as i64)
            } else {
                mag as i64
            }
        };
        write_le(&mut out, off, elem_width, p.wrapping_add(q_r));
    }
    out
}

/// Progressively decode a `.kol` archive at fidelity `residual_pct` (`0` = Program-Only, `100` = SHA-256 Bit-Exact).
pub fn decode_progressive(
    archive: &[u8],
    residual_pct: u8,
    limits: DecompressLimits,
) -> Result<ProgressiveStage, ArchiveError> {
    if residual_pct >= 100 {
        let (out, sum) = decompress(archive, limits)?;
        return Ok(ProgressiveStage {
            residual_pct: 100,
            bytes_transmitted: archive.len(),
            total_archive_bytes: archive.len(),
            original_size: sum.original_size as usize,
            sha256_verified: true,
            wire_progressive: true,
            output: out,
        });
    }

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
        // Fallback modes have no separate generative program; return full or zero prefix.
        let (out, sum) = decompress(archive, limits)?;
        return Ok(ProgressiveStage {
            residual_pct: 100,
            bytes_transmitted: archive.len(),
            total_archive_bytes: archive.len(),
            original_size: sum.original_size as usize,
            sha256_verified: true,
            wire_progressive: false,
            output: out,
        });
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
    if num_channels == 0 || num_channels > MAX_CHANNELS {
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

    let csv_schema_opt = if lift == LiftMode::CsvSchema {
        let hdr_len = usize::try_from(
            decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?,
        )
        .map_err(|_| ArchiveError::TruncatedPayload)?;
        let header_bytes = take_sl(archive, &mut pos, hdr_len)?.to_vec();
        let meta2 = take_sl(archive, &mut pos, 2)?;
        let num_rows = usize::try_from(
            decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?,
        )
        .map_err(|_| ArchiveError::TruncatedPayload)?;
        Some(CsvSchema {
            header_bytes,
            delimiter: meta2[0],
            crlf: (meta2[1] & 1) != 0,
            trailing_newline: (meta2[1] & 2) != 0,
            num_rows,
        })
    } else {
        None
    };

    let (table_schema_opt, table_excs_opt) = if lift == LiftMode::GeneralTable {
        let ts = decode_table_schema(archive, &mut pos, num_channels, original_size)?;
        let exc_cap = limits.max_total_memory_bytes.saturating_sub(original_size);
        let (excs, _) = decode_table_exceptions(&ts, exc_cap)?;
        (Some(ts), Some(excs))
    } else {
        (None, None)
    };

    let framed_schema_opt = if lift == LiftMode::FramedBinary {
        Some(decode_framed_schema(archive, &mut pos, num_channels, original_size)?)
    } else {
        None
    };

    let mut bytes_tx = pos; // Header + tier + lift schema bytes
    let mut wire_progressive = true;
    let mut channels_out: Vec<Vec<u8>> = Vec::with_capacity(num_channels);
    let mut widths: Vec<u8> = Vec::with_capacity(num_channels);

    for ch_idx in 0..num_channels {
        let ch_hdr_start = pos;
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
        let ch_meta_and_prog_bytes = pos.saturating_sub(ch_hdr_start);
        bytes_tx = bytes_tx.saturating_add(ch_meta_and_prog_bytes);

        // Allow genuine truncated wire prefixes on the last/only channel when Stage 0 (`residual_pct == 0`)
        // or when streaming prefix-decodable codecs (`SparseRlePatch`, `KolVec`).
        let is_last_ch = ch_idx + 1 == num_channels;
        let can_use_prefix = residual_pct == 0
            || (is_last_ch && (codec == ResidualCodec::SparseRlePatch || codec.is_kolvec()));
        let res: &[u8] = if can_use_prefix {
            let avail = archive.len().saturating_sub(pos);
            let take_n = res_len.min(avail);
            let sl = &archive[pos..pos + take_n];
            pos = pos.saturating_add(take_n);
            sl
        } else {
            take_sl(archive, &mut pos, res_len)?
        };

        widths.push(elem_width);

        let w = elem_width as usize;
        if !matches!(w, 1 | 2 | 4 | 8) || ch_len % w != 0 {
            return Err(ArchiveError::Residual(ResidualError::InvalidElemWidth(
                elem_width,
            )));
        }
        let n_elems = ch_len / w;
        let ch_fuel = limits
            .max_fuel_per_channel
            .unwrap_or_else(|| tier_fuel_cap(ch_len, compute_tier));
        let vm_lim = VmLimits {
            max_fuel: ch_fuel,
            max_scratch_words: ch_scratch_words,
        };

        let ch_buf = if codec.is_kolvec() {
            if residual_pct == 0 {
                // Stage 0: zero-residual preview (0 residual bytes required on the wire)
                vec![0u8; ch_len]
            } else {
                let tbl = parse_checkpoint_table(res, n_elems).map_err(|_| ArchiveError::SizeMismatch)?;
                let n_ck = tbl.entries.len();
                let take_ck = ((n_ck * (residual_pct as usize) + 99) / 100).clamp(1, n_ck);
                let take_elems = (take_ck * tbl.ckpt_block_elems).min(n_elems);
                let (sl, _) = decode_kolvec_channel_slice(
                    prog,
                    codec == ResidualCodec::VecBitpack,
                    res,
                    n_elems,
                    elem_width,
                    &channels_out,
                    0,
                    take_elems,
                    ch_fuel,
                )
                .map_err(|e| match e {
                    KolVecError::Vm(ve) => ArchiveError::Vm(ve),
                    KolVecError::Residual(re) => ArchiveError::Residual(re),
                    _ => ArchiveError::SizeMismatch,
                })?;
                let mut buf = sl;
                buf.resize(ch_len, 0);
                // Exact wire prefix up to end of `take_ck`-th checkpoint payload
                let ck_prefix_end = tbl.entries[take_ck - 1].stream_end;
                bytes_tx = bytes_tx.saturating_add(ck_prefix_end.min(res.len()));
                buf
            }
        } else if codec == ResidualCodec::SparseRlePatch {
            // Stage 0: 0 residual bytes; Stages 1..99: apply prefix `residual_pct%` of sparse patches
            // directly from the wire prefix (works even if `archive` is truncated at `bytes_tx`!).
            let mut pred = execute_vm_versioned(prog, ch_len, &channels_out, vm_lim, version)?.output;
            if residual_pct > 0 && !res.is_empty() {
                let target_cap = ((res_len * (residual_pct as usize) + 99) / 100).min(res.len());
                let mut rpos = 0usize;
                let mut idx = 0usize;
                let mut consumed = 0usize;
                while rpos < target_cap {
                    let prev_pos = rpos;
                    let Ok(run_u) = decode_u64(res, &mut rpos) else { break; };
                    let Ok(zz) = decode_u64(res, &mut rpos) else { break; };
                    if rpos > target_cap && prev_pos > 0 {
                        break;
                    }
                    let Ok(run) = usize::try_from(run_u) else { break; };
                    let Some(next_i) = idx.checked_add(run) else { break; };
                    if next_i >= n_elems {
                        break;
                    }
                    let off = next_i * w;
                    let cur = read_le(&pred, off, elem_width);
                    let d = zigzag_decode_i64(zz);
                    write_le(&mut pred, off, elem_width, cur.wrapping_add(d));
                    idx = next_i + 1;
                    consumed = rpos;
                }
                bytes_tx = bytes_tx.saturating_add(consumed);
            }
            pred
        } else if codec.is_bbans() {
            if residual_pct == 0 {
                let mut zh = ZeroResidualHost;
                execute_vm_closed_loop_versioned(
                    prog, ch_len, elem_width, &channels_out, vm_lim, version, &mut zh,
                )?
                .output
            } else {
                // Monolithic LIFO rANS stream requires the full residual payload before bit-plane preview.
                wire_progressive = false;
                let (full, _) = decode_bb_ans_channel(prog, res, ch_len, elem_width, &channels_out, vm_lim)?;
                let mut zh = ZeroResidualHost;
                let pred = execute_vm_closed_loop_versioned(
                    prog, ch_len, elem_width, &channels_out, vm_lim, version, &mut zh,
                )?
                .output;
                bytes_tx = bytes_tx.saturating_add(res.len());
                apply_bitplane_refinement(&pred, &full, elem_width, residual_pct)
            }
        } else if codec.is_closed_loop() {
            let mut zh = ZeroResidualHost;
            let pred = execute_vm_closed_loop_versioned(
                prog, ch_len, elem_width, &channels_out, vm_lim, version, &mut zh,
            )?
            .output;
            if residual_pct == 0 {
                pred
            } else {
                // Monolithic closed-loop rANS/range stream requires full residual payload before bit-plane preview.
                wire_progressive = false;
                let full = if codec == ResidualCodec::ClRangeDist {
                    let mut d = ClRangeDistDec::new(res)?;
                    let o = execute_vm_closed_loop_versioned(
                        prog, ch_len, elem_width, &channels_out, vm_lim, version, &mut d,
                    )?;
                    d.finish()?;
                    o.output
                } else {
                    let mut d = ClRansDec::new(
                        codec == ResidualCodec::ClAdaptiveRiceRans,
                        res,
                        n_elems,
                        elem_width,
                    )?;
                    let mut o = execute_vm_closed_loop_versioned(
                        prog, ch_len, elem_width, &channels_out, vm_lim, version, &mut d,
                    )?
                    .output;
                    d.finish(&mut o)?;
                    o
                };
                bytes_tx = bytes_tx.saturating_add(res.len());
                apply_bitplane_refinement(&pred, &full, elem_width, residual_pct)
            }
        } else {
            // Open-loop v1/v2/v5 channel: Stage 0 runs ONLY the program (`0` residual bytes on the wire!).
            // Stages 1..99 on monolithic rANS/Zstd decode full residual before MSB-to-LSB bit-plane visualization.
            let pred = execute_vm_versioned(prog, ch_len, &channels_out, vm_lim, version)?.output;
            if residual_pct == 0 || codec == ResidualCodec::ExactZero {
                pred
            } else {
                wire_progressive = false;
                let mut full = pred.clone();
                decode_and_apply_residual(&mut full, codec, res, elem_width)?;
                bytes_tx = bytes_tx.saturating_add(res.len());
                apply_bitplane_refinement(&pred, &full, elem_width, residual_pct)
            }
        };

        channels_out.push(ch_buf);
    }

    let out = match lift {
        LiftMode::None => channels_out.into_iter().next().unwrap_or_default(),
        LiftMode::FixedStride => unlift_fixed_stride(&channels_out, &widths, original_size)?,
        LiftMode::CsvSchema => {
            let s = csv_schema_opt.ok_or(ArchiveError::TruncatedPayload)?;
            // Note: preview CSV length may differ slightly from original_size if digit widths change
            let mut buf = Vec::with_capacity(original_size);
            buf.extend_from_slice(&s.header_bytes);
            for r in 0..s.num_rows {
                for c in 0..channels_out.len() {
                    if c > 0 {
                        buf.push(s.delimiter);
                    }
                    let v = read_le(&channels_out[c], r * 4, 4) as i32;
                    push_i32_dec(v, &mut buf);
                }
                if r + 1 < s.num_rows || s.trailing_newline {
                    if s.crlf {
                        buf.push(b'\r');
                    }
                    buf.push(b'\n');
                }
            }
            buf
        }
        LiftMode::GeneralTable => {
            let s = table_schema_opt.ok_or(ArchiveError::TruncatedPayload)?;
            let excs = table_excs_opt.ok_or(ArchiveError::TruncatedPayload)?;
            // Try exact unlift; if digit widths differ in lossy preview, fall back to raw ch0 bytes
            unlift_general_table_with_excs(&s, &channels_out, &excs, original_size)
                .unwrap_or_else(|_| channels_out.into_iter().next().unwrap_or_default())
        }
        LiftMode::FramedBinary => {
            let s = framed_schema_opt.ok_or(ArchiveError::TruncatedPayload)?;
            unlift_framed_binary(&s, &channels_out, original_size)?
        }
    };

    Ok(ProgressiveStage {
        residual_pct,
        bytes_transmitted: bytes_tx.min(archive.len()),
        total_archive_bytes: archive.len(),
        original_size,
        sha256_verified: false,
        wire_progressive,
        output: out,
    })
}

fn push_i32_dec(val: i32, out: &mut Vec<u8>) {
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
    let mut tmp = [0u8; 10];
    let mut n = 0usize;
    while mag > 0 {
        tmp[n] = b'0' + (mag % 10) as u8;
        mag /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        out.push(tmp[n]);
    }
}
