//! Archive v1–v5 deterministic decoders and mandatory `SHA-256` verification.

use alloc::vec;
use alloc::vec::Vec;

use super::{
    lift_fixed_stride, map_kolvec_err, sha256_bytes, take_slice, tier_fuel_cap,
    tier_scratch_cap_bytes, unlift_csv_schema, unlift_fixed_stride, ArchiveError, ArchiveMode,
    ArchiveSummary, ChannelStats, CsvSchema, DecompressLimits, LiftMode, FORMAT_VERSION,
    FORMAT_VERSION_V2, FORMAT_VERSION_V3, FORMAT_VERSION_V4, FORMAT_VERSION_V5, HEADER_SIZE, MAGIC,
    MAX_CHANNELS, MAX_COMPUTE_TIER,
};
use crate::bbans::decode_bb_ans_channel;
use crate::framed::{decode_framed_schema, unlift_framed_binary};
use crate::kolvec::decode_kolvec_channel;
use crate::residual::{
    decode_and_apply_residual, ClRangeDistDec, ClRansDec, ResidualCodec, ResidualError,
};
use crate::table::{
    decode_table_exceptions, decode_table_schema, unlift_general_table_with_excs, TableColKind,
};
use crate::varint::decode_u64;
use crate::vm::{execute_vm_closed_loop_versioned, execute_vm_versioned, VmLimits};

#[inline(never)]
pub(super) fn decode_cl_channel(
    codec: ResidualCodec,
    prog_bytes: &[u8],
    res_bytes: &[u8],
    ch_len: usize,
    elem_width: u8,
    decoded_channels: &[Vec<u8>],
    vm_limits: VmLimits,
    version: u8,
) -> Result<(Vec<u8>, u64), ArchiveError> {
    let elem_count = match elem_width {
        1 | 2 | 4 | 8 if ch_len % (elem_width as usize) == 0 => ch_len / (elem_width as usize),
        1 | 2 | 4 | 8 => return Err(ArchiveError::Residual(ResidualError::LengthMismatch)),
        other => return Err(ArchiveError::Residual(ResidualError::InvalidElemWidth(other))),
    };
    enum ClDec<'a> {
        Rans(ClRansDec<'a>),
        Dist(ClRangeDistDec<'a>),
    }
    let mut dec = match codec {
        ResidualCodec::ClAdaptiveRiceRans | ResidualCodec::ClMultiCtxRans => ClDec::Rans(
            ClRansDec::new(
                codec == ResidualCodec::ClAdaptiveRiceRans,
                res_bytes,
                elem_count,
                elem_width,
            )?,
        ),
        ResidualCodec::ClRangeDist => {
            if elem_width != 1 {
                return Err(ArchiveError::Residual(ResidualError::InvalidElemWidth(
                    elem_width,
                )));
            }
            ClDec::Dist(ClRangeDistDec::new(res_bytes)?)
        }
        _ => {
            return Err(ArchiveError::Residual(ResidualError::UnsupportedCodec(
                codec as u8,
            )));
        }
    };
    let host: &mut dyn crate::vm::StepHost = match &mut dec {
        ClDec::Rans(d) => d,
        ClDec::Dist(d) => d,
    };
    let outcome = match execute_vm_closed_loop_versioned(
        prog_bytes,
        ch_len,
        elem_width,
        decoded_channels,
        vm_limits,
        version,
        host,
    ) {
        Ok(o) => o,
        Err(ve) => {
            let re = match &mut dec {
                ClDec::Rans(d) => d.take_err(),
                ClDec::Dist(d) => d.take_err(),
            };
            return Err(re.map(ArchiveError::Residual).unwrap_or(ArchiveError::Vm(ve)));
        }
    };
    let mut out = outcome.output;
    if out.len() != ch_len {
        return Err(ArchiveError::SizeMismatch);
    }
    match dec {
        ClDec::Rans(d) => d.finish(&mut out)?,
        ClDec::Dist(d) => d.finish()?,
    }
    Ok((out, outcome.fuel_used))
}

/// Decompress any `.kol` v1/v2/v3/v4/v5 archive with zero AI, hard safety limits, and mandatory `SHA-256` verification.
#[inline(never)]
pub fn decompress(
    archive: &[u8],
    limits: DecompressLimits,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    decompress_inner(archive, None, limits, None, true)
}

/// Decompress a `.kol` v5 Conditional Delta archive `K(y | x)` against content-addressed `base_x`.
#[inline(never)]
pub fn decompress_conditional_delta(
    archive: &[u8],
    base_x: &[u8],
    limits: DecompressLimits,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    decompress_inner(archive, Some(base_x), limits, None, true)
}

/// Decompress without the final `SHA-256` pass (strictly for apples-to-apples pure-decode
/// throughput measurement against codecs like `Pcodec`/`ALP`/`LZ4` that omit cryptographic hashing;
/// callers MUST still run `decompress()` for integrity verification).
#[inline(never)]
pub fn decompress_no_sha256(
    archive: &[u8],
    limits: DecompressLimits,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    decompress_inner(archive, None, limits, None, false)
}

#[inline(never)]
fn decompress_inner(
    archive: &[u8],
    base_x_opt: Option<&[u8]>,
    limits: DecompressLimits,
    mut shared_fuel: Option<&mut u64>,
    verify_sha256: bool,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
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
    let mode = match archive[5] {
        0x00 => ArchiveMode::RawFallback,
        0x01 => ArchiveMode::ProgramResidual,
        0x02 if version >= FORMAT_VERSION_V2 => ArchiveMode::ZstdFallback,
        0x03 if version >= FORMAT_VERSION_V2 => ArchiveMode::ChunkedStream,
        0x04 if version >= FORMAT_VERSION_V5 => ArchiveMode::ConditionalDelta,
        other => return Err(ArchiveError::UnsupportedMode(other)),
    };
    let lift = match archive[6] {
        0x00 => LiftMode::None,
        0x01 => LiftMode::FixedStride,
        0x02 => LiftMode::CsvSchema,
        0x03 if version >= FORMAT_VERSION_V2 => LiftMode::GeneralTable,
        0x04 if version >= FORMAT_VERSION_V2 => LiftMode::FramedBinary,
        other => return Err(ArchiveError::UnsupportedLift(other)),
    };
    let num_channels = archive[7];
    if num_channels == 0 || (num_channels as usize) > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(num_channels));
    }
    let original_size_u64 = u64::from_le_bytes([
        archive[8],
        archive[9],
        archive[10],
        archive[11],
        archive[12],
        archive[13],
        archive[14],
        archive[15],
    ]);
    if original_size_u64 > limits.max_output_bytes as u64 {
        return Err(ArchiveError::OutputLimitExceeded {
            declared: original_size_u64,
            limit: limits.max_output_bytes,
        });
    }
    let original_size = usize::try_from(original_size_u64).map_err(|_| {
        ArchiveError::OutputLimitExceeded {
            declared: original_size_u64,
            limit: limits.max_output_bytes,
        }
    })?;
    if original_size > limits.max_total_memory_bytes {
        return Err(ArchiveError::MemoryLimitExceeded {
            required: original_size,
            limit: limits.max_total_memory_bytes,
        });
    }

    let mut expected_sha = [0u8; 32];
    expected_sha.copy_from_slice(&archive[16..48]);

    // Strictly validate header bytes 48..52 (`lift_param`) to prevent unverified byte smuggling.
    let lift_param = u32::from_le_bytes([archive[48], archive[49], archive[50], archive[51]]);
    let uses_prog_lift = matches!(mode, ArchiveMode::ProgramResidual | ArchiveMode::ConditionalDelta);
    if (!uses_prog_lift || lift != LiftMode::FixedStride) && lift_param != 0 {
        return Err(ArchiveError::InvalidHeaderField);
    }

    let mut pos = HEADER_SIZE;

    let (reconstructed, ch_stats, total_prog_bytes, total_residual_bytes) = match mode {
        ArchiveMode::RawFallback => {
            if num_channels != 1 || lift != LiftMode::None {
                return Err(ArchiveError::InvalidChannelCount(num_channels));
            }
            let payload = take_slice(archive, &mut pos, original_size)?;
            if pos != archive.len() {
                return Err(ArchiveError::TrailingBytes);
            }
            (payload.to_vec(), Vec::new(), 0usize, original_size)
        }
        ArchiveMode::ZstdFallback => {
            if num_channels != 1 || lift != LiftMode::None {
                return Err(ArchiveError::InvalidChannelCount(num_channels));
            }
            #[cfg(feature = "zstd-decode")]
            {
                let payload = &archive[pos..];
                let (decoded, trailing) =
                    crate::residual::zstd_decompress_bounded_exact(payload, original_size)?;
                if trailing != 0 {
                    return Err(ArchiveError::TrailingBytes);
                }
                if decoded.len() != original_size {
                    return Err(ArchiveError::SizeMismatch);
                }
                (decoded, Vec::new(), 0usize, payload.len())
            }
            #[cfg(not(feature = "zstd-decode"))]
            {
                return Err(ArchiveError::UnsupportedMode(ArchiveMode::ZstdFallback as u8));
            }
        }
        ArchiveMode::ChunkedStream => {
            if num_channels != 1 || lift != LiftMode::None {
                return Err(ArchiveError::InvalidChannelCount(num_channels));
            }
            let num_chunks_u64 =
                decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
            let num_chunks =
                usize::try_from(num_chunks_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
            if num_chunks > original_size.saturating_add(1) || num_chunks > 1_048_576 {
                return Err(ArchiveError::SizeMismatch);
            }
            if original_size > 0 && num_chunks == 0 {
                return Err(ArchiveError::SizeMismatch);
            }
            let mut table: Vec<(usize, usize)> = Vec::with_capacity(num_chunks.min(4096));
            let mut sum_raw = 0usize;
            for _ in 0..num_chunks {
                let c_len_u64 =
                    decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let r_len_u64 =
                    decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let c_len =
                    usize::try_from(c_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
                let r_len =
                    usize::try_from(r_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
                // Reject empty-payload burn chunks (BUG-NEW-SEC-07): r_len == 0 only valid for a single 0-byte archive.
                if c_len < HEADER_SIZE || (r_len == 0 && !(original_size == 0 && num_chunks == 1)) {
                    return Err(ArchiveError::SizeMismatch);
                }
                sum_raw = sum_raw.checked_add(r_len).ok_or(ArchiveError::SizeMismatch)?;
                if sum_raw > original_size {
                    return Err(ArchiveError::SizeMismatch);
                }
                table.push((c_len, r_len));
            }
            if sum_raw != original_size {
                return Err(ArchiveError::SizeMismatch);
            }
            // Single cumulative fuel budget across ALL sub-chunks (eliminates 860x-100,000x BUG-NEW-SEC-07 DoS!).
            let mut remaining_fuel: u64 = limits
                .max_fuel_per_channel
                .unwrap_or_else(|| VmLimits::default_for_output(original_size).max_fuel);
            let mut out = Vec::with_capacity(original_size.min(64 * 1024));
            let mut tot_prog = 0usize;
            let mut tot_res = 0usize;
            for (c_len, r_len) in table {
                let sub_arc = take_slice(archive, &mut pos, c_len)?;
                // Prevent nested recursive ChunkedStream abuse (depth capped to 1).
                if sub_arc.len() >= 6 && sub_arc[5] == ArchiveMode::ChunkedStream as u8 {
                    return Err(ArchiveError::UnsupportedMode(ArchiveMode::ChunkedStream as u8));
                }
                let rem_mem = limits.max_total_memory_bytes.saturating_sub(out.len());
                let sub_limits = DecompressLimits {
                    max_output_bytes: r_len,
                    max_total_memory_bytes: rem_mem,
                    max_fuel_per_channel: Some(remaining_fuel),
                    max_scratch_words: limits.max_scratch_words,
                    max_compute_tier: limits.max_compute_tier,
                };
                let (chunk_out, sub_sum) =
                    decompress_inner(sub_arc, None, sub_limits, Some(&mut remaining_fuel), verify_sha256)?;
                if chunk_out.len() != r_len {
                    return Err(ArchiveError::SizeMismatch);
                }
                tot_prog = tot_prog.saturating_add(sub_sum.total_prog_bytes);
                tot_res = tot_res.saturating_add(sub_sum.total_residual_bytes);
                out.extend_from_slice(&chunk_out);
            }
            if pos != archive.len() {
                return Err(ArchiveError::TrailingBytes);
            }
            (out, Vec::new(), tot_prog, tot_res)
        }
        ArchiveMode::ProgramResidual | ArchiveMode::ConditionalDelta => {
            // BUG-NEW-SEC-05: LiftMode::None MUST have exactly 1 channel (prevents hidden extra-channel smuggling).
            if lift == LiftMode::None && num_channels != 1 {
                return Err(ArchiveError::InvalidChannelCount(num_channels));
            }
            let base_channels: Vec<Vec<u8>> = if mode == ArchiveMode::ConditionalDelta {
                let expected_base_sha = take_slice(archive, &mut pos, 32)?;
                let base_size_bytes = take_slice(archive, &mut pos, 8)?;
                let expected_base_size = u64::from_le_bytes([
                    base_size_bytes[0],
                    base_size_bytes[1],
                    base_size_bytes[2],
                    base_size_bytes[3],
                    base_size_bytes[4],
                    base_size_bytes[5],
                    base_size_bytes[6],
                    base_size_bytes[7],
                ]);
                let base_flags = take_slice(archive, &mut pos, 1)?[0];
                let bw_slice: Option<&[u8]> = match base_flags {
                    0 => None,
                    1 => {
                        let bm = take_slice(archive, &mut pos, 1)?[0] as usize;
                        if bm == 0 || bm > MAX_CHANNELS {
                            return Err(ArchiveError::InvalidChannelCount(bm as u8));
                        }
                        Some(take_slice(archive, &mut pos, bm)?)
                    }
                    _ => return Err(ArchiveError::InvalidHeaderField),
                };
                let base_x = base_x_opt.ok_or(ArchiveError::BaseRequired)?;
                if base_x.len() as u64 != expected_base_size {
                    return Err(ArchiveError::BaseChecksumMismatch);
                }
                if sha256_bytes(base_x) != expected_base_sha {
                    return Err(ArchiveError::BaseChecksumMismatch);
                }
                match bw_slice {
                    None => vec![base_x.to_vec()],
                    Some(bw) => lift_fixed_stride(base_x, bw)?,
                }
            } else {
                Vec::new()
            };
            let base_ch_count = base_channels.len();
            let (compute_tier, ch_scratch_words) = if version >= FORMAT_VERSION_V3 {
                let tier_b = take_slice(archive, &mut pos, 1)?[0];
                if tier_b > MAX_COMPUTE_TIER || tier_b > limits.max_compute_tier {
                    return Err(ArchiveError::InvalidHeaderField);
                }
                let sw = if tier_b == 0 {
                    4096usize.min(limits.max_scratch_words)
                } else {
                    let sw_u64 = decode_u64(archive, &mut pos)
                        .map_err(|_| ArchiveError::TruncatedPayload)?;
                    let sw_u =
                        usize::try_from(sw_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
                    let cap_bytes = tier_scratch_cap_bytes(original_size, tier_b);
                    let req_bytes = sw_u.saturating_mul(8);
                    let lim_bytes = limits.max_scratch_words.saturating_mul(8).min(cap_bytes);
                    if sw_u == 0 || req_bytes > lim_bytes {
                        return Err(ArchiveError::MemoryLimitExceeded {
                            required: req_bytes,
                            limit: lim_bytes,
                        });
                    }
                    sw_u
                };
                (tier_b, sw)
            } else {
                (0u8, 4096usize.min(limits.max_scratch_words))
            };
            let scratch_bytes = ch_scratch_words.saturating_mul(8);
            let csv_schema_opt = if lift == LiftMode::CsvSchema {
                let hdr_len_u64 =
                    decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let hdr_len =
                    usize::try_from(hdr_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
                if hdr_len > original_size {
                    return Err(ArchiveError::TruncatedPayload);
                }
                let header_bytes = take_slice(archive, &mut pos, hdr_len)?.to_vec();
                let meta2 = take_slice(archive, &mut pos, 2)?;
                let delimiter = meta2[0];
                let flags = meta2[1];
                if (flags & !0x03) != 0 {
                    return Err(ArchiveError::InvalidHeaderField);
                }
                let crlf = (flags & 1) != 0;
                let trailing_newline = (flags & 2) != 0;
                let num_rows_u64 =
                    decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let num_rows =
                    usize::try_from(num_rows_u64).map_err(|_| ArchiveError::TruncatedPayload)?;

                // Tight mathematical upper bound on rows: each M-column row takes >= 2*M bytes (LF) or 2*M+1 (CRLF),
                // except possibly the final row if trailing_newline == false. Eliminates 4x-5x CSV memory amplification.
                let body_bytes = original_size.saturating_sub(hdr_len);
                let min_row_bytes = (num_channels as usize)
                    .saturating_mul(2)
                    .saturating_add(if crlf { 1 } else { 0 });
                let nl_slack = if trailing_newline {
                    0usize
                } else if crlf {
                    2usize
                } else {
                    1usize
                };
                let max_rows = body_bytes.saturating_add(nl_slack) / min_row_bytes.max(1);
                if num_rows == 0 || num_rows > max_rows {
                    return Err(ArchiveError::SizeMismatch);
                }
                Some(CsvSchema {
                    header_bytes,
                    delimiter,
                    crlf,
                    trailing_newline,
                    num_rows,
                })
            } else {
                None
            };

            let (table_schema_opt, table_excs_opt, table_exc_mem) = if lift == LiftMode::GeneralTable {
                let ts = decode_table_schema(
                    archive,
                    &mut pos,
                    num_channels as usize,
                    original_size,
                )?;
                let exc_cap = limits.max_total_memory_bytes.saturating_sub(original_size);
                let (excs, exc_mem) = decode_table_exceptions(&ts, exc_cap)?;
                (Some(ts), Some(excs), exc_mem)
            } else {
                (None, None, 0usize)
            };

            let framed_schema_opt = if lift == LiftMode::FramedBinary {
                Some(decode_framed_schema(
                    archive,
                    &mut pos,
                    num_channels as usize,
                    original_size,
                )?)
            } else {
                None
            };

            let expected_csv_ch_len = if let Some(ref schema) = csv_schema_opt {
                Some(
                    schema
                        .num_rows
                        .checked_mul(4)
                        .ok_or(ArchiveError::SizeMismatch)?,
                )
            } else {
                None
            };

            let mut decoded_channels: Vec<Vec<u8>> =
                Vec::with_capacity(base_ch_count + num_channels as usize);
            decoded_channels.extend(base_channels);
            let mut widths: Vec<u8> = Vec::with_capacity(num_channels as usize);
            let mut stats: Vec<ChannelStats> = Vec::with_capacity(num_channels as usize);
            let mut total_ch_bytes = 0usize;
            let mut total_prog = 0usize;
            let mut total_res = 0usize;
            let max_ch_total = if let Some(exp_len) = expected_csv_ch_len {
                exp_len
                    .checked_mul(num_channels as usize)
                    .ok_or(ArchiveError::SizeMismatch)?
            } else if let (Some(ref ts), Some(ref excs)) = (&table_schema_opt, &table_excs_opt) {
                let mut sum_num = 0usize;
                let mut has_raw = false;
                for (c_idx, c) in ts.cols.iter().enumerate() {
                    if c.kind == TableColKind::RawStringCol {
                        has_raw = true;
                    } else {
                        let n_valid = ts.num_rows.checked_sub(excs[c_idx].len()).ok_or(ArchiveError::SizeMismatch)?;
                        let cl = n_valid
                            .checked_mul(c.kind.elem_width() as usize)
                            .ok_or(ArchiveError::SizeMismatch)?;
                        sum_num = sum_num.checked_add(cl).ok_or(ArchiveError::SizeMismatch)?;
                    }
                }
                if has_raw {
                    sum_num.saturating_add(original_size).saturating_add(ts.num_rows.saturating_mul(num_channels as usize))
                } else {
                    sum_num
                }
            } else if let Some(ref fs) = framed_schema_opt {
                let mut sum_f = 0usize;
                for f in &fs.fields {
                    let fl = fs
                        .num_records
                        .checked_mul(f.elem_width as usize)
                        .ok_or(ArchiveError::SizeMismatch)?;
                    sum_f = sum_f.checked_add(fl).ok_or(ArchiveError::SizeMismatch)?;
                }
                sum_f
            } else {
                original_size
            };
            // Pre-check worst-case total RAM (scratchpad + exceptions + decoded_channels + unlifted output) before any large VM allocation!
            let peak_needed = if lift == LiftMode::None {
                max_ch_total.saturating_add(scratch_bytes)
            } else {
                table_exc_mem
                    .saturating_add(max_ch_total)
                    .saturating_add(original_size)
                    .saturating_add(scratch_bytes)
            };
            if peak_needed > limits.max_total_memory_bytes {
                return Err(ArchiveError::MemoryLimitExceeded {
                    required: peak_needed,
                    limit: limits.max_total_memory_bytes,
                });
            }

            for ch_i in 0..(num_channels as usize) {
                let ch_len_u64 =
                    decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let ch_len =
                    usize::try_from(ch_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
                if let Some(exp_len) = expected_csv_ch_len {
                    if ch_len != exp_len {
                        return Err(ArchiveError::SizeMismatch);
                    }
                }
                if let (Some(ref ts), Some(ref excs)) = (&table_schema_opt, &table_excs_opt) {
                    let c = &ts.cols[ch_i];
                    if c.kind != TableColKind::RawStringCol {
                        let n_valid = ts.num_rows.checked_sub(excs[ch_i].len()).ok_or(ArchiveError::SizeMismatch)?;
                        let exp = n_valid
                            .checked_mul(c.kind.elem_width() as usize)
                            .ok_or(ArchiveError::SizeMismatch)?;
                        if ch_len != exp {
                            return Err(ArchiveError::SizeMismatch);
                        }
                    }
                }
                if let Some(ref fs) = framed_schema_opt {
                    let exp = fs
                        .num_records
                        .checked_mul(fs.fields[ch_i].elem_width as usize)
                        .ok_or(ArchiveError::SizeMismatch)?;
                    if ch_len != exp {
                        return Err(ArchiveError::SizeMismatch);
                    }
                }
                total_ch_bytes = total_ch_bytes
                    .checked_add(ch_len)
                    .ok_or(ArchiveError::SizeMismatch)?;
                if total_ch_bytes > max_ch_total {
                    return Err(ArchiveError::SizeMismatch);
                }
                let ch_hdr = take_slice(archive, &mut pos, 2)?;
                let elem_width = ch_hdr[0];
                let codec = ResidualCodec::from_u8(ch_hdr[1])?;
                if version == FORMAT_VERSION && (codec as u8) > 0x03 {
                    return Err(ArchiveError::Residual(ResidualError::UnsupportedCodec(
                        codec as u8,
                    )));
                }
                if version < FORMAT_VERSION_V3 && codec.is_closed_loop() {
                    return Err(ArchiveError::Residual(ResidualError::UnsupportedCodec(
                        codec as u8,
                    )));
                }
                if version < FORMAT_VERSION_V4 && codec.is_kolvec() {
                    return Err(ArchiveError::Residual(ResidualError::UnsupportedCodec(
                        codec as u8,
                    )));
                }
                if version < FORMAT_VERSION_V5 && codec.is_bbans() {
                    return Err(ArchiveError::Residual(ResidualError::UnsupportedCodec(
                        codec as u8,
                    )));
                }
                if lift == LiftMode::CsvSchema && elem_width != 4 {
                    return Err(ArchiveError::InvalidHeaderField);
                }
                if let Some(ref ts) = table_schema_opt {
                    if elem_width != ts.cols[ch_i].kind.elem_width() {
                        return Err(ArchiveError::InvalidHeaderField);
                    }
                }
                if let Some(ref fs) = framed_schema_opt {
                    if elem_width != fs.fields[ch_i].elem_width {
                        return Err(ArchiveError::InvalidHeaderField);
                    }
                }

                let prog_len_u64 =
                    decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let prog_len =
                    usize::try_from(prog_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
                let prog_bytes = take_slice(archive, &mut pos, prog_len)?;

                let res_len_u64 =
                    decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let res_len =
                    usize::try_from(res_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
                let res_bytes = take_slice(archive, &mut pos, res_len)?;

                // Fast-fail obviously invalid residual payloads BEFORE allocating channel output buffer.
                if codec == ResidualCodec::ExactZero && !res_bytes.is_empty() {
                    return Err(ArchiveError::Residual(ResidualError::CorruptStream));
                }
                if codec == ResidualCodec::RawModDelta && res_bytes.len() != ch_len {
                    return Err(ArchiveError::Residual(ResidualError::CorruptStream));
                }
                // Account for ModDeltaZstd's temporary 1x `raw` buffer against `max_total_memory_bytes`.
                if codec == ResidualCodec::ModDeltaZstd {
                    let z_peak = table_exc_mem
                        .saturating_add(total_ch_bytes)
                        .saturating_add(ch_len);
                    if z_peak > limits.max_total_memory_bytes {
                        return Err(ArchiveError::MemoryLimitExceeded {
                            required: z_peak,
                            limit: limits.max_total_memory_bytes,
                        });
                    }
                }

                let ch_fuel = match shared_fuel.as_deref() {
                    Some(&rem) => rem,
                    None => limits
                        .max_fuel_per_channel
                        .unwrap_or_else(|| tier_fuel_cap(ch_len, compute_tier)),
                };
                let vm_limits = VmLimits {
                    max_fuel: ch_fuel,
                    max_scratch_words: ch_scratch_words,
                };
                let (ch_out, fuel_used) = if codec.is_kolvec() {
                    decode_kolvec_channel(
                        prog_bytes,
                        codec == ResidualCodec::VecBitpack,
                        res_bytes,
                        ch_len,
                        elem_width,
                        &decoded_channels,
                        vm_limits.max_fuel,
                    )
                    .map_err(map_kolvec_err)?
                } else if codec.is_bbans() {
                    decode_bb_ans_channel(
                        prog_bytes,
                        res_bytes,
                        ch_len,
                        elem_width,
                        &decoded_channels,
                        vm_limits,
                    )?
                } else if codec.is_closed_loop() {
                    decode_cl_channel(
                        codec,
                        prog_bytes,
                        res_bytes,
                        ch_len,
                        elem_width,
                        &decoded_channels,
                        vm_limits,
                        version,
                    )?
                } else {
                    let mut outcome =
                        execute_vm_versioned(prog_bytes, ch_len, &decoded_channels, vm_limits, version)?;
                    decode_and_apply_residual(&mut outcome.output, codec, res_bytes, elem_width)?;
                    (outcome.output, outcome.fuel_used)
                };
                if let Some(ref mut rem) = shared_fuel {
                    **rem = rem.saturating_sub(fuel_used);
                }

                widths.push(elem_width);
                decoded_channels.push(ch_out);
                total_prog += prog_len;
                total_res += res_len;
                stats.push(ChannelStats {
                    channel_len: ch_len,
                    elem_width,
                    prog_bytes: prog_len,
                    residual_codec: codec,
                    residual_bytes: res_len,
                    fuel_used,
                });
            }

            if pos != archive.len() {
                return Err(ArchiveError::TrailingBytes);
            }
            if lift == LiftMode::FixedStride {
                let stride_sum: u32 = widths.iter().map(|&w| w as u32).sum();
                if lift_param != stride_sum {
                    return Err(ArchiveError::InvalidHeaderField);
                }
            }
            if matches!(lift, LiftMode::None | LiftMode::FixedStride) && total_ch_bytes != original_size {
                return Err(ArchiveError::SizeMismatch);
            }

            let out = if lift == LiftMode::None {
                decoded_channels.pop().unwrap_or_default()
            } else {
                let y_channels = &decoded_channels[base_ch_count..];
                match lift {
                    LiftMode::None => unreachable!(),
                    LiftMode::FixedStride => {
                        unlift_fixed_stride(y_channels, &widths, original_size)?
                    }
                    LiftMode::CsvSchema => {
                        let schema = csv_schema_opt.ok_or(ArchiveError::TruncatedPayload)?;
                        unlift_csv_schema(&schema, y_channels, original_size)?
                    }
                    LiftMode::GeneralTable => {
                        let schema = table_schema_opt.ok_or(ArchiveError::TruncatedPayload)?;
                        let excs = table_excs_opt.ok_or(ArchiveError::TruncatedPayload)?;
                        unlift_general_table_with_excs(&schema, y_channels, &excs, original_size)?
                    }
                    LiftMode::FramedBinary => {
                        let schema = framed_schema_opt.ok_or(ArchiveError::TruncatedPayload)?;
                        unlift_framed_binary(&schema, y_channels, original_size)?
                    }
                }
            };
            (out, stats, total_prog, total_res)
        }
    };

    if reconstructed.len() != original_size {
        return Err(ArchiveError::SizeMismatch);
    }

    let actual_sha = if verify_sha256 {
        let h = sha256_bytes(&reconstructed);
        if h != expected_sha {
            return Err(ArchiveError::ChecksumMismatch);
        }
        h
    } else {
        expected_sha
    };

    let summary = ArchiveSummary {
        version,
        mode,
        lift,
        num_channels,
        original_size: original_size_u64,
        archive_size: archive.len(),
        sha256: actual_sha,
        total_prog_bytes,
        total_residual_bytes,
        channels: ch_stats,
    };
    Ok((reconstructed, summary))
}
