//! Safe bounded bytecode disassembly and `$O(1)$` checkpointed random-access channel slicing.

use alloc::vec;
use alloc::vec::Vec;

use super::decode::decode_cl_channel;
use super::{
    map_kolvec_err, take_slice, tier_fuel_cap, ArchiveError, ArchiveMode, DecompressLimits,
    LiftMode, FORMAT_VERSION, FORMAT_VERSION_V2, FORMAT_VERSION_V3, FORMAT_VERSION_V5, HEADER_SIZE,
    MAGIC, MAX_CHANNELS, MAX_COMPUTE_TIER,
};
use crate::bbans::decode_bb_ans_channel;
use crate::disasm::disassemble_bytecode_bounded;
use crate::framed::decode_framed_schema;
use crate::kolvec::{decode_kolvec_channel, decode_kolvec_channel_slice, parse_checkpoint_table};
use crate::residual::{decode_and_apply_residual, ResidualCodec};
use crate::table::decode_table_schema;
use crate::varint::decode_u64;
use crate::vm::{execute_vm_versioned, VmLimits};

/// Safely extract and disassemble every channel's `KolVM` bytecode from a `.kol` v1/v2 archive
/// without executing the VM, strictly enforcing `max_output_bytes` BEFORE parsing and capping
/// total disassembled instructions to `max_insns_total` (eliminates `BUG-NEW-SEC-08`).
#[inline(never)]
pub fn disassemble_archive_channels_bounded(
    archive: &[u8],
    max_output_bytes: usize,
    max_insns_total: usize,
) -> Result<Vec<alloc::string::String>, ArchiveError> {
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
    let mode = archive[5];
    if mode != ArchiveMode::ProgramResidual as u8 && mode != ArchiveMode::ConditionalDelta as u8 {
        return Ok(Vec::new());
    }
    let lift = archive[6];
    let num_channels = archive[7];
    if num_channels == 0 || (num_channels as usize) > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(num_channels));
    }
    if lift == LiftMode::None as u8 && num_channels != 1 {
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
    if original_size_u64 > max_output_bytes as u64 {
        return Err(ArchiveError::OutputLimitExceeded {
            declared: original_size_u64,
            limit: max_output_bytes,
        });
    }
    let orig_cap = usize::try_from(original_size_u64).map_err(|_| {
        ArchiveError::OutputLimitExceeded {
            declared: original_size_u64,
            limit: max_output_bytes,
        }
    })?;
    let mut pos = HEADER_SIZE;
    if mode == ArchiveMode::ConditionalDelta as u8 {
        let _ = take_slice(archive, &mut pos, 40)?; // base_sha256 + base_size
        let bflags = take_slice(archive, &mut pos, 1)?[0];
        if bflags == 1 {
            let bm = take_slice(archive, &mut pos, 1)?[0] as usize;
            let _ = take_slice(archive, &mut pos, bm)?;
        }
    }
    if version >= FORMAT_VERSION_V3 {
        let tier_b = take_slice(archive, &mut pos, 1)?[0];
        if tier_b > MAX_COMPUTE_TIER {
            return Err(ArchiveError::InvalidHeaderField);
        }
        if tier_b >= 1 {
            let _ = decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        }
    }
    if lift == LiftMode::CsvSchema as u8 {
        let hdr_len_u64 = decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        let hdr_len = usize::try_from(hdr_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
        let _ = take_slice(archive, &mut pos, hdr_len)?;
        let _ = take_slice(archive, &mut pos, 2)?;
        let _ = decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
    } else if lift == LiftMode::GeneralTable as u8 {
        let _ = decode_table_schema(archive, &mut pos, num_channels as usize, orig_cap)?;
    } else if lift == LiftMode::FramedBinary as u8 {
        let _ = decode_framed_schema(archive, &mut pos, num_channels as usize, orig_cap)?;
    }

    let mut out = Vec::with_capacity(num_channels as usize);
    let mut rem_insns = max_insns_total;
    for _ in 0..num_channels {
        let _ = decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        let _ = take_slice(archive, &mut pos, 2)?;
        let prog_len_u64 = decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        let prog_len = usize::try_from(prog_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
        let prog_bytes = take_slice(archive, &mut pos, prog_len)?;
        let res_len_u64 = decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        let res_len = usize::try_from(res_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
        let _ = take_slice(archive, &mut pos, res_len)?;
        let (asm, used) = disassemble_bytecode_bounded(prog_bytes, rem_insns);
        rem_insns = rem_insns.saturating_sub(used);
        out.push(asm);
    }
    Ok(out)
}

/// Safely extract and disassemble every channel's `KolVM` bytecode with default limits (4,096 instructions max).
pub fn disassemble_archive_channels(archive: &[u8]) -> Result<Vec<alloc::string::String>, ArchiveError> {
    disassemble_archive_channels_bounded(archive, DecompressLimits::default().max_output_bytes, 4096)
}

/// Result of an $O(1)$ Checkpointed Random-Access Row-Slice + Column-Projection read (Track 3B).
#[derive(Debug, Clone)]
pub struct ChannelSliceResult {
    pub num_channels: usize,
    pub total_rows: usize,
    pub start_row: usize,
    pub row_count: usize,
    pub col_order: Vec<u8>,
    pub widths: Vec<u8>,
    pub is_float: Vec<bool>,
    pub sliced_channels: Vec<Vec<u8>>,
    pub ckpts_decoded: usize,
    pub total_ckpts: usize,
}

/// $O(1)$ Checkpointed Random-Access Row-Slice & Column-Projection Reader over `.kol` v4 `KolVec` archives.
///
/// For `KolVec` channels with 64K state checkpoints, decodes ONLY the overlapping checkpoint(s)
/// instead of decompressing the full archive! Also supports `col_indices` projection (skipping
/// unneeded columns when they have no downstream causal dependents).
pub fn decompress_channels_slice(
    archive: &[u8],
    start_row: usize,
    row_count: usize,
    col_indices: Option<&[usize]>,
    limits: DecompressLimits,
) -> Result<ChannelSliceResult, ArchiveError> {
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
    if num_channels == 0 || num_channels > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(archive[7]));
    }
    let original_size_u64 = u64::from_le_bytes([
        archive[8], archive[9], archive[10], archive[11],
        archive[12], archive[13], archive[14], archive[15],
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
        let tier_b = take_slice(archive, &mut pos, 1)?[0];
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
            sw_u.min(limits.max_scratch_words)
        };
        (tier_b, sw)
    } else {
        (0u8, 4096usize.min(limits.max_scratch_words))
    };

    let mut col_order: Vec<u8> = (0..num_channels as u8).collect();
    let mut is_float: Vec<bool> = vec![false; num_channels];
    if lift == LiftMode::CsvSchema {
        let hdr_len = usize::try_from(decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?)
            .map_err(|_| ArchiveError::TruncatedPayload)?;
        let _ = take_slice(archive, &mut pos, hdr_len)?;
        let _ = take_slice(archive, &mut pos, 2)?;
        let _ = decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
    } else if lift == LiftMode::GeneralTable {
        let ts = decode_table_schema(archive, &mut pos, num_channels, original_size)?;
        col_order = ts.col_order;
    } else if lift == LiftMode::FramedBinary {
        let fs = decode_framed_schema(archive, &mut pos, num_channels, original_size)?;
        col_order = fs.col_order;
        for (i, f) in fs.fields.iter().enumerate() {
            is_float[i] = (f.flags & 0x02) != 0;
        }
    }

    // Parse all channel block headers first (O(M) metadata scan)
    struct ChMeta<'a> {
        ch_len: usize,
        elem_width: u8,
        codec: ResidualCodec,
        prog: &'a [u8],
        res: &'a [u8],
    }
    let mut ch_metas: Vec<ChMeta<'_>> = Vec::with_capacity(num_channels);
    for _ in 0..num_channels {
        let ch_len = usize::try_from(decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?)
            .map_err(|_| ArchiveError::TruncatedPayload)?;
        let ch_hdr = take_slice(archive, &mut pos, 2)?;
        let elem_width = ch_hdr[0];
        let codec = ResidualCodec::from_u8(ch_hdr[1])?;
        let prog_len = usize::try_from(decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?)
            .map_err(|_| ArchiveError::TruncatedPayload)?;
        let prog = take_slice(archive, &mut pos, prog_len)?;
        let res_len = usize::try_from(decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?)
            .map_err(|_| ArchiveError::TruncatedPayload)?;
        let res = take_slice(archive, &mut pos, res_len)?;
        ch_metas.push(ChMeta { ch_len, elem_width, codec, prog, res });
    }
    if pos != archive.len() {
        return Err(ArchiveError::TrailingBytes);
    }

    let first_w = ch_metas[0].elem_width as usize;
    if first_w == 0 || ch_metas[0].ch_len % first_w != 0 {
        return Err(ArchiveError::SizeMismatch);
    }
    let total_rows = ch_metas[0].ch_len / first_w;
    let clamped_start = start_row.min(total_rows);
    let clamped_count = row_count.min(total_rows.saturating_sub(clamped_start));

    // Determine which internal channels must be decoded (requested cols + any prior channel referenced)
    let mut want_ch = vec![false; num_channels];
    match col_indices {
        Some(cols) => {
            for &c in cols {
                if c < num_channels {
                    want_ch[c] = true;
                }
            }
        }
        None => {
            for w in &mut want_ch {
                *w = true;
            }
        }
    }
    // Conservative causal DAG closure: if any wanted channel uses VREAD_CH (0x38) / VFIR cross (0x37 flags=2)
    // or READ_CH_* (0x1C/0x1D/0x22/0x23), mark its prior channels needed!
    for ch_i in (0..num_channels).rev() {
        if !want_ch[ch_i] {
            continue;
        }
        let p = ch_metas[ch_i].prog;
        let has_cross = p.iter().any(|&b| matches!(b, 0x1C | 0x1D | 0x22 | 0x23 | 0x38))
            || p.windows(3).any(|w| w[0] == 0x37 && w[2] == 2);
        if has_cross {
            for prev in 0..ch_i {
                want_ch[prev] = true;
            }
        }
    }

    let mut full_decoded: Vec<Vec<u8>> = vec![Vec::new(); num_channels];
    let mut sliced: Vec<Vec<u8>> = vec![Vec::new(); num_channels];
    let mut widths: Vec<u8> = Vec::with_capacity(num_channels);
    let mut ckpts_decoded_total = 0usize;
    let mut total_ckpts_max = 0usize;

    // Check if any wanted channel needs full prior channel buffers (cross-channel offset reads)
    let any_cross_read = (0..num_channels).any(|i| {
        want_ch[i]
            && (ch_metas[i].prog.iter().any(|&b| matches!(b, 0x1C | 0x1D | 0x22 | 0x23 | 0x38))
                || ch_metas[i].prog.windows(3).any(|w| w[0] == 0x37 && w[2] == 2))
    });

    for (ch_i, cm) in ch_metas.iter().enumerate() {
        widths.push(cm.elem_width);
        if !want_ch[ch_i] {
            continue;
        }
        let w = cm.elem_width as usize;
        let n_elems = cm.ch_len / w;
        let ch_fuel = limits
            .max_fuel_per_channel
            .unwrap_or_else(|| tier_fuel_cap(cm.ch_len, compute_tier));
        let vm_limits = VmLimits {
            max_fuel: ch_fuel,
            max_scratch_words: ch_scratch_words,
        };

        if cm.codec.is_kolvec() {
            let tbl = parse_checkpoint_table(cm.res, n_elems).map_err(map_kolvec_err)?;
            total_ckpts_max = total_ckpts_max.max(tbl.entries.len());
            if !any_cross_read {
                let (sl, n_ck) = decode_kolvec_channel_slice(
                    cm.prog,
                    cm.codec == ResidualCodec::VecBitpack,
                    cm.res,
                    n_elems,
                    cm.elem_width,
                    &full_decoded,
                    clamped_start,
                    clamped_count,
                    ch_fuel,
                )
                .map_err(map_kolvec_err)?;
                ckpts_decoded_total += n_ck;
                sliced[ch_i] = sl;
                continue;
            }
            let (full, _) = decode_kolvec_channel(
                cm.prog,
                cm.codec == ResidualCodec::VecBitpack,
                cm.res,
                cm.ch_len,
                cm.elem_width,
                &full_decoded,
                ch_fuel,
            )
            .map_err(map_kolvec_err)?;
            ckpts_decoded_total += tbl.entries.len();
            sliced[ch_i] = full[clamped_start * w..(clamped_start + clamped_count) * w].to_vec();
            full_decoded[ch_i] = full;
        } else if cm.codec.is_bbans() {
            let (full, _) = decode_bb_ans_channel(
                cm.prog,
                cm.res,
                cm.ch_len,
                cm.elem_width,
                &full_decoded,
                vm_limits,
            )?;
            sliced[ch_i] = full[clamped_start * w..(clamped_start + clamped_count) * w].to_vec();
            full_decoded[ch_i] = full;
        } else if cm.codec.is_closed_loop() {
            let (full, _) = decode_cl_channel(
                cm.codec,
                cm.prog,
                cm.res,
                cm.ch_len,
                cm.elem_width,
                &full_decoded,
                vm_limits,
                version,
            )?;
            sliced[ch_i] = full[clamped_start * w..(clamped_start + clamped_count) * w].to_vec();
            full_decoded[ch_i] = full;
        } else {
            let mut outcome =
                execute_vm_versioned(cm.prog, cm.ch_len, &full_decoded, vm_limits, version)?;
            decode_and_apply_residual(&mut outcome.output, cm.codec, cm.res, cm.elem_width)?;
            sliced[ch_i] = outcome.output[clamped_start * w..(clamped_start + clamped_count) * w].to_vec();
            full_decoded[ch_i] = outcome.output;
        }
    }

    Ok(ChannelSliceResult {
        num_channels,
        total_rows,
        start_row: clamped_start,
        row_count: clamped_count,
        col_order,
        widths,
        is_float,
        sliced_channels: sliced,
        ckpts_decoded: ckpts_decoded_total,
        total_ckpts: total_ckpts_max,
    })
}
