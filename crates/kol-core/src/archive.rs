//! Self-contained `.kol` v1 binary archive encoder, decoder, channel unlifter, and `SHA-256` verifier.

use alloc::vec;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::residual::{
    decode_and_apply_residual, encode_best_residual, ResidualCodec, ResidualError,
};
use crate::varint::{decode_u64, encode_u64};
use crate::vm::{execute_vm, VmError, VmLimits};

pub const MAGIC: [u8; 4] = *b"KOL1";
pub const FORMAT_VERSION: u8 = 0x01;
pub const HEADER_SIZE: usize = 52;
pub const MAX_CHANNELS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ArchiveMode {
    RawFallback = 0x00,
    ProgramResidual = 0x01,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LiftMode {
    None = 0x00,
    FixedStride = 0x01,
}

#[derive(Debug, Clone, Copy)]
pub struct DecompressLimits {
    pub max_output_bytes: usize,
    pub max_fuel_per_channel: Option<u64>,
    pub max_scratch_words: usize,
}

impl Default for DecompressLimits {
    fn default() -> Self {
        Self {
            max_output_bytes: 256 * 1024 * 1024, // 256 MB hard safety cap
            max_fuel_per_channel: None,
            max_scratch_words: 4096,
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchiveError {
    TruncatedHeader,
    InvalidMagic,
    UnsupportedVersion(u8),
    UnsupportedMode(u8),
    UnsupportedLift(u8),
    InvalidChannelCount(u8),
    OutputLimitExceeded { declared: u64, limit: usize },
    TruncatedPayload,
    TrailingBytes,
    SizeMismatch,
    Vm(VmError),
    Residual(ResidualError),
    ChecksumMismatch,
}

impl From<VmError> for ArchiveError {
    fn from(e: VmError) -> Self {
        Self::Vm(e)
    }
}

impl From<ResidualError> for ArchiveError {
    fn from(e: ResidualError) -> Self {
        Self::Residual(e)
    }
}

#[derive(Debug, Clone)]
pub struct ChannelSpec {
    pub elem_width: u8,
    pub bytecode: Vec<u8>,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ChannelStats {
    pub channel_len: usize,
    pub elem_width: u8,
    pub prog_bytes: usize,
    pub residual_codec: ResidualCodec,
    pub residual_bytes: usize,
    pub fuel_used: u64,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ArchiveSummary {
    pub version: u8,
    pub mode: ArchiveMode,
    pub lift: LiftMode,
    pub num_channels: u8,
    pub original_size: u64,
    pub archive_size: usize,
    pub sha256: [u8; 32],
    pub total_prog_bytes: usize,
    pub total_residual_bytes: usize,
    pub channels: Vec<ChannelStats>,
}

pub fn sha256_bytes(data: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(data);
    let digest = hasher.finalize();
    let mut out = [0u8; 32];
    out.copy_from_slice(&digest);
    out
}

/// Lift fixed-stride interleaved records into parallel channels (reversible).
pub fn lift_fixed_stride(input: &[u8], widths: &[u8]) -> Result<Vec<Vec<u8>>, ArchiveError> {
    if widths.is_empty() || widths.len() > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(widths.len() as u8));
    }
    let stride: usize = widths.iter().map(|&w| w as usize).sum();
    if stride == 0 || input.len() % stride != 0 {
        return Err(ArchiveError::SizeMismatch);
    }
    let rows = input.len() / stride;
    let mut channels: Vec<Vec<u8>> = widths
        .iter()
        .map(|&w| Vec::with_capacity(rows * (w as usize)))
        .collect();

    for r in 0..rows {
        let mut off = r * stride;
        for (c, &w) in widths.iter().enumerate() {
            let wu = w as usize;
            channels[c].extend_from_slice(&input[off..off + wu]);
            off += wu;
        }
    }
    Ok(channels)
}

/// Reconstruct interleaved records from parallel channels.
pub fn unlift_fixed_stride(
    channels: &[Vec<u8>],
    widths: &[u8],
    expected_len: usize,
) -> Result<Vec<u8>, ArchiveError> {
    if channels.len() != widths.len() || channels.is_empty() {
        return Err(ArchiveError::SizeMismatch);
    }
    let stride: usize = widths.iter().map(|&w| w as usize).sum();
    if stride == 0 || expected_len % stride != 0 {
        return Err(ArchiveError::SizeMismatch);
    }
    let rows = expected_len / stride;
    for (ch, &w) in channels.iter().zip(widths.iter()) {
        if ch.len() != rows * (w as usize) {
            return Err(ArchiveError::SizeMismatch);
        }
    }
    let mut out = vec![0u8; expected_len];
    for r in 0..rows {
        let mut out_off = r * stride;
        for (c, &w) in widths.iter().enumerate() {
            let wu = w as usize;
            let src_off = r * wu;
            out[out_off..out_off + wu].copy_from_slice(&channels[c][src_off..src_off + wu]);
            out_off += wu;
        }
    }
    Ok(out)
}

fn write_header(
    out: &mut Vec<u8>,
    mode: ArchiveMode,
    lift: LiftMode,
    num_channels: u8,
    original_size: u64,
    digest: &[u8; 32],
    lift_param: u32,
) {
    out.extend_from_slice(&MAGIC);
    out.push(FORMAT_VERSION);
    out.push(mode as u8);
    out.push(lift as u8);
    out.push(num_channels);
    out.extend_from_slice(&original_size.to_le_bytes());
    out.extend_from_slice(digest);
    out.extend_from_slice(&lift_param.to_le_bytes());
    debug_assert_eq!(out.len(), HEADER_SIZE);
}

/// Encode raw passthrough fallback archive (`MODE_RAW_FALLBACK`, exact +52 B overhead).
pub fn encode_raw_fallback(original: &[u8]) -> Vec<u8> {
    let digest = sha256_bytes(original);
    let mut out = Vec::with_capacity(HEADER_SIZE + original.len());
    write_header(
        &mut out,
        ArchiveMode::RawFallback,
        LiftMode::None,
        1,
        original.len() as u64,
        &digest,
        0,
    );
    out.extend_from_slice(original);
    out
}

/// Encode a single-channel or multi-channel fixed-stride archive using `KolVM` recipes + best residual codec.
/// Automatically falls back to `MODE_RAW_FALLBACK` if program+residual is not strictly smaller!
pub fn encode_with_recipes(
    original: &[u8],
    lift: LiftMode,
    specs: &[ChannelSpec],
    limits: DecompressLimits,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    if specs.is_empty() || specs.len() > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
    }
    let widths: Vec<u8> = specs.iter().map(|s| s.elem_width).collect();
    let channels: Vec<Vec<u8>> = match lift {
        LiftMode::None => {
            if specs.len() != 1 {
                return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
            }
            vec![original.to_vec()]
        }
        LiftMode::FixedStride => lift_fixed_stride(original, &widths)?,
    };

    let stride: u32 = widths.iter().map(|&w| w as u32).sum();
    let digest = sha256_bytes(original);

    let mut archive = Vec::new();
    write_header(
        &mut archive,
        ArchiveMode::ProgramResidual,
        lift,
        specs.len() as u8,
        original.len() as u64,
        &digest,
        if lift == LiftMode::FixedStride { stride } else { 0 },
    );

    let mut decoded_prior: Vec<Vec<u8>> = Vec::with_capacity(specs.len());
    let mut ch_stats: Vec<ChannelStats> = Vec::with_capacity(specs.len());
    let mut total_prog_bytes = 0usize;
    let mut total_residual_bytes = 0usize;

    for (idx, (spec, ch_data)) in specs.iter().zip(channels.iter()).enumerate() {
        let vm_limits = VmLimits {
            max_fuel: limits
                .max_fuel_per_channel
                .unwrap_or_else(|| VmLimits::default_for_output(ch_data.len()).max_fuel),
            max_scratch_words: limits.max_scratch_words,
        };
        let outcome = execute_vm(&spec.bytecode, ch_data.len(), &decoded_prior, vm_limits)?;
        let (codec, res_payload) = encode_best_residual(ch_data, &outcome.output, spec.elem_width)?;

        encode_u64(ch_data.len() as u64, &mut archive);
        archive.push(spec.elem_width);
        archive.push(codec as u8);
        encode_u64(spec.bytecode.len() as u64, &mut archive);
        archive.extend_from_slice(&spec.bytecode);
        encode_u64(res_payload.len() as u64, &mut archive);
        archive.extend_from_slice(&res_payload);

        total_prog_bytes += spec.bytecode.len();
        total_residual_bytes += res_payload.len();
        ch_stats.push(ChannelStats {
            channel_len: ch_data.len(),
            elem_width: spec.elem_width,
            prog_bytes: spec.bytecode.len(),
            residual_codec: codec,
            residual_bytes: res_payload.len(),
            fuel_used: outcome.fuel_used,
        });

        // Push exact true channel bytes (which decoder will reconstruct identically) for downstream channels.
        let _ = idx;
        decoded_prior.push(ch_data.clone());
    }

    // Automatic MDL fallback guarantee: never emit larger than MODE_RAW_FALLBACK!
    let raw_size = HEADER_SIZE + original.len();
    if archive.len() >= raw_size {
        let fb = encode_raw_fallback(original);
        let summary = ArchiveSummary {
            version: FORMAT_VERSION,
            mode: ArchiveMode::RawFallback,
            lift: LiftMode::None,
            num_channels: 1,
            original_size: original.len() as u64,
            archive_size: fb.len(),
            sha256: digest,
            total_prog_bytes: 0,
            total_residual_bytes: original.len(),
            channels: Vec::new(),
        };
        return Ok((fb, summary));
    }

    let summary = ArchiveSummary {
        version: FORMAT_VERSION,
        mode: ArchiveMode::ProgramResidual,
        lift,
        num_channels: specs.len() as u8,
        original_size: original.len() as u64,
        archive_size: archive.len(),
        sha256: digest,
        total_prog_bytes,
        total_residual_bytes,
        channels: ch_stats,
    };
    Ok((archive, summary))
}

/// Decompress any `.kol` v1 archive with zero AI, hard safety limits, and mandatory `SHA-256` verification.
pub fn decompress(
    archive: &[u8],
    limits: DecompressLimits,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    if archive.len() < HEADER_SIZE {
        return Err(ArchiveError::TruncatedHeader);
    }
    if archive[0..4] != MAGIC {
        return Err(ArchiveError::InvalidMagic);
    }
    let version = archive[4];
    if version != FORMAT_VERSION {
        return Err(ArchiveError::UnsupportedVersion(version));
    }
    let mode = match archive[5] {
        0x00 => ArchiveMode::RawFallback,
        0x01 => ArchiveMode::ProgramResidual,
        other => return Err(ArchiveError::UnsupportedMode(other)),
    };
    let lift = match archive[6] {
        0x00 => LiftMode::None,
        0x01 => LiftMode::FixedStride,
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
    let original_size = original_size_u64 as usize;

    let mut expected_sha = [0u8; 32];
    expected_sha.copy_from_slice(&archive[16..48]);

    let mut pos = HEADER_SIZE;

    let (reconstructed, ch_stats, total_prog_bytes, total_residual_bytes) = match mode {
        ArchiveMode::RawFallback => {
            if num_channels != 1 || lift != LiftMode::None {
                return Err(ArchiveError::InvalidChannelCount(num_channels));
            }
            if pos + original_size != archive.len() {
                return Err(ArchiveError::TruncatedPayload);
            }
            let data = archive[pos..pos + original_size].to_vec();
            (data, Vec::new(), 0usize, original_size)
        }
        ArchiveMode::ProgramResidual => {
            let mut decoded_channels: Vec<Vec<u8>> = Vec::with_capacity(num_channels as usize);
            let mut widths: Vec<u8> = Vec::with_capacity(num_channels as usize);
            let mut stats: Vec<ChannelStats> = Vec::with_capacity(num_channels as usize);
            let mut total_ch_bytes = 0usize;
            let mut total_prog = 0usize;
            let mut total_res = 0usize;

            for _ in 0..num_channels {
                let ch_len_u64 =
                    decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let ch_len =
                    usize::try_from(ch_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
                total_ch_bytes = total_ch_bytes
                    .checked_add(ch_len)
                    .ok_or(ArchiveError::SizeMismatch)?;
                if total_ch_bytes > original_size {
                    return Err(ArchiveError::SizeMismatch);
                }
                if pos + 2 > archive.len() {
                    return Err(ArchiveError::TruncatedPayload);
                }
                let elem_width = archive[pos];
                let codec = ResidualCodec::from_u8(archive[pos + 1])?;
                pos += 2;

                let prog_len_u64 =
                    decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let prog_len =
                    usize::try_from(prog_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
                if pos + prog_len > archive.len() {
                    return Err(ArchiveError::TruncatedPayload);
                }
                let prog_bytes = &archive[pos..pos + prog_len];
                pos += prog_len;

                let res_len_u64 =
                    decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
                let res_len =
                    usize::try_from(res_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
                if pos + res_len > archive.len() {
                    return Err(ArchiveError::TruncatedPayload);
                }
                let res_bytes = &archive[pos..pos + res_len];
                pos += res_len;

                let vm_limits = VmLimits {
                    max_fuel: limits
                        .max_fuel_per_channel
                        .unwrap_or_else(|| VmLimits::default_for_output(ch_len).max_fuel),
                    max_scratch_words: limits.max_scratch_words,
                };
                let mut outcome = execute_vm(prog_bytes, ch_len, &decoded_channels, vm_limits)?;
                decode_and_apply_residual(&mut outcome.output, codec, res_bytes, elem_width)?;

                widths.push(elem_width);
                decoded_channels.push(outcome.output);
                total_prog += prog_len;
                total_res += res_len;
                stats.push(ChannelStats {
                    channel_len: ch_len,
                    elem_width,
                    prog_bytes: prog_len,
                    residual_codec: codec,
                    residual_bytes: res_len,
                    fuel_used: outcome.fuel_used,
                });
            }

            if pos != archive.len() {
                return Err(ArchiveError::TrailingBytes);
            }
            if total_ch_bytes != original_size {
                return Err(ArchiveError::SizeMismatch);
            }

            let out = match lift {
                LiftMode::None => decoded_channels.into_iter().next().unwrap_or_default(),
                LiftMode::FixedStride => {
                    unlift_fixed_stride(&decoded_channels, &widths, original_size)?
                }
            };
            (out, stats, total_prog, total_res)
        }
    };

    if reconstructed.len() != original_size {
        return Err(ArchiveError::SizeMismatch);
    }

    let actual_sha = sha256_bytes(&reconstructed);
    if actual_sha != expected_sha {
        return Err(ArchiveError::ChecksumMismatch);
    }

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
