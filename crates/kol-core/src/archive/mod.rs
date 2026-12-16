//! Self-contained `.kol` v1–v5 binary archive encoder, decoder, channel unlifter, and `SHA-256` verifier.

use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::framed::FramedBinarySchema;
use crate::kolvec::KolVecError;
use crate::residual::{ResidualCodec, ResidualError};
use crate::table::GeneralTableSchema;
use crate::vm::VmError;

mod decode;
mod encode;
mod inspect;
mod lift;

pub use decode::{decompress, decompress_conditional_delta, decompress_no_sha256};
#[cfg(feature = "zstd-codec")]
pub use encode::encode_zstd_fallback;
pub use encode::{
    encode_best_fallback, encode_channel_any, encode_chunked_stream, encode_conditional_delta,
    encode_raw_fallback, encode_single_channel_bb_ans, encode_with_lift_config,
    encode_with_lift_config_v3, encode_with_recipes, encode_with_recipes_options,
};
pub use inspect::{
    decompress_channels_slice, disassemble_archive_channels, disassemble_archive_channels_bounded,
    ChannelSliceResult,
};
pub use lift::{
    lift_csv_schema, lift_fixed_stride, unlift_csv_schema, unlift_fixed_stride, CsvSchema,
};

pub const MAGIC: [u8; 4] = *b"KOL1";
pub const FORMAT_VERSION: u8 = 0x01;
pub const FORMAT_VERSION_V2: u8 = 0x02;
pub const FORMAT_VERSION_V3: u8 = 0x03;
pub const FORMAT_VERSION_V4: u8 = 0x04;
pub const FORMAT_VERSION_V5: u8 = 0x05;
pub const MAX_COMPUTE_TIER: u8 = 2;
pub const HEADER_SIZE: usize = 52;
pub const MAX_CHANNELS: usize = 64;

/// Per-channel fuel cap for a given compute tier (`0` Real-Time, `1` Compute, `2` Archival).
#[inline]
pub fn tier_fuel_cap(ch_len: usize, tier: u8) -> u64 {
    match tier {
        0 => (ch_len as u64).saturating_mul(64).saturating_add(100_000),
        1 => (ch_len as u64)
            .saturating_mul(1024)
            .saturating_add(1_000_000),
        _ => (ch_len as u64)
            .saturating_mul(32_768)
            .saturating_add(16_000_000)
            .min(2_000_000_000),
    }
}

/// Proportional scratchpad byte cap (`<= 4 * original_size`, minimum `32 KiB`).
#[inline]
pub fn tier_scratch_cap_bytes(original_size: usize, tier: u8) -> usize {
    if tier == 0 {
        4096 * 8
    } else {
        original_size.saturating_mul(4).max(4096 * 8)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ArchiveMode {
    RawFallback = 0x00,
    ProgramResidual = 0x01,
    ZstdFallback = 0x02,
    ChunkedStream = 0x03,
    ConditionalDelta = 0x04,
}

#[derive(Debug, Clone, Copy)]
pub struct EncodeOptions {
    pub version: u8,
    pub allow_zstd: bool,
    pub compute_tier: u8,
    pub scratch_words: usize,
}

impl EncodeOptions {
    pub const V1: Self = Self {
        version: FORMAT_VERSION,
        allow_zstd: false,
        compute_tier: 0,
        scratch_words: 4096,
    };
    pub const V2_MINIMAL: Self = Self {
        version: FORMAT_VERSION_V2,
        allow_zstd: false,
        compute_tier: 0,
        scratch_words: 4096,
    };
    pub const V2_FULL: Self = Self {
        version: FORMAT_VERSION_V2,
        allow_zstd: true,
        compute_tier: 0,
        scratch_words: 4096,
    };
    pub const V3_MINIMAL: Self = Self {
        version: FORMAT_VERSION_V3,
        allow_zstd: false,
        compute_tier: 0,
        scratch_words: 4096,
    };
    pub const V3_FULL: Self = Self {
        version: FORMAT_VERSION_V3,
        allow_zstd: true,
        compute_tier: 0,
        scratch_words: 4096,
    };
    pub const V4_MINIMAL: Self = Self {
        version: FORMAT_VERSION_V4,
        allow_zstd: false,
        compute_tier: 0,
        scratch_words: 4096,
    };
    pub const V4_FULL: Self = Self {
        version: FORMAT_VERSION_V4,
        allow_zstd: true,
        compute_tier: 0,
        scratch_words: 4096,
    };
    pub const V5_MINIMAL: Self = Self {
        version: FORMAT_VERSION_V5,
        allow_zstd: false,
        compute_tier: 0,
        scratch_words: 4096,
    };
    pub const V5_FULL: Self = Self {
        version: FORMAT_VERSION_V5,
        allow_zstd: true,
        compute_tier: 0,
        scratch_words: 4096,
    };
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum LiftMode {
    None = 0x00,
    FixedStride = 0x01,
    CsvSchema = 0x02,
    GeneralTable = 0x03,
    FramedBinary = 0x04,
}

#[derive(Debug, Clone)]
pub enum LiftConfig {
    None,
    FixedStride,
    CsvSchema,
    GeneralTable(GeneralTableSchema),
    FramedBinary(FramedBinarySchema),
}

impl LiftConfig {
    pub fn mode(&self) -> LiftMode {
        match self {
            Self::None => LiftMode::None,
            Self::FixedStride => LiftMode::FixedStride,
            Self::CsvSchema => LiftMode::CsvSchema,
            Self::GeneralTable(_) => LiftMode::GeneralTable,
            Self::FramedBinary(_) => LiftMode::FramedBinary,
        }
    }
}

#[derive(Debug, Clone, Copy)]
pub struct DecompressLimits {
    pub max_output_bytes: usize,
    pub max_total_memory_bytes: usize,
    pub max_fuel_per_channel: Option<u64>,
    pub max_scratch_words: usize,
    pub max_compute_tier: u8,
}

impl DecompressLimits {
    pub fn with_max_output(max_output_bytes: usize) -> Self {
        Self {
            max_output_bytes,
            max_total_memory_bytes: max_output_bytes
                .saturating_mul(2)
                .saturating_add(4 * 1024 * 1024),
            max_fuel_per_channel: None,
            max_scratch_words: (max_output_bytes / 2).clamp(4096, 2 * 1024 * 1024),
            max_compute_tier: MAX_COMPUTE_TIER,
        }
    }
}

impl Default for DecompressLimits {
    fn default() -> Self {
        Self::with_max_output(256 * 1024 * 1024) // 256 MiB hard safety cap
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum ArchiveError {
    TruncatedHeader,
    InvalidMagic,
    UnsupportedVersion(u8),
    UnsupportedMode(u8),
    UnsupportedLift(u8),
    InvalidHeaderField,
    InvalidChannelCount(u8),
    OutputLimitExceeded { declared: u64, limit: usize },
    MemoryLimitExceeded { required: usize, limit: usize },
    TruncatedPayload,
    TrailingBytes,
    SizeMismatch,
    Vm(VmError),
    Residual(ResidualError),
    ChecksumMismatch,
    BaseRequired,
    BaseChecksumMismatch,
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

fn write_header_ver(
    out: &mut Vec<u8>,
    version: u8,
    mode: ArchiveMode,
    lift: LiftMode,
    num_channels: u8,
    original_size: u64,
    digest: &[u8; 32],
    lift_param: u32,
) {
    out.extend_from_slice(&MAGIC);
    out.push(version);
    out.push(mode as u8);
    out.push(lift as u8);
    out.push(num_channels);
    out.extend_from_slice(&original_size.to_le_bytes());
    out.extend_from_slice(digest);
    out.extend_from_slice(&lift_param.to_le_bytes());
    debug_assert_eq!(out.len(), HEADER_SIZE);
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
    write_header_ver(
        out,
        FORMAT_VERSION,
        mode,
        lift,
        num_channels,
        original_size,
        digest,
        lift_param,
    );
}

fn map_kolvec_err(e: KolVecError) -> ArchiveError {
    match e {
        KolVecError::Vm(ve) => ArchiveError::Vm(ve),
        KolVecError::Residual(re) => ArchiveError::Residual(re),
        KolVecError::InvalidCheckpoint => ArchiveError::Residual(ResidualError::CorruptStream),
        KolVecError::SliceOutOfBounds => ArchiveError::SizeMismatch,
    }
}


#[inline]
fn take_slice<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], ArchiveError> {
    let end = pos.checked_add(len).ok_or(ArchiveError::TruncatedPayload)?;
    let slice = data.get(*pos..end).ok_or(ArchiveError::TruncatedPayload)?;
    *pos = end;
    Ok(slice)
}
