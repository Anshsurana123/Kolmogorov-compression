//! Self-contained `.kol` v1 binary archive encoder, decoder, channel unlifter, and `SHA-256` verifier.

use alloc::vec;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::bbans::{decode_bb_ans_channel, encode_bb_ans_channel, BbAnsConfig};
use crate::disasm::disassemble_bytecode_bounded;
use crate::framed::{
    decode_framed_schema, encode_framed_schema, lift_framed_binary, unlift_framed_binary,
    FramedBinarySchema,
};
use crate::kolvec::{
    decode_kolvec_channel, decode_kolvec_channel_slice, encode_kolvec_channel, is_kolvec_program,
    parse_checkpoint_table, KolVecError, DEFAULT_CKPT_ELEMS,
};
use crate::residual::{
    decode_and_apply_residual, encode_best_closed_loop, encode_best_residual_with_options,
    encode_exception_patch, ClLatentRecorder, ClPredRecorder, ClRangeDistDec, ClRangeDistEnc,
    ClRansDec, ResidualCodec, ResidualError, ResidualOptions,
};
use crate::table::{
    decode_table_exceptions, decode_table_schema, encode_table_schema, lift_general_table,
    unlift_general_table_with_excs, GeneralTableSchema, TableColKind,
};
use crate::varint::{decode_u64, encode_u64};
use crate::vm::{
    detect_closed_loop_kind, execute_vm_closed_loop_versioned, execute_vm_versioned,
    has_v5_opcodes, VmError, VmLimits,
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

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct CsvSchema {
    pub header_bytes: Vec<u8>,
    pub delimiter: u8,
    pub crlf: bool,
    pub trailing_newline: bool,
    pub num_rows: usize,
}

fn push_i32_ascii(val: i32, out: &mut Vec<u8>) {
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
    let mut buf = [0u8; 10];
    let mut n = 0usize;
    while mag > 0 {
        buf[n] = b'0' + (mag % 10) as u8;
        mag /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        out.push(buf[n]);
    }
}

fn parse_i32_ascii_strict(slice: &[u8]) -> Option<i32> {
    if slice.is_empty() {
        return None;
    }
    let (neg, digits) = if slice[0] == b'-' {
        (true, &slice[1..])
    } else {
        (false, slice)
    };
    if digits.is_empty() || (digits.len() > 1 && digits[0] == b'0') {
        return None; // Reject leading zeros so ASCII formatting stays canonically bit-exact!
    }
    let mut acc: i64 = 0;
    for &b in digits {
        if !(b'0'..=b'9').contains(&b) {
            return None;
        }
        acc = acc * 10 + (b - b'0') as i64;
        if acc > 2_147_483_648 {
            return None;
        }
    }
    let signed = if neg { -acc } else { acc };
    i32::try_from(signed).ok()
}

/// Losslessly lift an ASCII integer CSV file into `M` parallel `i32` channels + compact `CsvSchema`.
/// Guarantees 100% bit-exact reversibility by verifying round-trip byte equality before returning.
pub fn lift_csv_schema(input: &[u8], delimiter: u8) -> Result<(CsvSchema, Vec<Vec<u8>>), ArchiveError> {
    if input.is_empty() {
        return Err(ArchiveError::SizeMismatch);
    }
    let first_nl = input.iter().position(|&b| b == b'\n').ok_or(ArchiveError::SizeMismatch)?;
    let crlf = first_nl > 0 && input[first_nl - 1] == b'\r';
    let trailing_newline = *input.last().unwrap() == b'\n';

    let first_line_end = if crlf { first_nl - 1 } else { first_nl };
    let first_line = &input[..first_line_end];

    // Detect whether line 0 is a non-numeric text header or already a data row.
    let first_is_data = first_line
        .split(|&b| b == delimiter)
        .all(|tok| parse_i32_ascii_strict(tok).is_some());

    let (header_bytes, body) = if first_is_data {
        (Vec::new(), input)
    } else {
        (input[..=first_nl].to_vec(), &input[first_nl + 1..])
    };

    let body_trimmed = if trailing_newline {
        let end = body.len();
        if crlf && end >= 2 && body[end - 2] == b'\r' && body[end - 1] == b'\n' {
            &body[..end - 2]
        } else if end >= 1 && body[end - 1] == b'\n' {
            &body[..end - 1]
        } else {
            body
        }
    } else {
        body
    };
    if body_trimmed.is_empty() {
        return Err(ArchiveError::SizeMismatch);
    }

    let mut rows_parsed: Vec<Vec<i32>> = Vec::new();
    let mut num_cols: Option<usize> = None;

    let mut start = 0usize;
    while start <= body_trimmed.len() {
        let next_nl = body_trimmed[start..]
            .iter()
            .position(|&b| b == b'\n')
            .map(|rel| start + rel);
        let (line_end, next_start) = match next_nl {
            Some(nl) => {
                let le = if crlf && nl > start && body_trimmed[nl - 1] == b'\r' {
                    nl - 1
                } else {
                    nl
                };
                (le, nl + 1)
            }
            None => (body_trimmed.len(), body_trimmed.len() + 1),
        };
        let line = &body_trimmed[start..line_end];
        let mut row = Vec::new();
        for tok in line.split(|&b| b == delimiter) {
            let v = parse_i32_ascii_strict(tok).ok_or(ArchiveError::SizeMismatch)?;
            row.push(v);
        }
        match num_cols {
            None => {
                if row.is_empty() || row.len() > MAX_CHANNELS {
                    return Err(ArchiveError::InvalidChannelCount(row.len() as u8));
                }
                num_cols = Some(row.len());
            }
            Some(m) if row.len() != m => return Err(ArchiveError::SizeMismatch),
            _ => {}
        }
        rows_parsed.push(row);
        start = next_start;
    }

    let m = num_cols.ok_or(ArchiveError::SizeMismatch)?;
    let num_rows = rows_parsed.len();
    let mut channels: Vec<Vec<u8>> = (0..m).map(|_| Vec::with_capacity(num_rows * 4)).collect();
    for row in &rows_parsed {
        for (c, &v) in row.iter().enumerate() {
            channels[c].extend_from_slice(&v.to_le_bytes());
        }
    }

    let schema = CsvSchema {
        header_bytes,
        delimiter,
        crlf,
        trailing_newline,
        num_rows,
    };

    // Strict bit-exact safety verification before approving CSV lift!
    let verify = unlift_csv_schema(&schema, &channels, input.len())?;
    if verify != input {
        return Err(ArchiveError::SizeMismatch);
    }

    Ok((schema, channels))
}

/// Reconstruct exact ASCII CSV bytes from `CsvSchema` + `M` parallel `i32` channels (`#![no_std]`).
#[inline(never)]
pub fn unlift_csv_schema(
    schema: &CsvSchema,
    channels: &[Vec<u8>],
    expected_len: usize,
) -> Result<Vec<u8>, ArchiveError> {
    let m = channels.len();
    if m == 0 || m > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(m as u8));
    }
    let ch_bytes = schema
        .num_rows
        .checked_mul(4)
        .ok_or(ArchiveError::SizeMismatch)?;
    for ch in channels {
        if ch.len() != ch_bytes {
            return Err(ArchiveError::SizeMismatch);
        }
    }

    let mut out = Vec::with_capacity(expected_len);
    out.extend_from_slice(&schema.header_bytes);
    for r in 0..schema.num_rows {
        let off = r * 4;
        for (c, ch) in channels.iter().enumerate() {
            if c > 0 {
                out.push(schema.delimiter);
            }
            let v = i32::from_le_bytes([ch[off], ch[off + 1], ch[off + 2], ch[off + 3]]);
            push_i32_ascii(v, &mut out);
            if out.len() > expected_len {
                return Err(ArchiveError::SizeMismatch);
            }
        }
        let is_last = r + 1 == schema.num_rows;
        if !is_last || schema.trailing_newline {
            if schema.crlf {
                out.push(b'\r');
            }
            out.push(b'\n');
        }
    }
    if out.len() != expected_len {
        return Err(ArchiveError::SizeMismatch);
    }
    Ok(out)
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
#[inline(never)]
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

/// Encode whole-file Zstandard fallback archive (`MODE_ZSTD_FALLBACK = 0x02`, `.kol` v2).
#[cfg(feature = "zstd-codec")]
pub fn encode_zstd_fallback(original: &[u8]) -> Result<Vec<u8>, ArchiveError> {
    let comp = crate::residual::zstd_compress_level(original, 19)?;
    if comp.len() >= original.len() {
        return Ok(encode_raw_fallback(original));
    }
    let digest = sha256_bytes(original);
    let mut out = Vec::with_capacity(HEADER_SIZE + comp.len());
    write_header_ver(
        &mut out,
        FORMAT_VERSION_V2,
        ArchiveMode::ZstdFallback,
        LiftMode::None,
        1,
        original.len() as u64,
        &digest,
        0,
    );
    out.extend_from_slice(&comp);
    Ok(out)
}

/// Encode best fallback (`ZstdFallback` if `allow_zstd` & smaller, else `RawFallback`).
pub fn encode_best_fallback(original: &[u8], allow_zstd: bool) -> (Vec<u8>, ArchiveSummary) {
    let digest = sha256_bytes(original);
    #[cfg(feature = "zstd-codec")]
    if allow_zstd {
        if let Ok(zf) = encode_zstd_fallback(original) {
            if zf.len() < HEADER_SIZE + original.len() {
                let is_z = zf[5] == ArchiveMode::ZstdFallback as u8;
                let summary = ArchiveSummary {
                    version: zf[4],
                    mode: if is_z {
                        ArchiveMode::ZstdFallback
                    } else {
                        ArchiveMode::RawFallback
                    },
                    lift: LiftMode::None,
                    num_channels: 1,
                    original_size: original.len() as u64,
                    archive_size: zf.len(),
                    sha256: digest,
                    total_prog_bytes: 0,
                    total_residual_bytes: zf.len().saturating_sub(HEADER_SIZE),
                    channels: Vec::new(),
                };
                return (zf, summary);
            }
        }
    }
    let _ = allow_zstd;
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
    (fb, summary)
}

/// Wrap an ordered list of independent `.kol` sub-archives into a `MODE_CHUNKED_STREAM (0x03)` `.kol` v2 archive.
/// Enables $O(\text{chunk\_size})$ bounded-RAM streaming decompression and $O(\log K)$ random access!
pub fn encode_chunked_stream(
    original: &[u8],
    chunks: &[(Vec<u8>, usize)],
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    let digest = sha256_bytes(original);
    let total_raw: usize = chunks.iter().map(|(_, r)| *r).sum();
    if total_raw != original.len() {
        return Err(ArchiveError::SizeMismatch);
    }
    let mut out = Vec::new();
    write_header_ver(
        &mut out,
        FORMAT_VERSION_V2,
        ArchiveMode::ChunkedStream,
        LiftMode::None,
        1,
        original.len() as u64,
        &digest,
        0,
    );
    encode_u64(chunks.len() as u64, &mut out);
    for (arc, raw_len) in chunks {
        encode_u64(arc.len() as u64, &mut out);
        encode_u64(*raw_len as u64, &mut out);
    }
    let mut total_payload = 0usize;
    for (arc, _) in chunks {
        total_payload += arc.len();
        out.extend_from_slice(arc);
    }
    let summary = ArchiveSummary {
        version: FORMAT_VERSION_V2,
        mode: ArchiveMode::ChunkedStream,
        lift: LiftMode::None,
        num_channels: 1,
        original_size: original.len() as u64,
        archive_size: out.len(),
        sha256: digest,
        total_prog_bytes: 0,
        total_residual_bytes: total_payload,
        channels: Vec::new(),
    };
    Ok((out, summary))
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

/// Encode a single-channel or multi-channel archive using legacy `.kol` v1 format (backward compatible).
pub fn encode_with_recipes(
    original: &[u8],
    lift: LiftMode,
    specs: &[ChannelSpec],
    limits: DecompressLimits,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    encode_with_recipes_options(original, lift, specs, limits, EncodeOptions::V1)
}

/// Encode an archive with explicit `.kol` version (v1 or v2) and ADR-004 `$C_minimal$` / `$C_full$` codec options.
pub fn encode_with_recipes_options(
    original: &[u8],
    lift: LiftMode,
    specs: &[ChannelSpec],
    limits: DecompressLimits,
    opts: EncodeOptions,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    let cfg = match lift {
        LiftMode::None => LiftConfig::None,
        LiftMode::FixedStride => LiftConfig::FixedStride,
        LiftMode::CsvSchema => LiftConfig::CsvSchema,
        LiftMode::GeneralTable | LiftMode::FramedBinary => return Err(ArchiveError::UnsupportedLift(lift as u8)),
    };
    encode_with_lift_config(original, &cfg, specs, limits, opts)
}

fn map_kolvec_err(e: KolVecError) -> ArchiveError {
    match e {
        KolVecError::Vm(ve) => ArchiveError::Vm(ve),
        KolVecError::Residual(re) => ArchiveError::Residual(re),
        KolVecError::InvalidCheckpoint => ArchiveError::Residual(ResidualError::CorruptStream),
        KolVecError::SliceOutOfBounds => ArchiveError::SizeMismatch,
    }
}

/// Encode one channel (open-loop v1/v2/v3, closed-loop v3 `KolVM-CL`, OR v4 `KolVec` SIMD + 64K checkpoints).
pub fn encode_channel_any(
    ch_data: &[u8],
    elem_width: u8,
    bytecode: &[u8],
    decoded_prior: &[Vec<u8>],
    latent_vals: Option<&[i64]>,
    vm_limits: VmLimits,
    version: u8,
    res_opts: ResidualOptions,
) -> Result<(ResidualCodec, Vec<u8>, u64), ArchiveError> {
    if version >= FORMAT_VERSION_V4 && is_kolvec_program(bytecode) {
        let (codec_u8, payload) = encode_kolvec_channel(
            ch_data,
            elem_width,
            bytecode,
            decoded_prior,
            DEFAULT_CKPT_ELEMS,
            latent_vals,
        )
        .map_err(map_kolvec_err)?;
        let codec = ResidualCodec::from_u8(codec_u8)?;
        let blocks = (ch_data.len() / (elem_width as usize).max(1) + 63) / 64;
        return Ok((codec, payload, blocks as u64));
    }
    let cl_kind = if version >= FORMAT_VERSION_V3 {
        detect_closed_loop_kind(bytecode)
    } else {
        0
    };
    match cl_kind {
        0 => {
            let outcome =
                execute_vm_versioned(bytecode, ch_data.len(), decoded_prior, vm_limits, version)?;
            let (codec, res_payload) =
                encode_best_residual_with_options(ch_data, &outcome.output, elem_width, res_opts)?;
            Ok((codec, res_payload, outcome.fuel_used))
        }
        1 => {
            let mut rec = ClPredRecorder::new(ch_data, elem_width);
            let outcome = execute_vm_closed_loop_versioned(
                bytecode,
                ch_data.len(),
                elem_width,
                decoded_prior,
                vm_limits,
                version,
                &mut rec,
            )?;
            if outcome.output.len() != ch_data.len() {
                return Err(ArchiveError::SizeMismatch);
            }
            let (codec, res_payload) = encode_best_closed_loop(&rec.pairs, elem_width, false, &[]);
            Ok((codec, res_payload, outcome.fuel_used))
        }
        2 => {
            let lat = latent_vals.ok_or(ArchiveError::InvalidHeaderField)?;
            let mut rec = ClLatentRecorder::new(lat);
            let outcome = execute_vm_closed_loop_versioned(
                bytecode,
                ch_data.len(),
                elem_width,
                decoded_prior,
                vm_limits,
                version,
                &mut rec,
            )?;
            if outcome.output.len() != ch_data.len() {
                return Err(ArchiveError::SizeMismatch);
            }
            let exc_patch = encode_exception_patch(ch_data, &outcome.output, elem_width)?;
            let (codec, res_payload) =
                encode_best_closed_loop(&rec.pairs, elem_width, true, &exc_patch);
            Ok((codec, res_payload, outcome.fuel_used))
        }
        3 => {
            let mut enc = ClRangeDistEnc::new(ch_data);
            let outcome = execute_vm_closed_loop_versioned(
                bytecode,
                ch_data.len(),
                elem_width,
                decoded_prior,
                vm_limits,
                version,
                &mut enc,
            )?;
            if outcome.output.len() != ch_data.len() {
                return Err(ArchiveError::SizeMismatch);
            }
            Ok((ResidualCodec::ClRangeDist, enc.finish(), outcome.fuel_used))
        }
        _ => Err(ArchiveError::InvalidHeaderField),
    }
}

/// Encode an archive using any `LiftConfig` (including v2 `GeneralTable` and `FramedBinary`).
pub fn encode_with_lift_config(
    original: &[u8],
    lift_cfg: &LiftConfig,
    specs: &[ChannelSpec],
    limits: DecompressLimits,
    opts: EncodeOptions,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    encode_with_lift_config_v3(original, lift_cfg, specs, &[], limits, opts)
}

/// Encode an archive (v1, v2, or v3 `KolVM-CL` with Compute Tiers & optional bijective `STEP_LATENT` values).
pub fn encode_with_lift_config_v3(
    original: &[u8],
    lift_cfg: &LiftConfig,
    specs: &[ChannelSpec],
    latents: &[Option<Vec<i64>>],
    limits: DecompressLimits,
    opts: EncodeOptions,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    if specs.is_empty() || specs.len() > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
    }
    let lift = lift_cfg.mode();
    let any_v5 = specs.iter().any(|s| has_v5_opcodes(&s.bytecode));
    let any_vec = specs.iter().any(|s| is_kolvec_program(&s.bytecode));
    let any_cl = specs.iter().any(|s| detect_closed_loop_kind(&s.bytecode) != 0);
    let version = if opts.version >= FORMAT_VERSION_V5 || any_v5 {
        FORMAT_VERSION_V5
    } else if opts.version >= FORMAT_VERSION_V4 || any_vec {
        FORMAT_VERSION_V4
    } else if opts.version >= FORMAT_VERSION_V3 || opts.compute_tier > 0 || any_cl {
        FORMAT_VERSION_V3
    } else if opts.version >= FORMAT_VERSION_V2
        || matches!(lift, LiftMode::GeneralTable | LiftMode::FramedBinary)
    {
        FORMAT_VERSION_V2
    } else {
        FORMAT_VERSION
    };
    let compute_tier = if version >= FORMAT_VERSION_V3 {
        if opts.compute_tier > MAX_COMPUTE_TIER {
            return Err(ArchiveError::InvalidHeaderField);
        }
        opts.compute_tier
    } else {
        0
    };
    let scratch_words = if compute_tier == 0 {
        4096
    } else {
        let cap_words = tier_scratch_cap_bytes(original.len(), compute_tier) / 8;
        let sw = opts.scratch_words.max(4096);
        if sw > cap_words || sw > limits.max_scratch_words {
            return Err(ArchiveError::MemoryLimitExceeded {
                required: sw.saturating_mul(8),
                limit: cap_words.min(limits.max_scratch_words).saturating_mul(8),
            });
        }
        sw
    };
    let res_opts = ResidualOptions {
        allow_v2_codecs: version >= FORMAT_VERSION_V2,
        allow_zstd: version >= FORMAT_VERSION_V2 && opts.allow_zstd,
    };

    let widths: Vec<u8> = specs.iter().map(|s| s.elem_width).collect();
    let mut csv_schema_opt: Option<CsvSchema> = None;
    let mut table_schema_opt: Option<GeneralTableSchema> = None;
    let mut framed_schema_opt: Option<FramedBinarySchema> = None;

    let channels: Vec<Vec<u8>> = match lift_cfg {
        LiftConfig::None => {
            if specs.len() != 1 {
                return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
            }
            vec![original.to_vec()]
        }
        LiftConfig::FixedStride => lift_fixed_stride(original, &widths)?,
        LiftConfig::CsvSchema => {
            let (schema, chs) = lift_csv_schema(original, b',')?;
            if chs.len() != specs.len() {
                return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
            }
            csv_schema_opt = Some(schema);
            chs
        }
        LiftConfig::GeneralTable(template) => {
            let (schema, chs) = lift_general_table(original, template)?;
            if chs.len() != specs.len() {
                return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
            }
            table_schema_opt = Some(schema);
            chs
        }
        LiftConfig::FramedBinary(schema) => {
            let chs = lift_framed_binary(original, schema)?;
            if chs.len() != specs.len() {
                return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
            }
            framed_schema_opt = Some(schema.clone());
            chs
        }
    };

    let stride: u32 = widths.iter().map(|&w| w as u32).sum();
    let digest = sha256_bytes(original);

    let mut archive = Vec::new();
    write_header_ver(
        &mut archive,
        version,
        ArchiveMode::ProgramResidual,
        lift,
        specs.len() as u8,
        original.len() as u64,
        &digest,
        if lift == LiftMode::FixedStride { stride } else { 0 },
    );

    if version >= FORMAT_VERSION_V3 {
        archive.push(compute_tier);
        if compute_tier >= 1 {
            encode_u64(scratch_words as u64, &mut archive);
        }
    }

    if let Some(ref schema) = csv_schema_opt {
        encode_u64(schema.header_bytes.len() as u64, &mut archive);
        archive.extend_from_slice(&schema.header_bytes);
        archive.push(schema.delimiter);
        let flags = (if schema.crlf { 1u8 } else { 0u8 })
            | (if schema.trailing_newline { 2u8 } else { 0u8 });
        archive.push(flags);
        encode_u64(schema.num_rows as u64, &mut archive);
    }
    if let Some(ref schema) = table_schema_opt {
        encode_table_schema(schema, &mut archive);
    }
    if let Some(ref schema) = framed_schema_opt {
        encode_framed_schema(schema, &mut archive);
    }

    let mut decoded_prior: Vec<Vec<u8>> = Vec::with_capacity(specs.len());
    let mut ch_stats: Vec<ChannelStats> = Vec::with_capacity(specs.len());
    let mut total_prog_bytes = 0usize;
    let mut total_residual_bytes = 0usize;

    for (idx, (spec, ch_data)) in specs.iter().zip(channels.iter()).enumerate() {
        let vm_limits = VmLimits {
            max_fuel: limits
                .max_fuel_per_channel
                .unwrap_or_else(|| tier_fuel_cap(ch_data.len(), compute_tier)),
            max_scratch_words: scratch_words,
        };
        let lat_opt = latents.get(idx).and_then(|o| o.as_deref());
        let (codec, res_payload, fuel_used) = encode_channel_any(
            ch_data,
            spec.elem_width,
            &spec.bytecode,
            &decoded_prior,
            lat_opt,
            vm_limits,
            version,
            res_opts,
        )?;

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
            fuel_used,
        });

        decoded_prior.push(ch_data.clone());
    }

    // Automatic MDL fallback guarantee: never emit larger than RawFallback (or ZstdFallback if enabled)!
    let (fb_bytes, fb_summary) = encode_best_fallback(original, res_opts.allow_zstd);
    if archive.len() >= fb_bytes.len() {
        return Ok((fb_bytes, fb_summary));
    }

    let summary = ArchiveSummary {
        version,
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

/// Encode a single-channel Archive v5 using `0x0D CL_BB_ANS` (Bit-Back Variational rANS + `KolVM-CL`).
pub fn encode_single_channel_bb_ans(
    original: &[u8],
    elem_width: u8,
    pred_prog: &[u8],
    cfg: &BbAnsConfig<'_>,
    limits: DecompressLimits,
    opts: EncodeOptions,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    let compute_tier = opts.compute_tier.min(MAX_COMPUTE_TIER);
    let scratch_words = if compute_tier == 0 {
        4096
    } else {
        let cap_words = tier_scratch_cap_bytes(original.len(), compute_tier) / 8;
        opts.scratch_words.max(4096).min(cap_words).min(limits.max_scratch_words)
    };
    let vm_limits = VmLimits {
        max_fuel: limits
            .max_fuel_per_channel
            .unwrap_or_else(|| tier_fuel_cap(original.len(), compute_tier)),
        max_scratch_words: scratch_words,
    };
    let (res_payload, bb_stats) =
        encode_bb_ans_channel(original, elem_width, pred_prog, &[], cfg, vm_limits)?;
    let digest = sha256_bytes(original);
    let mut archive = Vec::with_capacity(HEADER_SIZE + 32 + pred_prog.len() + res_payload.len());
    write_header_ver(
        &mut archive,
        FORMAT_VERSION_V5,
        ArchiveMode::ProgramResidual,
        LiftMode::None,
        1,
        original.len() as u64,
        &digest,
        0,
    );
    archive.push(compute_tier);
    if compute_tier > 0 {
        encode_u64(scratch_words as u64, &mut archive);
    }
    encode_u64(original.len() as u64, &mut archive);
    archive.push(elem_width);
    archive.push(ResidualCodec::ClBbAns as u8);
    encode_u64(pred_prog.len() as u64, &mut archive);
    archive.extend_from_slice(pred_prog);
    encode_u64(res_payload.len() as u64, &mut archive);
    archive.extend_from_slice(&res_payload);

    let summary = ArchiveSummary {
        version: FORMAT_VERSION_V5,
        mode: ArchiveMode::ProgramResidual,
        lift: LiftMode::None,
        num_channels: 1,
        original_size: original.len() as u64,
        archive_size: archive.len(),
        sha256: digest,
        total_prog_bytes: pred_prog.len(),
        total_residual_bytes: res_payload.len(),
        channels: vec![ChannelStats {
            channel_len: original.len(),
            elem_width,
            prog_bytes: pred_prog.len(),
            residual_codec: ResidualCodec::ClBbAns,
            residual_bytes: res_payload.len(),
            fuel_used: bb_stats.fuel_used,
        }],
    };
    Ok((archive, summary))
}

/// Encode a content-addressed Conditional Kolmogorov Delta archive `K(y | x)` (`MODE_CONDITIONAL_DELTA = 0x04`, v5).
///
/// The base file `x` is cryptographically bound by `SHA-256(x)` and pre-loaded as `prior_channels[0..base_M]`,
/// allowing `y`'s `KolVM` / `KolVM-CL` / `KolVec` channel programs to synthesize nonlinear generative diffs `y = f(x) + r`.
pub fn encode_conditional_delta(
    target_y: &[u8],
    base_x: &[u8],
    base_stride_widths: Option<&[u8]>,
    lift_cfg: &LiftConfig,
    specs: &[ChannelSpec],
    latents: &[Option<Vec<i64>>],
    limits: DecompressLimits,
    opts: EncodeOptions,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    if specs.is_empty() || specs.len() > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
    }
    let lift = lift_cfg.mode();
    let compute_tier = opts.compute_tier.min(MAX_COMPUTE_TIER);
    let scratch_words = if compute_tier == 0 {
        4096
    } else {
        let cap_words = tier_scratch_cap_bytes(target_y.len(), compute_tier) / 8;
        opts.scratch_words.max(4096).min(cap_words).min(limits.max_scratch_words)
    };
    let res_opts = ResidualOptions {
        allow_v2_codecs: true,
        allow_zstd: opts.allow_zstd,
    };

    let base_sha = sha256_bytes(base_x);
    let base_channels: Vec<Vec<u8>> = match base_stride_widths {
        None => vec![base_x.to_vec()],
        Some(bw) => lift_fixed_stride(base_x, bw)?,
    };

    let widths: Vec<u8> = specs.iter().map(|s| s.elem_width).collect();
    let mut csv_schema_opt: Option<CsvSchema> = None;
    let mut table_schema_opt: Option<GeneralTableSchema> = None;
    let mut framed_schema_opt: Option<FramedBinarySchema> = None;

    let y_channels: Vec<Vec<u8>> = match lift_cfg {
        LiftConfig::None => {
            if specs.len() != 1 {
                return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
            }
            vec![target_y.to_vec()]
        }
        LiftConfig::FixedStride => lift_fixed_stride(target_y, &widths)?,
        LiftConfig::CsvSchema => {
            let (schema, chs) = lift_csv_schema(target_y, b',')?;
            if chs.len() != specs.len() {
                return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
            }
            csv_schema_opt = Some(schema);
            chs
        }
        LiftConfig::GeneralTable(schema) => {
            let (ts, chs) = lift_general_table(target_y, schema)?;
            if chs.len() != specs.len() {
                return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
            }
            table_schema_opt = Some(ts);
            chs
        }
        LiftConfig::FramedBinary(schema) => {
            let chs = lift_framed_binary(target_y, schema)?;
            if chs.len() != specs.len() {
                return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
            }
            framed_schema_opt = Some(schema.clone());
            chs
        }
    };

    let digest_y = sha256_bytes(target_y);
    let lift_param: u32 = if lift == LiftMode::FixedStride {
        widths.iter().map(|&w| w as u32).sum()
    } else {
        0
    };

    let mut archive = Vec::new();
    write_header_ver(
        &mut archive,
        FORMAT_VERSION_V5,
        ArchiveMode::ConditionalDelta,
        lift,
        specs.len() as u8,
        target_y.len() as u64,
        &digest_y,
        lift_param,
    );
    // Conditional Delta prefix: base_sha256 (32B) + base_size (u64 LE) + base_lift_flags (u8) [+ widths]
    archive.extend_from_slice(&base_sha);
    archive.extend_from_slice(&(base_x.len() as u64).to_le_bytes());
    match base_stride_widths {
        None => archive.push(0u8),
        Some(bw) => {
            archive.push(1u8);
            archive.push(bw.len() as u8);
            archive.extend_from_slice(bw);
        }
    }
    archive.push(compute_tier);
    if compute_tier > 0 {
        encode_u64(scratch_words as u64, &mut archive);
    }

    if let Some(ref schema) = csv_schema_opt {
        encode_u64(schema.header_bytes.len() as u64, &mut archive);
        archive.extend_from_slice(&schema.header_bytes);
        archive.push(schema.delimiter);
        let flags = (if schema.crlf { 1u8 } else { 0u8 })
            | (if schema.trailing_newline { 2u8 } else { 0u8 });
        archive.push(flags);
        encode_u64(schema.num_rows as u64, &mut archive);
    }
    if let Some(ref schema) = table_schema_opt {
        encode_table_schema(schema, &mut archive);
    }
    if let Some(ref schema) = framed_schema_opt {
        encode_framed_schema(schema, &mut archive);
    }

    let mut prior_pool: Vec<Vec<u8>> = base_channels;
    let mut ch_stats = Vec::with_capacity(specs.len());
    let mut total_prog_bytes = 0usize;
    let mut total_residual_bytes = 0usize;

    for (idx, (spec, ch_data)) in specs.iter().zip(y_channels.iter()).enumerate() {
        let vm_limits = VmLimits {
            max_fuel: limits
                .max_fuel_per_channel
                .unwrap_or_else(|| tier_fuel_cap(ch_data.len(), compute_tier)),
            max_scratch_words: scratch_words,
        };
        let lat_opt = latents.get(idx).and_then(|o| o.as_deref());
        let (codec, res_payload, fuel_used) = encode_channel_any(
            ch_data,
            spec.elem_width,
            &spec.bytecode,
            &prior_pool,
            lat_opt,
            vm_limits,
            FORMAT_VERSION_V5,
            res_opts,
        )?;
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
            fuel_used,
        });
        prior_pool.push(ch_data.clone());
    }

    let summary = ArchiveSummary {
        version: FORMAT_VERSION_V5,
        mode: ArchiveMode::ConditionalDelta,
        lift,
        num_channels: specs.len() as u8,
        original_size: target_y.len() as u64,
        archive_size: archive.len(),
        sha256: digest_y,
        total_prog_bytes,
        total_residual_bytes,
        channels: ch_stats,
    };
    Ok((archive, summary))
}

#[inline]
fn take_slice<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], ArchiveError> {
    let end = pos.checked_add(len).ok_or(ArchiveError::TruncatedPayload)?;
    let slice = data.get(*pos..end).ok_or(ArchiveError::TruncatedPayload)?;
    *pos = end;
    Ok(slice)
}

#[inline(never)]
fn decode_cl_channel(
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
