//! Self-contained `.kol` v1 binary archive encoder, decoder, channel unlifter, and `SHA-256` verifier.

use alloc::vec;
use alloc::vec::Vec;
use sha2::{Digest, Sha256};

use crate::disasm::disassemble_bytecode;
use crate::framed::{
    decode_framed_schema, encode_framed_schema, lift_framed_binary, unlift_framed_binary,
    FramedBinarySchema,
};
use crate::residual::{
    decode_and_apply_residual, encode_best_residual_with_options, ResidualCodec, ResidualError,
    ResidualOptions,
};
use crate::table::{
    decode_table_schema, encode_table_schema, lift_general_table, unlift_general_table,
    GeneralTableSchema, TableColKind,
};
use crate::varint::{decode_u64, encode_u64};
use crate::vm::{execute_vm_versioned, VmError, VmLimits};

pub const MAGIC: [u8; 4] = *b"KOL1";
pub const FORMAT_VERSION: u8 = 0x01;
pub const FORMAT_VERSION_V2: u8 = 0x02;
pub const HEADER_SIZE: usize = 52;
pub const MAX_CHANNELS: usize = 64;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum ArchiveMode {
    RawFallback = 0x00,
    ProgramResidual = 0x01,
    ZstdFallback = 0x02,
    ChunkedStream = 0x03,
}

#[derive(Debug, Clone, Copy)]
pub struct EncodeOptions {
    pub version: u8,
    pub allow_zstd: bool,
}

impl EncodeOptions {
    pub const V1: Self = Self {
        version: FORMAT_VERSION,
        allow_zstd: false,
    };
    pub const V2_MINIMAL: Self = Self {
        version: FORMAT_VERSION_V2,
        allow_zstd: false,
    };
    pub const V2_FULL: Self = Self {
        version: FORMAT_VERSION_V2,
        allow_zstd: true,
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
}

impl DecompressLimits {
    pub fn with_max_output(max_output_bytes: usize) -> Self {
        Self {
            max_output_bytes,
            max_total_memory_bytes: max_output_bytes
                .saturating_mul(2)
                .saturating_add(4 * 1024 * 1024),
            max_fuel_per_channel: None,
            max_scratch_words: 4096,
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

/// Encode an archive using any `LiftConfig` (including v2 `GeneralTable` and `FramedBinary`).
pub fn encode_with_lift_config(
    original: &[u8],
    lift_cfg: &LiftConfig,
    specs: &[ChannelSpec],
    limits: DecompressLimits,
    opts: EncodeOptions,
) -> Result<(Vec<u8>, ArchiveSummary), ArchiveError> {
    if specs.is_empty() || specs.len() > MAX_CHANNELS {
        return Err(ArchiveError::InvalidChannelCount(specs.len() as u8));
    }
    let lift = lift_cfg.mode();
    let version = if opts.version >= FORMAT_VERSION_V2
        || matches!(lift, LiftMode::GeneralTable | LiftMode::FramedBinary)
    {
        FORMAT_VERSION_V2
    } else {
        FORMAT_VERSION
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
                .unwrap_or_else(|| VmLimits::default_for_output(ch_data.len()).max_fuel),
            max_scratch_words: limits.max_scratch_words,
        };
        let outcome =
            execute_vm_versioned(&spec.bytecode, ch_data.len(), &decoded_prior, vm_limits, version)?;
        let (codec, res_payload) =
            encode_best_residual_with_options(ch_data, &outcome.output, spec.elem_width, res_opts)?;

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

        let _ = idx;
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

#[inline]
fn take_slice<'a>(data: &'a [u8], pos: &mut usize, len: usize) -> Result<&'a [u8], ArchiveError> {
    let end = pos.checked_add(len).ok_or(ArchiveError::TruncatedPayload)?;
    let slice = data.get(*pos..end).ok_or(ArchiveError::TruncatedPayload)?;
    *pos = end;
    Ok(slice)
}

/// Decompress any `.kol` v1 archive with zero AI, hard safety limits, and mandatory `SHA-256` verification.
#[inline(never)]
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
    if version != FORMAT_VERSION && version != FORMAT_VERSION_V2 {
        return Err(ArchiveError::UnsupportedVersion(version));
    }
    let mode = match archive[5] {
        0x00 => ArchiveMode::RawFallback,
        0x01 => ArchiveMode::ProgramResidual,
        0x02 if version >= FORMAT_VERSION_V2 => ArchiveMode::ZstdFallback,
        0x03 if version >= FORMAT_VERSION_V2 => ArchiveMode::ChunkedStream,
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

    let mut expected_sha = [0u8; 32];
    expected_sha.copy_from_slice(&archive[16..48]);

    // Strictly validate header bytes 48..52 (`lift_param`) to prevent unverified byte smuggling.
    let lift_param = u32::from_le_bytes([archive[48], archive[49], archive[50], archive[51]]);
    if (mode != ArchiveMode::ProgramResidual || lift != LiftMode::FixedStride) && lift_param != 0 {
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
                let decoded = crate::residual::zstd_decompress_bounded(payload, original_size)?;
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
            let mut table: Vec<(usize, usize)> = Vec::with_capacity(num_chunks);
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
                sum_raw = sum_raw.checked_add(r_len).ok_or(ArchiveError::SizeMismatch)?;
                if sum_raw > original_size {
                    return Err(ArchiveError::SizeMismatch);
                }
                table.push((c_len, r_len));
            }
            if sum_raw != original_size {
                return Err(ArchiveError::SizeMismatch);
            }
            let mut out = Vec::with_capacity(original_size.min(64 * 1024));
            let mut tot_prog = 0usize;
            let mut tot_res = 0usize;
            for (c_len, r_len) in table {
                let sub_arc = take_slice(archive, &mut pos, c_len)?;
                // Prevent nested recursive ChunkedStream abuse (depth capped to 1).
                if sub_arc.len() >= 6 && sub_arc[5] == ArchiveMode::ChunkedStream as u8 {
                    return Err(ArchiveError::UnsupportedMode(ArchiveMode::ChunkedStream as u8));
                }
                let sub_limits = DecompressLimits {
                    max_output_bytes: r_len,
                    max_total_memory_bytes: limits.max_total_memory_bytes,
                    max_fuel_per_channel: limits.max_fuel_per_channel,
                    max_scratch_words: limits.max_scratch_words,
                };
                let (chunk_out, sub_sum) = decompress(sub_arc, sub_limits)?;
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
        ArchiveMode::ProgramResidual => {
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

            let table_schema_opt = if lift == LiftMode::GeneralTable {
                Some(decode_table_schema(
                    archive,
                    &mut pos,
                    num_channels as usize,
                    original_size,
                )?)
            } else {
                None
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

            let mut decoded_channels: Vec<Vec<u8>> = Vec::with_capacity(num_channels as usize);
            let mut widths: Vec<u8> = Vec::with_capacity(num_channels as usize);
            let mut stats: Vec<ChannelStats> = Vec::with_capacity(num_channels as usize);
            let mut total_ch_bytes = 0usize;
            let mut total_prog = 0usize;
            let mut total_res = 0usize;
            let max_ch_total = if let Some(exp_len) = expected_csv_ch_len {
                exp_len
                    .checked_mul(num_channels as usize)
                    .ok_or(ArchiveError::SizeMismatch)?
            } else if let Some(ref ts) = table_schema_opt {
                let mut sum_num = 0usize;
                let mut has_raw = false;
                for c in &ts.cols {
                    if c.kind == TableColKind::RawStringCol {
                        has_raw = true;
                    } else {
                        let cl = ts
                            .num_rows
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
            // Pre-check total RAM (decoded_channels + unlifted output) before any large VM allocation!
            let peak_needed = if lift == LiftMode::None {
                max_ch_total
            } else {
                max_ch_total.saturating_add(original_size)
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
                if let Some(ref ts) = table_schema_opt {
                    let c = &ts.cols[ch_i];
                    if c.kind != TableColKind::RawStringCol {
                        let exp = ts
                            .num_rows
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

                let vm_limits = VmLimits {
                    max_fuel: limits
                        .max_fuel_per_channel
                        .unwrap_or_else(|| VmLimits::default_for_output(ch_len).max_fuel),
                    max_scratch_words: limits.max_scratch_words,
                };
                let mut outcome =
                    execute_vm_versioned(prog_bytes, ch_len, &decoded_channels, vm_limits, version)?;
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
            if lift == LiftMode::FixedStride {
                let stride_sum: u32 = widths.iter().map(|&w| w as u32).sum();
                if lift_param != stride_sum {
                    return Err(ArchiveError::InvalidHeaderField);
                }
            }
            if matches!(lift, LiftMode::None | LiftMode::FixedStride) && total_ch_bytes != original_size {
                return Err(ArchiveError::SizeMismatch);
            }

            let out = match lift {
                LiftMode::None => decoded_channels.into_iter().next().unwrap_or_default(),
                LiftMode::FixedStride => {
                    unlift_fixed_stride(&decoded_channels, &widths, original_size)?
                }
                LiftMode::CsvSchema => {
                    let schema = csv_schema_opt.ok_or(ArchiveError::TruncatedPayload)?;
                    unlift_csv_schema(&schema, &decoded_channels, original_size)?
                }
                LiftMode::GeneralTable => {
                    let schema = table_schema_opt.ok_or(ArchiveError::TruncatedPayload)?;
                    unlift_general_table(&schema, &decoded_channels, original_size)?
                }
                LiftMode::FramedBinary => {
                    let schema = framed_schema_opt.ok_or(ArchiveError::TruncatedPayload)?;
                    unlift_framed_binary(&schema, &decoded_channels, original_size)?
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

/// Safely extract and disassemble every channel's `KolVM` bytecode from a `.kol` v1/v2 archive
/// without executing the VM (used by Web X-Ray and `kol-cli inspect --disasm`).
pub fn disassemble_archive_channels(archive: &[u8]) -> Result<Vec<alloc::string::String>, ArchiveError> {
    if archive.len() < HEADER_SIZE {
        return Err(ArchiveError::TruncatedHeader);
    }
    if archive[0..4] != MAGIC {
        return Err(ArchiveError::InvalidMagic);
    }
    let version = archive[4];
    if version != FORMAT_VERSION && version != FORMAT_VERSION_V2 {
        return Err(ArchiveError::UnsupportedVersion(version));
    }
    let mode = archive[5];
    if mode != ArchiveMode::ProgramResidual as u8 {
        return Ok(Vec::new());
    }
    let lift = archive[6];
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
    let orig_cap = usize::try_from(original_size_u64).unwrap_or(usize::MAX);
    let mut pos = HEADER_SIZE;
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
    for _ in 0..num_channels {
        let _ = decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        let _ = take_slice(archive, &mut pos, 2)?;
        let prog_len_u64 = decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        let prog_len = usize::try_from(prog_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
        let prog_bytes = take_slice(archive, &mut pos, prog_len)?;
        let res_len_u64 = decode_u64(archive, &mut pos).map_err(|_| ArchiveError::TruncatedPayload)?;
        let res_len = usize::try_from(res_len_u64).map_err(|_| ArchiveError::TruncatedPayload)?;
        let _ = take_slice(archive, &mut pos, res_len)?;
        out.push(disassemble_bytecode(prog_bytes));
    }
    Ok(out)
}
