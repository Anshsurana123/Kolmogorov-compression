//! CLI subcommand modules and shared parsing/formatting helpers.

pub mod decode;
pub mod encode;
pub mod eval;
pub mod fuzz;
pub mod query;
pub mod selftest;

use std::fs;

use kol_core::archive::ArchiveMode;

pub(crate) fn parse_byte_size(s: &str) -> Result<usize, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Err("empty size".to_string());
    }
    let last = trimmed.as_bytes()[trimmed.len() - 1];
    let (num_str, mult): (&str, usize) = match last {
        b'k' | b'K' => (&trimmed[..trimmed.len() - 1], 1024),
        b'm' | b'M' => (&trimmed[..trimmed.len() - 1], 1024 * 1024),
        b'g' | b'G' => (&trimmed[..trimmed.len() - 1], 1024 * 1024 * 1024),
        _ => (trimmed, 1),
    };
    let base: usize = num_str
        .parse()
        .map_err(|_| format!("invalid size: {}", s))?;
    base.checked_mul(mult)
        .ok_or_else(|| format!("size overflow: {}", s))
}

pub(crate) fn load_bytecode_arg(arg: &str) -> Result<Vec<u8>, String> {
    if let Some(path) = arg.strip_prefix('@') {
        fs::read(path).map_err(|e| format!("failed to read bytecode file {}: {}", path, e))
    } else {
        decode_hex(arg)
    }
}

pub(crate) fn mode_name(mode: ArchiveMode) -> &'static str {
    match mode {
        ArchiveMode::RawFallback => "RAW_FALLBACK",
        ArchiveMode::ProgramResidual => "PROGRAM_RESIDUAL",
        ArchiveMode::ZstdFallback => "ZSTD_FALLBACK",
        ArchiveMode::ChunkedStream => "CHUNKED_STREAM",
        ArchiveMode::ConditionalDelta => "CONDITIONAL_DELTA",
    }
}

pub(crate) fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
    let trimmed = s.trim();
    if trimmed.is_empty() {
        return Ok(Vec::new());
    }
    if trimmed.len() % 2 != 0 {
        return Err("odd hex length".to_string());
    }
    let bytes = trimmed.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    for i in (0..bytes.len()).step_by(2) {
        let hi = (bytes[i] as char)
            .to_digit(16)
            .ok_or_else(|| "invalid hex char".to_string())?;
        let lo = (bytes[i + 1] as char)
            .to_digit(16)
            .ok_or_else(|| "invalid hex char".to_string())?;
        out.push(((hi << 4) | lo) as u8);
    }
    Ok(out)
}

pub(crate) fn hex_digest(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        s.push_str(&format!("{:02x}", b));
    }
    s
}
