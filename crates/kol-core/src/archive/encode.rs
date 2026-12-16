//! Archive v1–v5 encoders (raw/zstd fallbacks, chunked streams, lifted v1–v4 channels,
//! `0x0D CL_BB_ANS`, and `0x04 MODE_CONDITIONAL_DELTA`).

use alloc::vec;
use alloc::vec::Vec;

use super::{
    lift_csv_schema, lift_fixed_stride, map_kolvec_err, sha256_bytes, tier_fuel_cap,
    tier_scratch_cap_bytes, write_header, write_header_ver, ArchiveError, ArchiveMode,
    ArchiveSummary, ChannelSpec, ChannelStats, CsvSchema, DecompressLimits, EncodeOptions,
    LiftConfig, LiftMode, FORMAT_VERSION, FORMAT_VERSION_V2, FORMAT_VERSION_V3, FORMAT_VERSION_V4,
    FORMAT_VERSION_V5, HEADER_SIZE, MAX_CHANNELS, MAX_COMPUTE_TIER,
};
use crate::bbans::{encode_bb_ans_channel, BbAnsConfig};
use crate::framed::{encode_framed_schema, lift_framed_binary, FramedBinarySchema};
use crate::kolvec::{encode_kolvec_channel, is_kolvec_program, DEFAULT_CKPT_ELEMS};
use crate::residual::{
    encode_best_closed_loop, encode_best_residual_with_options, encode_exception_patch,
    ClLatentRecorder, ClPredRecorder, ClRangeDistEnc, ResidualCodec, ResidualOptions,
};
use crate::table::{encode_table_schema, lift_general_table, GeneralTableSchema};
use crate::varint::encode_u64;
use crate::vm::{
    detect_closed_loop_kind, execute_vm_closed_loop_versioned, execute_vm_versioned,
    has_v5_opcodes, VmLimits,
};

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
