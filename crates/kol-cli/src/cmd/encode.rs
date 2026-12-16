//! Archive packing (`pack`, `pack-bbans`) and standalone VM prediction (`predict`).

use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

use kol_core::archive::{
    decompress, decompress_conditional_delta, encode_best_fallback, encode_conditional_delta,
    encode_single_channel_bb_ans, encode_with_lift_config_v3, ArchiveMode, ChannelSpec,
    DecompressLimits, EncodeOptions, LiftConfig, LiftMode, FORMAT_VERSION, FORMAT_VERSION_V2,
    FORMAT_VERSION_V3, FORMAT_VERSION_V4, FORMAT_VERSION_V5, HEADER_SIZE,
};
use kol_core::bbans::BbAnsConfig;
use kol_core::framed::decode_framed_schema;
use kol_core::table::decode_table_schema;
use kol_core::vm::{execute_vm_versioned, VmLimits};

use super::{decode_hex, hex_digest, load_bytecode_arg, mode_name};

pub(crate) fn cmd_pack_bbans(
    in_path: &str,
    out_path: &str,
    elem_width: u8,
    num_params: usize,
    block_elems: usize,
    prior_scale: u32,
    post_scale: u32,
    scale_shift: u8,
    pred_arg: &str,
    post_arg: &str,
    tier: u8,
    scratch_words: usize,
    disable_bitback: bool,
    limits: DecompressLimits,
) {
    let raw = fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", in_path, e);
        process::exit(1);
    });
    let pred_prog = load_bytecode_arg(pred_arg).unwrap_or_else(|e| {
        eprintln!("Invalid pred_prog: {}", e);
        process::exit(2);
    });
    let post_prog = load_bytecode_arg(post_arg).unwrap_or_else(|e| {
        eprintln!("Invalid post_prog: {}", e);
        process::exit(2);
    });
    let cfg = BbAnsConfig {
        num_params,
        block_elems,
        prior_scale,
        post_scale,
        scale_shift,
        direct_k: false,
        disable_bitback,
        post_prog: &post_prog,
    };
    let eff_lim = DecompressLimits {
        max_output_bytes: limits.max_output_bytes.max(raw.len()),
        max_total_memory_bytes: limits.max_total_memory_bytes.max(raw.len() * 6 + 8 * 1024 * 1024),
        max_fuel_per_channel: limits.max_fuel_per_channel,
        max_scratch_words: limits.max_scratch_words.max(scratch_words),
        max_compute_tier: limits.max_compute_tier.max(tier),
    };
    let opts = EncodeOptions {
        version: FORMAT_VERSION_V5,
        allow_zstd: false,
        compute_tier: tier,
        scratch_words,
    };
    let (arc, sum) = encode_single_channel_bb_ans(&raw, elem_width, &pred_prog, &cfg, eff_lim, opts)
        .unwrap_or_else(|e| {
            eprintln!("BB-ANS encode failed: {:?}", e);
            process::exit(1);
        });
    let (dec, _) = decompress(&arc, eff_lim).unwrap_or_else(|e| {
        eprintln!("CRITICAL: BB-ANS self-verify failed: {:?}", e);
        process::exit(1);
    });
    if dec != raw {
        eprintln!("CRITICAL: BB-ANS decoded bytes mismatch!");
        process::exit(1);
    }
    fs::write(out_path, &arc).unwrap_or_else(|e| {
        eprintln!("Failed to write {}: {}", out_path, e);
        process::exit(1);
    });
    println!(
        "{{\"ok\":true,\"version\":{},\"mode\":\"PROGRAM_RESIDUAL\",\"codec\":\"CL_BB_ANS\",\"original_size\":{},\"archive_size\":{},\"prog_bytes\":{},\"residual_bytes\":{},\"fuel_used\":{},\"sha256\":\"{}\"}}",
        sum.version,
        sum.original_size,
        sum.archive_size,
        sum.total_prog_bytes,
        sum.total_residual_bytes,
        sum.channels[0].fuel_used,
        hex_digest(&sum.sha256)
    );
}

pub(crate) fn cmd_predict(target_bytes: usize, hex_or_file: &str, out_path: &str, prior_paths: &[String]) {
    let bytecode = load_bytecode_arg(hex_or_file).unwrap_or_else(|e| {
        eprintln!("Invalid bytecode: {}", e);
        process::exit(1);
    });
    let mut prior = Vec::with_capacity(prior_paths.len());
    for p in prior_paths {
        prior.push(fs::read(p).unwrap_or_else(|e| {
            eprintln!("Failed to read prior channel {}: {}", p, e);
            process::exit(1);
        }));
    }
    let limits = VmLimits::default_for_output(target_bytes);
    match execute_vm_versioned(&bytecode, target_bytes, &prior, limits, FORMAT_VERSION_V2) {
        Ok(outcome) => {
            fs::write(out_path, &outcome.output).unwrap_or_else(|e| {
                eprintln!("Failed to write prediction {}: {}", out_path, e);
                process::exit(1);
            });
            println!("{{\"ok\":true,\"fuel_used\":{},\"bytes\":{}}}", outcome.fuel_used, outcome.output.len());
        }
        Err(e) => {
            println!("{{\"ok\":false,\"error\":\"Vm({:?})\"}}", e);
            process::exit(1);
        }
    }
}

/// Pack `<in.bin>` into `<out.kol>` using a `.kplan` text spec:
///   Optional directives: `version=1|2`, `zstd=0|1`, `lift=none|stride|csv`
///   Lines: `ch <elem_width> <hex_bytecode>`
/// Verifies round-trip SHA-256 bit-exactness and prints JSON stats.
pub(crate) fn cmd_pack(
    in_path: &str,
    out_path: &str,
    plan_path: &str,
    limits: DecompressLimits,
    force_v1: bool,
    no_zstd: bool,
) {
    let raw = fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", in_path, e);
        process::exit(1);
    });
    let plan_text = fs::read_to_string(plan_path).unwrap_or_else(|e| {
        eprintln!("Failed to read plan {}: {}", plan_path, e);
        process::exit(1);
    });

    let mut lift = LiftMode::None;
    let mut schema_file: Option<String> = None;
    let mut version = if force_v1 { FORMAT_VERSION } else { FORMAT_VERSION_V3 };
    let mut allow_zstd = !no_zstd && !force_v1;
    let mut compute_tier: u8 = 0;
    let mut scratch_words: usize = 4096;
    let mut base_file: Option<String> = None;
    let mut base_widths: Option<Vec<u8>> = None;
    let mut specs = Vec::new();
    let mut latents: Vec<Option<Vec<i64>>> = Vec::new();
    for line in plan_text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(val) = line.strip_prefix("version=") {
            match val.trim() {
                "1" => {
                    version = FORMAT_VERSION;
                    allow_zstd = false;
                }
                "2" => {
                    version = FORMAT_VERSION_V2;
                }
                "4" => {
                    version = FORMAT_VERSION_V4;
                }
                "5" => {
                    version = FORMAT_VERSION_V5;
                }
                _ => {
                    version = FORMAT_VERSION_V3;
                }
            }
        } else if let Some(val) = line.strip_prefix("base_file=") {
            base_file = Some(val.trim().to_string());
        } else if let Some(val) = line.strip_prefix("base_widths=") {
            let ws: Vec<u8> = val
                .trim()
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.trim().parse().unwrap_or(1))
                .collect();
            if !ws.is_empty() {
                base_widths = Some(ws);
            }
        } else if let Some(val) = line.strip_prefix("tier=") {
            compute_tier = val.trim().parse().unwrap_or(0);
        } else if let Some(val) = line.strip_prefix("scratch_words=") {
            scratch_words = val.trim().parse().unwrap_or(4096);
        } else if let Some(val) = line.strip_prefix("zstd=") {
            allow_zstd = val.trim() != "0" && !no_zstd && version >= FORMAT_VERSION_V2;
        } else if let Some(val) = line.strip_prefix("schema_file=") {
            schema_file = Some(val.trim().to_string());
        } else if let Some(val) = line.strip_prefix("lift=") {
            lift = match val.trim() {
                "none" => LiftMode::None,
                "stride" => LiftMode::FixedStride,
                "csv" => LiftMode::CsvSchema,
                "table" => LiftMode::GeneralTable,
                "framed" => LiftMode::FramedBinary,
                other => {
                    eprintln!("Unknown lift mode: {}", other);
                    process::exit(2);
                }
            };
        } else if let Some(rest) = line.strip_prefix("ch ") {
            let mut parts = rest.split_whitespace();
            let width: u8 = parts
                .next()
                .and_then(|w| w.parse().ok())
                .unwrap_or_else(|| {
                    eprintln!("Invalid elem_width in plan line: {}", line);
                    process::exit(2);
                });
            let hex = parts.next().unwrap_or("");
            let bytecode = decode_hex(hex).unwrap_or_else(|e| {
                eprintln!("Invalid hex in plan: {}", e);
                process::exit(2);
            });
            let mut lat_opt: Option<Vec<i64>> = None;
            for extra in parts {
                if let Some(lf) = extra.strip_prefix("latent_file=") {
                    let lb = fs::read(lf).unwrap_or_else(|e| {
                        eprintln!("Failed to read latent_file {}: {}", lf, e);
                        process::exit(1);
                    });
                    if lb.len() % 8 != 0 {
                        eprintln!("Invalid latent_file length (not multiple of 8): {}", lf);
                        process::exit(2);
                    }
                    lat_opt = Some(
                        lb.chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect(),
                    );
                }
            }
            specs.push(ChannelSpec {
                elem_width: width,
                bytecode,
            });
            latents.push(lat_opt);
        }
    }

    let eff_limits = DecompressLimits {
        max_output_bytes: limits.max_output_bytes.max(raw.len()),
        max_total_memory_bytes: limits
            .max_total_memory_bytes
            .max(
                raw.len()
                    .saturating_mul(6)
                    .saturating_add(scratch_words.saturating_mul(8))
                    .saturating_add(8 * 1024 * 1024),
            ),
        max_fuel_per_channel: limits.max_fuel_per_channel,
        max_scratch_words: limits.max_scratch_words.max(scratch_words),
        max_compute_tier: limits.max_compute_tier.max(compute_tier),
    };
    let enc_opts = EncodeOptions {
        version,
        allow_zstd,
        compute_tier,
        scratch_words,
    };
    let (archive, summary) = if specs.is_empty() {
        encode_best_fallback(&raw, allow_zstd)
    } else {
        let lift_cfg = match lift {
            LiftMode::None => LiftConfig::None,
            LiftMode::FixedStride => LiftConfig::FixedStride,
            LiftMode::CsvSchema => LiftConfig::CsvSchema,
            LiftMode::GeneralTable => {
                let sf = schema_file.as_deref().unwrap_or_else(|| {
                    eprintln!("lift=table requires schema_file=<path>");
                    process::exit(2);
                });
                let sb = fs::read(sf).unwrap_or_else(|e| {
                    eprintln!("Failed to read table schema {}: {}", sf, e);
                    process::exit(1);
                });
                let mut sp = 0usize;
                let sc = decode_table_schema(&sb, &mut sp, specs.len(), raw.len()).unwrap_or_else(|e| {
                    eprintln!("Invalid table schema: {:?}", e);
                    process::exit(1);
                });
                LiftConfig::GeneralTable(sc)
            }
            LiftMode::FramedBinary => {
                let sf = schema_file.as_deref().unwrap_or_else(|| {
                    eprintln!("lift=framed requires schema_file=<path>");
                    process::exit(2);
                });
                let sb = fs::read(sf).unwrap_or_else(|e| {
                    eprintln!("Failed to read framed schema {}: {}", sf, e);
                    process::exit(1);
                });
                let mut sp = 0usize;
                let sc = decode_framed_schema(&sb, &mut sp, specs.len(), raw.len()).unwrap_or_else(|e| {
                    eprintln!("Invalid framed schema: {:?}", e);
                    process::exit(1);
                });
                LiftConfig::FramedBinary(sc)
            }
        };
        if let Some(ref bf) = base_file {
            let base_b = fs::read(bf).unwrap_or_else(|e| {
                eprintln!("Failed to read base_file {}: {}", bf, e);
                process::exit(1);
            });
            encode_conditional_delta(
                &raw,
                &base_b,
                base_widths.as_deref(),
                &lift_cfg,
                &specs,
                &latents,
                eff_limits,
                enc_opts,
            )
            .unwrap_or_else(|e| {
                eprintln!("Conditional delta pack failed: {:?}", e);
                process::exit(1);
            })
        } else {
            encode_with_lift_config_v3(&raw, &lift_cfg, &specs, &latents, eff_limits, enc_opts)
                .unwrap_or_else(|e| {
                    eprintln!("Pack failed: {:?}", e);
                    process::exit(1);
                })
        }
    };

    let base_verify_opt: Option<Vec<u8>> = base_file.as_ref().map(|bf| fs::read(bf).unwrap());
    // Mandatory round-trip bit-exact verification + adaptive zero-AI decode timing!
    let t_first = Instant::now();
    let verify_res = if let Some(ref bb) = base_verify_opt {
        decompress_conditional_delta(&archive, bb, eff_limits)
    } else {
        decompress(&archive, eff_limits)
    };
    let (decoded, _) = verify_res.unwrap_or_else(|e| {
        eprintln!("Round-trip verification failed: {:?}", e);
        process::exit(1);
    });
    let first_s = t_first.elapsed().as_secs_f64();
    if decoded != raw {
        eprintln!("CRITICAL: Bit-exact mismatch after decompress!");
        process::exit(1);
    }

    let dec_s = if first_s >= 0.25 {
        first_s
    } else {
        let iters = if first_s >= 0.03 { 3u32 } else { 10u32 };
        let t0 = Instant::now();
        for _ in 0..iters {
            let (d, _) = if let Some(ref bb) = base_verify_opt {
                decompress_conditional_delta(&archive, bb, eff_limits).unwrap()
            } else {
                decompress(&archive, eff_limits).unwrap()
            };
            std::hint::black_box(d);
        }
        t0.elapsed().as_secs_f64() / (iters as f64)
    };
    let dec_ms = dec_s * 1000.0;
    let dec_mb_s = (raw.len() as f64 / (1024.0 * 1024.0)) / dec_s.max(1e-9);

    if let Some(parent) = Path::new(out_path).parent() {
        if !parent.as_os_str().is_empty() {
            let _ = fs::create_dir_all(parent);
        }
    }
    fs::write(out_path, &archive).unwrap_or_else(|e| {
        eprintln!("Failed to write {}: {}", out_path, e);
        process::exit(1);
    });

    let codecs = if summary.channels.is_empty() {
        match summary.mode {
            ArchiveMode::ZstdFallback => "ZSTD_FALLBACK".to_string(),
            ArchiveMode::ChunkedStream => "CHUNKED_STREAM".to_string(),
            _ => "RAW_PASSTHROUGH".to_string(),
        }
    } else {
        summary
            .channels
            .iter()
            .map(|c| c.residual_codec.name())
            .collect::<Vec<_>>()
            .join("+")
    };
    let mode_str = mode_name(summary.mode);

    println!(
        "{{\"ok\":true,\"version\":{},\"raw_bytes\":{},\"archive_bytes\":{},\"header_bytes\":{},\"prog_bytes\":{},\"residual_bytes\":{},\"mode\":\"{}\",\"num_channels\":{},\"codecs\":\"{}\",\"decompress_ms\":{:.4},\"decompress_mb_s\":{:.2},\"sha256\":\"{}\",\"sha256_verified\":true}}",
        summary.version,
        raw.len(),
        archive.len(),
        HEADER_SIZE,
        summary.total_prog_bytes,
        summary.total_residual_bytes,
        mode_str,
        summary.num_channels,
        codecs,
        dec_ms,
        dec_mb_s,
        hex_digest(&summary.sha256)
    );
}
