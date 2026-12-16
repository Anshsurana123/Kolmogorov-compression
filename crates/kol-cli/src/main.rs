//! Zero-AI `.kol` v1 decompressor CLI & Phase 0 (`EXP-000`) verification suite.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::panic;
use std::path::Path;
use std::process;
use std::time::Instant;

use kol_core::archive::{
    decompress, decompress_channels_slice, decompress_conditional_delta, decompress_no_sha256,
    disassemble_archive_channels, encode_best_fallback, encode_channel_any, encode_chunked_stream,
    encode_conditional_delta, encode_raw_fallback, encode_single_channel_bb_ans,
    encode_with_lift_config, encode_with_lift_config_v3, encode_with_recipes, tier_fuel_cap,
    ArchiveError, ArchiveMode, ChannelSpec, DecompressLimits, EncodeOptions, LiftConfig, LiftMode,
    FORMAT_VERSION, FORMAT_VERSION_V2, FORMAT_VERSION_V3, FORMAT_VERSION_V4, FORMAT_VERSION_V5,
    HEADER_SIZE,
};
use kol_core::bbans::BbAnsConfig;
use kol_core::kolvec::{is_kolvec_program, VecOpcode};
use kol_core::progressive::decode_progressive;
use kol_core::query::{pushdown_channel_query, pushdown_point_lookup};
use kol_core::varint::{encode_i32, encode_i64};
use kol_core::framed::{
    decode_framed_schema, lift_framed_binary, BinaryPackMode, FramedBinarySchema, FramedFieldDesc,
    FLAG_BIG_ENDIAN, FLAG_FLOAT_SORTABLE,
};
use kol_core::residual::{encode_best_residual_with_level, ResidualOptions};
use kol_core::table::{
    decode_table_schema, encode_table_schema, lift_general_table, GeneralTableSchema, TableColDesc,
    TableColKind,
};
use kol_core::vm::{
    execute_vm, execute_vm_versioned, Opcode, ProgramBuilder, VmError, VmLimits, FX_ONE,
};

fn parse_byte_size(s: &str) -> Result<usize, String> {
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

fn load_bytecode_arg(arg: &str) -> Result<Vec<u8>, String> {
    if let Some(path) = arg.strip_prefix('@') {
        fs::read(path).map_err(|e| format!("failed to read bytecode file {}: {}", path, e))
    } else {
        decode_hex(arg)
    }
}

fn mode_name(mode: ArchiveMode) -> &'static str {
    match mode {
        ArchiveMode::RawFallback => "RAW_FALLBACK",
        ArchiveMode::ProgramResidual => "PROGRAM_RESIDUAL",
        ArchiveMode::ZstdFallback => "ZSTD_FALLBACK",
        ArchiveMode::ChunkedStream => "CHUNKED_STREAM",
        ArchiveMode::ConditionalDelta => "CONDITIONAL_DELTA",
    }
}

fn decode_hex(s: &str) -> Result<Vec<u8>, String> {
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

fn hex_digest(bytes: &[u8; 32]) -> String {
    let mut s = String::with_capacity(64);
    for b in bytes {
        s.push_str(&format!("{:02x}", b));
    }
    s
}

fn prog_linear_i32(slope: i64, intercept: i64) -> Vec<u8> {
    let mut pb = ProgramBuilder::new();
    pb.out_len(0)
        .load_imm(1, 2)
        .alu3(Opcode::Shr, 0, 0, 1)
        .load_imm(2, 0)
        .load_imm(3, intercept)
        .load_imm(4, slope)
        .load_imm(5, 1);
    let lp = pb.pos();
    pb.emit_i32le(3)
        .alu3(Opcode::Add, 3, 3, 4)
        .alu3(Opcode::Add, 2, 2, 5)
        .alu3(Opcode::CmpLt, 6, 2, 0)
        .jnz_back_to(6, lp)
        .halt();
    pb.build()
}

fn prog_cordic_sine_i32(amp_fx: i64, omega_fx: i64, offset_i32: i64) -> Vec<u8> {
    let mut pb = ProgramBuilder::new();
    pb.out_len(0)
        .load_imm(1, 2)
        .alu3(Opcode::Shr, 0, 0, 1)
        .load_imm(2, 0)
        .load_imm(3, 0)
        .load_imm(4, omega_fx)
        .load_imm(5, amp_fx)
        .load_imm(6, offset_i32)
        .load_imm(7, 32)
        .load_imm(8, 1);
    let lp = pb.pos();
    pb.unary(Opcode::FxSin, 9, 3)
        .alu3(Opcode::FxMul, 9, 9, 5)
        .alu3(Opcode::Shr, 9, 9, 7)
        .alu3(Opcode::Add, 9, 9, 6)
        .emit_i32le(9)
        .alu3(Opcode::Add, 3, 3, 4)
        .alu3(Opcode::Add, 2, 2, 8)
        .alu3(Opcode::CmpLt, 10, 2, 0)
        .jnz_back_to(10, lp)
        .halt();
    pb.build()
}

fn prog_lcg_u32(seed: i64, mul: i64, inc: i64) -> Vec<u8> {
    let mut pb = ProgramBuilder::new();
    pb.out_len(0)
        .load_imm(1, 2)
        .alu3(Opcode::Shr, 0, 0, 1) // count
        .load_imm(2, 0) // i
        .load_imm(3, seed) // state
        .load_imm(4, mul)
        .load_imm(5, inc)
        .load_imm(6, 0xFFFF_FFFF)
        .load_imm(7, 1);
    let lp = pb.pos();
    pb.alu3(Opcode::Mul, 3, 3, 4)
        .alu3(Opcode::Add, 3, 3, 5)
        .alu3(Opcode::And, 3, 3, 6)
        .emit_i32le(3)
        .alu3(Opcode::Add, 2, 2, 7)
        .alu3(Opcode::CmpLt, 8, 2, 0)
        .jnz_back_to(8, lp)
        .halt();
    pb.build()
}

fn prog_causal_power_from_voltage() -> Vec<u8> {
    // ch2[i] = (ch1[i] * ch1[i]) / 1000 + 50
    let mut pb = ProgramBuilder::new();
    pb.out_len(0)
        .load_imm(1, 2)
        .alu3(Opcode::Shr, 0, 0, 1)
        .load_imm(2, 0)
        .load_imm(3, 1000)
        .load_imm(4, 50)
        .load_imm(5, 1);
    let lp = pb.pos();
    pb.read_ch_i32le(6, 1, 2)
        .alu3(Opcode::Mul, 6, 6, 6)
        .alu3(Opcode::Div, 6, 6, 3)
        .alu3(Opcode::Add, 6, 6, 4)
        .emit_i32le(6)
        .alu3(Opcode::Add, 2, 2, 5)
        .alu3(Opcode::CmpLt, 7, 2, 0)
        .jnz_back_to(7, lp)
        .halt();
    pb.build()
}

struct CaseResult {
    name: &'static str,
    tier: &'static str,
    raw_bytes: usize,
    archive_bytes: usize,
    header_bytes: usize,
    prog_bytes: usize,
    residual_bytes: usize,
    mode: &'static str,
    codecs: String,
    ratio: f64,
    decompress_ms: f64,
    decompress_mb_s: f64,
    sha256_verified: bool,
}

fn bench_case(
    name: &'static str,
    tier: &'static str,
    raw: &[u8],
    lift: LiftMode,
    specs: &[ChannelSpec],
) -> CaseResult {
    let limits = DecompressLimits::default();
    let (archive, enc_summary) =
        encode_with_recipes(raw, lift, specs, limits).expect("encoding failed");

    // Warm-up + 20 timed decompressions for stable latency measurement.
    let (decoded, _) = decompress(&archive, limits).expect("decompression failed");
    assert_eq!(decoded, raw, "BIT-EXACT MISMATCH on {}", name);

    let iters = 20u32;
    let t0 = Instant::now();
    for _ in 0..iters {
        let (d, _) = decompress(&archive, limits).expect("decompression failed");
        std::hint::black_box(d);
    }
    let elapsed_s = t0.elapsed().as_secs_f64() / (iters as f64);
    let decompress_ms = elapsed_s * 1000.0;
    let decompress_mb_s = (raw.len() as f64 / (1024.0 * 1024.0)) / elapsed_s.max(1e-9);

    let codecs = if enc_summary.channels.is_empty() {
        "RAW_PASSTHROUGH".to_string()
    } else {
        enc_summary
            .channels
            .iter()
            .map(|c| c.residual_codec.name())
            .collect::<Vec<_>>()
            .join("+")
    };

    CaseResult {
        name,
        tier,
        raw_bytes: raw.len(),
        archive_bytes: archive.len(),
        header_bytes: HEADER_SIZE,
        prog_bytes: enc_summary.total_prog_bytes,
        residual_bytes: enc_summary.total_residual_bytes,
        mode: mode_name(enc_summary.mode),
        codecs,
        ratio: (raw.len() as f64) / (archive.len() as f64),
        decompress_ms,
        decompress_mb_s,
        sha256_verified: true,
    }
}

fn run_security_checks() -> Vec<(&'static str, bool)> {
    let mut results = Vec::new();

    // 1. Infinite loop fuel trap
    let mut pb = ProgramBuilder::new();
    let lp = pb.pos();
    pb.jmp_back_to(lp);
    let inf_ok = execute_vm(
        &pb.build(),
        64,
        &[],
        VmLimits {
            max_fuel: 2000,
            max_scratch_words: 64,
        },
    ) == Err(VmError::OutOfFuel);
    results.push(("infinite_loop_fuel_trap", inf_ok));

    // 2. Output bomb trap
    let mut pb2 = ProgramBuilder::new();
    pb2.load_imm(0, 65);
    let lp2 = pb2.pos();
    pb2.emit_u8(0).jmp_back_to(lp2);
    let bomb_ok = execute_vm(&pb2.build(), 32, &[], VmLimits::default_for_output(32))
        == Err(VmError::OutputLimitExceeded);
    results.push(("output_bomb_trap", bomb_ok));

    // 3. Forged 100GB header DoS rejection before allocation
    let mut fake = encode_raw_fallback(b"hello");
    let huge: u64 = 100 * 1024 * 1024 * 1024;
    fake[8..16].copy_from_slice(&huge.to_le_bytes());
    let hdr_ok = matches!(
        decompress(&fake, DecompressLimits::default()),
        Err(ArchiveError::OutputLimitExceeded { .. })
    );
    results.push(("forged_100gb_header_rejected", hdr_ok));

    // 4. Future channel read trap
    let mut pb3 = ProgramBuilder::new();
    pb3.load_imm(1, 0).read_ch_u8(0, 0, 1).halt();
    let ch_ok = execute_vm(&pb3.build(), 16, &[], VmLimits::default_for_output(16))
        == Err(VmError::InvalidChannelAccess);
    results.push(("future_channel_dag_trap", ch_ok));

    // 5. OOB scratchpad memory trap
    let mut pb4 = ProgramBuilder::new();
    pb4.load_imm(0, 1_000_000);
    let mut c4 = pb4.build();
    c4.extend_from_slice(&[Opcode::MemLoad as u8, 1, 0]);
    let mem_ok = execute_vm(&c4, 16, &[], VmLimits::default_for_output(16))
        == Err(VmError::MemoryOutOfBounds);
    results.push(("oob_scratchpad_trap", mem_ok));

    // 6. 1-bit archive corruption caught by SHA-256
    let mut good = encode_raw_fallback(b"bit-exact-integrity-test");
    let last = good.len() - 1;
    good[last] ^= 0x01;
    let sha_ok = decompress(&good, DecompressLimits::default()) == Err(ArchiveError::ChecksumMismatch);
    results.push(("bitflip_sha256_detected", sha_ok));

    results
}

fn cmd_selftest(out_json: Option<&str>) {
    let exe_bytes = env::current_exe()
        .ok()
        .and_then(|p| fs::metadata(p).ok())
        .map(|m| m.len())
        .unwrap_or(0);

    let mut cases = Vec::new();

    // Case 1: Exact linear i32 ramp (100 KB = 25,000 i32s)
    {
        let n = 25_000usize;
        let mut raw = Vec::with_capacity(n * 4);
        for i in 0..n {
            raw.extend_from_slice(&((i as i32) * 13 + 77).to_le_bytes());
        }
        cases.push(bench_case(
            "linear_i32_exact_100kb",
            "Tier2_Clean",
            &raw,
            LiftMode::None,
            &[ChannelSpec {
                elem_width: 4,
                bytecode: prog_linear_i32(13, 77),
            }],
        ));
    }

    // Case 2: Linear ramp + 2% sparse sensor spikes (100 KB)
    {
        let n = 25_000usize;
        let mut raw = Vec::with_capacity(n * 4);
        for i in 0..n {
            let mut v = (i as i32) * 13 + 77;
            if i % 50 == 17 {
                v += 12345;
            }
            raw.extend_from_slice(&v.to_le_bytes());
        }
        cases.push(bench_case(
            "linear_i32_2pct_spikes_100kb",
            "Tier2_SparseNoise",
            &raw,
            LiftMode::None,
            &[ChannelSpec {
                elem_width: 4,
                bytecode: prog_linear_i32(13, 77),
            }],
        ));
    }

    // Case 3: Noisy CORDIC sine wave (+/-3 dense noise, 100 KB)
    {
        let n = 25_000usize;
        let prog = prog_cordic_sine_i32(2000 * FX_ONE, FX_ONE / 40, 5000);
        let mut raw = execute_vm(&prog, n * 4, &[], VmLimits::default_for_output(n * 4))
            .unwrap()
            .output;
        let mut lcg: u32 = 987654321;
        for i in 0..n {
            lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((lcg >> 24) % 7) as i32 - 3;
            let off = i * 4;
            let p = i32::from_le_bytes([raw[off], raw[off + 1], raw[off + 2], raw[off + 3]]);
            raw[off..off + 4].copy_from_slice(&p.wrapping_add(noise).to_le_bytes());
        }
        cases.push(bench_case(
            "cordic_sine_dense_noise_100kb",
            "Tier2_DenseNoise",
            &raw,
            LiftMode::None,
            &[ChannelSpec {
                elem_width: 4,
                bytecode: prog,
            }],
        ));
    }

    // Case 4: Deterministic LCG pseudorandom stream (100 KB — incompressible to zstd/gzip!)
    {
        let n = 25_000usize;
        let mut raw = Vec::with_capacity(n * 4);
        let mut st: u32 = 0x1234_5678;
        for _ in 0..n {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            raw.extend_from_slice(&st.to_le_bytes());
        }
        cases.push(bench_case(
            "lcg_pseudorandom_100kb",
            "Tier2_AlgorithmicPRNG",
            &raw,
            LiftMode::None,
            &[ChannelSpec {
                elem_width: 4,
                bytecode: prog_lcg_u32(0x1234_5678, 1664525, 1013904223),
            }],
        ));
    }

    // Case 5: 3-Channel IoT Telemetry Frame (120 KB = 10,000 rows x 12 B):
    //   ch0: timestamp (linear + 1% jitter)
    //   ch1: voltage (CORDIC sine + dense +/-2 noise)
    //   ch2: power = (ch1^2)/1000 + 50 (Cross-Channel Causal Recipe + 1% spikes!)
    {
        let rows = 10_000usize;
        let prog_ts = prog_linear_i32(100, 1_700_000_000);
        let prog_v = prog_cordic_sine_i32(500 * FX_ONE, FX_ONE / 30, 2200);
        let prog_p = prog_causal_power_from_voltage();

        let pred_v = execute_vm(&prog_v, rows * 4, &[], VmLimits::default_for_output(rows * 4))
            .unwrap()
            .output;

        let mut raw = Vec::with_capacity(rows * 12);
        let mut lcg: u32 = 42424242;
        for i in 0..rows {
            let mut ts = 1_700_000_000i32 + (i as i32) * 100;
            if i % 100 == 5 {
                ts += 1;
            }
            lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
            let v_noise = ((lcg >> 24) % 5) as i32 - 2;
            let off = i * 4;
            let v_base = i32::from_le_bytes([
                pred_v[off],
                pred_v[off + 1],
                pred_v[off + 2],
                pred_v[off + 3],
            ]);
            let v = v_base.wrapping_add(v_noise);
            let mut p = (v * v) / 1000 + 50;
            if i % 100 == 33 {
                p += 250;
            }
            raw.extend_from_slice(&ts.to_le_bytes());
            raw.extend_from_slice(&v.to_le_bytes());
            raw.extend_from_slice(&p.to_le_bytes());
        }
        cases.push(bench_case(
            "iot_3ch_causal_telemetry_120kb",
            "Tier2_CrossChannelCausal",
            &raw,
            LiftMode::FixedStride,
            &[
                ChannelSpec {
                    elem_width: 4,
                    bytecode: prog_ts,
                },
                ChannelSpec {
                    elem_width: 4,
                    bytecode: prog_v,
                },
                ChannelSpec {
                    elem_width: 4,
                    bytecode: prog_p,
                },
            ],
        ));
    }

    // Case 6: Negative Control — High-entropy incompressible stream (100 KB)
    {
        let mut raw = Vec::with_capacity(100_000);
        let mut s: u64 = 0xCAFE_BABE_DEAD_BEEF;
        for _ in 0..100_000 {
            s ^= s << 13;
            s ^= s >> 7;
            s ^= s << 17;
            raw.push((s & 0xFF) as u8);
        }
        cases.push(bench_case(
            "random_noise_negative_control_100kb",
            "Tier4_NegativeControl",
            &raw,
            LiftMode::None,
            &[ChannelSpec {
                elem_width: 1,
                bytecode: vec![Opcode::Halt as u8],
            }],
        ));
    }

    let sec = run_security_checks();
    let all_sec_pass = sec.iter().all(|(_, ok)| *ok);

    println!("=== KolVM v0.1 Phase 0 Selftest (EXP-000) ===");
    println!("kol-cli executable size (C_cli_native): {} bytes ({:.2} KB)", exe_bytes, exe_bytes as f64 / 1024.0);
    println!();
    println!(
        "{:<36} | {:>8} | {:>8} | {:>6} | {:>5} | {:>7} | {:>8} | {}",
        "Workload", "Raw(B)", "Kol(B)", "Prog", "Res", "Ratio", "Dec MB/s", "Codec(s)"
    );
    println!("{}", "-".repeat(118));
    for c in &cases {
        println!(
            "{:<36} | {:>8} | {:>8} | {:>6} | {:>5} | {:>6.2}x | {:>8.1} | {}",
            c.name,
            c.raw_bytes,
            c.archive_bytes,
            c.prog_bytes,
            c.residual_bytes,
            c.ratio,
            c.decompress_mb_s,
            c.codecs
        );
    }
    println!();
    println!("Security & Integrity Traps ({}/{} PASSED):", sec.iter().filter(|(_, ok)| *ok).count(), sec.len());
    for (name, ok) in &sec {
        println!("  [{}] {}", if *ok { "PASS" } else { "FAIL" }, name);
    }

    if let Some(path) = out_json {
        let mut json = String::new();
        json.push_str("{\n");
        json.push_str("  \"experiment_id\": \"EXP-000\",\n");
        json.push_str("  \"phase\": \"Phase 0 — KolVM v0.1 Proof-of-Life & Security Verification\",\n");
        json.push_str(&format!("  \"kol_cli_binary_bytes\": {},\n", exe_bytes));
        json.push_str(&format!("  \"header_size_bytes\": {},\n", HEADER_SIZE));
        json.push_str(&format!("  \"all_security_traps_passed\": {},\n", all_sec_pass));
        json.push_str("  \"security_checks\": {\n");
        for (i, (name, ok)) in sec.iter().enumerate() {
            let comma = if i + 1 < sec.len() { "," } else { "" };
            json.push_str(&format!("    \"{}\": {}{}\n", name, ok, comma));
        }
        json.push_str("  },\n");
        json.push_str("  \"workloads\": [\n");
        for (i, c) in cases.iter().enumerate() {
            let comma = if i + 1 < cases.len() { "," } else { "" };
            json.push_str(&format!(
                "    {{\n      \"name\": \"{}\",\n      \"tier\": \"{}\",\n      \"raw_bytes\": {},\n      \"archive_bytes\": {},\n      \"header_bytes\": {},\n      \"prog_bytes\": {},\n      \"residual_bytes\": {},\n      \"mode\": \"{}\",\n      \"codecs\": \"{}\",\n      \"compression_ratio\": {:.4},\n      \"decompress_ms\": {:.4},\n      \"decompress_mb_s\": {:.2},\n      \"sha256_verified\": {}\n    }}{}\n",
                c.name, c.tier, c.raw_bytes, c.archive_bytes, c.header_bytes,
                c.prog_bytes, c.residual_bytes, c.mode, c.codecs,
                c.ratio, c.decompress_ms, c.decompress_mb_s, c.sha256_verified, comma
            ));
        }
        json.push_str("  ]\n}\n");
        if let Some(parent) = Path::new(path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(path, json).expect("failed to write JSON evidence");
        println!("\nWrote immutable evidence to {}", path);
    }

    if !all_sec_pass {
        eprintln!("SECURITY CHECK FAILED!");
        process::exit(1);
    }
}

fn cmd_inspect(path: &str, limits: DecompressLimits, show_disasm: bool) {
    let bytes = fs::read(path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", path, e);
        process::exit(1);
    });
    match decompress(&bytes, limits) {
        Ok((_, summary)) => {
            println!("File: {}", path);
            println!("Format Version: v{}", summary.version);
            println!("Mode: {:?} | Lift: {:?} | Channels: {}", summary.mode, summary.lift, summary.num_channels);
            println!("Original: {} B -> Archive: {} B ({:.2}x)", summary.original_size, summary.archive_size, summary.original_size as f64 / summary.archive_size as f64);
            let total_fuel: u64 = summary.channels.iter().map(|c| c.fuel_used).sum();
            println!("Breakdown: Header={} B, Program={} B, Residual={} B", HEADER_SIZE, summary.total_prog_bytes, summary.total_residual_bytes);
            println!("Total Fuel: {} ops", total_fuel);
            println!("SHA-256 Verified: {} (BIT-EXACT OK)", hex_digest(&summary.sha256));
            if show_disasm {
                if let Ok(asms) = disassemble_archive_channels(&bytes) {
                    for (idx, asm) in asms.iter().enumerate() {
                        println!("\n--- Channel {} KolVM Disassembly ---\n{}", idx, asm);
                    }
                }
            }
        }
        Err(e) => {
            eprintln!("DECOMPRESS / VERIFY FAILED: {:?}", e);
            process::exit(1);
        }
    }
}

fn cmd_decompress(
    in_path: &str,
    out_path: &str,
    base_path: Option<&str>,
    limits: DecompressLimits,
) {
    let bytes = fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", in_path, e);
        process::exit(1);
    });
    let res = if let Some(bp) = base_path {
        let base_bytes = fs::read(bp).unwrap_or_else(|e| {
            eprintln!("Failed to read base file {}: {}", bp, e);
            process::exit(1);
        });
        decompress_conditional_delta(&bytes, &base_bytes, limits)
    } else {
        decompress(&bytes, limits)
    };
    match res {
        Ok((decoded, summary)) => {
            fs::write(out_path, &decoded).unwrap_or_else(|e| {
                eprintln!("Failed to write {}: {}", out_path, e);
                process::exit(1);
            });
            println!(
                "Decompressed {} -> {} ({} B, SHA-256 {} VERIFIED)",
                in_path,
                out_path,
                decoded.len(),
                hex_digest(&summary.sha256)
            );
        }
        Err(e) => {
            eprintln!("DECOMPRESSION REJECTED: {:?}", e);
            process::exit(1);
        }
    }
}

fn cmd_pack_bbans(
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

fn cmd_query(
    in_path: &str,
    channel: usize,
    k_sigma_milli: u32,
    max_anomalies: usize,
    limits: DecompressLimits,
) {
    let bytes = fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", in_path, e);
        process::exit(1);
    });
    let t0 = Instant::now();
    let res = pushdown_channel_query(&bytes, channel, k_sigma_milli, max_anomalies, limits)
        .unwrap_or_else(|e| {
            eprintln!("Pushdown query failed: {:?}", e);
            process::exit(1);
        });
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let avg = if res.stats.count > 0 {
        (res.stats.sum as f64) / (res.stats.count as f64)
    } else {
        0.0
    };
    let anom_json: Vec<String> = res
        .anomalies
        .iter()
        .map(|a| {
            format!(
                "{{\"index\":{},\"value\":{},\"predicted\":{},\"residual\":{},\"z_sigma\":{:.3}}}",
                a.index,
                a.value,
                a.predicted,
                a.residual,
                (a.z_milli as f64) / 1000.0
            )
        })
        .collect();
    println!(
        "{{\"ok\":true,\"channel\":{},\"elem_width\":{},\"codec\":\"{}\",\"fast_path\":{},\"elapsed_ms\":{:.3},\"count\":{},\"sum\":{},\"avg\":{:.6},\"min\":{},\"max\":{},\"res_nonzero\":{},\"res_max_abs\":{},\"res_sigma\":{:.4},\"anomalies\":[{}]}}",
        res.channel,
        res.elem_width,
        res.codec.name(),
        res.fast_path,
        elapsed_ms,
        res.stats.count,
        res.stats.sum,
        avg,
        res.stats.min,
        res.stats.max,
        res.stats.res_nonzero,
        res.stats.res_max_abs,
        (res.stats.res_sigma_milli as f64) / 1000.0,
        anom_json.join(",")
    );
}

fn cmd_point(in_path: &str, channel: usize, index: usize, limits: DecompressLimits) {
    let bytes = fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", in_path, e);
        process::exit(1);
    });
    let t0 = Instant::now();
    let (val, ck_dec, ck_tot) =
        pushdown_point_lookup(&bytes, channel, index, limits).unwrap_or_else(|e| {
            eprintln!("Point lookup failed: {:?}", e);
            process::exit(1);
        });
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    println!(
        "{{\"ok\":true,\"channel\":{},\"index\":{},\"value\":{},\"ckpts_decoded\":{},\"total_ckpts\":{},\"elapsed_ms\":{:.4}}}",
        channel, index, val, ck_dec, ck_tot, elapsed_ms
    );
}

fn cmd_progressive(in_path: &str, pct: u8, out_path: &str, limits: DecompressLimits) {
    let bytes = fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", in_path, e);
        process::exit(1);
    });
    let t0 = Instant::now();
    let st = decode_progressive(&bytes, pct, limits).unwrap_or_else(|e| {
        eprintln!("Progressive decode failed: {:?}", e);
        process::exit(1);
    });
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    fs::write(out_path, &st.output).unwrap_or_else(|e| {
        eprintln!("Failed to write {}: {}", out_path, e);
        process::exit(1);
    });
    println!(
        "{{\"ok\":true,\"residual_pct\":{},\"bytes_transmitted\":{},\"total_archive_bytes\":{},\"original_size\":{},\"output_bytes\":{},\"sha256_verified\":{},\"wire_progressive\":{},\"elapsed_ms\":{:.4}}}",
        st.residual_pct,
        st.bytes_transmitted,
        st.total_archive_bytes,
        st.original_size,
        st.output.len(),
        st.sha256_verified,
        st.wire_progressive,
        elapsed_ms
    );
}

fn cmd_predict(target_bytes: usize, hex_or_file: &str, out_path: &str, prior_paths: &[String]) {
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

fn eval_channel_json_v3(
    target: &[u8],
    elem_width: u8,
    bytecode: &[u8],
    prior: &[Vec<u8>],
    latent_vals: Option<&[i64]>,
    res_opts: ResidualOptions,
    version: u8,
    compute_tier: u8,
    scratch_words: usize,
) -> String {
    let cl_kind = if version >= FORMAT_VERSION_V3 {
        kol_core::vm::detect_closed_loop_kind(bytecode)
    } else {
        0
    };
    let vm_limits = VmLimits {
        max_fuel: tier_fuel_cap(target.len(), compute_tier),
        max_scratch_words: scratch_words.max(4096),
    };
    if cl_kind != 0 {
        return match encode_channel_any(
            target,
            elem_width,
            bytecode,
            prior,
            latent_vals,
            vm_limits,
            FORMAT_VERSION_V3,
            res_opts,
        ) {
            Ok((codec, res_payload, fuel_used)) => format!(
                "{{\"ok\":true,\"prog_bytes\":{},\"residual_bytes\":{},\"total_bytes\":{},\"codec\":\"{}\",\"fuel_used\":{},\"exact_match_pct\":0.00}}",
                bytecode.len(),
                res_payload.len(),
                bytecode.len() + res_payload.len(),
                codec.name(),
                fuel_used
            ),
            Err(e) => format!("{{\"ok\":false,\"error\":\"{:?}\"}}", e),
        };
    }
    let vm_ver = if version >= FORMAT_VERSION_V3 {
        FORMAT_VERSION_V3
    } else if res_opts.allow_v2_codecs {
        FORMAT_VERSION_V2
    } else {
        FORMAT_VERSION
    };
    let zstd_level = if target.len() > 65_536 { 3 } else { 19 };
    match execute_vm_versioned(bytecode, target.len(), prior, vm_limits, vm_ver) {
        Ok(outcome) => match encode_best_residual_with_level(target, &outcome.output, elem_width, res_opts, zstd_level) {
            Ok((codec, res_payload)) => {
                let mut exact_matches = 0usize;
                let w = elem_width as usize;
                let count = if w > 0 { target.len() / w } else { 0 };
                for i in 0..count {
                    let off = i * w;
                    if target[off..off + w] == outcome.output[off..off + w] {
                        exact_matches += 1;
                    }
                }
                let exact_pct = if count > 0 {
                    (exact_matches as f64 * 100.0) / (count as f64)
                } else {
                    100.0
                };
                format!(
                    "{{\"ok\":true,\"prog_bytes\":{},\"residual_bytes\":{},\"total_bytes\":{},\"codec\":\"{}\",\"fuel_used\":{},\"exact_match_pct\":{:.2}}}",
                    bytecode.len(),
                    res_payload.len(),
                    bytecode.len() + res_payload.len(),
                    codec.name(),
                    outcome.fuel_used,
                    exact_pct
                )
            }
            Err(e) => format!("{{\"ok\":false,\"error\":\"Residual({:?})\"}}", e),
        },
        Err(e) => format!("{{\"ok\":false,\"error\":\"Vm({:?})\"}}", e),
    }
}

fn eval_channel_json(
    target: &[u8],
    elem_width: u8,
    bytecode: &[u8],
    prior: &[Vec<u8>],
    res_opts: ResidualOptions,
) -> String {
    let ver = if res_opts.allow_v2_codecs {
        FORMAT_VERSION_V3
    } else {
        FORMAT_VERSION
    };
    eval_channel_json_v3(target, elem_width, bytecode, prior, None, res_opts, ver, 0, 4096)
}

fn cmd_eval_channel(
    ch_path: &str,
    elem_width: u8,
    hex_or_file: &str,
    prior_paths: &[String],
    allow_v2: bool,
    allow_zstd: bool,
) {
    let target = fs::read(ch_path).unwrap_or_else(|e| {
        eprintln!("Failed to read channel {}: {}", ch_path, e);
        process::exit(1);
    });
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
    let res_opts = ResidualOptions {
        allow_v2_codecs: allow_v2,
        allow_zstd,
    };
    println!("{}", eval_channel_json(&target, elem_width, &bytecode, &prior, res_opts));
}

/// Persistent binary-framed stdin/stdout RPC worker for Python `kol/bridge.py`.
/// Eliminates OS process-spawn overhead (~100x faster inner loops) and Windows CLI length limits.
fn cmd_worker() {
    let stdin = io::stdin();
    let stdout = io::stdout();
    let mut reader = BufReader::new(stdin.lock());
    let mut writer = BufWriter::new(stdout.lock());

    let read_u8 = |r: &mut BufReader<io::StdinLock>| -> io::Result<u8> {
        let mut b = [0u8; 1];
        r.read_exact(&mut b)?;
        Ok(b[0])
    };
    let read_u32 = |r: &mut BufReader<io::StdinLock>| -> io::Result<u32> {
        let mut b = [0u8; 4];
        r.read_exact(&mut b)?;
        Ok(u32::from_le_bytes(b))
    };
    let read_blob = |r: &mut BufReader<io::StdinLock>| -> io::Result<Vec<u8>> {
        let len = read_u32(r)? as usize;
        let mut buf = vec![0u8; len];
        r.read_exact(&mut buf)?;
        Ok(buf)
    };

    loop {
        let op = match read_u8(&mut reader) {
            Ok(v) => v,
            Err(_) => break,
        };
        match op {
            0 => break,
            1 => {
                let Ok(elem_width) = read_u8(&mut reader) else { break };
                let Ok(flags) = read_u8(&mut reader) else { break };
                let Ok(ch) = read_blob(&mut reader) else { break };
                let Ok(prog) = read_blob(&mut reader) else { break };
                let Ok(n_prior) = read_u8(&mut reader) else { break };
                let mut prior = Vec::with_capacity(n_prior as usize);
                let mut ok_read = true;
                for _ in 0..n_prior {
                    match read_blob(&mut reader) {
                        Ok(b) => prior.push(b),
                        Err(_) => {
                            ok_read = false;
                            break;
                        }
                    }
                }
                if !ok_read {
                    break;
                }
                let res_opts = ResidualOptions {
                    allow_v2_codecs: (flags & 1) != 0,
                    allow_zstd: (flags & 2) != 0,
                };
                let json = eval_channel_json(&ch, elem_width, &prog, &prior, res_opts);
                let jb = json.as_bytes();
                if writer.write_all(&(jb.len() as u32).to_le_bytes()).is_err()
                    || writer.write_all(jb).is_err()
                    || writer.flush().is_err()
                {
                    break;
                }
            }
            2 => {
                let Ok(vm_ver) = read_u8(&mut reader) else { break };
                let Ok(target_len) = read_u32(&mut reader) else { break };
                let Ok(prog) = read_blob(&mut reader) else { break };
                let Ok(n_prior) = read_u8(&mut reader) else { break };
                let mut prior = Vec::with_capacity(n_prior as usize);
                let mut ok_read = true;
                for _ in 0..n_prior {
                    match read_blob(&mut reader) {
                        Ok(b) => prior.push(b),
                        Err(_) => {
                            ok_read = false;
                            break;
                        }
                    }
                }
                if !ok_read {
                    break;
                }
                let lim = VmLimits::default_for_output(target_len as usize);
                match execute_vm_versioned(&prog, target_len as usize, &prior, lim, vm_ver) {
                    Ok(out) => {
                        if writer.write_all(&[1u8]).is_err()
                            || writer.write_all(&(out.output.len() as u32).to_le_bytes()).is_err()
                            || writer.write_all(&out.output).is_err()
                            || writer.flush().is_err()
                        {
                            break;
                        }
                    }
                    Err(e) => {
                        let msg = format!("Vm({:?})", e);
                        let mb = msg.as_bytes();
                        if writer.write_all(&[0u8]).is_err()
                            || writer.write_all(&(mb.len() as u32).to_le_bytes()).is_err()
                            || writer.write_all(mb).is_err()
                            || writer.flush().is_err()
                        {
                            break;
                        }
                    }
                }
            }
            3 => {
                // lift_table: u8 num_channels, blob raw_input, blob schema_template
                // Returns: u8 ok, [if ok: blob final_schema, u8 n_ch, (blob ch)... else blob err]
                let Ok(num_ch) = read_u8(&mut reader) else { break };
                let Ok(raw_in) = read_blob(&mut reader) else { break };
                let Ok(schema_raw) = read_blob(&mut reader) else { break };
                let mut sp = 0usize;
                let res = decode_table_schema(&schema_raw, &mut sp, num_ch as usize, raw_in.len())
                    .and_then(|tmpl| lift_general_table(&raw_in, &tmpl));
                match res {
                    Ok((final_schema, chs)) => {
                        let mut enc_s = Vec::new();
                        encode_table_schema(&final_schema, &mut enc_s);
                        let mut ok_w = writer.write_all(&[1u8]).is_ok()
                            && writer.write_all(&(enc_s.len() as u32).to_le_bytes()).is_ok()
                            && writer.write_all(&enc_s).is_ok()
                            && writer.write_all(&[chs.len() as u8]).is_ok();
                        for c in &chs {
                            ok_w = ok_w
                                && writer.write_all(&(c.len() as u32).to_le_bytes()).is_ok()
                                && writer.write_all(c).is_ok();
                        }
                        if !ok_w || writer.flush().is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let msg = format!("{:?}", e);
                        let mb = msg.as_bytes();
                        if writer.write_all(&[0u8]).is_err()
                            || writer.write_all(&(mb.len() as u32).to_le_bytes()).is_err()
                            || writer.write_all(mb).is_err()
                            || writer.flush().is_err()
                        {
                            break;
                        }
                    }
                }
            }
            4 => {
                // lift_framed: u8 num_channels, blob raw_input, blob schema_bytes
                // Returns: u8 ok, [if ok: u8 n_ch, (blob ch)... else blob err]
                let Ok(num_ch) = read_u8(&mut reader) else { break };
                let Ok(raw_in) = read_blob(&mut reader) else { break };
                let Ok(schema_raw) = read_blob(&mut reader) else { break };
                let mut sp = 0usize;
                let res = decode_framed_schema(&schema_raw, &mut sp, num_ch as usize, raw_in.len())
                    .and_then(|sc| lift_framed_binary(&raw_in, &sc));
                match res {
                    Ok(chs) => {
                        let mut ok_w = writer.write_all(&[1u8]).is_ok()
                            && writer.write_all(&[chs.len() as u8]).is_ok();
                        for c in &chs {
                            ok_w = ok_w
                                && writer.write_all(&(c.len() as u32).to_le_bytes()).is_ok()
                                && writer.write_all(c).is_ok();
                        }
                        if !ok_w || writer.flush().is_err() {
                            break;
                        }
                    }
                    Err(e) => {
                        let msg = format!("{:?}", e);
                        let mb = msg.as_bytes();
                        if writer.write_all(&[0u8]).is_err()
                            || writer.write_all(&(mb.len() as u32).to_le_bytes()).is_err()
                            || writer.write_all(mb).is_err()
                            || writer.flush().is_err()
                        {
                            break;
                        }
                    }
                }
            }
            5 => {
                // eval_channel_v3: supports closed-loop STEP_PRED, STEP_LATENT (with latent i64 blob), STEP_DIST, compute_tier, scratch_words!
                let Ok(elem_width) = read_u8(&mut reader) else { break };
                let Ok(flags) = read_u8(&mut reader) else { break };
                let Ok(compute_tier) = read_u8(&mut reader) else { break };
                let Ok(scratch_words) = read_u32(&mut reader) else { break };
                let Ok(ch) = read_blob(&mut reader) else { break };
                let Ok(prog) = read_blob(&mut reader) else { break };
                let Ok(lat_blob) = read_blob(&mut reader) else { break };
                let Ok(n_prior) = read_u8(&mut reader) else { break };
                let mut prior = Vec::with_capacity(n_prior as usize);
                let mut ok_read = true;
                for _ in 0..n_prior {
                    match read_blob(&mut reader) {
                        Ok(b) => prior.push(b),
                        Err(_) => {
                            ok_read = false;
                            break;
                        }
                    }
                }
                if !ok_read {
                    break;
                }
                let lat_vec: Option<Vec<i64>> = if lat_blob.is_empty() {
                    None
                } else if lat_blob.len() % 8 == 0 {
                    Some(
                        lat_blob
                            .chunks_exact(8)
                            .map(|c| i64::from_le_bytes(c.try_into().unwrap()))
                            .collect(),
                    )
                } else {
                    None
                };
                let res_opts = ResidualOptions {
                    allow_v2_codecs: (flags & 1) != 0,
                    allow_zstd: (flags & 2) != 0,
                };
                let ver = if (flags & 8) != 0 || is_kolvec_program(&prog) {
                    FORMAT_VERSION_V4
                } else if (flags & 4) != 0 || (flags & 1) != 0 {
                    FORMAT_VERSION_V3
                } else {
                    FORMAT_VERSION
                };
                let json = eval_channel_json_v3(
                    &ch,
                    elem_width,
                    &prog,
                    &prior,
                    lat_vec.as_deref(),
                    res_opts,
                    ver,
                    compute_tier,
                    scratch_words as usize,
                );
                let jb = json.as_bytes();
                if writer.write_all(&(jb.len() as u32).to_le_bytes()).is_err()
                    || writer.write_all(jb).is_err()
                    || writer.flush().is_err()
                {
                    break;
                }
            }
            _ => break,
        }
    }
}

/// Pack `<in.bin>` into `<out.kol>` using a `.kplan` text spec:
///   Optional directives: `version=1|2`, `zstd=0|1`, `lift=none|stride|csv`
///   Lines: `ch <elem_width> <hex_bytecode>`
/// Verifies round-trip SHA-256 bit-exactness and prints JSON stats.
fn cmd_pack(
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

struct XorShift64(u64);
impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        self.0 = x;
        x.wrapping_mul(0x2545_F491_4F6C_DD1D)
    }
    fn next_usize(&mut self, bound: usize) -> usize {
        if bound == 0 {
            0
        } else {
            (self.next_u64() as usize) % bound
        }
    }
}

fn cmd_fuzz(total_iters: usize, out_json: Option<&str>) {
    let half = total_iters / 2;
    let mut rng = XorShift64(0x2026_1209_CAFE_BABE);

    // Complete seed corpus covering EVERY mode, lift, and residual codec:
    //   ExactZero, SparseRlePatch, ModZigZagRans, RawModDelta, FixedStride (causal READ_CH_I32LE), CsvSchema, RawFallback
    let mut seeds: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    {
        // Seed 1: ExactZero single-channel i32
        let raw1: Vec<u8> = (0..128i32).flat_map(|i| (i * 7 + 3).to_le_bytes()).collect();
        let (arc1, _) = encode_with_recipes(
            &raw1,
            LiftMode::None,
            &[ChannelSpec {
                elem_width: 4,
                bytecode: prog_linear_i32(7, 3),
            }],
            DecompressLimits::default(),
        )
        .unwrap();
        seeds.push((raw1, arc1));

        // Seed 2: SparseRlePatch (linear + 3 diverse outliers)
        let raw2: Vec<u8> = (0..256i32)
            .flat_map(|i| {
                let mut v = i * 5 + 11;
                if i == 17 || i == 99 || i == 211 {
                    v += (i * 7919) ^ 0x5A5A;
                }
                v.to_le_bytes()
            })
            .collect();
        let (arc2, _) = encode_with_recipes(
            &raw2,
            LiftMode::None,
            &[ChannelSpec {
                elem_width: 4,
                bytecode: prog_linear_i32(5, 11),
            }],
            DecompressLimits::default(),
        )
        .unwrap();
        seeds.push((raw2, arc2));

        // Seed 3: ModZigZagRans (dense +/-3 noise on CORDIC sine)
        let prog_s = prog_cordic_sine_i32(1000 * FX_ONE, FX_ONE / 32, 2000);
        let mut raw3 = execute_vm(&prog_s, 256 * 4, &[], VmLimits::default_for_output(256 * 4))
            .unwrap()
            .output;
        let mut st: u32 = 0x1357_9BDF;
        for i in 0..256 {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise = ((st >> 24) % 7) as i32 - 3;
            let off = i * 4;
            let p = i32::from_le_bytes([raw3[off], raw3[off + 1], raw3[off + 2], raw3[off + 3]]);
            raw3[off..off + 4].copy_from_slice(&p.wrapping_add(noise).to_le_bytes());
        }
        let (arc3, _) = encode_with_recipes(
            &raw3,
            LiftMode::None,
            &[ChannelSpec {
                elem_width: 4,
                bytecode: prog_s,
            }],
            DecompressLimits::default(),
        )
        .unwrap();
        seeds.push((raw3, arc3));

        // Seed 4: Multi-channel FixedStride with cross-channel causal READ_CH_I32LE!
        let mut raw4 = Vec::with_capacity(64 * 12);
        for i in 0..64i32 {
            let ts = 1000 + i * 10;
            let v = 200 + i * 3;
            let p = (v * v) / 1000 + 50 + if i % 11 == 0 { 7 } else { 0 };
            raw4.extend_from_slice(&ts.to_le_bytes());
            raw4.extend_from_slice(&v.to_le_bytes());
            raw4.extend_from_slice(&p.to_le_bytes());
        }
        let (arc4, _) = encode_with_recipes(
            &raw4,
            LiftMode::FixedStride,
            &[
                ChannelSpec {
                    elem_width: 4,
                    bytecode: prog_linear_i32(10, 1000),
                },
                ChannelSpec {
                    elem_width: 4,
                    bytecode: prog_linear_i32(3, 200),
                },
                ChannelSpec {
                    elem_width: 4,
                    bytecode: prog_causal_power_from_voltage(),
                },
            ],
            DecompressLimits::default(),
        )
        .unwrap();
        seeds.push((raw4, arc4));

        // Seed 5: CsvSchema
        let csv_raw = b"ts,v\n100,5\n110,12\n120,19\n130,26\n140,33\n150,40\n".to_vec();
        let (arc5, _) = encode_with_recipes(
            &csv_raw,
            LiftMode::CsvSchema,
            &[
                ChannelSpec {
                    elem_width: 4,
                    bytecode: prog_linear_i32(10, 100),
                },
                ChannelSpec {
                    elem_width: 4,
                    bytecode: prog_linear_i32(7, 5),
                },
            ],
            DecompressLimits::default(),
        )
        .unwrap();
        seeds.push((csv_raw, arc5));

        // Seed 6: RawFallback
        let raw6 = b"raw-fallback-seed-payload-0123456789".to_vec();
        let arc6 = encode_raw_fallback(&raw6);
        seeds.push((raw6, arc6));

        // Seed 7: v2 GeneralTable (ISO-8601 + FixedDec32 + mode-2 RLE missing cells + reversed col_order!)
        let mut tbl_raw = String::from("# meta\nts,val,tag\n");
        for i in 0..48usize {
            let v = if i % 4 != 0 { "MM".to_string() } else { format!("{}.{}", 20 + i / 4, i % 10) };
            tbl_raw.push_str(&format!("2026-01-01T{:02}:{:02},{},ok\n", i / 60, i % 60, v));
        }
        let tbl_b = tbl_raw.into_bytes();
        let tmpl = GeneralTableSchema {
            preamble_bytes: b"# meta\nts,val,tag\n".to_vec(),
            num_rows: 48,
            crlf: false,
            trailing_newline: true,
            fixed_width_ws: false,
            delimiter: b',',
            col_order: vec![0, 1, 2],
            cols: vec![
                TableColDesc { kind: TableColKind::Iso8601Ts, extra1: 0, extra2: 0, pad_width: 0, exc_bytes: Vec::new() },
                TableColDesc { kind: TableColKind::FixedDec32, extra1: 1, extra2: 1, pad_width: 0, exc_bytes: Vec::new() },
                TableColDesc { kind: TableColKind::RawStringCol, extra1: 0, extra2: 0, pad_width: 0, exc_bytes: Vec::new() },
            ],
        };
        if let Ok((arc7, _)) = encode_with_lift_config(
            &tbl_b,
            &LiftConfig::GeneralTable(tmpl),
            &[
                ChannelSpec { elem_width: 8, bytecode: vec![0x00] },
                ChannelSpec { elem_width: 4, bytecode: vec![0x00] },
                ChannelSpec { elem_width: 1, bytecode: vec![0x00] },
            ],
            DecompressLimits::default(),
            EncodeOptions::V2_FULL,
        ) {
            seeds.push((tbl_b, arc7));
        }

        // Seed 8: v2 FramedBinary (mixed BE i32 + float32 + 12-byte prefix header)
        let mut fr_raw = b"HDR123456789".to_vec();
        for i in 0..64i32 {
            fr_raw.extend_from_slice(&(1000 + i * 5).to_be_bytes());
            fr_raw.extend_from_slice(&(10.0f32 + i as f32 * 0.25).to_le_bytes());
        }
        let fr_sc = FramedBinarySchema {
            prefix_bytes: b"HDR123456789".to_vec(),
            tail_bytes: Vec::new(),
            pack_mode: BinaryPackMode::RecordStruct,
            num_records: 64,
            col_order: vec![0, 1],
            fields: vec![
                FramedFieldDesc { elem_width: 4, flags: FLAG_BIG_ENDIAN },
                FramedFieldDesc { elem_width: 4, flags: FLAG_FLOAT_SORTABLE },
            ],
        };
        if let Ok((arc8, _)) = encode_with_lift_config(
            &fr_raw,
            &LiftConfig::FramedBinary(fr_sc),
            &[
                ChannelSpec { elem_width: 4, bytecode: vec![0x00] },
                ChannelSpec { elem_width: 4, bytecode: vec![0x00] },
            ],
            DecompressLimits::default(),
            EncodeOptions::V2_MINIMAL,
        ) {
            seeds.push((fr_raw, arc8));
        }

        // Seed 9: v2 FramedBinary BitPack12LePair (MIT-BIH 212 format)
        let mut ecg_raw = Vec::with_capacity(64 * 3);
        for i in 0..64i16 {
            let a = (i * 3 - 50) & 0x0FFF;
            let b = (100 - i * 2) & 0x0FFF;
            ecg_raw.push((a & 0xFF) as u8);
            ecg_raw.push((((a >> 8) & 0x0F) | (((b >> 8) & 0x0F) << 4)) as u8);
            ecg_raw.push((b & 0xFF) as u8);
        }
        let ecg_sc = FramedBinarySchema {
            prefix_bytes: Vec::new(),
            tail_bytes: Vec::new(),
            pack_mode: BinaryPackMode::BitPack12LePair,
            num_records: 64,
            col_order: vec![0, 1],
            fields: vec![
                FramedFieldDesc { elem_width: 2, flags: 0 },
                FramedFieldDesc { elem_width: 2, flags: 0 },
            ],
        };
        if let Ok((arc9, _)) = encode_with_lift_config(
            &ecg_raw,
            &LiftConfig::FramedBinary(ecg_sc),
            &[
                ChannelSpec { elem_width: 2, bytecode: vec![0x00] },
                ChannelSpec { elem_width: 2, bytecode: vec![0x00] },
            ],
            DecompressLimits::default(),
            EncodeOptions::V2_MINIMAL,
        ) {
            seeds.push((ecg_raw, arc9));
        }

        // Seed 10: v2 ZstdFallback
        let raw10 = b"repeated zstd fallback fuzzing text block 0123456789 ".repeat(16);
        let (arc10, _) = encode_best_fallback(&raw10, true);
        seeds.push((raw10, arc10));

        // Seed 11: v2 ChunkedStream (2 sub-archives)
        let raw11: Vec<u8> = (0..128i32).flat_map(|i| (i * 9 + 1).to_le_bytes()).collect();
        let (c1, _) = encode_with_lift_config(
            &raw11[..256],
            &LiftConfig::None,
            &[ChannelSpec { elem_width: 4, bytecode: vec![0x00] }],
            DecompressLimits::default(),
            EncodeOptions::V2_MINIMAL,
        )
        .unwrap();
        let (c2, _) = encode_with_lift_config(
            &raw11[256..],
            &LiftConfig::None,
            &[ChannelSpec { elem_width: 4, bytecode: vec![0x00] }],
            DecompressLimits::default(),
            EncodeOptions::V2_MINIMAL,
        )
        .unwrap();
        if let Ok((arc11, _)) = encode_chunked_stream(&raw11, &[(c1, 256), (c2, 256)]) {
            seeds.push((raw11, arc11));
        }

        // Seed 12: Archive v3 KolVM-CL STEP_PRED (CL_ADAPTIVE_RICE_RANS / CL_MULTI_CTX_RANS)
        let raw12: Vec<u8> = (0..128i32)
            .flat_map(|i| ((i * i) / 4 + (i % 3) - 1).to_le_bytes())
            .collect();
        let mut pb12 = ProgramBuilder::new();
        pb12.out_len(0)
            .load_imm(1, 2)
            .alu3(Opcode::Shr, 0, 0, 1)
            .load_imm(2, 0)
            .load_imm(3, 0)
            .load_imm(4, 1)
            .load_imm(5, 1);
        let lp12 = pb12.pos();
        pb12.alu3(Opcode::StepPred, 3, 3, 4)
            .alu3(Opcode::Add, 2, 2, 5)
            .alu3(Opcode::CmpLt, 6, 2, 0)
            .jnz_back_to(6, lp12)
            .halt();
        if let Ok((arc12, _)) = encode_with_lift_config_v3(
            &raw12,
            &LiftConfig::None,
            &[ChannelSpec { elem_width: 4, bytecode: pb12.build() }],
            &[],
            DecompressLimits::default(),
            EncodeOptions::V3_MINIMAL,
        ) {
            seeds.push((raw12, arc12));
        }

        // Seed 13: Archive v3 KolVM-CL STEP_LATENT + sparse exception patch overlay
        let lat13: Vec<i64> = (0..128i64).map(|i| i * 5 - 10).collect();
        let raw13: Vec<u8> = lat13
            .iter()
            .enumerate()
            .flat_map(|(i, &z)| (if i == 7 || i == 77 { 999_999i32 } else { (z * 10 + 3) as i32 }).to_le_bytes())
            .collect();
        let mut pb13 = ProgramBuilder::new();
        pb13.out_len(0)
            .load_imm(1, 2)
            .alu3(Opcode::Shr, 0, 0, 1)
            .load_imm(2, 0)
            .load_imm(3, 0)
            .load_imm(4, 0)
            .load_imm(5, 10)
            .load_imm(6, 3)
            .load_imm(7, 1);
        let lp13 = pb13.pos();
        pb13.alu3(Opcode::StepLatent, 3, 3, 4)
            .alu3(Opcode::Mul, 8, 3, 5)
            .alu3(Opcode::Add, 8, 8, 6)
            .emit_i32le(8)
            .alu3(Opcode::Add, 2, 2, 7)
            .alu3(Opcode::CmpLt, 9, 2, 0)
            .jnz_back_to(9, lp13)
            .halt();
        if let Ok((arc13, _)) = encode_with_lift_config_v3(
            &raw13,
            &LiftConfig::None,
            &[ChannelSpec { elem_width: 4, bytecode: pb13.build() }],
            &[Some(lat13)],
            DecompressLimits::default(),
            EncodeOptions::V3_MINIMAL,
        ) {
            seeds.push((raw13, arc13));
        }

        // Seed 14: Archive v4 KolVec VFIR Delta-1 (64-lane SIMD + Checkpoints)
        let raw14: Vec<u8> = (0..256i32).flat_map(|i| (i * 5 + (i & 3)).to_le_bytes()).collect();
        let mut p14 = vec![VecOpcode::VFir as u8, 0, 0, VecOpcode::VLoopEnd as u8];
        encode_i32(-5, &mut p14);
        p14.push(VecOpcode::Halt as u8);
        if let Ok((arc14, _)) = encode_with_lift_config_v3(
            &raw14,
            &LiftConfig::None,
            &[ChannelSpec { elem_width: 4, bytecode: p14 }],
            &[],
            DecompressLimits::default(),
            EncodeOptions::V4_MINIMAL,
        ) {
            seeds.push((raw14, arc14));
        }

        // Seed 15: Archive v4 KolVec VSTEP_LATENT_F64 (zero-FPU IEEE-754 f64 + exceptions)
        let lat15: Vec<i64> = (0..128i64).map(|i| i * 2 - 50).collect();
        let raw15: Vec<u8> = lat15
            .iter()
            .enumerate()
            .flat_map(|(i, &z)| (if i == 11 { 123.456789f64 } else { (z as f64) / 10.0 }).to_bits().to_le_bytes())
            .collect();
        let mut p15 = Vec::new();
        p15.push(0x01); p15.push(0); encode_i64(1, &mut p15);
        p15.push(0x01); p15.push(1); encode_i64(10, &mut p15);
        p15.push(0x01); p15.push(2); encode_i64(0, &mut p15);
        let lp15 = p15.len();
        p15.extend_from_slice(&[VecOpcode::VStepLatentF64 as u8, 0, 0xFF, 0, 1, 2, VecOpcode::VLoopEnd as u8]);
        encode_i32((lp15 as isize - (p15.len() + 1) as isize) as i32, &mut p15);
        p15.push(VecOpcode::Halt as u8);
        if let Ok((arc15, _)) = encode_with_lift_config_v3(
            &raw15,
            &LiftConfig::None,
            &[ChannelSpec { elem_width: 8, bytecode: p15 }],
            &[Some(lat15)],
            DecompressLimits::default(),
            EncodeOptions::V4_MINIMAL,
        ) {
            seeds.push((raw15, arc15));
        }

        // Seed 16: Archive v5 CALL/RET + EMIT_SLICE executable grammar
        let mut p16 = Vec::new();
        let mut sub16 = Vec::new();
        sub16.push(Opcode::EmitSlice as u8);
        kol_core::varint::encode_u64(8, &mut sub16);
        sub16.extend_from_slice(b"{\"id\":1}");
        sub16.push(Opcode::Ret as u8);
        p16.push(Opcode::Jmp as u8);
        encode_i32(sub16.len() as i32, &mut p16);
        let sub16_off = p16.len();
        p16.extend_from_slice(&sub16);
        for _ in 0..16 {
            p16.push(Opcode::Call as u8);
            let rel = (sub16_off as isize) - ((p16.len() + 1) as isize);
            encode_i32(rel as i32, &mut p16);
        }
        p16.push(Opcode::Halt as u8);
        let mut raw16 = Vec::new();
        for _ in 0..16 {
            raw16.extend_from_slice(b"{\"id\":1}");
        }
        if let Ok((arc16, _)) = encode_with_lift_config_v3(
            &raw16,
            &LiftConfig::None,
            &[ChannelSpec { elem_width: 1, bytecode: p16 }],
            &[],
            DecompressLimits::default(),
            EncodeOptions::V5_MINIMAL,
        ) {
            seeds.push((raw16, arc16));
        }
    }

    // Boundary LEB128 varint payloads specifically targeting usize/u32/u64 wrap-around edges!
    const BOUNDARY_VARINTS: [&[u8]; 6] = [
        &[0xFF, 0xFF, 0xFF, 0xFF, 0x0F],                                         // u32::MAX
        &[0xF0, 0xFF, 0xFF, 0xFF, 0x0F],                                         // u32::MAX - 15 (BUG-SEC-02!)
        &[0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01],           // u64::MAX
        &[0xF5, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0xFF, 0x01],           // u64::MAX - 10 (BUG-SEC-01!)
        &[0xFE, 0xFF, 0xFF, 0xFF, 0x07],                                         // zigzag(0x3FFF_FFFF) (BUG-SEC-03!)
        &[0xFF, 0xFF, 0xFF, 0xFF, 0x07],                                         // zigzag(-0x4000_0000)
    ];

    let mut panics = 0usize;
    let mut silent_bypasses = 0usize;
    let mut archive_errors: BTreeMap<String, usize> = BTreeMap::new();
    let mut vm_outcomes: BTreeMap<String, usize> = BTreeMap::new();

    let fuzz_limits = DecompressLimits {
        max_output_bytes: 256 * 1024, // 256 KB strict cap during fuzzing
        max_total_memory_bytes: 600 * 1024,
        max_fuel_per_channel: Some(4_000),
        max_scratch_words: 128,
        max_compute_tier: 2,
    };

    let t0 = Instant::now();

    // Part 0: Explicit Canonical Smuggling & DoS Regression Checks (BUG-NEW-SEC-04/05/06/07/08/09, TEST-BLIND-01)
    let mut canonical_checks_passed = 0usize;
    let mut canonical_checks_total = 0usize;
    {
        // 0a. Trailing byte appended to EVERY seed archive (including ZstdFallback & ModDeltaZstd) MUST be rejected!
        for (_, seed_arc) in &seeds {
            canonical_checks_total += 1;
            let mut with_trail = seed_arc.clone();
            with_trail.push(0xAA);
            match panic::catch_unwind(|| decompress(&with_trail, fuzz_limits)) {
                Err(_) => panics += 1,
                Ok(Ok(_)) => silent_bypasses += 1,
                Ok(Err(_)) => canonical_checks_passed += 1,
            }
        }
        // 0b. LiftMode::None with num_channels == 2 (BUG-NEW-SEC-05) MUST be rejected!
        {
            canonical_checks_total += 1;
            let mut bad_none = Vec::new();
            bad_none.extend_from_slice(b"KOL1");
            bad_none.extend_from_slice(&[2, 1, 0, 2]); // v2, ProgramResidual, LiftMode::None, 2 channels!
            bad_none.extend_from_slice(&4u64.to_le_bytes());
            bad_none.extend_from_slice(&kol_core::archive::sha256_bytes(&[0u8; 4]));
            bad_none.extend_from_slice(&[0u8; 4]);
            bad_none.extend_from_slice(&[4, 4, 0, 1, 0x00, 0]);
            bad_none.extend_from_slice(&[4, 4, 0, 1, 0x00, 0]);
            match panic::catch_unwind(|| decompress(&bad_none, fuzz_limits)) {
                Err(_) => panics += 1,
                Ok(Ok(_)) => silent_bypasses += 1,
                Ok(Err(_)) => canonical_checks_passed += 1,
            }
        }
        // 0c. ChunkedStream empty-chunk DoS (BUG-NEW-SEC-07) MUST be rejected!
        {
            canonical_checks_total += 1;
            let mut empty_chunk = Vec::new();
            empty_chunk.extend_from_slice(b"KOL1");
            empty_chunk.extend_from_slice(&[2, 3, 0, 1]); // v2, ChunkedStream
            empty_chunk.extend_from_slice(&4u64.to_le_bytes());
            empty_chunk.extend_from_slice(&kol_core::archive::sha256_bytes(&[0u8; 4]));
            empty_chunk.extend_from_slice(&[0u8; 4]);
            empty_chunk.extend_from_slice(&[2, 0, 0, 0, 0]); // 2 chunks with r_len=0, c_len=0
            match panic::catch_unwind(|| decompress(&empty_chunk, fuzz_limits)) {
                Err(_) => panics += 1,
                Ok(Ok(_)) => silent_bypasses += 1,
                Ok(Err(_)) => canonical_checks_passed += 1,
            }
        }
    }

    // Part 1: Mutated, Forged & Boundary-Varint `.kol` Archive Fuzzing
    for _ in 0..half {
        let (orig_raw, seed_arc) = &seeds[rng.next_usize(seeds.len())];
        let mut mutated = seed_arc.clone();
        let strategy = rng.next_usize(8);
        match strategy {
            0 => {
                // Single or multi bit-flips
                let flips = 1 + rng.next_usize(4);
                for _ in 0..flips {
                    let pos = rng.next_usize(mutated.len());
                    mutated[pos] ^= 1u8 << (rng.next_usize(8) as u32);
                }
            }
            1 => {
                // Random truncation
                let new_len = rng.next_usize(mutated.len());
                mutated.truncate(new_len);
            }
            2 => {
                // Forged huge original_size header (zip-bomb attack!)
                if mutated.len() >= 16 {
                    let huge = rng.next_u64() | (1u64 << 32);
                    mutated[8..16].copy_from_slice(&huge.to_le_bytes());
                }
            }
            3 => {
                // Splice random opcode/header garbage
                let pos = rng.next_usize(mutated.len());
                let span = 1 + rng.next_usize(12.min(mutated.len() - pos));
                for b in &mut mutated[pos..pos + span] {
                    *b = (rng.next_u64() & 0xFF) as u8;
                }
            }
            4 => {
                // Trailing bytes injection
                let extra = 1 + rng.next_usize(16);
                for _ in 0..extra {
                    mutated.push((rng.next_u64() & 0xFF) as u8);
                }
            }
            5 => {
                // Structure-aware boundary LEB128 injection after header (catches u32/u64 wrap bugs!)
                if mutated.len() > HEADER_SIZE {
                    let pos = HEADER_SIZE + rng.next_usize(mutated.len() - HEADER_SIZE);
                    let bv = BOUNDARY_VARINTS[rng.next_usize(BOUNDARY_VARINTS.len())];
                    let end = (pos + bv.len()).min(mutated.len());
                    mutated.splice(pos..end, bv.iter().copied());
                    // Pad trailing bytes so a wrapped length would fall inside buffer if unchecked!
                    mutated.resize(mutated.len() + 64, 0);
                }
            }
            6 => {
                // Header lift_param / reserved-field smuggling mutation
                if mutated.len() >= HEADER_SIZE {
                    let pos = 48 + rng.next_usize(4);
                    mutated[pos] ^= 0x5A;
                }
            }
            _ => {
                // Pure random garbage blob
                let len = rng.next_usize(160);
                mutated = (0..len).map(|_| (rng.next_u64() & 0xFF) as u8).collect();
            }
        }

        let res = panic::catch_unwind(|| decompress(&mutated, fuzz_limits));
        match res {
            Err(_) => panics += 1,
            Ok(Ok((decoded, _))) => {
                // Appending trailing bytes to a valid archive (strategy 4) MUST NEVER decode cleanly!
                if strategy == 4 {
                    silent_bypasses += 1;
                } else if &decoded != orig_raw && mutated != *seed_arc {
                    let sha = kol_core::archive::sha256_bytes(&decoded);
                    if mutated.len() < 48 || sha != mutated[16..48] {
                        silent_bypasses += 1;
                    }
                }
                *archive_errors.entry("OkValid".to_string()).or_insert(0) += 1;
            }
            Ok(Err(e)) => {
                let tag = match e {
                    ArchiveError::TruncatedHeader => "TruncatedHeader",
                    ArchiveError::InvalidMagic => "InvalidMagic",
                    ArchiveError::UnsupportedVersion(_) => "UnsupportedVersion",
                    ArchiveError::UnsupportedMode(_) => "UnsupportedMode",
                    ArchiveError::UnsupportedLift(_) => "UnsupportedLift",
                    ArchiveError::InvalidHeaderField => "InvalidHeaderField",
                    ArchiveError::InvalidChannelCount(_) => "InvalidChannelCount",
                    ArchiveError::OutputLimitExceeded { .. } => "OutputLimitExceeded",
                    ArchiveError::MemoryLimitExceeded { .. } => "MemoryLimitExceeded",
                    ArchiveError::TruncatedPayload => "TruncatedPayload",
                    ArchiveError::TrailingBytes => "TrailingBytes",
                    ArchiveError::SizeMismatch => "SizeMismatch",
                    ArchiveError::Vm(_) => "VmTrap",
                    ArchiveError::Residual(_) => "ResidualError",
                    ArchiveError::ChecksumMismatch => "ChecksumMismatch",
                    ArchiveError::BaseRequired => "BaseRequired",
                    ArchiveError::BaseChecksumMismatch => "BaseChecksumMismatch",
                };
                *archive_errors.entry(tag.to_string()).or_insert(0) += 1;
            }
        }
    }

    // Part 2: Adversarial KolVM Bytecode Fuzzing WITH non-empty prior_channels (exercises READ_CH_*!)
    let vm_lim = VmLimits {
        max_fuel: 2_000,
        max_scratch_words: 64,
    };
    let synthetic_prior = vec![vec![0x11u8; 16], vec![0x22u8; 64]];
    for _ in 0..(total_iters - half) {
        let len = 1 + rng.next_usize(96);
        let mut code = Vec::with_capacity(len);
        // Bias 75% toward full v0.2 opcode range 0x00..=0x29 (covers ALL 41 v0.2 opcodes + invalid 0x29, fixes TEST-BLIND-01!)
        let mode_pick = rng.next_usize(4);
        if mode_pick == 0 {
            // Synthesize LOAD_IMM with nasty boundary integer + v1/v2 READ_CH / MEM_LOAD / DIV_EUCLID / FX_EXP / FX_LN / ABS
            let reg = (rng.next_u64() & 0x0F) as u8;
            code.push(Opcode::LoadImm as u8);
            code.push(reg);
            let bv = BOUNDARY_VARINTS[rng.next_usize(BOUNDARY_VARINTS.len())];
            code.extend_from_slice(bv);
            match rng.next_usize(9) {
                0 => code.extend_from_slice(&[Opcode::ReadChI32Le as u8, 0, (rng.next_u64() & 1) as u8, reg]),
                1 => code.extend_from_slice(&[Opcode::ReadChU8 as u8, 0, (rng.next_u64() & 1) as u8, reg]),
                2 => code.extend_from_slice(&[Opcode::ReadChI16Le as u8, 0, (rng.next_u64() & 1) as u8, reg]),
                3 => code.extend_from_slice(&[Opcode::ReadChI64Le as u8, 0, (rng.next_u64() & 1) as u8, reg]),
                4 => code.extend_from_slice(&[Opcode::MemLoad as u8, 0, reg]),
                5 => code.extend_from_slice(&[Opcode::DivEuclid as u8, 0, reg, (rng.next_u64() & 0x0F) as u8]),
                6 => code.extend_from_slice(&[Opcode::Abs as u8, 0, reg]),
                7 => code.extend_from_slice(&[Opcode::FxExp as u8, 0, reg]),
                _ => code.extend_from_slice(&[Opcode::FxLn as u8, 0, reg]),
            }
            code.push(Opcode::Halt as u8);
        } else {
            let biased = mode_pick != 3;
            for _ in 0..len {
                let b = (rng.next_u64() & 0xFF) as u8;
                code.push(if biased { b % 0x46 } else { b });
            }
        }
        let res = panic::catch_unwind(|| execute_vm_versioned(&code, 256, &synthetic_prior, vm_lim, kol_core::archive::FORMAT_VERSION_V5));
        match res {
            Err(_) => panics += 1,
            Ok(Ok(_)) => *vm_outcomes.entry("OkHalted".to_string()).or_insert(0) += 1,
            Ok(Err(e)) => {
                let tag = match e {
                    VmError::InvalidOpcode(_) => "InvalidOpcode",
                    VmError::InvalidRegister(_) => "InvalidRegister",
                    VmError::TruncatedBytecode => "TruncatedBytecode",
                    VmError::OutOfFuel => "OutOfFuel",
                    VmError::OutputLimitExceeded => "OutputLimitExceeded",
                    VmError::JumpOutOfBounds => "JumpOutOfBounds",
                    VmError::DivideByZero => "DivideByZero",
                    VmError::DomainError => "DomainError",
                    VmError::MemoryOutOfBounds => "MemoryOutOfBounds",
                    VmError::InvalidChannelAccess => "InvalidChannelAccess",
                    VmError::CallStackOverflow => "CallStackOverflow",
                    VmError::CallStackUnderflow => "CallStackUnderflow",
                };
                *vm_outcomes.entry(tag.to_string()).or_insert(0) += 1;
            }
        }
    }

    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;
    let rate = (total_iters as f64) / (elapsed_ms / 1000.0).max(1e-9);
    println!(
        "=== KolVM Adversarial Security Fuzzer ({} inputs in {:.1} ms | {:.0} inputs/sec) ===",
        total_iters, elapsed_ms, rate
    );
    println!(
        "Canonical Smuggling Checks: {}/{} rejected | Panics: {} | Silent Checksum/Canonical Bypasses: {} | Verdict: {}",
        canonical_checks_passed,
        canonical_checks_total,
        panics,
        silent_bypasses,
        if panics == 0 && silent_bypasses == 0 && canonical_checks_passed == canonical_checks_total {
            "PASS (100% SAFE)"
        } else {
            "FAIL"
        }
    );
    println!("Archive Fuzz Traps: {:?}", archive_errors);
    println!("Raw VM Bytecode Traps: {:?}", vm_outcomes);

    if let Some(path) = out_json {
        let mut json = String::new();
        json.push_str("{\n");
        json.push_str("  \"experiment_id\": \"EXP-025a\",\n");
        json.push_str("  \"seed\": \"0x20261209CAFEBABE\",\n");
        json.push_str("  \"opcode_mask\": \"0x46 (all v1-v5 opcodes 0x00..=0x43 + invalid 0x44..0x45)\",\n");
        json.push_str(&format!("  \"canonical_checks_passed\": {},\n", canonical_checks_passed));
        json.push_str(&format!("  \"canonical_checks_total\": {},\n", canonical_checks_total));
        json.push_str(&format!("  \"total_adversarial_inputs\": {},\n", total_iters));
        json.push_str(&format!("  \"archive_mutation_inputs\": {},\n", half));
        json.push_str(&format!("  \"raw_vm_bytecode_inputs\": {},\n", total_iters - half));
        json.push_str(&format!("  \"elapsed_ms\": {:.2},\n", elapsed_ms));
        json.push_str(&format!("  \"inputs_per_sec\": {:.0},\n", rate));
        json.push_str(&format!("  \"panics\": {},\n", panics));
        json.push_str(&format!("  \"silent_checksum_bypasses\": {},\n", silent_bypasses));
        json.push_str("  \"archive_trap_histogram\": {\n");
        for (i, (k, v)) in archive_errors.iter().enumerate() {
            let c = if i + 1 < archive_errors.len() { "," } else { "" };
            json.push_str(&format!("    \"{}\": {}{}\n", k, v, c));
        }
        json.push_str("  },\n  \"vm_trap_histogram\": {\n");
        for (i, (k, v)) in vm_outcomes.iter().enumerate() {
            let c = if i + 1 < vm_outcomes.len() { "," } else { "" };
            json.push_str(&format!("    \"{}\": {}{}\n", k, v, c));
        }
        json.push_str("  }\n}\n");
        if let Some(parent) = Path::new(path).parent() {
            let _ = fs::create_dir_all(parent);
        }
        fs::write(path, json).expect("failed to write fuzz report");
        println!("Wrote fuzz evidence to {}", path);
    }

    if panics > 0 || silent_bypasses > 0 {
        process::exit(1);
    }
}

/// $O(1)$ Checkpointed Random-Access Row-Slice + Column-Projection CLI (Track 3B Arrow/DuckDB bridge).
fn cmd_slice(
    archive_path: &str,
    start_row: usize,
    row_count: usize,
    cols_arg: &str,
    out_bin_path: &str,
    limits: DecompressLimits,
) {
    let data = fs::read(archive_path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", archive_path, e);
        process::exit(1);
    });
    let col_vec: Option<Vec<usize>> = if cols_arg == "all" || cols_arg.is_empty() {
        None
    } else {
        Some(
            cols_arg
                .split(',')
                .filter(|s| !s.is_empty())
                .map(|s| s.parse::<usize>().unwrap_or(0))
                .collect(),
        )
    };
    let t0 = Instant::now();
    let res = decompress_channels_slice(&data, start_row, row_count, col_vec.as_deref(), limits)
        .unwrap_or_else(|e| {
            println!("{{\"ok\":false,\"error\":\"{:?}\"}}", e);
            process::exit(1);
        });
    let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

    let mut raw_concat = Vec::new();
    let mut lens = Vec::with_capacity(res.sliced_channels.len());
    for ch in &res.sliced_channels {
        lens.push(ch.len());
        raw_concat.extend_from_slice(ch);
    }
    fs::write(out_bin_path, &raw_concat).unwrap_or_else(|e| {
        eprintln!("Failed to write {}: {}", out_bin_path, e);
        process::exit(1);
    });
    println!(
        "{{\"ok\":true,\"num_channels\":{},\"total_rows\":{},\"start_row\":{},\"row_count\":{},\"widths\":{:?},\"col_order\":{:?},\"is_float\":{:?},\"col_byte_lens\":{:?},\"ckpts_decoded\":{},\"total_ckpts\":{},\"elapsed_ms\":{:.4}}}",
        res.num_channels,
        res.total_rows,
        res.start_row,
        res.row_count,
        res.widths,
        res.col_order,
        res.is_float,
        lens,
        res.ckpts_decoded,
        res.total_ckpts,
        elapsed_ms
    );
}

/// Phase 3 Track 3B High-Speed Vectorized `KolVec` Throughput Benchmark (native parallel/SIMD + saves v4 `.kol` files for Wasm32 SIMD128 parity!).
fn cmd_bench_kolvec(save_dir: Option<&str>) {
    let mut results = Vec::new();
    if let Some(dir) = save_dir {
        let _ = fs::create_dir_all(dir);
    }

    // Workload 1: 16 MiB smooth i32 telemetry (4,194,304 i32 elems = 64 x 64K checkpoints) with VFIR Delta-1
    let n1 = 4_194_304usize;
    let mut raw1 = Vec::with_capacity(n1 * 4);
    let mut acc: i32 = 10_000;
    for i in 0..n1 {
        let step = ((i as i32 * 5 + 3) & 15) - 7;
        acc = acc.wrapping_add(step);
        raw1.extend_from_slice(&acc.to_le_bytes());
    }
    let mut p1 = Vec::new();
    let lp1 = p1.len();
    p1.extend_from_slice(&[VecOpcode::VFir as u8, 0, 0, VecOpcode::VLoopEnd as u8]);
    encode_i32((lp1 as isize - (p1.len() + 1) as isize) as i32, &mut p1);
    p1.push(VecOpcode::Halt as u8);

    // Workload 2: 16 MiB IEEE-754 f64 decimal sensor stream (2,097,152 f64 elems = 32 x 64K checkpoints) with VSTEP_LATENT_F64
    let n2 = 2_097_152usize;
    let mut raw2 = Vec::with_capacity(n2 * 8);
    let mut lat2 = Vec::with_capacity(n2);
    let mut z2: i64 = 200;
    for i in 0..n2 {
        z2 += ((i as i64 * 3) & 7) - 3;
        lat2.push(z2);
        let fv = (z2 as f64) / 10.0;
        raw2.extend_from_slice(&fv.to_bits().to_le_bytes());
    }
    let mut p2 = Vec::new();
    p2.push(0x01); p2.push(0); encode_i64(1, &mut p2);
    p2.push(0x01); p2.push(1); encode_i64(10, &mut p2);
    p2.push(0x01); p2.push(2); encode_i64(0, &mut p2);
    let lp2 = p2.len();
    p2.extend_from_slice(&[VecOpcode::VStepLatentF64 as u8, 0, 0xFF, 0, 1, 2, VecOpcode::VLoopEnd as u8]);
    encode_i32((lp2 as isize - (p2.len() + 1) as isize) as i32, &mut p2);
    p2.push(VecOpcode::Halt as u8);

    // Workload 3: 16 MiB i32 bitwise-XOR algebraic formula + sparse noise (VLOAD_IOTA + VMUL + VSHIFT + VBITOP XOR + VADD + VSTEP_PRED)
    let n3 = 4_194_304usize;
    let mut raw3 = Vec::with_capacity(n3 * 4);
    for i in 0..n3 {
        let ii = i as i32;
        let v = ((ii.wrapping_mul(13)) ^ (ii >> 2)).wrapping_add(500) + if (i & 255) == 0 { 7 } else { 0 };
        raw3.extend_from_slice(&v.to_le_bytes());
    }
    let mut p3 = Vec::new();
    p3.push(0x01); p3.push(0); encode_i64(0, &mut p3);
    p3.push(0x01); p3.push(1); encode_i64(1, &mut p3);
    p3.push(0x01); p3.push(2); encode_i64(13, &mut p3);
    p3.push(0x01); p3.push(3); encode_i64(500, &mut p3);
    let lp3 = p3.len();
    p3.extend_from_slice(&[0x30, 0, 0, 1]);
    p3.extend_from_slice(&[0x31, 1, 2]);
    p3.extend_from_slice(&[0x34, 2, 0, 1]);
    p3.extend_from_slice(&[0x35, 3, 0, (1 << 6) | 2]);
    p3.extend_from_slice(&[0x36, 2, 2, 3, 0]);
    p3.extend_from_slice(&[0x31, 4, 3]);
    p3.extend_from_slice(&[0x32, 2, 2, 4]);
    p3.extend_from_slice(&[0x39, 5, 2]);
    p3.push(0x3B);
    encode_i32((lp3 as isize - (p3.len() + 1) as isize) as i32, &mut p3);
    p3.push(0x00);

    let cases: [(&str, &[u8], u8, &[u8], Option<&[i64]>); 3] = [
        ("kolvec_16mb_i32_delta1", &raw1, 4, &p1, None),
        ("kolvec_16mb_f64_lattice", &raw2, 8, &p2, Some(&lat2)),
        ("kolvec_16mb_i32_xor_formula", &raw3, 4, &p3, None),
    ];

    for (name, raw, w, prog, lat_opt) in cases {
        let lim = DecompressLimits::with_max_output(raw.len() * 2);
        let lat_vec = vec![lat_opt.map(|s| s.to_vec())];
        let (arc, sum) = encode_with_lift_config_v3(
            raw,
            &LiftConfig::None,
            &[ChannelSpec { elem_width: w, bytecode: prog.to_vec() }],
            &lat_vec,
            lim,
            EncodeOptions::V4_MINIMAL,
        )
        .expect("kolvec encode failed");

        if let Some(dir) = save_dir {
            let p = Path::new(dir).join(format!("{}.kol", name));
            let _ = fs::write(p, &arc);
        }

        // Warmup + 5 timed runs of full decompress (including SHA-256 verification!)
        let (check_dec, _) = decompress(&arc, lim).expect("kolvec decompress failed");
        assert_eq!(check_dec.len(), raw.len());
        assert_eq!(check_dec, raw);

        let mut best_e2e_ms = f64::MAX;
        let mut best_decode_ms = f64::MAX;
        for _ in 0..5 {
            let t0 = Instant::now();
            let (d, _) = decompress(&arc, lim).unwrap();
            let ms = t0.elapsed().as_secs_f64() * 1000.0;
            std::hint::black_box(&d);
            if ms < best_e2e_ms {
                best_e2e_ms = ms;
            }
            let t1 = Instant::now();
            let (d2, _) = decompress_no_sha256(&arc, lim).unwrap();
            let ms2 = t1.elapsed().as_secs_f64() * 1000.0;
            std::hint::black_box(&d2);
            if ms2 < best_decode_ms {
                best_decode_ms = ms2;
            }
        }
        let e2e_mb_s = (raw.len() as f64 / (1024.0 * 1024.0)) / (best_e2e_ms / 1000.0);
        let decode_mb_s = (raw.len() as f64 / (1024.0 * 1024.0)) / (best_decode_ms / 1000.0);

        // Also time O(1) random-access 1000-row slice near the end of the 16 MiB file!
        let mid_row = (raw.len() / (w as usize)) * 3 / 4;
        let ts0 = Instant::now();
        let sl = decompress_channels_slice(&arc, mid_row, 1000, Some(&[0]), lim).unwrap();
        let slice_ms = ts0.elapsed().as_secs_f64() * 1000.0;
        assert_eq!(sl.sliced_channels[0], raw[mid_row * (w as usize)..(mid_row + 1000) * (w as usize)]);

        results.push(format!(
            "  {{\"name\":\"{}\",\"raw_bytes\":{},\"kol_bytes\":{},\"ratio\":{:.2},\"codec\":\"{}\",\"prog_bytes\":{},\"decode_only_ms\":{:.3},\"native_decode_mb_s\":{:.2},\"e2e_sha256_ms\":{:.3},\"native_e2e_mb_s\":{:.2},\"o1_slice_1k_ms\":{:.4},\"ckpts_decoded\":{},\"total_ckpts\":{},\"sha256\":\"{}\"}}",
            name,
            raw.len(),
            arc.len(),
            (raw.len() as f64) / (arc.len() as f64),
            sum.channels[0].residual_codec.name(),
            prog.len(),
            best_decode_ms,
            decode_mb_s,
            best_e2e_ms,
            e2e_mb_s,
            slice_ms,
            sl.ckpts_decoded,
            sl.total_ckpts,
            hex_digest(&sum.sha256),
        ));
    }
    println!("{{\n  \"benchmarks\": [\n{}\n  ]\n}}", results.join(",\n"));
}

fn main() {
    let raw_args: Vec<String> = env::args().collect();
    let mut limits = DecompressLimits::default();
    let mut force_v1 = false;
    let mut no_zstd = false;
    let mut show_disasm = false;
    let mut base_path: Option<String> = None;
    let mut tier_arg: u8 = 0;
    let mut scratch_arg: usize = 4096;
    let mut no_bitback = false;
    let mut args: Vec<String> = Vec::with_capacity(raw_args.len());
    let mut i = 0usize;
    while i < raw_args.len() {
        match raw_args[i].as_str() {
            "--no-bitback" => no_bitback = true,
            "--base" => {
                i += 1;
                base_path = raw_args.get(i).cloned();
            }
            "--tier" => {
                i += 1;
                tier_arg = raw_args.get(i).and_then(|s| s.parse().ok()).unwrap_or(0);
            }
            "--scratch" => {
                i += 1;
                scratch_arg = raw_args.get(i).and_then(|s| s.parse().ok()).unwrap_or(4096);
            }
            "--max-output" => {
                i += 1;
                let v = raw_args.get(i).unwrap_or_else(|| {
                    eprintln!("--max-output requires a byte size (e.g. 512M, 2G)");
                    process::exit(2);
                });
                let max_out = parse_byte_size(v).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    process::exit(2);
                });
                limits = DecompressLimits::with_max_output(max_out);
            }
            "--max-mem" => {
                i += 1;
                let v = raw_args.get(i).unwrap_or_else(|| {
                    eprintln!("--max-mem requires a byte size");
                    process::exit(2);
                });
                limits.max_total_memory_bytes = parse_byte_size(v).unwrap_or_else(|e| {
                    eprintln!("{}", e);
                    process::exit(2);
                });
            }
            "--max-fuel" => {
                i += 1;
                let v = raw_args.get(i).unwrap_or_else(|| {
                    eprintln!("--max-fuel requires an integer");
                    process::exit(2);
                });
                limits.max_fuel_per_channel = Some(v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --max-fuel: {}", v);
                    process::exit(2);
                }));
            }
            "--max-scratch" => {
                i += 1;
                let v = raw_args.get(i).unwrap_or_else(|| {
                    eprintln!("--max-scratch requires an integer word count");
                    process::exit(2);
                });
                limits.max_scratch_words = v.parse().unwrap_or_else(|_| {
                    eprintln!("invalid --max-scratch: {}", v);
                    process::exit(2);
                });
            }
            "--v1" => force_v1 = true,
            "--no-zstd" => no_zstd = true,
            "--disasm" => show_disasm = true,
            _ => args.push(raw_args[i].clone()),
        }
        i += 1;
    }

    match args.get(1).map(|s| s.as_str()) {
        Some("selftest") => {
            let out = if args.get(2).map(|s| s.as_str()) == Some("--out") {
                args.get(3).map(|s| s.as_str())
            } else {
                None
            };
            cmd_selftest(out);
        }
        Some("worker") => cmd_worker(),
        Some("inspect") if args.len() == 3 => cmd_inspect(&args[2], limits, show_disasm),
        Some("decompress") if args.len() == 4 => {
            cmd_decompress(&args[2], &args[3], base_path.as_deref(), limits)
        }
        Some("pack-bbans") if args.len() == 12 => {
            let ew: u8 = args[4].parse().unwrap_or(4);
            let np: usize = args[5].parse().unwrap_or(16);
            let be: usize = args[6].parse().unwrap_or(128);
            let prs: u32 = args[7].parse().unwrap_or(256);
            let pos: u32 = args[8].parse().unwrap_or(8);
            let ssh: u8 = args[9].parse().unwrap_or(0);
            cmd_pack_bbans(
                &args[2], &args[3], ew, np, be, prs, pos, ssh, &args[10], &args[11], tier_arg,
                scratch_arg, no_bitback, limits,
            );
        }
        Some("query") if args.len() >= 5 => {
            let ch: usize = args[3].parse().unwrap_or(0);
            let ks: u32 = args[4].parse().unwrap_or(5000);
            let ma: usize = args.get(5).and_then(|s| s.parse().ok()).unwrap_or(64);
            cmd_query(&args[2], ch, ks, ma, limits);
        }
        Some("point") if args.len() == 5 => {
            let ch: usize = args[3].parse().unwrap_or(0);
            let idx: usize = args[4].parse().unwrap_or(0);
            cmd_point(&args[2], ch, idx, limits);
        }
        Some("progressive") if args.len() == 5 => {
            let pct: u8 = args[3].parse().unwrap_or(0);
            cmd_progressive(&args[2], pct, &args[4], limits);
        }
        Some("pack") if args.len() == 5 => {
            cmd_pack(&args[2], &args[3], &args[4], limits, force_v1, no_zstd)
        }
        Some("eval-channel") if args.len() >= 5 => {
            let width: u8 = args[3].parse().unwrap_or_else(|_| {
                eprintln!("Invalid elem_width");
                process::exit(2);
            });
            let prior = args[5..].to_vec();
            cmd_eval_channel(&args[2], width, &args[4], &prior, !force_v1, !no_zstd);
        }
        Some("predict") if args.len() >= 5 => {
            let target_bytes: usize = args[2].parse().unwrap_or_else(|_| {
                eprintln!("Invalid target_bytes");
                process::exit(2);
            });
            let prior = args[5..].to_vec();
            cmd_predict(target_bytes, &args[3], &args[4], &prior);
        }
        Some("fuzz") => {
            let iters: usize = args.get(2).and_then(|s| s.parse().ok()).unwrap_or(100_000);
            let out = if args.get(3).map(|s| s.as_str()) == Some("--out") {
                args.get(4).map(|s| s.as_str())
            } else {
                None
            };
            cmd_fuzz(iters, out);
        }
        Some("slice") if args.len() == 7 => {
            let sr: usize = args[3].parse().unwrap_or(0);
            let rc: usize = args[4].parse().unwrap_or(0);
            cmd_slice(&args[2], sr, rc, &args[5], &args[6], limits);
        }
        Some("bench-kolvec") => {
            let save_dir = if args.get(2).map(|s| s.as_str()) == Some("--save-dir") {
                args.get(3).map(|s| s.as_str())
            } else {
                None
            };
            cmd_bench_kolvec(save_dir);
        }
        _ => {
            eprintln!("Usage:");
            eprintln!("  kol-cli selftest [--out <path.json>]");
            eprintln!("  kol-cli fuzz [iters=100000] [--out <path.json>]");
            eprintln!("  kol-cli worker");
            eprintln!("  kol-cli inspect [--disasm] [--max-output 1G] <archive.kol>");
            eprintln!("  kol-cli decompress [--max-output 1G] [--max-mem 2G] <archive.kol> <output.bin>");
            eprintln!("  kol-cli pack [--v1] [--no-zstd] [--max-output 1G] <input.bin> <output.kol> <plan.kplan>");
            eprintln!("  kol-cli eval-channel [--v1] [--no-zstd] <channel.bin> <elem_width> <hex|@file> [prior...]");
            eprintln!("  kol-cli predict <target_bytes> <hex|@file> <out_pred.bin> [prior...]");
            process::exit(2);
        }
    }
}
