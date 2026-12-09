//! Zero-AI `.kol` v1 decompressor CLI & Phase 0 (`EXP-000`) verification suite.

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::panic;
use std::path::Path;
use std::process;
use std::time::Instant;

use kol_core::archive::{
    decompress, encode_raw_fallback, encode_with_recipes, ArchiveError, ArchiveMode, ChannelSpec,
    DecompressLimits, LiftMode, HEADER_SIZE,
};
use kol_core::residual::encode_best_residual;
use kol_core::vm::{execute_vm, Opcode, ProgramBuilder, VmError, VmLimits, FX_ONE};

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
        mode: match enc_summary.mode {
            ArchiveMode::RawFallback => "RAW_FALLBACK",
            ArchiveMode::ProgramResidual => "PROGRAM_RESIDUAL",
        },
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

fn cmd_inspect(path: &str) {
    let bytes = fs::read(path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", path, e);
        process::exit(1);
    });
    match decompress(&bytes, DecompressLimits::default()) {
        Ok((_, summary)) => {
            println!("File: {}", path);
            println!("Format Version: v{}", summary.version);
            println!("Mode: {:?} | Lift: {:?} | Channels: {}", summary.mode, summary.lift, summary.num_channels);
            println!("Original: {} B -> Archive: {} B ({:.2}x)", summary.original_size, summary.archive_size, summary.original_size as f64 / summary.archive_size as f64);
            println!("Breakdown: Header={} B, Program={} B, Residual={} B", HEADER_SIZE, summary.total_prog_bytes, summary.total_residual_bytes);
            println!("SHA-256 Verified: {} (BIT-EXACT OK)", hex_digest(&summary.sha256));
        }
        Err(e) => {
            eprintln!("DECOMPRESS / VERIFY FAILED: {:?}", e);
            process::exit(1);
        }
    }
}

fn cmd_decompress(in_path: &str, out_path: &str) {
    let bytes = fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", in_path, e);
        process::exit(1);
    });
    match decompress(&bytes, DecompressLimits::default()) {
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

fn cmd_predict(target_bytes: usize, hex_code: &str, out_path: &str, prior_paths: &[String]) {
    let bytecode = decode_hex(hex_code).unwrap_or_else(|e| {
        eprintln!("Invalid hex bytecode: {}", e);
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
    match execute_vm(&bytecode, target_bytes, &prior, limits) {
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

fn cmd_eval_channel(
    ch_path: &str,
    elem_width: u8,
    hex_code: &str,
    prior_paths: &[String],
) {
    let target = fs::read(ch_path).unwrap_or_else(|e| {
        eprintln!("Failed to read channel {}: {}", ch_path, e);
        process::exit(1);
    });
    let bytecode = decode_hex(hex_code).unwrap_or_else(|e| {
        eprintln!("Invalid hex bytecode: {}", e);
        process::exit(1);
    });
    let mut prior = Vec::with_capacity(prior_paths.len());
    for p in prior_paths {
        prior.push(fs::read(p).unwrap_or_else(|e| {
            eprintln!("Failed to read prior channel {}: {}", p, e);
            process::exit(1);
        }));
    }

    let vm_limits = VmLimits::default_for_output(target.len());
    match execute_vm(&bytecode, target.len(), &prior, vm_limits) {
        Ok(outcome) => match encode_best_residual(&target, &outcome.output, elem_width) {
            Ok((codec, res_payload)) => {
                let mut exact_matches = 0usize;
                let w = elem_width as usize;
                let count = target.len() / w;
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
                println!(
                    "{{\"ok\":true,\"prog_bytes\":{},\"residual_bytes\":{},\"total_bytes\":{},\"codec\":\"{}\",\"fuel_used\":{},\"exact_match_pct\":{:.2}}}",
                    bytecode.len(),
                    res_payload.len(),
                    bytecode.len() + res_payload.len(),
                    codec.name(),
                    outcome.fuel_used,
                    exact_pct
                );
            }
            Err(e) => {
                println!("{{\"ok\":false,\"error\":\"Residual({:?})\"}}", e);
            }
        },
        Err(e) => {
            println!("{{\"ok\":false,\"error\":\"Vm({:?})\"}}", e);
        }
    }
}

/// Pack `<in.bin>` into `<out.kol>` using a `.kplan` text spec:
///   Line 1: `lift=none` or `lift=stride`
///   Lines 2+: `ch <elem_width> <hex_bytecode>`
/// Verifies round-trip SHA-256 bit-exactness and prints JSON stats.
fn cmd_pack(in_path: &str, out_path: &str, plan_path: &str) {
    let raw = fs::read(in_path).unwrap_or_else(|e| {
        eprintln!("Failed to read {}: {}", in_path, e);
        process::exit(1);
    });
    let plan_text = fs::read_to_string(plan_path).unwrap_or_else(|e| {
        eprintln!("Failed to read plan {}: {}", plan_path, e);
        process::exit(1);
    });

    let mut lift = LiftMode::None;
    let mut specs = Vec::new();
    for line in plan_text.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        if let Some(val) = line.strip_prefix("lift=") {
            lift = match val.trim() {
                "none" => LiftMode::None,
                "stride" => LiftMode::FixedStride,
                "csv" => LiftMode::CsvSchema,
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
            specs.push(ChannelSpec {
                elem_width: width,
                bytecode,
            });
        }
    }

    let limits = DecompressLimits::default();
    let (archive, summary) = if specs.is_empty() {
        let fb = encode_raw_fallback(&raw);
        let digest = kol_core::archive::sha256_bytes(&raw);
        let s = kol_core::archive::ArchiveSummary {
            version: kol_core::archive::FORMAT_VERSION,
            mode: ArchiveMode::RawFallback,
            lift: LiftMode::None,
            num_channels: 1,
            original_size: raw.len() as u64,
            archive_size: fb.len(),
            sha256: digest,
            total_prog_bytes: 0,
            total_residual_bytes: raw.len(),
            channels: Vec::new(),
        };
        (fb, s)
    } else {
        encode_with_recipes(&raw, lift, &specs, limits).unwrap_or_else(|e| {
            eprintln!("Pack failed: {:?}", e);
            process::exit(1);
        })
    };

    // Mandatory round-trip bit-exact verification + zero-AI decode timing!
    let (decoded, _) = decompress(&archive, limits).unwrap_or_else(|e| {
        eprintln!("Round-trip verification failed: {:?}", e);
        process::exit(1);
    });
    if decoded != raw {
        eprintln!("CRITICAL: Bit-exact mismatch after decompress!");
        process::exit(1);
    }

    let iters = 10u32;
    let t0 = Instant::now();
    for _ in 0..iters {
        let (d, _) = decompress(&archive, limits).unwrap();
        std::hint::black_box(d);
    }
    let dec_s = t0.elapsed().as_secs_f64() / (iters as f64);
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
        "RAW_PASSTHROUGH".to_string()
    } else {
        summary
            .channels
            .iter()
            .map(|c| c.residual_codec.name())
            .collect::<Vec<_>>()
            .join("+")
    };
    let mode_str = match summary.mode {
        ArchiveMode::RawFallback => "RAW_FALLBACK",
        ArchiveMode::ProgramResidual => "PROGRAM_RESIDUAL",
    };

    println!(
        "{{\"ok\":true,\"raw_bytes\":{},\"archive_bytes\":{},\"header_bytes\":{},\"prog_bytes\":{},\"residual_bytes\":{},\"mode\":\"{}\",\"num_channels\":{},\"codecs\":\"{}\",\"decompress_ms\":{:.4},\"decompress_mb_s\":{:.2},\"sha256\":\"{}\",\"sha256_verified\":true}}",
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

    // Seed corpus of valid `.kol` archives covering ProgramResidual, FixedStride, CsvSchema, RawFallback
    let mut seeds: Vec<(Vec<u8>, Vec<u8>)> = Vec::new();
    {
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

        let csv_raw = b"ts,v\n100,5\n110,12\n120,19\n130,26\n".to_vec();
        let (arc2, _) = encode_with_recipes(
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
        seeds.push((csv_raw, arc2));

        let raw3 = b"raw-fallback-seed-payload-0123456789".to_vec();
        let arc3 = encode_raw_fallback(&raw3);
        seeds.push((raw3, arc3));
    }

    let mut panics = 0usize;
    let mut silent_bypasses = 0usize;
    let mut archive_errors: BTreeMap<String, usize> = BTreeMap::new();
    let mut vm_outcomes: BTreeMap<String, usize> = BTreeMap::new();

    let fuzz_limits = DecompressLimits {
        max_output_bytes: 256 * 1024, // 256 KB strict cap during fuzzing
        max_fuel_per_channel: Some(4_000),
        max_scratch_words: 128,
    };

    let t0 = Instant::now();

    // Part 1: Mutated & Forged `.kol` Archive Fuzzing
    for _ in 0..half {
        let (orig_raw, seed_arc) = &seeds[rng.next_usize(seeds.len())];
        let mut mutated = seed_arc.clone();
        let strategy = rng.next_usize(6);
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
                if &decoded != orig_raw && mutated != *seed_arc {
                    // Only valid if mutated happened to be a valid independent archive matching its own SHA-256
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
                    ArchiveError::InvalidChannelCount(_) => "InvalidChannelCount",
                    ArchiveError::OutputLimitExceeded { .. } => "OutputLimitExceeded",
                    ArchiveError::TruncatedPayload => "TruncatedPayload",
                    ArchiveError::TrailingBytes => "TrailingBytes",
                    ArchiveError::SizeMismatch => "SizeMismatch",
                    ArchiveError::Vm(_) => "VmTrap",
                    ArchiveError::Residual(_) => "ResidualError",
                    ArchiveError::ChecksumMismatch => "ChecksumMismatch",
                };
                *archive_errors.entry(tag.to_string()).or_insert(0) += 1;
            }
        }
    }

    // Part 2: Pure Random Adversarial KolVM Bytecode Fuzzing
    let vm_lim = VmLimits {
        max_fuel: 2_000,
        max_scratch_words: 64,
    };
    for _ in 0..(total_iters - half) {
        let len = 1 + rng.next_usize(96);
        let mut code = Vec::with_capacity(len);
        // Bias 50% toward valid opcode range 0x00..=0x1E to exercise deep VM branches & loops!
        let biased = (rng.next_u64() & 1) == 0;
        for _ in 0..len {
            let b = (rng.next_u64() & 0xFF) as u8;
            code.push(if biased { b % 0x20 } else { b });
        }
        let res = panic::catch_unwind(|| execute_vm(&code, 256, &[], vm_lim));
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
        "Panics: {} | Silent Checksum Bypasses: {} | Verdict: {}",
        panics,
        silent_bypasses,
        if panics == 0 && silent_bypasses == 0 { "PASS (100% SAFE)" } else { "FAIL" }
    );
    println!("Archive Fuzz Traps: {:?}", archive_errors);
    println!("Raw VM Bytecode Traps: {:?}", vm_outcomes);

    if let Some(path) = out_json {
        let mut json = String::new();
        json.push_str("{\n");
        json.push_str("  \"experiment_id\": \"EXP-005\",\n");
        json.push_str("  \"seed\": \"0x20261209CAFEBABE\",\n");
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

fn main() {
    let args: Vec<String> = env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("selftest") => {
            let out = if args.get(2).map(|s| s.as_str()) == Some("--out") {
                args.get(3).map(|s| s.as_str())
            } else {
                None
            };
            cmd_selftest(out);
        }
        Some("inspect") if args.len() == 3 => cmd_inspect(&args[2]),
        Some("decompress") if args.len() == 4 => cmd_decompress(&args[2], &args[3]),
        Some("pack") if args.len() == 5 => cmd_pack(&args[2], &args[3], &args[4]),
        Some("eval-channel") if args.len() >= 5 => {
            let width: u8 = args[3].parse().unwrap_or_else(|_| {
                eprintln!("Invalid elem_width");
                process::exit(2);
            });
            let prior = args[5..].to_vec();
            cmd_eval_channel(&args[2], width, &args[4], &prior);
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
        _ => {
            eprintln!("Usage:");
            eprintln!("  kol-cli selftest [--out <path.json>]");
            eprintln!("  kol-cli fuzz [iters=100000] [--out <path.json>]");
            eprintln!("  kol-cli inspect <archive.kol>");
            eprintln!("  kol-cli decompress <archive.kol> <output.bin>");
            eprintln!("  kol-cli pack <input.bin> <output.kol> <plan.kplan>");
            eprintln!("  kol-cli eval-channel <channel.bin> <elem_width> <hex_bytecode> [prior_ch0.bin ...]");
            eprintln!("  kol-cli predict <target_bytes> <hex_bytecode> <out_pred.bin> [prior_ch0.bin ...]");
            process::exit(2);
        }
    }
}
