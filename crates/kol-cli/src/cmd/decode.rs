//! Archive inspection, decompression, `$O(1)` checkpointed slicing, and `KolVec` benchmarking.

use std::fs;
use std::path::Path;
use std::process;
use std::time::Instant;

use kol_core::archive::{
    decompress, decompress_channels_slice, decompress_conditional_delta, decompress_no_sha256,
    disassemble_archive_channels, encode_with_lift_config_v3, ChannelSpec, DecompressLimits,
    EncodeOptions, LiftConfig, HEADER_SIZE,
};
use kol_core::kolvec::VecOpcode;
use kol_core::varint::{encode_i32, encode_i64};

use super::hex_digest;

pub(crate) fn cmd_inspect(path: &str, limits: DecompressLimits, show_disasm: bool) {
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

pub(crate) fn cmd_decompress(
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

/// $O(1)$ Checkpointed Random-Access Row-Slice + Column-Projection CLI (Track 3B Arrow/DuckDB bridge).
pub(crate) fn cmd_slice(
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
pub(crate) fn cmd_bench_kolvec(save_dir: Option<&str>) {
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
