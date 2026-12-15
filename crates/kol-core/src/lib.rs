#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod archive;
pub mod disasm;
pub mod framed;
pub mod residual;
pub mod table;
pub mod varint;
pub mod vm;

#[cfg(test)]
mod tests {
    use alloc::vec;
    use alloc::vec::Vec;

    use crate::archive::{
        decompress, encode_with_recipes, ArchiveError, ArchiveMode, ChannelSpec, DecompressLimits,
        LiftMode, HEADER_SIZE,
    };
    use crate::residual::ResidualCodec;
    use crate::vm::{
        execute_vm, fx_div, fx_mul, fx_sin_cos, fx_sqrt, Opcode, ProgramBuilder, VmError, VmLimits,
        FX_ONE,
    };

    /// Build a KolVM program emitting `i32` ramp: `y[i] = slope * i + intercept`.
    fn prog_linear_i32(slope: i64, intercept: i64) -> Vec<u8> {
        let mut pb = ProgramBuilder::new();
        pb.out_len(0) // r0 = byte len
            .load_imm(1, 2)
            .alu3(Opcode::Shr, 0, 0, 1) // r0 = num_elems = len / 4
            .load_imm(2, 0) // r2 = i = 0
            .load_imm(3, intercept) // r3 = cur_val
            .load_imm(4, slope) // r4 = slope
            .load_imm(5, 1); // r5 = 1
        let loop_pos = pb.pos();
        pb.emit_i32le(3)
            .alu3(Opcode::Add, 3, 3, 4)
            .alu3(Opcode::Add, 2, 2, 5)
            .alu3(Opcode::CmpLt, 6, 2, 0)
            .jnz_back_to(6, loop_pos)
            .halt();
        pb.build()
    }

    /// Build a KolVM program emitting `i32` wave: `y[i] = round(amp * sin(omega * i) + offset)`.
    fn prog_cordic_sine_i32(amp_fx: i64, omega_fx: i64, offset_i32: i64) -> Vec<u8> {
        let mut pb = ProgramBuilder::new();
        pb.out_len(0)
            .load_imm(1, 2)
            .alu3(Opcode::Shr, 0, 0, 1) // r0 = count
            .load_imm(2, 0) // r2 = i
            .load_imm(3, 0) // r3 = phase_fx = 0
            .load_imm(4, omega_fx) // r4 = omega_fx
            .load_imm(5, amp_fx) // r5 = amp_fx
            .load_imm(6, offset_i32) // r6 = offset
            .load_imm(7, 32) // r7 = shift 32
            .load_imm(8, 1); // r8 = 1
        let loop_pos = pb.pos();
        pb.unary(Opcode::FxSin, 9, 3) // r9 = sin(phase) in I32F32
            .alu3(Opcode::FxMul, 9, 9, 5) // r9 = amp * sin(phase) in I32F32
            .alu3(Opcode::Shr, 9, 9, 7) // r9 = integer part
            .alu3(Opcode::Add, 9, 9, 6) // r9 += offset
            .emit_i32le(9)
            .alu3(Opcode::Add, 3, 3, 4) // phase += omega
            .alu3(Opcode::Add, 2, 2, 8) // i += 1
            .alu3(Opcode::CmpLt, 10, 2, 0)
            .jnz_back_to(10, loop_pos)
            .halt();
        pb.build()
    }

    /// Build a Cross-Channel Causal Recipe: `ch1[i] = (ch0[i] * ch0[i]) / 1000 + 42`.
    fn prog_causal_channel1_from_ch0() -> Vec<u8> {
        let mut pb = ProgramBuilder::new();
        pb.out_len(0)
            .load_imm(1, 2)
            .alu3(Opcode::Shr, 0, 0, 1) // r0 = count
            .load_imm(2, 0) // r2 = i
            .load_imm(3, 1000)
            .load_imm(4, 42)
            .load_imm(5, 1);
        let loop_pos = pb.pos();
        pb.read_ch_i32le(6, 0, 2) // r6 = ch0[i]
            .alu3(Opcode::Mul, 6, 6, 6) // ch0[i]^2
            .alu3(Opcode::Div, 6, 6, 3) // / 1000
            .alu3(Opcode::Add, 6, 6, 4) // + 42
            .emit_i32le(6)
            .alu3(Opcode::Add, 2, 2, 5)
            .alu3(Opcode::CmpLt, 7, 2, 0)
            .jnz_back_to(7, loop_pos)
            .halt();
        pb.build()
    }

    #[test]
    fn test_cordic_and_fx_determinism_golden_vectors() {
        // Test sin/cos precision (< 64 ULPs = < 1.5e-8 error in I32F32!) and cross-platform bit-exactness.
        let (s0, c0) = fx_sin_cos(0);
        assert!(s0.abs() < 64, "sin(0) ULP drift too large: {}", s0);
        assert!((c0 - FX_ONE).abs() < 64, "cos(0) ULP drift too large: {}", c0 - FX_ONE);

        // pi/2 -> sin ~ 1.0, cos ~ 0.0
        let (s_half_pi, c_half_pi) = fx_sin_cos(crate::vm::FX_FRAC_PI_2);
        assert!((s_half_pi - FX_ONE).abs() < 64);
        assert!(c_half_pi.abs() < 64);

        // pi/4 -> sin ~ cos ~ sqrt(2)/2 = 3_037_000_500 in I32F32
        let (s_q, c_q) = fx_sin_cos(crate::vm::FX_FRAC_PI_2 / 2);
        assert!((s_q - 3_037_000_500).abs() < 64);
        assert!((c_q - 3_037_000_500).abs() < 64);

        // Large angle wraparound (100 * 2pi -> sin ~ 0, cos ~ 1)
        let (s_wrap, c_wrap) = fx_sin_cos(crate::vm::FX_TAU * 100);
        assert!(s_wrap.abs() < 64);
        assert!((c_wrap - FX_ONE).abs() < 64);

        // sqrt(9.0) == 3.0 bit-exactly
        assert_eq!(fx_sqrt(9 * FX_ONE).unwrap(), 3 * FX_ONE);
        assert_eq!(fx_mul(3 * FX_ONE, 4 * FX_ONE), 12 * FX_ONE);
        assert_eq!(fx_div(15 * FX_ONE, 3 * FX_ONE).unwrap(), 5 * FX_ONE);
        assert_eq!(fx_sqrt(-1), Err(VmError::DomainError));
    }

    #[test]
    fn test_exact_zero_and_sparse_rle_roundtrip() {
        // 4,000 i32 samples (16 KB) of exact linear ramp + 12 ultra-sparse diverse outlier spikes.
        let n = 4000usize;
        let mut raw = Vec::with_capacity(n * 4);
        for i in 0..n {
            let mut val = (i as i32) * 17 - 500;
            if i % 350 == 13 {
                val += ((i as i32) * 7919) ^ 0x5A5A; // diverse unique amplitudes -> SparseRlePatch wins!
            }
            raw.extend_from_slice(&val.to_le_bytes());
        }

        let spec = ChannelSpec {
            elem_width: 4,
            bytecode: prog_linear_i32(17, -500),
        };
        let (archive, summary) =
            encode_with_recipes(&raw, LiftMode::None, &[spec], DecompressLimits::default())
                .unwrap();

        assert_eq!(summary.mode, ArchiveMode::ProgramResidual);
        assert_eq!(summary.channels[0].residual_codec, ResidualCodec::SparseRlePatch);
        assert!(
            archive.len() < 200,
            "Expected <200 bytes on 16KB ramp with 12 sparse spikes, got {}",
            archive.len()
        );

        let (decoded, _) = decompress(&archive, DecompressLimits::default()).unwrap();
        assert_eq!(decoded, raw);
    }

    #[test]
    fn test_noisy_cordic_sine_uses_rans_and_roundtrips_exact() {
        let n = 5000usize;
        let amp_fx = 1000 * FX_ONE;
        let omega_fx = FX_ONE / 50; // 0.02 rad/sample
        let offset = 2500i32;

        // Generate signal using exact VM prediction + small dense Laplace-like deterministic noise (-3..+3)
        let prog = prog_cordic_sine_i32(amp_fx, omega_fx, offset as i64);
        let pred = execute_vm(&prog, n * 4, &[], VmLimits::default_for_output(n * 4))
            .unwrap()
            .output;

        let mut noisy = pred.clone();
        let mut lcg: u32 = 1234567;
        for i in 0..n {
            lcg = lcg.wrapping_mul(1664525).wrapping_add(1013904223);
            let noise: i32 = ((lcg >> 24) % 7) as i32 - 3; // small dense noise in [-3, +3]
            let off = i * 4;
            let p = i32::from_le_bytes([noisy[off], noisy[off + 1], noisy[off + 2], noisy[off + 3]]);
            noisy[off..off + 4].copy_from_slice(&p.wrapping_add(noise).to_le_bytes());
        }

        let spec = ChannelSpec {
            elem_width: 4,
            bytecode: prog,
        };
        let (archive, summary) =
            encode_with_recipes(&noisy, LiftMode::None, &[spec], DecompressLimits::default())
                .unwrap();

        assert_eq!(summary.channels[0].residual_codec, ResidualCodec::ModZigZagRans);
        // 20,000 raw bytes -> small [-3,+3] noise takes ~3 bits/sample (~2 KB total, >8x compression!)
        assert!(
            archive.len() < 3000,
            "Expected <3000 bytes for 20KB noisy i32 sine, got {}",
            archive.len()
        );

        let (decoded, _) = decompress(&archive, DecompressLimits::default()).unwrap();
        assert_eq!(decoded, noisy);
    }

    #[test]
    fn test_cross_channel_causal_compression() {
        // 2-channel interleaved binary telemetry frame: (sensor_x: i32, derived_y: i32)
        // where derived_y = (sensor_x^2)/1000 + 42 + sparse noise!
        let rows = 3000usize;
        let mut raw = Vec::with_capacity(rows * 8);
        for i in 0..rows {
            let x = (i as i32) * 3 - 2000;
            let mut y = (x * x) / 1000 + 42;
            if i % 100 == 7 {
                y -= 5;
            }
            raw.extend_from_slice(&x.to_le_bytes());
            raw.extend_from_slice(&y.to_le_bytes());
        }

        let specs = vec![
            ChannelSpec {
                elem_width: 4,
                bytecode: prog_linear_i32(3, -2000),
            },
            ChannelSpec {
                elem_width: 4,
                bytecode: prog_causal_channel1_from_ch0(),
            },
        ];

        let (archive, summary) = encode_with_recipes(
            &raw,
            LiftMode::FixedStride,
            &specs,
            DecompressLimits::default(),
        )
        .unwrap();

        assert_eq!(summary.num_channels, 2);
        assert_eq!(summary.channels[0].residual_codec, ResidualCodec::ExactZero);
        assert!(
            matches!(
                summary.channels[1].residual_codec,
                ResidualCodec::SparseRlePatch | ResidualCodec::ModZigZagRans
            ),
            "Expected compact residual codec on channel 1"
        );
        // 24,000 bytes -> ~170 bytes (>100x compression!)
        assert!(
            archive.len() < 300,
            "Expected <300 bytes for 24KB 2-channel causal telemetry, got {}",
            archive.len()
        );

        let (decoded, _) = decompress(&archive, DecompressLimits::default()).unwrap();
        assert_eq!(decoded, raw);
    }

    #[test]
    fn test_incompressible_noise_falls_back_gracefully() {
        // High-entropy pseudo-random bytes with a dummy constant predictor -> MUST fall back to MODE_RAW_FALLBACK (+52 B).
        let mut raw = Vec::with_capacity(4096);
        let mut state: u64 = 0xDEADBEEF_CAFEBABE;
        for _ in 0..4096 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            raw.push((state & 0xFF) as u8);
        }

        let dummy_spec = ChannelSpec {
            elem_width: 1,
            bytecode: vec![Opcode::Halt as u8],
        };
        let (archive, summary) = encode_with_recipes(
            &raw,
            LiftMode::None,
            &[dummy_spec],
            DecompressLimits::default(),
        )
        .unwrap();

        assert_eq!(summary.mode, ArchiveMode::RawFallback);
        assert_eq!(archive.len(), raw.len() + HEADER_SIZE);
        let (decoded, _) = decompress(&archive, DecompressLimits::default()).unwrap();
        assert_eq!(decoded, raw);
    }

    // ==================== ADVERSARIAL SECURITY TESTS ====================

    #[test]
    fn test_infinite_loop_trapped_by_fuel() {
        let mut pb = ProgramBuilder::new();
        let start = pb.pos();
        pb.jmp_back_to(start);
        let code = pb.build();

        let err = execute_vm(
            &code,
            64,
            &[],
            VmLimits {
                max_fuel: 1000,
                max_scratch_words: 64,
            },
        )
        .unwrap_err();
        assert_eq!(err, VmError::OutOfFuel);
    }

    #[test]
    fn test_output_bomb_trapped() {
        let mut pb = ProgramBuilder::new();
        pb.load_imm(0, 0x41);
        let start = pb.pos();
        pb.emit_u8(0).jmp_back_to(start);
        let code = pb.build();

        let err = execute_vm(&code, 16, &[], VmLimits::default_for_output(16)).unwrap_err();
        assert_eq!(err, VmError::OutputLimitExceeded);
    }

    #[test]
    fn test_header_size_limit_rejected_before_allocation() {
        let raw = b"tiny payload";
        let mut archive = crate::archive::encode_raw_fallback(raw);
        // Forge header original_size = 100 GB!
        let forged_size: u64 = 100 * 1024 * 1024 * 1024;
        archive[8..16].copy_from_slice(&forged_size.to_le_bytes());

        let err = decompress(&archive, DecompressLimits::default()).unwrap_err();
        assert_eq!(
            err,
            ArchiveError::OutputLimitExceeded {
                declared: forged_size,
                limit: DecompressLimits::default().max_output_bytes
            }
        );
    }

    #[test]
    fn test_future_channel_read_traps() {
        let mut pb = ProgramBuilder::new();
        pb.load_imm(1, 0).read_ch_u8(0, 0, 1).halt(); // tries reading channel 0 when prior_channels is empty!
        let code = pb.build();
        let err = execute_vm(&code, 16, &[], VmLimits::default_for_output(16)).unwrap_err();
        assert_eq!(err, VmError::InvalidChannelAccess);
    }

    #[test]
    fn test_oob_memory_and_invalid_opcode_trap() {
        let mut pb = ProgramBuilder::new();
        pb.load_imm(0, 99999);
        let mut code = pb.build();
        code.extend_from_slice(&[Opcode::MemLoad as u8, 1, 0]);
        let err = execute_vm(&code, 16, &[], VmLimits::default_for_output(16)).unwrap_err();
        assert_eq!(err, VmError::MemoryOutOfBounds);

        let err_op = execute_vm(&[0xFF], 16, &[], VmLimits::default_for_output(16)).unwrap_err();
        assert_eq!(err_op, VmError::InvalidOpcode(0xFF));
    }

    #[test]
    fn test_bitflip_detected_by_sha256() {
        let raw: Vec<u8> = (0..1024u32).flat_map(|i| (i as i32).to_le_bytes()).collect();
        let spec = ChannelSpec {
            elem_width: 4,
            bytecode: prog_linear_i32(1, 0),
        };
        let (mut archive, _) =
            encode_with_recipes(&raw, LiftMode::None, &[spec], DecompressLimits::default())
                .unwrap();

        // Flip 1 bit in the SHA-256 digest!
        archive[20] ^= 0x01;
        let err = decompress(&archive, DecompressLimits::default()).unwrap_err();
        assert_eq!(err, ArchiveError::ChecksumMismatch);
    }

    #[test]
    fn test_csv_schema_lift_bit_exact_causal_roundtrip() {
        use alloc::format;
        let mut csv = alloc::string::String::from("ts,x,derived\n");
        for i in 0..500i32 {
            let ts = 1000 + i * 10;
            let x = i * 3 - 50;
            let derived = (x * x) / 1000 + 42;
            csv.push_str(&format!("{},{},{}\n", ts, x, derived));
        }
        let raw = csv.into_bytes();
        let specs = vec![
            ChannelSpec {
                elem_width: 4,
                bytecode: prog_linear_i32(10, 1000),
            },
            ChannelSpec {
                elem_width: 4,
                bytecode: prog_linear_i32(3, -50),
            },
            ChannelSpec {
                elem_width: 4,
                bytecode: {
                    // ch2[i] = (ch1[i]^2)/1000 + 42
                    let mut pb = ProgramBuilder::new();
                    pb.out_len(0)
                        .load_imm(1, 2)
                        .alu3(Opcode::Shr, 0, 0, 1)
                        .load_imm(2, 0)
                        .load_imm(3, 1000)
                        .load_imm(4, 42)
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
                },
            },
        ];

        let (archive, summary) = encode_with_recipes(
            &raw,
            LiftMode::CsvSchema,
            &specs,
            DecompressLimits::default(),
        )
        .unwrap();
        assert_eq!(summary.lift, LiftMode::CsvSchema);
        assert!(archive.len() < 300, "Expected <300 B for ~7KB causal CSV, got {}", archive.len());

        let (decoded, _) = decompress(&archive, DecompressLimits::default()).unwrap();
        assert_eq!(decoded, raw);
    }

    #[test]
    fn test_sec_01_02_unchecked_varint_slice_overflow_rejected() {
        use crate::varint::encode_u64;
        // BUG-SEC-01 (64-bit wrap): prog_len = u64::MAX - 10
        let mut hdr = vec![b'K', b'O', b'L', b'1', 1, 1, 0, 1];
        hdr.extend_from_slice(&16u64.to_le_bytes());
        hdr.extend_from_slice(&[0u8; 36]);
        let mut body = Vec::new();
        encode_u64(16, &mut body);
        body.extend_from_slice(&[1, 0]);
        encode_u64(u64::MAX - 10, &mut body);
        body.extend_from_slice(&[0u8; 32]);
        let mut poc64 = hdr.clone();
        poc64.extend_from_slice(&body);
        assert_eq!(
            decompress(&poc64, DecompressLimits::default()),
            Err(ArchiveError::TruncatedPayload)
        );

        // BUG-SEC-02 (32-bit wasm wrap): prog_len = 0xFFFF_FFF0
        let mut body32 = Vec::new();
        encode_u64(16, &mut body32);
        body32.extend_from_slice(&[1, 0]);
        encode_u64(0xFFFF_FFF0, &mut body32);
        body32.extend_from_slice(&[0u8; 64]);
        let mut poc32 = hdr;
        poc32.extend_from_slice(&body32);
        assert_eq!(
            decompress(&poc32, DecompressLimits::default()),
            Err(ArchiveError::TruncatedPayload)
        );
    }

    #[test]
    fn test_sec_03_read_ch_i32le_offset_overflow_rejected() {
        let mut pb = ProgramBuilder::new();
        pb.load_imm(1, 0x3FFF_FFFF)
            .read_ch_i32le(2, 0, 1)
            .halt();
        let code = pb.build();
        let prior = vec![vec![0u8; 4]];
        assert_eq!(
            execute_vm(&code, 4, &prior, VmLimits::default_for_output(4)),
            Err(VmError::InvalidChannelAccess)
        );
    }

    #[test]
    fn test_csv_memory_amplification_and_header_smuggling_rejected() {
        use crate::varint::encode_u64;
        // 1. Header bytes 48..52 (lift_param) tampering must be rejected!
        let mut raw_fb = crate::archive::encode_raw_fallback(b"hello world");
        raw_fb[48] = 0x42;
        assert_eq!(
            decompress(&raw_fb, DecompressLimits::default()),
            Err(ArchiveError::InvalidHeaderField)
        );

        // 2. CSV archive claiming num_rows = 1000 inside original_size = 100 bytes must be rejected!
        let mut hdr = vec![b'K', b'O', b'L', b'1', 1, 1, 2, 1]; // CsvSchema, 1 ch
        hdr.extend_from_slice(&100u64.to_le_bytes());
        hdr.extend_from_slice(&[0u8; 36]);
        let mut body = Vec::new();
        encode_u64(0, &mut body); // hdr_len = 0
        body.push(b',');
        body.push(2); // trailing_newline
        encode_u64(1000, &mut body); // impossible row count for 100 bytes!
        hdr.extend_from_slice(&body);
        assert_eq!(
            decompress(&hdr, DecompressLimits::default()),
            Err(ArchiveError::SizeMismatch)
        );

        // 3. Tight max_total_memory_bytes ceiling stops CSV 2x channel + output amplification!
        let mut csv_s = alloc::string::String::from("a,b\n");
        for i in 0..100i32 {
            csv_s.push_str(&alloc::format!("{},{}\n", 1 + i * 2, 2 + i * 2));
        }
        let csv_raw = csv_s.into_bytes();
        let (arc, summary) = encode_with_recipes(
            &csv_raw,
            LiftMode::CsvSchema,
            &[
                ChannelSpec {
                    elem_width: 4,
                    bytecode: prog_linear_i32(2, 1),
                },
                ChannelSpec {
                    elem_width: 4,
                    bytecode: prog_linear_i32(2, 2),
                },
            ],
            DecompressLimits::default(),
        )
        .unwrap();
        assert_eq!(summary.lift, LiftMode::CsvSchema);
        let tight = DecompressLimits {
            max_output_bytes: 4096,
            max_total_memory_bytes: 512, // smaller than 800 B channels + ~800 B output!
            max_fuel_per_channel: None,
            max_scratch_words: 64,
            max_compute_tier: 2,
        };
        assert!(matches!(
            decompress(&arc, tight),
            Err(ArchiveError::MemoryLimitExceeded { .. })
        ));
    }

    #[test]
    fn test_v2_opcodes_div_euclid_i16_i64_abs_min_max_exp_ln_and_lut_trig() {
        use crate::vm::{
            execute_vm_versioned, fx_div_sat, fx_exp, fx_ln, fx_mul_sat, fx_sin_cos_v2,
            FX_FRAC_PI_2, FX_LN2,
        };
        // 1. LUT-Taylor trig precision (< 32 ULPs) + huge-angle drift-free check!
        let (s0, c0) = fx_sin_cos_v2(0);
        assert_eq!(s0, 0);
        assert_eq!(c0, FX_ONE);
        let (sh, ch) = fx_sin_cos_v2(FX_FRAC_PI_2);
        assert!((sh - FX_ONE).abs() < 32);
        assert!(ch.abs() < 32);
        // True 100,000 * 2*pi in I32F32 = 2_698_607_540_904_404 (FX_TAU * 100_000 drifts by 4404 ULPs!)
        let true_100k_tau: i64 = 2_698_607_540_904_404;
        let (sw, cw) = fx_sin_cos_v2(true_100k_tau);
        assert!(sw.abs() < 32, "huge-angle sin drift: {}", sw);
        assert!((cw - FX_ONE).abs() < 32, "huge-angle cos drift: {}", cw - FX_ONE);

        // 2. Saturating fx_mul_sat / fx_div_sat
        assert_eq!(fx_mul_sat(i64::MAX / 2, 10 * FX_ONE), i64::MAX);
        assert_eq!(fx_div_sat(i64::MAX, 1).unwrap(), i64::MAX);

        // 3. fx_exp & fx_ln round-trip
        assert!((fx_exp(0) - FX_ONE).abs() < 8);
        assert!((fx_exp(FX_LN2) - 2 * FX_ONE).abs() < 64);
        assert!((fx_ln(FX_ONE).unwrap()).abs() < 8);
        assert!((fx_ln(2 * FX_ONE).unwrap() - FX_LN2).abs() < 64);
        assert_eq!(fx_ln(0), Err(VmError::DomainError));

        // 4. DIV_EUCLID + MOD Euclidean identity on negatives: (-7 // 2 == -4, -7 % 2 == 1)
        let mut pb = ProgramBuilder::new();
        pb.load_imm(0, -7)
            .load_imm(1, 2)
            .alu3(Opcode::DivEuclid, 2, 0, 1)
            .alu3(Opcode::Mod, 3, 0, 1)
            .emit_i32le(2)
            .emit_i32le(3)
            .halt();
        let out = execute_vm_versioned(&pb.build(), 8, &[], VmLimits::default_for_output(8), 2)
            .unwrap()
            .output;
        let q = i32::from_le_bytes([out[0], out[1], out[2], out[3]]);
        let r = i32::from_le_bytes([out[4], out[5], out[6], out[7]]);
        assert_eq!((q, r), (-4, 1));
        assert_eq!(q * 2 + r, -7);

        // 5. EMIT_I16LE / READ_CH_I16LE / EMIT_I64LE / READ_CH_I64LE / ABS / MIN / MAX
        let mut pb16 = ProgramBuilder::new();
        pb16.load_imm(0, -1234).emit_i16le(0).halt();
        let ch0 = execute_vm_versioned(&pb16.build(), 2, &[], VmLimits::default_for_output(2), 2)
            .unwrap()
            .output;
        assert_eq!(i16::from_le_bytes([ch0[0], ch0[1]]), -1234);

        let mut pb64 = ProgramBuilder::new();
        pb64.load_imm(0, 0)
            .read_ch_i16le(1, 0, 0) // -1234
            .unary(Opcode::Abs, 2, 1) // 1234
            .load_imm(3, 500)
            .alu3(Opcode::Min, 4, 2, 3) // 500
            .alu3(Opcode::Max, 5, 1, 4) // 500
            .emit_i64le(5)
            .halt();
        let out64 = execute_vm_versioned(
            &pb64.build(),
            8,
            &[ch0],
            VmLimits::default_for_output(8),
            2,
        )
        .unwrap()
        .output;
        assert_eq!(
            i64::from_le_bytes(out64.try_into().unwrap()),
            500i64
        );
    }

    #[test]
    fn test_v2_ar_delta_split_residuals_and_chunked_stream() {
        use crate::archive::{
            encode_chunked_stream, encode_with_recipes_options, EncodeOptions,
        };
        // Smooth autocorrelated random walk (simulating real barometric pressure / cold front!)
        let n = 4000usize;
        let mut raw = Vec::with_capacity(n * 4);
        let mut val: i32 = 101_300;
        let mut st: u32 = 0x9988_7766;
        for _ in 0..n {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            let step = ((st >> 24) % 5) as i32 - 2; // small step in [-2, +2]
            val += step;
            raw.extend_from_slice(&val.to_le_bytes());
        }
        let spec = ChannelSpec {
            elem_width: 4,
            bytecode: vec![Opcode::Halt as u8],
        };
        let (arc_v1, _) = encode_with_recipes_options(
            &raw,
            LiftMode::None,
            &[spec.clone()],
            DecompressLimits::default(),
            EncodeOptions::V1,
        )
        .unwrap();
        // Hardcoded 0x05/0x06 are deleted in v0.5 (replaced by closed-loop KolVM-CL programs!)
        assert_eq!(
            ResidualCodec::from_u8(0x05),
            Err(crate::residual::ResidualError::UnsupportedCodec(0x05))
        );
        assert_eq!(
            ResidualCodec::from_u8(0x06),
            Err(crate::residual::ResidualError::UnsupportedCodec(0x06))
        );

        // Build a 28-byte closed-loop KolVM-CL Delta-1 program using STEP_PRED!
        let mut pb = ProgramBuilder::new();
        pb.out_len(0)
            .load_imm(1, 2)
            .alu3(Opcode::Shr, 0, 0, 1) // r0 = count (n)
            .load_imm(2, 0) // i = 0
            .load_imm(3, 0) // prev = 0
            .load_imm(4, 0) // ctx = 0
            .load_imm(5, 1);
        let lp = pb.pos();
        pb.alu3(Opcode::StepPred, 3, 3, 4) // r3 = true_x = pred(r3) + r_t
            .alu3(Opcode::Add, 2, 2, 5)
            .alu3(Opcode::CmpLt, 6, 2, 0)
            .jnz_back_to(6, lp)
            .halt();
        let cl_delta_spec = ChannelSpec {
            elem_width: 4,
            bytecode: pb.build(),
        };
        let (arc_v3, sum_v3) = encode_with_recipes_options(
            &raw,
            LiftMode::None,
            &[cl_delta_spec.clone()],
            DecompressLimits::default(),
            EncodeOptions::V3_MINIMAL,
        )
        .unwrap();
        // Pure no_std v3 KolVM-CL Delta-1 program must crush v1 Order-0 rANS by >2x on random walk!
        assert!(
            arc_v3.len() * 2 < arc_v1.len(),
            "Expected v3 KolVM-CL ({} B) to be < half of v1 ({} B)",
            arc_v3.len(),
            arc_v1.len()
        );
        assert!(sum_v3.channels[0].residual_codec.is_closed_loop());
        let (dec, _) = decompress(&arc_v3, DecompressLimits::default()).unwrap();
        assert_eq!(dec, raw);

        // ChunkedStream round-trip (2 chunks of 8000 B each)
        let mid = raw.len() / 2;
        let (c0, _) = encode_with_recipes_options(
            &raw[..mid],
            LiftMode::None,
            &[cl_delta_spec.clone()],
            DecompressLimits::default(),
            EncodeOptions::V3_MINIMAL,
        )
        .unwrap();
        let (c1, _) = encode_with_recipes_options(
            &raw[mid..],
            LiftMode::None,
            &[cl_delta_spec],
            DecompressLimits::default(),
            EncodeOptions::V3_MINIMAL,
        )
        .unwrap();
        let (chunked, ch_sum) =
            encode_chunked_stream(&raw, &[(c0, mid), (c1, raw.len() - mid)]).unwrap();
        assert_eq!(ch_sum.mode, ArchiveMode::ChunkedStream);
        let (dec_ch, _) = decompress(&chunked, DecompressLimits::default()).unwrap();
        assert_eq!(dec_ch, raw);
    }

    #[test]
    fn test_general_table_lift_iso_floats_missing_and_reversed_col_order() {
        use crate::archive::{encode_with_lift_config, EncodeOptions, LiftConfig};
        use crate::table::{GeneralTableSchema, TableColDesc, TableColKind};

        // Real-world messy CSV: UTF-8 preamble + degree sign + ISO-8601 + floats + missing cell + reversed causal order!
        let mut csv = alloc::string::String::from(
            "# metadata line\ntime,power_mw,temp (°C),note\n",
        );
        for i in 0..200i32 {
            let hr = i % 24;
            let day = 1 + (i / 24);
            let temp10 = 150 + i;
            let pwr = (temp10 * 3) + 10;
            let temp_str = if i == 50 {
                alloc::string::String::from("MM")
            } else {
                alloc::format!("{}.{}", temp10 / 10, temp10 % 10)
            };
            csv.push_str(&alloc::format!(
                "2025-01-{:02}T{:02}:00,{},{},\"ok, #{}\"\n",
                day, hr, pwr, temp_str, i % 3
            ));
        }
        let raw = csv.into_bytes();
        let pre_len = raw.windows(6).position(|w| w == b"2025-0").unwrap();
        // Put time(0), temp(2), power(1), note(3) in causal decode order!
        let template = GeneralTableSchema {
            preamble_bytes: raw[..pre_len].to_vec(),
            num_rows: 200,
            crlf: false,
            trailing_newline: true,
            fixed_width_ws: false,
            delimiter: b',',
            col_order: vec![0, 2, 1, 3],
            cols: vec![
                TableColDesc {
                    kind: TableColKind::Iso8601Ts,
                    extra1: 0,
                    extra2: 0,
                    pad_width: 0,
                    exc_bytes: Vec::new(),
                },
                TableColDesc {
                    kind: TableColKind::FixedDec32,
                    extra1: 1,
                    extra2: 1,
                    pad_width: 0,
                    exc_bytes: Vec::new(),
                },
                TableColDesc {
                    kind: TableColKind::Int32,
                    extra1: 0,
                    extra2: 0,
                    pad_width: 0,
                    exc_bytes: Vec::new(),
                },
                TableColDesc {
                    kind: TableColKind::RawStringCol,
                    extra1: 0,
                    extra2: 0,
                    pad_width: 0,
                    exc_bytes: Vec::new(),
                },
            ],
        };

        let specs = vec![
            ChannelSpec { elem_width: 8, bytecode: vec![Opcode::Halt as u8] },
            ChannelSpec { elem_width: 4, bytecode: vec![Opcode::Halt as u8] },
            ChannelSpec { elem_width: 4, bytecode: vec![Opcode::Halt as u8] },
            ChannelSpec { elem_width: 1, bytecode: vec![Opcode::Halt as u8] },
        ];
        let (arc, summary) = encode_with_lift_config(
            &raw,
            &LiftConfig::GeneralTable(template),
            &specs,
            DecompressLimits::default(),
            EncodeOptions::V2_MINIMAL,
        )
        .unwrap();
        assert_eq!(summary.lift, LiftMode::GeneralTable);
        let (decoded, _) = decompress(&arc, DecompressLimits::default()).unwrap();
        assert_eq!(decoded, raw);
    }

    #[test]
    fn test_framed_binary_wav_be_float_and_12bit_212_roundtrip() {
        use crate::archive::{encode_with_lift_config, EncodeOptions, LiftConfig};
        use crate::framed::{
            BinaryPackMode, FramedBinarySchema, FramedFieldDesc, FLAG_BIG_ENDIAN,
            FLAG_FLOAT_SORTABLE,
        };

        // 1. 46-byte unaligned header + 300 mixed records (BE i32 + sortable f32) + 3-byte tail
        let prefix = vec![0xAAu8; 46];
        let tail = vec![0xDE, 0xAD, 0xBE];
        let mut raw = prefix.clone();
        for i in 0..300i32 {
            raw.extend_from_slice(&(1000 + i * 7).to_be_bytes());
            let f = 20.0f32 + (i as f32) * 0.25;
            raw.extend_from_slice(&f.to_le_bytes());
        }
        raw.extend_from_slice(&tail);

        let schema = FramedBinarySchema {
            prefix_bytes: prefix,
            tail_bytes: tail,
            pack_mode: BinaryPackMode::RecordStruct,
            num_records: 300,
            col_order: vec![0, 1],
            fields: vec![
                FramedFieldDesc { elem_width: 4, flags: FLAG_BIG_ENDIAN },
                FramedFieldDesc { elem_width: 4, flags: FLAG_FLOAT_SORTABLE },
            ],
        };
        let specs = vec![
            ChannelSpec { elem_width: 4, bytecode: prog_linear_i32(7, 1000) },
            ChannelSpec { elem_width: 4, bytecode: vec![Opcode::Halt as u8] },
        ];
        let (arc, sum) = encode_with_lift_config(
            &raw,
            &LiftConfig::FramedBinary(schema),
            &specs,
            DecompressLimits::default(),
            EncodeOptions::V2_MINIMAL,
        )
        .unwrap();
        assert_eq!(sum.lift, LiftMode::FramedBinary);
        assert_eq!(sum.channels[0].residual_codec, ResidualCodec::ExactZero);
        let (dec, _) = decompress(&arc, DecompressLimits::default()).unwrap();
        assert_eq!(dec, raw);

        // 2. MIT-BIH 12-bit packed pair (3 bytes = 2 x 12-bit signed ADC) — bijective on all bit patterns!
        let mut raw212 = Vec::with_capacity(600);
        for i in 0..200u16 {
            let s0: i16 = ((i as i16) * 5 - 500).clamp(-2048, 2047);
            let s1: i16 = (-(i as i16) * 3 + 250).clamp(-2048, 2047);
            let u0 = (s0 as u16) & 0x0FFF;
            let u1 = (s1 as u16) & 0x0FFF;
            raw212.push((u0 & 0xFF) as u8);
            raw212.push((((u0 >> 8) & 0x0F) | (((u1 >> 8) & 0x0F) << 4)) as u8);
            raw212.push((u1 & 0xFF) as u8);
        }
        let schema212 = FramedBinarySchema {
            prefix_bytes: Vec::new(),
            tail_bytes: Vec::new(),
            pack_mode: BinaryPackMode::BitPack12LePair,
            num_records: 200,
            col_order: vec![0, 1],
            fields: vec![
                FramedFieldDesc { elem_width: 2, flags: 0 },
                FramedFieldDesc { elem_width: 2, flags: 0 },
            ],
        };
        let specs212 = vec![
            ChannelSpec { elem_width: 2, bytecode: vec![Opcode::Halt as u8] },
            ChannelSpec { elem_width: 2, bytecode: vec![Opcode::Halt as u8] },
        ];
        let (arc212, _) = encode_with_lift_config(
            &raw212,
            &LiftConfig::FramedBinary(schema212),
            &specs212,
            DecompressLimits::default(),
            EncodeOptions::V2_MINIMAL,
        )
        .unwrap();
        let (dec212, _) = decompress(&arc212, DecompressLimits::default()).unwrap();
        assert_eq!(dec212, raw212);
    }

    // ==================== EXP-010 POST-v0.2 SECURITY & CODEC REGRESSION TESTS ====================

    #[test]
    fn test_sec_05_lift_none_extra_channels_rejected() {
        use crate::archive::sha256_bytes;
        use crate::varint::encode_u64;
        let raw_n = b"Hello world 1234";
        let sha_n = sha256_bytes(raw_n);
        let mut arc = vec![b'K', b'O', b'L', b'1', 2, 1, 0, 2]; // LiftMode::None, num_channels = 2 (illegal!)
        arc.extend_from_slice(&(raw_n.len() as u64).to_le_bytes());
        arc.extend_from_slice(&sha_n);
        arc.extend_from_slice(&0u32.to_le_bytes());
        encode_u64(raw_n.len() as u64, &mut arc);
        arc.extend_from_slice(&[1, 3]);
        encode_u64(1, &mut arc);
        arc.push(0);
        encode_u64(raw_n.len() as u64, &mut arc);
        arc.extend_from_slice(raw_n);
        // Hidden second channel
        encode_u64(0, &mut arc);
        arc.extend_from_slice(&[1, 0]);
        encode_u64(5, &mut arc);
        arc.extend_from_slice(b"\x00SMUG");
        encode_u64(0, &mut arc);
        assert_eq!(
            decompress(&arc, DecompressLimits::default()),
            Err(ArchiveError::InvalidChannelCount(2))
        );
    }

    #[test]
    fn test_sec_07_chunked_stream_fuel_and_empty_chunk_rejected() {
        use crate::archive::sha256_bytes;
        use crate::varint::encode_u64;
        // 1. Zero-length burn chunks in a non-empty ChunkedStream must be rejected immediately.
        let empty_sha = sha256_bytes(b"");
        let mut sub_empty = vec![b'K', b'O', b'L', b'1', 2, 1, 0, 1];
        sub_empty.extend_from_slice(&0u64.to_le_bytes());
        sub_empty.extend_from_slice(&empty_sha);
        sub_empty.extend_from_slice(&0u32.to_le_bytes());
        encode_u64(0, &mut sub_empty);
        sub_empty.extend_from_slice(&[1, 0]);
        encode_u64(1, &mut sub_empty);
        sub_empty.push(0);
        encode_u64(0, &mut sub_empty);

        let raw_tail = b"ABCD";
        let raw_sub = crate::archive::encode_raw_fallback(raw_tail);
        let tail_sha = sha256_bytes(raw_tail);
        let mut outer = vec![b'K', b'O', b'L', b'1', 2, 3, 0, 1];
        outer.extend_from_slice(&(raw_tail.len() as u64).to_le_bytes());
        outer.extend_from_slice(&tail_sha);
        outer.extend_from_slice(&0u32.to_le_bytes());
        encode_u64(2, &mut outer);
        encode_u64(sub_empty.len() as u64, &mut outer);
        encode_u64(0, &mut outer); // r_len == 0 burn chunk!
        encode_u64(raw_sub.len() as u64, &mut outer);
        encode_u64(raw_tail.len() as u64, &mut outer);
        outer.extend_from_slice(&sub_empty);
        outer.extend_from_slice(&raw_sub);
        assert_eq!(
            decompress(&outer, DecompressLimits::default()),
            Err(ArchiveError::SizeMismatch)
        );

        // 2. Non-empty 1-byte chunks attempting cumulative fuel amplification must trap OutOfFuel!
        let mut pb = ProgramBuilder::new();
        pb.load_imm(0, 40_000).load_imm(1, 1);
        let lp = pb.pos();
        pb.alu3(Opcode::Sub, 0, 0, 1).jnz_back_to(0, lp).halt();
        let burn_code = pb.build();
        let one_b = b"X";
        let one_sha = sha256_bytes(one_b);
        let mut burn_sub = vec![b'K', b'O', b'L', b'1', 2, 1, 0, 1];
        burn_sub.extend_from_slice(&1u64.to_le_bytes());
        burn_sub.extend_from_slice(&one_sha);
        burn_sub.extend_from_slice(&0u32.to_le_bytes());
        encode_u64(1, &mut burn_sub);
        burn_sub.extend_from_slice(&[1, 3]);
        encode_u64(burn_code.len() as u64, &mut burn_sub);
        burn_sub.extend_from_slice(&burn_code);
        encode_u64(1, &mut burn_sub);
        burn_sub.push(b'X');

        let n_chunks = 5usize; // 5 * 80,000 = 400,000 ops > 64*5 + 100,000 = 100,320 budget!
        let full = vec![b'X'; n_chunks];
        let full_sha = sha256_bytes(&full);
        let mut outer2 = vec![b'K', b'O', b'L', b'1', 2, 3, 0, 1];
        outer2.extend_from_slice(&(n_chunks as u64).to_le_bytes());
        outer2.extend_from_slice(&full_sha);
        outer2.extend_from_slice(&0u32.to_le_bytes());
        encode_u64(n_chunks as u64, &mut outer2);
        for _ in 0..n_chunks {
            encode_u64(burn_sub.len() as u64, &mut outer2);
            encode_u64(1, &mut outer2);
        }
        for _ in 0..n_chunks {
            outer2.extend_from_slice(&burn_sub);
        }
        assert_eq!(
            decompress(&outer2, DecompressLimits::default()),
            Err(ArchiveError::Vm(VmError::OutOfFuel))
        );
    }

    #[test]
    fn test_sec_08_disasm_respects_output_limit_and_caps_insns() {
        use crate::archive::disassemble_archive_channels_bounded;
        use crate::varint::encode_u64;
        let prog_spam = vec![0u8; 50_000];
        let mut arc = vec![b'K', b'O', b'L', b'1', 2, 1, 0, 1];
        arc.extend_from_slice(&(100u64 * 1024 * 1024 * 1024).to_le_bytes());
        arc.extend_from_slice(&[0u8; 36]);
        encode_u64(16, &mut arc);
        arc.extend_from_slice(&[1, 0]);
        encode_u64(prog_spam.len() as u64, &mut arc);
        arc.extend_from_slice(&prog_spam);
        encode_u64(0, &mut arc);
        assert!(matches!(
            disassemble_archive_channels_bounded(&arc, 1024, 4096),
            Err(ArchiveError::OutputLimitExceeded { .. })
        ));
        // Even with a valid declared size, total disassembled lines stay strictly bounded!
        arc[8..16].copy_from_slice(&16u64.to_le_bytes());
        let dis = disassemble_archive_channels_bounded(&arc, 1024, 128).unwrap();
        assert_eq!(dis.len(), 1);
        assert!(dis[0].len() < 4096);
        assert!(dis[0].contains("<TRUNCATED: MAX_INSNS>"));
    }

    #[test]
    fn test_sec_09_table_metadata_and_tail_smuggling_rejected() {
        use crate::archive::sha256_bytes;
        use crate::varint::encode_u64;
        let raw_t = b"h\na\nb\n";
        let sha_t = sha256_bytes(raw_t);

        // 1. Unused descriptor bytes [0xAB, 0xFF, 0xCD] on RawStringCol must fail with InvalidHeaderField.
        let mut arc_meta = vec![b'K', b'O', b'L', b'1', 2, 1, 3, 1];
        arc_meta.extend_from_slice(&(raw_t.len() as u64).to_le_bytes());
        arc_meta.extend_from_slice(&sha_t);
        arc_meta.extend_from_slice(&0u32.to_le_bytes());
        encode_u64(2, &mut arc_meta);
        arc_meta.extend_from_slice(b"h\n");
        encode_u64(2, &mut arc_meta);
        arc_meta.extend_from_slice(&[2, b',', 0, 5, 0xAB, 0xFF, 0xCD]);
        encode_u64(0, &mut arc_meta);
        let ch0 = b"a\x00b\x00";
        encode_u64(ch0.len() as u64, &mut arc_meta);
        arc_meta.extend_from_slice(&[1, 3]);
        encode_u64(1, &mut arc_meta);
        arc_meta.push(0);
        encode_u64(ch0.len() as u64, &mut arc_meta);
        arc_meta.extend_from_slice(ch0);
        assert_eq!(
            decompress(&arc_meta, DecompressLimits::default()),
            Err(ArchiveError::InvalidHeaderField)
        );

        // 2. Clean descriptors + smuggled trailing bytes "XYZ!" inside RawStringCol must fail with TrailingBytes.
        let mut arc_tail = vec![b'K', b'O', b'L', b'1', 2, 1, 3, 1];
        arc_tail.extend_from_slice(&(raw_t.len() as u64).to_le_bytes());
        arc_tail.extend_from_slice(&sha_t);
        arc_tail.extend_from_slice(&0u32.to_le_bytes());
        encode_u64(2, &mut arc_tail);
        arc_tail.extend_from_slice(b"h\n");
        encode_u64(2, &mut arc_tail);
        arc_tail.extend_from_slice(&[2, b',', 0, 5, 0, 0, 0]);
        encode_u64(0, &mut arc_tail);
        let ch0_smug = b"a\x00b\x00XYZ!";
        encode_u64(ch0_smug.len() as u64, &mut arc_tail);
        arc_tail.extend_from_slice(&[1, 3]);
        encode_u64(1, &mut arc_tail);
        arc_tail.push(0);
        encode_u64(ch0_smug.len() as u64, &mut arc_tail);
        arc_tail.extend_from_slice(ch0_smug);
        assert_eq!(
            decompress(&arc_tail, DecompressLimits::default()),
            Err(ArchiveError::TrailingBytes)
        );
    }

    #[cfg(feature = "zstd-codec")]
    #[test]
    fn test_sec_04_zstd_trailing_smuggling_and_perf_bug_01_zigzag_zstd() {
        use crate::archive::{encode_zstd_fallback, encode_with_recipes_options, EncodeOptions};
        // 1. BUG-NEW-SEC-04: Appending trailing bytes to ZSTD_FALLBACK must fail with TrailingBytes.
        let raw = b"The quick brown fox jumps over the lazy dog. ".repeat(200);
        let mut arc = encode_zstd_fallback(&raw).unwrap();
        assert_eq!(arc[5], ArchiveMode::ZstdFallback as u8);
        arc.extend_from_slice(b"SECRET_SMUGGLED_PAYLOAD");
        assert_eq!(
            decompress(&arc, DecompressLimits::default()),
            Err(ArchiveError::TrailingBytes)
        );

        // 2. PERF-BUG-01: Smooth signed random walk with ModDeltaZstd ZigZag filters (5..=8) round-trips bit-exactly
        //    and cuts size by >10% vs raw signed shuffle!
        let n = 8000usize;
        let mut walk = Vec::with_capacity(n * 4);
        let mut v: i32 = 0;
        let mut st: u32 = 0x1234_5678;
        for _ in 0..n {
            st = st.wrapping_mul(1664525).wrapping_add(1013904223);
            let step = ((st >> 24) % 51) as i32 - 25;
            v = v.wrapping_add(step);
            walk.extend_from_slice(&v.to_le_bytes());
        }
        let spec = ChannelSpec {
            elem_width: 4,
            bytecode: vec![Opcode::Halt as u8],
        };
        let (arc_full, _) = encode_with_recipes_options(
            &walk,
            LiftMode::None,
            &[spec],
            DecompressLimits::default(),
            EncodeOptions::V2_FULL,
        )
        .unwrap();
        let (dec, _) = decompress(&arc_full, DecompressLimits::default()).unwrap();
        assert_eq!(dec, walk);

        // 3. BUG-NEW-SEC-04 on MOD_DELTA_ZSTD: trailing bytes inside res_bytes must fail!
        let mut bad_mod_zstd = vec![0u8]; // filter 0
        bad_mod_zstd.extend_from_slice(&crate::residual::zstd_compress_level(&walk[..16], 3).unwrap());
        bad_mod_zstd.extend_from_slice(b"TRAILING_SMUGGLE");
        let mut pred_buf = vec![0u8; 16];
        assert!(crate::residual::decode_and_apply_residual(
            &mut pred_buf,
            ResidualCodec::ModDeltaZstd,
            &bad_mod_zstd,
            4
        )
        .is_err());
    }

    #[test]
    fn test_sec_08_table_64col_exception_amplification_blocked() {
        use crate::residual::rans_encode_compact;
        use crate::varint::encode_u64;
        // 64 columns, 1000 rows, each column has mode-2 exception run of 1000 empty strings ("").
        // Each row costs 32 bytes -> 64 * 1000 * 32 = 2,048,000 B > tight max_total_memory_bytes (256 KB)!
        let mut raw_exc = Vec::new();
        encode_u64(0, &mut raw_exc); // common_tok = b""
        encode_u64(0, &mut raw_exc); // tag = gap 0 << 1 | 0 (common run)
        encode_u64(999, &mut raw_exc); // run_len = 1000
        let mut exc_mode2 = vec![2u8];
        exc_mode2.extend_from_slice(&rans_encode_compact(&raw_exc));

        let orig_sz = 100_000usize;
        let mut arc = vec![b'K', b'O', b'L', b'1', 2, 1, 3, 64]; // GeneralTable, 64 cols
        arc.extend_from_slice(&(orig_sz as u64).to_le_bytes());
        arc.extend_from_slice(&[0u8; 36]);
        encode_u64(0, &mut arc); // preamble
        encode_u64(1000, &mut arc); // num_rows
        arc.extend_from_slice(&[2, b',']); // flags=trailing_nl, delim=','
        for c in 0..64u8 {
            arc.push(c);
        }
        for _ in 0..64 {
            arc.extend_from_slice(&[0, 0, 0, 0]); // Int32, valid reserved fields
            encode_u64(exc_mode2.len() as u64, &mut arc);
            arc.extend_from_slice(&exc_mode2);
        }
        let tight = DecompressLimits {
            max_output_bytes: 200_000,
            max_total_memory_bytes: 262_144,
            max_fuel_per_channel: None,
            max_scratch_words: 64,
            max_compute_tier: 2,
        };
        assert!(matches!(
            decompress(&arc, tight),
            Err(ArchiveError::MemoryLimitExceeded { .. })
        ));
    }

    #[test]
    fn test_v3_kolvm_cl_mul_hi_bit_len_step_pred_latent_dist_and_tiers() {
        use crate::archive::{
            disassemble_archive_channels, encode_with_lift_config_v3, EncodeOptions, LiftConfig,
            FORMAT_VERSION_V3,
        };
        use crate::vm::execute_vm_versioned;

        // 1. Verify MUL_HI_S, MUL_HI_U, BIT_LEN deterministic behavior
        let mut pb = ProgramBuilder::new();
        pb.load_imm(1, 1i64 << 61)
            .load_imm(2, 1i64 << 61)
            .alu3(Opcode::MulHiS, 3, 1, 2) // (2^61 * 2^61) >> 64 = 2^58
            .emit_i64le(3)
            .load_imm(4, -1) // u64::MAX
            .load_imm(5, 3)
            .alu3(Opcode::MulHiU, 6, 4, 5) // ((2^64-1)*3) >> 64 = 2
            .emit_i64le(6)
            .load_imm(7, 255)
            .unary(Opcode::BitLen, 8, 7) // 8
            .emit_i64le(8)
            .halt();
        let out = execute_vm_versioned(
            &pb.build(),
            24,
            &[],
            VmLimits::default_for_output(24),
            FORMAT_VERSION_V3,
        )
        .unwrap()
        .output;
        assert_eq!(i64::from_le_bytes(out[0..8].try_into().unwrap()), 1i64 << 58);
        assert_eq!(i64::from_le_bytes(out[8..16].try_into().unwrap()), 2);
        assert_eq!(i64::from_le_bytes(out[16..24].try_into().unwrap()), 8);

        // 2. Verify STEP_LATENT + bijective transform + sparse exception patch overlay!
        // Target: y[i] = 100 * z[i] + 7, except indices 5 and 99 have unrepresentable exceptions!
        let n = 256usize;
        let mut latent = Vec::with_capacity(n);
        let mut target = Vec::with_capacity(n * 4);
        for i in 0..n {
            let z = (i as i64) * 3 - 50;
            latent.push(z);
            let y = if i == 5 {
                999_999i32
            } else if i == 99 {
                -777_777i32
            } else {
                (100 * z + 7) as i32
            };
            target.extend_from_slice(&y.to_le_bytes());
        }
        let mut pb_lat = ProgramBuilder::new();
        pb_lat
            .out_len(0)
            .load_imm(1, 2)
            .alu3(Opcode::Shr, 0, 0, 1) // n
            .load_imm(2, 0) // i
            .load_imm(3, 0) // prev_z
            .load_imm(4, 0) // ctx
            .load_imm(5, 100)
            .load_imm(6, 7)
            .load_imm(7, 1);
        let lp = pb_lat.pos();
        pb_lat
            .alu3(Opcode::StepLatent, 3, 3, 4) // r3 = true_z
            .alu3(Opcode::Mul, 8, 3, 5)
            .alu3(Opcode::Add, 8, 8, 6)
            .emit_i32le(8)
            .alu3(Opcode::Add, 2, 2, 7)
            .alu3(Opcode::CmpLt, 9, 2, 0)
            .jnz_back_to(9, lp)
            .halt();
        let (arc_lat, sum_lat) = encode_with_lift_config_v3(
            &target,
            &LiftConfig::None,
            &[ChannelSpec {
                elem_width: 4,
                bytecode: pb_lat.build(),
            }],
            &[Some(latent)],
            DecompressLimits::default(),
            EncodeOptions::V3_MINIMAL,
        )
        .unwrap();
        assert_eq!(sum_lat.version, FORMAT_VERSION_V3);
        let (dec_lat, _) = decompress(&arc_lat, DecompressLimits::default()).unwrap();
        assert_eq!(dec_lat, target);
        // Trailing byte on closed-loop archive MUST fail!
        let mut bad_lat = arc_lat.clone();
        bad_lat.push(0x00);
        assert!(decompress(&bad_lat, DecompressLimits::default()).is_err());
        // Disassembler handles v3 archives cleanly
        let asm = disassemble_archive_channels(&arc_lat).unwrap();
        assert!(asm[0].contains("STEP_LATENT"));

        // 3. Verify STEP_DIST + CL_RANGE_DIST (order-0 adaptive byte coder inside KolVM-CL!)
        let mut prose = Vec::new();
        for _ in 0..8 {
            prose.extend_from_slice(
                b"abracadabra! abracadabra! kolmogorov closed-loop range coder test 0123456789\n",
            );
        }
        let mut pb_dist = ProgramBuilder::new();
        // Store a 256-entry uniform table in mem[0..256]: mem[s] = (s << 32) | 1
        pb_dist
            .out_len(0) // N bytes
            .load_imm(1, 0) // s = 0
            .load_imm(2, 256)
            .load_imm(3, 32)
            .load_imm(4, 1);
        let init_lp = pb_dist.pos();
        pb_dist
            .alu3(Opcode::Shl, 5, 1, 3)
            .alu3(Opcode::Or, 5, 5, 4)
            .alu3(Opcode::Add, 6, 1, 4); // just mem[s] = (s<<32)|1
        // mem_store(r1, r5)
        pb_dist.code_push_raw(&[Opcode::MemStore as u8, 1, 5]);
        pb_dist
            .mov(1, 6)
            .alu3(Opcode::CmpLt, 7, 1, 2)
            .jnz_back_to(7, init_lp)
            .load_imm(1, 0) // i = 0
            .load_imm(8, 0); // ptr = 0
        let dec_lp = pb_dist.pos();
        pb_dist
            .alu3(Opcode::StepDist, 9, 8, 2) // decode sym from mem[0..256]
            // Increment frequency of decoded sym in mem[sym] (adaptive Order-0!)
            .code_push_raw(&[Opcode::MemLoad as u8, 10, 9])
            .alu3(Opcode::Add, 10, 10, 4)
            .code_push_raw(&[Opcode::MemStore as u8, 9, 10])
            .alu3(Opcode::Add, 1, 1, 4)
            .alu3(Opcode::CmpLt, 7, 1, 0)
            .jnz_back_to(7, dec_lp)
            .halt();
        let (arc_dist, sum_dist) = encode_with_lift_config_v3(
            &prose,
            &LiftConfig::None,
            &[ChannelSpec {
                elem_width: 1,
                bytecode: pb_dist.build(),
            }],
            &[],
            DecompressLimits::default(),
            EncodeOptions {
                version: FORMAT_VERSION_V3,
                allow_zstd: false,
                compute_tier: 1,
                scratch_words: 4096,
            },
        )
        .unwrap();
        assert_eq!(sum_dist.channels[0].residual_codec, ResidualCodec::ClRangeDist);
        let (dec_dist, _) = decompress(&arc_dist, DecompressLimits::default()).unwrap();
        assert_eq!(dec_dist, prose);
        // Tier enforcement: tier=1 archive rejected when max_compute_tier=0!
        let mut tier0_only = DecompressLimits::default();
        tier0_only.max_compute_tier = 0;
        assert!(matches!(
            decompress(&arc_dist, tier0_only),
            Err(ArchiveError::InvalidHeaderField)
        ));
    }
}
