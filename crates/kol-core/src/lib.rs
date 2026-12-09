#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod archive;
pub mod residual;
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
}
