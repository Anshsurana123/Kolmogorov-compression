//! Seeded adversarial security fuzzer (`fuzz`) covering Archive v1–v5, canonical checks, and VM traps.

use std::collections::BTreeMap;
use std::fs;
use std::panic;
use std::path::Path;
use std::process;
use std::time::Instant;

use kol_core::archive::{
    decompress, encode_best_fallback, encode_chunked_stream, encode_raw_fallback,
    encode_with_lift_config, encode_with_lift_config_v3, encode_with_recipes, ArchiveError,
    ChannelSpec, DecompressLimits, EncodeOptions, LiftConfig, LiftMode, HEADER_SIZE,
};
use kol_core::framed::{
    BinaryPackMode, FramedBinarySchema, FramedFieldDesc, FLAG_BIG_ENDIAN, FLAG_FLOAT_SORTABLE,
};
use kol_core::kolvec::VecOpcode;
use kol_core::table::{GeneralTableSchema, TableColDesc, TableColKind};
use kol_core::varint::{encode_i32, encode_i64};
use kol_core::vm::{
    execute_vm, execute_vm_versioned, Opcode, ProgramBuilder, VmError, VmLimits, FX_ONE,
};

use super::selftest::{prog_causal_power_from_voltage, prog_cordic_sine_i32, prog_linear_i32};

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

pub(crate) fn cmd_fuzz(total_iters: usize, out_json: Option<&str>) {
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
