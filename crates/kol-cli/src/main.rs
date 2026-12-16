//! Zero-AI `.kol` v1–v5 decompressor CLI, persistent worker, and security fuzzer.

mod cmd;

use std::env;
use std::process;

use kol_core::archive::DecompressLimits;

use cmd::decode::{cmd_bench_kolvec, cmd_decompress, cmd_inspect, cmd_slice};
use cmd::encode::{cmd_pack, cmd_pack_bbans, cmd_predict};
use cmd::eval::{cmd_eval_channel, cmd_worker};
use cmd::fuzz::cmd_fuzz;
use cmd::parse_byte_size;
use cmd::query::{cmd_point, cmd_progressive, cmd_query};
use cmd::selftest::cmd_selftest;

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
