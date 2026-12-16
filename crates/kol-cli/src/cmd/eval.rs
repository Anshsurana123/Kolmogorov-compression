//! Single-channel MDL evaluation (`eval-channel`) and persistent binary-framed RPC `worker`.

use std::fs;
use std::io::{self, BufReader, BufWriter, Read, Write};
use std::process;

use kol_core::archive::{
    encode_channel_any, tier_fuel_cap, FORMAT_VERSION, FORMAT_VERSION_V2, FORMAT_VERSION_V3,
    FORMAT_VERSION_V4,
};
use kol_core::framed::{decode_framed_schema, lift_framed_binary};
use kol_core::kolvec::is_kolvec_program;
use kol_core::residual::{encode_best_residual_with_level, ResidualOptions};
use kol_core::table::{decode_table_schema, encode_table_schema, lift_general_table};
use kol_core::vm::{execute_vm_versioned, VmLimits};

use super::load_bytecode_arg;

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

pub(crate) fn cmd_eval_channel(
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
pub(crate) fn cmd_worker() {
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
