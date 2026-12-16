//! Beyond-storage executable-data commands (`query`, `point`, `progressive`).

use std::fs;
use std::process;
use std::time::Instant;

use kol_core::archive::DecompressLimits;
use kol_core::progressive::decode_progressive;
use kol_core::query::{pushdown_channel_query, pushdown_point_lookup};

pub(crate) fn cmd_query(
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

pub(crate) fn cmd_point(in_path: &str, channel: usize, index: usize, limits: DecompressLimits) {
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

pub(crate) fn cmd_progressive(in_path: &str, pct: u8, out_path: &str, limits: DecompressLimits) {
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
