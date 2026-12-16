#![deny(unsafe_code)]

//! Minimal WebAssembly bridge for pure `#![no_std]` `kol-core` (zero `wasm-bindgen`, zero `unsafe` blocks/impls,
//! zero `core::fmt` bloat — keeps `C_wasm_minimal` `< 100 KiB`!).
//!
//! Exports a minimal linear-memory C ABI consumed by Node.js (`verify_wasm_parity.mjs`, `fuzz_wasm.mjs`)
//! and the zero-server "Kolmogorov X-Ray v2.0 — Empirical Structure Function Explorer" (`web/index.html`).

use std::cell::RefCell;

use kol_core::archive::{
    decompress, decompress_conditional_delta, decompress_no_sha256,
    disassemble_archive_channels_bounded, ArchiveError, ArchiveMode, ArchiveSummary,
    DecompressLimits, LiftMode, HEADER_SIZE,
};
#[cfg(feature = "explorer")]
use kol_core::progressive::decode_progressive;
#[cfg(feature = "explorer")]
use kol_core::query::pushdown_channel_query;
use kol_core::residual::ResidualError;
use kol_core::vm::VmError;

struct WasmState {
    in_buf: Vec<u8>,
    base_buf: Vec<u8>,
    out_buf: Vec<u8>,
    meta_buf: Vec<u8>,
    disasm_buf: Vec<u8>,
}

thread_local! {
    static STATE: RefCell<WasmState> = const {
        RefCell::new(WasmState {
            in_buf: Vec::new(),
            base_buf: Vec::new(),
            out_buf: Vec::new(),
            meta_buf: Vec::new(),
            disasm_buf: Vec::new(),
        })
    };
}

fn with_state<R: Default>(f: impl FnOnce(&mut WasmState) -> R) -> R {
    STATE.with(|cell| match cell.try_borrow_mut() {
        Ok(mut g) => f(&mut g),
        Err(_) => R::default(),
    })
}

#[inline(never)]
fn push_u64(out: &mut String, mut v: u64) {
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 20];
    let mut n = 0usize;
    while v > 0 {
        buf[n] = b'0' + (v % 10) as u8;
        v /= 10;
        n += 1;
    }
    while n > 0 {
        n -= 1;
        out.push(buf[n] as char);
    }
}

#[cfg(feature = "explorer")]
#[inline(never)]
fn push_i64(out: &mut String, v: i64) {
    if v < 0 {
        out.push('-');
        push_u64(out, v.unsigned_abs());
    } else {
        push_u64(out, v as u64);
    }
}

#[inline(never)]
fn push_kv_u64(out: &mut String, key: &str, v: u64) {
    out.push_str(key);
    push_u64(out, v);
}

#[cfg(feature = "explorer")]
#[inline(never)]
fn push_kv_i64(out: &mut String, key: &str, v: i64) {
    out.push_str(key);
    push_i64(out, v);
}

#[inline(never)]
fn push_kv_str(out: &mut String, key: &str, val: &str) {
    out.push_str(key);
    out.push_str(val);
    out.push('"');
}

#[inline(never)]
fn push_hex(out: &mut String, bytes: &[u8]) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for &b in bytes {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
}

#[inline(never)]
fn push_json_escaped(out: &mut String, s: &str) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {
                let v = c as u32;
                out.push_str("\\u00");
                out.push(HEX[((v >> 4) & 0xF) as usize] as char);
                out.push(HEX[(v & 0xF) as usize] as char);
            }
            c => out.push(c),
        }
    }
}

#[inline(never)]
fn push_call_u64(out: &mut String, name: &str, v: u64) {
    out.push_str(name);
    out.push('(');
    push_u64(out, v);
    out.push(')');
}

#[inline(never)]
fn push_error_json(out: &mut String, err: &ArchiveError) {
    out.push_str("{\"ok\":false,\"error\":\"");
    match err {
        ArchiveError::TruncatedHeader => out.push_str("TruncatedHeader"),
        ArchiveError::InvalidMagic => out.push_str("InvalidMagic"),
        ArchiveError::UnsupportedVersion(v) => push_call_u64(out, "UnsupportedVersion", *v as u64),
        ArchiveError::UnsupportedMode(m) => push_call_u64(out, "UnsupportedMode", *m as u64),
        ArchiveError::UnsupportedLift(l) => push_call_u64(out, "UnsupportedLift", *l as u64),
        ArchiveError::InvalidHeaderField => out.push_str("InvalidHeaderField"),
        ArchiveError::InvalidChannelCount(c) => push_call_u64(out, "InvalidChannelCount", *c as u64),
        ArchiveError::OutputLimitExceeded { declared, limit } => {
            push_kv_u64(out, "OutputLimitExceeded { declared: ", *declared);
            push_kv_u64(out, ", limit: ", *limit as u64);
            out.push_str(" }");
        }
        ArchiveError::MemoryLimitExceeded { required, limit } => {
            push_kv_u64(out, "MemoryLimitExceeded { required: ", *required as u64);
            push_kv_u64(out, ", limit: ", *limit as u64);
            out.push_str(" }");
        }
        ArchiveError::TruncatedPayload => out.push_str("TruncatedPayload"),
        ArchiveError::TrailingBytes => out.push_str("TrailingBytes"),
        ArchiveError::SizeMismatch => out.push_str("SizeMismatch"),
        ArchiveError::ChecksumMismatch => out.push_str("ChecksumMismatch"),
        ArchiveError::BaseRequired => out.push_str("BaseRequired"),
        ArchiveError::BaseChecksumMismatch => out.push_str("BaseChecksumMismatch"),
        ArchiveError::Vm(ve) => {
            out.push_str("Vm(");
            match ve {
                VmError::InvalidOpcode(op) => push_call_u64(out, "InvalidOpcode", *op as u64),
                VmError::InvalidRegister(r) => push_call_u64(out, "InvalidRegister", *r as u64),
                VmError::TruncatedBytecode => out.push_str("TruncatedBytecode"),
                VmError::OutOfFuel => out.push_str("OutOfFuel"),
                VmError::OutputLimitExceeded => out.push_str("OutputLimitExceeded"),
                VmError::JumpOutOfBounds => out.push_str("JumpOutOfBounds"),
                VmError::DivideByZero => out.push_str("DivideByZero"),
                VmError::DomainError => out.push_str("DomainError"),
                VmError::MemoryOutOfBounds => out.push_str("MemoryOutOfBounds"),
                VmError::InvalidChannelAccess => out.push_str("InvalidChannelAccess"),
                VmError::CallStackOverflow => out.push_str("CallStackOverflow"),
                VmError::CallStackUnderflow => out.push_str("CallStackUnderflow"),
            }
            out.push(')');
        }
        ArchiveError::Residual(re) => {
            out.push_str("Residual(");
            match re {
                ResidualError::InvalidElemWidth(w) => push_call_u64(out, "InvalidElemWidth", *w as u64),
                ResidualError::LengthMismatch => out.push_str("LengthMismatch"),
                ResidualError::UnsupportedCodec(c) => push_call_u64(out, "UnsupportedCodec", *c as u64),
                ResidualError::CorruptStream => out.push_str("CorruptStream"),
                ResidualError::InvalidFrequencyTable => out.push_str("InvalidFrequencyTable"),
            }
            out.push(')');
        }
    }
    out.push_str("\"}");
}

#[inline(never)]
fn finish_decompress(
    st: &mut WasmState,
    result: Result<(Vec<u8>, ArchiveSummary), ArchiveError>,
    limits: DecompressLimits,
    clear_in: bool,
) -> i32 {
    let allow_disasm = matches!(
        &result,
        Ok(_) | Err(ArchiveError::Vm(_)) | Err(ArchiveError::ChecksumMismatch)
    );
    let disasm_res = if allow_disasm {
        disassemble_archive_channels_bounded(&st.in_buf, limits.max_output_bytes, 4096)
    } else {
        Ok(Vec::new())
    };
    if clear_in {
        st.in_buf.clear();
        st.in_buf.shrink_to_fit();
    }

    if let Ok(ch_asms) = disasm_res {
        let mut dj = String::with_capacity(64);
        dj.push('[');
        for (i, asm) in ch_asms.iter().enumerate() {
            if i > 0 {
                dj.push(',');
            }
            dj.push('"');
            push_json_escaped(&mut dj, asm);
            dj.push('"');
        }
        dj.push(']');
        st.disasm_buf = dj.into_bytes();
    } else {
        st.disasm_buf = b"[]".to_vec();
    }

    match result {
        Ok((decoded, summary)) => {
            let mode_str = match summary.mode {
                ArchiveMode::RawFallback => "RAW_FALLBACK",
                ArchiveMode::ProgramResidual => "PROGRAM_RESIDUAL",
                ArchiveMode::ZstdFallback => "ZSTD_FALLBACK",
                ArchiveMode::ChunkedStream => "CHUNKED_STREAM",
                ArchiveMode::ConditionalDelta => "CONDITIONAL_DELTA",
            };
            let lift_str = match summary.lift {
                LiftMode::None => "none",
                LiftMode::FixedStride => "stride",
                LiftMode::CsvSchema => "csv",
                LiftMode::GeneralTable => "table",
                LiftMode::FramedBinary => "framed",
            };
            let total_fuel: u64 = summary.channels.iter().map(|c| c.fuel_used).sum();

            let mut json = String::with_capacity(384);
            push_kv_u64(&mut json, "{\"ok\":true,\"version\":", summary.version as u64);
            push_kv_str(&mut json, ",\"mode\":\"", mode_str);
            push_kv_str(&mut json, ",\"lift\":\"", lift_str);
            push_kv_u64(&mut json, ",\"num_channels\":", summary.num_channels as u64);
            push_kv_u64(&mut json, ",\"original_size\":", summary.original_size as u64);
            push_kv_u64(&mut json, ",\"archive_size\":", summary.archive_size as u64);
            push_kv_u64(&mut json, ",\"header_bytes\":", HEADER_SIZE as u64);
            push_kv_u64(&mut json, ",\"prog_bytes\":", summary.total_prog_bytes as u64);
            push_kv_u64(&mut json, ",\"residual_bytes\":", summary.total_residual_bytes as u64);
            push_kv_u64(&mut json, ",\"total_fuel\":", total_fuel);
            json.push_str(",\"sha256\":\"");
            push_hex(&mut json, &summary.sha256);
            json.push_str("\",\"channels\":[");

            for (idx, c) in summary.channels.iter().enumerate() {
                if idx > 0 {
                    json.push(',');
                }
                push_kv_u64(&mut json, "{\"ch\":", idx as u64);
                push_kv_u64(&mut json, ",\"len\":", c.channel_len as u64);
                push_kv_u64(&mut json, ",\"elem_width\":", c.elem_width as u64);
                push_kv_u64(&mut json, ",\"prog_bytes\":", c.prog_bytes as u64);
                push_kv_u64(&mut json, ",\"residual_bytes\":", c.residual_bytes as u64);
                push_kv_str(&mut json, ",\"codec\":\"", c.residual_codec.name());
                push_kv_u64(&mut json, ",\"fuel_used\":", c.fuel_used);
                json.push('}');
            }
            json.push_str("]}");

            st.out_buf = decoded;
            st.meta_buf = json.into_bytes();
            0
        }
        Err(err) => {
            let mut json = String::with_capacity(64);
            push_error_json(&mut json, &err);
            st.meta_buf = json.into_bytes();
            -1
        }
    }
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_reset() {
    with_state(|st| {
        st.in_buf.clear();
        st.in_buf.shrink_to_fit();
        st.base_buf.clear();
        st.base_buf.shrink_to_fit();
        st.out_buf.clear();
        st.out_buf.shrink_to_fit();
        st.meta_buf.clear();
        st.meta_buf.shrink_to_fit();
        st.disasm_buf.clear();
        st.disasm_buf.shrink_to_fit();
    });
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_prepare_input(len: usize) -> *mut u8 {
    STATE.with(|cell| match cell.try_borrow_mut() {
        Ok(mut st) => {
            st.out_buf.clear();
            st.out_buf.shrink_to_fit();
            st.disasm_buf.clear();
            st.disasm_buf.shrink_to_fit();
            st.in_buf.clear();
            st.in_buf.resize(len, 0);
            st.in_buf.as_mut_ptr()
        }
        Err(_) => core::ptr::null_mut(),
    })
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_prepare_base(len: usize) -> *mut u8 {
    STATE.with(|cell| match cell.try_borrow_mut() {
        Ok(mut st) => {
            st.base_buf.clear();
            st.base_buf.resize(len, 0);
            st.base_buf.as_mut_ptr()
        }
        Err(_) => core::ptr::null_mut(),
    })
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_decompress(max_output_bytes: usize) -> i32 {
    with_state(|st| {
        st.out_buf.clear();
        st.out_buf.shrink_to_fit();
        st.meta_buf.clear();
        st.disasm_buf.clear();
        let limits = DecompressLimits::with_max_output(max_output_bytes);
        let result = decompress(&st.in_buf, limits);
        finish_decompress(st, result, limits, true)
    })
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_decompress_conditional(max_output_bytes: usize) -> i32 {
    with_state(|st| {
        st.out_buf.clear();
        st.out_buf.shrink_to_fit();
        st.meta_buf.clear();
        st.disasm_buf.clear();
        let limits = DecompressLimits::with_max_output(max_output_bytes);
        let result = decompress_conditional_delta(&st.in_buf, &st.base_buf, limits);
        finish_decompress(st, result, limits, true)
    })
}

#[cfg(feature = "explorer")]
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_query(
    channel: usize,
    k_sigma_milli: u32,
    max_anomalies: usize,
    max_output_bytes: usize,
) -> i32 {
    with_state(|st| {
        st.meta_buf.clear();
        let limits = DecompressLimits::with_max_output(max_output_bytes);
        match pushdown_channel_query(&st.in_buf, channel, k_sigma_milli, max_anomalies, limits) {
            Ok(q) => {
                let mut json = String::with_capacity(256);
                push_kv_u64(&mut json, "{\"ok\":true,\"channel\":", q.channel as u64);
                push_kv_u64(&mut json, ",\"elem_width\":", q.elem_width as u64);
                push_kv_str(&mut json, ",\"codec\":\"", q.codec.name());
                push_kv_u64(&mut json, ",\"fast_path\":", q.fast_path as u64);
                push_kv_u64(&mut json, ",\"count\":", q.stats.count);
                push_kv_i64(&mut json, ",\"sum\":", q.stats.sum as i64);
                push_kv_i64(&mut json, ",\"min\":", q.stats.min);
                push_kv_i64(&mut json, ",\"max\":", q.stats.max);
                push_kv_u64(&mut json, ",\"res_nonzero\":", q.stats.res_nonzero);
                push_kv_u64(&mut json, ",\"res_sigma_milli\":", q.stats.res_sigma_milli);
                json.push_str(",\"anomalies\":[");
                for (i, a) in q.anomalies.iter().enumerate() {
                    if i > 0 {
                        json.push(',');
                    }
                    push_kv_u64(&mut json, "{\"i\":", a.index as u64);
                    push_kv_i64(&mut json, ",\"v\":", a.value);
                    push_kv_i64(&mut json, ",\"p\":", a.predicted);
                    push_kv_i64(&mut json, ",\"r\":", a.residual);
                    push_kv_u64(&mut json, ",\"z\":", a.z_milli as u64);
                    json.push('}');
                }
                json.push_str("]}");
                st.meta_buf = json.into_bytes();
                0
            }
            Err(err) => {
                let mut json = String::with_capacity(64);
                push_error_json(&mut json, &err);
                st.meta_buf = json.into_bytes();
                -1
            }
        }
    })
}

#[cfg(feature = "explorer")]
#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_progressive(residual_pct: u8, max_output_bytes: usize) -> i32 {
    with_state(|st| {
        st.out_buf.clear();
        st.meta_buf.clear();
        let limits = DecompressLimits::with_max_output(max_output_bytes);
        match decode_progressive(&st.in_buf, residual_pct, limits) {
            Ok(stage) => {
                let mut json = String::with_capacity(160);
                push_kv_u64(&mut json, "{\"ok\":true,\"pct\":", stage.residual_pct as u64);
                push_kv_u64(&mut json, ",\"bytes_tx\":", stage.bytes_transmitted as u64);
                push_kv_u64(&mut json, ",\"total_bytes\":", stage.total_archive_bytes as u64);
                push_kv_u64(&mut json, ",\"original_size\":", stage.original_size as u64);
                json.push_str(if stage.sha256_verified {
                    ",\"sha256_verified\":true"
                } else {
                    ",\"sha256_verified\":false"
                });
                json.push_str(if stage.wire_progressive {
                    ",\"wire_progressive\":true}"
                } else {
                    ",\"wire_progressive\":false}"
                });
                st.out_buf = stage.output;
                st.meta_buf = json.into_bytes();
                0
            }
            Err(err) => {
                let mut json = String::with_capacity(64);
                push_error_json(&mut json, &err);
                st.meta_buf = json.into_bytes();
                -1
            }
        }
    })
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_bench_decode_only(max_output_bytes: usize) -> i32 {
    with_state(|st| {
        st.out_buf.clear();
        let limits = DecompressLimits::with_max_output(max_output_bytes);
        match decompress_no_sha256(&st.in_buf, limits) {
            Ok((decoded, _)) => {
                st.out_buf = decoded;
                0
            }
            Err(_) => -1,
        }
    })
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_out_ptr() -> *const u8 {
    STATE.with(|cell| cell.try_borrow().map(|st| st.out_buf.as_ptr()).unwrap_or(core::ptr::null()))
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_out_len() -> usize {
    with_state(|st| st.out_buf.len())
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_meta_ptr() -> *const u8 {
    STATE.with(|cell| cell.try_borrow().map(|st| st.meta_buf.as_ptr()).unwrap_or(core::ptr::null()))
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_meta_len() -> usize {
    with_state(|st| st.meta_buf.len())
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_disasm_ptr() -> *const u8 {
    STATE.with(|cell| cell.try_borrow().map(|st| st.disasm_buf.as_ptr()).unwrap_or(core::ptr::null()))
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_disasm_len() -> usize {
    with_state(|st| st.disasm_buf.len())
}
