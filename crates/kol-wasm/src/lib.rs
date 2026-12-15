#![deny(unsafe_code)]

//! Minimal WebAssembly bridge for pure `#![no_std]` `kol-core` (zero `wasm-bindgen`, zero `unsafe` blocks/impls,
//! zero `core::fmt` bloat — keeps `C_wasm_minimal` tiny!).
//!
//! Exports a minimal linear-memory C ABI consumed by both Node.js (`verify_wasm_parity.mjs`, `fuzz_wasm.mjs`)
//! and the zero-server "Kolmogorov X-Ray" browser app (`web/index.html`).

use std::cell::RefCell;

use kol_core::archive::{
    decompress, disassemble_archive_channels_bounded, ArchiveError, ArchiveMode, DecompressLimits,
    LiftMode, HEADER_SIZE,
};
use kol_core::residual::ResidualError;
use kol_core::vm::VmError;

struct WasmState {
    in_buf: Vec<u8>,
    out_buf: Vec<u8>,
    meta_buf: Vec<u8>,
    disasm_buf: Vec<u8>,
}

thread_local! {
    static STATE: RefCell<WasmState> = const {
        RefCell::new(WasmState {
            in_buf: Vec::new(),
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

#[inline(never)]
fn push_kv_u64(out: &mut String, key: &str, v: u64) {
    out.push_str(key);
    push_u64(out, v);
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
fn push_error_str(out: &mut String, err: &ArchiveError) {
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
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_reset() {
    with_state(|st| {
        st.in_buf.clear();
        st.in_buf.shrink_to_fit();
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
pub extern "C" fn kol_decompress(max_output_bytes: usize) -> i32 {
    with_state(|st| {
    st.out_buf.clear();
    st.out_buf.shrink_to_fit();
    st.meta_buf.clear();
    st.disasm_buf.clear();

    let limits = DecompressLimits::with_max_output(max_output_bytes);
    // BUG-NEW-SEC-08: Always enforce decompress limits FIRST; only disassemble after header/memory limits pass
    // (or for bounded VM-trap inspection inside max_output_bytes, capped at 4,096 instructions total).
    let result = decompress(&st.in_buf, limits);
    let allow_disasm = match &result {
        Ok(_) => true,
        Err(ArchiveError::Vm(_)) | Err(ArchiveError::ChecksumMismatch) => true,
        Err(_) => false,
    };
    let disasm_res = if allow_disasm {
        disassemble_archive_channels_bounded(&st.in_buf, limits.max_output_bytes, 4096)
    } else {
        Ok(Vec::new())
    };
    st.in_buf.clear();
    st.in_buf.shrink_to_fit();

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
            json.push_str("{\"ok\":false,\"error\":\"");
            push_error_str(&mut json, &err);
            json.push_str("\"}");
            st.meta_buf = json.into_bytes();
            -1
        }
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
