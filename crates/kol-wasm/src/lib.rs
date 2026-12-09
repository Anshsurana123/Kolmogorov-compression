#![deny(unsafe_code)]

//! Minimal WebAssembly bridge for pure `#![no_std]` `kol-core` (zero `wasm-bindgen`, zero `unsafe` blocks/impls,
//! zero `core::fmt` bloat — keeps `C_wasm_minimal` tiny!).
//!
//! Exports a minimal linear-memory C ABI consumed by both Node.js (`verify_wasm_parity.mjs`, `fuzz_wasm.mjs`)
//! and the zero-server "Kolmogorov X-Ray" browser app (`web/index.html`).

use std::cell::RefCell;

use kol_core::archive::{
    decompress, disassemble_archive_channels, ArchiveError, ArchiveMode, DecompressLimits,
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

fn with_state<R>(f: impl FnOnce(&mut WasmState) -> R) -> R {
    STATE.with(|cell| f(&mut cell.borrow_mut()))
}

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

fn push_error_str(out: &mut String, err: &ArchiveError) {
    match err {
        ArchiveError::TruncatedHeader => out.push_str("TruncatedHeader"),
        ArchiveError::InvalidMagic => out.push_str("InvalidMagic"),
        ArchiveError::UnsupportedVersion(v) => {
            out.push_str("UnsupportedVersion(");
            push_u64(out, *v as u64);
            out.push(')');
        }
        ArchiveError::UnsupportedMode(m) => {
            out.push_str("UnsupportedMode(");
            push_u64(out, *m as u64);
            out.push(')');
        }
        ArchiveError::UnsupportedLift(l) => {
            out.push_str("UnsupportedLift(");
            push_u64(out, *l as u64);
            out.push(')');
        }
        ArchiveError::InvalidHeaderField => out.push_str("InvalidHeaderField"),
        ArchiveError::InvalidChannelCount(c) => {
            out.push_str("InvalidChannelCount(");
            push_u64(out, *c as u64);
            out.push(')');
        }
        ArchiveError::OutputLimitExceeded { declared, limit } => {
            out.push_str("OutputLimitExceeded { declared: ");
            push_u64(out, *declared);
            out.push_str(", limit: ");
            push_u64(out, *limit as u64);
            out.push_str(" }");
        }
        ArchiveError::MemoryLimitExceeded { required, limit } => {
            out.push_str("MemoryLimitExceeded { required: ");
            push_u64(out, *required as u64);
            out.push_str(", limit: ");
            push_u64(out, *limit as u64);
            out.push_str(" }");
        }
        ArchiveError::TruncatedPayload => out.push_str("TruncatedPayload"),
        ArchiveError::TrailingBytes => out.push_str("TrailingBytes"),
        ArchiveError::SizeMismatch => out.push_str("SizeMismatch"),
        ArchiveError::ChecksumMismatch => out.push_str("ChecksumMismatch"),
        ArchiveError::Vm(ve) => {
            out.push_str("Vm(");
            match ve {
                VmError::InvalidOpcode(op) => {
                    out.push_str("InvalidOpcode(");
                    push_u64(out, *op as u64);
                    out.push(')');
                }
                VmError::InvalidRegister(r) => {
                    out.push_str("InvalidRegister(");
                    push_u64(out, *r as u64);
                    out.push(')');
                }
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
                ResidualError::InvalidElemWidth(w) => {
                    out.push_str("InvalidElemWidth(");
                    push_u64(out, *w as u64);
                    out.push(')');
                }
                ResidualError::LengthMismatch => out.push_str("LengthMismatch"),
                ResidualError::UnsupportedCodec(c) => {
                    out.push_str("UnsupportedCodec(");
                    push_u64(out, *c as u64);
                    out.push(')');
                }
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
    with_state(|st| {
        st.out_buf.clear();
        st.out_buf.shrink_to_fit();
        st.disasm_buf.clear();
        st.disasm_buf.shrink_to_fit();
        st.in_buf.clear();
        st.in_buf.resize(len, 0);
        st.in_buf.as_mut_ptr()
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
    let disasm_res = disassemble_archive_channels(&st.in_buf);
    let result = decompress(&st.in_buf, limits);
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
            json.push_str("{\"ok\":true,\"version\":");
            push_u64(&mut json, summary.version as u64);
            json.push_str(",\"mode\":\"");
            json.push_str(mode_str);
            json.push_str("\",\"lift\":\"");
            json.push_str(lift_str);
            json.push_str("\",\"num_channels\":");
            push_u64(&mut json, summary.num_channels as u64);
            json.push_str(",\"original_size\":");
            push_u64(&mut json, summary.original_size as u64);
            json.push_str(",\"archive_size\":");
            push_u64(&mut json, summary.archive_size as u64);
            json.push_str(",\"header_bytes\":");
            push_u64(&mut json, HEADER_SIZE as u64);
            json.push_str(",\"prog_bytes\":");
            push_u64(&mut json, summary.total_prog_bytes as u64);
            json.push_str(",\"residual_bytes\":");
            push_u64(&mut json, summary.total_residual_bytes as u64);
            json.push_str(",\"total_fuel\":");
            push_u64(&mut json, total_fuel);
            json.push_str(",\"sha256\":\"");
            push_hex(&mut json, &summary.sha256);
            json.push_str("\",\"channels\":[");

            for (idx, c) in summary.channels.iter().enumerate() {
                if idx > 0 {
                    json.push(',');
                }
                json.push_str("{\"ch\":");
                push_u64(&mut json, idx as u64);
                json.push_str(",\"len\":");
                push_u64(&mut json, c.channel_len as u64);
                json.push_str(",\"elem_width\":");
                push_u64(&mut json, c.elem_width as u64);
                json.push_str(",\"prog_bytes\":");
                push_u64(&mut json, c.prog_bytes as u64);
                json.push_str(",\"residual_bytes\":");
                push_u64(&mut json, c.residual_bytes as u64);
                json.push_str(",\"codec\":\"");
                json.push_str(c.residual_codec.name());
                json.push_str("\",\"fuel_used\":");
                push_u64(&mut json, c.fuel_used);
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
    with_state(|st| st.out_buf.as_ptr())
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_out_len() -> usize {
    with_state(|st| st.out_buf.len())
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_meta_ptr() -> *const u8 {
    with_state(|st| st.meta_buf.as_ptr())
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_meta_len() -> usize {
    with_state(|st| st.meta_buf.len())
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_disasm_ptr() -> *const u8 {
    with_state(|st| st.disasm_buf.as_ptr())
}

#[allow(unsafe_code)]
#[no_mangle]
pub extern "C" fn kol_disasm_len() -> usize {
    with_state(|st| st.disasm_buf.len())
}
