//! Minimal WebAssembly bridge for pure `#![no_std]` `kol-core` (zero `wasm-bindgen`, tiny C_wasm!).
//!
//! Exports a minimal linear-memory C ABI consumed by both Node.js (`verify_wasm_parity.mjs`)
//! and the zero-server "Kolmogorov X-Ray" browser app (`web/index.html`).

use std::cell::RefCell;

use kol_core::archive::{
    decompress, ArchiveMode, DecompressLimits, LiftMode, HEADER_SIZE,
};

// Single-threaded Wasm state holder (wasm32 without atomics is strictly single-threaded).
struct WasmState {
    in_buf: Vec<u8>,
    out_buf: Vec<u8>,
    meta_buf: Vec<u8>,
}

struct SyncCell(RefCell<WasmState>);
unsafe impl Sync for SyncCell {}

static STATE: SyncCell = SyncCell(RefCell::new(WasmState {
    in_buf: Vec::new(),
    out_buf: Vec::new(),
    meta_buf: Vec::new(),
}));

fn hex_bytes(bytes: &[u8]) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut s = String::with_capacity(bytes.len() * 2);
    for &b in bytes {
        s.push(HEX[(b >> 4) as usize] as char);
        s.push(HEX[(b & 0x0F) as usize] as char);
    }
    s
}

#[no_mangle]
pub extern "C" fn kol_prepare_input(len: usize) -> *mut u8 {
    let mut st = STATE.0.borrow_mut();
    st.in_buf.clear();
    st.in_buf.resize(len, 0);
    st.in_buf.as_mut_ptr()
}

#[no_mangle]
pub extern "C" fn kol_decompress(max_output_bytes: usize) -> i32 {
    let mut st = STATE.0.borrow_mut();
    st.out_buf.clear();
    st.meta_buf.clear();

    let limits = DecompressLimits {
        max_output_bytes,
        max_fuel_per_channel: None,
        max_scratch_words: 4096,
    };

    match decompress(&st.in_buf, limits) {
        Ok((decoded, summary)) => {
            let mode_str = match summary.mode {
                ArchiveMode::RawFallback => "RAW_FALLBACK",
                ArchiveMode::ProgramResidual => "PROGRAM_RESIDUAL",
            };
            let lift_str = match summary.lift {
                LiftMode::None => "none",
                LiftMode::FixedStride => "stride",
                LiftMode::CsvSchema => "csv",
            };
            let total_fuel: u64 = summary.channels.iter().map(|c| c.fuel_used).sum();
            let mut ch_json = String::from("[");
            for (idx, c) in summary.channels.iter().enumerate() {
                if idx > 0 {
                    ch_json.push(',');
                }
                ch_json.push_str(&format!(
                    "{{\"ch\":{},\"len\":{},\"elem_width\":{},\"prog_bytes\":{},\"residual_bytes\":{},\"codec\":\"{}\",\"fuel_used\":{}}}",
                    idx,
                    c.channel_len,
                    c.elem_width,
                    c.prog_bytes,
                    c.residual_bytes,
                    c.residual_codec.name(),
                    c.fuel_used
                ));
            }
            ch_json.push(']');

            let json = format!(
                "{{\"ok\":true,\"version\":{},\"mode\":\"{}\",\"lift\":\"{}\",\"num_channels\":{},\"original_size\":{},\"archive_size\":{},\"header_bytes\":{},\"prog_bytes\":{},\"residual_bytes\":{},\"total_fuel\":{},\"sha256\":\"{}\",\"channels\":{}}}",
                summary.version,
                mode_str,
                lift_str,
                summary.num_channels,
                summary.original_size,
                summary.archive_size,
                HEADER_SIZE,
                summary.total_prog_bytes,
                summary.total_residual_bytes,
                total_fuel,
                hex_bytes(&summary.sha256),
                ch_json
            );
            st.out_buf = decoded;
            st.meta_buf = json.into_bytes();
            0
        }
        Err(err) => {
            let json = format!("{{\"ok\":false,\"error\":\"{:?}\"}}", err);
            st.meta_buf = json.into_bytes();
            -1
        }
    }
}

#[no_mangle]
pub extern "C" fn kol_out_ptr() -> *const u8 {
    STATE.0.borrow().out_buf.as_ptr()
}

#[no_mangle]
pub extern "C" fn kol_out_len() -> usize {
    STATE.0.borrow().out_buf.len()
}

#[no_mangle]
pub extern "C" fn kol_meta_ptr() -> *const u8 {
    STATE.0.borrow().meta_buf.as_ptr()
}

#[no_mangle]
pub extern "C" fn kol_meta_len() -> usize {
    STATE.0.borrow().meta_buf.len()
}
