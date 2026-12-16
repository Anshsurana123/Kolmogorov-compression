#![no_std]
#![forbid(unsafe_code)]

extern crate alloc;

pub mod archive;
pub mod bbans;
pub mod disasm;
pub mod framed;
pub mod kolvec;
pub mod progressive;
pub mod query;
pub mod residual;
pub mod table;
pub mod varint;
pub mod vm;


#[cfg(test)]
mod tests;
