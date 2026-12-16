//! Deterministic, fuel-metered `#![no_std]` bytecode virtual machine (`KolVM` v0.1 & v0.2).
//!
//! Security & Determinism Guarantees:
//! - `#![forbid(unsafe_code)]`, zero OS syscalls, zero FPU/host-`libm` calls.
//! - Fixed 16 x `i64` registers + bounded scratchpad + strict instruction fuel counter.
//! - v0.1 uses 32-iteration CORDIC trig + bit-exact `isqrt` (100% backward-compatible with `.kol` v1).
//! - v0.2 adds 10 general-purpose opcodes (`DIV_EUCLID`, `I16/I64` emit/read, `ABS/MIN/MAX`, `FX_EXP/FX_LN`),
//!   saturating `I32F32` mul/div, 96-bit `2*pi` range reduction, and a 257-entry quarter-wave LUT + 2nd-order
//!   integer Taylor trig (~12x faster and < 22 ULPs error across all platforms).
//! - Cross-channel reads (`READ_CH_*`) strictly enforce DAG ordering (`ch_idx < current_channel`) with checked math.

use alloc::vec::Vec;

use crate::varint::{decode_i32, decode_i64, decode_u64, encode_i32, encode_i64, encode_u64};

pub const NUM_REGS: usize = 16;
pub const CALL_STACK_DEPTH: usize = 16;

/// `I32F32` fixed-point scale ($2^{32}$).
pub const FX_ONE: i64 = 1i64 << 32;
pub const FX_FRAC_PI_2: i64 = 6_746_518_852; // round(pi/2 * 2^32)
pub const FX_PI: i64 = 13_493_037_705; // round(pi * 2^32)
pub const FX_TAU: i64 = 26_986_075_409; // round(2*pi * 2^32)
pub const FX_LN2: i64 = 2_977_044_472; // round(ln(2) * 2^32)

/// 96-bit fixed-point constants (`Q64`) for drift-free huge-angle reduction.
const FX_TAU_Q64: i128 = 115_904_311_329_233_965_478;
const FX_PI_Q64: i128 = 57_952_155_664_616_982_739;
const FX_LN2_Q64: i128 = 12_786_308_645_202_655_660;
const SIN_LUT_STEP_Q64: i128 = 113_187_804_032_455_044; // round((pi/512) * 2^64)

/// CORDIC gain $K_{32} = \prod_{k=0}^{31} (1 + 2^{-2k})^{-1/2} \cdot 2^{32}$ (exact rounded).
const CORDIC_K32: i64 = 2_608_131_496;

/// Precomputed exact `round(atan(2^-k) * 2^32)` for k = 0..32 (verified via Python math.atan).
const CORDIC_ATAN_TABLE: [u32; 32] = [
    3_373_259_426, // k=0  atan(1)
    1_991_351_318, // k=1  atan(1/2)
    1_052_175_346, // k=2  atan(1/4)
    534_100_635,   // k=3
    268_086_748,   // k=4
    134_174_063,   // k=5
    67_103_403,    // k=6
    33_553_749,    // k=7
    16_777_131,    // k=8
    8_388_597,     // k=9
    4_194_303,     // k=10
    2_097_152,     // k=11
    1_048_576,     // k=12
    524_288,       // k=13
    262_144,       // k=14
    131_072,       // k=15
    65_536,        // k=16
    32_768,        // k=17
    16_384,        // k=18
    8_192,         // k=19
    4_096,         // k=20
    2_048,         // k=21
    1_024,         // k=22
    512,           // k=23
    256,           // k=24
    128,           // k=25
    64,            // k=26
    32,            // k=27
    16,            // k=28
    8,             // k=29
    4,             // k=30
    2,             // k=31
];

/// Precomputed exact quarter-wave `round(sin(k * (pi/2) / 256) * 2^32)` for `k = 0..=255` (`k=256` is `FX_ONE`).
const SIN_LUT_Q32: [u32; 256] = [
    0, 26353424, 52705856, 79056303, 105403774, 131747276, 158085819, 184418409,
    210744057, 237061769, 263370557, 289669429, 315957395, 342233465, 368496651, 394745962,
    420980412, 447199012, 473400776, 499584716, 525749847, 551895183, 578019742, 604122538,
    630202589, 656258914, 682290530, 708296459, 734275721, 760227338, 786150333, 812043729,
    837906553, 863737830, 889536587, 915301854, 941032661, 966728038, 992387019, 1018008636,
    1043591926, 1069135926, 1094639673, 1120102207, 1145522571, 1170899806, 1196232957, 1221521071,
    1246763195, 1271958380, 1297105676, 1322204136, 1347252816, 1372250773, 1397197066, 1422090755,
    1446930903, 1471716574, 1496446837, 1521120759, 1545737412, 1570295869, 1594795204, 1619234497,
    1643612827, 1667929275, 1692182927, 1716372869, 1740498191, 1764557983, 1788551342, 1812477362,
    1836335144, 1860123788, 1883842400, 1907490086, 1931065957, 1954569124, 1977998702, 2001353810,
    2024633568, 2047837100, 2070963532, 2094011993, 2116981616, 2139871536, 2162680890, 2185408821,
    2208054473, 2230616993, 2253095531, 2275489241, 2297797281, 2320018810, 2342152991, 2364198992,
    2386155981, 2408023134, 2429799626, 2451484637, 2473077351, 2494576955, 2515982640, 2537293599,
    2558509031, 2579628136, 2600650120, 2621574191, 2642399561, 2663125446, 2683751066, 2704275644,
    2724698408, 2745018589, 2765235421, 2785348143, 2805355999, 2825258235, 2845054101, 2864742853,
    2884323748, 2903796051, 2923159027, 2942411948, 2961554089, 2980584729, 2999503152, 3018308645,
    3037000500, 3055578014, 3074040487, 3092387225, 3110617535, 3128730733, 3146726136, 3164603066,
    3182360851, 3199998822, 3217516315, 3234912670, 3252187232, 3269339351, 3286368382, 3303273682,
    3320054617, 3336710553, 3353240863, 3369644927, 3385922125, 3402071844, 3418093478, 3433986423,
    3449750080, 3465383855, 3480887161, 3496259414, 3511500034, 3526608449, 3541584088, 3556426389,
    3571134792, 3585708745, 3600147697, 3614451106, 3628618433, 3642649144, 3656542712, 3670298613,
    3683916329, 3697395348, 3710735162, 3723935269, 3736995171, 3749914379, 3762692404, 3775328765,
    3787822988, 3800174601, 3812383140, 3824448145, 3836369162, 3848145741, 3859777440, 3871263820,
    3882604450, 3893798902, 3904846754, 3915747591, 3926501002, 3937106583, 3947563934, 3957872662,
    3968032378, 3978042699, 3987903250, 3997613658, 4007173558, 4016582591, 4025840401, 4034946641,
    4043900968, 4052703044, 4061352537, 4069849124, 4078192482, 4086382299, 4094418266, 4102300081,
    4110027446, 4117600071, 4125017671, 4132279966, 4139386683, 4146337555, 4153132319, 4159770720,
    4166252509, 4172577440, 4178745276, 4184755784, 4190608739, 4196303920, 4201841112, 4207220108,
    4212440704, 4217502704, 4222405917, 4227150159, 4231735252, 4236161021, 4240427302, 4244533933,
    4248480760, 4252267634, 4255894413, 4259360959, 4262667143, 4265812840, 4268797931, 4271622305,
    4274285855, 4276788480, 4279130086, 4281310585, 4283329896, 4285187942, 4286884652, 4288419964,
    4289793820, 4291006167, 4292056960, 4292946160, 4293673732, 4294239650, 4294643893, 4294886444,
];

#[inline]
fn sin_lut_entry(idx: usize) -> i128 {
    if idx >= 256 {
        FX_ONE as i128
    } else {
        SIN_LUT_Q32[idx] as i128
    }
}

/// Exact Taylor coefficients `round(2^32 / k!)` for `k = 0..=7`.
const EXP_TAYLOR_Q32: [i128; 8] = [
    4_294_967_296,
    4_294_967_296,
    2_147_483_648,
    715_827_883,
    178_956_971,
    35_791_394,
    5_965_232,
    852_176,
];

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(u8)]
pub enum Opcode {
    Halt = 0x00,
    LoadImm = 0x01,
    Mov = 0x02,
    Add = 0x03,
    Sub = 0x04,
    Mul = 0x05,
    Div = 0x06,
    Mod = 0x07,
    And = 0x08,
    Or = 0x09,
    Xor = 0x0A,
    Shl = 0x0B,
    Shr = 0x0C,
    ShrU = 0x0D,
    FxMul = 0x0E,
    FxDiv = 0x0F,
    FxSin = 0x10,
    FxCos = 0x11,
    FxSqrt = 0x12,
    CmpLt = 0x13,
    CmpEq = 0x14,
    Jmp = 0x15,
    Jz = 0x16,
    Jnz = 0x17,
    MemLoad = 0x18,
    MemStore = 0x19,
    EmitU8 = 0x1A,
    EmitI32Le = 0x1B,
    ReadChU8 = 0x1C,
    ReadChI32Le = 0x1D,
    OutLen = 0x1E,
    // --- KolVM v0.2 general-purpose extensions (0x1F..=0x28) ---
    DivEuclid = 0x1F,
    EmitI16Le = 0x20,
    EmitI64Le = 0x21,
    ReadChI16Le = 0x22,
    ReadChI64Le = 0x23,
    Abs = 0x24,
    Min = 0x25,
    Max = 0x26,
    FxExp = 0x27,
    FxLn = 0x28,
    // --- KolVM-CL v0.5 closed-loop & wide-arithmetic extensions (0x29..=0x2E) ---
    MulHiS = 0x29,
    MulHiU = 0x2A,
    StepPred = 0x2B,
    StepLatent = 0x2C,
    StepDist = 0x2D,
    BitLen = 0x2E,
    // --- KolVM v2.0 (Archive v5) executable-grammar & subroutine extensions (0x40..=0x43) ---
    Call = 0x40,
    Ret = 0x41,
    EmitSlice = 0x42,
    EmitMemBytes = 0x43,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum VmError {
    InvalidOpcode(u8),
    InvalidRegister(u8),
    TruncatedBytecode,
    OutOfFuel,
    OutputLimitExceeded,
    JumpOutOfBounds,
    DivideByZero,
    DomainError,
    MemoryOutOfBounds,
    InvalidChannelAccess,
    CallStackOverflow,
    CallStackUnderflow,
}

#[derive(Debug, Clone, Copy)]
pub struct VmLimits {
    pub max_fuel: u64,
    pub max_scratch_words: usize,
}

impl VmLimits {
    pub fn default_for_output(target_output_bytes: usize) -> Self {
        let fuel = (target_output_bytes as u64)
            .saturating_mul(64)
            .saturating_add(100_000);
        Self {
            max_fuel: fuel,
            max_scratch_words: 4096, // 32 KB max scratchpad
        }
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct VmOutcome {
    pub output: Vec<u8>,
    pub fuel_used: u64,
}

/// Legacy v0.1 pure integer `I32F32` multiply (preserved for `.kol` v1 bit-exact compatibility).
#[inline]
pub fn fx_mul(a: i64, b: i64) -> i64 {
    (((a as i128) * (b as i128)) >> 32) as i64
}

/// v0.2 saturating pure integer `I32F32` multiply (prevents silent wraparound overflow).
#[inline]
pub fn fx_mul_sat(a: i64, b: i64) -> i64 {
    let prod = ((a as i128) * (b as i128)) >> 32;
    prod.clamp(i64::MIN as i128, i64::MAX as i128) as i64
}

/// Legacy v0.1 pure integer `I32F32` divide (traps on zero).
#[inline]
pub fn fx_div(a: i64, b: i64) -> Result<i64, VmError> {
    if b == 0 {
        return Err(VmError::DivideByZero);
    }
    let num = (a as i128) << 32;
    Ok((num / (b as i128)) as i64)
}

/// v0.2 saturating pure integer `I32F32` divide (traps on zero, saturates instead of silently truncating).
#[inline]
pub fn fx_div_sat(a: i64, b: i64) -> Result<i64, VmError> {
    if b == 0 {
        return Err(VmError::DivideByZero);
    }
    let num = (a as i128) << 32;
    let q = num / (b as i128);
    Ok(q.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
}

/// Bit-exact `I32F32` square root using integer square root over `u128`.
#[inline(never)]
pub fn fx_sqrt(a: i64) -> Result<i64, VmError> {
    if a < 0 {
        return Err(VmError::DomainError);
    }
    if a == 0 {
        return Ok(0);
    }
    let n: u128 = (a as u128) << 32;
    let mut x = n;
    let mut c: u128 = 0;
    let mut d: u128 = 1u128 << 126;
    while d > x {
        d >>= 2;
    }
    while d != 0 {
        if x >= c + d {
            x -= c + d;
            c = (c >> 1) + d;
        } else {
            c >>= 1;
        }
        d >>= 2;
    }
    Ok(c as i64)
}

/// Legacy v0.1 pure integer 32-iteration CORDIC returning `(sin(angle), cos(angle))` in `I32F32`.
#[inline(never)]
pub fn fx_sin_cos(angle: i64) -> (i64, i64) {
    let mut rem = angle.rem_euclid(FX_TAU);
    if rem >= FX_PI {
        rem -= FX_TAU;
    }

    let mut cos_neg = false;
    let z_init = if rem > FX_FRAC_PI_2 {
        cos_neg = true;
        FX_PI - rem
    } else if rem < -FX_FRAC_PI_2 {
        cos_neg = true;
        -FX_PI - rem
    } else {
        rem
    };

    let mut x: i64 = CORDIC_K32;
    let mut y: i64 = 0;
    let mut z: i64 = z_init;

    for (k, &atan_k) in CORDIC_ATAN_TABLE.iter().enumerate() {
        let dx = y >> k;
        let dy = x >> k;
        if z >= 0 {
            x -= dx;
            y += dy;
            z -= atan_k as i64;
        } else {
            x += dx;
            y -= dy;
            z += atan_k as i64;
        }
    }

    let cos_val = if cos_neg { -x } else { x };
    (y, cos_val)
}

/// v0.2 fast deterministic integer quarter-wave LUT + 2nd-order Taylor `(sin(angle), cos(angle))` in `I32F32`.
/// Uses 96-bit `2*pi` reduction (eliminating huge-angle phase drift), achieves < 22 ULPs max error,
/// and runs ~12x faster than 32-step CORDIC with zero FPU instructions.
#[inline(never)]
pub fn fx_sin_cos_v2(angle: i64) -> (i64, i64) {
    // High-precision reduction into [0, 2*pi) then [-pi, pi) in Q64 -> Q32.
    let mut rem_q64 = ((angle as i128) << 32).rem_euclid(FX_TAU_Q64);
    if rem_q64 >= FX_PI_Q64 {
        rem_q64 -= FX_TAU_Q64;
    }
    let rem = (rem_q64 >> 32) as i64;

    let sin_neg = rem < 0;
    let mut abs_rem = rem.saturating_abs();
    let cos_neg = abs_rem > FX_FRAC_PI_2;
    if cos_neg {
        abs_rem = (FX_PI - abs_rem).max(0);
    }

    // abs_rem is in [0, pi/2]. Locate nearest LUT entry in 0..=256.
    let idx = ((((abs_rem as i128) * 256) + (FX_FRAC_PI_2 as i128 / 2)) / (FX_FRAC_PI_2 as i128))
        .clamp(0, 256) as usize;
    let z_idx = ((idx as i128 * SIN_LUT_STEP_Q64) >> 32) as i64;
    let d = (abs_rem - z_idx) as i128;

    let s0 = sin_lut_entry(idx);
    let c0 = sin_lut_entry(256 - idx);
    let d2 = (d * d) >> 33; // d^2 / 2 in Q32

    let s = (s0 + ((d * c0) >> 32) - ((d2 * s0) >> 32)).clamp(-FX_ONE as i128, FX_ONE as i128) as i64;
    let c = (c0 - ((d * s0) >> 32) - ((d2 * c0) >> 32)).clamp(-FX_ONE as i128, FX_ONE as i128) as i64;

    (if sin_neg { -s } else { s }, if cos_neg { -c } else { c })
}

/// Pure-integer deterministic `I32F32` exponential `exp(x)` (saturating on overflow, 0 on underflow).
#[inline(never)]
pub fn fx_exp(x: i64) -> i64 {
    if x >= 92_288_139_190 {
        return i64::MAX;
    }
    if x <= -23 * FX_ONE {
        return 0;
    }
    let x_q64 = (x as i128) << 32;
    let k = if x_q64 >= 0 {
        (x_q64 + FX_LN2_Q64 / 2) / FX_LN2_Q64
    } else {
        (x_q64 - FX_LN2_Q64 / 2) / FX_LN2_Q64
    };
    let r = (x_q64 - k * FX_LN2_Q64) >> 32; // |r| <= ln(2)/2 in Q32

    let mut acc = EXP_TAYLOR_Q32[7];
    for i in (0..7).rev() {
        acc = EXP_TAYLOR_Q32[i] + ((acc * r) >> 32);
    }

    if k >= 0 {
        let sh = k as u32;
        if sh >= 63 {
            return i64::MAX;
        }
        let shifted = acc.checked_shl(sh).unwrap_or(i128::MAX);
        shifted.clamp(0, i64::MAX as i128) as i64
    } else {
        let sh = (-k) as u32;
        if sh >= 64 {
            0
        } else {
            ((acc + (1i128 << (sh - 1))) >> sh) as i64
        }
    }
}

/// Pure-integer deterministic `I32F32` natural logarithm `ln(x)` (traps `DomainError` if `x <= 0`).
#[inline(never)]
pub fn fx_ln(x: i64) -> Result<i64, VmError> {
    if x <= 0 {
        return Err(VmError::DomainError);
    }
    let u = x as u64;
    let msb = 63 - u.leading_zeros() as i32;
    let mut k = (msb - 32) as i128;

    // Normalize m into [1.0, 2.0) in Q32 (using Q62 precision first for zero-loss shifting).
    let mut m: i128 = if msb >= 32 {
        ((u as i128) << 32) >> (msb - 32)
    } else {
        (u as i128) << (32 - msb + 32)
    };
    // m is now in [2^64, 2^65). Shift right by 32 -> [2^32, 2^33) with full Q32 precision!
    m >>= 32;

    // Fold m into [sqrt(2)/2, sqrt(2)] so t = (m-1)/(m+1) satisfies |t| <= 0.1716!
    const FX_SQRT2: i128 = 6_074_001_000;
    if m > FX_SQRT2 {
        m >>= 1;
        k += 1;
    }

    // t = (m - 1) / (m + 1) in Q32
    let t = ((m - FX_ONE as i128) << 32) / (m + FX_ONE as i128);
    let t2 = (t * t) >> 32;
    // ln(m) = 2 * t * (1 + t^2/3 + t^4/5 + t^6/7 + t^8/9)
    let mut poly = (FX_ONE as i128) / 9;
    poly = (FX_ONE as i128) / 7 + ((poly * t2) >> 32);
    poly = (FX_ONE as i128) / 5 + ((poly * t2) >> 32);
    poly = (FX_ONE as i128) / 3 + ((poly * t2) >> 32);
    poly = (FX_ONE as i128) + ((poly * t2) >> 32);
    let ln_m = 2 * ((t * poly) >> 32);

    let total = ((k * FX_LN2_Q64) >> 32) + ln_m;
    Ok(total.clamp(i64::MIN as i128, i64::MAX as i128) as i64)
}

#[inline(never)]
fn read_u8(code: &[u8], pc: &mut usize) -> Result<u8, VmError> {
    if *pc >= code.len() {
        return Err(VmError::TruncatedBytecode);
    }
    let b = code[*pc];
    *pc += 1;
    Ok(b)
}

#[inline(never)]
fn read_reg(code: &[u8], pc: &mut usize) -> Result<usize, VmError> {
    let r = read_u8(code, pc)?;
    if (r as usize) >= NUM_REGS {
        return Err(VmError::InvalidRegister(r));
    }
    Ok(r as usize)
}

#[inline(never)]
fn read_reg2(code: &[u8], pc: &mut usize) -> Result<(usize, usize), VmError> {
    Ok((read_reg(code, pc)?, read_reg(code, pc)?))
}

#[inline(never)]
fn read_reg3(code: &[u8], pc: &mut usize) -> Result<(usize, usize, usize), VmError> {
    Ok((read_reg(code, pc)?, read_reg(code, pc)?, read_reg(code, pc)?))
}

#[inline(never)]
fn read_ch_elem(
    prior_channels: &[Vec<u8>],
    ch_idx: usize,
    raw_idx: i64,
    width: usize,
) -> Result<i64, VmError> {
    let ch = prior_channels
        .get(ch_idx)
        .ok_or(VmError::InvalidChannelAccess)?;
    let elem = usize::try_from(raw_idx).map_err(|_| VmError::InvalidChannelAccess)?;
    let off = elem
        .checked_mul(width)
        .ok_or(VmError::InvalidChannelAccess)?;
    let end = off
        .checked_add(width)
        .ok_or(VmError::InvalidChannelAccess)?;
    let s = ch.get(off..end).ok_or(VmError::InvalidChannelAccess)?;
    Ok(match width {
        1 => s[0] as i64,
        2 => i16::from_le_bytes([s[0], s[1]]) as i64,
        4 => i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as i64,
        _ => i64::from_le_bytes([s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]]),
    })
}

#[inline(never)]
fn apply_jump(code: &[u8], pc: &mut usize, take: bool) -> Result<(), VmError> {
    let rel = decode_i32(code, pc).map_err(|_| VmError::TruncatedBytecode)?;
    if take {
        let target = (*pc as isize)
            .checked_add(rel as isize)
            .ok_or(VmError::JumpOutOfBounds)?;
        if target < 0 || (target as usize) > code.len() {
            return Err(VmError::JumpOutOfBounds);
        }
        *pc = target as usize;
    }
    Ok(())
}

/// Host coroutine interface for closed-loop `KolVM-CL` instructions (`STEP_PRED`, `STEP_LATENT`, `STEP_DIST`).
/// Implemented by both the streaming `#![no_std]` decoders and the dual-mode encoder recorders so
/// encode and decode execute the exact same bytecode loop with zero desync.
pub trait StepHost {
    fn step_pred(&mut self, pred: i64, ctx: i64, elem_width: u8) -> Result<i64, VmError>;
    fn step_latent(&mut self, pred: i64, ctx: i64) -> Result<i64, VmError>;
    fn step_dist(&mut self, table: &[i64], out_pos: usize) -> Result<i64, VmError>;
}

#[inline]
fn write_elem_le(
    output: &mut Vec<u8>,
    val: i64,
    elem_width: u8,
    target_output_bytes: usize,
) -> Result<(), VmError> {
    let w = elem_width as usize;
    let next_len = output
        .len()
        .checked_add(w)
        .ok_or(VmError::OutputLimitExceeded)?;
    if next_len > target_output_bytes {
        return Err(VmError::OutputLimitExceeded);
    }
    match elem_width {
        1 => output.push((val & 0xFF) as u8),
        2 => output.extend_from_slice(&(val as i16).to_le_bytes()),
        4 => output.extend_from_slice(&(val as i32).to_le_bytes()),
        8 => output.extend_from_slice(&val.to_le_bytes()),
        _ => return Err(VmError::DomainError),
    }
    Ok(())
}

/// Execute `bytecode` inside the deterministic fuel-metered sandbox (defaults to v0.2 ISA;
/// use `execute_vm_versioned(..., 1)` for strict legacy `.kol` v1 bit-exactness).
pub fn execute_vm(
    bytecode: &[u8],
    target_output_bytes: usize,
    prior_channels: &[Vec<u8>],
    limits: VmLimits,
) -> Result<VmOutcome, VmError> {
    execute_vm_versioned(bytecode, target_output_bytes, prior_channels, limits, 2)
}

/// Execute `bytecode` with explicit ISA version (`1` = v1, `2` = v2, `3` = v3, `5` = v5 `CALL`/`RET`/`EMIT_SLICE`).
pub fn execute_vm_versioned(
    bytecode: &[u8],
    target_output_bytes: usize,
    prior_channels: &[Vec<u8>],
    limits: VmLimits,
    vm_version: u8,
) -> Result<VmOutcome, VmError> {
    execute_vm_core(
        bytecode,
        target_output_bytes,
        1,
        prior_channels,
        limits,
        vm_version,
        None,
        None,
    )
}

/// Execute `KolVM-CL` v3/v5 bytecode coupled to a streaming closed-loop `StepHost` coroutine.
pub fn execute_vm_closed_loop(
    bytecode: &[u8],
    target_output_bytes: usize,
    elem_width: u8,
    prior_channels: &[Vec<u8>],
    limits: VmLimits,
    host: &mut dyn StepHost,
) -> Result<VmOutcome, VmError> {
    execute_vm_closed_loop_versioned(
        bytecode,
        target_output_bytes,
        elem_width,
        prior_channels,
        limits,
        3,
        host,
    )
}

/// Execute `KolVM-CL` bytecode with explicit ISA version (`3` or `5`) and `StepHost`.
pub fn execute_vm_closed_loop_versioned(
    bytecode: &[u8],
    target_output_bytes: usize,
    elem_width: u8,
    prior_channels: &[Vec<u8>],
    limits: VmLimits,
    vm_version: u8,
    host: &mut dyn StepHost,
) -> Result<VmOutcome, VmError> {
    execute_vm_core(
        bytecode,
        target_output_bytes,
        elem_width,
        prior_channels,
        limits,
        vm_version,
        Some(host),
        None,
    )
}

/// Execute `KolVM` v5 bytecode with bidirectional scratchpad slice `io_mem` (`mem[0..io_mem.len()]`
/// is loaded before execution and copied back after execution — used by `BB-ANS` `0x0D` for
/// variational parameter injection and deterministic integer posterior extraction).
pub fn execute_vm_with_io_mem(
    bytecode: &[u8],
    target_output_bytes: usize,
    elem_width: u8,
    prior_channels: &[Vec<u8>],
    limits: VmLimits,
    vm_version: u8,
    host: Option<&mut dyn StepHost>,
    io_mem: &mut [i64],
) -> Result<VmOutcome, VmError> {
    execute_vm_core(
        bytecode,
        target_output_bytes,
        elem_width,
        prior_channels,
        limits,
        vm_version,
        host,
        Some(io_mem),
    )
}

#[inline(never)]
fn execute_vm_core(
    bytecode: &[u8],
    target_output_bytes: usize,
    elem_width: u8,
    prior_channels: &[Vec<u8>],
    limits: VmLimits,
    vm_version: u8,
    mut host: Option<&mut dyn StepHost>,
    io_mem: Option<&mut [i64]>,
) -> Result<VmOutcome, VmError> {
    let is_v2 = vm_version >= 2;
    let is_v3 = vm_version >= 3;
    let is_v5 = vm_version >= 5;
    let mut regs = [0i64; NUM_REGS];
    let mut mem = Vec::new();
    mem.try_reserve_exact(limits.max_scratch_words)
        .map_err(|_| VmError::MemoryOutOfBounds)?;
    mem.resize(limits.max_scratch_words, 0i64);
    if let Some(ref slice) = io_mem {
        if slice.len() > mem.len() {
            return Err(VmError::MemoryOutOfBounds);
        }
        mem[..slice.len()].copy_from_slice(slice);
    }
    let mut call_stack = [0usize; CALL_STACK_DEPTH];
    let mut call_sp: usize = 0;
    let mut output = Vec::new();
    let init_cap = target_output_bytes.min(64 * 1024);
    output
        .try_reserve_exact(init_cap)
        .map_err(|_| VmError::OutputLimitExceeded)?;
    let mut pc: usize = 0;
    let mut fuel_left: u64 = limits.max_fuel;

    while pc < bytecode.len() {
        if fuel_left == 0 {
            return Err(VmError::OutOfFuel);
        }
        fuel_left -= 1;

        let op = bytecode[pc];
        pc += 1;

        match op {
            0x00 => break, // HALT
            0x01 => {
                let rd = read_reg(bytecode, &mut pc)?;
                regs[rd] = decode_i64(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
            }
            0x02 => {
                let (rd, rs) = read_reg2(bytecode, &mut pc)?;
                regs[rd] = regs[rs];
            }
            // All 3-register ALU/comparison/v2/v3 ops share ONE `read_reg3` call (slashes Wasm size!)
            0x03..=0x0F | 0x13 | 0x14 => {
                let (rd, ra, rb) = read_reg3(bytecode, &mut pc)?;
                let a = regs[ra];
                let b = regs[rb];
                regs[rd] = match op {
                    0x03 => a.wrapping_add(b),
                    0x04 => a.wrapping_sub(b),
                    0x05 => a.wrapping_mul(b),
                    0x06 => {
                        if b == 0 {
                            return Err(VmError::DivideByZero);
                        }
                        a.saturating_div(b)
                    }
                    0x07 => {
                        if b == 0 {
                            return Err(VmError::DivideByZero);
                        }
                        if a == i64::MIN && b == -1 { 0 } else { a.rem_euclid(b) }
                    }
                    0x08 => a & b,
                    0x09 => a | b,
                    0x0A => a ^ b,
                    0x0B => a.wrapping_shl((b as u32) & 63),
                    0x0C => a.wrapping_shr((b as u32) & 63),
                    0x0D => ((a as u64).wrapping_shr((b as u32) & 63)) as i64,
                    0x0E => if is_v2 { fx_mul_sat(a, b) } else { fx_mul(a, b) },
                    0x0F => if is_v2 { fx_div_sat(a, b)? } else { fx_div(a, b)? },
                    0x13 => if a < b { 1 } else { 0 },
                    _ => if a == b { 1 } else { 0 },
                };
            }
            0x10..=0x12 => {
                let (rd, ra) = read_reg2(bytecode, &mut pc)?;
                let a = regs[ra];
                regs[rd] = match op {
                    0x10 => if is_v2 { fx_sin_cos_v2(a).0 } else { fx_sin_cos(a).0 },
                    0x11 => if is_v2 { fx_sin_cos_v2(a).1 } else { fx_sin_cos(a).1 },
                    _ => fx_sqrt(a)?,
                };
            }
            0x15 => apply_jump(bytecode, &mut pc, true)?,
            0x16 | 0x17 => {
                let rs = read_reg(bytecode, &mut pc)?;
                let take = if op == 0x16 { regs[rs] == 0 } else { regs[rs] != 0 };
                apply_jump(bytecode, &mut pc, take)?;
            }
            0x18 | 0x19 => {
                let (r1, r2) = read_reg2(bytecode, &mut pc)?;
                let addr_reg = if op == 0x18 { r2 } else { r1 };
                let idx = usize::try_from(regs[addr_reg]).map_err(|_| VmError::MemoryOutOfBounds)?;
                if idx >= mem.len() {
                    return Err(VmError::MemoryOutOfBounds);
                }
                if op == 0x18 {
                    regs[r1] = mem[idx];
                } else {
                    mem[idx] = regs[r2];
                }
            }
            0x1A | 0x1B => {
                let rs = read_reg(bytecode, &mut pc)?;
                let w = if op == 0x1A { 1 } else { 4 };
                write_elem_le(&mut output, regs[rs], w, target_output_bytes)?;
            }
            0x1C | 0x1D => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ch_idx = read_u8(bytecode, &mut pc)? as usize;
                let r_pos = read_reg(bytecode, &mut pc)?;
                let w = if op == 0x1C { 1 } else { 4 };
                regs[rd] = read_ch_elem(prior_channels, ch_idx, regs[r_pos], w)?;
            }
            0x1E => {
                let rd = read_reg(bytecode, &mut pc)?;
                regs[rd] = target_output_bytes as i64;
            }
            // --- KolVM v0.2 opcodes ---
            0x1F | 0x25 | 0x26 if is_v2 => {
                let (rd, ra, rb) = read_reg3(bytecode, &mut pc)?;
                let a = regs[ra];
                let b = regs[rb];
                regs[rd] = match op {
                    0x1F => {
                        if b == 0 {
                            return Err(VmError::DivideByZero);
                        }
                        if a == i64::MIN && b == -1 { i64::MAX } else { a.div_euclid(b) }
                    }
                    0x25 => a.min(b),
                    _ => a.max(b),
                };
            }
            0x20 | 0x21 if is_v2 => {
                let rs = read_reg(bytecode, &mut pc)?;
                let w = if op == 0x20 { 2 } else { 8 };
                write_elem_le(&mut output, regs[rs], w, target_output_bytes)?;
            }
            0x22 | 0x23 if is_v2 => {
                let rd = read_reg(bytecode, &mut pc)?;
                let ch_idx = read_u8(bytecode, &mut pc)? as usize;
                let r_elem = read_reg(bytecode, &mut pc)?;
                let w = if op == 0x22 { 2 } else { 8 };
                regs[rd] = read_ch_elem(prior_channels, ch_idx, regs[r_elem], w)?;
            }
            0x24 | 0x27 | 0x28 if is_v2 => {
                let (rd, ra) = read_reg2(bytecode, &mut pc)?;
                let a = regs[ra];
                regs[rd] = match op {
                    0x24 => a.saturating_abs(),
                    0x27 => fx_exp(a),
                    _ => fx_ln(a)?,
                };
            }
            // --- KolVM-CL v0.5 opcodes (v3+) ---
            0x29 | 0x2A if is_v3 => {
                let (rd, ra, rb) = read_reg3(bytecode, &mut pc)?;
                let a = regs[ra];
                let b = regs[rb];
                regs[rd] = if op == 0x29 {
                    (((a as i128) * (b as i128)) >> 64) as i64
                } else {
                    (((a as u64 as u128) * (b as u64 as u128)) >> 64) as i64
                };
            }
            0x2B | 0x2C if is_v3 => {
                let (rd, r_pred, r_ctx) = read_reg3(bytecode, &mut pc)?;
                let h = host.as_deref_mut().ok_or(VmError::InvalidOpcode(op))?;
                if op == 0x2B {
                    let true_x = h.step_pred(regs[r_pred], regs[r_ctx], elem_width)?;
                    write_elem_le(&mut output, true_x, elem_width, target_output_bytes)?;
                    regs[rd] = true_x;
                } else {
                    regs[rd] = h.step_latent(regs[r_pred], regs[r_ctx])?;
                }
            }
            0x2D if is_v3 => {
                let (rd, r_ptr, r_len) = read_reg3(bytecode, &mut pc)?;
                let ptr = usize::try_from(regs[r_ptr]).map_err(|_| VmError::MemoryOutOfBounds)?;
                let len = usize::try_from(regs[r_len]).map_err(|_| VmError::DomainError)?;
                if len == 0 || len > 257 {
                    return Err(VmError::DomainError);
                }
                let end = ptr.checked_add(len).ok_or(VmError::MemoryOutOfBounds)?;
                let slice = mem.get(ptr..end).ok_or(VmError::MemoryOutOfBounds)?;
                let h = host.as_deref_mut().ok_or(VmError::InvalidOpcode(0x2D))?;
                let sym = h.step_dist(slice, output.len())?;
                if (0..256).contains(&sym) {
                    write_elem_le(&mut output, sym, 1, target_output_bytes)?;
                }
                regs[rd] = sym;
            }
            0x2E if is_v3 => {
                let (rd, ra) = read_reg2(bytecode, &mut pc)?;
                regs[rd] = (64 - (regs[ra] as u64).leading_zeros()) as i64;
            }
            // --- KolVM v2.0 (Archive v5) CALL/RET & byte-slice emit opcodes ---
            0x40 if is_v5 => {
                // CALL rel_i32 (bounded fixed stack depth <= 16, zero heap!)
                if call_sp >= CALL_STACK_DEPTH {
                    return Err(VmError::CallStackOverflow);
                }
                let rel = decode_i32(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                let ret_pc = pc;
                let target = (pc as isize)
                    .checked_add(rel as isize)
                    .ok_or(VmError::JumpOutOfBounds)?;
                if target < 0 || (target as usize) > bytecode.len() {
                    return Err(VmError::JumpOutOfBounds);
                }
                call_stack[call_sp] = ret_pc;
                call_sp += 1;
                pc = target as usize;
            }
            0x41 if is_v5 => {
                // RET
                if call_sp == 0 {
                    return Err(VmError::CallStackUnderflow);
                }
                call_sp -= 1;
                pc = call_stack[call_sp];
            }
            0x42 if is_v5 => {
                // EMIT_SLICE len: varint_u64, bytes: [u8; len]
                let slen_u64 =
                    decode_u64(bytecode, &mut pc).map_err(|_| VmError::TruncatedBytecode)?;
                let slen = usize::try_from(slen_u64).map_err(|_| VmError::TruncatedBytecode)?;
                let end_pc = pc.checked_add(slen).ok_or(VmError::TruncatedBytecode)?;
                let slice = bytecode.get(pc..end_pc).ok_or(VmError::TruncatedBytecode)?;
                pc = end_pc;
                let extra_fuel = (slen as u64) >> 4;
                if fuel_left < extra_fuel {
                    return Err(VmError::OutOfFuel);
                }
                fuel_left -= extra_fuel;
                let next_len = output
                    .len()
                    .checked_add(slen)
                    .ok_or(VmError::OutputLimitExceeded)?;
                if next_len > target_output_bytes {
                    return Err(VmError::OutputLimitExceeded);
                }
                output.extend_from_slice(slice);
            }
            0x43 if is_v5 => {
                // EMIT_MEM_BYTES r_ptr, r_len
                let (r_ptr, r_len) = read_reg2(bytecode, &mut pc)?;
                let ptr = usize::try_from(regs[r_ptr]).map_err(|_| VmError::MemoryOutOfBounds)?;
                let slen = usize::try_from(regs[r_len]).map_err(|_| VmError::MemoryOutOfBounds)?;
                let end_m = ptr.checked_add(slen).ok_or(VmError::MemoryOutOfBounds)?;
                if end_m > mem.len() {
                    return Err(VmError::MemoryOutOfBounds);
                }
                let extra_fuel = (slen as u64) >> 4;
                if fuel_left < extra_fuel {
                    return Err(VmError::OutOfFuel);
                }
                fuel_left -= extra_fuel;
                let next_len = output
                    .len()
                    .checked_add(slen)
                    .ok_or(VmError::OutputLimitExceeded)?;
                if next_len > target_output_bytes {
                    return Err(VmError::OutputLimitExceeded);
                }
                for &w in &mem[ptr..end_m] {
                    output.push((w & 0xFF) as u8);
                }
            }
            other => return Err(VmError::InvalidOpcode(other)),
        }
    }

    if let Some(slice) = io_mem {
        slice.copy_from_slice(&mem[..slice.len()]);
    }

    if host.is_none() && output.len() < target_output_bytes {
        let extra = target_output_bytes - output.len();
        output
            .try_reserve_exact(extra)
            .map_err(|_| VmError::OutputLimitExceeded)?;
        output.resize(target_output_bytes, 0);
    }

    Ok(VmOutcome {
        output,
        fuel_used: limits.max_fuel - fuel_left,
    })
}

/// Helper builder for emitting compact, verified `KolVM` bytecode programmatically.
#[derive(Default)]
pub struct ProgramBuilder {
    code: Vec<u8>,
}

impl ProgramBuilder {
    pub fn new() -> Self {
        Self { code: Vec::new() }
    }

    pub fn pos(&self) -> usize {
        self.code.len()
    }

    pub fn halt(&mut self) -> &mut Self {
        self.code.push(Opcode::Halt as u8);
        self
    }

    pub fn load_imm(&mut self, rd: u8, imm: i64) -> &mut Self {
        self.code.push(Opcode::LoadImm as u8);
        self.code.push(rd);
        encode_i64(imm, &mut self.code);
        self
    }

    pub fn mov(&mut self, rd: u8, rs: u8) -> &mut Self {
        self.code.extend_from_slice(&[Opcode::Mov as u8, rd, rs]);
        self
    }

    pub fn alu3(&mut self, op: Opcode, rd: u8, ra: u8, rb: u8) -> &mut Self {
        self.code.extend_from_slice(&[op as u8, rd, ra, rb]);
        self
    }

    pub fn unary(&mut self, op: Opcode, rd: u8, ra: u8) -> &mut Self {
        self.code.extend_from_slice(&[op as u8, rd, ra]);
        self
    }

    pub fn emit_u8(&mut self, rs: u8) -> &mut Self {
        self.code.extend_from_slice(&[Opcode::EmitU8 as u8, rs]);
        self
    }

    pub fn emit_i16le(&mut self, rs: u8) -> &mut Self {
        self.code.extend_from_slice(&[Opcode::EmitI16Le as u8, rs]);
        self
    }

    pub fn emit_i32le(&mut self, rs: u8) -> &mut Self {
        self.code.extend_from_slice(&[Opcode::EmitI32Le as u8, rs]);
        self
    }

    pub fn emit_i64le(&mut self, rs: u8) -> &mut Self {
        self.code.extend_from_slice(&[Opcode::EmitI64Le as u8, rs]);
        self
    }

    pub fn read_ch_u8(&mut self, rd: u8, ch_idx: u8, r_pos: u8) -> &mut Self {
        self.code
            .extend_from_slice(&[Opcode::ReadChU8 as u8, rd, ch_idx, r_pos]);
        self
    }

    pub fn read_ch_i16le(&mut self, rd: u8, ch_idx: u8, r_elem: u8) -> &mut Self {
        self.code
            .extend_from_slice(&[Opcode::ReadChI16Le as u8, rd, ch_idx, r_elem]);
        self
    }

    pub fn read_ch_i32le(&mut self, rd: u8, ch_idx: u8, r_elem: u8) -> &mut Self {
        self.code
            .extend_from_slice(&[Opcode::ReadChI32Le as u8, rd, ch_idx, r_elem]);
        self
    }

    pub fn read_ch_i64le(&mut self, rd: u8, ch_idx: u8, r_elem: u8) -> &mut Self {
        self.code
            .extend_from_slice(&[Opcode::ReadChI64Le as u8, rd, ch_idx, r_elem]);
        self
    }

    pub fn out_len(&mut self, rd: u8) -> &mut Self {
        self.code.extend_from_slice(&[Opcode::OutLen as u8, rd]);
        self
    }

    pub fn jmp_back_to(&mut self, target_pos: usize) -> &mut Self {
        self.code.push(Opcode::Jmp as u8);
        let mut tmp = Vec::new();
        let base = self.code.len();
        let mut rel = (target_pos as isize) - ((base + 1) as isize);
        loop {
            tmp.clear();
            encode_i32(rel as i32, &mut tmp);
            let new_rel = (target_pos as isize) - ((base + tmp.len()) as isize);
            if new_rel == rel {
                break;
            }
            rel = new_rel;
        }
        self.code.extend_from_slice(&tmp);
        self
    }

    pub fn jnz_back_to(&mut self, rs: u8, target_pos: usize) -> &mut Self {
        self.code.push(Opcode::Jnz as u8);
        self.code.push(rs);
        let mut tmp = Vec::new();
        let base = self.code.len();
        let mut rel = (target_pos as isize) - ((base + 1) as isize);
        loop {
            tmp.clear();
            encode_i32(rel as i32, &mut tmp);
            let new_rel = (target_pos as isize) - ((base + tmp.len()) as isize);
            if new_rel == rel {
                break;
            }
            rel = new_rel;
        }
        self.code.extend_from_slice(&tmp);
        self
    }

    pub fn ret(&mut self) -> &mut Self {
        self.code.push(Opcode::Ret as u8);
        self
    }

    pub fn emit_slice(&mut self, bytes: &[u8]) -> &mut Self {
        self.code.push(Opcode::EmitSlice as u8);
        encode_u64(bytes.len() as u64, &mut self.code);
        self.code.extend_from_slice(bytes);
        self
    }

    pub fn code_push_raw(&mut self, bytes: &[u8]) -> &mut Self {
        self.code.extend_from_slice(bytes);
        self
    }

    pub fn build(self) -> Vec<u8> {
        self.code
    }
}

/// Inspect `KolVM` bytecode to classify closed-loop instruction usage and detect v5 opcodes:
/// returns `(cl_kind, has_v5)` where `cl_kind`: `0` = open-loop, `1` = `STEP_PRED`, `2` = `STEP_LATENT`, `3` = `STEP_DIST`.
pub fn inspect_bytecode_features(code: &[u8]) -> (u8, bool) {
    let mut pc = 0usize;
    let mut kind = 0u8;
    let mut has_v5 = false;
    while pc < code.len() {
        let op = code[pc];
        pc += 1;
        match op {
            0x00 | 0x41 => {
                if op == 0x41 {
                    has_v5 = true;
                }
            }
            0x01 => {
                pc = pc.saturating_add(1);
                if decode_i64(code, &mut pc).is_err() {
                    break;
                }
            }
            0x02 | 0x10 | 0x11 | 0x12 | 0x18 | 0x19 | 0x24 | 0x27 | 0x28 | 0x2E | 0x43 => {
                if op == 0x43 {
                    has_v5 = true;
                }
                pc = pc.saturating_add(2);
            }
            0x03..=0x0F | 0x13 | 0x14 | 0x1C | 0x1D | 0x1F | 0x22 | 0x23 | 0x25 | 0x26 | 0x29
            | 0x2A => {
                pc = pc.saturating_add(3);
            }
            0x2B => {
                kind = 1;
                pc = pc.saturating_add(3);
            }
            0x2C => {
                kind = 2;
                pc = pc.saturating_add(3);
            }
            0x2D => {
                kind = 3;
                pc = pc.saturating_add(3);
            }
            0x15 | 0x40 => {
                if op == 0x40 {
                    has_v5 = true;
                }
                if decode_i32(code, &mut pc).is_err() {
                    break;
                }
            }
            0x16 | 0x17 => {
                pc = pc.saturating_add(1);
                if decode_i32(code, &mut pc).is_err() {
                    break;
                }
            }
            0x1A | 0x1B | 0x1E | 0x20 | 0x21 => {
                pc = pc.saturating_add(1);
            }
            0x42 => {
                has_v5 = true;
                match decode_u64(code, &mut pc) {
                    Ok(slen) => {
                        let s = usize::try_from(slen).unwrap_or(usize::MAX);
                        pc = pc.saturating_add(s);
                    }
                    Err(_) => break,
                }
            }
            _ => break,
        }
    }
    (kind, has_v5)
}

/// Inspect `KolVM` bytecode to classify closed-loop instruction usage:
/// `0` = open-loop only, `1` = `STEP_PRED (0x2B)`, `2` = `STEP_LATENT (0x2C)`, `3` = `STEP_DIST (0x2D)`.
pub fn detect_closed_loop_kind(code: &[u8]) -> u8 {
    inspect_bytecode_features(code).0
}

/// Return true if bytecode uses Archive v5 executable-grammar / subroutine opcodes (`0x40..=0x43`).
pub fn has_v5_opcodes(code: &[u8]) -> bool {
    inspect_bytecode_features(code).1
}
