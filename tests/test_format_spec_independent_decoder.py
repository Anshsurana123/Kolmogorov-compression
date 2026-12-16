"""Clean-room independent Python reference decoder written strictly from `spec/FORMAT.md`!

Proves `.kol` v1 & v2 (v0.3) wire formats are 100% self-contained and unambiguously specified:
decodes real archives emitted by Rust `kol-cli` WITHOUT calling `kol-cli` or `kol_wasm.wasm`,
and asserts 100% bit-exact SHA-256 parity across ALL 4 modes, ALL 5 lifters, ALL 8 residual
codecs (including |delta| > 500 escapes, width in {1,2,4,8}, ZigZag Zstd filters 0..=8),
and ALL 41 KolVM v1/v2 opcodes (including FX_SIN/FX_COS/FX_EXP/FX_LN/FX_SQRT)!
"""

from __future__ import annotations

import hashlib
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import zstandard as zstd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "python"))

from kol.asm import Asm, Op, emit_lcg_u64, emit_poly, to_fx
from kol.bridge import find_kol_cli, pack_file
from kol.compressor import compress_file_classical

RANS_L = 1 << 23
RANS_SCALE = 4096
MASK64 = (1 << 64) - 1
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1

FX_ONE = 1 << 32
FX_FRAC_PI_2 = 6_746_518_852
FX_PI = 13_493_037_705
FX_TAU = 26_986_075_409
FX_TAU_Q64 = 115_904_311_329_233_965_478
FX_PI_Q64 = 57_952_155_664_616_982_739
FX_LN2_Q64 = 12_786_308_645_202_655_660
SIN_LUT_STEP_Q64 = 113_187_804_032_455_044
CORDIC_K32 = 2_608_131_496

CORDIC_ATAN_TABLE = [
    3_373_259_426, 1_991_351_318, 1_052_175_346, 534_100_635,
    268_086_748, 134_174_063, 67_103_403, 33_553_749,
    16_777_131, 8_388_597, 4_194_303, 2_097_152,
    1_048_576, 524_288, 262_144, 131_072,
    65_536, 32_768, 16_384, 8_192,
    4_096, 2_048, 1_024, 512,
    256, 128, 64, 32,
    16, 8, 4, 2,
]

SIN_LUT_Q32 = [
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
]

EXP_TAYLOR_Q32 = [
    4_294_967_296, 4_294_967_296, 2_147_483_648, 715_827_883,
    178_956_971, 35_791_394, 5_965_232, 852_176,
]


def _s64(x: int) -> int:
    x &= MASK64
    return x - (1 << 64) if x >= (1 << 63) else x


def _clamp_i64(x: int) -> int:
    return max(I64_MIN, min(I64_MAX, x))


def _trunc_div(a: int, b: int) -> int:
    q = abs(a) // abs(b)
    return -q if (a < 0) ^ (b < 0) else q


def _wrap_signed(val: int, width: int) -> int:
    bits = width * 8
    mask = (1 << bits) - 1
    v = val & mask
    return v - (1 << bits) if v >= (1 << (bits - 1)) else v


def _dec_u64(buf: bytes, pos: int) -> tuple[int, int]:
    v = 0
    sh = 0
    while True:
        b = buf[pos]
        pos += 1
        v |= (b & 0x7F) << sh
        if not (b & 0x80):
            return v, pos
        sh += 7


def _unzigzag(u: int) -> int:
    return (u >> 1) ^ -(u & 1)


def _dec_i64(buf: bytes, pos: int) -> tuple[int, int]:
    u, pos = _dec_u64(buf, pos)
    return _s64(_unzigzag(u)), pos


def _dec_i32(buf: bytes, pos: int) -> tuple[int, int]:
    u, pos = _dec_u64(buf, pos)
    return _unzigzag(u), pos


# ==================== EXACT INTEGER FIXED-POINT MATH (v1 & v2) ====================


def _fx_sqrt(a: int) -> int:
    assert a >= 0
    if a == 0:
        return 0
    x = a << 32
    c = 0
    d = 1 << 126
    while d > x:
        d >>= 2
    while d != 0:
        if x >= c + d:
            x -= c + d
            c = (c >> 1) + d
        else:
            c >>= 1
        d >>= 2
    return _s64(c)


def _fx_sin_cos_v1(angle: int) -> tuple[int, int]:
    rem = angle % FX_TAU
    if rem >= FX_PI:
        rem -= FX_TAU
    cos_neg = False
    if rem > FX_FRAC_PI_2:
        cos_neg = True
        z_init = FX_PI - rem
    elif rem < -FX_FRAC_PI_2:
        cos_neg = True
        z_init = -FX_PI - rem
    else:
        z_init = rem
    x = CORDIC_K32
    y = 0
    z = z_init
    for k, atan_k in enumerate(CORDIC_ATAN_TABLE):
        dx = y >> k
        dy = x >> k
        if z >= 0:
            x -= dx
            y += dy
            z -= atan_k
        else:
            x += dx
            y -= dy
            z += atan_k
    return _s64(y), _s64(-x if cos_neg else x)


def _fx_sin_cos_v2(angle: int) -> tuple[int, int]:
    rem_q64 = (angle << 32) % FX_TAU_Q64
    if rem_q64 >= FX_PI_Q64:
        rem_q64 -= FX_TAU_Q64
    rem = _s64(rem_q64 >> 32)
    sin_neg = rem < 0
    abs_rem = I64_MAX if rem == I64_MIN else abs(rem)
    cos_neg = abs_rem > FX_FRAC_PI_2
    if cos_neg:
        abs_rem = max(0, FX_PI - abs_rem)
    idx = max(0, min(256, _trunc_div(abs_rem * 256 + _trunc_div(FX_FRAC_PI_2, 2), FX_FRAC_PI_2)))
    z_idx = _s64((idx * SIN_LUT_STEP_Q64) >> 32)
    d = abs_rem - z_idx
    s0 = FX_ONE if idx >= 256 else SIN_LUT_Q32[idx]
    c0 = FX_ONE if (256 - idx) >= 256 else SIN_LUT_Q32[256 - idx]
    d2 = (d * d) >> 33
    s = max(-FX_ONE, min(FX_ONE, s0 + ((d * c0) >> 32) - ((d2 * s0) >> 32)))
    c = max(-FX_ONE, min(FX_ONE, c0 - ((d * s0) >> 32) - ((d2 * c0) >> 32)))
    return (-s if sin_neg else s), (-c if cos_neg else c)


def _fx_exp(x: int) -> int:
    if x >= 92_288_139_190:
        return I64_MAX
    if x <= -23 * FX_ONE:
        return 0
    x_q64 = x << 32
    if x_q64 >= 0:
        k = _trunc_div(x_q64 + FX_LN2_Q64 // 2, FX_LN2_Q64)
    else:
        k = _trunc_div(x_q64 - FX_LN2_Q64 // 2, FX_LN2_Q64)
    r = (x_q64 - k * FX_LN2_Q64) >> 32
    acc = EXP_TAYLOR_Q32[7]
    for i in range(6, -1, -1):
        acc = EXP_TAYLOR_Q32[i] + ((acc * r) >> 32)
    if k >= 0:
        if k >= 63:
            return I64_MAX
        return max(0, min(I64_MAX, acc << k))
    sh = -k
    if sh >= 64:
        return 0
    return _s64((acc + (1 << (sh - 1))) >> sh)


def _fx_ln(x: int) -> int:
    assert x > 0
    msb = x.bit_length() - 1
    k = msb - 32
    if msb >= 32:
        m = (x << 32) >> (msb - 32)
    else:
        m = x << (32 - msb + 32)
    m >>= 32
    if m > 6_074_001_000:
        m >>= 1
        k += 1
    t = _trunc_div((m - FX_ONE) << 32, m + FX_ONE)
    t2 = (t * t) >> 32
    poly = FX_ONE // 9
    poly = FX_ONE // 7 + ((poly * t2) >> 32)
    poly = FX_ONE // 5 + ((poly * t2) >> 32)
    poly = FX_ONE // 3 + ((poly * t2) >> 32)
    poly = FX_ONE + ((poly * t2) >> 32)
    ln_m = 2 * ((t * poly) >> 32)
    total = ((k * FX_LN2_Q64) >> 32) + ln_m
    return _clamp_i64(total)


# ==================== rANS & ZSTD HELPERS ====================


def _rans_decode_core(payload: bytes, pos: int, out_len: int, freqs: list[int]) -> bytes:
    assert sum(freqs) == RANS_SCALE
    cum = [0] * 256
    slot_to_sym = [0] * RANS_SCALE
    run = 0
    for s, f in enumerate(freqs):
        if f > 0:
            cum[s] = run
            for sl in range(run, run + f):
                slot_to_sym[sl] = s
            run += f
    state = struct.unpack_from("<I", payload, pos)[0]
    pos += 4
    assert state >= RANS_L
    out = bytearray(out_len)
    for i in range(out_len):
        slot = state & (RANS_SCALE - 1)
        sym = slot_to_sym[slot]
        out[i] = sym
        state = freqs[sym] * (state >> 12) + (slot - cum[sym])
        while state < RANS_L:
            state = (state << 8) | payload[pos]
            pos += 1
    assert state == RANS_L and pos == len(payload), "rANS state or trailing bytes mismatch"
    return bytes(out)


def _rans_decode_v1(payload: bytes) -> bytes:
    pos = 0
    out_len, pos = _dec_u64(payload, pos)
    if out_len == 0:
        assert pos == len(payload)
        return b""
    active = struct.unpack_from("<H", payload, pos)[0]
    pos += 2
    freqs = [0] * 256
    for _ in range(active):
        sym = payload[pos]
        f = struct.unpack_from("<H", payload, pos + 1)[0]
        pos += 3
        freqs[sym] = f
    return _rans_decode_core(payload, pos, out_len, freqs)


def _rans_decode_compact(payload: bytes) -> bytes:
    pos = 0
    out_len, pos = _dec_u64(payload, pos)
    if out_len == 0:
        assert pos == len(payload)
        return b""
    active = payload[pos] + 1
    pos += 1
    freqs = [0] * 256
    prev_s = -1
    for _ in range(active):
        gap = payload[pos]
        pos += 1
        sym = prev_s + 1 + gap
        fm1, pos = _dec_u64(payload, pos)
        freqs[sym] = fm1 + 1
        prev_s = sym
    return _rans_decode_core(payload, pos, out_len, freqs)


def _zstd_decompress_exact(payload: bytes, max_out: int) -> bytes:
    dctx = zstd.ZstdDecompressor()
    reader = dctx.stream_reader(payload)
    out = reader.read(max_out + 1)
    assert len(out) <= max_out
    # Verify exact single-frame consumption with zero trailing bytes
    obj = dctx.decompressobj()
    out2 = obj.decompress(payload)
    assert obj.eof and obj.unused_data == b"", f"Trailing zstd bytes: {len(obj.unused_data)}"
    assert out2 == out
    return out2


# ==================== FULL 47-OPCODE CLEAN-ROOM KOLVM / KOLVM-CL ====================


class _ClRansHost:
    """Clean-room independent decoder for v3 0x08 (CL_ADAPTIVE_RICE_RANS) & 0x09 (CL_MULTI_CTX_RANS)."""

    def __init__(self, is_rice: bool, payload: bytes, elem_width: int) -> None:
        self.is_rice = is_rice
        self.elem_width = elem_width
        pos = 0
        flags = payload[pos]
        pos += 1
        if is_rice:
            assert (flags & 0x80) == 0
            self.scale_shift = flags & 0x0F
            self.direct_k = bool(flags & 0x10)
            self.has_exc = bool(flags & 0x20)
            self.is_latent = bool(flags & 0x40)
            num_ctx = 2
        else:
            assert (flags & 0xC0) == 0
            self.scale_shift = 0
            self.direct_k = False
            self.has_exc = bool(flags & 0x10)
            self.is_latent = bool(flags & 0x20)
            num_ctx = (flags & 0x0F) + 1
        self.streams: list[bytes] = []
        self.ptrs: list[int] = [0] * num_ctx
        for _ in range(num_ctx):
            ln, pos = _dec_u64(payload, pos)
            sl = payload[pos : pos + ln]
            pos += ln
            self.streams.append(_rans_decode_compact(sl) if ln > 0 else b"")
        self.ov_bytes = b""
        self.ov_pos = 0
        if is_rice or self.is_latent or elem_width > 1:
            ov_mode = payload[pos]
            pos += 1
            if ov_mode != 0:
                ov_len, pos = _dec_u64(payload, pos)
                ov_sl = payload[pos : pos + ov_len]
                pos += ov_len
                self.ov_bytes = ov_sl if ov_mode == 1 else _rans_decode_compact(ov_sl)
        self.lsb_data = b""
        self.lsb_pos = 0
        self.lsb_acc = 0
        self.lsb_bits = 0
        if is_rice:
            lsb_len, pos = _dec_u64(payload, pos)
            self.lsb_data = payload[pos : pos + lsb_len]
            pos += lsb_len
        self.exc_slice = payload[pos:]
        if not self.has_exc:
            assert len(self.exc_slice) == 0

    def _read_bits(self, k: int) -> int:
        if k == 0:
            return 0
        out = 0
        ob = 0
        rem = k
        while rem > 0:
            if self.lsb_bits == 0:
                self.lsb_acc = self.lsb_data[self.lsb_pos]
                self.lsb_pos += 1
                self.lsb_bits = 8
            take = min(rem, self.lsb_bits)
            out |= (self.lsb_acc & ((1 << take) - 1)) << ob
            self.lsb_acc >>= take
            self.lsb_bits -= take
            ob += take
            rem -= take
        return out

    def _next_zz(self, ctx: int) -> int:
        if self.is_rice:
            eff = max(0, ctx) >> self.scale_shift
            if self.direct_k:
                k = min(62, eff)
            elif eff <= 1:
                k = 0
            else:
                k = min(62, eff.bit_length() - 1)
            idx = 0 if k == 0 else 1
            q_sym = self.streams[idx][self.ptrs[idx]]
            self.ptrs[idx] += 1
            assert q_sym <= 15
            if q_sym < 15:
                q = q_sym
            else:
                ov, self.ov_pos = _dec_u64(self.ov_bytes, self.ov_pos)
                q = 15 + ov
            rem = self._read_bits(k)
            return (q << k) | rem
        else:
            c = max(0, min(len(self.streams) - 1, ctx))
            b = self.streams[c][self.ptrs[c]]
            self.ptrs[c] += 1
            if (not self.is_latent and self.elem_width == 1) or b < 255:
                return b
            ov, self.ov_pos = _dec_u64(self.ov_bytes, self.ov_pos)
            return 255 + ov

    def step_pred(self, pred: int, ctx: int, elem_width: int) -> int:
        zz = self._next_zz(ctx)
        r = _wrap_signed(_unzigzag(zz), elem_width)
        return _wrap_signed(pred + r, elem_width)

    def step_latent(self, pred: int, ctx: int) -> int:
        zz = self._next_zz(ctx)
        r = _s64((zz >> 1) ^ -(zz & 1))
        return _s64(pred + r)

    def finish(self, output: bytearray) -> None:
        for s, p in zip(self.streams, self.ptrs):
            assert p == len(s)
        assert self.ov_pos == len(self.ov_bytes)
        if self.is_rice:
            assert self.lsb_pos == len(self.lsb_data) and self.lsb_acc == 0
        if self.has_exc:
            pos = 0
            n_exc, pos = _dec_u64(self.exc_slice, pos)
            w = self.elem_width
            idx = 0
            for k in range(n_exc):
                gap, pos = _dec_u64(self.exc_slice, pos)
                idx = gap if k == 0 else idx + 1 + gap
                output[idx * w : idx * w + w] = self.exc_slice[pos : pos + w]
                pos += w
            assert pos == len(self.exc_slice)


class _ClRangeDistHost:
    """Clean-room independent decoder for v3 0x0A (CL_RANGE_DIST / STEP_DIST)."""

    def __init__(self, payload: bytes) -> None:
        self.payload = payload
        if not payload:
            self.started = False
            self.pos = 0
            self.code = 0
            self.range = 0xFFFF_FFFF
        else:
            assert len(payload) >= 5 and payload[0] == 0
            self.started = True
            self.code = struct.unpack_from(">I", payload, 1)[0]
            self.pos = 5
            self.range = 0xFFFF_FFFF

    def step_dist(self, table: list[int]) -> int:
        assert self.started
        total = 0
        parsed = []
        for w in table:
            u = w & MASK64
            sym = u >> 32
            freq = u & 0xFFFF_FFFF
            assert sym <= 256 and freq > 0
            parsed.append((sym, freq))
            total += freq
        assert 0 < total <= 65536
        step = self.range // total
        target = self.code // step
        assert target < total
        cum = 0
        for sym, freq in parsed:
            if target < cum + freq:
                self.code = (self.code - cum * step) & 0xFFFF_FFFF
                self.range = (freq * step) & 0xFFFF_FFFF
                while self.range < (1 << 24):
                    self.code = ((self.code << 8) | self.payload[self.pos]) & 0xFFFF_FFFF
                    self.pos += 1
                    self.range = (self.range << 8) & 0xFFFF_FFFF
                return sym
            cum += freq
        raise AssertionError("range decode failed")

    def finish(self, _output: bytearray) -> None:
        assert self.pos == len(self.payload)


class _BbAnsRansStack:
    """Clean-room independent LIFO 12-bit rANS stack matching `spec/FORMAT.md` §3.13 (`0x0D CL_BB_ANS`)."""

    def __init__(self, state: int, buf: list[int], init_pad_bytes: int) -> None:
        assert RANS_L <= state < (RANS_L << 8)
        self.state = state
        self.buf = buf
        self.init_pad_bytes = init_pad_bytes

    def _renorm_pop(self) -> None:
        while self.state < RANS_L:
            assert self.buf, "BB-ANS stack underflow"
            b = self.buf.pop()
            self.state = ((self.state << 8) | b) & 0xFFFF_FFFF

    def push_cdf(self, start: int, freq: int) -> None:
        x_max = ((RANS_L >> 12) << 8) * freq
        while self.state >= x_max:
            self.buf.append(self.state & 0xFF)
            self.state >>= 8
        self.state = ((self.state // freq) << 12) + (self.state % freq) + start

    def pop_unif(self, n: int) -> int:
        assert 1 <= n <= 2048
        if n == 1:
            return 0
        slot = self.state & 4095
        sym = ((slot + 1) * n - 1) // 4096
        start = (sym * 4096) // n
        end = ((sym + 1) * 4096) // n
        freq = end - start
        self.state = freq * (self.state >> 12) + slot - start
        self._renorm_pop()
        return sym

    def push_unif(self, sym: int, n: int) -> None:
        assert 1 <= n <= 2048 and 0 <= sym < n
        if n == 1:
            return
        start = (sym * 4096) // n
        end = ((sym + 1) * 4096) // n
        self.push_cdf(start, end - start)

    def pop_table16(self, freqs: list[int], starts: list[int]) -> int:
        slot = self.state & 4095
        for s in range(16):
            st, fr = starts[s], freqs[s]
            if st <= slot < st + fr:
                self.state = fr * (self.state >> 12) + slot - st
                self._renorm_pop()
                return s
        raise AssertionError("table16 decode failed")

    @staticmethod
    def _geom_sf(q: int) -> tuple[int, int]:
        if q < 11:
            fr = 2048 >> q
            return 4096 - (fr << 1), fr
        return 4094, 2

    def pop_geom_tag(self) -> int:
        slot = self.state & 4095
        if slot >= 4094:
            q = 11
        else:
            rem = 4095 - slot
            q = 11 - (rem.bit_length() - 1)
        st, fr = self._geom_sf(q)
        self.state = fr * (self.state >> 12) + slot - st
        self._renorm_pop()
        return q

    def pop_laplace_i64(self, center: int, scale: int) -> int:
        s = max(1, min(2048, scale))
        q_tag = self.pop_geom_tag()
        r = self.pop_unif(s)
        if q_tag < 11:
            q = q_tag
        else:
            extra = 0
            mult = 1
            count = 0
            while True:
                nib = self.pop_unif(16)
                if nib == 15:
                    break
                extra += (nib + 1) * mult
                mult *= 15
                count += 1
                assert count <= 18
            q = 11 + extra
        u = q * s + r
        delta = (u >> 1) ^ -(u & 1)
        return _s64(center + delta)

    def push_laplace_i64(self, val: int, center: int, scale: int) -> None:
        s = max(1, min(2048, scale))
        delta = _s64(val - center)
        u = ((delta << 1) ^ (delta >> 63)) & MASK64
        q, r = divmod(u, s)
        if q >= 11:
            extra = q - 11
            nibs: list[int] = []
            while extra > 0:
                extra -= 1
                nibs.append(extra % 15)
                extra //= 15
            self.push_unif(15, 16)
            for nib in reversed(nibs):
                self.push_unif(nib, 16)
        self.push_unif(r, s)
        st, fr = self._geom_sf(min(q, 11))
        self.push_cdf(st, fr)

    def pop_rice_res(self, k: int, freqs: list[int], starts: list[int]) -> int:
        kc = min(k, 62)
        q_tag = self.pop_table16(freqs, starts)
        if q_tag < 15:
            q = q_tag
        else:
            extra = 0
            mult = 1
            count = 0
            while True:
                nib = self.pop_unif(16)
                if nib == 15:
                    break
                extra += (nib + 1) * mult
                mult *= 15
                count += 1
                assert count <= 18
            q = 15 + extra
        rem = 0
        rem_bits = kc
        shift = 0
        while rem_bits > 0:
            chunk = min(rem_bits, 8)
            v = self.pop_unif(1 << chunk)
            rem |= v << shift
            shift += chunk
            rem_bits -= chunk
        return (q << kc) | rem


class _BbAnsStepHost:
    def __init__(self, stack: _BbAnsRansStack, freqs: list[int], starts: list[int], scale_shift: int, direct_k: bool) -> None:
        self.stack = stack
        self.freqs = freqs
        self.starts = starts
        self.scale_shift = scale_shift
        self.direct_k = direct_k

    def step_pred(self, pred: int, ctx: int, elem_width: int) -> int:
        eff = max(0, ctx) >> (self.scale_shift & 0x0F)
        if self.direct_k:
            k = min(eff, 62)
        elif eff <= 1:
            k = 0
        else:
            k = min(eff.bit_length() - 1, 62)
        zz = self.stack.pop_rice_res(k, self.freqs, self.starts)
        max_u = (1 << (8 * elem_width)) - 1
        assert 0 <= zz <= max_u
        res = (zz >> 1) ^ -(zz & 1)
        raw = (pred + res) & max_u
        sign_bit = 1 << (8 * elem_width - 1)
        return raw - (1 << (8 * elem_width)) if raw >= sign_bit else raw

    def finish(self, _output: bytearray) -> None:
        pass


def _decode_bbans_channel_independent(
    pred_prog: bytes,
    res_bytes: bytes,
    ch_len: int,
    elem_width: int,
    prior_channels: list[bytes],
    scratch_words: int,
) -> bytes:
    """Clean-room independent `0x0D CL_BB_ANS` decoder matching `spec/FORMAT.md` §3.13."""
    assert elem_width in (1, 2, 4, 8) and ch_len % elem_width == 0
    total_elems = ch_len // elem_width
    assert total_elems > 0 and len(res_bytes) > 0
    pos = 0
    flags = res_bytes[pos]
    pos += 1
    assert (flags & ~0x3F) == 0
    scale_shift = flags & 0x0F
    direct_k = bool(flags & 0x10)
    disable_bitback = bool(flags & 0x20)

    num_params, pos = _dec_u64(res_bytes, pos)
    block_elems, pos = _dec_u64(res_bytes, pos)
    prior_scale, pos = _dec_u64(res_bytes, pos)
    post_scale, pos = _dec_u64(res_bytes, pos)
    init_pad_bytes, pos = _dec_u64(res_bytes, pos)
    assert 1 <= num_params <= 256 and block_elems >= 1
    assert 1 <= prior_scale <= 2048 and 1 <= post_scale <= 2048 and init_pad_bytes <= 1024

    freqs = [0] * 16
    starts = [0] * 16
    acc = 0
    for i in range(15):
        fm1, pos = _dec_u64(res_bytes, pos)
        f = fm1 + 1
        freqs[i] = f
        starts[i] = acc
        acc += f
    assert acc < 4096
    freqs[15] = 4096 - acc
    starts[15] = acc

    post_prog_len, pos = _dec_u64(res_bytes, pos)
    post_prog = res_bytes[pos : pos + post_prog_len]
    pos += post_prog_len
    init_state = struct.unpack_from("<I", res_bytes, pos)[0]
    pos += 4
    stack = _BbAnsRansStack(init_state, list(res_bytes[pos:]), init_pad_bytes)

    num_blocks = (total_elems + block_elems - 1) // block_elems
    out = bytearray()
    for b in range(num_blocks):
        start_e = b * block_elems
        end_e = min(start_e + block_elems, total_elems)
        blk_len = (end_e - start_e) * elem_width

        theta_tilde = [stack.pop_laplace_i64(0, prior_scale) for _ in range(num_params)]
        io_mem = list(theta_tilde)
        host = _BbAnsStepHost(stack, freqs, starts, scale_shift, direct_k)
        blk_out = _exec_vm_independent(
            pred_prog, blk_len, prior_channels, version=5, scratch_words=scratch_words,
            elem_width=elem_width, host=host, io_mem=io_mem,
        )
        assert len(blk_out) == blk_len

        if not disable_bitback and b < num_blocks - 1:
            post_io = [0] * (num_params * 2)
            _exec_vm_independent(
                post_prog, blk_len, prior_channels + [blk_out], version=5,
                scratch_words=scratch_words, elem_width=elem_width, host=None, io_mem=post_io,
            )
            mu = post_io[:num_params]
            sc = [
                post_io[num_params + j] if 1 <= post_io[num_params + j] <= 2048 else post_scale
                for j in range(num_params)
            ]
            for j in range(num_params - 1, -1, -1):
                stack.push_laplace_i64(theta_tilde[j], mu[j], sc[j])

        out.extend(blk_out)

    assert stack.state == RANS_L and len(stack.buf) == init_pad_bytes and all(b == 0 for b in stack.buf)
    return bytes(out)


def _exec_vm_independent(
    code: bytes,
    target_len: int,
    priors: list[bytes],
    version: int = 2,
    scratch_words: int = 4096,
    elem_width: int = 1,
    host=None,
    io_mem: list[int] | None = None,
) -> bytes:
    """Clean-room KolVM / KolVM-CL executing ALL v1..v5 opcodes bit-identically to Rust `kol-core`."""
    is_v2 = version >= 2
    is_v3 = version >= 3
    is_v5 = version >= 5
    regs = [0] * 16
    mem = [0] * max(4096, scratch_words)
    if io_mem is not None:
        assert len(io_mem) <= len(mem)
        for i, v in enumerate(io_mem):
            mem[i] = v
    call_stack: list[int] = []
    out = bytearray()
    pc = 0
    while pc < len(code):
        op = code[pc]
        pc += 1
        if op == Op.HALT:
            break
        elif op == Op.LOAD_IMM:
            rd = code[pc]
            pc += 1
            regs[rd], pc = _dec_i64(code, pc)
        elif op == Op.MOV:
            regs[code[pc]] = regs[code[pc + 1]]
            pc += 2
        elif op in (
            Op.ADD, Op.SUB, Op.MUL, Op.DIV, Op.DIV_EUCLID, Op.MOD,
            Op.AND, Op.OR, Op.XOR, Op.SHL, Op.SHR, Op.SHR_U,
            Op.FX_MUL, Op.FX_DIV, Op.CMP_LT, Op.CMP_EQ, Op.MIN, Op.MAX,
            Op.MUL_HI_S, Op.MUL_HI_U,
        ):
            rd, ra, rb = code[pc], code[pc + 1], code[pc + 2]
            pc += 3
            a, b = regs[ra], regs[rb]
            if op == Op.ADD:
                regs[rd] = _s64(a + b)
            elif op == Op.SUB:
                regs[rd] = _s64(a - b)
            elif op == Op.MUL:
                regs[rd] = _s64(a * b)
            elif op == Op.MUL_HI_S:
                assert is_v3
                regs[rd] = _s64((a * b) >> 64)
            elif op == Op.MUL_HI_U:
                assert is_v3
                regs[rd] = _s64(((a & MASK64) * (b & MASK64)) >> 64)
            elif op == Op.DIV:
                assert b != 0
                regs[rd] = I64_MAX if (a == I64_MIN and b == -1) else _s64(_trunc_div(a, b))
            elif op == Op.DIV_EUCLID:
                assert is_v2 and b != 0
                if a == I64_MIN and b == -1:
                    regs[rd] = I64_MAX
                else:
                    q = a // b if b > 0 else -((-a) // b) if a < 0 else -(a // (-b))
                    # Exact Rust i64::div_euclid: remainder always in [0, |b|)
                    r = a % abs(b)
                    q = (a - r) // b
                    regs[rd] = _s64(q)
            elif op == Op.MOD:
                assert b != 0
                regs[rd] = 0 if (a == I64_MIN and b == -1) else _s64(a % abs(b))
            elif op == Op.AND:
                regs[rd] = _s64(a & b)
            elif op == Op.OR:
                regs[rd] = _s64(a | b)
            elif op == Op.XOR:
                regs[rd] = _s64(a ^ b)
            elif op == Op.SHL:
                regs[rd] = _s64(a << (b & 63))
            elif op == Op.SHR:
                regs[rd] = a >> (b & 63)
            elif op == Op.SHR_U:
                regs[rd] = _s64((a & MASK64) >> (b & 63))
            elif op == Op.FX_MUL:
                prod = (a * b) >> 32
                regs[rd] = _clamp_i64(prod) if is_v2 else _s64(prod)
            elif op == Op.FX_DIV:
                assert b != 0
                q = _trunc_div(a << 32, b)
                regs[rd] = _clamp_i64(q) if is_v2 else _s64(q)
            elif op == Op.CMP_LT:
                regs[rd] = 1 if a < b else 0
            elif op == Op.CMP_EQ:
                regs[rd] = 1 if a == b else 0
            elif op == Op.MIN:
                assert is_v2
                regs[rd] = min(a, b)
            elif op == Op.MAX:
                assert is_v2
                regs[rd] = max(a, b)
        elif op in (Op.FX_SIN, Op.FX_COS, Op.FX_SQRT, Op.ABS, Op.FX_EXP, Op.FX_LN):
            rd, ra = code[pc], code[pc + 1]
            pc += 2
            a = regs[ra]
            if op == Op.FX_SIN:
                regs[rd] = (_fx_sin_cos_v2(a) if is_v2 else _fx_sin_cos_v1(a))[0]
            elif op == Op.FX_COS:
                regs[rd] = (_fx_sin_cos_v2(a) if is_v2 else _fx_sin_cos_v1(a))[1]
            elif op == Op.FX_SQRT:
                regs[rd] = _fx_sqrt(a)
            elif op == Op.ABS:
                assert is_v2
                regs[rd] = I64_MAX if a == I64_MIN else abs(a)
            elif op == Op.FX_EXP:
                assert is_v2
                regs[rd] = _fx_exp(a)
            elif op == Op.FX_LN:
                assert is_v2
                regs[rd] = _fx_ln(a)
        elif op == Op.JMP:
            rel, pc = _dec_i32(code, pc)
            pc += rel
        elif op in (Op.JZ, Op.JNZ):
            rs = code[pc]
            pc += 1
            rel, pc = _dec_i32(code, pc)
            if (op == Op.JZ and regs[rs] == 0) or (op == Op.JNZ and regs[rs] != 0):
                pc += rel
        elif op == Op.MEM_LOAD:
            rd, ra = code[pc], code[pc + 1]
            pc += 2
            regs[rd] = mem[regs[ra]]
        elif op == Op.MEM_STORE:
            ra, rv = code[pc], code[pc + 1]
            pc += 2
            mem[regs[ra]] = regs[rv]
        elif op == Op.OUT_LEN:
            regs[code[pc]] = target_len
            pc += 1
        elif op == Op.EMIT_U8:
            out.append(regs[code[pc]] & 0xFF)
            pc += 1
        elif op == Op.EMIT_I16LE:
            assert is_v2
            out.extend(struct.pack("<H", regs[code[pc]] & 0xFFFF))
            pc += 1
        elif op == Op.EMIT_I32LE:
            out.extend(struct.pack("<I", regs[code[pc]] & 0xFFFF_FFFF))
            pc += 1
        elif op == Op.EMIT_I64LE:
            assert is_v2
            out.extend(struct.pack("<Q", regs[code[pc]] & MASK64))
            pc += 1
        elif op == Op.READ_CH_U8:
            rd, ch_i, r_el = code[pc], code[pc + 1], code[pc + 2]
            pc += 3
            regs[rd] = priors[ch_i][regs[r_el]]
        elif op == Op.READ_CH_I16LE:
            assert is_v2
            rd, ch_i, r_el = code[pc], code[pc + 1], code[pc + 2]
            pc += 3
            regs[rd] = struct.unpack_from("<h", priors[ch_i], regs[r_el] * 2)[0]
        elif op == Op.READ_CH_I32LE:
            rd, ch_i, r_el = code[pc], code[pc + 1], code[pc + 2]
            pc += 3
            regs[rd] = struct.unpack_from("<i", priors[ch_i], regs[r_el] * 4)[0]
        elif op == Op.READ_CH_I64LE:
            assert is_v2
            rd, ch_i, r_el = code[pc], code[pc + 1], code[pc + 2]
            pc += 3
            regs[rd] = struct.unpack_from("<q", priors[ch_i], regs[r_el] * 8)[0]
        elif op == Op.BIT_LEN:
            assert is_v3
            rd, ra = code[pc], code[pc + 1]
            pc += 2
            regs[rd] = (regs[ra] & MASK64).bit_length()
        elif op in (Op.STEP_PRED, Op.STEP_LATENT):
            assert is_v3 and host is not None
            rd, rp, rc = code[pc], code[pc + 1], code[pc + 2]
            pc += 3
            if op == Op.STEP_PRED:
                vx = host.step_pred(regs[rp], regs[rc], elem_width)
                out.extend(struct.pack({1: "<B", 2: "<H", 4: "<I", 8: "<Q"}[elem_width], vx & ((1 << (8 * elem_width)) - 1)))
                regs[rd] = vx
            else:
                regs[rd] = host.step_latent(regs[rp], regs[rc])
        elif op == Op.STEP_DIST:
            assert is_v3 and host is not None
            rd, rptr, rlen = code[pc], code[pc + 1], code[pc + 2]
            pc += 3
            ptr, ln = regs[rptr], regs[rlen]
            sym = host.step_dist(mem[ptr : ptr + ln])
            if 0 <= sym < 256:
                out.append(sym)
            regs[rd] = sym
        elif op == 0x40:  # CALL rel_i32 (Archive v5, bounded depth 16)
            assert is_v5 and len(call_stack) < 16
            rel, pc = _dec_i32(code, pc)
            call_stack.append(pc)
            pc += rel
            assert 0 <= pc <= len(code)
        elif op == 0x41:  # RET (Archive v5)
            assert is_v5 and len(call_stack) > 0
            pc = call_stack.pop()
        elif op == 0x42:  # EMIT_SLICE len:u64, bytes[len] (Archive v5)
            assert is_v5
            slen, pc = _dec_u64(code, pc)
            assert pc + slen <= len(code)
            out.extend(code[pc : pc + slen])
            pc += slen
        elif op == 0x43:  # EMIT_MEM_BYTES r_ptr, r_len (Archive v5)
            assert is_v5
            r_ptr, r_len = code[pc], code[pc + 1]
            pc += 2
            ptr, slen = regs[r_ptr], regs[r_len]
            assert ptr >= 0 and slen >= 0 and ptr + slen <= len(mem)
            for w_val in mem[ptr : ptr + slen]:
                out.append(w_val & 0xFF)
        else:
            raise NotImplementedError(f"Opcode 0x{op:02x}")
    if io_mem is not None:
        for i in range(len(io_mem)):
            io_mem[i] = mem[i]
    assert len(out) <= target_len
    if host is None and len(out) < target_len:
        out.extend(bytes(target_len - len(out)))
    if host is not None:
        host.finish(out)
    assert len(out) == target_len
    return bytes(out)


# ==================== ALL 8 RESIDUAL CODECS (SPEC-EXACT) ====================


def _decode_split_escape_rans(payload: bytes, count: int, width: int) -> list[int]:
    """Exact `spec/FORMAT.md` §3.5 SPLIT_ESCAPE_RANS decoder (handles elem_width==1 and >1 with ov_mode 0/1/2)."""
    if width == 1:
        raw = _rans_decode_compact(payload)
        assert len(raw) == count
        return list(raw)
    pos = 0
    prim_len, pos = _dec_u64(payload, pos)
    tags = _rans_decode_compact(payload[pos : pos + prim_len])
    pos += prim_len
    assert len(tags) == count
    ov_mode = payload[pos]
    pos += 1
    ov_payload = payload[pos:]
    if ov_mode == 0:
        assert ov_payload == b""
        ov_raw = b""
    elif ov_mode == 1:
        ov_raw = ov_payload
    elif ov_mode == 2:
        ov_raw = _rans_decode_compact(ov_payload)
    else:
        raise ValueError(f"Invalid ov_mode {ov_mode}")

    epos = 0
    deltas: list[int] = []
    max_val = (1 << (width * 8)) - 1
    for t in tags:
        if t < 255:
            deltas.append(t)
        else:
            ex, epos = _dec_u64(ov_raw, epos)
            val = 255 + ex
            assert val <= max_val
            deltas.append(val)
    assert epos == len(ov_raw)
    return deltas


def _unpack_zstd_elems(raw: bytes, count: int, width: int, shuffle: bool, zigzag: bool) -> list[int]:
    assert len(raw) == count * width
    out: list[int] = []
    for i in range(count):
        if not shuffle or width == 1:
            b = raw[i * width : i * width + width]
        else:
            b = bytes(raw[p * count + i] for p in range(width))
        if zigzag:
            u = int.from_bytes(b, "little", signed=False)
            out.append(_wrap_signed(_unzigzag(u), width))
        else:
            out.append(int.from_bytes(b, "little", signed=True))
    return out


def _apply_residual_independent(pred: bytes, codec: int, payload: bytes, width: int) -> bytes:
    assert len(pred) % width == 0
    count = len(pred) // width
    if codec == 0:  # EXACT_ZERO
        assert payload == b""
        return pred
    if codec == 3:  # RAW_MOD_DELTA
        assert len(payload) == len(pred)
        return bytes((p + d) & 0xFF for p, d in zip(pred, payload))

    if codec == 1:  # SPARSE_RLE_PATCH
        deltas = [0] * count
        pos = 0
        idx = 0
        while pos < len(payload):
            zrun, pos = _dec_u64(payload, pos)
            idx += zrun
            d, pos = _dec_u64(payload, pos)
            assert d != 0 and idx < count
            deltas[idx] = d
            idx += 1
        signed = [_wrap_signed(_unzigzag(d), width) for d in deltas]
    elif codec == 2:  # MOD_ZIGZAG_RANS
        raw_v = _rans_decode_v1(payload)
        if width == 1:
            assert len(raw_v) == count
            signed = [_wrap_signed(_unzigzag(b), 1) for b in raw_v]
        else:
            pos = 0
            signed = []
            for _ in range(count):
                u, pos = _dec_u64(raw_v, pos)
                signed.append(_wrap_signed(_unzigzag(u), width))
            assert pos == len(raw_v)
    elif codec == 4:  # SPLIT_ESCAPE_RANS
        deltas = _decode_split_escape_rans(payload, count, width)
        signed = [_wrap_signed(_unzigzag(d), width) for d in deltas]
    elif codec == 5:  # DELTA_ZIGZAG_RANS
        order = payload[0]
        assert order in (1, 2)
        deltas = _decode_split_escape_rans(payload[1:], count, width)
        signed = [_wrap_signed(_unzigzag(d), width) for d in deltas]
        for _ in range(order):
            for i in range(1, count):
                signed[i] = _wrap_signed(signed[i - 1] + signed[i], width)
    elif codec == 6:  # LPC_AR_ZIGZAG_RANS
        order, shift = payload[0], payload[1]
        assert 1 <= order <= 8 and shift == 12
        coeffs = [struct.unpack_from("<h", payload, 2 + 2 * k)[0] for k in range(order)]
        deltas = _decode_split_escape_rans(payload[2 + 2 * order :], count, width)
        innov = [_wrap_signed(_unzigzag(d), width) for d in deltas]
        signed = []
        for t in range(count):
            if t == 0:
                pred_r = 0
            elif t < order:
                pred_r = signed[t - 1]
            else:
                acc = 1 << (shift - 1)
                for k in range(order):
                    acc += coeffs[k] * signed[t - 1 - k]
                pred_r = _wrap_signed(acc >> shift, width)
            signed.append(_wrap_signed(pred_r + innov[t], width))
    elif codec == 7:  # MOD_DELTA_ZSTD (filters 0..=8)
        flt = payload[0]
        shuf = width > 1
        zz = flt in (5, 6, 7, 8)
        if flt in (0, 1, 5):
            raw = _zstd_decompress_exact(payload[1:], len(pred))
            signed = _unpack_zstd_elems(raw, count, width, flt != 0 and shuf, zz)
        elif flt in (2, 3, 6, 7):
            order = 1 if flt in (2, 6) else 2
            raw = _zstd_decompress_exact(payload[1:], len(pred))
            signed = _unpack_zstd_elems(raw, count, width, shuf, zz)
            for _ in range(order):
                for i in range(1, count):
                    signed[i] = _wrap_signed(signed[i - 1] + signed[i], width)
        elif flt in (4, 8):
            order = payload[1]
            assert 1 <= order <= 8
            end = 2 + 2 * order
            coeffs = [struct.unpack_from("<h", payload, 2 + 2 * k)[0] for k in range(order)]
            raw = _zstd_decompress_exact(payload[end:], len(pred))
            innov = _unpack_zstd_elems(raw, count, width, shuf, zz)
            signed = []
            for t in range(count):
                if t == 0:
                    pred_r = 0
                elif t < order:
                    pred_r = signed[t - 1]
                else:
                    acc = 2048
                    for k in range(order):
                        acc += coeffs[k] * signed[t - 1 - k]
                    pred_r = _wrap_signed(acc >> 12, width)
                signed.append(_wrap_signed(pred_r + innov[t], width))
        else:
            raise ValueError(f"Unknown MOD_DELTA_ZSTD filter {flt}")
    else:
        raise NotImplementedError(f"Codec {codec}")

    mask_map = {1: 0xFF, 2: 0xFFFF, 4: 0xFFFF_FFFF, 8: MASK64}
    out = bytearray(len(pred))
    m = mask_map[width]
    for i in range(count):
        off = i * width
        if width == 1:
            out[off] = (pred[off] + signed[i]) & 0xFF
        elif width == 2:
            p = struct.unpack_from("<H", pred, off)[0]
            struct.pack_into("<H", out, off, (p + signed[i]) & m)
        elif width == 4:
            p = struct.unpack_from("<I", pred, off)[0]
            struct.pack_into("<I", out, off, (p + signed[i]) & m)
        elif width == 8:
            p = struct.unpack_from("<Q", pred, off)[0]
            struct.pack_into("<Q", out, off, (p + signed[i]) & m)
    return bytes(out)


# ==================== GENERAL TABLE & FRAMED BINARY UNLIFTERS ====================


def _civil_from_days(z: int) -> tuple[int, int, int]:
    z += 719_468
    era = _trunc_div(z if z >= 0 else z - 146_096, 146_097)
    doe = z - era * 146_097
    yoe = (doe - doe // 1460 + doe // 36_524 - doe // 146_096) // 365
    y = yoe + era * 400
    doy = doe - (365 * yoe + yoe // 4 - yoe // 100)
    mp = (5 * doy + 2) // 153
    d = doy - (153 * mp + 2) // 5 + 1
    m = mp + 3 if mp < 10 else mp - 9
    return (y + 1 if m <= 2 else y), m, d


def _format_iso8601(ticks: int, style: int) -> bytes:
    if style == 0:
        secs, ms = ticks * 60, None
    elif style in (1, 3):
        secs, ms = ticks, None
    elif style == 2:
        ms = ticks % 1000
        secs = (ticks - ms) // 1000
    else:
        raise ValueError(style)
    sod = secs % 86_400
    days = (secs - sod) // 86_400
    y, mo, d = _civil_from_days(days)
    hh, rem = divmod(sod, 3600)
    mm, ss = divmod(rem, 60)
    base = f"{max(0, y):04d}-{mo:02d}-{d:02d}T{hh:02d}:{mm:02d}"
    if style == 0:
        return base.encode("ascii")
    if style == 1:
        return f"{base}:{ss:02d}Z".encode("ascii")
    if style == 2:
        return f"{base}:{ss:02d}.{ms:03d}Z".encode("ascii")
    return f"{base}:{ss:02d}".encode("ascii")


def _format_table_numeric(val: int, kind: int, extra1: int, extra2: int, pad_w: int) -> bytes:
    show_plus = bool(extra2 & 2)
    pad_zero = bool(extra2 & 4)
    sign_b = b"-" if val < 0 else (b"+" if show_plus else b"")
    mag = abs(val)
    if kind in (0, 1):  # Int32 / Int64
        body = (b"" if pad_zero else sign_b) + str(mag).encode("ascii")
    elif kind in (2, 3):  # FixedDec32 / FixedDec64
        scale = extra1
        fixed_dp = bool(extra2 & 1)
        denom = 10**scale
        whole, frac = divmod(mag, denom)
        s = (b"" if pad_zero else sign_b) + str(whole).encode("ascii")
        if fixed_dp or frac != 0:
            fstr = f"{frac:0{scale}d}"
            if not fixed_dp:
                fstr = fstr.rstrip("0")
            s += b"." + fstr.encode("ascii")
        body = s
    elif kind == 4:  # Iso8601Ts
        body = _format_iso8601(val, extra1)
    else:
        raise ValueError(kind)

    if pad_zero:
        needed = max(0, pad_w - (len(body) + len(sign_b)))
        return sign_b + (b"0" * needed) + body
    needed = max(0, pad_w - len(body))
    return (b" " * needed) + body


def _decode_table_exc(exc_bytes: bytes, num_rows: int) -> list[tuple[int, bytes]]:
    if not exc_bytes:
        return []
    mode = exc_bytes[0]
    out: list[tuple[int, bytes]] = []
    if mode == 2:
        raw = _rans_decode_compact(exc_bytes[1:])
        pos = 0
        clen, pos = _dec_u64(raw, pos)
        common = raw[pos : pos + clen]
        pos += clen
        cur_row = 0
        first = True
        while pos < len(raw):
            tag, pos = _dec_u64(raw, pos)
            is_custom = bool(tag & 1)
            gap = tag >> 1
            row = gap if first else cur_row + 1 + gap
            first = False
            assert row < num_rows
            if not is_custom:
                rm1, pos = _dec_u64(raw, pos)
                run_len = rm1 + 1
                assert row + run_len <= num_rows
                for k in range(run_len):
                    out.append((row + k, common))
                cur_row = row + run_len - 1
            else:
                ln, pos = _dec_u64(raw, pos)
                out.append((row, raw[pos : pos + ln]))
                pos += ln
                cur_row = row
        return out

    raw = exc_bytes[1:] if mode == 0 else _rans_decode_compact(exc_bytes[1:])
    assert mode in (0, 1)
    pos = 0
    cur_row = 0
    first = True
    while pos < len(raw):
        gap, pos = _dec_u64(raw, pos)
        ln, pos = _dec_u64(raw, pos)
        row = gap if first else cur_row + 1 + gap
        first = False
        assert row < num_rows
        out.append((row, raw[pos : pos + ln]))
        pos += ln
        cur_row = row
    return out


def _unlift_general_table(meta: dict, channels: list[bytes]) -> bytes:
    m = len(channels)
    file_to_ch = [0] * m
    for ch_idx, fc in enumerate(meta["col_order"]):
        file_to_ch[fc] = ch_idx
    excs = meta["excs"]
    exc_cur = [0] * m
    raw_pos = [0] * m
    num_cur = [0] * m
    sep = b" " if meta["fixed_width_ws"] else bytes([meta["delim"]])
    nl = b"\r\n" if meta["crlf"] else b"\n"
    out = bytearray(meta["preamble"])
    for r in range(meta["num_rows"]):
        for fc in range(m):
            if fc > 0:
                out.extend(sep)
            ci = file_to_ch[fc]
            kind, e1, e2, pw = meta["cols"][ci]
            elist = excs[ci]
            cur = exc_cur[ci]
            if cur < len(elist) and elist[cur][0] == r:
                out.extend(elist[cur][1])
                exc_cur[ci] = cur + 1
            elif kind == 5:  # RawStringCol
                ch = channels[ci]
                nul = ch.index(0, raw_pos[ci])
                cell = ch[raw_pos[ci] : nul]
                if meta["fixed_width_ws"]:
                    assert len(cell) == pw
                raw_pos[ci] = nul + 1
                out.extend(cell)
            else:
                w = 4 if kind in (0, 2) else 8
                idx = num_cur[ci]
                num_cur[ci] = idx + 1
                val = struct.unpack_from("<i" if w == 4 else "<q", channels[ci], idx * w)[0]
                out.extend(_format_table_numeric(val, kind, e1, e2, pw))
        if r + 1 < meta["num_rows"] or meta["trailing_nl"]:
            out.extend(nl)
    for ci in range(m):
        assert exc_cur[ci] == len(excs[ci])
        kind = meta["cols"][ci][0]
        if kind == 5:
            assert raw_pos[ci] == len(channels[ci])
        else:
            w = 4 if kind in (0, 2) else 8
            assert num_cur[ci] * w == len(channels[ci])
    return bytes(out)


def _sortable_to_f32_bytes(b: bytes) -> bytes:
    u = struct.unpack("<I", b)[0]
    u = (u ^ 0x8000_0000) if (u & 0x8000_0000) else (~u & 0xFFFF_FFFF)
    return struct.pack("<I", u)


def _sortable_to_f64_bytes(b: bytes) -> bytes:
    u = struct.unpack("<Q", b)[0]
    u = (u ^ (1 << 63)) if (u & (1 << 63)) else (~u & MASK64)
    return struct.pack("<Q", u)


def _unlift_framed_binary(meta: dict, channels: list[bytes]) -> bytes:
    m = len(channels)
    file_to_ch = [0] * m
    for ch_idx, fc in enumerate(meta["col_order"]):
        file_to_ch[fc] = ch_idx
    out = bytearray(meta["prefix"])
    if meta["pack_mode"] == 0:  # RecordStruct
        for r in range(meta["num_records"]):
            for fc in range(m):
                ci = file_to_ch[fc]
                w, fl = meta["fields"][ci]
                chunk = channels[ci][r * w : r * w + w]
                if fl & 0x02:  # FLAG_FLOAT_SORTABLE
                    chunk = _sortable_to_f32_bytes(chunk) if w == 4 else _sortable_to_f64_bytes(chunk)
                if (fl & 0x01) and w > 1:  # FLAG_BIG_ENDIAN
                    chunk = chunk[::-1]
                out.extend(chunk)
    elif meta["pack_mode"] == 1:  # BitPack12LePair
        c0, c1 = file_to_ch[0], file_to_ch[1]
        for r in range(meta["num_records"]):
            s0 = struct.unpack_from("<h", channels[c0], r * 2)[0]
            s1 = struct.unpack_from("<h", channels[c1], r * 2)[0]
            u0, u1 = s0 & 0x0FFF, s1 & 0x0FFF
            out.append(u0 & 0xFF)
            out.append(((u0 >> 8) & 0x0F) | (((u1 >> 8) & 0x0F) << 4))
            out.append(u1 & 0xFF)
    else:
        raise ValueError(meta["pack_mode"])
    out.extend(meta["tail"])
    return bytes(out)


# ==================== TOP-LEVEL CLEAN-ROOM ARCHIVE DECODER ====================


def decode_kol_independent(archive: bytes, base_x: bytes | None = None) -> bytes:
    """Clean-room independent `.kol` v1..v5 decoder verifying `spec/FORMAT.md` wire specification."""
    assert len(archive) >= 52 and archive[:4] == b"KOL1"
    ver, mode, lift, num_ch = archive[4], archive[5], archive[6], archive[7]
    assert ver in (1, 2, 3, 4, 5) and 1 <= num_ch <= 64
    orig_size = struct.unpack_from("<Q", archive, 8)[0]
    expected_sha = archive[16:48]
    lift_param = struct.unpack_from("<I", archive, 48)[0]
    if not (mode in (1, 4) and lift == 1):
        assert lift_param == 0
    pos = 52

    if mode == 0:  # RawFallback
        assert num_ch == 1 and lift == 0
        out = archive[pos : pos + orig_size]
        assert pos + orig_size == len(archive)
    elif mode == 2:  # ZstdFallback (v2, direct RFC 8878 frame at byte 52)
        assert ver >= 2 and num_ch == 1 and lift == 0
        out = _zstd_decompress_exact(archive[pos:], orig_size)
    elif mode == 3:  # ChunkedStream (v2, upfront index table + concatenated chunks)
        assert ver >= 2 and num_ch == 1 and lift == 0
        n_chunks, pos = _dec_u64(archive, pos)
        entries: list[tuple[int, int]] = []
        for _ in range(n_chunks):
            c_len, pos = _dec_u64(archive, pos)
            r_len, pos = _dec_u64(archive, pos)
            assert c_len >= 52 and (r_len > 0 or (orig_size == 0 and n_chunks == 1))
            entries.append((c_len, r_len))
        assert sum(r for _, r in entries) == orig_size
        buf = bytearray()
        for c_len, r_len in entries:
            sub = archive[pos : pos + c_len]
            pos += c_len
            assert sub[5] != 3
            dec = decode_kol_independent(sub)
            assert len(dec) == r_len
            buf.extend(dec)
        assert pos == len(archive)
        out = bytes(buf)
    elif mode in (1, 4):  # ProgramResidual or ConditionalDelta (v5)
        if mode == 4:
            assert ver >= 5
        if lift == 0:
            assert num_ch == 1
        base_channels: list[bytes] = []
        if mode == 4:
            expected_base_sha = archive[pos : pos + 32]
            pos += 32
            expected_base_size = struct.unpack_from("<Q", archive, pos)[0]
            pos += 8
            base_flags = archive[pos]
            pos += 1
            bw_list: list[int] | None = None
            if base_flags == 1:
                bm = archive[pos]
                pos += 1
                assert 1 <= bm <= 64
                bw_list = list(archive[pos : pos + bm])
                pos += bm
            else:
                assert base_flags == 0
            if base_x is None:
                raise ValueError("BaseRequired")
            if len(base_x) != expected_base_size or hashlib.sha256(base_x).digest() != expected_base_sha:
                raise ValueError("BaseChecksumMismatch")
            if bw_list is None:
                base_channels = [base_x]
            else:
                stride = sum(bw_list)
                assert len(base_x) % stride == 0
                nrows_b = len(base_x) // stride
                b_cols = [bytearray() for _ in bw_list]
                for r in range(nrows_b):
                    off = r * stride
                    for ci, bw in enumerate(bw_list):
                        b_cols[ci].extend(base_x[off : off + bw])
                        off += bw
                base_channels = [bytes(bc) for bc in b_cols]
        base_ch_count = len(base_channels)
        scratch_words = 4096
        if ver >= 3:
            compute_tier = archive[pos]
            pos += 1
            assert compute_tier <= 2
            if compute_tier > 0:
                scratch_words, pos = _dec_u64(archive, pos)
                assert scratch_words >= 1
        csv_meta = None
        table_meta = None
        framed_meta = None
        if lift == 2:  # CsvSchema
            hdr_len, pos = _dec_u64(archive, pos)
            hdr = archive[pos : pos + hdr_len]
            pos += hdr_len
            delim, flags = archive[pos], archive[pos + 1]
            pos += 2
            assert (flags & ~0x03) == 0
            nrows, pos = _dec_u64(archive, pos)
            csv_meta = (hdr, delim, bool(flags & 1), bool(flags & 2), nrows)
        elif lift == 3:  # GeneralTable (v2)
            assert ver >= 2
            pre_len, pos = _dec_u64(archive, pos)
            preamble = archive[pos : pos + pre_len]
            pos += pre_len
            num_rows, pos = _dec_u64(archive, pos)
            flags, delim = archive[pos], archive[pos + 1]
            pos += 2
            assert (flags & ~0x07) == 0
            col_order = list(archive[pos : pos + num_ch])
            pos += num_ch
            assert sorted(col_order) == list(range(num_ch))
            cols = []
            excs = []
            for _ in range(num_ch):
                kind, e1, e2, pw = archive[pos], archive[pos + 1], archive[pos + 2], archive[pos + 3]
                pos += 4
                elen, pos = _dec_u64(archive, pos)
                eb = archive[pos : pos + elen]
                pos += elen
                cols.append((kind, e1, e2, pw))
                excs.append(_decode_table_exc(eb, num_rows))
            table_meta = {
                "preamble": preamble,
                "num_rows": num_rows,
                "crlf": bool(flags & 1),
                "trailing_nl": bool(flags & 2),
                "fixed_width_ws": bool(flags & 4),
                "delim": delim,
                "col_order": col_order,
                "cols": cols,
                "excs": excs,
            }
        elif lift == 4:  # FramedBinary (v2)
            assert ver >= 2
            pre_len, pos = _dec_u64(archive, pos)
            prefix = archive[pos : pos + pre_len]
            pos += pre_len
            tail_len, pos = _dec_u64(archive, pos)
            tail = archive[pos : pos + tail_len]
            pos += tail_len
            pack_mode = archive[pos]
            pos += 1
            num_records, pos = _dec_u64(archive, pos)
            col_order = list(archive[pos : pos + num_ch])
            pos += num_ch
            assert sorted(col_order) == list(range(num_ch))
            fields = []
            for _ in range(num_ch):
                w, fl = archive[pos], archive[pos + 1]
                pos += 2
                assert w in (1, 2, 4, 8) and (fl & ~0x03) == 0
                fields.append((w, fl))
            framed_meta = {
                "prefix": prefix,
                "tail": tail,
                "pack_mode": pack_mode,
                "num_records": num_records,
                "col_order": col_order,
                "fields": fields,
            }

        channels: list[bytes] = list(base_channels)
        widths: list[int] = []
        for _ in range(num_ch):
            ch_len, pos = _dec_u64(archive, pos)
            w, codec = archive[pos], archive[pos + 1]
            pos += 2
            plen, pos = _dec_u64(archive, pos)
            prog = archive[pos : pos + plen]
            pos += plen
            rlen, pos = _dec_u64(archive, pos)
            res = archive[pos : pos + rlen]
            pos += rlen
            if codec == 13:  # 0x0D CL_BB_ANS (Archive v5)
                assert ver >= 5
                ch_out = _decode_bbans_channel_independent(
                    prog, res, ch_len, w, channels, scratch_words
                )
                channels.append(ch_out)
            elif codec in (11, 12):  # 0x0B VEC_RANS8 / 0x0C VEC_BITPACK (Archive v4+ KolVec)
                assert ver >= 4
                ch_out = _decode_kolvec_channel_independent(
                    prog, codec == 12, res, ch_len, w, channels
                )
                channels.append(ch_out)
            elif codec in (8, 9, 10):
                assert ver >= 3
                if codec == 10:
                    cl_host = _ClRangeDistHost(res)
                else:
                    cl_host = _ClRansHost(is_rice=(codec == 8), payload=res, elem_width=w)
                ch_out = _exec_vm_independent(
                    prog, ch_len, channels, version=ver, scratch_words=scratch_words, elem_width=w, host=cl_host
                )
                channels.append(ch_out)
            else:
                pred = _exec_vm_independent(
                    prog, ch_len, channels, version=ver, scratch_words=scratch_words, elem_width=w
                )
                channels.append(_apply_residual_independent(pred, codec, res, w))
            widths.append(w)
        assert pos == len(archive), "Trailing bytes after channel blocks"
        target_channels = channels[base_ch_count:]

        if lift == 0:
            out = target_channels[0]
        elif lift == 1:
            assert lift_param == sum(widths)
            n_rows = len(target_channels[0]) // widths[0]
            buf = bytearray()
            for r in range(n_rows):
                for c, w in zip(target_channels, widths):
                    buf.extend(c[r * w : r * w + w])
            out = bytes(buf)
        elif lift == 2:
            hdr, delim, crlf, tr_nl, nrows = csv_meta
            nl = b"\r\n" if crlf else b"\n"
            parts = [hdr]
            for r in range(nrows):
                vals = [str(struct.unpack_from("<i", c, r * 4)[0]).encode("ascii") for c in target_channels]
                parts.append(bytes([delim]).join(vals))
                if r + 1 < nrows or tr_nl:
                    parts.append(nl)
            out = b"".join(parts)
        elif lift == 3:
            out = _unlift_general_table(table_meta, target_channels)
        elif lift == 4:
            out = _unlift_framed_binary(framed_meta, target_channels)
        else:
            raise NotImplementedError(f"Lift {lift}")
    else:
        raise NotImplementedError(f"Mode {mode}")

    assert len(out) == orig_size
    assert hashlib.sha256(out).digest() == expected_sha
    return out


# ==================== FULL SPEC CONFORMANCE TEST SUITE ====================


def test_clean_room_spec_decoder_matches_rust_v1_and_v2_archives(tmp_path: Path):
    """Verify clean-room Python decoder reconstructs ALL `.kol` v1 & v2 features bit-exactly!"""
    p_in = tmp_path / "in.bin"
    p_kol = tmp_path / "out.kol"

    # 1. v1 RawFallback
    raw_fb = b"hello world 12345"
    p_in.write_bytes(raw_fb)
    pack_file(p_in, p_kol, "none", [], version=1, allow_zstd=False)
    assert decode_kol_independent(p_kol.read_bytes()) == raw_fb

    # 2. v1 ProgramResidual + ExactZero + SparseRlePatch
    arr = np.array([i * 11 + 7 for i in range(500)], dtype="<i4")
    arr[42] += 999
    p_in.write_bytes(arr.tobytes())
    pack_file(p_in, p_kol, "none", [(4, emit_poly(7, 11, 0, 1, 4))], version=1, allow_zstd=False)
    assert decode_kol_independent(p_kol.read_bytes()) == arr.tobytes()

    # 3. v1 CsvSchema
    csv_raw = ("ts,val\n" + "".join(f"{1000 + i * 10},{50 + i * 3}\n" for i in range(200))).encode("ascii")
    p_in.write_bytes(csv_raw)
    compress_file_classical(p_in, p_kol, enable_csv_lift=True, version=1, allow_zstd=False)
    assert decode_kol_independent(p_kol.read_bytes()) == csv_raw

    # 4. v2 ProgramResidual with LCG64 (i64 EMIT_I64LE)
    lcg64 = np.empty(300, dtype=np.uint64)
    st = 0x123456789ABCDEF1
    for k in range(300):
        lcg64[k] = st
        st = (6364136223846793005 * st + 1442695040888963407) & MASK64
    raw64 = lcg64.astype("<u8").tobytes()
    p_in.write_bytes(raw64)
    pack_file(
        p_in, p_kol, "none", [(8, emit_lcg_u64(0x123456789ABCDEF1, 6364136223846793005, 1442695040888963407))],
        version=2, allow_zstd=False,
    )
    assert decode_kol_independent(p_kol.read_bytes()) == raw64

    # 5. BUG-NEW-SPEC-01: SPLIT_ESCAPE_RANS / DELTA_ZIGZAG_RANS with |delta| > 500 escapes across ALL widths {1,2,4,8}!
    rng = np.random.default_rng(42)
    for w, dt, lo, hi in [(1, "<i1", -40, 41), (2, "<i2", -600, 601), (4, "<i4", -900, 901), (8, "<i8", -900, 901)]:
        walk = np.cumsum(rng.integers(lo, hi, size=1000)).astype(dt).tobytes()
        p_in.write_bytes(walk)
        pack_file(p_in, p_kol, "none", [(w, bytes([Op.HALT]))], version=2, allow_zstd=False)
        assert decode_kol_independent(p_kol.read_bytes()) == walk

    # 6. BUG-NEW-SPEC-02: MODE_ZSTD_FALLBACK + MOD_DELTA_ZSTD (incl. v0.3 ZigZag filters 5..=8)
    prose = b"The Kolmogorov complexity of an object is the length of a shortest computer program. " * 80
    p_in.write_bytes(prose)
    pack_file(p_in, p_kol, "none", [], version=2, allow_zstd=True)
    assert p_kol.read_bytes()[5] == 2  # ZSTD_FALLBACK
    assert decode_kol_independent(p_kol.read_bytes()) == prose

    walk_z = np.cumsum(rng.integers(-25, 26, size=3000)).astype("<i4").tobytes()
    p_in.write_bytes(walk_z)
    pack_file(p_in, p_kol, "none", [(4, bytes([Op.HALT]))], version=2, allow_zstd=True)
    assert decode_kol_independent(p_kol.read_bytes()) == walk_z

    # 7. BUG-NEW-SPEC-03: MODE_CHUNKED_STREAM (real chunked archive)
    cli = find_kol_cli()
    chunk_in = tmp_path / "chunk_in.bin"
    chunk_kol = tmp_path / "chunk_out.kol"
    chunk_raw = (np.arange(1200, dtype="<i4") * 5 + 13).tobytes()
    chunk_in.write_bytes(chunk_raw)
    # Build two real sub-archives and wrap into ChunkedStream matching spec/FORMAT.md §2.3
    mid = len(chunk_raw) // 2
    s1_in, s2_in = tmp_path / "s1.bin", tmp_path / "s2.bin"
    s1_kol, s2_kol = tmp_path / "s1.kol", tmp_path / "s2.kol"
    s1_in.write_bytes(chunk_raw[:mid])
    s2_in.write_bytes(chunk_raw[mid:])
    pack_file(s1_in, s1_kol, "none", [(4, bytes([Op.HALT]))], version=2, allow_zstd=False)
    pack_file(s2_in, s2_kol, "none", [(4, bytes([Op.HALT]))], version=2, allow_zstd=False)
    b1, b2 = s1_kol.read_bytes(), s2_kol.read_bytes()
    from kol.asm import encode_u64
    chunked_arc = bytes(
        bytearray(b"KOL1") + bytearray([2, 3, 0, 1])
        + struct.pack("<Q", len(chunk_raw))
        + hashlib.sha256(chunk_raw).digest()
        + struct.pack("<I", 0)
        + encode_u64(2)
        + encode_u64(len(b1)) + encode_u64(mid)
        + encode_u64(len(b2)) + encode_u64(len(chunk_raw) - mid)
        + b1 + b2
    )
    chunk_kol.write_bytes(chunked_arc)
    # Cross-verify BOTH Rust kol-cli and clean-room Python decoder!
    chunk_dec_rust = tmp_path / "chunk_dec.bin"
    subprocess.run([str(cli), "decompress", str(chunk_kol), str(chunk_dec_rust)], check=True)
    assert chunk_dec_rust.read_bytes() == chunk_raw
    assert decode_kol_independent(chunked_arc) == chunk_raw

    # 8. LIFT_GENERAL_TABLE (UTF-8 preamble, ISO-8601, FixedDec32, Int32, RawStringCol, sparse MM exceptions!)
    lines = ["# header comment\ntime,temp (°C),count,note\n"]
    for i in range(120):
        t_str = "MM" if i in (10, 11, 12, 55) else f"{18 + (i % 15)}.{i % 10}"
        lines.append(f"2025-01-{1 + i // 24:02d}T{i % 24:02d}:00,{t_str},{100 + i * 3},\"ok, #{i % 4}\"\n")
    tbl_raw = "".join(lines).encode("utf-8")
    p_in.write_bytes(tbl_raw)
    compress_file_classical(p_in, p_kol, version=2, allow_zstd=False)
    assert p_kol.read_bytes()[6] == 3  # GeneralTable
    assert decode_kol_independent(p_kol.read_bytes()) == tbl_raw

    # 9. LIFT_FRAMED_BINARY (46B header + BE i32 + float32 + tail, AND 12-bit packed ECG 212!)
    prefix = bytes([0xAA] * 46)
    tail = b"\xDE\xAD\xBE"
    rec_buf = bytearray(prefix)
    for i in range(250):
        rec_buf.extend(struct.pack(">i", 1000 + i * 7))
        rec_buf.extend(struct.pack("<f", 20.0 + i * 0.25))
    rec_buf.extend(tail)
    p_in.write_bytes(bytes(rec_buf))
    compress_file_classical(p_in, p_kol, version=2, allow_zstd=False)
    assert decode_kol_independent(p_kol.read_bytes()) == bytes(rec_buf)

    # 12-bit packed ADC pair (MIT-BIH 212)
    ecg = bytearray()
    for i in range(300):
        s0 = int(round(400 * np.sin(0.08 * i)))
        s1 = int(round(200 * np.cos(0.08 * i)))
        u0, u1 = s0 & 0x0FFF, s1 & 0x0FFF
        ecg.extend([u0 & 0xFF, ((u0 >> 8) & 0x0F) | (((u1 >> 8) & 0x0F) << 4), u1 & 0xFF])
    p_in.write_bytes(bytes(ecg))
    compress_file_classical(p_in, p_kol, version=2, allow_zstd=False)
    assert p_kol.read_bytes()[6] == 4  # FramedBinary
    assert decode_kol_independent(p_kol.read_bytes()) == bytes(ecg)

    # 10. All v2 FX_* opcodes (FX_SIN, FX_COS, FX_EXP, FX_LN, FX_SQRT, FX_MUL, FX_DIV) bit-exact vs Rust!
    pb = Asm()
    pb.load_imm(0, to_fx(0.75))
    pb.unary(Op.FX_SIN, 1, 0)
    pb.unary(Op.FX_COS, 2, 0)
    pb.unary(Op.FX_EXP, 3, 0)
    pb.unary(Op.FX_LN, 4, 3)
    pb.unary(Op.FX_SQRT, 5, 3)
    pb.alu3(Op.FX_MUL, 6, 1, 2)
    pb.alu3(Op.FX_DIV, 7, 1, 2)
    for r in range(1, 8):
        pb.emit_i64le(r)
    pb.halt()
    fx_code = pb.build()
    fx_expected = _exec_vm_independent(fx_code, 7 * 8, [], version=2)
    p_in.write_bytes(fx_expected)
    st_fx = pack_file(p_in, p_kol, "none", [(8, fx_code)], version=2, allow_zstd=False)
    assert st_fx["codecs"] == "EXACT_ZERO", f"Clean-room FX_* drifted from Rust VM: {st_fx}"
    assert decode_kol_independent(p_kol.read_bytes()) == fx_expected


def test_clean_room_spec_decoder_matches_rust_v3_kolvm_cl_archives(tmp_path: Path):
    """Verify clean-room independent Python decoder reconstructs ALL Archive v3 `KolVM-CL` features
    (`STEP_PRED`, `STEP_LATENT` + exception overlay `E_exc`, `STEP_DIST`, `MUL_HI_S/U`, `BIT_LEN`,
    `0x08 CL_ADAPTIVE_RICE_RANS`, `0x09 CL_MULTI_CTX_RANS`, `0x0A CL_RANGE_DIST`, Compute Tiers)!
    """
    from kol.compressor import compress_file

    # 1. Bijective float lattice (`STEP_LATENT` + `MUL_HI_U` + `BIT_LEN` + sparse `E_exc`)
    rng = np.random.default_rng(99)
    z = np.cumsum(rng.integers(-6, 7, size=512))
    arr_f = (z.astype(np.float64) / 10.0).astype("<f8")
    arr_f[11] = np.float64(-0.0)
    arr_f[222] = np.float64(2.718281828459045)
    p_f = tmp_path / "v3_lat.bin"
    k_f = tmp_path / "v3_lat.kol"
    p_f.write_bytes(arr_f.tobytes())
    compress_file(p_f, k_f, version=3, allow_zstd=False)
    arc_f = k_f.read_bytes()
    assert arc_f[4] == 3
    assert decode_kol_independent(arc_f) == arr_f.tobytes()

    # 2. Transcendental `MUL_HI_S` sine (`STEP_PRED` + `MUL_HI_S`)
    t = np.arange(512, dtype=np.float64)
    arr_s = (50.0 + 20.0 * np.sin(0.02 * t)).astype("<f8")
    p_s = tmp_path / "v3_sin.bin"
    k_s = tmp_path / "v3_sin.kol"
    p_s.write_bytes(arr_s.tobytes())
    compress_file(p_s, k_s, version=3, allow_zstd=False)
    assert decode_kol_independent(k_s.read_bytes()) == arr_s.tobytes()

    # 3. Bounded-RAM Order-4 PPM-D (`STEP_DIST` + `0x0A CL_RANGE_DIST` + Tier 2 + proportional scratchpad)
    prose = (b"Kolmogorov closed-loop coroutine coding unifies symbolic laws and universal probability models. " * 25)
    p_t = tmp_path / "v3_ppm.txt"
    k_t = tmp_path / "v3_ppm.kol"
    p_t.write_bytes(prose)
    compress_file(p_t, k_t, version=3, allow_zstd=False)
    assert decode_kol_independent(k_t.read_bytes()) == prose

    # 4. Multi-channel v3 FramedBinary 12-bit ECG (`STEP_PRED` cross-channel Diff-VAR)
    ecg = bytearray()
    for i in range(400):
        s0 = int(round(350 * np.sin(0.07 * i) + rng.integers(-4, 5)))
        s1 = int(round(0.7 * s0 + rng.integers(-3, 4)))
        u0, u1 = s0 & 0x0FFF, s1 & 0x0FFF
        ecg.extend([u0 & 0xFF, ((u0 >> 8) & 0x0F) | (((u1 >> 8) & 0x0F) << 4), u1 & 0xFF])
    p_e = tmp_path / "v3_ecg.dat"
    k_e = tmp_path / "v3_ecg.kol"
    p_e.write_bytes(bytes(ecg))
    compress_file(p_e, k_e, version=3, allow_zstd=False)
    assert decode_kol_independent(k_e.read_bytes()) == bytes(ecg)


def test_clean_room_spec_decoder_matches_rust_v5_archives(tmp_path: Path):
    """Verify clean-room independent Python decoder reconstructs ALL Archive v5 features
    (`CALL`/`RET`/`EMIT_SLICE`/`EMIT_MEM_BYTES`, `0x0D CL_BB_ANS`, `0x04 MODE_CONDITIONAL_DELTA`)!
    """
    import pytest
    from kol.bbans import compress_bbans_variational
    from kol.conditional_delta import synthesize_conditional_delta
    from kol.grammar_stitch import synthesize_executable_grammar

    # 1. Stitch Executable Grammar (`CALL` + `RET` + `EMIT_SLICE`, Archive v5)
    ndjson = "".join(
        f'{{"ts":"2026-06-01T00:{i % 60:02d}:{i % 60:02d}Z","svc":"api-gw","level":"INFO","code":200,"lat_ms":{12 + (i % 9)}}}\n'
        for i in range(180)
    ).encode("utf-8")
    g_res = synthesize_executable_grammar(ndjson)
    assert g_res is not None
    arc_g = g_res.archive_bytes_raw
    assert arc_g[4] == 5
    assert decode_kol_independent(arc_g) == ndjson

    # 2. `0x0D CL_BB_ANS` (bijective LIFO rANS stack: both spline16 and var16 + strict bit-back savings!)
    rng = np.random.default_rng(7)
    n = 1024
    t = np.arange(n, dtype=np.float64)
    sig = np.round(400.0 * np.sin(0.05 * t) + 120.0 * np.cos(0.11 * t) + rng.normal(0, 6.0, size=n)).astype("<i4")
    res_sp = compress_bbans_variational(sig.tobytes(), elem_width=4, model="spline16")
    res_va = compress_bbans_variational(sig.tobytes(), elem_width=4, model="var16")
    assert res_sp.archive_bytes[4] == 5 and res_va.archive_bytes[4] == 5
    assert decode_kol_independent(res_sp.archive_bytes) == sig.tobytes()
    assert decode_kol_independent(res_va.archive_bytes) == sig.tobytes()

    # 3. `0x04 MODE_CONDITIONAL_DELTA` K(y | x) + cryptographic BaseRequired / BaseChecksumMismatch traps
    base_arr = (np.arange(1024, dtype="<i4") * 17 + rng.integers(-50, 51, size=1024, dtype="<i4")).astype("<i4")
    target_arr = (base_arr * 2 + 123 + rng.integers(-3, 4, size=1024, dtype="<i4")).astype("<i4")
    res_c = synthesize_conditional_delta(target_arr.tobytes(), base_arr.tobytes(), elem_width=4)
    arc_c = res_c.archive_bytes
    assert arc_c[4] == 5 and arc_c[5] == 4
    assert decode_kol_independent(arc_c, base_x=base_arr.tobytes()) == target_arr.tobytes()
    with pytest.raises(ValueError, match="BaseRequired"):
        decode_kol_independent(arc_c, base_x=None)
    tampered = bytearray(base_arr.tobytes())
    tampered[0] ^= 0x01
    with pytest.raises(ValueError, match="BaseChecksumMismatch"):
        decode_kol_independent(arc_c, base_x=bytes(tampered))


# ==================== CLEAN-ROOM ARCHIVE v4 KOLVEC DECODER (`0x0B`/`0x0C`, `0x30..=0x3B`) ====================

def _i64(v: int) -> int:
    v &= 0xFFFFFFFFFFFFFFFF
    return v - 0x10000000000000000 if v >= 0x8000000000000000 else v


def _kolvec_wrap_w(v: int, w: int) -> int:
    if w == 1:
        v &= 0xFF
        return v - 0x100 if v >= 0x80 else v
    if w == 2:
        v &= 0xFFFF
        return v - 0x10000 if v >= 0x8000 else v
    if w == 4:
        v &= 0xFFFFFFFF
        return v - 0x100000000 if v >= 0x80000000 else v
    return _i64(v)


def _kolvec_zz_dec(u: int, w: int) -> int:
    assert w in (1, 2, 4, 8)
    if w < 8:
        assert u <= (1 << (8 * w)) - 1
    return (u >> 1) ^ -(u & 1)


def _kolvec_rational_to_f64_bits(num: int, den: int) -> int:
    """Clean-room pure-integer IEEE-754 binary64 round-to-nearest-even matching `kolvec.rs`."""
    if num == 0 or den == 0:
        return 0
    sign = (1 << 63) if num < 0 else 0
    a = abs(num)
    d = den
    e = a.bit_length() - d.bit_length()
    if e >= 0:
        if a < (d << e):
            e -= 1
    else:
        if (a << (-e)) < d:
            e -= 1
    biased_exp = e + 1023
    if biased_exp <= 0:
        return sign
    if biased_exp >= 2047:
        return sign | (0x7FF << 52)
    shift = 52 - e
    if shift >= 0:
        num_s = a << shift
        q, rem = divmod(num_s, d)
        d_eff = d
    else:
        d_eff = d << (-shift)
        q, rem = divmod(a, d_eff)
    twice_rem = rem << 1
    if twice_rem > d_eff or (twice_rem == d_eff and (q & 1) == 1):
        q += 1
    exp_u = biased_exp
    if q >= (1 << 53):
        q >>= 1
        exp_u += 1
        if exp_u >= 2047:
            return sign | (0x7FF << 52)
    return sign | (exp_u << 52) | (q & 0x000F_FFFF_FFFF_FFFF)


def _kolvec_apply_exceptions(exc_slice: bytes, out_chunk: bytearray, elem_count: int, w: int) -> None:
    pos = 0
    n_exc, pos = _dec_u64(exc_slice, pos)
    assert n_exc <= elem_count
    idx = 0
    for _ in range(n_exc):
        gap, pos = _dec_u64(exc_slice, pos)
        idx += gap
        assert idx < elem_count
        raw_b = exc_slice[pos : pos + w]
        assert len(raw_b) == w
        pos += w
        out_chunk[idx * w : idx * w + w] = raw_b
        idx += 1
    assert pos == len(exc_slice), "Trailing bytes in KolVec exception slice"


class _KolVecRans8Dec:
    def __init__(self, payload: bytes, n: int, w: int):
        self.w = w
        pos = 0
        flags = payload[pos]
        pos += 1
        assert flags in (0, 1)
        if n == 0:
            assert pos == len(payload)
            self.empty = True
            return
        self.empty = False
        active = payload[pos] + 1
        pos += 1
        freqs = [0] * 256
        prev_s = -1
        for _ in range(active):
            gap = payload[pos]
            pos += 1
            sym = prev_s + 1 + gap
            fm1, pos = _dec_u64(payload, pos)
            freqs[sym] = fm1 + 1
            prev_s = sym
        assert sum(freqs) == 4096
        self.sym_freq = freqs
        self.sym_start = [0] * 256
        self.slot_to_sym = [0] * 4096
        acc = 0
        for s in range(256):
            f = freqs[s]
            self.sym_start[s] = acc
            for sl in range(acc, acc + f):
                self.slot_to_sym[sl] = s
            acc += f
        self.states = list(struct.unpack_from("<8I", payload, pos))
        pos += 32
        for st in self.states:
            assert st >= (1 << 23)
        s_len, pos = _dec_u64(payload, pos)
        self.stream = payload[pos : pos + s_len]
        assert len(self.stream) == s_len
        pos += s_len
        self.spos = 0
        if w > 1:
            e_len, pos = _dec_u64(payload, pos)
            self.escapes = payload[pos : pos + e_len]
            assert len(self.escapes) == e_len
            pos += e_len
        else:
            self.escapes = b""
        self.epos = 0
        if flags & 1:
            self.exc_slice = payload[pos:]
        else:
            assert pos == len(payload)
            self.exc_slice = b""

    def decode_block(self, cnt: int) -> list[int]:
        out = [0] * 64
        RANS_L = 1 << 23
        for j in range(cnt):
            lane = j & 7
            s = self.states[lane]
            slot = s & 0xFFF
            sym = self.slot_to_sym[slot]
            ns = self.sym_freq[sym] * (s >> 12) + (slot - self.sym_start[sym])
            while ns < RANS_L:
                ns = (ns << 8) | self.stream[self.spos]
                self.spos += 1
            self.states[lane] = ns
            if self.w > 1 and sym == 255:
                extra, self.epos = _dec_u64(self.escapes, self.epos)
                u = extra + 255
            else:
                u = sym
            out[j] = _kolvec_zz_dec(u, self.w)
        return out

    def finish(self, out_chunk: bytearray, elem_count: int) -> None:
        if self.empty:
            return
        assert self.spos == len(self.stream) and self.epos == len(self.escapes)
        for st in self.states:
            assert st == (1 << 23)
        if self.exc_slice:
            _kolvec_apply_exceptions(self.exc_slice, out_chunk, elem_count, self.w)


class _KolVecBitpackDec:
    def __init__(self, payload: bytes, w: int):
        self.w = w
        self.data = payload
        flags = payload[0]
        assert flags in (0, 1)
        self.has_exc = bool(flags & 1)
        self.pos = 1

    def decode_block(self, cnt: int) -> list[int]:
        bw = self.data[self.pos]
        self.pos += 1
        assert bw <= self.w * 8
        out = [0] * 64
        if bw == 0:
            return out
        nbytes = (cnt * bw + 7) // 8
        sl = self.data[self.pos : self.pos + nbytes]
        assert len(sl) == nbytes
        self.pos += nbytes
        mask = (1 << bw) - 1
        raw_int = int.from_bytes(sl, "little")
        for j in range(cnt):
            u = (raw_int >> (j * bw)) & mask
            out[j] = _kolvec_zz_dec(u, self.w)
        # Canonical check: trailing padding bits MUST be zero
        assert (raw_int >> (cnt * bw)) == 0, "Non-zero trailing padding bits in VEC_BITPACK"
        return out

    def finish(self, out_chunk: bytearray, elem_count: int) -> None:
        if self.has_exc:
            _kolvec_apply_exceptions(self.data[self.pos :], out_chunk, elem_count, self.w)
        else:
            assert self.pos == len(self.data)


def _decode_kolvec_channel_independent(
    bytecode: bytes,
    is_bitpack: bool,
    res_bytes: bytes,
    ch_len: int,
    elem_width: int,
    prior_channels: list[bytes],
) -> bytes:
    """Clean-room independent Archive v4 `KolVec` decoder matching `spec/FORMAT.md` §3 (`0x0B`/`0x0C`, `0x30..=0x3B`)."""
    assert elem_width in (1, 2, 4, 8) and ch_len % elem_width == 0
    total_elems = ch_len // elem_width
    pos = 0
    ckpt_block_elems, pos = _dec_u64(res_bytes, pos)
    num_ckpts, pos = _dec_u64(res_bytes, pos)
    if total_elems == 0:
        assert num_ckpts == 0 and pos == len(res_bytes)
        return b""
    assert ckpt_block_elems > 0 and num_ckpts == (total_elems + ckpt_block_elems - 1) // ckpt_block_elems
    meta = []
    tot_payload = 0
    for _ in range(num_ckpts):
        clen, pos = _dec_u64(res_bytes, pos)
        carry_len = res_bytes[pos]
        pos += 1
        assert carry_len <= 8
        carry = [0] * 8
        for k in range(carry_len):
            carry[k], pos = _dec_i64(res_bytes, pos)
        tot_payload += clen
        meta.append((clen, carry, carry_len))
    assert pos + tot_payload == len(res_bytes)

    fmt_write = {1: "<b", 2: "<h", 4: "<i", 8: "<q"}[elem_width]
    full_out = bytearray()
    cur_off = pos
    for ck_idx, (clen, carry, carry_len) in enumerate(meta):
        elem_start = ck_idx * ckpt_block_elems
        elem_count = min(ckpt_block_elems, total_elems - elem_start)
        chunk_stream = res_bytes[cur_off : cur_off + clen]
        cur_off += clen

        dec = _KolVecBitpackDec(chunk_stream, elem_width) if is_bitpack else _KolVecRans8Dec(chunk_stream, elem_count, elem_width)
        vregs = [[0] * 64 for _ in range(8)]
        sregs = [0] * 16
        for k in range(carry_len):
            sregs[8 + k] = carry[k]
        out_chunk = bytearray(elem_count * elem_width)

        pc = 0
        block_off = 0
        while pc < len(bytecode):
            op = bytecode[pc]
            pc += 1
            if op == 0x00:
                break
            elif op == 0x01:
                rd = bytecode[pc]; pc += 1
                imm, pc = _dec_i64(bytecode, pc)
                sregs[rd] = imm
            elif op == 0x30:  # VLOAD_IOTA
                vd, rb, rs = bytecode[pc], bytecode[pc + 1], bytecode[pc + 2]; pc += 3
                step = sregs[rs]
                base = _i64(sregs[rb] + _i64((elem_start + block_off) * step))
                vregs[vd] = [_i64(base + j * step) for j in range(64)]
            elif op == 0x31:  # VBROADCAST
                vd, rv = bytecode[pc], bytecode[pc + 1]; pc += 2
                vregs[vd] = [sregs[rv]] * 64
            elif 0x32 <= op <= 0x36:
                vd, va = bytecode[pc], bytecode[pc + 1]; pc += 2
                if op == 0x35:
                    ma = bytecode[pc]; pc += 1
                    mode, amt = ma >> 6, ma & 63
                    vb = 0
                elif op == 0x36:
                    vb, mode = bytecode[pc], bytecode[pc + 1]; pc += 2
                    amt = 0
                else:
                    vb = bytecode[pc]; pc += 1
                    mode, amt = 0, 0
                a, b = vregs[va], vregs[vb]
                dst = [0] * 64
                for j in range(64):
                    if op == 0x32:
                        dst[j] = _i64(a[j] + b[j])
                    elif op == 0x33:
                        dst[j] = _i64(a[j] - b[j])
                    elif op == 0x34:
                        dst[j] = _i64(a[j] * b[j])
                    elif op == 0x35:
                        if mode == 0:
                            dst[j] = _i64(a[j] << amt)
                        elif mode == 1:
                            dst[j] = a[j] >> amt
                        else:
                            dst[j] = _i64((a[j] & 0xFFFFFFFFFFFFFFFF) >> amt)
                    else:
                        if mode == 0:
                            dst[j] = _i64(a[j] ^ b[j])
                        elif mode == 1:
                            dst[j] = _i64(a[j] & b[j])
                        else:
                            dst[j] = _i64(a[j] | b[j])
                vregs[vd] = dst
            elif op == 0x37:  # VFIR
                vd, flags = bytecode[pc], bytecode[pc + 1]; pc += 2
                cnt = min(64, elem_count - block_off)
                assert cnt > 0
                if flags == 0:
                    res_b = dec.decode_block(cnt)
                    prev = sregs[8]
                    for j in range(cnt):
                        prev = _kolvec_wrap_w(prev + res_b[j], elem_width)
                        vregs[vd][j] = prev
                        struct.pack_into(fmt_write, out_chunk, (block_off + j) * elem_width, prev)
                    sregs[8] = prev
                elif flags == 1:
                    res_b = dec.decode_block(cnt)
                    x1, x2 = sregs[8], sregs[9]
                    for j in range(cnt):
                        pred = _i64(2 * x1 - x2)
                        cur = _kolvec_wrap_w(pred + res_b[j], elem_width)
                        vregs[vd][j] = cur
                        struct.pack_into(fmt_write, out_chunk, (block_off + j) * elem_width, cur)
                        x2, x1 = x1, cur
                    sregs[8], sregs[9] = x1, x2
                elif flags == 2:
                    order, shift = bytecode[pc], bytecode[pc + 1]; pc += 2
                    bias, pc = _dec_i64(bytecode, pc)
                    acc = [bias] * 64
                    for _ in range(order):
                        ch_i, ch_w = bytecode[pc], bytecode[pc + 1]; pc += 2
                        coeff, pc = _dec_i64(bytecode, pc)
                        pch = prior_channels[ch_i]
                        p_fmt = {1: "<B", 2: "<h", 4: "<i", 8: "<q"}[ch_w]
                        for j in range(cnt):
                            pv = struct.unpack_from(p_fmt, pch, (elem_start + block_off + j) * ch_w)[0]
                            acc[j] = _i64(acc[j] + _i64(pv * coeff))
                    vregs[vd] = [acc[j] >> shift for j in range(64)]
                elif flags == 3:
                    order, shift = bytecode[pc], bytecode[pc + 1]; pc += 2
                    taps = [struct.unpack_from("<h", bytecode, pc + 2 * k)[0] for k in range(order)]
                    pc += 2 * order
                    res_b = dec.decode_block(cnt)
                    half = (1 << (shift - 1)) if shift > 0 else 0
                    for j in range(cnt):
                        s = half
                        for k in range(order):
                            s += taps[k] * sregs[8 + k]
                        pred = _i64(s >> shift)
                        cur = _kolvec_wrap_w(pred + res_b[j], elem_width)
                        vregs[vd][j] = cur
                        struct.pack_into(fmt_write, out_chunk, (block_off + j) * elem_width, cur)
                        for k in range(order - 1, 0, -1):
                            sregs[8 + k] = sregs[8 + k - 1]
                        sregs[8] = cur
                else:
                    raise AssertionError(f"Invalid VFIR flags {flags}")
            elif op == 0x38:  # VREAD_CH
                vd, ch_i, ch_w = bytecode[pc], bytecode[pc + 1], bytecode[pc + 2]; pc += 3
                cnt = min(64, elem_count - block_off)
                pch = prior_channels[ch_i]
                p_fmt = {1: "<B", 2: "<h", 4: "<i", 8: "<q"}[ch_w]
                for j in range(cnt):
                    vregs[vd][j] = struct.unpack_from(p_fmt, pch, (elem_start + block_off + j) * ch_w)[0]
                for j in range(cnt, 64):
                    vregs[vd][j] = 0
            elif op == 0x39:  # VSTEP_PRED
                vd, vp = bytecode[pc], bytecode[pc + 1]; pc += 2
                cnt = min(64, elem_count - block_off)
                res_b = dec.decode_block(cnt)
                for j in range(cnt):
                    cur = _kolvec_wrap_w(vregs[vp][j] + res_b[j], elem_width)
                    vregs[vd][j] = cur
                    struct.pack_into(fmt_write, out_chunk, (block_off + j) * elem_width, cur)
            elif op == 0x3A:  # VSTEP_LATENT_F64
                assert elem_width == 8
                vd, vp_raw, rm, rdiv, ro = bytecode[pc : pc + 5]; pc += 5
                mul_c, div_c, off_c = sregs[rm], sregs[rdiv], sregs[ro]
                assert div_c > 0
                cnt = min(64, elem_count - block_off)
                res_b = dec.decode_block(cnt)
                if vp_raw == 0xFF:
                    prev = sregs[8]
                    for j in range(cnt):
                        prev = _i64(prev + res_b[j])
                        vregs[vd][j] = prev
                        bits = _kolvec_rational_to_f64_bits(mul_c * prev + off_c, div_c)
                        struct.pack_into("<Q", out_chunk, (block_off + j) * 8, bits)
                    sregs[8] = prev
                else:
                    for j in range(cnt):
                        z = _i64(vregs[vp_raw][j] + res_b[j])
                        vregs[vd][j] = z
                        bits = _kolvec_rational_to_f64_bits(mul_c * z + off_c, div_c)
                        struct.pack_into("<Q", out_chunk, (block_off + j) * 8, bits)
            elif op == 0x3B:  # VLOOP_END
                rel, pc = _dec_i32(bytecode, pc)
                block_off += min(64, elem_count - block_off)
                if block_off < elem_count:
                    pc = pc + rel
            else:
                raise AssertionError(f"Unknown KolVec opcode 0x{op:02x}")

        assert block_off == elem_count
        dec.finish(out_chunk, elem_count)
        full_out.extend(out_chunk)
    return bytes(full_out)


def test_clean_room_spec_decoder_matches_rust_v4_kolvec_archives(tmp_path: Path):
    """Verify clean-room independent Python decoder reconstructs ALL Archive v4 `KolVec` features:
    64K multi-checkpoint tables, `0x0B VEC_RANS8`, `0x0C VEC_BITPACK`, `VFIR` (Delta-1/Delta-2/AR(p)/Cross-FIR),
    `VLOAD_IOTA`+`VBITOP`, and zero-FPU `VSTEP_LATENT_F64` with sparse exceptions!
    """
    import math
    from kol.arrow_duckdb import (
        build_kolvec_ar_prog,
        build_kolvec_cross_fir_prog,
        build_kolvec_delta1_prog,
        build_kolvec_delta2_prog,
        kolvec_pack_table,
    )
    from kol.asm import encode_i32, encode_i64

    rng = np.random.default_rng(20260410)

    # 1. Multi-checkpoint (> 65,536 elems = 2 checkpoints!) mixed i32 + f64 (with exception!) FramedBinary table
    n = 70_000
    c_i32 = np.cumsum(rng.integers(-8, 9, size=n)).astype("<i4")
    c_f64 = np.round(20.0 + 5.0 * np.sin(np.arange(n) * 0.002), 2).astype("<f8")
    c_f64[1234] = math.pi  # Force non-lattice exception patch!
    c_f64[66000] = math.e  # Force exception in checkpoint #1!
    kol_tbl = tmp_path / "v4_multi_ckpt_tbl.kol"
    kolvec_pack_table([c_i32, c_f64], kol_tbl)
    arc_tbl = kol_tbl.read_bytes()
    assert arc_tbl[4] == 4
    expected_tbl = np.empty((n, 12), dtype=np.uint8)
    expected_tbl[:, 0:4] = np.frombuffer(c_i32.tobytes(), dtype=np.uint8).reshape(n, 4)
    expected_tbl[:, 4:12] = np.frombuffer(c_f64.tobytes(), dtype=np.uint8).reshape(n, 8)
    assert decode_kol_independent(arc_tbl) == expected_tbl.tobytes()

    # 2. Vector ALU (`VLOAD_IOTA` + `VSHIFT` + `VBITOP XOR` + `VSTEP_PRED`) + Q12 AR(2) + Cross-Channel FIR!
    n2 = 4096
    idx = np.arange(n2, dtype=np.int64)
    y_xor = (((idx * 13) ^ (idx >> 2)) + rng.integers(-2, 3, size=n2)).astype("<i4")
    b = bytearray()
    b.extend((0x01, 0)); b.extend(encode_i64(0))
    b.extend((0x01, 1)); b.extend(encode_i64(13))
    b.extend((0x01, 2)); b.extend(encode_i64(1))
    lp = len(b)
    b.extend((0x30, 0, 0, 1))        # VLOAD_IOTA v0 = 13*i
    b.extend((0x30, 1, 0, 2))        # VLOAD_IOTA v1 = i
    b.extend((0x35, 1, 1, (1 << 6) | 2))  # VSHIFT v1 = v1 >> 2 (arith)
    b.extend((0x36, 2, 0, 1, 0))     # VBITOP XOR v2 = v0 ^ v1
    b.extend((0x39, 3, 2))           # VSTEP_PRED v3, v2
    b.append(0x3B); b.extend(encode_i32(lp - (len(b) + 1)))
    b.append(0x00)
    in_xor = tmp_path / "v4_xor.bin"
    kol_xor = tmp_path / "v4_xor.kol"
    in_xor.write_bytes(y_xor.tobytes())
    pack_file(in_xor, kol_xor, "none", [(4, bytes(b))], version=4, allow_zstd=False)
    assert decode_kol_independent(kol_xor.read_bytes()) == y_xor.tobytes()

    # 3. 2-channel FixedStride: ch0 = Q12 AR(2) (`VFIR flags=3`), ch1 = Cross-Channel FIR (`VFIR flags=2`)!
    y0 = np.zeros(n2, dtype=np.int64)
    for i in range(2, n2):
        y0[i] = ((6144 * y0[i - 1] - 2048 * y0[i - 2] + 2048) >> 12) + int(rng.integers(-5, 6))
    y0_i32 = y0.astype("<i4")
    y1_i32 = ((y0 * 3) + 100 + rng.integers(-3, 4, size=n2)).astype("<i4")
    raw_2ch = np.column_stack([y0_i32, y1_i32]).tobytes()
    in_2ch = tmp_path / "v4_2ch_ar_fir.bin"
    kol_2ch = tmp_path / "v4_2ch_ar_fir.kol"
    in_2ch.write_bytes(raw_2ch)
    pack_file(
        in_2ch,
        kol_2ch,
        "stride",
        [
            (4, build_kolvec_ar_prog([6144, -2048])),
            (4, build_kolvec_cross_fir_prog(0, 4, 3 * 4096, 100 * 4096)),
        ],
        version=4,
        allow_zstd=False,
    )
    assert decode_kol_independent(kol_2ch.read_bytes()) == raw_2ch

    # 4. Delta-2 (`VFIR flags=1`) triggering `0x0C VEC_BITPACK` (tiny uniform residuals)
    y_d2 = (np.arange(n2, dtype=np.int64) ** 2 // 100 + rng.integers(-1, 2, size=n2)).astype("<i4")
    in_d2 = tmp_path / "v4_d2.bin"
    kol_d2 = tmp_path / "v4_d2.kol"
    in_d2.write_bytes(y_d2.tobytes())
    pack_file(in_d2, kol_d2, "none", [(4, build_kolvec_delta2_prog())], version=4, allow_zstd=False)
    assert decode_kol_independent(kol_d2.read_bytes()) == y_d2.tobytes()
    # Also test Delta-1 explicitly
    kol_d1 = tmp_path / "v4_d1.kol"
    pack_file(in_d2, kol_d1, "none", [(4, build_kolvec_delta1_prog())], version=4, allow_zstd=False)
    assert decode_kol_independent(kol_d1.read_bytes()) == y_d2.tobytes()
