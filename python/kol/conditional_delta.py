"""Phase 4 (§4.3.3) — Conditional Kolmogorov Delta Archiving `K(y | x)` (`MODE_CONDITIONAL_DELTA = 0x04`).

Synthesizes nonlinear generative diffs `y = f(x) + r` against an external content-addressed base
file `x` (cryptographically bound by `SHA-256(x)` in the Archive v5 header), strictly generalizing
byte-copying delta tools (`bsdiff`, `xdelta`, `zstd --patch-from`).

Zero-Domain-Template Law: all candidate delta laws (identity, shifted offset alignment, robust
affine gain+bias, quadratic nonlinear map, closed-loop AR-delta tracking) are purely mathematical.
"""

from __future__ import annotations

import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .asm import Asm, Op, SHIFT_FOR_WIDTH
from .bridge import eval_channel_bytes, pack_conditional_delta

DTYPE_FOR_WIDTH = {1: "<i1", 2: "<i2", 4: "<i4", 8: "<i8"}


@dataclass
class ConditionalDeltaResult:
    raw_y_bytes: int
    base_x_bytes: int
    delta_kol_bytes: int
    prog_bytes: int
    residual_bytes: int
    elem_width: int
    law_name: str
    law_desc: str
    codec: str
    sha256_y: str
    archive_bytes: bytes


def _emit_cond_identity(elem_width: int, shift_x: int = 0) -> bytes:
    """`y[i] = x[clamp(i + shift_x)]` (identity or offset-shifted alignment against base_x = ch 0)."""
    a = Asm()
    a.out_count(0, 1, elem_width)  # r0 = N
    def body(b: Asm) -> None:
        b.load_imm(2, 0).load_imm(3, 1)
        if shift_x != 0:
            b.load_imm(4, shift_x)
            b.load_imm(5, 0)
            b.alu3(Op.SUB, 8, 0, 3)  # max_idx = N - 1
        lp = b.pos
        if shift_x == 0:
            b.read_ch_elem(6, 0, 2, elem_width)
        else:
            b.alu3(Op.ADD, 7, 2, 4).alu3(Op.MAX, 7, 7, 5).alu3(Op.MIN, 7, 7, 8)
            b.read_ch_elem(6, 0, 7, elem_width)
        b.emit_elem(6, elem_width)
        b.alu3(Op.ADD, 2, 2, 3).alu3(Op.CMP_LT, 9, 2, 0).jnz_back_to(9, lp)
    return a.build_with_zero_guard(0, body)


def _emit_cond_affine(elem_width: int, num: int, off: int, den: int) -> bytes:
    """`y[i] = (num * x[i] + off) // den` (gain + bias generative diff against base_x = ch 0)."""
    a = Asm()
    a.out_count(0, 1, elem_width)
    def body(b: Asm) -> None:
        b.load_imm(2, 0).load_imm(3, 1)
        b.load_imm(4, num).load_imm(5, off).load_imm(6, den)
        lp = b.pos
        b.read_ch_elem(7, 0, 2, elem_width)
        b.alu3(Op.MUL, 7, 7, 4).alu3(Op.ADD, 7, 7, 5).alu3(Op.DIV_EUCLID, 7, 7, 6)
        b.emit_elem(7, elem_width)
        b.alu3(Op.ADD, 2, 2, 3).alu3(Op.CMP_LT, 8, 2, 0).jnz_back_to(8, lp)
    return a.build_with_zero_guard(0, body)


def _emit_cond_quadratic(elem_width: int, c2: int, c1: int, c0: int, den: int) -> bytes:
    """`y[i] = (c2 * x[i]^2 + c1 * x[i] + c0) // den` (nonlinear diff against base_x = ch 0)."""
    a = Asm()
    a.out_count(0, 1, elem_width)
    def body(b: Asm) -> None:
        b.load_imm(2, 0).load_imm(3, 1)
        b.load_imm(4, c2).load_imm(5, c1).load_imm(6, c0).load_imm(7, den)
        lp = b.pos
        b.read_ch_elem(8, 0, 2, elem_width)
        b.alu3(Op.MUL, 9, 8, 8).alu3(Op.MUL, 9, 9, 4)
        b.alu3(Op.MUL, 10, 8, 5).alu3(Op.ADD, 9, 9, 10)
        b.alu3(Op.ADD, 9, 9, 6).alu3(Op.DIV_EUCLID, 9, 9, 7)
        b.emit_elem(9, elem_width)
        b.alu3(Op.ADD, 2, 2, 3).alu3(Op.CMP_LT, 11, 2, 0).jnz_back_to(11, lp)
    return a.build_with_zero_guard(0, body)


def _emit_cond_cl_ar_diff(elem_width: int, num: int, off: int, den: int, ar_q10: int) -> bytes:
    """Closed-loop `KolVM-CL` conditional predictor:
    `base_hat[i] = (num * x[i] + off) // den`
    `pred[i] = base_hat[i] + ((ar_q10 * prev_err) >> 10)`
    with causal EMA volatility context `ctx` -> `STEP_PRED`!
    Excels on spatially/temporally correlated delta fields (e.g., cloud masks over satellite grids,
    smooth low-rank weight shifts, drifting sensors)!
    """
    a = Asm()
    a.out_count(0, 1, elem_width)
    a.load_imm(2, 0)       # i
    a.load_imm(3, 1)       # 1
    a.load_imm(4, num)
    a.load_imm(5, off)
    a.load_imm(6, den)
    a.load_imm(7, ar_q10)
    a.load_imm(8, 0)       # prev_err = y[i-1] - base_hat[i-1]
    a.load_imm(9, 4)       # ema_vol
    a.load_imm(10, 10)     # shift 10
    a.load_imm(11, 2)      # shift 2
    lp = a.pos
    a.read_ch_elem(12, 0, 2, elem_width)
    a.alu3(Op.MUL, 12, 12, 4).alu3(Op.ADD, 12, 12, 5).alu3(Op.DIV_EUCLID, 12, 12, 6)  # base_hat
    a.alu3(Op.MUL, 13, 8, 7).alu3(Op.SHR, 13, 13, 10)                                 # ar * prev_err >> 10
    a.alu3(Op.ADD, 13, 12, 13)                                                        # pred
    a.alu3(Op.STEP_PRED, 14, 13, 9)                                                   # true_y
    a.alu3(Op.SUB, 8, 14, 12)                                                         # new prev_err = true_y - base_hat
    # Update volatility EMA: ema = ema - (ema >> 2) + |true_y - pred|
    a.alu3(Op.SUB, 15, 14, 13).unary(Op.ABS, 15, 15)
    a.alu3(Op.SHR, 12, 9, 11).alu3(Op.SUB, 9, 9, 12).alu3(Op.ADD, 9, 9, 15)
    a.alu3(Op.ADD, 2, 2, 3).alu3(Op.CMP_LT, 15, 2, 0).jnz_back_to(15, lp)
    a.halt()
    return a.build()


def _robust_fit_affine(x: np.ndarray, y: np.ndarray) -> tuple[int, int, int]:
    """Huber-like trimmed OLS returning exact integer `(num, off, den=4096)`."""
    n = min(len(x), len(y), 8192)
    step = max(1, min(len(x), len(y)) // n)
    xs = x[::step][:n].astype(np.float64)
    ys = y[::step][:n].astype(np.float64)
    if np.std(xs) < 1e-9:
        return 0, int(round(float(np.median(ys)) * 4096)), 4096
    # Pass 1: coarse OLS
    xm, ym = float(np.mean(xs)), float(np.mean(ys))
    vx = float(np.sum((xs - xm) ** 2))
    slope = float(np.sum((xs - xm) * (ys - ym)) / max(vx, 1e-9))
    inter = ym - slope * xm
    # Pass 2: trim top 15% outlier residuals (robust against cloud masks / sparse LoRA / spikes!)
    res = np.abs(ys - (slope * xs + inter))
    thr = float(np.percentile(res, 85)) + 1e-6
    mask = res <= thr
    if np.sum(mask) >= 16:
        xs2, ys2 = xs[mask], ys[mask]
        xm2, ym2 = float(np.mean(xs2)), float(np.mean(ys2))
        vx2 = float(np.sum((xs2 - xm2) ** 2))
        if vx2 > 1e-9:
            slope = float(np.sum((xs2 - xm2) * (ys2 - ym2)) / vx2)
            inter = ym2 - slope * xm2
    den = 4096
    num = int(round(slope * den))
    off = int(round(inter * den + den // 2))
    # Snap clean integer slopes if within 0.001
    if abs(slope - round(slope)) < 0.001 and abs(inter - round(inter)) < 0.1:
        return int(round(slope)), int(round(inter)), 1
    return num, off, den


def _robust_fit_quadratic(x: np.ndarray, y: np.ndarray) -> Optional[tuple[int, int, int, int]]:
    n = min(len(x), len(y), 4096)
    step = max(1, min(len(x), len(y)) // n)
    xs = x[::step][:n].astype(np.float64)
    ys = y[::step][:n].astype(np.float64)
    if np.std(xs) < 1e-6 or np.max(np.abs(xs)) > 1e6:
        return None
    try:
        A = np.column_stack([xs * xs, xs, np.ones_like(xs)])
        coeffs, *_ = np.linalg.lstsq(A, ys, rcond=None)
        res = np.abs(ys - A @ coeffs)
        mask = res <= (float(np.percentile(res, 85)) + 1e-6)
        if np.sum(mask) >= 24:
            coeffs, *_ = np.linalg.lstsq(A[mask], ys[mask], rcond=None)
        den = 65536
        c2 = int(round(coeffs[0] * den))
        c1 = int(round(coeffs[1] * den))
        c0 = int(round(coeffs[2] * den + den // 2))
        if abs(c2) == 0:
            return None
        return c2, c1, c0, den
    except Exception:
        return None


def _detect_best_shift(x: np.ndarray, y: np.ndarray, max_shift: int = 32) -> int:
    """Detect small alignment shift `s in [-max_shift, max_shift]` maximizing match / minimizing L1 diff."""
    n = min(len(x), len(y), 2048)
    if n < 64:
        return 0
    best_s = 0
    best_score = float("inf")
    xs = x[:n].astype(np.int64)
    ys = y[:n].astype(np.int64)
    for s in range(-max_shift, max_shift + 1):
        if s >= 0:
            d = np.abs(ys[: n - s] - xs[s:n])
        else:
            d = np.abs(ys[-s:n] - xs[: n + s])
        sc = float(np.mean(np.log2(1.0 + d.astype(np.float64))))
        if sc + 0.05 < best_score:
            best_score = sc
            best_s = s
    return best_s


def synthesize_conditional_delta(
    target_y: bytes,
    base_x: bytes,
    elem_width: Optional[int] = None,
    allow_zstd: bool = False,
) -> ConditionalDeltaResult:
    """Autonomously synthesize the shortest generative delta `K(y | x)` (`MODE_CONDITIONAL_DELTA = 0x04`)."""
    # Candidate widths (try specified width, or auto-select among divisible widths in {1, 2, 4})
    if elem_width is not None:
        widths = [elem_width]
    else:
        widths = [w for w in (4, 2, 1) if len(target_y) % w == 0 and len(base_x) % w == 0]
        if not widths:
            widths = [1]

    candidates: list[tuple[int, str, str, bytes]] = []  # (w, name, desc, bytecode)
    for w in widths:
        dt = DTYPE_FOR_WIDTH[w]
        xa = np.frombuffer(base_x[: (len(base_x) // w) * w], dtype=dt)
        ya = np.frombuffer(target_y[: (len(target_y) // w) * w], dtype=dt)
        same_len = len(xa) >= len(ya)

        # 1. Direct identity diff (`y = x + r`)
        if same_len:
            candidates.append((w, "cond_identity", f"y[i] = x[i] (w={w})", _emit_cond_identity(w, 0)))

            # 2. Shift-aligned diff (`y[i] = x[i + shift] + r`)
            sh = _detect_best_shift(xa, ya, max_shift=24)
            if sh != 0:
                candidates.append(
                    (w, "cond_shifted", f"y[i] = x[i + {sh}] (w={w})", _emit_cond_identity(w, sh))
                )

            # 3. Robust affine gain+bias (`y = (num*x + off)//den + r`)
            num, off, den = _robust_fit_affine(xa, ya)
            if not (num == den and off == 0):
                candidates.append(
                    (
                        w,
                        "cond_affine",
                        f"y[i] = ({num}*x[i] + {off}) // {den} (w={w})",
                        _emit_cond_affine(w, num, off, den),
                    )
                )

            # 4. Closed-loop AR-delta tracking (`KolVM-CL` `STEP_PRED`)
            # Estimate lag-1 autocorrelation of `y - base_hat`
            n_sub = min(len(xa), len(ya), 4096)
            base_hat = (num * xa[:n_sub].astype(np.float64) + off) / float(den)
            err = ya[:n_sub].astype(np.float64) - base_hat
            if len(err) > 16 and float(np.var(err)) > 1e-6:
                e0, e1 = err[:-1], err[1:]
                rho = float(np.dot(e0, e1) / max(float(np.dot(e0, e0)), 1e-9))
                ar_q10 = int(np.clip(round(rho * 1024), -1024, 1024))
                if abs(ar_q10) >= 64:
                    candidates.append(
                        (
                            w,
                            "cond_cl_ar_diff",
                            f"y[i] = ({num}*x[i]+{off})//{den} + ({ar_q10}*err[i-1])>>10 (KolVM-CL, w={w})",
                            _emit_cond_cl_ar_diff(w, num, off, den, ar_q10),
                        )
                    )

            # 5. Robust quadratic nonlinear diff (`y = (c2*x^2 + c1*x + c0)//den + r`)
            if w in (2, 4):
                qfit = _robust_fit_quadratic(xa, ya)
                if qfit is not None:
                    c2, c1, c0, qden = qfit
                    candidates.append(
                        (
                            w,
                            "cond_quadratic",
                            f"y[i] = ({c2}*x^2 + {c1}*x + {c0}) // {qden} (w={w})",
                            _emit_cond_quadratic(w, c2, c1, c0, qden),
                        )
                    )

        # Fallback HALT (0-order conditional baseline)
        candidates.append((w, "halt_baseline", f"HALT (w={w})", bytes([Op.HALT])))

    # Race candidates via real Rust `kol-cli pack` (`MODE_CONDITIONAL_DELTA = 0x04`, SHA-256 verified!)
    best_arc = b""
    best_meta: dict = {}
    best_cand: tuple[int, str, str, bytes] = candidates[0]

    with tempfile.TemporaryDirectory(prefix="kol_cdelta_") as tmp:
        tp = Path(tmp)
        fx = tp / "base_x.bin"
        fy = tp / "target_y.bin"
        fx.write_bytes(base_x)
        fy.write_bytes(target_y)
        for ci, cand in enumerate(candidates):
            w, name, desc, code = cand
            out_k = tp / f"c_{ci}.kol"
            try:
                meta = pack_conditional_delta(
                    target_y_path=fy,
                    base_x_path=fx,
                    out_kol_path=out_k,
                    lift_mode="none",
                    channel_specs=[(w, code)],
                    allow_zstd=allow_zstd,
                )
                arc = out_k.read_bytes()
                if not best_arc or len(arc) < len(best_arc):
                    best_arc = arc
                    best_meta = meta
                    best_cand = cand
            except Exception:
                continue

    w, name, desc, code = best_cand
    return ConditionalDeltaResult(
        raw_y_bytes=len(target_y),
        base_x_bytes=len(base_x),
        delta_kol_bytes=len(best_arc),
        prog_bytes=len(code),
        residual_bytes=int(best_meta.get("residual_bytes", 0)),
        elem_width=w,
        law_name=name,
        law_desc=desc,
        codec=str(best_meta.get("codecs", "UNKNOWN")),
        sha256_y=str(best_meta.get("sha256", "")),
        archive_bytes=best_arc,
    )
