"""Phase 1 (v0.3): Domain-Agnostic Vectorized Bottom-Up Observational-Equivalence SyGuS (`$0` LLM Cost).

Synthesizes compact `KolVM` integer/bitwise programs over the full `KolVM` grammar:
    {i, prior[k], microscope_consts, +, -, *, //, %, ^, &, |, >>, <<, abs, neg}
up to depth D <= 4 using:
  1. Unsupervised Microscope Constant Seeding (first-difference modes, wrap-jump moduli,
     difference-GCD lattices, dyadic shift-XOR ratios — ZERO domain-specific hardcoding!).
  2. Vectorized 256-sample NumPy probe evaluation with Observational Equivalence pruning
     (retaining only the lowest-bytecode-cost AST per unique 256-vector equivalence class).
  3. Affine & XOR offset absorption (`offset = median(y - e(i))`) so outer shifts cost 0 search depth.
  4. Loop-invariant constant-hoisted `KolVM` bytecode compilation (~55-70 B, >20 MB/s Rust decode)
     scored strictly by exact Rust `eval_channel_bytes` MDL total bytes.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

from kol.asm import I64_MAX, I64_MIN, READ_CH_OP_FOR_WIDTH, Asm, Op
from kol.bridge import eval_channel_bytes
from kol.kollang import compile_kollang
from kol.microscope import (
    _detect_mod_period,
    detect_diff_gcd_lattice,
    detect_wrap_jumps,
    walsh_hadamard_spectrum,
)


@dataclass(slots=True)
class _Expr:
    op: str  # "i", "prior", "const", "+", "-", "*", "//", "%", "^", "&", "|", "<<", ">>", "abs", "neg"
    val: np.ndarray  # shape (P,), dtype int64
    cost: int  # approximate bytecode cost (bytes)
    depth: int
    arg: int = 0  # constant literal or prior channel index
    left: Optional[_Expr] = None
    right: Optional[_Expr] = None

    def to_str(self) -> str:
        if self.op == "i":
            return "i"
        if self.op == "prior":
            return f"ch({self.arg}, i)"
        if self.op == "const":
            return str(self.arg)
        if self.op == "abs":
            assert self.left is not None
            return f"abs({self.left.to_str()})"
        if self.op == "neg":
            assert self.left is not None
            return f"(-{self.left.to_str()})"
        assert self.left is not None and self.right is not None
        return f"({self.left.to_str()} {self.op} {self.right.to_str()})"


def _euclid_mod_vec(a: np.ndarray, m: int) -> np.ndarray:
    """Exact Rust `rem_euclid` for positive `m > 0`."""
    return np.remainder(a, m).astype(np.int64)


def _euclid_div_vec(a: np.ndarray, d: int) -> np.ndarray:
    """Exact Rust `div_euclid` / Python `//` for positive `d > 0`."""
    return np.floor_divide(a, d).astype(np.int64)


def _extract_microscope_constants(arr: np.ndarray) -> dict[str, list[int]]:
    """Infer candidate arithmetic, shift, modulus, bitmask, and offset constants purely from signal statistics."""
    n = int(arr.size)
    sub = arr[: min(n, 4096)].astype(np.int64)
    d1 = np.diff(sub) if sub.size > 1 else np.zeros(1, dtype=np.int64)

    # 1. Shift constants (universal small dyadic shifts, prioritized by WHT shift-XOR diagnostic)
    wht = walsh_hadamard_spectrum(sub, max_pow2=256)
    shifts: list[int] = []
    if wht["best_shift_xor_k"] is not None and 1 <= int(wht["best_shift_xor_k"]) <= 8:
        shifts.append(int(wht["best_shift_xor_k"]))
    for s in (1, 2, 3, 4, 5, 6, 7, 8):
        if s not in shifts:
            shifts.append(s)

    # 2. Multiplicative / step constants from finite-difference modes, wrap detector, robust slope, & GCD
    mul_set: list[int] = []

    def _add_mul(v: int) -> None:
        if 2 <= abs(v) <= 1_000_000 and v not in mul_set:
            mul_set.append(v)

    wraps = detect_wrap_jumps(sub)
    if wraps["dominant_step"] is not None:
        ds = int(wraps["dominant_step"])
        _add_mul(ds)
        _add_mul(abs(ds))

    # Top-4 most frequent non-zero first differences
    if d1.size > 0:
        nz = d1[d1 != 0]
        if nz.size > 0:
            vals, cnts = np.unique(nz, return_counts=True)
            for idx in np.argsort(cnts)[::-1][:4]:
                v = int(vals[idx])
                _add_mul(v)
                _add_mul(abs(v))
            med_d1 = int(round(float(np.median(d1))))
            _add_mul(med_d1)
            _add_mul(abs(med_d1))

    # Robust global slopes across dyadic spans `(sub[k] - sub[0]) / k` and OLS slope
    for span in (16, 64, 256):
        if sub.size > span:
            est = int(round(float(int(sub[span]) - int(sub[0])) / float(span)))
            _add_mul(est)
            _add_mul(abs(est))
    if sub.size >= 16:
        idx_f = np.arange(sub.size, dtype=np.float64)
        idx_c = idx_f - float(np.mean(idx_f))
        denom = float(np.dot(idx_c, idx_c))
        if denom > 1e-9:
            ols_s = int(round(float(np.dot(idx_c, sub.astype(np.float64) - float(np.mean(sub))) / denom)))
            _add_mul(ols_s)
            _add_mul(abs(ols_s))

    gcd_info = detect_diff_gcd_lattice(sub)
    if gcd_info["diff_gcd"] > 1:
        _add_mul(int(gcd_info["diff_gcd"]))

    for c in (2, 3, 4, 5, 6, 7, 8, 10, 12, 16, 32, 64, 100):
        _add_mul(c)
    mul_consts = mul_set[:20]

    # 3. Modulus constants from wrap jumps, periodic detector, range span, & canonical moduli
    mod_set: list[int] = []

    def _add_mod(v: int) -> None:
        if 2 <= v <= 10_000_000 and v not in mod_set:
            mod_set.append(v)

    if wraps["wrap_modulus"] is not None:
        _add_mod(int(wraps["wrap_modulus"]))
    mod_p = _detect_mod_period(sub)
    if mod_p is not None:
        _add_mod(int(mod_p))

    # Secondary opposite-sign wrap-jump clusters (handles glitchy wrap signals!)
    if wraps["dominant_step"] is not None and d1.size > 0:
        ds = int(wraps["dominant_step"])
        opp = d1[d1 < 0] if ds > 0 else d1[d1 > 0]
        if opp.size >= 2:
            ovals, ocnts = np.unique(opp, return_counts=True)
            for idx in np.argsort(ocnts)[::-1][:3]:
                cand_m = abs(ds - int(ovals[idx]))
                if cand_m > abs(ds):
                    _add_mod(cand_m)

    lo_v = int(np.min(sub))
    hi_v = int(np.max(sub))
    span_v = hi_v - lo_v
    if 2 <= span_v <= 10_000_000:
        _add_mod(span_v + 1)
        if wraps["dominant_step"] is not None:
            _add_mod(span_v + abs(int(wraps["dominant_step"])))
    for m in (2, 4, 8, 10, 16, 24, 32, 60, 64, 100, 128, 256, 512, 1000, 1024):
        _add_mod(m)
    mod_consts = mod_set[:18]

    # 4. Bitmask constants
    mask_set = [1, 3, 7, 15, 31, 63, 127, 255, 511, 1023, 2047, 4095]
    if span_v > 0:
        bl = span_v.bit_length()
        if 1 <= bl <= 30:
            m_fit = (1 << bl) - 1
            if m_fit not in mask_set:
                mask_set.insert(0, m_fit)
    mask_consts = mask_set[:12]

    # 5. Additive / offset constants (also absorbed automatically at top level, but useful inside XOR/MOD!)
    add_set: list[int] = []
    for c in (int(sub[0]), lo_v, int(round(float(np.median(sub)))), 1, 2, 4, 8, 16):
        if c != 0 and abs(c) <= 10_000_000 and c not in add_set:
            add_set.append(c)

    return {
        "shifts": shifts,
        "muls": mul_consts,
        "mods": mod_consts,
        "masks": mask_consts,
        "adds": add_set[:8],
    }


def _collect_ast_consts(node: _Expr, out: list[int]) -> None:
    if node.op == "const":
        if node.arg not in out:
            out.append(node.arg)
        return
    if node.left is not None:
        _collect_ast_consts(node.left, out)
    if node.right is not None:
        _collect_ast_consts(node.right, out)


def _ast_max_tmp_depth(node: _Expr) -> int:
    if node.op in ("i", "prior", "const"):
        return 1
    if node.op in ("abs", "neg"):
        assert node.left is not None
        return max(1, _ast_max_tmp_depth(node.left))
    assert node.left is not None and node.right is not None
    dl = _ast_max_tmp_depth(node.left)
    dr = _ast_max_tmp_depth(node.right)
    return max(dl, dr + 1)


def _emit_sygus_ast_bytecode(
    root: _Expr,
    elem_width: int,
    prior_widths: Sequence[int],
    allow_v2: bool,
) -> bytes:
    """Compile a SyGuS AST into loop-invariant constant-hoisted `KolVM` bytecode (~55-70 B, >20 MB/s decode)."""
    consts: list[int] = []
    _collect_ast_consts(root, consts)
    # Check register budget for direct hoisted Asm:
    # r0 = N, r1 = i, r2 = const 1, r3..(3+K-1) = hoisted constants, remaining regs = eval scratch + loop cmp
    need_tmp = _ast_max_tmp_depth(root)
    # Keep at least 1 extra scratch reg for `neg` / `CMP_LT`
    can_asm = (3 + len(consts) + max(need_tmp, 2) + 1) <= 16
    if not allow_v2 and (root.op == "abs" or "//" in root.to_str() or elem_width in (2, 8)):
        can_asm = False

    if can_asm:
        a = Asm()
        a.out_count(0, 1, elem_width)  # r0 = N

        def body(b: Asm) -> None:
            b.load_imm(1, 0)  # r1 = i
            b.load_imm(2, 1)  # r2 = 1
            const_reg: dict[int, int] = {}
            next_reg = 3
            for cv in consts:
                if cv == 1:
                    const_reg[1] = 2
                else:
                    if cv < I64_MIN or cv > I64_MAX:
                        raise OverflowError("constant out of i64 range")
                    b.load_imm(next_reg, cv)
                    const_reg[cv] = next_reg
                    next_reg += 1
            scratch_base = next_reg

            bin_ops = {
                "+": Op.ADD,
                "-": Op.SUB,
                "*": Op.MUL,
                "//": Op.DIV_EUCLID,
                "%": Op.MOD,
                "^": Op.XOR,
                "&": Op.AND,
                "|": Op.OR,
                "<<": Op.SHL,
                ">>": Op.SHR,
            }

            def emit_eval(node: _Expr, dst: int, tmp_hi: int) -> int:
                """Evaluate `node`, returning the register holding its value (avoids unnecessary MOVs!)."""
                if node.op == "i":
                    return 1
                if node.op == "const":
                    return const_reg[node.arg]
                if node.op == "prior":
                    pw = prior_widths[node.arg] if node.arg < len(prior_widths) else elem_width
                    b.code.extend([READ_CH_OP_FOR_WIDTH[pw], dst, node.arg, 1])
                    return dst
                if node.op == "abs":
                    assert node.left is not None
                    rl = emit_eval(node.left, dst, tmp_hi)
                    b.unary(Op.ABS, dst, rl)
                    return dst
                if node.op == "neg":
                    assert node.left is not None
                    rl = emit_eval(node.left, dst, tmp_hi)
                    b.load_imm(tmp_hi, 0)
                    b.alu3(Op.SUB, dst, tmp_hi, rl)
                    return dst
                assert node.left is not None and node.right is not None
                # Evaluate right first if it is deeper or avoids clobbering dst
                rl = emit_eval(node.left, dst, tmp_hi)
                rr = emit_eval(node.right, tmp_hi, tmp_hi + 1)
                b.alu3(bin_ops[node.op], dst, rl, rr)
                return dst

            lp = b.pos
            res_reg = emit_eval(root, scratch_base, scratch_base + 1)
            b.emit_elem(res_reg, elem_width)
            b.alu3(Op.ADD, 1, 1, 2)
            cmp_r = scratch_base
            b.alu3(Op.CMP_LT, cmp_r, 1, 0)
            b.jnz_back_to(cmp_r, lp)

        return a.build_with_zero_guard(0, body)

    # Fallback: compile cleanly via KolLang with hoisted constants
    c_lines: list[str] = []
    c_names: dict[int, str] = {}
    for idx_c, cv in enumerate(consts):
        name = f"c{idx_c}"
        c_names[cv] = name
        c_lines.append(f"{name} = {cv}")

    def to_kl(node: _Expr) -> str:
        if node.op == "i":
            return "i"
        if node.op == "const":
            return c_names[node.arg]
        if node.op == "prior":
            pw = prior_widths[node.arg] if node.arg < len(prior_widths) else elem_width
            fn = {1: "ch_u8", 2: "ch_i16", 4: "ch_i32", 8: "ch_i64"}[pw]
            return f"{fn}({node.arg}, i)"
        if node.op == "abs":
            assert node.left is not None
            return f"abs({to_kl(node.left)})"
        if node.op == "neg":
            assert node.left is not None
            return f"(-({to_kl(node.left)}))"
        assert node.left is not None and node.right is not None
        return f"({to_kl(node.left)} {node.op} {to_kl(node.right)})"

    src = "\n".join(c_lines + ["for i in range(N):", f"    emit({to_kl(root)})"]) + "\n"
    return compile_kollang(src, elem_width=elem_width)


def solve_sygus_channel(
    ch_bytes: bytes,
    arr: np.ndarray,
    elem_width: int = 4,
    prior_arrays: Sequence[np.ndarray] = (),
    prior_bytes: Sequence[bytes] = (),
    prior_widths: Optional[Sequence[int]] = None,
    allow_v2: bool = True,
    allow_zstd: bool = True,
    time_budget_ms: float = 220.0,
) -> list:
    """Synthesize compact integer/bitwise `KolVM` programs at `$0` LLM cost via Vectorized OE-SyGuS.

    Returns a list of MDL-scored `SolverCandidate` objects (empty if no candidate beats baseline).
    """
    from kol.solvers import SolverCandidate  # local import avoids circular dependency

    n = int(arr.size)
    if n < 32:
        return []

    t0 = time.perf_counter()
    deadline = t0 + time_budget_ms / 1000.0
    p_widths = list(prior_widths) if prior_widths is not None else [elem_width] * len(prior_bytes)

    # 256-sample probe combining dense head (0..191) and full-file tail/middle span (prevents prefix overfitting!)
    if n <= 256:
        probe_idx = np.arange(n, dtype=np.int64)
    else:
        head = np.arange(192, dtype=np.int64)
        span = np.linspace(192, n - 1, 64, dtype=np.int64)
        probe_idx = np.unique(np.concatenate([head, span]))
    P = int(probe_idx.size)
    y_probe = arr[probe_idx].astype(np.int64)

    # Baseline constant proxy MDL on probe
    y_med = int(np.median(y_probe))
    base_err = np.abs(y_probe - y_med).astype(np.float64)
    base_bits = float(np.mean(np.log2(1.0 + base_err))) * P
    if base_bits < 1e-6:
        return []  # Constant signal already solved by poly_const

    consts = _extract_microscope_constants(arr)

    # Observational-Equivalence table: bytes(val_vec) -> shortest bytecode cost seen so far
    obs_eq: dict[bytes, int] = {}
    # Ranked top synthesized expressions: list of (proxy_mdl_bits, exact_frac, expr_with_offset)
    top_hits: list[tuple[float, float, _Expr]] = []
    best_exact_frac = 0.0
    best_proxy_bits = base_bits

    def _record_score(node: _Expr) -> None:
        nonlocal best_exact_frac, best_proxy_bits
        # 1. Optimal additive offset absorption: `offset = median(y_probe - val)`
        diff = y_probe - node.val
        off = int(np.median(diff))
        err = diff - off
        exact_frac = float(np.mean(err == 0))
        log_bits = float(np.mean(np.log2(1.0 + np.abs(err).astype(np.float64)))) * P
        extra_cost = 7 if off != 0 else 0
        proxy = log_bits + 8.0 * (node.cost + extra_cost)
        if proxy < base_bits * 0.85 or exact_frac >= 0.45:
            final_node = node
            if off != 0:
                c_off = _Expr("const", np.full(P, off, dtype=np.int64), 4, 0, arg=off)
                final_node = _Expr("+", node.val + off, node.cost + 7, node.depth + 1, left=node, right=c_off)
            top_hits.append((proxy, exact_frac, final_node))
            if exact_frac > best_exact_frac:
                best_exact_frac = exact_frac
            if proxy < best_proxy_bits:
                best_proxy_bits = proxy

        # 2. Constant XOR offset absorption (catches `(expr) ^ mask` where mask wasn't in const pool)
        if exact_frac < 0.85:
            xd = y_probe ^ node.val
            # Fast mode check using median/first element
            c0 = int(xd[0])
            x_exact = float(np.mean(xd == c0))
            if x_exact >= 0.60 and x_exact > exact_frac + 0.15:
                x_err = np.abs(y_probe - (node.val ^ c0)).astype(np.float64)
                x_proxy = float(np.mean(np.log2(1.0 + x_err))) * P + 8.0 * (node.cost + 7)
                c_xn = _Expr("const", np.full(P, c0, dtype=np.int64), 4, 0, arg=c0)
                x_node = _Expr("^", node.val ^ c0, node.cost + 7, node.depth + 1, left=node, right=c_xn)
                top_hits.append((x_proxy, x_exact, x_node))
                if x_exact > best_exact_frac:
                    best_exact_frac = x_exact
                if x_proxy < best_proxy_bits:
                    best_proxy_bits = x_proxy

    def _register(node: _Expr, bucket: list[_Expr], score: bool = True) -> bool:
        key = node.val.tobytes()
        prev = obs_eq.get(key)
        if prev is not None and prev <= node.cost:
            return False
        obs_eq[key] = node.cost
        bucket.append(node)
        if score:
            _record_score(node)
        return True

    def _const_node(c: int) -> _Expr:
        return _Expr("const", np.full(P, c, dtype=np.int64), 3 if abs(c) < 64 else 4, 0, arg=c)

    # ==================== DEPTH 0: TERMINALS ====================
    d0_vars: list[_Expr] = []
    i_node = _Expr("i", probe_idx.copy(), 1, 0)
    _register(i_node, d0_vars, score=True)

    # Up to 3 prior channels (matching length `n`) ranked by absolute correlation with target
    if prior_arrays:
        prior_cands: list[tuple[float, int, np.ndarray]] = []
        yf = y_probe.astype(np.float64)
        ystd = float(np.std(yf))
        for k, pa in enumerate(prior_arrays):
            if pa.size != n:
                continue
            pv = pa[probe_idx].astype(np.int64)
            pstd = float(np.std(pv.astype(np.float64)))
            corr = abs(float(np.corrcoef(yf, pv.astype(np.float64))[0, 1])) if (ystd > 1e-9 and pstd > 1e-9) else 0.0
            prior_cands.append((corr, k, pv))
        prior_cands.sort(key=lambda x: -x[0])
        for _, k, pv in prior_cands[:3]:
            _register(_Expr("prior", pv, 4, 0, arg=k), d0_vars, score=True)

    # ==================== DEPTH 1: SINGLE-OP EXPRESSIONS ====================
    d1_nodes: list[_Expr] = []
    d1_linear: list[_Expr] = list(d0_vars)  # linear/multiplicative/prior pool
    d1_bitwise: list[_Expr] = list(d0_vars)  # shift/mask/mod/div pool

    with np.errstate(over="ignore"):
        for v in d0_vars:
            # Shifts >> s and << s
            for s in consts["shifts"]:
                cn = _const_node(s)
                n_shr = _Expr(">>", np.right_shift(v.val, s), v.cost + 5, 1, left=v, right=cn)
                if _register(n_shr, d1_nodes):
                    d1_bitwise.append(n_shr)
                if s <= 6:
                    n_shl = _Expr("<<", np.left_shift(v.val, s), v.cost + 5, 1, left=v, right=cn)
                    if _register(n_shl, d1_nodes):
                        d1_bitwise.append(n_shl)

            # Multiplications v * c
            for c in consts["muls"]:
                cn = _const_node(c)
                n_mul = _Expr("*", v.val * np.int64(c), v.cost + 6, 1, left=v, right=cn)
                if _register(n_mul, d1_nodes):
                    d1_linear.append(n_mul)

            # Modulo v % m
            for m in consts["mods"]:
                cn = _const_node(m)
                n_mod = _Expr("%", _euclid_mod_vec(v.val, m), v.cost + 6, 1, left=v, right=cn)
                if _register(n_mod, d1_nodes):
                    d1_bitwise.append(n_mod)

            # Floor division v // d (requires v2 DIV_EUCLID)
            if allow_v2:
                div_pool = [2, 3, 4, 5, 8, 10, 12, 16, 24, 32, 60, 64, 100, 1000]
                for d in div_pool:
                    cn = _const_node(d)
                    n_div = _Expr("//", _euclid_div_vec(v.val, d), v.cost + 6, 1, left=v, right=cn)
                    if _register(n_div, d1_nodes):
                        d1_bitwise.append(n_div)

            # Bitmask v & m
            for mask in consts["masks"]:
                cn = _const_node(mask)
                n_and = _Expr("&", v.val & np.int64(mask), v.cost + 6, 1, left=v, right=cn)
                if _register(n_and, d1_nodes):
                    d1_bitwise.append(n_and)

            # Constant XOR v ^ c (useful when an inner constant is XORed)
            for c in consts["adds"][:4]:
                cn = _const_node(c)
                n_xor = _Expr("^", v.val ^ np.int64(c), v.cost + 6, 1, left=v, right=cn)
                _register(n_xor, d1_nodes)

            # Unary abs(v)
            if allow_v2 and np.any(v.val < 0):
                n_abs = _Expr("abs", np.abs(v.val).astype(np.int64), v.cost + 3, 1, left=v)
                if _register(n_abs, d1_nodes):
                    d1_linear.append(n_abs)

        # Pairwise variable ops at Depth 1 (e.g., ch0 + ch1, ch0 ^ i, ch0 * ch1)
        for ia in range(len(d0_vars)):
            for ib in range(ia + 1, len(d0_vars)):
                va, vb = d0_vars[ia], d0_vars[ib]
                for op_s, res_v in (
                    ("+", va.val + vb.val),
                    ("-", va.val - vb.val),
                    ("*", va.val * vb.val),
                    ("^", va.val ^ vb.val),
                    ("&", va.val & vb.val),
                    ("|", va.val | vb.val),
                ):
                    nd = _Expr(op_s, res_v, va.cost + vb.cost + 4, 1, left=va, right=vb)
                    if _register(nd, d1_nodes):
                        d1_linear.append(nd)

    # ==================== DEPTH 2: UNARY/CONST EXTENSIONS + VECTORIZED PAIRWISE MATRIX ====================
    d2_nodes: list[_Expr] = []
    if best_exact_frac < 0.94 and time.perf_counter() < deadline:
        with np.errstate(over="ignore"):
            # 2a. `(e1) op const` — discovers `(185*i) % 5000`, `(a*i + b) % M`, `(i * c) >> s`, `(i % m) * c`, etc.
            for e in d1_nodes:
                if time.perf_counter() >= deadline or best_exact_frac >= 0.94:
                    break
                if e.op in ("*", "+", "-"):
                    for m in consts["mods"]:
                        cn = _const_node(m)
                        nd = _Expr("%", _euclid_mod_vec(e.val, m), e.cost + 6, 2, left=e, right=cn)
                        _register(nd, d2_nodes)
                    for s in consts["shifts"][:5]:
                        cn = _const_node(s)
                        nd = _Expr(">>", np.right_shift(e.val, s), e.cost + 5, 2, left=e, right=cn)
                        _register(nd, d2_nodes)
                    for mask in consts["masks"][:6]:
                        cn = _const_node(mask)
                        nd = _Expr("&", e.val & np.int64(mask), e.cost + 6, 2, left=e, right=cn)
                        _register(nd, d2_nodes)
                    if allow_v2:
                        for d in (2, 4, 8, 10, 16, 100, 256, 1000):
                            cn = _const_node(d)
                            nd = _Expr("//", _euclid_div_vec(e.val, d), e.cost + 6, 2, left=e, right=cn)
                            _register(nd, d2_nodes)
                elif e.op in ("%", ">>", "<<", "&", "//"):
                    for c in consts["muls"][:8]:
                        cn = _const_node(c)
                        nd = _Expr("*", e.val * np.int64(c), e.cost + 6, 2, left=e, right=cn)
                        _register(nd, d2_nodes)

            # 2b. Shifted modular affine `((a*i) + b) % M` for top linear slopes & wrap moduli
            if best_exact_frac < 0.94 and time.perf_counter() < deadline:
                for e in [x for x in d1_linear if x.op == "*"][:8]:
                    for b_off in consts["adds"][:3]:
                        cb = _const_node(b_off)
                        shifted = _Expr("+", e.val + np.int64(b_off), e.cost + 6, 2, left=e, right=cb)
                        for m in consts["mods"][:4]:
                            cm = _const_node(m)
                            nd = _Expr("%", _euclid_mod_vec(shifted.val, m), shifted.cost + 6, 3, left=shifted, right=cm)
                            _register(nd, d2_nodes)

            # 2c. Ultra-fast Vectorized Pairwise Matrix Combine `pool_a [op] pool_b` for op in {^, +, -, &, |}
            # Discovers `(13*i) ^ (i>>2)`, `(a*i) ^ (b*i)`, `(i & m) + (i >> s)`, `(ch0 * a) ^ (i >> s)`, etc.!
            if best_exact_frac < 0.94 and time.perf_counter() < deadline:
                # Balance `i`-rooted and `prior`-rooted linear expressions so prior channels aren't crowded out!
                prior_lin = [e for e in d1_linear if e.op == "prior" or (e.left is not None and e.left.op == "prior")]
                idx_lin = [e for e in d1_linear if not (e.op == "prior" or (e.left is not None and e.left.op == "prior"))]
                if prior_lin:
                    pool_a = (idx_lin[:14] + prior_lin[:14])[:28]
                else:
                    pool_a = d1_linear[:24]
                pool_b = d1_bitwise[:24]
                if pool_a and pool_b:
                    A = np.stack([e.val for e in pool_a], axis=0)  # (Na, P)
                    B = np.stack([e.val for e in pool_b], axis=0)  # (Nb, P)
                    mid_pos = P // 2

                    for op_s in ("^", "+", "-", "&", "|"):
                        if best_exact_frac >= 0.94 or time.perf_counter() >= deadline:
                            break
                        if op_s == "^":
                            M = np.bitwise_xor(A[:, None, :], B[None, :, :])
                        elif op_s == "+":
                            M = A[:, None, :] + B[None, :, :]
                        elif op_s == "-":
                            M = A[:, None, :] - B[None, :, :]
                        elif op_s == "&":
                            M = np.bitwise_and(A[:, None, :], B[None, :, :])
                        else:
                            M = np.bitwise_or(A[:, None, :], B[None, :, :])

                        diff_m = y_probe[None, None, :] - M
                        # Exact O(P) median via partition along last axis (3x faster than np.median!)
                        off_m = np.partition(diff_m, mid_pos, axis=2)[:, :, mid_pos : mid_pos + 1]
                        err_m = diff_m - off_m
                        exact_m = np.mean(err_m == 0, axis=2)
                        l1_m = np.mean(np.log2(1.0 + np.abs(err_m).astype(np.float64)), axis=2)

                        # Grab top-3 by exact match AND top-3 by lowest log-L1 surrogate
                        flat_ex = np.argsort(exact_m.ravel())[-3:][::-1]
                        flat_l1 = np.argsort(l1_m.ravel())[:3]
                        pick_set = list(dict.fromkeys(list(flat_ex) + list(flat_l1)))
                        nb = len(pool_b)
                        for flat_idx in pick_set:
                            ia, ib = divmod(int(flat_idx), nb)
                            ea, eb = pool_a[ia], pool_b[ib]
                            if ea is eb and op_s in ("^", "-", "&", "|"):
                                continue
                            val_ab = M[ia, ib]
                            nd = _Expr(op_s, val_ab.copy(), ea.cost + eb.cost + 4, 2, left=ea, right=eb)
                            _register(nd, d2_nodes)

    # ==================== DEPTH 3: TARGETED BEAM EXTENSION (IF NOT YET >= 90% EXACT) ====================
    if best_exact_frac < 0.90 and top_hits and time.perf_counter() < deadline:
        # Take top-10 lowest-proxy Depth-2 nodes and combine with Depth-1 bitwise/shift/mod pool
        top_hits.sort(key=lambda t: (t[0], -t[1]))
        beam_a: list[_Expr] = []
        seen_str: set[str] = set()
        for _, _, ex in top_hits:
            # Unwrap outer additive offset so we extend the inner structure cleanly
            base_ex = ex.left if (ex.op == "+" and ex.right is not None and ex.right.op == "const") else ex
            s_repr = base_ex.to_str()
            if s_repr not in seen_str and base_ex.depth <= 2:
                seen_str.add(s_repr)
                beam_a.append(base_ex)
                if len(beam_a) >= 10:
                    break
        pool_b3 = d1_bitwise[:16]
        if beam_a and pool_b3:
            with np.errstate(over="ignore"):
                A3 = np.stack([e.val for e in beam_a], axis=0)
                B3 = np.stack([e.val for e in pool_b3], axis=0)
                mid_pos = P // 2
                for op_s in ("^", "+", "-"):
                    if best_exact_frac >= 0.92 or time.perf_counter() >= deadline:
                        break
                    if op_s == "^":
                        M3 = np.bitwise_xor(A3[:, None, :], B3[None, :, :])
                    elif op_s == "+":
                        M3 = A3[:, None, :] + B3[None, :, :]
                    else:
                        M3 = A3[:, None, :] - B3[None, :, :]
                    diff3 = y_probe[None, None, :] - M3
                    off3 = np.partition(diff3, mid_pos, axis=2)[:, :, mid_pos : mid_pos + 1]
                    err3 = diff3 - off3
                    l1_3 = np.mean(np.log2(1.0 + np.abs(err3).astype(np.float64)), axis=2)
                    nb3 = len(pool_b3)
                    for flat_idx in np.argsort(l1_3.ravel())[:3]:
                        ia, ib = divmod(int(flat_idx), nb3)
                        ea, eb = beam_a[ia], pool_b3[ib]
                        nd = _Expr(op_s, M3[ia, ib].copy(), ea.cost + eb.cost + 4, 3, left=ea, right=eb)
                        _register(nd, d2_nodes)

    if not top_hits:
        return []

    # ==================== COMPILE & MDL-VERIFY TOP-3 DISTINCT CANDIDATES IN RUST ====================
    top_hits.sort(key=lambda t: (t[0], -t[1]))
    chosen_asts: list[tuple[float, float, _Expr]] = []
    seen_formulas: set[str] = set()
    for proxy, ex_f, expr in top_hits:
        fs = expr.to_str()
        if fs in seen_formulas:
            continue
        seen_formulas.add(fs)
        chosen_asts.append((proxy, ex_f, expr))
        if len(chosen_asts) >= 3:
            break

    scored_out: list[SolverCandidate] = []
    for _, ex_f, expr in chosen_asts:
        try:
            code = _emit_sygus_ast_bytecode(expr, elem_width, p_widths, allow_v2=allow_v2)
        except Exception:
            continue
        stats = eval_channel_bytes(
            ch_bytes,
            elem_width,
            code,
            prior_bytes,
            allow_v2=allow_v2,
            allow_zstd=allow_zstd,
        )
        if stats.get("ok"):
            scored_out.append(
                SolverCandidate(
                    solver_name="sygus_oe",
                    description=f"SyGuS: y[i] = {expr.to_str()} (probe_exact={ex_f * 100:.1f}%)",
                    elem_width=elem_width,
                    bytecode=code,
                    eval_stats=stats,
                )
            )
    return scored_out
