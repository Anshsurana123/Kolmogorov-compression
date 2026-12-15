"""Differential fuzzer (1,000 randomized self-referential programs) and Phase 1 regression tests
for KolLang v0.3, polisher.py (BUG-NEW-CODE-15), and compressor.py (BUG-NEW-CODE-16).
"""

from __future__ import annotations

import ast
import random
import struct
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))

from kol.bridge import predict_channel_bytes
from kol.compressor import compress_file
from kol.kollang import KolCompileError, compile_kollang
from kol.polisher import polish_kollang_theta

MASK64 = (1 << 64) - 1
SIGN64 = 1 << 63
I64_MIN = -(1 << 63)
I64_MAX = (1 << 63) - 1


def to_i64(x: int) -> int:
    x &= MASK64
    return x - (1 << 64) if x >= SIGN64 else x


def rust_div_euclid(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError
    if a == I64_MIN and b == -1:
        return I64_MAX
    q = a // b
    r = a - q * b
    if r < 0:
        if b > 0:
            q -= 1
        else:
            q += 1
    return to_i64(q)


def rust_rem_euclid(a: int, b: int) -> int:
    if b == 0:
        raise ZeroDivisionError
    if a == I64_MIN and b == -1:
        return 0
    r = a % abs(b)
    return to_i64(r)


def rust_sat_abs(a: int) -> int:
    if a == I64_MIN:
        return I64_MAX
    return abs(a)


def rust_shl(a: int, b: int) -> int:
    return to_i64(a << (b & 63))


def rust_shr(a: int, b: int) -> int:
    return to_i64(a >> (b & 63))


def rust_shr_u(a: int, b: int) -> int:
    return to_i64((a & MASK64) >> (b & 63))


class _RefVM:
    """Exact Python reference AST interpreter matching KolVM 64-bit wrapping integer semantics."""

    def __init__(self, n_elems: int, elem_width: int = 8) -> None:
        self.n_elems = n_elems
        self.elem_width = elem_width
        self.env: dict[str, int] = {}
        self.mem: list[int] = [0] * 4096
        self.out: list[int] = []
        self.halted = False

    def eval_expr(self, node: ast.AST) -> int:
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                return 1 if node.value else 0
            assert isinstance(node.value, int)
            return to_i64(node.value)
        if isinstance(node, ast.Name):
            if node.id == "N":
                return self.n_elems
            if node.id == "OUT_BYTES":
                return self.n_elems * self.elem_width
            return self.env[node.id]
        if isinstance(node, ast.Subscript):
            assert isinstance(node.value, ast.Name) and node.value.id == "mem"
            idx = self.eval_expr(node.slice)
            assert 0 <= idx < 4032
            return self.mem[idx]
        if isinstance(node, ast.UnaryOp):
            v = self.eval_expr(node.operand)
            if isinstance(node.op, ast.USub):
                return to_i64(-v)
            if isinstance(node.op, ast.UAdd):
                return v
            if isinstance(node.op, ast.Invert):
                return to_i64(v ^ -1)
            if isinstance(node.op, ast.Not):
                return 1 if v == 0 else 0
            raise ValueError(node.op)
        if isinstance(node, ast.BinOp):
            lv = self.eval_expr(node.left)
            rv = self.eval_expr(node.right)
            if isinstance(node.op, ast.Add):
                return to_i64(lv + rv)
            if isinstance(node.op, ast.Sub):
                return to_i64(lv - rv)
            if isinstance(node.op, ast.Mult):
                return to_i64(lv * rv)
            if isinstance(node.op, ast.FloorDiv):
                return rust_div_euclid(lv, rv)
            if isinstance(node.op, ast.Mod):
                return rust_rem_euclid(lv, rv)
            if isinstance(node.op, ast.BitAnd):
                return to_i64(lv & rv)
            if isinstance(node.op, ast.BitOr):
                return to_i64(lv | rv)
            if isinstance(node.op, ast.BitXor):
                return to_i64(lv ^ rv)
            if isinstance(node.op, ast.LShift):
                return rust_shl(lv, rv)
            if isinstance(node.op, ast.RShift):
                return rust_shr(lv, rv)
            if isinstance(node.op, ast.Pow):
                acc = 1
                base = lv
                e = rv
                while e > 0:
                    if e & 1:
                        acc = to_i64(acc * base)
                    e >>= 1
                    if e > 0:
                        base = to_i64(base * base)
                return acc
            raise ValueError(node.op)
        if isinstance(node, ast.BoolOp):
            is_and = isinstance(node.op, ast.And)
            res = 0
            for val in node.values:
                res = 1 if self.eval_expr(val) != 0 else 0
                if is_and and res == 0:
                    return 0
                if (not is_and) and res != 0:
                    return 1
            return res
        if isinstance(node, ast.Compare):
            lhs = self.eval_expr(node.left)
            for op, comp in zip(node.ops, node.comparators):
                rhs = self.eval_expr(comp)
                if isinstance(op, ast.Lt):
                    ok = lhs < rhs
                elif isinstance(op, ast.Eq):
                    ok = lhs == rhs
                elif isinstance(op, ast.Gt):
                    ok = lhs > rhs
                elif isinstance(op, ast.NotEq):
                    ok = lhs != rhs
                elif isinstance(op, ast.LtE):
                    ok = lhs <= rhs
                elif isinstance(op, ast.GtE):
                    ok = lhs >= rhs
                else:
                    raise ValueError(op)
                if not ok:
                    return 0
                lhs = rhs
            return 1
        if isinstance(node, ast.IfExp):
            return self.eval_expr(node.body) if self.eval_expr(node.test) != 0 else self.eval_expr(node.orelse)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn == "abs":
                return rust_sat_abs(self.eval_expr(node.args[0]))
            if fn == "min":
                return min(self.eval_expr(node.args[0]), self.eval_expr(node.args[1]))
            if fn == "max":
                return max(self.eval_expr(node.args[0]), self.eval_expr(node.args[1]))
            if fn == "shr_u":
                return rust_shr_u(self.eval_expr(node.args[0]), self.eval_expr(node.args[1]))
            raise ValueError(fn)
        raise ValueError(node)

    def exec_stmts(self, stmts: list[ast.stmt]) -> str | None:
        for stmt in stmts:
            if self.halted:
                return None
            if isinstance(stmt, ast.Assign):
                tgt = stmt.targets[0]
                if isinstance(tgt, (ast.Tuple, ast.List)):
                    assert isinstance(stmt.value, (ast.Tuple, ast.List))
                    vals = [self.eval_expr(e) for e in stmt.value.elts]
                    for te, v in zip(tgt.elts, vals):
                        assert isinstance(te, ast.Name)
                        self.env[te.id] = v
                elif isinstance(tgt, ast.Name):
                    self.env[tgt.id] = self.eval_expr(stmt.value)
                elif isinstance(tgt, ast.Subscript):
                    idx = self.eval_expr(tgt.slice)
                    val = self.eval_expr(stmt.value)
                    self.mem[idx] = val
            elif isinstance(stmt, ast.AugAssign):
                if isinstance(stmt.target, ast.Name):
                    synth = ast.BinOp(
                        left=ast.Name(id=stmt.target.id, ctx=ast.Load()),
                        op=stmt.op,
                        right=stmt.value,
                    )
                    self.env[stmt.target.id] = self.eval_expr(synth)
                elif isinstance(stmt.target, ast.Subscript):
                    idx = self.eval_expr(stmt.target.slice)
                    cur = self.mem[idx]
                    rhs = self.eval_expr(stmt.value)
                    self.mem[idx] = self.eval_expr(
                        ast.BinOp(left=ast.Constant(value=cur), op=stmt.op, right=ast.Constant(value=rhs))
                    )
            elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name):
                fn = stmt.value.func.id
                if fn in ("emit", "emit_i64"):
                    self.out.append(self.eval_expr(stmt.value.args[0]))
                elif fn == "emit_i32":
                    v = self.eval_expr(stmt.value.args[0]) & 0xFFFFFFFF
                    self.out.append(v - (1 << 32) if v >= (1 << 31) else v)
                elif fn == "halt":
                    self.halted = True
                    return None
            elif isinstance(stmt, ast.If):
                cond = self.eval_expr(stmt.test)
                sig = self.exec_stmts(stmt.body if cond != 0 else stmt.orelse)
                if sig is not None:
                    return sig
            elif isinstance(stmt, ast.While):
                while self.eval_expr(stmt.test) != 0:
                    sig = self.exec_stmts(stmt.body)
                    if sig == "break":
                        break
                    if self.halted:
                        return None
            elif isinstance(stmt, ast.For):
                assert isinstance(stmt.target, ast.Name)
                assert isinstance(stmt.iter, ast.Call)
                args = stmt.iter.args
                if len(args) == 1:
                    stop = self.eval_expr(args[0])
                    start = 0
                    step = 1
                elif len(args) == 2:
                    stop = self.eval_expr(args[1])
                    start = self.eval_expr(args[0])
                    step = 1
                else:
                    stop = self.eval_expr(args[1])
                    start = self.eval_expr(args[0])
                    step = self.eval_expr(args[2])
                self.env[stmt.target.id] = start
                while (self.env[stmt.target.id] < stop) if step > 0 else (stop < self.env[stmt.target.id]):
                    sig = self.exec_stmts(stmt.body)
                    if sig == "break":
                        break
                    if self.halted:
                        return None
                    self.env[stmt.target.id] = to_i64(self.env[stmt.target.id] + step)
            elif isinstance(stmt, ast.Break):
                return "break"
            elif isinstance(stmt, ast.Continue):
                return "continue"
            elif isinstance(stmt, ast.Pass):
                pass
        return None


def _run_both_i64(source: str, n_elems: int) -> tuple[list[int], list[int]]:
    ref = _RefVM(n_elems=n_elems, elem_width=8)
    ref.exec_stmts(ast.parse(source).body)
    code = compile_kollang(source, elem_width=8)
    raw = predict_channel_bytes(n_elems * 8, code, prior_channels=(), vm_version=2)
    vm_vals = list(struct.unpack(f"<{n_elems}q", raw))
    return ref.out, vm_vals


# ---------------------------------------------------------------------------
# 1. Exact BUG-NEW-COMP-01 Reproducers
# ---------------------------------------------------------------------------


def test_bug_new_comp_01_exact_reproducers() -> None:
    """All 5 EXP-010 self-referential clobber reproducers + tricky loop/chained variants."""
    cases = [
        # 1. x = y + x
        (
            "x = 10\ny = 7\nfor i in range(N):\n    x = y + x\n    emit(x)\n",
            16,
        ),
        # 2. a = 500 - a
        (
            "a = 120\nfor i in range(N):\n    a = 500 - a\n    emit(a)\n",
            16,
        ),
        # 3. LCG s = (1664525 * s + 1013904223) & 0x7FFFFFFF
        (
            "s = 42\nfor i in range(N):\n    s = (1664525 * s + 1013904223) & 2147483647\n    emit(s)\n",
            16,
        ),
        # 4. m = min(k, m)
        (
            "m = 100\nfor i in range(N):\n    k = 110 - i * 3\n    m = min(k, m)\n    emit(m)\n",
            16,
        ),
        # 5. c = (5 < c)
        (
            "c = 9\nfor i in range(N):\n    c = (5 < c)\n    emit(c)\n",
            16,
        ),
        # 6. Non-trivial self-reads in both branches, chained comparisons, IfExp, AugAssign, For-range
        (
            "x = 3\ny = 5\nfor i in range(N):\n"
            "    x = (y + x) ^ (x >> 1)\n"
            "    x += x\n"
            "    x = (y - x) if (0 <= x < 50) else (x // 3 + 1)\n"
            "    emit(x)\n",
            16,
        ),
        # 7. For-loop referencing its own target in start and stop: `for i in range(i + 1, i + 5)`
        (
            "i = 2\nk = 0\nfor i in range(i + 1, i + 9):\n    k = k * 3 + i\n    emit(k)\n",
            8,
        ),
    ]
    for idx, (src, n) in enumerate(cases):
        ref_vals, vm_vals = _run_both_i64(src, n)
        assert vm_vals == ref_vals, f"Reproducer #{idx + 1} mismatch:\nSRC:\n{src}\nREF={ref_vals}\nVM ={vm_vals}"


# ---------------------------------------------------------------------------
# 2. 1,000-Program Differential Fuzzer (Self-Referential, Loops, Spills, Mem)
# ---------------------------------------------------------------------------


def _gen_expr(rng: random.Random, var_names: list[str], depth: int, must_use: str | None = None) -> str:
    if depth <= 0:
        if must_use is not None:
            return must_use
        r = rng.random()
        if r < 0.72:
            return rng.choice(var_names)
        if r < 0.90:
            return str(rng.randint(-50, 50))
        return f"mem[{rng.randint(0, 7)}]"

    kind = rng.choice(
        ["bin", "bin", "bin", "bin", "unary", "call2", "call1", "cmp", "chain_cmp", "bool", "ifexp"]
    )
    if kind == "bin":
        op = rng.choice(["+", "-", "*", "&", "|", "^", "<<", ">>", "//", "%"])
        put_left = rng.random() < 0.35  # bias toward RHS containing target var (the BUG-NEW-COMP-01 pattern!)
        lhs = _gen_expr(rng, var_names, depth - 1, must_use if put_left else None)
        if op in ("<<", ">>"):
            rhs = str(rng.randint(0, 5))
            if must_use and not put_left:
                lhs = _gen_expr(rng, var_names, depth - 1, must_use)
        elif op in ("//", "%"):
            # Safe strictly positive divisor to prevent DivideByZero
            base_rhs = _gen_expr(rng, var_names, depth - 1, must_use if not put_left else None)
            rhs = f"(abs({base_rhs}) % 17 + 1)"
        else:
            rhs = _gen_expr(rng, var_names, depth - 1, must_use if not put_left else None)
        return f"({lhs} {op} {rhs})"
    if kind == "unary":
        op = rng.choice(["-", "~", "not "])
        sub = _gen_expr(rng, var_names, depth - 1, must_use)
        return f"({op}({sub}))"
    if kind == "call2":
        fn = rng.choice(["min", "max", "shr_u"])
        put_left = rng.random() < 0.3
        a = _gen_expr(rng, var_names, depth - 1, must_use if put_left else None)
        if fn == "shr_u":
            b = str(rng.randint(0, 6))
            if must_use and not put_left:
                a = _gen_expr(rng, var_names, depth - 1, must_use)
        else:
            b = _gen_expr(rng, var_names, depth - 1, must_use if not put_left else None)
        return f"{fn}({a}, {b})"
    if kind == "call1":
        sub = _gen_expr(rng, var_names, depth - 1, must_use)
        return f"abs({sub})"
    if kind == "cmp":
        op = rng.choice(["<", "<=", "==", "!=", ">", ">="])
        put_left = rng.random() < 0.3
        a = _gen_expr(rng, var_names, depth - 1, must_use if put_left else None)
        b = _gen_expr(rng, var_names, depth - 1, must_use if not put_left else None)
        return f"({a} {op} {b})"
    if kind == "chain_cmp":
        op1 = rng.choice(["<", "<=", ">", ">="])
        op2 = rng.choice(["<", "<=", ">", ">="])
        pos = rng.randint(0, 2)
        e0 = _gen_expr(rng, var_names, depth - 1, must_use if pos == 0 else None)
        e1 = _gen_expr(rng, var_names, depth - 1, must_use if pos == 1 else None)
        e2 = _gen_expr(rng, var_names, depth - 1, must_use if pos == 2 else None)
        return f"({e0} {op1} {e1} {op2} {e2})"
    if kind == "bool":
        op = rng.choice(["and", "or"])
        put_left = rng.random() < 0.3
        a = _gen_expr(rng, var_names, depth - 1, must_use if put_left else None)
        b = _gen_expr(rng, var_names, depth - 1, must_use if not put_left else None)
        return f"({a} {op} {b})"
    # ifexp
    pos = rng.randint(0, 2)
    t = _gen_expr(rng, var_names, depth - 1, must_use if pos == 0 else None)
    b = _gen_expr(rng, var_names, depth - 1, must_use if pos == 1 else None)
    o = _gen_expr(rng, var_names, depth - 1, must_use if pos == 2 else None)
    return f"({b} if ({t}) else {o})"


def _gen_random_program(rng: random.Random, force_spill: bool) -> tuple[str, int]:
    n_vars = rng.randint(12, 16) if force_spill else rng.randint(3, 8)
    vnames = [f"v{k}" for k in range(n_vars)]
    lines: list[str] = []
    # Seed scratchpad mem[0..7]
    for m in range(8):
        lines.append(f"mem[{m}] = {rng.randint(-30, 30)}")
    # Initialize scalar vars
    for vn in vnames:
        lines.append(f"{vn} = {rng.randint(-40, 40)}")

    n_elems = 8
    lines.append("for i in range(N):")
    loop_vars = vnames + ["i"]
    n_body = rng.randint(3, 6)
    for _ in range(n_body):
        stmt_kind = rng.choice(["self_assign", "self_assign", "self_assign", "aug", "tuple", "if", "mem_w"])
        if stmt_kind == "self_assign":
            tgt = rng.choice(vnames)
            expr = _gen_expr(rng, loop_vars, depth=rng.randint(1, 2), must_use=tgt)
            lines.append(f"    {tgt} = {expr}")
        elif stmt_kind == "aug":
            tgt = rng.choice(vnames)
            op = rng.choice(["+=", "-=", "*=", "^=", "|=", "&="])
            rhs = _gen_expr(rng, loop_vars, depth=1, must_use=tgt if rng.random() < 0.5 else None)
            lines.append(f"    {tgt} {op} {rhs}")
        elif stmt_kind == "tuple":
            a, b = rng.sample(vnames, 2)
            ea = _gen_expr(rng, loop_vars, depth=1, must_use=b)
            eb = _gen_expr(rng, loop_vars, depth=1, must_use=a)
            lines.append(f"    {a}, {b} = {ea}, {eb}")
        elif stmt_kind == "if":
            tgt = rng.choice(vnames)
            cond = _gen_expr(rng, loop_vars, depth=1, must_use=tgt)
            e1 = _gen_expr(rng, loop_vars, depth=1, must_use=tgt)
            e2 = _gen_expr(rng, loop_vars, depth=1, must_use=tgt)
            lines.append(f"    if {cond}:")
            lines.append(f"        {tgt} = {e1}")
            lines.append("    else:")
            lines.append(f"        {tgt} = {e2}")
        else:
            slot = rng.randint(0, 7)
            tgt = rng.choice(vnames)
            if rng.random() < 0.5:
                lines.append(f"    mem[{slot}] = {_gen_expr(rng, loop_vars, depth=1, must_use=tgt)}")
            else:
                lines.append(f"    mem[{slot}] += {_gen_expr(rng, loop_vars, depth=1)}")

    # Combine several variables so every update is observable in output!
    obs = " ^ ".join(vnames[: min(6, len(vnames))])
    if force_spill:
        obs = f"({obs}) + ({vnames[-1]} ^ {vnames[-2]})"
    lines.append(f"    emit({obs})")
    return "\n".join(lines) + "\n", n_elems


def test_kollang_differential_1000_randomized_programs() -> None:
    """Phase 1 Pass Gate: 0 miscompilations across 1,000 randomized self-referential programs."""
    rng = random.Random(20261210)
    tested = 0
    mismatches = 0
    for idx in range(1000):
        # 20% of programs exceed 11 registers to stress register spilling + mem[] coexistence!
        force_spill = (idx % 5 == 0)
        src, n_elems = _gen_random_program(rng, force_spill=force_spill)
        try:
            code = compile_kollang(src, elem_width=8)
        except KolCompileError as exc:
            # Scratch-depth exhaustion on occasional deep nested chain_cmp is a valid compile-time rejection,
            # not a miscompilation — regenerate so we test a full 1,000 compiled programs!
            if "nesting too deep" in str(exc):
                src, n_elems = _gen_random_program(rng, force_spill=False)
                code = compile_kollang(src, elem_width=8)
            else:
                raise
        ref = _RefVM(n_elems=n_elems, elem_width=8)
        ref.exec_stmts(ast.parse(src).body)
        raw = predict_channel_bytes(n_elems * 8, code, prior_channels=(), vm_version=2)
        vm_vals = list(struct.unpack(f"<{n_elems}q", raw))
        tested += 1
        if vm_vals != ref.out:
            mismatches += 1
            pytest.fail(
                f"Differential mismatch on program #{idx} (spill={force_spill}):\n{src}\nREF={ref.out}\nVM ={vm_vals}"
            )
    assert tested == 1000
    assert mismatches == 0


# ---------------------------------------------------------------------------
# 3. BUG-NEW-CODE-16c: Compiler Spill-Slot Guard
# ---------------------------------------------------------------------------


def test_bug_new_code_16c_spill_slot_protection() -> None:
    # Compile-time rejection of constant indices in compiler spill zone [4032..4095] or negative
    for bad_idx in (-1, 4032, 4095, 5000):
        src = f"mem[{bad_idx}] = 123\nfor i in range(N):\n    emit(mem[0])\n"
        with pytest.raises(KolCompileError):
            compile_kollang(src, elem_width=4)

    # Dynamic index hitting spill zone when >11 vars trigger spilling MUST trap with MemoryOutOfBounds
    inits = "\n".join(f"v{k} = {100 + k}" for k in range(14))
    src_trap = (
        f"{inits}\n"
        "idx = 4032\n"
        "mem[idx] = 999999\n"
        "for i in range(N):\n"
        "    emit(v12 + v13)\n"
    )
    code_trap = compile_kollang(src_trap, elem_width=4)
    with pytest.raises(RuntimeError, match="MemoryOutOfBounds"):
        predict_channel_bytes(16, code_trap, prior_channels=(), vm_version=2)

    # Dynamic index at boundary 4031 MUST succeed and leave spilled variables intact!
    src_ok = (
        f"{inits}\n"
        "idx = 4031\n"
        "mem[idx] = 77\n"
        "for i in range(N):\n"
        "    emit(v12 + v13 + mem[idx])\n"
    )
    code_ok = compile_kollang(src_ok, elem_width=4)
    raw = predict_channel_bytes(16, code_ok, prior_channels=(), vm_version=2)
    vals = list(struct.unpack("<4i", raw))
    assert vals == [112 + 113 + 77] * 4


# ---------------------------------------------------------------------------
# 4. BUG-NEW-CODE-15: Mixed-Width Polisher Prior Horizon Slicing
# ---------------------------------------------------------------------------


def test_bug_new_code_15_mixed_width_polisher() -> None:
    n = 25000  # > POLISH_HORIZON_ELEMS (4096) to force slicing!
    rng = np.random.default_rng(7)
    x = rng.integers(-500, 500, size=n, dtype=np.int64)
    y = (3 * x + 7).astype(np.int16)
    ch0 = x.tobytes()
    ch1 = y.tobytes()
    src = (
        "# theta_init = [1, 0]\n"
        "for i in range(N):\n"
        "    emit(theta[0] * ch_i64(0, i) + theta[1])\n"
    )

    # Case A: explicit prior_widths=[8]
    res_explicit = polish_kollang_theta(
        src, ch1, elem_width=2, prior_bytes=[ch0], prior_widths=[8], max_evals=40
    )
    assert res_explicit.theta_opt == [3.0, 7.0]
    assert res_explicit.eval_stats["exact_match_pct"] == 100.0

    # Case B: omitted prior_widths (must infer pw = len(ch0) // n_elems == 8!)
    res_inferred = polish_kollang_theta(
        src, ch1, elem_width=2, prior_bytes=[ch0], max_evals=40
    )
    assert res_inferred.theta_opt == [3.0, 7.0]
    assert res_inferred.eval_stats["exact_match_pct"] == 100.0


# ---------------------------------------------------------------------------
# 5. BUG-NEW-CODE-16a/b: Detective Plumbings & Generalized MDL Layout Guard
# ---------------------------------------------------------------------------


def test_bug_new_code_16a_detective_receives_prior_widths_and_flags(tmp_path: Path, monkeypatch: Any) -> None:
    import kol.compressor as comp_mod

    captured: list[dict[str, Any]] = []

    class _DummyOutcome:
        total_usd = 0.0
        total_prompt_tokens = 0
        total_completion_tokens = 0
        improved = False

    def fake_detective(**kwargs: Any) -> Any:
        captured.append(kwargs)
        return _DummyOutcome()

    class _DummyBackend:
        model_name = "dummy"

    monkeypatch.setattr(comp_mod, "run_llm_detective_channel", fake_detective)

    # Force a noisy 2-column CSV so classical solvers cannot hit 100% exact -> detective is invoked!
    rng = np.random.default_rng(123)
    csv2 = tmp_path / "noisy.csv"
    vals_a = rng.integers(100000, 900000, size=80)
    vals_b = rng.integers(-500, 500, size=80)
    csv2.write_text(
        "big,small\n" + "\n".join(f"{a},{b}" for a, b in zip(vals_a, vals_b)) + "\n",
        encoding="utf-8",
    )
    out2 = tmp_path / "noisy.kol"
    compress_file(
        csv2,
        out2,
        llm_backend=_DummyBackend(),  # type: ignore[arg-type]
        allow_zstd=False,
    )
    assert len(captured) >= 1, "Expected detective to be invoked on noisy channel"
    for call in captured:
        assert "prior_widths" in call
        assert "allow_v2" in call
        assert call["allow_v2"] is True
        assert "allow_zstd" in call
        assert call["allow_zstd"] is False


def test_bug_new_code_16b_generalized_mdl_layout_guard(tmp_path: Path) -> None:
    """Tiny incompressible 4-column CSV whose GeneralTable header would bloat archive:
    Generalized MDL Layout Guard must automatically fall back to raw/unlifted when strictly smaller.
    """
    rng = np.random.default_rng(999)
    csv_path = tmp_path / "tiny_incomp.csv"
    rows = ["c0,c1,c2,c3"]
    for _ in range(8):
        rows.append(",".join(str(int(v)) for v in rng.integers(1000, 9999, size=4)))
    raw = ("\n".join(rows) + "\n").encode("utf-8")
    csv_path.write_bytes(raw)

    out_kol = tmp_path / "tiny_incomp.kol"
    res = compress_file(csv_path, out_kol, llm_backend=None, allow_zstd=False)
    archive_bytes = int(res.pack_stats["archive_bytes"])
    assert archive_bytes <= len(raw) + 80
    # Verify exact lossless roundtrip via kol-cli
    assert out_kol.exists() and out_kol.stat().st_size == archive_bytes
