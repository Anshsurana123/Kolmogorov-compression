"""KolLang v0.2: Pythonic DSL -> Compact KolVM v0.2 Bytecode Compiler.

Supports:
  - Variables: 11 fast scalar i64 registers (`r0..r10`) + automatic transparent spilling to
    top of scratchpad (`mem[4032..4095]`, up to 75 live scalar variables!) + `mem[0..4031]` user array
  - Scoped `for`-loop stop registers (zero register leaks across sequential loops — fixes BUG-CODE-05)
  - Control flow: `for i in range(start, stop[, +/-step])`, `while cond:`, `if / elif / else`, `break`, `continue`
  - Operators: `+`, `-`, `*`, `//` (exact Python Euclidean `Op.DIV_EUCLID`), `%`, `**` (const int power),
    `&`, `|`, `^`, `<<`, `>>`, `and`, `or`, `not`, chained comparisons (`0 <= x < 10`), tuple unpacking (`a, b = b, a + b`),
    augmented assignments on both variables and `mem[idx]`
  - Deterministic I32F32 fixed-point intrinsics: `FX(lit)`, `fx_mul`, `fx_div`, `fx_sin`, `fx_cos`,
    `fx_sqrt`, `fx_exp`, `fx_ln`, plus integer `abs`, `min`, `max`, `shr_u`, `div_trunc`
  - Parameterized slots: `theta[k]` and `FX(theta[k])` for automatic hybrid discrete/FX L1 polishing
  - Multi-width support (`elem_width in {1, 2, 4, 8}`): `N`, `emit`, `emit_u8/i16/i32/i64`, `ch`, `ch_u8/i16/i32/i64`
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Optional, Sequence

from kol.asm import (
    EMIT_OP_FOR_WIDTH,
    FX_ONE,
    I64_MAX,
    I64_MIN,
    READ_CH_OP_FOR_WIDTH,
    SHIFT_FOR_WIDTH,
    Op,
    encode_i32,
    encode_i64,
    to_fx,
)

MAX_USER_REGS = 11  # r0..r10 user vars; r11..r15 expression scratch stack
FIRST_TMP_REG = 11
MAX_REG = 16
SPILL_MEM_BASE = 4032
SPILL_MEM_SLOTS = 64  # mem[4032..4095] reserved for automatic register spill


class KolCompileError(Exception):
    """Structured compiler error with line number and repair hint for LLM self-correction."""

    def __init__(self, message: str, line: int = 0, hint: str = "") -> None:
        self.line = line
        self.hint = hint
        full = f"Line {line}: {message}" if line > 0 else message
        if hint:
            full += f" (Hint: {hint})"
        super().__init__(full)


@dataclass
class _RawOp:
    data: bytes


@dataclass
class _Label:
    name: str


@dataclass
class _Jump:
    op: Op
    reg: Optional[int]  # None for JMP, reg index for JZ/JNZ
    target: str


_IrItem = _RawOp | _Label | _Jump


def extract_theta_spec(source: str) -> tuple[list[int], list[float], list[bool]]:
    """Inspect `source` for `theta[k]` usage, `# theta_init = [...]`, and whether each `k` is used inside `FX(...)`.

    Returns `(sorted_indices, init_values, is_fx_flags)`.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return [], [], []

    used: set[int] = set()
    fx_used: set[int] = set()

    def walk_node(node: ast.AST, in_fx: bool = False) -> None:
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in ("FX", "fx"):
            for arg in node.args:
                walk_node(arg, in_fx=True)
            return
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("theta", "THETA")
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            idx = node.slice.value
            used.add(idx)
            if in_fx:
                fx_used.add(idx)
            return
        for child in ast.iter_child_nodes(node):
            walk_node(child, in_fx=in_fx)

    walk_node(tree)
    indices = sorted(used)
    if not indices:
        return [], [], []

    init_vals = [1.0] * len(indices)
    m = re.search(r"#\s*theta_init\s*=\s*\[([^\]]+)\]", source)
    if m:
        raw_parts = [p.strip() for p in m.group(1).split(",") if p.strip()]
        parsed = []
        for p in raw_parts:
            try:
                parsed.append(float(p))
            except ValueError:
                pass
        for pos, k in enumerate(indices):
            if k < len(parsed):
                init_vals[pos] = parsed[k]

    is_fx = [k in fx_used for k in indices]
    return indices, init_vals, is_fx


@dataclass
class _VarLoc:
    is_spill: bool
    slot: int  # register 0..10 if not is_spill, else scratchpad address SPILL_MEM_BASE + k


class _KolCompiler:
    def __init__(
        self,
        elem_width: int = 4,
        theta: Optional[Sequence[float]] = None,
        scratch_words: int = 4096,
    ) -> None:
        if elem_width not in (1, 2, 4, 8):
            raise KolCompileError(f"Unsupported elem_width {elem_width}", hint="Use 1, 2, 4, or 8.")
        self.elem_width = elem_width
        self.scratch_words = max(4096, int(scratch_words))
        self.spill_base = self.scratch_words - SPILL_MEM_SLOTS
        self.theta = list(theta) if theta is not None else []
        self.ir: list[_IrItem] = []
        self.vars: dict[str, _VarLoc] = {}
        self.free_user_regs: list[int] = list(range(MAX_USER_REGS - 1, -1, -1))
        self.free_spill_addrs: list[int] = list(
            range(self.spill_base + SPILL_MEM_SLOTS - 1, self.spill_base - 1, -1)
        )
        self.tmp_top: int = FIRST_TMP_REG
        self.label_counter: int = 0
        self.loop_stack: list[tuple[str, str]] = []  # (continue_label, break_label)
        self.uses_spills: bool = False

    def _new_label(self, prefix: str) -> str:
        self.label_counter += 1
        return f"{prefix}_{self.label_counter}"

    def _emit_raw(self, data: bytes) -> None:
        self.ir.append(_RawOp(data))

    def _emit_load_imm(self, rd: int, val: int, line: int = 0) -> None:
        if val < I64_MIN or val > I64_MAX:
            raise KolCompileError(f"Integer literal {val} overflows signed 64-bit i64 range", line=line)
        self._emit_raw(bytes([Op.LOAD_IMM, rd]) + encode_i64(val))

    def _alloc_slot(self, line: int, label: str) -> _VarLoc:
        if self.free_user_regs:
            return _VarLoc(False, self.free_user_regs.pop())
        if self.free_spill_addrs:
            return _VarLoc(True, self.free_spill_addrs.pop())
        raise KolCompileError(
            f"Too many live scalar variables (max {MAX_USER_REGS + SPILL_MEM_SLOTS}) when declaring '{label}'",
            line=line,
            hint="Reuse variable names or store arrays/state in `mem[idx]`.",
        )

    def _free_slot(self, loc: _VarLoc) -> None:
        if loc.is_spill:
            self.free_spill_addrs.append(loc.slot)
        else:
            self.free_user_regs.append(loc.slot)

    def _get_or_alloc_var(self, name: str, line: int) -> _VarLoc:
        if name in self.vars:
            return self.vars[name]
        loc = self._alloc_slot(line, name)
        self.vars[name] = loc
        return loc

    def _load_loc_into(self, loc: _VarLoc, dst: int, line: int) -> None:
        if not loc.is_spill:
            if loc.slot != dst:
                self._emit_raw(bytes([Op.MOV, dst, loc.slot]))
        else:
            t_addr = self._alloc_tmp(line)
            self._emit_load_imm(t_addr, loc.slot, line)
            self._emit_raw(bytes([Op.MEM_LOAD, dst, t_addr]))
            self._free_tmp(t_addr)

    def _store_reg_to_loc(self, src: int, loc: _VarLoc, line: int) -> None:
        if not loc.is_spill:
            if loc.slot != src:
                self._emit_raw(bytes([Op.MOV, loc.slot, src]))
        else:
            t_addr = self._alloc_tmp(line)
            self._emit_load_imm(t_addr, loc.slot, line)
            self._emit_raw(bytes([Op.MEM_STORE, t_addr, src]))
            self._free_tmp(t_addr)

    def _expr_reads_reg(self, node: ast.AST, reg: int) -> bool:
        """True iff `node` references any non-spilled variable currently allocated to register `reg`."""
        for sub in ast.walk(node):
            if isinstance(sub, ast.Name) and sub.id in self.vars:
                loc = self.vars[sub.id]
                if not loc.is_spill and loc.slot == reg:
                    return True
        return False

    def _emit_checked_user_mem_addr(self, slice_node: ast.AST, dst_addr: int, line: int) -> None:
        """Compile user `mem[idx]` index into `dst_addr`, guarding compiler spill slots (BUG-NEW-CODE-16)."""
        if isinstance(slice_node, ast.Constant) and isinstance(slice_node.value, int):
            idx = slice_node.value
            if idx < 0 or idx >= self.spill_base:
                raise KolCompileError(
                    f"User scratchpad index mem[{idx}] out of allowed range [0..{self.spill_base - 1}] "
                    f"(indices {self.spill_base}..{self.scratch_words - 1} are reserved for compiler register spills)",
                    line=line,
                    hint=f"Keep mem[idx] within 0..{self.spill_base - 1}.",
                )
            self._emit_load_imm(dst_addr, idx, line)
            return
        if (
            isinstance(slice_node, ast.UnaryOp)
            and isinstance(slice_node.op, ast.USub)
            and isinstance(slice_node.operand, ast.Constant)
            and isinstance(slice_node.operand.value, int)
        ):
            raise KolCompileError(
                f"Negative scratchpad index mem[{-slice_node.operand.value}] is disallowed",
                line=line,
            )
        self._compile_expr_into(slice_node, dst_addr)
        if self.uses_spills:
            # Dynamic runtime guard: trap cleanly with MemoryOutOfBounds if idx >= self.spill_base!
            ok_lbl = self._new_label("mem_ok")
            t_lim = self._alloc_tmp(line)
            self._emit_load_imm(t_lim, self.spill_base, line)
            self._emit_raw(bytes([Op.CMP_LT, t_lim, dst_addr, t_lim]))
            self.ir.append(_Jump(Op.JNZ, t_lim, ok_lbl))
            # Force deterministic KolVM MemoryOutOfBounds trap by setting address to -1
            self._emit_load_imm(dst_addr, -1, line)
            self.ir.append(_Label(ok_lbl))
            self._free_tmp(t_lim)

    def _compile_expr_to_loc(self, expr: ast.AST, loc: _VarLoc, line: int) -> None:
        """Evaluate `expr` and store into `loc` without ever clobbering live registers read by `expr` (BUG-NEW-COMP-01)."""
        if not loc.is_spill:
            # Fast path when target register is NOT read anywhere in RHS
            if not self._expr_reads_reg(expr, loc.slot):
                self._compile_expr_into(expr, loc.slot)
                return
            # Fast path for `x = x op right` where `x` is NOT read in `right` (avoids extra MOV)
            if (
                isinstance(expr, ast.BinOp)
                and not isinstance(expr.op, ast.Pow)
                and isinstance(expr.left, ast.Name)
                and expr.left.id in self.vars
                and not self.vars[expr.left.id].is_spill
                and self.vars[expr.left.id].slot == loc.slot
                and not self._expr_reads_reg(expr.right, loc.slot)
            ):
                self._compile_expr_into(expr, loc.slot)
                return
            # Safe path: evaluate into a fresh temp register (r11..r15 never alias r0..r10!), then MOV!
            t_val = self._alloc_tmp(line)
            self._compile_expr_into(expr, t_val)
            self._emit_raw(bytes([Op.MOV, loc.slot, t_val]))
            self._free_tmp(t_val)
        else:
            t_val = self._alloc_tmp(line)
            self._compile_expr_into(expr, t_val)
            self._store_reg_to_loc(t_val, loc, line)
            self._free_tmp(t_val)

    def _alloc_tmp(self, line: int) -> int:
        if self.tmp_top >= MAX_REG:
            raise KolCompileError(
                "Expression nesting too deep (exceeded 5 scratch registers)",
                line=line,
                hint="Break complex expressions into intermediate variable assignments.",
            )
        r = self.tmp_top
        self.tmp_top += 1
        return r

    def _free_tmp(self, reg: int) -> None:
        if reg >= FIRST_TMP_REG:
            assert reg == self.tmp_top - 1, "LIFO scratch register mismatch"
            self.tmp_top -= 1

    def _is_const_fx_expr(self, node: ast.AST) -> bool:
        """True iff `node` is a purely compile-time numeric/theta expression (fixes BUG-CODE-13)."""
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return True
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return self._is_const_fx_expr(node.operand)
        if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div)):
            return self._is_const_fx_expr(node.left) and self._is_const_fx_expr(node.right)
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("theta", "THETA")
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            return True
        return False

    def _eval_const_number(self, node: ast.AST, line: int) -> float:
        """Evaluate a constant numeric expression (possibly containing `theta[k]`) for `FX(...)`."""
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return float(node.value)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -self._eval_const_number(node.operand, line)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return self._eval_const_number(node.operand, line)
        if isinstance(node, ast.BinOp):
            lv = self._eval_const_number(node.left, line)
            rv = self._eval_const_number(node.right, line)
            if isinstance(node.op, ast.Add):
                return lv + rv
            if isinstance(node.op, ast.Sub):
                return lv - rv
            if isinstance(node.op, ast.Mult):
                return lv * rv
            if isinstance(node.op, ast.Div):
                if rv == 0:
                    raise KolCompileError("Division by zero in FX(...) constant", line=line)
                return lv / rv
        if (
            isinstance(node, ast.Subscript)
            and isinstance(node.value, ast.Name)
            and node.value.id in ("theta", "THETA")
            and isinstance(node.slice, ast.Constant)
            and isinstance(node.slice.value, int)
        ):
            idx = node.slice.value
            if idx < 0 or idx >= len(self.theta):
                raise KolCompileError(
                    f"theta[{idx}] missing value (supplied {len(self.theta)} params)", line=line
                )
            return float(self.theta[idx])
        raise KolCompileError(
            "FX(...) requires a numeric literal or theta[k] expression",
            line=line,
            hint="Use e.g. `FX(0.025)` or `FX(theta[0])`.",
        )

    def _emit_single_cmp(self, cmp_op: ast.cmpop, dst: int, r_lhs: int, r_rhs: int, line: int) -> None:
        if isinstance(cmp_op, ast.Lt):
            self._emit_raw(bytes([Op.CMP_LT, dst, r_lhs, r_rhs]))
        elif isinstance(cmp_op, ast.Eq):
            self._emit_raw(bytes([Op.CMP_EQ, dst, r_lhs, r_rhs]))
        elif isinstance(cmp_op, ast.Gt):
            self._emit_raw(bytes([Op.CMP_LT, dst, r_rhs, r_lhs]))
        elif isinstance(cmp_op, ast.NotEq):
            self._emit_raw(bytes([Op.CMP_EQ, dst, r_lhs, r_rhs]))
            t1 = self._alloc_tmp(line)
            self._emit_load_imm(t1, 1, line)
            self._emit_raw(bytes([Op.XOR, dst, dst, t1]))
            self._free_tmp(t1)
        elif isinstance(cmp_op, ast.LtE):
            self._emit_raw(bytes([Op.CMP_LT, dst, r_rhs, r_lhs]))
            t1 = self._alloc_tmp(line)
            self._emit_load_imm(t1, 1, line)
            self._emit_raw(bytes([Op.XOR, dst, dst, t1]))
            self._free_tmp(t1)
        elif isinstance(cmp_op, ast.GtE):
            self._emit_raw(bytes([Op.CMP_LT, dst, r_lhs, r_rhs]))
            t1 = self._alloc_tmp(line)
            self._emit_load_imm(t1, 1, line)
            self._emit_raw(bytes([Op.XOR, dst, dst, t1]))
            self._free_tmp(t1)
        else:
            raise KolCompileError(f"Unsupported comparison {type(cmp_op).__name__}", line=line)

    def _compile_expr_into(self, node: ast.AST, dst: int) -> None:
        line = getattr(node, "lineno", 0)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                self._emit_load_imm(dst, 1 if node.value else 0, line)
                return
            if isinstance(node.value, int):
                self._emit_load_imm(dst, node.value, line)
                return
            raise KolCompileError(
                f"Floating-point literal {node.value!r} is disallowed outside FX(...)",
                line=line,
                hint=f"Wrap floats in deterministic fixed-point `FX({node.value})`.",
            )

        if isinstance(node, ast.Name):
            if node.id == "N":
                self._emit_raw(bytes([Op.OUT_LEN, dst]))
                sh = SHIFT_FOR_WIDTH[self.elem_width]
                if sh > 0:
                    t = self._alloc_tmp(line)
                    self._emit_load_imm(t, sh, line)
                    self._emit_raw(bytes([Op.SHR, dst, dst, t]))
                    self._free_tmp(t)
                return
            if node.id == "OUT_BYTES":
                self._emit_raw(bytes([Op.OUT_LEN, dst]))
                return
            if node.id not in self.vars:
                raise KolCompileError(
                    f"Undefined variable '{node.id}'",
                    line=line,
                    hint="Initialize variables before reading them, or use built-in `N`.",
                )
            self._load_loc_into(self.vars[node.id], dst, line)
            return

        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id in ("theta", "THETA"):
                if not (isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int)):
                    raise KolCompileError("theta[...] index must be an integer constant", line=line)
                idx = node.slice.value
                if idx < 0 or idx >= len(self.theta):
                    raise KolCompileError(f"theta[{idx}] missing value", line=line)
                self._emit_load_imm(dst, int(round(self.theta[idx])), line)
                return
            if isinstance(node.value, ast.Name) and node.value.id == "mem":
                t_idx = self._alloc_tmp(line)
                self._emit_checked_user_mem_addr(node.slice, t_idx, line)
                self._emit_raw(bytes([Op.MEM_LOAD, dst, t_idx]))
                self._free_tmp(t_idx)
                return
            raise KolCompileError("Only `mem[idx]` and `theta[k]` subscripting is supported", line=line)

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int):
                    self._emit_load_imm(dst, -node.operand.value, line)
                    return
                t_zero = self._alloc_tmp(line)
                self._emit_load_imm(t_zero, 0, line)
                self._compile_expr_into(node.operand, dst)
                self._emit_raw(bytes([Op.SUB, dst, t_zero, dst]))
                self._free_tmp(t_zero)
                return
            if isinstance(node.op, ast.UAdd):
                self._compile_expr_into(node.operand, dst)
                return
            if isinstance(node.op, ast.Invert):
                t_neg1 = self._alloc_tmp(line)
                self._emit_load_imm(t_neg1, -1, line)
                self._compile_expr_into(node.operand, dst)
                self._emit_raw(bytes([Op.XOR, dst, dst, t_neg1]))
                self._free_tmp(t_neg1)
                return
            if isinstance(node.op, ast.Not):
                t_zero = self._alloc_tmp(line)
                self._emit_load_imm(t_zero, 0, line)
                self._compile_expr_into(node.operand, dst)
                self._emit_raw(bytes([Op.CMP_EQ, dst, dst, t_zero]))
                self._free_tmp(t_zero)
                return
            raise KolCompileError(f"Unsupported unary operator {type(node.op).__name__}", line=line)

        if isinstance(node, ast.BinOp):
            # Constant integer power `base ** k` via unrolled binary exponentiation!
            if isinstance(node.op, ast.Pow):
                if not (isinstance(node.right, ast.Constant) and isinstance(node.right.value, int) and 0 <= node.right.value <= 16):
                    raise KolCompileError(
                        "Power `**` requires an integer constant exponent in 0..=16",
                        line=line,
                        hint="Use e.g. `x ** 2` or `x ** 3`, or `fx_exp(fx_mul(b, fx_ln(a)))`.",
                    )
                exp = node.right.value
                if exp == 0:
                    self._emit_load_imm(dst, 1, line)
                    return
                if exp == 1:
                    self._compile_expr_into(node.left, dst)
                    return
                t_base = self._alloc_tmp(line)
                self._compile_expr_into(node.left, t_base)
                self._emit_load_imm(dst, 1, line)
                e = exp
                while e > 0:
                    if e & 1:
                        self._emit_raw(bytes([Op.MUL, dst, dst, t_base]))
                    e >>= 1
                    if e > 0:
                        self._emit_raw(bytes([Op.MUL, t_base, t_base, t_base]))
                self._free_tmp(t_base)
                return

            op_map = {
                ast.Add: Op.ADD,
                ast.Sub: Op.SUB,
                ast.Mult: Op.MUL,
                ast.FloorDiv: Op.DIV_EUCLID,  # Exact Python Euclidean floor division (BUG-CODE-04!)
                ast.Mod: Op.MOD,
                ast.BitAnd: Op.AND,
                ast.BitOr: Op.OR,
                ast.BitXor: Op.XOR,
                ast.LShift: Op.SHL,
                ast.RShift: Op.SHR,
            }
            if type(node.op) not in op_map:
                raise KolCompileError(
                    f"Unsupported binary operator {type(node.op).__name__}",
                    line=line,
                    hint="Use integer `//` instead of `/`, or `fx_div(a, b)` for fixed-point division.",
                )
            self._compile_expr_into(node.left, dst)
            t_rhs = self._alloc_tmp(line)
            self._compile_expr_into(node.right, t_rhs)
            self._emit_raw(bytes([op_map[type(node.op)], dst, dst, t_rhs]))
            self._free_tmp(t_rhs)
            return

        if isinstance(node, ast.BoolOp):
            # Short-circuiting `and` / `or` returning boolean 0 or 1
            end_lbl = self._new_label("bool_end")
            is_and = isinstance(node.op, ast.And)
            t_zero = self._alloc_tmp(line)
            self._emit_load_imm(t_zero, 0, line)
            for idx_v, val in enumerate(node.values):
                self._compile_expr_into(val, dst)
                # Normalize dst to 0/1: `dst != 0`
                self._emit_raw(bytes([Op.CMP_EQ, dst, dst, t_zero]))
                t1 = self._alloc_tmp(line)
                self._emit_load_imm(t1, 1, line)
                self._emit_raw(bytes([Op.XOR, dst, dst, t1]))
                self._free_tmp(t1)
                if idx_v + 1 < len(node.values):
                    self.ir.append(_Jump(Op.JZ if is_and else Op.JNZ, dst, end_lbl))
            self._free_tmp(t_zero)
            self.ir.append(_Label(end_lbl))
            return

        if isinstance(node, ast.Compare):
            if len(node.ops) == 1:
                self._compile_expr_into(node.left, dst)
                t_rhs = self._alloc_tmp(line)
                self._compile_expr_into(node.comparators[0], t_rhs)
                self._emit_single_cmp(node.ops[0], dst, dst, t_rhs, line)
                self._free_tmp(t_rhs)
                return
            # Chained comparisons: `a op1 b op2 c ...` with short-circuiting and single eval of middle terms!
            false_lbl = self._new_label("cmp_false")
            end_lbl = self._new_label("cmp_end")
            t_lhs = self._alloc_tmp(line)
            t_rhs = self._alloc_tmp(line)
            self._compile_expr_into(node.left, t_lhs)
            for op, comp in zip(node.ops, node.comparators):
                self._compile_expr_into(comp, t_rhs)
                self._emit_single_cmp(op, dst, t_lhs, t_rhs, line)
                self.ir.append(_Jump(Op.JZ, dst, false_lbl))
                self._emit_raw(bytes([Op.MOV, t_lhs, t_rhs]))
            self._free_tmp(t_rhs)
            self._free_tmp(t_lhs)
            self._emit_load_imm(dst, 1, line)
            self.ir.append(_Jump(Op.JMP, None, end_lbl))
            self.ir.append(_Label(false_lbl))
            self._emit_load_imm(dst, 0, line)
            self.ir.append(_Label(end_lbl))
            return

        if isinstance(node, ast.IfExp):
            else_lbl = self._new_label("ifexp_else")
            end_lbl = self._new_label("ifexp_end")
            t_cond = self._alloc_tmp(line)
            self._compile_expr_into(node.test, t_cond)
            self.ir.append(_Jump(Op.JZ, t_cond, else_lbl))
            self._free_tmp(t_cond)
            self._compile_expr_into(node.body, dst)
            self.ir.append(_Jump(Op.JMP, None, end_lbl))
            self.ir.append(_Label(else_lbl))
            self._compile_expr_into(node.orelse, dst)
            self.ir.append(_Label(end_lbl))
            return

        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            fn = node.func.id
            if fn in ("FX", "fx"):
                if len(node.args) != 1:
                    raise KolCompileError("FX(x) expects exactly 1 argument", line=line)
                arg0 = node.args[0]
                if self._is_const_fx_expr(arg0):
                    # Compile-time constant / theta expression -> errors propagate cleanly (BUG-CODE-13!)
                    val = self._eval_const_number(arg0, line)
                    try:
                        fx_int = to_fx(val)
                    except OverflowError as oe:
                        raise KolCompileError(str(oe), line=line) from oe
                    self._emit_load_imm(dst, fx_int, line)
                else:
                    # Runtime integer expression -> I32F32 (`x << 32`)
                    self._compile_expr_into(arg0, dst)
                    t_sh = self._alloc_tmp(line)
                    self._emit_load_imm(t_sh, 32, line)
                    self._emit_raw(bytes([Op.SHL, dst, dst, t_sh]))
                    self._free_tmp(t_sh)
                return

            if fn in ("fx_sin", "fx_cos", "fx_sqrt", "fx_exp", "fx_ln", "abs", "bit_len"):
                if len(node.args) != 1:
                    raise KolCompileError(f"{fn}(x) expects 1 argument", line=line)
                op = {
                    "fx_sin": Op.FX_SIN,
                    "fx_cos": Op.FX_COS,
                    "fx_sqrt": Op.FX_SQRT,
                    "fx_exp": Op.FX_EXP,
                    "fx_ln": Op.FX_LN,
                    "abs": Op.ABS,
                    "bit_len": Op.BIT_LEN,
                }[fn]
                self._compile_expr_into(node.args[0], dst)
                self._emit_raw(bytes([op, dst, dst]))
                return

            if fn in (
                "fx_mul",
                "fx_div",
                "shr_u",
                "min",
                "max",
                "div_trunc",
                "mul_hi_s",
                "mul_hi_u",
                "step_pred",
                "step_latent",
                "step_dist",
            ):
                if len(node.args) != 2:
                    raise KolCompileError(f"{fn}(a, b) expects 2 arguments", line=line)
                op = {
                    "fx_mul": Op.FX_MUL,
                    "fx_div": Op.FX_DIV,
                    "shr_u": Op.SHR_U,
                    "min": Op.MIN,
                    "max": Op.MAX,
                    "div_trunc": Op.DIV,
                    "mul_hi_s": Op.MUL_HI_S,
                    "mul_hi_u": Op.MUL_HI_U,
                    "step_pred": Op.STEP_PRED,
                    "step_latent": Op.STEP_LATENT,
                    "step_dist": Op.STEP_DIST,
                }[fn]
                self._compile_expr_into(node.args[0], dst)
                t_b = self._alloc_tmp(line)
                self._compile_expr_into(node.args[1], t_b)
                self._emit_raw(bytes([op, dst, dst, t_b]))
                self._free_tmp(t_b)
                return

            if fn in ("ch", "ch_u8", "ch_i16", "ch_i32", "ch_i64"):
                if len(node.args) != 2:
                    raise KolCompileError(f"{fn}(channel_idx, pos) expects 2 arguments", line=line)
                if not (isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, int)):
                    raise KolCompileError(f"{fn} first arg must be a constant channel index", line=line)
                ch_idx = node.args[0].value
                if not (0 <= ch_idx < 64):
                    raise KolCompileError(f"Channel index {ch_idx} out of range 0..63", line=line)
                t_pos = self._alloc_tmp(line)
                self._compile_expr_into(node.args[1], t_pos)
                op = {
                    "ch": READ_CH_OP_FOR_WIDTH[self.elem_width],
                    "ch_u8": Op.READ_CH_U8,
                    "ch_i16": Op.READ_CH_I16LE,
                    "ch_i32": Op.READ_CH_I32LE,
                    "ch_i64": Op.READ_CH_I64LE,
                }[fn]
                self._emit_raw(bytes([op, dst, ch_idx, t_pos]))
                self._free_tmp(t_pos)
                return

            raise KolCompileError(
                f"Unknown function '{fn}'",
                line=line,
                hint="Allowed intrinsics: FX, fx_mul, fx_div, fx_sin, fx_cos, fx_sqrt, fx_exp, fx_ln, abs, min, max, shr_u, div_trunc, ch, ch_u8/i16/i32/i64.",
            )

        raise KolCompileError(f"Unsupported expression node {type(node).__name__}", line=line)

    def _compile_stmt(self, stmt: ast.stmt) -> None:
        line = getattr(stmt, "lineno", 0)

        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise KolCompileError("Chained assignments (`a = b = 1`) are not supported", line=line)
            target = stmt.targets[0]
            # Tuple unpacking: `a, b = b, a + b`
            if isinstance(target, (ast.Tuple, ast.List)):
                if not isinstance(stmt.value, (ast.Tuple, ast.List)) or len(target.elts) != len(stmt.value.elts):
                    raise KolCompileError("Tuple unpacking requires matching tuple length on both sides", line=line)
                # Evaluate ALL RHS expressions into scoped temporary slots BEFORE writing targets!
                temp_locs: list[_VarLoc] = []
                for expr_e in stmt.value.elts:
                    tl = self._alloc_slot(line, "__unpack_tmp")
                    self._compile_expr_to_loc(expr_e, tl, line)
                    temp_locs.append(tl)
                for tgt_e, tl in zip(target.elts, temp_locs):
                    if isinstance(tgt_e, ast.Name):
                        dst_loc = self._get_or_alloc_var(tgt_e.id, line)
                        t_v = self._alloc_tmp(line)
                        self._load_loc_into(tl, t_v, line)
                        self._store_reg_to_loc(t_v, dst_loc, line)
                        self._free_tmp(t_v)
                    else:
                        for x in temp_locs:
                            self._free_slot(x)
                        raise KolCompileError("Tuple unpacking targets must be variable names", line=line)
                for tl in reversed(temp_locs):
                    self._free_slot(tl)
                return

            if isinstance(target, ast.Name):
                loc = self._get_or_alloc_var(target.id, line)
                self._compile_expr_to_loc(stmt.value, loc, line)
                return

            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == "mem"
            ):
                t_addr = self._alloc_tmp(line)
                t_val = self._alloc_tmp(line)
                self._emit_checked_user_mem_addr(target.slice, t_addr, line)
                self._compile_expr_into(stmt.value, t_val)
                self._emit_raw(bytes([Op.MEM_STORE, t_addr, t_val]))
                self._free_tmp(t_val)
                self._free_tmp(t_addr)
                return
            raise KolCompileError("Assignment target must be a variable, tuple, or `mem[idx]`", line=line)

        if isinstance(stmt, ast.AugAssign):
            if isinstance(stmt.target, ast.Name):
                synth = ast.Assign(
                    targets=[stmt.target],
                    value=ast.BinOp(left=ast.Name(id=stmt.target.id, ctx=ast.Load()), op=stmt.op, right=stmt.value),
                    lineno=line,
                )
                self._compile_stmt(synth)
                return
            if (
                isinstance(stmt.target, ast.Subscript)
                and isinstance(stmt.target.value, ast.Name)
                and stmt.target.value.id == "mem"
            ):
                # Evaluate address ONCE, load, apply op, store back!
                op_map = {
                    ast.Add: Op.ADD,
                    ast.Sub: Op.SUB,
                    ast.Mult: Op.MUL,
                    ast.FloorDiv: Op.DIV_EUCLID,
                    ast.Mod: Op.MOD,
                    ast.BitAnd: Op.AND,
                    ast.BitOr: Op.OR,
                    ast.BitXor: Op.XOR,
                    ast.LShift: Op.SHL,
                    ast.RShift: Op.SHR,
                }
                if type(stmt.op) not in op_map:
                    raise KolCompileError(f"Unsupported augmented op {type(stmt.op).__name__} on mem[]", line=line)
                t_addr = self._alloc_tmp(line)
                self._emit_checked_user_mem_addr(stmt.target.slice, t_addr, line)
                t_cur = self._alloc_tmp(line)
                self._emit_raw(bytes([Op.MEM_LOAD, t_cur, t_addr]))
                t_rhs = self._alloc_tmp(line)
                self._compile_expr_into(stmt.value, t_rhs)
                self._emit_raw(bytes([op_map[type(stmt.op)], t_cur, t_cur, t_rhs]))
                self._emit_raw(bytes([Op.MEM_STORE, t_addr, t_cur]))
                self._free_tmp(t_rhs)
                self._free_tmp(t_cur)
                self._free_tmp(t_addr)
                return
            raise KolCompileError("Augmented assignment only supported on variables or `mem[idx]`", line=line)

        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name):
            fn = stmt.value.func.id
            if fn in ("emit", "emit_u8", "emit_i16", "emit_i32", "emit_i64"):
                if len(stmt.value.args) != 1:
                    raise KolCompileError(f"{fn}(val) expects 1 argument", line=line)
                t_v = self._alloc_tmp(line)
                self._compile_expr_into(stmt.value.args[0], t_v)
                op = {
                    "emit": EMIT_OP_FOR_WIDTH[self.elem_width],
                    "emit_u8": Op.EMIT_U8,
                    "emit_i16": Op.EMIT_I16LE,
                    "emit_i32": Op.EMIT_I32LE,
                    "emit_i64": Op.EMIT_I64LE,
                }[fn]
                self._emit_raw(bytes([op, t_v]))
                self._free_tmp(t_v)
                return
            if fn == "halt":
                self._emit_raw(bytes([Op.HALT]))
                return
            raise KolCompileError(f"Unsupported statement call '{fn}'", line=line)

        if isinstance(stmt, ast.If):
            else_lbl = self._new_label("else")
            end_lbl = self._new_label("endif")
            t_cond = self._alloc_tmp(line)
            self._compile_expr_into(stmt.test, t_cond)
            self.ir.append(_Jump(Op.JZ, t_cond, else_lbl if stmt.orelse else end_lbl))
            self._free_tmp(t_cond)
            for s in stmt.body:
                self._compile_stmt(s)
            if stmt.orelse:
                self.ir.append(_Jump(Op.JMP, None, end_lbl))
                self.ir.append(_Label(else_lbl))
                for s in stmt.orelse:
                    self._compile_stmt(s)
            self.ir.append(_Label(end_lbl))
            return

        if isinstance(stmt, ast.While):
            start_lbl = self._new_label("while_start")
            end_lbl = self._new_label("while_end")
            self.ir.append(_Label(start_lbl))
            t_cond = self._alloc_tmp(line)
            self._compile_expr_into(stmt.test, t_cond)
            self.ir.append(_Jump(Op.JZ, t_cond, end_lbl))
            self._free_tmp(t_cond)
            self.loop_stack.append((start_lbl, end_lbl))
            for s in stmt.body:
                self._compile_stmt(s)
            self.loop_stack.pop()
            self.ir.append(_Jump(Op.JMP, None, start_lbl))
            self.ir.append(_Label(end_lbl))
            return

        if isinstance(stmt, ast.For):
            if not isinstance(stmt.target, ast.Name):
                raise KolCompileError("For-loop target must be a single variable", line=line)
            if not (
                isinstance(stmt.iter, ast.Call)
                and isinstance(stmt.iter.func, ast.Name)
                and stmt.iter.func.id == "range"
                and 1 <= len(stmt.iter.args) <= 3
            ):
                raise KolCompileError("For-loops only support `range(stop)` or `range(start, stop[, step])`", line=line)

            args = stmt.iter.args
            var_loc = self._get_or_alloc_var(stmt.target.id, line)
            # Scoped stop slot — freed when loop exits (fixes BUG-CODE-05!)
            stop_loc = self._alloc_slot(line, "__for_stop")

            if len(args) == 1:
                # Evaluate stop BEFORE overwriting loop variable (in case stop references var_loc!)
                self._compile_expr_to_loc(args[0], stop_loc, line)
                t0 = self._alloc_tmp(line)
                self._emit_load_imm(t0, 0, line)
                self._store_reg_to_loc(t0, var_loc, line)
                self._free_tmp(t0)
                step_val = 1
            elif len(args) == 2:
                # Evaluate stop BEFORE overwriting loop variable (safe if `for i in range(i+1, i+10):`)
                self._compile_expr_to_loc(args[1], stop_loc, line)
                self._compile_expr_to_loc(args[0], var_loc, line)
                step_val = 1
            else:
                self._compile_expr_to_loc(args[1], stop_loc, line)
                self._compile_expr_to_loc(args[0], var_loc, line)
                step_node = args[2]
                if isinstance(step_node, ast.Constant) and isinstance(step_node.value, int):
                    step_val = step_node.value
                elif (
                    isinstance(step_node, ast.UnaryOp)
                    and isinstance(step_node.op, ast.USub)
                    and isinstance(step_node.operand, ast.Constant)
                    and isinstance(step_node.operand.value, int)
                ):
                    step_val = -step_node.operand.value
                else:
                    self._free_slot(stop_loc)
                    raise KolCompileError("range() step must be a non-zero integer constant", line=line)
                if step_val == 0:
                    self._free_slot(stop_loc)
                    raise KolCompileError("range() step cannot be 0", line=line)

            start_lbl = self._new_label("for_start")
            cont_lbl = self._new_label("for_cont")
            end_lbl = self._new_label("for_end")

            self.ir.append(_Label(start_lbl))
            t_cmp = self._alloc_tmp(line)
            if not var_loc.is_spill and not stop_loc.is_spill:
                if step_val > 0:
                    self._emit_raw(bytes([Op.CMP_LT, t_cmp, var_loc.slot, stop_loc.slot]))
                else:
                    self._emit_raw(bytes([Op.CMP_LT, t_cmp, stop_loc.slot, var_loc.slot]))
            else:
                t_v = self._alloc_tmp(line)
                t_s = self._alloc_tmp(line)
                self._load_loc_into(var_loc, t_v, line)
                self._load_loc_into(stop_loc, t_s, line)
                if step_val > 0:
                    self._emit_raw(bytes([Op.CMP_LT, t_cmp, t_v, t_s]))
                else:
                    self._emit_raw(bytes([Op.CMP_LT, t_cmp, t_s, t_v]))
                self._free_tmp(t_s)
                self._free_tmp(t_v)
            self.ir.append(_Jump(Op.JZ, t_cmp, end_lbl))
            self._free_tmp(t_cmp)

            self.loop_stack.append((cont_lbl, end_lbl))
            for s in stmt.body:
                self._compile_stmt(s)
            self.loop_stack.pop()

            self.ir.append(_Label(cont_lbl))
            t_step = self._alloc_tmp(line)
            self._emit_load_imm(t_step, step_val, line)
            if not var_loc.is_spill:
                self._emit_raw(bytes([Op.ADD, var_loc.slot, var_loc.slot, t_step]))
            else:
                t_v = self._alloc_tmp(line)
                self._load_loc_into(var_loc, t_v, line)
                self._emit_raw(bytes([Op.ADD, t_v, t_v, t_step]))
                self._store_reg_to_loc(t_v, var_loc, line)
                self._free_tmp(t_v)
            self._free_tmp(t_step)
            self.ir.append(_Jump(Op.JMP, None, start_lbl))
            self.ir.append(_Label(end_lbl))

            # Release scoped stop slot back to register/spill pool!
            self._free_slot(stop_loc)
            return

        if isinstance(stmt, ast.Break):
            if not self.loop_stack:
                raise KolCompileError("'break' outside loop", line=line)
            self.ir.append(_Jump(Op.JMP, None, self.loop_stack[-1][1]))
            return

        if isinstance(stmt, ast.Continue):
            if not self.loop_stack:
                raise KolCompileError("'continue' outside loop", line=line)
            self.ir.append(_Jump(Op.JMP, None, self.loop_stack[-1][0]))
            return

        if isinstance(stmt, ast.Pass):
            return

        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return

        raise KolCompileError(
            f"Unsupported statement {type(stmt).__name__}",
            line=line,
            hint="Allowed statements: assignments, tuple unpacking, `for ... in range(...)`, `while`, `if/else`, `break`, `continue`, `emit(x)`, `halt()`.",
        )

    def _assemble_ir(self) -> bytes:
        jump_sizes: dict[int, int] = {}
        for idx, item in enumerate(self.ir):
            if isinstance(item, _Jump):
                jump_sizes[idx] = 1 + (1 if item.reg is not None else 0) + 1

        changed = True
        for _ in range(16):
            label_pos: dict[str, int] = {}
            offset = 0
            for idx, item in enumerate(self.ir):
                if isinstance(item, _Label):
                    label_pos[item.name] = offset
                elif isinstance(item, _RawOp):
                    offset += len(item.data)
                elif isinstance(item, _Jump):
                    offset += jump_sizes[idx]

            changed = False
            offset = 0
            for idx, item in enumerate(self.ir):
                if isinstance(item, _RawOp):
                    offset += len(item.data)
                elif isinstance(item, _Jump):
                    cur_sz = jump_sizes[idx]
                    end_pos = offset + cur_sz
                    rel = label_pos[item.target] - end_pos
                    new_sz = 1 + (1 if item.reg is not None else 0) + len(encode_i32(rel))
                    if new_sz != cur_sz:
                        jump_sizes[idx] = new_sz
                        changed = True
                    offset += cur_sz
            if not changed:
                break

        if changed:
            raise KolCompileError("Branch offset convergence failed after 16 passes (program too complex/oscillating)")

        label_pos = {}
        offset = 0
        for idx, item in enumerate(self.ir):
            if isinstance(item, _Label):
                label_pos[item.name] = offset
            elif isinstance(item, _RawOp):
                offset += len(item.data)
            elif isinstance(item, _Jump):
                offset += jump_sizes[idx]

        out = bytearray()
        offset = 0
        for idx, item in enumerate(self.ir):
            if isinstance(item, _RawOp):
                out.extend(item.data)
                offset += len(item.data)
            elif isinstance(item, _Jump):
                end_pos = offset + jump_sizes[idx]
                rel = label_pos[item.target] - end_pos
                out.append(item.op)
                if item.reg is not None:
                    out.append(item.reg)
                out.extend(encode_i32(rel))
                offset += jump_sizes[idx]
        return bytes(out)

    def _may_use_spills(self, tree: ast.AST) -> bool:
        """Conservative pre-pass: True if scalar vars + loop stop / tuple unpack temps could exceed MAX_USER_REGS."""
        names: set[str] = set()
        for_count = 0
        max_tuple_len = 0
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for t in node.targets:
                    if isinstance(t, ast.Name):
                        names.add(t.id)
                    elif isinstance(t, (ast.Tuple, ast.List)):
                        max_tuple_len = max(max_tuple_len, len(t.elts))
                        for e in t.elts:
                            if isinstance(e, ast.Name):
                                names.add(e.id)
            elif isinstance(node, ast.For):
                if isinstance(node.target, ast.Name):
                    names.add(node.target.id)
                for_count += 1
        return (len(names) + for_count + max_tuple_len) > MAX_USER_REGS

    def compile(self, source: str) -> bytes:
        try:
            tree = ast.parse(source)
        except SyntaxError as e:
            raise KolCompileError(f"SyntaxError: {e.msg}", line=e.lineno or 0) from e

        self.uses_spills = self._may_use_spills(tree)
        for stmt in tree.body:
            self._compile_stmt(stmt)
        self._emit_raw(bytes([Op.HALT]))
        return self._assemble_ir()


def compile_kollang(
    source: str,
    elem_width: int = 4,
    theta: Optional[Sequence[float]] = None,
    scratch_words: int = 4096,
    minify: bool = True,
) -> bytes:
    """Compile a `KolLang` program string directly into compact `KolVM` v0.2/v0.5/v1.0 bytecode.

    When `minify=True` (default), applies Track 3A Equality Saturation E-Graph algebraic
    minification + bytecode-level peephole/constant-reuse compaction, always keeping the
    strictly shorter bit-exact bytecode.
    """
    raw_bc = _KolCompiler(elem_width=elem_width, theta=theta, scratch_words=scratch_words).compile(source)
    if not minify:
        return raw_bc
    try:
        from kol.egraph import egraph_minify_kollang, minify_kolvm_bytecode

        best_bc = minify_kolvm_bytecode(raw_bc)
        # Apply AST-level E-Graph saturation when no `theta[...]` subscripts could be altered
        if "theta[" not in source:
            min_src = egraph_minify_kollang(source)
            if min_src != source:
                alt_bc = _KolCompiler(
                    elem_width=elem_width, theta=theta, scratch_words=scratch_words
                ).compile(min_src)
                alt_bc = minify_kolvm_bytecode(alt_bc)
                if len(alt_bc) < len(best_bc):
                    best_bc = alt_bc
        return best_bc
    except Exception:
        return raw_bc
