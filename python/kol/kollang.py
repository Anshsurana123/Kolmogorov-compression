"""KolLang: Human-Readable Pythonic DSL -> Compact KolVM v0.1 Bytecode Compiler.

Supports:
  - Variables (up to 11 live scalar i64 regs), `mem[idx]` scratchpad (4096 words)
  - Control flow: `for i in range(...)`, `while cond:`, `if / elif / else`
  - Operators: `+`, `-`, `*`, `//`, `%`, `&`, `|`, `^`, `<<`, `>>`, `<`, `<=`, `>`, `>=`, `==`, `!=`
  - Deterministic fixed-point intrinsics: `FX(lit)`, `fx_mul`, `fx_div`, `fx_sin`, `fx_cos`, `fx_sqrt`
  - Parameterized slots: `theta[k]` and `FX(theta[k])` for automatic L1/RANSAC constant polishing
  - Cross-channel causal reads: `ch(k, idx)`, `ch_i32(k, idx)`, `ch_u8(k, idx)`
  - Built-ins: `N` (element count), `emit(x)`, `emit_u8(x)`, `emit_i32(x)`, `shr_u(a, b)`, `halt()`
"""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass
from typing import Optional, Sequence

from kol.asm import FX_ONE, Op, encode_i32, encode_i64

MAX_USER_REGS = 11  # r0..r10 user vars; r11..r15 expression scratch stack
FIRST_TMP_REG = 11
MAX_REG = 16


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

    # Parse optional `# theta_init = [1.0, 2.0, ...]` comment hint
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


class _KolCompiler:
    def __init__(self, elem_width: int = 4, theta: Optional[Sequence[float]] = None) -> None:
        if elem_width not in (1, 2, 4):
            raise KolCompileError(f"Unsupported elem_width {elem_width}", hint="Use 1, 2, or 4.")
        self.elem_width = elem_width
        self.theta = list(theta) if theta is not None else []
        self.ir: list[_IrItem] = []
        self.vars: dict[str, int] = {}
        self.tmp_top: int = FIRST_TMP_REG
        self.label_counter: int = 0

    def _new_label(self, prefix: str) -> str:
        self.label_counter += 1
        return f"{prefix}_{self.label_counter}"

    def _emit_raw(self, data: bytes) -> None:
        self.ir.append(_RawOp(data))

    def _emit_load_imm(self, rd: int, val: int) -> None:
        self._emit_raw(bytes([Op.LOAD_IMM, rd]) + encode_i64(val))

    def _get_or_alloc_var(self, name: str, line: int) -> int:
        if name in self.vars:
            return self.vars[name]
        if len(self.vars) >= MAX_USER_REGS:
            raise KolCompileError(
                f"Too many live scalar variables (max {MAX_USER_REGS}) when declaring '{name}'",
                line=line,
                hint="Reuse variable names or store arrays/state in `mem[idx]`.",
            )
        reg = len(self.vars)
        self.vars[name] = reg
        return reg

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

    def _compile_expr_into(self, node: ast.AST, dst: int) -> None:
        line = getattr(node, "lineno", 0)

        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool):
                self._emit_load_imm(dst, 1 if node.value else 0)
                return
            if isinstance(node.value, int):
                self._emit_load_imm(dst, node.value)
                return
            raise KolCompileError(
                f"Floating-point literal {node.value!r} is disallowed outside FX(...)",
                line=line,
                hint=f"Wrap floats in deterministic fixed-point `FX({node.value})`.",
            )

        if isinstance(node, ast.Name):
            if node.id == "N":
                self._emit_raw(bytes([Op.OUT_LEN, dst]))
                if self.elem_width == 4:
                    t = self._alloc_tmp(line)
                    self._emit_load_imm(t, 2)
                    self._emit_raw(bytes([Op.SHR, dst, dst, t]))
                    self._free_tmp(t)
                elif self.elem_width == 2:
                    t = self._alloc_tmp(line)
                    self._emit_load_imm(t, 1)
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
            src = self.vars[node.id]
            if src != dst:
                self._emit_raw(bytes([Op.MOV, dst, src]))
            return

        if isinstance(node, ast.Subscript):
            if isinstance(node.value, ast.Name) and node.value.id in ("theta", "THETA"):
                if not (isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, int)):
                    raise KolCompileError("theta[...] index must be an integer constant", line=line)
                idx = node.slice.value
                if idx < 0 or idx >= len(self.theta):
                    raise KolCompileError(f"theta[{idx}] missing value", line=line)
                self._emit_load_imm(dst, int(round(self.theta[idx])))
                return
            if isinstance(node.value, ast.Name) and node.value.id == "mem":
                t_idx = self._alloc_tmp(line)
                self._compile_expr_into(node.slice, t_idx)
                self._emit_raw(bytes([Op.MEM_LOAD, dst, t_idx]))
                self._free_tmp(t_idx)
                return
            raise KolCompileError("Only `mem[idx]` and `theta[k]` subscripting is supported", line=line)

        if isinstance(node, ast.UnaryOp):
            if isinstance(node.op, ast.USub):
                if isinstance(node.operand, ast.Constant) and isinstance(node.operand.value, int):
                    self._emit_load_imm(dst, -node.operand.value)
                    return
                t_zero = self._alloc_tmp(line)
                self._emit_load_imm(t_zero, 0)
                self._compile_expr_into(node.operand, dst)
                self._emit_raw(bytes([Op.SUB, dst, t_zero, dst]))
                self._free_tmp(t_zero)
                return
            if isinstance(node.op, ast.UAdd):
                self._compile_expr_into(node.operand, dst)
                return
            if isinstance(node.op, ast.Invert):
                t_neg1 = self._alloc_tmp(line)
                self._emit_load_imm(t_neg1, -1)
                self._compile_expr_into(node.operand, dst)
                self._emit_raw(bytes([Op.XOR, dst, dst, t_neg1]))
                self._free_tmp(t_neg1)
                return
            if isinstance(node.op, ast.Not):
                t_zero = self._alloc_tmp(line)
                self._emit_load_imm(t_zero, 0)
                self._compile_expr_into(node.operand, dst)
                self._emit_raw(bytes([Op.CMP_EQ, dst, dst, t_zero]))
                self._free_tmp(t_zero)
                return
            raise KolCompileError(f"Unsupported unary operator {type(node.op).__name__}", line=line)

        if isinstance(node, ast.BinOp):
            op_map = {
                ast.Add: Op.ADD,
                ast.Sub: Op.SUB,
                ast.Mult: Op.MUL,
                ast.FloorDiv: Op.DIV,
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

        if isinstance(node, ast.Compare):
            if len(node.ops) != 1 or len(node.comparators) != 1:
                raise KolCompileError("Chained comparisons are not supported", line=line)
            cmp_op = node.ops[0]
            self._compile_expr_into(node.left, dst)
            t_rhs = self._alloc_tmp(line)
            self._compile_expr_into(node.comparators[0], t_rhs)
            if isinstance(cmp_op, ast.Lt):
                self._emit_raw(bytes([Op.CMP_LT, dst, dst, t_rhs]))
            elif isinstance(cmp_op, ast.Eq):
                self._emit_raw(bytes([Op.CMP_EQ, dst, dst, t_rhs]))
            elif isinstance(cmp_op, ast.Gt):
                self._emit_raw(bytes([Op.CMP_LT, dst, t_rhs, dst]))
            elif isinstance(cmp_op, ast.NotEq):
                self._emit_raw(bytes([Op.CMP_EQ, dst, dst, t_rhs]))
                self._emit_load_imm(t_rhs, 1)
                self._emit_raw(bytes([Op.XOR, dst, dst, t_rhs]))
            elif isinstance(cmp_op, ast.LtE):
                # a <= b  <=>  !(b < a)
                self._emit_raw(bytes([Op.CMP_LT, dst, t_rhs, dst]))
                self._emit_load_imm(t_rhs, 1)
                self._emit_raw(bytes([Op.XOR, dst, dst, t_rhs]))
            elif isinstance(cmp_op, ast.GtE):
                # a >= b  <=>  !(a < b)
                self._emit_raw(bytes([Op.CMP_LT, dst, dst, t_rhs]))
                self._emit_load_imm(t_rhs, 1)
                self._emit_raw(bytes([Op.XOR, dst, dst, t_rhs]))
            else:
                self._free_tmp(t_rhs)
                raise KolCompileError(f"Unsupported comparison {type(cmp_op).__name__}", line=line)
            self._free_tmp(t_rhs)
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
                try:
                    val = self._eval_const_number(node.args[0], line)
                    self._emit_load_imm(dst, int(round(val * FX_ONE)))
                except KolCompileError:
                    # Runtime integer -> I32F32 conversion (`x << 32`)!
                    self._compile_expr_into(node.args[0], dst)
                    t_sh = self._alloc_tmp(line)
                    self._emit_load_imm(t_sh, 32)
                    self._emit_raw(bytes([Op.SHL, dst, dst, t_sh]))
                    self._free_tmp(t_sh)
                return
            if fn in ("fx_sin", "fx_cos", "fx_sqrt"):
                if len(node.args) != 1:
                    raise KolCompileError(f"{fn}(x) expects 1 argument", line=line)
                op = {"fx_sin": Op.FX_SIN, "fx_cos": Op.FX_COS, "fx_sqrt": Op.FX_SQRT}[fn]
                self._compile_expr_into(node.args[0], dst)
                self._emit_raw(bytes([op, dst, dst]))
                return
            if fn in ("fx_mul", "fx_div", "shr_u"):
                if len(node.args) != 2:
                    raise KolCompileError(f"{fn}(a, b) expects 2 arguments", line=line)
                op = {"fx_mul": Op.FX_MUL, "fx_div": Op.FX_DIV, "shr_u": Op.SHR_U}[fn]
                self._compile_expr_into(node.args[0], dst)
                t_b = self._alloc_tmp(line)
                self._compile_expr_into(node.args[1], t_b)
                self._emit_raw(bytes([op, dst, dst, t_b]))
                self._free_tmp(t_b)
                return
            if fn in ("ch", "ch_i32", "ch_u8"):
                if len(node.args) != 2:
                    raise KolCompileError(f"{fn}(channel_idx, pos) expects 2 arguments", line=line)
                if not (isinstance(node.args[0], ast.Constant) and isinstance(node.args[0].value, int)):
                    raise KolCompileError(f"{fn} first arg must be a constant channel index", line=line)
                ch_idx = node.args[0].value
                if not (0 <= ch_idx < 64):
                    raise KolCompileError(f"Channel index {ch_idx} out of range 0..63", line=line)
                t_pos = self._alloc_tmp(line)
                self._compile_expr_into(node.args[1], t_pos)
                use_u8 = fn == "ch_u8" or (fn == "ch" and self.elem_width == 1)
                op = Op.READ_CH_U8 if use_u8 else Op.READ_CH_I32LE
                self._emit_raw(bytes([op, dst, ch_idx, t_pos]))
                self._free_tmp(t_pos)
                return
            raise KolCompileError(
                f"Unknown function '{fn}'",
                line=line,
                hint="Allowed intrinsics: FX, fx_mul, fx_div, fx_sin, fx_cos, fx_sqrt, shr_u, ch, ch_i32, ch_u8.",
            )

        raise KolCompileError(f"Unsupported expression node {type(node).__name__}", line=line)

    def _compile_stmt(self, stmt: ast.stmt) -> None:
        line = getattr(stmt, "lineno", 0)

        if isinstance(stmt, ast.Assign):
            if len(stmt.targets) != 1:
                raise KolCompileError("Multi-target assignments are not supported", line=line)
            target = stmt.targets[0]
            if isinstance(target, ast.Name):
                rd = self._get_or_alloc_var(target.id, line)
                self._compile_expr_into(stmt.value, rd)
                return
            if (
                isinstance(target, ast.Subscript)
                and isinstance(target.value, ast.Name)
                and target.value.id == "mem"
            ):
                t_addr = self._alloc_tmp(line)
                t_val = self._alloc_tmp(line)
                self._compile_expr_into(target.slice, t_addr)
                self._compile_expr_into(stmt.value, t_val)
                self._emit_raw(bytes([Op.MEM_STORE, t_addr, t_val]))
                self._free_tmp(t_val)
                self._free_tmp(t_addr)
                return
            raise KolCompileError("Assignment target must be a variable or `mem[idx]`", line=line)

        if isinstance(stmt, ast.AugAssign):
            if not isinstance(stmt.target, ast.Name):
                raise KolCompileError("Augmented assignment only supported on variables", line=line)
            synth = ast.Assign(
                targets=[stmt.target],
                value=ast.BinOp(left=ast.Name(id=stmt.target.id, ctx=ast.Load()), op=stmt.op, right=stmt.value),
                lineno=line,
            )
            self._compile_stmt(synth)
            return

        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call) and isinstance(stmt.value.func, ast.Name):
            fn = stmt.value.func.id
            if fn in ("emit", "emit_i32", "emit_u8"):
                if len(stmt.value.args) != 1:
                    raise KolCompileError(f"{fn}(val) expects 1 argument", line=line)
                t_v = self._alloc_tmp(line)
                self._compile_expr_into(stmt.value.args[0], t_v)
                use_u8 = fn == "emit_u8" or (fn == "emit" and self.elem_width == 1)
                self._emit_raw(bytes([Op.EMIT_U8 if use_u8 else Op.EMIT_I32LE, t_v]))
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
            for s in stmt.body:
                self._compile_stmt(s)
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
            var_reg = self._get_or_alloc_var(stmt.target.id, line)
            stop_reg = self._get_or_alloc_var(f"__stop_{self.label_counter}", line)
            if len(args) == 1:
                self._emit_load_imm(var_reg, 0)
                self._compile_expr_into(args[0], stop_reg)
                step_val = 1
            elif len(args) == 2:
                self._compile_expr_into(args[0], var_reg)
                self._compile_expr_into(args[1], stop_reg)
                step_val = 1
            else:
                self._compile_expr_into(args[0], var_reg)
                self._compile_expr_into(args[1], stop_reg)
                if not (isinstance(args[2], ast.Constant) and isinstance(args[2].value, int) and args[2].value > 0):
                    raise KolCompileError("range() step must be a positive integer constant", line=line)
                step_val = args[2].value

            start_lbl = self._new_label("for_start")
            end_lbl = self._new_label("for_end")
            self.ir.append(_Label(start_lbl))
            t_cmp = self._alloc_tmp(line)
            self._emit_raw(bytes([Op.CMP_LT, t_cmp, var_reg, stop_reg]))
            self.ir.append(_Jump(Op.JZ, t_cmp, end_lbl))
            self._free_tmp(t_cmp)
            for s in stmt.body:
                self._compile_stmt(s)
            t_step = self._alloc_tmp(line)
            self._emit_load_imm(t_step, step_val)
            self._emit_raw(bytes([Op.ADD, var_reg, var_reg, t_step]))
            self._free_tmp(t_step)
            self.ir.append(_Jump(Op.JMP, None, start_lbl))
            self.ir.append(_Label(end_lbl))
            return

        if isinstance(stmt, ast.Pass):
            return

        if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Constant) and isinstance(stmt.value.value, str):
            return  # Allow docstrings cleanly

        raise KolCompileError(
            f"Unsupported statement {type(stmt).__name__}",
            line=line,
            hint="Allowed statements: assignments, `for ... in range(...)`, `while`, `if/else`, `emit(x)`, `halt()`.",
        )

    def _assemble_ir(self) -> bytes:
        # Iterative exact byte-offset convergence for variable-length LEB128 jumps!
        jump_sizes: dict[int, int] = {}
        for idx, item in enumerate(self.ir):
            if isinstance(item, _Jump):
                jump_sizes[idx] = 1 + (1 if item.reg is not None else 0) + 1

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

        # Final emission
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

    def compile(self, source: str) -> bytes:
        try:
            tree = ast.parse(source)
        except SyntaxError as e:
            raise KolCompileError(f"SyntaxError: {e.msg}", line=e.lineno or 0) from e

        for stmt in tree.body:
            self._compile_stmt(stmt)
        self._emit_raw(bytes([Op.HALT]))
        return self._assemble_ir()


def compile_kollang(
    source: str,
    elem_width: int = 4,
    theta: Optional[Sequence[float]] = None,
) -> bytes:
    """Compile a `KolLang` program string directly into compact `KolVM` v0.1 bytecode."""
    return _KolCompiler(elem_width=elem_width, theta=theta).compile(source)
