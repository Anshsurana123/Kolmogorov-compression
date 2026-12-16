"""Phase 4 (§4.2) — Executable Grammars & Per-Archive Subroutine Library Induction (`CALL`/`RET` + `EMIT_SLICE`).

Implements domain-agnostic Stitch-style (Bowers et al., POPL '23) / DreamCoder corpus-guided
anti-unification and utility-maximizing subroutine abstraction over structured text, nested
JSON/NDJSON, Kubernetes/OpenStack logs, XML, HTML, FASTQ, and source code.

Compiles the induced grammar + nested subroutine library directly into a self-contained
Archive v5 (`version=5`, `LiftMode::None`, `0x09 CL_MULTI_CTX_RANS` / `0x08 CL_ADAPTIVE_RICE_RANS`)
`KolVM` program using `CALL`, `RET`, `EMIT_SLICE`, `EMIT_MEM_BYTES`, and `STEP_LATENT` — routing
every typed variable slot (timestamps, counters, latencies, status codes, enum tokens, byte arrays)
into its own closed-loop predictive residual context with ZERO domain-specific branches!
"""

from __future__ import annotations

import re
import struct
import tempfile
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from .asm import Op, encode_i32, encode_i64, encode_u64
from .bridge import pack_file


@dataclass
class GrammarResult:
    raw_bytes: int
    archive_bytes: int
    prog_bytes: int
    residual_bytes: int
    num_records: int
    record_group_lines: int
    num_templates: int
    num_subroutines: int
    num_typed_slots: int
    slot_summary: list[dict]
    codec: str
    sha256: str
    archive_bytes_raw: bytes


class V5LabelAsm:
    """Two-pass fixed-point label assembler supporting all KolVM v1–v5 opcodes including `CALL`/`RET`/`EMIT_SLICE`."""

    def __init__(self) -> None:
        self.items: list[tuple] = []

    def label(self, name: str) -> V5LabelAsm:
        self.items.append(("LABEL", name))
        return self

    def raw(self, *bs: int) -> V5LabelAsm:
        self.items.append(("RAW", bytes(bs)))
        return self

    def imm(self, rd: int, val: int) -> V5LabelAsm:
        self.items.append(("RAW", bytes([Op.LOAD_IMM, rd]) + encode_i64(val)))
        return self

    def mov(self, rd: int, rs: int) -> V5LabelAsm:
        return self.raw(Op.MOV, rd, rs)

    def op3(self, op: Op, rd: int, ra: int, rb: int) -> V5LabelAsm:
        return self.raw(op, rd, ra, rb)

    def op2(self, op: Op, rd: int, ra: int) -> V5LabelAsm:
        return self.raw(op, rd, ra)

    def emit_u8(self, rs: int) -> V5LabelAsm:
        return self.raw(Op.EMIT_U8, rs)

    def emit_slice(self, data: bytes) -> V5LabelAsm:
        if not data:
            return self
        self.items.append(("RAW", bytes([Op.EMIT_SLICE]) + encode_u64(len(data)) + data))
        return self

    def emit_mem_bytes(self, r_ptr: int, r_len: int) -> V5LabelAsm:
        return self.raw(Op.EMIT_MEM_BYTES, r_ptr, r_len)

    def ret(self) -> V5LabelAsm:
        return self.raw(Op.RET)

    def halt(self) -> V5LabelAsm:
        return self.raw(Op.HALT)

    def jmp(self, target: str) -> V5LabelAsm:
        self.items.append(("JMP", target))
        return self

    def call(self, target: str) -> V5LabelAsm:
        self.items.append(("CALL", target))
        return self

    def jz(self, rs: int, target: str) -> V5LabelAsm:
        self.items.append(("JZ", rs, target))
        return self

    def jnz(self, rs: int, target: str) -> V5LabelAsm:
        self.items.append(("JNZ", rs, target))
        return self

    def build(self) -> bytes:
        jump_sizes: dict[int, int] = {
            idx: 1 for idx, it in enumerate(self.items) if it[0] in ("JMP", "CALL", "JZ", "JNZ")
        }
        while True:
            pos = 0
            labels: dict[str, int] = {}
            for idx, it in enumerate(self.items):
                kind = it[0]
                if kind == "LABEL":
                    labels[it[1]] = pos
                elif kind == "RAW":
                    pos += len(it[1])
                elif kind in ("JMP", "CALL"):
                    pos += 1 + jump_sizes[idx]
                else:
                    pos += 2 + jump_sizes[idx]
            changed = False
            out = bytearray()
            pos = 0
            for idx, it in enumerate(self.items):
                kind = it[0]
                if kind == "LABEL":
                    continue
                elif kind == "RAW":
                    out.extend(it[1])
                    pos += len(it[1])
                elif kind in ("JMP", "CALL"):
                    op = Op.JMP if kind == "JMP" else Op.CALL
                    end_pos = pos + 1 + jump_sizes[idx]
                    enc = encode_i32(labels[it[1]] - end_pos)
                    if len(enc) != jump_sizes[idx]:
                        jump_sizes[idx] = len(enc)
                        changed = True
                    out.append(op)
                    out.extend(enc)
                    pos = end_pos
                else:
                    op = Op.JZ if kind == "JZ" else Op.JNZ
                    end_pos = pos + 2 + jump_sizes[idx]
                    enc = encode_i32(labels[it[2]] - end_pos)
                    if len(enc) != jump_sizes[idx]:
                        jump_sizes[idx] = len(enc)
                        changed = True
                    out.append(op)
                    out.append(it[1])
                    out.extend(enc)
                    pos = end_pos
            if not changed:
                return bytes(out)


# Domain-agnostic structural tokenizer: splits byte records into alternating
# structural delimiters/punctuation vs value payloads (numbers, quoted/unquoted runs).
_TOKEN_RE = re.compile(
    rb'("[A-Za-z0-9_.\-/]+":)|'           # JSON-style key prefix `"key":`
    rb'(<\/?[A-Za-z0-9_:\-]+)|'           # XML/HTML tag start `<tag` or `</tag`
    rb'([A-Za-z0-9_]+=")|'                # Attribute prefix `attr="`
    rb'(\r?\n)|'                          # Line break
    rb'([\{\}\[\],:;="<> \t]+)|'          # Structural punctuation & whitespace
    rb'(-?[0-9]+)|'                       # Integer numeric token
    rb'([^\{\}\[\],:;="<> \t\r\n]+)'      # General value token (identifiers, URLs, bases, quality)
)


def _tokenize_record(rec: bytes) -> list[bytes]:
    return [m.group(0) for m in _TOKEN_RE.finditer(rec)]


def _detect_record_group_period(lines: list[bytes]) -> int:
    """Domain-agnostic line-periodicity detector: checks if records span `K in {1, 2, 4}` lines
    using exact tokenized structural skeletons."""
    if len(lines) < 12:
        return 1
    sample = lines[: min(len(lines), 80)]

    def line_sig(ln: bytes) -> tuple:
        toks = _tokenize_record(ln)
        return (
            len(toks),
            tuple(
                t if (t.endswith(b'":') or t.endswith(b'="') or t.startswith(b"<") or all(b in b'{}[],:;="<> \t\r\n+' for b in t))
                else (b"D" if t.isdigit() else b"V")
                for t in toks[:12]
            ),
            len(ln) <= 4,
        )

    sigs = [line_sig(ln) for ln in sample]

    def match_rate(lag: int) -> float:
        hits = sum(1 for i in range(lag, len(sigs)) if sigs[i] == sigs[i - lag])
        return hits / max(1, len(sigs) - lag)

    r1 = match_rate(1)
    if r1 >= 0.80:
        return 1
    for k in (4, 2):
        if len(lines) % k == 0 and match_rate(k) >= max(0.85, r1 + 0.30):
            return k
    return 1


def _is_canonical_int(tok: bytes) -> bool:
    if not tok:
        return False
    if tok == b"0":
        return True
    s = tok[1:] if tok[0:1] == b"-" else tok
    if not s or not s.isdigit():
        return False
    if len(s) > 1 and s[0:1] == b"0":
        return False
    try:
        v = int(tok)
        return -(1 << 60) <= v <= (1 << 60)
    except ValueError:
        return False


def _is_fixed_zpad_int(toks: list[bytes]) -> Optional[int]:
    if not toks:
        return None
    w = len(toks[0])
    if w < 2 or w > 18:
        return None
    if all(len(t) == w and t.isdigit() for t in toks):
        return w
    return None


@dataclass
class _SlotSpec:
    kind: str  # "INT", "ZPAD_INT", "ENUM", "FIXED_BYTES", "REF_CONSENSUS", "VAR_BYTES"
    ctx: int
    mem_slot: int
    init_step: int = 0
    zpad_width: int = 0
    enum_vals: tuple[bytes, ...] = ()
    fixed_len: int = 0
    use_byte_delta: bool = False
    is_monotone_enum: bool = False
    consensus_bytes: bytes = b""
    consensus_offsets: tuple[int, ...] = ()
    pos_mode_bytes: bytes = b""


@dataclass
class _TemplateSpec:
    tid: int
    parts: list[tuple[str, object]]  # ("LIT", bytes) or ("SLOT", _SlotSpec)
    count: int


def _shannon_bits_u8(arr: np.ndarray) -> float:
    if arr.size == 0:
        return 0.0
    _, counts = np.unique(arr, return_counts=True)
    p = counts / float(arr.size)
    return float(-np.sum(p * np.log2(p))) * arr.size


def _extract_stitch_subroutines(
    templates: list[_TemplateSpec],
) -> tuple[list[tuple[str, bytes]], dict[bytes, str]]:
    """Stitch-style utility-maximizing literal fragment abstraction across templates!

    For any literal byte slice `s` occurring `uses >= 2` times across templates (or shared
    sub-fragments split on delimiters), computes exact Stitch utility:
      `U(s) = (uses - 1) * (len(s) + 2 - 2) - (len(s) + 3)`
    and abstracts positive-utility fragments into shared `CALL`/`RET` subroutines (`sub_frag_k`).
    """
    lit_counts: Counter[bytes] = Counter()
    for tpl in templates:
        for kind, val in tpl.parts:
            if kind == "LIT":
                b = val  # type: ignore[assignment]
                if len(b) >= 4:
                    lit_counts[b] += 1

    subs: list[tuple[str, bytes]] = []
    lit_to_sub: dict[bytes, str] = {}
    for lit, cnt in lit_counts.most_common(32):
        # Calling a subroutine costs 2 bytes (`CALL rel8`), defining it costs `len(lit) + 3` (`EMIT_SLICE len data RET`),
        # inlining it `cnt` times costs `cnt * (len(lit) + 2)`.
        inline_cost = cnt * (len(lit) + 2)
        call_cost = (len(lit) + 3) + cnt * 2
        if call_cost < inline_cost:
            name = f"sub_frag_{len(subs)}"
            subs.append((name, lit))
            lit_to_sub[lit] = name
    return subs, lit_to_sub


def _anti_unify_records(
    records: list[bytes],
    max_templates: int = 12,
) -> tuple[list[_TemplateSpec], list[int], list[list[bytes]]]:
    """Corpus-guided anti-unification: clusters records by structural skeleton and separates constant literals from typed holes."""
    tokenized = [_tokenize_record(r) for r in records]

    # Build a structural signature per record: keep punctuation/key/tag tokens verbatim,
    # replace numeric & value tokens with a wild placeholder `*`!
    def skeleton_key(toks: list[bytes]) -> tuple[bytes, ...]:
        out: list[bytes] = []
        for t in toks:
            if (
                t.endswith(b'":')
                or t.endswith(b'="')
                or t.startswith(b"<")
                or t in (b"\n", b"\r\n")
                or all(b in b'{}[],:;="<> \t' for b in t)
            ):
                out.append(t)
            else:
                out.append(b"\x00VAR")
        return tuple(out)

    groups: dict[tuple[bytes, ...], list[int]] = {}
    for idx, toks in enumerate(tokenized):
        sk = skeleton_key(toks)
        groups.setdefault(sk, []).append(idx)

    # Keep top `max_templates` frequent skeletons (min 3 uses); rare records route to fallback template!
    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), len(kv[0])))
    chosen_sks: dict[tuple[bytes, ...], int] = {}
    templates: list[_TemplateSpec] = []

    # Reserve context 0 for template-ID routing (when >1 template), contexts 1..15 for typed slots!
    next_ctx = 1
    next_mem = 16  # mem[0..15] reserved for scratch; mem[16..255] = slot prev-state; mem[256..288] = int fmt buf

    # Pre-check whether we have >1 template (including fallback)
    kept_groups = [(sk, idxs) for sk, idxs in ranked[:max_templates] if len(idxs) >= 3]
    kept_total = sum(len(idxs) for _, idxs in kept_groups)
    need_fallback = kept_total < len(records)
    if len(kept_groups) == 0:
        return [], [], []

    # Build each template by checking each token position across all member records:
    # if ALL records in the group have the exact same token at position `j`, fuse it into the constant literal!
    rec_tpl_id = [-1] * len(records)
    rec_slot_vals: list[list[bytes]] = [[] for _ in range(len(records))]

    for tid, (sk, idxs) in enumerate(kept_groups):
        chosen_sks[sk] = tid
        n_toks = len(sk)
        parts: list[tuple[str, object]] = []
        lit_acc = bytearray()
        var_positions: list[int] = []

        for j in range(n_toks):
            first = tokenized[idxs[0]][j]
            if all(tokenized[ri][j] == first for ri in idxs):
                lit_acc.extend(first)
            else:
                # Try splitting a common literal prefix/suffix within variable token (e.g. `@SEQ_ID_000001`!)
                col_toks = [tokenized[ri][j] for ri in idxs]
                # Longest common prefix
                lcp_len = 0
                min_l = min(len(t) for t in col_toks)
                while lcp_len < min_l and all(t[lcp_len] == col_toks[0][lcp_len] for t in col_toks):
                    lcp_len += 1
                # Don't eat digits from an integer!
                while lcp_len > 0 and col_toks[0][lcp_len - 1 : lcp_len].isdigit():
                    lcp_len -= 1
                # Longest common suffix
                rem_toks = [t[lcp_len:] for t in col_toks]
                lcs_len = 0
                min_r = min(len(t) for t in rem_toks)
                while lcs_len < min_r and all(
                    t[len(t) - 1 - lcs_len] == rem_toks[0][len(rem_toks[0]) - 1 - lcs_len]
                    for t in rem_toks
                ):
                    lcs_len += 1
                while lcs_len > 0 and rem_toks[0][len(rem_toks[0]) - lcs_len : len(rem_toks[0]) - lcs_len + 1].isdigit():
                    lcs_len -= 1

                if lcp_len > 0:
                    lit_acc.extend(col_toks[0][:lcp_len])
                if lit_acc:
                    parts.append(("LIT", bytes(lit_acc)))
                    lit_acc.clear()

                core_vals = [
                    t[lcp_len : (len(t) - lcs_len if lcs_len > 0 else len(t))]
                    for t in col_toks
                ]
                slot = _classify_slot(core_vals, next_ctx, next_mem)
                next_ctx = 1 + (next_ctx % 15)  # cycle across contexts 1..15
                next_mem += 1
                parts.append(("SLOT", slot))
                var_positions.append(j)
                for ri, cv in zip(idxs, core_vals):
                    rec_slot_vals[ri].append(cv)

                if lcs_len > 0:
                    lit_acc.extend(col_toks[0][len(col_toks[0]) - lcs_len :])

        if lit_acc:
            parts.append(("LIT", bytes(lit_acc)))
        for ri in idxs:
            rec_tpl_id[ri] = tid
        templates.append(_TemplateSpec(tid=tid, parts=parts, count=len(idxs)))

    if need_fallback:
        fb_tid = len(templates)
        fb_slot = _SlotSpec(
            kind="VAR_BYTES",
            ctx=15,
            mem_slot=next_mem,
            use_byte_delta=False,
        )
        next_mem += 1
        fb_cnt = 0
        for ri in range(len(records)):
            if rec_tpl_id[ri] == -1:
                rec_tpl_id[ri] = fb_tid
                rec_slot_vals[ri] = [records[ri]]
                fb_cnt += 1
        templates.append(_TemplateSpec(tid=fb_tid, parts=[("SLOT", fb_slot)], count=fb_cnt))

    return templates, rec_tpl_id, rec_slot_vals


def _try_assemble_consensus(vals: list[bytes], kmer: int = 12) -> Optional[tuple[bytes, tuple[int, ...]]]:
    """Domain-agnostic overlap-layout-consensus for fixed-length symbolic strings with shared substrings."""
    if len(vals) < 16 or len(vals[0]) < 24:
        return None
    L = len(vals[0])
    # Quick check: small alphabet (<= 16 unique bytes) so k-mer collisions are low
    uniq_b = set(b"".join(vals[:20]))
    if len(uniq_b) > 16:
        return None
    # Seed consensus from vals[0] and iteratively extend left/right using 12-mer exact anchors
    cons = bytearray(vals[0])
    # Index 12-mers in cons
    def align_to(v: bytes, c: bytes, km: dict[bytes, list[int]]) -> tuple[int, int]:
        # Sample 6 anchor positions across v
        best_off = 0
        best_hits = -1
        cand_offs: Counter[int] = Counter()
        step = max(1, (L - kmer) // 6)
        for p in range(0, L - kmer + 1, step):
            sub = v[p : p + kmer]
            for cp in km.get(sub, ()):
                cand_offs[cp - p] += 1
        if not cand_offs:
            return 0, 0
        for off, _ in cand_offs.most_common(3):
            ov_s = max(0, off)
            ov_e = min(len(c), off + L)
            if ov_e - ov_s < kmer:
                continue
            hits = sum(1 for j in range(ov_s, ov_e) if c[j] == v[j - off])
            if hits > best_hits:
                best_hits = hits
                best_off = off
        return best_off, best_hits

    # Greedy extension passes (up to 12 passes until full consensus converges, max 2048 B)
    for _pass in range(12):
        km: dict[bytes, list[int]] = {}
        cb = bytes(cons)
        for i in range(0, len(cb) - kmer + 1):
            km.setdefault(cb[i : i + kmer], []).append(i)
        best_left: tuple[int, bytes] | None = None
        best_right: tuple[int, bytes] | None = None
        for v in vals:
            off, hits = align_to(v, cb, km)
            ov_len = min(len(cb), off + L) - max(0, off)
            if ov_len >= 16 and hits >= ov_len * 0.85:
                if off < 0 and (best_left is None or -off > best_left[0]):
                    best_left = (-off, v[:-off])
                elif off + L > len(cb) and (best_right is None or (off + L - len(cb)) > best_right[0]):
                    best_right = (off + L - len(cb), v[len(cb) - off :])
        extended = False
        if best_left is not None and len(cons) + best_left[0] <= 2048:
            cons = bytearray(best_left[1]) + cons
            extended = True
        if best_right is not None and len(cons) + best_right[0] <= 2048:
            cons.extend(best_right[1])
            extended = True
        if not extended:
            break

    if len(cons) > 2048 or len(cons) < L:
        return None

    # Final alignment & majority-vote polish of consensus
    cb = bytes(cons)
    km = {}
    for i in range(0, len(cb) - kmer + 1):
        km.setdefault(cb[i : i + kmer], []).append(i)
    offsets: list[int] = []
    votes: list[Counter[int]] = [Counter() for _ in range(len(cb))]
    total_matches = 0
    for v in vals:
        off, hits = align_to(v, cb, km)
        clamped = max(0, min(len(cb) - L, off))
        m = sum(1 for j in range(L) if cb[clamped + j] == v[j])
        total_matches += m
        offsets.append(clamped)
        if m >= L * 0.80:
            for j in range(L):
                votes[clamped + j][v[j]] += 1

    if total_matches < len(vals) * L * 0.85:
        return None
    polished = bytes(
        (votes[i].most_common(1)[0][0] if votes[i] else cb[i]) for i in range(len(cb))
    )
    return polished, tuple(offsets)


def _classify_slot(vals: list[bytes], ctx: int, mem_slot: int) -> _SlotSpec:
    """Domain-agnostic statistical type inference for an anti-unified grammar hole."""
    # 1. Fixed zero-padded integer (e.g. `000001`, `000002`, ...)
    zw = _is_fixed_zpad_int(vals)
    if zw is not None:
        nums = [int(v) for v in vals]
        diffs = [nums[i] - nums[i - 1] for i in range(1, len(nums))]
        med_step = int(np.median(diffs)) if diffs else 0
        return _SlotSpec(
            kind="ZPAD_INT",
            ctx=ctx,
            mem_slot=mem_slot,
            init_step=med_step,
            zpad_width=zw,
        )

    # 2. Canonical integer (timestamps, latencies, status codes, counters, byte counts)
    if all(_is_canonical_int(v) for v in vals):
        nums = [int(v) for v in vals]
        diffs = [nums[i] - nums[i - 1] for i in range(1, len(nums))]
        raw_spread = float(np.mean(np.log2(1.0 + np.abs(np.array(nums, dtype=np.float64)))))
        if diffs:
            med_step = int(np.median(diffs))
            d_arr = np.array([d - med_step for d in diffs], dtype=np.float64)
            d_spread = float(np.mean(np.log2(1.0 + np.abs(d_arr))))
            if d_spread + 0.25 < raw_spread:
                return _SlotSpec(kind="INT", ctx=ctx, mem_slot=mem_slot, init_step=med_step)
        return _SlotSpec(kind="INT", ctx=ctx, mem_slot=mem_slot, init_step=0)

    # 3. Low-cardinality enum string dictionary (<= 64 unique strings, reused >= 3x on average)
    uniq = Counter(vals)
    if 2 <= len(uniq) <= 64 and len(vals) >= len(uniq) * 3:
        ordered = tuple(k for k, _ in uniq.most_common())
        dict_bytes = sum(len(s) + 5 for s in ordered)
        raw_total = sum(len(v) for v in vals)
        if dict_bytes + len(vals) < raw_total:
            return _SlotSpec(kind="ENUM", ctx=ctx, mem_slot=mem_slot, enum_vals=ordered)

    # 4. Fixed-length byte sequence: check shared-substring consensus OR per-position mode OR delta-1!
    if vals and all(len(v) == len(vals[0]) for v in vals) and len(vals[0]) >= 2:
        L = len(vals[0])
        cons_res = _try_assemble_consensus(vals)
        if cons_res is not None:
            c_bytes, c_offs = cons_res
            return _SlotSpec(
                kind="REF_CONSENSUS",
                ctx=ctx,
                mem_slot=mem_slot,
                fixed_len=L,
                consensus_bytes=c_bytes,
                consensus_offsets=c_offs,
            )
        raw_arr = np.frombuffer(b"".join(vals), dtype=np.uint8)
        mat = raw_arr.reshape(len(vals), L).astype(np.int16)
        h_raw = _shannon_bits_u8(raw_arr)
        d1 = np.empty_like(mat)
        d1[:, 0] = mat[:, 0]
        d1[:, 1:] = (mat[:, 1:] - mat[:, :-1]) & 0xFF
        h_d1 = _shannon_bits_u8(d1.astype(np.uint8).ravel())
        # Check per-position median/mode predictor (huge win on position-dependent quality/telemetry arrays!)
        pos_med = np.median(mat, axis=0).astype(np.int16)
        d_pos = ((mat - pos_med[None, :]) & 0xFF).astype(np.uint8)
        h_pos = _shannon_bits_u8(d_pos.ravel()) + L * 8.0
        if h_pos + 64.0 < min(h_raw, h_d1) and L <= 256:
            return _SlotSpec(
                kind="FIXED_BYTES",
                ctx=ctx,
                mem_slot=mem_slot,
                fixed_len=L,
                use_byte_delta=False,
                pos_mode_bytes=bytes(int(x) & 0xFF for x in pos_med),
            )
        return _SlotSpec(
            kind="FIXED_BYTES",
            ctx=ctx,
            mem_slot=mem_slot,
            fixed_len=L,
            use_byte_delta=(h_d1 + 16.0 < h_raw),
        )

    # 5. Variable-length byte sequence
    return _SlotSpec(kind="VAR_BYTES", ctx=ctx, mem_slot=mem_slot, use_byte_delta=False)


def synthesize_executable_grammar(
    raw_bytes: bytes,
    max_templates: int = 12,
) -> Optional[GrammarResult]:
    """Induce a Stitch/DreamCoder executable grammar (`CALL`/`RET`/`EMIT_SLICE`/`STEP_LATENT`)
    and pack it into a SHA-256 bit-exact Archive v5 (`$C_minimal$`, zero Zstd)."""
    if len(raw_bytes) < 256:
        return None
    # Split into newline-preserving lines (losslessly preserving exact `\n` / `\r\n` / trailing bytes!)
    lines = raw_bytes.splitlines(keepends=True)
    if len(lines) < 6:
        return None

    group_k = _detect_record_group_period(lines)
    if group_k > 1 and len(lines) % group_k == 0:
        records = [b"".join(lines[i : i + group_k]) for i in range(0, len(lines), group_k)]
    else:
        group_k = 1
        records = lines

    templates, rec_tpl_id, rec_slot_vals = _anti_unify_records(records, max_templates=max_templates)
    if not templates:
        return None
    # Require that at least 1 real structural template covers >= 50% of records
    real_covered = sum(
        t.count for t in templates if any(k == "LIT" for k, _ in t.parts)
    )
    if real_covered < len(records) * 0.5:
        return None

    frag_subs, lit_to_sub = _extract_stitch_subroutines(templates)

    # Build flat `latent_vals: list[int]` in EXACT VM execution order + assemble the v5 bytecode!
    multi_tpl = len(templates) > 1
    latent_vals: list[int] = []
    enum_maps: dict[int, dict[bytes, int]] = {}
    for tpl in templates:
        for kind, obj in tpl.parts:
            if kind == "SLOT":
                sl: _SlotSpec = obj  # type: ignore[assignment]
                if sl.kind == "ENUM":
                    enum_maps[id(sl)] = {v: i for i, v in enumerate(sl.enum_vals)}

    # Track per-template record counters for REF_CONSENSUS offset indexing
    tpl_rec_idx = [0] * len(templates)
    for ri, tid in enumerate(rec_tpl_id):
        tr_i = tpl_rec_idx[tid]
        tpl_rec_idx[tid] += 1
        if multi_tpl:
            latent_vals.append(tid)
        tpl = templates[tid]
        slot_idx = 0
        for kind, obj in tpl.parts:
            if kind != "SLOT":
                continue
            sl = obj  # type: ignore[assignment]
            cv = rec_slot_vals[ri][slot_idx]
            slot_idx += 1
            if sl.kind in ("INT", "ZPAD_INT"):
                latent_vals.append(int(cv))
            elif sl.kind == "ENUM":
                latent_vals.append(enum_maps[id(sl)][cv])
            elif sl.kind == "REF_CONSENSUS":
                latent_vals.append(sl.consensus_offsets[tr_i])
                for b in cv:
                    latent_vals.append(b)
            elif sl.kind == "FIXED_BYTES":
                for b in cv:
                    latent_vals.append(b)
            elif sl.kind == "VAR_BYTES":
                latent_vals.append(len(cv))
                for b in cv:
                    latent_vals.append(b)

    # Check which shared utility subroutines are needed
    all_slots: list[_SlotSpec] = [
        obj  # type: ignore[misc]
        for tpl in templates
        for k, obj in tpl.parts
        if k == "SLOT"
    ]
    need_int = any(s.kind == "INT" for s in all_slots)
    need_zpad = any(s.kind == "ZPAD_INT" for s in all_slots)
    need_bytes = any(s.kind in ("FIXED_BYTES", "VAR_BYTES") and not s.pos_mode_bytes for s in all_slots)
    need_mem_pred_bytes = any(
        s.kind == "REF_CONSENSUS" or (s.kind == "FIXED_BYTES" and bool(s.pos_mode_bytes))
        for s in all_slots
    )

    # Assign scratchpad mem regions (starting at mem[320..]) for any consensus / pos_mode tables!
    table_base_by_slot: dict[int, int] = {}
    next_tbl_mem = 320
    for s in all_slots:
        tbl_b = s.consensus_bytes if s.kind == "REF_CONSENSUS" else s.pos_mode_bytes
        if tbl_b:
            table_base_by_slot[id(s)] = next_tbl_mem
            next_tbl_mem += len(tbl_b) + 8

    # Assemble Archive v5 bytecode using `CALL`/`RET`/`EMIT_SLICE`/`EMIT_MEM_BYTES`/`STEP_LATENT`!
    a = V5LabelAsm()
    a.imm(0, len(records)).imm(13, 1).imm(14, 10).imm(15, 48)
    # Unpack any static consensus / position-mode byte tables into mem[320..] via shared `CALL sub_unpack_k`!
    if table_base_by_slot:
        a.jmp("tbl_init")
        a.label("sub_unpack_k")
        # r2 = mem dst ptr (updated!), r3 = packed little-endian bytes, r5 = byte count (1..8)
        a.imm(8, 255).imm(9, 8)
        a.label("upk_lp")
        a.op3(Op.AND, 4, 3, 8).op2(Op.MEM_STORE, 2, 4)
        a.op3(Op.ADD, 2, 2, 13).op3(Op.SHR_U, 3, 3, 9)
        a.op3(Op.SUB, 5, 5, 13).jnz(5, "upk_lp")
        a.ret()
        a.label("tbl_init")
        for s in all_slots:
            if id(s) not in table_base_by_slot:
                continue
            tbl_b = s.consensus_bytes if s.kind == "REF_CONSENSUS" else s.pos_mode_bytes
            base_m = table_base_by_slot[id(s)]
            a.imm(2, base_m)
            for off in range(0, len(tbl_b), 8):
                chunk = tbl_b[off : off + 8]
                val64 = int.from_bytes(chunk.ljust(8, b"\x00"), "little", signed=True)
                a.imm(3, val64).imm(5, len(chunk)).call("sub_unpack_k")
    a.jmp("main_loop")

    num_subroutines = 0

    # --- Shared Utility Subroutine 1: `sub_emit_int` (prints signed `r1` as canonical decimal ASCII) ---
    if need_int:
        num_subroutines += 1
        a.label("sub_emit_int")
        # If r1 < 0: emit '-', r1 = -r1
        a.imm(2, 0).op3(Op.CMP_LT, 3, 1, 2).jz(3, "int_nonneg")
        a.imm(4, 45).emit_u8(4)  # '-'
        a.op3(Op.SUB, 1, 2, 1)
        a.label("int_nonneg")
        a.jnz(1, "int_nz")
        a.emit_u8(15).ret()  # '0'
        a.label("int_nz")
        # Extract digits backwards into mem[280..260], emit via EMIT_MEM_BYTES!
        a.imm(2, 280)  # write cursor (decreasing)
        a.label("int_dig_lp")
        a.op3(Op.MOD, 3, 1, 14).op3(Op.ADD, 3, 3, 15)
        a.op3(Op.SUB, 2, 2, 13).op2(Op.MEM_STORE, 2, 3)
        a.op3(Op.DIV, 1, 1, 14)
        a.jnz(1, "int_dig_lp")
        a.imm(3, 280).op3(Op.SUB, 3, 3, 2)  # len = 280 - ptr
        a.emit_mem_bytes(2, 3)
        a.ret()

    # --- Shared Utility Subroutine 2: `sub_emit_zpad` (prints unsigned `r1` zero-padded to width `r2`) ---
    if need_zpad:
        num_subroutines += 1
        a.label("sub_emit_zpad")
        a.imm(3, 280)  # cursor
        a.mov(4, 2)    # remaining digits
        a.label("zp_lp")
        a.op3(Op.MOD, 5, 1, 14).op3(Op.ADD, 5, 5, 15)
        a.op3(Op.SUB, 3, 3, 13).op2(Op.MEM_STORE, 3, 5)
        a.op3(Op.DIV, 1, 1, 14)
        a.op3(Op.SUB, 4, 4, 13)
        a.jnz(4, "zp_lp")
        a.emit_mem_bytes(3, 2)
        a.ret()

    # --- Shared Utility Subroutine 3: `sub_emit_bytes` (r1 = len, r2 = ctx, r3 = use_delta) ---
    if need_bytes:
        num_subroutines += 1
        a.label("sub_emit_bytes")
        a.jz(1, "sb_done")
        a.imm(4, 0)  # prev byte pred = 0
        a.label("sb_lp")
        a.op3(Op.STEP_LATENT, 5, 4, 2)
        a.emit_u8(5)
        a.jz(3, "sb_nod")
        a.mov(4, 5)
        a.label("sb_nod")
        a.op3(Op.SUB, 1, 1, 13)
        a.jnz(1, "sb_lp")
        a.label("sb_done")
        a.ret()

    # --- Shared Utility Subroutine 4: `sub_emit_mem_pred` (r1 = len, r2 = ctx, r3 = mem_ptr) ---
    if need_mem_pred_bytes:
        num_subroutines += 1
        a.label("sub_emit_mem_pred")
        a.jz(1, "smp_done")
        a.label("smp_lp")
        a.op2(Op.MEM_LOAD, 4, 3)
        a.op3(Op.STEP_LATENT, 5, 4, 2)
        a.emit_u8(5)
        a.op3(Op.ADD, 3, 3, 13)
        a.op3(Op.SUB, 1, 1, 13)
        a.jnz(1, "smp_lp")
        a.label("smp_done")
        a.ret()

    # --- Stitch-Extracted Shared Literal Fragment Subroutines (`CALL`/`RET` + `EMIT_SLICE`) ---
    for fname, fbytes in frag_subs:
        num_subroutines += 1
        a.label(fname).emit_slice(fbytes).ret()

    # --- Enum Dictionary Dispatch Subroutines (`CALL`/`RET` + `EMIT_SLICE`) ---
    enum_sub_names: dict[int, str] = {}
    for sl in all_slots:
        if sl.kind != "ENUM":
            continue
        sname = f"sub_enum_{len(enum_sub_names)}"
        enum_sub_names[id(sl)] = sname
        num_subroutines += 1
        a.label(sname)
        # r1 = decoded enum index `0..K-1`
        for ei, ev in enumerate(sl.enum_vals):
            if ei < len(sl.enum_vals) - 1:
                a.imm(2, ei).op3(Op.CMP_EQ, 3, 1, 2).jz(3, f"{sname}_n{ei}")
                a.emit_slice(ev).ret()
                a.label(f"{sname}_n{ei}")
            else:
                a.emit_slice(ev).ret()

    # --- Induced Record Template Subroutines (`sub_tpl_0`, `sub_tpl_1`, ...) ---
    for tpl in templates:
        num_subroutines += 1
        a.label(f"sub_tpl_{tpl.tid}")
        for kind, obj in tpl.parts:
            if kind == "LIT":
                b: bytes = obj  # type: ignore[assignment]
                if b in lit_to_sub:
                    a.call(lit_to_sub[b])
                else:
                    a.emit_slice(b)
            else:
                sl = obj  # type: ignore[assignment]
                if sl.kind == "INT":
                    # Load prev from mem[slot], add init_step, STEP_LATENT, store back, CALL sub_emit_int!
                    a.imm(2, sl.mem_slot).op2(Op.MEM_LOAD, 3, 2)
                    if sl.init_step != 0:
                        a.imm(4, sl.init_step).op3(Op.ADD, 3, 3, 4)
                    a.imm(4, sl.ctx).op3(Op.STEP_LATENT, 1, 3, 4)
                    a.op2(Op.MEM_STORE, 2, 1)
                    a.call("sub_emit_int")
                elif sl.kind == "ZPAD_INT":
                    a.imm(2, sl.mem_slot).op2(Op.MEM_LOAD, 3, 2)
                    if sl.init_step != 0:
                        a.imm(4, sl.init_step).op3(Op.ADD, 3, 3, 4)
                    a.imm(4, sl.ctx).op3(Op.STEP_LATENT, 1, 3, 4)
                    a.op2(Op.MEM_STORE, 2, 1)
                    a.imm(2, sl.zpad_width).call("sub_emit_zpad")
                elif sl.kind == "ENUM":
                    a.imm(2, 0).imm(3, sl.ctx).op3(Op.STEP_LATENT, 1, 2, 3)
                    a.call(enum_sub_names[id(sl)])
                elif sl.kind == "REF_CONSENSUS":
                    # Decode alignment offset in consensus, then emit L bytes predicted from mem[base + off + j]!
                    a.imm(2, 0).imm(3, (sl.ctx % 15) + 1).op3(Op.STEP_LATENT, 3, 2, 3)
                    a.imm(2, table_base_by_slot[id(sl)]).op3(Op.ADD, 3, 3, 2)
                    a.imm(1, sl.fixed_len).imm(2, sl.ctx).call("sub_emit_mem_pred")
                elif sl.kind == "FIXED_BYTES":
                    if sl.pos_mode_bytes:
                        a.imm(1, sl.fixed_len).imm(2, sl.ctx).imm(3, table_base_by_slot[id(sl)])
                        a.call("sub_emit_mem_pred")
                    else:
                        a.imm(1, sl.fixed_len).imm(2, sl.ctx).imm(3, 1 if sl.use_byte_delta else 0)
                        a.call("sub_emit_bytes")
                elif sl.kind == "VAR_BYTES":
                    a.imm(2, sl.mem_slot).op2(Op.MEM_LOAD, 3, 2)
                    a.imm(4, sl.ctx).op3(Op.STEP_LATENT, 1, 3, 4)
                    a.op2(Op.MEM_STORE, 2, 1)
                    a.imm(2, sl.ctx).imm(3, 0).call("sub_emit_bytes")
        a.ret()

    # --- Main Driver Loop ---
    a.label("main_loop")
    if not multi_tpl:
        a.call("sub_tpl_0")
    else:
        a.imm(2, 0).imm(3, 0).op3(Op.STEP_LATENT, 1, 2, 3)  # decode template ID from ctx 0
        for ti, tpl in enumerate(templates):
            if ti < len(templates) - 1:
                a.imm(2, ti).op3(Op.CMP_EQ, 3, 1, 2).jz(3, f"disp_n{ti}")
                a.call(f"sub_tpl_{ti}").jmp("disp_done")
                a.label(f"disp_n{ti}")
            else:
                a.call(f"sub_tpl_{ti}")
        a.label("disp_done")
    a.op3(Op.SUB, 0, 0, 13)
    a.jnz(0, "main_loop")
    a.halt()

    prog_bytes = a.build()
    lat_blob = struct.pack(f"<{len(latent_vals)}q", *latent_vals)

    with tempfile.TemporaryDirectory(prefix="kol_gram_") as tmp:
        tp = Path(tmp)
        in_f = tp / "in.bin"
        out_f = tp / "out.kol"
        in_f.write_bytes(raw_bytes)
        try:
            meta = pack_file(
                in_path=in_f,
                out_kol_path=out_f,
                lift_mode="none",
                channel_specs=[(1, prog_bytes)],
                version=5,
                allow_zstd=False,
                compute_tier=1,
                scratch_words=4096,
                latent_blobs=[lat_blob],
            )
            arc = out_f.read_bytes()
        except Exception:
            return None

    slot_summary = [
        {"kind": s.kind, "ctx": s.ctx, "step": s.init_step, "enum_k": len(s.enum_vals), "fixed_len": s.fixed_len, "delta": s.use_byte_delta}
        for s in all_slots[:24]
    ]
    return GrammarResult(
        raw_bytes=len(raw_bytes),
        archive_bytes=len(arc),
        prog_bytes=len(prog_bytes),
        residual_bytes=int(meta["residual_bytes"]),
        num_records=len(records),
        record_group_lines=group_k,
        num_templates=len(templates),
        num_subroutines=num_subroutines,
        num_typed_slots=len(all_slots),
        slot_summary=slot_summary,
        codec=str(meta["codecs"]),
        sha256=str(meta["sha256"]),
        archive_bytes_raw=arc,
    )
