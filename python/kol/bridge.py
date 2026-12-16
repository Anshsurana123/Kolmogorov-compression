"""High-speed persistent worker bridge + CLI wrapper for the zero-AI Rust `kol-cli` binary."""

from __future__ import annotations

import atexit
import json
import os
import struct
import subprocess
import tempfile
import threading
from pathlib import Path
from typing import Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parents[2]


def find_kol_cli() -> Path:
    candidates = [
        REPO_ROOT / "target" / "release" / "kol-cli.exe",
        REPO_ROOT / "target" / "release" / "kol-cli",
        REPO_ROOT / "target" / "debug" / "kol-cli.exe",
        REPO_ROOT / "target" / "debug" / "kol-cli",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        "kol-cli binary not found. Run `cargo build --release -p kol-cli` first."
    )


def _read_exact(stream, n: int) -> bytes:
    buf = bytearray()
    while len(buf) < n:
        chunk = stream.read(n - len(buf))
        if not chunk:
            raise EOFError("kol-cli worker pipe closed unexpectedly")
        buf.extend(chunk)
    return bytes(buf)


class _KolWorker:
    """Lazy persistent `kol-cli worker` daemon (eliminates OS spawn latency & CLI length limits)."""

    def __init__(self) -> None:
        self._proc: Optional[subprocess.Popen[bytes]] = None
        self._cli_path: Optional[Path] = None
        self._cli_mtime: float = 0.0
        self._lock = threading.Lock()

    def _ensure_started(self) -> subprocess.Popen[bytes]:
        cli = find_kol_cli()
        mtime = cli.stat().st_mtime
        if (
            self._proc is not None
            and self._proc.poll() is None
            and self._cli_path == cli
            and self._cli_mtime == mtime
        ):
            return self._proc
        self.close()
        self._proc = subprocess.Popen(
            [str(cli), "worker"],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            bufsize=0,
        )
        self._cli_path = cli
        self._cli_mtime = mtime
        return self._proc

    def close(self) -> None:
        if self._proc is not None:
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write(b"\x00")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=1.0)
            except Exception:
                try:
                    self._proc.kill()
                except Exception:
                    pass
            finally:
                self._proc = None

    def eval_channel(
        self,
        ch_bytes: bytes,
        elem_width: int,
        bytecode: bytes,
        prior_channels: Sequence[bytes],
        allow_v2: bool,
        allow_zstd: bool,
    ) -> dict:
        flags = (1 if allow_v2 else 0) | (2 if allow_zstd else 0)
        parts = [
            struct.pack("<BBBI", 1, elem_width, flags, len(ch_bytes)),
            ch_bytes,
            struct.pack("<I", len(bytecode)),
            bytecode,
            struct.pack("<B", len(prior_channels)),
        ]
        for pb in prior_channels:
            parts.append(struct.pack("<I", len(pb)))
            parts.append(pb)
        req = b"".join(parts)

        with self._lock:
            for attempt in range(2):
                proc = self._ensure_started()
                assert proc.stdin is not None and proc.stdout is not None
                try:
                    proc.stdin.write(req)
                    proc.stdin.flush()
                    (resp_len,) = struct.unpack("<I", _read_exact(proc.stdout, 4))
                    resp_raw = _read_exact(proc.stdout, resp_len)
                    return json.loads(resp_raw.decode("utf-8"))
                except (EOFError, BrokenPipeError, OSError):
                    self.close()
                    if attempt == 1:
                        raise
        raise RuntimeError("unreachable")

    def predict(
        self,
        target_len: int,
        bytecode: bytes,
        prior_channels: Sequence[bytes],
        vm_version: int,
    ) -> bytes:
        parts = [
            struct.pack("<BBII", 2, vm_version, target_len, len(bytecode)),
            bytecode,
            struct.pack("<B", len(prior_channels)),
        ]
        for pb in prior_channels:
            parts.append(struct.pack("<I", len(pb)))
            parts.append(pb)
        req = b"".join(parts)

        with self._lock:
            for attempt in range(2):
                proc = self._ensure_started()
                assert proc.stdin is not None and proc.stdout is not None
                try:
                    proc.stdin.write(req)
                    proc.stdin.flush()
                    (ok_flag, resp_len) = struct.unpack("<BI", _read_exact(proc.stdout, 5))
                    payload = _read_exact(proc.stdout, resp_len)
                    if ok_flag == 1:
                        return payload
                    raise RuntimeError(f"KolVM predict failed: {payload.decode('utf-8', errors='replace')}")
                except (EOFError, BrokenPipeError, OSError):
                    self.close()
                    if attempt == 1:
                        raise
        raise RuntimeError("unreachable")


    def eval_channel_v3(
        self,
        ch_bytes: bytes,
        elem_width: int,
        bytecode: bytes,
        prior_channels: Sequence[bytes],
        allow_v2: bool,
        allow_zstd: bool,
        compute_tier: int = 0,
        scratch_words: int = 4096,
        latent_bytes: bytes = b"",
    ) -> dict:
        flags = (1 if allow_v2 else 0) | (2 if allow_zstd else 0) | 4
        parts = [
            struct.pack("<BBBBII", 5, elem_width, flags, compute_tier, scratch_words, len(ch_bytes)),
            ch_bytes,
            struct.pack("<I", len(bytecode)),
            bytecode,
            struct.pack("<I", len(latent_bytes)),
            latent_bytes,
            struct.pack("<B", len(prior_channels)),
        ]
        for pb in prior_channels:
            parts.append(struct.pack("<I", len(pb)))
            parts.append(pb)
        req = b"".join(parts)

        with self._lock:
            for attempt in range(2):
                proc = self._ensure_started()
                assert proc.stdin is not None and proc.stdout is not None
                try:
                    proc.stdin.write(req)
                    proc.stdin.flush()
                    (resp_len,) = struct.unpack("<I", _read_exact(proc.stdout, 4))
                    resp_raw = _read_exact(proc.stdout, resp_len)
                    return json.loads(resp_raw.decode("utf-8"))
                except (EOFError, BrokenPipeError, OSError):
                    self.close()
                    if attempt == 1:
                        raise
        raise RuntimeError("unreachable")

    def lift_table(
        self,
        num_channels: int,
        raw_input: bytes,
        schema_template: bytes,
    ) -> tuple[bytes, list[bytes]]:
        req = b"".join(
            [
                struct.pack("<BBI", 3, num_channels, len(raw_input)),
                raw_input,
                struct.pack("<I", len(schema_template)),
                schema_template,
            ]
        )
        with self._lock:
            for attempt in range(2):
                proc = self._ensure_started()
                assert proc.stdin is not None and proc.stdout is not None
                try:
                    proc.stdin.write(req)
                    proc.stdin.flush()
                    (ok_flag,) = struct.unpack("<B", _read_exact(proc.stdout, 1))
                    if ok_flag == 1:
                        (sc_len,) = struct.unpack("<I", _read_exact(proc.stdout, 4))
                        final_schema = _read_exact(proc.stdout, sc_len)
                        (n_ch,) = struct.unpack("<B", _read_exact(proc.stdout, 1))
                        chs: list[bytes] = []
                        for _ in range(n_ch):
                            (cl,) = struct.unpack("<I", _read_exact(proc.stdout, 4))
                            chs.append(_read_exact(proc.stdout, cl))
                        return final_schema, chs
                    (err_len,) = struct.unpack("<I", _read_exact(proc.stdout, 4))
                    err = _read_exact(proc.stdout, err_len).decode("utf-8", errors="replace")
                    raise ValueError(f"Rust lift_table rejected: {err}")
                except (EOFError, BrokenPipeError, OSError):
                    self.close()
                    if attempt == 1:
                        raise
        raise RuntimeError("unreachable")

    def lift_framed(
        self,
        num_channels: int,
        raw_input: bytes,
        schema_bytes: bytes,
    ) -> list[bytes]:
        req = b"".join(
            [
                struct.pack("<BBI", 4, num_channels, len(raw_input)),
                raw_input,
                struct.pack("<I", len(schema_bytes)),
                schema_bytes,
            ]
        )
        with self._lock:
            for attempt in range(2):
                proc = self._ensure_started()
                assert proc.stdin is not None and proc.stdout is not None
                try:
                    proc.stdin.write(req)
                    proc.stdin.flush()
                    (ok_flag,) = struct.unpack("<B", _read_exact(proc.stdout, 1))
                    if ok_flag == 1:
                        (n_ch,) = struct.unpack("<B", _read_exact(proc.stdout, 1))
                        chs: list[bytes] = []
                        for _ in range(n_ch):
                            (cl,) = struct.unpack("<I", _read_exact(proc.stdout, 4))
                            chs.append(_read_exact(proc.stdout, cl))
                        return chs
                    (err_len,) = struct.unpack("<I", _read_exact(proc.stdout, 4))
                    err = _read_exact(proc.stdout, err_len).decode("utf-8", errors="replace")
                    raise ValueError(f"Rust lift_framed rejected: {err}")
                except (EOFError, BrokenPipeError, OSError):
                    self.close()
                    if attempt == 1:
                        raise
        raise RuntimeError("unreachable")


_WORKER = _KolWorker()
atexit.register(_WORKER.close)


def shutdown_worker() -> None:
    _WORKER.close()


def eval_channel_bytes(
    ch_bytes: bytes,
    elem_width: int,
    bytecode: bytes,
    prior_channels: Sequence[bytes] = (),
    allow_v2: bool = True,
    allow_zstd: bool = True,
    compute_tier: int = 0,
    scratch_words: int = 4096,
    latent_bytes: bytes = b"",
) -> dict:
    """Run Rust `KolVM` / `KolVM-CL` + multi-codec residual MDL scorer via persistent worker pipe."""
    if compute_tier > 0 or scratch_words > 4096 or latent_bytes:
        return _WORKER.eval_channel_v3(
            ch_bytes,
            elem_width,
            bytecode,
            prior_channels,
            allow_v2,
            allow_zstd,
            compute_tier=compute_tier,
            scratch_words=scratch_words,
            latent_bytes=latent_bytes,
        )
    return _WORKER.eval_channel(ch_bytes, elem_width, bytecode, prior_channels, allow_v2, allow_zstd)


def predict_channel_bytes(
    target_len: int,
    bytecode: bytes,
    prior_channels: Sequence[bytes] = (),
    vm_version: int = 2,
) -> bytes:
    """Run Rust `KolVM` via persistent worker pipe to get bit-exact prediction bytes."""
    return _WORKER.predict(target_len, bytecode, prior_channels, vm_version)


def lift_table_via_worker(
    num_channels: int,
    raw_input: bytes,
    schema_template: bytes,
) -> tuple[bytes, list[bytes]]:
    """Run Rust's bit-exact `lift_general_table` via worker pipe."""
    return _WORKER.lift_table(num_channels, raw_input, schema_template)


def lift_framed_via_worker(
    num_channels: int,
    raw_input: bytes,
    schema_bytes: bytes,
) -> list[bytes]:
    """Run Rust's bit-exact `lift_framed_binary` via worker pipe."""
    return _WORKER.lift_framed(num_channels, raw_input, schema_bytes)


def pack_file(
    in_path: Path,
    out_kol_path: Path,
    lift_mode: str,
    channel_specs: Sequence[tuple[int, bytes]],
    version: int = 3,
    allow_zstd: bool = True,
    extra_plan_lines: Sequence[str] = (),
    schema_bytes: Optional[bytes] = None,
    max_output_bytes: Optional[int] = None,
    compute_tier: int = 0,
    scratch_words: int = 4096,
    latent_blobs: Optional[Sequence[Optional[bytes]]] = None,
) -> dict:
    """Invoke Rust `kol-cli pack`, which encodes, verifies SHA-256 round-trip, and times decode."""
    cli = find_kol_cli()
    with tempfile.TemporaryDirectory(prefix="kol_pack_") as tmp:
        tmp_p = Path(tmp)
        lines = [
            f"version={version}",
            f"zstd={1 if allow_zstd else 0}",
            f"lift={lift_mode}",
        ]
        if compute_tier > 0:
            lines.append(f"tier={compute_tier}")
            lines.append(f"scratch_words={scratch_words}")
        if schema_bytes is not None:
            sf = tmp_p / "schema.bin"
            sf.write_bytes(schema_bytes)
            lines.append(f"schema_file={sf}")
        lines.extend(extra_plan_lines)
        for idx, (width, code) in enumerate(channel_specs):
            line = f"ch {width} {code.hex()}"
            if latent_blobs is not None and idx < len(latent_blobs) and latent_blobs[idx]:
                lf = tmp_p / f"latent_{idx}.bin"
                lf.write_bytes(latent_blobs[idx])  # type: ignore[arg-type]
                line += f" latent_file={lf}"
            lines.append(line)
        plan_text = "\n".join(lines) + "\n"
        plan_file = tmp_p / "plan.kplan"
        plan_file.write_text(plan_text, encoding="utf-8")
        cmd = [str(cli), "pack"]
        if version == 1:
            cmd.append("--v1")
        if not allow_zstd:
            cmd.append("--no-zstd")
        if max_output_bytes is not None:
            cmd.extend(["--max-output", str(max_output_bytes)])
        cmd.extend([str(in_path), str(out_kol_path), str(plan_file)])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(proc.stdout.strip())


def pack_bbans(
    in_path: Path,
    out_kol_path: Path,
    elem_width: int,
    num_params: int,
    block_elems: int,
    prior_scale: int,
    post_scale: int,
    pred_prog: bytes,
    post_prog: bytes,
    scale_shift: int = 0,
    compute_tier: int = 0,
    scratch_words: int = 4096,
    disable_bitback: bool = False,
) -> dict:
    """Invoke Rust `kol-cli pack-bbans` to encode & SHA-256 verify a `0x0D CL_BB_ANS` Archive v5."""
    cli = find_kol_cli()
    with tempfile.TemporaryDirectory(prefix="kol_bbans_") as tmp:
        tmp_p = Path(tmp)
        pred_f = tmp_p / "pred.bin"
        post_f = tmp_p / "post.bin"
        pred_f.write_bytes(pred_prog)
        post_f.write_bytes(post_prog)
        cmd = [
            str(cli),
            "--tier",
            str(compute_tier),
            "--scratch",
            str(scratch_words),
        ]
        if disable_bitback:
            cmd.append("--no-bitback")
        cmd.extend([
            "pack-bbans",
            str(in_path),
            str(out_kol_path),
            str(elem_width),
            str(num_params),
            str(block_elems),
            str(prior_scale),
            str(post_scale),
            str(scale_shift),
            f"@{pred_f}",
            f"@{post_f}",
        ])
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(proc.stdout.strip())


def pack_conditional_delta(
    target_y_path: Path,
    base_x_path: Path,
    out_kol_path: Path,
    lift_mode: str,
    channel_specs: Sequence[tuple[int, bytes]],
    base_widths: Optional[Sequence[int]] = None,
    allow_zstd: bool = False,
    schema_bytes: Optional[bytes] = None,
    compute_tier: int = 0,
    scratch_words: int = 4096,
    latent_blobs: Optional[Sequence[Optional[bytes]]] = None,
) -> dict:
    """Invoke Rust `kol-cli pack` with `base_file=` to encode & SHA-256 verify `MODE_CONDITIONAL_DELTA` `K(y|x)`."""
    extra = [f"base_file={base_x_path}"]
    if base_widths is not None:
        extra.append("base_widths=" + ",".join(str(w) for w in base_widths))
    return pack_file(
        in_path=target_y_path,
        out_kol_path=out_kol_path,
        lift_mode=lift_mode,
        channel_specs=channel_specs,
        version=5,
        allow_zstd=allow_zstd,
        extra_plan_lines=extra,
        schema_bytes=schema_bytes,
        compute_tier=compute_tier,
        scratch_words=scratch_words,
        latent_blobs=latent_blobs,
    )


def decompress_file(
    kol_path: Path,
    out_path: Path,
    base_path: Optional[Path] = None,
    max_output_bytes: Optional[int] = None,
) -> str:
    """Invoke Rust `kol-cli decompress` (supporting `--base` for Conditional Delta `K(y|x)`)."""
    cli = find_kol_cli()
    cmd = [str(cli)]
    if base_path is not None:
        cmd.extend(["--base", str(base_path)])
    if max_output_bytes is not None:
        cmd.extend(["--max-output", str(max_output_bytes)])
    cmd.extend(["decompress", str(kol_path), str(out_path)])
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return proc.stdout.strip()


def pushdown_query(
    kol_path: Path,
    channel: int = 0,
    k_sigma: float = 5.0,
    max_anomalies: int = 64,
) -> dict:
    """Run zero-decompression analytical pushdown query (`SUM`/`AVG`/`MIN`/`MAX` + residual anomalies)."""
    cli = find_kol_cli()
    cmd = [
        str(cli),
        "query",
        str(kol_path),
        str(channel),
        str(int(round(k_sigma * 1000))),
        str(max_anomalies),
    ]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    return json.loads(proc.stdout.strip())


def pushdown_point(kol_path: Path, channel: int, index: int) -> dict:
    """Run `O(1)` checkpointed point lookup (`SELECT ch[index]`)."""
    cli = find_kol_cli()
    proc = subprocess.run(
        [str(cli), "point", str(kol_path), str(channel), str(index)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def decode_progressive(kol_path: Path, residual_pct: int, out_path: Path) -> dict:
    """Run Kolmogorov Progressive Decoding (`0` = program-only structural preview, `100` = SHA-256 exact)."""
    cli = find_kol_cli()
    proc = subprocess.run(
        [str(cli), "progressive", str(kol_path), str(residual_pct), str(out_path)],
        capture_output=True,
        text=True,
        check=True,
    )
    return json.loads(proc.stdout.strip())


def kol_cli_binary_size() -> int:
    return os.path.getsize(find_kol_cli())
