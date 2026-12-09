"""Subprocess bridge to the compiled zero-AI Rust `kol-cli` binary."""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path
from typing import Sequence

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


def eval_channel_bytes(
    ch_bytes: bytes,
    elem_width: int,
    bytecode: bytes,
    prior_channels: Sequence[bytes] = (),
) -> dict:
    """Run Rust `kol-cli eval-channel` to get exact KolVM + multi-codec MDL score."""
    cli = find_kol_cli()
    with tempfile.TemporaryDirectory(prefix="kol_eval_") as tmp:
        tmp_path = Path(tmp)
        ch_file = tmp_path / "ch.bin"
        ch_file.write_bytes(ch_bytes)
        prior_files: list[str] = []
        for idx, pb in enumerate(prior_channels):
            pf = tmp_path / f"prior_{idx}.bin"
            pf.write_bytes(pb)
            prior_files.append(str(pf))

        cmd = [str(cli), "eval-channel", str(ch_file), str(elem_width), bytecode.hex(), *prior_files]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(proc.stdout.strip())


def predict_channel_bytes(
    target_len: int,
    bytecode: bytes,
    prior_channels: Sequence[bytes] = (),
) -> bytes:
    """Run Rust `kol-cli predict` to get bit-exact KolVM prediction bytes (for Residual Boosting)."""
    cli = find_kol_cli()
    with tempfile.TemporaryDirectory(prefix="kol_pred_") as tmp:
        tmp_path = Path(tmp)
        out_file = tmp_path / "pred.bin"
        prior_files: list[str] = []
        for idx, pb in enumerate(prior_channels):
            pf = tmp_path / f"prior_{idx}.bin"
            pf.write_bytes(pb)
            prior_files.append(str(pf))

        cmd = [str(cli), "predict", str(target_len), bytecode.hex(), str(out_file), *prior_files]
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        return out_file.read_bytes()


def pack_file(
    in_path: Path,
    out_kol_path: Path,
    lift_mode: str,
    channel_specs: Sequence[tuple[int, bytes]],
) -> dict:
    """Invoke Rust `kol-cli pack`, which encodes, verifies SHA-256 round-trip, and times decode."""
    cli = find_kol_cli()
    lines = [f"lift={lift_mode}"]
    for width, code in channel_specs:
        lines.append(f"ch {width} {code.hex()}")
    plan_text = "\n".join(lines) + "\n"

    with tempfile.TemporaryDirectory(prefix="kol_pack_") as tmp:
        plan_file = Path(tmp) / "plan.kplan"
        plan_file.write_text(plan_text, encoding="utf-8")
        cmd = [str(cli), "pack", str(in_path), str(out_kol_path), str(plan_file)]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        return json.loads(proc.stdout.strip())


def kol_cli_binary_size() -> int:
    return os.path.getsize(find_kol_cli())
