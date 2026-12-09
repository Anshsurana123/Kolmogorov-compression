"""Reproducible, SHA-256 round-trip verified baseline compressors."""

from __future__ import annotations

import bz2
import gzip
import hashlib
import lzma
import time
from dataclasses import dataclass

import brotli
import zstandard as zstd


@dataclass
class BaselineResult:
    name: str
    raw_bytes: int
    compressed_bytes: int
    ratio: float
    compress_ms: float
    decompress_ms: float
    decompress_mb_s: float
    sha256_verified: bool

    def to_dict(self) -> dict:
        return {
            "name": self.name,
            "raw_bytes": self.raw_bytes,
            "compressed_bytes": self.compressed_bytes,
            "ratio": round(self.ratio, 4),
            "compress_ms": round(self.compress_ms, 3),
            "decompress_ms": round(self.decompress_ms, 4),
            "decompress_mb_s": round(self.decompress_mb_s, 2),
            "sha256_verified": self.sha256_verified,
        }


def _bench_pair(name: str, data: bytes, comp_fn, decomp_fn, dec_iters: int = 10) -> BaselineResult:
    expected_sha = hashlib.sha256(data).digest()
    t0 = time.perf_counter()
    comp = comp_fn(data)
    comp_ms = (time.perf_counter() - t0) * 1000.0

    # Verify bit-exact round-trip once before timing
    restored = decomp_fn(comp)
    ok = hashlib.sha256(restored).digest() == expected_sha and restored == data
    if not ok:
        raise RuntimeError(f"Baseline {name} failed bit-exact SHA-256 verification!")

    t1 = time.perf_counter()
    for _ in range(dec_iters):
        _ = decomp_fn(comp)
    dec_s = (time.perf_counter() - t1) / dec_iters
    dec_ms = dec_s * 1000.0
    dec_mb_s = (len(data) / (1024.0 * 1024.0)) / max(dec_s, 1e-9)

    return BaselineResult(
        name=name,
        raw_bytes=len(data),
        compressed_bytes=len(comp),
        ratio=len(data) / max(len(comp), 1),
        compress_ms=comp_ms,
        decompress_ms=dec_ms,
        decompress_mb_s=dec_mb_s,
        sha256_verified=ok,
    )


def run_all_baselines(data: bytes) -> dict[str, BaselineResult]:
    zstd_c = zstd.ZstdCompressor(level=19)
    zstd_d = zstd.ZstdDecompressor()

    results = [
        _bench_pair("gzip-9", data, lambda b: gzip.compress(b, compresslevel=9), gzip.decompress),
        _bench_pair("bzip2-9", data, lambda b: bz2.compress(b, compresslevel=9), bz2.decompress),
        _bench_pair("xz-9", data, lambda b: lzma.compress(b, preset=9), lzma.decompress),
        _bench_pair(
            "brotli-11",
            data,
            lambda b: brotli.compress(b, quality=11),
            brotli.decompress,
            dec_iters=10,
        ),
        _bench_pair(
            "zstd-19",
            data,
            lambda b: zstd_c.compress(b),
            lambda b: zstd_d.decompress(b),
            dec_iters=20,
        ),
    ]
    return {r.name: r for r in results}
