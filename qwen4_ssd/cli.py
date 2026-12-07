"""Command-line interface and ``bench-ssd`` SSD probe for ``qwen4-ssd``."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Sequence
from pathlib import Path
from typing import IO, Any

import numpy as np

from .io import AlignedBuffer, BlockReader, open_block_reader

_EXPERT_SLICE_BYTES = 576 * 1024
_EXPERT_BURST_SLICES = 12  # 4 experts x 3 slices (gate/up/down)
_PLE_SLICE_BYTES = 4096
_PLE_BURST_SLICES = 16  # 16 sparse rows per token (bigrams + trigrams)
_AVG_EXPERT_BYTES = (5 * 1_835_008 + 35 * 1_769_472) / 40.0  # 5 Q4_1 + 35 Q4_0 layers


def _default_probe_dir() -> Path:
    return Path(os.environ.get("QWEN4_SSD_CACHE_DIR") or (Path.home() / ".cache" / "qwen4_ssd"))


def _fill_probe_file(probe: IO[bytes], size_mb: int, seed: int) -> int:
    total_bytes = size_mb * 1024 * 1024
    rng = random.Random(seed)
    chunk_size = 1024 * 1024
    for offset in range(0, total_bytes, chunk_size):
        probe.write(rng.randbytes(min(total_bytes - offset, chunk_size)))
    probe.flush()
    os.fsync(probe.fileno())
    os.posix_fadvise(probe.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    return total_bytes


def _measure_phase(
    reader: BlockReader,
    *,
    file_bytes: int,
    slice_bytes: int,
    burst_slices: int,
    duration_s: float,
    rng: random.Random,
) -> dict[str, Any]:
    # The GGUF aligns tensors to 32 bytes, so most requests straddle a page boundary.
    max_slot = (file_bytes - slice_bytes) // 32
    buffers = [AlignedBuffer(slice_bytes, pin_memory=False) for _ in range(burst_slices)]
    latencies_ms: list[float] = []
    bytes_read = 0
    try:
        reader.read_batch([(32, slice_bytes, buf) for buf in buffers])
        t_phase_start = time.perf_counter()
        while True:
            reqs = [(rng.randint(0, max_slot) * 32, slice_bytes, buf) for buf in buffers]
            t0 = time.perf_counter()
            reader.read_batch(reqs)
            t1 = time.perf_counter()
            latencies_ms.append((t1 - t0) * 1000.0)
            bytes_read += burst_slices * slice_bytes
            if (t1 - t_phase_start) >= duration_s:
                break
        elapsed_s = max(time.perf_counter() - t_phase_start, 1e-9)
    finally:
        for buf in buffers:
            buf.close()

    lat_arr = np.asarray(latencies_ms, dtype=np.float64)
    return {
        "gb_s": round((bytes_read / 1e9) / elapsed_s, 4),
        "mean_ms": round(float(lat_arr.mean()), 4),
        "p50_ms": round(float(np.percentile(lat_arr, 50)), 4),
        "p99_ms": round(float(np.percentile(lat_arr, 99)), 4),
        "bursts": len(latencies_ms),
        "bytes_read": bytes_read,
    }


def _benchmark_backend(
    reader: BlockReader,
    *,
    file_bytes: int,
    duration_s: float,
    seed: int,
) -> dict[str, dict[str, Any]]:
    rng = random.Random(seed)
    return {
        "expert_3x576k": _measure_phase(
            reader,
            file_bytes=file_bytes,
            slice_bytes=_EXPERT_SLICE_BYTES,
            burst_slices=_EXPERT_BURST_SLICES,
            duration_s=duration_s,
            rng=rng,
        ),
        "ple_16x4k": _measure_phase(
            reader,
            file_bytes=file_bytes,
            slice_bytes=_PLE_SLICE_BYTES,
            burst_slices=_PLE_BURST_SLICES,
            duration_s=duration_s,
            rng=rng,
        ),
    }


def predict_qwen4_q4_0_tok_s(expert_gb_s: float, ple_mean_ms: float) -> dict[str, Any]:
    """Predict Qwen4-35B-A3B Q4_0 decode and Conveyor prefill tok/s from NVMe probe metrics."""
    bw_bps = max(expert_gb_s, 1e-6) * 1e9
    ple_s = max(ple_mean_ms, 0.0) / 1000.0
    gpu_decode_floor_s = 0.020
    gpu_pp512_floor_s = 0.500

    cold_bytes = 320.0 * _AVG_EXPERT_BYTES  # 40 layers x 8 experts/token
    warm_bytes = 128.0 * _AVG_EXPERT_BYTES  # 60% VRAM bank + RAM tier hit rate (40% SSD miss)
    pp512_bytes = 10_240.0 * _AVG_EXPERT_BYTES  # 40 layers x 256 experts streamed once/chunk

    decode_cold_tok_s = 1.0 / (cold_bytes / bw_bps + ple_s + gpu_decode_floor_s)
    decode_warm_tok_s = 1.0 / (warm_bytes / bw_bps + ple_s + gpu_decode_floor_s)
    prefill_pp512_tok_s = 512.0 / (pp512_bytes / bw_bps + 512.0 * ple_s + gpu_pp512_floor_s)
    return {
        "decode_cold_tok_s": round(decode_cold_tok_s, 2),
        "decode_warm_tok_s": round(decode_warm_tok_s, 2),
        "prefill_pp512_tok_s": round(prefill_pp512_tok_s, 2),
        "assumptions": {
            "avg_expert_bytes": int(_AVG_EXPERT_BYTES),
            "decode_cold_miss_experts_per_tok": 320,
            "decode_warm_hit_rate": 0.60,
            "gpu_decode_floor_ms": 20.0,
            "gpu_pp512_floor_ms": 500.0,
        },
    }


def run_bench_ssd(
    *,
    probe_dir: Path | None = None,
    size_mb: int = 256,
    duration_s: float = 1.5,
    seed: int = 42,
) -> dict[str, Any]:
    """Run the zero-download O_DIRECT NVMe SSD probe and return structured metrics."""
    if size_mb < 4:
        raise ValueError(f"--size-mb must be >= 4, got {size_mb}.")
    if not math.isfinite(duration_s) or duration_s <= 0.0:
        raise ValueError(f"--duration must be finite and > 0, got {duration_s}.")

    target_dir = (probe_dir or _default_probe_dir()).expanduser()
    target_dir.mkdir(parents=True, exist_ok=True)

    # SIGINT already raises KeyboardInterrupt. Give SIGTERM the same file cleanup.
    def interrupt(_signum: int, _frame: Any) -> None:
        raise KeyboardInterrupt

    main_thread = threading.current_thread() is threading.main_thread()
    old_sigterm = signal.signal(signal.SIGTERM, interrupt) if main_thread else None
    backends: dict[str, dict[str, dict[str, Any]]] = {}
    try:
        with tempfile.NamedTemporaryFile(dir=target_dir, prefix="qwen4_ssd_probe_", suffix=".bin") as probe:
            file_bytes = _fill_probe_file(probe.file, size_mb, seed)
            for prefer_ring in (True, False):
                with open_block_reader(probe.name, use_io_uring=prefer_ring) as reader:
                    backends[reader.backend_name] = _benchmark_backend(
                        reader, file_bytes=file_bytes, duration_s=duration_s, seed=seed + 1
                    )
                    if reader.backend_name == "pread":
                        break
    finally:
        if main_thread:
            signal.signal(signal.SIGTERM, old_sigterm)

    pred_backend = "io_uring" if "io_uring" in backends else "pread"
    pred_metrics = backends[pred_backend]
    prediction = predict_qwen4_q4_0_tok_s(
        float(pred_metrics["expert_3x576k"]["gb_s"]),
        float(pred_metrics["ple_16x4k"]["mean_ms"]),
    )
    prediction["backend"] = pred_backend

    return {
        "probe_dir": str(target_dir),
        "size_mb": size_mb,
        "duration_s": duration_s,
        "io_uring_available": "io_uring" in backends,
        "backends": backends,
        "predicted_qwen4_35b_q4_0": prediction,
    }


def _format_bench_table(report: dict[str, Any]) -> str:
    lines = [
        (
            f"SSD probe ({report['probe_dir']}, {report['size_mb']} MiB, "
            f"{report['duration_s']:.2f}s/phase, O_DIRECT QD<=8)"
        ),
        f"{'Backend':<10} {'Workload':<22} {'GB/s':>8} {'Mean(ms)':>10} {'p50(ms)':>9} {'p99(ms)':>9} {'Bursts':>8}",
        "-" * 78,
    ]
    backends: dict[str, dict[str, dict[str, Any]]] = report["backends"]
    for backend in ("io_uring", "pread"):
        if backend not in backends:
            lines.append(f"{backend:<10} {'(unavailable)':<22}")
            continue
        for key, label in (("expert_3x576k", "3x576 KiB expert x4"), ("ple_16x4k", "16x4 KiB PLE sparse")):
            m = backends[backend][key]
            lines.append(
                f"{backend:<10} {label:<22} {m['gb_s']:>8.3f} {m['mean_ms']:>10.3f} "
                f"{m['p50_ms']:>9.3f} {m['p99_ms']:>9.3f} {m['bursts']:>8d}"
            )
    pred = report["predicted_qwen4_35b_q4_0"]
    lines.extend(
        [
            "-" * 78,
            f"Predicted Qwen4-35B-A3B Q4_0 ({pred['backend']}):",
            f"  Decode cold (0% cache):      {pred['decode_cold_tok_s']:.2f} tok/s",
            f"  Decode warm (60% hit rate):  {pred['decode_warm_tok_s']:.2f} tok/s",
            f"  Prefill (pp512 Conveyor):    {pred['prefill_pp512_tok_s']:.2f} tok/s",
            "  Assumptions: 320 experts/tok cold, 128 warm (60% hit), 20ms decode / 500ms pp512 GPU floor.",
        ]
    )
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser for ``qwen4-ssd``."""
    parser = argparse.ArgumentParser(
        prog="qwen4-ssd",
        description="NVMe SSD-streamed Qwen4-35B-A3B inference engine in 4 GiB VRAM + 6 GiB RAM.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser(
        "generate",
        help="Run text generation from the Pinned GGUF or interactive chat.",
        description="Run Qwen4-35B-A3B text generation from a Pinned GGUF.",
    )
    bench_ssd = subparsers.add_parser(
        "bench-ssd",
        help="Run the zero-download O_DIRECT NVMe SSD probe.",
        description="Measure random expert-sized O_DIRECT NVMe throughput and predict tok/s.",
    )
    bench_ssd.add_argument(
        "--dir",
        type=Path,
        default=None,
        help="Directory for temporary probe file (default: ~/.cache/qwen4_ssd).",
    )
    bench_ssd.add_argument(
        "--size-mb",
        type=int,
        default=256,
        help="Temporary probe file size in MiB (>= 4, default: 256).",
    )
    bench_ssd.add_argument(
        "--duration",
        type=float,
        default=1.5,
        help="Benchmark duration in seconds per phase (> 0, default: 1.5).",
    )
    bench_ssd.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output instead of a human-readable table.",
    )
    bench_ssd.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for probe offsets and file payload (default: 42).",
    )

    subparsers.add_parser(
        "benchmark",
        help="Run Parity-gated cold/warm benchmarks against local llama.cpp baselines.",
        description="Run Tier 2/Tier 3 Parity checks and cold/warm tg128 and pp512 benchmarks.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """CLI entrypoint for ``qwen4-ssd``."""
    args = build_parser().parse_args(argv)
    if args.command == "bench-ssd":
        try:
            report = run_bench_ssd(
                probe_dir=args.dir,
                size_mb=args.size_mb,
                duration_s=args.duration,
                seed=args.seed,
            )
        except ValueError as exc:
            print(f"qwen4-ssd bench-ssd error: {exc}", file=sys.stderr)
            return 2
        except OSError as exc:
            print(f"qwen4-ssd bench-ssd error: {exc}", file=sys.stderr)
            return 1
        except KeyboardInterrupt:
            print("qwen4-ssd bench-ssd interrupted; temporary probe file removed.", file=sys.stderr)
            return 130
        if args.json:
            print(json.dumps(report, indent=2))
        else:
            print(_format_bench_table(report))
        return 0

    print(f"qwen4-ssd subcommand {args.command!r} is not implemented yet.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
