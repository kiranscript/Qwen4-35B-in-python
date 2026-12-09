"""``python -m bench``: the full Parity-gated report (Tier 2/Tier 3 gates, then timed cells and baselines)."""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import TextIO

from bench.benchmark import ParityGateError, format_benchmark_report, run_benchmark


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench",
        description="Run Tier 2/Tier 3 Parity checks and cold/warm tg128 and pp512 benchmarks.",
    )
    parser.add_argument(
        "-m",
        "--model",
        type=Path,
        default=None,
        help="Path to a GGUF file or directory (default: download/use Pinned GGUF).",
    )
    parser.add_argument(
        "--parity-only",
        action="store_true",
        help="Run Tier 2 and Tier 3 Parity gates only and skip timed benchmarks.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output instead of a human-readable summary.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to persist Parity and benchmark JSON reports.",
    )
    parser.add_argument("-r", "--reps", type=int, default=3, help="Repetitions for timed benchmark cells (default: 3).")
    parser.add_argument(
        "--max-context",
        type=int,
        default=4608,
        help="Maximum context length for KV cache and depth tests (default: 4608).",
    )
    parser.add_argument(
        "--tier3-depth",
        type=int,
        default=2048,
        help="Prompt depth for Tier 3 multi-chunk Conveyor prefill Parity (default: 2048).",
    )
    parser.add_argument("--vram-cache-mb", type=float, default=None, help="Explicit VRAM bank size in MiB.")
    parser.add_argument("--ram-cache-mb", type=float, default=None, help="Explicit pinned RAM tier size in MiB.")
    parser.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=None,
        help="Path to local CUDA llama.cpp checkout (default: ~/opt/llama.cpp).",
    )
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 check for unpinned local GGUFs.")
    parser.add_argument("--sha256", type=str, default=None, help="Expected SHA-256 hex digest for local GGUF.")
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target compute device (default: cuda if available else cpu).",
    )
    parser.add_argument(
        "--no-baselines",
        action="store_true",
        help="Skip llama-bench and magnitude baseline comparisons.",
    )
    return parser


def _validate_args(args: argparse.Namespace) -> str | None:
    if args.reps < 1:
        return f"--reps must be >= 1, got {args.reps}."
    if args.tier3_depth < 1:
        return f"--tier3-depth must be >= 1, got {args.tier3_depth}."
    if args.max_context <= 0:
        return f"--max-context must be positive, got {args.max_context}."
    if args.vram_cache_mb is not None and (not math.isfinite(args.vram_cache_mb) or args.vram_cache_mb < 0.0):
        return f"--vram-cache-mb must be finite and >= 0, got {args.vram_cache_mb}."
    if args.ram_cache_mb is not None and (not math.isfinite(args.ram_cache_mb) or args.ram_cache_mb < 0.0):
        return f"--ram-cache-mb must be finite and >= 0, got {args.ram_cache_mb}."
    return None


def main(argv: Sequence[str] | None = None, *, stdout: TextIO | None = None, stderr: TextIO | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = sys.stdout if stdout is None else stdout
    err = sys.stderr if stderr is None else stderr
    if (err_msg := _validate_args(args)) is not None:
        err.write(f"bench error: {err_msg}\n")
        err.flush()
        return 2

    try:
        report = run_benchmark(
            model=args.model,
            parity_only=args.parity_only,
            out_dir=args.out_dir,
            reps=args.reps,
            max_context=args.max_context,
            tier3_depth=args.tier3_depth,
            vram_cache_mb=args.vram_cache_mb,
            ram_cache_mb=args.ram_cache_mb,
            llama_cpp_dir=args.llama_cpp_dir,
            no_verify=args.no_verify,
            sha256=args.sha256,
            device=args.device,
            run_baselines=not args.no_baselines,
        )
    except (ParityGateError, OSError, RuntimeError, ValueError) as exc:
        err.write(f"bench error: {exc}\n")
        err.flush()
        return 1
    except KeyboardInterrupt:
        err.write("bench interrupted.\n")
        err.flush()
        return 130

    if args.json:
        out.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        out.write(format_benchmark_report(report) + "\n")
    out.flush()
    return 0
