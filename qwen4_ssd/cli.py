"""Command-line entrypoint skeleton for ``qwen4-ssd``."""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence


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
    subparsers.add_parser(
        "bench-ssd",
        help="Run the zero-download O_DIRECT NVMe SSD probe.",
        description="Measure random expert-sized O_DIRECT NVMe throughput and predict tok/s.",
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
    print(f"qwen4-ssd subcommand {args.command!r} is not implemented yet.", file=sys.stderr)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
