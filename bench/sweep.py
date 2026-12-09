"""Sweep of the cache settings (#25): Headline benchmark runs for a list of (decay half-life, prefetch k) pairs."""

from __future__ import annotations

import argparse
import functools
import sys
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from bench.headline import (
    GPU_LOCK_PATH,
    MAX_CONTEXT,
    N_TOKENS,
    WORKER_RESULT_NAME,
    Runner,
    _run_subprocess,
    _worker_argv,
    build_report,
    check_power,
    run_worker_locked,
    write_report,
)
from bench.headline import (
    build_parser as build_headline_parser,
)

Setting = tuple[float, int]

# One setting at a time around the engine defaults (half-life 8 tokens, k 5): four half-lives at k 5, then three k's.
DEFAULT_SETTINGS: tuple[Setting, ...] = (
    (8.0, 5),
    (4.0, 5),
    (16.0, 5),
    (32.0, 5),
    (8.0, 3),
    (8.0, 4),
    (8.0, 6),
)
GIB = 1024**3


def parse_setting(text: str) -> Setting:
    """Parse ``HALF_LIFE:K`` (tokens, then a count of experts), e.g. ``8:5``."""
    parts = text.split(":")
    if len(parts) != 2:
        raise ValueError(f"expected HALF_LIFE:K, got {text!r}")
    half_life = float(parts[0])
    k = int(parts[1])
    if not half_life > 0.0 or half_life == float("inf"):
        raise ValueError(f"half-life must be positive and finite, got {parts[0]!r}")
    if k < 0:
        raise ValueError(f"k must be a non-negative integer, got {parts[1]!r}")
    return half_life, k


def _setting_arg(text: str) -> Setting:
    try:
        return parse_setting(text)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from None


@dataclass
class _Row:
    half_life: float
    k: int
    report: dict[str, Any] | None
    exit_code: int = 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench.sweep",
        description="Run the Headline benchmark once per (decay half-life, prefetch k) setting, serially, each in a "
        "4.25 GiB swapless cgroup behind the GPU lock. Do not wrap it in flock: every run takes the lock itself.",
    )
    parser.add_argument(
        "--setting", action="append", type=_setting_arg, metavar="HALF_LIFE:K", dest="settings",
        help="A setting to run, e.g. 8:5 (repeatable; default: a one-at-a-time sweep around the engine defaults).",
    )  # fmt: skip
    parser.add_argument(
        "--out-dir", type=Path, default=Path("bench/reports/sweep"), help="One JSON per setting + summary.md."
    )
    parser.add_argument("-m", "--model", type=Path, default=None, help="GGUF file (default: the Pinned GGUF).")
    parser.add_argument("--lock-timeout", type=float, default=3600.0, help="Seconds to wait for the GPU lock per run.")
    parser.add_argument("--tokens", type=int, default=N_TOKENS, help=f"Tokens per prompt (default: {N_TOKENS}).")
    parser.add_argument("--max-context", type=int, default=MAX_CONTEXT, help=f"Default: {MAX_CONTEXT}.")
    parser.add_argument("--device", default=None, help="Compute device (default: cuda if available).")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 check for an unpinned local GGUF.")
    parser.add_argument("--sha256", default=None, help="Expected SHA-256 of a local GGUF.")
    return parser


def _headline_args(args: argparse.Namespace, half_life: float, k: int) -> argparse.Namespace:
    """The Headline command's own arguments for one setting, so the worker command line is built in one place."""
    argv = ["--tokens", str(args.tokens), "--max-context", str(args.max_context)]
    argv += ["--decay-half-life", str(half_life), "--prefetch-k", str(k)]
    if args.model is not None:
        argv += ["--model", str(args.model)]
    if args.device is not None:
        argv += ["--device", args.device]
    if args.no_verify:
        argv.append("--no-verify")
    if args.sha256 is not None:
        argv += ["--sha256", args.sha256]
    return build_headline_parser().parse_args(argv)


def _worker_command(headline_args: argparse.Namespace, tmp: Path) -> list[str]:
    return _worker_argv(headline_args, tmp / WORKER_RESULT_NAME)


def report_name(half_life: float, k: int) -> str:
    return f"halflife-{half_life:g}_k-{k}.json"


def _status(row: _Row) -> str:
    if row.report is None:
        return f"failed (exit {row.exit_code})"
    if not row.report["valid"]:
        return "invalid: " + "; ".join(row.report["invalid_reasons"])
    return "ok"


def summary_table(rows: Sequence[_Row]) -> str:
    lines = [
        "| half-life | k | mean tok/s | peak RSS GiB | peak VRAM GiB | VRAM hit | RAM hit | NVMe miss | status |",
        "|---|---|---|---|---|---|---|---|---|",
    ]
    for row in rows:
        head = f"| {row.half_life:g} | {row.k} |"
        report = row.report
        if report is None:
            lines.append(f"{head} - | - | - | - | - | - | {_status(row)} |")
            continue
        lines.append(
            f"{head} {report['mean_tok_s']:.2f} | {report['peak_rss_bytes'] / GIB:.2f} "
            f"| {report['peak_vram_bytes'] / GIB:.2f} | {report['vram_hit_rate']:.3f} | {report['ram_hit_rate']:.3f} "
            f"| {report['nvme_miss_rate']:.3f} | {_status(row)} |"
        )
    return "\n".join(lines) + "\n"


def main(
    argv: Sequence[str] | None = None,
    *,
    power_root: Path = Path("/sys/class/power_supply"),
    lock_path: Path = GPU_LOCK_PATH,
    runner: Runner = _run_subprocess,
) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings: list[Setting] = list(DEFAULT_SETTINGS) if args.settings is None else args.settings
    if len(set(settings)) != len(settings):
        parser.error("the same setting is listed twice")

    # A sweep that started on battery would only produce numbers nobody can use, so it never starts.
    _, refused = check_power("sweep", allow_battery=False, power_root=power_root)
    if refused is not None:
        return refused

    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows: list[_Row] = []
    for half_life, k in settings:
        headline_args = _headline_args(args, half_life, k)
        rc, worker = run_worker_locked(
            "sweep",
            functools.partial(_worker_command, headline_args),
            lock_path=lock_path,
            lock_timeout=args.lock_timeout,
            runner=runner,
            tmp_prefix="qwen4_sweep_",
        )
        # Power is read again after the run: a charger pulled mid-sweep makes that run's report invalid.
        ac_online, _ = check_power("sweep", allow_battery=True, power_root=power_root)
        report = None if worker is None else build_report(worker, ac_online=ac_online, battery_allowed=True)
        if report is not None:
            write_report(report, args.out_dir / report_name(half_life, k))
        rows.append(_Row(half_life, k, report, rc))
        (args.out_dir / "summary.md").write_text(summary_table(rows), encoding="utf-8")  # kept current if killed
    sys.stdout.write(summary_table(rows))
    return 0 if all(row.report is not None for row in rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
