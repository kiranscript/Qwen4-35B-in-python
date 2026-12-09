#!/usr/bin/env python3
"""Push the Kaggle probe kernel, check on it, and fetch its output (issue #17).

    python kaggle/kernel.py push [--dry-run] [--no-build-llama]
    python kaggle/kernel.py status
    python kaggle/kernel.py logs
    python kaggle/kernel.py output

Everything goes through the ``kaggle`` CLI and its cached login (set up by ``kaggle/wizard.sh``). The owner and
dataset slug come from ``QWEN4_KAGGLE_OWNER`` / ``QWEN4_KAGGLE_DATASET`` in the environment or in ``kaggle/.env``.
``push --dry-run`` renders the kernel folder and prints the command without calling Kaggle. Standard library only.
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
ENV_FILE = HERE / ".env"
BUILD_DIR = HERE / ".build" / "probe"
OUTPUT_DIR = HERE / ".output" / "probe"
PROBE_SRC = HERE / "probe" / "probe.py"
SHIM_SRC = REPO / "qwen4_ssd" / "_io_uring.c"

DEFAULT_DATASET = "qwen4-35b-a3b-q4-0-gguf"
KERNEL_SLUG = "qwen4-ssd-kaggle-probe"
ACCELERATOR = "NvidiaTeslaT4"  # Kaggle's name for the "GPU T4 x2" session

BUILD_LLAMA_LINE = "BUILD_LLAMA = True  # kernel.py: build-llama"
SHIM_LINE = 'IO_URING_SHIM_C = ""  # kernel.py: inline-shim'


class UsageError(Exception):
    pass


def parse_env_file(path: Path) -> dict[str, str]:
    """Read the ``KEY='value'`` lines the wizard writes."""
    values: dict[str, str] = {}
    if not path.is_file():
        return values
    for raw in path.read_text().splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
            value = value[1:-1].replace("'\\''", "'")
        values[key.strip()] = value
    return values


def resolve_owner_and_dataset(env: dict[str, str] | None = None, env_file: Path | None = None) -> tuple[str, str]:
    env = os.environ if env is None else env
    saved = parse_env_file(env_file or ENV_FILE)
    owner = env.get("QWEN4_KAGGLE_OWNER") or saved.get("QWEN4_KAGGLE_OWNER")
    if not owner:
        raise UsageError(
            "No Kaggle owner. Run kaggle/wizard.sh first, or set QWEN4_KAGGLE_OWNER to your Kaggle username."
        )
    dataset = env.get("QWEN4_KAGGLE_DATASET") or saved.get("QWEN4_KAGGLE_DATASET") or DEFAULT_DATASET
    return owner, dataset


def render_probe(*, build_llama: bool) -> str:
    """The probe script with the io_uring shim inlined and the llama.cpp build switch set."""
    text = PROBE_SRC.read_text()
    for marker in (BUILD_LLAMA_LINE, SHIM_LINE):
        if text.count(marker) != 1:
            raise RuntimeError(f"probe.py must contain exactly one line {marker!r}")
    shim = SHIM_SRC.read_text()
    if "'''" in shim:
        raise RuntimeError("the shim contains ''' and cannot be inlined as a raw string")
    text = text.replace(BUILD_LLAMA_LINE, f"BUILD_LLAMA = {build_llama}  # rendered by kernel.py")
    return text.replace(SHIM_LINE, f"IO_URING_SHIM_C = r'''{shim}'''  # rendered by kernel.py")


def kernel_metadata(owner: str, dataset: str) -> dict[str, Any]:
    return {
        "id": f"{owner}/{KERNEL_SLUG}",
        "title": "qwen4-ssd kaggle probe",
        "code_file": "probe.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,  # the llama.cpp build clones from GitHub
        "dataset_sources": [f"{owner}/{dataset}"],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }


def render_build_dir(owner: str, dataset: str, *, build_llama: bool, build_dir: Path | None = None) -> Path:
    build_dir = build_dir or BUILD_DIR
    build_dir.mkdir(parents=True, exist_ok=True)
    (build_dir / "probe.py").write_text(render_probe(build_llama=build_llama))
    (build_dir / "kernel-metadata.json").write_text(json.dumps(kernel_metadata(owner, dataset), indent=2) + "\n")
    return build_dir


def kaggle_bin() -> list[str]:
    return shlex.split(os.environ.get("KAGGLE_BIN", "kaggle"))


def call_kaggle(args: list[str]) -> int:
    cmd = [*kaggle_bin(), *args]
    print("+ " + shlex.join(cmd), flush=True)
    try:
        return subprocess.run(cmd, check=False).returncode
    except FileNotFoundError:
        print("kaggle CLI not found. Install it (uv tool install kaggle) and run kaggle/wizard.sh.", file=sys.stderr)
        return 127


def format_summary(report: dict[str, Any]) -> str:
    summary = report.get("summary") or {}
    lines = ["Probe summary (from probe_report.json):"]
    for name, verdict in (summary.get("verdicts") or {}).items():
        lines.append(f"  {name:<10} {verdict}")
    lines.append(f"  suggestion: {summary.get('suggestion', 'missing')}")
    return "\n".join(lines)


def cmd_push(args: argparse.Namespace) -> int:
    owner, dataset = resolve_owner_and_dataset()
    folder = render_build_dir(owner, dataset, build_llama=not args.no_build_llama)
    push = ["kernels", "push", "-p", str(folder), "--accelerator", ACCELERATOR]
    if args.dry_run:
        print(f"rendered {folder}/probe.py and kernel-metadata.json")
        print("would run: " + shlex.join([*kaggle_bin(), *push]))
        return 0
    rc = call_kaggle(push)
    if rc == 0:
        print("pushed. Next: python kaggle/kernel.py status   (then output when it says COMPLETE)")
    return rc


def cmd_status(_: argparse.Namespace) -> int:
    owner, _dataset = resolve_owner_and_dataset()
    return call_kaggle(["kernels", "status", f"{owner}/{KERNEL_SLUG}"])


def cmd_logs(_: argparse.Namespace) -> int:
    owner, _dataset = resolve_owner_and_dataset()
    return call_kaggle(["kernels", "logs", f"{owner}/{KERNEL_SLUG}"])


def cmd_output(args: argparse.Namespace) -> int:
    owner, _dataset = resolve_owner_and_dataset()
    out_dir = Path(args.path)
    out_dir.mkdir(parents=True, exist_ok=True)
    rc = call_kaggle(["kernels", "output", f"{owner}/{KERNEL_SLUG}", "-p", str(out_dir), "-o"])
    report_path = out_dir / "probe_report.json"
    if rc == 0 and report_path.is_file():
        print(format_summary(json.loads(report_path.read_text())))
        print(f"full report: {report_path}")
    elif rc == 0:
        print(f"no probe_report.json in {out_dir}: the kernel may have failed early; try `kernel.py logs`")
    return rc


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    push = sub.add_parser("push", help="render the probe and push it to Kaggle on a T4 x2 session")
    push.add_argument("--dry-run", action="store_true", help="render the folder and print the command; call nothing")
    push.add_argument("--no-build-llama", action="store_true", help="skip the ~20 minute CUDA llama.cpp build")
    push.set_defaults(func=cmd_push)
    sub.add_parser("status", help="show the kernel's run status").set_defaults(func=cmd_status)
    sub.add_parser("logs", help="print the kernel's log").set_defaults(func=cmd_logs)
    output = sub.add_parser("output", help="download the kernel's output and print the probe summary")
    output.add_argument("--path", default=str(OUTPUT_DIR), help=f"where to download (default {OUTPUT_DIR})")
    output.set_defaults(func=cmd_output)
    args = parser.parse_args(argv)
    try:
        return int(args.func(args))
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
