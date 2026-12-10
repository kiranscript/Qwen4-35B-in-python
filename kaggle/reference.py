#!/usr/bin/env python3
"""Push the #28 reference-logits kernel to Kaggle.

    uv run python kaggle/reference.py TOKENS_TXT [--dry-run]

``TOKENS_TXT`` has one chunk of token ids per line (``bench.ppl_kl.wikitext_chunks``).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import kernel  # noqa: E402

from bench.benchmark import LLAMA_LOGITS_CPP  # noqa: E402

SLUG = "qwen4-ssd-reference-logits"
BUILD_DIR = HERE / ".build" / "reference"


def render(tokens: str) -> str:
    source = (HERE / "reference" / "run.py").read_text()
    for marker, name, value in (
        ('TOKENS = ""  # reference.py: tokens', "TOKENS", tokens),
        ('LLAMA_LOGITS_CPP = ""  # reference.py: logits-source', "LLAMA_LOGITS_CPP", LLAMA_LOGITS_CPP),
    ):
        if source.count(marker) != 1:
            raise SystemExit(f"marker for {name} not found in reference/run.py")
        source = source.replace(marker, f"{name} = {value!r}")
    return source


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("tokens", type=Path)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    owner, _dataset = kernel.resolve_owner_and_dataset()
    BUILD_DIR.mkdir(parents=True, exist_ok=True)
    (BUILD_DIR / "run.py").write_text(render(args.tokens.read_text()))
    metadata = {
        "id": f"{owner}/{SLUG}",
        "title": "qwen4-ssd reference logits",
        "code_file": "run.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [],
        "competition_sources": [],
        "kernel_sources": [],
        "model_sources": [],
    }
    (BUILD_DIR / "kernel-metadata.json").write_text(json.dumps(metadata, indent=2))
    if args.dry_run:
        print(f"rendered {BUILD_DIR}")
        return 0
    return kernel.call_kaggle(["kernels", "push", "-p", str(BUILD_DIR), "--accelerator", kernel.ACCELERATOR])


if __name__ == "__main__":
    sys.exit(main())
