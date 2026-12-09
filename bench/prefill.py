"""Prefill benchmark: pp512 throughput and short-prompt time to first token, each from a cold expert cache.

Run it before and after a prefill change and compare the two reports. Like the Headline benchmark it takes the GPU
lock itself and runs in the swapless 4.25 GiB cgroup, so do not wrap it in ``flock``.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from bench.headline import (
    GPU_LOCK_PATH,
    MAX_CONTEXT,
    MEMORY_CAP_BYTES,
    WORKER_RESULT_NAME,
    HeadlinePrompt,
    Runner,
    _run_subprocess,
    cgroup_scope_argv,
    check_power,
    encode_prompt,
    load_headline_prompts,
    run_worker_locked,
    write_report,
)

PP_TOKENS = 512
REPEATS = 3


def pp_prompt_ids(tokenizer: Any, prompts: Sequence[HeadlinePrompt], n_tokens: int) -> list[int]:
    """The committed prompts, encoded and joined in order (repeating if needed), cut to exactly ``n_tokens``."""
    encoded = [encode_prompt(tokenizer, prompt) for prompt in prompts]
    ids: list[int] = []
    while len(ids) < n_tokens:
        for one in encoded:
            ids += one
    return ids[:n_tokens]


def measure_prefill(
    model: str | Path | None,
    *,
    prompts: Sequence[HeadlinePrompt],
    pp_tokens: int = PP_TOKENS,
    repeats: int = REPEATS,
    max_context: int = MAX_CONTEXT,
    device: str | None = None,
    verify: bool = True,
    sha256: str | None = None,
) -> dict[str, Any]:
    """Time ``prefill`` on one ``pp_tokens``-token prompt (``repeats`` times) and on each short prompt.

    Every timing starts from an empty expert cache and ends when the last prompt token's logits are ready, which is
    when the first token can be chosen. One untimed warm-up prefill first compiles the kernels.
    """
    import torch

    from qwen4_ssd.engine import Engine
    from qwen4_ssd.loader import load_gguf, resolve_gguf_path
    from qwen4_ssd.residency import cgroup_memory_max_bytes
    from qwen4_ssd.tokenizer import load_tokenizer_from_gguf

    path = resolve_gguf_path(model, verify=verify, expected_sha256=sha256)
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cuda = torch.device(resolved_device).type == "cuda"
    tokenizer = load_tokenizer_from_gguf(path)
    pp_ids = pp_prompt_ids(tokenizer, prompts, pp_tokens)
    short_ids = [(prompt.name, encode_prompt(tokenizer, prompt)) for prompt in prompts]
    if pp_tokens > max_context or any(len(ids) > max_context for _, ids in short_ids):
        raise ValueError(f"A prompt is longer than max_context={max_context}.")

    with (
        load_gguf(
            path,
            device=resolved_device,
            dtype=torch.float32,
            kv_dtype=torch.float32,
            max_seq_len=max_context,
            verify=verify,
            expected_sha256=sha256,
        ) as loaded,
        Engine(loaded, max_seq_len=max_context, kv_dtype=torch.float32) as engine,
    ):

        def timed(ids: Sequence[int]) -> dict[str, Any]:
            engine.reset()
            if engine.residency is not None:
                engine.residency.clear_cache()
            if cuda:
                torch.cuda.synchronize(resolved_device)
            started = time.perf_counter()
            engine.prefill(ids, return_last_only=True)
            if cuda:
                torch.cuda.synchronize(resolved_device)
            seconds = time.perf_counter() - started
            stats = engine.stats()
            return {
                "seconds": seconds,
                "nvme_misses": stats.nvme_misses,
                "nvme_bytes_read": stats.nvme_bytes_read,
                "peak_vram_bytes": stats.peak_vram_bytes,
                "peak_rss_bytes": stats.peak_rss_bytes,
            }

        timed(short_ids[0][1])  # warm-up
        runs = [timed(pp_ids) for _ in range(repeats)]
        for run in runs:
            run["tok_s"] = pp_tokens / run["seconds"]
        short = []
        for name, ids in short_ids:
            run = timed(ids)
            short.append({"name": name, "prompt_tokens": len(ids), "ttft_seconds": run.pop("seconds"), **run})
    return {
        "model": str(path),
        "device": resolved_device,
        "max_context": max_context,
        "cap_bytes": cgroup_memory_max_bytes(),
        "pp": {"tokens": pp_tokens, "runs": runs},
        "short_prompts": short,
    }


def build_report(
    worker: dict[str, Any], *, ac_online: bool | None, battery_allowed: bool, cap_bytes: int = MEMORY_CAP_BYTES
) -> dict[str, Any]:
    """Combine the worker's timings with the power and memory-cap checks into the final report."""
    reasons: list[str] = []
    if ac_online is False:
        reasons.append("ran on battery, which roughly halves speed" if battery_allowed else "on battery")
    if worker["cap_bytes"] != cap_bytes:
        reasons.append(f"memory cap not in force: expected {cap_bytes} bytes, worker saw {worker['cap_bytes']}")
    runs, short = worker["pp"]["runs"], worker["short_prompts"]
    mean_pp_seconds = sum(r["seconds"] for r in runs) / len(runs)
    return {
        "benchmark": "prefill",
        "valid": not reasons,
        "invalid_reasons": reasons,
        "power": {"ac_online": ac_online},
        "memory_cap_bytes": cap_bytes,
        "model": worker["model"],
        "device": worker["device"],
        "max_context": worker["max_context"],
        "pp_tokens": worker["pp"]["tokens"],
        "pp_tok_s": worker["pp"]["tokens"] / mean_pp_seconds,
        "short_prompt_ttft_seconds": sum(p["ttft_seconds"] for p in short) / len(short),
        "pp": worker["pp"],
        "short_prompts": short,
    }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench.prefill",
        description=f"Prefill benchmark: pp{PP_TOKENS} and short-prompt time to first token from a cold expert cache, "
        "in a 4.25 GiB swapless cgroup behind the GPU lock. Do not wrap it in flock: it takes the lock itself.",
    )
    parser.add_argument("-m", "--model", type=Path, default=None, help="GGUF file (default: the Pinned GGUF).")
    parser.add_argument("--out", type=Path, default=None, help="Write the JSON report here (default: stdout).")
    parser.add_argument("--allow-battery", action="store_true", help="Run on battery, marking the report invalid.")
    parser.add_argument("--lock-timeout", type=float, default=3600.0, help="Seconds to wait for the GPU lock.")
    parser.add_argument("--pp-tokens", type=int, default=PP_TOKENS, help=f"Default: {PP_TOKENS}.")
    parser.add_argument("--repeats", type=int, default=REPEATS, help=f"Timed pp runs (default: {REPEATS}).")
    parser.add_argument("--max-context", type=int, default=MAX_CONTEXT, help=f"Default: {MAX_CONTEXT}.")
    parser.add_argument("--device", default=None, help="Compute device (default: cuda if available).")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 check for an unpinned local GGUF.")
    parser.add_argument("--sha256", default=None, help="Expected SHA-256 of a local GGUF.")
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--result-json", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def _worker_argv(args: argparse.Namespace, result_json: Path) -> list[str]:
    argv = [
        *cgroup_scope_argv(),
        sys.executable, "-m", "bench.prefill", "--worker", "--result-json", str(result_json),
        "--pp-tokens", str(args.pp_tokens), "--repeats", str(args.repeats), "--max-context", str(args.max_context),
    ]  # fmt: skip
    if args.model is not None:
        argv += ["--model", str(args.model)]
    if args.device is not None:
        argv += ["--device", args.device]
    if args.no_verify:
        argv.append("--no-verify")
    if args.sha256 is not None:
        argv += ["--sha256", args.sha256]
    return argv


def _worker_main(args: argparse.Namespace) -> int:
    result = measure_prefill(
        args.model,
        prompts=load_headline_prompts(),
        pp_tokens=args.pp_tokens,
        repeats=args.repeats,
        max_context=args.max_context,
        device=args.device,
        verify=not args.no_verify,
        sha256=args.sha256,
    )
    args.result_json.write_text(json.dumps(result), encoding="utf-8")
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    power_root: Path = Path("/sys/class/power_supply"),
    lock_path: Path = GPU_LOCK_PATH,
    runner: Runner = _run_subprocess,
) -> int:
    args = build_parser().parse_args(argv)
    if args.worker:
        return _worker_main(args)

    ac_online, refused = check_power("prefill", allow_battery=args.allow_battery, power_root=power_root)
    if refused is not None:
        return refused
    rc, worker = run_worker_locked(
        "prefill",
        lambda tmp: _worker_argv(args, tmp / WORKER_RESULT_NAME),
        lock_path=lock_path,
        lock_timeout=args.lock_timeout,
        runner=runner,
        tmp_prefix="qwen4_prefill_",
    )
    if worker is None:
        return rc
    write_report(build_report(worker, ac_online=ac_online, battery_allowed=args.allow_battery), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
