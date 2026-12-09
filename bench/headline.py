"""Headline benchmark (ADR-0007): the committed eight-prompt, 128-token, cold-cache speed measurement."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from bench.power import ac_power_online

if TYPE_CHECKING:
    from qwen4_ssd.engine import EngineStats
    from qwen4_ssd.tokenizer import Qwen4Tokenizer

N_TOKENS = 128
MAX_CONTEXT = 4608
GPU_LOCK_PATH = Path("~/.cache/qwen4_ssd/gpu.lock").expanduser()
# 4.25 GiB, swap off: overrunning kills the engine instead of swapping (ADR-0007).
MEMORY_CAP_MB = 4352
MEMORY_CAP_BYTES = MEMORY_CAP_MB * 1024**2
EXIT_BATTERY = 3
WORKER_RESULT_NAME = "worker.json"
Runner = Callable[[list[str], dict[str, str]], int]

PROMPTS_PATH = Path(__file__).with_name("headline_prompts.json")
HEADLINE_PROMPT_NAMES = (
    "coding",
    "story",
    "science_explanation",
    "maths",
    "non_english",
    "multi_turn_dialogue",
    "summarise_paragraph",
    "reasoning_puzzle",
)


@dataclass(frozen=True)
class HeadlinePrompt:
    """One committed prompt. ``turns`` alternate user, assistant, user, ... and end on a user turn."""

    name: str
    turns: tuple[str, ...]


def load_headline_prompts(path: Path = PROMPTS_PATH) -> tuple[HeadlinePrompt, ...]:
    return tuple(HeadlinePrompt(item["name"], tuple(item["turns"])) for item in json.loads(path.read_text("utf-8")))


def encode_prompt(tokenizer: Qwen4Tokenizer, prompt: HeadlinePrompt) -> list[int]:
    """Encode ``prompt`` as ChatML with thinking off (the prototype's setting), earlier turns included."""
    ids = tokenizer.encode_segments(tokenizer.build_turn_segments(prompt.turns[0], turn_index=0, thinking=False))
    for turn_index, (reply, user) in enumerate(zip(prompt.turns[1::2], prompt.turns[2::2], strict=True), start=1):
        ids += tokenizer.encode_segment(reply)
        ids += tokenizer.encode_segments(tokenizer.build_turn_segments(user, turn_index=turn_index, thinking=False))
    return ids


def measure_prompts(
    model: str | Path | None,
    *,
    prompts: Sequence[HeadlinePrompt],
    n_tokens: int = N_TOKENS,
    max_context: int = MAX_CONTEXT,
    device: str | None = None,
    verify: bool = True,
    sha256: str | None = None,
    decay_half_life: float | None = None,
    prefetch_k: int | None = None,
) -> dict[str, Any]:
    """Run each prompt greedily for ``n_tokens`` tokens from a cold expert cache and return the measurements.

    ``decay_half_life`` and ``prefetch_k`` are the cache settings the sweep tunes; ``None`` keeps the Engine's defaults.

    The first token comes from the prefill logits; the other ``n_tokens - 1`` come from timed decode
    steps, so ``tok_s`` is decode steps per second. Stop tokens do not end a run early.
    """
    import torch

    from qwen4_ssd.engine import Engine
    from qwen4_ssd.loader import load_gguf, resolve_gguf_path
    from qwen4_ssd.residency import cgroup_memory_max_bytes
    from qwen4_ssd.tokenizer import load_tokenizer_from_gguf, sample_next_token

    path = resolve_gguf_path(model, verify=verify, expected_sha256=sha256)
    resolved_device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    cuda = torch.device(resolved_device).type == "cuda"

    def sync() -> None:
        if cuda:
            torch.cuda.synchronize(resolved_device)

    tokenizer = load_tokenizer_from_gguf(path)
    cache_settings: dict[str, Any] = {}
    if decay_half_life is not None:
        cache_settings["decay_half_life"] = decay_half_life
    if prefetch_k is not None:
        cache_settings["prefetch_k"] = prefetch_k
    results: list[dict[str, Any]] = []
    with (
        load_gguf(
            path,
            device=resolved_device,
            dtype=torch.float32,
            kv_dtype=torch.float32,
            max_seq_len=max_context,
            verify=verify,  # a cached hash makes this free after resolve_gguf_path; the Pinned GGUF can't skip it
            expected_sha256=sha256,
        ) as loaded,
        Engine(loaded, max_seq_len=max_context, kv_dtype=torch.float32, **cache_settings) as engine,
    ):
        assert engine.residency is not None
        resolved = {"decay_half_life": engine.residency.decay_half_life, "prefetch_k": engine.residency.prefetch_k}
        for prompt in prompts:
            ids = encode_prompt(tokenizer, prompt)
            if len(ids) + n_tokens > max_context:
                raise ValueError(f"Prompt {prompt.name!r} needs {len(ids) + n_tokens} tokens, over {max_context}.")
            engine.reset()
            if engine.residency is not None:
                engine.residency.clear_cache()
            sync()
            t0 = time.perf_counter()
            logits = engine.prefill(ids, return_last_only=True)[-1]
            sync()
            prefill_seconds = time.perf_counter() - t0
            tokens = [sample_next_token(logits)]
            before = engine.stats()
            t0 = time.perf_counter()
            for _ in range(n_tokens - 1):
                tokens.append(sample_next_token(engine.decode_step(tokens[-1])))
            sync()
            decode_seconds = time.perf_counter() - t0
            after = engine.stats()
            results.append(_prompt_result(prompt.name, ids, tokens, prefill_seconds, decode_seconds, before, after))
    return {
        "model": str(path),
        "device": resolved_device,
        "max_context": max_context,
        "n_tokens": n_tokens,
        "cap_bytes": cgroup_memory_max_bytes(),
        **resolved,
        "prompts": results,
    }


def _prompt_result(
    name: str,
    ids: Sequence[int],
    tokens: Sequence[int],
    prefill_seconds: float,
    decode_seconds: float,
    before: EngineStats,
    after: EngineStats,
) -> dict[str, Any]:
    """Decode-phase counters are the change since the end of prefill; peaks cover the whole prompt."""
    vram_hits = after.vram_hits - before.vram_hits
    ram_hits = after.ram_hits - before.ram_hits
    nvme_misses = after.nvme_misses - before.nvme_misses
    lookups = vram_hits + ram_hits + nvme_misses
    nvme_bytes = after.nvme_bytes_read - before.nvme_bytes_read
    nvme_seconds = after.nvme_read_seconds - before.nvme_read_seconds
    steps = len(tokens) - 1
    return {
        "name": name,
        "prompt_tokens": len(ids),
        "tokens": [int(t) for t in tokens],
        "prefill_seconds": prefill_seconds,
        "prefill_nvme_misses": before.nvme_misses,
        "decode_steps": steps,
        "decode_seconds": decode_seconds,
        "tok_s": steps / max(decode_seconds, 1e-9),
        "vram_hits": vram_hits,
        "ram_hits": ram_hits,
        "nvme_misses": nvme_misses,
        "vram_hit_rate": vram_hits / lookups if lookups else 0.0,
        "ram_hit_rate": ram_hits / lookups if lookups else 0.0,
        "nvme_miss_rate": nvme_misses / lookups if lookups else 0.0,
        "nvme_bytes_read": nvme_bytes,
        "nvme_read_seconds": nvme_seconds,
        "nvme_gb_s": (nvme_bytes / 1e9) / nvme_seconds if nvme_seconds > 0.0 else 0.0,
        "peak_vram_bytes": after.peak_vram_bytes,
        "peak_rss_bytes": after.peak_rss_bytes,
    }


def _hit_rate(prompts: Sequence[dict[str, Any]], key: str) -> float:
    lookups = sum(p["vram_hits"] + p["ram_hits"] + p["nvme_misses"] for p in prompts)
    return sum(p[key] for p in prompts) / lookups if lookups else 0.0


def build_report(
    worker: dict[str, Any], *, ac_online: bool | None, battery_allowed: bool, cap_bytes: int = MEMORY_CAP_BYTES
) -> dict[str, Any]:
    """Combine the worker's measurements with the power and memory-cap checks into the final report."""
    prompts: list[dict[str, Any]] = worker["prompts"]
    reasons: list[str] = []
    if ac_online is False:
        reasons.append("ran on battery, which roughly halves speed" if battery_allowed else "on battery")
    if worker["cap_bytes"] != cap_bytes:
        reasons.append(f"memory cap not in force: expected {cap_bytes} bytes, worker saw {worker['cap_bytes']}")
    nvme_bytes = sum(p["nvme_bytes_read"] for p in prompts)
    nvme_seconds = sum(p["nvme_read_seconds"] for p in prompts)
    return {
        "benchmark": "headline",
        "valid": not reasons,
        "invalid_reasons": reasons,
        "power": {"ac_online": ac_online},
        "memory_cap_bytes": cap_bytes,
        "model": worker["model"],
        "device": worker["device"],
        "n_tokens": worker["n_tokens"],
        "max_context": worker["max_context"],
        "decay_half_life": worker.get("decay_half_life"),  # absent from the llama.cpp Baseline's worker
        "prefetch_k": worker.get("prefetch_k"),
        "mean_tok_s": sum(p["tok_s"] for p in prompts) / len(prompts),
        "peak_vram_bytes": max(p["peak_vram_bytes"] for p in prompts),
        "peak_rss_bytes": max(p["peak_rss_bytes"] for p in prompts),
        "vram_hit_rate": _hit_rate(prompts, "vram_hits"),
        "ram_hit_rate": _hit_rate(prompts, "ram_hits"),
        "nvme_miss_rate": _hit_rate(prompts, "nvme_misses"),
        "nvme_gb_s": (nvme_bytes / 1e9) / nvme_seconds if nvme_seconds > 0.0 else 0.0,
        "prompts": prompts,
    }


def _take_gpu_lock(lock_path: Path, timeout_s: float) -> Any:
    """Take the one-model-job-at-a-time lock (the same flock file the other tools use); raise on timeout."""
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    handle = lock_path.open("a")
    deadline = time.monotonic() + timeout_s
    while True:
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return handle
        except BlockingIOError:
            if time.monotonic() >= deadline:
                handle.close()
                raise TimeoutError(f"GPU lock {lock_path} still busy after {timeout_s:.0f}s") from None
            time.sleep(1.0)


def _run_subprocess(argv: list[str], env: dict[str, str]) -> int:
    return subprocess.run(argv, env=env, check=False).returncode


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench.headline",
        description="Headline benchmark: 8 prompts x 128 greedy tokens, cold expert cache, 4,608-token context, "
        "in a 4.25 GiB swapless cgroup behind the GPU lock. Do not wrap it in flock: it takes the lock itself.",
    )
    parser.add_argument("-m", "--model", type=Path, default=None, help="GGUF file (default: the Pinned GGUF).")
    parser.add_argument("--out", type=Path, default=None, help="Write the JSON report here (default: stdout).")
    parser.add_argument("--allow-battery", action="store_true", help="Run on battery, marking the report invalid.")
    parser.add_argument("--lock-timeout", type=float, default=3600.0, help="Seconds to wait for the GPU lock.")
    parser.add_argument("--tokens", type=int, default=N_TOKENS, help=f"Tokens per prompt (default: {N_TOKENS}).")
    parser.add_argument("--max-context", type=int, default=MAX_CONTEXT, help=f"Default: {MAX_CONTEXT}.")
    parser.add_argument("--device", default=None, help="Compute device (default: cuda if available).")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 check for an unpinned local GGUF.")
    parser.add_argument("--sha256", default=None, help="Expected SHA-256 of a local GGUF.")
    parser.add_argument(
        "--decay-half-life", type=float, default=None, help="Cache score half-life in tokens (default: the Engine's)."
    )
    parser.add_argument(
        "--prefetch-k", type=int, default=None, help="Lookahead prefetch width (default: the Engine's)."
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--result-json", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def _worker_main(args: argparse.Namespace) -> int:
    result = measure_prompts(
        args.model,
        prompts=load_headline_prompts(),
        n_tokens=args.tokens,
        max_context=args.max_context,
        device=args.device,
        verify=not args.no_verify,
        sha256=args.sha256,
        decay_half_life=args.decay_half_life,
        prefetch_k=args.prefetch_k,
    )
    args.result_json.write_text(json.dumps(result), encoding="utf-8")
    return 0


def cgroup_scope_argv() -> list[str]:
    """The ``systemd-run`` prefix that puts a command in the swapless 4.25 GiB cgroup (ADR-0007)."""
    return ["systemd-run", "--user", "--scope", "-q", "-p", f"MemoryMax={MEMORY_CAP_MB}M", "-p", "MemorySwapMax=0"]


def _worker_argv(args: argparse.Namespace, result_json: Path) -> list[str]:
    argv = [
        *cgroup_scope_argv(),
        sys.executable, "-m", "bench.headline", "--worker", "--result-json", str(result_json),
        "--tokens", str(args.tokens), "--max-context", str(args.max_context),
    ]  # fmt: skip
    if args.model is not None:
        argv += ["--model", str(args.model)]
    if args.device is not None:
        argv += ["--device", args.device]
    if args.no_verify:
        argv.append("--no-verify")
    if args.sha256 is not None:
        argv += ["--sha256", args.sha256]
    if args.decay_half_life is not None:
        argv += ["--decay-half-life", str(args.decay_half_life)]
    if args.prefetch_k is not None:
        argv += ["--prefetch-k", str(args.prefetch_k)]
    return argv


def check_power(label: str, *, allow_battery: bool, power_root: Path) -> tuple[bool | None, int | None]:
    """Return ``(ac_online, exit_code)``; the exit code is ``EXIT_BATTERY`` when the run must be refused."""
    ac_online = ac_power_online(power_root)
    if ac_online is False and not allow_battery:
        print(f"{label}: refusing to run on battery; plug in or pass --allow-battery.", file=sys.stderr)
        return ac_online, EXIT_BATTERY
    return ac_online, None


def run_worker_locked(
    label: str,
    build_argv: Callable[[Path], list[str]],
    *,
    lock_path: Path,
    lock_timeout: float,
    runner: Runner,
    tmp_prefix: str,
) -> tuple[int, dict[str, Any] | None]:
    """Run a worker behind the GPU lock; ``build_argv`` gets a temp folder and the worker writes ``worker.json`` in it.

    Returns ``(exit_code, worker_result)``; the result is ``None`` when the exit code is not zero.
    """
    try:
        lock = _take_gpu_lock(lock_path, lock_timeout)
    except TimeoutError as exc:
        print(f"{label}: {exc}", file=sys.stderr)
        return 1, None
    with lock, tempfile.TemporaryDirectory(prefix=tmp_prefix) as tmp:
        result_json = Path(tmp) / WORKER_RESULT_NAME
        env = dict(os.environ)
        env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        rc = runner(build_argv(Path(tmp)), env)
        if rc != 0 or not result_json.is_file():
            print(f"{label}: worker failed (exit {rc}); it may have been killed at the memory cap.", file=sys.stderr)
            return rc or 1, None
        return 0, json.loads(result_json.read_text(encoding="utf-8"))


def write_report(report: dict[str, Any], out: Path | None) -> None:
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if out is not None:
        out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)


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

    ac_online, refused = check_power("headline", allow_battery=args.allow_battery, power_root=power_root)
    if refused is not None:
        return refused
    rc, worker = run_worker_locked(
        "headline",
        lambda tmp: _worker_argv(args, tmp / WORKER_RESULT_NAME),
        lock_path=lock_path,
        lock_timeout=args.lock_timeout,
        runner=runner,
        tmp_prefix="qwen4_headline_",
    )
    if worker is None:
        return rc
    write_report(build_report(worker, ac_online=ac_online, battery_allowed=args.allow_battery), args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
