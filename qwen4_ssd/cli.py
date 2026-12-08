"""Command-line interface and ``bench-ssd`` SSD probe for ``qwen4-ssd``."""

from __future__ import annotations

import argparse
import codecs
import json
import math
import os
import random
import signal
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass
from pathlib import Path
from typing import IO, TYPE_CHECKING, Any, Literal, Protocol, TextIO

import numpy as np

from .io import AlignedBuffer, BlockReader, open_block_reader
from .tokenizer import Qwen4Tokenizer, sample_next_token

if TYPE_CHECKING:
    import torch

    from .engine import EngineStats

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


# Measured with ``qwen4-ssd benchmark`` on an RTX 3050 Laptop (4 GB): experts read per token and per
# 512-token prompt, and the time per token and per prompt that is not spent waiting for the SSD.
_WARM_HIT_RATE = 0.80
_PP512_EXPERT_READS = 4_700
_DECODE_COMPUTE_S = 0.360
_PP512_COMPUTE_S = 7.9


def predict_qwen4_q4_0_tok_s(expert_gb_s: float, ple_mean_ms: float) -> dict[str, Any]:
    """Predict Qwen4-35B-A3B Q4_0 decode and Conveyor prefill tok/s from NVMe probe metrics.

    The SSD time comes from the probe. The compute time is fixed at what the reference GPU measured.
    """
    bw_bps = max(expert_gb_s, 1e-6) * 1e9
    ple_s = max(ple_mean_ms, 0.0) / 1000.0

    cold_bytes = 320.0 * _AVG_EXPERT_BYTES  # 40 layers x 8 experts/token
    warm_bytes = cold_bytes * (1.0 - _WARM_HIT_RATE)
    pp512_bytes = _PP512_EXPERT_READS * _AVG_EXPERT_BYTES

    decode_cold_tok_s = 1.0 / (cold_bytes / bw_bps + ple_s + _DECODE_COMPUTE_S)
    decode_warm_tok_s = 1.0 / (warm_bytes / bw_bps + ple_s + _DECODE_COMPUTE_S)
    prefill_pp512_tok_s = 512.0 / (pp512_bytes / bw_bps + 512.0 * ple_s + _PP512_COMPUTE_S)
    return {
        "decode_cold_tok_s": round(decode_cold_tok_s, 2),
        "decode_warm_tok_s": round(decode_warm_tok_s, 2),
        "prefill_pp512_tok_s": round(prefill_pp512_tok_s, 2),
        "assumptions": {
            "avg_expert_bytes": int(_AVG_EXPERT_BYTES),
            "decode_cold_miss_experts_per_tok": 320,
            "decode_warm_hit_rate": _WARM_HIT_RATE,
            "pp512_expert_reads": _PP512_EXPERT_READS,
            "decode_compute_ms": _DECODE_COMPUTE_S * 1000.0,
            "pp512_compute_ms": _PP512_COMPUTE_S * 1000.0,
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
            f"  Decode warm (80% hit rate):  {pred['decode_warm_tok_s']:.2f} tok/s",
            f"  Prefill (pp512 Conveyor):    {pred['prefill_pp512_tok_s']:.2f} tok/s",
            "  Assumptions: 320 experts/tok cold, 64 warm (80% hit); compute time as measured on an RTX 3050",
            "  Laptop (360 ms per decoded token, 7.9 s per 512-token prompt). Other GPUs will differ.",
        ]
    )
    return "\n".join(lines)


class InferenceEngine(Protocol):
    """Minimal inference seam implemented by ``Engine``."""

    def prefill(self, token_ids: Sequence[int] | torch.Tensor, *, return_last_only: bool = False) -> torch.Tensor: ...

    def decode_step(self, token_id: int | torch.Tensor) -> torch.Tensor: ...


@dataclass(frozen=True)
class GenerationResult:
    """Completed streaming generation output and stopping metadata."""

    token_ids: list[int]
    text: str
    stop_reason: Literal["eos", "length", "max_seq_len"]
    stop_token_id: int | None
    elapsed_seconds: float
    last_unfed_token: int | None = None


def generate_stream(
    engine: InferenceEngine,
    tokenizer: Qwen4Tokenizer,
    prompt_ids: Sequence[int],
    *,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
    stream: TextIO | None = None,
    on_text: Callable[[str], None] | None = None,
    stop_token_ids: AbstractSet[int] | None = None,
    suppress_thinking: bool = False,
) -> GenerationResult:
    """Prefill ``prompt_ids`` and stream decoded UTF-8 tokens until stop or ``max_tokens``."""
    import torch

    if len(prompt_ids) == 0:
        raise ValueError("prompt_ids must be non-empty.")
    if max_tokens < 0:
        raise ValueError(f"max_tokens must be >= 0, got {max_tokens}.")

    active_stop_ids = tokenizer.stop_token_ids if stop_token_ids is None else stop_token_ids
    think_start_id = tokenizer.special_tokens.get("<think>") if suppress_thinking else None
    think_end_id = tokenizer.special_tokens.get("</think>") if suppress_thinking else None
    utf8_decoder = codecs.getincrementaldecoder("utf-8")(errors="replace")
    generated_ids: list[int] = []
    emitted_chunks: list[str] = []

    def _emit(chunk: str) -> None:
        if not chunk:
            return
        emitted_chunks.append(chunk)
        if stream is not None:
            stream.write(chunk)
            stream.flush()
        if on_text is not None:
            on_text(chunk)

    t0 = time.perf_counter()
    logits = engine.prefill(prompt_ids, return_last_only=True)[-1]
    generator = torch.Generator(device=logits.device).manual_seed(seed) if temperature > 0.0 else None

    stop_reason: Literal["eos", "length", "max_seq_len"] = "length"
    stop_token_id: int | None = None
    in_thinking = False

    for step in range(max_tokens):
        next_token = sample_next_token(
            logits,
            temperature=temperature,
            top_p=top_p,
            top_k=top_k,
            generator=generator,
        )
        if next_token in active_stop_ids:
            stop_reason = "eos"
            stop_token_id = next_token
            break

        generated_ids.append(next_token)
        if suppress_thinking and think_start_id is not None and next_token == think_start_id:
            _emit(utf8_decoder.decode(b"", final=True))
            in_thinking = True
        elif suppress_thinking and think_end_id is not None and next_token == think_end_id:
            in_thinking = False
        elif not in_thinking and not tokenizer.is_suppressed_token(next_token):
            _emit(utf8_decoder.decode(tokenizer.decode_token_bytes(next_token), final=False))

        if step + 1 < max_tokens:
            state = getattr(engine, "state", None)
            if state is not None and state.seq_len >= state.max_seq_len:
                stop_reason = "max_seq_len"
                break
            logits = engine.decode_step(next_token)

    _emit(utf8_decoder.decode(b"", final=True))
    elapsed = time.perf_counter() - t0
    last_unfed = generated_ids[-1] if (stop_reason != "eos" and generated_ids) else None
    return GenerationResult(
        token_ids=generated_ids,
        text="".join(emitted_chunks),
        stop_reason=stop_reason,
        stop_token_id=stop_token_id,
        elapsed_seconds=elapsed,
        last_unfed_token=last_unfed,
    )


def format_engine_stats(stats: EngineStats) -> str:
    """Format crisp ``EngineStats`` telemetry for ``--stats`` stderr output."""
    mib = 1024 * 1024
    return (
        f"[stats] prefill={stats.prefill_tok_s:.2f} tok/s ({stats.prefill_tokens} tok) | "
        f"decode={stats.decode_tok_s:.2f} tok/s ({stats.decode_tokens} tok) | "
        f"hits: VRAM {stats.vram_hit_rate * 100:.1f}% ({stats.vram_hits}) "
        f"RAM {stats.ram_hit_rate * 100:.1f}% ({stats.ram_hits}) "
        f"NVMe {stats.nvme_miss_rate * 100:.1f}% ({stats.nvme_misses}) | "
        f"prefetch={stats.prefetch_hit_rate * 100:.1f}% ({stats.prefetch_hits}/{stats.prefetch_issued}) | "
        f"peak_vram={stats.peak_vram_bytes / mib:.1f} MiB | "
        f"peak_rss={stats.peak_rss_bytes / mib:.1f} MiB | "
        f"nvme={stats.nvme_gb_s:.2f} GB/s ({stats.nvme_bytes_read / mib:.2f} MiB)"
    )


def run_interactive_chat(
    engine: InferenceEngine,
    tokenizer: Qwen4Tokenizer,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
    system: str | None = None,
    thinking: bool = True,
    raw: bool = False,
    max_tokens: int = 256,
    temperature: float = 0.0,
    top_p: float = 1.0,
    top_k: int = 0,
    seed: int = 0,
    show_stats: bool = False,
) -> int:
    """Run an interactive multi-turn chat loop preserving Recurrent state and KV cache across turns."""
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr
    is_tty = bool(getattr(in_stream, "isatty", lambda: False)())

    turn_index = 0
    pending_tail_token: int | None = None

    while True:
        if is_tty:
            err_stream.write("> ")
            err_stream.flush()
        line = in_stream.readline()
        if line == "":
            break
        user_text = line.rstrip("\r\n")
        cmd = user_text.strip()
        if not cmd:
            continue
        if cmd in ("/exit", "/quit"):
            break
        if cmd == "/reset":
            reset_fn = getattr(engine, "reset", None)
            if callable(reset_fn):
                reset_fn()
            turn_index = 0
            pending_tail_token = None
            err_stream.write("[reset: Recurrent state and KV cache cleared]\n")
            err_stream.flush()
            continue

        if raw:
            turn_ids = tokenizer.encode_segment(user_text, allow_special=False)
        else:
            turn_ids = tokenizer.encode_chat_turn(
                user_text,
                turn_index=turn_index,
                system=system,
                thinking=thinking,
            )
        if pending_tail_token is not None:
            turn_ids = [pending_tail_token, *turn_ids]
        if not turn_ids:
            continue

        try:
            result = generate_stream(
                engine,
                tokenizer,
                turn_ids,
                max_tokens=max_tokens,
                temperature=temperature,
                top_p=top_p,
                top_k=top_k,
                seed=seed,
                stream=out_stream,
                suppress_thinking=not thinking,
            )
        except ValueError as exc:
            err_stream.write(f"qwen4-ssd generate error: {exc} (use /reset to clear context)\n")
            err_stream.flush()
            continue

        out_stream.write("\n")
        out_stream.flush()
        pending_tail_token = result.last_unfed_token
        turn_index += 1
        if show_stats:
            stats_fn = getattr(engine, "stats", None)
            if callable(stats_fn):
                err_stream.write(format_engine_stats(stats_fn()) + "\n")
                err_stream.flush()

    return 0


class _ExplicitIntAction(argparse.Action):
    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: Any,
        option_string: str | None = None,
    ) -> None:
        setattr(namespace, self.dest, int(values))
        setattr(namespace, f"_{self.dest}_explicit", True)


def build_parser() -> argparse.ArgumentParser:
    """Build the top-level CLI parser for ``qwen4-ssd``."""
    parser = argparse.ArgumentParser(
        prog="qwen4-ssd",
        description="NVMe SSD-streamed Qwen4-35B-A3B inference engine in 4 GiB VRAM + 6 GiB RAM.",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    generate = subparsers.add_parser(
        "generate",
        help="Run text generation from the Pinned GGUF or interactive chat.",
        description="Run Qwen4-35B-A3B text generation from a Pinned GGUF.",
    )
    generate.add_argument(
        "-m",
        "--model",
        type=Path,
        default=None,
        help="Path to a GGUF file or directory (default: download/use Pinned GGUF).",
    )
    generate.add_argument(
        "-p",
        "--prompt",
        type=str,
        default=None,
        help="One-shot prompt text (omit to start interactive multi-turn chat).",
    )
    generate.add_argument(
        "--raw",
        action="store_true",
        help="Bypass ChatML template and encode prompt/input as raw plain text.",
    )
    generate.add_argument(
        "--no-thinking",
        action="store_true",
        help="Set reasoning effort off (<think></think>) and suppress <think>...</think> blocks.",
    )
    generate.add_argument(
        "--system",
        type=str,
        default=None,
        help="Optional system prompt inserted after Qwen4's reasoning-effort header.",
    )
    generate.add_argument("--max-tokens", type=int, default=256, help="Maximum tokens per generation (default: 256).")
    generate.add_argument(
        "--temp",
        "--temperature",
        dest="temp",
        type=float,
        default=0.0,
        help="Sampling temperature (0.0 selects deterministic greedy decoding, default: 0.0).",
    )
    generate.add_argument("--top-p", type=float, default=1.0, help="Nucleus sampling p in (0.0, 1.0] (default: 1.0).")
    generate.add_argument("--top-k", type=int, default=0, help="Top-k filtering limit (0 disables, default: 0).")
    generate.add_argument("--seed", type=int, default=0, help="Random seed for sampling when --temp > 0 (default: 0).")
    generate.add_argument(
        "--max-context",
        type=int,
        default=8192,
        action=_ExplicitIntAction,
        help="Maximum context length for state and KV cache (default: 8192).",
    )
    generate.set_defaults(_max_context_explicit=False)
    generate.add_argument("--vram-cache-mb", type=float, default=None, help="Explicit VRAM bank size in MiB.")
    generate.add_argument("--ram-cache-mb", type=float, default=None, help="Explicit pinned RAM tier size in MiB.")
    generate.add_argument(
        "--cache-policy",
        choices=("lfu", "lru"),
        default="lfu",
        help="Expert residency eviction policy (default: lfu).",
    )
    generate.add_argument("--no-prefetch", action="store_true", help="Disable inter-layer Lookahead prefetch.")
    generate.add_argument("--no-verify", action="store_true", help="Skip SHA-256 check for unpinned local GGUFs.")
    generate.add_argument("--sha256", type=str, default=None, help="Expected SHA-256 hex digest for local GGUF.")
    generate.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target compute device (default: cuda if available else cpu).",
    )
    generate.add_argument(
        "--stats",
        action="store_true",
        help="Print prefill/decode tok/s, cache hit rates, peak VRAM/RSS, and NVMe GB/s to stderr.",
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

    bench = subparsers.add_parser(
        "benchmark",
        help="Run Parity-gated cold/warm benchmarks against local llama.cpp baselines.",
        description="Run Tier 2/Tier 3 Parity checks and cold/warm tg128 and pp512 benchmarks.",
    )
    bench.add_argument(
        "-m",
        "--model",
        type=Path,
        default=None,
        help="Path to a GGUF file or directory (default: download/use Pinned GGUF).",
    )
    bench.add_argument(
        "--parity-only",
        action="store_true",
        help="Run Tier 2 and Tier 3 Parity gates only and skip timed benchmarks.",
    )
    bench.add_argument(
        "--json",
        action="store_true",
        help="Emit structured JSON output instead of a human-readable summary.",
    )
    bench.add_argument(
        "--out-dir",
        type=Path,
        default=None,
        help="Optional directory to persist Parity and benchmark JSON reports.",
    )
    bench.add_argument("-r", "--reps", type=int, default=3, help="Repetitions for timed benchmark cells (default: 3).")
    bench.add_argument(
        "--max-context",
        type=int,
        default=4608,
        help="Maximum context length for KV cache and depth tests (default: 4608).",
    )
    bench.add_argument(
        "--tier3-depth",
        type=int,
        default=2048,
        help="Prompt depth for Tier 3 multi-chunk Conveyor prefill Parity (default: 2048).",
    )
    bench.add_argument("--vram-cache-mb", type=float, default=None, help="Explicit VRAM bank size in MiB.")
    bench.add_argument("--ram-cache-mb", type=float, default=None, help="Explicit pinned RAM tier size in MiB.")
    bench.add_argument(
        "--llama-cpp-dir",
        type=Path,
        default=None,
        help="Path to local CUDA llama.cpp checkout (default: ~/opt/llama.cpp).",
    )
    bench.add_argument("--no-verify", action="store_true", help="Skip SHA-256 check for unpinned local GGUFs.")
    bench.add_argument("--sha256", type=str, default=None, help="Expected SHA-256 hex digest for local GGUF.")
    bench.add_argument(
        "--device",
        type=str,
        default=None,
        help="Target compute device (default: cuda if available else cpu).",
    )
    bench.add_argument(
        "--no-baselines",
        action="store_true",
        help="Skip llama-bench and magnitude baseline comparisons.",
    )
    return parser


def _validate_cache_and_context_args(args: argparse.Namespace) -> str | None:
    if args.max_context <= 0:
        return f"--max-context must be positive, got {args.max_context}."
    if args.vram_cache_mb is not None and (not math.isfinite(args.vram_cache_mb) or args.vram_cache_mb < 0.0):
        return f"--vram-cache-mb must be finite and >= 0, got {args.vram_cache_mb}."
    if args.ram_cache_mb is not None and (not math.isfinite(args.ram_cache_mb) or args.ram_cache_mb < 0.0):
        return f"--ram-cache-mb must be finite and >= 0, got {args.ram_cache_mb}."
    return None


def _validate_generate_args(args: argparse.Namespace) -> str | None:
    if args.max_tokens < 0:
        return f"--max-tokens must be >= 0, got {args.max_tokens}."
    if math.isnan(args.temp) or math.isinf(args.temp) or args.temp < 0.0:
        return f"--temp must be finite and >= 0.0, got {args.temp}."
    if math.isnan(args.top_p) or not (0.0 < args.top_p <= 1.0):
        return f"--top-p must be in (0.0, 1.0], got {args.top_p}."
    if args.top_k < 0:
        return f"--top-k must be >= 0, got {args.top_k}."
    if (err := _validate_cache_and_context_args(args)) is not None:
        return err
    if args.raw and args.system is not None:
        return "--system cannot be used with --raw."
    return None


def _validate_benchmark_args(args: argparse.Namespace) -> str | None:
    if args.reps < 1:
        return f"--reps must be >= 1, got {args.reps}."
    if args.tier3_depth < 1:
        return f"--tier3-depth must be >= 1, got {args.tier3_depth}."
    return _validate_cache_and_context_args(args)


def _run_benchmark(
    args: argparse.Namespace,
    *,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    if (err_msg := _validate_benchmark_args(args)) is not None:
        stderr.write(f"qwen4-ssd benchmark error: {err_msg}\n")
        stderr.flush()
        return 2

    from .benchmark import ParityGateError, format_benchmark_report, run_benchmark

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
        stderr.write(f"qwen4-ssd benchmark error: {exc}\n")
        stderr.flush()
        return 1
    except KeyboardInterrupt:
        stderr.write("qwen4-ssd benchmark interrupted.\n")
        stderr.flush()
        return 130

    if args.json:
        stdout.write(json.dumps(report, indent=2, allow_nan=False) + "\n")
    else:
        stdout.write(format_benchmark_report(report) + "\n")
    stdout.flush()
    return 0


def _run_generate(
    args: argparse.Namespace,
    *,
    stdin: TextIO,
    stdout: TextIO,
    stderr: TextIO,
) -> int:
    if (err_msg := _validate_generate_args(args)) is not None:
        stderr.write(f"qwen4-ssd generate error: {err_msg}\n")
        stderr.flush()
        return 2

    import torch

    from .engine import Engine
    from .loader import VRAMBudgetError, load_gguf
    from .tokenizer import load_tokenizer_from_gguf

    device = args.device if args.device is not None else ("cuda" if torch.cuda.is_available() else "cpu")
    max_seq_len = args.max_context if getattr(args, "_max_context_explicit", True) else None

    try:
        with (
            load_gguf(
                args.model,
                device=device,
                max_seq_len=max_seq_len,
                expected_sha256=args.sha256,
                verify=not args.no_verify,
            ) as model,
            Engine(
                model,
                max_seq_len=max_seq_len,
                vram_cache_mb=args.vram_cache_mb,
                ram_cache_mb=args.ram_cache_mb,
                cache_policy=args.cache_policy,
                prefetch=not args.no_prefetch,
            ) as engine,
        ):
            tok_source = model._block_readers[0].path if model._block_readers else args.model
            assert tok_source is not None
            tokenizer = load_tokenizer_from_gguf(tok_source)
            thinking = not args.no_thinking
            if args.prompt is not None:
                prompt_ids = tokenizer.encode_chat_prompt(
                    args.prompt,
                    system=args.system,
                    thinking=thinking,
                    use_chat_template=not args.raw,
                )
                if not prompt_ids:
                    stderr.write("qwen4-ssd generate error: Prompt tokenized to zero tokens.\n")
                    stderr.flush()
                    return 2
                generate_stream(
                    engine,
                    tokenizer,
                    prompt_ids,
                    max_tokens=args.max_tokens,
                    temperature=args.temp,
                    top_p=args.top_p,
                    top_k=args.top_k,
                    seed=args.seed,
                    stream=stdout,
                    suppress_thinking=args.no_thinking,
                )
                if args.stats:
                    stderr.write(format_engine_stats(engine.stats()) + "\n")
                    stderr.flush()
                return 0
            return run_interactive_chat(
                engine,
                tokenizer,
                stdin=stdin,
                stdout=stdout,
                stderr=stderr,
                system=args.system,
                thinking=thinking,
                raw=args.raw,
                max_tokens=args.max_tokens,
                temperature=args.temp,
                top_p=args.top_p,
                top_k=args.top_k,
                seed=args.seed,
                show_stats=args.stats,
            )
    except VRAMBudgetError as exc:
        stderr.write(f"qwen4-ssd generate error: {exc}\n")
        stderr.flush()
        return 1
    except ValueError as exc:
        stderr.write(f"qwen4-ssd generate error: {exc}\n")
        stderr.flush()
        return 2
    except (OSError, RuntimeError) as exc:
        stderr.write(f"qwen4-ssd generate error: {exc}\n")
        stderr.flush()
        return 1
    except KeyboardInterrupt:
        stderr.write("qwen4-ssd generate interrupted.\n")
        stderr.flush()
        return 130


def main(
    argv: Sequence[str] | None = None,
    *,
    stdin: TextIO | None = None,
    stdout: TextIO | None = None,
    stderr: TextIO | None = None,
) -> int:
    """CLI entrypoint for ``qwen4-ssd``."""
    args = build_parser().parse_args(argv)
    in_stream = sys.stdin if stdin is None else stdin
    out_stream = sys.stdout if stdout is None else stdout
    err_stream = sys.stderr if stderr is None else stderr

    if args.command == "generate":
        return _run_generate(args, stdin=in_stream, stdout=out_stream, stderr=err_stream)

    if args.command == "bench-ssd":
        try:
            report = run_bench_ssd(
                probe_dir=args.dir,
                size_mb=args.size_mb,
                duration_s=args.duration,
                seed=args.seed,
            )
        except ValueError as exc:
            print(f"qwen4-ssd bench-ssd error: {exc}", file=err_stream)
            return 2
        except OSError as exc:
            print(f"qwen4-ssd bench-ssd error: {exc}", file=err_stream)
            return 1
        except KeyboardInterrupt:
            print("qwen4-ssd bench-ssd interrupted; temporary probe file removed.", file=err_stream)
            return 130
        if args.json:
            print(json.dumps(report, indent=2), file=out_stream)
        else:
            print(_format_bench_table(report), file=out_stream)
        return 0

    if args.command == "benchmark":
        return _run_benchmark(args, stdout=out_stream, stderr=err_stream)

    print(f"qwen4-ssd subcommand {args.command!r} is not implemented yet.", file=err_stream)
    return 1


if __name__ == "__main__":
    raise SystemExit(main())
