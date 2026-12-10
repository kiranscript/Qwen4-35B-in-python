"""Free-running perplexity and KL comparison against ``llama.cpp`` (ADR-0007, issue #28).

Two steps, so the slow ``llama.cpp`` side runs once and our side can be rerun cheaply:

* ``reference`` tokenises the first 8,192 tokens of wikitext-2-raw (test) as two 4,096-token chunks and has
  ``llama.cpp`` write full-vocabulary logits for every position, once on CUDA and once on CPU (the control).
  The result is a *reference directory* (``reference.json`` plus ``cuda.f32`` and ``cpu.f32``). It is plain files, so
  a directory produced on Kaggle (or any other machine with the same ``llama-logits`` tool) works unchanged.
* ``compare`` runs this engine over the same tokens and scores it against the cached CUDA logits, and the CPU logits
  against the same CUDA logits. It passes when our mean KL is no larger than the control's.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Iterator, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from bench.headline import GPU_LOCK_PATH, MEMORY_CAP_BYTES, MEMORY_CAP_MB, Runner, _run_subprocess, _take_gpu_lock

if TYPE_CHECKING:
    from qwen4_ssd.engine import Engine

REFERENCE_FORMAT = "qwen4-ssd-reference-logits/1"
KINDS = ("cuda", "cpu")  # llama.cpp on the GPU (the reference) and on the CPU (the control)
META_NAME = "reference.json"
TOKENS_NAME = "tokens.txt"
Chunks = tuple[tuple[int, ...], ...]
# Writes the logits of one llama.cpp run (``kind`` is "cuda" or "cpu") for ``tokens_txt`` to ``out``.
Producer = Callable[[str, Path, Path], None]

# A position with no next token to score (the last one of a chunk) still counts for KL and top-1 agreement.
NO_TARGET = -1


@dataclass(frozen=True)
class DistributionResult:
    """Summary of ``test`` against ``reference`` over every position added."""

    positions: int
    scored_positions: int  # positions that have a next token, i.e. those perplexity is taken over
    reference_perplexity: float
    test_perplexity: float
    mean_kl: float  # KL(reference || test), in nats per position
    top1_agreement: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class DistributionStats:
    """Streaming perplexity, mean KL and top-1 agreement of a ``test`` model against a ``reference`` model.

    Feed it blocks of per-position logits (shape ``(rows, vocab)``); the sums are kept in float64 so block size
    only changes memory use, never the answer.
    """

    def __init__(self) -> None:
        self.positions = 0
        self.scored_positions = 0
        self._reference_nll = 0.0
        self._test_nll = 0.0
        self._kl = 0.0
        self._top1_matches = 0

    def add(self, *, reference: torch.Tensor, test: torch.Tensor, next_tokens: torch.Tensor) -> None:
        """Add logits for ``rows`` positions; ``next_tokens[i]`` is the token that follows position ``i``
        (``NO_TARGET`` when there is none)."""
        if reference.shape != test.shape or reference.ndim != 2 or next_tokens.shape != reference.shape[:1]:
            raise ValueError(
                f"Expected matching (rows, vocab) logits and (rows,) next tokens, got {tuple(reference.shape)}, "
                f"{tuple(test.shape)}, {tuple(next_tokens.shape)}."
            )
        ref_logp = torch.log_softmax(reference.double(), dim=-1)
        test_logp = torch.log_softmax(test.double(), dim=-1)
        self._kl += float((ref_logp.exp() * (ref_logp - test_logp)).sum())
        self._top1_matches += int((reference.argmax(dim=-1) == test.argmax(dim=-1)).sum())
        scored = next_tokens != NO_TARGET
        targets = next_tokens[scored].to(torch.long).unsqueeze(1)
        self._reference_nll -= float(ref_logp[scored].gather(1, targets).sum())
        self._test_nll -= float(test_logp[scored].gather(1, targets).sum())
        self.positions += reference.shape[0]
        self.scored_positions += int(scored.sum())

    def result(self) -> DistributionResult:
        if self.positions == 0 or self.scored_positions == 0:
            raise ValueError("No scored positions were added.")
        return DistributionResult(
            positions=self.positions,
            scored_positions=self.scored_positions,
            reference_perplexity=math.exp(self._reference_nll / self.scored_positions),
            test_perplexity=math.exp(self._test_nll / self.scored_positions),
            mean_kl=self._kl / self.positions,
            top1_agreement=self._top1_matches / self.positions,
        )


# --- reference cache ----------------------------------------------------------------------------------


def _logits_name(kind: str) -> str:
    return f"{kind}.f32"


@dataclass(frozen=True)
class ReferenceLogits:
    """A reference directory: the chunks' token ids plus ``llama.cpp`` logits for them, read lazily.

    The logits files are raw little-endian float32, ``vocab_size`` per position, the chunks' positions in order
    (exactly what ``llama-logits`` writes), so they are memory-mapped and never loaded whole.
    """

    root: Path
    vocab_size: int
    chunks: Chunks
    metadata: dict[str, Any]

    @property
    def total_positions(self) -> int:
        return sum(len(chunk) for chunk in self.chunks)

    def logits(self, kind: str, *, chunk: int, start: int, stop: int) -> torch.Tensor:
        """Float32 logits of positions ``start:stop`` of ``chunk`` from the ``kind`` run, shape ``(rows, vocab)``."""
        base = sum(len(c) for c in self.chunks[:chunk])
        mapped = np.memmap(self.root / _logits_name(kind), dtype="<f4", mode="r").reshape(-1, self.vocab_size)
        return torch.from_numpy(np.array(mapped[base + start : base + stop], dtype=np.float32))


def _expected_bytes(chunks: Chunks, vocab_size: int) -> int:
    return sum(len(c) for c in chunks) * vocab_size * 4


def _file_is_complete(path: Path, chunks: Chunks, vocab_size: int) -> bool:
    return path.is_file() and path.stat().st_size == _expected_bytes(chunks, vocab_size)


def _write_atomic(path: Path, text: str) -> None:
    partial = path.with_name(path.name + ".partial")
    partial.write_text(text, encoding="utf-8")
    os.replace(partial, path)


def ensure_reference(
    root: Path,
    chunks: Chunks,
    *,
    vocab_size: int,
    producer: Producer,
    source: dict[str, Any] | None = None,
    kinds: Sequence[str] = KINDS,
    force: bool = False,
) -> ReferenceLogits:
    """Make ``root`` hold complete reference logits for ``chunks``, running ``producer`` only for what is missing.

    A directory already built for other tokens or another vocabulary is refused (``force`` rebuilds it), so a
    stale cache can never be scored against the wrong text. ``source`` is free-form provenance recorded in
    ``reference.json`` (model, ``llama.cpp`` build, where it ran).
    """
    root.mkdir(parents=True, exist_ok=True)
    meta_path = root / META_NAME
    if meta_path.is_file() and not force:
        existing = json.loads(meta_path.read_text(encoding="utf-8"))
        if tuple(tuple(c) for c in existing["chunks"]) != chunks or existing["vocab_size"] != vocab_size:
            raise ValueError(f"{root} holds a reference for different tokens or vocabulary; pass --force to rebuild.")
    metadata = {
        "format": REFERENCE_FORMAT,
        "vocab_size": vocab_size,
        "chunks": [list(c) for c in chunks],
        "source": source or {},
    }
    _write_atomic(meta_path, json.dumps(metadata, indent=2) + "\n")
    _write_atomic(root / TOKENS_NAME, "".join(" ".join(map(str, c)) + "\n" for c in chunks))
    for kind in kinds:
        target = root / _logits_name(kind)
        if force or not _file_is_complete(target, chunks, vocab_size):
            partial = target.with_name(target.name + ".partial")
            producer(kind, root / TOKENS_NAME, partial)
            if not _file_is_complete(partial, chunks, vocab_size):
                raise RuntimeError(f"{kind} reference run wrote {partial} with an unexpected size.")
            os.replace(partial, target)
    return open_reference(root, kinds=kinds)


def open_reference(root: Path, *, kinds: Sequence[str] = KINDS) -> ReferenceLogits:
    """Open a reference directory, however it was produced, checking every logits file is the right size."""
    meta_path = root / META_NAME
    if not meta_path.is_file():
        raise FileNotFoundError(f"{meta_path} not found: not a reference directory.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata.get("format") != REFERENCE_FORMAT:
        raise ValueError(f"{meta_path} has format {metadata.get('format')!r}, expected {REFERENCE_FORMAT!r}.")
    chunks: Chunks = tuple(tuple(int(t) for t in c) for c in metadata["chunks"])
    vocab_size = int(metadata["vocab_size"])
    for kind in kinds:
        path = root / _logits_name(kind)
        if not path.is_file():
            raise FileNotFoundError(f"{path} is missing from the reference directory.")
        if path.stat().st_size != _expected_bytes(chunks, vocab_size):
            raise ValueError(f"{path} is {path.stat().st_size} bytes, expected {_expected_bytes(chunks, vocab_size)}.")
    return ReferenceLogits(root=root, vocab_size=vocab_size, chunks=chunks, metadata=metadata)


# --- scoring ------------------------------------------------------------------------------------------


@dataclass(frozen=True)
class PairScore:
    """One model's ``test`` logits against the CUDA reference, per chunk and over all chunks together."""

    per_chunk: tuple[DistributionResult, ...]
    overall: DistributionResult

    def to_dict(self) -> dict[str, Any]:
        return {"per_chunk": [c.to_dict() for c in self.per_chunk], "overall": self.overall.to_dict()}

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PairScore:
        return cls(
            per_chunk=tuple(DistributionResult(**c) for c in data["per_chunk"]),
            overall=DistributionResult(**data["overall"]),
        )


@contextmanager
def open_engine(
    model: str | Path | None, *, device: str | None, max_context: int, verify: bool = True, sha256: str | None = None
) -> Iterator[Engine]:
    """Load the GGUF and wrap it in an ``Engine`` the way the headline benchmark does (float32, cached experts)."""
    from qwen4_ssd.engine import Engine
    from qwen4_ssd.loader import load_gguf, resolve_gguf_path

    path = resolve_gguf_path(model, verify=verify, expected_sha256=sha256)
    resolved = device or ("cuda" if torch.cuda.is_available() else "cpu")
    with (
        load_gguf(
            path,
            device=resolved,
            dtype=torch.float32,
            kv_dtype=torch.float32,
            max_seq_len=max_context,
            verify=verify,  # a cached hash makes this free after resolve_gguf_path; the Pinned GGUF can't skip it
            expected_sha256=sha256,
        ) as loaded,
        Engine(loaded, max_seq_len=max_context, kv_dtype=torch.float32) as engine,
    ):
        yield engine


def engine_logits(engine: Engine, ids: Sequence[int], *, window: int = 256) -> Iterator[tuple[int, torch.Tensor]]:
    """Run ``ids`` through a fresh sequence in ``window``-token pieces, yielding ``(start, logits)`` per piece.

    ``logits`` is float32 on the CPU with one row per position. Pieces keep the full-vocabulary logits of a
    4,096-token chunk (4 GB) from ever existing at once.
    """
    engine.reset()
    for start in range(0, len(ids), window):
        rows = engine.prefill(list(ids[start : start + window]), chunk_size=window)
        yield start, rows.detach().to(device="cpu", dtype=torch.float32)


def _next_tokens(chunk: Sequence[int], start: int, stop: int) -> torch.Tensor:
    return torch.tensor([chunk[i + 1] if i + 1 < len(chunk) else NO_TARGET for i in range(start, stop)])


def _score(
    reference: ReferenceLogits,
    test_blocks: Callable[[int], Iterator[tuple[int, torch.Tensor]]],
    *,
    block_rows: int,
) -> PairScore:
    overall = DistributionStats()
    per_chunk: list[DistributionResult] = []
    for index, chunk in enumerate(reference.chunks):
        stats = DistributionStats()
        for start, rows in test_blocks(index):
            for lo in range(0, rows.shape[0], block_rows):
                hi = min(lo + block_rows, rows.shape[0])
                kwargs = {
                    "reference": reference.logits("cuda", chunk=index, start=start + lo, stop=start + hi),
                    "test": rows[lo:hi],
                    "next_tokens": _next_tokens(chunk, start + lo, start + hi),
                }
                stats.add(**kwargs)
                overall.add(**kwargs)
        per_chunk.append(stats.result())
    return PairScore(per_chunk=tuple(per_chunk), overall=overall.result())


def score_engine(engine: Engine, reference: ReferenceLogits, *, window: int = 256, block_rows: int = 32) -> PairScore:
    """Score this engine, free-running over each chunk from an empty sequence, against the CUDA logits."""
    if engine.config.vocab_size != reference.vocab_size:
        raise ValueError(
            f"Engine vocabulary {engine.config.vocab_size} != reference vocabulary {reference.vocab_size}."
        )
    return _score(
        reference, lambda index: engine_logits(engine, reference.chunks[index], window=window), block_rows=block_rows
    )


def score_control(reference: ReferenceLogits, *, block_rows: int = 32, window: int = 256) -> PairScore:
    """Score the ``llama.cpp`` CPU logits against the ``llama.cpp`` CUDA logits (the control)."""

    def cpu_blocks(index: int) -> Iterator[tuple[int, torch.Tensor]]:
        length = len(reference.chunks[index])
        for start in range(0, length, window):
            yield start, reference.logits("cpu", chunk=index, start=start, stop=min(start + window, length))

    return _score(reference, cpu_blocks, block_rows=block_rows)


# --- report -------------------------------------------------------------------------------------------

RULE = "ours.mean_kl <= llama_cpu.mean_kl (both measured from llama.cpp CUDA)"


def _side(score: PairScore, *, kind: str) -> dict[str, Any]:
    side = {
        "perplexity": score.overall.test_perplexity,
        "mean_kl": score.overall.mean_kl,
        "top1_agreement": score.overall.top1_agreement,
        "chunks": [
            {
                "perplexity": c.test_perplexity,
                "mean_kl": c.mean_kl,
                "top1_agreement": c.top1_agreement,
                "positions": c.positions,
            }
            for c in score.per_chunk
        ],
    }
    return {"kind": kind, **side}


def build_report(
    ours: PairScore, control: PairScore, reference: ReferenceLogits, *, model: str, device: str, **extra: Any
) -> dict[str, Any]:
    """Combine the two scores into the JSON report; it passes when our mean KL is no larger than the control's."""
    passed = ours.overall.mean_kl <= control.overall.mean_kl
    return {
        "benchmark": "perplexity-kl",
        "passed": passed,
        "rule": RULE,
        "verdict": "pass: parity claim allowed" if passed else "fail: publish the numbers, do not claim parity",
        "model": model,
        "device": device,
        "tokens": reference.total_positions,
        "chunk_tokens": [len(c) for c in reference.chunks],
        "llama_cuda": {"perplexity": ours.overall.reference_perplexity},
        "ours": _side(ours, kind="this engine"),
        "llama_cpu": _side(control, kind="llama.cpp CPU (control)"),
        "reference_source": reference.metadata.get("source", {}),
        **extra,
    }


# --- wikitext tokens and the llama.cpp run -----------------------------------------------------------

N_CHUNKS = 2
CHUNK_TOKENS = 4096
DEFAULT_REFERENCE_DIR = Path("~/.cache/qwen4_ssd/ppl-kl").expanduser()
DEFAULT_MAX_CONTEXT = 4608  # the headline benchmark's context; one chunk plus slack


def wikitext_chunks(tokenizer: Any, text: str, *, n_chunks: int = N_CHUNKS, chunk_tokens: int = CHUNK_TOKENS) -> Chunks:
    """The first ``n_chunks * chunk_tokens`` tokens of ``text`` (no BOS), cut into ``n_chunks`` pieces.

    Only a prefix of the text is tokenised, cut at a line end, and the last few tokens of that prefix are
    dropped, so a cut mid-word cannot change the tokens we keep.
    """
    needed = n_chunks * chunk_tokens
    guard = 16
    limit = max(65536, needed * 8)
    while True:
        prefix = text[:limit]
        if len(prefix) < len(text) and "\n" in prefix:
            prefix = prefix[: prefix.rindex("\n") + 1]
        ids = tokenizer.encode_segment(prefix)
        if len(prefix) == len(text) or len(ids) >= needed + guard:
            break
        limit *= 2
    if len(prefix) < len(text):
        ids = ids[:-guard]
    if len(ids) < needed:
        raise ValueError(f"The text has only {len(ids)} tokens; {needed} are needed.")
    return tuple(tuple(ids[i * chunk_tokens : (i + 1) * chunk_tokens]) for i in range(n_chunks))


def llama_logits_command(
    binary: Path, model: Path, tokens_txt: Path, out: Path, *, cpu: bool
) -> tuple[list[str], dict[str, str]]:
    """argv and env overrides for one ``llama-logits`` run (the control hides the GPU and passes ``--cpu``)."""
    argv = [str(binary), str(model), str(tokens_txt), str(out)]
    if cpu:
        return [*argv, "--cpu"], {"CUDA_VISIBLE_DEVICES": ""}
    return argv, {}


def llama_logits_producer(model: Path, llama_cpp_dir: Path | None = None) -> Producer:
    """A ``Producer`` that runs the local ``llama.cpp`` build's ``llama-logits`` helper (compiled on first use)."""
    from bench.benchmark import compile_llama_logits, find_llama_cpp_paths, llama_subprocess_env

    paths = find_llama_cpp_paths(llama_cpp_dir)
    binary = compile_llama_logits(paths)

    def produce(kind: str, tokens_txt: Path, out: Path) -> None:
        argv, overrides = llama_logits_command(binary, model, tokens_txt, out, cpu=kind == "cpu")
        env = {**llama_subprocess_env(paths.bin_dir), **overrides}
        proc = subprocess.run(argv, env=env, capture_output=True, text=True, check=False)
        if proc.returncode != 0:
            raise RuntimeError(f"llama-logits ({kind}) failed (rc={proc.returncode}): {proc.stderr.strip()[-1000:]}")

    return produce


# --- command ------------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench.ppl_kl",
        description="Free-running perplexity, mean KL and top-1 agreement against llama.cpp (ADR-0007). "
        "Both steps take the GPU lock themselves: do not wrap them in flock.",
    )
    sub = parser.add_subparsers(dest="command", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("-m", "--model", type=Path, default=None, help="GGUF file (default: the Pinned GGUF).")
    common.add_argument("--reference-dir", type=Path, default=DEFAULT_REFERENCE_DIR, help="Cached reference logits.")
    common.add_argument("--lock-timeout", type=float, default=3600.0, help="Seconds to wait for the GPU lock.")
    common.add_argument("--no-verify", action="store_true", help="Skip SHA-256 check for an unpinned local GGUF.")
    common.add_argument("--sha256", default=None, help="Expected SHA-256 of a local GGUF.")

    ref = sub.add_parser("reference", parents=[common], help="Run llama.cpp CUDA and CPU once and cache their logits.")
    ref.add_argument("--text", type=Path, required=True, help="wikitext-2-raw test file (wiki.test.raw).")
    ref.add_argument("--chunks", type=int, default=N_CHUNKS)
    ref.add_argument("--chunk-tokens", type=int, default=CHUNK_TOKENS)
    ref.add_argument("--llama-cpp-dir", type=Path, default=None, help="llama.cpp build (default: ~/opt/llama.cpp).")
    ref.add_argument("--force", action="store_true", help="Rebuild the cache even if it is complete.")

    cmp_ = sub.add_parser("compare", parents=[common], help="Score this engine and the CPU control; write the report.")
    cmp_.add_argument("--out", type=Path, default=None, help="Write the JSON report here (default: stdout).")
    cmp_.add_argument("--device", default=None, help="Compute device (default: cuda if available).")
    cmp_.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    cmp_.add_argument("--window", type=int, default=256, help="Tokens per prefill piece (bounds logits memory).")
    cmp_.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    cmp_.add_argument("--result-json", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def _reference_command(args: argparse.Namespace, *, lock_path: Path, producer: Producer | None) -> int:
    from qwen4_ssd.loader import resolve_gguf_path
    from qwen4_ssd.tokenizer import load_tokenizer_from_gguf

    path = resolve_gguf_path(args.model, verify=not args.no_verify, expected_sha256=args.sha256)
    tokenizer = load_tokenizer_from_gguf(path)
    chunks = wikitext_chunks(
        tokenizer, args.text.read_text(encoding="utf-8"), n_chunks=args.chunks, chunk_tokens=args.chunk_tokens
    )
    try:
        lock = _take_gpu_lock(lock_path, args.lock_timeout)
    except TimeoutError as exc:
        print(f"ppl_kl: {exc}", file=sys.stderr)
        return 1
    with lock:
        ensure_reference(
            args.reference_dir,
            chunks,
            vocab_size=tokenizer.vocab_size,
            producer=producer or llama_logits_producer(path, args.llama_cpp_dir),
            source={"model": path.name, "text": args.text.name, "tool": "bench.benchmark llama-logits (F16 KV)"},
            force=args.force,
        )
    print(f"ppl_kl: reference logits ready in {args.reference_dir}", file=sys.stderr)
    return 0


def _worker_main(args: argparse.Namespace) -> int:
    from qwen4_ssd.residency import cgroup_memory_max_bytes

    reference = open_reference(args.reference_dir, kinds=("cuda",))
    with open_engine(
        args.model, device=args.device, max_context=args.max_context, verify=not args.no_verify, sha256=args.sha256
    ) as engine:
        ours = score_engine(engine, reference, window=args.window)
        stats = engine.stats()
        result = {
            "ours": ours.to_dict(),
            "cap_bytes": cgroup_memory_max_bytes(),
            "peak_rss_bytes": stats.peak_rss_bytes,
            "peak_vram_bytes": stats.peak_vram_bytes,
            "device": str(engine.device),
            "model": str(args.model) if args.model is not None else "Pinned GGUF",
        }
    args.result_json.write_text(json.dumps(result), encoding="utf-8")
    return 0


def _worker_argv(args: argparse.Namespace, result_json: Path) -> list[str]:
    argv = [
        "systemd-run", "--user", "--scope", "-q",
        "-p", f"MemoryMax={MEMORY_CAP_MB}M", "-p", "MemorySwapMax=0",
        sys.executable, "-m", "bench.ppl_kl", "compare", "--worker", "--result-json", str(result_json),
        "--reference-dir", str(args.reference_dir),
        "--max-context", str(args.max_context), "--window", str(args.window),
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


def _compare_command(args: argparse.Namespace, *, lock_path: Path, runner: Runner) -> int:
    try:
        reference = open_reference(args.reference_dir)
    except (FileNotFoundError, ValueError) as exc:
        print(f"ppl_kl: {exc}", file=sys.stderr)
        return 2
    control = score_control(reference)  # CPU only, from the cached files: no GPU, so no lock

    try:
        lock = _take_gpu_lock(lock_path, args.lock_timeout)
    except TimeoutError as exc:
        print(f"ppl_kl: {exc}", file=sys.stderr)
        return 1
    with lock, tempfile.TemporaryDirectory(prefix="qwen4_ppl_kl_") as tmp:
        result_json = Path(tmp) / "worker.json"
        env = dict(os.environ)
        env.setdefault("XDG_RUNTIME_DIR", f"/run/user/{os.getuid()}")
        rc = runner(_worker_argv(args, result_json), env)
        if rc != 0 or not result_json.is_file():
            print(f"ppl_kl: worker failed (exit {rc}); it may have been killed at the memory cap.", file=sys.stderr)
            return rc or 1
        worker = json.loads(result_json.read_text(encoding="utf-8"))

    reasons = []
    if worker["cap_bytes"] != MEMORY_CAP_BYTES:
        reasons.append(f"memory cap not in force: expected {MEMORY_CAP_BYTES} bytes, worker saw {worker['cap_bytes']}")
    report = build_report(
        PairScore.from_dict(worker["ours"]),
        control,
        reference,
        model=worker["model"],
        device=worker["device"],
        valid=not reasons,
        invalid_reasons=reasons,
        memory_cap_bytes=MEMORY_CAP_BYTES,
        peak_rss_bytes=worker["peak_rss_bytes"],
        peak_vram_bytes=worker["peak_vram_bytes"],
    )
    text = json.dumps(report, indent=2, allow_nan=False) + "\n"
    if args.out is not None:
        args.out.write_text(text, encoding="utf-8")
    else:
        sys.stdout.write(text)
    return 0


def main(
    argv: Sequence[str] | None = None,
    *,
    lock_path: Path = GPU_LOCK_PATH,
    runner: Runner = _run_subprocess,
    producer: Producer | None = None,
) -> int:
    args = build_parser().parse_args(argv)
    if args.command == "reference":
        return _reference_command(args, lock_path=lock_path, producer=producer)
    if args.worker:
        return _worker_main(args)
    return _compare_command(args, lock_path=lock_path, runner=runner)


if __name__ == "__main__":
    raise SystemExit(main())
