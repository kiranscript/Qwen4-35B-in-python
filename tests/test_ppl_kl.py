"""Free-running perplexity / KL comparison (#28): metrics, reference cache, Tiny-config comparison, command."""

from __future__ import annotations

import fcntl
import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from bench.ppl_kl import (
    NO_TARGET,
    DistributionResult,
    DistributionStats,
    PairScore,
    ReferenceLogits,
    build_report,
    engine_logits,
    ensure_reference,
    llama_logits_command,
    main,
    open_engine,
    open_reference,
    score_control,
    score_engine,
    wikitext_chunks,
)

# --- metrics on small synthetic logits (expected values are worked by hand) ---------------------------


def test_uniform_prediction_has_perplexity_equal_to_vocab_size() -> None:
    stats = DistributionStats()
    uniform = torch.zeros(3, 4)
    stats.add(reference=uniform, test=uniform, next_tokens=torch.tensor([0, 2, 3]))

    result = stats.result()
    assert result.positions == 3
    assert result.reference_perplexity == pytest.approx(4.0)
    assert result.test_perplexity == pytest.approx(4.0)
    assert result.mean_kl == pytest.approx(0.0, abs=1e-9)
    assert result.top1_agreement == 1.0


def test_kl_is_taken_from_the_reference_to_the_test_distribution() -> None:
    # reference is uniform over 2 tokens; test puts 3/4 and 1/4: KL(ref || test) = 0.5*ln(2/3) + 0.5*ln(2).
    stats = DistributionStats()
    stats.add(
        reference=torch.zeros(1, 2),
        test=torch.tensor([[math.log(3.0), 0.0]]),
        next_tokens=torch.tensor([0]),
    )

    result = stats.result()
    assert result.mean_kl == pytest.approx(0.5 * math.log(4.0 / 3.0))
    assert result.test_perplexity == pytest.approx(4.0 / 3.0)  # target 0 has probability 3/4
    assert result.reference_perplexity == pytest.approx(2.0)


def test_top1_agreement_counts_matching_argmax_rows() -> None:
    stats = DistributionStats()
    reference = torch.tensor([[2.0, 0.0, 0.0], [0.0, 5.0, 0.0], [0.0, 0.0, 1.0], [3.0, 0.0, 0.0]])
    test = torch.tensor([[0.0, 3.0, 0.0], [0.0, 4.0, 0.0], [0.0, 0.0, 9.0], [1.0, 0.0, 2.0]])
    stats.add(reference=reference, test=test, next_tokens=torch.tensor([0, 1, 2, 0]))

    assert stats.result().top1_agreement == 0.5  # rows 1 and 2 agree; rows 0 and 3 do not


def test_blocks_accumulate_to_the_same_result_as_one_call() -> None:
    generator = torch.Generator().manual_seed(0)
    reference = torch.randn(10, 32, generator=generator)
    test = reference + 0.3 * torch.randn(10, 32, generator=generator)
    targets = torch.randint(0, 32, (10,), generator=generator)

    whole = DistributionStats()
    whole.add(reference=reference, test=test, next_tokens=targets)
    parts = DistributionStats()
    for start in range(0, 10, 3):
        parts.add(
            reference=reference[start : start + 3], test=test[start : start + 3], next_tokens=targets[start : start + 3]
        )

    assert parts.result().mean_kl == pytest.approx(whole.result().mean_kl)
    assert parts.result().test_perplexity == pytest.approx(whole.result().test_perplexity)
    assert parts.result().positions == whole.result().positions == 10


def test_a_position_without_a_next_token_counts_for_kl_and_top1_but_not_perplexity() -> None:
    stats = DistributionStats()
    reference = torch.tensor([[1.0, 0.0], [0.0, 1.0]])
    test = torch.zeros(2, 2)
    stats.add(reference=reference, test=test, next_tokens=torch.tensor([1, NO_TARGET]))

    result = stats.result()
    assert (result.positions, result.scored_positions) == (2, 1)
    assert result.test_perplexity == pytest.approx(2.0)  # only row 0 is scored, uniform over 2 tokens
    assert result.reference_perplexity == pytest.approx(1.0 + math.e)  # p_ref(token 1 | row 0) = 1/(1+e)


# --- reference cache --------------------------------------------------------------------------------


def _write_logits(path: Path, rows: np.ndarray) -> None:
    path.write_bytes(np.ascontiguousarray(rows, dtype="<f4").tobytes())


class _CountingProducer:
    """Stands in for the llama-logits runs: writes synthetic logits and records every call."""

    def __init__(self, vocab: int, *, seed: int = 0) -> None:
        self.vocab = vocab
        self.rng = np.random.default_rng(seed)
        self.calls: list[str] = []

    def __call__(self, kind: str, tokens_txt: Path, out: Path) -> None:
        self.calls.append(kind)
        rows = sum(len(line.split()) for line in tokens_txt.read_text().splitlines() if line.strip())
        _write_logits(out, self.rng.standard_normal((rows, self.vocab)))


CHUNKS = ((3, 1, 4, 1, 5, 9), (2, 6, 5, 3, 5, 8))


def test_reference_logits_are_produced_once_and_reused(tmp_path: Path) -> None:
    producer = _CountingProducer(vocab=16)

    first = ensure_reference(tmp_path, CHUNKS, vocab_size=16, producer=producer)
    again = ensure_reference(tmp_path, CHUNKS, vocab_size=16, producer=producer)

    assert producer.calls == ["cuda", "cpu"]  # the second call found both files and ran nothing
    assert (tmp_path / "tokens.txt").read_text() == "3 1 4 1 5 9\n2 6 5 3 5 8\n"
    assert first.chunks == again.chunks == CHUNKS
    cuda_rows = again.logits("cuda", chunk=1, start=2, stop=5)
    assert cuda_rows.shape == (3, 16) and cuda_rows.dtype == torch.float32
    expected = np.fromfile(tmp_path / "cuda.f32", dtype="<f4").reshape(12, 16)[6 + 2 : 6 + 5]  # chunk 1 starts at row 6
    assert torch.equal(cuda_rows, torch.from_numpy(expected))


def test_a_truncated_reference_file_is_rebuilt(tmp_path: Path) -> None:
    producer = _CountingProducer(vocab=16)
    ensure_reference(tmp_path, CHUNKS, vocab_size=16, producer=producer)
    (tmp_path / "cpu.f32").write_bytes(b"\0" * 10)  # an interrupted copy
    producer.calls.clear()

    ensure_reference(tmp_path, CHUNKS, vocab_size=16, producer=producer)

    assert producer.calls == ["cpu"]
    assert (tmp_path / "cpu.f32").stat().st_size == 12 * 16 * 4


def test_a_cache_built_for_other_tokens_is_refused_unless_forced(tmp_path: Path) -> None:
    producer = _CountingProducer(vocab=16)
    ensure_reference(tmp_path, CHUNKS, vocab_size=16, producer=producer)
    other = ((7, 7, 7),)

    with pytest.raises(ValueError, match="different tokens"):
        ensure_reference(tmp_path, other, vocab_size=16, producer=producer)
    producer.calls.clear()
    ensure_reference(tmp_path, other, vocab_size=16, producer=producer, force=True)
    assert producer.calls == ["cuda", "cpu"]


def test_a_directory_made_elsewhere_opens_without_the_producer(tmp_path: Path) -> None:
    """A Kaggle run ships reference.json + cuda.f32 + cpu.f32; ``open_reference`` needs nothing else."""
    ensure_reference(tmp_path, CHUNKS, vocab_size=16, producer=_CountingProducer(vocab=16))

    reference = open_reference(tmp_path)

    assert reference.chunks == CHUNKS and reference.vocab_size == 16
    assert reference.logits("cpu", chunk=0, start=0, stop=6).shape == (6, 16)


def test_opening_a_directory_with_a_missing_file_says_which(tmp_path: Path) -> None:
    ensure_reference(tmp_path, CHUNKS, vocab_size=16, producer=_CountingProducer(vocab=16))
    (tmp_path / "cuda.f32").unlink()

    with pytest.raises(FileNotFoundError, match="cuda.f32"):
        open_reference(tmp_path)


# --- our engine against the cached reference, on a Tiny config GGUF -------------------------------------


@pytest.fixture(scope="module")
def tiny_gguf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    from tests.test_tokenizer_cli import _build_tiny_generate_gguf

    path = tmp_path_factory.mktemp("tiny") / "tiny.gguf"
    _build_tiny_generate_gguf(path, seed=777, context_length=256)
    return path


TINY_CHUNKS = (
    tuple(int(t) for t in np.random.default_rng(1).integers(4, 200, 20)),
    tuple(int(t) for t in np.random.default_rng(2).integers(4, 200, 20)),
)


def _engine_logits_file(tiny_gguf: Path, out: Path, *, noise: float = 0.0, seed: int = 0) -> None:
    """Write this engine's own logits for TINY_CHUNKS in the llama-logits layout, optionally perturbed."""
    rng = np.random.default_rng(seed)
    with open_engine(tiny_gguf, device="cpu", max_context=256, verify=False) as engine:
        with out.open("wb") as handle:
            for chunk in TINY_CHUNKS:
                for _, rows in engine_logits(engine, chunk, window=7):
                    values = rows.numpy() + noise * rng.standard_normal(rows.shape)
                    handle.write(np.ascontiguousarray(values, dtype="<f4").tobytes())


def _tiny_reference(tmp_path: Path, tiny_gguf: Path, *, cuda_noise: float, cpu_noise: float) -> ReferenceLogits:
    def producer(kind: str, tokens_txt: Path, out: Path) -> None:
        if kind == "cuda":
            _engine_logits_file(tiny_gguf, out, noise=cuda_noise, seed=11)
        else:
            _engine_logits_file(tiny_gguf, out, noise=cpu_noise, seed=12)

    vocab = _tiny_vocab(tiny_gguf)
    return ensure_reference(tmp_path / "ref", TINY_CHUNKS, vocab_size=vocab, producer=producer)


def _tiny_vocab(tiny_gguf: Path) -> int:
    with open_engine(tiny_gguf, device="cpu", max_context=256, verify=False) as engine:
        return int(engine.config.vocab_size)


def test_an_engine_matching_the_cuda_reference_beats_a_noisy_cpu_control(tmp_path: Path, tiny_gguf: Path) -> None:
    reference = _tiny_reference(tmp_path, tiny_gguf, cuda_noise=0.0, cpu_noise=0.5)

    with open_engine(tiny_gguf, device="cpu", max_context=256, verify=False) as engine:
        ours = score_engine(engine, reference, window=5, block_rows=4)
    control = score_control(reference, block_rows=4)

    assert ours.overall.positions == control.overall.positions == 40
    assert ours.overall.scored_positions == 38  # the last position of each chunk has no next token
    assert ours.overall.mean_kl == pytest.approx(0.0, abs=1e-6)
    assert ours.overall.top1_agreement == 1.0
    assert ours.overall.test_perplexity == pytest.approx(ours.overall.reference_perplexity, rel=1e-5)
    assert control.overall.mean_kl > 1e-3
    assert [c.positions for c in ours.per_chunk] == [20, 20]


def test_an_engine_worse_than_the_cpu_control_fails(tmp_path: Path, tiny_gguf: Path) -> None:
    """llama.cpp CPU reproduces CUDA exactly (control KL 0) while our engine differs from both: that must fail."""

    def producer(kind: str, tokens_txt: Path, out: Path) -> None:
        _engine_logits_file(tiny_gguf, out, noise=0.5, seed=11)  # CPU and CUDA runs are the same noisy logits

    reference = ensure_reference(tmp_path / "ref", TINY_CHUNKS, vocab_size=_tiny_vocab(tiny_gguf), producer=producer)

    with open_engine(tiny_gguf, device="cpu", max_context=256, verify=False) as engine:
        ours = score_engine(engine, reference, window=5, block_rows=4)
    control = score_control(reference, block_rows=4)

    assert control.overall.mean_kl == pytest.approx(0.0, abs=1e-9)
    assert ours.overall.mean_kl > 1e-3
    assert build_report(ours, control, reference, model="tiny.gguf", device="cpu")["passed"] is False


def _result(mean_kl: float, *, test_ppl: float = 5.0, top1: float = 0.9) -> DistributionResult:
    return DistributionResult(
        positions=8190,
        scored_positions=8188,
        reference_perplexity=5.0,
        test_perplexity=test_ppl,
        mean_kl=mean_kl,
        top1_agreement=top1,
    )


def _score_of(mean_kl: float, **kwargs: float) -> PairScore:
    return PairScore(
        per_chunk=(_result(mean_kl, **kwargs), _result(mean_kl, **kwargs)), overall=_result(mean_kl, **kwargs)
    )


def _reference_stub(tmp_path: Path) -> ReferenceLogits:
    return ReferenceLogits(root=tmp_path, vocab_size=16, chunks=CHUNKS, metadata={"source": {"where": "kaggle"}})


def test_report_passes_when_our_mean_kl_is_no_larger_than_the_cpu_controls(tmp_path: Path) -> None:
    ref = _reference_stub(tmp_path)

    better = build_report(_score_of(0.010), _score_of(0.020), ref, model="m.gguf", device="cuda")
    equal = build_report(_score_of(0.020), _score_of(0.020), ref, model="m.gguf", device="cuda")
    worse = build_report(_score_of(0.021), _score_of(0.020), ref, model="m.gguf", device="cuda")

    assert (better["passed"], equal["passed"], worse["passed"]) == (True, True, False)


def test_report_has_perplexities_mean_kl_top1_and_the_verdict(tmp_path: Path) -> None:
    report = build_report(
        _score_of(0.010, test_ppl=5.2, top1=0.97),
        _score_of(0.020, test_ppl=5.1, top1=0.99),
        _reference_stub(tmp_path),
        model="m.gguf",
        device="cuda",
    )

    assert report["benchmark"] == "perplexity-kl"
    assert report["rule"] == "ours.mean_kl <= llama_cpu.mean_kl (both measured from llama.cpp CUDA)"
    assert report["tokens"] == 12 and report["chunk_tokens"] == [6, 6]
    assert report["llama_cuda"]["perplexity"] == 5.0
    assert report["ours"]["perplexity"] == 5.2 and report["ours"]["mean_kl"] == 0.010
    assert report["ours"]["top1_agreement"] == 0.97
    assert report["llama_cpu"]["perplexity"] == 5.1 and report["llama_cpu"]["mean_kl"] == 0.020
    assert report["llama_cpu"]["top1_agreement"] == 0.99
    assert len(report["ours"]["chunks"]) == 2 and report["ours"]["chunks"][0]["mean_kl"] == 0.010
    assert report["reference_source"] == {"where": "kaggle"}
    assert report["model"] == "m.gguf" and report["device"] == "cuda"
    json.dumps(report, allow_nan=False)  # serialisable, no NaNs


# --- the command ------------------------------------------------------------------------------------


def test_wikitext_chunks_are_the_first_tokens_of_the_text_in_fixed_size_pieces(tiny_gguf: Path) -> None:
    from qwen4_ssd.tokenizer import load_tokenizer_from_gguf

    tokenizer = load_tokenizer_from_gguf(tiny_gguf)
    text = " = Robert Boulter = \n Robert Boulter is an English film actor . \n" * 20

    chunks = wikitext_chunks(tokenizer, text, n_chunks=2, chunk_tokens=12)

    everything = tokenizer.encode_segment(text)
    assert [len(c) for c in chunks] == [12, 12]
    assert chunks[0] + chunks[1] == tuple(everything[:24])


def test_wikitext_chunks_refuse_a_text_that_is_too_short(tiny_gguf: Path) -> None:
    from qwen4_ssd.tokenizer import load_tokenizer_from_gguf

    with pytest.raises(ValueError, match="only .* tokens"):
        wikitext_chunks(load_tokenizer_from_gguf(tiny_gguf), "tiny", n_chunks=2, chunk_tokens=12)


def test_llama_logits_command_runs_cpu_control_with_cuda_hidden(tmp_path: Path) -> None:
    cuda_argv, cuda_env = llama_logits_command(
        Path("/bin/llama-logits"), Path("m.gguf"), Path("t.txt"), Path("o"), cpu=False
    )
    cpu_argv, cpu_env = llama_logits_command(
        Path("/bin/llama-logits"), Path("m.gguf"), Path("t.txt"), Path("o"), cpu=True
    )

    assert cuda_argv == ["/bin/llama-logits", "m.gguf", "t.txt", "o"] and "CUDA_VISIBLE_DEVICES" not in cuda_env
    assert cpu_argv == ["/bin/llama-logits", "m.gguf", "t.txt", "o", "--cpu"] and cpu_env == {
        "CUDA_VISIBLE_DEVICES": ""
    }


def _lock_held(lock_path: Path) -> bool:
    with lock_path.open("a") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(probe, fcntl.LOCK_UN)
        return False


def test_reference_command_caches_tokens_and_logits_under_the_gpu_lock(tmp_path: Path, tiny_gguf: Path) -> None:
    text = tmp_path / "wiki.test.raw"
    text.write_text(" = Robert Boulter = \n Robert Boulter is an English film actor . \n" * 20)
    lock = tmp_path / "gpu.lock"
    producer = _CountingProducer(vocab=_tiny_vocab(tiny_gguf))
    held: list[bool] = []

    def spy(kind: str, tokens_txt: Path, out: Path) -> None:
        held.append(_lock_held(lock))
        producer(kind, tokens_txt, out)

    argv = [
        "reference",
        "-m",
        str(tiny_gguf),
        "--no-verify",
        "--text",
        str(text),
        "--reference-dir",
        str(tmp_path / "ref"),
    ]
    argv += ["--chunks", "2", "--chunk-tokens", "12"]
    assert main(argv, lock_path=lock, producer=spy) == 0
    assert main(argv, lock_path=lock, producer=spy) == 0  # a rerun finds the cache

    assert producer.calls == ["cuda", "cpu"] and held == [True, True]
    reference = open_reference(tmp_path / "ref")
    assert [len(c) for c in reference.chunks] == [12, 12]
    assert not _lock_held(lock)


class _FakeWorker:
    """Stands in for the systemd-run subprocess of ``compare``."""

    def __init__(self, lock_path: Path, ours: PairScore, cap_bytes: int | None = 4352 * 1024**2) -> None:
        self.lock_path, self.ours, self.cap_bytes = lock_path, ours, cap_bytes
        self.calls: list[list[str]] = []
        self.lock_was_held = False

    def __call__(self, argv: list[str], env: dict[str, str]) -> int:
        self.calls.append(argv)
        self.lock_was_held = _lock_held(self.lock_path)
        payload = {
            "ours": self.ours.to_dict(),
            "cap_bytes": self.cap_bytes,
            "peak_rss_bytes": 3_000_000_000,
            "peak_vram_bytes": 2_000_000_000,
            "device": "cuda",
            "model": "/m.gguf",
        }
        Path(argv[argv.index("--result-json") + 1]).write_text(json.dumps(payload))
        return 0


def _compare(tmp_path: Path, ours: PairScore, *, cap_bytes: int | None = 4352 * 1024**2):
    ensure_reference(tmp_path / "ref", CHUNKS, vocab_size=16, producer=_CountingProducer(vocab=16))
    lock = tmp_path / "gpu.lock"
    worker = _FakeWorker(lock, ours, cap_bytes)
    out = tmp_path / "report.json"
    rc = main(["compare", "--reference-dir", str(tmp_path / "ref"), "--out", str(out)], lock_path=lock, runner=worker)
    return rc, (json.loads(out.read_text()) if out.exists() else None), worker, lock


def test_compare_command_runs_our_side_in_a_swapless_cap_behind_the_lock(tmp_path: Path) -> None:
    rc, report, worker, lock = _compare(tmp_path, _score_of(0.0))

    assert rc == 0 and report is not None
    (argv,) = worker.calls
    assert argv[:3] == ["systemd-run", "--user", "--scope"]
    assert "MemoryMax=4352M" in argv and "MemorySwapMax=0" in argv
    assert worker.lock_was_held and not _lock_held(lock)
    assert report["valid"] is True and report["memory_cap_bytes"] == 4352 * 1024**2
    assert report["peak_rss_bytes"] == 3_000_000_000 and report["peak_vram_bytes"] == 2_000_000_000


def test_compare_command_scores_the_cached_cpu_control_itself(tmp_path: Path) -> None:
    """The control (llama.cpp CPU vs CUDA) is computed from the cached files; random files differ a lot."""
    rc_pass, passing, _, _ = _compare(tmp_path / "a", _score_of(0.0))
    rc_fail, failing, _, _ = _compare(tmp_path / "b", _score_of(1e9))

    assert rc_pass == rc_fail == 0 and passing is not None and failing is not None
    assert passing["llama_cpu"]["mean_kl"] > 0.1  # two independent random logit sets
    assert passing["passed"] is True and failing["passed"] is False


def test_compare_report_is_invalid_when_the_cap_was_not_in_force(tmp_path: Path) -> None:
    rc, report, _, _ = _compare(tmp_path, _score_of(0.0), cap_bytes=None)

    assert rc == 0 and report is not None
    assert report["valid"] is False and any("cap" in reason for reason in report["invalid_reasons"])


def test_compare_refuses_a_missing_reference_directory_without_taking_the_lock(tmp_path: Path) -> None:
    lock = tmp_path / "gpu.lock"
    worker = _FakeWorker(lock, _score_of(0.0))

    rc = main(["compare", "--reference-dir", str(tmp_path / "nope")], lock_path=lock, runner=worker)

    assert rc == 2 and worker.calls == []


def test_open_engine_leaves_verification_to_the_loader(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """The loader refuses ``verify=False`` for the Pinned GGUF, so ``open_engine`` must not force it."""
    seen: dict[str, object] = {}

    class Stop(Exception):
        pass

    def fake_load(path: Path, **kwargs: object) -> None:
        seen.update(kwargs)
        raise Stop

    monkeypatch.setattr("qwen4_ssd.loader.resolve_gguf_path", lambda *_args, **_kwargs: tmp_path / "model.gguf")
    monkeypatch.setattr("qwen4_ssd.loader.load_gguf", fake_load)
    with pytest.raises(Stop), open_engine(None, device="cpu", max_context=256):
        pass
    assert seen["verify"] is True
