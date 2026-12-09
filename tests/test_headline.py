from __future__ import annotations

import fcntl
import json
from pathlib import Path
from typing import Any

import pytest

from bench.headline import (
    GPU_LOCK_PATH,
    HEADLINE_PROMPT_NAMES,
    HeadlinePrompt,
    load_headline_prompts,
    main,
    measure_prompts,
)


def test_eight_committed_prompts_in_fixed_order() -> None:
    prompts = load_headline_prompts()
    assert [p.name for p in prompts] == [
        "coding",
        "story",
        "science_explanation",
        "maths",
        "non_english",
        "multi_turn_dialogue",
        "summarise_paragraph",
        "reasoning_puzzle",
    ]
    assert tuple(p.name for p in prompts) == HEADLINE_PROMPT_NAMES
    for p in prompts:
        assert len(p.turns) % 2 == 1, "turns alternate user/assistant and end on a user turn"
        assert all(t.strip() for t in p.turns)
    multi = next(p for p in prompts if p.name == "multi_turn_dialogue")
    assert len(multi.turns) >= 3


def _tiny_gguf(tmp_path: Path) -> Path:
    from tests.test_tokenizer_cli import _build_tiny_generate_gguf

    path = tmp_path / "tiny.gguf"
    _build_tiny_generate_gguf(path, seed=777, context_length=2048)
    return path


def test_worker_runs_every_prompt_greedy_from_a_cold_expert_cache(tmp_path: Path) -> None:
    gguf = _tiny_gguf(tmp_path)
    repeated = (HeadlinePrompt("a", ("hello there",)), HeadlinePrompt("b", ("hello there",)))

    result = measure_prompts(gguf, prompts=repeated, n_tokens=6, max_context=2048, device="cpu", verify=False)

    first, second = result["prompts"]
    assert [first["name"], second["name"]] == ["a", "b"]
    for entry in (first, second):
        assert len(entry["tokens"]) == 6
        assert all(isinstance(t, int) for t in entry["tokens"])
        assert entry["tok_s"] > 0
        assert entry["prefill_nvme_misses"] > 0  # the prompt started from an empty cache
    # Greedy decoding of the same prompt is deterministic, and the second run started from an empty cache.
    assert first["tokens"] == second["tokens"]
    assert first["prefill_nvme_misses"] == second["prefill_nvme_misses"]


# --- command: battery refusal, lock and cgroup wiring, report ---------------------------------------


def _power(tmp_path: Path, *, online: bool) -> Path:
    root = tmp_path / "power_supply"
    (root / "AC1").mkdir(parents=True)
    (root / "AC1" / "type").write_text("Mains\n")
    (root / "AC1" / "online").write_text("1\n" if online else "0\n")
    return root


def _fake_worker_payload(*, cap_bytes: int | None = 4352 * 1024**2) -> dict[str, Any]:
    prompts = [
        {
            "name": name,
            "prompt_tokens": 40,
            "tokens": [100 + i] * 128,
            "decode_steps": 127,
            "decode_seconds": 127 / (i + 1),
            "tok_s": float(i + 1),
            "vram_hits": 50,
            "ram_hits": 30,
            "nvme_misses": 20,
            "nvme_bytes_read": 2_000_000_000,
            "nvme_read_seconds": 1.0,
            "peak_vram_bytes": 3_000_000_000 + i,
            "peak_rss_bytes": 3_500_000_000 + i,
        }
        for i, name in enumerate(HEADLINE_PROMPT_NAMES)
    ]
    return {
        "model": "/m.gguf",
        "device": "cuda",
        "max_context": 4608,
        "n_tokens": 128,
        "cap_bytes": cap_bytes,
        "decay_half_life": 8.0,
        "prefetch_k": 5,
        "prompts": prompts,
    }


class _FakeRunner:
    """Stands in for the systemd-run subprocess: records argv and whether the GPU lock was held."""

    def __init__(self, lock_path: Path, payload: dict[str, Any]) -> None:
        self.lock_path = lock_path
        self.payload = payload
        self.calls: list[list[str]] = []
        self.lock_was_held = False

    def __call__(self, argv: list[str], env: dict[str, str]) -> int:
        self.calls.append(argv)
        with self.lock_path.open("a") as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.lock_was_held = True
            else:
                fcntl.flock(probe, fcntl.LOCK_UN)
        Path(argv[argv.index("--result-json") + 1]).write_text(json.dumps(self.payload))
        return 0


def _run(tmp_path: Path, *extra: str, online: bool = True, payload: dict[str, Any] | None = None):
    lock = tmp_path / "gpu.lock"
    runner = _FakeRunner(lock, payload or _fake_worker_payload())
    out = tmp_path / "report.json"
    rc = main(["--out", str(out), *extra], power_root=_power(tmp_path, online=online), lock_path=lock, runner=runner)
    report = json.loads(out.read_text()) if out.exists() else None
    return rc, report, runner, lock


def test_command_takes_the_gpu_lock_and_runs_the_worker_in_a_swapless_cap(tmp_path: Path) -> None:
    rc, _, runner, lock = _run(tmp_path)

    assert rc == 0
    (argv,) = runner.calls
    assert argv[:3] == ["systemd-run", "--user", "--scope"]
    assert "MemoryMax=4352M" in argv and "MemorySwapMax=0" in argv
    assert runner.lock_was_held
    with lock.open("a") as probe:  # released afterwards, so the next model job can start
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_report_has_every_headline_field(tmp_path: Path) -> None:
    rc, report, _, _ = _run(tmp_path)

    assert rc == 0 and report is not None
    assert report["valid"] is True and report["invalid_reasons"] == []
    assert report["power"] == {"ac_online": True}
    assert report["memory_cap_bytes"] == 4352 * 1024**2
    assert report["n_tokens"] == 128 and report["max_context"] == 4608
    assert [p["name"] for p in report["prompts"]] == list(HEADLINE_PROMPT_NAMES)
    assert report["prompts"][3]["tokens"] == [103] * 128
    assert report["mean_tok_s"] == pytest.approx(4.5)  # mean of 1..8
    assert report["peak_vram_bytes"] == 3_000_000_007
    assert report["peak_rss_bytes"] == 3_500_000_007
    assert (report["vram_hit_rate"], report["ram_hit_rate"], report["nvme_miss_rate"]) == (0.5, 0.3, 0.2)
    assert report["nvme_gb_s"] == pytest.approx(2.0)


def test_refuses_on_battery_without_taking_the_lock_or_running(tmp_path: Path) -> None:
    rc, report, runner, _ = _run(tmp_path, online=False)

    assert rc == 3
    assert runner.calls == []
    assert report is None


def test_allow_battery_runs_but_marks_the_report_invalid(tmp_path: Path) -> None:
    rc, report, runner, _ = _run(tmp_path, "--allow-battery", online=False)

    assert rc == 0 and report is not None
    assert len(runner.calls) == 1
    assert report["valid"] is False
    assert any("battery" in reason for reason in report["invalid_reasons"])
    assert report["power"] == {"ac_online": False}


def test_report_is_invalid_when_the_cap_was_not_in_force(tmp_path: Path) -> None:
    rc, report, _, _ = _run(tmp_path, payload=_fake_worker_payload(cap_bytes=None))

    assert rc == 0 and report is not None
    assert report["valid"] is False
    assert any("cap" in reason for reason in report["invalid_reasons"])


def test_default_lock_is_the_shared_gpu_lock() -> None:
    assert GPU_LOCK_PATH == Path.home() / ".cache" / "qwen4_ssd" / "gpu.lock"


def test_worker_never_asks_the_loader_to_skip_verification_of_a_pinned_file(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The loader refuses ``verify=False`` for the Pinned GGUF's filename, so the worker must not pass it."""
    import qwen4_ssd.loader as loader
    import qwen4_ssd.tokenizer as tokenizer_mod
    from bench.headline import measure_prompts

    pinned = tmp_path / loader.PINNED_Q4_0_GGUF.filename
    pinned.write_bytes(b"not a real gguf")
    monkeypatch.setattr(loader, "resolve_gguf_path", lambda *args, **kwargs: pinned)
    monkeypatch.setattr(tokenizer_mod, "load_tokenizer_from_gguf", lambda path: object())
    seen: dict[str, Any] = {}

    def spy_load_gguf(path: Path, **kwargs: Any) -> None:
        seen.update(kwargs)
        raise RuntimeError("stop after load_gguf")

    monkeypatch.setattr(loader, "load_gguf", spy_load_gguf)
    with pytest.raises(RuntimeError, match="stop after load_gguf"):
        measure_prompts(pinned, prompts=[], n_tokens=1, max_context=64, device="cpu")

    assert seen.get("verify") is not False


# --- tunable cache settings (#25) -------------------------------------------------------------------


def test_command_passes_decay_half_life_and_prefetch_k_to_the_worker(tmp_path: Path) -> None:
    rc, _, runner, _ = _run(tmp_path, "--decay-half-life", "12.5", "--prefetch-k", "3")

    assert rc == 0
    (argv,) = runner.calls
    assert argv[argv.index("--decay-half-life") + 1] == "12.5"
    assert argv[argv.index("--prefetch-k") + 1] == "3"


def test_command_leaves_the_engine_defaults_alone_when_the_options_are_absent(tmp_path: Path) -> None:
    _, _, runner, _ = _run(tmp_path)

    (argv,) = runner.calls
    assert "--decay-half-life" not in argv and "--prefetch-k" not in argv


def test_report_records_the_cache_settings_the_worker_ran_with(tmp_path: Path) -> None:
    payload = {**_fake_worker_payload(), "decay_half_life": 12.5, "prefetch_k": 3}
    _, report, _, _ = _run(tmp_path, "--decay-half-life", "12.5", "--prefetch-k", "3", payload=payload)

    assert report is not None
    assert report["decay_half_life"] == 12.5 and report["prefetch_k"] == 3


def test_worker_gives_the_engine_the_requested_half_life_and_prefetch_k(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qwen4_ssd.engine as engine_mod

    seen: dict[str, Any] = {}

    def spy_engine(model: Any, **kwargs: Any) -> None:
        seen.update(kwargs)
        raise RuntimeError("stop after Engine")

    monkeypatch.setattr(engine_mod, "Engine", spy_engine)
    gguf = _tiny_gguf(tmp_path)
    with pytest.raises(RuntimeError, match="stop after Engine"):
        measure_prompts(
            gguf, prompts=[], n_tokens=2, max_context=2048, device="cpu", verify=False,
            decay_half_life=12.5, prefetch_k=3,
        )  # fmt: skip

    assert seen["decay_half_life"] == 12.5 and seen["prefetch_k"] == 3
