"""Seam 3 for #29: the llama.cpp Baseline / Tuned baseline commands, driven with fakes (no llama.cpp, no GPU)."""

from __future__ import annotations

import fcntl
import json
from pathlib import Path
from typing import Any

import pytest

from bench.headline import HEADLINE_PROMPT_NAMES
from bench.llama_headline import BASELINE_FLAGS, TUNED_FLAGS, main, measure_llama_prompts

CAP = 4352 * 1024**2


def _power(tmp_path: Path, *, online: bool) -> Path:
    root = tmp_path / "power_supply"
    (root / "AC1").mkdir(parents=True)
    (root / "AC1" / "type").write_text("Mains\n")
    (root / "AC1" / "online").write_text("1\n" if online else "0\n")
    return root


def _prepared() -> dict[str, Any]:
    """What the unlocked preparation step hands the worker: the model, the helper tool and tokenised prompts."""
    return {
        "model": "/m.gguf",
        "helper": "/cache/llama_headline_x86_64_abc",
        "helper_env": {"LD_LIBRARY_PATH": "/llama/build/bin", "QWEN4_LLAMA_BACKEND_DIR": "/llama/build/bin"},
        "llama_cpp_dir": "/llama",
        "helper_sha256": "f" * 64,
        "prompts": [{"name": name, "tokens": [1, 2, 3 + i]} for i, name in enumerate(HEADLINE_PROMPT_NAMES)],
    }


def _worker_payload(*, cap_bytes: int | None = CAP) -> dict[str, Any]:
    prompts = [
        {
            "name": name,
            "prompt_tokens": 3,
            "tokens": [100 + i] * 128,
            "prefill_seconds": 2.0,
            "decode_steps": 127,
            "decode_seconds": 127 / (i + 1),
            "tok_s": float(i + 1),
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


class _Harness:
    def __init__(self, tmp_path: Path, payload: dict[str, Any] | None = None) -> None:
        self.tmp_path = tmp_path
        self.lock = tmp_path / "gpu.lock"
        self.runner = _FakeRunner(self.lock, payload or _worker_payload())
        self.prepare_calls: list[list[str]] = []
        self.lock_held_while_preparing: list[bool] = []

    def _prepare(self, argv: list[str]) -> dict[str, Any]:
        self.prepare_calls.append(argv)
        self.lock_held_while_preparing.append(_lock_is_held(self.lock))
        return _prepared()

    def run(self, *args: str, online: bool = True) -> tuple[int, dict[str, Any] | None]:
        out = self.tmp_path / "report.json"
        rc = main(
            [*args, "--out", str(out)],
            power_root=_power(self.tmp_path, online=online),
            lock_path=self.lock,
            runner=self.runner,
            prepare=self._prepare,
        )
        return rc, json.loads(out.read_text()) if out.exists() else None


def _run(tmp_path: Path, *args: str) -> tuple[int, dict[str, Any] | None]:
    tmp_path.mkdir(exist_ok=True)
    return _Harness(tmp_path).run(*args)


def _lock_is_held(lock: Path) -> bool:
    with lock.open("a") as probe:
        try:
            fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
        fcntl.flock(probe, fcntl.LOCK_UN)
        return False


@pytest.mark.parametrize("which", ["baseline", "tuned"])
def test_command_takes_the_gpu_lock_and_runs_the_worker_in_a_swapless_cap(tmp_path: Path, which: str) -> None:
    h = _Harness(tmp_path)

    rc, _ = h.run(which)

    assert rc == 0
    (argv,) = h.runner.calls
    assert argv[:3] == ["systemd-run", "--user", "--scope"]
    assert "MemoryMax=4352M" in argv and "MemorySwapMax=0" in argv
    assert h.runner.lock_was_held
    assert not _lock_is_held(h.lock)  # released afterwards, so the next model job can start
    assert h.lock_held_while_preparing == [False]  # tokenising and compiling do not hold up the GPU


@pytest.mark.parametrize("which", ["baseline", "tuned"])
def test_report_has_the_headline_format(tmp_path: Path, which: str) -> None:
    rc, report = _run(tmp_path, which)

    assert rc == 0 and report is not None
    assert report["benchmark"] == "headline"
    assert report["valid"] is True and report["invalid_reasons"] == []
    assert report["power"] == {"ac_online": True}
    assert report["memory_cap_bytes"] == CAP
    assert report["n_tokens"] == 128 and report["max_context"] == 4608
    assert [p["name"] for p in report["prompts"]] == list(HEADLINE_PROMPT_NAMES)
    assert report["prompts"][3]["tokens"] == [103] * 128
    assert report["mean_tok_s"] == pytest.approx(4.5)  # mean of 1..8
    assert report["peak_vram_bytes"] == 3_000_000_007
    assert report["peak_rss_bytes"] == 3_500_000_007


def test_expert_cache_fields_are_null_because_llama_cpp_has_no_expert_cache(tmp_path: Path) -> None:
    _, report = _run(tmp_path, "baseline")

    assert report is not None
    for key in ("vram_hit_rate", "ram_hit_rate", "nvme_miss_rate", "nvme_gb_s"):
        assert report[key] is None
    assert all(p["vram_hit_rate"] is None for p in report["prompts"])


def test_baseline_keeps_every_expert_on_the_cpu_and_tuned_keeps_three_layers_of_experts_on_the_gpu(
    tmp_path: Path,
) -> None:
    _, base = _run(tmp_path / "a", "baseline")
    _, tuned = _run(tmp_path / "b", "tuned")

    assert base is not None and tuned is not None
    assert base["engine"] == "llama.cpp" and base["baseline"] == "baseline"
    assert base["llama_cpp"]["flags"] == list(BASELINE_FLAGS)
    assert tuned["baseline"] == "tuned"
    flags = tuned["llama_cpp"]["flags"]
    assert flags == list(TUNED_FLAGS)
    override = flags[flags.index("-ot") + 1]
    assert override == r"blk\.([3-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps\.weight=CPU"
    assert flags[flags.index("-ngl") + 1] == "99"
    # With no offload flags the 19 GiB of expert weights are sent to the 4 GiB GPU and llama.cpp runs out of memory,
    # so the Baseline is the lightest setting that loads: everything on the GPU except the experts.
    assert BASELINE_FLAGS[BASELINE_FLAGS.index("-ot") + 1] == r"\.ffn_(gate|up|down)_exps\.weight=CPU"
    assert BASELINE_FLAGS[BASELINE_FLAGS.index("-ngl") + 1] == "99"


def test_report_records_the_exact_commands(tmp_path: Path) -> None:
    _, report = _run(tmp_path, "tuned")

    assert report is not None
    llama = report["llama_cpp"]
    assert llama["llama_cpp_dir"] == "/llama"
    assert llama["helper_sha256"] == "f" * 64
    command = llama["command"]
    assert command[0] == "/cache/llama_headline_x86_64_abc"
    assert command[command.index("-m") + 1] == "/m.gguf"
    assert command[command.index("-c") + 1] == "4608"
    assert command[command.index("-n") + 1] == "128"
    assert command[command.index("--tokens") + 1] == "<prompt tokens file>"
    assert all(flag in command for flag in TUNED_FLAGS)
    assert llama["cgroup_command"][:3] == ["systemd-run", "--user", "--scope"]
    assert "MemoryMax=4352M" in llama["cgroup_command"]
    assert llama["prompts_sha256"]


def test_refuses_on_battery_without_preparing_taking_the_lock_or_running(tmp_path: Path) -> None:
    h = _Harness(tmp_path)

    rc, report = h.run("baseline", online=False)

    assert rc == 3
    assert h.runner.calls == [] and h.prepare_calls == []
    assert report is None


def test_allow_battery_runs_but_marks_the_report_invalid(tmp_path: Path) -> None:
    h = _Harness(tmp_path)

    rc, report = h.run("baseline", "--allow-battery", online=False)

    assert rc == 0 and report is not None
    assert report["valid"] is False
    assert any("battery" in reason for reason in report["invalid_reasons"])


def test_report_is_invalid_when_the_cap_was_not_in_force(tmp_path: Path) -> None:
    _, report = _Harness(tmp_path, _worker_payload(cap_bytes=None)).run("tuned")

    assert report is not None and report["valid"] is False
    assert any("cap" in reason for reason in report["invalid_reasons"])


# --- worker: one cold helper process per prompt ----------------------------------------------------


def _fake_helper(calls: list[tuple[list[str], str]], *, fail_on: int | None = None) -> Any:
    def run(argv: list[str], env: Any) -> tuple[int, str, str, int]:
        calls.append((argv, Path(argv[argv.index("--tokens") + 1]).read_text()))
        if fail_on is not None and len(calls) == fail_on:
            return 137, "", "CUDA out of memory", 0
        steps = 127
        out = {"tokens": [7] * 128, "prefill_seconds": 1.5, "decode_seconds": steps / 2.0, "decode_steps": steps}
        return 0, json.dumps({**out, "peak_vram_bytes": 123}), "", 900

    return run


def test_worker_runs_each_prompt_in_a_cold_helper_with_the_flags(tmp_path: Path) -> None:
    calls: list[tuple[list[str], str]] = []
    dropped: list[Path] = []

    result = measure_llama_prompts(_prepared(), TUNED_FLAGS, run_helper=_fake_helper(calls), drop_cache=dropped.append)

    assert [p["name"] for p in result["prompts"]] == list(HEADLINE_PROMPT_NAMES)
    assert dropped == [Path("/m.gguf")] * 8  # evicted before every prompt, never in between
    assert [text for _, text in calls][:2] == ["1 2 3\n", "1 2 4\n"]
    argv = calls[0][0]
    assert argv[argv.index("-n") + 1] == "128" and argv[argv.index("-c") + 1] == "4608"
    assert argv[-len(TUNED_FLAGS) :] == list(TUNED_FLAGS)
    first = result["prompts"][0]
    assert first["tok_s"] == pytest.approx(2.0)
    assert first["decode_steps"] == 127 and first["peak_rss_bytes"] == 900 and first["peak_vram_bytes"] == 123
    assert result["error"] is None


def test_a_failing_helper_ends_the_run_and_the_report_says_why(tmp_path: Path) -> None:
    calls: list[tuple[list[str], str]] = []
    result = measure_llama_prompts(
        _prepared(), BASELINE_FLAGS, run_helper=_fake_helper(calls, fail_on=2), drop_cache=lambda _: None
    )

    assert len(calls) == 2 and len(result["prompts"]) == 1
    assert "CUDA out of memory" in result["error"]

    report = _Harness(tmp_path, result).run("baseline")
    assert report[0] == 4 and report[1] is not None
    assert report[1]["valid"] is False
    assert any("CUDA out of memory" in reason for reason in report[1]["invalid_reasons"])
    assert len(report[1]["prompts"]) == 1


def test_a_baseline_that_cannot_load_gives_an_empty_invalid_report(tmp_path: Path) -> None:
    result = measure_llama_prompts(
        _prepared(), BASELINE_FLAGS, run_helper=_fake_helper([], fail_on=1), drop_cache=lambda _: None
    )

    rc, report = _Harness(tmp_path, result).run("baseline")

    assert rc == 4 and report is not None
    assert report["valid"] is False and report["prompts"] == [] and report["mean_tok_s"] is None
    assert report["llama_cpp"]["flags"] == list(BASELINE_FLAGS)
