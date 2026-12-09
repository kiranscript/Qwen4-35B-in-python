from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest

from bench.headline import HeadlinePrompt
from bench.prefill import main, measure_prefill


def _tiny_gguf(tmp_path: Path) -> Path:
    from tests.test_tokenizer_cli import _build_tiny_generate_gguf

    path = tmp_path / "tiny.gguf"
    _build_tiny_generate_gguf(path, seed=777, context_length=2048)
    return path


def test_worker_times_a_pp_prompt_and_each_short_prompt_from_a_cold_cache(tmp_path: Path) -> None:
    prompts = (HeadlinePrompt("a", ("hello there",)), HeadlinePrompt("b", ("hello there, again and again",)))

    result = measure_prefill(
        _tiny_gguf(tmp_path), prompts=prompts, pp_tokens=48, repeats=2, max_context=2048, device="cpu", verify=False
    )

    assert result["pp"]["tokens"] == 48
    assert len(result["pp"]["runs"]) == 2
    for run in result["pp"]["runs"]:
        assert run["seconds"] > 0 and run["tok_s"] == pytest.approx(48 / run["seconds"])
        assert run["nvme_misses"] > 0  # every run started from an empty cache
    first, second = result["short_prompts"]
    assert [first["name"], second["name"]] == ["a", "b"]
    assert 0 < first["prompt_tokens"] < second["prompt_tokens"]
    assert all(p["ttft_seconds"] > 0 and p["nvme_misses"] > 0 for p in (first, second))
    # The same prompt twice from a cold cache reads the same experts.
    assert result["pp"]["runs"][0]["nvme_misses"] == result["pp"]["runs"][1]["nvme_misses"]


def _power(tmp_path: Path, *, online: bool) -> Path:
    root = tmp_path / "power_supply"
    (root / "AC1").mkdir(parents=True)
    (root / "AC1" / "type").write_text("Mains\n")
    (root / "AC1" / "online").write_text("1\n" if online else "0\n")
    return root


def _fake_worker_payload(*, cap_bytes: int | None = 4352 * 1024**2) -> dict[str, Any]:
    return {
        "model": "/m.gguf",
        "device": "cuda",
        "max_context": 4608,
        "cap_bytes": cap_bytes,
        "pp": {
            "tokens": 512,
            "runs": [
                {"seconds": s, "tok_s": 512 / s, "nvme_misses": 900, "nvme_bytes_read": 1_000_000} for s in (8.0, 4.0)
            ],
        },
        "short_prompts": [
            {"name": n, "prompt_tokens": 30, "ttft_seconds": t, "nvme_misses": 100, "nvme_bytes_read": 5}
            for n, t in (("a", 2.0), ("b", 4.0))
        ],
    }


class _FakeRunner:
    def __init__(self, payload: dict[str, Any]) -> None:
        self.payload = payload
        self.calls: list[list[str]] = []

    def __call__(self, argv: list[str], env: dict[str, str]) -> int:
        self.calls.append(argv)
        Path(argv[argv.index("--result-json") + 1]).write_text(json.dumps(self.payload))
        return 0


def _run(tmp_path: Path, *extra: str, online: bool = True, cap_bytes: int | None = 4352 * 1024**2):
    tmp_path.mkdir(exist_ok=True)
    runner = _FakeRunner(_fake_worker_payload(cap_bytes=cap_bytes))
    out = tmp_path / "report.json"
    rc = main(
        ["--out", str(out), *extra],
        power_root=_power(tmp_path, online=online),
        lock_path=tmp_path / "gpu.lock",
        runner=runner,
    )
    return rc, json.loads(out.read_text()) if out.exists() else None, runner


def test_report_gives_pp_throughput_and_mean_short_prompt_ttft_for_before_after_comparison(tmp_path: Path) -> None:
    rc, report, runner = _run(tmp_path)

    assert rc == 0 and report is not None
    assert report["benchmark"] == "prefill" and report["valid"] is True
    assert report["pp_tokens"] == 512
    assert report["pp_tok_s"] == pytest.approx(512 / 6.0)  # tokens over the mean time of the repeated runs
    assert report["short_prompt_ttft_seconds"] == pytest.approx(3.0)
    (argv,) = runner.calls
    assert argv[:3] == ["systemd-run", "--user", "--scope"]
    assert "MemoryMax=4352M" in argv and "MemorySwapMax=0" in argv


def test_refuses_on_battery_and_flags_a_missing_cap(tmp_path: Path) -> None:
    rc, report, runner = _run(tmp_path / "a", online=False)
    assert rc == 3 and report is None and runner.calls == []

    rc, report, _ = _run(tmp_path / "b", "--allow-battery", online=False)
    assert rc == 0 and report is not None and report["valid"] is False

    rc, report, _ = _run(tmp_path / "c", cap_bytes=None)
    assert rc == 0 and report is not None and report["valid"] is False
    assert any("cap" in reason for reason in report["invalid_reasons"])
