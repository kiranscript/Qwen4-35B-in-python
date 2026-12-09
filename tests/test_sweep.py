from __future__ import annotations

import fcntl
import json
from pathlib import Path
from typing import Any

import pytest

from bench.sweep import DEFAULT_SETTINGS, main, parse_setting
from tests.test_headline import _fake_worker_payload, _power


class _SweepRunner:
    """Stands in for systemd-run: answers each worker call with a payload for the settings in its argv."""

    def __init__(self, lock_path: Path, *, kill: set[tuple[float, int]] = frozenset()) -> None:  # type: ignore[assignment]
        self.lock_path = lock_path
        self.kill = kill
        self.calls: list[list[str]] = []
        self.lock_held: list[bool] = []

    def __call__(self, argv: list[str], env: dict[str, str]) -> int:
        self.calls.append(argv)
        with self.lock_path.open("a") as probe:
            try:
                fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self.lock_held.append(True)
            else:
                self.lock_held.append(False)
                fcntl.flock(probe, fcntl.LOCK_UN)
        half_life = float(argv[argv.index("--decay-half-life") + 1])
        k = int(argv[argv.index("--prefetch-k") + 1])
        if (half_life, k) in self.kill:
            return 137  # the OOM killer
        payload: dict[str, Any] = {**_fake_worker_payload(), "decay_half_life": half_life, "prefetch_k": k}
        for i, prompt in enumerate(payload["prompts"]):
            prompt["tok_s"] = half_life / 10 + k + i * 0  # distinct, easy to tell apart
        Path(argv[argv.index("--result-json") + 1]).write_text(json.dumps(payload))
        return 0


def _sweep(tmp_path: Path, *args: str, online: bool = True, kill: set[tuple[float, int]] = frozenset()):  # type: ignore[assignment]
    lock = tmp_path / "gpu.lock"
    runner = _SweepRunner(lock, kill=kill)
    out_dir = tmp_path / "sweep"
    rc = main(
        [*args, "--out-dir", str(out_dir)], power_root=_power(tmp_path, online=online), lock_path=lock, runner=runner
    )
    return rc, out_dir, runner


def test_parse_setting_reads_half_life_and_k() -> None:
    assert parse_setting("8:5") == (8.0, 5)
    assert parse_setting("12.5:3") == (12.5, 3)
    for bad in ("8", "8:5:1", "x:5", "8:y", "0:5", "-4:5", "8:-1", "8:2.5"):
        with pytest.raises(ValueError):
            parse_setting(bad)


def test_default_settings_include_the_engine_defaults() -> None:
    from qwen4_ssd.residency import DEFAULT_DECAY_HALF_LIFE_TOKENS, DEFAULT_PREFETCH_K

    assert (DEFAULT_DECAY_HALF_LIFE_TOKENS, DEFAULT_PREFETCH_K) in DEFAULT_SETTINGS
    assert len(set(DEFAULT_SETTINGS)) == len(DEFAULT_SETTINGS)


def test_runs_each_setting_serially_behind_the_lock_in_a_swapless_cap(tmp_path: Path) -> None:
    rc, _, runner = _sweep(tmp_path, "--setting", "8:5", "--setting", "16:3")

    assert rc == 0
    assert len(runner.calls) == 2 and runner.lock_held == [True, True]
    for argv, (half_life, k) in zip(runner.calls, [(8.0, 5), (16.0, 3)], strict=True):
        assert argv[:3] == ["systemd-run", "--user", "--scope"]
        assert "MemoryMax=4352M" in argv and "MemorySwapMax=0" in argv
        assert float(argv[argv.index("--decay-half-life") + 1]) == half_life
        assert int(argv[argv.index("--prefetch-k") + 1]) == k
    lock = tmp_path / "gpu.lock"
    with lock.open("a") as probe:  # released afterwards
        fcntl.flock(probe, fcntl.LOCK_EX | fcntl.LOCK_NB)


def test_writes_one_report_per_setting_and_a_summary_table(tmp_path: Path) -> None:
    rc, out_dir, _ = _sweep(tmp_path, "--setting", "8:5", "--setting", "16:3")

    assert rc == 0
    reports = {path.name: json.loads(path.read_text()) for path in out_dir.glob("*.json")}
    assert sorted(reports) == ["halflife-16_k-3.json", "halflife-8_k-5.json"]
    report = reports["halflife-16_k-3.json"]
    assert report["benchmark"] == "headline" and report["valid"] is True
    assert (report["decay_half_life"], report["prefetch_k"]) == (16.0, 3)
    summary = (out_dir / "summary.md").read_text()
    lines = [line for line in summary.splitlines() if line.startswith("|")]
    assert "half-life" in lines[0] and "k" in lines[0] and "mean tok/s" in lines[0] and "peak RSS" in lines[0]
    assert len(lines) == 2 + 2  # header, rule, one row per setting
    assert "| 16 | 3 | 4.60 |" in summary  # 16 / 10 + 3
    assert "3.26" in summary  # peak RSS of the fake payload, in GiB


def test_default_run_covers_the_default_settings_in_order(tmp_path: Path) -> None:
    rc, _, runner = _sweep(tmp_path)

    assert rc == 0
    ran = [(float(a[a.index("--decay-half-life") + 1]), int(a[a.index("--prefetch-k") + 1])) for a in runner.calls]
    assert ran == list(DEFAULT_SETTINGS)


def test_refuses_on_battery_without_running_anything(tmp_path: Path) -> None:
    rc, out_dir, runner = _sweep(tmp_path, "--setting", "8:5", online=False)

    assert rc == 3
    assert runner.calls == []
    assert not out_dir.exists()


def test_a_killed_run_is_listed_as_failed_and_the_sweep_goes_on(tmp_path: Path) -> None:
    rc, out_dir, runner = _sweep(
        tmp_path, "--setting", "8:5", "--setting", "16:7", "--setting", "4:5", kill={(16.0, 7)}
    )

    assert rc == 1
    assert len(runner.calls) == 3
    assert sorted(p.name for p in out_dir.glob("*.json")) == ["halflife-4_k-5.json", "halflife-8_k-5.json"]
    rows = [line for line in (out_dir / "summary.md").read_text().splitlines() if line.startswith("| 16 ")]
    assert len(rows) == 1 and "failed" in rows[0]


def test_an_invalid_report_is_marked_in_the_table(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import bench.sweep as sweep_mod

    original = sweep_mod.build_report
    monkeypatch.setattr(sweep_mod, "build_report", lambda worker, **kw: original({**worker, "cap_bytes": None}, **kw))
    rc, out_dir, _ = _sweep(tmp_path, "--setting", "8:5")

    assert rc == 0
    assert json.loads((out_dir / "halflife-8_k-5.json").read_text())["valid"] is False
    assert "invalid" in (out_dir / "summary.md").read_text()


def test_duplicate_settings_are_refused(tmp_path: Path) -> None:
    with pytest.raises(SystemExit):
        _sweep(tmp_path, "--setting", "8:5", "--setting", "8.0:5")
