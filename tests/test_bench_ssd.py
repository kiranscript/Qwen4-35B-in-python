from __future__ import annotations

import json
import os
import resource
import signal
import subprocess
import sys
import time
from pathlib import Path

import pytest

from qwen4_ssd.cli import main


def _assert_phase_metrics(phase: dict[str, object]) -> None:
    for key in ("gb_s", "mean_ms", "p50_ms", "p99_ms"):
        val = phase[key]
        assert isinstance(val, (int, float)) and val > 0.0
    for key in ("bursts", "bytes_read"):
        val = phase[key]
        assert isinstance(val, int) and val > 0


def test_bench_ssd_json_schema_and_subprocess(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["bench-ssd", "--dir", str(tmp_path), "--size-mb", "8", "--duration", "0.2", "--json"])
    assert rc == 0
    captured = capsys.readouterr()
    report = json.loads(captured.out)

    assert report["probe_dir"] == str(tmp_path)
    assert report["size_mb"] == 8
    assert report["duration_s"] == pytest.approx(0.2)
    assert isinstance(report["io_uring_available"], bool)
    expected_primary = "io_uring" if report["io_uring_available"] else "pread"

    backends = report["backends"]
    assert set(backends) == {expected_primary, "pread"}
    for b in backends.values():
        _assert_phase_metrics(b["expert_3x576k"])
        _assert_phase_metrics(b["ple_16x4k"])

    pred = report["predicted_qwen4_35b_q4_0"]
    assert pred["backend"] == expected_primary
    assert pred["decode_cold_tok_s"] > 0.0
    assert pred["decode_warm_tok_s"] > pred["decode_cold_tok_s"]
    assert pred["prefill_pp512_tok_s"] > 0.0
    assert "assumptions" in pred
    assert list(tmp_path.iterdir()) == []

    cli_bin = Path(sys.executable).parent / "qwen4-ssd"
    proc = subprocess.run(
        [str(cli_bin), "bench-ssd", "--dir", str(tmp_path), "--size-mb", "8", "--duration", "0.2", "--json"],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    sub_report = json.loads(proc.stdout)
    assert sub_report["backends"][expected_primary]["expert_3x576k"]["gb_s"] > 0.0
    assert sub_report["backends"]["pread"]["ple_16x4k"]["gb_s"] > 0.0
    assert list(tmp_path.iterdir()) == []


def test_bench_ssd_human_table_output(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc = main(["bench-ssd", "--dir", str(tmp_path), "--size-mb", "8", "--duration", "0.2"])
    assert rc == 0
    out = capsys.readouterr().out
    lower = out.lower()
    assert "io_uring" in lower
    assert "pread" in lower
    assert "576 kib" in lower
    assert "4 kib" in lower
    assert "tok/s" in lower
    assert "decode" in lower
    assert "prefill" in lower
    assert list(tmp_path.iterdir()) == []


def test_bench_ssd_cleans_up_temp_file_on_write_error(tmp_path: Path) -> None:
    def limit_file_size() -> None:
        resource.setrlimit(resource.RLIMIT_FSIZE, (2 << 20, 2 << 20))
        signal.signal(signal.SIGXFSZ, signal.SIG_IGN)

    cli = Path(sys.executable).with_name("qwen4-ssd")
    proc = subprocess.run(
        [str(cli), "bench-ssd", "--dir", str(tmp_path), "--size-mb", "4"],
        preexec_fn=limit_file_size,
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert proc.returncode == 1
    assert "File too large" in proc.stderr
    assert list(tmp_path.iterdir()) == []


def test_bench_ssd_cleans_up_temp_file_on_interrupt(tmp_path: Path) -> None:
    cli = Path(sys.executable).with_name("qwen4-ssd")
    with subprocess.Popen([str(cli), "bench-ssd", "--dir", str(tmp_path), "--duration", "10"]) as proc:
        try:
            deadline = time.monotonic() + 30
            while not list(tmp_path.glob("qwen4_ssd_probe_*.bin")):
                assert proc.poll() is None and time.monotonic() < deadline
                time.sleep(0.02)
            proc.send_signal(signal.SIGINT)
            assert proc.wait(timeout=15) == 130
        finally:
            if proc.poll() is None:
                proc.kill()
    assert list(tmp_path.iterdir()) == []


def test_bench_ssd_reports_pread_only_when_compiler_is_absent(tmp_path: Path) -> None:
    cli = Path(sys.executable).with_name("qwen4-ssd")
    proc = subprocess.run(
        [str(cli), "bench-ssd", "--dir", str(tmp_path), "--json", "--size-mb", "4", "--duration", "0.01"],
        env={**os.environ, "QWEN4_SSD_CACHE_DIR": str(tmp_path / "cache"), "PATH": ""},
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    report = json.loads(proc.stdout)
    assert report["io_uring_available"] is False
    assert set(report["backends"]) == {"pread"}
    assert report["predicted_qwen4_35b_q4_0"]["backend"] == "pread"
    assert not list(tmp_path.glob("*.bin"))


def test_bench_ssd_rejects_invalid_args_without_creating_files(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    for bad_args in (
        ["bench-ssd", "--dir", str(tmp_path), "--size-mb", "1", "--duration", "0.2"],
        ["bench-ssd", "--dir", str(tmp_path), "--size-mb", "8", "--duration", "0"],
    ):
        rc = main(bad_args)
        assert rc != 0
        assert list(tmp_path.iterdir()) == []
    _ = capsys.readouterr()


@pytest.mark.parametrize("duration", ["nan", "inf"])
def test_nonfinite_duration_is_rejected_before_accessing_drive(tmp_path: Path, duration: str) -> None:
    occupied = tmp_path / "regular-file"
    occupied.touch()
    assert main(["bench-ssd", "--duration", duration, "--dir", str(occupied)]) == 2


def test_prediction_matches_the_measured_reference_machine() -> None:
    """The reference laptop probes ~2.0 GB/s and ~0.54 ms, and measured 2.4 tok/s decode and 42 tok/s pp512."""
    from qwen4_ssd.cli import predict_qwen4_q4_0_tok_s

    pred = predict_qwen4_q4_0_tok_s(2.0, 0.54)
    assert pred["decode_warm_tok_s"] == pytest.approx(2.4, rel=0.05)
    assert pred["prefill_pp512_tok_s"] == pytest.approx(42.0, rel=0.05)
    # A faster SSD cannot lift decode past what the GPU and host were measured to do per token.
    assert predict_qwen4_q4_0_tok_s(14.0, 0.05)["decode_warm_tok_s"] < 3.0
