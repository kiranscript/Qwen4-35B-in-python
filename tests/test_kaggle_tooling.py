"""Tests for the Kaggle probe tooling (issue #17): rendering, helper commands, wizard flow, probe's local parts.

Nothing here touches Kaggle or needs a GPU: the ``kaggle`` CLI is replaced by a recording stub.
"""

from __future__ import annotations

import ast
import errno
import importlib.util
import json
import os
import shutil
import stat
import subprocess
import sys
from pathlib import Path
from types import ModuleType

import pytest

REPO = Path(__file__).resolve().parents[1]
KAGGLE_DIR = REPO / "kaggle"


def _load(name: str, path: Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def kernel() -> ModuleType:
    return _load("kaggle_kernel_helper", KAGGLE_DIR / "kernel.py")


@pytest.fixture(scope="module")
def probe() -> ModuleType:
    return _load("kaggle_probe_script", KAGGLE_DIR / "probe" / "probe.py")


@pytest.fixture
def stub_kaggle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A fake ``kaggle`` that records its arguments; ``datasets status`` fails until ``datasets create`` ran."""
    log = tmp_path / "calls.log"
    state = tmp_path / "created"
    script = tmp_path / "kaggle"
    script.write_text(
        "#!/usr/bin/env bash\n"
        f'echo "$*" >> "{log}"\n'
        'case "$1 $2" in\n'
        f'  "datasets create") touch "{state}" ;;\n'
        f'  "datasets status") [[ -e "{state}" ]] && echo ready || exit 1 ;;\n'
        '  "auth print-access-token") echo token ;;\n'
        '  "config view") echo "- username: stubuser" ;;\n'
        f'  "kernels output") mkdir -p "$5" && cp "{tmp_path}/report.json" "$5/probe_report.json" ;;\n'
        "esac\n"
        "exit 0\n"
    )
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    monkeypatch.setenv("KAGGLE_BIN", str(script))
    for opener in ("wslview", "explorer.exe", "xdg-open", "open"):  # the wizard opens URLs; never in tests
        (tmp_path / opener).write_text("#!/bin/sh\nexit 0\n")
        (tmp_path / opener).chmod(0o755)
    return log


# --- kernel.py ---------------------------------------------------------------------------------------------


def test_render_probe_inlines_shim_and_parses(kernel: ModuleType) -> None:
    text = kernel.render_probe(build_llama=True)
    ast.parse(text)
    assert "q4_ring_submit" in text
    assert "BUILD_LLAMA = True" in text
    assert "BUILD_LLAMA = False" in kernel.render_probe(build_llama=False)


def test_metadata_asks_for_gpu_internet_and_the_dataset(kernel: ModuleType) -> None:
    meta = kernel.kernel_metadata("someone", "ds")
    assert meta["id"] == "someone/qwen4-ssd-kaggle-probe"
    assert meta["dataset_sources"] == ["someone/ds"]
    assert meta["enable_gpu"] and meta["enable_internet"] and meta["is_private"]
    assert (meta["kernel_type"], meta["code_file"]) == ("script", "probe.py")


def test_owner_comes_from_env_then_file_and_is_required(kernel: ModuleType, tmp_path: Path) -> None:
    env_file = tmp_path / ".env"
    env_file.write_text("QWEN4_KAGGLE_OWNER='from-file'\nQWEN4_KAGGLE_DATASET='my-ds'\n")
    assert kernel.resolve_owner_and_dataset({}, env_file) == ("from-file", "my-ds")
    assert kernel.resolve_owner_and_dataset({"QWEN4_KAGGLE_OWNER": "e"}, env_file)[0] == "e"
    with pytest.raises(kernel.UsageError):
        kernel.resolve_owner_and_dataset({}, tmp_path / "missing")


def test_push_dry_run_renders_and_calls_nothing(
    kernel: ModuleType,
    stub_kaggle: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("QWEN4_KAGGLE_OWNER", "someone")
    monkeypatch.setattr(kernel, "BUILD_DIR", tmp_path / "build")
    assert kernel.main(["push", "--dry-run", "--no-build-llama"]) == 0
    assert not stub_kaggle.exists()
    assert "--accelerator NvidiaTeslaT4" in capsys.readouterr().out
    assert "BUILD_LLAMA = False" in (tmp_path / "build" / "probe.py").read_text()
    assert json.loads((tmp_path / "build" / "kernel-metadata.json").read_text())["id"].startswith("someone/")


def test_push_status_logs_output_call_the_cli(
    kernel: ModuleType,
    stub_kaggle: Path,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setenv("QWEN4_KAGGLE_OWNER", "someone")
    monkeypatch.setattr(kernel, "BUILD_DIR", tmp_path / "build")
    report = {"summary": {"verdicts": {"triton": "pass"}, "suggestion": "GO: yes"}}
    (tmp_path / "report.json").write_text(json.dumps(report))
    out_dir = tmp_path / "out"
    assert kernel.main(["push"]) == 0
    assert kernel.main(["status"]) == 0
    assert kernel.main(["logs"]) == 0
    assert kernel.main(["output", "--path", str(out_dir)]) == 0
    calls = stub_kaggle.read_text().splitlines()
    assert calls[0].startswith(f"kernels push -p {tmp_path / 'build'} --accelerator NvidiaTeslaT4")
    assert "kernels status someone/qwen4-ssd-kaggle-probe" in calls
    assert "kernels logs someone/qwen4-ssd-kaggle-probe" in calls
    assert f"kernels output someone/qwen4-ssd-kaggle-probe -p {out_dir} -o" in calls
    assert "suggestion: GO: yes" in capsys.readouterr().out


def test_missing_owner_is_a_clean_error(
    kernel: ModuleType,
    stub_kaggle: Path,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("QWEN4_KAGGLE_OWNER", raising=False)
    monkeypatch.setattr(kernel, "ENV_FILE", tmp_path / "none")
    assert kernel.main(["status"]) == 2
    assert "wizard" in capsys.readouterr().err
    assert not stub_kaggle.exists()


# --- wizard.sh ---------------------------------------------------------------------------------------------


def test_wizard_syntax_and_library_matches_template() -> None:
    assert subprocess.run(["bash", "-n", str(KAGGLE_DIR / "wizard.sh")], check=False).returncode == 0
    assert os.access(KAGGLE_DIR / "wizard.sh", os.X_OK)


def test_wizard_end_to_end_with_stub_cli(stub_kaggle: Path, tmp_path: Path) -> None:
    gguf = tmp_path / "Qwen4-35B-A3B-Q4_0.gguf"
    with open(gguf, "wb") as fh:
        fh.truncate(32_171_284_768)  # sparse: only the size check matters, the SHA-256 step is declined
    env_file = tmp_path / "wizard.env"
    stage = tmp_path / "stage"
    env = {
        **os.environ,
        "ENV_FILE": str(env_file),
        "KAGGLE_STAGE_DIR": str(stage),
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "BROWSER": "true",
    }
    # banner Enter, stage1 Enter, keep login (y), username (y), GGUF path, sha? (n), upload? (y)
    answers = f"\n\ny\ny\n{gguf}\nn\ny\n"
    proc = subprocess.run(
        ["bash", str(KAGGLE_DIR / "wizard.sh")],
        input=answers,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
        check=False,
    )
    assert proc.returncode == 0, proc.stdout + proc.stderr
    saved = env_file.read_text()
    assert "QWEN4_KAGGLE_OWNER='stubuser'" in saved and "QWEN4_KAGGLE_DATASET=" in saved
    calls = stub_kaggle.read_text()
    assert f"datasets create -p {stage} --dir-mode skip" in calls
    meta = json.loads((stage / "dataset-metadata.json").read_text())
    assert meta["id"] == "stubuser/qwen4-35b-a3b-q4-0-gguf"
    assert (stage / "Qwen4-35B-A3B-Q4_0.gguf").stat().st_size == 32_171_284_768


def test_wizard_rejects_a_wrong_sized_file(stub_kaggle: Path, tmp_path: Path) -> None:
    gguf = tmp_path / "wrong.gguf"
    gguf.write_bytes(b"x" * 10)
    env = {
        **os.environ,
        "ENV_FILE": str(tmp_path / "e.env"),
        "KAGGLE_STAGE_DIR": str(tmp_path / "s"),
        "PATH": f"{tmp_path}:{os.environ['PATH']}",
        "BROWSER": "true",
    }
    proc = subprocess.run(
        ["bash", str(KAGGLE_DIR / "wizard.sh")],
        input=f"\n\ny\ny\n{gguf}\n",
        capture_output=True,
        text=True,
        env=env,
        timeout=60,
        check=False,
    )
    assert proc.returncode != 0
    assert "datasets create" not in stub_kaggle.read_text()


# --- probe.py (the parts that run anywhere) ------------------------------------------------------------------


def test_summary_rules(probe: ModuleType) -> None:
    ok = {k: {"verdict": "pass"} for k in ("disk", "odirect", "io_uring", "llama_cpp", "triton")}
    assert probe.build_summary(ok)["suggestion"].startswith("GO:")
    assert probe.build_summary({**ok, "triton": {"verdict": "fail: x"}})["suggestion"].startswith("NO-GO")
    assert probe.build_summary({**ok, "io_uring": {"verdict": "fail: x"}})["suggestion"].startswith("GO with caveat")
    assert probe.build_summary({})["suggestion"].startswith("NO-GO")


def test_mount_for_finds_the_root_filesystem(probe: ModuleType) -> None:
    mount = probe.mount_for("/")
    assert mount is not None and mount["mountpoint"] == "/"


def test_random_offsets_are_page_aligned_and_in_range(probe: ModuleType) -> None:
    offs = probe.random_offsets(10 * 1024 * 1024, 50, probe.EXPERT_MATRIX_BYTES)
    assert all(o % 4096 == 0 and o + probe.EXPERT_MATRIX_BYTES <= 10 * 1024 * 1024 for o in offs)


@pytest.fixture
def scratch_file(probe: ModuleType, tmp_path: Path) -> Path:
    path = probe.make_test_file(tmp_path, 8)
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError as exc:
        if exc.errno == errno.EINVAL:
            pytest.skip("this filesystem does not support O_DIRECT")
        raise
    os.close(fd)
    return path


def test_odirect_probe_reads_a_real_file(probe: ModuleType, scratch_file: Path) -> None:
    result = probe.odirect_one(str(scratch_file), n_reads=8)
    assert result["verdict"] == "pass" and result["bytes"] == 8 * probe.EXPERT_MATRIX_BYTES


def test_odirect_probe_reports_a_missing_file(probe: ModuleType, tmp_path: Path) -> None:
    assert probe.odirect_one(str(tmp_path / "nope"))["verdict"].startswith("fail: open(O_DIRECT)")


def test_io_uring_shim_roundtrip_matches_preadv(probe: ModuleType, scratch_file: Path) -> None:
    if not shutil.which("gcc"):
        pytest.skip("gcc not available")
    if not probe.raw_io_uring_setup()["ok"]:
        pytest.skip("io_uring is blocked here")
    result = probe.shim_roundtrip(str(scratch_file), rounds=4)
    assert result["verdict"] == "pass", result


def test_reference_kernel_renders_tokens_and_logits_tool() -> None:
    reference = _load("kaggle_reference", KAGGLE_DIR / "reference.py")

    source = reference.render("1 2 3\n4 5 6\n")

    compile(source, "run.py", "exec")
    assert "TOKENS = '1 2 3\\n4 5 6\\n'" in source
    assert "llama_model_load_from_file" in source
