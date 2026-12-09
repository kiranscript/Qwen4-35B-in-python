from __future__ import annotations

import os
import stat
import sys
from pathlib import Path

import pytest

REPO_ROOT = str(Path(__file__).resolve().parent.parent)


def _make_fake_llama_cpp_tree(root: Path, *, with_bench: bool = True, with_cuda_libs: bool = True) -> Path:
    (root / "include").mkdir(parents=True, exist_ok=True)
    (root / "include" / "llama.h").write_text("// fake llama.h\n", encoding="utf-8")
    (root / "ggml" / "include").mkdir(parents=True, exist_ok=True)
    (root / "ggml" / "include" / "ggml-backend.h").write_text("// fake ggml-backend.h\n", encoding="utf-8")
    bin_dir = root / "build" / "bin"
    bin_dir.mkdir(parents=True, exist_ok=True)
    (bin_dir / "libllama.so").write_bytes(b"")
    (bin_dir / "libggml.so").write_bytes(b"")
    (bin_dir / "libggml-base.so").write_bytes(b"")
    if with_cuda_libs:
        (bin_dir / "libggml-cuda.so").write_bytes(b"")
    if with_bench:
        bench = bin_dir / "llama-bench"
        bench.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        bench.chmod(bench.stat().st_mode | stat.S_IXUSR)
    return root


def test_llama_cpp_discovery_and_llama_logits_compile_safety(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from bench.benchmark import (
        LLAMA_LOGITS_CPP,
        compile_llama_logits,
        find_llama_cpp_paths,
        llama_subprocess_env,
    )

    # Embedded llama-logits source must enforce the 4 GiB VRAM CPU-MoE offload + lazy PLE + no MTP rules.
    assert "n_gpu_layers = 99" in LLAMA_LOGITS_CPP
    assert "LLAMA_LAZY_MODE_AUTO" in LLAMA_LOGITS_CPP
    assert "load_mtp = false" in LLAMA_LOGITS_CPP
    assert "ggml_backend_cpu_buffer_type()" in LLAMA_LOGITS_CPP
    assert "ffn_(gate|up|down)_exps" in LLAMA_LOGITS_CPP
    assert "{ nullptr, nullptr }" in LLAMA_LOGITS_CPP or "{nullptr, nullptr}" in LLAMA_LOGITS_CPP
    assert "n_gpu_layers = -1" not in LLAMA_LOGITS_CPP

    fake_llama = _make_fake_llama_cpp_tree(tmp_path / "llama.cpp")
    paths = find_llama_cpp_paths(fake_llama)
    assert paths.root_dir == fake_llama
    assert paths.include_dir == fake_llama / "include"
    assert paths.ggml_include_dir == fake_llama / "ggml" / "include"
    assert paths.bin_dir == fake_llama / "build" / "bin"
    assert paths.llama_bench == fake_llama / "build" / "bin" / "llama-bench"

    env = llama_subprocess_env(paths.bin_dir, base_env={"LD_LIBRARY_PATH": "/custom/lib"})
    ld_parts = env["LD_LIBRARY_PATH"].split(os.pathsep)
    assert str(paths.bin_dir) == ld_parts[0]
    assert "/custom/lib" in ld_parts
    assert env["QWEN4_LLAMA_BACKEND_DIR"] == str(paths.bin_dir)

    # Missing directory fails clearly.
    with pytest.raises(FileNotFoundError):
        find_llama_cpp_paths(tmp_path / "missing_llama")

    # Compile llama-logits into isolated cache dir using a fake g++ wrapper that checks flags and writes output.
    cache_dir = tmp_path / "cache"
    monkeypatch.setenv("QWEN4_SSD_CACHE_DIR", str(cache_dir))

    fake_bin = tmp_path / "bin"
    fake_bin.mkdir()
    recorded_args = tmp_path / "gxx_args.txt"
    fake_gxx = fake_bin / "g++"
    fake_gxx.write_text(
        f"""#!/usr/bin/env python3
import pathlib, sys
args = sys.argv[1:]
pathlib.Path({str(recorded_args)!r}).write_text("\\n".join(args), encoding="utf-8")
out_idx = args.index("-o") + 1
out_path = pathlib.Path(args[out_idx])
out_path.write_bytes(b"#!/bin/sh\\nexit 0\\n")
out_path.chmod(0o755)
""",
        encoding="utf-8",
    )
    fake_gxx.chmod(0o755)
    monkeypatch.setenv("PATH", f"{fake_bin}{os.pathsep}{os.environ.get('PATH', '')}")

    compiled_1 = compile_llama_logits(paths)
    assert compiled_1.is_file()
    assert compiled_1.parent == cache_dir
    assert os.access(compiled_1, os.X_OK)
    gxx_args = recorded_args.read_text(encoding="utf-8").splitlines()
    assert f"-I{paths.include_dir}" in gxx_args
    assert f"-I{paths.ggml_include_dir}" in gxx_args
    assert f"-L{paths.bin_dir}" in gxx_args
    assert f"-Wl,-rpath,{paths.bin_dir}" in gxx_args
    assert "-lllama" in gxx_args
    assert "-lggml" in gxx_args
    assert "-lggml-base" in gxx_args

    # Second call hits cached binary without invoking g++ again.
    recorded_args.unlink()
    compiled_2 = compile_llama_logits(paths)
    assert compiled_2 == compiled_1
    assert not recorded_args.exists()


def test_tier2_parity_gate_near_tie_margin_and_cosine_rules() -> None:
    import numpy as np

    from bench.benchmark import (
        TIER2_PROMPTS,
        ParityGateError,
        compute_logit_parity_metrics,
        enforce_parity_gates,
        evaluate_tier2_gate,
    )

    assert [p["name"] for p in TIER2_PROMPTS] == ["factual_english", "python_code", "ple_eos_reset"]
    assert 248044 in TIER2_PROMPTS[2]["tokens"]

    # Case 1: Clear margin (>= 0.05) matches top-1; near-tie (< 0.05) flips top-1->top-2 but stays in top-5.
    ref = np.array(
        [
            [5.0, 2.0, 1.0, 0.0, -1.0, -2.0],     # margin = 3.0 (>= 0.05)
            [4.00, 3.97, 1.0, 0.5, 0.0, -1.0],    # margin = 0.03 (< 0.05)
        ],
        dtype=np.float32,
    )
    act_pass = np.array(
        [
            [5.01, 2.0, 1.0, 0.0, -1.0, -2.0],    # top-1 matches (0 == 0)
            [3.96, 3.99, 1.0, 0.5, 0.0, -1.0],    # flipped to id 1, ref top-1 (0) is rank 2 (in top-5)
        ],
        dtype=np.float32,
    )
    m_pass = compute_logit_parity_metrics(act_pass, ref)
    assert m_pass["all_finite"] is True
    assert m_pass["non_tie_tokens"] == 1
    assert m_pass["tie_tokens"] == 1
    assert m_pass["non_tie_top1_agreement"] == pytest.approx(1.0)
    assert m_pass["tie_top5_agreement"] == pytest.approx(1.0)
    assert m_pass["min_cosine_similarity"] >= 0.995
    g_pass = evaluate_tier2_gate(m_pass)
    assert g_pass["passed"] is True
    assert g_pass["failures"] == []

    # Case 2: Flip at margin >= 0.05 MUST FAIL even if ref_top1 is in top-5.
    ref_clear_flip = np.array([[4.10, 4.00, 1.0, 0.5, 0.0, -1.0]], dtype=np.float32)  # margin = 0.10 >= 0.05
    act_clear_flip = np.array([[3.99, 4.05, 1.0, 0.5, 0.0, -1.0]], dtype=np.float32)
    g_clear_fail = evaluate_tier2_gate(compute_logit_parity_metrics(act_clear_flip, ref_clear_flip))
    assert g_clear_fail["passed"] is False
    assert any("non_tie" in msg or "0.05" in msg for msg in g_clear_fail["failures"])

    # Case 3: Near-tie (< 0.05) where ref_top1 falls outside top-5 MUST FAIL.
    ref_tie_out5 = np.array([[2.03, 2.00, 1.99, 1.98, 1.97, 1.96, 1.95]], dtype=np.float32)  # margin = 0.03
    act_tie_out5 = np.array([[1.90, 2.05, 2.04, 2.03, 2.02, 2.01, 1.95]], dtype=np.float32)  # id 0 ranked 7th!
    g_tie_out5 = evaluate_tier2_gate(compute_logit_parity_metrics(act_tie_out5, ref_tie_out5))
    assert g_tie_out5["passed"] is False
    assert any("tie" in msg or "top5" in msg for msg in g_tie_out5["failures"])

    # Case 4: Cosine similarity < 0.995 MUST FAIL even if top-1 agrees.
    ref_cos = np.array([[10.0, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    act_cos = np.array([[10.0, 5.0, 5.0, 0.0, 0.0, 0.0]], dtype=np.float32)  # cos = 100 / (10 * sqrt(150)) = 0.816
    g_cos_fail = evaluate_tier2_gate(compute_logit_parity_metrics(act_cos, ref_cos))
    assert g_cos_fail["passed"] is False
    assert any("cosine" in msg for msg in g_cos_fail["failures"])

    # Case 5: NaN logits fail cleanly and enforce_parity_gates raises ParityGateError.
    act_nan = np.array([[np.nan, 0.0, 0.0, 0.0, 0.0, 0.0]], dtype=np.float32)
    g_nan = evaluate_tier2_gate(compute_logit_parity_metrics(act_nan, ref_cos))
    assert g_nan["passed"] is False
    with pytest.raises(ParityGateError):
        enforce_parity_gates(g_nan, {"passed": True, "failures": []})


def test_tier3_parity_gate_tolerances_and_memory_envelope() -> None:
    import numpy as np

    from bench.benchmark import (
        MEMORY_ENVELOPE_RAM_BYTES,
        MEMORY_ENVELOPE_VRAM_BYTES,
        ParityGateError,
        compute_logit_parity_metrics,
        enforce_parity_gates,
        evaluate_tier3_gate,
    )

    assert MEMORY_ENVELOPE_VRAM_BYTES == 4 * 1024**3
    assert MEMORY_ENVELOPE_RAM_BYTES == 6 * 1024**3

    ref = np.array([[5.0, 1.0, -2.0, 0.5, 0.0]], dtype=np.float32)
    act_ok = np.array([[5.005, 1.0, -2.008, 0.5, 0.0]], dtype=np.float32)  # max_abs = 0.008 <= 0.01
    g_ok = evaluate_tier3_gate(
        compute_logit_parity_metrics(act_ok, ref),
        peak_vram_bytes=3 * 1024**3,
        peak_rss_bytes=5 * 1024**3,
        reset_replay_error=0.0,
    )
    assert g_ok["passed"] is True
    assert g_ok["memory_envelope"]["within_envelope"] is True
    enforce_parity_gates({"passed": True, "failures": []}, g_ok)

    # max_abs_diff > 1e-2 fails
    act_drift = np.array([[5.02, 1.0, -2.0, 0.5, 0.0]], dtype=np.float32)
    g_drift = evaluate_tier3_gate(
        compute_logit_parity_metrics(act_drift, ref),
        peak_vram_bytes=3 * 1024**3,
        peak_rss_bytes=5 * 1024**3,
    )
    assert g_drift["passed"] is False

    # greedy token mismatch fails even with max_abs_diff <= 1e-2
    ref_tie = np.array([[1.000, 0.995, 0.0, 0.0, 0.0]], dtype=np.float32)
    act_flip = np.array([[0.994, 0.999, 0.0, 0.0, 0.0]], dtype=np.float32)  # max_abs=0.006 <= 0.01, top1 flipped!
    g_flip = evaluate_tier3_gate(
        compute_logit_parity_metrics(act_flip, ref_tie),
        peak_vram_bytes=3 * 1024**3,
        peak_rss_bytes=5 * 1024**3,
    )
    assert g_flip["passed"] is False

    # VRAM > 4 GiB or RAM > 6 GiB fails
    g_vram = evaluate_tier3_gate(
        compute_logit_parity_metrics(act_ok, ref),
        peak_vram_bytes=4 * 1024**3 + 1,
        peak_rss_bytes=5 * 1024**3,
    )
    assert g_vram["passed"] is False
    assert g_vram["memory_envelope"]["within_envelope"] is False

    g_ram = evaluate_tier3_gate(
        compute_logit_parity_metrics(act_ok, ref),
        peak_vram_bytes=3 * 1024**3,
        peak_rss_bytes=6 * 1024**3 + 1,
    )
    assert g_ram["passed"] is False
    assert g_ram["memory_envelope"]["within_envelope"] is False

    with pytest.raises(ParityGateError):
        enforce_parity_gates({"passed": True, "failures": []}, g_ram)


def test_baseline_commands_and_transparent_oom_refusal_envelope_handling(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import sys

    from bench.benchmark import (
        baseline_llama_bench_command,
        detect_magnitude_binary,
        run_baseline_benchmark,
        run_magnitude_benchmark,
        tuned_llama_bench_command,
    )

    bench_bin = Path("/opt/llama/llama-bench")
    model_path = Path("/models/Qwen4-35B-A3B-Q4_0.gguf")
    base_cmd = baseline_llama_bench_command(bench_bin, model_path, repetitions=3)
    tuned_cmd = tuned_llama_bench_command(bench_bin, model_path, repetitions=3)

    assert base_cmd[0] == str(bench_bin)
    assert "-m" in base_cmd and str(model_path) in base_cmd
    assert "-o" in base_cmd and "json" in base_cmd
    assert "-ot" not in base_cmd

    assert tuned_cmd[0] == str(bench_bin)
    assert "-ngl" in tuned_cmd and "99" in tuned_cmd
    assert "-ot" in tuned_cmd and r"\.ffn_(gate|up|down)_exps\.weight=CPU" in tuned_cmd
    assert "-fa" in tuned_cmd and "1" in tuned_cmd
    assert "-ctk" in tuned_cmd and "f16" in tuned_cmd
    assert "-ctv" in tuned_cmd and "f16" in tuned_cmd
    assert "-lzm" in tuned_cmd and "auto" in tuned_cmd

    # 1. Successful JSON baseline subprocess
    fake_rows = [
        {"n_prompt": 512, "n_gen": 0, "n_depth": 0, "avg_ts": 42.5, "samples_ns": [12_047_058_823]},
        {"n_prompt": 0, "n_gen": 128, "n_depth": 0, "avg_ts": 6.4, "samples_ns": [20_000_000_000]},
        {"n_prompt": 0, "n_gen": 128, "n_depth": 4096, "avg_ts": 5.1, "samples_ns": [25_098_039_215]},
    ]
    ok_script = tmp_path / "ok_bench.py"
    ok_script.write_text(f"import json; print(json.dumps({fake_rows!r}))", encoding="utf-8")
    ok_res = run_baseline_benchmark("llama-tuned", [sys.executable, str(ok_script)])
    assert ok_res["status"] == "ok"
    assert ok_res["cells"]["pp512_d0"]["median_tok_s"] == pytest.approx(42.5)
    assert ok_res["cells"]["tg128_d0"]["median_tok_s"] == pytest.approx(6.4)
    assert ok_res["cells"]["tg128_d4096"]["median_tok_s"] == pytest.approx(5.1)
    assert ok_res["peak_rss_bytes"] > 0

    # 2. CUDA OOM subprocess is recorded transparently without crashing
    oom_script = tmp_path / "oom_bench.py"
    oom_script.write_text(
        "import sys; sys.stderr.write('ggml_cuda_op: CUDA error: out of memory\\n'); sys.exit(1)",
        encoding="utf-8",
    )
    oom_res = run_baseline_benchmark("llama-baseline", [sys.executable, str(oom_script)])
    assert oom_res["status"] == "oom"
    assert oom_res["returncode"] == 1
    assert "out of memory" in oom_res["stderr_excerpt"].lower()

    # 3. Refusal subprocess is recorded transparently
    refuse_script = tmp_path / "refuse_bench.py"
    refuse_script.write_text(
        "import sys; sys.stderr.write('refused: model cannot fit in 4 GiB VRAM budget\\n'); sys.exit(2)",
        encoding="utf-8",
    )
    refuse_res = run_baseline_benchmark("llama-baseline", [sys.executable, str(refuse_script)])
    assert refuse_res["status"] == "refused"
    assert refuse_res["returncode"] == 2

    # 4. Envelope breach (RSS > max_rss_bytes) is recorded transparently
    breach_res = run_baseline_benchmark(
        "llama-baseline",
        [sys.executable, str(ok_script)],
        max_rss_bytes=1024,  # 1 KiB threshold forces envelope breach on real python process
    )
    assert breach_res["status"] == "envelope_breach"
    assert breach_res["envelope_breach_reason"] is not None

    # 5. Missing magnitude binary is transparently recorded as not_installed
    monkeypatch.setenv("PATH", str(tmp_path / "empty_bin"))
    assert detect_magnitude_binary() is None
    mag_res = run_magnitude_benchmark(model_path, repetitions=3)
    assert mag_res["status"] == "not_installed"
    assert mag_res["available"] is False
    assert json.dumps(mag_res)


def test_telemetry_aggregation_and_parity_gated_report() -> None:
    import json

    from bench.benchmark import (
        ParityGateError,
        aggregate_telemetry_samples,
        build_benchmark_report,
        format_benchmark_report,
        telemetry_from_engine_stats,
    )
    from qwen4_ssd.engine import EngineStats

    st1 = EngineStats(
        decode_tokens=128,
        decode_seconds=16.0,
        vram_hits=600,
        ram_hits=200,
        nvme_misses=200,
        nvme_bytes_read=360_000_000,
        nvme_read_seconds=0.12,
        prefetch_issued=100,
        prefetch_hits=60,
        peak_vram_bytes=3_200 * 1024 * 1024,
        peak_rss_bytes=4_500 * 1024 * 1024,
    )
    st2 = EngineStats(
        decode_tokens=128,
        decode_seconds=12.8,
        vram_hits=700,
        ram_hits=200,
        nvme_misses=100,
        nvme_bytes_read=180_000_000,
        nvme_read_seconds=0.06,
        prefetch_issued=100,
        prefetch_hits=80,
        peak_vram_bytes=3_250 * 1024 * 1024,
        peak_rss_bytes=4_600 * 1024 * 1024,
    )

    s1 = telemetry_from_engine_stats(st1, tokens=128, elapsed_seconds=16.0)
    s2 = telemetry_from_engine_stats(st2, tokens=128, elapsed_seconds=12.8)
    agg = aggregate_telemetry_samples([s1, s2])

    assert agg["num_samples"] == 2
    assert agg["median_tok_s"] == pytest.approx(9.0)  # median(8.0, 10.0)
    assert agg["peak_vram_mib"] == pytest.approx(3250.0)
    assert agg["peak_rss_mib"] >= 4600.0 or agg["peak_rss_bytes"] >= 4_600 * 1024 * 1024
    # Weighted hit rates: (600+700)/2000 = 0.65 VRAM, 400/2000 = 0.20 RAM, 300/2000 = 0.15 NVMe
    assert agg["vram_hit_rate"] == pytest.approx(0.65)
    assert agg["ram_hit_rate"] == pytest.approx(0.20)
    assert agg["nvme_miss_rate"] == pytest.approx(0.15)
    # Weighted prefetch hit rate: (60+80)/(100+100) = 0.70
    assert agg["prefetch_hit_rate"] == pytest.approx(0.70)
    # NVMe GB/s: (360e6 + 180e6)/1e9 / (0.12 + 0.06) = 3.0 GB/s
    assert agg["nvme_gb_s"] == pytest.approx(3.0)
    assert agg["within_envelope"] is True

    tier2_ok = {
        "passed": True,
        "failures": [],
        "metrics": {
            "min_cosine_similarity": 0.998,
            "top1_agreement": 0.98,
            "non_tie_top1_agreement": 1.0,
            "tie_top5_agreement": 1.0,
            "max_abs_error": 0.42,
        },
    }
    tier3_ok = {
        "passed": True,
        "failures": [],
        "metrics": {"top1_agreement": 1.0, "max_abs_error": 0.005},
        "reset_replay_error": 0.0,
        "memory_envelope": {"peak_vram_mib": 3250.0, "peak_rss_mib": 4600.0, "within_envelope": True},
    }

    # Failing Tier 2 or Tier 3 MUST abort build_benchmark_report.
    with pytest.raises(ParityGateError):
        build_benchmark_report(
            model_info={"path": "/models/qwen4.gguf"},
            tier2_parity={"passed": False, "failures": ["cosine < 0.995"]},
            tier3_parity=tier3_ok,
            qwen4_ssd_cells={"warm_tg128_d0": agg},
            ablations={},
            baselines={},
        )

    report = build_benchmark_report(
        model_info={"path": "/models/qwen4.gguf"},
        tier2_parity=tier2_ok,
        tier3_parity=tier3_ok,
        qwen4_ssd_cells={
            "cold_tg128_d0": agg,
            "warm_tg128_d0": agg,
            "warm_tg128_d4096": agg,
            "pp512_d0": agg,
        },
        ablations={
            "prefetch_on": {"warm_tg128_d0": agg},
            "prefetch_off": {"warm_tg128_d0": agg},
        },
        baselines={
            "llama-baseline": {"status": "oom", "peak_vram_mib": 4094.0, "peak_rss_mib": 1200.0, "cells": {}},
            "llama-tuned": {
                "status": "ok",
                "peak_vram_mib": 2100.0,
                "peak_rss_mib": 5100.0,
                "cells": {"tg128_d0": {"median_tok_s": 4.5}},
            },
            "magnitude": {"status": "not_installed", "available": False, "cells": {}},
        },
    )
    assert json.dumps(report, allow_nan=False)
    assert report["comparisons"]["warm_tg128_d0_vs_llama_tuned"] == pytest.approx(2.0)

    rendered = format_benchmark_report(report)
    assert "Tier 2" in rendered and "Tier 3" in rendered
    assert "warm_tg128_d0" in rendered
    assert "llama-baseline" in rendered and "oom" in rendered.lower()
    assert "llama-tuned" in rendered
    assert "magnitude" in rendered and "not_installed" in rendered.lower()


def test_benchmark_cli_help_validation_and_parity_gate_abort(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    from bench.full_report import build_parser, main

    parser = build_parser()
    help_text = parser.format_help()
    assert "--parity-only" in help_text

    args = parser.parse_args(
        [
            "--model",
            str(tmp_path / "m.gguf"),
            "--parity-only",
            "--json",
            "--out-dir",
            str(tmp_path / "out"),
            "--reps",
            "2",
            "--max-context",
            "4608",
            "--vram-cache-mb",
            "512",
            "--ram-cache-mb",
            "1024",
            "--llama-cpp-dir",
            str(tmp_path / "llama.cpp"),
            "--no-verify",
        ]
    )
    assert args.parity_only is True
    assert args.json is True
    assert args.reps == 2
    assert args.max_context == 4608
    assert args.vram_cache_mb == 512.0
    assert args.ram_cache_mb == 1024.0
    assert args.no_verify is True

    # Invalid arguments exit 2 without touching model or llama.cpp
    for bad in (
        ["--reps", "0"],
        ["--max-context", "0"],
        ["--vram-cache-mb", "-1"],
        ["--ram-cache-mb", "nan"],
    ):
        assert main(bad) == 2
    _ = capsys.readouterr()

    # If Tier 2 parity gate fails, timed benchmarks & baselines MUST NOT run.
    import bench.benchmark as bench_mod

    timed_called = False

    def fail_tier2(*_args: object, **_kwargs: object) -> dict[str, object]:
        return {"passed": False, "failures": ["min_cosine_similarity 0.500000 < 0.995000"], "metrics": {}}

    def should_not_run(*_args: object, **_kwargs: object) -> dict[str, object]:
        nonlocal timed_called
        timed_called = True
        return {}

    fake_gguf = tmp_path / "tiny.gguf"
    fake_gguf.write_bytes(b"GGUF")
    fake_llama = _make_fake_llama_cpp_tree(tmp_path / "llama.cpp")
    monkeypatch.setattr(bench_mod, "resolve_gguf_path", lambda *a, **kw: fake_gguf)
    monkeypatch.setattr(bench_mod, "compile_llama_logits", lambda *a, **kw: tmp_path / "fake-logits")
    monkeypatch.setattr(bench_mod, "_run_llama_logits", lambda *a, **kw: (tmp_path / "ref.f32", {}))
    monkeypatch.setattr(bench_mod, "_run_tier2_worker", fail_tier2)
    monkeypatch.setattr(bench_mod, "_run_tier3_suite", should_not_run)
    monkeypatch.setattr(bench_mod, "_run_qwen4_timed_suite", should_not_run)
    monkeypatch.setattr(bench_mod, "run_baseline_benchmark", should_not_run)

    rc = main(
        [
            "--model",
            str(fake_gguf),
            "--llama-cpp-dir",
            str(fake_llama),
            "--no-verify",
            "--json",
        ]
    )
    assert rc == 1
    assert timed_called is False
    captured = capsys.readouterr()
    assert "parity" in captured.err.lower() or json.loads(captured.out)["parity"]["tier2"]["passed"] is False


def _write_tiny_benchmark_gguf(path: Path, *, seed: int = 19) -> None:
    import gguf
    import numpy as np
    import torch

    from qwen4_ssd.config import Qwen4Config
    from qwen4_ssd.model import PLETable

    cfg = Qwen4Config(
        vocab_size=64,
        hidden_size=256,
        num_hidden_layers=4,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.5,
        mrope_section=(3, 3, 2),
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=24,
        indexer_budget=8,
        indexer_compress_ratio=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        hc_count=4,
        hc_lowrank=32,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=256,  # whole 4 KiB pages per expert matrix
        shared_expert_intermediate_size=64,
        ple_layer_ids=(2,),
        ple_embed_dim=512,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        eos_token_id=2,
    )
    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_uint32("qwen4exp.block_count", 5)
    writer.add_uint32("qwen4exp.nextn_predict_layers", 1)
    writer.add_uint32("qwen4exp.context_length", cfg.max_position_embeddings)
    writer.add_uint32("qwen4exp.embedding_length", cfg.hidden_size)
    writer.add_uint32("qwen4exp.attention.head_count", cfg.num_attention_heads)
    writer.add_uint32("qwen4exp.attention.head_count_kv", cfg.num_key_value_heads)
    writer.add_uint32("qwen4exp.attention.key_length", cfg.head_dim)
    writer.add_uint32("qwen4exp.attention.value_length", cfg.head_dim)
    writer.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", cfg.rms_norm_eps)
    writer.add_uint32("qwen4exp.rope.dimension_count", cfg.rotary_dim)
    writer.add_float32("qwen4exp.rope.freq_base", cfg.rope_theta)
    writer.add_array("qwen4exp.rope.dimension_sections", [*cfg.mrope_section, 0])
    writer.add_uint32("qwen4exp.full_attention_interval", cfg.full_attention_interval)
    writer.add_uint32("qwen4exp.ssm.conv_kernel", cfg.linear_conv_kernel_dim)
    writer.add_uint32("qwen4exp.ssm.state_size", cfg.linear_key_head_dim)
    writer.add_uint32("qwen4exp.ssm.group_count", cfg.linear_num_key_heads)
    writer.add_uint32("qwen4exp.ssm.time_step_rank", cfg.linear_num_value_heads)
    writer.add_uint32("qwen4exp.ssm.inner_size", cfg.linear_value_dim)
    writer.add_uint32("qwen4exp.hyper_connection.count", cfg.hc_count)
    writer.add_uint32("qwen4exp.hyper_connection.low_rank", cfg.hc_lowrank)
    writer.add_uint32("qwen4exp.attention.indexer.head_count", cfg.indexer_n_heads)
    writer.add_uint32("qwen4exp.attention.indexer.key_length", cfg.indexer_head_dim)
    writer.add_uint32("qwen4exp.attention.indexer.top_k", cfg.indexer_budget)
    writer.add_array("qwen4exp.attention.compress_ratios", [0, 0, 0, cfg.indexer_compress_ratio])
    writer.add_uint32("qwen4exp.expert_count", cfg.num_experts)
    writer.add_uint32("qwen4exp.expert_used_count", cfg.num_experts_per_tok)
    writer.add_uint32("qwen4exp.expert_feed_forward_length", cfg.moe_intermediate_size)
    writer.add_uint32("qwen4exp.expert_shared_feed_forward_length", cfg.shared_expert_intermediate_size)
    writer.add_uint32("qwen4exp.vocab_size", cfg.vocab_size)
    writer.add_array("qwen4exp.ple.layers", [1])
    writer.add_uint32("qwen4exp.ple.ngram_size", cfg.ngram_size)
    writer.add_uint32("qwen4exp.ple.heads_per_ngram", cfg.heads_per_ngram)
    writer.add_uint32("qwen4exp.ple.conv_kernel", cfg.ple_conv_kernel_size)
    assert cfg.eos_token_id is not None and cfg.ple_embed_dim is not None
    writer.add_uint32("qwen4exp.ple.eos_token_id", cfg.eos_token_id)
    writer.add_uint32("qwen4exp.embedding_length_per_layer_input", cfg.ple_head_dim)

    def add_q(name: str, shape: tuple[int, ...], qtype: gguf.GGMLQuantizationType, scale: float = 0.02) -> None:
        if qtype == gguf.GGMLQuantizationType.Q6_K:
            nb = shape[1] // 256
            raw = np.zeros((shape[0], nb, 210), dtype=np.uint8)
            raw[..., :192] = rng.integers(0, 256, size=(shape[0], nb, 192), dtype=np.uint8)
            raw[..., 192:208] = rng.integers(-16, 16, size=(shape[0], nb, 16), dtype=np.int8).view(np.uint8)
            raw[..., 208:210] = (
                (rng.standard_normal((shape[0], nb)) * 0.0002)
                .astype(np.float16)
                .view(np.uint8)
                .reshape(shape[0], nb, 2)
            )
            writer.add_tensor(name, raw.reshape(shape[0], nb * 210), raw_dtype=qtype)
            return
        src = (rng.standard_normal(shape) * scale).astype(np.float32)
        if qtype == gguf.GGMLQuantizationType.F32:
            writer.add_tensor(name, src)
        elif qtype == gguf.GGMLQuantizationType.F16:
            writer.add_tensor(name, src.astype(np.float16))
        elif qtype == gguf.GGMLQuantizationType.BF16:
            raw_bf16 = torch.from_numpy(src).to(torch.bfloat16).view(torch.uint16).numpy().view(np.uint8)
            writer.add_tensor(name, raw_bf16, raw_dtype=qtype)
        else:
            writer.add_tensor(name, gguf.quants.quantize(src, qtype), raw_dtype=qtype)

    ple_meta = PLETable.from_config(cfg, layer_idx=1, ple_layer_index=0)
    for k_name, vals in (
        ("qwen4exp.ple.layer_multipliers", list(ple_meta.layer_multipliers)),
        ("qwen4exp.ple.head_vocab_sizes", list(ple_meta.head_vocab_sizes)),
        ("qwen4exp.ple.head_offsets", list(ple_meta.head_offsets)),
    ):
        writer.add_key_value(k_name, vals, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)

    q4_0 = gguf.GGMLQuantizationType.Q4_0
    q4_1 = gguf.GGMLQuantizationType.Q4_1
    q5_0 = gguf.GGMLQuantizationType.Q5_0
    q8_0 = gguf.GGMLQuantizationType.Q8_0
    q6_k = gguf.GGMLQuantizationType.Q6_K
    bf16 = gguf.GGMLQuantizationType.BF16
    f16 = gguf.GGMLQuantizationType.F16
    f32 = gguf.GGMLQuantizationType.F32

    add_q("token_embd.weight", (cfg.vocab_size, cfg.hidden_size), q4_0)
    add_q("per_layer_token_embd.weight", (ple_meta.padded_vocab_size, cfg.ple_head_dim), q4_0)
    add_q("output.weight", (cfg.vocab_size, cfg.hidden_size), q6_k)
    writer.add_tensor(
        "output_hc_norm.weight", (1.0 + rng.standard_normal((cfg.hc_hidden_size,)) * 0.1).astype(np.float32)
    )
    add_q("output_hc_down.weight", (cfg.hc_lowrank, cfg.hc_hidden_size), bf16)
    add_q("output_hc_up.weight", (cfg.hc_hidden_size, cfg.hc_lowrank), bf16)

    for layer_idx in range(cfg.num_hidden_layers):
        gp = f"blk.{layer_idx}"
        for hc_tag in ("attn", "ffn"):
            writer.add_tensor(
                f"{gp}.hc_{hc_tag}_norm.weight",
                (1.0 + rng.standard_normal((cfg.hc_hidden_size,)) * 0.1).astype(np.float32),
            )
            di_qt = q4_1 if (hc_tag == "ffn" and layer_idx == 0) else q4_0
            add_q(f"{gp}.hc_{hc_tag}_down_inject.weight", (cfg.hc_lowrank + cfg.hc_count, cfg.hc_hidden_size), di_qt)
            add_q(f"{gp}.hc_{hc_tag}_up.weight", (cfg.hc_hidden_size, cfg.hc_lowrank), q4_0)
        if cfg.is_ple_layer(layer_idx):
            add_q(f"{gp}.ple_key.weight", (cfg.hc_hidden_size, cfg.ple_embed_dim), q4_0)
            add_q(f"{gp}.ple_value.weight", (cfg.hidden_size, cfg.ple_embed_dim), q4_0)
            for n_tag in ("ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"):
                writer.add_tensor(
                    f"{gp}.{n_tag}", (1.0 + rng.standard_normal((cfg.hc_hidden_size,)) * 0.1).astype(np.float32)
                )
            add_q(f"{gp}.ple_conv1d.weight", (cfg.hc_hidden_size, cfg.ple_conv_kernel_size), f16, 0.1)
        if cfg.is_linear_layer(layer_idx):
            add_q(f"{gp}.attn_qkv_gate.weight", (cfg.linear_conv_dim + cfg.linear_value_dim, cfg.hidden_size), q4_0)
            add_q(f"{gp}.ssm_beta_alpha.weight", (2 * cfg.linear_num_value_heads, cfg.hidden_size), q4_0)
            add_q(f"{gp}.ssm_conv1d.weight", (cfg.linear_conv_dim, cfg.linear_conv_kernel_dim), f32, 0.1)
            writer.add_tensor(
                f"{gp}.ssm_a", (-np.exp(rng.standard_normal((cfg.linear_num_value_heads,)) * 0.2)).astype(np.float32)
            )
            writer.add_tensor(
                f"{gp}.ssm_dt.bias", rng.uniform(-0.5, 1.5, size=(cfg.linear_num_value_heads,)).astype(np.float32)
            )
            writer.add_tensor(
                f"{gp}.ssm_norm.weight",
                (1.0 + rng.standard_normal((cfg.linear_value_head_dim,)) * 0.1).astype(np.float32),
            )
            add_q(
                f"{gp}.ssm_out.weight",
                (cfg.hidden_size, cfg.linear_value_dim),
                q8_0 if layer_idx == 0 else q4_0,
            )
        else:
            add_q(f"{gp}.attn_q.weight", (cfg.num_attention_heads * cfg.head_dim * 2, cfg.hidden_size), q6_k)
            add_q(f"{gp}.attn_k.weight", (cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size), q8_0)
            add_q(f"{gp}.attn_v.weight", (cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size), q8_0)
            add_q(f"{gp}.attn_output.weight", (cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim), q4_0)
            for n_tag in ("attn_q_norm.weight", "attn_k_norm.weight"):
                writer.add_tensor(
                    f"{gp}.{n_tag}", (1.0 + rng.standard_normal((cfg.head_dim,)) * 0.1).astype(np.float32)
                )
            add_q(f"{gp}.indexer.q_proj.weight", (cfg.indexer_n_heads * cfg.indexer_head_dim, cfg.hidden_size), bf16)
            add_q(f"{gp}.indexer.k_proj.weight", (cfg.indexer_kv_heads * cfg.indexer_head_dim, cfg.hidden_size), bf16)
            for n_tag in ("indexer.q_norm.weight", "indexer.k_norm.weight"):
                writer.add_tensor(
                    f"{gp}.{n_tag}", (1.0 + rng.standard_normal((cfg.indexer_head_dim,)) * 0.1).astype(np.float32)
                )
        add_q(f"{gp}.ffn_gate_inp.weight", (cfg.num_experts, cfg.hidden_size), f32, 0.25)
        add_q(f"{gp}.ffn_gate_inp_shexp.weight", (cfg.hidden_size,), f32, 0.1)
        shexp_qt = q5_0 if layer_idx < 2 else q8_0
        add_q(f"{gp}.ffn_gate_shexp.weight", (cfg.shared_expert_intermediate_size, cfg.hidden_size), shexp_qt)
        add_q(f"{gp}.ffn_up_shexp.weight", (cfg.shared_expert_intermediate_size, cfg.hidden_size), shexp_qt)
        add_q(f"{gp}.ffn_down_shexp.weight", (cfg.hidden_size, cfg.shared_expert_intermediate_size), shexp_qt)
        down_qt = q4_1 if layer_idx == 0 else q4_0
        add_q(f"{gp}.ffn_gate_exps.weight", (cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size), q4_0, 0.03)
        add_q(f"{gp}.ffn_up_exps.weight", (cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size), q4_0, 0.03)
        add_q(
            f"{gp}.ffn_down_exps.weight",
            (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size),
            down_qt,
            0.03,
        )
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_benchmark_end_to_end_synthetic_gguf_subprocesses(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json
    import sys

    from bench.benchmark import TIER2_PROMPTS
    from bench.full_report import main

    gguf_path = tmp_path / "tiny_full.gguf"
    _write_tiny_benchmark_gguf(gguf_path, seed=19)

    # Create a tiny valid llama.cpp fake tree where llama-logits computes matching logits
    # via CPU reference (or tiny model) and llama-bench emits a transparent OOM on baseline
    # and valid JSON on tuned.
    fake_llama = _make_fake_llama_cpp_tree(tmp_path / "llama.cpp")
    # Build a fake llama-logits executable script using current python that writes exact reference logits
    # matching the tiny synthetic GGUF so real --worker tier2 / tier3 / bench-qwen4 subprocesses run end-to-end!
    fake_logits_bin = tmp_path / "fake_llama_logits.py"
    fake_logits_bin.write_text(
        f"""#!{sys.executable}
import argparse, pathlib, struct, sys
import numpy as np
import torch
sys.path.insert(0, {REPO_ROOT!r})
from qwen4_ssd import Engine, load_gguf
from tests.eager_reference import eager

parser = argparse.ArgumentParser()
parser.add_argument("model_path")
parser.add_argument("tokens_path")
parser.add_argument("out_path")
parser.add_argument("--topk-out", default=None)
parser.add_argument("--cpu", action="store_true")
args = parser.parse_args()

prompts = [
    [int(x) for x in line.split()]
    for line in pathlib.Path(args.tokens_path).read_text().splitlines()
    if line.strip()
]
rows = []
topk_rows = []
with eager(load_gguf(
    args.model_path,
    device="cpu",
    dtype=torch.float32,
    residency=False,
    verify=False,
)) as model:
    step_layers = []
    if args.topk_out is not None:
        for layer in model.layers:
            mlp = layer.mlp
            orig_route = mlp.route
            def _rec_route(x, _orig=orig_route):
                tw, ti = _orig(x)
                step_layers.append(ti[0].to(torch.int32).cpu().numpy())
                return tw, ti
            mlp.route = _rec_route
    with Engine(model, max_seq_len=64, kv_dtype=torch.float32, residency=False) as eng:
        for p in prompts:
            eng.reset()
            for tok in p:
                step_layers.clear()
                rows.append(eng.decode_step(tok).float().numpy())
                if args.topk_out is not None:
                    topk_rows.append(np.stack(step_layers, axis=0))
arr = np.stack(rows, axis=0).astype("<f4")
pathlib.Path(args.out_path).write_bytes(arr.tobytes())
if args.topk_out is not None:
    tk_arr = np.stack(topk_rows, axis=0).astype("<i4")
    header = struct.pack("<iiii", 0x5134544B, int(tk_arr.shape[0]), int(tk_arr.shape[1]), int(tk_arr.shape[2]))
    pathlib.Path(args.topk_out).write_bytes(header + tk_arr.tobytes())
""",
        encoding="utf-8",
    )
    fake_logits_bin.chmod(0o755)

    # Fake llama-bench: OOM when -ot is absent (Baseline), JSON when -ot is present (Tuned baseline).
    fake_bench = fake_llama / "build" / "bin" / "llama-bench"
    fake_bench.write_text(
        f"""#!{sys.executable}
import json, sys
if "-ot" not in sys.argv:
    sys.stderr.write("ggml_cuda_op: CUDA error: out of memory\\n")
    sys.exit(1)
print(json.dumps([
    {{"n_prompt": 512, "n_gen": 0, "n_depth": 0, "avg_ts": 100.0, "samples_ns": [5120000000]}},
    {{"n_prompt": 0, "n_gen": 128, "n_depth": 0, "avg_ts": 10.0, "samples_ns": [12800000000]}},
    {{"n_prompt": 0, "n_gen": 128, "n_depth": 4096, "avg_ts": 8.0, "samples_ns": [16000000000]}},
]))
""",
        encoding="utf-8",
    )
    fake_bench.chmod(0o755)

    # Small synthetic prompts fitting tiny GGUF vocab_size=64 and context=64
    tiny_prompts = (
        {"name": "factual_english", "tokens": [3, 7, 11, 15, 19, 23, 27, 31]},
        {"name": "python_code", "tokens": [4, 8, 12, 16, 20, 24, 28, 32]},
        {"name": "ple_eos_reset", "tokens": [5, 9, 2, 13, 17, 2, 21, 25]},
    )
    tiny_heldout = (
        {"name": "heldout_math", "tokens": [6, 10, 14, 18, 22, 26, 30, 34]},
        {"name": "heldout_non_english", "tokens": [9, 13, 17, 21, 25, 29, 33, 37]},
        {"name": "heldout_dialogue", "tokens": [10, 14, 2, 18, 22, 2, 26, 30]},
    )
    assert len(TIER2_PROMPTS) == 3

    import bench.benchmark as bench_mod

    assert len(bench_mod.TIER2_HELDOUT_PROMPTS) == 3
    monkeypatch.setattr(bench_mod, "compile_llama_logits", lambda *a, **kw: fake_logits_bin)
    monkeypatch.setattr(bench_mod, "TIER2_PROMPTS", tiny_prompts)
    monkeypatch.setattr(bench_mod, "TIER2_HELDOUT_PROMPTS", tiny_heldout)
    # Use a test-sized Tier 3 depth + chunk size matching tiny GGUF (max_position_embeddings=64, indexer_budget=8)
    monkeypatch.setenv("QWEN4_BENCH_TIER3_DEPTH", "16")
    monkeypatch.setenv("QWEN4_BENCH_PREFILL_CHUNK", "4")
    monkeypatch.setenv("QWEN4_BENCH_TG_LEN", "4")
    monkeypatch.setenv("QWEN4_BENCH_PP_LEN", "8")
    monkeypatch.setenv("QWEN4_BENCH_DEPTH", "12")
    monkeypatch.setenv("PATH", str(tmp_path / "empty_bin"))

    out_dir = tmp_path / "bench_out"
    # Test in-process via main() (so monkeypatched fake_logits_bin & tiny_prompts apply)
    rc = main(
        [
            "--model",
            str(gguf_path),
            "--llama-cpp-dir",
            str(fake_llama),
            "--device",
            "cpu",
            "--max-context",
            "64",
            "--vram-cache-mb",
            "0.25",
            "--ram-cache-mb",
            "0.25",
            "--reps",
            "1",
            "--no-verify",
            "--out-dir",
            str(out_dir),
            "--json",
        ]
    )
    assert rc == 0
    report = json.loads((out_dir / "benchmark-report.json").read_text(encoding="utf-8"))
    tier2 = report["parity"]["tier2"]
    assert tier2["passed"] is True
    assert tier2["original"]["passed"] is True
    assert tier2["heldout"]["passed"] is True
    assert tier2["router_check"]["passed"] is True
    assert tier2["original"]["free_running"]["metrics"]["all_finite"] is True
    assert tier2["original"]["llama_cpu_vs_cuda"]["status"] == "ok"
    assert report["parity"]["tier3"]["passed"] is True
    assert report["parity"]["tier3"]["real_text"]["passed"] is True
    assert report["parity"]["tier3"]["pytorch_triton_replay"]["passed"] is True
    assert report["parity"]["tier3"]["pytorch_triton_replay"]["router_check"]["passed"] is True
    assert "cold_tg128_d0" in report["qwen4_ssd"]["cells"]
    assert "warm_tg128_d0" in report["qwen4_ssd"]["cells"]
    assert "warm_tg128_d4096" in report["qwen4_ssd"]["cells"]
    assert "cold_tg128_d4096" in report["qwen4_ssd"]["cells"]
    assert "pp512_d0" in report["qwen4_ssd"]["cells"]
    assert report["baselines"]["llama-baseline"]["status"] == "oom"
    assert report["baselines"]["llama-tuned"]["status"] == "ok"
    assert report["baselines"]["magnitude"]["status"] == "not_installed"


def test_verified_stat_token_and_receipt_behavior(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import argparse
    import hashlib

    import qwen4_ssd.loader as loader_mod
    from bench.benchmark import _create_verified_receipt, _load_verified_stat_token

    gguf_path = tmp_path / "tiny_verified.gguf"
    _write_tiny_benchmark_gguf(gguf_path, seed=23)
    actual_sha = hashlib.sha256(gguf_path.read_bytes()).hexdigest()

    hash_calls = 0
    orig_compute = loader_mod.compute_sha256

    def counting_sha(p: Path) -> str:
        nonlocal hash_calls
        hash_calls += 1
        return orig_compute(p)

    monkeypatch.setattr(loader_mod, "compute_sha256", counting_sha)

    receipt = _create_verified_receipt(gguf_path, tmp_path, sha256=actual_sha)
    assert receipt is not None
    receipt_path, nonce = receipt

    monkeypatch.setenv("QWEN4_BENCH_VERIFIED_NONCE", nonce)
    args = argparse.Namespace(verified_receipt=str(receipt_path))
    token = _load_verified_stat_token(args)
    assert token is not None

    # Matching verified stat token skips re-hashing while keeping verify=True.
    resolved = loader_mod.resolve_gguf_path(
        gguf_path, expected_sha256=actual_sha, verify=True, _verified_stat_token=token
    )
    assert resolved == gguf_path
    assert hash_calls == 0

    # Wrong nonce causes receipt rejection (token ignored -> full hash).
    monkeypatch.setenv("QWEN4_BENCH_VERIFIED_NONCE", "wrong-nonce")
    assert _load_verified_stat_token(args) is None

    # Mismatched expected digest falls back to full compute_sha256 and raises on mismatch.
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        loader_mod.resolve_gguf_path(
            gguf_path, expected_sha256="0" * 64, verify=True, _verified_stat_token=token
        )
    assert hash_calls == 1

    # Mutated file size invalidates the stat token even with matching nonce.
    st = gguf_path.stat()
    stale_token = (st.st_dev, st.st_ino, st.st_size + 1, st.st_mtime_ns, actual_sha)
    resolved2 = loader_mod.resolve_gguf_path(
        gguf_path, expected_sha256=actual_sha, verify=True, _verified_stat_token=stale_token
    )
    assert resolved2 == gguf_path
    assert hash_calls == 2

    # Pinned filename still rejects verify=False regardless of receipt/token.
    pinned_named = tmp_path / loader_mod.PINNED_Q4_0_GGUF.filename
    pinned_named.write_bytes(b"fake")
    with pytest.raises(ValueError, match="Cannot skip SHA-256"):
        loader_mod.resolve_gguf_path(pinned_named, verify=False, _verified_stat_token=token)


def test_tier2_diag_worker_paths_and_npz_diff(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import json

    import numpy as np

    from bench.benchmark import _worker_main

    gguf_path = tmp_path / "tiny_diag.gguf"
    _write_tiny_benchmark_gguf(gguf_path, seed=31)
    prompts = [
        {"name": "p0", "tokens": [3, 7, 11, 2, 15]},
        {"name": "p1", "tokens": [4, 8, 12, 16, 20]},
    ]
    prompts_json = tmp_path / "prompts.json"
    prompts_json.write_text(json.dumps(prompts), encoding="utf-8")

    # Build a synthetic ref logits file matching total_tokens (10 x 64 float32).
    rng = np.random.default_rng(7)
    ref_arr = rng.normal(size=(10, 64)).astype("<f4")
    ref_path = tmp_path / "ref.f32"
    ref_path.write_bytes(ref_arr.tobytes())

    monkeypatch.setenv("QWEN4_BENCH_PREFILL_CHUNK", "4")
    eager_json = tmp_path / "eager.json"
    eager_npz = tmp_path / "eager.npz"
    rc_eager = _worker_main(
        [
            "--worker",
            "tier2-diag",
            "--diag-mode",
            "eager_pytorch",
            "--model",
            str(gguf_path),
            "--prompts-json",
            str(prompts_json),
            "--ref-logits",
            str(ref_path),
            "--device",
            "cpu",
            "--max-context",
            "32",
            "--prompt-indices",
            "0",
            "--max-tokens",
            "4",
            "--no-verify",
            "--out-logits",
            str(eager_npz),
            "--out-json",
            str(eager_json),
        ]
    )
    assert rc_eager == 0
    assert eager_npz.is_file()

    cached_json = tmp_path / "cached.json"
    rc_cached = _worker_main(
        [
            "--worker",
            "tier2-diag",
            "--diag-mode",
            "cached_pytorch",
            "--model",
            str(gguf_path),
            "--prompts-json",
            str(prompts_json),
            "--ref-logits",
            str(ref_path),
            "--device",
            "cpu",
            "--max-context",
            "32",
            "--ram-cache-mb",
            "0.25",
            "--vram-cache-mb",
            "0.25",
            "--prompt-indices",
            "0",
            "--max-tokens",
            "4",
            "--no-verify",
            "--compare-npz",
            str(eager_npz),
            "--out-json",
            str(cached_json),
        ]
    )
    assert rc_cached == 0
    report = json.loads(cached_json.read_text(encoding="utf-8"))
    assert report["diag_mode"] == "cached_pytorch"
    assert len(report["prompts"]) == 1
    p0 = report["prompts"][0]
    assert len(p0["per_token"]["decode_vs_ref"]) == 4
    assert len(p0["per_token"]["prefill_vs_decode"]) == 4
    assert p0["decode_vs_compare_summary"]["min_cosine_similarity"] > 0.99999
    assert p0["prefill_vs_compare_summary"]["min_cosine_similarity"] > 0.99999

    trace_eager_json = tmp_path / "trace_eager_fp32.json"
    trace_eager_npz = tmp_path / "trace_eager_fp32.npz"
    rc_trace_eager = _worker_main(
        [
            "--worker",
            "tier2-diag",
            "--diag-mode",
            "eager_pytorch",
            "--diag-dtype",
            "float32",
            "--trace-layers",
            "--model",
            str(gguf_path),
            "--prompts-json",
            str(prompts_json),
            "--ref-logits",
            str(ref_path),
            "--device",
            "cpu",
            "--max-context",
            "32",
            "--prompt-indices",
            "0",
            "--max-tokens",
            "4",
            "--no-verify",
            "--out-logits",
            str(trace_eager_npz),
            "--out-json",
            str(trace_eager_json),
        ]
    )
    assert rc_trace_eager == 0
    trace_cached_json = tmp_path / "trace_cached_fp32.json"
    rc_trace_cached = _worker_main(
        [
            "--worker",
            "tier2-diag",
            "--diag-mode",
            "cached_pytorch",
            "--diag-dtype",
            "float32",
            "--trace-layers",
            "--model",
            str(gguf_path),
            "--prompts-json",
            str(prompts_json),
            "--ref-logits",
            str(ref_path),
            "--device",
            "cpu",
            "--max-context",
            "32",
            "--ram-cache-mb",
            "0.25",
            "--vram-cache-mb",
            "0.25",
            "--prompt-indices",
            "0",
            "--max-tokens",
            "4",
            "--no-verify",
            "--compare-npz",
            str(trace_eager_npz),
            "--out-json",
            str(trace_cached_json),
        ]
    )
    assert rc_trace_cached == 0
    trace_rep = json.loads(trace_cached_json.read_text(encoding="utf-8"))
    assert trace_rep["diag_dtype"] == "float32"
    layer_trace = trace_rep["prompts"][0]["layer_trace"]
    assert len(layer_trace) > 0
    assert max(max(entry["dec_vs_cmp_layer_out_max"]) for entry in layer_trace) < 1e-4
    with np.load(trace_eager_npz) as trace_z:
        assert "p0_l0_dec_topk" in trace_z
        assert "p0_l0_dec_margin9" in trace_z
        assert trace_z["p0_l0_dec_mlp_in"].dtype == np.float32


def test_tier2_router_check_negative_control_and_heldout_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json
    import struct
    import sys
    from typing import Any, cast

    import numpy as np
    import torch

    from bench.benchmark import (
        TIER2_ROUTER_MAX_LOGIT_GAP,
        TIER2_ROUTER_MAX_PROB_GAP,
        TOPK_TRACE_MAGIC,
        ParityGateError,
        _worker_main,
        evaluate_tier2_router_check,
        run_benchmark,
    )
    from qwen4_ssd import Engine, load_gguf

    assert TIER2_ROUTER_MAX_PROB_GAP == pytest.approx(0.0025)
    assert TIER2_ROUTER_MAX_LOGIT_GAP == pytest.approx(0.25)

    # 1. Unit checks on evaluate_tier2_router_check boundary & failure paths.
    r_empty = evaluate_tier2_router_check([], total_layer_tokens=0)
    assert r_empty["passed"] is False

    r_zero = evaluate_tier2_router_check([], total_layer_tokens=2400)
    assert r_zero["passed"] is True
    assert r_zero["disagreement_count"] == 0
    assert r_zero["disagreement_rate"] == pytest.approx(0.0)

    r_near = evaluate_tier2_router_check(
        [{"prob_gap": 0.0024, "logit_gap": 0.24, "max_llama_rank": 9}],
        total_layer_tokens=2400,
    )
    assert r_near["passed"] is True

    r_prob_fail = evaluate_tier2_router_check(
        [{"prob_gap": 0.00251, "logit_gap": 0.20, "max_llama_rank": 9}],
        total_layer_tokens=2400,
    )
    assert r_prob_fail["passed"] is False
    assert any("max_prob_gap" in msg for msg in r_prob_fail["failures"])

    r_logit_fail = evaluate_tier2_router_check(
        [{"prob_gap": 0.0020, "logit_gap": 0.251, "max_llama_rank": 9}],
        total_layer_tokens=2400,
    )
    assert r_logit_fail["passed"] is False
    assert any("max_logit_gap" in msg for msg in r_logit_fail["failures"])

    r_nan = evaluate_tier2_router_check(
        [{"prob_gap": float("nan"), "logit_gap": 0.1, "max_llama_rank": 8}],
        total_layer_tokens=10,
    )
    assert r_nan["passed"] is False

    # 2. Isolated --worker tier2 --raw-only + --worker tier2-score negative control (--break-router).
    gguf_path = tmp_path / "tiny_ctrl.gguf"
    _write_tiny_benchmark_gguf(gguf_path, seed=29)
    prompts: list[dict[str, Any]] = [
        {"name": "p0", "tokens": [3, 7, 11, 15, 19, 23]},
        {"name": "p1", "tokens": [4, 8, 12, 16, 20, 24]},
    ]
    prompts_json = tmp_path / "ctrl_prompts.json"
    prompts_json.write_text(json.dumps(prompts), encoding="utf-8")

    ref_logits_path = tmp_path / "ctrl_ref.f32"
    ref_topk_path = tmp_path / "ctrl_ref.q4tk"
    rows = []
    topk_rows = []
    with load_gguf(
        gguf_path,
        device="cpu",
        dtype=torch.float32,
        kv_dtype=torch.float32,
        residency=False,
        verify=False,
    ) as ref_model:
        step_layers: list[np.ndarray] = []
        for layer in ref_model.layers:
            mlp = cast(Any, layer.mlp)
            orig_route = mlp.route

            def _rec_route(x: torch.Tensor, _orig: Any = orig_route) -> tuple[torch.Tensor, torch.Tensor]:
                tw, ti = _orig(x)
                step_layers.append(ti[0].to(torch.int32).cpu().numpy())
                return tw, ti

            mlp.route = _rec_route
        with Engine(ref_model, max_seq_len=32, kv_dtype=torch.float32, residency=False) as ref_eng:
            for p in prompts:
                ref_eng.reset()
                for tok in p["tokens"]:
                    step_layers.clear()
                    rows.append(ref_eng.decode_step(int(tok)).float().numpy())
                    topk_rows.append(np.stack(step_layers, axis=0))

    ref_logits_path.write_bytes(np.stack(rows, axis=0).astype("<f4").tobytes())
    tk_arr = np.stack(topk_rows, axis=0).astype("<i4")
    ref_topk_path.write_bytes(
        struct.pack("<iiii", TOPK_TRACE_MAGIC, int(tk_arr.shape[0]), int(tk_arr.shape[1]), int(tk_arr.shape[2]))
        + tk_arr.tobytes()
    )

    monkeypatch.setenv("QWEN4_BENCH_PREFILL_CHUNK", "4")
    clean_save = tmp_path / "clean_save"
    clean_raw = tmp_path / "clean_raw.json"
    clean_out = tmp_path / "clean_out.json"
    assert (
        _worker_main(
            [
                "--worker",
                "tier2",
                "--model",
                str(gguf_path),
                "--prompts-json",
                str(prompts_json),
                "--ref-logits",
                str(ref_logits_path),
                "--ref-topk",
                str(ref_topk_path),
                "--save-dir",
                str(clean_save),
                "--raw-out-json",
                str(clean_raw),
                "--raw-only",
                "--out-json",
                str(clean_out),
                "--device",
                "cpu",
                "--max-context",
                "32",
                "--vram-cache-mb",
                "0.25",
                "--ram-cache-mb",
                "0.25",
                "--no-verify",
            ]
        )
        == 0
    )
    assert not clean_out.exists()
    assert _worker_main(["--worker", "tier2-score", "--raw-json", str(clean_raw), "--out-json", str(clean_out)]) == 0
    clean_rep = json.loads(clean_out.read_text(encoding="utf-8"))
    assert clean_rep["passed"] is True
    assert clean_rep["router_check"]["passed"] is True

    brk_save = tmp_path / "brk_save"
    brk_raw = tmp_path / "brk_raw.json"
    brk_out = tmp_path / "brk_out.json"
    assert (
        _worker_main(
            [
                "--worker",
                "tier2",
                "--model",
                str(gguf_path),
                "--prompts-json",
                str(prompts_json),
                "--ref-logits",
                str(ref_logits_path),
                "--ref-topk",
                str(ref_topk_path),
                "--save-dir",
                str(brk_save),
                "--raw-out-json",
                str(brk_raw),
                "--raw-only",
                "--break-router",
                "--out-json",
                str(brk_out),
                "--device",
                "cpu",
                "--max-context",
                "32",
                "--vram-cache-mb",
                "0.25",
                "--ram-cache-mb",
                "0.25",
                "--no-verify",
            ]
        )
        == 0
    )
    assert _worker_main(["--worker", "tier2-score", "--raw-json", str(brk_raw), "--out-json", str(brk_out)]) == 1
    brk_rep = json.loads(brk_out.read_text(encoding="utf-8"))
    assert brk_rep["passed"] is False
    assert brk_rep["router_check"]["passed"] is False
    assert any("[router]" in f for f in brk_rep["failures"])

    # 3. Failing held-out set aborts run_benchmark even when the original set passes.
    fake_llama = _make_fake_llama_cpp_tree(tmp_path / "llama_held_fail")
    held_fail_bin = tmp_path / "fake_llama_heldout_fail.py"
    held_fail_bin.write_text(
        f"""#!{sys.executable}
import argparse, pathlib, struct, sys
import numpy as np
import torch
sys.path.insert(0, {REPO_ROOT!r})
from qwen4_ssd import Engine, load_gguf
from tests.eager_reference import eager

parser = argparse.ArgumentParser()
parser.add_argument("model_path")
parser.add_argument("tokens_path")
parser.add_argument("out_path")
parser.add_argument("--topk-out", default=None)
parser.add_argument("--cpu", action="store_true")
args = parser.parse_args()

prompts = [
    [int(x) for x in line.split()]
    for line in pathlib.Path(args.tokens_path).read_text().splitlines()
    if line.strip()
]
rows, topk_rows = [], []
is_heldout = "heldout" in pathlib.Path(args.tokens_path).name
with eager(load_gguf(
    args.model_path,
    device="cpu",
    dtype=torch.float32,
    residency=False,
    verify=False,
)) as model:
    step_layers = []
    if args.topk_out is not None:
        for layer in model.layers:
            mlp = layer.mlp
            orig_route = mlp.route
            def _rec_route(x, _orig=orig_route):
                tw, ti = _orig(x)
                step_layers.append(ti[0].to(torch.int32).cpu().numpy())
                return tw, ti
            mlp.route = _rec_route
    with Engine(model, max_seq_len=64, kv_dtype=torch.float32, residency=False) as eng:
        for p in prompts:
            eng.reset()
            for tok in p:
                step_layers.clear()
                row = eng.decode_step(tok).float().numpy()
                if is_heldout and not args.cpu:
                    row = -row
                rows.append(row)
                if args.topk_out is not None:
                    topk_rows.append(np.stack(step_layers, axis=0))
pathlib.Path(args.out_path).write_bytes(np.stack(rows, axis=0).astype("<f4").tobytes())
if args.topk_out is not None:
    tk_arr = np.stack(topk_rows, axis=0).astype("<i4")
    header = struct.pack("<iiii", 0x5134544B, int(tk_arr.shape[0]), int(tk_arr.shape[1]), int(tk_arr.shape[2]))
    pathlib.Path(args.topk_out).write_bytes(header + tk_arr.tobytes())
""",
        encoding="utf-8",
    )
    held_fail_bin.chmod(0o755)

    import bench.benchmark as bench_mod

    monkeypatch.setattr(bench_mod, "compile_llama_logits", lambda *a, **kw: held_fail_bin)
    monkeypatch.setattr(
        bench_mod,
        "TIER2_PROMPTS",
        ({"name": "p0", "tokens": [3, 7, 11, 15, 19, 23]},),
    )
    monkeypatch.setattr(
        bench_mod,
        "TIER2_HELDOUT_PROMPTS",
        ({"name": "h0", "tokens": [6, 10, 14, 18, 22, 26]},),
    )
    fail_out = tmp_path / "held_fail_out"
    with pytest.raises(ParityGateError):
        run_benchmark(
            model=gguf_path,
            llama_cpp_dir=fake_llama,
            device="cpu",
            max_context=64,
            vram_cache_mb=0.25,
            ram_cache_mb=0.25,
            reps=1,
            no_verify=True,
            parity_only=True,
            out_dir=fail_out,
        )
    saved_t2 = json.loads((fail_out / "tier2-parity.json").read_text(encoding="utf-8"))
    assert saved_t2["passed"] is False
    assert saved_t2["original"]["passed"] is True
    assert saved_t2["heldout"]["passed"] is False


def test_tier3_corrupt_cached_slot_negative_control_and_realtext_sequences(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    from bench.benchmark import TIER3_REALTEXT_TOKENS, _build_tier3_sequences, _worker_main

    assert len(TIER3_REALTEXT_TOKENS) == 2056
    d0_rt, pre_rt, dec_rt = _build_tier3_sequences(
        248320, 248044, tier3_depth=2048, decode_len=8, prompt_kind="real_text"
    )
    assert len(pre_rt) == 2048 and len(dec_rt) == 8
    assert pre_rt == list(TIER3_REALTEXT_TOKENS[:2048])
    assert dec_rt == list(TIER3_REALTEXT_TOKENS[2048:2056])
    assert len(d0_rt) == 8

    gguf_path = tmp_path / "tiny_corrupt_slot.gguf"
    _write_tiny_benchmark_gguf(gguf_path, seed=41)
    monkeypatch.setenv("QWEN4_BENCH_PREFILL_CHUNK", "4")
    monkeypatch.setenv("QWEN4_BENCH_TIER3_DECODE_LEN", "4")

    ref_f32 = tmp_path / "ref.f32"
    ref_meta = tmp_path / "ref_meta.json"
    assert (
        _worker_main(
            [
                "--worker",
                "tier3-ref",
                "--model",
                str(gguf_path),
                "--max-context",
                "64",
                "--tier3-depth",
                "16",
                "--out-ref",
                str(ref_f32),
                "--out-json",
                str(ref_meta),
                "--device",
                "cpu",
                "--no-verify",
            ]
        )
        == 0
    )

    clean_json = tmp_path / "clean_t3.json"
    assert (
        _worker_main(
            [
                "--worker",
                "tier3-check",
                "--model",
                str(gguf_path),
                "--ref-logits",
                str(ref_f32),
                "--ref-meta",
                str(ref_meta),
                "--max-context",
                "64",
                "--vram-cache-mb",
                "0.5",
                "--ram-cache-mb",
                "0.25",
                "--out-json",
                str(clean_json),
                "--device",
                "cpu",
                "--no-verify",
            ]
        )
        == 0
    )
    clean_rep = json.loads(clean_json.read_text(encoding="utf-8"))
    assert clean_rep["passed"] is True

    corrupt_json = tmp_path / "corrupt_t3.json"
    rc_corrupt = _worker_main(
        [
            "--worker",
            "tier3-check",
            "--model",
            str(gguf_path),
            "--ref-logits",
            str(ref_f32),
            "--ref-meta",
            str(ref_meta),
            "--max-context",
            "64",
            "--vram-cache-mb",
            "0.5",
            "--ram-cache-mb",
            "0.25",
            "--corrupt-cached-slot",
            "--out-json",
            str(corrupt_json),
            "--device",
            "cpu",
            "--no-verify",
        ]
    )
    assert rc_corrupt == 1
    corrupt_rep = json.loads(corrupt_json.read_text(encoding="utf-8"))
    assert corrupt_rep["passed"] is False
    assert corrupt_rep["metrics"]["max_abs_error"] > 0.01
    assert corrupt_rep["corrupted_slot"]["vram_slot_id"] >= 0









def test_llama_bench_cells_run_separately_and_keep_finished_cells(tmp_path: Path) -> None:
    from bench.benchmark import run_llama_bench_cells, tuned_llama_bench_command

    fake = tmp_path / "llama-bench"
    fake.write_text(
        f"""#!{sys.executable}
import json, sys, time
arg = lambda flag: int(sys.argv[sys.argv.index(flag) + 1])
if arg("-d") == 4096:
    time.sleep(30)
print(json.dumps([{{"n_prompt": arg("-p"), "n_gen": arg("-n"), "n_depth": arg("-d"), "avg_ts": 5.0}}]))
""",
        encoding="utf-8",
    )
    fake.chmod(0o755)

    result = run_llama_bench_cells(
        "llama-tuned", tuned_llama_bench_command(fake, tmp_path / "m.gguf", repetitions=1), timeout_s=3.0
    )
    assert result["status"] == "timeout"
    assert result["cell_status"] == {"pp512_d0": "ok", "tg128_d0": "ok", "tg128_d4096": "timeout"}
    assert sorted(result["cells"]) == ["pp512_d0", "tg128_d0"]
    assert result["cells"]["tg128_d0"]["median_tok_s"] == 5.0


def test_cgroup_memory_max_reports_the_tightest_ancestor_limit(tmp_path: Path) -> None:
    from bench.benchmark import cgroup_memory_max_bytes

    leaf = tmp_path / "fs" / "user.slice" / "run.scope"
    leaf.mkdir(parents=True)
    (leaf / "memory.max").write_text("3758096384\n", encoding="utf-8")
    (leaf.parent / "memory.max").write_text("max\n", encoding="utf-8")
    proc = tmp_path / "cgroup"
    proc.write_text("0::/user.slice/run.scope\n", encoding="utf-8")

    assert cgroup_memory_max_bytes(proc, tmp_path / "fs") == 3758096384
    (leaf / "memory.max").write_text("max\n", encoding="utf-8")
    assert cgroup_memory_max_bytes(proc, tmp_path / "fs") is None


def test_ac_power_online_reads_only_mains_supplies(tmp_path: Path) -> None:
    from bench.benchmark import ac_power_online

    assert ac_power_online(tmp_path) is None
    for name, kind, online in (("BAT1", "Battery", "1"), ("AC1", "Mains", "0")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "type").write_text(f"{kind}\n", encoding="utf-8")
        (tmp_path / name / "online").write_text(f"{online}\n", encoding="utf-8")
    assert ac_power_online(tmp_path) is False
    (tmp_path / "AC1" / "online").write_text("1\n", encoding="utf-8")
    assert ac_power_online(tmp_path) is True


def test_benchmark_tier2_replay_and_tier3_workers_work_on_cuda(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import json

    import numpy as np
    import torch

    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for CUDA-graph benchmark workers")

    from bench.benchmark import _run_tier2_eval_pass, _worker_main
    from qwen4_ssd import Engine, load_gguf

    # Strip the pytest CPU oracle wrapper so the test reflects standalone bench subprocesses.
    graph_decode = getattr(Engine.decode_step, "graph_decode_step", Engine.decode_step)
    monkeypatch.setattr(Engine, "decode_step", graph_decode)

    gguf_path = tmp_path / "tiny_cuda_bench.gguf"
    _write_tiny_benchmark_gguf(gguf_path, seed=53)
    monkeypatch.setenv("QWEN4_BENCH_PREFILL_CHUNK", "4")
    monkeypatch.setenv("QWEN4_BENCH_TIER3_DECODE_LEN", "4")

    ref_f32 = tmp_path / "ref_cuda.f32"
    ref_meta = tmp_path / "ref_cuda_meta.json"
    assert (
        _worker_main(
            [
                "--worker",
                "tier3-ref",
                "--model",
                str(gguf_path),
                "--max-context",
                "64",
                "--tier3-depth",
                "16",
                "--out-ref",
                str(ref_f32),
                "--out-json",
                str(ref_meta),
                "--device",
                "cuda",
                "--no-verify",
            ]
        )
        == 0
    )

    corrupt_json = tmp_path / "corrupt_cuda_t3.json"
    rc_corrupt = _worker_main(
        [
            "--worker",
            "tier3-check",
            "--model",
            str(gguf_path),
            "--ref-logits",
            str(ref_f32),
            "--ref-meta",
            str(ref_meta),
            "--max-context",
            "64",
            "--vram-cache-mb",
            "0.5",
            "--ram-cache-mb",
            "0.25",
            "--corrupt-cached-slot",
            "--out-json",
            str(corrupt_json),
            "--device",
            "cuda",
            "--no-verify",
        ]
    )
    assert rc_corrupt == 1
    corrupt_rep = json.loads(corrupt_json.read_text(encoding="utf-8"))
    assert corrupt_rep["passed"] is False
    assert corrupt_rep["corrupted_slot"]["vram_slot_id"] >= 0

    prompts = [{"name": "cuda_replay", "tokens": [3, 7, 11, 15, 19, 23]}]
    save_dir = tmp_path / "tier2_cuda"
    save_dir.mkdir()
    with (
        load_gguf(gguf_path, device="cuda", dtype=torch.float32, max_seq_len=64, verify=False) as model,
        Engine(model, max_seq_len=64, kv_dtype=torch.float32, vram_cache_mb=0.5, ram_cache_mb=0.25) as engine,
    ):
        free_paths, _, _ = _run_tier2_eval_pass(
            engine, prompts, vocab_size=model.config.vocab_size, prefill_chunk=4, save_dir=save_dir, prefix="free"
        )
        forced_topk = np.zeros((6, model.config.num_hidden_layers, model.config.num_experts_per_tok), dtype=np.int32)
        forced_topk[..., 1] = 1
        replay_paths, _, total_lt = _run_tier2_eval_pass(
            engine,
            prompts,
            vocab_size=model.config.vocab_size,
            prefill_chunk=4,
            save_dir=save_dir,
            prefix="replay",
            llama_topk=forced_topk,
        )
        assert total_lt == 3 * 6 * model.config.num_hidden_layers
        free_dec = np.load(free_paths["decode"])
        replay_dec = np.load(replay_paths["decode"])
        assert not np.allclose(free_dec, replay_dec, atol=1e-4)
