"""llama.cpp on the Headline benchmark (ADR-0007): the Baseline and the Tuned baseline.

Both run the same eight committed prompts as ``bench.headline`` (same tokens, from the same tokenizer), 128 greedy
tokens each, at a 4,608-token context, in the same 4.25 GiB swapless cgroup behind the same GPU lock, and write a
report in the same JSON format. ``llama-bench`` cannot take real prompts, so a small C++ helper is compiled against the
local llama.cpp build and run once per prompt, with the model evicted from the page cache first (a cold start).

- ``baseline``: every expert on the CPU, everything else on the GPU. With no offload flags at all llama.cpp runs out of
  GPU memory on this 4 GiB card (the 19 GiB model does not fit), so this is the lightest setting that loads.
- ``tuned``: all layers on the GPU, experts of the first three layers on the GPU and the rest on the CPU.

Do not wrap either command in ``flock``: they take the GPU lock themselves, after the (slow) tokenising and compiling.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from bench.headline import (
    GPU_LOCK_PATH,
    MAX_CONTEXT,
    MEMORY_CAP_BYTES,
    N_TOKENS,
    WORKER_RESULT_NAME,
    Runner,
    _run_subprocess,
    build_report,
    cgroup_scope_argv,
    check_power,
    encode_prompt,
    load_headline_prompts,
    run_worker_locked,
    write_report,
)

EXIT_LLAMA_FAILED = 4
BASELINE_FLAGS: tuple[str, ...] = (
    "-ngl", "99",
    "-fa", "1",
    "-ctk", "f16",
    "-ctv", "f16",
    "-lzm", "auto",
    "-ot", r"\.ffn_(gate|up|down)_exps\.weight=CPU",
)  # fmt: skip
# The best known llama.cpp setting for this laptop: the experts of layers 0-2 stay on the GPU, the rest go to the CPU.
TUNED_FLAGS: tuple[str, ...] = (
    "-ngl", "99",
    "-fa", "1",
    "-ctk", "f16",
    "-ctv", "f16",
    "-lzm", "auto",
    "-ot", r"blk\.([3-9]|[1-3][0-9])\.ffn_(gate|up|down)_exps\.weight=CPU",
)  # fmt: skip
FLAGS = {"baseline": BASELINE_FLAGS, "tuned": TUNED_FLAGS}
TOKENS_FILE_PLACEHOLDER = "<prompt tokens file>"
PREPARED_NAME = "prepared.json"
Prepare = Callable[[list[str]], dict[str, Any]]
# (argv, env) -> (exit code, stdout, stderr tail, peak resident bytes of the child)
HelperRunner = Callable[[list[str], Mapping[str, str]], tuple[int, str, str, int]]

LLAMA_HEADLINE_CPP = r"""#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

static double now_seconds() {
    return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

// Bytes in use across all GPU devices (other programs included, so callers subtract a reading taken before loading).
static size_t gpu_bytes_used() {
    size_t used = 0;
    for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
        auto * dev = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU) {
            size_t free_bytes = 0, total_bytes = 0;
            ggml_backend_dev_memory(dev, &free_bytes, &total_bytes);
            used += total_bytes - free_bytes;
        }
    }
    return used;
}

static llama_token argmax(const float * logits, int n) {
    return static_cast<llama_token>(std::max_element(logits, logits + n) - logits);
}

// Decode tokens[0..n) at positions first_pos.. ; only the last token's logits are kept, and only if asked for.
static bool decode_tokens(llama_context * ctx, llama_batch_ext * batch, const llama_token * tokens, size_t n,
                          size_t first_pos, bool logits_on_last) {
    llama_batch_ext_clear(batch);
    for (size_t i = 0; i < n; ++i) {
        const llama_pos pos = static_cast<llama_pos>(first_pos + i);
        const int index = llama_batch_ext_add_token(batch, 0, tokens[i]);
        if (index < 0 || !llama_batch_ext_set_pos(batch, index, &pos) ||
            !llama_batch_ext_set_output_logits(batch, index, logits_on_last && i + 1 == n)) {
            return false;
        }
    }
    return llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) == 0;
}

int main(int argc, char ** argv) {
    const char * model_path = nullptr;
    const char * tokens_path = nullptr;
    int n_ctx = 4608, n_predict = 128, n_gpu_layers = -2;
    int flash_attn = -1;
    std::string lazy_mode;
    std::vector<std::string> override_patterns;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        const char * value = i + 1 < argc ? argv[i + 1] : nullptr;
        if (value == nullptr) {
            std::cerr << "missing value for " << arg << "\n";
            return 2;
        }
        ++i;
        if (arg == "-m") model_path = value;
        else if (arg == "--tokens") tokens_path = value;
        else if (arg == "-c") n_ctx = std::atoi(value);
        else if (arg == "-n") n_predict = std::atoi(value);
        else if (arg == "-ngl") n_gpu_layers = std::atoi(value);
        else if (arg == "-fa") flash_attn = std::atoi(value);
        else if (arg == "-lzm") lazy_mode = value;
        else if ((arg == "-ctk" || arg == "-ctv") && std::strcmp(value, "f16") == 0) {}  // llama.cpp's default
        else if (arg == "-ot") {
            const std::string spec = value;
            const std::string suffix = "=CPU";
            if (spec.size() <= suffix.size() || spec.compare(spec.size() - suffix.size(), suffix.size(), suffix) != 0) {
                std::cerr << "-ot only supports PATTERN=CPU\n";
                return 2;
            }
            override_patterns.push_back(spec.substr(0, spec.size() - suffix.size()));
        } else {
            std::cerr << "unknown argument: " << arg << "\n";
            return 2;
        }
    }
    if (model_path == nullptr || tokens_path == nullptr || n_predict < 1) {
        std::cerr << "usage: llama-headline -m model.gguf --tokens tokens.txt [-c ctx] [-n tokens] [-ngl N] [-fa 0|1]"
                     " [-ctk f16] [-ctv f16] [-lzm off|auto|on] [-ot PATTERN=CPU]...\n";
        return 2;
    }

    std::vector<llama_token> tokens;
    {
        std::ifstream input(tokens_path);
        for (llama_token token; input >> token; ) tokens.push_back(token);
        if (tokens.empty() || !input.eof()) {
            std::cerr << "could not read prompt tokens\n";
            return 1;
        }
    }
    if (static_cast<int>(tokens.size()) + n_predict > n_ctx) {
        std::cerr << "prompt plus generated tokens do not fit in the context\n";
        return 1;
    }

    llama_log_set([](ggml_log_level level, const char * message, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) std::fputs(message, stderr);
    }, nullptr);
    if (const char * backend_dir = std::getenv("QWEN4_LLAMA_BACKEND_DIR")) {
        if (*backend_dir != '\0') ggml_backend_load_all_from_path(backend_dir);
    }
    llama_backend_init();
    const size_t vram_before = gpu_bytes_used();

    std::vector<llama_model_tensor_buft_override> overrides;
    for (const auto & pattern : override_patterns) {
        overrides.push_back({pattern.c_str(), ggml_backend_cpu_buffer_type()});
    }
    overrides.push_back({nullptr, nullptr});

    auto model_params = llama_model_default_params();  // flags not given keep llama.cpp's defaults
    if (n_gpu_layers != -2) model_params.n_gpu_layers = n_gpu_layers;
    if (lazy_mode == "off") model_params.lazy_mode = LLAMA_LAZY_MODE_OFF;
    else if (lazy_mode == "auto") model_params.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    else if (lazy_mode == "on") model_params.lazy_mode = LLAMA_LAZY_MODE_ON;
    if (!override_patterns.empty()) model_params.tensor_buft_overrides = overrides.data();

    auto * model = llama_model_load_from_file(model_path, model_params);
    if (!model) {
        // The Pinned GGUF names a pre-tokenizer older llama.cpp builds do not know; only token IDs are fed in here.
        llama_model_kv_override pre_override[2] = {};
        pre_override[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        std::snprintf(pre_override[0].key, sizeof(pre_override[0].key), "%s", "tokenizer.ggml.pre");
        std::snprintf(pre_override[0].val_str, sizeof(pre_override[0].val_str), "%s", "qwen35");
        pre_override[1].key[0] = '\0';
        model_params.kv_overrides = pre_override;
        model = llama_model_load_from_file(model_path, model_params);
    }
    if (!model) {
        std::cerr << "failed to load model\n";
        return 1;
    }

    auto ctx_params = llama_context_default_params();
    ctx_params.n_ctx = static_cast<uint32_t>(n_ctx);
    if (flash_attn == 0) ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    else if (flash_attn == 1) ctx_params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    auto * ctx = llama_init_from_model(model, ctx_params);
    if (!ctx) {
        std::cerr << "failed to create context\n";
        return 1;
    }
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    for (llama_token token : tokens) {
        if (token < 0 || token >= n_vocab) {
            std::cerr << "token out of vocab range: " << token << "\n";
            return 1;
        }
    }
    auto * batch = llama_batch_ext_init(ctx);
    if (batch == nullptr) return 1;
    size_t vram_peak = gpu_bytes_used();

    // Prefill: the first generated token comes from the prompt's last logits, as in the engine's headline run.
    const size_t chunk = std::max<size_t>(1, llama_n_batch(ctx));
    const double t_prefill = now_seconds();
    for (size_t first = 0; first < tokens.size(); first += chunk) {
        const size_t n = std::min(chunk, tokens.size() - first);
        if (!decode_tokens(ctx, batch, tokens.data() + first, n, first, first + n == tokens.size())) {
            std::cerr << "prefill failed\n";
            return 1;
        }
    }
    llama_synchronize(ctx);
    const double prefill_seconds = now_seconds() - t_prefill;
    vram_peak = std::max(vram_peak, gpu_bytes_used());

    std::vector<llama_token> generated;
    generated.push_back(argmax(llama_get_logits_ith(ctx, -1), n_vocab));
    const double t_decode = now_seconds();
    for (int step = 1; step < n_predict; ++step) {
        if (!decode_tokens(ctx, batch, &generated.back(), 1, tokens.size() + generated.size() - 1, true)) {
            std::cerr << "decode failed\n";
            return 1;
        }
        generated.push_back(argmax(llama_get_logits_ith(ctx, -1), n_vocab));
    }
    llama_synchronize(ctx);
    const double decode_seconds = now_seconds() - t_decode;
    vram_peak = std::max(vram_peak, gpu_bytes_used());

    std::printf("{\"tokens\": [");
    for (size_t i = 0; i < generated.size(); ++i) std::printf("%s%d", i ? ", " : "", generated[i]);
    std::printf("], \"prefill_seconds\": %.9f, \"decode_seconds\": %.9f, \"decode_steps\": %d, "
                "\"peak_vram_bytes\": %zu}\n",
                prefill_seconds, decode_seconds, n_predict - 1, vram_peak > vram_before ? vram_peak - vram_before : 0);
    std::fflush(stdout);
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
"""


# --- worker: one cold helper process per prompt, inside the cgroup ----------------------------------


def helper_command(
    helper: str, model: str, flags: Sequence[str], *, tokens_file: str, n_tokens: int, max_context: int
) -> list[str]:
    return [
        helper, "-m", model, "-c", str(max_context), "-n", str(n_tokens), "--tokens", tokens_file, *flags,
    ]  # fmt: skip


def _drop_page_cache(path: Path) -> None:
    """Evict the model from the page cache so every prompt starts cold, as the engine's empty expert cache does."""
    with path.open("rb") as handle:
        os.posix_fadvise(handle.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)


def _run_helper(argv: list[str], env: Mapping[str, str]) -> tuple[int, str, str, int]:
    """Run the helper, returning its exit code, stdout, stderr tail and the child's peak resident set size."""
    with tempfile.TemporaryFile("w+") as log:
        proc = subprocess.Popen(argv, env=dict(env), stdout=subprocess.PIPE, stderr=log, text=True)
        assert proc.stdout is not None
        stdout = proc.stdout.read()
        _, status, usage = os.wait4(proc.pid, 0)
        proc.returncode = os.waitstatus_to_exitcode(status)
        log.seek(0)
        return proc.returncode, stdout, log.read()[-2000:], usage.ru_maxrss * 1024


def measure_llama_prompts(
    prepared: Mapping[str, Any],
    flags: Sequence[str],
    *,
    n_tokens: int = N_TOKENS,
    max_context: int = MAX_CONTEXT,
    run_helper: HelperRunner = _run_helper,
    drop_cache: Callable[[Path], None] = _drop_page_cache,
) -> dict[str, Any]:
    """Run each prepared prompt greedily for ``n_tokens`` tokens in its own helper process, from a cold page cache.

    Stops at the first helper failure (for example a CUDA out-of-memory) and records it as ``error``.
    """
    results: list[dict[str, Any]] = []
    error: str | None = None
    env = {**os.environ, **prepared["helper_env"]}
    with tempfile.TemporaryDirectory(prefix="qwen4_llama_headline_") as tmp:
        for prompt in prepared["prompts"]:
            tokens_file = Path(tmp) / "tokens.txt"
            tokens_file.write_text(" ".join(str(t) for t in prompt["tokens"]) + "\n", encoding="utf-8")
            argv = helper_command(
                prepared["helper"], prepared["model"], flags,
                tokens_file=str(tokens_file), n_tokens=n_tokens, max_context=max_context,
            )  # fmt: skip
            drop_cache(Path(prepared["model"]))
            code, stdout, stderr_tail, peak_rss = run_helper(argv, env)
            if code != 0:
                error = f"prompt {prompt['name']!r}: helper exited {code}: {stderr_tail.strip()[-500:]}"
                break
            out = json.loads(stdout)
            steps = out["decode_steps"]
            results.append(
                {
                    "name": prompt["name"],
                    "prompt_tokens": len(prompt["tokens"]),
                    "tokens": out["tokens"],
                    "prefill_seconds": out["prefill_seconds"],
                    "decode_steps": steps,
                    "decode_seconds": out["decode_seconds"],
                    "tok_s": steps / max(out["decode_seconds"], 1e-9),
                    "peak_vram_bytes": out["peak_vram_bytes"],
                    "peak_rss_bytes": peak_rss,
                }
            )
    from qwen4_ssd.residency import cgroup_memory_max_bytes  # imports torch, so only after the helpers have run

    return {
        "model": str(prepared["model"]),
        "device": "cuda",
        "max_context": max_context,
        "n_tokens": n_tokens,
        "cap_bytes": cgroup_memory_max_bytes(),
        "prompts": results,
        "error": error,
    }


# --- report ----------------------------------------------------------------------------------------

# llama.cpp has no expert cache, so these engine counters stay in the format but are null.
_CACHE_KEYS = ("vram_hit_rate", "ram_hit_rate", "nvme_miss_rate", "nvme_gb_s")
_PROMPT_CACHE_KEYS = (
    *_CACHE_KEYS, "vram_hits", "ram_hits", "nvme_misses", "nvme_bytes_read", "nvme_read_seconds", "prefill_nvme_misses",
)  # fmt: skip


def build_llama_report(
    worker: Mapping[str, Any],
    *,
    baseline: str,
    prepared: Mapping[str, Any],
    flags: Sequence[str],
    ac_online: bool | None,
    battery_allowed: bool,
) -> dict[str, Any]:
    """The headline report format, plus the llama.cpp command and flags. The engine's expert-cache fields are null."""
    prompts = [
        {**p, "vram_hits": 0, "ram_hits": 0, "nvme_misses": 0, "nvme_bytes_read": 0, "nvme_read_seconds": 0.0}
        for p in worker["prompts"]
    ]
    adapted = {**worker, "prompts": prompts}
    if prompts:
        report = build_report(adapted, ac_online=ac_online, battery_allowed=battery_allowed)
    else:
        report = {
            "benchmark": "headline",
            "valid": False,
            "invalid_reasons": [],
            "power": {"ac_online": ac_online},
            "memory_cap_bytes": MEMORY_CAP_BYTES,
            "model": worker["model"],
            "device": worker["device"],
            "n_tokens": worker["n_tokens"],
            "max_context": worker["max_context"],
            "mean_tok_s": None,
            "peak_vram_bytes": None,
            "peak_rss_bytes": None,
            "prompts": [],
        }
    for entry in report["prompts"]:
        entry.update(dict.fromkeys(_PROMPT_CACHE_KEYS))
    report.update(dict.fromkeys(_CACHE_KEYS))
    if worker.get("error"):
        report["valid"] = False
        report["invalid_reasons"].append(f"llama.cpp failed: {worker['error']}")
    elif len(prompts) != len(prepared["prompts"]):
        report["valid"] = False
        report["invalid_reasons"].append("not every prompt ran")
    report["engine"] = "llama.cpp"
    report["baseline"] = baseline
    report["llama_cpp"] = {
        "flags": list(flags),
        "command": helper_command(
            prepared["helper"], prepared["model"], flags,
            tokens_file=TOKENS_FILE_PLACEHOLDER, n_tokens=worker["n_tokens"], max_context=worker["max_context"],
        ),
        "cgroup_command": cgroup_scope_argv(),
        "llama_cpp_dir": prepared["llama_cpp_dir"],
        "helper_sha256": prepared["helper_sha256"],
        "prompts_sha256": hashlib.sha256(json.dumps(prepared["prompts"], sort_keys=True).encode()).hexdigest(),
    }  # fmt: skip
    return report


# --- command ---------------------------------------------------------------------------------------


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m bench.llama_headline",
        description="llama.cpp on the Headline benchmark: 8 prompts x 128 greedy tokens, 4,608-token context, in a "
        "4.25 GiB swapless cgroup behind the GPU lock. Do not wrap it in flock: it takes the lock itself.",
    )
    parser.add_argument(
        "baseline",
        choices=sorted(FLAGS),
        help="baseline: all experts on the CPU; tuned: first three layers' experts on GPU.",
    )
    parser.add_argument("-m", "--model", type=Path, default=None, help="GGUF file (default: the Pinned GGUF).")
    parser.add_argument(
        "--llama-cpp-dir", type=Path, default=None, help="CUDA llama.cpp checkout (default: ~/opt/llama.cpp)."
    )
    parser.add_argument("--out", type=Path, default=None, help="Write the JSON report here (default: stdout).")
    parser.add_argument("--allow-battery", action="store_true", help="Run on battery, marking the report invalid.")
    parser.add_argument("--lock-timeout", type=float, default=3600.0, help="Seconds to wait for the GPU lock.")
    parser.add_argument("--no-verify", action="store_true", help="Skip SHA-256 check for an unpinned local GGUF.")
    parser.add_argument("--sha256", default=None, help="Expected SHA-256 of a local GGUF.")
    parser.add_argument("--prepare", type=Path, default=None, metavar="OUT", help=argparse.SUPPRESS)
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--prepared", type=Path, default=None, help=argparse.SUPPRESS)
    parser.add_argument("--result-json", type=Path, default=None, help=argparse.SUPPRESS)
    return parser


def _prepare_main(args: argparse.Namespace) -> int:
    """Resolve and verify the GGUF, compile the helper and tokenise the eight prompts. Needs no GPU, so no lock."""
    from bench.benchmark import _compile_llama_tool, find_llama_cpp_paths, llama_subprocess_env
    from qwen4_ssd.loader import resolve_gguf_path
    from qwen4_ssd.tokenizer import load_tokenizer_from_gguf

    paths = find_llama_cpp_paths(args.llama_cpp_dir)
    helper = _compile_llama_tool(paths, "llama_headline", LLAMA_HEADLINE_CPP, libs=("llama", "ggml"))
    model = resolve_gguf_path(args.model, verify=not args.no_verify, expected_sha256=args.sha256)
    tokenizer = load_tokenizer_from_gguf(model)
    prepared = {
        "model": str(model),
        "helper": str(helper),
        "helper_env": llama_subprocess_env(paths.bin_dir, base_env={}),
        "llama_cpp_dir": str(paths.root_dir),
        "helper_sha256": hashlib.sha256(helper.read_bytes()).hexdigest(),
        "prompts": [{"name": p.name, "tokens": encode_prompt(tokenizer, p)} for p in load_headline_prompts()],
    }
    args.prepare.write_text(json.dumps(prepared), encoding="utf-8")
    return 0


def _prepare_subprocess(argv: list[str]) -> dict[str, Any]:
    with tempfile.TemporaryDirectory(prefix="qwen4_llama_prepare_") as tmp:
        out = Path(tmp) / PREPARED_NAME
        subprocess.run([sys.executable, "-m", "bench.llama_headline", *argv, "--prepare", str(out)], check=True)
        return json.loads(out.read_text(encoding="utf-8"))


def _worker_main(args: argparse.Namespace) -> int:
    prepared = json.loads(args.prepared.read_text(encoding="utf-8"))
    result = measure_llama_prompts(prepared, FLAGS[args.baseline])
    args.result_json.write_text(json.dumps(result), encoding="utf-8")
    return 0


def _worker_argv(args: argparse.Namespace, tmp: Path) -> list[str]:
    return [
        *cgroup_scope_argv(),
        sys.executable, "-m", "bench.llama_headline", args.baseline, "--worker",
        "--prepared", str(tmp / PREPARED_NAME), "--result-json", str(tmp / WORKER_RESULT_NAME),
    ]  # fmt: skip


def _passthrough(args: argparse.Namespace) -> list[str]:
    """The options the preparation step needs, rebuilt from the parsed arguments."""
    argv = [args.baseline]
    for flag, value in (("--model", args.model), ("--llama-cpp-dir", args.llama_cpp_dir), ("--sha256", args.sha256)):
        if value is not None:
            argv += [flag, str(value)]
    if args.no_verify:
        argv.append("--no-verify")
    return argv


def main(
    argv: Sequence[str] | None = None,
    *,
    power_root: Path = Path("/sys/class/power_supply"),
    lock_path: Path = GPU_LOCK_PATH,
    runner: Runner = _run_subprocess,
    prepare: Prepare = _prepare_subprocess,
) -> int:
    args = build_parser().parse_args(argv)
    if args.prepare is not None:
        return _prepare_main(args)
    if args.worker:
        return _worker_main(args)

    label = f"llama_headline {args.baseline}"
    ac_online, refused = check_power(label, allow_battery=args.allow_battery, power_root=power_root)
    if refused is not None:
        return refused
    prepared = prepare(_passthrough(args))

    def build_argv(tmp: Path) -> list[str]:
        (tmp / PREPARED_NAME).write_text(json.dumps(prepared), encoding="utf-8")
        return _worker_argv(args, tmp)

    rc, worker = run_worker_locked(
        label,
        build_argv,
        lock_path=lock_path,
        lock_timeout=args.lock_timeout,
        runner=runner,
        tmp_prefix="qwen4_llama_headline_run_",
    )
    if worker is None:
        return rc
    report = build_llama_report(
        worker,
        baseline=args.baseline,
        prepared=prepared,
        flags=FLAGS[args.baseline],
        ac_online=ac_online,
        battery_allowed=args.allow_battery,
    )
    write_report(report, args.out)
    return EXIT_LLAMA_FAILED if worker.get("error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
