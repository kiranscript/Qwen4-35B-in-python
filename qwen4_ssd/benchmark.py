"""Parity-gated benchmark harness and local CUDA llama.cpp verification for ``qwen4-ssd``."""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import hmac
import json
import math
import os
import platform
import re
import resource
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from statistics import mean, median
from typing import TYPE_CHECKING, Any, cast

import numpy as np

from .loader import PINNED_Q4_0_GGUF, resolve_gguf_path

if TYPE_CHECKING:
    from .engine import Engine, EngineStats
    from .state import Qwen4State

DEFAULT_LLAMA_CPP_DIR = Path("/home/kiran/opt/llama.cpp")
MEMORY_ENVELOPE_VRAM_BYTES = 4 * 1024**3
MEMORY_ENVELOPE_RAM_BYTES = 6 * 1024**3
TIER2_MIN_COSINE_SIMILARITY = 0.995
TIER2_TIE_MARGIN = 0.05
TIER3_MAX_ABS_DIFF = 1e-2

# Verified Qwen4-35B-A3B token IDs from the Pinned GGUF tokenizer.ggml.tokens.
# Includes <|endoftext|> (248044, PLE n-gram reset token) and <|im_start|>/<|im_end|>.
TIER2_PROMPTS: tuple[dict[str, Any], ...] = (
    {
        "name": "factual_english",
        "tokens": [
            760, 6511, 314, 9338, 369, 11751, 13, 198, 9419, 11,
            1814, 0, 12654, 369, 264, 4778, 11, 4145, 11, 4101,
        ],
    },
    {
        "name": "python_code",
        "tokens": [
            727, 15336, 7, 77, 1590, 198, 460, 307, 413, 307,
            2564, 220, 16, 745, 15336, 7, 77, 471, 220, 16,
        ],
    },
    {
        "name": "ple_eos_reset",
        "tokens": [
            248045, 846, 198, 760, 6511, 314, 9338, 369, 248046, 248044,
            248045, 74455, 198, 760, 6511, 314, 9338, 369, 11751, 13,
        ],
    },
)


class ParityGateError(RuntimeError):
    """Raised when Tier 2 or Tier 3 Parity (or Memory envelope) checks fail."""

LLAMA_LOGITS_CPP = r"""#include "ggml-backend.h"
#include "llama.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

int main(int argc, char ** argv) {
    if (argc != 4) {
        std::cerr << "usage: llama-logits model.gguf tokens.txt logits.f32\n";
        return 1;
    }

    std::ifstream input(argv[2]);
    std::ofstream output(argv[3], std::ios::binary);
    if (!input || !output) {
        std::cerr << "could not open token input or logits output\n";
        return 1;
    }

    std::vector<std::vector<llama_token>> prompts;
    size_t capacity = 0;
    for (std::string line; std::getline(input, line); ) {
        if (line.empty()) {
            continue;
        }
        std::istringstream row(line);
        std::vector<llama_token> tokens;
        for (llama_token token; row >> token; ) {
            tokens.push_back(token);
        }
        if (!row.eof() || tokens.empty()) {
            std::cerr << "invalid token input\n";
            return 1;
        }
        capacity = std::max(capacity, tokens.size());
        prompts.push_back(std::move(tokens));
    }
    if (capacity == 0 || input.bad()) {
        std::cerr << "could not read prompts\n";
        return 1;
    }

    llama_log_set([](ggml_log_level level, const char * message, void *) {
        if (level != GGML_LOG_LEVEL_DEBUG) {
            std::fputs(message, stderr);
        }
    }, nullptr);

    if (const char * backend_dir = std::getenv("QWEN4_LLAMA_BACKEND_DIR")) {
        if (*backend_dir != '\0') {
            ggml_backend_load_all_from_path(backend_dir);
        }
    }
    llama_backend_init();

    // Critical 4 GiB VRAM rule: keep non-expert layers on GPU, offload all Routed experts
    // to CPU, stream PLE lazily, and leave the MTP head unloaded.
    const llama_model_tensor_buft_override cpu_moe_overrides[] = {
        { R"(\.ffn_(gate|up|down)_exps\.weight$)", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };

    auto model_params = llama_model_default_params();
    model_params.n_gpu_layers = 99;
    model_params.lazy_mode = LLAMA_LAZY_MODE_AUTO;
    model_params.load_mtp = false;
    model_params.tensor_buft_overrides = cpu_moe_overrides;

    auto * model = llama_model_load_from_file(argv[1], model_params);
    if (!model) {
        // Older local llama.cpp builds (pre-qwen4 tokenizer pre-type registration) recognize
        // "qwen35" for vocab loading; llama-logits feeds token IDs directly without pre-tokenization.
        llama_model_kv_override pre_override[2] = {};
        pre_override[0].tag = LLAMA_KV_OVERRIDE_TYPE_STR;
        std::snprintf(pre_override[0].key, sizeof(pre_override[0].key), "%s", "tokenizer.ggml.pre");
        std::snprintf(pre_override[0].val_str, sizeof(pre_override[0].val_str), "%s", "qwen35");
        pre_override[1].key[0] = '\0';
        model_params.kv_overrides = pre_override;
        model = llama_model_load_from_file(argv[1], model_params);
    }
    if (!model) {
        std::cerr << "failed to load model\n";
        llama_backend_free();
        return 1;
    }

    auto params = llama_context_default_params();
    params.n_ctx = static_cast<uint32_t>(std::max<size_t>(capacity, 256));
    params.n_batch = 1;
    params.n_ubatch = 1;
    params.ctx_type = LLAMA_CONTEXT_TYPE_DEFAULT;
    params.type_k = GGML_TYPE_F16;
    params.type_v = GGML_TYPE_F16;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_AUTO;
    params.offload_kqv = true;

    auto * ctx = llama_init_from_model(model, params);
    if (!ctx) {
        std::cerr << "failed to create context\n";
        llama_model_free(model);
        llama_backend_free();
        return 1;
    }

    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    auto * batch = llama_batch_ext_init(ctx);
    bool ok = batch != nullptr;

    for (const auto & tokens : prompts) {
        if (!ok) {
            break;
        }
        llama_memory_clear(llama_get_memory(ctx), true);
        for (size_t i = 0; i < tokens.size() && ok; ++i) {
            if (tokens[i] < 0 || tokens[i] >= vocab) {
                std::cerr << "token out of vocab range: " << tokens[i] << "\n";
                ok = false;
                break;
            }
            const llama_pos pos = static_cast<llama_pos>(i);
            llama_batch_ext_clear(batch);
            const int index = llama_batch_ext_add_token(batch, 0, tokens[i]);
            if (index < 0 ||
                !llama_batch_ext_set_pos(batch, index, &pos) ||
                !llama_batch_ext_set_output_logits(batch, index, true)) {
                ok = false;
                break;
            }
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
                ok = false;
                break;
            }
            llama_synchronize(ctx);
            const float * logits = llama_get_logits_ith(ctx, 0);
            const auto bytes_to_write = static_cast<std::streamsize>(vocab) * sizeof(float);
            ok = logits != nullptr && static_cast<bool>(
                output.write(reinterpret_cast<const char *>(logits), bytes_to_write));
        }
    }

    if (batch) {
        llama_batch_ext_free(batch);
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();

    if (!ok || !output.flush()) {
        std::cerr << "failed to compute or write reference logits\n";
        return 1;
    }
    return 0;
}
"""


@dataclass(frozen=True)
class LlamaCppPaths:
    """Resolved paths for a local CUDA ``llama.cpp`` source and build tree."""

    root_dir: Path
    include_dir: Path
    ggml_include_dir: Path
    bin_dir: Path
    llama_bench: Path


def _cache_dir() -> Path:
    return Path(os.environ.get("QWEN4_SSD_CACHE_DIR") or (Path.home() / ".cache" / "qwen4_ssd")).expanduser()


def _discover_nvidia_lib_dirs() -> list[Path]:
    dirs: list[Path] = []
    seen: set[Path] = set()
    py_ver = f"python{sys.version_info.major}.{sys.version_info.minor}"
    candidates = [
        Path(sys.prefix) / "lib" / py_ver / "site-packages" / "nvidia",
        Path(sys.executable).resolve().parent.parent
        / "lib"
        / py_ver
        / "site-packages"
        / "nvidia",
    ]
    for nvidia_root in candidates:
        for sub in ("cuda_runtime", "cublas"):
            lib_dir = nvidia_root / sub / "lib"
            if lib_dir.is_dir() and lib_dir not in seen:
                seen.add(lib_dir)
                dirs.append(lib_dir)
    return dirs


def llama_subprocess_env(
    bin_dir: Path, *, base_env: Mapping[str, str] | None = None
) -> dict[str, str]:
    """Build subprocess environment with ``LD_LIBRARY_PATH`` and backend dir for CUDA ``llama.cpp``."""
    env = dict(os.environ if base_env is None else base_env)
    lib_entries = [str(bin_dir), *(str(p) for p in _discover_nvidia_lib_dirs())]
    existing_ld = env.get("LD_LIBRARY_PATH", "")
    if existing_ld:
        lib_entries.extend(part for part in existing_ld.split(os.pathsep) if part)
    deduped: list[str] = []
    for entry in lib_entries:
        if entry not in deduped:
            deduped.append(entry)
    env["LD_LIBRARY_PATH"] = os.pathsep.join(deduped)
    env["QWEN4_LLAMA_BACKEND_DIR"] = str(bin_dir)
    return env


def find_llama_cpp_paths(
    llama_cpp_dir: str | Path | None = None,
    *,
    build_if_missing: bool = False,
) -> LlamaCppPaths:
    """Locate (and optionally build ``llama-bench`` in) a local CUDA ``llama.cpp`` checkout."""
    raw = llama_cpp_dir or os.environ.get("QWEN4_LLAMA_CPP_DIR") or DEFAULT_LLAMA_CPP_DIR
    root = Path(raw).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"llama.cpp directory not found: {root}")

    include_dir = root / "include"
    ggml_include_dir = root / "ggml" / "include"
    bin_dir = root / "build" / "bin"
    for required, desc in (
        (include_dir / "llama.h", "llama.h"),
        (ggml_include_dir / "ggml-backend.h", "ggml-backend.h"),
        (bin_dir / "libllama.so", "libllama.so"),
        (bin_dir / "libggml.so", "libggml.so"),
    ):
        if not required.is_file():
            raise FileNotFoundError(f"Missing {desc} in local llama.cpp tree at {required}.")

    llama_bench = bin_dir / "llama-bench"
    if not llama_bench.is_file():
        build_dir = root / "build"
        if build_if_missing and (build_dir / "CMakeCache.txt").is_file():
            jobs = str(min(8, max(1, os.cpu_count() or 2)))
            subprocess.run(
                ["cmake", "--build", str(build_dir), "--target", "llama-bench", "-j", jobs],
                capture_output=True,
                text=True,
                check=True,
            )
        if not llama_bench.is_file():
            raise FileNotFoundError(f"Missing llama-bench binary at {llama_bench}.")

    return LlamaCppPaths(
        root_dir=root,
        include_dir=include_dir,
        ggml_include_dir=ggml_include_dir,
        bin_dir=bin_dir,
        llama_bench=llama_bench,
    )


def compile_llama_logits(paths: LlamaCppPaths, *, cache_dir: Path | None = None) -> Path:
    """Compile the embedded ``llama-logits`` helper atomically into ``~/.cache/qwen4_ssd/``."""
    target_cache = (_cache_dir() if cache_dir is None else Path(cache_dir)).expanduser()
    key = hashlib.sha256(f"{LLAMA_LOGITS_CPP}\n{paths.bin_dir}".encode()).hexdigest()[:16]
    bin_path = target_cache / f"llama_logits_{platform.machine()}_{key}"
    if bin_path.is_file() and os.access(bin_path, os.X_OK):
        return bin_path

    target_cache.mkdir(parents=True, exist_ok=True)
    unique = f"{os.getpid()}.{uuid.uuid4().hex}"
    tmp_cpp = target_cache / f".llama_logits_{unique}.cpp"
    tmp_bin = target_cache / f".{bin_path.name}.{unique}.tmp"
    try:
        tmp_cpp.write_text(LLAMA_LOGITS_CPP, encoding="utf-8")
        compile_cmd = [
            "g++",
            "-std=c++17",
            "-O2",
            f"-I{paths.include_dir}",
            f"-I{paths.ggml_include_dir}",
            str(tmp_cpp),
            f"-L{paths.bin_dir}",
            f"-Wl,-rpath,{paths.bin_dir}",
        ]
        for nvidia_dir in _discover_nvidia_lib_dirs():
            compile_cmd.append(f"-Wl,-rpath,{nvidia_dir}")
            compile_cmd.append(f"-Wl,-rpath-link,{nvidia_dir}")
        compile_cmd.extend(["-lllama", "-lggml"])
        if (paths.bin_dir / "libggml-base.so").is_file():
            compile_cmd.append("-lggml-base")
        compile_cmd.extend(["-o", str(tmp_bin)])
        subprocess.run(
            compile_cmd,
            capture_output=True,
            text=True,
            check=True,
        )
        os.replace(tmp_bin, bin_path)
    except subprocess.CalledProcessError as exc:
        raise RuntimeError(f"g++ failed compiling llama-logits: {exc.stderr.strip()}") from exc
    finally:
        tmp_cpp.unlink(missing_ok=True)
        tmp_bin.unlink(missing_ok=True)
    return bin_path


def _to_float64_2d(logits: Any) -> np.ndarray:
    arr = np.asarray(
        logits.detach().float().cpu().numpy() if hasattr(logits, "detach") else logits,
        dtype=np.float64,
    )
    if arr.ndim == 1:
        arr = arr[None, :]
    return arr


def compute_logit_parity_metrics(
    actual_logits: Any,
    reference_logits: Any,
    *,
    tie_margin: float = TIER2_TIE_MARGIN,
) -> dict[str, Any]:
    """Compute finite, top-1/top-5 with near-tie margin, abs error, KL, and cosine metrics."""
    actual = _to_float64_2d(actual_logits)
    ref = _to_float64_2d(reference_logits)
    if actual.shape != ref.shape or actual.ndim != 2 or actual.shape[0] == 0:
        raise ValueError(f"Shape mismatch or empty logits: actual={actual.shape}, ref={ref.shape}")

    n_tokens, vocab_size = actual.shape
    all_finite = bool(np.isfinite(actual).all() and np.isfinite(ref).all())
    if not all_finite:
        return {
            "all_finite": False,
            "n_tokens": n_tokens,
            "vocab_size": vocab_size,
            "top1_agreement": None,
            "top5_agreement": None,
            "tie_margin_threshold": float(tie_margin),
            "non_tie_tokens": 0,
            "non_tie_top1_agreement": None,
            "tie_tokens": 0,
            "tie_top5_agreement": None,
            "effective_top1_with_tie_top5_agreement": None,
            "max_abs_error": None,
            "mean_abs_error": None,
            "p99_abs_error": None,
            "max_kl_div": None,
            "mean_kl_div": None,
            "min_cosine_similarity": None,
            "mean_cosine_similarity": None,
            "worst_token_index": None,
            "worst_token_detail": None,
        }

    abs_diff = np.abs(actual - ref)
    per_tok_max_err = abs_diff.max(axis=1)
    worst_idx = int(np.argmax(per_tok_max_err))

    actual_top1 = np.argmax(actual, axis=1)
    ref_top1 = np.argmax(ref, axis=1)
    top1_matches = actual_top1 == ref_top1
    top1_agreement = float(np.mean(top1_matches))

    k_top5 = min(5, vocab_size)
    actual_top5 = np.argpartition(actual, -k_top5, axis=1)[:, -k_top5:]
    top5_hits = np.array([ref_top1[i] in actual_top5[i] for i in range(n_tokens)], dtype=bool)
    top5_agreement = float(np.mean(top5_hits))

    if vocab_size >= 2:
        ref_top2_val = np.partition(ref, -2, axis=1)[:, -2]
        ref_top1_val = ref[np.arange(n_tokens), ref_top1]
        margins = ref_top1_val - ref_top2_val
    else:
        margins = np.full((n_tokens,), float("inf"), dtype=np.float64)

    non_tie_mask = margins >= tie_margin
    tie_mask = ~non_tie_mask
    non_tie_tokens = int(np.sum(non_tie_mask))
    tie_tokens = int(np.sum(tie_mask))
    non_tie_top1_agreement = float(np.mean(top1_matches[non_tie_mask])) if non_tie_tokens > 0 else None
    tie_top5_agreement = float(np.mean(top5_hits[tie_mask])) if tie_tokens > 0 else None
    effective_ok = top1_matches | (tie_mask & top5_hits)
    effective_agreement = float(np.mean(effective_ok))

    ref_max = np.max(ref, axis=1, keepdims=True)
    act_max = np.max(actual, axis=1, keepdims=True)
    ref_lse = ref_max + np.log(np.sum(np.exp(ref - ref_max), axis=1, keepdims=True))
    act_lse = act_max + np.log(np.sum(np.exp(actual - act_max), axis=1, keepdims=True))
    log_p_ref = ref - ref_lse
    log_p_act = actual - act_lse
    p_ref = np.exp(log_p_ref)
    kl_per_tok = np.maximum(0.0, np.sum(p_ref * (log_p_ref - log_p_act), axis=1))

    ref_norm = np.linalg.norm(ref, axis=1)
    act_norm = np.linalg.norm(actual, axis=1)
    denom = np.maximum(ref_norm * act_norm, 1e-12)
    cos_per_tok = np.sum(ref * actual, axis=1) / denom

    worst_vocab_idx = int(np.argmax(abs_diff[worst_idx]))
    return {
        "all_finite": True,
        "n_tokens": n_tokens,
        "vocab_size": vocab_size,
        "top1_agreement": top1_agreement,
        "top5_agreement": top5_agreement,
        "tie_margin_threshold": float(tie_margin),
        "non_tie_tokens": non_tie_tokens,
        "non_tie_top1_agreement": non_tie_top1_agreement,
        "tie_tokens": tie_tokens,
        "tie_top5_agreement": tie_top5_agreement,
        "effective_top1_with_tie_top5_agreement": effective_agreement,
        "max_abs_error": float(per_tok_max_err[worst_idx]),
        "mean_abs_error": float(abs_diff.mean()),
        "p99_abs_error": float(np.percentile(abs_diff, 99.0)),
        "max_kl_div": float(np.max(kl_per_tok)),
        "mean_kl_div": float(np.mean(kl_per_tok)),
        "min_cosine_similarity": float(np.min(cos_per_tok)),
        "mean_cosine_similarity": float(np.mean(cos_per_tok)),
        "worst_token_index": worst_idx,
        "worst_token_detail": {
            "token_index": worst_idx,
            "max_abs_error": float(per_tok_max_err[worst_idx]),
            "kl_div": float(kl_per_tok[worst_idx]),
            "cosine_similarity": float(cos_per_tok[worst_idx]),
            "ref_margin": float(margins[worst_idx]),
            "ref_top1_id": int(ref_top1[worst_idx]),
            "actual_top1_id": int(actual_top1[worst_idx]),
            "worst_logit_id": worst_vocab_idx,
            "ref_worst_logit": float(ref[worst_idx, worst_vocab_idx]),
            "actual_worst_logit": float(actual[worst_idx, worst_vocab_idx]),
        },
    }


def evaluate_tier2_gate(
    metrics: dict[str, Any],
    *,
    min_cosine_similarity: float = TIER2_MIN_COSINE_SIMILARITY,
    tie_margin: float = TIER2_TIE_MARGIN,
) -> dict[str, Any]:
    """Enforce Tier 2 Parity: cosine >= 0.995 and top-1 (with top-5 fallback only when margin < 0.05)."""
    failures: list[str] = []
    if not metrics.get("all_finite", False):
        failures.append("Non-finite (NaN or Inf) logits detected in Tier 2 check.")
    else:
        min_cos = float(metrics["min_cosine_similarity"])
        if min_cos < min_cosine_similarity:
            failures.append(f"min_cosine_similarity {min_cos:.6f} < {min_cosine_similarity:.6f}")
        non_tie = metrics.get("non_tie_top1_agreement")
        if non_tie is not None and float(non_tie) < 1.0:
            failures.append(
                f"non_tie_top1_agreement {float(non_tie):.6f} < 1.000000 (margin >= {tie_margin:.2f})"
            )
        tie_top5 = metrics.get("tie_top5_agreement")
        if tie_top5 is not None and float(tie_top5) < 1.0:
            failures.append(
                f"tie_top5_agreement {float(tie_top5):.6f} < 1.000000 (margin < {tie_margin:.2f})"
            )
        eff = metrics.get("effective_top1_with_tie_top5_agreement")
        if eff is not None and float(eff) < 1.0 and not any("agreement" in f for f in failures):
            failures.append(f"effective_top1_with_tie_top5_agreement {float(eff):.6f} < 1.000000")

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "thresholds": {
            "min_cosine_similarity": float(min_cosine_similarity),
            "tie_margin": float(tie_margin),
            "non_tie_top1_agreement": 1.0,
            "tie_top5_agreement": 1.0,
        },
        "metrics": metrics,
    }


def check_memory_envelope(
    *,
    peak_vram_bytes: int,
    peak_rss_bytes: int,
    max_vram_bytes: int = MEMORY_ENVELOPE_VRAM_BYTES,
    max_rss_bytes: int = MEMORY_ENVELOPE_RAM_BYTES,
) -> dict[str, Any]:
    """Validate peak VRAM (<= 4 GiB) and host RSS (<= 6 GiB) against the Memory envelope."""
    mib = 1024 * 1024
    vram_ok = peak_vram_bytes <= max_vram_bytes
    rss_ok = peak_rss_bytes <= max_rss_bytes
    return {
        "peak_vram_bytes": int(peak_vram_bytes),
        "peak_vram_mib": round(peak_vram_bytes / mib, 2),
        "max_vram_bytes": int(max_vram_bytes),
        "max_vram_mib": round(max_vram_bytes / mib, 2),
        "peak_rss_bytes": int(peak_rss_bytes),
        "peak_rss_mib": round(peak_rss_bytes / mib, 2),
        "max_rss_bytes": int(max_rss_bytes),
        "max_rss_mib": round(max_rss_bytes / mib, 2),
        "vram_within_envelope": vram_ok,
        "rss_within_envelope": rss_ok,
        "within_envelope": vram_ok and rss_ok,
    }


def evaluate_tier3_gate(
    metrics: dict[str, Any],
    *,
    peak_vram_bytes: int,
    peak_rss_bytes: int,
    reset_replay_error: float | None = None,
    max_abs_diff: float = TIER3_MAX_ABS_DIFF,
    max_vram_bytes: int = MEMORY_ENVELOPE_VRAM_BYTES,
    max_rss_bytes: int = MEMORY_ENVELOPE_RAM_BYTES,
) -> dict[str, Any]:
    """Enforce Tier 3 Parity: exact greedy identity, max_abs_diff <= 1e-2, reset determinism, and Memory envelope."""
    failures: list[str] = []
    if not metrics.get("all_finite", False):
        failures.append("Non-finite (NaN or Inf) logits detected in Tier 3 check.")
    else:
        top1 = float(metrics["top1_agreement"])
        if top1 < 1.0:
            failures.append(f"top1_agreement {top1:.6f} < 1.000000 (greedy identity required)")
        abs_err = float(metrics["max_abs_error"])
        if abs_err > max_abs_diff:
            failures.append(f"max_abs_error {abs_err:.6f} > {max_abs_diff:.6f}")

    if reset_replay_error is not None:
        if not math.isfinite(reset_replay_error):
            failures.append("Non-finite reset_replay_error.")
        elif reset_replay_error > max_abs_diff:
            failures.append(f"reset_replay_error {reset_replay_error:.6f} > {max_abs_diff:.6f}")

    envelope = check_memory_envelope(
        peak_vram_bytes=peak_vram_bytes,
        peak_rss_bytes=peak_rss_bytes,
        max_vram_bytes=max_vram_bytes,
        max_rss_bytes=max_rss_bytes,
    )
    if not envelope["vram_within_envelope"]:
        failures.append(
            f"peak_vram_mib {envelope['peak_vram_mib']:.2f} > {envelope['max_vram_mib']:.2f} MiB"
        )
    if not envelope["rss_within_envelope"]:
        failures.append(
            f"peak_rss_mib {envelope['peak_rss_mib']:.2f} > {envelope['max_rss_mib']:.2f} MiB"
        )

    return {
        "passed": len(failures) == 0,
        "failures": failures,
        "thresholds": {
            "top1_agreement": 1.0,
            "max_abs_diff": float(max_abs_diff),
            "max_vram_bytes": int(max_vram_bytes),
            "max_rss_bytes": int(max_rss_bytes),
        },
        "metrics": metrics,
        "reset_replay_error": reset_replay_error,
        "memory_envelope": envelope,
    }


def enforce_parity_gates(tier2: Mapping[str, Any], tier3: Mapping[str, Any]) -> None:
    """Abort timed benchmarks unless both Tier 2 and Tier 3 Parity gates passed."""
    if not tier2.get("passed", False):
        raise ParityGateError(f"Tier 2 Parity gate failed: {tier2.get('failures')}")
    if not tier3.get("passed", False):
        raise ParityGateError(f"Tier 3 Parity gate failed: {tier3.get('failures')}")


_OOM_PATTERNS = (
    "out of memory",
    "cudaerrormemoryallocation",
    "cuda error: out of memory",
    "std::bad_alloc",
    "failed to allocate",
    "unable to allocate",
    "cannot allocate",
    "insufficient memory",
    "not enough memory",
    "oom",
)
_REFUSAL_PATTERNS = (
    "refus",
    "exceeds memory",
    "budget exceeded",
    "cannot fit",
    "memory envelope",
    "vram budget",
    "ram limit",
    "too small",
)


def baseline_llama_bench_command(
    llama_bench: str | Path,
    model_path: str | Path,
    *,
    repetitions: int = 3,
) -> list[str]:
    """Build Baseline ``llama-bench`` command with default offload flags."""
    return [
        str(llama_bench),
        "-m",
        str(model_path),
        "-p",
        "512",
        "-n",
        "128",
        "-d",
        "0,4096",
        "-r",
        str(repetitions),
        "-o",
        "json",
    ]


def tuned_llama_bench_command(
    llama_bench: str | Path,
    model_path: str | Path,
    *,
    repetitions: int = 3,
) -> list[str]:
    """Build Tuned baseline ``llama-bench`` command with 4 GiB VRAM MoE CPU offload."""
    return [
        str(llama_bench),
        "-m",
        str(model_path),
        "-p",
        "512",
        "-n",
        "128",
        "-d",
        "0,4096",
        "-r",
        str(repetitions),
        "-ngl",
        "99",
        "-ot",
        r"\.ffn_(gate|up|down)_exps\.weight=CPU",
        "-fa",
        "1",
        "-ctk",
        "f16",
        "-ctv",
        "f16",
        "-lzm",
        "auto",
        "-o",
        "json",
    ]


def detect_magnitude_binary() -> Path | None:
    """Return path to optional ``magnitude`` binary if installed on PATH."""
    found = shutil.which("magnitude")
    return Path(found) if found is not None else None


def read_proc_rss_bytes(pid: int | str = "self") -> tuple[int, int]:
    """Return ``(vm_rss_bytes, vm_hwm_bytes)`` from ``/proc/<pid>/status`` (0, 0 if unavailable)."""
    status_path = Path(f"/proc/{pid}/status")
    try:
        text = status_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return 0, 0
    rss = 0
    hwm = 0
    for line in text.splitlines():
        if line.startswith("VmRSS:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                rss = int(parts[1]) * 1024
        elif line.startswith("VmHWM:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                hwm = int(parts[1]) * 1024
    return rss, hwm


def _sample_gpu_used_bytes(pid: int | None = None) -> int:
    if shutil.which("nvidia-smi") is None:
        return 0
    try:
        if pid is not None:
            out = subprocess.check_output(
                ["nvidia-smi", "--query-compute-apps=pid,used_gpu_memory", "--format=csv,noheader,nounits"],
                text=True,
                stderr=subprocess.DEVNULL,
                timeout=2.0,
            )
            for line in out.splitlines():
                parts = [p.strip() for p in line.split(",")]
                if len(parts) >= 2 and parts[0].isdigit() and int(parts[0]) == pid:
                    m = re.search(r"(\d+(?:\.\d+)?)", parts[1])
                    if m is not None:
                        return int(float(m.group(1)) * 1024 * 1024)
        gpu_out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
            stderr=subprocess.DEVNULL,
            timeout=2.0,
        )
        m = re.search(r"(\d+(?:\.\d+)?)", gpu_out.strip().splitlines()[0])
        return int(float(m.group(1)) * 1024 * 1024) if m is not None else 0
    except (OSError, subprocess.SubprocessError, IndexError, ValueError):
        return 0


def parse_llama_bench_json(stdout_text: str) -> dict[str, dict[str, Any]]:
    """Parse ``llama-bench -o json`` rows into canonical benchmark cells."""
    raw = json.loads(stdout_text)
    if not isinstance(raw, list):
        raise ValueError("Expected JSON list from llama-bench.")
    cells: dict[str, dict[str, Any]] = {}
    for row in raw:
        if not isinstance(row, dict):
            continue
        n_prompt = int(row.get("n_prompt", 0))
        n_gen = int(row.get("n_gen", 0))
        n_depth = int(row.get("n_depth", 0))
        if n_gen > 0 and n_prompt == 0:
            cell_id = f"tg{n_gen}_d{n_depth}"
            n_tokens = n_gen
        elif n_prompt > 0 and n_gen == 0:
            cell_id = f"pp{n_prompt}_d{n_depth}"
            n_tokens = n_prompt
        else:
            cell_id = f"p{n_prompt}_g{n_gen}_d{n_depth}"
            n_tokens = max(n_prompt + n_gen, 1)

        samples_ns = row.get("samples_ns")
        if isinstance(samples_ns, list) and samples_ns:
            rates = [n_tokens * 1e9 / max(float(ns), 1.0) for ns in samples_ns]
        else:
            rates = [float(row["avg_ts"])] if "avg_ts" in row else []
        if not rates:
            continue
        cells[cell_id] = {
            "n_prompt": n_prompt,
            "n_gen": n_gen,
            "n_depth": n_depth,
            "samples_tok_s": rates,
            "median_tok_s": float(median(rates)),
            "mean_tok_s": float(mean(rates)),
            "min_tok_s": float(min(rates)),
            "max_tok_s": float(max(rates)),
            "avg_ts": float(row.get("avg_ts", mean(rates))),
            "type_k": row.get("type_k"),
            "type_v": row.get("type_v"),
        }
    return cells


def _classify_failure_status(combined_text: str, returncode: int) -> str:
    lower = combined_text.lower()
    if any(pat in lower for pat in _OOM_PATTERNS):
        return "oom"
    if any(pat in lower for pat in _REFUSAL_PATTERNS):
        return "refused"
    return "error" if returncode != 0 else "ok"


def run_competitor_benchmark(
    name: str,
    command: Sequence[str],
    *,
    env: Mapping[str, str] | None = None,
    timeout_s: float = 600.0,
    max_vram_bytes: int = MEMORY_ENVELOPE_VRAM_BYTES,
    max_rss_bytes: int = MEMORY_ENVELOPE_RAM_BYTES,
    monitor_gpu: bool = False,
) -> dict[str, Any]:
    """Run a baseline competitor in an isolated subprocess, capturing OOM/refusal/envelope breaches safely."""
    cmd_list = list(command)
    t0 = time.monotonic()
    try:
        proc = subprocess.Popen(
            cmd_list,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            env=dict(os.environ if env is None else env),
        )
    except OSError as exc:
        return {
            "name": name,
            "available": False,
            "status": "error",
            "command": cmd_list,
            "returncode": None,
            "elapsed_seconds": round(time.monotonic() - t0, 3),
            "peak_vram_bytes": 0,
            "peak_vram_mib": 0.0,
            "peak_rss_bytes": 0,
            "peak_rss_mib": 0.0,
            "within_envelope": True,
            "envelope_breach_reason": None,
            "stderr_excerpt": str(exc),
            "cells": {},
        }

    assert proc.stdout is not None and proc.stderr is not None
    stdout_chunks: list[str] = []
    stderr_chunks: list[str] = []

    def _drain(stream: Any, sink: list[str]) -> None:
        for chunk in stream:
            sink.append(chunk)

    t_out = threading.Thread(target=_drain, args=(proc.stdout, stdout_chunks), daemon=True)
    t_err = threading.Thread(target=_drain, args=(proc.stderr, stderr_chunks), daemon=True)
    t_out.start()
    t_err.start()

    stop_event = threading.Event()
    peak_rss_sampled = 0
    peak_vram_sampled = 0
    breach_reason: str | None = None
    timed_out = False
    baseline_vram = _sample_gpu_used_bytes() if monitor_gpu else 0

    def _monitor() -> None:
        nonlocal peak_rss_sampled, peak_vram_sampled, breach_reason, timed_out
        gpu_counter = 0
        while not stop_event.is_set():
            rss, hwm = read_proc_rss_bytes(proc.pid)
            peak_rss_sampled = max(peak_rss_sampled, rss, hwm)
            if peak_rss_sampled > max_rss_bytes:
                breach_reason = (
                    f"RSS {peak_rss_sampled / (1024 * 1024):.1f} MiB exceeded "
                    f"{max_rss_bytes / (1024 * 1024):.1f} MiB limit"
                )
                proc.terminate()
                break
            if monitor_gpu and gpu_counter % 4 == 0:
                used = _sample_gpu_used_bytes(proc.pid)
                delta = max(used - baseline_vram, used)
                peak_vram_sampled = max(peak_vram_sampled, delta)
                if peak_vram_sampled > max_vram_bytes:
                    breach_reason = (
                        f"VRAM {peak_vram_sampled / (1024 * 1024):.1f} MiB exceeded "
                        f"{max_vram_bytes / (1024 * 1024):.1f} MiB limit"
                    )
                    proc.terminate()
                    break
            gpu_counter += 1
            if (time.monotonic() - t0) > timeout_s:
                timed_out = True
                proc.terminate()
                break
            stop_event.wait(0.05)

    mon = threading.Thread(target=_monitor, daemon=True)
    mon.start()

    _, wait_status, rusage = os.wait4(proc.pid, 0)
    returncode = os.waitstatus_to_exitcode(wait_status)
    proc.returncode = returncode
    stop_event.set()
    mon.join(timeout=2.0)
    t_out.join(timeout=2.0)
    t_err.join(timeout=2.0)
    proc.stdout.close()
    proc.stderr.close()

    peak_rss = max(peak_rss_sampled, int(rusage.ru_maxrss) * 1024)
    peak_vram = peak_vram_sampled
    if breach_reason is None:
        if peak_rss > max_rss_bytes:
            breach_reason = (
                f"RSS {peak_rss / (1024 * 1024):.1f} MiB exceeded {max_rss_bytes / (1024 * 1024):.1f} MiB limit"
            )
        elif peak_vram > max_vram_bytes:
            breach_reason = (
                f"VRAM {peak_vram / (1024 * 1024):.1f} MiB exceeded {max_vram_bytes / (1024 * 1024):.1f} MiB limit"
            )

    stdout_text = "".join(stdout_chunks)
    stderr_text = "".join(stderr_chunks)
    cells: dict[str, dict[str, Any]] = {}
    parse_error: str | None = None
    if breach_reason is None and not timed_out and returncode == 0:
        try:
            cells = parse_llama_bench_json(stdout_text)
            if not cells:
                parse_error = "Competitor returned exit 0 with empty benchmark rows."
        except (ValueError, json.JSONDecodeError) as exc:
            parse_error = f"Failed parsing competitor JSON output: {exc}"

    if breach_reason is not None:
        status = "envelope_breach"
    elif timed_out:
        status = "timeout"
    elif parse_error is not None:
        status = _classify_failure_status(f"{stderr_text}\n{parse_error}", 1)
    elif returncode != 0:
        status = _classify_failure_status(f"{stderr_text}\n{stdout_text}", returncode)
    else:
        status = "ok"

    excerpt_src = (stderr_text or parse_error or "").strip()
    if len(excerpt_src) > 1000:
        excerpt_src = excerpt_src[-1000:]

    mib = 1024 * 1024
    return {
        "name": name,
        "available": True,
        "status": status,
        "command": cmd_list,
        "returncode": returncode,
        "elapsed_seconds": round(time.monotonic() - t0, 3),
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": round(peak_vram / mib, 2),
        "peak_rss_bytes": peak_rss,
        "peak_rss_mib": round(peak_rss / mib, 2),
        "within_envelope": breach_reason is None and peak_vram <= max_vram_bytes and peak_rss <= max_rss_bytes,
        "envelope_breach_reason": breach_reason,
        "stderr_excerpt": excerpt_src,
        "cells": cells,
    }


def run_magnitude_benchmark(
    model_path: str | Path,
    *,
    repetitions: int = 3,
    max_vram_bytes: int = MEMORY_ENVELOPE_VRAM_BYTES,
    max_rss_bytes: int = MEMORY_ENVELOPE_RAM_BYTES,
) -> dict[str, Any]:
    """Run optional ``magnitude`` competitor if installed, otherwise record ``not_installed``."""
    binary = detect_magnitude_binary()
    if binary is None:
        return {
            "name": "magnitude",
            "available": False,
            "status": "not_installed",
            "command": None,
            "returncode": None,
            "elapsed_seconds": 0.0,
            "peak_vram_bytes": 0,
            "peak_vram_mib": 0.0,
            "peak_rss_bytes": 0,
            "peak_rss_mib": 0.0,
            "within_envelope": True,
            "envelope_breach_reason": None,
            "stderr_excerpt": "magnitude binary not found on PATH.",
            "cells": {},
        }
    return run_competitor_benchmark(
        "magnitude",
        [str(binary), "bench", "-m", str(model_path), "-r", str(repetitions), "--json"],
        max_vram_bytes=max_vram_bytes,
        max_rss_bytes=max_rss_bytes,
        monitor_gpu=True,
    )


def telemetry_from_engine_stats(
    stats: EngineStats,
    *,
    tokens: int,
    elapsed_seconds: float,
    vram_free_bytes: int | None = None,
    vram_total_bytes: int | None = None,
    proc_hwm_bytes: int = 0,
) -> dict[str, Any]:
    """Convert ``EngineStats`` + timing/memory info into a structured telemetry sample."""
    mib = 1024 * 1024
    peak_vram_bytes = int(stats.peak_vram_bytes)
    if vram_free_bytes is not None and vram_total_bytes is not None and vram_total_bytes >= vram_free_bytes:
        vram_used_bytes = vram_total_bytes - vram_free_bytes
    else:
        vram_used_bytes = peak_vram_bytes
    peak_rss_bytes = max(int(stats.peak_rss_bytes), int(proc_hwm_bytes))
    tok_s = float(tokens) / max(float(elapsed_seconds), 1e-9)
    return {
        "tokens": int(tokens),
        "elapsed_seconds": float(elapsed_seconds),
        "tok_s": tok_s,
        "peak_vram_bytes": peak_vram_bytes,
        "peak_vram_mib": round(peak_vram_bytes / mib, 2),
        "vram_used_bytes": int(vram_used_bytes),
        "vram_used_mib": round(vram_used_bytes / mib, 2),
        "vram_free_mib": None if vram_free_bytes is None else round(vram_free_bytes / mib, 2),
        "peak_rss_bytes": peak_rss_bytes,
        "peak_rss_mib": round(peak_rss_bytes / mib, 2),
        "vram_hits": int(stats.vram_hits),
        "ram_hits": int(stats.ram_hits),
        "nvme_misses": int(stats.nvme_misses),
        "vram_hit_rate": float(stats.vram_hit_rate),
        "ram_hit_rate": float(stats.ram_hit_rate),
        "nvme_miss_rate": float(stats.nvme_miss_rate),
        "prefetch_issued": int(stats.prefetch_issued),
        "prefetch_hits": int(stats.prefetch_hits),
        "prefetch_hit_rate": float(stats.prefetch_hit_rate),
        "nvme_bytes_read": int(stats.nvme_bytes_read),
        "nvme_read_seconds": float(stats.nvme_read_seconds),
        "nvme_gb_s": float(stats.nvme_gb_s),
    }


def aggregate_telemetry_samples(
    samples: Sequence[Mapping[str, Any]],
    *,
    max_vram_bytes: int = MEMORY_ENVELOPE_VRAM_BYTES,
    max_rss_bytes: int = MEMORY_ENVELOPE_RAM_BYTES,
) -> dict[str, Any]:
    """Aggregate repeated telemetry samples into median/mean ``tok/s``, memory peaks, and cache rates."""
    if not samples:
        raise ValueError("Cannot aggregate empty telemetry sample list.")
    mib = 1024 * 1024
    rates = [float(s["tok_s"]) for s in samples]
    peak_vram = max(int(s.get("peak_vram_bytes", 0)) for s in samples)
    peak_vram_used = max(int(s.get("vram_used_bytes", s.get("peak_vram_bytes", 0))) for s in samples)
    peak_rss = max(int(s.get("peak_rss_bytes", 0)) for s in samples)

    vram_hits = sum(int(s.get("vram_hits", 0)) for s in samples)
    ram_hits = sum(int(s.get("ram_hits", 0)) for s in samples)
    nvme_misses = sum(int(s.get("nvme_misses", 0)) for s in samples)
    total_lookups = vram_hits + ram_hits + nvme_misses

    pf_issued = sum(int(s.get("prefetch_issued", 0)) for s in samples)
    pf_hits = sum(int(s.get("prefetch_hits", 0)) for s in samples)

    nvme_bytes = sum(int(s.get("nvme_bytes_read", 0)) for s in samples)
    nvme_secs = sum(float(s.get("nvme_read_seconds", 0.0)) for s in samples)

    return {
        "num_samples": len(samples),
        "samples_tok_s": rates,
        "median_tok_s": float(median(rates)),
        "mean_tok_s": float(mean(rates)),
        "min_tok_s": float(min(rates)),
        "max_tok_s": float(max(rates)),
        "peak_vram_bytes": peak_vram,
        "peak_vram_mib": round(peak_vram / mib, 2),
        "vram_used_bytes": peak_vram_used,
        "vram_used_mib": round(peak_vram_used / mib, 2),
        "peak_rss_bytes": peak_rss,
        "peak_rss_mib": round(peak_rss / mib, 2),
        "vram_hits": vram_hits,
        "ram_hits": ram_hits,
        "nvme_misses": nvme_misses,
        "vram_hit_rate": (vram_hits / total_lookups) if total_lookups > 0 else 0.0,
        "ram_hit_rate": (ram_hits / total_lookups) if total_lookups > 0 else 0.0,
        "nvme_miss_rate": (nvme_misses / total_lookups) if total_lookups > 0 else 0.0,
        "prefetch_issued": pf_issued,
        "prefetch_hits": pf_hits,
        "prefetch_hit_rate": (pf_hits / pf_issued) if pf_issued > 0 else 0.0,
        "nvme_bytes_read": nvme_bytes,
        "nvme_read_seconds": nvme_secs,
        "nvme_gb_s": ((nvme_bytes / 1e9) / nvme_secs) if nvme_secs > 0.0 else 0.0,
        "within_envelope": (
            peak_vram <= max_vram_bytes and peak_vram_used <= max_vram_bytes and peak_rss <= max_rss_bytes
        ),
    }


def _compute_comparisons(
    qwen4_cells: Mapping[str, Mapping[str, Any]],
    competitors: Mapping[str, Mapping[str, Any]],
) -> dict[str, float | None]:
    comparisons: dict[str, float | None] = {}
    cell_pairs = (
        ("cold_tg128_d0", "tg128_d0"),
        ("warm_tg128_d0", "tg128_d0"),
        ("warm_tg128_d4096", "tg128_d4096"),
        ("pp512_d0", "pp512_d0"),
    )
    for q_cell, comp_cell in cell_pairs:
        q_rate = qwen4_cells.get(q_cell, {}).get("median_tok_s")
        for comp_key, comp_label in (
            ("llama-baseline", "llama_baseline"),
            ("llama-tuned", "llama_tuned"),
            ("magnitude", "magnitude"),
        ):
            comp = competitors.get(comp_key, {})
            if comp.get("status") == "ok" and comp.get("within_envelope", True):
                c_rate = comp.get("cells", {}).get(comp_cell, {}).get("median_tok_s")
            else:
                c_rate = None
            ratio = (float(q_rate) / float(c_rate)) if (q_rate and c_rate and float(c_rate) > 0.0) else None
            comparisons[f"{q_cell}_vs_{comp_label}"] = ratio
    return comparisons


def build_benchmark_report(
    *,
    model_info: Mapping[str, Any],
    tier2_parity: Mapping[str, Any],
    tier3_parity: Mapping[str, Any],
    qwen4_ssd_cells: Mapping[str, Mapping[str, Any]] | None = None,
    ablations: Mapping[str, Mapping[str, Mapping[str, Any]]] | None = None,
    competitors: Mapping[str, Mapping[str, Any]] | None = None,
    parity_only: bool = False,
) -> dict[str, Any]:
    """Assemble a Parity-gated JSON-serializable benchmark report."""
    enforce_parity_gates(tier2_parity, tier3_parity)
    cells_dict = dict(qwen4_ssd_cells or {})
    ablation_dict = {k: dict(v) for k, v in (ablations or {}).items()}
    comp_dict = {k: dict(v) for k, v in (competitors or {}).items()}
    return {
        "schema_version": 1,
        "generated_utc": dt.datetime.now(dt.UTC).isoformat(),
        "parity_only": bool(parity_only),
        "memory_envelope": {
            "max_vram_bytes": MEMORY_ENVELOPE_VRAM_BYTES,
            "max_rss_bytes": MEMORY_ENVELOPE_RAM_BYTES,
        },
        "model": dict(model_info),
        "parity": {
            "tier2": dict(tier2_parity),
            "tier3": dict(tier3_parity),
        },
        "qwen4_ssd": {
            "cells": cells_dict,
            "ablations": ablation_dict,
        },
        "competitors": comp_dict,
        "comparisons": _compute_comparisons(cells_dict, comp_dict),
    }


def _fmt_opt(val: Any, fmt: str = ".4f") -> str:
    return "-" if val is None else format(float(val), fmt)


def format_benchmark_report(report: Mapping[str, Any]) -> str:
    """Format Parity gate results, ``qwen4-ssd`` telemetry, ablations, and competitor rows."""
    t2 = report["parity"]["tier2"]
    t3 = report["parity"]["tier3"]
    t2m = t2.get("metrics", {})
    t3m = t3.get("metrics", {})
    t3env = t3.get("memory_envelope", {})

    lines = [
        f"qwen4-ssd benchmark ({report.get('model', {}).get('path', 'unknown')})",
        "",
        "Parity Gates:",
        (
            f"  Tier 2 (vs llama-logits): passed={t2.get('passed')} | "
            f"min_cos={_fmt_opt(t2m.get('min_cosine_similarity'), '.6f')} | "
            f"top1={_fmt_opt(t2m.get('top1_agreement'))} | "
            f"non_tie_top1={_fmt_opt(t2m.get('non_tie_top1_agreement'))} | "
            f"tie_top5={_fmt_opt(t2m.get('tie_top5_agreement'))} | "
            f"max_abs={_fmt_opt(t2m.get('max_abs_error'))}"
        ),
        (
            f"  Tier 3 (fast vs eager):   passed={t3.get('passed')} | "
            f"top1={_fmt_opt(t3m.get('top1_agreement'))} | "
            f"max_abs={_fmt_opt(t3m.get('max_abs_error'), '.6f')} | "
            f"reset_err={_fmt_opt(t3.get('reset_replay_error'), '.6f')} | "
            f"peak_vram={_fmt_opt(t3env.get('peak_vram_mib'), '.1f')} MiB | "
            f"peak_rss={_fmt_opt(t3env.get('peak_rss_mib'), '.1f')} MiB"
        ),
    ]

    cells = report.get("qwen4_ssd", {}).get("cells", {})
    if cells:
        lines.extend(
            [
                "",
                "qwen4-ssd Timed Benchmarks:",
                (
                    f"  {'Cell':<20} {'tok/s':>8} {'VRAM(MiB)':>10} {'RSS(MiB)':>10} "
                    f"{'VRAM%':>7} {'RAM%':>7} {'NVMe%':>7} {'Pref%':>7} {'NVMe GB/s':>10}"
                ),
                "  " + "-" * 94,
            ]
        )
        for cid, row in cells.items():
            lines.append(
                f"  {cid:<20} {row['median_tok_s']:>8.2f} {row['peak_vram_mib']:>10.1f} "
                f"{row['peak_rss_mib']:>10.1f} {row['vram_hit_rate'] * 100:>6.1f}% "
                f"{row['ram_hit_rate'] * 100:>6.1f}% {row['nvme_miss_rate'] * 100:>6.1f}% "
                f"{row['prefetch_hit_rate'] * 100:>6.1f}% {row['nvme_gb_s']:>10.3f}"
            )

    ablations = report.get("qwen4_ssd", {}).get("ablations", {})
    if ablations:
        lines.extend(["", "Ablations:"])
        for mode_name, mode_cells in ablations.items():
            for cid, row in mode_cells.items():
                lines.append(
                    f"  {mode_name}/{cid}: {row['median_tok_s']:.2f} tok/s | "
                    f"VRAM {row['vram_hit_rate'] * 100:.1f}% | RAM {row['ram_hit_rate'] * 100:.1f}% | "
                    f"prefetch {row['prefetch_hit_rate'] * 100:.1f}% | NVMe {row['nvme_gb_s']:.3f} GB/s"
                )

    competitors = report.get("competitors", {})
    if competitors:
        lines.extend(["", "Competitors:"])
        for cname, cdata in competitors.items():
            status = str(cdata.get("status", "unknown"))
            if status == "ok":
                cell_str = ", ".join(
                    f"{cid}={crow['median_tok_s']:.2f} tok/s"
                    for cid, crow in cdata.get("cells", {}).items()
                )
                lines.append(
                    f"  {cname:<16} status={status} | peak_vram={cdata.get('peak_vram_mib', 0.0):.1f} MiB | "
                    f"peak_rss={cdata.get('peak_rss_mib', 0.0):.1f} MiB | {cell_str}"
                )
            else:
                reason = cdata.get("envelope_breach_reason") or cdata.get("stderr_excerpt") or ""
                lines.append(
                    f"  {cname:<16} status={status} | peak_vram={cdata.get('peak_vram_mib', 0.0):.1f} MiB | "
                    f"peak_rss={cdata.get('peak_rss_mib', 0.0):.1f} MiB | {reason[:120]}"
                )
    return "\n".join(lines)


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw)


def _collect_memory_usage(device: Any) -> dict[str, Any]:
    import torch

    peak_allocated = 0
    peak_reserved = 0
    vram_free: int | None = None
    vram_total: int | None = None
    if getattr(device, "type", "") == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        peak_allocated = int(torch.cuda.max_memory_allocated(device))
        peak_reserved = int(torch.cuda.max_memory_reserved(device))
        vram_free, vram_total = torch.cuda.mem_get_info(device)
    _, hwm = read_proc_rss_bytes("self")
    peak_rss = max(int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024, hwm)
    return {
        "peak_vram_bytes": max(peak_allocated, peak_reserved),
        "peak_vram_allocated_bytes": peak_allocated,
        "peak_vram_reserved_bytes": peak_reserved,
        "vram_free_bytes": vram_free,
        "vram_total_bytes": vram_total,
        "peak_rss_bytes": peak_rss,
    }


def _build_tier3_sequences(
    vocab_size: int,
    eos_token_id: int | None,
    *,
    tier3_depth: int,
    decode_len: int,
) -> tuple[list[int], list[int], list[int]]:
    import torch

    gen = torch.Generator(device="cpu").manual_seed(20261207)
    d0_len = min(16, max(4, decode_len))
    d0_tokens = [int(t) for t in torch.randint(0, vocab_size, (d0_len,), generator=gen).tolist()]
    d_long_prefix = [int(t) for t in torch.randint(0, vocab_size, (tier3_depth,), generator=gen).tolist()]
    d_long_decode = [int(t) for t in torch.randint(0, vocab_size, (decode_len,), generator=gen).tolist()]
    if eos_token_id is not None and 0 <= eos_token_id < vocab_size:
        d0_tokens[min(2, d0_len - 1)] = eos_token_id
        if d0_len > 9:
            d0_tokens[9] = eos_token_id
        if tier3_depth > 11:
            d_long_prefix[11] = eos_token_id
        if decode_len > 2:
            d_long_decode[2] = eos_token_id
    return d0_tokens, d_long_prefix, d_long_decode


def _snapshot_state_cpu(state: Qwen4State) -> dict[str, Any]:
    from .state import DeltaNetState

    layer_snaps: list[dict[str, Any]] = []
    for layer_state in state.layer_states:
        if isinstance(layer_state, DeltaNetState):
            layer_snaps.append(
                {
                    "kind": "deltanet",
                    "conv_state": layer_state.conv_state.detach().cpu().clone(),
                    "recurrent_state": layer_state.recurrent_state.detach().cpu().clone(),
                    "ple_conv_state": (
                        None
                        if layer_state.ple_conv_state is None
                        else layer_state.ple_conv_state.detach().cpu().clone()
                    ),
                }
            )
        else:
            layer_snaps.append(
                {
                    "kind": "sparse_attn",
                    "k_cache": layer_state.k_cache.detach().cpu().clone(),
                    "v_cache": layer_state.v_cache.detach().cpu().clone(),
                    "compressed_k_cache": layer_state.compressed_k_cache.detach().cpu().clone(),
                    "tail_k": layer_state.tail_k.detach().cpu().clone(),
                    "tail_cos": layer_state.tail_cos.detach().cpu().clone(),
                    "tail_sin": layer_state.tail_sin.detach().cpu().clone(),
                }
            )
    return {
        "seq_len": int(state.seq_len),
        "ple_token_history": (
            None if state.ple_token_history is None else state.ple_token_history.detach().cpu().clone()
        ),
        "layers": layer_snaps,
    }


def _restore_state_from_cpu(state: Qwen4State, snapshot: Mapping[str, Any]) -> None:
    from .state import DeltaNetState

    state.seq_len = int(snapshot["seq_len"])
    state.position.fill_(state.seq_len)
    if state.ple_token_history is not None and snapshot["ple_token_history"] is not None:
        state.ple_token_history.copy_(snapshot["ple_token_history"])
    for layer_state, snap in zip(state.layer_states, snapshot["layers"], strict=True):
        if snap["kind"] == "deltanet":
            assert isinstance(layer_state, DeltaNetState)
            layer_state.conv_state.copy_(snap["conv_state"], non_blocking=False)
            layer_state.recurrent_state.copy_(snap["recurrent_state"], non_blocking=False)
            if layer_state.ple_conv_state is not None and snap["ple_conv_state"] is not None:
                layer_state.ple_conv_state.copy_(snap["ple_conv_state"], non_blocking=False)
        else:
            assert not isinstance(layer_state, DeltaNetState)
            layer_state.k_cache.copy_(snap["k_cache"], non_blocking=False)
            layer_state.v_cache.copy_(snap["v_cache"], non_blocking=False)
            layer_state.compressed_k_cache.copy_(snap["compressed_k_cache"], non_blocking=False)
            layer_state.tail_k.copy_(snap["tail_k"], non_blocking=False)
            layer_state.tail_cos.copy_(snap["tail_cos"], non_blocking=False)
            layer_state.tail_sin.copy_(snap["tail_sin"], non_blocking=False)


def _reset_sequence_preserving_cache(engine: Engine, snapshot: Mapping[str, Any]) -> None:
    from .engine import EngineStats

    _restore_state_from_cpu(engine.state, snapshot)
    if engine.residency is not None:
        engine.residency.reset()
    engine._stats = EngineStats()
    engine._nvme_bytes_offset = engine.model._nvme_bytes_read
    engine._nvme_seconds_offset = engine.model._nvme_read_seconds


def _log_stage(msg: str) -> None:
    print(f"[benchmark] {msg}", file=sys.stderr, flush=True)


def _verified_digest_for_path(model_path: Path, sha256: str | None) -> str | None:
    if sha256 is not None:
        return sha256.lower()
    if model_path.name == PINNED_Q4_0_GGUF.filename:
        return PINNED_Q4_0_GGUF.sha256.lower()
    return None


def _create_verified_receipt(
    model_path: Path,
    work_dir: Path,
    *,
    sha256: str | None,
) -> tuple[Path, str] | None:
    digest = _verified_digest_for_path(model_path, sha256)
    if digest is None or not model_path.is_file():
        return None
    st = model_path.stat()
    nonce = secrets.token_hex(16)
    receipt_path = work_dir / ".verified_gguf_receipt.json"
    payload = {
        "st_dev": int(st.st_dev),
        "st_ino": int(st.st_ino),
        "st_size": int(st.st_size),
        "st_mtime_ns": int(st.st_mtime_ns),
        "sha256": digest,
        "nonce": nonce,
    }
    fd = os.open(receipt_path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(json.dumps(payload))
    return receipt_path, nonce


def _load_verified_stat_token(args: argparse.Namespace) -> tuple[int, int, int, int, str] | None:
    receipt_arg = getattr(args, "verified_receipt", None)
    env_nonce = os.environ.get("QWEN4_BENCH_VERIFIED_NONCE", "")
    if not receipt_arg or not env_nonce:
        return None
    receipt_path = Path(receipt_arg)
    if not receipt_path.is_file():
        return None
    payload = json.loads(receipt_path.read_text(encoding="utf-8"))
    stored_nonce = str(payload.get("nonce", ""))
    if not stored_nonce or not hmac.compare_digest(env_nonce, stored_nonce):
        return None
    return (
        int(payload["st_dev"]),
        int(payload["st_ino"]),
        int(payload["st_size"]),
        int(payload["st_mtime_ns"]),
        str(payload["sha256"]).lower(),
    )


def _append_common_worker_args(
    w_args: list[str],
    *,
    device: str | None,
    vram_cache_mb: float | None,
    ram_cache_mb: float | None,
    no_verify: bool,
    sha256: str | None,
    verified_receipt: tuple[Path, str] | None,
) -> None:
    if device is not None:
        w_args.extend(["--device", device])
    if vram_cache_mb is not None:
        w_args.extend(["--vram-cache-mb", str(vram_cache_mb)])
    if ram_cache_mb is not None:
        w_args.extend(["--ram-cache-mb", str(ram_cache_mb)])
    if no_verify:
        w_args.append("--no-verify")
    if sha256 is not None:
        w_args.extend(["--sha256", sha256])
    if verified_receipt is not None and not no_verify:
        w_args.extend(["--verified-receipt", str(verified_receipt[0])])


def _worker_tier2(args: argparse.Namespace) -> int:
    import torch

    from .engine import Engine
    from .loader import load_gguf

    prompts: list[dict[str, Any]] = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    ref_raw = Path(args.ref_logits).read_bytes()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prefill_chunk = _env_int("QWEN4_BENCH_PREFILL_CHUNK", 512)
    verified_token = _load_verified_stat_token(args)

    total_tokens = sum(len(p["tokens"]) for p in prompts)
    decode_rows: list[np.ndarray] = []
    pre_dec_rows: list[np.ndarray] = []
    full_pre_rows: list[np.ndarray] = []
    per_prompt: list[dict[str, Any]] = []

    with (
        load_gguf(
            args.model,
            device=device,
            dtype=torch.bfloat16,
            max_seq_len=args.max_context,
            use_triton=True,
            residency=True,
            verify=not args.no_verify,
            expected_sha256=args.sha256,
            _verified_stat_token=verified_token,
        ) as model,
        Engine(
            model,
            max_seq_len=args.max_context,
            vram_cache_mb=args.vram_cache_mb,
            ram_cache_mb=args.ram_cache_mb,
            cache_policy="lfu",
            prefetch=True,
        ) as engine,
    ):
        vocab_size = model.config.vocab_size
        expected_bytes = total_tokens * vocab_size * 4
        if len(ref_raw) != expected_bytes:
            raise RuntimeError(
                f"llama-logits output byte size mismatch: expected {expected_bytes}, got {len(ref_raw)}."
            )
        ref_all = np.frombuffer(ref_raw, dtype="<f4").reshape(total_tokens, vocab_size)

        offset = 0
        for p in prompts:
            toks = [int(t) for t in p["tokens"]]
            p_ref = ref_all[offset : offset + len(toks)]
            offset += len(toks)

            engine.reset()
            p_dec = np.stack([engine.decode_step(t).float().cpu().numpy() for t in toks], axis=0)
            decode_rows.append(p_dec)

            split = max(1, len(toks) // 2)
            engine.reset()
            pre_part = engine.prefill(toks[:split], chunk_size=prefill_chunk).float().cpu().numpy()
            dec_part = (
                np.stack([engine.decode_step(t).float().cpu().numpy() for t in toks[split:]], axis=0)
                if split < len(toks)
                else np.empty((0, vocab_size), dtype=np.float32)
            )
            p_pre_dec = np.concatenate([pre_part, dec_part], axis=0)
            pre_dec_rows.append(p_pre_dec)

            engine.reset()
            p_full_pre = engine.prefill(toks, chunk_size=prefill_chunk).float().cpu().numpy()
            full_pre_rows.append(p_full_pre)

            per_prompt.append(
                {
                    "name": p["name"],
                    "decode": compute_logit_parity_metrics(p_dec, p_ref),
                    "prefill_plus_decode": compute_logit_parity_metrics(p_pre_dec, p_ref),
                    "full_prefill": compute_logit_parity_metrics(p_full_pre, p_ref),
                }
            )

        mem = _collect_memory_usage(engine.device)

    all_actual = np.concatenate([*decode_rows, *pre_dec_rows, *full_pre_rows], axis=0)
    all_ref = np.concatenate([ref_all, ref_all, ref_all], axis=0)
    overall_gate = evaluate_tier2_gate(compute_logit_parity_metrics(all_actual, all_ref))
    decode_gate = evaluate_tier2_gate(compute_logit_parity_metrics(np.concatenate(decode_rows, axis=0), ref_all))
    pre_dec_gate = evaluate_tier2_gate(compute_logit_parity_metrics(np.concatenate(pre_dec_rows, axis=0), ref_all))
    full_pre_gate = evaluate_tier2_gate(compute_logit_parity_metrics(np.concatenate(full_pre_rows, axis=0), ref_all))

    for label, subgate in (
        ("decode", decode_gate),
        ("prefill_plus_decode", pre_dec_gate),
        ("full_prefill", full_pre_gate),
    ):
        if not subgate["passed"]:
            overall_gate["passed"] = False
            for msg in subgate["failures"]:
                overall_gate["failures"].append(f"[{label}] {msg}")

    envelope = check_memory_envelope(
        peak_vram_bytes=mem["peak_vram_bytes"],
        peak_rss_bytes=mem["peak_rss_bytes"],
    )
    if not envelope["within_envelope"]:
        overall_gate["passed"] = False
        overall_gate["failures"].append(
            f"Tier 2 worker breached Memory envelope: VRAM={envelope['peak_vram_mib']:.1f} MiB, "
            f"RSS={envelope['peak_rss_mib']:.1f} MiB"
        )
    overall_gate["decode_metrics"] = decode_gate["metrics"]
    overall_gate["prefill_plus_decode_metrics"] = pre_dec_gate["metrics"]
    overall_gate["full_prefill_metrics"] = full_pre_gate["metrics"]
    overall_gate["per_prompt"] = per_prompt
    overall_gate["memory_envelope"] = envelope

    Path(args.out_json).write_text(json.dumps(overall_gate, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if overall_gate["passed"] else 1


def _per_token_diff_rows(actual: np.ndarray, ref: np.ndarray) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for i in range(int(actual.shape[0])):
        row_m = compute_logit_parity_metrics(actual[i : i + 1], ref[i : i + 1])
        det = row_m["worst_token_detail"]
        rows.append(
            {
                "pos": i,
                "cosine_similarity": float(row_m["min_cosine_similarity"]),
                "max_abs_error": float(det["max_abs_error"]),
                "kl_div": float(det["kl_div"]),
                "ref_top1_id": int(det["ref_top1_id"]),
                "actual_top1_id": int(det["actual_top1_id"]),
                "top1_match": bool(det["ref_top1_id"] == det["actual_top1_id"]),
                "ref_margin": float(det["ref_margin"]),
            }
        )
    return rows


def _attach_layer_trace_hooks(
    model: Any,
    prefix: str,
    trace_buf: dict[str, dict[int, list[np.ndarray]]],
) -> list[Any]:
    import torch
    import torch.nn.functional as F

    hooks: list[Any] = []
    for l_idx, layer_mod in enumerate(model.layers):
        mlp_in_list = trace_buf[f"{prefix}_mlp_in"].setdefault(l_idx, [])
        mlp_out_list = trace_buf[f"{prefix}_mlp_out"].setdefault(l_idx, [])
        layer_out_list = trace_buf[f"{prefix}_layer_out"].setdefault(l_idx, [])
        attn_out_list = trace_buf[f"{prefix}_attn_out"].setdefault(l_idx, [])
        topk_list = trace_buf[f"{prefix}_topk"].setdefault(l_idx, [])
        margin_list = trace_buf[f"{prefix}_margin9"].setdefault(l_idx, [])
        ple_out_list = trace_buf[f"{prefix}_ple_out"].setdefault(l_idx, [])
        ple_in_list = trace_buf[f"{prefix}_ple_emb"].setdefault(l_idx, [])

        def _mlp_hook(
            mod: Any,
            inputs: tuple[Any, ...],
            output: Any,
            in_dst: list[np.ndarray] = mlp_in_list,
            out_dst: list[np.ndarray] = mlp_out_list,
            topk_dst: list[np.ndarray] = topk_list,
            margin_dst: list[np.ndarray] = margin_list,
        ) -> None:
            x_in = inputs[0].detach()
            in_dst.append(x_in.float().cpu().numpy())
            out_dst.append(output.detach().float().cpu().numpy())
            logits = mod.gate(x_in.to(mod.gate.weight.dtype))
            probs = F.softmax(logits, dim=-1, dtype=torch.float32)
            k9 = min(9, int(probs.shape[-1]))
            tw, ti = torch.topk(probs, k9, dim=-1)
            topk_dst.append(ti[:, : min(8, k9)].to(torch.int32).cpu().numpy())
            gap = (tw[:, 7] - tw[:, 8]) if k9 >= 9 else torch.zeros((int(tw.shape[0]),), dtype=torch.float32)
            margin_dst.append(gap.float().cpu().numpy())

        def _layer_hook(
            _mod: Any,
            _inputs: tuple[Any, ...],
            output: Any,
            dst: list[np.ndarray] = layer_out_list,
        ) -> None:
            dst.append(output.detach().float().cpu().numpy())

        def _attn_hook(
            _mod: Any,
            _inputs: tuple[Any, ...],
            output: Any,
            dst: list[np.ndarray] = attn_out_list,
        ) -> None:
            dst.append(output.detach().float().cpu().numpy())

        hooks.append(cast(Any, layer_mod).mlp.register_forward_hook(_mlp_hook))
        hooks.append(cast(Any, layer_mod).register_forward_hook(_layer_hook))
        attn_sub = getattr(layer_mod, "linear_attn", None) or getattr(layer_mod, "self_attn", None)
        if attn_sub is not None:
            hooks.append(cast(Any, attn_sub).register_forward_hook(_attn_hook))
        ple_sub = getattr(layer_mod, "ple", None)
        if ple_sub is not None:
            def _ple_hook(
                _mod: Any,
                inputs: tuple[Any, ...],
                output: Any,
                emb_dst: list[np.ndarray] = ple_in_list,
                out_dst: list[np.ndarray] = ple_out_list,
            ) -> None:
                emb_dst.append(inputs[1].detach().float().cpu().numpy())
                out_dst.append(output.detach().float().cpu().numpy())

            hooks.append(cast(Any, ple_sub).register_forward_hook(_ple_hook))
    return hooks


def _worker_tier2_diag(args: argparse.Namespace) -> int:
    import torch

    from .engine import Engine
    from .loader import load_gguf

    prompts: list[dict[str, Any]] = json.loads(Path(args.prompts_json).read_text(encoding="utf-8"))
    ref_raw = Path(args.ref_logits).read_bytes()
    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prefill_chunk = _env_int("QWEN4_BENCH_PREFILL_CHUNK", 512)
    verified_token = _load_verified_stat_token(args)

    diag_modes = {
        "cached_triton": (True, True),
        "cached_pytorch": (False, True),
        "eager_triton": (True, False),
        "eager_pytorch": (False, False),
    }
    use_triton, residency = diag_modes[args.diag_mode]
    prefetch = (not args.no_prefetch) and residency

    selected_indices = (
        [int(x.strip()) for x in args.prompt_indices.split(",") if x.strip()]
        if args.prompt_indices
        else list(range(len(prompts)))
    )
    for idx in selected_indices:
        if idx < 0 or idx >= len(prompts):
            raise ValueError(f"--prompt-indices out of range: {idx} (n_prompts={len(prompts)})")

    compare_data = np.load(args.compare_npz) if args.compare_npz else None
    trace_layers = bool(getattr(args, "trace_layers", False))
    total_tokens = sum(len(p["tokens"]) for p in prompts)
    offsets: list[int] = []
    cur = 0
    for p in prompts:
        offsets.append(cur)
        cur += len(p["tokens"])

    diag_dtype = torch.float32 if getattr(args, "diag_dtype", "bfloat16") == "float32" else torch.bfloat16
    _log_stage(
        f"tier2-diag start mode={args.diag_mode} dtype={diag_dtype} triton={use_triton} residency={residency} "
        f"vram_cache_mb={args.vram_cache_mb} ram_cache_mb={args.ram_cache_mb}"
    )
    t_load0 = time.perf_counter()
    saved_arrays: dict[str, np.ndarray] = {}
    prompt_reports: list[dict[str, Any]] = []

    with (
        load_gguf(
            args.model,
            device=device,
            dtype=diag_dtype,
            max_seq_len=args.max_context,
            use_triton=use_triton,
            residency=residency,
            verify=not args.no_verify,
            expected_sha256=args.sha256,
            _verified_stat_token=verified_token,
        ) as model,
        Engine(
            model,
            max_seq_len=args.max_context,
            residency=residency,
            vram_cache_mb=args.vram_cache_mb,
            ram_cache_mb=args.ram_cache_mb,
            cache_policy=args.cache_policy,
            prefetch=prefetch,
        ) as engine,
    ):
        vocab_size = model.config.vocab_size
        expected_bytes = total_tokens * vocab_size * 4
        if len(ref_raw) != expected_bytes:
            raise RuntimeError(
                f"llama-logits output byte size mismatch: expected {expected_bytes}, got {len(ref_raw)}."
            )
        ref_all = np.frombuffer(ref_raw, dtype="<f4").reshape(total_tokens, vocab_size)
        slots_info = (
            f"vram_slots={engine.residency.vram_slots} ram_slots={engine.residency.ram_slots}"
            if engine.residency is not None
            else "residency=off"
        )
        _log_stage(f"tier2-diag loaded in {time.perf_counter() - t_load0:.1f}s ({slots_info})")

        for p_idx in selected_indices:
            p = prompts[p_idx]
            full_toks = [int(t) for t in p["tokens"]]
            n_tok = len(full_toks) if args.max_tokens is None else min(len(full_toks), int(args.max_tokens))
            toks = full_toks[:n_tok]
            p_ref = ref_all[offsets[p_idx] : offsets[p_idx] + n_tok]

            _log_stage(f"tier2-diag prompt={p_idx} ({p['name']}) n_tok={n_tok} running decode...")
            trace_buf: dict[str, dict[int, list[np.ndarray]]] = {
                "dec_mlp_in": {},
                "dec_mlp_out": {},
                "dec_layer_out": {},
                "dec_attn_out": {},
                "dec_topk": {},
                "dec_margin9": {},
                "dec_ple_out": {},
                "dec_ple_emb": {},
                "pre_mlp_in": {},
                "pre_mlp_out": {},
                "pre_layer_out": {},
                "pre_attn_out": {},
                "pre_topk": {},
                "pre_margin9": {},
                "pre_ple_out": {},
                "pre_ple_emb": {},
            }
            hooks: list[Any] = _attach_layer_trace_hooks(model, "dec", trace_buf) if trace_layers else []
            try:
                engine.reset()
                dec_rows: list[np.ndarray] = []
                for ti, tok in enumerate(toks):
                    t_step = time.perf_counter()
                    row = engine.decode_step(tok).float().cpu().numpy()
                    dec_rows.append(row)
                    r0 = _per_token_diff_rows(row[None, :], p_ref[ti : ti + 1])[0]
                    _log_stage(
                        f"tier2-diag p={p_idx} dec tok[{ti:2d}]={tok} ({time.perf_counter() - t_step:.2f}s) "
                        f"cos={r0['cosine_similarity']:.6f} max_abs={r0['max_abs_error']:.3f} "
                        f"top1={r0['actual_top1_id']} vs {r0['ref_top1_id']} (eq={r0['top1_match']})"
                    )
                p_dec = np.stack(dec_rows, axis=0)

                for hk in hooks:
                    hk.remove()
                hooks.clear()

                split = max(1, n_tok // 2)
                _log_stage(f"tier2-diag prompt={p_idx} running prefill_plus_decode split={split}...")
                engine.reset()
                pre_part = engine.prefill(toks[:split], chunk_size=prefill_chunk).float().cpu().numpy()
                dec_part = (
                    np.stack([engine.decode_step(t).float().cpu().numpy() for t in toks[split:]], axis=0)
                    if split < n_tok
                    else np.empty((0, vocab_size), dtype=np.float32)
                )
                p_pre_dec = np.concatenate([pre_part, dec_part], axis=0)

                if trace_layers:
                    hooks.extend(_attach_layer_trace_hooks(model, "pre", trace_buf))

                _log_stage(f"tier2-diag prompt={p_idx} running full_prefill...")
                engine.reset()
                p_full_pre = engine.prefill(toks, chunk_size=prefill_chunk).float().cpu().numpy()
            finally:
                for hk in hooks:
                    hk.remove()

            dec_vs_ref_rows = _per_token_diff_rows(p_dec, p_ref)
            pre_vs_ref_rows = _per_token_diff_rows(p_full_pre, p_ref)
            pre_dec_vs_ref_rows = _per_token_diff_rows(p_pre_dec, p_ref)
            pre_vs_dec_rows = _per_token_diff_rows(p_full_pre, p_dec)
            pre_dec_vs_dec_rows = _per_token_diff_rows(p_pre_dec, p_dec)

            for ti in range(n_tok):
                _log_stage(
                    f"tier2-diag p={p_idx} summary[{ti:2d}] "
                    f"dec_ref={dec_vs_ref_rows[ti]['cosine_similarity']:.5f} "
                    f"pre_ref={pre_vs_ref_rows[ti]['cosine_similarity']:.5f} "
                    f"pre_dec={pre_vs_dec_rows[ti]['cosine_similarity']:.5f} "
                    f"(max_abs_pd={pre_vs_dec_rows[ti]['max_abs_error']:.4f}, "
                    f"eq_pd={pre_vs_dec_rows[ti]['top1_match']})"
                )

            p_entry: dict[str, Any] = {
                "prompt_index": p_idx,
                "name": p["name"],
                "tokens": toks,
                "decode_vs_ref_summary": compute_logit_parity_metrics(p_dec, p_ref),
                "prefill_vs_ref_summary": compute_logit_parity_metrics(p_full_pre, p_ref),
                "prefill_plus_decode_vs_ref_summary": compute_logit_parity_metrics(p_pre_dec, p_ref),
                "prefill_vs_decode_summary": compute_logit_parity_metrics(p_full_pre, p_dec),
                "per_token": {
                    "decode_vs_ref": dec_vs_ref_rows,
                    "prefill_vs_ref": pre_vs_ref_rows,
                    "prefill_plus_decode_vs_ref": pre_dec_vs_ref_rows,
                    "prefill_vs_decode": pre_vs_dec_rows,
                    "prefill_plus_decode_vs_decode": pre_dec_vs_dec_rows,
                },
            }
            if compare_data is not None:
                dec_key = f"p{p_idx}_dec"
                pre_key = f"p{p_idx}_pre"
                if dec_key in compare_data:
                    cmp_dec = compare_data[dec_key][:n_tok]
                    p_entry["decode_vs_compare_summary"] = compute_logit_parity_metrics(p_dec, cmp_dec)
                    p_entry["per_token"]["decode_vs_compare"] = _per_token_diff_rows(p_dec, cmp_dec)
                if pre_key in compare_data:
                    cmp_pre = compare_data[pre_key][:n_tok]
                    p_entry["prefill_vs_compare_summary"] = compute_logit_parity_metrics(p_full_pre, cmp_pre)
                    p_entry["per_token"]["prefill_vs_compare"] = _per_token_diff_rows(p_full_pre, cmp_pre)

            if trace_layers:
                num_layers = len(model.layers)
                layer_diffs: list[dict[str, Any]] = []
                for l_idx in range(num_layers):
                    d_in = np.concatenate(trace_buf["dec_mlp_in"][l_idx], axis=0)
                    p_in = np.concatenate(trace_buf["pre_mlp_in"][l_idx], axis=0)
                    d_mo = np.concatenate(trace_buf["dec_mlp_out"][l_idx], axis=0)
                    p_mo = np.concatenate(trace_buf["pre_mlp_out"][l_idx], axis=0)
                    d_lo = np.concatenate(trace_buf["dec_layer_out"][l_idx], axis=0)
                    p_lo = np.concatenate(trace_buf["pre_layer_out"][l_idx], axis=0)
                    pd_in_per_tok = [float(np.max(np.abs(p_in[t] - d_in[t]))) for t in range(n_tok)]
                    pd_mo_per_tok = [float(np.max(np.abs(p_mo[t] - d_mo[t]))) for t in range(n_tok)]
                    pd_lo_per_tok = [float(np.max(np.abs(p_lo[t] - d_lo[t]))) for t in range(n_tok)]
                    entry_l: dict[str, Any] = {
                        "layer": l_idx,
                        "pre_vs_dec_mlp_in_max": pd_in_per_tok,
                        "pre_vs_dec_mlp_out_max": pd_mo_per_tok,
                        "pre_vs_dec_layer_out_max": pd_lo_per_tok,
                    }
                    if compare_data is not None and f"p{p_idx}_l{l_idx}_dec_mlp_in" in compare_data:
                        c_di = compare_data[f"p{p_idx}_l{l_idx}_dec_mlp_in"]
                        c_do = compare_data[f"p{p_idx}_l{l_idx}_dec_mlp_out"]
                        c_dl = compare_data[f"p{p_idx}_l{l_idx}_dec_layer_out"]
                        entry_l["dec_vs_cmp_mlp_in_max"] = [
                            float(np.max(np.abs(d_in[t] - c_di[t]))) for t in range(n_tok)
                        ]
                        entry_l["dec_vs_cmp_mlp_out_max"] = [
                            float(np.max(np.abs(d_mo[t] - c_do[t]))) for t in range(n_tok)
                        ]
                        entry_l["dec_vs_cmp_layer_out_max"] = [
                            float(np.max(np.abs(d_lo[t] - c_dl[t]))) for t in range(n_tok)
                        ]
                    layer_diffs.append(entry_l)
                    if args.out_logits:
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_mlp_in"] = d_in.astype("<f4")
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_mlp_out"] = d_mo.astype("<f4")
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_layer_out"] = d_lo.astype("<f4")
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_attn_out"] = np.concatenate(
                            trace_buf["dec_attn_out"][l_idx], axis=0
                        ).astype("<f4")
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_topk"] = np.concatenate(
                            trace_buf["dec_topk"][l_idx], axis=0
                        ).astype("<i4")
                        saved_arrays[f"p{p_idx}_l{l_idx}_dec_margin9"] = np.concatenate(
                            trace_buf["dec_margin9"][l_idx], axis=0
                        ).astype("<f4")
                        if trace_buf["dec_ple_out"].get(l_idx):
                            saved_arrays[f"p{p_idx}_l{l_idx}_dec_ple_out"] = np.concatenate(
                                trace_buf["dec_ple_out"][l_idx], axis=0
                            ).astype("<f4")
                            saved_arrays[f"p{p_idx}_l{l_idx}_dec_ple_emb"] = np.concatenate(
                                trace_buf["dec_ple_emb"][l_idx], axis=0
                            ).astype("<f4")
                p_entry["layer_trace"] = layer_diffs
                first_pd = next(
                    (
                        ld["layer"]
                        for ld in layer_diffs
                        if max(ld["pre_vs_dec_layer_out_max"]) > 0.05
                    ),
                    None,
                )
                _log_stage(f"tier2-diag p={p_idx} first layer pre_vs_dec > 0.05: {first_pd}")

            prompt_reports.append(p_entry)
            if args.out_logits:
                saved_arrays[f"p{p_idx}_dec"] = p_dec.astype("<f4")
                saved_arrays[f"p{p_idx}_pre_dec"] = p_pre_dec.astype("<f4")
                saved_arrays[f"p{p_idx}_pre"] = p_full_pre.astype("<f4")

        mem = _collect_memory_usage(engine.device)

    if args.out_logits:
        cast(Any, np.savez)(args.out_logits, **saved_arrays)

    report = {
        "diag_mode": args.diag_mode,
        "diag_dtype": getattr(args, "diag_dtype", "bfloat16"),
        "use_triton": use_triton,
        "residency": residency,
        "prompts": prompt_reports,
        "memory_envelope": check_memory_envelope(
            peak_vram_bytes=mem["peak_vram_bytes"],
            peak_rss_bytes=mem["peak_rss_bytes"],
        ),
    }
    Path(args.out_json).write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    _log_stage(
        f"tier2-diag done peak_vram={report['memory_envelope']['peak_vram_mib']:.1f} MiB "
        f"peak_rss={report['memory_envelope']['peak_rss_mib']:.1f} MiB"
    )
    return 0


def _run_tier3_sequence(
    engine: Engine,
    d0_tokens: Sequence[int],
    d_long_prefix: Sequence[int],
    d_long_decode: Sequence[int],
    *,
    prefill_chunk: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    import torch

    engine.reset()
    d0 = torch.stack([engine.decode_step(t) for t in d0_tokens], dim=0).float().cpu().numpy()

    engine.reset()
    last_pre = engine.prefill(d_long_prefix, chunk_size=prefill_chunk, return_last_only=True).float().cpu().numpy()
    d_long_dec = torch.stack([engine.decode_step(t) for t in d_long_decode], dim=0).float().cpu().numpy()
    d_long = np.concatenate([last_pre, d_long_dec], axis=0)

    engine.reset()
    d0_post_1 = torch.stack([engine.decode_step(t) for t in d0_tokens], dim=0).float().cpu().numpy()

    engine.reset()
    replay_tokens = d0_tokens[: min(4, len(d0_tokens))]
    d0_post_2 = torch.stack([engine.decode_step(t) for t in replay_tokens], dim=0).float().cpu().numpy()
    reset_replay_err = float(np.max(np.abs(d0_post_2 - d0_post_1[: len(replay_tokens)])))
    return d0, d_long, d0_post_1, d0_post_2, reset_replay_err


def _worker_tier3_ref(args: argparse.Namespace) -> int:
    import torch

    from .engine import Engine
    from .loader import load_gguf

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prefill_chunk = _env_int("QWEN4_BENCH_PREFILL_CHUNK", 512)
    decode_len = _env_int("QWEN4_BENCH_TIER3_DECODE_LEN", _env_int("QWEN4_BENCH_TG_LEN", 8))
    tier3_depth = int(args.tier3_depth)
    verified_token = _load_verified_stat_token(args)

    with (
        load_gguf(
            args.model,
            device=device,
            dtype=torch.bfloat16,
            max_seq_len=args.max_context,
            use_triton=False,
            residency=False,
            verify=not args.no_verify,
            expected_sha256=args.sha256,
            _verified_stat_token=verified_token,
        ) as model,
        Engine(model, max_seq_len=args.max_context, residency=False) as engine,
    ):
        d0_tokens, d_long_prefix, d_long_decode = _build_tier3_sequences(
            model.config.vocab_size,
            model.config.eos_token_id,
            tier3_depth=tier3_depth,
            decode_len=min(decode_len, max(1, args.max_context - tier3_depth)),
        )
        d0, d_long, d0_post, _, reset_err = _run_tier3_sequence(
            engine, d0_tokens, d_long_prefix, d_long_decode, prefill_chunk=prefill_chunk
        )
        mem = _collect_memory_usage(engine.device)

    combined = np.concatenate([d0, d_long, d0_post], axis=0).astype("<f4")
    Path(args.out_ref).write_bytes(combined.tobytes())
    meta = {
        "vocab_size": model.config.vocab_size,
        "d0_tokens": d0_tokens,
        "d_long_prefix": d_long_prefix,
        "d_long_decode": d_long_decode,
        "prefill_chunk": prefill_chunk,
        "d0_len": int(d0.shape[0]),
        "d_long_len": int(d_long.shape[0]),
        "d0_post_len": int(d0_post.shape[0]),
        "reset_replay_error": reset_err,
        "memory_envelope": check_memory_envelope(
            peak_vram_bytes=mem["peak_vram_bytes"], peak_rss_bytes=mem["peak_rss_bytes"]
        ),
    }
    Path(args.out_json).write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


def _worker_tier3_check(args: argparse.Namespace) -> int:
    import torch

    from .engine import Engine
    from .loader import load_gguf

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    meta = json.loads(Path(args.ref_meta).read_text(encoding="utf-8"))
    vocab_size = int(meta["vocab_size"])
    d0_len = int(meta["d0_len"])
    d_long_len = int(meta["d_long_len"])
    d0_post_len = int(meta["d0_post_len"])
    total_rows = d0_len + d_long_len + d0_post_len

    ref_raw = Path(args.ref_logits).read_bytes()
    ref_all = np.frombuffer(ref_raw, dtype="<f4").reshape(total_rows, vocab_size)
    ref_d0 = ref_all[:d0_len]
    ref_d_long = ref_all[d0_len : d0_len + d_long_len]
    ref_d0_post = ref_all[d0_len + d_long_len :]

    prefetch = not args.no_prefetch
    verified_token = _load_verified_stat_token(args)
    with (
        load_gguf(
            args.model,
            device=device,
            dtype=torch.bfloat16,
            max_seq_len=args.max_context,
            use_triton=True,
            residency=True,
            verify=not args.no_verify,
            expected_sha256=args.sha256,
            _verified_stat_token=verified_token,
        ) as model,
        Engine(
            model,
            max_seq_len=args.max_context,
            vram_cache_mb=args.vram_cache_mb,
            ram_cache_mb=args.ram_cache_mb,
            cache_policy=args.cache_policy,
            prefetch=prefetch,
        ) as engine,
    ):
        d0, d_long, d0_post, _, reset_err = _run_tier3_sequence(
            engine,
            meta["d0_tokens"],
            meta["d_long_prefix"],
            meta["d_long_decode"],
            prefill_chunk=int(meta["prefill_chunk"]),
        )
        mem = _collect_memory_usage(engine.device)

    actual_all = np.concatenate([d0, d_long, d0_post], axis=0)
    gate = evaluate_tier3_gate(
        compute_logit_parity_metrics(actual_all, ref_all),
        peak_vram_bytes=mem["peak_vram_bytes"],
        peak_rss_bytes=mem["peak_rss_bytes"],
        reset_replay_error=reset_err,
    )
    gate["variant"] = f"{args.cache_policy}_prefetch_{'on' if prefetch else 'off'}"
    gate["cache_policy"] = args.cache_policy
    gate["prefetch"] = prefetch
    gate["depth_0"] = compute_logit_parity_metrics(d0, ref_d0)
    gate["depth_long"] = compute_logit_parity_metrics(d_long, ref_d_long)
    gate["post_reset"] = compute_logit_parity_metrics(d0_post, ref_d0_post)

    Path(args.out_json).write_text(json.dumps(gate, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0 if gate["passed"] else 1


def _worker_bench_qwen4(args: argparse.Namespace) -> int:
    import torch

    from .engine import Engine
    from .loader import load_gguf

    device = args.device or ("cuda" if torch.cuda.is_available() else "cpu")
    prefill_chunk = _env_int("QWEN4_BENCH_PREFILL_CHUNK", 512)
    tg_len = _env_int("QWEN4_BENCH_TG_LEN", 128)
    pp_len = _env_int("QWEN4_BENCH_PP_LEN", 512)
    depth_len = _env_int("QWEN4_BENCH_DEPTH", 4096)
    reps = int(args.reps)
    prefetch = not args.no_prefetch

    def _sync_cuda() -> None:
        if torch.device(device).type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(device)

    verified_token = _load_verified_stat_token(args)
    results: dict[str, Any] = {}
    with (
        load_gguf(
            args.model,
            device=device,
            dtype=torch.bfloat16,
            max_seq_len=args.max_context,
            use_triton=True,
            residency=True,
            verify=not args.no_verify,
            expected_sha256=args.sha256,
            _verified_stat_token=verified_token,
        ) as model,
        Engine(
            model,
            max_seq_len=args.max_context,
            vram_cache_mb=args.vram_cache_mb,
            ram_cache_mb=args.ram_cache_mb,
            cache_policy=args.cache_policy,
            prefetch=prefetch,
        ) as engine,
    ):
        vocab_size = model.config.vocab_size
        gen = torch.Generator(device="cpu").manual_seed(20261208)
        tg_tokens = [int(t) for t in torch.randint(0, vocab_size, (tg_len,), generator=gen).tolist()]
        pp_tokens = [int(t) for t in torch.randint(0, vocab_size, (pp_len,), generator=gen).tolist()]
        depth_tokens = [int(t) for t in torch.randint(0, vocab_size, (depth_len,), generator=gen).tolist()]

        def _measure_sample(tokens: int, fn: Any) -> dict[str, Any]:
            _sync_cuda()
            t0 = time.perf_counter()
            fn()
            _sync_cuda()
            elapsed = time.perf_counter() - t0
            st = engine.stats()
            mem = _collect_memory_usage(engine.device)
            return telemetry_from_engine_stats(
                st,
                tokens=tokens,
                elapsed_seconds=elapsed,
                vram_free_bytes=mem["vram_free_bytes"],
                vram_total_bytes=mem["vram_total_bytes"],
                proc_hwm_bytes=mem["peak_rss_bytes"],
            )

        if args.mode == "cold":
            engine.reset()
            sample = _measure_sample(tg_len, lambda: [engine.decode_step(t) for t in tg_tokens])
            results["cold_tg128_d0"] = aggregate_telemetry_samples([sample])
        else:
            # Warm cache before timed repetitions without resetting residency pools.
            engine.reset()
            engine.prefill(pp_tokens[: min(len(pp_tokens), 64)], chunk_size=prefill_chunk, return_last_only=True)
            for tok in tg_tokens[: min(len(tg_tokens), 16)]:
                engine.decode_step(tok)
            _sync_cuda()

            warm_d0_samples: list[dict[str, Any]] = []
            for _ in range(reps):
                engine.reset()
                warm_d0_samples.append(_measure_sample(tg_len, lambda: [engine.decode_step(t) for t in tg_tokens]))
            results["warm_tg128_d0"] = aggregate_telemetry_samples(warm_d0_samples)

            if args.include_depth_cells and depth_len + tg_len <= args.max_context:
                engine.reset()
                engine.prefill(depth_tokens, chunk_size=prefill_chunk, return_last_only=True)
                _sync_cuda()
                snap = _snapshot_state_cpu(engine.state)
                # 1-token warmup at target depth outside timed loop
                engine.decode_step(tg_tokens[0])
                _sync_cuda()

                warm_d4096_samples: list[dict[str, Any]] = []
                for _ in range(reps):
                    _reset_sequence_preserving_cache(engine, snap)
                    warm_d4096_samples.append(
                        _measure_sample(tg_len, lambda: [engine.decode_step(t) for t in tg_tokens])
                    )
                results["warm_tg128_d4096"] = aggregate_telemetry_samples(warm_d4096_samples)

            pp_samples: list[dict[str, Any]] = []
            for _ in range(reps):
                engine.reset()
                pp_samples.append(
                    _measure_sample(
                        pp_len,
                        lambda: engine.prefill(pp_tokens, chunk_size=prefill_chunk, return_last_only=True),
                    )
                )
            results["pp512_d0"] = aggregate_telemetry_samples(pp_samples)

    Path(args.out_json).write_text(json.dumps(results, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return 0


def _run_python_worker(
    worker_args: Sequence[str],
    *,
    capture_output: bool = True,
    verified_receipt: tuple[Path, str] | None = None,
) -> subprocess.CompletedProcess[str]:
    env = os.environ.copy()
    repo_root = str(Path(__file__).resolve().parent.parent)
    existing_pp = env.get("PYTHONPATH")
    env["PYTHONPATH"] = repo_root if not existing_pp else f"{repo_root}{os.pathsep}{existing_pp}"
    if verified_receipt is not None:
        env["QWEN4_BENCH_VERIFIED_NONCE"] = verified_receipt[1]
    cmd = [sys.executable, "-m", "qwen4_ssd.benchmark", *worker_args]
    return subprocess.run(cmd, env=env, capture_output=capture_output, text=True, check=False)


def _run_llama_logits(
    llama_logits_bin: Path,
    llama_paths: LlamaCppPaths,
    model_path: Path,
    prompts: Sequence[Mapping[str, Any]],
    work_dir: Path,
) -> tuple[Path, dict[str, Any]]:
    tokens_txt = work_dir / "tier2_tokens.txt"
    tokens_txt.write_text(
        "\n".join(" ".join(str(int(t)) for t in p["tokens"]) for p in prompts) + "\n",
        encoding="utf-8",
    )
    ref_logits = work_dir / "tier2_ref_logits.f32"
    t0 = time.monotonic()
    env = llama_subprocess_env(llama_paths.bin_dir)
    proc = subprocess.Popen(
        [str(llama_logits_bin), str(model_path), str(tokens_txt), str(ref_logits)],
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    assert proc.stdout is not None and proc.stderr is not None
    stdout_text, stderr_text = proc.communicate()
    # Reap handled by communicate(), check /proc or fallback rusage via wait4 if needed; use wait4 next time:
    if proc.returncode != 0:
        raise RuntimeError(
            f"llama-logits failed (rc={proc.returncode}): {(stderr_text or stdout_text).strip()[-1000:]}"
        )
    return ref_logits, {"elapsed_seconds": round(time.monotonic() - t0, 3)}


def _run_tier2_worker(
    *,
    model_path: Path,
    prompts: Sequence[Mapping[str, Any]],
    ref_logits: Path,
    work_dir: Path,
    device: str | None,
    max_context: int,
    vram_cache_mb: float | None,
    ram_cache_mb: float | None,
    no_verify: bool,
    sha256: str | None,
    verified_receipt: tuple[Path, str] | None = None,
) -> dict[str, Any]:
    prompts_json = work_dir / "tier2_prompts.json"
    prompts_json.write_text(json.dumps(list(prompts), indent=2), encoding="utf-8")
    out_json = work_dir / "tier2-parity.json"
    w_args = [
        "--worker",
        "tier2",
        "--model",
        str(model_path),
        "--prompts-json",
        str(prompts_json),
        "--ref-logits",
        str(ref_logits),
        "--max-context",
        str(max_context),
        "--out-json",
        str(out_json),
    ]
    _append_common_worker_args(
        w_args,
        device=device,
        vram_cache_mb=vram_cache_mb,
        ram_cache_mb=ram_cache_mb,
        no_verify=no_verify,
        sha256=sha256,
        verified_receipt=verified_receipt,
    )

    res = _run_python_worker(w_args, verified_receipt=verified_receipt)
    if out_json.is_file():
        return json.loads(out_json.read_text(encoding="utf-8"))
    raise RuntimeError(f"Tier 2 worker failed (rc={res.returncode}): {(res.stderr or res.stdout).strip()[-1000:]}")


def _run_tier3_suite(
    *,
    model_path: Path,
    work_dir: Path,
    device: str | None,
    max_context: int,
    tier3_depth: int,
    vram_cache_mb: float | None,
    ram_cache_mb: float | None,
    no_verify: bool,
    sha256: str | None,
    verified_receipt: tuple[Path, str] | None = None,
) -> dict[str, Any]:
    ref_logits = work_dir / "tier3_eager_ref.f32"
    ref_meta = work_dir / "tier3_eager_meta.json"
    ref_args = [
        "--worker",
        "tier3-ref",
        "--model",
        str(model_path),
        "--max-context",
        str(max_context),
        "--tier3-depth",
        str(tier3_depth),
        "--out-ref",
        str(ref_logits),
        "--out-json",
        str(ref_meta),
    ]
    _append_common_worker_args(
        ref_args,
        device=device,
        vram_cache_mb=None,
        ram_cache_mb=None,
        no_verify=no_verify,
        sha256=sha256,
        verified_receipt=verified_receipt,
    )
    t_ref0 = time.perf_counter()
    _log_stage(f"running Tier 3 uncached eager reference (depth={tier3_depth})...")
    ref_res = _run_python_worker(ref_args, verified_receipt=verified_receipt)
    if ref_res.returncode != 0 or not ref_logits.is_file() or not ref_meta.is_file():
        raise RuntimeError(
            f"Tier 3 eager reference worker failed (rc={ref_res.returncode}): "
            f"{(ref_res.stderr or ref_res.stdout).strip()[-1000:]}"
        )
    _log_stage(f"Tier 3 eager reference finished in {time.perf_counter() - t_ref0:.1f}s")

    variant_results: dict[str, dict[str, Any]] = {}
    all_passed = True
    failures: list[str] = []
    worst_abs = 0.0
    worst_reset = 0.0
    min_top1 = 1.0
    peak_vram = 0
    peak_rss = 0

    for policy, prefetch in (("lfu", True), ("lfu", False), ("lru", True), ("lru", False)):
        vname = f"{policy}_prefetch_{'on' if prefetch else 'off'}"
        out_json = work_dir / f"tier3-{vname}.json"
        chk_args = [
            "--worker",
            "tier3-check",
            "--model",
            str(model_path),
            "--ref-logits",
            str(ref_logits),
            "--ref-meta",
            str(ref_meta),
            "--max-context",
            str(max_context),
            "--cache-policy",
            policy,
            "--out-json",
            str(out_json),
        ]
        if not prefetch:
            chk_args.append("--no-prefetch")
        _append_common_worker_args(
            chk_args,
            device=device,
            vram_cache_mb=vram_cache_mb,
            ram_cache_mb=ram_cache_mb,
            no_verify=no_verify,
            sha256=sha256,
            verified_receipt=verified_receipt,
        )

        t_chk0 = time.perf_counter()
        _log_stage(f"running Tier 3 parity check: {vname}...")
        chk_res = _run_python_worker(chk_args, verified_receipt=verified_receipt)
        _log_stage(f"Tier 3 check {vname} finished in {time.perf_counter() - t_chk0:.1f}s (rc={chk_res.returncode})")
        if not out_json.is_file():
            raise RuntimeError(
                f"Tier 3 check worker {vname} crashed (rc={chk_res.returncode}): "
                f"{(chk_res.stderr or chk_res.stdout).strip()[-1000:]}"
            )
        vdata = json.loads(out_json.read_text(encoding="utf-8"))
        variant_results[vname] = vdata
        if not vdata.get("passed", False):
            all_passed = False
            for fmsg in vdata.get("failures", []):
                failures.append(f"[{vname}] {fmsg}")
        vm = vdata.get("metrics", {})
        if vm.get("max_abs_error") is not None:
            worst_abs = max(worst_abs, float(vm["max_abs_error"]))
        if vm.get("top1_agreement") is not None:
            min_top1 = min(min_top1, float(vm["top1_agreement"]))
        if vdata.get("reset_replay_error") is not None:
            worst_reset = max(worst_reset, float(vdata["reset_replay_error"]))
        venv = vdata.get("memory_envelope", {})
        peak_vram = max(peak_vram, int(venv.get("peak_vram_bytes", 0)))
        peak_rss = max(peak_rss, int(venv.get("peak_rss_bytes", 0)))

    summary = {
        "passed": all_passed,
        "failures": failures,
        "metrics": {
            "all_finite": all(v.get("metrics", {}).get("all_finite", False) for v in variant_results.values()),
            "top1_agreement": min_top1,
            "max_abs_error": worst_abs,
        },
        "reset_replay_error": worst_reset,
        "memory_envelope": check_memory_envelope(peak_vram_bytes=peak_vram, peak_rss_bytes=peak_rss),
        "variants": variant_results,
    }
    if ref_logits.is_file():
        ref_logits.unlink()
    return summary


def _run_qwen4_timed_suite(
    *,
    model_path: Path,
    work_dir: Path,
    device: str | None,
    max_context: int,
    reps: int,
    vram_cache_mb: float | None,
    ram_cache_mb: float | None,
    no_verify: bool,
    sha256: str | None,
    verified_receipt: tuple[Path, str] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    def _invoke(tag: str, *, mode: str, policy: str, prefetch: bool, include_depth: bool) -> dict[str, Any]:
        out_json = work_dir / f"qwen4-{tag}.json"
        w_args = [
            "--worker",
            "bench-qwen4",
            "--model",
            str(model_path),
            "--mode",
            mode,
            "--cache-policy",
            policy,
            "--max-context",
            str(max_context),
            "--reps",
            str(reps),
            "--out-json",
            str(out_json),
        ]
        if not prefetch:
            w_args.append("--no-prefetch")
        if include_depth:
            w_args.append("--include-depth-cells")
        _append_common_worker_args(
            w_args,
            device=device,
            vram_cache_mb=vram_cache_mb,
            ram_cache_mb=ram_cache_mb,
            no_verify=no_verify,
            sha256=sha256,
            verified_receipt=verified_receipt,
        )

        t_w0 = time.perf_counter()
        _log_stage(f"running timed suite cell: {tag}...")
        res = _run_python_worker(w_args, verified_receipt=verified_receipt)
        _log_stage(f"timed cell {tag} finished in {time.perf_counter() - t_w0:.1f}s")
        if res.returncode != 0 or not out_json.is_file():
            raise RuntimeError(
                f"qwen4-ssd benchmark worker {tag} failed (rc={res.returncode}): "
                f"{(res.stderr or res.stdout).strip()[-1000:]}"
            )
        return json.loads(out_json.read_text(encoding="utf-8"))

    cold = _invoke("cold", mode="cold", policy="lfu", prefetch=True, include_depth=False)
    warm_primary = _invoke("lfu-prefetch-on", mode="warm", policy="lfu", prefetch=True, include_depth=True)
    cells = {**cold, **warm_primary}

    ablations: dict[str, Any] = {
        "lfu_prefetch_on": warm_primary,
        "lfu_prefetch_off": _invoke("lfu-prefetch-off", mode="warm", policy="lfu", prefetch=False, include_depth=False),
        "lru_prefetch_on": _invoke("lru-prefetch-on", mode="warm", policy="lru", prefetch=True, include_depth=False),
        "lru_prefetch_off": _invoke("lru-prefetch-off", mode="warm", policy="lru", prefetch=False, include_depth=False),
    }
    return cells, ablations


def run_benchmark(
    *,
    model: str | Path | None = None,
    parity_only: bool = False,
    out_dir: str | Path | None = None,
    reps: int = 3,
    max_context: int = 4608,
    tier3_depth: int = 2048,
    vram_cache_mb: float | None = None,
    ram_cache_mb: float | None = None,
    llama_cpp_dir: str | Path | None = None,
    no_verify: bool = False,
    sha256: str | None = None,
    device: str | None = None,
    run_competitors: bool = True,
) -> dict[str, Any]:
    """Run Parity-gated local Tier 2/Tier 3 checks and (unless ``parity_only``) cold/warm benchmarks."""
    if reps < 1:
        raise ValueError(f"--reps must be >= 1, got {reps}.")
    if max_context <= 0:
        raise ValueError(f"--max-context must be positive, got {max_context}.")
    if tier3_depth <= 0:
        raise ValueError(f"--tier3-depth must be positive, got {tier3_depth}.")

    t_v0 = time.perf_counter()
    _log_stage("verifying GGUF and locating local CUDA llama.cpp...")
    resolved_model = resolve_gguf_path(model, expected_sha256=sha256, verify=not no_verify)
    _log_stage(f"GGUF verified in {time.perf_counter() - t_v0:.1f}s: {resolved_model}")
    llama_paths = find_llama_cpp_paths(llama_cpp_dir, build_if_missing=True)
    llama_logits_bin = compile_llama_logits(llama_paths)

    persistent_out = Path(out_dir).expanduser().resolve() if out_dir is not None else None
    if persistent_out is not None:
        persistent_out.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="qwen4_ssd_bench_") as tmp_dir:
        work_dir = persistent_out if persistent_out is not None else Path(tmp_dir)
        effective_tier3_depth = _env_int("QWEN4_BENCH_TIER3_DEPTH", tier3_depth)
        verified_receipt = None if no_verify else _create_verified_receipt(resolved_model, work_dir, sha256=sha256)

        try:
            # 1. Sequential Tier 2 reference logits (llama-logits) -> isolated Tier 2 qwen4_ssd check
            t_l0 = time.perf_counter()
            _log_stage("running Tier 2 llama-logits reference...")
            ref_logits, logits_info = _run_llama_logits(
                llama_logits_bin, llama_paths, resolved_model, TIER2_PROMPTS, work_dir
            )
            _log_stage(f"llama-logits finished in {time.perf_counter() - t_l0:.1f}s")
            t_t2 = time.perf_counter()
            _log_stage("running Tier 2 qwen4_ssd parity worker...")
            tier2_parity = _run_tier2_worker(
                model_path=resolved_model,
                prompts=TIER2_PROMPTS,
                ref_logits=ref_logits,
                work_dir=work_dir,
                device=device,
                max_context=max_context,
                vram_cache_mb=vram_cache_mb,
                ram_cache_mb=ram_cache_mb,
                no_verify=no_verify,
                sha256=sha256,
                verified_receipt=verified_receipt,
            )
            _log_stage(f"Tier 2 worker finished in {time.perf_counter() - t_t2:.1f}s")
            if ref_logits.is_file():
                ref_logits.unlink()
            if not tier2_parity.get("passed", False):
                raise ParityGateError(f"Tier 2 Parity gate failed: {tier2_parity.get('failures')}")

            # 2. Sequential Tier 3 Parity: uncached eager reference vs cached + prefetched Triton variants
            tier3_parity = _run_tier3_suite(
                model_path=resolved_model,
                work_dir=work_dir,
                device=device,
                max_context=max_context,
                tier3_depth=effective_tier3_depth,
                vram_cache_mb=vram_cache_mb,
                ram_cache_mb=ram_cache_mb,
                no_verify=no_verify,
                sha256=sha256,
                verified_receipt=verified_receipt,
            )
            if persistent_out is not None:
                (persistent_out / "tier3-parity.json").write_text(
                    json.dumps(tier3_parity, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            enforce_parity_gates(tier2_parity, tier3_parity)

            model_info = {
                "path": str(resolved_model),
                "size_bytes": resolved_model.stat().st_size,
                "llama_cpp_dir": str(llama_paths.root_dir),
                "llama_logits_bin": str(llama_logits_bin),
                "llama_logits_elapsed_s": logits_info["elapsed_seconds"],
            }

            if parity_only:
                report = build_benchmark_report(
                    model_info=model_info,
                    tier2_parity=tier2_parity,
                    tier3_parity=tier3_parity,
                    parity_only=True,
                )
            else:
                qwen4_cells, ablations = _run_qwen4_timed_suite(
                    model_path=resolved_model,
                    work_dir=work_dir,
                    device=device,
                    max_context=max_context,
                    reps=reps,
                    vram_cache_mb=vram_cache_mb,
                    ram_cache_mb=ram_cache_mb,
                    no_verify=no_verify,
                    sha256=sha256,
                    verified_receipt=verified_receipt,
                )
                competitors: dict[str, Any] = {}
                if run_competitors:
                    llama_env = llama_subprocess_env(llama_paths.bin_dir)
                    competitors["llama-baseline"] = run_competitor_benchmark(
                        "llama-baseline",
                        baseline_llama_bench_command(llama_paths.llama_bench, resolved_model, repetitions=reps),
                        env=llama_env,
                        monitor_gpu=True,
                    )
                    competitors["llama-tuned"] = run_competitor_benchmark(
                        "llama-tuned",
                        tuned_llama_bench_command(llama_paths.llama_bench, resolved_model, repetitions=reps),
                        env=llama_env,
                        monitor_gpu=True,
                    )
                    competitors["magnitude"] = run_magnitude_benchmark(resolved_model, repetitions=reps)

                report = build_benchmark_report(
                    model_info=model_info,
                    tier2_parity=tier2_parity,
                    tier3_parity=tier3_parity,
                    qwen4_ssd_cells=qwen4_cells,
                    ablations=ablations,
                    competitors=competitors,
                    parity_only=False,
                )

            if persistent_out is not None:
                (persistent_out / "benchmark-report.json").write_text(
                    json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8"
                )
            return report
        finally:
            if verified_receipt is not None and verified_receipt[0].is_file():
                verified_receipt[0].unlink()


def _worker_main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Internal isolated worker for qwen4-ssd benchmark.")
    parser.add_argument(
        "--worker",
        required=True,
        choices=("tier2", "tier2-diag", "tier3-ref", "tier3-check", "bench-qwen4"),
    )
    parser.add_argument("--model", required=True, type=str)
    parser.add_argument("--prompts-json", type=str)
    parser.add_argument("--ref-logits", type=str)
    parser.add_argument("--ref-meta", type=str)
    parser.add_argument("--out-ref", type=str)
    parser.add_argument("--out-json", required=True, type=str)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--max-context", type=int, default=4608)
    parser.add_argument("--tier3-depth", type=int, default=2048)
    parser.add_argument("--vram-cache-mb", type=float, default=None)
    parser.add_argument("--ram-cache-mb", type=float, default=None)
    parser.add_argument("--cache-policy", choices=("lfu", "lru"), default="lfu")
    parser.add_argument("--no-prefetch", action="store_true")
    parser.add_argument("--include-depth-cells", action="store_true")
    parser.add_argument("--mode", choices=("cold", "warm"), default="warm")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--no-verify", action="store_true")
    parser.add_argument("--sha256", type=str, default=None)
    parser.add_argument("--verified-receipt", type=str, default=None)
    parser.add_argument(
        "--diag-mode",
        choices=("cached_triton", "cached_pytorch", "eager_triton", "eager_pytorch"),
        default="cached_triton",
    )
    parser.add_argument("--prompt-indices", type=str, default=None)
    parser.add_argument("--max-tokens", type=int, default=None)
    parser.add_argument("--out-logits", type=str, default=None)
    parser.add_argument("--compare-npz", type=str, default=None)
    parser.add_argument("--trace-layers", action="store_true")
    parser.add_argument("--diag-dtype", choices=("bfloat16", "float32"), default="bfloat16")
    args = parser.parse_args(argv)

    if args.worker == "tier2":
        return _worker_tier2(args)
    if args.worker == "tier2-diag":
        return _worker_tier2_diag(args)
    if args.worker == "tier3-ref":
        return _worker_tier3_ref(args)
    if args.worker == "tier3-check":
        return _worker_tier3_check(args)
    return _worker_bench_qwen4(args)


if __name__ == "__main__":
    raise SystemExit(_worker_main())


