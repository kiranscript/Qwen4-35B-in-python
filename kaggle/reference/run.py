"""Kaggle kernel for #28: write llama.cpp reference logits (CUDA, then the CPU control) on a T4.

Rendered and pushed by ``kaggle/reference.py``, which fills in the tokens and the ``llama-logits`` source.
Builds ``llama.cpp`` and compiles the tool before downloading the model, so cheap failures happen first.
Outputs ``cuda.f32``, ``cpu.f32`` and ``reference_run.json``.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

TOKENS = ""  # reference.py: tokens
LLAMA_LOGITS_CPP = ""  # reference.py: logits-source

LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_COMMIT = "758aae5ae0839f5fffb3aafc3bfa3c1da98269b0"  # the commit the #17 probe built
MODEL_URL = (
    "https://huggingface.co/bartowski/Qwen4-35B-A3B-GGUF/resolve/"
    "beca70cfdea28322e3ed11e224848936fb0ccfc6/Qwen4-35B-A3B-Q4_0.gguf"
)
MODEL_SHA256 = "5e11353aa0d491b399c67f6a27faec40574f33d85c8c6359a3fe1951c541f196"
VOCAB_SIZE = 248320

OUT = Path("/kaggle/working")
TMP = Path("/tmp/reference")
START = time.perf_counter()


def log(message: str) -> None:
    print(f"[reference {time.perf_counter() - START:7.0f}s] {message}", flush=True)


def run(cmd: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> str:
    """Run a command with its output in a file; raise with the tail of it on failure."""
    log("$ " + " ".join(cmd)[:200])
    log_path = TMP / "last_command.log"
    with log_path.open("w") as sink:
        rc = subprocess.run(cmd, cwd=cwd, env=env, stdout=sink, stderr=subprocess.STDOUT, check=False).returncode
    text = log_path.read_text(errors="replace")
    if rc != 0:
        print(text[-4000:], flush=True)
        raise SystemExit(f"command failed (rc={rc}): {cmd[0]}")
    return text


def libcuda() -> str:
    ctypes.CDLL("libcuda.so.1")
    for line in Path("/proc/self/maps").read_text().splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and Path(parts[5]).name.startswith("libcuda.so"):
            return parts[5]
    raise SystemExit("libcuda.so not found")


def main() -> int:
    TMP.mkdir(parents=True, exist_ok=True)
    src = TMP / "llama.cpp"
    run(["git", "init", "-q", str(src)])
    run(["git", "fetch", "-q", "--depth", "1", LLAMA_REPO, LLAMA_COMMIT], cwd=src)
    run(["git", "checkout", "-q", "FETCH_HEAD"], cwd=src)
    driver = libcuda()
    run(
        ["cmake", "-B", "build", "-DGGML_CUDA=ON", "-DCMAKE_CUDA_ARCHITECTURES=75", "-DCMAKE_BUILD_TYPE=Release",
         "-DLLAMA_CURL=OFF", f"-DCUDA_cuda_driver_LIBRARY={driver}"],
        cwd=src,
    )
    run(["cmake", "--build", "build", "--target", "llama-bench", "-j", str(os.cpu_count() or 2)], cwd=src)
    bin_dir = src / "build" / "bin"
    # One GPU, as on the machine the engine runs on.
    env = {**os.environ, "LD_LIBRARY_PATH": f"{bin_dir}:{Path(driver).parent}:{os.environ.get('LD_LIBRARY_PATH', '')}",
           "QWEN4_LLAMA_BACKEND_DIR": str(bin_dir), "CUDA_VISIBLE_DEVICES": "0"}
    devices = run([str(bin_dir / "llama-bench"), "--list-devices"], env=env)
    print(devices, flush=True)
    if "CUDA0:" not in devices:
        raise SystemExit("llama.cpp sees no CUDA device")

    cpp = TMP / "llama_logits.cpp"
    cpp.write_text(LLAMA_LOGITS_CPP)
    tool = TMP / "llama-logits"
    libs = ["-lllama", "-lggml"] + (["-lggml-base"] if (bin_dir / "libggml-base.so").is_file() else [])
    run(
        ["g++", "-std=c++17", "-O2", "-DNDEBUG", f"-I{src / 'include'}", f"-I{src / 'ggml' / 'include'}", str(cpp),
         f"-L{bin_dir}", f"-Wl,-rpath,{bin_dir}", f"-Wl,-rpath-link,{Path(driver).parent}", *libs, "-o", str(tool)]
    )

    model = TMP / "model.gguf"
    run(["curl", "-sSfL", "--retry", "5", "-o", str(model), MODEL_URL])
    digest = hashlib.sha256()
    with model.open("rb") as handle:
        while block := handle.read(1 << 24):
            digest.update(block)
    if digest.hexdigest() != MODEL_SHA256:
        raise SystemExit(f"model SHA-256 is {digest.hexdigest()}")
    log("model downloaded and verified")

    tokens = TMP / "tokens.txt"
    tokens.write_text(TOKENS)
    expected = len(TOKENS.split()) * VOCAB_SIZE * 4
    report = {"llama_cpp_commit": LLAMA_COMMIT, "devices": devices.strip(), "seconds": {}}
    for kind in ("cuda", "cpu"):
        out = OUT / f"{kind}.f32"
        argv = [str(tool), str(model), str(tokens), str(out)]
        kind_env = env
        if kind == "cpu":
            argv.append("--cpu")
            kind_env = {**env, "CUDA_VISIBLE_DEVICES": ""}
        began = time.perf_counter()
        run(argv, env=kind_env)
        if out.stat().st_size != expected:
            raise SystemExit(f"{out} is {out.stat().st_size} bytes, expected {expected}")
        report["seconds"][kind] = round(time.perf_counter() - began)
        (OUT / "reference_run.json").write_text(json.dumps(report, indent=2))
        log(f"{kind} logits written in {report['seconds'][kind]}s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
