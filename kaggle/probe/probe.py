"""Kaggle probe for spec #11 / issue #17: can offloaded correctness runs go on Kaggle (T4 x2)?

A single self-contained script, because ``kaggle kernels push`` ships one code file. It reports:

1. disk and filesystem (``/kaggle/working``, ``/kaggle/input``, ``/tmp``, where the Pinned GGUF landed)
2. ``O_DIRECT`` reads inside the container (aligned, expert-sized, random)
3. io_uring inside the container (raw syscall, then the repo's real ``_io_uring.c`` shim)
4. whether ``nvcc`` works and whether CUDA ``llama.cpp`` builds
5. whether Triton kernels run on compute capability 7.5 (Q4_0 gemv vs a torch dequant, fp16 ``tl.dot``, bf16)

Nothing here needs credentials. Results go to stdout and to ``probe_report.json`` in the working directory
(``/kaggle/working`` on Kaggle). ``kaggle/kernel.py push`` inlines ``qwen4_ssd/_io_uring.c`` below and can switch
the llama.cpp build off. Locally it also runs: ``python kaggle/probe/probe.py`` (set ``PROBE_GGUF`` to a file to read).
"""

from __future__ import annotations

import ctypes
import errno
import json
import mmap
import os
import platform
import random
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from collections.abc import Callable
from pathlib import Path
from typing import Any

# --- rendered by kaggle/kernel.py push; the defaults keep local runs working -----------------------------------
BUILD_LLAMA = True  # kernel.py: build-llama
IO_URING_SHIM_C = ""  # kernel.py: inline-shim
# ---------------------------------------------------------------------------------------------------------------

PINNED_NAME = "Qwen4-35B-A3B-Q4_0.gguf"
PINNED_SIZE = 32_171_284_768
EXPERT_MATRIX_BYTES = 144 * 4096  # one Q4_0 expert matrix is exactly 144 pages (ADR-0002)
QD = 8  # reads per round
LLAMA_REPO = "https://github.com/ggml-org/llama.cpp"
LLAMA_BUILD_TIMEOUT_S = 45 * 60

ON_KAGGLE = Path("/kaggle/working").is_dir()
WORKDIR = Path("/kaggle/working") if ON_KAGGLE else Path(os.environ.get("PROBE_WORKDIR", ".")).resolve()
TEST_FILE_MIB = int(os.environ.get("PROBE_TEST_FILE_MIB", "1024" if ON_KAGGLE else "64"))
REPORT_PATH = WORKDIR / "probe_report.json"


def log(msg: str) -> None:
    print(f"[probe] {msg}", flush=True)


def run(cmd: list[str], timeout: float = 60, cwd: str | None = None) -> dict[str, Any]:
    """Run a command, never raise: ``{rc, out}`` with the last 4000 chars of combined output."""
    try:
        proc = subprocess.run(
            cmd, capture_output=True, text=True, timeout=timeout, cwd=cwd, check=False, errors="replace"
        )
        return {"rc": proc.returncode, "out": (proc.stdout + proc.stderr)[-4000:]}
    except subprocess.TimeoutExpired:
        return {"rc": None, "out": f"timeout after {timeout}s"}
    except OSError as exc:
        return {"rc": None, "out": f"{type(exc).__name__}: {exc}"}


def read_text(path: str) -> str | None:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


# --- system ------------------------------------------------------------------------------------------------


def probe_system() -> dict[str, Any]:
    meminfo = read_text("/proc/meminfo") or ""
    mem_total_kib = next((int(line.split()[1]) for line in meminfo.splitlines() if line.startswith("MemTotal")), None)
    smi = run(["nvidia-smi", "--query-gpu=index,name,memory.total,compute_cap,driver_version", "--format=csv,noheader"])
    seccomp = next((ln for ln in (read_text("/proc/self/status") or "").splitlines() if ln.startswith("Seccomp")), None)
    return {
        "on_kaggle": ON_KAGGLE,
        "platform": platform.platform(),
        "kernel": platform.release(),
        "python": sys.version.split()[0],
        "cpu_count": os.cpu_count(),
        "mem_total_gib": round(mem_total_kib / 1024 / 1024, 2) if mem_total_kib else None,
        "cgroup_memory_max": read_text("/sys/fs/cgroup/memory.max"),
        "io_uring_disabled_sysctl": read_text("/proc/sys/kernel/io_uring_disabled"),
        "seccomp": seccomp,
        "nvidia_smi": smi["out"].strip(),
        "verdict": "info",
    }


# --- disk and filesystem -----------------------------------------------------------------------------------


def mount_for(path: str) -> dict[str, str] | None:
    """The /proc/mounts entry with the longest mountpoint that is a prefix of ``path``."""
    best: dict[str, str] | None = None
    real = os.path.realpath(path)
    for line in (read_text("/proc/mounts") or "").splitlines():
        parts = line.split()
        if len(parts) < 4:
            continue
        mountpoint = parts[1].replace("\\040", " ")
        if real == mountpoint or real.startswith(mountpoint.rstrip("/") + "/"):
            if best is None or len(mountpoint) > len(best["mountpoint"]):
                best = {"source": parts[0], "mountpoint": mountpoint, "fstype": parts[2], "options": parts[3]}
    return best


def find_gguf() -> str | None:
    override = os.environ.get("PROBE_GGUF")
    if override:
        return override if Path(override).is_file() else None
    root = Path("/kaggle/input")
    if not root.is_dir():
        return None
    for dirpath, dirnames, filenames in os.walk(root):
        depth = len(Path(dirpath).relative_to(root).parts)
        if PINNED_NAME in filenames:
            return str(Path(dirpath) / PINNED_NAME)
        if depth >= 4:
            dirnames[:] = []
    return None


def probe_disk(gguf: str | None) -> dict[str, Any]:
    paths = {"working": str(WORKDIR), "input": "/kaggle/input", "tmp": "/tmp", "cwd": os.getcwd()}
    if gguf:
        paths["gguf"] = gguf
    out: dict[str, Any] = {}
    for label, path in paths.items():
        if not os.path.exists(path):
            out[label] = {"path": path, "exists": False}
            continue
        vfs = os.statvfs(path)
        out[label] = {
            "path": path,
            "exists": True,
            "total_gib": round(vfs.f_blocks * vfs.f_frsize / 2**30, 1),
            "free_gib": round(vfs.f_bavail * vfs.f_frsize / 2**30, 1),
            "mount": mount_for(path),
        }
    out["df"] = run(["df", "-hT"])["out"]
    out["input_listing"] = run(["ls", "-la", "/kaggle/input"])["out"] if Path("/kaggle/input").is_dir() else None
    if gguf:
        size = os.stat(gguf).st_size
        out["gguf"].update({"size_bytes": size, "size_matches_pinned": size == PINNED_SIZE})
    out["verdict"] = (
        "pass"
        if gguf and out["gguf"]["size_matches_pinned"]
        else ("fail: Pinned GGUF dataset not found or wrong size" if not gguf else "fail: size mismatch")
    )
    return out


# --- O_DIRECT ----------------------------------------------------------------------------------------------


def make_test_file(directory: Path, mib: int) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"probe_odirect_{os.getpid()}.bin"
    chunk = os.urandom(1 << 20)
    with open(path, "wb") as fh:
        for _ in range(mib):
            fh.write(chunk)
        fh.flush()
        os.fsync(fh.fileno())
    return path


def random_offsets(file_size: int, n: int, length: int, seed: int = 0) -> list[int]:
    pages = (file_size - length) // 4096
    rng = random.Random(seed)
    return [rng.randrange(0, pages) * 4096 for _ in range(n)]


def odirect_one(path: str, n_reads: int = 128) -> dict[str, Any]:
    """Aligned, expert-sized random reads with O_DIRECT through ``os.preadv``."""
    result: dict[str, Any] = {"path": path}
    try:
        fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    except OSError as exc:
        return {**result, "verdict": f"fail: open(O_DIRECT) {errno.errorcode.get(exc.errno or 0)}: {exc.strerror}"}
    try:
        size = os.fstat(fd).st_size
        if size < 4 * EXPERT_MATRIX_BYTES:
            return {**result, "verdict": "fail: file too small"}
        buf = mmap.mmap(-1, EXPERT_MATRIX_BYTES)  # anonymous mmap is page aligned
        offsets = random_offsets(size, n_reads, EXPERT_MATRIX_BYTES)
        start = time.perf_counter()
        total = 0
        for off in offsets:
            total += os.preadv(fd, [buf], off)
        elapsed = time.perf_counter() - start
        result.update(
            reads=n_reads,
            bytes=total,
            gb_per_s=round(total / elapsed / 1e9, 3),
            ms_per_read=round(elapsed / n_reads * 1000, 3),
        )
        if total != n_reads * EXPERT_MATRIX_BYTES:
            return {**result, "verdict": "fail: short reads"}
        try:  # a misaligned length must be rejected by a real O_DIRECT file; informational only
            os.preadv(fd, [memoryview(buf)[:100]], 0)
            result["misaligned_read_rejected"] = False
        except OSError as exc:
            result["misaligned_read_rejected"] = exc.errno == errno.EINVAL
        result["verdict"] = "pass"
    except OSError as exc:
        result["verdict"] = f"fail: {errno.errorcode.get(exc.errno or 0)}: {exc.strerror}"
    finally:
        os.close(fd)
    return result


def probe_odirect(gguf: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    if gguf:
        out["gguf"] = odirect_one(gguf)
    for label, directory in (
        ("working_scratch", WORKDIR / "probe_scratch"),
        ("tmp_scratch", Path("/tmp/probe_scratch")),
    ):
        try:
            path = make_test_file(directory, TEST_FILE_MIB)
        except OSError as exc:
            out[label] = {"verdict": f"fail: could not create test file: {exc}"}
            continue
        try:
            out[label] = odirect_one(str(path), n_reads=64)
        finally:
            path.unlink(missing_ok=True)
    out["verdict"] = out["gguf"]["verdict"] if "gguf" in out else out["working_scratch"].get("verdict", "fail")
    return out


# --- io_uring ----------------------------------------------------------------------------------------------


def raw_io_uring_setup() -> dict[str, Any]:
    """``io_uring_setup(8, &params)``: the cheapest check that the syscall is allowed here."""
    libc = ctypes.CDLL(None, use_errno=True)
    params = ctypes.create_string_buffer(120)  # sizeof(struct io_uring_params)
    ctypes.set_errno(0)
    fd = libc.syscall(425, 8, params)  # SYS_io_uring_setup on x86_64 and aarch64
    if fd < 0:
        err = ctypes.get_errno()
        return {"ok": False, "errno": errno.errorcode.get(err, err), "strerror": os.strerror(err)}
    os.close(fd)
    return {"ok": True}


def shim_source() -> str | None:
    if IO_URING_SHIM_C:
        return IO_URING_SHIM_C
    local = Path(__file__).resolve().parents[2] / "qwen4_ssd" / "_io_uring.c"
    return local.read_text() if local.is_file() else None


def shim_roundtrip(target: str, rounds: int = 64) -> dict[str, Any]:
    """Compile the repo's real io_uring shim and read O_DIRECT through it, checking bytes against ``preadv``."""
    source = shim_source()
    if source is None:
        return {"verdict": "fail: shim source missing"}
    if not shutil.which("gcc"):
        return {"verdict": "fail: gcc not found"}
    build_dir = Path(tempfile.mkdtemp(prefix="probe_shim_"))
    c_path, so_path = build_dir / "_io_uring.c", build_dir / "shim.so"
    c_path.write_text(source)
    cc = run(["gcc", "-O3", "-shared", "-fPIC", "-o", str(so_path), str(c_path)], timeout=120)
    if cc["rc"] != 0:
        return {"verdict": "fail: gcc could not compile the shim", "gcc_output": cc["out"]}
    lib = ctypes.CDLL(str(so_path), use_errno=True)
    lib.q4_ring_open.argtypes = [ctypes.c_int, ctypes.c_uint]
    lib.q4_ring_open.restype = ctypes.c_void_p
    lib.q4_ring_close.argtypes = [ctypes.c_void_p]
    lib.q4_ring_submit.argtypes = [
        ctypes.c_void_p,
        ctypes.c_uint,
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.POINTER(ctypes.c_uint32),
        ctypes.POINTER(ctypes.c_uint64),
        ctypes.c_int,
    ]
    lib.q4_ring_submit.restype = ctypes.c_int
    lib.q4_ring_wait.argtypes = [ctypes.c_void_p, ctypes.c_int]
    lib.q4_ring_wait.restype = ctypes.c_int
    fd = os.open(target, os.O_RDONLY | os.O_DIRECT)
    try:
        ctypes.set_errno(0)
        ring = lib.q4_ring_open(fd, 580 * 1024)
        if not ring:
            err = ctypes.get_errno()
            return {"verdict": f"fail: q4_ring_open errno {errno.errorcode.get(err, err)}: {os.strerror(err)}"}
        try:
            size = os.fstat(fd).st_size
            bufs = [mmap.mmap(-1, EXPERT_MATRIX_BYTES) for _ in range(QD)]
            addrs = (ctypes.c_uint64 * QD)(*[ctypes.addressof(ctypes.c_char.from_buffer(b)) for b in bufs])
            lengths = (ctypes.c_uint32 * QD)(*([EXPERT_MATRIX_BYTES] * QD))
            ref = mmap.mmap(-1, EXPERT_MATRIX_BYTES)
            mismatches = failed = 0
            start = time.perf_counter()
            total = 0
            for r in range(rounds):
                offs = random_offsets(size, QD, EXPERT_MATRIX_BYTES, seed=r)
                offsets = (ctypes.c_uint64 * QD)(*offs)
                rc = lib.q4_ring_submit(ring, QD, offsets, lengths, addrs, 1)
                rc = lib.q4_ring_wait(ring, 1) or rc
                if rc != 0:
                    failed += 1
                    continue
                total += QD * EXPERT_MATRIX_BYTES
                if r == 0:  # byte-compare the first round against an independent preadv
                    for i in range(QD):
                        os.preadv(fd, [ref], offs[i])
                        if bytes(bufs[i]) != bytes(ref):
                            mismatches += 1
            elapsed = time.perf_counter() - start
        finally:
            lib.q4_ring_close(ring)
        out = {"rounds": rounds, "queue_depth": QD, "gb_per_s": round(total / elapsed / 1e9, 3)}
        if failed or mismatches:
            return {**out, "verdict": f"fail: {failed} failed rounds, {mismatches} byte mismatches vs preadv"}
        return {**out, "verdict": "pass"}
    finally:
        os.close(fd)


def probe_io_uring(gguf: str | None) -> dict[str, Any]:
    out: dict[str, Any] = {"raw_setup": raw_io_uring_setup()}
    target = gguf
    scratch: Path | None = None
    if target is None:
        scratch = make_test_file(WORKDIR / "probe_scratch", TEST_FILE_MIB)
        target = str(scratch)
        out["target_note"] = "Pinned GGUF not found; used a scratch file"
    out["target"] = target
    try:
        out["shim"] = shim_roundtrip(target)
    finally:
        if scratch is not None:
            scratch.unlink(missing_ok=True)
    out["verdict"] = out["shim"]["verdict"] if out["raw_setup"]["ok"] else "fail: io_uring_setup blocked"
    return out


# --- nvcc and llama.cpp ------------------------------------------------------------------------------------

HELLO_CU = r"""
#include <cstdio>
__global__ void add(int *a) { a[threadIdx.x] += 1; }
int main() {
    int h[32] = {0}, *d; cudaMalloc(&d, sizeof h); cudaMemcpy(d, h, sizeof h, cudaMemcpyHostToDevice);
    add<<<1, 32>>>(d); cudaMemcpy(h, d, sizeof h, cudaMemcpyDeviceToHost);
    int ok = 1; for (int i = 0; i < 32; i++) ok &= (h[i] == 1);
    cudaDeviceProp p; cudaGetDeviceProperties(&p, 0);
    printf("kernel %s on %s sm_%d%d\n", ok ? "ok" : "WRONG", p.name, p.major, p.minor);
    return ok ? 0 : 1;
}
"""


def find_nvcc() -> str | None:
    return shutil.which("nvcc") or next(
        (p for p in ("/usr/local/cuda/bin/nvcc", "/usr/local/cuda-12/bin/nvcc") if Path(p).is_file()), None
    )


def find_libcuda() -> str | None:
    """Path of the loaded CUDA driver library. Kaggle keeps it where CMake's FindCUDAToolkit does not look."""
    try:
        ctypes.CDLL("libcuda.so.1")
    except OSError:
        return None
    for line in (read_text("/proc/self/maps") or "").splitlines():
        parts = line.split(maxsplit=5)
        if len(parts) == 6 and Path(parts[5]).name.startswith("libcuda.so"):
            return parts[5]
    return None


def probe_llama() -> dict[str, Any]:
    build_enabled = BUILD_LLAMA and os.environ.get("PROBE_BUILD_LLAMA", "1") != "0"
    out: dict[str, Any] = {"build_enabled": build_enabled}
    nvcc = find_nvcc()
    out["nvcc"] = {"path": nvcc, "version": run([nvcc, "--version"])["out"].strip().splitlines()[-1] if nvcc else None}
    out["tools"] = {t: bool(shutil.which(t)) for t in ("gcc", "g++", "cmake", "git", "make", "ninja")}
    if not nvcc:
        out["verdict"] = "fail: nvcc not found"
        return out
    work = Path(tempfile.mkdtemp(prefix="probe_cuda_"))
    (work / "hello.cu").write_text(HELLO_CU)
    cc = run([nvcc, "-arch=sm_75", "-o", str(work / "hello"), str(work / "hello.cu")], timeout=300)
    out["nvcc_hello_compile"] = cc
    if cc["rc"] == 0:
        out["nvcc_hello_run"] = run([str(work / "hello")])
    if not build_enabled:
        out["verdict"] = "pass (nvcc works; llama.cpp build skipped)" if cc["rc"] == 0 else "fail: nvcc hello"
        return out
    if not (out["tools"]["cmake"] and out["tools"]["git"]):
        out["verdict"] = "fail: cmake or git missing"
        return out
    out["internet"] = run(["git", "ls-remote", LLAMA_REPO, "HEAD"], timeout=45)
    if out["internet"]["rc"] != 0:
        out["verdict"] = "fail: no internet to clone llama.cpp (enable_internet needs a phone-verified account)"
        return out
    # Build outside the working directory: everything left there becomes kernel output, and /tmp is far larger.
    src = Path(tempfile.mkdtemp(prefix="probe_llama_")) / "llama.cpp"
    clone = run(["git", "clone", "--depth", "1", LLAMA_REPO, str(src)], timeout=300)
    if clone["rc"] != 0:
        out["verdict"] = "fail: git clone"
        out["clone"] = clone
        return out
    out["llama_cpp_commit"] = run(["git", "-C", str(src), "rev-parse", "HEAD"])["out"].strip()
    jobs = str(os.cpu_count() or 2)
    started = time.perf_counter()
    configure = [
        "cmake",
        "-B",
        "build",
        "-DGGML_CUDA=ON",
        "-DCMAKE_CUDA_ARCHITECTURES=75",
        "-DCMAKE_BUILD_TYPE=Release",
        "-DLLAMA_CURL=OFF",
    ]
    out["libcuda"] = find_libcuda()
    if out["libcuda"]:
        configure.append(f"-DCUDA_cuda_driver_LIBRARY={out['libcuda']}")
    cfg = run(configure, timeout=600, cwd=str(src))
    out["cmake_configure"] = {"rc": cfg["rc"], "tail": cfg["out"][-1200:]}
    if cfg["rc"] != 0:
        out["verdict"] = "fail: cmake configure with CUDA"
        return out
    build = run(
        ["cmake", "--build", "build", "--target", "llama-bench", "-j", jobs],
        timeout=LLAMA_BUILD_TIMEOUT_S,
        cwd=str(src),
    )
    out["build"] = {"rc": build["rc"], "seconds": round(time.perf_counter() - started), "tail": build["out"][-1500:]}
    if build["rc"] != 0:
        out["verdict"] = "fail: llama.cpp CUDA build"
        return out
    bench = src / "build" / "bin" / "llama-bench"
    # Lists devices without loading a model: reading the 30 GB GGUF from /kaggle/input outlasts any sane timeout.
    smoke = run([str(bench), "--list-devices"], timeout=120)
    out["smoke"] = {"rc": smoke["rc"], "tail": smoke["out"][-1500:]}
    devices = [ln.strip() for ln in smoke["out"].splitlines() if ln.strip().startswith("CUDA") and ":" in ln]
    out["cuda_devices_seen"] = devices[:4]
    out["verdict"] = "pass" if devices else "fail: built, but llama-bench reported no CUDA device"
    return out


# --- Triton on compute capability 7.5 ----------------------------------------------------------------------


def probe_triton() -> dict[str, Any]:
    try:
        import torch
        import triton
        import triton.language as tl
    except Exception as exc:  # noqa: BLE001
        return {"verdict": f"fail: cannot import torch/triton: {exc}"}
    if not torch.cuda.is_available():
        return {"verdict": "fail: no CUDA device visible to torch"}

    @triton.jit
    def vec_add(x_ptr, y_ptr, o_ptr, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        tl.store(o_ptr + i, tl.load(x_ptr + i, mask=m) + tl.load(y_ptr + i, mask=m), mask=m)

    @triton.jit
    def q4_0_gemv(w_ptr, x_ptr, y_ptr, nblk, row_stride, BLOCK: tl.constexpr):
        # Q4_0: per 32 values an fp16 scale then 16 bytes; low nibbles are values 0..15, high nibbles 16..31.
        row = tl.program_id(0)
        base = w_ptr + row * row_stride
        j = tl.arange(0, 16)
        acc = tl.zeros([BLOCK], dtype=tl.float32)
        for b0 in range(0, nblk, BLOCK):
            bi = b0 + tl.arange(0, BLOCK)
            m = bi < nblk
            bptr = base + bi * 18
            lo_byte = tl.load(bptr, mask=m, other=0).to(tl.uint16)
            hi_byte = tl.load(bptr + 1, mask=m, other=0).to(tl.uint16)
            d = (lo_byte | (hi_byte << 8)).to(tl.float16, bitcast=True).to(tl.float32)
            q = tl.load(bptr[:, None] + 2 + j[None, :], mask=m[:, None], other=0).to(tl.int32)
            xl = tl.load(x_ptr + bi[:, None] * 32 + j[None, :], mask=m[:, None], other=0.0)
            xh = tl.load(x_ptr + bi[:, None] * 32 + 16 + j[None, :], mask=m[:, None], other=0.0)
            part = tl.sum(((q & 15) - 8).to(tl.float32) * xl + ((q >> 4) - 8).to(tl.float32) * xh, axis=1)
            acc += part * d
        tl.store(y_ptr + row, tl.sum(acc, axis=0))

    @triton.jit
    def dot_fp16(a_ptr, b_ptr, c_ptr, N: tl.constexpr):
        i = tl.arange(0, N)
        a = tl.load(a_ptr + i[:, None] * N + i[None, :])
        b = tl.load(b_ptr + i[:, None] * N + i[None, :])
        tl.store(c_ptr + i[:, None] * N + i[None, :], tl.dot(a, b))

    @triton.jit
    def bf16_roundtrip(x_ptr, o_ptr, n, BLOCK: tl.constexpr):
        i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
        m = i < n
        tl.store(o_ptr + i, tl.load(x_ptr + i, mask=m).to(tl.bfloat16).to(tl.float32) * 2.0, mask=m)

    def t_vec_add(dev: str) -> str:
        x, y = torch.randn(4099, device=dev), torch.randn(4099, device=dev)
        o = torch.empty_like(x)
        vec_add[(triton.cdiv(4099, 1024),)](x, y, o, 4099, BLOCK=1024)
        torch.cuda.synchronize(dev)
        err = (o - (x + y)).abs().max().item()
        assert err == 0.0, f"max_abs_diff {err}"
        return "max_abs_diff 0"

    def t_q4_0(dev: str) -> str:
        rows, nblk = 64, 64
        scale = (torch.rand(rows, nblk, device=dev) * 0.02 + 0.001).to(torch.float16)
        blocks = torch.randint(0, 256, (rows, nblk, 18), dtype=torch.uint8, device=dev)
        blocks[:, :, :2] = scale.view(torch.uint8).reshape(rows, nblk, 2)
        x = torch.randn(nblk * 32, device=dev)
        qs = blocks[:, :, 2:]
        deq = torch.cat([(qs & 15).float() - 8, (qs >> 4).float() - 8], dim=-1) * scale.float()[:, :, None]
        ref = deq.reshape(rows, -1) @ x
        y = torch.empty(rows, device=dev)
        q4_0_gemv[(rows,)](blocks, x, y, nblk, nblk * 18, BLOCK=16)
        torch.cuda.synchronize(dev)
        rel = ((y - ref).abs().max() / ref.abs().max()).item()
        assert rel <= 1e-4, f"relative max error {rel:.3e} > 1e-4"
        return f"relative max error {rel:.2e}"

    def t_dot(dev: str) -> str:
        n = 64
        a, b = torch.randn(n, n, device=dev).half(), torch.randn(n, n, device=dev).half()
        c = torch.empty(n, n, device=dev)
        dot_fp16[(1,)](a, b, c, N=n)
        torch.cuda.synchronize(dev)
        rel = ((c - (a.float() @ b.float())).abs().max() / (a.float() @ b.float()).abs().max()).item()
        assert rel <= 1e-2, f"relative max error {rel:.3e} > 1e-2"
        return f"relative max error {rel:.2e}"

    def t_bf16(dev: str) -> str:
        x = torch.randn(1024, device=dev)
        o = torch.empty_like(x)
        bf16_roundtrip[(1,)](x, o, 1024, BLOCK=1024)
        torch.cuda.synchronize(dev)
        err = (o - x.bfloat16().float() * 2.0).abs().max().item()
        return f"max_abs_diff {err} (informational: sm_75 has no native bf16)"

    cases: list[tuple[str, Callable[[str], str], bool]] = [
        ("vector_add_fp32", t_vec_add, True),
        ("q4_0_gemv_vs_torch_dequant", t_q4_0, True),
        ("tl_dot_fp16", t_dot, True),
        ("bf16_convert", t_bf16, False),
    ]
    devices = []
    for idx in range(torch.cuda.device_count()):
        dev = f"cuda:{idx}"
        major, minor = torch.cuda.get_device_capability(idx)
        entry: dict[str, Any] = {
            "device": torch.cuda.get_device_name(idx),
            "compute_capability": f"{major}.{minor}",
            "tests": {},
        }
        for name, fn, required in cases:
            try:
                with torch.cuda.device(idx):  # Triton launches on the current device
                    detail = fn(dev)
                entry["tests"][name] = {"required": required, "status": "pass", "detail": detail}
            except Exception as exc:  # noqa: BLE001
                entry["tests"][name] = {
                    "required": required,
                    "status": "fail",
                    "detail": f"{type(exc).__name__}: {str(exc)[:600]}",
                }
        devices.append(entry)
    ok = all(t["status"] == "pass" for d in devices for t in d["tests"].values() if t["required"])
    return {
        "torch": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "triton": triton.__version__,
        "devices": devices,
        "any_sm75": any(d["compute_capability"] == "7.5" for d in devices),
        "verdict": "pass" if ok else "fail: a required Triton test failed",
    }


# --- driver ------------------------------------------------------------------------------------------------


def guarded(name: str, fn: Callable[[], dict[str, Any]]) -> dict[str, Any]:
    log(f"--- {name}")
    start = time.perf_counter()
    try:
        result = fn()
    except Exception as exc:  # noqa: BLE001
        result = {"verdict": f"fail: probe crashed: {type(exc).__name__}: {exc}", "traceback": traceback.format_exc()}
    result["seconds"] = round(time.perf_counter() - start, 1)
    log(f"{name}: {result.get('verdict')}  ({result['seconds']}s)")
    return result


def build_summary(report: dict[str, Any]) -> dict[str, Any]:
    """The five questions from issue #17, each as pass/fail, plus a suggested call for #28's reference runs."""
    verdicts = {
        k: str(report.get(k, {}).get("verdict", "missing"))
        for k in ("disk", "odirect", "io_uring", "llama_cpp", "triton")
    }
    passed = {k: v.startswith("pass") for k, v in verdicts.items()}
    blockers = [k for k in ("disk", "llama_cpp", "triton") if not passed[k]]
    caveats = [k for k in ("odirect", "io_uring") if not passed[k]]
    if blockers:
        suggestion = "NO-GO: " + ", ".join(blockers) + " failed"
    elif caveats:
        suggestion = (
            "GO with caveat: "
            + ", ".join(caveats)
            + " unavailable, so run the llama.cpp reference only; the engine's own reader needs a fallback (ADR-0002)"
        )
    else:
        suggestion = "GO: references can run on Kaggle T4 x2"
    return {"verdicts": verdicts, "suggestion": suggestion}


def main() -> int:
    WORKDIR.mkdir(parents=True, exist_ok=True)
    report: dict[str, Any] = {"started": time.strftime("%Y-%m-%dT%H:%M:%S%z")}
    report["system"] = guarded("system", probe_system)
    gguf = find_gguf()
    report["gguf_path"] = gguf
    report["disk"] = guarded("disk", lambda: probe_disk(gguf))
    report["odirect"] = guarded("odirect", lambda: probe_odirect(gguf))
    report["io_uring"] = guarded("io_uring", lambda: probe_io_uring(gguf))
    report["triton"] = guarded("triton", probe_triton)  # before the long llama.cpp build: cheap and decisive
    report["llama_cpp"] = guarded("llama_cpp", probe_llama)
    report["summary"] = build_summary(report)
    REPORT_PATH.write_text(json.dumps(report, indent=2, default=str))
    print(json.dumps(report["summary"], indent=2))
    log(f"report written to {REPORT_PATH}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
