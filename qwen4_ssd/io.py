"""Zero-copy-friendly O_DIRECT BlockReader with io_uring shim and threaded pread fallback."""

from __future__ import annotations

import ctypes
import errno
import hashlib
import mmap
import os
import platform
import subprocess
import sys
import threading
import time
import uuid
from collections import deque
from collections.abc import Sequence
from concurrent.futures import Future, ThreadPoolExecutor, wait
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self, cast

PAGE_SIZE = 4096
MAX_QUEUE_DEPTH = 8
ReadRequest = tuple[int, int] | tuple[int, int, Any]
ReadResult = bytes | memoryview

_SHIM_CACHE: dict[Path, ctypes.CDLL] = {}
_SHIM_LOCK = threading.Lock()
_U64P = ctypes.POINTER(ctypes.c_uint64)
_U32P = ctypes.POINTER(ctypes.c_uint32)
_I64P = ctypes.POINTER(ctypes.c_int64)
_VP = ctypes.POINTER(ctypes.c_void_p)
_URING_SIGS: tuple[tuple[str, list[Any], Any], ...] = (
    ("q4_uring_create", [ctypes.c_int, ctypes.c_uint], ctypes.c_void_p),
    ("q4_uring_destroy", [ctypes.c_void_p], None),
    ("q4_uring_read_batch", [ctypes.c_void_p, ctypes.c_uint, _U64P, _U32P, _VP, _I64P], ctypes.c_int),
)


def compile_io_uring_shim() -> ctypes.CDLL:
    """Compile (on demand) and load the cached zero-dependency ``_io_uring.c`` shared library."""
    c_path = Path(__file__).with_name("_io_uring.c")
    if not c_path.is_file():
        raise RuntimeError(f"Missing io_uring C source at {c_path}.")
    digest = hashlib.sha256(c_path.read_bytes()).hexdigest()[:16]
    cache_dir = Path(os.environ.get("QWEN4_SSD_CACHE_DIR") or (Path.home() / ".cache" / "qwen4_ssd"))
    so_path = cache_dir / f"libqwen4_io_uring_{platform.machine()}_{digest}.so"

    with _SHIM_LOCK:
        if so_path in _SHIM_CACHE:
            return _SHIM_CACHE[so_path]
        if not so_path.is_file():
            cache_dir.mkdir(parents=True, exist_ok=True)
            tmp = cache_dir / f".{so_path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp.so"
            try:
                subprocess.run(
                    ["gcc", "-O3", "-Wall", "-Wextra", "-shared", "-fPIC", "-o", str(tmp), str(c_path)],
                    capture_output=True,
                    text=True,
                    check=True,
                )
                os.replace(tmp, so_path)
            except subprocess.CalledProcessError as exc:
                raise RuntimeError(f"gcc failed compiling {c_path.name}: {exc.stderr.strip()}") from exc
            finally:
                tmp.unlink(missing_ok=True)
        lib = ctypes.CDLL(str(so_path), use_errno=True)
        for fn_name, argtypes, restype in _URING_SIGS:
            fn = getattr(lib, fn_name)
            fn.argtypes, fn.restype = argtypes, restype
        _SHIM_CACHE[so_path] = lib
        return lib


def align_range(offset: int, length: int) -> tuple[int, int, int, int]:
    """Return ``(aligned_off, head_pad, needed, aligned_len)`` for 4 KiB O_DIRECT reads."""
    aligned_off = offset & ~(PAGE_SIZE - 1)
    head_pad = offset - aligned_off
    needed = head_pad + length
    return aligned_off, head_pad, needed, (needed + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)


class AlignedBuffer:
    """Page-aligned storage. Views retain the allocation even after the owner closes."""

    def __init__(self, size: int, *, pin_memory: bool = False) -> None:
        if not isinstance(size, int) or isinstance(size, bool) or size < 0:
            raise ValueError(f"AlignedBuffer size must be a non-negative int, got {size!r}.")
        self.size = size
        self.capacity = (max(size, 1) + PAGE_SIZE - 1) & ~(PAGE_SIZE - 1)
        self.closed = False
        self.pinned = pin_memory
        self._view: memoryview
        if pin_memory:
            import torch

            if torch.cuda.is_available():
                raw = torch.empty(self.capacity + PAGE_SIZE, dtype=torch.uint8, pin_memory=True)
                start = -raw.data_ptr() % PAGE_SIZE
                self._view = memoryview(raw[start : start + size].numpy())
                return

        backing = mmap.mmap(-1, self.capacity)
        if pin_memory:
            # CPU-only hosts have no CUDA allocator. Lock these anonymous pages until unmap.
            ptr = ctypes.addressof(ctypes.c_char.from_buffer(backing))
            libc = ctypes.CDLL(None, use_errno=True)
            if libc.mlock(ctypes.c_void_p(ptr), ctypes.c_size_t(self.capacity)) != 0:
                err = ctypes.get_errno()
                backing.close()
                raise OSError(err, f"Cannot pin {self.capacity} bytes: {os.strerror(err)}")
        self._view = memoryview(backing)[:size]

    @property
    def address(self) -> int:
        return ctypes.addressof(ctypes.c_char.from_buffer(self.view)) if self.size else 0

    @property
    def view(self) -> memoryview:
        if self.closed:
            raise ValueError("AlignedBuffer is closed.")
        return self._view[:]

    def as_tensor(self) -> Any:
        """Return a uint8 tensor sharing the host allocation."""
        import torch

        return torch.frombuffer(self.view, dtype=torch.uint8) if self.size else torch.empty(0, dtype=torch.uint8)

    def close(self) -> None:
        if not self.closed:
            self._view.release()
            self.closed = True

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def _as_writable_buffer(dst: Any) -> memoryview:
    if isinstance(dst, AlignedBuffer):
        return dst.view
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(dst, torch_mod.Tensor):
        if dst.device.type != "cpu":
            raise ValueError(f"Destination torch.Tensor must be on CPU, got {dst.device}.")
        if not dst.is_contiguous():
            raise ValueError("Destination torch.Tensor must be contiguous.")
        np_view = dst.detach().reshape(-1).view(torch_mod.uint8).numpy()
        return memoryview(np_view).cast("B")
    mv = memoryview(dst)
    if mv.readonly:
        raise TypeError("Destination buffer must be writable.")
    if not mv.c_contiguous:
        raise ValueError("Destination buffer must be C-contiguous.")
    return mv.cast("B")


@dataclass
class _Read:
    offset: int
    buffer: memoryview
    payload: slice
    dst: memoryview | None
    direct: bool


@dataclass
class AsyncReadHandle:
    reader: BlockReader
    future: Future[list[ReadResult]]
    done: bool = False
    elapsed_seconds: float = 0.0


class BlockReader:
    """Batched O_DIRECT reads. Requests and results have matching order.

    Supply (offset, length) for bytes or (offset, length, writable_destination)
    to fill a caller-owned buffer. One driver thread runs every batch. A blocking
    ``read_batch`` overtakes queued async batches at the next wave boundary.
    """

    def __init__(self, path: Path, fd: int, queue_depth: int, pin_memory: bool, lib: ctypes.CDLL | None) -> None:
        self.path, self._fd = path, fd
        self.file_size = os.fstat(fd).st_size
        self.queue_depth = queue_depth
        self.max_inflight_observed = 0
        self._pin_memory = pin_memory
        self._buffers: list[AlignedBuffer | None] = [None] * queue_depth
        self._state_lock = threading.Lock()
        self.closed = False
        self._lib = lib
        self._ring = lib.q4_uring_create(fd, queue_depth) if lib is not None else None
        self.backend_name = "io_uring" if self._ring else "pread"
        self._pread = None if self._ring else ThreadPoolExecutor(max_workers=queue_depth)
        # The driver owns the ring and bounce slots until every completion in a wave arrives.
        self._driver = ThreadPoolExecutor(max_workers=1)
        self._urgent: deque[tuple[tuple[ReadRequest, ...], Future[list[ReadResult]]]] = deque()

    def _prepare(self, request: ReadRequest, slot: int) -> _Read:
        if len(request) not in (2, 3):
            raise ValueError("A read request needs offset, length and optionally a destination.")
        offset, length = request[:2]
        if any(type(n) is not int or n < 0 for n in (offset, length)):
            raise ValueError("Read offset and length must be non-negative integers.")
        if offset + length > self.file_size:
            raise EOFError(f"Read [{offset}, {offset + length}) exceeds file size {self.file_size}.")
        dst = _as_writable_buffer(request[2]) if len(request) == 3 else None
        if dst is not None and len(dst) < length:
            raise ValueError("Destination buffer is too small.")
        if length == 0:
            return _Read(offset, memoryview(b""), slice(0, 0), dst, False)
        aligned_off, head, needed, aligned_len = align_range(offset, length)
        if dst is not None and length == aligned_len:
            dst_address = ctypes.addressof(ctypes.c_char.from_buffer(dst))
            if dst_address % PAGE_SIZE == 0:
                return _Read(offset, dst[:length], slice(0, length), dst, True)
        buf = self._buffers[slot]
        if buf is None or buf.size < aligned_len:
            buf = self._buffers[slot] = AlignedBuffer(aligned_len, pin_memory=self._pin_memory)
        return _Read(aligned_off, buf.view[:aligned_len], slice(head, needed), dst, False)

    def _read_wave(self, requests: Sequence[ReadRequest]) -> list[ReadResult]:
        ops = [self._prepare(request, i) for i, request in enumerate(requests)]
        active = [op for op in ops if op.buffer]
        n = len(active)
        if n:
            if self._pread is not None:
                futures = [self._pread.submit(os.preadv, self._fd, [op.buffer], op.offset) for op in active]
                # Join the whole wave before any caller can reuse its buffers after an error.
                wait(futures)
                counts = [future.result() for future in futures]
            else:
                assert self._lib is not None and self._ring is not None
                counts_c = (ctypes.c_int64 * n)()
                rc = self._lib.q4_uring_read_batch(
                    self._ring,
                    n,
                    (ctypes.c_uint64 * n)(*(op.offset for op in active)),
                    (ctypes.c_uint32 * n)(*(len(op.buffer) for op in active)),
                    (ctypes.c_void_p * n)(*(ctypes.addressof(ctypes.c_char.from_buffer(op.buffer)) for op in active)),
                    counts_c,
                )
                if rc < 0:
                    raise OSError(-rc, os.strerror(-rc), str(self.path))
                counts = list(counts_c)
            self.max_inflight_observed = max(self.max_inflight_observed, n)
            for op, count in zip(active, counts, strict=True):
                if count < 0:
                    raise OSError(-count, os.strerror(-count), str(self.path))
                if count < op.payload.stop:
                    raise EOFError(f"Short read at {op.offset}: needed {op.payload.stop} bytes, got {count}.")
        results: list[ReadResult] = []
        for op in ops:
            payload = op.buffer[op.payload]
            if op.dst is None:
                results.append(bytes(payload))
            else:
                out = op.dst[: len(payload)]
                if not op.direct:
                    out[:] = payload
                results.append(out)
        return results

    def _read_batch(self, requests: Sequence[ReadRequest]) -> list[ReadResult]:
        results: list[ReadResult] = []
        for start in range(0, len(requests), self.queue_depth):
            results.extend(self._read_wave(requests[start : start + self.queue_depth]))
        return results

    def _serve_urgent(self) -> float:
        """Run waiting blocking reads on the driver thread and return the seconds spent."""
        t0 = time.perf_counter()
        while self._urgent:
            requests, future = self._urgent.popleft()
            try:
                future.set_result(self._read_batch(requests))
            except BaseException as exc:
                future.set_exception(exc)
        return time.perf_counter() - t0

    def _run_timed_batch(self, requests: Sequence[ReadRequest], handle: AsyncReadHandle) -> list[ReadResult]:
        t0 = time.perf_counter()
        urgent_seconds = 0.0
        try:
            results: list[ReadResult] = []
            for start in range(0, len(requests), self.queue_depth):
                urgent_seconds += self._serve_urgent()
                results.extend(self._read_wave(requests[start : start + self.queue_depth]))
            return results
        finally:
            handle.elapsed_seconds = time.perf_counter() - t0 - urgent_seconds

    def submit_async(self, requests: Sequence[ReadRequest]) -> AsyncReadHandle:
        with self._state_lock:
            if self.closed:
                raise ValueError("BlockReader is closed.")
            handle = AsyncReadHandle(self, cast(Future[list[ReadResult]], None))
            handle.future = self._driver.submit(self._run_timed_batch, tuple(requests), handle)
            return handle

    def wait_async(self, handle: AsyncReadHandle) -> list[ReadResult]:
        with self._state_lock:
            if handle.reader is not self:
                raise ValueError("AsyncReadHandle belongs to another BlockReader.")
            if handle.done:
                raise RuntimeError("AsyncReadHandle has already been awaited.")
            handle.done = True
        return handle.future.result()

    def read_batch(self, requests: Sequence[ReadRequest]) -> list[ReadResult]:
        future: Future[list[ReadResult]] = Future()
        with self._state_lock:
            if self.closed:
                raise ValueError("BlockReader is closed.")
            self._urgent.append((tuple(requests), future))
            self._driver.submit(self._serve_urgent)
        return future.result()

    def read(self, offset: int, length: int) -> bytes:
        result = self.read_batch([(offset, length)])[0]
        assert isinstance(result, bytes)
        return result

    def read_into(self, offset: int, length: int, dst: Any) -> int:
        self.read_batch([(offset, length, dst)])
        return length

    def close(self) -> None:
        with self._state_lock:
            if self.closed:
                return
            self.closed = True
            self._driver.shutdown(wait=True)
            if self._pread is not None:
                self._pread.shutdown(wait=True)
            if self._ring and self._lib is not None:
                self._lib.q4_uring_destroy(self._ring)
            self._buffers.clear()
            os.close(self._fd)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def open_block_reader(
    path: str | os.PathLike[str],
    *,
    use_io_uring: bool = True,
    queue_depth: int = MAX_QUEUE_DEPTH,
    pin_memory: bool = True,
) -> BlockReader:
    """Open ``path`` with ``O_DIRECT`` using ``io_uring`` (or threaded ``pread`` fallback)."""
    if not isinstance(queue_depth, int) or isinstance(queue_depth, bool) or queue_depth < 1:
        raise ValueError(f"queue_depth must be an integer >= 1, got {queue_depth!r}.")
    effective_qd, file_path = min(queue_depth, MAX_QUEUE_DEPTH), Path(path)
    o_direct = getattr(os, "O_DIRECT", 0)
    if o_direct == 0:
        raise OSError(errno.ENOTSUP, "O_DIRECT is not supported on this platform.", str(file_path))
    flags = os.O_RDONLY | o_direct | getattr(os, "O_CLOEXEC", 0)
    try:
        fd = os.open(file_path, flags)
    except OSError as exc:
        if exc.errno in (errno.EINVAL, errno.EOPNOTSUPP, errno.ENOTSUP):
            raise OSError(
                exc.errno,
                f"O_DIRECT open failed for {file_path} (unsupported): {exc.strerror}",
                str(file_path),
            ) from exc
        raise
    try:
        lib = None
        if use_io_uring:
            try:
                lib = compile_io_uring_shim()
            except (OSError, RuntimeError):
                pass
        return BlockReader(file_path, fd, effective_qd, pin_memory, lib)
    except BaseException:
        os.close(fd)
        raise
