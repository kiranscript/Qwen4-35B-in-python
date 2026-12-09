"""O_DIRECT reads through a small C io_uring reader (ADR-0002).

Routed experts are read with :meth:`BlockReader.submit`: page-aligned reads straight into caller-owned page-aligned
memory, with no copy. Everything else (PLE table rows, tensors read by the eager path, the SSD probe) goes through
:meth:`BlockReader.read_batch`, which reads unaligned ranges through a page-aligned bounce buffer.

``gcc`` is required: the reader is a ~150-line C file compiled on first use and cached.
"""

from __future__ import annotations

import ctypes
import errno
import hashlib
import mmap
import os
import platform
import shutil
import subprocess
import sys
import threading
import uuid
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

PAGE_SIZE = 4096
# Long reads are split into reads of this size: it is what the prototype measured fastest on the target SSD.
CHUNK_BYTES = 580 * 1024
MAX_GROUPS = 4096
_SYNC_BATCH = 64
ReadRequest = tuple[int, int] | tuple[int, int, Any]
ReadResult = bytes | memoryview

_SHIM_CACHE: dict[Path, ctypes.CDLL] = {}
_SHIM_LOCK = threading.Lock()
_U64P = ctypes.POINTER(ctypes.c_uint64)
_U32P = ctypes.POINTER(ctypes.c_uint32)
_RING_SIGS: tuple[tuple[str, list[Any], Any], ...] = (
    ("q4_ring_open", [ctypes.c_int, ctypes.c_uint], ctypes.c_void_p),
    ("q4_ring_close", [ctypes.c_void_p], None),
    ("q4_ring_submit", [ctypes.c_void_p, ctypes.c_uint, _U64P, _U32P, _U64P, ctypes.c_int], ctypes.c_int),
    ("q4_ring_done", [ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
    ("q4_ring_wait", [ctypes.c_void_p, ctypes.c_int], ctypes.c_int),
)


class MissingCompilerError(RuntimeError):
    """``gcc`` is needed to build the io_uring reader and is not installed."""


def compile_io_uring_shim() -> ctypes.CDLL:
    """Compile (on first use) and load the cached zero-dependency ``_io_uring.c`` shared library."""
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
            if shutil.which("gcc") is None:
                raise MissingCompilerError(
                    "gcc is required to build the io_uring reader but was not found on PATH. "
                    "Install it (Debian/Ubuntu: sudo apt install gcc) and try again."
                )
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
        for fn_name, argtypes, restype in _RING_SIGS:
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

            from .pinned import pinned_empty

            if torch.cuda.is_available():
                self._view = memoryview(pinned_empty(size).numpy())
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


class BlockReader:
    """One file opened with ``O_DIRECT`` and one rolling io_uring ring. Use it from a single thread.

    ``submit`` queues a group of page-aligned reads into memory the caller owns and returns at once; ``done`` checks
    the group without blocking and ``wait`` blocks until it is complete. Every group must be waited on exactly once,
    and its destination memory must stay alive and untouched until then. ``read_batch`` is the blocking, unaligned
    convenience on top.
    """

    def __init__(self, path: Path, fd: int, lib: ctypes.CDLL) -> None:
        self.path, self._fd = path, fd
        self.file_size = os.fstat(fd).st_size
        self.closed = False
        self._lib = lib
        self._ring = lib.q4_ring_open(fd, CHUNK_BYTES)
        if not self._ring:
            err = ctypes.get_errno()
            raise OSError(
                err,
                f"io_uring is not available here ({os.strerror(err)}). The engine needs it to read experts from "
                f"disk; check that the kernel allows io_uring (sysctl kernel.io_uring_disabled) and that no sandbox "
                f"blocks it.",
                str(path),
            )
        self._free_groups = list(range(MAX_GROUPS - 1, 0, -1))
        self._open_groups: set[int] = set()
        self._bounce: list[AlignedBuffer] = []

    def submit(self, reads: Sequence[tuple[int, int, int]]) -> int:
        """Queue ``(file_offset, length, destination_address)`` reads and return their group.

        Offsets, lengths and addresses must be multiples of 4096. A read may run past the end of the file; it then
        fills what the file has.
        """
        return self._queue(reads)

    def _queue(self, reads: Sequence[tuple[int, int, int]]) -> int:
        if self.closed:
            raise ValueError("BlockReader is closed.")
        for offset, length, address in reads:
            if offset % PAGE_SIZE or length % PAGE_SIZE or address % PAGE_SIZE or min(offset, length, address) < 0:
                raise ValueError(
                    f"O_DIRECT reads need a 4096-byte aligned offset, length and address, got "
                    f"({offset}, {length}, {address})."
                )
            if offset >= self.file_size and length:
                raise EOFError(f"Read at {offset} starts past the end of the file ({self.file_size} bytes).")
        if not self._free_groups:
            raise RuntimeError(f"More than {MAX_GROUPS - 1} read groups are waiting to be awaited.")
        group = self._free_groups.pop()
        self._open_groups.add(group)
        n = len(reads)
        rc = self._lib.q4_ring_submit(
            self._ring,
            n,
            (ctypes.c_uint64 * n)(*(r[0] for r in reads)),
            (ctypes.c_uint32 * n)(*(r[1] for r in reads)),
            (ctypes.c_uint64 * n)(*(r[2] for r in reads)),
            group,
        )
        if rc < 0:
            self._finish(group)
            raise OSError(-rc, os.strerror(-rc), str(self.path))
        return group

    def done(self, group: int) -> bool:
        """Whether every read of ``group`` has completed. Does not block, and does not release the group."""
        if group not in self._open_groups:
            raise ValueError(f"Read group {group} is not waiting to be awaited.")
        return bool(self._lib.q4_ring_done(self._ring, group))

    def wait(self, group: int) -> None:
        """Block until ``group`` is complete. Raises ``OSError`` if any of its reads failed or came back short."""
        if group not in self._open_groups:
            raise ValueError(f"Read group {group} is not waiting to be awaited.")
        rc = self._finish(group)
        if rc < 0:
            raise OSError(-rc, os.strerror(-rc) if rc != -errno.EIO else "short read", str(self.path))

    def _finish(self, group: int) -> int:
        rc = int(self._lib.q4_ring_wait(self._ring, group))
        self._open_groups.discard(group)
        self._free_groups.append(group)
        return rc

    def _prepare(self, request: ReadRequest, index: int) -> _Read:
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
        while len(self._bounce) <= index:
            self._bounce.append(AlignedBuffer(0))
        if self._bounce[index].size < aligned_len:
            self._bounce[index] = AlignedBuffer(aligned_len)
        return _Read(aligned_off, self._bounce[index].view[:aligned_len], slice(head, needed), dst, False)

    def _read_some(self, requests: Sequence[ReadRequest]) -> list[ReadResult]:
        ops = [self._prepare(request, i) for i, request in enumerate(requests)]
        active = [op for op in ops if op.buffer]
        if active:
            group = self._queue(
                [(op.offset, len(op.buffer), ctypes.addressof(ctypes.c_char.from_buffer(op.buffer))) for op in active]
            )
            self.wait(group)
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

    def read_batch(self, requests: Sequence[ReadRequest]) -> list[ReadResult]:
        """Read ``(offset, length)`` or ``(offset, length, writable_destination)`` ranges, in request order.

        Any offset and length work: unaligned ranges are read through a page-aligned bounce buffer. A destination
        that is page-aligned and a whole number of pages is read into directly.
        """
        if self.closed:
            raise ValueError("BlockReader is closed.")
        results: list[ReadResult] = []
        for start in range(0, len(requests), _SYNC_BATCH):
            results.extend(self._read_some(requests[start : start + _SYNC_BATCH]))
        return results

    def read(self, offset: int, length: int) -> bytes:
        result = self.read_batch([(offset, length)])[0]
        assert isinstance(result, bytes)
        return result

    def read_into(self, offset: int, length: int, dst: Any) -> int:
        self.read_batch([(offset, length, dst)])
        return length

    def close(self) -> None:
        if self.closed:
            return
        self.closed = True
        for group in list(self._open_groups):
            self._finish(group)
        self._lib.q4_ring_close(self._ring)
        self._bounce.clear()
        os.close(self._fd)

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()


def open_block_reader(path: str | os.PathLike[str]) -> BlockReader:
    """Open ``path`` with ``O_DIRECT`` and an io_uring ring. Needs ``gcc`` the first time, to build the reader."""
    file_path = Path(path)
    lib = compile_io_uring_shim()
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
        return BlockReader(file_path, fd, lib)
    except BaseException:
        os.close(fd)
        raise
