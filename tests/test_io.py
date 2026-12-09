from __future__ import annotations

import ctypes
import errno
import gc
import time
from pathlib import Path

import numpy as np
import pytest
import torch

import qwen4_ssd.io as io_mod
from qwen4_ssd.io import AlignedBuffer, MissingCompilerError, open_block_reader


def _make_deterministic_bytes(size: int, seed: int = 17) -> bytes:
    """Create a deterministic non-constant byte payload."""
    return np.random.default_rng(seed).bytes(size)


def _pages(count: int) -> AlignedBuffer:
    return AlignedBuffer(count * 4096)


def test_unaligned_reads_eof_and_validation(tmp_path: Path) -> None:
    payload = _make_deterministic_bytes(10_000, seed=303)
    file_path = tmp_path / "unaligned_10000.bin"
    file_path.write_bytes(payload)
    tiny_payload = _make_deterministic_bytes(123, seed=404)
    tiny_path = tmp_path / "tiny_123.bin"
    tiny_path.write_bytes(tiny_payload)

    requests = [(32, 64), (4095, 2), (4097, 512), (4000, 300), (9000, 1000), (32, 0), (8192, 1808)]
    with open_block_reader(file_path) as reader:
        assert reader.file_size == 10_000
        assert not reader.closed
        results = reader.read_batch(requests)
        for (off, length), actual in zip(requests, results, strict=True):
            assert isinstance(actual, bytes)
            assert actual == payload[off : off + length]

        with pytest.raises(EOFError):
            reader.read(9000, 1001)
        for bad_off, bad_len in [(-1, 10), (0, -1)]:
            with pytest.raises(ValueError):
                reader.read(bad_off, bad_len)
        with pytest.raises(EOFError):
            reader.read(10_001, 1)
        # A failed batch leaves the reader usable.
        assert reader.read(0, 16) == payload[:16]
    assert reader.closed

    with open_block_reader(tiny_path) as tiny_reader:
        assert tiny_reader.read_batch([(10, 113), (0, 0), (0, 123)]) == [tiny_payload[10:123], b"", tiny_payload]
        with pytest.raises(EOFError):
            tiny_reader.read(10, 114)


def test_the_reader_is_compiled_once_and_cached(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file_path = tmp_path / "data.bin"
    file_path.write_bytes(_make_deterministic_bytes(8192))
    cache_dir = tmp_path / "shim-cache"
    monkeypatch.setenv("QWEN4_SSD_CACHE_DIR", str(cache_dir))

    with open_block_reader(file_path):
        pass
    built = list(cache_dir.glob("libqwen4_io_uring_*.so"))
    assert len(built) == 1
    assert not list(cache_dir.glob("*.tmp.so"))

    # A second reader reuses the build and does not need a compiler.
    monkeypatch.setattr(io_mod.shutil, "which", lambda _name: None)
    io_mod._SHIM_CACHE.clear()
    with open_block_reader(file_path):
        pass
    assert list(cache_dir.glob("libqwen4_io_uring_*.so")) == built


def test_a_missing_gcc_gives_one_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file_path = tmp_path / "data.bin"
    file_path.write_bytes(_make_deterministic_bytes(8192))
    monkeypatch.setenv("QWEN4_SSD_CACHE_DIR", str(tmp_path / "empty-cache"))
    monkeypatch.setattr(io_mod.shutil, "which", lambda _name: None)

    with pytest.raises(MissingCompilerError, match=r"gcc is required .*apt install gcc"):
        open_block_reader(file_path)


def test_blocked_io_uring_gives_a_clear_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file_path = tmp_path / "data.bin"
    file_path.write_bytes(_make_deterministic_bytes(8192))
    real_lib = io_mod.compile_io_uring_shim()

    class _BlockedShim:
        def __getattr__(self, name: str) -> object:
            if name == "q4_ring_open":

                def blocked(_fd: int, _chunk: int) -> None:
                    ctypes.set_errno(errno.EPERM)

                return blocked
            return getattr(real_lib, name)

    monkeypatch.setattr(io_mod, "compile_io_uring_shim", lambda: _BlockedShim())
    with pytest.raises(OSError, match="io_uring is not available"):
        open_block_reader(file_path)


def test_o_direct_open_failure_is_reported(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    file_path = tmp_path / "data.bin"
    file_path.write_bytes(_make_deterministic_bytes(8192))
    monkeypatch.setattr(
        io_mod.os, "open", lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EINVAL, "Invalid argument"))
    )
    with pytest.raises(OSError, match="O_DIRECT"):
        open_block_reader(file_path)


def test_submit_reads_straight_into_aligned_memory_and_waits_on_the_group(tmp_path: Path) -> None:
    payload = _make_deterministic_bytes(1 << 20)
    file_path = tmp_path / "pages.bin"
    file_path.write_bytes(payload)

    with open_block_reader(file_path) as reader, _pages(300) as big, _pages(2) as small:
        # One 1,200 KiB read is split into several reads internally; its bytes still land contiguously.
        group = reader.submit([(0, 300 * 4096, big.address), (8 * 4096, 2 * 4096, small.address)])
        reader.wait(group)
        assert bytes(big.view[: 1 << 20]) == payload
        assert bytes(small.view) == payload[8 * 4096 : 10 * 4096]


def test_a_read_that_runs_past_the_end_of_the_file_fills_what_the_file_has(tmp_path: Path) -> None:
    payload = _make_deterministic_bytes(10_000)
    file_path = tmp_path / "ragged.bin"
    file_path.write_bytes(payload)

    with open_block_reader(file_path) as reader, _pages(3) as buf:
        reader.wait(reader.submit([(4096, 3 * 4096, buf.address)]))
        assert bytes(buf.view[: 10_000 - 4096]) == payload[4096:]


def test_a_rolling_queue_takes_more_reads_than_the_ring_holds(tmp_path: Path) -> None:
    pages = 1500
    payload = _make_deterministic_bytes(pages * 4096, seed=5)
    file_path = tmp_path / "many.bin"
    file_path.write_bytes(payload)

    with open_block_reader(file_path) as reader, _pages(pages) as buf:
        reads = [(i * 4096, 4096, buf.address + i * 4096) for i in range(pages)]
        reader.wait(reader.submit(reads))
        assert bytes(buf.view) == payload


def test_groups_are_independent_and_can_be_checked_without_blocking(tmp_path: Path) -> None:
    payload = _make_deterministic_bytes(64 * 4096, seed=9)
    file_path = tmp_path / "groups.bin"
    file_path.write_bytes(payload)

    with open_block_reader(file_path) as reader, _pages(16) as first, _pages(16) as second:
        g1 = reader.submit([(0, 16 * 4096, first.address)])
        g2 = reader.submit([(32 * 4096, 16 * 4096, second.address)])
        deadline = time.monotonic() + 10
        while not reader.done(g2):
            assert time.monotonic() < deadline
        reader.wait(g2)
        assert bytes(second.view) == payload[32 * 4096 : 48 * 4096]
        reader.wait(g1)
        assert bytes(first.view) == payload[: 16 * 4096]
        with pytest.raises(ValueError, match="not waiting"):
            reader.wait(g1)
        # The released group numbers are reused.
        g3 = reader.submit([(0, 4096, first.address)])
        reader.wait(g3)


def test_submit_rejects_reads_o_direct_cannot_do(tmp_path: Path) -> None:
    file_path = tmp_path / "data.bin"
    file_path.write_bytes(_make_deterministic_bytes(16 * 4096))

    with open_block_reader(file_path) as reader, _pages(2) as buf:
        for offset, length, address in [(32, 4096, buf.address), (0, 100, buf.address), (0, 4096, buf.address + 32)]:
            with pytest.raises(ValueError, match="4096-byte aligned"):
                reader.submit([(offset, length, address)])
        with pytest.raises(EOFError):
            reader.submit([(16 * 4096, 4096, buf.address)])
        # Rejected submissions leave nothing pending.
        reader.wait(reader.submit([(0, 4096, buf.address)]))


def test_close_drains_groups_that_were_never_awaited(tmp_path: Path) -> None:
    file_path = tmp_path / "data.bin"
    file_path.write_bytes(_make_deterministic_bytes(64 * 4096))
    with _pages(8) as buf:
        with open_block_reader(file_path) as reader:
            reader.submit([(0, 8 * 4096, buf.address)])
    assert reader.closed


def test_destinations_may_be_pinned_buffers_tensors_or_bytearrays(tmp_path: Path) -> None:
    payload = _make_deterministic_bytes(64 * 1024 + 321, seed=808)
    file_path = tmp_path / "dst_buffers.bin"
    file_path.write_bytes(payload)

    with (
        open_block_reader(file_path) as reader,
        AlignedBuffer(8192, pin_memory=False) as unpinned_buf,
        AlignedBuffer(4096, pin_memory=True) as pinned_buf,
    ):
        pinned_tensor = pinned_buf.as_tensor()
        assert pinned_tensor.dtype == torch.uint8
        if torch.cuda.is_available():
            assert pinned_buf.pinned is True
            assert pinned_tensor.is_pinned()

        # A page-aligned destination is read into directly; an unaligned range goes through the bounce buffer.
        assert reader.read_into(4096, 8192, unpinned_buf) == 8192
        assert bytes(unpinned_buf.view) == payload[4096 : 4096 + 8192]
        assert reader.read_into(123, 3000, pinned_buf) == 3000
        assert bytes(pinned_buf.view[:3000]) == payload[123:3123]
        assert bytes(pinned_tensor[:3000].numpy()) == payload[123:3123]

        ba = bytearray(1024)
        t_u8 = torch.empty(2048, dtype=torch.uint8)
        t_bf16 = torch.empty((4, 8), dtype=torch.bfloat16)  # 64 bytes
        res = reader.read_batch(
            [(500, 1024, ba), (8192, 2048, t_u8), (64 * 1024, 64, t_bf16), (0, 4096, pinned_buf)]
        )
        assert isinstance(res[0], memoryview) and bytes(res[0]) == payload[500:1524]
        assert bytes(ba) == payload[500:1524]
        assert isinstance(res[1], memoryview) and bytes(t_u8.numpy()) == payload[8192 : 8192 + 2048]
        assert isinstance(res[2], memoryview) and bytes(res[2]) == payload[64 * 1024 : 64 * 1024 + 64]
        assert isinstance(res[3], memoryview) and bytes(pinned_buf.view) == payload[0:4096]

        with pytest.raises(TypeError):
            reader.read_into(0, 16, b"0" * 16)
        with pytest.raises(ValueError):
            reader.read_into(0, 100, bytearray(64))
        with pytest.raises(ValueError):
            reader.read_into(0, 16, torch.empty(32, dtype=torch.uint8)[::2])


def test_a_large_unaligned_batch_is_read_in_full(tmp_path: Path) -> None:
    payload = _make_deterministic_bytes(1024 * 1024, seed=1111)
    file_path = tmp_path / "large_batch.bin"
    file_path.write_bytes(payload)

    with open_block_reader(file_path) as reader:
        # More reads than one internal batch, each straddling a page boundary, and a bad one at the end.
        requests = [(32 + i * 4096, 512) for i in range(150)]
        with pytest.raises(EOFError):
            reader.read_batch([*requests, (1024 * 1024, 1)])
        for (off, length), actual in zip(requests, reader.read_batch(requests), strict=True):
            assert actual == payload[off : off + length]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned host memory needs CUDA")
def test_pinned_aligned_buffer_pins_the_requested_size_not_the_next_power_of_two() -> None:
    def rss_mib() -> float:
        with open("/proc/self/status") as status:
            return next(int(line.split()[1]) for line in status if line.startswith("VmRSS:")) / 1024

    torch.zeros(1, device="cuda")
    gc.collect()  # memory freed by garbage from earlier tests must not land inside the measured window
    before = rss_mib()
    with AlignedBuffer(20 << 20, pin_memory=True) as buf:  # 20 MiB; PyTorch's allocator would pin 32 MiB
        grown = rss_mib() - before
        assert buf.as_tensor().is_pinned()
        assert buf.address % 4096 == 0
    assert grown == pytest.approx(20.0, abs=1.5)
