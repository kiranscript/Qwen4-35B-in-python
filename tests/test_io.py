from __future__ import annotations

import ctypes
import errno
import threading
from pathlib import Path

import numpy as np
import pytest
import torch

import qwen4_ssd.io as io_mod
from qwen4_ssd.io import MAX_QUEUE_DEPTH, AlignedBuffer, open_block_reader


def _make_deterministic_bytes(size: int, seed: int = 17) -> bytes:
    """Create a deterministic non-constant byte payload."""
    return np.random.default_rng(seed).bytes(size)


def test_pread_block_reader_unaligned_eof_and_validation(tmp_path: Path) -> None:
    payload = _make_deterministic_bytes(10_000, seed=101)
    file_path = tmp_path / "unaligned_10000.bin"
    file_path.write_bytes(payload)

    tiny_payload = _make_deterministic_bytes(123, seed=202)
    tiny_path = tmp_path / "tiny_123.bin"
    tiny_path.write_bytes(tiny_payload)

    with open_block_reader(file_path, use_io_uring=False) as reader:
        assert reader.backend_name == "pread"
        assert reader.queue_depth == 8
        assert reader.file_size == 10_000
        assert not reader.closed

        requests = [
            (32, 64),
            (4095, 2),
            (4097, 512),
            (4000, 300),
            (9000, 1000),
            (32, 0),
        ]
        results = reader.read_batch(requests)
        assert len(results) == len(requests)
        for (off, length), actual in zip(requests, results, strict=True):
            assert isinstance(actual, bytes)
            assert actual == payload[off : off + length]

        assert reader.read(8192, 1808) == payload[8192:10000]

        with pytest.raises(EOFError):
            reader.read(9000, 1001)

        for bad_off, bad_len in [(-1, 10), (0, -1), (10_001, 1)]:
            if bad_off > 10_000:
                with pytest.raises(EOFError):
                    reader.read(bad_off, bad_len)
            else:
                with pytest.raises(ValueError):
                    reader.read(bad_off, bad_len)

    assert reader.closed

    with open_block_reader(tiny_path, use_io_uring=False) as tiny_reader:
        assert tiny_reader.file_size == 123
        assert tiny_reader.read_batch([(10, 113), (0, 0), (0, 123)]) == [
            tiny_payload[10:123],
            b"",
            tiny_payload,
        ]
        with pytest.raises(EOFError):
            tiny_reader.read(10, 114)


def test_io_uring_compiles_caches_and_matches_pread_unaligned_and_eof(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = _make_deterministic_bytes(10_000, seed=303)
    file_path = tmp_path / "uring_10000.bin"
    file_path.write_bytes(payload)

    tiny_payload = _make_deterministic_bytes(123, seed=404)
    tiny_path = tmp_path / "uring_tiny_123.bin"
    tiny_path.write_bytes(tiny_payload)

    cache_dir = tmp_path / "shim-cache"
    monkeypatch.setenv("QWEN4_SSD_CACHE_DIR", str(cache_dir))
    requests = [
        (32, 64),
        (4095, 2),
        (4097, 512),
        (4000, 300),
        (9000, 1000),
        (32, 0),
        (8192, 1808),
    ]

    with (
        open_block_reader(file_path, use_io_uring=True) as uring_reader,
        open_block_reader(file_path, use_io_uring=False) as pread_reader,
    ):
        if uring_reader.backend_name != "io_uring" and ctypes.get_errno() in (errno.ENOSYS, errno.EPERM, errno.EACCES):
            pytest.skip("Kernel disabled io_uring_setup")
        assert uring_reader.backend_name == "io_uring"
        assert uring_reader.queue_depth == 8

        so_files = list(cache_dir.glob("libqwen4_io_uring_*.so"))
        assert len(so_files) >= 1
        assert not list(cache_dir.glob("*.tmp.so"))

        uring_res = uring_reader.read_batch(requests)
        pread_res = pread_reader.read_batch(requests)
        assert uring_res == pread_res
        for (off, length), actual in zip(requests, uring_res, strict=True):
            assert actual == payload[off : off + length]

        with pytest.raises(EOFError):
            uring_reader.read(9000, 1001)

    with open_block_reader(tiny_path, use_io_uring=True) as tiny_uring:
        assert tiny_uring.backend_name == "io_uring"
        assert tiny_uring.read_batch([(10, 113), (0, 0), (0, 123)]) == [
            tiny_payload[10:123],
            b"",
            tiny_payload,
        ]
        with pytest.raises(EOFError):
            tiny_uring.read(10, 114)


@pytest.mark.parametrize("use_io_uring", [True, False])
def test_expert_and_sparse_ple_bursts_and_qd_cap(tmp_path: Path, use_io_uring: bool) -> None:
    file_size = 16 * 1024 * 1024 + 512
    payload = _make_deterministic_bytes(file_size, seed=707)
    file_path = tmp_path / "expert_ple_bursts.bin"
    file_path.write_bytes(payload)

    expected_backend = "io_uring" if use_io_uring else "pread"

    # 4 Routed experts x 3 slices (gate/up = 576 KiB Q4_0, down = 640 KiB Q4_1) at 32-byte-aligned unaligned offsets
    expert_requests = [
        (32, 576 * 1024),
        (590_016, 576 * 1024),
        (1_180_032, 640 * 1024),
        (2_000_032, 576 * 1024),
        (2_600_096, 576 * 1024),
        (3_200_160, 640 * 1024),
        (5_100_064, 576 * 1024),
        (5_700_128, 576 * 1024),
        (6_300_192, 640 * 1024),
        (9_000_032, 576 * 1024),
        (9_600_096, 576 * 1024),
        (10_200_160, 640 * 1024),
    ]
    # 16 sparse 4 KiB PLE reads + 16 sparse 72-byte Q4_0 PLE row reads
    ple_4k_requests = [(128 + i * 262_176, 4096) for i in range(16)]
    ple_72b_requests = [(64 + i * 262_176, 72) for i in range(16)]
    large_batch = [(32 + i * 16_416, 4096) for i in range(25)]

    with open_block_reader(file_path, use_io_uring=use_io_uring, queue_depth=32) as reader:
        if (
            use_io_uring
            and reader.backend_name != "io_uring"
            and ctypes.get_errno() in (errno.ENOSYS, errno.EPERM, errno.EACCES)
        ):
            pytest.skip("Kernel disabled io_uring_setup")
        assert reader.backend_name == expected_backend
        assert reader.queue_depth == MAX_QUEUE_DEPTH == 8

        exp_actual = reader.read_batch(expert_requests)
        for (off, length), actual in zip(expert_requests, exp_actual, strict=True):
            assert actual == payload[off : off + length]
        assert 1 <= reader.max_inflight_observed <= 8

        ple_actual = reader.read_batch(ple_4k_requests)
        for (off, length), actual in zip(ple_4k_requests, ple_actual, strict=True):
            assert actual == payload[off : off + length]
        if use_io_uring:
            assert reader.max_inflight_observed == 8
        else:
            assert 1 <= reader.max_inflight_observed <= 8

        ple_row_actual = reader.read_batch(ple_72b_requests)
        for (off, length), actual in zip(ple_72b_requests, ple_row_actual, strict=True):
            assert actual == payload[off : off + length]

        large_actual = reader.read_batch(large_batch)
        for (off, length), actual in zip(large_batch, large_actual, strict=True):
            assert actual == payload[off : off + length]
        assert 1 <= reader.max_inflight_observed <= 8


@pytest.mark.parametrize("use_io_uring", [True, False])
def test_dst_buffers_pinned_aligned_and_torch_tensors(tmp_path: Path, use_io_uring: bool) -> None:
    payload = _make_deterministic_bytes(64 * 1024 + 321, seed=808)
    file_path = tmp_path / "dst_buffers.bin"
    file_path.write_bytes(payload)

    with (
        open_block_reader(file_path, use_io_uring=use_io_uring) as reader,
        AlignedBuffer(8192, pin_memory=False) as unpinned_buf,
        AlignedBuffer(4096, pin_memory=True) as pinned_buf,
    ):
        assert unpinned_buf.address % 4096 == 0
        assert pinned_buf.address % 4096 == 0
        pinned_tensor = pinned_buf.as_tensor()
        assert pinned_tensor.dtype == torch.uint8
        if torch.cuda.is_available():
            assert pinned_buf.pinned is True
            assert pinned_tensor.is_pinned()

        # Direct-DMA page-aligned read into AlignedBuffer and unaligned bounce read into AlignedBuffer
        n1 = reader.read_into(4096, 8192, unpinned_buf)
        assert n1 == 8192
        assert bytes(unpinned_buf.view) == payload[4096 : 4096 + 8192]

        n2 = reader.read_into(123, 3000, pinned_buf)
        assert n2 == 3000
        assert bytes(pinned_buf.view[:3000]) == payload[123:3123]
        assert bytes(pinned_tensor[:3000].numpy()) == payload[123:3123]

        ba = bytearray(1024)
        t_u8 = torch.empty(2048, dtype=torch.uint8)
        t_bf16 = torch.empty((4, 8), dtype=torch.bfloat16)  # 64 bytes
        res = reader.read_batch(
            [
                (500, 1024, ba),
                (8192, 2048, t_u8),
                (64 * 1024, 64, t_bf16),
                (0, 4096, pinned_buf),
            ]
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


@pytest.mark.parametrize("use_io_uring", [True, False])
def test_async_submit_wait_overlap_and_unawaited_close(tmp_path: Path, use_io_uring: bool) -> None:
    payload = _make_deterministic_bytes(256 * 1024 + 777, seed=909)
    file_path = tmp_path / "async_overlap.bin"
    file_path.write_bytes(payload)

    async_reqs_1 = [(64 + i * 8224, 4096) for i in range(12)]
    sync_reqs = [(32, 512), (4096, 4096), (200_000, 1234)]
    async_reqs_2 = [(1000 + i * 4128, 2000) for i in range(4)]

    with open_block_reader(file_path, use_io_uring=use_io_uring) as reader:
        h1 = reader.submit_async(async_reqs_1)
        h2 = reader.submit_async(async_reqs_2)
        sync_out = reader.read_batch(sync_reqs)
        out2 = reader.wait_async(h2)
        out1 = reader.wait_async(h1)

        for (off, length), actual in zip(sync_reqs, sync_out, strict=True):
            assert actual == payload[off : off + length]
        for (off, length), actual in zip(async_reqs_1, out1, strict=True):
            assert actual == payload[off : off + length]
        for (off, length), actual in zip(async_reqs_2, out2, strict=True):
            assert actual == payload[off : off + length]
        assert 1 <= reader.max_inflight_observed <= 8

        with pytest.raises(RuntimeError):
            reader.wait_async(h1)

        # Leave an async handle un-awaited and ensure close() drains cleanly without error.
        _dangling = reader.submit_async([(32, 4096), (8192, 4096)])
    assert reader.closed


def test_automatic_pread_fallback_and_odirect_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _make_deterministic_bytes(32_768 + 123, seed=1010)
    file_path = tmp_path / "fallback.bin"
    file_path.write_bytes(payload)
    reqs = [(32, 1024), (4096, 8192), (32_000, 891)]

    with open_block_reader(file_path, use_io_uring=True) as ref_reader:
        expected = ref_reader.read_batch(reqs)

    # 1. Fallback when shim compilation fails (e.g. missing gcc / compiler error)
    monkeypatch.setattr(io_mod, "compile_io_uring_shim", lambda: (_ for _ in ()).throw(RuntimeError("no gcc")))
    with open_block_reader(file_path, use_io_uring=True) as fallback_reader:
        assert fallback_reader.backend_name == "pread"
        assert fallback_reader.read_batch(reqs) == expected

    # 2. Fallback when io_uring_setup fails inside C shim (q4_uring_create returns NULL)
    monkeypatch.undo()
    real_lib = io_mod.compile_io_uring_shim()

    class _FailCreateShim:
        def __getattr__(self, name: str) -> object:
            if name == "q4_uring_create":
                return lambda _fd, _qd: None
            return getattr(real_lib, name)

    monkeypatch.setattr(io_mod, "compile_io_uring_shim", lambda: _FailCreateShim())
    with open_block_reader(file_path, use_io_uring=True) as setup_fallback:
        assert setup_fallback.backend_name == "pread"
        assert setup_fallback.read_batch(reqs) == expected

    # 3. Clear O_DIRECT error if filesystem/flags unsupported
    monkeypatch.undo()
    monkeypatch.setattr(
        io_mod.os,
        "open",
        lambda *_a, **_kw: (_ for _ in ()).throw(OSError(errno.EINVAL, "Invalid argument")),
    )
    with pytest.raises(OSError, match="O_DIRECT"):
        open_block_reader(file_path, use_io_uring=True)


@pytest.mark.parametrize("use_io_uring", [True, False])
def test_mid_batch_error_releases_bounce_and_large_nondirect_batch_waves(tmp_path: Path, use_io_uring: bool) -> None:
    payload = _make_deterministic_bytes(256 * 1024, seed=1111)
    file_path = tmp_path / "wave_and_leak.bin"
    file_path.write_bytes(payload)

    with open_block_reader(file_path, use_io_uring=use_io_uring) as reader:
        # Unaligned requests followed by an out-of-bounds request in the same batch must not leak bounce slots.
        with pytest.raises(EOFError):
            reader.read_batch([(32 + i * 4096, 512) for i in range(10)] + [(256 * 1024, 1)])

        # A subsequent >32 batch with non-direct bytearray destinations must succeed cleanly in waves.
        dests = [bytearray(512) for _ in range(40)]
        reqs = [(32 + i * 4096, 512, dests[i]) for i in range(40)]
        out = reader.read_batch(reqs)
        assert len(out) == 40
        for i, (mv, dst) in enumerate(zip(out, dests, strict=True)):
            expected = payload[32 + i * 4096 : 32 + i * 4096 + 512]
            assert bytes(mv) == expected
            assert bytes(dst) == expected


@pytest.mark.parametrize("use_io_uring", [True, False])
def test_pending_reads_leave_capacity_for_foreground_reads(tmp_path: Path, use_io_uring: bool) -> None:
    payload = _make_deterministic_bytes(256 * 1024)
    path = tmp_path / "weights.bin"
    path.write_bytes(payload)
    requests = [(32 + n * 4096, 4096) for n in range(40)]
    with open_block_reader(path, use_io_uring=use_io_uring, queue_depth=2) as reader:
        background = reader.submit_async(requests)
        assert reader.read(32, 4000) == payload[32:4032]
        assert reader.wait_async(background) == [payload[o : o + n] for o, n in requests]
        assert reader.max_inflight_observed <= 2


def test_blocking_read_overtakes_queued_async_waves(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    payload = _make_deterministic_bytes(64 * 4096, seed=303)
    file_path = tmp_path / "priority.bin"
    file_path.write_bytes(payload)

    first_wave_started, release_first_wave = threading.Event(), threading.Event()
    waves: list[int] = []
    with open_block_reader(file_path, use_io_uring=False, queue_depth=2) as reader:
        read_wave = reader._read_wave

        def gated(requests):  # type: ignore[no-untyped-def]
            waves.append(requests[0][0])
            if len(waves) == 1:
                first_wave_started.set()
                assert release_first_wave.wait(timeout=10)
            return read_wave(requests)

        monkeypatch.setattr(reader, "_read_wave", gated)
        background = reader.submit_async([(i * 4096, 4096) for i in range(6)])
        assert first_wave_started.wait(timeout=10)
        urgent: list[bytes] = []
        caller = threading.Thread(target=lambda: urgent.extend(reader.read_batch([(40 * 4096, 4096)])))
        caller.start()
        while not reader._urgent:
            pass
        release_first_wave.set()
        caller.join(timeout=10)
        assert urgent == [payload[40 * 4096 : 41 * 4096]]
        assert reader.wait_async(background) == [payload[i * 4096 : (i + 1) * 4096] for i in range(6)]

    assert waves == [0, 40 * 4096, 2 * 4096, 4 * 4096]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned host memory needs CUDA")
def test_pinned_aligned_buffer_pins_the_requested_size_not_the_next_power_of_two() -> None:
    def rss_mib() -> float:
        with open("/proc/self/status") as status:
            return next(int(line.split()[1]) for line in status if line.startswith("VmRSS:")) / 1024

    torch.zeros(1, device="cuda")
    before = rss_mib()
    with AlignedBuffer(20 << 20, pin_memory=True) as buf:  # 20 MiB; PyTorch's allocator would pin 32 MiB
        grown = rss_mib() - before
        assert buf.as_tensor().is_pinned()
        assert buf.address % 4096 == 0
    assert grown == pytest.approx(20.0, abs=1.5)
