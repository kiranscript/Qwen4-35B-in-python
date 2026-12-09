"""Exact-size pinned host memory.

``torch.empty(..., pin_memory=True)`` goes through PyTorch's caching allocator, which rounds every request up to a
power of two (a 1,030 MiB request pins 2,048 MiB). That silently breaks the Memory envelope, so pinned buffers are
page-aligned anonymous memory registered with CUDA instead: N bytes requested pins N bytes (rounded up to a page).
"""

from __future__ import annotations

import mmap

import torch

PAGE_SIZE = mmap.PAGESIZE


class _PinnedMapping(mmap.mmap):
    """Anonymous mapping that unregisters itself from CUDA right before it is unmapped."""

    _registered = False
    _address = 0

    def register(self, address: int, length: int) -> None:
        status = torch.cuda.cudart().cudaHostRegister(address, length, 0)
        if int(status) != 0:
            raise RuntimeError(f"cudaHostRegister failed for {length} bytes: {status}.")
        self._registered = True
        self._address = address

    def __del__(self) -> None:
        if self._registered:
            torch.cuda.cudart().cudaHostUnregister(self._address)


def pinned_empty(nbytes: int) -> torch.Tensor:
    """Return a zeroed, CUDA-pinned 1-D uint8 tensor of exactly ``nbytes`` bytes. Needs CUDA."""
    if nbytes == 0:
        return torch.empty(0, dtype=torch.uint8)
    mapping = _PinnedMapping(-1, -(-nbytes // PAGE_SIZE) * PAGE_SIZE)
    tensor = torch.frombuffer(mapping, dtype=torch.uint8)
    mapping.register(tensor.data_ptr(), tensor.numel())
    return tensor[:nbytes]


def host_empty(nbytes: int, *, pin: bool) -> torch.Tensor:
    """A 1-D uint8 host tensor: exact-size pinned when ``pin`` is true, otherwise ordinary pageable memory.

    Either way it starts on a page boundary, so it can be the destination of an ``O_DIRECT`` read.
    """
    if pin:
        return pinned_empty(nbytes)
    if nbytes == 0:
        return torch.empty(0, dtype=torch.uint8)
    return torch.frombuffer(mmap.mmap(-1, -(-nbytes // PAGE_SIZE) * PAGE_SIZE), dtype=torch.uint8)[:nbytes]
