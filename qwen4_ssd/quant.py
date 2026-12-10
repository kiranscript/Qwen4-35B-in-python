"""GGML quantization formats and the byte layout of an Expert slot."""

from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum

import numpy as np
import torch


class QuantType(IntEnum):
    """GGML quantization type IDs used by the Pinned GGUF."""

    Q4_0 = 2
    Q4_1 = 3
    Q5_0 = 6
    Q8_0 = 8
    Q6_K = 14


@dataclass(frozen=True)
class QuantSpec:
    """Block geometry for a GGML quantization format."""

    block_elems: int
    block_bytes: int


QUANT_SPECS: dict[QuantType, QuantSpec] = {
    QuantType.Q4_0: QuantSpec(block_elems=32, block_bytes=18),
    QuantType.Q4_1: QuantSpec(block_elems=32, block_bytes=20),
    QuantType.Q5_0: QuantSpec(block_elems=32, block_bytes=22),
    QuantType.Q8_0: QuantSpec(block_elems=32, block_bytes=34),
    QuantType.Q6_K: QuantSpec(block_elems=256, block_bytes=210),
}


def row_bytes(qtype: QuantType, in_features: int) -> int:
    """Return the raw byte stride of a row of ``in_features`` elements."""
    spec = QUANT_SPECS[qtype]
    return in_features // spec.block_elems * spec.block_bytes


@dataclass(frozen=True)
class QuantTensor:
    """Contiguous row-major raw GGML weight tensor."""

    data: torch.Tensor
    quant_type: QuantType
    out_features: int
    in_features: int

    @classmethod
    def from_raw(
        cls,
        raw: np.ndarray | torch.Tensor,
        quant_type: QuantType,
        out_features: int,
        in_features: int,
        *,
        device: torch.device | str | None = None,
    ) -> QuantTensor:
        """Wrap the raw ``uint8`` blocks of one matrix."""
        tensor = torch.from_numpy(np.ascontiguousarray(raw)) if isinstance(raw, np.ndarray) else raw.contiguous()
        tensor = tensor.reshape(out_features, row_bytes(quant_type, in_features))
        if device is not None:
            tensor = tensor.to(device=device)
        return cls(tensor, quant_type, out_features, in_features)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def bytes_per_row(self) -> int:
        return int(self.data.shape[1])

    @property
    def device(self) -> torch.device:
        return self.data.device

    def to(self, device: torch.device | str) -> QuantTensor:
        """Move raw quantized blocks to ``device``."""
        return QuantTensor(self.data.to(device=device), self.quant_type, self.out_features, self.in_features)


PAGE_BYTES = 4096


def _region_bytes(matrix_bytes: int) -> int:
    """Room for a matrix that starts anywhere in a page: its pages, plus one more page for the head."""
    return -(-matrix_bytes // PAGE_BYTES) * PAGE_BYTES + PAGE_BYTES


@dataclass(frozen=True)
class ExpertSlotLayout:
    """Byte layout of an **Expert slot**: the gate, up and down matrices as they sit in the GGUF.

    A slot holds three page-aligned regions. A region is the matrix's bytes read from the page that contains the
    matrix's first byte (``offset - offset % 4096``), so a region gets the matrix at ``head_offset`` bytes in,
    where ``head_offset = offset % 4096`` is the same for every expert, and for gate, up and down, in a layer.
    That is what lets ``O_DIRECT`` read straight into a slot with no repacking.

    Gate and up are always ``Q4_0``; down is ``Q4_0`` or ``Q4_1``.
    """

    hidden_size: int
    intermediate_size: int
    down_max_quant_type: QuantType = QuantType.Q4_1

    @property
    def gate_row_bytes(self) -> int:
        return row_bytes(QuantType.Q4_0, self.hidden_size)

    @property
    def gate_bytes(self) -> int:
        """Size of the gate matrix, which is also the size of the up matrix."""
        return self.intermediate_size * self.gate_row_bytes

    @property
    def gate_offset(self) -> int:
        return 0

    @property
    def up_offset(self) -> int:
        return _region_bytes(self.gate_bytes)

    @property
    def down_offset(self) -> int:
        return 2 * self.up_offset

    def down_row_bytes(self, down_quant_type: QuantType) -> int:
        return row_bytes(down_quant_type, self.intermediate_size)

    def down_bytes(self, down_quant_type: QuantType) -> int:
        return self.hidden_size * self.down_row_bytes(down_quant_type)

    @property
    def slot_bytes(self) -> int:
        return self.down_offset + _region_bytes(self.down_bytes(self.down_max_quant_type))


def dequantize_q4_0(raw: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize CPU ``Q4_0`` blocks (split half-block nibbles): the token embedding and PLE table rows."""
    blocks = raw.reshape(*raw.shape[:-1], -1, 18)
    # The clone realigns scale bytes that sit at an odd storage offset.
    d = blocks[..., :2].clone(memory_format=torch.contiguous_format).view(torch.float16).float()
    qs = blocks[..., 2:]
    lo = (qs & 0x0F).to(torch.int16) - 8
    hi = (qs >> 4).to(torch.int16) - 8
    q = torch.cat((lo, hi), dim=-1).to(torch.float32)
    return (q * d).reshape(*raw.shape[:-1], -1).to(dtype)


def fold_q5_0_to_q8_0(raw_q5_0: np.ndarray) -> np.ndarray:
    """Bit-losslessly convert ``Q5_0`` blocks into ``Q8_0`` blocks with the same ``fp16`` scale.

    The GPU kernels have no ``Q5_0`` path, so the loader folds those tensors once.
    """
    prefix = raw_q5_0.shape[:-1]
    blocks = raw_q5_0.reshape(*prefix, -1, 22)
    nb = blocks.shape[-2]
    qh_bytes = blocks[..., 2:6].astype(np.uint32)
    qh = qh_bytes[..., 0] | (qh_bytes[..., 1] << 8) | (qh_bytes[..., 2] << 16) | (qh_bytes[..., 3] << 24)
    shifts = np.arange(32, dtype=np.uint32)
    hi_bits = ((qh[..., None] >> shifts) & np.uint32(1)) << np.uint32(4)
    qs = blocks[..., 6:]
    lo4 = np.concatenate((qs & np.uint8(0x0F), qs >> np.uint8(4)), axis=-1).astype(np.uint32)
    q_i8 = ((lo4 | hi_bits).astype(np.int16) - 16).astype(np.int8)

    out = np.empty((*prefix, nb, 34), dtype=np.uint8)
    out[..., :2] = blocks[..., :2]
    out[..., 2:] = q_i8.view(np.uint8)
    return out.reshape(*prefix, nb * 34)
