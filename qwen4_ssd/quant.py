"""GGML quantization formats, lossless Q5_0-to-Q8_0 folding, and PyTorch reference ops."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from enum import IntEnum
from typing import overload

import numpy as np
import torch
import torch.nn.functional as F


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

GPU_QUANT_TYPES: frozenset[QuantType] = frozenset({QuantType.Q4_0, QuantType.Q4_1, QuantType.Q8_0, QuantType.Q6_K})

_REF_CHUNK_ELEMS = 32_000_000
_REF_CHUNK_ROWS = 16_384


def quant_type_from_ggml(ggml_type: int | QuantType) -> QuantType:
    """Validate and convert an integer GGML type ID into ``QuantType``."""
    try:
        qtype = QuantType(int(ggml_type))
    except ValueError as exc:
        raise ValueError(f"Unsupported GGML quantization type ID: {ggml_type!r}.") from exc
    if qtype not in QUANT_SPECS:
        raise ValueError(f"Unsupported quantization type: {qtype!r}.")
    return qtype


def block_elems(qtype: QuantType) -> int:
    """Return elements per quantization block for ``qtype``."""
    return QUANT_SPECS[qtype].block_elems


def block_bytes(qtype: QuantType) -> int:
    """Return raw byte size per quantization block for ``qtype``."""
    return QUANT_SPECS[qtype].block_bytes


def row_bytes(qtype: QuantType, in_features: int) -> int:
    """Return exact raw byte stride per row for ``in_features`` elements."""
    spec = QUANT_SPECS[qtype]
    if in_features <= 0 or in_features % spec.block_elems != 0:
        raise ValueError(
            f"in_features ({in_features}) must be positive and divisible by {spec.block_elems} for {qtype.name}."
        )
    return (in_features // spec.block_elems) * spec.block_bytes


def tensor_bytes(qtype: QuantType, out_features: int, in_features: int) -> int:
    """Return total raw byte size for a quantized 2D weight matrix."""
    if out_features <= 0:
        raise ValueError(f"out_features ({out_features}) must be positive.")
    return out_features * row_bytes(qtype, in_features)


def _validate_raw_uint8_blocks(raw: torch.Tensor, qtype: QuantType) -> tuple[tuple[int, ...], int]:
    if raw.dtype != torch.uint8:
        raise ValueError(f"Expected torch.uint8 raw blocks for {qtype.name}, got {raw.dtype}.")
    if raw.ndim < 1:
        raise ValueError(f"Expected >= 1D raw block tensor for {qtype.name}, got {raw.ndim}D.")
    b_bytes = block_bytes(qtype)
    last_dim = int(raw.shape[-1])
    if last_dim == 0 or last_dim % b_bytes != 0:
        raise ValueError(f"Last dim ({last_dim}) must be a positive multiple of {b_bytes} bytes for {qtype.name}.")
    return tuple(int(d) for d in raw.shape[:-1]), last_dim // b_bytes


@dataclass(frozen=True)
class QuantTensor:
    """Contiguous row-major raw GGML weight tensor."""

    data: torch.Tensor
    quant_type: QuantType
    out_features: int
    in_features: int

    def __post_init__(self) -> None:
        if self.out_features <= 0:
            raise ValueError(f"out_features ({self.out_features}) must be positive.")
        expected_row_bytes = row_bytes(self.quant_type, self.in_features)
        if self.data.dtype != torch.uint8:
            raise ValueError(f"QuantTensor data must be torch.uint8, got {self.data.dtype}.")
        if self.data.ndim != 2:
            raise ValueError(f"QuantTensor data must be 2D, got shape {tuple(self.data.shape)}.")
        expected_shape = (self.out_features, expected_row_bytes)
        if tuple(self.data.shape) != expected_shape:
            raise ValueError(f"Expected QuantTensor shape {expected_shape}, got {tuple(self.data.shape)}.")
        if not self.data.is_contiguous():
            raise ValueError("QuantTensor data must be contiguous.")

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
        """Wrap 1D or 2D raw ``uint8`` blocks into a validated ``QuantTensor``."""
        expected_row_bytes = row_bytes(quant_type, in_features)
        expected_total = tensor_bytes(quant_type, out_features, in_features)
        if isinstance(raw, np.ndarray):
            if raw.dtype != np.uint8:
                raise ValueError(f"Expected uint8 numpy array, got {raw.dtype}.")
            arr = np.ascontiguousarray(raw)
            if arr.size != expected_total:
                raise ValueError(f"Expected {expected_total} bytes for {quant_type.name}, got {arr.size}.")
            tensor = torch.from_numpy(arr).reshape(out_features, expected_row_bytes)
        elif isinstance(raw, torch.Tensor):
            if raw.dtype != torch.uint8:
                raise ValueError(f"Expected torch.uint8 tensor, got {raw.dtype}.")
            if raw.numel() != expected_total:
                raise ValueError(f"Expected {expected_total} bytes for {quant_type.name}, got {raw.numel()}.")
            tensor = raw.contiguous().reshape(out_features, expected_row_bytes)
        else:
            raise TypeError(f"Expected numpy.ndarray or torch.Tensor, got {type(raw).__name__}.")

        if device is not None:
            tensor = tensor.to(device=device)
        return cls(data=tensor, quant_type=quant_type, out_features=out_features, in_features=in_features)

    @property
    def shape(self) -> tuple[int, int]:
        return (self.out_features, self.in_features)

    @property
    def bytes_per_row(self) -> int:
        return int(self.data.shape[1])

    @property
    def nbytes(self) -> int:
        return int(self.data.numel())

    @property
    def device(self) -> torch.device:
        return self.data.device

    def to(self, device: torch.device | str, non_blocking: bool = False) -> QuantTensor:
        """Move raw quantized blocks to ``device``."""
        target = torch.device(device)
        if target == self.data.device:
            return self
        moved = self.data.to(device=target, non_blocking=non_blocking).contiguous()
        return QuantTensor(
            data=moved,
            quant_type=self.quant_type,
            out_features=self.out_features,
            in_features=self.in_features,
        )

    def dequantize(self, dtype: torch.dtype = torch.float32) -> torch.Tensor:
        """Dequantize this weight matrix to dense ``dtype``."""
        return dequantize_weight(self, dtype=dtype)


@dataclass(frozen=True)
class ExpertSlotLayout:
    """Byte layout for a whole-expert (gate, up, down) slot inside VRAM bank / Staging buffer."""

    hidden_size: int
    intermediate_size: int
    gate_quant_type: QuantType = QuantType.Q4_0
    up_quant_type: QuantType = QuantType.Q4_0
    down_max_quant_type: QuantType = QuantType.Q4_1

    def __post_init__(self) -> None:
        if self.gate_quant_type != QuantType.Q4_0 or self.up_quant_type != QuantType.Q4_0:
            raise ValueError("ExpertSlotLayout requires Q4_0 for gate and up projections.")
        if self.down_max_quant_type not in (QuantType.Q4_0, QuantType.Q4_1):
            raise ValueError(f"down_max_quant_type must be Q4_0 or Q4_1, got {self.down_max_quant_type.name}.")
        row_bytes(self.gate_quant_type, self.hidden_size)
        row_bytes(self.down_max_quant_type, self.intermediate_size)

    @property
    def gate_row_bytes(self) -> int:
        return row_bytes(self.gate_quant_type, self.hidden_size)

    @property
    def up_row_bytes(self) -> int:
        return row_bytes(self.up_quant_type, self.hidden_size)

    @property
    def gate_bytes(self) -> int:
        return self.intermediate_size * self.gate_row_bytes

    @property
    def up_bytes(self) -> int:
        return self.intermediate_size * self.up_row_bytes

    @property
    def gate_offset(self) -> int:
        return 0

    @property
    def up_offset(self) -> int:
        return self.gate_bytes

    @property
    def down_offset(self) -> int:
        return self.gate_bytes + self.up_bytes

    def down_row_bytes(self, down_quant_type: QuantType) -> int:
        if down_quant_type not in (QuantType.Q4_0, QuantType.Q4_1):
            raise ValueError(f"Expert down projection must be Q4_0 or Q4_1, got {down_quant_type.name}.")
        if down_quant_type == QuantType.Q4_1 and self.down_max_quant_type == QuantType.Q4_0:
            raise ValueError("ExpertSlotLayout sized for Q4_0 down projection cannot hold Q4_1.")
        return row_bytes(down_quant_type, self.intermediate_size)

    def down_bytes(self, down_quant_type: QuantType) -> int:
        return self.hidden_size * self.down_row_bytes(down_quant_type)

    @property
    def slot_bytes(self) -> int:
        return self.down_offset + self.down_bytes(self.down_max_quant_type)


def pack_expert_slot(
    layout: ExpertSlotLayout,
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    down_raw: torch.Tensor,
    down_quant_type: QuantType = QuantType.Q4_0,
    *,
    dst: torch.Tensor | None = None,
) -> torch.Tensor:
    """Pack raw ``gate``, ``up``, and ``down`` tensors into one contiguous ``uint8`` Expert slot."""
    expected_down_bytes = layout.down_bytes(down_quant_type)
    for name, tensor, expected_bytes in (
        ("gate_raw", gate_raw, layout.gate_bytes),
        ("up_raw", up_raw, layout.up_bytes),
        ("down_raw", down_raw, expected_down_bytes),
    ):
        if tensor.dtype != torch.uint8:
            raise ValueError(f"{name} must be torch.uint8, got {tensor.dtype}.")
        if tensor.numel() != expected_bytes:
            raise ValueError(f"{name} must have {expected_bytes} bytes, got {tensor.numel()}.")

    if dst is None:
        slot = torch.empty((layout.slot_bytes,), dtype=torch.uint8, device=gate_raw.device)
    else:
        if dst.dtype != torch.uint8 or dst.ndim != 1 or int(dst.shape[0]) != layout.slot_bytes:
            raise ValueError(
                f"dst must be 1D uint8 of length {layout.slot_bytes}, got shape={tuple(dst.shape)}, dtype={dst.dtype}."
            )
        slot = dst

    slot[layout.gate_offset : layout.up_offset].copy_(gate_raw.reshape(-1))
    slot[layout.up_offset : layout.down_offset].copy_(up_raw.reshape(-1))
    down_end = layout.down_offset + expected_down_bytes
    slot[layout.down_offset : down_end].copy_(down_raw.reshape(-1))
    if down_end < layout.slot_bytes:
        slot[down_end:].zero_()
    return slot


def _fp16_fields(raw: torch.Tensor) -> torch.Tensor:
    # A single block can have contiguous scale bytes at an odd storage offset.
    return raw.clone(memory_format=torch.contiguous_format).view(torch.float16).float()


def dequantize_q4_0(raw: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize GGML ``Q4_0`` blocks (split half-block nibbles) in ``FP32`` then cast to ``dtype``."""
    prefix, nb = _validate_raw_uint8_blocks(raw, QuantType.Q4_0)
    blocks = raw.reshape(*prefix, nb, 18)
    d = _fp16_fields(blocks[..., :2])
    qs = blocks[..., 2:]
    lo = (qs & 0x0F).to(torch.int16) - 8
    hi = (qs >> 4).to(torch.int16) - 8
    q = torch.cat((lo, hi), dim=-1).to(torch.float32)
    return (q * d).reshape(*prefix, nb * 32).to(dtype)


def dequantize_q4_1(raw: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize GGML ``Q4_1`` blocks (split half-block nibbles + fp16 min) in ``FP32``."""
    prefix, nb = _validate_raw_uint8_blocks(raw, QuantType.Q4_1)
    blocks = raw.reshape(*prefix, nb, 20)
    dm = _fp16_fields(blocks[..., :4])
    d = dm[..., 0:1]
    m = dm[..., 1:2]
    qs = blocks[..., 4:]
    lo = (qs & 0x0F).to(torch.float32)
    hi = (qs >> 4).to(torch.float32)
    return (torch.cat((lo, hi), dim=-1) * d + m).reshape(*prefix, nb * 32).to(dtype)


def dequantize_q5_0(raw: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize GGML ``Q5_0`` blocks (4-bit nibbles + 5th bit from ``qh``) in ``FP32``."""
    prefix, nb = _validate_raw_uint8_blocks(raw, QuantType.Q5_0)
    blocks = raw.reshape(*prefix, nb, 22)
    d = _fp16_fields(blocks[..., :2])
    qh_bytes = blocks[..., 2:6].to(torch.int64)
    qh = qh_bytes[..., 0] | (qh_bytes[..., 1] << 8) | (qh_bytes[..., 2] << 16) | (qh_bytes[..., 3] << 24)
    shifts = torch.arange(32, device=raw.device, dtype=torch.int64)
    hi_bits = ((qh.unsqueeze(-1) >> shifts) & 1) << 4
    qs = blocks[..., 6:]
    lo4 = torch.cat((qs & 0x0F, qs >> 4), dim=-1).to(torch.int64)
    q = ((lo4 | hi_bits) - 16).to(torch.float32)
    return (q * d).reshape(*prefix, nb * 32).to(dtype)


def dequantize_q8_0(raw: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize GGML ``Q8_0`` blocks (``fp16`` scale + 32 ``int8`` quants) in ``FP32``."""
    prefix, nb = _validate_raw_uint8_blocks(raw, QuantType.Q8_0)
    blocks = raw.reshape(*prefix, nb, 34)
    d = _fp16_fields(blocks[..., :2])
    qs = blocks[..., 2:].view(torch.int8).to(torch.float32)
    return (qs * d).reshape(*prefix, nb * 32).to(dtype)


def dequantize_q6_k(raw: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize GGML ``Q6_K`` superblocks (256 elems, 210 bytes, trailing ``fp16`` ``d``)."""
    prefix, nb = _validate_raw_uint8_blocks(raw, QuantType.Q6_K)
    blocks = raw.reshape(*prefix, nb, 210)
    ql = blocks[..., :128].reshape(*prefix, nb, 2, 64)
    qh = blocks[..., 128:192].reshape(*prefix, nb, 2, 32)
    sc = blocks[..., 192:208].view(torch.int8).to(torch.float32).reshape(*prefix, nb, 16)
    d = _fp16_fields(blocks[..., 208:210])

    ql_0 = ql[..., :32]
    ql_1 = ql[..., 32:]
    q1 = ((ql_0 & 0x0F) | (((qh >> 0) & 3) << 4)).to(torch.int16) - 32
    q2 = ((ql_1 & 0x0F) | (((qh >> 2) & 3) << 4)).to(torch.int16) - 32
    q3 = ((ql_0 >> 4) | (((qh >> 4) & 3) << 4)).to(torch.int16) - 32
    q4 = ((ql_1 >> 4) | (((qh >> 6) & 3) << 4)).to(torch.int16) - 32
    q = torch.cat((q1, q2, q3, q4), dim=-1).reshape(*prefix, nb, 16, 16).to(torch.float32)
    return ((d * sc).unsqueeze(-1) * q).reshape(*prefix, nb * 256).to(dtype)


def dequantize_weight(w: QuantTensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize a ``QuantTensor`` using the matching GGML reference implementation."""
    qtype = w.quant_type
    if qtype == QuantType.Q4_0:
        return dequantize_q4_0(w.data, dtype=dtype)
    if qtype == QuantType.Q4_1:
        return dequantize_q4_1(w.data, dtype=dtype)
    if qtype == QuantType.Q5_0:
        return dequantize_q5_0(w.data, dtype=dtype)
    if qtype == QuantType.Q8_0:
        return dequantize_q8_0(w.data, dtype=dtype)
    if qtype == QuantType.Q6_K:
        return dequantize_q6_k(w.data, dtype=dtype)
    raise ValueError(f"Unsupported QuantType: {qtype!r}.")


@overload
def fold_q5_0_to_q8_0(raw_q5_0: np.ndarray) -> np.ndarray: ...


@overload
def fold_q5_0_to_q8_0(raw_q5_0: torch.Tensor) -> torch.Tensor: ...


def fold_q5_0_to_q8_0(raw_q5_0: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Bit-losslessly convert GGML ``Q5_0`` blocks into ``Q8_0`` blocks with identical ``fp16`` scale."""
    if isinstance(raw_q5_0, np.ndarray):
        if raw_q5_0.dtype != np.uint8 or raw_q5_0.ndim < 1:
            raise ValueError(
                f"Expected >= 1D uint8 numpy array for Q5_0, got ndim={raw_q5_0.ndim}, dtype={raw_q5_0.dtype}."
            )
        last_dim = int(raw_q5_0.shape[-1])
        if last_dim == 0 or last_dim % 22 != 0:
            raise ValueError(f"Last dim ({last_dim}) must be a positive multiple of 22 bytes for Q5_0.")
        prefix = raw_q5_0.shape[:-1]
        nb = last_dim // 22
        blocks = raw_q5_0.reshape(*prefix, nb, 22)

        qh_bytes = blocks[..., 2:6].astype(np.uint32)
        qh = qh_bytes[..., 0] | (qh_bytes[..., 1] << 8) | (qh_bytes[..., 2] << 16) | (qh_bytes[..., 3] << 24)
        shifts = np.arange(32, dtype=np.uint32)
        hi_bits = ((qh[..., None] >> shifts) & np.uint32(1)) << np.uint32(4)
        qs = blocks[..., 6:]
        lo4 = np.concatenate((qs & np.uint8(0x0F), qs >> np.uint8(4)), axis=-1).astype(np.uint32)
        q_i8 = ((lo4 | hi_bits).astype(np.int16) - 16).astype(np.int8)

        out_np = np.empty((*prefix, nb, 34), dtype=np.uint8)
        out_np[..., :2] = blocks[..., :2]
        out_np[..., 2:] = q_i8.view(np.uint8)
        return out_np.reshape(*prefix, nb * 34)

    if isinstance(raw_q5_0, torch.Tensor):
        prefix_t, nb = _validate_raw_uint8_blocks(raw_q5_0, QuantType.Q5_0)
        blocks_t = raw_q5_0.reshape(*prefix_t, nb, 22)
        qh_bytes_t = blocks_t[..., 2:6].to(torch.int64)
        qh_t = qh_bytes_t[..., 0] | (qh_bytes_t[..., 1] << 8) | (qh_bytes_t[..., 2] << 16) | (qh_bytes_t[..., 3] << 24)
        shifts_t = torch.arange(32, device=raw_q5_0.device, dtype=torch.int64)
        hi_bits_t = ((qh_t.unsqueeze(-1) >> shifts_t) & 1) << 4
        qs_t = blocks_t[..., 6:]
        lo4_t = torch.cat((qs_t & 0x0F, qs_t >> 4), dim=-1).to(torch.int64)
        q_i8_t = ((lo4_t | hi_bits_t) - 16).to(torch.int8)

        out_t = torch.empty((*prefix_t, nb, 34), dtype=torch.uint8, device=raw_q5_0.device)
        out_t[..., :2] = blocks_t[..., :2]
        out_t[..., 2:] = q_i8_t.view(torch.uint8)
        return out_t.reshape(*prefix_t, nb * 34)

    raise TypeError(f"Expected numpy.ndarray or torch.Tensor, got {type(raw_q5_0).__name__}.")


def dequantize_q4_0_rows(
    table: np.ndarray | torch.Tensor,
    row_ids: np.ndarray | torch.Tensor | Sequence[int] | None = None,
    *,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Fast vectorized CPU row-gather + ``Q4_0`` dequantization for ``token_embd`` and ``PLE table`` slices."""
    if isinstance(table, np.ndarray):
        if table.dtype != np.uint8:
            raise ValueError(f"Expected uint8 numpy table, got {table.dtype}.")
        if row_ids is None:
            raw_t = torch.from_numpy(np.ascontiguousarray(table, dtype=np.uint8))
            return dequantize_q4_0(raw_t, dtype=dtype)
        if table.ndim != 2:
            raise ValueError(f"Indexed table lookup requires 2D table, got {table.ndim}D.")
        idx_np = row_ids.cpu().numpy() if isinstance(row_ids, torch.Tensor) else np.asarray(row_ids, dtype=np.int64)
        idx_shape = idx_np.shape
        gathered = np.ascontiguousarray(table[idx_np.reshape(-1)], dtype=np.uint8)
        deq = dequantize_q4_0(torch.from_numpy(gathered), dtype=dtype)
        return deq.reshape(*idx_shape, int(deq.shape[-1]))

    if isinstance(table, torch.Tensor):
        if table.device.type != "cpu" or table.dtype != torch.uint8:
            raise ValueError(f"Expected CPU torch.uint8 table, got device={table.device}, dtype={table.dtype}.")
        if row_ids is None:
            return dequantize_q4_0(table, dtype=dtype)
        if table.ndim != 2:
            raise ValueError(f"Indexed table lookup requires 2D table, got {table.ndim}D.")
        if isinstance(row_ids, torch.Tensor):
            idx_t = row_ids.to(device="cpu", dtype=torch.long)
        elif isinstance(row_ids, np.ndarray):
            idx_t = torch.from_numpy(np.ascontiguousarray(row_ids, dtype=np.int64))
        else:
            idx_t = torch.tensor(list(row_ids), dtype=torch.long, device="cpu")
        idx_shape_t = tuple(int(d) for d in idx_t.shape)
        gathered_t = torch.index_select(table, 0, idx_t.reshape(-1))
        deq_t = dequantize_q4_0(gathered_t, dtype=dtype)
        return deq_t.reshape(*idx_shape_t, int(deq_t.shape[-1]))

    raise TypeError(f"Expected numpy.ndarray or torch.Tensor, got {type(table).__name__}.")


def ref_quant_linear(
    x: torch.Tensor,
    w: QuantTensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Readable PyTorch dequant reference for ``x @ W^T`` with ``FP32`` accumulation."""
    if x.shape[-1] != w.in_features:
        raise ValueError(f"Expected x.shape[-1] == {w.in_features}, got {x.shape[-1]}.")
    target_dtype = x.dtype if out_dtype is None else out_dtype
    lead_shape = tuple(int(d) for d in x.shape[:-1])
    x_2d = x.reshape(-1, w.in_features).to(torch.float32)

    if w.out_features * w.in_features <= _REF_CHUNK_ELEMS:
        w_f32 = dequantize_weight(w, dtype=torch.float32)
        out_f32 = F.linear(x_2d, w_f32)
    else:
        chunks = [
            F.linear(
                x_2d,
                dequantize_weight(
                    QuantTensor(
                        data=w.data[start : min(start + _REF_CHUNK_ROWS, w.out_features)],
                        quant_type=w.quant_type,
                        out_features=min(start + _REF_CHUNK_ROWS, w.out_features) - start,
                        in_features=w.in_features,
                    ),
                    dtype=torch.float32,
                ),
            )
            for start in range(0, w.out_features, _REF_CHUNK_ROWS)
        ]
        out_f32 = torch.cat(chunks, dim=-1)

    return out_f32.to(target_dtype).reshape(*lead_shape, w.out_features)


def ref_moe(
    x: torch.Tensor,
    experts: Sequence[tuple[QuantTensor, QuantTensor, QuantTensor]],
    expert_ids: torch.Tensor,
    route_weights: torch.Tensor,
) -> torch.Tensor:
    """FP32 PyTorch reference for the routed sum. IDs index logical (gate, up, down) triplets."""
    if expert_ids.shape != route_weights.shape or expert_ids.shape[:-1] != x.shape[:-1]:
        raise ValueError("Expected one expert ID and route weight per token and route.")
    if expert_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected integer expert IDs.")
    if ((expert_ids < 0) | (expert_ids >= len(experts))).any():
        raise ValueError("Expert ID out of range.")
    tokens = x.reshape(-1, x.shape[-1])
    ids = expert_ids.reshape(tokens.size(0), expert_ids.shape[-1])
    weights = route_weights.reshape_as(ids).float()
    out = torch.zeros_like(tokens, dtype=torch.float64)
    for expert_id, (gate, up, down) in enumerate(experts):
        rows, routes = torch.where(ids == expert_id)
        if rows.numel():
            batch = tokens[rows]
            g = ref_quant_linear(batch, gate, out_dtype=torch.float32)
            u = ref_quant_linear(batch, up, out_dtype=torch.float32)
            y = ref_quant_linear(F.silu(g) * u, down, out_dtype=torch.float32)
            out.index_add_(0, rows, (weights[rows, routes, None] * y).double())
    return out.float().reshape_as(x)
