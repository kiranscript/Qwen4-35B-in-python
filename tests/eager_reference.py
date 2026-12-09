"""The eager PyTorch reference: the oracle for the Tier 1 and Tier 3 Parity gates (ADR-0008).

The package only ships the Triton kernels. This module re-implements every kernel-backed step in plain PyTorch
(CPU-style dequantization, a Python DeltaNet scan, per-expert SwiGLU) and swaps it into a loaded model or a
``ResidencyManager`` with :func:`eager`. ``eager(model)`` also makes the residency manager the model's engine
creates later eager, so tests only need to call it once, right after ``load_gguf``.
"""

from __future__ import annotations

from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

import torch
import torch.nn.functional as F

from qwen4_ssd.model import GatedDeltaNet, MoEBlock, MoEExperts, QuantLinear
from qwen4_ssd.quant import QuantTensor, QuantType, dequantize_weight
from qwen4_ssd.residency import ResidencyManager

if TYPE_CHECKING:
    import pytest

_REF_CHUNK_ELEMS = 32_000_000
_REF_CHUNK_ROWS = 16_384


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


def _scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    recurrent_state: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Gated delta rule, one token at a time. Returns ``(core_out, new_recurrent_state)``."""
    recurrent = recurrent_state
    core_out = torch.empty_like(v)
    for t in range(q.shape[0]):
        q_t, k_t, v_t = q[t], k[t], v[t]
        recurrent = recurrent * g[t].exp().unsqueeze(-1).unsqueeze(-1)
        kv_mem = (recurrent * k_t.unsqueeze(-1)).sum(dim=-2)
        delta = (v_t - kv_mem) * beta[t].unsqueeze(-1)
        recurrent = recurrent + k_t.unsqueeze(-1) * delta.unsqueeze(-2)
        core_out[t] = (recurrent * q_t.unsqueeze(-1)).sum(dim=-2)
    return core_out, recurrent


def _slot_weights(
    mgr: ResidencyManager, slot: torch.Tensor, down_quant_type: QuantType
) -> tuple[QuantTensor, QuantTensor, QuantTensor]:
    layout = mgr.layout
    h, i = layout.hidden_size, layout.intermediate_size
    down_row = layout.down_row_bytes(down_quant_type)
    down_bytes = layout.down_bytes(down_quant_type)
    gate_qt = QuantTensor(
        slot[layout.gate_offset : layout.up_offset].view(i, layout.gate_row_bytes), QuantType.Q4_0, i, h
    )
    up_qt = QuantTensor(slot[layout.up_offset : layout.down_offset].view(i, layout.up_row_bytes), QuantType.Q4_0, i, h)
    down_qt = QuantTensor(
        slot[layout.down_offset : layout.down_offset + down_bytes].view(h, down_row), down_quant_type, h, i
    )
    return gate_qt, up_qt, down_qt


def _swiglu(x: torch.Tensor, gate: QuantTensor, up: QuantTensor, down: QuantTensor) -> torch.Tensor:
    g = ref_quant_linear(x, gate, out_dtype=torch.float32)
    u = ref_quant_linear(x, up, out_dtype=torch.float32)
    return ref_quant_linear(F.silu(g) * u, down, out_dtype=torch.float32)


def _compute_slots(
    mgr: ResidencyManager,
    x_1d: torch.Tensor,
    slots: list[int],
    weights: list[float],
    down_quant_type: QuantType,
    *,
    out_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    out = torch.zeros_like(x_1d, dtype=torch.float64)
    for slot_id, weight in zip(slots, weights, strict=True):
        slot = mgr.vram_bank[slot_id] if slot_id < mgr.vram_slots else mgr.staging[slot_id - mgr.vram_slots]
        y = _swiglu(x_1d, *_slot_weights(mgr, slot, down_quant_type))
        out.add_((y * weight).double())
    return out.to(out_dtype)


def _compute_prefill_batches(
    mgr: ResidencyManager,
    x: torch.Tensor,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    down_quant_type: QuantType,
    *,
    out_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    out = torch.zeros_like(x, dtype=torch.float64)
    for slot, rows, weights in batches:
        if not rows.numel():
            continue
        y = _swiglu(x.index_select(0, rows), *_slot_weights(mgr, slot, down_quant_type))
        out.index_add_(0, rows, (y * weights.float()[:, None]).double())
    return out.to(out_dtype)


def _eager_residency(mgr: ResidencyManager) -> None:
    mgr._compute_slots = partial(_compute_slots, mgr)  # type: ignore[method-assign]
    mgr._compute_prefill_batches = partial(_compute_prefill_batches, mgr)  # type: ignore[method-assign]


def _eager_quant_linear(linear: QuantLinear) -> None:
    def forward(x: torch.Tensor) -> torch.Tensor:
        return ref_quant_linear(x, linear.weight, out_dtype=x.dtype)

    linear.forward = forward  # type: ignore[method-assign]


def _eager_moe_block(block: MoEBlock) -> None:
    original: Any = block.forward

    def forward(
        hidden_states: torch.Tensor, *, residency: ResidencyManager | None = None, layer_idx: int | None = None
    ) -> torch.Tensor:
        if residency is not None:
            _eager_residency(residency)
        return original(hidden_states, residency=residency, layer_idx=layer_idx)

    block.forward = forward  # type: ignore[method-assign]


def eager[T: (torch.nn.Module, ResidencyManager)](target: T) -> T:
    """Swap the eager PyTorch reference into a loaded model, or into a bare ``ResidencyManager``.

    For a model this covers every kernel-backed step: quantized linears, the DeltaNet scan, streamed experts, and the
    residency manager its engine creates later (patched on first use).
    """
    if isinstance(target, ResidencyManager):
        _eager_residency(target)
        return target
    for module in target.modules():
        if isinstance(module, QuantLinear):
            _eager_quant_linear(module)
        elif isinstance(module, GatedDeltaNet):
            module._scan = _scan  # type: ignore[method-assign]
        elif isinstance(module, MoEExperts):
            module._linear = ref_quant_linear  # type: ignore[method-assign]
        elif isinstance(module, MoEBlock):
            _eager_moe_block(module)
    return target


def use_oracle_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let CPU tests run: the package only has CUDA kernels, so on CPU tensors the oracle stands in for them."""
    quant_forward = QuantLinear.forward
    kernel_scan = GatedDeltaNet._scan
    kernel_linear = MoEExperts._linear
    kernel_slots = ResidencyManager._compute_slots
    kernel_batches = ResidencyManager._compute_prefill_batches

    def forward(self: QuantLinear, x: torch.Tensor) -> torch.Tensor:
        return quant_forward(self, x) if x.is_cuda else ref_quant_linear(x, self.weight, out_dtype=x.dtype)

    def scan(q: torch.Tensor, *rest: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return kernel_scan(q, *rest) if q.is_cuda else _scan(q, *rest)

    def linear(x: torch.Tensor, w: QuantTensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        return kernel_linear(x, w, out_dtype=out_dtype) if x.is_cuda else ref_quant_linear(x, w, out_dtype=out_dtype)

    def slots(self: ResidencyManager, *args: Any, **kwargs: Any) -> torch.Tensor:
        return kernel_slots(self, *args, **kwargs) if self._is_cuda else _compute_slots(self, *args, **kwargs)

    def batches(self: ResidencyManager, *args: Any, **kwargs: Any) -> torch.Tensor:
        return (
            kernel_batches(self, *args, **kwargs) if self._is_cuda else _compute_prefill_batches(self, *args, **kwargs)
        )

    monkeypatch.setattr(QuantLinear, "forward", forward)
    monkeypatch.setattr(GatedDeltaNet, "_scan", staticmethod(scan))
    monkeypatch.setattr(MoEExperts, "_linear", staticmethod(linear))
    monkeypatch.setattr(ResidencyManager, "_compute_slots", slots)
    monkeypatch.setattr(ResidencyManager, "_compute_prefill_batches", batches)
