"""The eager PyTorch reference: the oracle for the Tier 1 and Tier 3 Parity gates (ADR-0008).

The package only ships the Triton kernels and decodes through recorded CUDA graphs. This module re-implements every
kernel-backed step in plain PyTorch (CPU-style dequantization, a Python DeltaNet scan, per-expert SwiGLU) and swaps it
into a loaded model or a ``ResidencyManager`` with :func:`eager`. ``eager(model)`` also makes the residency manager
the model's engine creates later eager, and makes that engine decode eagerly, one token through the same code that
processes prompts, so tests only need to call it once, right after ``load_gguf``.

Decoding eagerly is also what stands in for ``Engine.decode_step`` wherever there is nothing to record: on CPU, or on a
model with no residency manager.
"""

from __future__ import annotations

import time
from collections.abc import Sequence
from functools import partial
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F

from qwen4_ssd.engine import Engine
from qwen4_ssd.kernels import triton_moe_decode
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
    mgr: ResidencyManager, slot: torch.Tensor, down_quant_type: QuantType, head_offset: int
) -> tuple[QuantTensor, QuantTensor, QuantTensor]:
    layout = mgr.layout
    h, i = layout.hidden_size, layout.intermediate_size
    gate_raw, up_raw, down_raw = layout.matrices(slot, head_offset, down_quant_type)
    gate_qt = QuantTensor(gate_raw.view(i, layout.gate_row_bytes), QuantType.Q4_0, i, h)
    up_qt = QuantTensor(up_raw.view(i, layout.up_row_bytes), QuantType.Q4_0, i, h)
    down_qt = QuantTensor(down_raw.view(h, layout.down_row_bytes(down_quant_type)), down_quant_type, h, i)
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
    head_offset: int,
    *,
    out_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    out = torch.zeros_like(x_1d, dtype=torch.float64)
    for slot_id, weight in zip(slots, weights, strict=True):
        slot = mgr.vram_bank[slot_id] if slot_id < mgr.vram_slots else mgr.staging[slot_id - mgr.vram_slots]
        y = _swiglu(x_1d, *_slot_weights(mgr, slot, down_quant_type, head_offset))
        out.add_((y * weight).double())
    return out.to(out_dtype)


def _compute_prefill_batches(
    mgr: ResidencyManager,
    x: torch.Tensor,
    batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
    down_quant_type: QuantType,
    *,
    head_offset: int,
    out_dtype: torch.dtype = torch.float64,
) -> torch.Tensor:
    out = torch.zeros_like(x, dtype=torch.float64)
    for slot, rows, weights in batches:
        if not rows.numel():
            continue
        y = _swiglu(x.index_select(0, rows), *_slot_weights(mgr, slot, down_quant_type, head_offset))
        out.index_add_(0, rows, (y * weights.float()[:, None]).double())
    return out.to(out_dtype)


def _eager_residency(mgr: ResidencyManager) -> None:
    mgr._eager_reference = True  # type: ignore[attr-defined]
    mgr._compute_prefill_batches = partial(_compute_prefill_batches, mgr)  # type: ignore[method-assign]


def execute_decode(
    mgr: ResidencyManager,
    layer_idx: int,
    hidden_states: torch.Tensor,
    top_k_index: torch.Tensor,
    top_k_weights: torch.Tensor,
    down_quant_type: QuantType,
) -> torch.Tensor:
    """One token's routed experts for one layer, run the way a decode graph does, but eagerly.

    Slots come from ``resolve_decode``, the sum is computed at once (the Triton kernel, or the oracle on CPU or for an
    ``eager`` manager), and ``admit_decode`` applies the cache admissions. Returns shape ``(1, hidden_size)``.
    """
    x_1d = hidden_states[0]
    slots = mgr.resolve_decode(layer_idx, [int(e) for e in top_k_index[0].tolist()])
    weights = [float(w) for w in top_k_weights[0].tolist()]
    if mgr._is_cuda and not getattr(mgr, "_eager_reference", False):
        out = triton_moe_decode(
            x_1d,
            mgr.vram_bank,
            mgr.staging,
            torch.tensor(slots, dtype=torch.int32, device=mgr.device),
            torch.tensor(weights, dtype=torch.float32, device=mgr.device),
            mgr.layout,
            down_quant_type,
            head_offset=mgr.head_offsets[layer_idx],
            out_dtype=torch.float64,
        )
    else:
        out = _compute_slots(mgr, x_1d, slots, weights, down_quant_type, mgr.head_offsets[layer_idx])
    mgr.admit_decode()
    return out.to(hidden_states.dtype).unsqueeze(0)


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
    install_decode_oracle()
    target._eager_reference = True  # type: ignore[assignment]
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


def eager_decode_step(engine: Engine, token_id: int | torch.Tensor) -> torch.Tensor:
    """``Engine.decode_step`` without recorded graphs: one token through the code that processes prompts."""
    tok = engine._validate_single_token(token_id)
    state, config = engine.state, engine.config
    if state.seq_len + 1 > state.max_seq_len:
        raise ValueError(f"Decode at seq_len={state.seq_len} exceeds max_seq_len={state.max_seq_len}.")
    t0 = time.perf_counter()
    ple_embeddings: dict[int, torch.Tensor] | None = None
    next_history: np.ndarray | None = None
    if config.has_ple:
        assert state.ple_token_history is not None
        prev_history = state.ple_token_history.numpy()
        ple_embeddings = {
            layer_idx: table.lookup_decode(tok, prev_history).to(device=engine.device, dtype=engine.dtype)
            for layer_idx, table in engine.model.ple_tables.items()
        }
        ctx_len = config.ple_context_len
        if ctx_len > 1:
            next_history = np.concatenate((prev_history[1:], [tok])).astype(np.int64)
        elif ctx_len == 1:
            next_history = np.array([tok], dtype=np.int64)
        else:
            next_history = prev_history

    ids = torch.tensor([tok], dtype=torch.long, device=engine.device)
    with torch.inference_mode():
        logits = engine.model(ids, state, ple_embeddings=ple_embeddings, residency=engine.residency)[0]
    if next_history is not None and state.ple_token_history is not None:
        state.ple_token_history.copy_(torch.from_numpy(np.ascontiguousarray(next_history)))
    engine._stats.decode_seconds += time.perf_counter() - t0
    engine._stats.decode_tokens += 1
    return logits


def install_decode_oracle(monkeypatch: pytest.MonkeyPatch | None = None) -> None:
    """Make ``Engine.decode_step`` decode eagerly wherever it cannot replay graphs or was asked not to.

    Graphs run on a CUDA device with a residency manager, for a model not marked by :func:`eager`. Anything else
    decodes through :func:`eager_decode_step`.
    """
    graph_decode_step = Engine.decode_step
    if getattr(graph_decode_step, "is_decode_oracle", False):
        return

    def decode_step(self: Engine, token_id: int | torch.Tensor) -> torch.Tensor:
        replays_graphs = self.device.type == "cuda" and self.residency is not None
        if replays_graphs and not getattr(self.model, "_eager_reference", False):
            return graph_decode_step(self, token_id)
        return eager_decode_step(self, token_id)

    decode_step.is_decode_oracle = True  # type: ignore[attr-defined]
    decode_step.graph_decode_step = graph_decode_step  # type: ignore[attr-defined]
    if monkeypatch is None:
        Engine.decode_step = decode_step  # type: ignore[method-assign]
    else:
        monkeypatch.setattr(Engine, "decode_step", decode_step)


def use_oracle_on_cpu(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let CPU tests run: the package only has CUDA kernels, so on CPU tensors the oracle stands in for them."""
    quant_forward = QuantLinear.forward
    kernel_scan = GatedDeltaNet._scan
    kernel_linear = MoEExperts._linear
    kernel_batches = ResidencyManager._compute_prefill_batches

    def forward(self: QuantLinear, x: torch.Tensor) -> torch.Tensor:
        return quant_forward(self, x) if x.is_cuda else ref_quant_linear(x, self.weight, out_dtype=x.dtype)

    def scan(q: torch.Tensor, *rest: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return kernel_scan(q, *rest) if q.is_cuda else _scan(q, *rest)

    def linear(x: torch.Tensor, w: QuantTensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        return kernel_linear(x, w, out_dtype=out_dtype) if x.is_cuda else ref_quant_linear(x, w, out_dtype=out_dtype)

    def batches(self: ResidencyManager, *args: Any, **kwargs: Any) -> torch.Tensor:
        return (
            kernel_batches(self, *args, **kwargs) if self._is_cuda else _compute_prefill_batches(self, *args, **kwargs)
        )

    monkeypatch.setattr(QuantLinear, "forward", forward)
    monkeypatch.setattr(GatedDeltaNet, "_scan", staticmethod(scan))
    monkeypatch.setattr(MoEExperts, "_linear", staticmethod(linear))
    monkeypatch.setattr(ResidencyManager, "_compute_prefill_batches", batches)
    install_decode_oracle(monkeypatch)
