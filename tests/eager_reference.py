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
from qwen4_ssd.kernels import triton_moe_decode, triton_quant_linear
from qwen4_ssd.model import GatedDeltaNet, MoEBlock, MoEExperts, PLETable, QuantLinear, Qwen4Model
from qwen4_ssd.quant import ExpertSlotLayout, QuantTensor, QuantType, dequantize_q4_0
from qwen4_ssd.residency import ResidencyManager

if TYPE_CHECKING:
    import pytest

_REF_CHUNK_ELEMS = 32_000_000
_REF_CHUNK_ROWS = 16_384


def _fp16_fields(raw: torch.Tensor) -> torch.Tensor:
    # A single block can have contiguous scale bytes at an odd storage offset.
    return raw.clone(memory_format=torch.contiguous_format).view(torch.float16).float()


def dequantize_q4_1(raw: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize GGML ``Q4_1`` blocks (split half-block nibbles + fp16 min) in ``FP32``."""
    blocks = raw.reshape(*raw.shape[:-1], -1, 20)
    dm = _fp16_fields(blocks[..., :4])
    qs = blocks[..., 4:]
    q = torch.cat(((qs & 0x0F).to(torch.float32), (qs >> 4).to(torch.float32)), dim=-1)
    return (q * dm[..., 0:1] + dm[..., 1:2]).reshape(*raw.shape[:-1], -1).to(dtype)


def dequantize_q5_0(raw: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize GGML ``Q5_0`` blocks (4-bit nibbles + 5th bit from ``qh``) in ``FP32``."""
    blocks = raw.reshape(*raw.shape[:-1], -1, 22)
    d = _fp16_fields(blocks[..., :2])
    qh_bytes = blocks[..., 2:6].to(torch.int64)
    qh = qh_bytes[..., 0] | (qh_bytes[..., 1] << 8) | (qh_bytes[..., 2] << 16) | (qh_bytes[..., 3] << 24)
    shifts = torch.arange(32, device=raw.device, dtype=torch.int64)
    hi_bits = ((qh.unsqueeze(-1) >> shifts) & 1) << 4
    qs = blocks[..., 6:]
    lo4 = torch.cat((qs & 0x0F, qs >> 4), dim=-1).to(torch.int64)
    q = ((lo4 | hi_bits) - 16).to(torch.float32)
    return (q * d).reshape(*raw.shape[:-1], -1).to(dtype)


def dequantize_q8_0(raw: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize GGML ``Q8_0`` blocks (``fp16`` scale + 32 ``int8`` quants) in ``FP32``."""
    blocks = raw.reshape(*raw.shape[:-1], -1, 34)
    d = _fp16_fields(blocks[..., :2])
    qs = blocks[..., 2:].view(torch.int8).to(torch.float32)
    return (qs * d).reshape(*raw.shape[:-1], -1).to(dtype)


def dequantize_q6_k(raw: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize GGML ``Q6_K`` superblocks (256 elems, 210 bytes, trailing ``fp16`` ``d``)."""
    blocks = raw.reshape(*raw.shape[:-1], -1, 210)
    prefix, nb = raw.shape[:-1], blocks.shape[-2]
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


_DEQUANTIZERS = {
    QuantType.Q4_0: dequantize_q4_0,
    QuantType.Q4_1: dequantize_q4_1,
    QuantType.Q5_0: dequantize_q5_0,
    QuantType.Q8_0: dequantize_q8_0,
    QuantType.Q6_K: dequantize_q6_k,
}


def dequantize_weight(w: QuantTensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Dequantize a ``QuantTensor`` using the matching GGML reference implementation."""
    return _DEQUANTIZERS[w.quant_type](w.data, dtype=dtype)


def pack_expert_slot(
    layout: ExpertSlotLayout,
    gate_raw: torch.Tensor,
    up_raw: torch.Tensor,
    down_raw: torch.Tensor,
    *,
    head_offset: int = 0,
    dst: torch.Tensor,
) -> torch.Tensor:
    """Fill an Expert slot as an ``O_DIRECT`` read would: each matrix ``head_offset`` bytes into its region."""
    dst.zero_()
    for region, raw in ((layout.gate_offset, gate_raw), (layout.up_offset, up_raw), (layout.down_offset, down_raw)):
        dst[region + head_offset : region + head_offset + raw.numel()].copy_(raw.reshape(-1))
    return dst


def slot_matrices(
    layout: ExpertSlotLayout, slot: torch.Tensor, head_offset: int, down_quant_type: QuantType
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """The raw gate, up and down bytes in ``slot``, for a layer with the given head offset."""
    gate, up, down = (
        slot[region + head_offset : region + head_offset + nbytes]
        for region, nbytes in (
            (layout.gate_offset, layout.gate_bytes),
            (layout.up_offset, layout.gate_bytes),
            (layout.down_offset, layout.down_bytes(down_quant_type)),
        )
    )
    return gate, up, down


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
    gate_raw, up_raw, down_raw = slot_matrices(layout, slot, head_offset, down_quant_type)
    gate_qt = QuantTensor(gate_raw.view(i, layout.gate_row_bytes), QuantType.Q4_0, i, h)
    up_qt = QuantTensor(up_raw.view(i, layout.gate_row_bytes), QuantType.Q4_0, i, h)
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
        slot = mgr.vram_bank[slot_id]
        y = _swiglu(x_1d, *_slot_weights(mgr, slot, down_quant_type, head_offset))
        out.add_((y * weight).double())
    return out.to(out_dtype)


def _compute_prefill_batches(
    mgr: ResidencyManager,
    x: torch.Tensor,
    pool: torch.Tensor,
    slots: Sequence[int],
    counts: Sequence[int],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    down_quant_type: QuantType,
    *,
    top_k: int,
    head_offset: int,
    out: torch.Tensor,
) -> None:
    start = 0
    for slot, count in zip(slots, counts, strict=True):
        routes = slice(start, start + count)
        start += count
        rows = (route_ids[routes] // top_k).long()
        y = _swiglu(x.index_select(0, rows), *_slot_weights(mgr, pool[slot], down_quant_type, head_offset))
        out.index_add_(0, rows, (y * route_weights[routes].float()[:, None]).double())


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


def experts_forward(
    self: MoEExperts, hidden_states: torch.Tensor, top_k_index: torch.Tensor, top_k_weights: torch.Tensor
) -> torch.Tensor:
    """The uncached reference for a layer's Routed experts: dense weights, or one read per expert from the GGUF.

    A loaded model's experts run through the Triton kernels, or the PyTorch reference on CPU or after ``eager``.
    """
    use_reference = getattr(self, "_eager_linear", False) or not hidden_states.is_cuda
    linear = ref_quant_linear if use_reference else triton_quant_linear
    out = torch.zeros_like(hidden_states, dtype=torch.float64)
    for expert_idx in top_k_index.unique().tolist():
        token_idx, slot_idx = torch.where(top_k_index == expert_idx)
        x_e = hidden_states[token_idx]
        weights = top_k_weights[token_idx, slot_idx, None]
        if self.source is None:
            assert self.gate_proj is not None and self.up_proj is not None and self.down_proj is not None
            h = F.silu(F.linear(x_e, self.gate_proj[expert_idx])) * F.linear(x_e, self.up_proj[expert_idx])
            weighted = F.linear(h, self.down_proj[expert_idx]) * weights
        else:
            gate, up, down = _read_expert(self, expert_idx, hidden_states.device)
            g = linear(x_e, gate, out_dtype=torch.float32)
            u = linear(x_e, up, out_dtype=torch.float32)
            weighted = linear(F.silu(g) * u, down, out_dtype=torch.float32) * weights.float()
        out.index_add_(0, token_idx, weighted.double())
    return out.to(hidden_states.dtype)


def _read_expert(
    experts: MoEExperts, expert_idx: int, device: torch.device
) -> tuple[QuantTensor, QuantTensor, QuantTensor]:
    assert experts.source is not None
    reader, offsets, stats_callback = experts.source
    loc = offsets[expert_idx]
    h, i = experts.hidden_size, experts.intermediate_size
    parts = (
        (loc.gate_offset, loc.gate_bytes, loc.gate_quant_type, i, h),
        (loc.up_offset, loc.up_bytes, loc.up_quant_type, i, h),
        (loc.down_offset, loc.down_bytes, loc.down_quant_type, h, i),
    )
    buffers = [np.empty(nbytes, dtype=np.uint8) for _, nbytes, *_ in parts]
    t0 = time.perf_counter()
    reader.read_batch([(offset, nbytes, buf) for (offset, nbytes, *_), buf in zip(parts, buffers, strict=True)])
    if stats_callback is not None:
        stats_callback(sum(buf.size for buf in buffers), time.perf_counter() - t0)
    gate, up, down = (
        QuantTensor.from_raw(buf, qtype, rows, cols, device=device)
        for (_, _, qtype, rows, cols), buf in zip(parts, buffers, strict=True)
    )
    return gate, up, down


def give_ple_table(table: PLETable, weight: torch.Tensor | np.ndarray) -> None:
    """Serve ``table``'s rows from memory instead of a GGUF. A numpy array holds raw ``BF16`` bytes."""
    if isinstance(weight, np.ndarray):
        weight = torch.from_numpy(np.array(weight).view(np.uint16)).view(torch.bfloat16)

    def gather_rows(row_ids: np.ndarray) -> torch.Tensor:
        n_tokens = 1 if row_ids.ndim == 1 else int(row_ids.shape[0])
        rows = weight[torch.from_numpy(np.ascontiguousarray(row_ids.reshape(-1), dtype=np.int64))]
        return rows.reshape(n_tokens, table.embed_dim)

    table.weight = weight  # type: ignore[attr-defined]
    table.gather_rows = gather_rows  # type: ignore[method-assign]


def set_ple_table(model: Qwen4Model, weight: torch.Tensor | np.ndarray, layer_idx: int | None = None) -> None:
    """Give a model built without a GGUF its PLE table."""
    give_ple_table(model.ple_tables[next(iter(model.ple_tables)) if layer_idx is None else layer_idx], weight)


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
            module._eager_linear = True  # type: ignore[assignment]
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
    if monkeypatch is None:
        MoEExperts.forward = experts_forward  # type: ignore[method-assign]
    else:
        monkeypatch.setattr(MoEExperts, "forward", experts_forward, raising=False)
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
    kernel_batches = ResidencyManager._compute_prefill_batches

    def forward(self: QuantLinear, x: torch.Tensor) -> torch.Tensor:
        return quant_forward(self, x) if x.is_cuda else ref_quant_linear(x, self.weight, out_dtype=x.dtype)

    def scan(q: torch.Tensor, *rest: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return kernel_scan(q, *rest) if q.is_cuda else _scan(q, *rest)

    def batches(self: ResidencyManager, *args: Any, **kwargs: Any) -> None:
        (kernel_batches if self._is_cuda else _compute_prefill_batches)(self, *args, **kwargs)

    monkeypatch.setattr(QuantLinear, "forward", forward)
    monkeypatch.setattr(GatedDeltaNet, "_scan", staticmethod(scan))
    monkeypatch.setattr(ResidencyManager, "_compute_prefill_batches", batches)
    install_decode_oracle(monkeypatch)
