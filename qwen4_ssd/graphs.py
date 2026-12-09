"""Decoding through recorded CUDA graphs: one per decoder layer, plus a last one for the mixer and LM head (ADR-0008).

Replaying a graph launches a layer's whole kernel sequence at once, instead of Python launching about 5,800 operations
per token. A graph reads fixed buffers and cannot branch on Python values, so everything that changes per token lives in
those buffers and is filled before replay: the position, the embedding, the PLE rows, and the Expert slot IDs.

Graph ``L`` runs the routed experts of layer ``L - 1`` (from the slots chosen after graph ``L - 1``), then PLE,
attention and the router of layer ``L``. After each replay the host waits once, reads the router's choice, and picks
**Expert slots** for the next graph, which is where the cache and the SSD come in.
"""

from __future__ import annotations

from typing import cast

import torch

from .kernels import triton_moe_decode
from .model import DecoderLayer, Qwen4Model
from .residency import ResidencyManager
from .state import DeltaNetState, Qwen4State, SparseAttentionState


class DecodeGraphs:
    """The recorded graphs for one model, one state and one residency manager, and the buffers they share."""

    def __init__(self, model: Qwen4Model, state: Qwen4State, residency: ResidencyManager) -> None:
        cfg = model.config
        device = model.device
        self.model, self.state, self.residency = model, state, residency
        self.layers = [cast(DecoderLayer, layer) for layer in model.layers]
        self.num_layers = cfg.num_hidden_layers
        self.dtype = model.dtype
        self.lookahead = residency.prefetch
        self.down_quant_types = [residency.expert_offsets[(i, 0)].down_quant_type for i in range(self.num_layers)]
        self.head_offsets = [residency.head_offsets[i] for i in range(self.num_layers)]

        routes = cfg.num_experts_per_tok

        def zeros(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, device=device)

        def pinned(*shape: int, dtype: torch.dtype) -> torch.Tensor:
            return torch.zeros(shape, dtype=dtype, pin_memory=True)

        # Carried from one graph to the next.
        self.hidden = zeros(1, cfg.hc_count * cfg.hidden_size, dtype=self.dtype)
        self.mid = zeros(1, cfg.hc_count * cfg.hidden_size, dtype=self.dtype)
        self.mlp_in = zeros(1, cfg.hidden_size, dtype=self.dtype)
        self.inject = zeros(1, cfg.hc_count, dtype=torch.float32)
        self.weights = zeros(routes, dtype=torch.float32)
        self.slots = zeros(routes, dtype=torch.int32)
        self.logits = zeros(cfg.vocab_size, dtype=self.dtype)
        self.ple = {i: zeros(1, int(cfg.ple_embed_dim or 0), dtype=self.dtype) for i in model.ple_tables}
        # Host side: the router's choices come out, the chosen slots go in.
        self.expert_ids = pinned(self.num_layers, routes, dtype=torch.int64)
        self.predicted_ids = pinned(self.num_layers, routes, dtype=torch.int64)
        self.slot_ids = pinned(self.num_layers, routes, dtype=torch.int32)
        self._slot_rows = self.slot_ids.numpy()
        self._layer_done = torch.cuda.Event()

        self.graphs = self._record()

    def _expert_sum(self, layer_idx: int) -> torch.Tensor:
        """Finish layer ``layer_idx``: its routed experts from the chosen slots, the shared expert, the residual."""
        layer = self.layers[layer_idx]
        self.slots.copy_(self.slot_ids[layer_idx], non_blocking=True)
        res = self.residency
        routed = triton_moe_decode(
            self.mlp_in[0],
            res.vram_bank,
            res.vram_bank[:0],  # decoding runs every expert, Spare slots included, from the bank
            self.slots,
            self.weights,
            res.layout,
            self.down_quant_types[layer_idx],
            head_offset=self.head_offsets[layer_idx],
            out_dtype=torch.float64,
        )
        mlp_out = layer.mlp.add_shared_expert(self.mlp_in, routed.to(self.dtype).unsqueeze(0))
        return layer.mlp_hyper_connection.combine(self.mid, mlp_out, self.inject)

    def _layer(self, layer_idx: int, state: DeltaNetState | SparseAttentionState, position: torch.Tensor) -> None:
        layer = self.layers[layer_idx]
        hidden = self._expert_sum(layer_idx - 1) if layer_idx else self.hidden
        cos, sin = self.model.rotary_emb(position, dtype=self.dtype)
        hidden, mlp_in, inject = layer.before_experts(
            hidden,
            state,
            lambda attention, x: attention.decode(x, cos, sin, cast(SparseAttentionState, state), position),
            self.ple.get(layer_idx),
        )
        weights, ids = layer.mlp.route(mlp_in)
        self.mid.copy_(hidden)
        self.mlp_in.copy_(mlp_in)
        self.inject.copy_(inject)
        self.weights.copy_(weights[0])
        self.expert_ids[layer_idx].copy_(ids[0], non_blocking=True)
        if self.lookahead and layer_idx + 1 < self.num_layers:
            following = self.layers[layer_idx + 1]
            guess = following.mlp.route(following.mlp_hyper_connection(hidden)[0])[1]
            self.predicted_ids[layer_idx].copy_(guess[0], non_blocking=True)

    def _last(self) -> None:
        reduced = self.model.hyper_connection_mixer(self._expert_sum(self.num_layers - 1))
        self.logits.copy_(self.model.lm_head(reduced[-1:])[0])

    def _scratch_state(self, real: DeltaNetState | SparseAttentionState) -> DeltaNetState | SparseAttentionState:
        """State of the same kind as ``real``, with room for one group of positions."""
        if isinstance(real, DeltaNetState):
            return DeltaNetState(
                torch.zeros_like(real.conv_state),
                torch.zeros_like(real.recurrent_state),
                None if real.ple_conv_state is None else torch.zeros_like(real.ple_conv_state),
            )
        ratio = real.tail_k.shape[0]
        return SparseAttentionState(
            torch.zeros_like(real.k_cache[:, :ratio]),
            torch.zeros_like(real.v_cache[:, :ratio]),
            torch.zeros_like(real.compressed_k_cache[:1]),
            torch.zeros_like(real.tail_k),
            torch.zeros_like(real.tail_cos),
            torch.zeros_like(real.tail_sin),
        )

    def _warm_up(self) -> None:
        """Run every graph body once, so Triton compiles and cuBLAS initialises before recording starts.

        The bodies write into the state they are given. They get scratch state, so the real state, which may already
        hold a prompt, is untouched.
        """
        scratch: dict[tuple[type, bool], DeltaNetState | SparseAttentionState] = {}
        position = torch.zeros_like(self.state.position)
        for layer_idx, real in enumerate(self.state.layer_states):
            kind = (type(real), isinstance(real, DeltaNetState) and real.ple_conv_state is not None)
            if kind not in scratch:
                scratch[kind] = self._scratch_state(real)
            self._layer(layer_idx, scratch[kind], position)
        self._last()
        torch.cuda.synchronize()

    def _record(self) -> list[torch.cuda.CUDAGraph]:
        self._warm_up()
        pool = torch.cuda.graph_pool_handle()
        graphs = []
        for layer_idx, state in enumerate(self.state.layer_states):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, pool=pool):
                self._layer(layer_idx, state, self.state.position)
            graphs.append(graph)
        last = torch.cuda.CUDAGraph()
        with torch.cuda.graph(last, pool=pool):
            self._last()
        return [*graphs, last]

    def run(self, hidden: torch.Tensor, ple: dict[int, torch.Tensor]) -> torch.Tensor:
        """Decode one token whose embedding is ``hidden`` and return its logits (a copy: the buffer is reused)."""
        res = self.residency
        self.hidden.copy_(hidden)
        for layer_idx, row in ple.items():
            self.ple[layer_idx].copy_(row)
        for layer_idx in range(self.num_layers):
            self.graphs[layer_idx].replay()
            self._layer_done.record()
            res.admit_decode()
            self._layer_done.synchronize()
            # Layer L's own reads go out first, then the top-k guesses for layer L + 1 (the graph's prediction).
            guess = self.predicted_ids[layer_idx] if self.lookahead and layer_idx + 1 < self.num_layers else None
            self._slot_rows[layer_idx] = res.resolve_decode(layer_idx, self.expert_ids[layer_idx].tolist(), guess)
        self.graphs[self.num_layers].replay()
        res.admit_decode()
        torch.cuda.current_stream().synchronize()
        return self.logits.clone()
