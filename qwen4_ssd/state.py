"""Mutable inference state for DeltaNet layers and Sparse-attention layers."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .config import Qwen4Config

_SUPPORTED_KV_DTYPES = frozenset({torch.float16, torch.bfloat16, torch.float32})


def state_vram_bytes(
    config: Qwen4Config,
    max_seq_len: int,
    dtype: torch.dtype,
    kv_dtype: torch.dtype | None = None,
) -> tuple[int, int]:
    """Return exact ``(recurrent_state_bytes, kv_cache_bytes)`` for ``Qwen4State.allocate``."""
    if max_seq_len <= 0 or max_seq_len > config.max_position_embeddings:
        raise ValueError(f"max_seq_len must be in [1, {config.max_position_embeddings}], got {max_seq_len}.")
    resolved_kv_dtype = dtype if kv_dtype is None else kv_dtype
    if resolved_kv_dtype not in _SUPPORTED_KV_DTYPES:
        raise ValueError(f"Unsupported kv_dtype: {resolved_kv_dtype}.")

    dtype_bytes = dtype.itemsize
    kv_bytes = resolved_kv_dtype.itemsize
    conv_history = max(config.linear_conv_kernel_dim - 1, 0)
    ratio = config.indexer_compress_ratio
    max_groups = max_seq_len // ratio

    recurrent_bytes = 0
    kv_cache_bytes = 0
    for layer_idx in range(config.num_hidden_layers):
        if config.is_linear_layer(layer_idx):
            recurrent_bytes += config.linear_conv_dim * conv_history * dtype_bytes
            recurrent_bytes += (
                config.linear_num_value_heads * config.linear_key_head_dim * config.linear_value_head_dim * 4
            )
            if config.is_ple_layer(layer_idx):
                recurrent_bytes += config.hc_hidden_size * config.ple_conv_history_len * dtype_bytes
        else:
            kv_cache_bytes += 2 * config.num_key_value_heads * max_seq_len * config.head_dim * kv_bytes
            kv_cache_bytes += max_groups * config.indexer_head_dim * kv_bytes
            kv_cache_bytes += ratio * config.indexer_head_dim * dtype_bytes
            kv_cache_bytes += 2 * ratio * config.rotary_dim * dtype_bytes
    return recurrent_bytes, kv_cache_bytes


@dataclass
class DeltaNetState:
    """Fixed-size short convolution buffer, FP32 Recurrent state, and optional PLE conv state."""

    conv_state: torch.Tensor
    recurrent_state: torch.Tensor
    ple_conv_state: torch.Tensor | None = None

    def reset(self) -> None:
        self.conv_state.zero_()
        self.recurrent_state.zero_()
        if self.ple_conv_state is not None:
            self.ple_conv_state.zero_()


@dataclass
class SparseAttentionState:
    """KV cache and compressed indexer key buffers for one Sparse-attention layer."""

    k_cache: torch.Tensor
    v_cache: torch.Tensor
    compressed_k_cache: torch.Tensor
    tail_k: torch.Tensor
    tail_cos: torch.Tensor
    tail_sin: torch.Tensor

    def reset(self) -> None:
        self.k_cache.zero_()
        self.v_cache.zero_()
        self.compressed_k_cache.zero_()
        self.tail_k.zero_()
        self.tail_cos.zero_()
        self.tail_sin.zero_()


@dataclass
class Qwen4State:
    """Per-request mutable inference state across all decoder layers."""

    max_seq_len: int
    device: torch.device
    dtype: torch.dtype
    kv_dtype: torch.dtype
    seq_len: int
    position: torch.Tensor
    layer_states: list[DeltaNetState | SparseAttentionState]
    ple_eos_token_id: int | None = None
    ple_token_history: torch.Tensor | None = None

    @classmethod
    def allocate(
        cls,
        config: Qwen4Config,
        max_seq_len: int,
        device: torch.device | str,
        dtype: torch.dtype,
        kv_dtype: torch.dtype | None = None,
    ) -> Qwen4State:
        """Allocate zeroed Recurrent state and KV cache buffers for up to ``max_seq_len`` tokens."""
        if max_seq_len <= 0 or max_seq_len > config.max_position_embeddings:
            raise ValueError(f"max_seq_len must be in [1, {config.max_position_embeddings}], got {max_seq_len}.")
        resolved_kv_dtype = dtype if kv_dtype is None else kv_dtype
        if resolved_kv_dtype not in _SUPPORTED_KV_DTYPES:
            raise ValueError(f"Unsupported kv_dtype: {resolved_kv_dtype}.")

        resolved_device = torch.device(device)
        conv_history = max(config.linear_conv_kernel_dim - 1, 0)
        ratio = config.indexer_compress_ratio
        max_groups = max_seq_len // ratio

        layer_states: list[DeltaNetState | SparseAttentionState] = []
        for layer_idx in range(config.num_hidden_layers):
            if config.is_linear_layer(layer_idx):
                ple_conv_state = (
                    torch.zeros(
                        (config.hc_hidden_size, config.ple_conv_history_len),
                        dtype=dtype,
                        device=resolved_device,
                    )
                    if config.is_ple_layer(layer_idx)
                    else None
                )
                layer_states.append(
                    DeltaNetState(
                        conv_state=torch.zeros(
                            (config.linear_conv_dim, conv_history),
                            dtype=dtype,
                            device=resolved_device,
                        ),
                        recurrent_state=torch.zeros(
                            (
                                config.linear_num_value_heads,
                                config.linear_key_head_dim,
                                config.linear_value_head_dim,
                            ),
                            dtype=torch.float32,
                            device=resolved_device,
                        ),
                        ple_conv_state=ple_conv_state,
                    )
                )
            else:
                layer_states.append(
                    SparseAttentionState(
                        k_cache=torch.zeros(
                            (config.num_key_value_heads, max_seq_len, config.head_dim),
                            dtype=resolved_kv_dtype,
                            device=resolved_device,
                        ),
                        v_cache=torch.zeros(
                            (config.num_key_value_heads, max_seq_len, config.head_dim),
                            dtype=resolved_kv_dtype,
                            device=resolved_device,
                        ),
                        compressed_k_cache=torch.zeros(
                            (max_groups, config.indexer_head_dim),
                            dtype=resolved_kv_dtype,
                            device=resolved_device,
                        ),
                        tail_k=torch.zeros(
                            (ratio, config.indexer_head_dim),
                            dtype=dtype,
                            device=resolved_device,
                        ),
                        tail_cos=torch.zeros(
                            (ratio, config.rotary_dim),
                            dtype=dtype,
                            device=resolved_device,
                        ),
                        tail_sin=torch.zeros(
                            (ratio, config.rotary_dim),
                            dtype=dtype,
                            device=resolved_device,
                        ),
                    )
                )

        if config.has_ple:
            assert config.eos_token_id is not None
            ple_eos_token_id: int | None = config.eos_token_id
            ple_token_history: torch.Tensor | None = torch.full(
                (config.ple_context_len,),
                config.eos_token_id,
                dtype=torch.long,
                device="cpu",
            )
        else:
            ple_eos_token_id = None
            ple_token_history = None

        return cls(
            max_seq_len=max_seq_len,
            device=resolved_device,
            dtype=dtype,
            kv_dtype=resolved_kv_dtype,
            seq_len=0,
            position=torch.zeros((1,), dtype=torch.long, device=resolved_device),
            layer_states=layer_states,
            ple_eos_token_id=ple_eos_token_id,
            ple_token_history=ple_token_history,
        )

    def reset(self) -> None:
        self.seq_len = 0
        self.position.zero_()
        if self.ple_token_history is not None:
            assert self.ple_eos_token_id is not None
            self.ple_token_history.fill_(self.ple_eos_token_id)
        for layer_state in self.layer_states:
            layer_state.reset()

    def advance(self, n_tokens: int) -> None:
        self.seq_len += n_tokens
        self.position.fill_(self.seq_len)
