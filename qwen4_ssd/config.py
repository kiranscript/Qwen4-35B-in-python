"""Configuration for the Qwen4-35B-A3B text model."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class Qwen4Config:
    """Architecture configuration for ``qwen4_moe_text`` (defaults match Qwen4-35B-A3B)."""

    vocab_size: int = 248320
    hidden_size: int = 2048
    num_hidden_layers: int = 40
    full_attention_interval: int = 4
    layer_types: list[str] | None = None

    # Sparse-attention layer (QSA)
    num_attention_heads: int = 16
    num_key_value_heads: int = 2
    head_dim: int = 256
    rms_norm_eps: float = 1e-6
    partial_rotary_factor: float = 0.25
    rope_theta: float = 10_000_000.0
    mrope_section: tuple[int, int, int] = (11, 11, 10)
    max_position_embeddings: int = 1_048_576
    indexer_n_heads: int = 4
    indexer_kv_heads: int = 1
    indexer_head_dim: int = 128
    indexer_budget: int = 2048
    indexer_compress_ratio: int = 4

    # DeltaNet layer
    linear_conv_kernel_dim: int = 4
    linear_key_head_dim: int = 128
    linear_value_head_dim: int = 128
    linear_num_key_heads: int = 16
    linear_num_value_heads: int = 32
    output_gate_type: str = "sigmoid"

    # Hyper-connections
    hc_count: int = 4
    hc_lowrank: int = 256

    # MoE block
    num_experts: int = 256
    num_experts_per_tok: int = 8
    moe_intermediate_size: int = 512
    shared_expert_intermediate_size: int = 512
    norm_topk_prob: bool = True

    # Layer-2 PLE table
    ple_layer_ids: tuple[int, ...] = ()
    ple_embed_dim: int | None = None
    ple_conv_kernel_size: int = 4
    ngram_size: int = 3
    heads_per_ngram: int = 8
    ngram_vocab_size_base: int = 10_000_000
    make_ngram_vocab_size_divisible_by: int = 512
    seed: int = 1234
    eos_token_id: int | None = None
    image_token_id: int | None = None
    ple_layer_multipliers: tuple[int, ...] | None = None
    ple_head_vocab_sizes: tuple[int, ...] | None = None
    ple_head_offsets: tuple[int, ...] | None = None

    def __post_init__(self) -> None:
        if self.layer_types is None:
            self.layer_types = [
                "linear_attention" if (i + 1) % self.full_attention_interval else "indexed_attention"
                for i in range(self.num_hidden_layers)
            ]
        else:
            self.layer_types = ["indexed_attention" if t == "full_attention" else t for t in self.layer_types]
        self.ple_layer_ids = tuple(sorted(set(self.ple_layer_ids)))
        if self.ple_embed_dim is None:
            self.ple_embed_dim = self.hidden_size

    @property
    def rotary_dim(self) -> int:
        return int(self.head_dim * self.partial_rotary_factor)

    @property
    def hc_hidden_size(self) -> int:
        return self.hc_count * self.hidden_size

    @property
    def linear_key_dim(self) -> int:
        return self.linear_num_key_heads * self.linear_key_head_dim

    @property
    def linear_value_dim(self) -> int:
        return self.linear_num_value_heads * self.linear_value_head_dim

    @property
    def linear_conv_dim(self) -> int:
        return 2 * self.linear_key_dim + self.linear_value_dim

    @property
    def linear_v_per_k(self) -> int:
        return self.linear_num_value_heads // self.linear_num_key_heads

    @property
    def num_key_value_groups(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

    @property
    def indexer_group_budget(self) -> int:
        return self.indexer_budget // self.indexer_compress_ratio

    def is_linear_layer(self, layer_idx: int) -> bool:
        assert self.layer_types is not None
        return self.layer_types[layer_idx] == "linear_attention"

    @property
    def has_ple(self) -> bool:
        return bool(self.ple_layer_ids)

    @property
    def ple_layer_indices(self) -> tuple[int, ...]:
        return tuple(layer_id - 1 for layer_id in self.ple_layer_ids)

    def is_ple_layer(self, layer_idx: int) -> bool:
        return (layer_idx + 1) in self.ple_layer_ids

    @property
    def ple_ngram_heads(self) -> int:
        return (self.ngram_size - 1) * self.heads_per_ngram

    @property
    def ple_head_dim(self) -> int:
        assert self.ple_embed_dim is not None
        return self.ple_embed_dim // self.ple_ngram_heads

    @property
    def ple_context_len(self) -> int:
        return self.ngram_size - 1

    @property
    def ple_conv_dilation(self) -> int:
        return self.ngram_size

    @property
    def ple_conv_history_len(self) -> int:
        return (self.ple_conv_kernel_size - 1) * self.ple_conv_dilation
