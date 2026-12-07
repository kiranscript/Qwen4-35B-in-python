"""Configuration for the Qwen4-35B-A3B text model."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

_VALID_LAYER_TYPES = frozenset({"linear_attention", "indexed_attention"})
_VALID_OUTPUT_GATES = frozenset({"sigmoid", "silu"})


def _normalize_int_tuple(name: str, values: Sequence[int] | None) -> tuple[int, ...] | None:
    if values is None:
        return None
    normalized: list[int] = []
    for entry in values:
        if not isinstance(entry, int) or isinstance(entry, bool):
            raise ValueError(f"{name} entries must be ints, got {type(entry).__name__}.")
        normalized.append(entry)
    return tuple(normalized)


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
        if self.vocab_size <= 0 or self.hidden_size <= 0 or self.num_hidden_layers <= 0:
            raise ValueError("vocab_size, hidden_size, and num_hidden_layers must be positive.")
        if self.full_attention_interval <= 0:
            raise ValueError(f"full_attention_interval must be positive, got {self.full_attention_interval}.")

        if self.layer_types is None:
            resolved_layers = [
                "linear_attention" if (i + 1) % self.full_attention_interval else "indexed_attention"
                for i in range(self.num_hidden_layers)
            ]
        else:
            resolved_layers = [
                "indexed_attention" if layer_type == "full_attention" else layer_type
                for layer_type in self.layer_types
            ]
        if len(resolved_layers) != self.num_hidden_layers:
            raise ValueError(f"Expected {self.num_hidden_layers} layer_types, got {len(resolved_layers)}.")
        invalid_types = sorted(set(resolved_layers) - _VALID_LAYER_TYPES)
        if invalid_types:
            raise ValueError(f"Unsupported layer_types: {invalid_types}.")
        self.layer_types = resolved_layers

        if self.hc_count <= 1 or self.hc_lowrank <= 0:
            raise ValueError(
                f"Hyper-connections require hc_count > 1 and hc_lowrank > 0, got {self.hc_count}, {self.hc_lowrank}."
            )
        if self.output_gate_type not in _VALID_OUTPUT_GATES:
            raise ValueError(f"Unsupported output_gate_type: {self.output_gate_type!r}.")

        if self.num_attention_heads <= 0 or self.num_key_value_heads <= 0 or self.head_dim <= 0:
            raise ValueError("Attention head counts and head_dim must be positive.")
        if self.num_attention_heads % self.num_key_value_heads != 0:
            raise ValueError("num_attention_heads must be divisible by num_key_value_heads.")

        if (
            self.linear_conv_kernel_dim < 1
            or self.linear_key_head_dim <= 0
            or self.linear_value_head_dim <= 0
            or self.linear_num_key_heads <= 0
            or self.linear_num_value_heads <= 0
        ):
            raise ValueError("DeltaNet dimensions and kernel size must be positive.")
        if self.linear_num_value_heads % self.linear_num_key_heads != 0:
            raise ValueError("linear_num_value_heads must be divisible by linear_num_key_heads.")

        if (
            self.indexer_n_heads <= 0
            or self.indexer_head_dim <= 0
            or self.indexer_budget <= 0
            or self.indexer_compress_ratio <= 0
        ):
            raise ValueError("QSA indexer dimensions, budget, and compress_ratio must be positive.")
        if self.indexer_kv_heads != 1:
            raise ValueError(f"QSA requires indexer_kv_heads=1, got {self.indexer_kv_heads}.")
        if self.indexer_budget % self.indexer_compress_ratio != 0:
            raise ValueError("indexer_budget must be divisible by indexer_compress_ratio.")

        if self.max_position_embeddings <= 0 or self.rope_theta <= 0.0 or self.rms_norm_eps <= 0.0:
            raise ValueError("max_position_embeddings, rope_theta, and rms_norm_eps must be positive.")

        rotary_dim = self.rotary_dim
        if rotary_dim <= 0 or rotary_dim % 2 != 0 or rotary_dim > self.head_dim:
            raise ValueError(f"rotary_dim must be positive, even, and <= head_dim, got {rotary_dim}.")
        if rotary_dim > self.indexer_head_dim:
            raise ValueError(f"rotary_dim ({rotary_dim}) must fit within indexer_head_dim ({self.indexer_head_dim}).")

        mrope = _normalize_int_tuple("mrope_section", self.mrope_section)
        assert mrope is not None
        if len(mrope) != 3 or sum(mrope) * 2 != rotary_dim:
            raise ValueError(
                f"mrope_section {mrope} must have 3 entries summing to rotary_dim // 2 ({rotary_dim // 2})."
            )
        self.mrope_section = (mrope[0], mrope[1], mrope[2])

        if self.num_experts <= 0 or not 0 < self.num_experts_per_tok <= self.num_experts:
            raise ValueError(f"num_experts_per_tok ({self.num_experts_per_tok}) must be in [1, {self.num_experts}].")
        if self.moe_intermediate_size <= 0 or self.shared_expert_intermediate_size <= 0:
            raise ValueError("moe_intermediate_size and shared_expert_intermediate_size must be positive.")

        normalized_ple_ids = _normalize_int_tuple("ple_layer_ids", self.ple_layer_ids)
        self.ple_layer_ids = () if normalized_ple_ids is None else tuple(sorted(set(normalized_ple_ids)))
        resolved_ple_embed_dim = self.hidden_size if self.ple_embed_dim is None else self.ple_embed_dim
        self.ple_embed_dim = resolved_ple_embed_dim

        if isinstance(self.eos_token_id, (list, tuple)):
            self.eos_token_id = self.eos_token_id[0] if len(self.eos_token_id) > 0 else None
        if self.eos_token_id is not None and (
            not isinstance(self.eos_token_id, int) or isinstance(self.eos_token_id, bool)
        ):
            raise ValueError(f"eos_token_id must be an int or None, got {type(self.eos_token_id).__name__}.")
        if self.image_token_id is not None and (
            not isinstance(self.image_token_id, int) or isinstance(self.image_token_id, bool)
        ):
            raise ValueError(f"image_token_id must be an int or None, got {type(self.image_token_id).__name__}.")

        if self.ple_layer_ids:
            if self.ngram_size < 2 or self.heads_per_ngram <= 0 or self.ple_conv_kernel_size < 1:
                raise ValueError("PLE requires ngram_size >= 2, heads_per_ngram > 0, and ple_conv_kernel_size >= 1.")
            if resolved_ple_embed_dim <= 0 or resolved_ple_embed_dim % self.ple_ngram_heads != 0:
                raise ValueError(
                    f"ple_embed_dim ({resolved_ple_embed_dim}) must be positive and divisible by "
                    f"ple_ngram_heads ({self.ple_ngram_heads})."
                )
            invalid_ple = [lid for lid in self.ple_layer_ids if lid < 1 or lid > self.num_hidden_layers]
            if invalid_ple:
                raise ValueError(
                    f"ple_layer_ids must contain 1-indexed ids in [1, {self.num_hidden_layers}], got {invalid_ple}."
                )
            non_linear = [lid for lid in self.ple_layer_ids if resolved_layers[lid - 1] != "linear_attention"]
            if non_linear:
                raise ValueError(f"PLE is only supported on linear_attention layers, got {non_linear}.")
            if self.eos_token_id is None or not 0 <= self.eos_token_id < self.vocab_size:
                raise ValueError(
                    f"eos_token_id must be in [0, {self.vocab_size}) when PLE layers are enabled, "
                    f"got {self.eos_token_id}."
                )
            if self.ngram_vocab_size_base <= 0 or self.make_ngram_vocab_size_divisible_by <= 0:
                raise ValueError("ngram_vocab_size_base and make_ngram_vocab_size_divisible_by must be positive.")

        multipliers = _normalize_int_tuple("ple_layer_multipliers", self.ple_layer_multipliers)
        vocab_sizes = _normalize_int_tuple("ple_head_vocab_sizes", self.ple_head_vocab_sizes)
        offsets = _normalize_int_tuple("ple_head_offsets", self.ple_head_offsets)
        self.ple_layer_multipliers = multipliers
        self.ple_head_vocab_sizes = vocab_sizes
        self.ple_head_offsets = offsets

        if any(x is not None for x in (multipliers, vocab_sizes, offsets)):
            if len(self.ple_layer_ids) != 1:
                raise ValueError("Explicit PLE hash overrides require exactly one entry in ple_layer_ids.")
            if (vocab_sizes is None) != (offsets is None):
                raise ValueError("ple_head_vocab_sizes and ple_head_offsets must both be provided or both be None.")
            if multipliers is not None and (len(multipliers) != self.ngram_size or any(m <= 0 for m in multipliers)):
                raise ValueError(f"ple_layer_multipliers must contain {self.ngram_size} positive ints.")
            if vocab_sizes is not None and offsets is not None:
                if len(vocab_sizes) != self.ple_ngram_heads or len(offsets) != self.ple_ngram_heads:
                    raise ValueError(
                        f"ple_head_vocab_sizes and ple_head_offsets must have length {self.ple_ngram_heads}."
                    )
                if any(size <= 0 for size in vocab_sizes) or any(off < 0 for off in offsets):
                    raise ValueError("ple_head_vocab_sizes must be positive and ple_head_offsets must be non-negative.")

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

    def ple_layer_index(self, layer_idx: int) -> int | None:
        layer_id = layer_idx + 1
        return self.ple_layer_ids.index(layer_id) if layer_id in self.ple_layer_ids else None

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
