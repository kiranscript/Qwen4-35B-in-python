"""PyTorch implementation of the Qwen4-35B-A3B text decoder."""

from __future__ import annotations

import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Self, cast

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import Qwen4Config
from .pinned import host_empty
from .quant import (
    QuantTensor,
    QuantType,
    dequantize_q4_0_rows,
    dequantize_weight,
    row_bytes,
)
from .state import DeltaNetState, Qwen4State, SparseAttentionState

if TYPE_CHECKING:
    from .io import BlockReader
    from .residency import ResidencyManager

_GGML_F32 = 0
_GGML_F16 = 1
_GGML_Q4_0 = int(QuantType.Q4_0)
_GGML_BF16 = 30


@dataclass(frozen=True)
class ExpertOffset:
    """File byte offsets and down-projection quantization type for one Routed expert."""

    gate_offset: int
    gate_bytes: int
    up_offset: int
    up_bytes: int
    down_offset: int
    down_bytes: int
    down_quant_type: QuantType
    gate_quant_type: QuantType = QuantType.Q4_0
    up_quant_type: QuantType = QuantType.Q4_0


def _triton_quant_linear(x: torch.Tensor, w: QuantTensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
    from .kernels import triton_quant_linear

    return triton_quant_linear(x, w, out_dtype=out_dtype)


class QuantLinear(nn.Module):
    """Linear projection backed by a ``QuantTensor`` (``Q4_0``, ``Q4_1``, ``Q8_0``, or ``Q6_K``)."""

    def __init__(self, weight: QuantTensor) -> None:
        super().__init__()
        self.weight = weight
        self.in_features = weight.in_features
        self.out_features = weight.out_features

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse=recurse)
        new_data = fn(self.weight.data)
        if new_data.dtype != torch.uint8:
            raise RuntimeError(f"QuantLinear raw weight must stay uint8, got {new_data.dtype}.")
        self.weight = QuantTensor(
            data=new_data.contiguous(),
            quant_type=self.weight.quant_type,
            out_features=self.weight.out_features,
            in_features=self.weight.in_features,
        )
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return _triton_quant_linear(x, self.weight, out_dtype=x.dtype)


class CPUTokenEmbedding(nn.Module):
    """Host-RAM token embedding gathering only per-step rows before moving to compute device."""

    def __init__(
        self,
        weight: QuantTensor | torch.Tensor,
        *,
        out_device: torch.device | str,
        out_dtype: torch.dtype,
    ) -> None:
        super().__init__()
        if weight.device.type != "cpu":
            raise ValueError(f"CPUTokenEmbedding weight must reside on CPU, got {weight.device}.")
        self.weight = weight
        self.out_device = torch.device(out_device)
        self.out_dtype = out_dtype

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse=recurse)
        probe = fn(torch.empty(0, dtype=self.out_dtype, device=self.out_device))
        self.out_device = probe.device
        self.out_dtype = probe.dtype
        return self

    def forward(self, token_ids: torch.Tensor) -> torch.Tensor:
        ids_cpu = token_ids.detach().to(device="cpu", dtype=torch.long)
        if isinstance(self.weight, QuantTensor):
            if self.weight.quant_type == QuantType.Q4_0:
                emb = dequantize_q4_0_rows(self.weight.data, ids_cpu, dtype=self.out_dtype)
            else:
                flat = ids_cpu.reshape(-1)
                rows = torch.index_select(self.weight.data, 0, flat).contiguous()
                qt = QuantTensor(rows, self.weight.quant_type, int(rows.shape[0]), self.weight.in_features)
                emb = dequantize_weight(qt, dtype=self.out_dtype).reshape(*ids_cpu.shape, self.weight.in_features)
        else:
            emb = F.embedding(ids_cpu, self.weight).to(dtype=self.out_dtype)
        return emb.to(device=self.out_device)


def _linear_dtype(module: nn.Module, fallback: torch.dtype) -> torch.dtype:
    if isinstance(module, QuantLinear):
        return fallback
    weight = getattr(module, "weight", None)
    return weight.dtype if isinstance(weight, torch.Tensor) else fallback

_PRIME_1 = 10007
_SPLITMIX_GAMMA = 0x9E3779B97F4A7C15
_SPLITMIX_M1 = 0xBF58476D1CE4E5B9
_SPLITMIX_M2 = 0x94D049BB133111EB
_MASK64 = (1 << 64) - 1


def _is_prime(value: int) -> bool:
    if value < 2:
        return False
    if value % 2 == 0:
        return value == 2
    return all(value % divisor != 0 for divisor in range(3, math.isqrt(value) + 1, 2))


def _splitmix64(value: int) -> int:
    value = (value + _SPLITMIX_GAMMA) & _MASK64
    value = ((value ^ (value >> 30)) * _SPLITMIX_M1) & _MASK64
    value = ((value ^ (value >> 27)) * _SPLITMIX_M2) & _MASK64
    return (value ^ (value >> 31)) & _MASK64


def _build_layer_multipliers(
    unigram_vocab_size: int,
    ngram_size: int,
    ple_layer_index: int,
    seed: int,
) -> tuple[int, ...]:
    max_long = (1 << 63) - 1
    multiplier_max = max_long // max(unigram_vocab_size, 1)
    half_bound = max(1, multiplier_max // 2)
    base_seed = seed + _PRIME_1 * ple_layer_index
    multipliers: list[int] = []
    for index in range(ngram_size):
        value = (base_seed + _SPLITMIX_GAMMA * (index + 1)) & _MASK64
        multipliers.append(2 * (_splitmix64(value) % half_bound) + 1)
    return tuple(multipliers)


def _build_head_vocab_sizes_and_offsets(
    ngram_vocab_size_base: int,
    ngram_heads: int,
    ple_layer_index: int,
) -> tuple[tuple[int, ...], tuple[int, ...]]:
    candidate = ngram_vocab_size_base - 1
    for _ in range(ple_layer_index * ngram_heads):
        candidate += 1
        while not _is_prime(candidate):
            candidate += 1
    vocab_sizes: list[int] = []
    offsets: list[int] = []
    total = 0
    for _ in range(ngram_heads):
        candidate += 1
        while not _is_prime(candidate):
            candidate += 1
        vocab_sizes.append(candidate)
        offsets.append(total)
        total += candidate
    return tuple(vocab_sizes), tuple(offsets)


class PLETable:
    """CPU-side Per-Layer N-gram Embedding (PLE) hasher and row gatherer."""

    def __init__(
        self,
        *,
        layer_idx: int,
        ple_layer_index: int,
        ngram_size: int,
        heads_per_ngram: int,
        head_dim: int,
        embed_dim: int,
        eos_token_id: int,
        layer_multipliers: tuple[int, ...],
        head_vocab_sizes: tuple[int, ...],
        head_offsets: tuple[int, ...],
        make_divisible_by: int,
    ) -> None:
        self.layer_idx = layer_idx
        self.ple_layer_index = ple_layer_index
        self.ngram_size = ngram_size
        self.context_len = ngram_size - 1
        self.heads_per_ngram = heads_per_ngram
        self.ngram_heads = (ngram_size - 1) * heads_per_ngram
        self.head_dim = head_dim
        self.embed_dim = embed_dim
        self.eos_token_id = eos_token_id
        self.layer_multipliers = layer_multipliers
        self.head_vocab_sizes = head_vocab_sizes
        self.head_offsets = head_offsets
        self.total_vocab_size = sum(head_vocab_sizes)
        self.min_vocab_size = max(
            offset + size for offset, size in zip(head_offsets, head_vocab_sizes, strict=True)
        )
        self.padded_vocab_size = math.ceil(self.total_vocab_size / make_divisible_by) * make_divisible_by

        self._multipliers_u64 = np.asarray(layer_multipliers, dtype=np.uint64)
        self._head_vocab_sizes_u64 = np.asarray(head_vocab_sizes, dtype=np.uint64)
        self._head_offsets_i64 = np.asarray(head_offsets, dtype=np.int64)
        self._weight: torch.Tensor | np.ndarray | None = None
        self._is_bf16_u16 = False
        self._reader: BlockReader | None = None
        self._reader_offset = 0
        self._reader_num_rows = 0
        self._reader_row_bytes = 0
        self._reader_type = _GGML_Q4_0
        self._stats_callback: Callable[[int, float], None] | None = None

    @classmethod
    def from_config(cls, config: Qwen4Config, layer_idx: int, ple_layer_index: int = 0) -> PLETable:
        assert config.eos_token_id is not None
        assert config.ple_embed_dim is not None
        multipliers = (
            config.ple_layer_multipliers
            if config.ple_layer_multipliers is not None
            else _build_layer_multipliers(config.vocab_size, config.ngram_size, ple_layer_index, config.seed)
        )
        if config.ple_head_vocab_sizes is not None and config.ple_head_offsets is not None:
            head_vocab_sizes = config.ple_head_vocab_sizes
            head_offsets = config.ple_head_offsets
        else:
            head_vocab_sizes, head_offsets = _build_head_vocab_sizes_and_offsets(
                config.ngram_vocab_size_base, config.ple_ngram_heads, ple_layer_index
            )
        return cls(
            layer_idx=layer_idx,
            ple_layer_index=ple_layer_index,
            ngram_size=config.ngram_size,
            heads_per_ngram=config.heads_per_ngram,
            head_dim=config.ple_head_dim,
            embed_dim=config.ple_embed_dim,
            eos_token_id=config.eos_token_id,
            layer_multipliers=multipliers,
            head_vocab_sizes=head_vocab_sizes,
            head_offsets=head_offsets,
            make_divisible_by=config.make_ngram_vocab_size_divisible_by,
        )

    @property
    def weight(self) -> torch.Tensor | np.ndarray | None:
        return self._weight

    @property
    def is_configured(self) -> bool:
        return self._weight is not None or self._reader is not None

    def set_block_reader(
        self,
        reader: BlockReader,
        *,
        data_offset: int,
        num_rows: int,
        tensor_type: int,
        stats_callback: Callable[[int, float], None] | None = None,
    ) -> None:
        type_id = int(tensor_type)
        if type_id == _GGML_Q4_0:
            r_bytes = row_bytes(QuantType.Q4_0, self.head_dim)
        elif type_id in (_GGML_BF16, _GGML_F16):
            r_bytes = self.head_dim * 2
        elif type_id == _GGML_F32:
            r_bytes = self.head_dim * 4
        else:
            raise ValueError(f"Unsupported O_DIRECT PLE table tensor_type={type_id}; expected Q4_0, BF16, F16, or F32.")
        if num_rows < self.min_vocab_size:
            raise ValueError(f"Expected PLE table with at least {self.min_vocab_size} rows, got {num_rows}.")
        if data_offset < 0 or data_offset + num_rows * r_bytes > reader.file_size:
            raise ValueError(
                f"PLE table byte range [{data_offset}, {data_offset + num_rows * r_bytes}) "
                f"exceeds file size {reader.file_size}."
            )
        self._weight = None
        self._is_bf16_u16 = False
        self._reader = reader
        self._reader_offset = data_offset
        self._reader_num_rows = num_rows
        self._reader_row_bytes = r_bytes
        self._reader_type = type_id
        self._stats_callback = stats_callback

    def set_weight(self, weight: torch.Tensor | np.ndarray) -> None:
        self._reader = None
        self._stats_callback = None
        if isinstance(weight, torch.Tensor):
            if weight.device.type != "cpu":
                raise ValueError(f"PLE table must remain on CPU, got device={weight.device}.")
            if weight.ndim != 2 or weight.shape[0] < self.min_vocab_size or weight.shape[1] != self.head_dim:
                raise ValueError(
                    f"Expected PLE table shape (>= {self.min_vocab_size}, {self.head_dim}), got {tuple(weight.shape)}."
                )
            if weight.dtype not in {torch.float32, torch.bfloat16, torch.float16}:
                raise ValueError(f"Unsupported PLE table dtype: {weight.dtype}.")
            self._weight = weight
            self._is_bf16_u16 = False
            return

        if isinstance(weight, np.ndarray):
            if weight.ndim != 2 or weight.shape[0] < self.min_vocab_size:
                raise ValueError(
                    f"Expected 2D PLE table with at least {self.min_vocab_size} rows, got shape={weight.shape}."
                )
            if weight.dtype == np.uint8 and weight.shape[1] == self.head_dim * 2:
                if weight.strides[1] != 1 or weight.strides[0] % 2 != 0:
                    raise ValueError(
                        f"uint8 BF16 PLE table must have contiguous even-stride rows, got strides={weight.strides}."
                    )
                self._weight = weight.view(np.uint16)
                self._is_bf16_u16 = True
                return
            if weight.dtype == np.uint16 and weight.shape[1] == self.head_dim:
                self._weight = weight
                self._is_bf16_u16 = True
                return
            if weight.dtype in (np.float32, np.float16) and weight.shape[1] == self.head_dim:
                self._weight = weight
                self._is_bf16_u16 = False
                return
            raise ValueError(
                f"Unsupported numpy PLE table dtype/shape: dtype={weight.dtype}, shape={weight.shape}, "
                f"expected head_dim={self.head_dim}."
            )

        raise TypeError(
            f"Expected CPU torch.Tensor or numpy.ndarray/memmap for PLE table weight, got {type(weight).__name__}."
        )

    def compute_row_ids_prefill(self, token_ids: np.ndarray, prev_history: np.ndarray) -> np.ndarray:
        seq_len = int(token_ids.shape[0])
        history = np.concatenate((prev_history, token_ids))
        total_len = int(history.shape[0])
        positions = np.arange(total_len, dtype=np.int64)
        eos_positions = np.where(history == self.eos_token_id, positions, -1)
        prev_eos_inclusive = np.maximum.accumulate(eos_positions)
        prev_eos = prev_eos_inclusive[self.context_len - 1 : total_len - 1]
        pos_in_seg = positions[self.context_len :] - (prev_eos + 1)

        shifted = [history[self.context_len :]]
        for shift in range(1, self.ngram_size):
            source = history[self.context_len - shift : total_len - shift]
            shifted.append(np.where(pos_in_seg >= shift, source, self.eos_token_id))

        row_ids = np.empty((seq_len, self.ngram_heads), dtype=np.int64)
        mixed = shifted[0].astype(np.uint64) * self._multipliers_u64[0]
        for ngram in range(2, self.ngram_size + 1):
            mixed = np.bitwise_xor(mixed, shifted[ngram - 1].astype(np.uint64) * self._multipliers_u64[ngram - 1])
            start = (ngram - 2) * self.heads_per_ngram
            end = start + self.heads_per_ngram
            row_ids[:, start:end] = (
                (mixed[:, None] % self._head_vocab_sizes_u64[start:end]).astype(np.int64)
                + self._head_offsets_i64[start:end]
            )
        return row_ids

    def compute_row_ids_decode(self, token_id: int, prev_history: np.ndarray) -> np.ndarray:
        ctx = [token_id]
        cut = False
        for shift in range(1, self.ngram_size):
            prev_tok = int(prev_history[self.context_len - shift])
            if cut or prev_tok == self.eos_token_id:
                cut = True
                ctx.append(self.eos_token_id)
            else:
                ctx.append(prev_tok)

        row_ids = np.empty((self.ngram_heads,), dtype=np.int64)
        mixed = (ctx[0] * self.layer_multipliers[0]) & _MASK64
        for ngram in range(2, self.ngram_size + 1):
            mixed ^= (ctx[ngram - 1] * self.layer_multipliers[ngram - 1]) & _MASK64
            base = (ngram - 2) * self.heads_per_ngram
            for g in range(self.heads_per_ngram):
                head_idx = base + g
                row_ids[head_idx] = (mixed % self.head_vocab_sizes[head_idx]) + self.head_offsets[head_idx]
        return row_ids

    def gather_rows(self, row_ids: np.ndarray) -> torch.Tensor:
        if self._reader is not None:
            n_tokens = 1 if row_ids.ndim == 1 else int(row_ids.shape[0])
            flat_idx = np.ascontiguousarray(row_ids.reshape(-1), dtype=np.int64)
            if flat_idx.size > 0 and (flat_idx.min() < 0 or flat_idx.max() >= self._reader_num_rows):
                raise IndexError(f"PLE row index out of range [0, {self._reader_num_rows}).")
            unique_idx, inverse = np.unique(flat_idx, return_inverse=True)
            n_unique = int(unique_idx.size)
            raw_rows = np.empty((n_unique, self._reader_row_bytes), dtype=np.uint8)
            reqs = [
                (self._reader_offset + int(r) * self._reader_row_bytes, self._reader_row_bytes, raw_rows[i])
                for i, r in enumerate(unique_idx)
            ]
            t0 = time.perf_counter()
            self._reader.read_batch(reqs)
            elapsed = time.perf_counter() - t0
            if self._stats_callback is not None:
                self._stats_callback(n_unique * self._reader_row_bytes, elapsed)
            if self._reader_type == _GGML_Q4_0:
                rows = dequantize_q4_0_rows(raw_rows, dtype=torch.float32)
            elif self._reader_type == _GGML_BF16:
                rows = torch.from_numpy(raw_rows.view(np.uint16)).view(torch.bfloat16)
            elif self._reader_type == _GGML_F16:
                rows = torch.from_numpy(raw_rows.view(np.float16))
            else:
                rows = torch.from_numpy(raw_rows.view(np.float32))
            return rows[torch.from_numpy(inverse)].reshape(n_tokens, self.embed_dim)

        if self._weight is None:
            raise RuntimeError(
                f"PLE table weight for layer {self.layer_idx} has not been set. Call model.set_ple_table(...) first."
            )
        n_tokens = 1 if row_ids.ndim == 1 else int(row_ids.shape[0])
        flat_idx = np.ascontiguousarray(row_ids.reshape(-1), dtype=np.int64)
        if isinstance(self._weight, torch.Tensor):
            rows = torch.index_select(self._weight, 0, torch.from_numpy(flat_idx))
            return rows.reshape(n_tokens, self.embed_dim)
        rows_np = np.ascontiguousarray(self._weight[flat_idx])
        rows = torch.from_numpy(rows_np).view(torch.bfloat16) if self._is_bf16_u16 else torch.from_numpy(rows_np)
        return rows.reshape(n_tokens, self.embed_dim)

    def lookup_prefill(self, token_ids: np.ndarray, prev_history: np.ndarray) -> torch.Tensor:
        return self.gather_rows(self.compute_row_ids_prefill(token_ids, prev_history))

    def lookup_decode(self, token_id: int, prev_history: np.ndarray) -> torch.Tensor:
        return self.gather_rows(self.compute_row_ids_decode(token_id, prev_history))


def _l2_norm(x: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    return x * torch.rsqrt((x * x).sum(dim=-1, keepdim=True) + eps)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def apply_rotary_pos_emb(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
    unsqueeze_dim: int | None = None,
) -> torch.Tensor:
    """Apply NeoX half-split partial rotary embeddings to the leading ``rotary_dim`` slice."""
    if unsqueeze_dim is not None:
        cos = cos.unsqueeze(unsqueeze_dim)
        sin = sin.unsqueeze(unsqueeze_dim)
    rotary_dim = cos.shape[-1]
    x_rope, x_nope = x[..., :rotary_dim], x[..., rotary_dim:]
    x_rope = (x_rope * cos) + (_rotate_half(x_rope) * sin)
    return torch.cat((x_rope, x_nope), dim=-1)


class RotaryEmbedding(nn.Module):
    """Interleaved partial RoPE for 1D text positions."""

    inv_freq: torch.Tensor

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.rotary_dim = config.rotary_dim
        self.rope_theta = config.rope_theta
        self.register_buffer("inv_freq", self._compute_inv_freq(torch.device("cpu")), persistent=False)

    def _compute_inv_freq(self, device: torch.device) -> torch.Tensor:
        return 1.0 / (
            self.rope_theta
            ** (torch.arange(0, self.rotary_dim, 2, device=device, dtype=torch.float32) / self.rotary_dim)
        )

    def _apply(self, fn: Callable[[torch.Tensor], torch.Tensor], recurse: bool = True) -> Self:
        super()._apply(fn, recurse=recurse)
        # Keep inverse frequencies in exact FP32 even when the model is cast to BF16.
        self.inv_freq = self._compute_inv_freq(self.inv_freq.device)
        return self

    def forward(self, position_ids: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = position_ids.to(torch.float32)[:, None] * self.inv_freq[None, :]
        cos = torch.cat((freqs.cos(), freqs.cos()), dim=-1).to(dtype)
        sin = torch.cat((freqs.sin(), freqs.sin()), dim=-1).to(dtype)
        return cos, sin


class RMSNorm(nn.Module):
    """Standard 1-centered RMSNorm with optional per-group normalization."""

    def __init__(self, hidden_size: int, group_size: int | None = None, eps: float = 1e-6) -> None:
        super().__init__()
        if group_size is not None and hidden_size % group_size != 0:
            raise ValueError(f"hidden_size ({hidden_size}) must be divisible by group_size ({group_size}).")
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.group_size = group_size
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        input_dtype = x.dtype
        normed = x.float()
        if self.group_size is not None:
            normed = normed.reshape(*normed.shape[:-1], -1, self.group_size)
        normed = normed * torch.rsqrt(normed.pow(2).mean(-1, keepdim=True) + self.eps)
        if self.group_size is not None:
            normed = normed.flatten(-2)
        return (normed * self.weight.float()).to(input_dtype)


class RMSNormGated(nn.Module):
    """1-centered RMSNorm followed by a sigmoid or SiLU output gate."""

    def __init__(self, hidden_size: int, eps: float = 1e-6, activation: str = "sigmoid") -> None:
        super().__init__()
        if activation not in {"sigmoid", "silu"}:
            raise ValueError(f"Unsupported activation: {activation!r}.")
        self.weight = nn.Parameter(torch.ones(hidden_size))
        self.eps = eps
        self.activation = activation

    def forward(self, hidden_states: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
        input_dtype = hidden_states.dtype
        normed = hidden_states.to(torch.float32)
        normed = normed * torch.rsqrt(normed.pow(2).mean(-1, keepdim=True) + self.eps)
        scaled = self.weight * normed.to(input_dtype)
        gate_f = gate.to(torch.float32)
        act = torch.sigmoid(gate_f) if self.activation == "sigmoid" else F.silu(gate_f)
        return (scaled * act).to(input_dtype)


class HyperConnection(nn.Module):
    """4-stream Hyper-connection mixer and residual injector."""

    def __init__(self, config: Qwen4Config, use_combine: bool = True) -> None:
        super().__init__()
        self.hc_count = config.hc_count
        self.hidden_size = config.hidden_size
        hc_hidden_size = config.hc_hidden_size
        self.hc_norm = RMSNorm(hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.input_mix_weight_down = nn.Linear(hc_hidden_size, config.hc_lowrank, bias=False)
        self.input_mix_weight_up = nn.Linear(config.hc_lowrank, hc_hidden_size, bias=False)
        self.block_inject_weight = nn.Linear(hc_hidden_size, self.hc_count, bias=False) if use_combine else None

    def forward(self, hyper_input: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        normed = self.hc_norm(hyper_input)
        lo = F.silu(self.input_mix_weight_down(normed).float() / self.hc_count)
        w_mix = torch.sigmoid(
            self.input_mix_weight_up(lo.to(_linear_dtype(self.input_mix_weight_up, hyper_input.dtype))).float()
        )
        w_mix = w_mix.unflatten(-1, (self.hc_count, self.hidden_size))
        mixed = (w_mix * normed.float().unflatten(-1, (self.hc_count, self.hidden_size))).mean(dim=-2)
        mixed_out = mixed.to(hyper_input.dtype)
        if self.block_inject_weight is None:
            return mixed_out
        inject = 2.0 * torch.sigmoid(self.block_inject_weight(normed).float() / self.hc_count)
        return mixed_out, inject

    def combine(self, hyper_input: torch.Tensor, sublayer_out: torch.Tensor, inject: torch.Tensor) -> torch.Tensor:
        injection = sublayer_out.float().unsqueeze(-2) * inject.unsqueeze(-1)
        return (hyper_input.float() + injection.flatten(-2)).to(hyper_input.dtype)


class GatedDeltaNet(nn.Module):
    """Linear-attention DeltaNet layer with causal depthwise conv1d and FP32 Recurrent state."""

    def __init__(self, config: Qwen4Config, *, ssm_out_gguf_v_order: bool = False) -> None:
        super().__init__()
        self.num_k_heads = config.linear_num_key_heads
        self.num_v_heads = config.linear_num_value_heads
        self.head_k_dim = config.linear_key_head_dim
        self.head_v_dim = config.linear_value_head_dim
        self.key_dim = config.linear_key_dim
        self.value_dim = config.linear_value_dim
        self.conv_dim = config.linear_conv_dim
        self.conv_kernel_size = config.linear_conv_kernel_dim
        self.v_per_k = config.linear_v_per_k
        self.ssm_out_gguf_v_order = ssm_out_gguf_v_order

        self.in_proj_qkv = nn.Linear(config.hidden_size, self.conv_dim, bias=False)
        self.in_proj_z = nn.Linear(config.hidden_size, self.value_dim, bias=False)
        self.in_proj_b = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)
        self.in_proj_a = nn.Linear(config.hidden_size, self.num_v_heads, bias=False)
        self.conv1d = nn.Conv1d(
            self.conv_dim,
            self.conv_dim,
            kernel_size=self.conv_kernel_size,
            groups=self.conv_dim,
            bias=False,
        )
        self.dt_bias = nn.Parameter(torch.ones(self.num_v_heads))
        # Canonical GGUF form: ssm_a = -exp(A_log)
        self.ssm_a = nn.Parameter(-torch.ones(self.num_v_heads))
        self.norm = RMSNormGated(self.head_v_dim, eps=config.rms_norm_eps, activation=config.output_gate_type)
        self.out_proj = nn.Linear(self.value_dim, config.hidden_size, bias=False)

    @staticmethod
    def _scan(
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        g: torch.Tensor,
        beta: torch.Tensor,
        recurrent_state: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Gated delta rule over the chunk. Returns ``(core_out, new_recurrent_state)``."""
        from .kernels import triton_deltanet_scan

        recurrent = recurrent_state.float().contiguous()
        return triton_deltanet_scan(q, k, v, g, beta, recurrent), recurrent

    def forward(self, hidden_states: torch.Tensor, state: DeltaNetState) -> torch.Tensor:
        seq_len = int(hidden_states.shape[0])
        mixed_qkv = self.in_proj_qkv(hidden_states).transpose(0, 1)
        z = self.in_proj_z(hidden_states).reshape(seq_len, self.num_v_heads, self.head_v_dim)
        b = self.in_proj_b(hidden_states)
        a = self.in_proj_a(hidden_states)

        conv_input = torch.cat([state.conv_state.to(mixed_qkv.dtype), mixed_qkv], dim=-1)
        if self.conv_kernel_size > 1:
            state.conv_state.copy_(conv_input[:, -(self.conv_kernel_size - 1) :].to(state.conv_state.dtype))
        conv_out = F.conv1d(
            conv_input.unsqueeze(0).to(self.conv1d.weight.dtype),
            self.conv1d.weight,
            bias=None,
            padding=0,
            groups=self.conv_dim,
        ).squeeze(0)
        mixed_qkv = F.silu(conv_out).to(hidden_states.dtype).transpose(0, 1)

        q, k, v = torch.split(mixed_qkv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
        q = q.reshape(seq_len, self.num_k_heads, self.head_k_dim)
        k = k.reshape(seq_len, self.num_k_heads, self.head_k_dim)
        v = v.reshape(seq_len, self.num_v_heads, self.head_v_dim)

        if self.v_per_k > 1:
            q = q.repeat_interleave(self.v_per_k, dim=1)
            k = k.repeat_interleave(self.v_per_k, dim=1)

        beta = torch.sigmoid(b).float()
        g = self.ssm_a.float() * F.softplus(a.float() + self.dt_bias.float())

        q_f = _l2_norm(q.float(), eps=1e-6) / (self.head_k_dim**0.5)
        k_f = _l2_norm(k.float(), eps=1e-6)
        v_f = v.float()

        core_out, recurrent = self._scan(q_f, k_f, v_f, g, beta, state.recurrent_state)
        state.recurrent_state.copy_(recurrent)

        normed = self.norm(
            core_out.to(hidden_states.dtype).reshape(-1, self.head_v_dim),
            z.reshape(-1, self.head_v_dim),
        )
        if self.ssm_out_gguf_v_order and self.v_per_k > 1:
            # GGUF ssm_out.weight stores V heads in (v_per_k, num_k_heads, head_v_dim) order along dim=1.
            normed = normed.reshape(seq_len, self.num_k_heads, self.v_per_k, self.head_v_dim).transpose(1, 2)
        return self.out_proj(normed.reshape(seq_len, self.value_dim))


class QSAIndexer(nn.Module):
    """Learned block-compressed indexer selecting causal KV tokens up to ``indexer_budget``."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.num_heads = config.indexer_n_heads
        self.head_dim = config.indexer_head_dim
        self.compress_ratio = config.indexer_compress_ratio
        self.group_budget = config.indexer_group_budget

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, config.indexer_kv_heads * self.head_dim, bias=False)
        self.q_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_layernorm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: SparseAttentionState,
        past_len: int,
    ) -> torch.Tensor:
        seq_len = int(hidden_states.shape[0])
        device = hidden_states.device
        ratio = self.compress_ratio
        total_len = past_len + seq_len

        q_idx = self.q_layernorm(self.q_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim))
        q_idx = apply_rotary_pos_emb(q_idx, cos, sin, unsqueeze_dim=1)
        k_raw = self.k_proj(hidden_states)

        past_groups = past_len // ratio
        tail_len = past_len % ratio
        total_groups = total_len // ratio
        new_complete = total_groups - past_groups

        if tail_len > 0:
            combined_k = torch.cat((state.tail_k[:tail_len].to(k_raw.dtype), k_raw), dim=0)
            combined_cos = torch.cat((state.tail_cos[:tail_len].to(cos.dtype), cos), dim=0)
            combined_sin = torch.cat((state.tail_sin[:tail_len].to(sin.dtype), sin), dim=0)
        else:
            combined_k, combined_cos, combined_sin = k_raw, cos, sin

        if new_complete > 0:
            n_used = new_complete * ratio
            k_blocks = combined_k[:n_used].view(new_complete, ratio, self.head_dim)
            k_mean = k_blocks.float().mean(dim=1).to(k_raw.dtype)
            k_normed = self.k_layernorm(k_mean)
            # Rotate pooled keys with the first token's RoPE phase in each block.
            cos_start = combined_cos[:n_used:ratio]
            sin_start = combined_sin[:n_used:ratio]
            k_rot = apply_rotary_pos_emb(k_normed, cos_start, sin_start)
            state.compressed_k_cache[past_groups:total_groups] = k_rot.to(state.compressed_k_cache.dtype)

        new_tail_len = total_len % ratio
        if new_tail_len > 0:
            tail_start = new_complete * ratio
            state.tail_k[:new_tail_len].copy_(combined_k[tail_start:].to(state.tail_k.dtype))
            state.tail_cos[:new_tail_len].copy_(combined_cos[tail_start:].to(state.tail_cos.dtype))
            state.tail_sin[:new_tail_len].copy_(combined_sin[tail_start:].to(state.tail_sin.dtype))

        query_counts = torch.arange(past_len + 1, total_len + 1, device=device, dtype=torch.long)
        complete_groups = query_counts // ratio
        offsets = torch.arange(ratio, device=device, dtype=torch.long)
        # Route -1 sentinel indices to an extra sink column so token 0 is never overwritten.
        mask = torch.zeros((seq_len, total_len + 1), dtype=torch.bool, device=device)

        if total_groups > 0:
            k_comp_t = state.compressed_k_cache[:total_groups].float().transpose(-1, -2)
            group_ids = torch.arange(total_groups, device=device, dtype=torch.long)
            k_sel = min(self.group_budget, total_groups)
            inv_sqrt_d = 1.0 / math.sqrt(self.head_dim)
            max_elems = 2 * 1024 * 1024
            q_tile = (
                seq_len
                if seq_len * self.num_heads * total_groups <= max_elems
                else max(1, min(128, max_elems // max(self.num_heads * total_groups, 1)))
            )
            for q0 in range(0, seq_len, q_tile):
                q1 = min(q0 + q_tile, seq_len)
                scores = torch.matmul(q_idx[q0:q1].float(), k_comp_t).relu().sum(dim=-2) * inv_sqrt_d
                scores = scores.masked_fill(
                    group_ids.unsqueeze(0) >= complete_groups[q0:q1].unsqueeze(1), float("-inf")
                )
                top_scores, top_groups = torch.topk(scores, k_sel, dim=-1)
                top_groups = top_groups.masked_fill(top_scores == float("-inf"), -1)
                sel = (top_groups.unsqueeze(-1) * ratio + offsets).flatten(-2).clamp_min(-1)
                if ratio > 1:
                    tail_tokens = complete_groups[q0:q1].unsqueeze(-1) * ratio + offsets[:-1]
                    tail_tokens = tail_tokens.masked_fill(tail_tokens >= query_counts[q0:q1].unsqueeze(-1), -1)
                    sel = torch.cat((sel, tail_tokens), dim=-1)
                if sel.shape[-1] > 0:
                    sink_idx = torch.where(sel >= 0, sel, total_len)
                    mask[q0:q1].scatter_(1, sink_idx, True)
        elif ratio > 1:
            tail_tokens = complete_groups.unsqueeze(-1) * ratio + offsets[:-1]
            tail_tokens = tail_tokens.masked_fill(tail_tokens >= query_counts.unsqueeze(-1), -1)
            if tail_tokens.shape[-1] > 0:
                sink_idx = torch.where(tail_tokens >= 0, tail_tokens, total_len)
                mask.scatter_(1, sink_idx, True)

        return mask[:, :total_len]


    def decode(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: SparseAttentionState,
        position: torch.Tensor,
        max_len: int,
    ) -> torch.Tensor:
        """One token's causal mask over ``max_len`` cache positions, with fixed shapes so a CUDA graph can record it.

        The token's position is a tensor, not a Python int: the tail buffer and the compressed key are written at
        indices computed from it, groups that are not complete yet are masked by position, and the top-k always runs
        over every group slot. Same selection as ``forward`` for a single token.
        """
        ratio = self.compress_ratio
        device = hidden_states.device
        num_slots = state.compressed_k_cache.shape[0]

        q_idx = self.q_layernorm(self.q_proj(hidden_states).view(1, self.num_heads, self.head_dim))
        q_idx = apply_rotary_pos_emb(q_idx, cos, sin, unsqueeze_dim=1)
        k_raw = self.k_proj(hidden_states)

        tail_slot = position % ratio
        state.tail_k.index_copy_(0, tail_slot, k_raw.to(state.tail_k.dtype))
        state.tail_cos.index_copy_(0, tail_slot, cos.to(state.tail_cos.dtype))
        state.tail_sin.index_copy_(0, tail_slot, sin.to(state.tail_sin.dtype))

        complete_groups = (position + 1) // ratio
        offsets = torch.arange(ratio, device=device, dtype=torch.long)
        mask = torch.zeros((1, max_len + 1), dtype=torch.bool, device=device)

        if num_slots > 0:
            # The group this token closes is stored; for any other token the slot is rewritten with its own contents.
            k_mean = state.tail_k.to(k_raw.dtype).float().mean(dim=0, keepdim=True).to(k_raw.dtype)
            k_rot = apply_rotary_pos_emb(
                self.k_layernorm(k_mean), state.tail_cos[:1].to(cos.dtype), state.tail_sin[:1].to(sin.dtype)
            )
            slot = (position // ratio).clamp(max=num_slots - 1)
            closes_group = (position + 1) % ratio == 0
            new_row = torch.where(
                closes_group[:, None], k_rot.to(state.compressed_k_cache.dtype), state.compressed_k_cache[slot]
            )
            state.compressed_k_cache.index_copy_(0, slot, new_row)

            scores = torch.matmul(q_idx.float(), state.compressed_k_cache.float().transpose(-1, -2)).relu().sum(dim=-2)
            scores = scores * (1.0 / math.sqrt(self.head_dim))
            group_ids = torch.arange(num_slots, device=device, dtype=torch.long)
            scores = scores.masked_fill(group_ids.unsqueeze(0) >= complete_groups.unsqueeze(1), float("-inf"))
            top_scores, top_groups = torch.topk(scores, min(self.group_budget, num_slots), dim=-1)
            top_groups = top_groups.masked_fill(top_scores == float("-inf"), -1)
            selected = (top_groups.unsqueeze(-1) * ratio + offsets).flatten(-2).clamp_min(-1)
            mask.scatter_(1, torch.where(selected >= 0, selected, max_len), True)

        if ratio > 1:
            tail_tokens = complete_groups.unsqueeze(-1) * ratio + offsets[:-1]
            tail_tokens = tail_tokens.masked_fill(tail_tokens >= (position + 1).unsqueeze(-1), -1)
            mask.scatter_(1, torch.where(tail_tokens >= 0, tail_tokens, max_len), True)
        return mask[:, :max_len]


class SparseAttention(nn.Module):
    """Qwen Sparse Attention (QSA) with interleaved Q/gate projection, QK norm, and output sigmoid gate."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.num_heads = config.num_attention_heads
        self.num_kv_heads = config.num_key_value_heads
        self.num_kv_groups = config.num_key_value_groups
        self.head_dim = config.head_dim
        self.scaling = self.head_dim**-0.5

        self.q_proj = nn.Linear(config.hidden_size, self.num_heads * self.head_dim * 2, bias=False)
        self.k_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(config.hidden_size, self.num_kv_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, config.hidden_size, bias=False)
        self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.indexer = QSAIndexer(config)

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: SparseAttentionState,
        past_len: int,
    ) -> torch.Tensor:
        seq_len = int(hidden_states.shape[0])
        total_len = past_len + seq_len

        q_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(seq_len, self.num_heads, self.head_dim * 2),
            2,
            dim=-1,
        )
        gate = gate.reshape(seq_len, self.num_heads * self.head_dim)

        q = self.q_norm(q_states).transpose(0, 1)
        k = self.k_norm(self.k_proj(hidden_states).view(seq_len, self.num_kv_heads, self.head_dim)).transpose(0, 1)
        v = self.v_proj(hidden_states).view(seq_len, self.num_kv_heads, self.head_dim).transpose(0, 1)

        q = apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=0)
        k = apply_rotary_pos_emb(k, cos, sin, unsqueeze_dim=0)

        state.k_cache[:, past_len:total_len, :].copy_(k.to(state.k_cache.dtype))
        state.v_cache[:, past_len:total_len, :].copy_(v.to(state.v_cache.dtype))
        k_all = state.k_cache[:, :total_len, :].to(q.dtype)
        v_all = state.v_cache[:, :total_len, :].to(q.dtype)

        mask = self.indexer(hidden_states, cos, sin, state, past_len)

        # Query groups sharing a KV head are folded into the row dimension, so batched matmuls read the KV cache
        # in place instead of broadcasting a copy of it per query group.
        q_grouped = q.view(self.num_kv_heads, self.num_kv_groups, seq_len, self.head_dim)
        k_t = k_all.transpose(-2, -1)

        max_attn_elems = 2 * 1024 * 1024
        q_chunk = (
            seq_len
            if self.num_heads * seq_len * total_len <= max_attn_elems
            else max(1, min(128, max_attn_elems // max(self.num_heads * total_len, 1)))
        )

        attn_out = (
            torch.empty((seq_len, self.num_heads, self.head_dim), dtype=q.dtype, device=q.device)
            if q_chunk < seq_len
            else None
        )
        single_out: torch.Tensor | None = None
        in_grad = torch.is_grad_enabled()
        for q0 in range(0, seq_len, q_chunk):
            q1 = min(q0 + q_chunk, seq_len)
            tile_len = q1 - q0
            q_rows = q_grouped[:, :, q0:q1, :].reshape(self.num_kv_heads, self.num_kv_groups * tile_len, self.head_dim)
            attn_weights = torch.bmm(q_rows, k_t).view(self.num_kv_heads, self.num_kv_groups, tile_len, total_len)
            attn_weights = attn_weights * self.scaling
            m_slice = ~mask[q0:q1].view(1, 1, tile_len, total_len)
            if in_grad:
                attn_weights = attn_weights.masked_fill(m_slice, float("-inf"))
            else:
                attn_weights.masked_fill_(m_slice, float("-inf"))
            attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
            del attn_weights, m_slice
            tile_out = (
                torch.bmm(attn_probs.view(self.num_kv_heads, self.num_kv_groups * tile_len, total_len), v_all)
                .reshape(self.num_heads, tile_len, self.head_dim)
                .transpose(0, 1)
            )
            del attn_probs
            if attn_out is not None:
                attn_out[q0:q1].copy_(tile_out)
                del tile_out
            else:
                single_out = tile_out.contiguous()

        del mask
        final_out = attn_out if attn_out is not None else single_out
        assert final_out is not None
        out_flat = final_out.reshape(seq_len, self.num_heads * self.head_dim) * torch.sigmoid(gate)
        return self.o_proj(out_flat)


    def decode(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: SparseAttentionState,
        position: torch.Tensor,
    ) -> torch.Tensor:
        """Attend one token over the whole KV cache with fixed shapes, so a CUDA graph can record and replay it.

        Keys and values are written at the position index, and cache slots past the token are masked out by the
        indexer, so nothing here depends on the Python value of the position.
        """
        max_len = int(state.k_cache.shape[1])
        q_states, gate = torch.chunk(
            self.q_proj(hidden_states).view(1, self.num_heads, self.head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(1, self.num_heads * self.head_dim)
        q = self.q_norm(q_states).transpose(0, 1)
        k = self.k_norm(self.k_proj(hidden_states).view(1, self.num_kv_heads, self.head_dim)).transpose(0, 1)
        v = self.v_proj(hidden_states).view(1, self.num_kv_heads, self.head_dim).transpose(0, 1)
        q = apply_rotary_pos_emb(q, cos, sin, unsqueeze_dim=0)
        k = apply_rotary_pos_emb(k, cos, sin, unsqueeze_dim=0)

        state.k_cache.index_copy_(1, position, k.to(state.k_cache.dtype))
        state.v_cache.index_copy_(1, position, v.to(state.v_cache.dtype))
        mask = self.indexer.decode(hidden_states, cos, sin, state, position, max_len)

        attn_weights = torch.bmm(
            q.view(self.num_kv_heads, self.num_kv_groups, self.head_dim),
            state.k_cache.to(q.dtype).transpose(-2, -1),
        )
        attn_weights = (attn_weights * self.scaling).masked_fill(~mask.view(1, 1, max_len), float("-inf"))
        attn_probs = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(q.dtype)
        attn_out = torch.bmm(attn_probs, state.v_cache.to(q.dtype)).reshape(self.num_heads, 1, self.head_dim)
        out_flat = attn_out.transpose(0, 1).reshape(1, self.num_heads * self.head_dim) * torch.sigmoid(gate)
        return self.o_proj(out_flat)


class MoEExperts(nn.Module):
    """Collection of Routed experts (SwiGLU gate/up/down triplets)."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.num_experts = config.num_experts
        self.hidden_size = config.hidden_size
        self.intermediate_size = config.moe_intermediate_size
        self.gate_proj: nn.Parameter | None = nn.Parameter(
            torch.empty(config.num_experts, config.moe_intermediate_size, config.hidden_size)
        )
        self.up_proj: nn.Parameter | None = nn.Parameter(
            torch.empty(config.num_experts, config.moe_intermediate_size, config.hidden_size)
        )
        self.down_proj: nn.Parameter | None = nn.Parameter(
            torch.empty(config.num_experts, config.hidden_size, config.moe_intermediate_size)
        )
        self._reader: BlockReader | None = None
        self._expert_offsets: list[ExpertOffset] = []
        self._scratch: dict[tuple[str, int, bool], torch.Tensor] = {}
        self._stats_callback: Callable[[int, float], None] | None = None

    def set_streaming(
        self,
        reader: BlockReader,
        expert_offsets: Sequence[ExpertOffset],
        *,
        scratch: dict[tuple[str, int, bool], torch.Tensor] | None = None,
        stats_callback: Callable[[int, float], None] | None = None,
    ) -> None:
        if len(expert_offsets) != self.num_experts:
            raise ValueError(f"Expected {self.num_experts} expert offsets, got {len(expert_offsets)}.")
        self.register_parameter("gate_proj", None)
        self.register_parameter("up_proj", None)
        self.register_parameter("down_proj", None)
        self._reader = reader
        self._expert_offsets = list(expert_offsets)
        self._scratch = {} if scratch is None else scratch
        self._stats_callback = stats_callback

    @staticmethod
    def _linear(x: torch.Tensor, w: QuantTensor, *, out_dtype: torch.dtype | None = None) -> torch.Tensor:
        return _triton_quant_linear(x, w, out_dtype=out_dtype)

    def _scratch_buf(self, slot: str, nbytes: int, pin: bool) -> torch.Tensor:
        key = (slot, nbytes, pin)
        buf = self._scratch.get(key)
        if buf is None:
            buf = host_empty(nbytes, pin=pin)
            self._scratch[key] = buf
        return buf

    def forward(
        self,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
    ) -> torch.Tensor:
        if self._reader is not None:
            out = torch.zeros_like(hidden_states, dtype=torch.float64)
            dev = hidden_states.device
            pin = dev.type == "cuda"
            for expert_idx in top_k_index.unique().tolist():
                loc = self._expert_offsets[expert_idx]
                gate_buf = self._scratch_buf("gate", loc.gate_bytes, pin)
                up_buf = self._scratch_buf("up", loc.up_bytes, pin)
                down_buf = self._scratch_buf("down", loc.down_bytes, pin)

                t0 = time.perf_counter()
                self._reader.read_batch(
                    [
                        (loc.gate_offset, loc.gate_bytes, gate_buf),
                        (loc.up_offset, loc.up_bytes, up_buf),
                        (loc.down_offset, loc.down_bytes, down_buf),
                    ]
                )
                elapsed = time.perf_counter() - t0
                if self._stats_callback is not None:
                    self._stats_callback(loc.gate_bytes + loc.up_bytes + loc.down_bytes, elapsed)

                gate_qt = QuantTensor.from_raw(
                    gate_buf, loc.gate_quant_type, self.intermediate_size, self.hidden_size, device=dev
                )
                up_qt = QuantTensor.from_raw(
                    up_buf, loc.up_quant_type, self.intermediate_size, self.hidden_size, device=dev
                )
                down_qt = QuantTensor.from_raw(
                    down_buf, loc.down_quant_type, self.hidden_size, self.intermediate_size, device=dev
                )

                token_idx, slot_idx = torch.where(top_k_index == expert_idx)
                x_e = hidden_states[token_idx]
                g = self._linear(x_e, gate_qt, out_dtype=torch.float32)
                u = self._linear(x_e, up_qt, out_dtype=torch.float32)
                expert_out = self._linear(F.silu(g) * u, down_qt, out_dtype=torch.float32)
                weighted = expert_out * top_k_weights[token_idx, slot_idx, None].float()
                out.index_add_(0, token_idx, weighted.double())
                del gate_qt, up_qt, down_qt
            return out.to(hidden_states.dtype)

        assert self.gate_proj is not None and self.up_proj is not None and self.down_proj is not None
        out = torch.zeros_like(hidden_states, dtype=torch.float64)
        for expert_idx in top_k_index.unique().tolist():
            token_idx, slot_idx = torch.where(top_k_index == expert_idx)
            x_e = hidden_states[token_idx]
            h = F.silu(F.linear(x_e, self.gate_proj[expert_idx])) * F.linear(x_e, self.up_proj[expert_idx])
            expert_out = F.linear(h, self.down_proj[expert_idx])
            weighted = expert_out * top_k_weights[token_idx, slot_idx, None]
            out.index_add_(0, token_idx, weighted.double())
        return out.to(hidden_states.dtype)


class SharedExpert(nn.Module):
    """Single shared SwiGLU expert executed on every token."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.shared_expert_intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.shared_expert_intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.shared_expert_intermediate_size, config.hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class MoEBlock(nn.Module):
    """256-expert top-8 softmax router plus gated shared expert."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.top_k = config.num_experts_per_tok
        self.norm_topk_prob = config.norm_topk_prob
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        self.experts = MoEExperts(config)
        self.shared_expert = SharedExpert(config)
        self.shared_expert_gate = nn.Linear(config.hidden_size, 1, bias=False)

    def route(self, hidden_states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        router_logits = self.gate(hidden_states.to(_linear_dtype(self.gate, hidden_states.dtype)))
        router_probs = F.softmax(router_logits, dim=-1, dtype=torch.float32)
        top_weights, top_indices = torch.topk(router_probs, self.top_k, dim=-1)
        if self.norm_topk_prob:
            top_weights = top_weights / top_weights.sum(dim=-1, keepdim=True)
        return top_weights.to(router_logits.dtype), top_indices

    def add_shared_expert(self, hidden_states: torch.Tensor, routed_out: torch.Tensor) -> torch.Tensor:
        """Add the gated shared expert's output to the routed experts' sum."""
        shared_out = self.shared_expert(hidden_states)
        shared_gate = torch.sigmoid(
            self.shared_expert_gate(hidden_states.to(_linear_dtype(self.shared_expert_gate, hidden_states.dtype)))
        )
        return routed_out + (shared_gate * shared_out).to(hidden_states.dtype)

    def forward(
        self,
        hidden_states: torch.Tensor,
        *,
        residency: ResidencyManager | None = None,
        layer_idx: int | None = None,
    ) -> torch.Tensor:
        top_weights, top_indices = self.route(hidden_states)

        if residency is not None and layer_idx is not None:
            down_qt = (
                self.experts._expert_offsets[0].down_quant_type
                if self.experts._expert_offsets
                else residency.expert_offsets[(layer_idx, 0)].down_quant_type
            )
            routed_out = residency.execute_prefill(layer_idx, hidden_states, top_indices, top_weights, down_qt)
        else:
            routed_out = self.experts(hidden_states, top_indices, top_weights)
        return self.add_shared_expert(hidden_states, routed_out)


class PLELayer(nn.Module):
    """Per-Layer N-gram Embedding projection, per-stream gating, and dilated causal conv1d mixer."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        assert config.ple_embed_dim is not None
        self.hidden_size = config.hidden_size
        self.hc_count = config.hc_count
        self.hc_hidden_size = config.hc_hidden_size
        self.conv_dilation = config.ple_conv_dilation
        self.conv_history_len = config.ple_conv_history_len

        self.key_proj = nn.Linear(config.ple_embed_dim, self.hc_hidden_size, bias=False)
        self.value_proj = nn.Linear(config.ple_embed_dim, self.hidden_size, bias=False)
        self.norm_key = RMSNorm(self.hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_query = RMSNorm(self.hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.norm_conv = RMSNorm(self.hc_hidden_size, group_size=self.hidden_size, eps=config.rms_norm_eps)
        self.conv1d = nn.Conv1d(
            self.hc_hidden_size,
            self.hc_hidden_size,
            kernel_size=config.ple_conv_kernel_size,
            groups=self.hc_hidden_size,
            dilation=self.conv_dilation,
            bias=False,
        )

    def forward(
        self,
        hidden_states: torch.Tensor,
        ple_embedding: torch.Tensor,
        conv_state: torch.Tensor,
    ) -> torch.Tensor:
        emb = ple_embedding.to(_linear_dtype(self.key_proj, hidden_states.dtype))
        key_normed = self.norm_key(self.key_proj(emb)).unflatten(-1, (self.hc_count, self.hidden_size))
        value = self.value_proj(emb)
        query_normed = self.norm_query(hidden_states).unflatten(-1, (self.hc_count, self.hidden_size))

        gate = (key_normed.float() * query_normed.float()).sum(dim=-1, keepdim=True) / math.sqrt(self.hidden_size)
        gate = gate.abs().clamp_min(1e-6).sqrt() * gate.sign()
        gated_value = (torch.sigmoid(gate) * value.float().unsqueeze(-2)).to(hidden_states.dtype).flatten(-2)
        gated_value_normed = self.norm_conv(gated_value)

        x = gated_value_normed.transpose(0, 1)
        conv_input = torch.cat([conv_state.to(x.dtype), x], dim=-1)
        if self.conv_history_len > 0:
            conv_state.copy_(conv_input[:, -self.conv_history_len :].to(conv_state.dtype))
        conv_out = F.conv1d(
            conv_input.unsqueeze(0).to(self.conv1d.weight.dtype),
            self.conv1d.weight,
            bias=None,
            padding=0,
            dilation=self.conv_dilation,
            groups=self.hc_hidden_size,
        ).squeeze(0)
        conv_out = F.silu(conv_out).to(hidden_states.dtype).transpose(0, 1)
        return gated_value + conv_out


class DecoderLayer(nn.Module):
    """Single Qwen4 decoder layer with 4-stream Hyper-connections around attention and MoE."""

    linear_attn: GatedDeltaNet
    self_attn: SparseAttention

    def __init__(self, config: Qwen4Config, layer_idx: int) -> None:
        super().__init__()
        self.is_linear = config.is_linear_layer(layer_idx)
        self.ple = PLELayer(config) if config.is_ple_layer(layer_idx) else None
        self.attn_hyper_connection = HyperConnection(config, use_combine=True)
        if self.is_linear:
            self.linear_attn = GatedDeltaNet(config)
        else:
            self.self_attn = SparseAttention(config)
        self.mlp_hyper_connection = HyperConnection(config, use_combine=True)
        self.mlp = MoEBlock(config)

    def before_experts(
        self,
        hidden_states: torch.Tensor,
        state: DeltaNetState | SparseAttentionState,
        attend: Callable[[SparseAttention, torch.Tensor], torch.Tensor],
        ple_embedding: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run PLE and the attention half of the layer.

        Returns the hidden states after attention plus the routed experts' input and the MLP Hyper-connection inject.
        ``attend`` runs this layer's Sparse-attention module: prompt processing and decoding differ only there.
        """
        if self.ple is not None:
            if ple_embedding is None or not isinstance(state, DeltaNetState) or state.ple_conv_state is None:
                raise ValueError("PLE layer requires ple_embedding and DeltaNetState.ple_conv_state.")
            hidden_states = hidden_states + self.ple(hidden_states, ple_embedding, state.ple_conv_state)

        attn_hc = self.attn_hyper_connection(hidden_states)
        assert isinstance(attn_hc, tuple)
        attn_in, attn_inject = attn_hc
        if isinstance(state, DeltaNetState):
            attn_out = self.linear_attn(attn_in, state)
        else:
            attn_out = attend(self.self_attn, attn_in)
        hidden_states = self.attn_hyper_connection.combine(hidden_states, attn_out, attn_inject)

        mlp_hc = self.mlp_hyper_connection(hidden_states)
        assert isinstance(mlp_hc, tuple)
        mlp_in, mlp_inject = mlp_hc
        return hidden_states, mlp_in, mlp_inject

    def forward(
        self,
        hidden_states: torch.Tensor,
        cos: torch.Tensor,
        sin: torch.Tensor,
        state: DeltaNetState | SparseAttentionState,
        past_len: int,
        ple_embedding: torch.Tensor | None = None,
        *,
        layer_idx: int | None = None,
        residency: ResidencyManager | None = None,
    ) -> torch.Tensor:
        hidden_states, mlp_in, mlp_inject = self.before_experts(
            hidden_states,
            state,
            lambda attention, x: attention(x, cos, sin, cast(SparseAttentionState, state), past_len),
            ple_embedding,
        )
        mlp_out = self.mlp(mlp_in, residency=residency, layer_idx=layer_idx)
        return self.mlp_hyper_connection.combine(hidden_states, mlp_out, mlp_inject)


class Qwen4Model(nn.Module):
    """PyTorch ``qwen4_moe_text`` causal language model."""

    def __init__(self, config: Qwen4Config) -> None:
        super().__init__()
        self.config = config
        self.embed_tokens: nn.Module = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList([DecoderLayer(config, i) for i in range(config.num_hidden_layers)])
        self.rotary_emb = RotaryEmbedding(config)
        self.hyper_connection_mixer = HyperConnection(config, use_combine=False)
        self.lm_head: nn.Module = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.ple_tables: dict[int, PLETable] = {
            layer_idx: PLETable.from_config(config, layer_idx=layer_idx, ple_layer_index=ple_idx)
            for ple_idx, layer_idx in enumerate(config.ple_layer_indices)
        }
        self.expert_offsets: dict[tuple[int, int], ExpertOffset] = {}
        # Per layer: file offset of its routed expert matrices modulo 4 KiB (shared by every expert).
        self.expert_head_offsets: dict[int, int] = {}
        self._block_readers: list[BlockReader] = []
        self._from_gguf = False
        self._default_residency = True
        self.vram_backbone_bytes = 0
        self.vram_q5_fold_delta_bytes = 0
        self._nvme_bytes_read = 0
        self._nvme_read_seconds = 0.0

    @property
    def device(self) -> torch.device:
        if isinstance(self.embed_tokens, CPUTokenEmbedding):
            return self.embed_tokens.out_device
        weight = getattr(self.embed_tokens, "weight", None)
        assert isinstance(weight, torch.Tensor)
        return weight.device

    @property
    def dtype(self) -> torch.dtype:
        if isinstance(self.embed_tokens, CPUTokenEmbedding):
            return self.embed_tokens.out_dtype
        weight = getattr(self.embed_tokens, "weight", None)
        assert isinstance(weight, torch.Tensor)
        return weight.dtype

    def _record_nvme_read(self, nbytes: int, seconds: float) -> None:
        self._nvme_bytes_read += nbytes
        self._nvme_read_seconds += seconds

    def attach_block_reader(self, reader: BlockReader) -> None:
        if reader not in self._block_readers:
            self._block_readers.append(reader)

    def close(self) -> None:
        """Close any attached ``O_DIRECT`` ``BlockReader`` instances."""
        for reader in self._block_readers:
            reader.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def set_ple_table(self, weight: torch.Tensor | np.ndarray, layer_idx: int | None = None) -> None:
        """Attach a CPU-backed PLE table weight for the target decoder layer."""
        if not self.ple_tables:
            raise ValueError("Cannot attach PLE table: config has no ple_layer_ids enabled.")
        if layer_idx is None:
            if len(self.ple_tables) != 1:
                raise ValueError("layer_idx must be specified when multiple PLE layers are configured.")
            layer_idx = next(iter(self.ple_tables))
        if layer_idx not in self.ple_tables:
            raise ValueError(f"Layer {layer_idx} is not a configured PLE layer: {sorted(self.ple_tables)}.")
        self.ple_tables[layer_idx].set_weight(weight)

    def _eval_lm_head(self, reduced: torch.Tensor, *, offload_to_cpu: bool = False) -> torch.Tensor:
        rows = int(reduced.shape[0])
        vocab_size = self.config.vocab_size
        row_bytes = vocab_size * reduced.dtype.itemsize
        max_tile_bytes = 16 * 1024 * 1024
        if not offload_to_cpu and rows * row_bytes <= max_tile_bytes:
            logits: torch.Tensor = self.lm_head(reduced)
            return logits
        out_device = torch.device("cpu") if offload_to_cpu else reduced.device
        out = torch.empty((rows, vocab_size), dtype=reduced.dtype, device=out_device)
        row_tile = max(1, max_tile_bytes // max(row_bytes, 1))
        for start in range(0, rows, row_tile):
            end = min(start + row_tile, rows)
            tile_logits: torch.Tensor = self.lm_head(reduced[start:end])
            out[start:end].copy_(tile_logits.to(device=out_device))
        return out

    def forward(
        self,
        token_ids: torch.Tensor,
        state: Qwen4State,
        ple_embeddings: dict[int, torch.Tensor] | torch.Tensor | None = None,
        *,
        residency: ResidencyManager | None = None,
        return_last_only: bool = False,
        compute_logits: bool = True,
        offload_logits_to_cpu: bool = False,
    ) -> torch.Tensor:
        past_len = state.seq_len
        seq_len = int(token_ids.shape[0])
        x = self.embed_tokens(token_ids)

        if self.config.has_ple:
            if ple_embeddings is None:
                raise ValueError("ple_embeddings must be provided when PLE layers are enabled.")
            if isinstance(ple_embeddings, torch.Tensor):
                if len(self.ple_tables) != 1:
                    raise ValueError(
                        f"Expected dict mapping layer_idx -> tensor for {len(self.ple_tables)} PLE layers."
                    )
                ple_map = {next(iter(self.ple_tables)): ple_embeddings}
            else:
                ple_map = ple_embeddings

            expected_shape = (seq_len, self.config.ple_embed_dim)
            for layer_idx in self.ple_tables:
                if layer_idx not in ple_map:
                    raise ValueError(f"Missing PLE embedding for layer {layer_idx}.")
                ple_emb = ple_map[layer_idx]
                if ple_emb.shape != expected_shape:
                    raise ValueError(
                        f"Expected PLE embedding shape {expected_shape} for layer {layer_idx}, "
                        f"got {tuple(ple_emb.shape)}."
                    )
                if ple_emb.device != x.device:
                    raise ValueError(
                        f"PLE embedding for layer {layer_idx} must be on {x.device}, got {ple_emb.device}."
                    )
        else:
            ple_map = {}

        position_ids = torch.arange(past_len, past_len + seq_len, device=x.device, dtype=torch.long)
        cos, sin = self.rotary_emb(position_ids, dtype=x.dtype)

        hidden_states = x.repeat(1, self.config.hc_count)
        for layer_idx, layer in enumerate(self.layers):
            hidden_states = layer(
                hidden_states,
                cos,
                sin,
                state.layer_states[layer_idx],
                past_len,
                ple_embedding=ple_map.get(layer_idx),
                layer_idx=layer_idx,
                residency=residency,
            )
        reduced = self.hyper_connection_mixer(hidden_states)
        assert isinstance(reduced, torch.Tensor)
        if not compute_logits:
            logits = torch.empty((0, self.config.vocab_size), dtype=reduced.dtype, device=reduced.device)
        elif return_last_only:
            logits = self.lm_head(reduced[-1:])
        else:
            logits = self._eval_lm_head(reduced, offload_to_cpu=offload_logits_to_cpu)
        state.advance(seq_len)
        return logits
