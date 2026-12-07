"""Stateful inference engine exposing the prefill / decode_step / reset / stats seam."""

from __future__ import annotations

import resource
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
import torch

from .loader import DEFAULT_VRAM_RESERVE_BYTES, VRAMBudget, check_vram_budget, resolve_max_seq_len
from .model import Qwen4Model
from .state import Qwen4State, state_vram_bytes


@dataclass
class EngineStats:
    """Execution telemetry and Residency tier hit/miss statistics."""

    prefill_tokens: int = 0
    decode_tokens: int = 0
    prefill_seconds: float = 0.0
    decode_seconds: float = 0.0
    vram_hits: int = 0
    ram_hits: int = 0
    nvme_misses: int = 0
    nvme_bytes_read: int = 0
    nvme_read_seconds: float = 0.0
    prefetch_issued: int = 0
    prefetch_hits: int = 0
    peak_vram_bytes: int = 0
    peak_rss_bytes: int = 0

    @property
    def prefill_tok_s(self) -> float:
        return self.prefill_tokens / self.prefill_seconds if self.prefill_seconds > 0.0 else 0.0

    @property
    def decode_tok_s(self) -> float:
        return self.decode_tokens / self.decode_seconds if self.decode_seconds > 0.0 else 0.0

    @property
    def total_expert_lookups(self) -> int:
        return self.vram_hits + self.ram_hits + self.nvme_misses

    @property
    def vram_hit_rate(self) -> float:
        total = self.total_expert_lookups
        return self.vram_hits / total if total > 0 else 0.0

    @property
    def ram_hit_rate(self) -> float:
        total = self.total_expert_lookups
        return self.ram_hits / total if total > 0 else 0.0

    @property
    def nvme_miss_rate(self) -> float:
        total = self.total_expert_lookups
        return self.nvme_misses / total if total > 0 else 0.0

    @property
    def nvme_gb_s(self) -> float:
        return (self.nvme_bytes_read / 1e9) / self.nvme_read_seconds if self.nvme_read_seconds > 0.0 else 0.0


class Engine:
    """Single-sequence inference engine managing mutable state across prefill and decode."""

    def __init__(
        self,
        model: Qwen4Model,
        max_seq_len: int | None = None,
        kv_dtype: torch.dtype | None = None,
        *,
        vram_budget_bytes: int | None = None,
        reserve_bytes: int = DEFAULT_VRAM_RESERVE_BYTES,
    ) -> None:
        self.model = model.eval()
        self.config = model.config
        self.device = model.device
        self.dtype = model.dtype
        resolved_max_seq_len = resolve_max_seq_len(self.config, max_seq_len)
        self._reserve_bytes = reserve_bytes
        self._check_budget(
            resolved_max_seq_len,
            kv_dtype=kv_dtype,
            vram_budget_bytes=vram_budget_bytes,
            reserve_bytes=reserve_bytes,
        )
        self.state = Qwen4State.allocate(
            config=self.config,
            max_seq_len=resolved_max_seq_len,
            device=self.device,
            dtype=self.dtype,
            kv_dtype=kv_dtype,
        )
        self._stats = EngineStats()
        self._nvme_bytes_offset = model._nvme_bytes_read
        self._nvme_seconds_offset = model._nvme_read_seconds

    def _check_budget(
        self,
        max_seq_len: int,
        *,
        kv_dtype: torch.dtype | None,
        vram_budget_bytes: int | None,
        reserve_bytes: int,
    ) -> None:
        if vram_budget_bytes is None and not (self.device.type == "cuda" and self.model._from_gguf):
            return
        resolved_kv = self.dtype if kv_dtype is None else kv_dtype
        recurrent_b, kv_b = state_vram_bytes(self.config, max_seq_len, dtype=self.dtype, kv_dtype=resolved_kv)
        budget = VRAMBudget(
            backbone_bytes=self.model.vram_backbone_bytes,
            q5_fold_delta_bytes=self.model.vram_q5_fold_delta_bytes,
            recurrent_state_bytes=recurrent_b,
            kv_cache_bytes=kv_b,
            reserve_bytes=reserve_bytes,
            max_seq_len=max_seq_len,
            kv_dtype=resolved_kv,
        )
        check_vram_budget(
            budget,
            device=self.device,
            vram_budget_bytes=vram_budget_bytes,
            already_allocated_backbone=True,
        )

    def allocate_state(
        self,
        max_seq_len: int,
        kv_dtype: torch.dtype | None = None,
        *,
        vram_budget_bytes: int | None = None,
    ) -> Qwen4State:
        """Allocate and attach a fresh ``Qwen4State`` for this engine."""
        self._check_budget(
            max_seq_len,
            kv_dtype=kv_dtype,
            vram_budget_bytes=vram_budget_bytes,
            reserve_bytes=self._reserve_bytes,
        )
        self.state = Qwen4State.allocate(
            config=self.config,
            max_seq_len=max_seq_len,
            device=self.device,
            dtype=self.dtype,
            kv_dtype=kv_dtype,
        )
        return self.state

    def reset(self) -> None:
        """Reset Recurrent state, KV cache, sequence position, and telemetry."""
        self.state.reset()
        self._stats = EngineStats()
        self._nvme_bytes_offset = self.model._nvme_bytes_read
        self._nvme_seconds_offset = self.model._nvme_read_seconds

    def stats(self) -> EngineStats:
        """Return a snapshot of execution timings, hit/miss counts, and peak memory usage."""
        peak_vram = (
            int(torch.cuda.max_memory_allocated(self.device))
            if self.device.type == "cuda" and torch.cuda.is_available()
            else 0
        )
        peak_rss = int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * 1024
        return replace(
            self._stats,
            nvme_bytes_read=self.model._nvme_bytes_read - self._nvme_bytes_offset,
            nvme_read_seconds=self.model._nvme_read_seconds - self._nvme_seconds_offset,
            peak_vram_bytes=peak_vram,
            peak_rss_bytes=peak_rss,
        )

    def close(self) -> None:
        """Close underlying ``BlockReader`` resources attached to the model."""
        self.model.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _prepare_prefill_tokens(
        self, token_ids: Sequence[int] | torch.Tensor
    ) -> tuple[torch.Tensor, np.ndarray | None]:
        vocab_size = self.config.vocab_size
        if isinstance(token_ids, torch.Tensor):
            if (
                token_ids.ndim != 1
                or token_ids.dtype == torch.bool
                or token_ids.is_floating_point()
                or token_ids.is_complex()
            ):
                raise ValueError(
                    f"token_ids tensor must be 1D integer, got shape={tuple(token_ids.shape)}, dtype={token_ids.dtype}."
                )
            if token_ids.numel() == 0:
                raise ValueError("token_ids must be non-empty.")
            ids_long = token_ids.to(dtype=torch.long)
            if ids_long.device.type == "cpu":
                cpu_arr = np.ascontiguousarray(ids_long.numpy(), dtype=np.int64)
                if cpu_arr.min() < 0 or cpu_arr.max() >= vocab_size:
                    raise ValueError(f"token_ids must lie in [0, {vocab_size}).")
                return ids_long.to(device=self.device), cpu_arr if self.config.has_ple else None
            ids = ids_long.to(device=self.device)
            if bool(((ids < 0) | (ids >= vocab_size)).any().item()):
                raise ValueError(f"token_ids must lie in [0, {vocab_size}).")
            cpu_np: np.ndarray | None = (
                np.ascontiguousarray(ids.cpu().numpy(), dtype=np.int64) if self.config.has_ple else None
            )
            return ids, cpu_np

        if isinstance(token_ids, (str, bytes)) or not isinstance(token_ids, Sequence):
            raise ValueError("token_ids must be a 1D sequence of integer token IDs or a 1D integer tensor.")
        if len(token_ids) == 0:
            raise ValueError("token_ids must be non-empty.")

        validated: list[int] = []
        for tok in token_ids:
            if not isinstance(tok, int) or isinstance(tok, bool):
                raise ValueError(f"Each token ID must be an int (not bool), got {type(tok).__name__}.")
            if not 0 <= tok < vocab_size:
                raise ValueError(f"Token ID {tok} out of range [0, {vocab_size}).")
            validated.append(tok)
        seq_np: np.ndarray | None = np.asarray(validated, dtype=np.int64) if self.config.has_ple else None
        return torch.tensor(validated, dtype=torch.long, device=self.device), seq_np

    def _validate_single_token(self, token_id: int | torch.Tensor) -> int:
        vocab_size = self.config.vocab_size
        if isinstance(token_id, torch.Tensor):
            if (
                token_id.dtype == torch.bool
                or token_id.is_floating_point()
                or token_id.is_complex()
                or not (token_id.ndim == 0 or (token_id.ndim == 1 and token_id.numel() == 1))
            ):
                raise ValueError(
                    "token_id tensor must be a scalar or 1-element integer tensor, "
                    f"got shape={tuple(token_id.shape)}, dtype={token_id.dtype}."
                )
            tok = int(token_id.item())
        elif isinstance(token_id, int) and not isinstance(token_id, bool):
            tok = token_id
        else:
            raise ValueError(f"token_id must be an int (not bool), got {type(token_id).__name__}.")

        if not 0 <= tok < vocab_size:
            raise ValueError(f"Token ID {tok} out of range [0, {vocab_size}).")
        return tok

    @torch.inference_mode()
    def prefill(self, token_ids: Sequence[int] | torch.Tensor) -> torch.Tensor:
        """Process a prompt token sequence and return logits of shape ``(T, vocab_size)``."""
        ids, cpu_tokens = self._prepare_prefill_tokens(token_ids)
        seq_len = int(ids.shape[0])
        if self.state.seq_len + seq_len > self.state.max_seq_len:
            raise ValueError(
                f"Prefill of {seq_len} tokens at seq_len={self.state.seq_len} "
                f"exceeds max_seq_len={self.state.max_seq_len}."
            )
        t0 = time.perf_counter()
        ple_embeddings: dict[int, torch.Tensor] | None = None
        next_history: np.ndarray | None = None
        if self.config.has_ple:
            assert cpu_tokens is not None
            if self.state.ple_token_history is None:
                raise RuntimeError("PLE token history has not been allocated in Qwen4State.")
            prev_history = self.state.ple_token_history.numpy()
            ple_embeddings = {
                layer_idx: table.lookup_prefill(cpu_tokens, prev_history).to(device=self.device, dtype=self.dtype)
                for layer_idx, table in self.model.ple_tables.items()
            }
            ctx_len = self.config.ple_context_len
            next_history = np.concatenate((prev_history, cpu_tokens))[-ctx_len:] if ctx_len > 0 else prev_history

        logits = self.model(ids, self.state, ple_embeddings=ple_embeddings)
        if next_history is not None and self.state.ple_token_history is not None:
            self.state.ple_token_history.copy_(torch.from_numpy(np.ascontiguousarray(next_history)))
        self._stats.prefill_seconds += time.perf_counter() - t0
        self._stats.prefill_tokens += seq_len
        return logits

    @torch.inference_mode()
    def decode_step(self, token_id: int | torch.Tensor) -> torch.Tensor:
        """Process one token and return next-token logits of shape ``(vocab_size,)``."""
        tok = self._validate_single_token(token_id)
        if self.state.seq_len + 1 > self.state.max_seq_len:
            raise ValueError(
                f"Decode at seq_len={self.state.seq_len} exceeds max_seq_len={self.state.max_seq_len}."
            )
        t0 = time.perf_counter()
        ple_embeddings: dict[int, torch.Tensor] | None = None
        next_history: np.ndarray | None = None
        if self.config.has_ple:
            if self.state.ple_token_history is None:
                raise RuntimeError("PLE token history has not been allocated in Qwen4State.")
            prev_history = self.state.ple_token_history.numpy()
            ple_embeddings = {
                layer_idx: table.lookup_decode(tok, prev_history).to(device=self.device, dtype=self.dtype)
                for layer_idx, table in self.model.ple_tables.items()
            }
            ctx_len = self.config.ple_context_len
            if ctx_len > 1:
                next_history = np.empty((ctx_len,), dtype=np.int64)
                next_history[:-1] = prev_history[1:]
                next_history[-1] = tok
            elif ctx_len == 1:
                next_history = np.array([tok], dtype=np.int64)
            else:
                next_history = prev_history

        ids = torch.tensor([tok], dtype=torch.long, device=self.device)
        logits = self.model(ids, self.state, ple_embeddings=ple_embeddings)[0]
        if next_history is not None and self.state.ple_token_history is not None:
            self.state.ple_token_history.copy_(torch.from_numpy(next_history))
        self._stats.decode_seconds += time.perf_counter() - t0
        self._stats.decode_tokens += 1
        return logits
