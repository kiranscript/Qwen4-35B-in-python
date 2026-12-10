"""Stateful inference engine exposing the prefill / decode_step / reset / stats seam."""

from __future__ import annotations

import resource
import time
from collections.abc import Sequence
from dataclasses import dataclass, replace
from typing import Self

import numpy as np
import torch

from .graphs import DecodeGraphs
from .loader import VRAMBudget, check_vram_budget, resolve_max_seq_len
from .model import Qwen4Model
from .residency import (
    DEFAULT_DECAY_HALF_LIFE_TOKENS,
    DEFAULT_PREFETCH_K,
    DEFAULT_RAM_RESERVE_BYTES,
    DEFAULT_VRAM_RESERVE_BYTES,
    ResidencyManager,
)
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

    @property
    def prefetch_hit_rate(self) -> float:
        return self.prefetch_hits / self.prefetch_issued if self.prefetch_issued > 0 else 0.0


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
        residency: bool | None = None,
        vram_cache_mb: float | None = None,
        ram_cache_mb: float | None = None,
        prefetch: bool = True,
        prefetch_k: int = DEFAULT_PREFETCH_K,
        ram_reserve_bytes: int = DEFAULT_RAM_RESERVE_BYTES,
        ram_budget_bytes: int | None = None,
        spare_slots: int | None = None,
        decay_half_life: float = DEFAULT_DECAY_HALF_LIFE_TOKENS,
    ) -> None:
        self.model = model.eval()
        self.config = model.config
        self.device = model.device
        self.dtype = model.dtype
        resolved_max_seq_len = resolve_max_seq_len(self.config, max_seq_len)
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
        # ``residency=False`` runs without an expert cache, which only the tests' eager reference can do.
        enabled = self.model._default_residency if residency is None else residency
        self.residency: ResidencyManager | None = None
        if enabled and model.expert_offsets and model._block_readers:
            cache_budget: int | None = None
            if vram_budget_bytes is not None:
                rec_b, kv_b = state_vram_bytes(self.config, resolved_max_seq_len, self.dtype, kv_dtype)
                used = model.vram_backbone_bytes + model.vram_q5_fold_delta_bytes + rec_b + kv_b
                cache_budget = max(0, vram_budget_bytes - used)
            self.residency = ResidencyManager(
                self.config,
                model.expert_offsets,
                model._block_readers[0],
                device=self.device,
                vram_cache_mb=vram_cache_mb,
                ram_cache_mb=ram_cache_mb,
                prefetch=prefetch,
                prefetch_k=prefetch_k,
                spare_slots=spare_slots,
                decay_half_life=decay_half_life,
                vram_reserve_bytes=reserve_bytes,
                ram_reserve_bytes=ram_reserve_bytes,
                vram_budget_bytes=cache_budget,
                ram_budget_bytes=ram_budget_bytes,
                stats_callback=model._record_nvme_read,
            )
        elif residency:
            raise ValueError("Residency requires a GGUF-backed model with expert_offsets and BlockReader.")
        self._stats = EngineStats()
        self._nvme_bytes_offset = model._nvme_bytes_read
        self._nvme_seconds_offset = model._nvme_read_seconds
        self._graphs: DecodeGraphs | None = None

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

    def reset(self) -> None:
        """Reset Recurrent state, KV cache, sequence position, and telemetry."""
        self.state.reset()
        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats(self.device)
        if self.residency is not None:
            self.residency.reset()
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
        res = self.residency
        return replace(
            self._stats,
            vram_hits=res.vram_hits if res is not None else self._stats.vram_hits,
            ram_hits=res.ram_hits if res is not None else self._stats.ram_hits,
            nvme_misses=res.nvme_misses if res is not None else self._stats.nvme_misses,
            prefetch_issued=res.prefetch_issued if res is not None else self._stats.prefetch_issued,
            prefetch_hits=res.prefetch_hits if res is not None else self._stats.prefetch_hits,
            nvme_bytes_read=self.model._nvme_bytes_read - self._nvme_bytes_offset,
            nvme_read_seconds=self.model._nvme_read_seconds - self._nvme_seconds_offset,
            peak_vram_bytes=peak_vram,
            peak_rss_bytes=peak_rss,
        )

    def close(self) -> None:
        """Close residency resources and underlying ``BlockReader`` instances."""
        self._graphs = None
        if self.residency is not None:
            self.residency.close()
        self.model.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _check_tokens(self, token_ids: Sequence[int] | torch.Tensor) -> list[int]:
        """Validate a caller's token IDs and return them as a list."""
        if isinstance(token_ids, torch.Tensor):
            dtype = token_ids.dtype
            if token_ids.ndim != 1 or dtype == torch.bool or dtype.is_floating_point or dtype.is_complex:
                raise ValueError(f"token_ids tensor must be 1D integer, got {tuple(token_ids.shape)}, {dtype}.")
            token_ids = token_ids.tolist()
        elif isinstance(token_ids, (str, bytes)) or not isinstance(token_ids, Sequence):
            raise ValueError("token_ids must be a 1D sequence of integer token IDs or a 1D integer tensor.")
        if len(token_ids) == 0:
            raise ValueError("token_ids must be non-empty.")
        for tok in token_ids:
            if not isinstance(tok, int) or isinstance(tok, bool):
                raise ValueError(f"Each token ID must be an int (not bool), got {type(tok).__name__}.")
            if not 0 <= tok < self.config.vocab_size:
                raise ValueError(f"Token ID {tok} out of range [0, {self.config.vocab_size}).")
        return list(token_ids)

    def _validate_single_token(self, token_id: int | torch.Tensor) -> int:
        if not isinstance(token_id, torch.Tensor):
            return self._check_tokens([token_id])[0]
        if token_id.ndim > 1 or token_id.numel() != 1:
            raise ValueError(f"token_id tensor must hold one token, got shape={tuple(token_id.shape)}.")
        return self._check_tokens(token_id.reshape(1))[0]

    @torch.inference_mode()
    def prefill(
        self,
        token_ids: Sequence[int] | torch.Tensor,
        *,
        chunk_size: int = 512,
        return_last_only: bool = False,
    ) -> torch.Tensor:
        """Process a prompt in ``chunk_size`` windows and return logits."""
        if not isinstance(chunk_size, int) or isinstance(chunk_size, bool) or chunk_size < 1:
            raise ValueError(f"chunk_size must be a positive integer, got {chunk_size!r}.")
        tokens = self._check_tokens(token_ids)
        seq_len = len(tokens)
        ids = torch.tensor(tokens, dtype=torch.long, device=self.device)
        cpu_tokens = np.asarray(tokens, dtype=np.int64)
        if self.state.seq_len + seq_len > self.state.max_seq_len:
            raise ValueError(
                f"Prefill of {seq_len} tokens at seq_len={self.state.seq_len} "
                f"exceeds max_seq_len={self.state.max_seq_len}."
            )
        t0 = time.perf_counter()
        num_chunks = (seq_len + chunk_size - 1) // chunk_size
        offload_chunks = (
            not return_last_only
            and num_chunks > 1
            and self.device.type == "cuda"
            and seq_len * self.config.vocab_size * self.dtype.itemsize > 64 * 1024 * 1024
        )
        history = self.state.ple_token_history
        logit_chunks: list[torch.Tensor] = []

        for start in range(0, seq_len, chunk_size):
            end = min(start + chunk_size, seq_len)
            chunk_ids = ids[start:end]
            is_last_chunk = end == seq_len

            ple_embeddings: dict[int, torch.Tensor] = {}
            if history is not None:
                chunk_cpu = cpu_tokens[start:end]
                ple_embeddings = {
                    layer_idx: table.lookup_prefill(chunk_cpu, history.numpy()).to(self.device, self.dtype)
                    for layer_idx, table in self.model.ple_tables.items()
                }
                history.copy_(torch.from_numpy(np.append(history.numpy(), chunk_cpu)[-len(history) :]))

            need_logits = (not return_last_only) or is_last_chunk
            chunk_logits = self.model(
                chunk_ids,
                self.state,
                ple_embeddings=ple_embeddings,
                residency=self.residency,
                return_last_only=return_last_only,
                compute_logits=need_logits,
                offload_logits_to_cpu=offload_chunks,
            )
            if need_logits:
                logit_chunks.append(chunk_logits)

        if self.device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.synchronize(self.device)
        self._stats.prefill_seconds += time.perf_counter() - t0
        self._stats.prefill_tokens += seq_len
        return logit_chunks[0] if len(logit_chunks) == 1 else torch.cat(logit_chunks, dim=0)

    @torch.inference_mode()
    def decode_step(self, token_id: int | torch.Tensor) -> torch.Tensor:
        """Process one token and return next-token logits of shape ``(vocab_size,)``.

        Replays the recorded CUDA graphs (ADR-0008), which are recorded on the first call.
        """
        tok = self._validate_single_token(token_id)
        if self.device.type != "cuda" or self.residency is None:
            raise RuntimeError("Decoding replays CUDA graphs, so it needs a CUDA device and a GGUF-backed model.")
        if self.state.seq_len + 1 > self.state.max_seq_len:
            raise ValueError(
                f"Decode at seq_len={self.state.seq_len} exceeds max_seq_len={self.state.max_seq_len}."
            )
        t0 = time.perf_counter()
        history = self.state.ple_token_history
        ple_rows: dict[int, torch.Tensor] = {}
        if history is not None:
            ple_rows = {
                layer_idx: table.lookup_decode(tok, history.numpy()).to(self.device, self.dtype)
                for layer_idx, table in self.model.ple_tables.items()
            }
            history.copy_(torch.from_numpy(np.append(history.numpy(), tok)[1:]))

        if self._graphs is None:
            self._graphs = DecodeGraphs(self.model, self.state, self.residency)
        embedding = self.model.embed_tokens(torch.tensor([tok], dtype=torch.long, device=self.device))
        logits = self._graphs.run(embedding.repeat(1, self.config.hc_count), ple_rows)
        self.state.advance(1)
        self._stats.decode_seconds += time.perf_counter() - t0
        self._stats.decode_tokens += 1
        return logits
