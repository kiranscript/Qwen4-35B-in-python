"""Global 3-tier expert residency manager, CUDA-stream overlap, and Lookahead prefetch."""

from __future__ import annotations

import heapq
import math
import time
from collections import OrderedDict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import torch
import torch.nn.functional as F

from .config import Qwen4Config
from .io import MAX_QUEUE_DEPTH
from .quant import ExpertSlotLayout, QuantTensor, QuantType, ref_quant_linear

if TYPE_CHECKING:
    from .io import AsyncReadHandle, BlockReader, ReadRequest
    from .model import ExpertOffset

DEFAULT_VRAM_RESERVE_BYTES = 350 * 1024 * 1024
DEFAULT_RAM_RESERVE_BYTES = int(1.2 * 1024**3)
HOST_RAM_ENVELOPE_BYTES = 6 * 1024**3
_VALID_CACHE_POLICIES = frozenset({"lfu", "lru"})

ExpertKey = tuple[int, int]


@dataclass
class _PendingPrefetch:
    layer_idx: int
    buf_set: int
    slot_by_key: dict[ExpertKey, int]
    handles: list[AsyncReadHandle]
    total_bytes: int


def _read_meminfo_bytes(proc_meminfo: Path | str = "/proc/meminfo") -> tuple[int, int]:
    """Return ``(avail_bytes, total_bytes)`` parsed from Linux ``/proc/meminfo``."""
    mem_avail_kb: int | None = None
    mem_free_kb: int | None = None
    mem_total_kb = 0
    try:
        text = Path(proc_meminfo).read_text(encoding="utf-8")
    except OSError:
        return 0, 0
    for line in text.splitlines():
        if line.startswith("MemTotal:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                mem_total_kb = int(parts[1])
        elif line.startswith("MemAvailable:"):
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                mem_avail_kb = int(parts[1])
        elif line.startswith("MemFree:") and mem_free_kb is None:
            parts = line.split()
            if len(parts) >= 2 and parts[1].isdigit():
                mem_free_kb = int(parts[1])
    chosen_kb = mem_avail_kb if mem_avail_kb is not None else (mem_free_kb or 0)
    return chosen_kb * 1024, mem_total_kb * 1024


def available_host_ram_bytes(proc_meminfo: Path | str = "/proc/meminfo") -> int:
    """Return Linux ``MemAvailable`` bytes from ``/proc/meminfo`` (or ``MemFree`` fallback)."""
    return _read_meminfo_bytes(proc_meminfo)[0]


def total_host_ram_bytes(proc_meminfo: Path | str = "/proc/meminfo") -> int:
    """Return Linux ``MemTotal`` bytes from ``/proc/meminfo``."""
    return _read_meminfo_bytes(proc_meminfo)[1]


def cgroup_memory_max_bytes(
    proc_cgroup: Path = Path("/proc/self/cgroup"), cgroup_root: Path = Path("/sys/fs/cgroup")
) -> int | None:
    """Return the tightest cgroup v2 ``memory.max`` that applies to this process, or ``None``."""
    try:
        lines = proc_cgroup.read_text(encoding="utf-8").splitlines()
    except OSError:
        return None
    relative = next((line[3:].strip("/") for line in lines if line.startswith("0::")), None)
    if relative is None:
        return None
    node = cgroup_root / relative
    limits: list[int] = []
    while node != cgroup_root and node != node.parent:
        try:
            raw = (node / "memory.max").read_text(encoding="utf-8").strip()
        except OSError:
            raw = "max"
        if raw != "max":
            limits.append(int(raw))
        node = node.parent
    return min(limits) if limits else None


def default_ram_tier_budget_bytes(
    *, available_bytes: int, total_bytes: int, cgroup_max_bytes: int | None, overhead_bytes: int
) -> int:
    """Return the automatic RAM tier size in bytes.

    At most a quarter of the smallest of host RAM, the 6 GiB Memory envelope and the cgroup limit,
    and never more than what is available after ``overhead_bytes`` (reserve plus bounce buffers).
    """
    budget = max(0, available_bytes - overhead_bytes)
    if total_bytes > 0:
        ceiling = min(x for x in (total_bytes, HOST_RAM_ENVELOPE_BYTES, cgroup_max_bytes) if x is not None)
        budget = min(budget, ceiling // 4)
    return budget


def _validate_cache_mb(name: str, val: float | None) -> None:
    if val is not None and (isinstance(val, bool) or not math.isfinite(val) or val < 0.0):
        raise ValueError(f"{name} must be a non-negative finite number or None, got {val!r}.")


def _resolve_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


class _PoolIndex:
    """Slot directory supporting O(1) LRU eviction and lazy-heap LFU-with-decay eviction."""

    def __init__(self, capacity: int, policy: str) -> None:
        self.capacity = capacity
        self.policy = policy
        self.slots: OrderedDict[ExpertKey, int] = OrderedDict()
        self.free_slots: list[int] = list(reversed(range(capacity)))
        self.owners: list[ExpertKey | None] = [None] * capacity
        self._heap: list[tuple[float, int, ExpertKey]] = []

    def __contains__(self, key: ExpertKey) -> bool:
        return key in self.slots

    def __len__(self) -> int:
        return len(self.slots)

    def has_free(self) -> bool:
        return bool(self.free_slots)

    def touch(self, key: ExpertKey, score: float, seq: int) -> None:
        self.slots.move_to_end(key)
        if self.policy == "lfu":
            heapq.heappush(self._heap, (score, seq, key))

    def insert(self, key: ExpertKey, score: float, seq: int) -> int:
        slot = self.free_slots.pop()
        self.slots[key] = slot
        self.owners[slot] = key
        if self.policy == "lfu":
            heapq.heappush(self._heap, (score, seq, key))
        return slot

    def remove(self, key: ExpertKey) -> int:
        slot = self.slots.pop(key)
        self.owners[slot] = None
        self.free_slots.append(slot)
        return slot

    def peek_victim(self, freq: dict[ExpertKey, float], last_seq: dict[ExpertKey, int]) -> tuple[float, ExpertKey]:
        if self.policy == "lru":
            victim_key = next(iter(self.slots))
            return freq.get(victim_key, 0.0), victim_key
        while self._heap:
            score, seq, key = self._heap[0]
            if key in self.slots and freq.get(key, 0.0) == score and last_seq.get(key, -1) == seq:
                return score, key
            heapq.heappop(self._heap)
        raise RuntimeError("LFU heap out of sync with resident slots.")

    def rebuild_heap(self, freq: dict[ExpertKey, float], last_seq: dict[ExpertKey, int]) -> None:
        if self.policy != "lfu":
            return
        self._heap = [(freq.get(k, 0.0), last_seq.get(k, 0), k) for k in self.slots]
        heapq.heapify(self._heap)

    def clear(self) -> None:
        self.slots.clear()
        self.free_slots = list(reversed(range(self.capacity)))
        self.owners = [None] * self.capacity
        self._heap.clear()


class ResidencyManager:
    """Global multi-layer 3-tier expert residency pools (VRAM bank, RAM tier, Staging buffer)."""

    def __init__(
        self,
        config: Qwen4Config,
        expert_offsets: dict[ExpertKey, ExpertOffset],
        reader: BlockReader,
        *,
        device: torch.device | str = "cpu",
        vram_cache_mb: float | None = None,
        ram_cache_mb: float | None = None,
        cache_policy: str = "lfu",
        prefetch: bool = True,
        vram_reserve_bytes: int = DEFAULT_VRAM_RESERVE_BYTES,
        ram_reserve_bytes: int = DEFAULT_RAM_RESERVE_BYTES,
        vram_budget_bytes: int | None = None,
        ram_budget_bytes: int | None = None,
        staging_slots: int | None = None,
        lfu_decay_interval: int | None = None,
        stats_callback: Callable[[int, float], None] | None = None,
    ) -> None:
        if cache_policy not in _VALID_CACHE_POLICIES:
            raise ValueError(f"Unsupported cache_policy {cache_policy!r}; expected 'lfu' or 'lru'.")
        _validate_cache_mb("vram_cache_mb", vram_cache_mb)
        _validate_cache_mb("ram_cache_mb", ram_cache_mb)
        if vram_reserve_bytes < 0 or ram_reserve_bytes < 0:
            raise ValueError("vram_reserve_bytes and ram_reserve_bytes must be non-negative.")
        if vram_budget_bytes is not None and vram_budget_bytes < 0:
            raise ValueError(f"vram_budget_bytes must be non-negative, got {vram_budget_bytes}.")
        if ram_budget_bytes is not None and ram_budget_bytes < 0:
            raise ValueError(f"ram_budget_bytes must be non-negative, got {ram_budget_bytes}.")

        self.config = config
        self.expert_offsets = expert_offsets
        self.reader = reader
        self.device = _resolve_device(device)
        self.cache_policy = cache_policy
        self.prefetch = bool(prefetch)
        self.stats_callback = stats_callback

        has_q4_1 = any(loc.down_quant_type == QuantType.Q4_1 for loc in expert_offsets.values())
        down_max_qt = QuantType.Q4_1 if has_q4_1 else QuantType.Q4_0
        self.layout = ExpertSlotLayout(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            down_max_quant_type=down_max_qt,
        )
        slot_bytes = self.layout.slot_bytes
        total_experts = config.num_hidden_layers * config.num_experts

        default_staging = max(2 * config.num_experts_per_tok, 16)
        if staging_slots is None:
            resolved_staging = default_staging
        else:
            if staging_slots < config.num_experts_per_tok:
                raise ValueError(
                    f"staging_slots ({staging_slots}) must be >= num_experts_per_tok ({config.num_experts_per_tok})."
                )
            resolved_staging = staging_slots
        self.staging_slots = resolved_staging
        staging_bytes = resolved_staging * slot_bytes

        if vram_cache_mb is not None:
            self.vram_slots = min(total_experts, int(vram_cache_mb * 1024 * 1024) // slot_bytes)
        else:
            if vram_budget_bytes is not None:
                free_vram = vram_budget_bytes
            elif self.device.type == "cuda" and torch.cuda.is_available():
                torch.cuda.empty_cache()
                free_vram, _ = torch.cuda.mem_get_info(self.device)
            else:
                free_vram = 0
            usable_vram = max(0, free_vram - vram_reserve_bytes - staging_bytes)
            self.vram_slots = min(total_experts, usable_vram // slot_bytes)

        bounce_sets = 3 if self.prefetch else 1
        bounce_slots = max(resolved_staging, 1)
        bounce_bytes = bounce_sets * bounce_slots * slot_bytes

        if ram_cache_mb is not None:
            self.ram_slots = min(total_experts, int(ram_cache_mb * 1024 * 1024) // slot_bytes)
        else:
            if ram_budget_bytes is None:
                usable_ram = default_ram_tier_budget_bytes(
                    available_bytes=available_host_ram_bytes(),
                    total_bytes=total_host_ram_bytes(),
                    cgroup_max_bytes=cgroup_memory_max_bytes(),
                    overhead_bytes=ram_reserve_bytes + bounce_bytes,
                )
            else:
                usable_ram = max(0, ram_budget_bytes - ram_reserve_bytes - bounce_bytes)
            self.ram_slots = min(total_experts, usable_ram // slot_bytes)

        self._is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.vram_bank = torch.empty((self.vram_slots, slot_bytes), dtype=torch.uint8, device=self.device)
        self.staging = torch.empty((self.staging_slots, slot_bytes), dtype=torch.uint8, device=self.device)
        self.ram_tier = torch.empty((self.ram_slots, slot_bytes), dtype=torch.uint8, pin_memory=self._is_cuda)
        self._demand_bounce = torch.zeros((bounce_slots, slot_bytes), dtype=torch.uint8, pin_memory=self._is_cuda)
        self._prefetch_bounce: list[torch.Tensor] = (
            [torch.zeros((bounce_slots, slot_bytes), dtype=torch.uint8, pin_memory=self._is_cuda) for _ in range(2)]
            if self.prefetch
            else []
        )

        self._copy_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=self.device) if self._is_cuda else None
        self._demand_copy_done: torch.cuda.Event | None = torch.cuda.Event() if self._is_cuda else None
        self._demand_copy_recorded = False
        self._prefetch_copy_done: list[torch.cuda.Event] = (
            [torch.cuda.Event(), torch.cuda.Event()] if (self._is_cuda and self.prefetch) else []
        )
        self._prefetch_copy_recorded = [False, False]
        self._ram_d2h_done: torch.cuda.Event | None = torch.cuda.Event() if self._is_cuda else None
        self._ram_d2h_recorded = False
        self._conveyor_h2d_done: list[torch.cuda.Event] = (
            [torch.cuda.Event(), torch.cuda.Event()] if self._is_cuda else []
        )
        self._conveyor_h2d_recorded = [False, False]
        self._conveyor_compute_done: list[torch.cuda.Event] = (
            [torch.cuda.Event(), torch.cuda.Event()] if self._is_cuda else []
        )
        self._conveyor_compute_recorded = [False, False]
        self._decode_staging_done: torch.cuda.Event | None = torch.cuda.Event() if self._is_cuda else None
        self._decode_staging_recorded = False
        self._pending_prefetches: dict[int, _PendingPrefetch] = {}
        # RAM-tier slots that a queued host-to-GPU copy may still be reading.
        self._ram_h2d_done: torch.cuda.Event | None = torch.cuda.Event() if self._is_cuda else None
        self._ram_slots_in_h2d: set[int] = set()

        self._vram_pool = _PoolIndex(self.vram_slots, cache_policy)
        self._ram_pool = _PoolIndex(self.ram_slots, cache_policy)
        self._freq: dict[ExpertKey, float] = {}
        self._last_seq: dict[ExpertKey, int] = {}
        self._access_seq = 0
        self._lfu_decay_interval = (
            lfu_decay_interval
            if lfu_decay_interval is not None
            else max(256, 4 * max(self.vram_slots + self.ram_slots, 16))
        )

        self.vram_hits = 0
        self.ram_hits = 0
        self.nvme_misses = 0
        self.prefetch_issued = 0
        self.prefetch_hits = 0

    def _record_access(self, key: ExpertKey) -> float:
        self._access_seq += 1
        if self.cache_policy == "lfu" and self._access_seq % self._lfu_decay_interval == 0:
            for k in list(self._freq):
                new_val = self._freq[k] * 0.5
                if new_val < 0.01 and k not in self._vram_pool and k not in self._ram_pool:
                    del self._freq[k]
                    self._last_seq.pop(k, None)
                else:
                    self._freq[k] = new_val
            self._vram_pool.rebuild_heap(self._freq, self._last_seq)
            self._ram_pool.rebuild_heap(self._freq, self._last_seq)

        score = self._freq.get(key, 0.0) + 1.0
        self._freq[key] = score
        self._last_seq[key] = self._access_seq
        return score

    def _admit_to_ram(self, key: ExpertKey, score: float, seq: int) -> None:
        if self.ram_slots <= 0 or key in self._ram_pool:
            return
        if self._ram_pool.has_free():
            self._ram_pool.insert(key, score, seq)
            return
        if self.cache_policy == "lru":
            _, victim = self._ram_pool.peek_victim(self._freq, self._last_seq)
            self._ram_pool.remove(victim)
            self._ram_pool.insert(key, score, seq)
            return
        victim_score, victim = self._ram_pool.peek_victim(self._freq, self._last_seq)
        if score > victim_score:
            self._ram_pool.remove(victim)
            self._ram_pool.insert(key, score, seq)

    def _admit_miss_policy(self, key: ExpertKey, score: float, seq: int) -> None:
        if key in self._vram_pool:
            self._vram_pool.touch(key, score, seq)
            return

        from_ram = key in self._ram_pool
        if self.vram_slots <= 0:
            if from_ram:
                self._ram_pool.touch(key, score, seq)
            else:
                self._admit_to_ram(key, score, seq)
            return

        if self._vram_pool.has_free():
            if from_ram:
                self._ram_pool.remove(key)
            self._vram_pool.insert(key, score, seq)
            return

        victim_score, victim = self._vram_pool.peek_victim(self._freq, self._last_seq)
        should_admit = self.cache_policy == "lru" or score > victim_score
        if not should_admit:
            if from_ram:
                self._ram_pool.touch(key, score, seq)
            else:
                self._admit_to_ram(key, score, seq)
            return

        if from_ram:
            self._ram_pool.remove(key)
        self._vram_pool.remove(victim)
        self._vram_pool.insert(key, score, seq)
        self._admit_to_ram(victim, self._freq.get(victim, 0.0), self._last_seq.get(victim, 0))

    def _expert_read_reqs(self, key: ExpertKey, dst_slot: torch.Tensor) -> tuple[list[ReadRequest], int]:
        loc = self.expert_offsets[key]
        layout = self.layout
        down_end = layout.down_offset + loc.down_bytes
        reqs: list[ReadRequest] = [
            (loc.gate_offset, loc.gate_bytes, dst_slot[layout.gate_offset : layout.up_offset]),
            (loc.up_offset, loc.up_bytes, dst_slot[layout.up_offset : layout.down_offset]),
            (loc.down_offset, loc.down_bytes, dst_slot[layout.down_offset : down_end]),
        ]
        return reqs, loc.gate_bytes + loc.up_bytes + loc.down_bytes

    def _submit_async_wave(self, reqs: Sequence[ReadRequest]) -> list[AsyncReadHandle]:
        wave_qd = min(max(self.reader.queue_depth, 1), MAX_QUEUE_DEPTH)
        return [self.reader.submit_async(reqs[start : start + wave_qd]) for start in range(0, len(reqs), wave_qd)]

    def _await_async_handles(
        self,
        handles: Sequence[AsyncReadHandle],
        total_bytes: int,
        *,
        record_stats: bool = True,
    ) -> None:
        t0 = time.perf_counter()
        for handle in handles:
            self.reader.wait_async(handle)
        wait_elapsed = time.perf_counter() - t0
        io_elapsed = sum(float(getattr(handle, "elapsed_seconds", 0.0)) for handle in handles)
        if io_elapsed <= 0.0:
            io_elapsed = wait_elapsed
        if record_stats and self.stats_callback is not None and total_bytes > 0:
            self.stats_callback(total_bytes, io_elapsed)

    def _drain_pending_prefetch(
        self, target_layer: int | None = None, *, record_stats: bool = True
    ) -> dict[ExpertKey, torch.Tensor]:
        if target_layer is None:
            for key_layer in list(self._pending_prefetches):
                self._drain_pending_prefetch(key_layer, record_stats=record_stats)
            return {}
        pending = self._pending_prefetches.pop(target_layer, None)
        if pending is None:
            return {}
        self._await_async_handles(pending.handles, pending.total_bytes, record_stats=record_stats)
        buf = self._prefetch_bounce[pending.buf_set]
        return {key: buf[slot_idx] for key, slot_idx in pending.slot_by_key.items()}

    def schedule_prefetch(self, layer_idx: int, predicted_expert_ids: torch.Tensor) -> None:
        """Predictively submit non-blocking NVMe reads (QD <= 8) for layer ``layer_idx`` misses."""
        if not self.prefetch:
            return
        if layer_idx in self._pending_prefetches:
            self._drain_pending_prefetch(layer_idx)

        buf_set = layer_idx % 2
        bounce = self._prefetch_bounce[buf_set]
        max_slots = int(bounce.shape[0])
        seen: set[int] = set()
        miss_keys: list[ExpertKey] = []
        for eid in predicted_expert_ids.tolist():
            eid_int = int(eid)
            if eid_int in seen:
                continue
            seen.add(eid_int)
            key = (layer_idx, eid_int)
            if key in self._vram_pool or key in self._ram_pool:
                continue
            miss_keys.append(key)
            if len(miss_keys) >= max_slots:
                break

        if not miss_keys:
            return

        if self._is_cuda and self._prefetch_copy_recorded[buf_set]:
            self._prefetch_copy_done[buf_set].synchronize()
            self._prefetch_copy_recorded[buf_set] = False

        reqs: list[ReadRequest] = []
        slot_by_key: dict[ExpertKey, int] = {}
        total_bytes = 0
        for idx, key in enumerate(miss_keys):
            key_reqs, key_bytes = self._expert_read_reqs(key, bounce[idx])
            reqs.extend(key_reqs)
            total_bytes += key_bytes
            slot_by_key[key] = idx

        handles = self._submit_async_wave(reqs)
        self.prefetch_issued += len(slot_by_key)
        self._pending_prefetches[layer_idx] = _PendingPrefetch(
            layer_idx=layer_idx,
            buf_set=buf_set,
            slot_by_key=slot_by_key,
            handles=handles,
            total_bytes=total_bytes,
        )

    def _read_experts_into_bounce(self, keys: list[ExpertKey]) -> dict[ExpertKey, torch.Tensor]:
        if not keys:
            return {}
        if self._is_cuda and self._demand_copy_recorded:
            assert self._demand_copy_done is not None
            self._demand_copy_done.synchronize()
            self._demand_copy_recorded = False

        reqs: list[ReadRequest] = []
        total_bytes = 0
        out: dict[ExpertKey, torch.Tensor] = {}
        for idx, key in enumerate(keys):
            dst_slot = self._demand_bounce[idx]
            key_reqs, key_bytes = self._expert_read_reqs(key, dst_slot)
            reqs.extend(key_reqs)
            total_bytes += key_bytes
            out[key] = dst_slot

        t0 = time.perf_counter()
        self.reader.read_batch(reqs)
        elapsed = time.perf_counter() - t0
        if self.stats_callback is not None:
            self.stats_callback(total_bytes, elapsed)
        return out

    def _slot_weights(
        self, slot: torch.Tensor, down_quant_type: QuantType
    ) -> tuple[QuantTensor, QuantTensor, QuantTensor]:
        h, i = self.layout.hidden_size, self.layout.intermediate_size
        down_row = self.layout.down_row_bytes(down_quant_type)
        down_bytes = self.layout.down_bytes(down_quant_type)
        gate_qt = QuantTensor(
            slot[self.layout.gate_offset : self.layout.up_offset].view(i, self.layout.gate_row_bytes),
            QuantType.Q4_0,
            i,
            h,
        )
        up_qt = QuantTensor(
            slot[self.layout.up_offset : self.layout.down_offset].view(i, self.layout.up_row_bytes),
            QuantType.Q4_0,
            i,
            h,
        )
        down_qt = QuantTensor(
            slot[self.layout.down_offset : self.layout.down_offset + down_bytes].view(h, down_row),
            down_quant_type,
            h,
            i,
        )
        return gate_qt, up_qt, down_qt

    def _eval_ref_slots(
        self,
        x_1d: torch.Tensor,
        slot_ids: list[int],
        route_weights: list[float],
        down_quant_type: QuantType,
        *,
        out_dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        out = torch.zeros_like(x_1d, dtype=torch.float64)
        for slot_id, weight in zip(slot_ids, route_weights, strict=True):
            slot = self.vram_bank[slot_id] if slot_id < self.vram_slots else self.staging[slot_id - self.vram_slots]
            gate_qt, up_qt, down_qt = self._slot_weights(slot, down_quant_type)
            g = ref_quant_linear(x_1d, gate_qt, out_dtype=torch.float32)
            u = ref_quant_linear(x_1d, up_qt, out_dtype=torch.float32)
            y = ref_quant_linear(F.silu(g) * u, down_qt, out_dtype=torch.float32)
            out.add_((y * weight).double())
        return out.to(out_dtype)

    def _compute_prefill_batches(
        self,
        x: torch.Tensor,
        batches: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]],
        down_quant_type: QuantType,
        *,
        use_triton: bool,
        out_dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        if self._is_cuda and use_triton:
            from .kernels import ExpertBatch, triton_moe_prefill

            return triton_moe_prefill(
                x,
                [ExpertBatch(slot, rows, weights) for slot, rows, weights in batches],
                self.layout,
                down_quant_type,
                out_dtype=out_dtype,
            )
        out = torch.zeros_like(x, dtype=torch.float64)
        for slot, rows, weights in batches:
            if not rows.numel():
                continue
            gate_qt, up_qt, down_qt = self._slot_weights(slot, down_quant_type)
            tokens = x.index_select(0, rows)
            g = ref_quant_linear(tokens, gate_qt, out_dtype=torch.float32)
            u = ref_quant_linear(tokens, up_qt, out_dtype=torch.float32)
            y = ref_quant_linear(F.silu(g) * u, down_qt, out_dtype=torch.float32)
            out.index_add_(0, rows, (y * weights.float()[:, None]).double())
        return out.to(out_dtype)

    def _compute_slots(
        self,
        x_1d: torch.Tensor,
        slots: list[int],
        weights: list[float],
        down_quant_type: QuantType,
        *,
        use_triton: bool,
        out_dtype: torch.dtype = torch.float64,
    ) -> torch.Tensor:
        if self._is_cuda and use_triton:
            from .kernels import triton_moe_decode

            return triton_moe_decode(
                x_1d,
                self.vram_bank,
                self.staging,
                torch.tensor(slots, dtype=torch.int32, device=self.device),
                torch.tensor(weights, dtype=torch.float32, device=self.device),
                self.layout,
                down_quant_type,
                out_dtype=out_dtype,
            )
        return self._eval_ref_slots(x_1d, slots, weights, down_quant_type, out_dtype=out_dtype)

    def _mark_ram_reads(self, ram_slots: Sequence[int]) -> None:
        """Remember RAM slots read by the copies just queued on the copy stream."""
        if ram_slots and self._ram_h2d_done is not None and self._copy_stream is not None:
            self._ram_h2d_done.record(self._copy_stream)
            self._ram_slots_in_h2d.update(ram_slots)

    def _wait_ram_reads(self) -> None:
        if self._ram_slots_in_h2d:
            assert self._ram_h2d_done is not None
            self._ram_h2d_done.synchronize()
            self._ram_slots_in_h2d.clear()

    def _sync_tier_transfers(
        self,
        pre_vram_slot: dict[ExpertKey, int],
        pre_ram_slot: dict[ExpertKey, int],
        staged_idx_by_key: dict[ExpertKey, int],
        demand_bufs: dict[ExpertKey, torch.Tensor],
        prefetched: dict[ExpertKey, torch.Tensor],
    ) -> None:
        # Populate RAM tier from CPU buffers or GPU demotions before overwriting VRAM bank slots.
        synced_d2h = False
        d2h_issued = False
        for key, r_slot in self._ram_pool.slots.items():
            if pre_ram_slot.get(key) == r_slot:
                continue
            cpu_buf = demand_bufs[key] if key in demand_bufs else prefetched.get(key)
            if cpu_buf is not None:
                if not synced_d2h and self._is_cuda and self._ram_d2h_recorded:
                    assert self._ram_d2h_done is not None
                    self._ram_d2h_done.synchronize()
                    self._ram_d2h_recorded = False
                synced_d2h = True
                if r_slot in self._ram_slots_in_h2d:
                    self._wait_ram_reads()
                self.ram_tier[r_slot].copy_(cpu_buf)
            elif key in staged_idx_by_key:
                self.ram_tier[r_slot].copy_(self.staging[staged_idx_by_key[key]], non_blocking=self._is_cuda)
                d2h_issued = True
            elif key in pre_vram_slot:
                self.ram_tier[r_slot].copy_(self.vram_bank[pre_vram_slot[key]], non_blocking=self._is_cuda)
                d2h_issued = True

        if d2h_issued and self._is_cuda and self._ram_d2h_done is not None:
            self._ram_d2h_done.record(torch.cuda.current_stream(self.device))
            self._ram_d2h_recorded = True

        for key, v_slot in self._vram_pool.slots.items():
            if pre_vram_slot.get(key) == v_slot:
                continue
            if key in staged_idx_by_key:
                self.vram_bank[v_slot].copy_(self.staging[staged_idx_by_key[key]], non_blocking=self._is_cuda)

    def execute_decode(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        down_quant_type: QuantType,
        *,
        use_triton: bool = True,
    ) -> torch.Tensor:
        """Execute single-token MoE decode across VRAM bank, RAM tier, NVMe, and Staging buffer."""
        expert_ids: list[int] = [int(e) for e in top_k_index[0].tolist()]
        route_weights_list: list[float] = [float(w) for w in top_k_weights[0].tolist()]

        prefetched = self._drain_pending_prefetch(layer_idx)
        pf_buf_set = layer_idx % 2
        used_prefetch_hit = False

        pre_vram_slot: dict[ExpertKey, int] = dict(self._vram_pool.slots)
        pre_ram_slot: dict[ExpertKey, int] = dict(self._ram_pool.slots)

        hit_slots: list[int] = []
        hit_weights: list[float] = []
        miss_slots: list[int] = []
        miss_weights: list[float] = []

        staged_idx_by_key: dict[ExpertKey, int] = {}
        miss_sources: list[tuple[int, torch.Tensor]] = []
        ram_slots_read: list[int] = []
        nvme_miss_keys: list[ExpertKey] = []
        unique_miss_order: list[ExpertKey] = []
        access_records: dict[ExpertKey, tuple[float, int]] = {}

        for eid, weight in zip(expert_ids, route_weights_list, strict=True):
            key = (layer_idx, eid)
            score = self._record_access(key)
            seq = self._access_seq

            if key in pre_vram_slot:
                self.vram_hits += 1
                self._vram_pool.touch(key, score, seq)
                hit_slots.append(pre_vram_slot[key])
                hit_weights.append(weight)
                continue

            if key in pre_ram_slot:
                self.ram_hits += 1
                self._ram_pool.touch(key, score, seq)
            else:
                self.nvme_misses += 1

            if key not in staged_idx_by_key:
                s_idx = len(staged_idx_by_key)
                staged_idx_by_key[key] = s_idx
                unique_miss_order.append(key)
                if key in pre_ram_slot:
                    miss_sources.append((s_idx, self.ram_tier[pre_ram_slot[key]]))
                    ram_slots_read.append(pre_ram_slot[key])
                elif key in prefetched:
                    self.prefetch_hits += 1
                    used_prefetch_hit = True
                    miss_sources.append((s_idx, prefetched[key]))
                else:
                    nvme_miss_keys.append(key)
            access_records[key] = (score, seq)
            miss_slots.append(self.vram_slots + staged_idx_by_key[key])
            miss_weights.append(weight)

        x_1d = hidden_states[0]
        if self._is_cuda:
            assert self._copy_stream is not None
            compute_stream = torch.cuda.current_stream(self.device)
            # Staging copies must follow earlier work that used those slots, but not this layer's hits.
            earlier_compute = compute_stream.record_event()
            # Launch the VRAM hits before blocking on NVMe so the GPU works while the misses are read.
            out_acc = (
                self._compute_slots(
                    x_1d, hit_slots, hit_weights, down_quant_type, use_triton=use_triton, out_dtype=torch.float64
                )
                if hit_slots
                else None
            )

        demand_bufs = self._read_experts_into_bounce(nvme_miss_keys)
        for key in nvme_miss_keys:
            miss_sources.append((staged_idx_by_key[key], demand_bufs[key]))

        if self._is_cuda:
            assert self._copy_stream is not None
            if miss_sources:
                self._copy_stream.wait_event(earlier_compute)
                with torch.cuda.stream(self._copy_stream):
                    for s_idx, cpu_src in miss_sources:
                        self.staging[s_idx].copy_(cpu_src, non_blocking=True)
                    self._mark_ram_reads(ram_slots_read)
                    if demand_bufs and self._demand_copy_done is not None:
                        self._demand_copy_done.record(self._copy_stream)
                        self._demand_copy_recorded = True
                    if used_prefetch_hit and self._prefetch_copy_done:
                        self._prefetch_copy_done[pf_buf_set].record(self._copy_stream)
                        self._prefetch_copy_recorded[pf_buf_set] = True

            if miss_slots:
                compute_stream.wait_stream(self._copy_stream)
                miss_acc = self._compute_slots(
                    x_1d, miss_slots, miss_weights, down_quant_type, use_triton=use_triton, out_dtype=torch.float64
                )
                if self._decode_staging_done is not None:
                    self._decode_staging_done.record(compute_stream)
                    self._decode_staging_recorded = True
                out_acc = miss_acc if out_acc is None else (out_acc + miss_acc)
            assert out_acc is not None
        else:
            for s_idx, cpu_src in miss_sources:
                self.staging[s_idx].copy_(cpu_src)
            out_acc = self._compute_slots(
                x_1d,
                hit_slots + miss_slots,
                hit_weights + miss_weights,
                down_quant_type,
                use_triton=False,
                out_dtype=torch.float64,
            )

        for key in unique_miss_order:
            latest_score, latest_seq = access_records[key]
            self._admit_miss_policy(key, latest_score, latest_seq)
        self._sync_tier_transfers(pre_vram_slot, pre_ram_slot, staged_idx_by_key, demand_bufs, prefetched)
        return out_acc.to(hidden_states.dtype).unsqueeze(0)

    @staticmethod
    def _group_active_experts(
        top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> list[tuple[int, torch.Tensor, torch.Tensor]]:
        top_k = int(top_k_index.shape[1])
        flat_eids = top_k_index.reshape(-1)
        flat_weights = top_k_weights.reshape(-1)
        order = torch.argsort(flat_eids, stable=True)
        sorted_eids = flat_eids[order]
        sorted_tokens = order // top_k
        sorted_weights = flat_weights[order]
        unique_eids, counts = torch.unique_consecutive(sorted_eids, return_counts=True)
        eids_list = [int(e) for e in unique_eids.tolist()]
        counts_list = [int(c) for c in counts.tolist()]
        grouped: list[tuple[int, torch.Tensor, torch.Tensor]] = []
        off = 0
        for eid, cnt in zip(eids_list, counts_list, strict=True):
            grouped.append((eid, sorted_tokens[off : off + cnt], sorted_weights[off : off + cnt]))
            off += cnt
        return grouped

    def execute_prefill(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        down_quant_type: QuantType,
        *,
        use_triton: bool = True,
    ) -> torch.Tensor:
        """Execute Conveyor prefill for one layer chunk across VRAM bank, RAM tier, and NVMe."""
        if hidden_states.shape[0] == 0:
            return torch.empty_like(hidden_states)

        prefetched = self._drain_pending_prefetch(layer_idx)
        if self._is_cuda and self._demand_copy_recorded and self._demand_copy_done is not None:
            self._demand_copy_done.synchronize()
            self._demand_copy_recorded = False

        grouped = self._group_active_experts(top_k_index, top_k_weights)
        pre_vram_slot: dict[ExpertKey, int] = dict(self._vram_pool.slots)
        pre_ram_slot: dict[ExpertKey, int] = dict(self._ram_pool.slots)

        vram_keys: list[ExpertKey] = []
        vram_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
        stream_items: list[tuple[ExpertKey, torch.Tensor, torch.Tensor]] = []

        for eid, rows, weights in grouped:
            key = (layer_idx, eid)
            if key in pre_vram_slot:
                self.vram_hits += 1
                vram_keys.append(key)
                vram_batches.append((self.vram_bank[pre_vram_slot[key]], rows, weights))
            else:
                if key in pre_ram_slot:
                    self.ram_hits += 1
                else:
                    self.nvme_misses += 1
                    if key in prefetched:
                        self.prefetch_hits += 1
                stream_items.append((key, rows, weights))

        half = max(1, self.staging_slots // 2)
        num_bufs = 2 if self.staging_slots >= 2 else 1
        chunks = [stream_items[i : i + half] for i in range(0, len(stream_items), half)]

        def submit_chunk_io(
            chunk_idx: int,
        ) -> tuple[int, list[AsyncReadHandle], int, dict[ExpertKey, torch.Tensor]]:
            buf_idx = chunk_idx % num_bufs
            nvme_keys = [k for k, _, _ in chunks[chunk_idx] if k not in pre_ram_slot and k not in prefetched]
            if not nvme_keys:
                return buf_idx, [], 0, {}
            if self._is_cuda and self._conveyor_h2d_recorded[buf_idx]:
                self._conveyor_h2d_done[buf_idx].synchronize()
                self._conveyor_h2d_recorded[buf_idx] = False
            reqs: list[ReadRequest] = []
            demand_bufs: dict[ExpertKey, torch.Tensor] = {}
            total_bytes = 0
            base_slot = buf_idx * half
            for idx, key in enumerate(nvme_keys):
                dst_slot = self._demand_bounce[base_slot + idx]
                k_reqs, k_bytes = self._expert_read_reqs(key, dst_slot)
                reqs.extend(k_reqs)
                total_bytes += k_bytes
                demand_bufs[key] = dst_slot
            return buf_idx, self._submit_async_wave(reqs), total_bytes, demand_bufs

        next_io = submit_chunk_io(0) if chunks else None

        if vram_batches:
            out_acc = self._compute_prefill_batches(
                hidden_states, vram_batches, down_quant_type, use_triton=use_triton, out_dtype=torch.float64
            )
        else:
            out_acc = torch.zeros_like(hidden_states, dtype=torch.float64)

        for key in vram_keys:
            score = self._record_access(key)
            self._vram_pool.touch(key, score, self._access_seq)

        if not chunks:
            return out_acc.to(hidden_states.dtype)

        compute_stream = torch.cuda.current_stream(self.device) if self._is_cuda else None
        if self._is_cuda and self._decode_staging_recorded:
            assert self._copy_stream is not None and self._decode_staging_done is not None
            self._copy_stream.wait_event(self._decode_staging_done)
            self._decode_staging_recorded = False

        pending_ram_keys: dict[ExpertKey, int] = {
            k: pre_ram_slot[k] for k, _, _ in stream_items if k in pre_ram_slot
        }
        evicted_pending_ram: dict[ExpertKey, torch.Tensor] = {}

        for chunk_idx, chunk in enumerate(chunks):
            assert next_io is not None
            buf_idx, handles, total_bytes, demand_bufs = next_io
            next_io = None
            if handles:
                self._await_async_handles(handles, total_bytes, record_stats=True)
            if num_bufs == 2 and chunk_idx + 1 < len(chunks):
                next_io = submit_chunk_io(chunk_idx + 1)

            base_slot = buf_idx * half
            staged_idx_by_key: dict[ExpertKey, int] = {}
            chunk_sources: list[tuple[int, torch.Tensor]] = []
            eval_batches: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
            ram_slots_read: list[int] = []

            for idx, (key, rows, weights) in enumerate(chunk):
                s_idx = base_slot + idx
                staged_idx_by_key[key] = s_idx
                if key in pending_ram_keys:
                    r_slot = pending_ram_keys.pop(key)
                    src = self.ram_tier[r_slot]
                    ram_slots_read.append(r_slot)
                elif key in evicted_pending_ram:
                    src = evicted_pending_ram.pop(key)
                elif key in prefetched:
                    src = prefetched[key]
                else:
                    src = demand_bufs[key]
                chunk_sources.append((s_idx, src))
                eval_batches.append((self.staging[s_idx], rows, weights))

            if self._is_cuda:
                assert self._copy_stream is not None and compute_stream is not None
                if self._conveyor_compute_recorded[buf_idx]:
                    self._copy_stream.wait_event(self._conveyor_compute_done[buf_idx])
                if ram_slots_read and self._ram_d2h_recorded and self._ram_d2h_done is not None:
                    self._copy_stream.wait_event(self._ram_d2h_done)
                with torch.cuda.stream(self._copy_stream):
                    for s_idx, cpu_src in chunk_sources:
                        self.staging[s_idx].copy_(cpu_src, non_blocking=True)
                    self._conveyor_h2d_done[buf_idx].record(self._copy_stream)
                    self._conveyor_h2d_recorded[buf_idx] = True
                    self._mark_ram_reads(ram_slots_read)
                compute_stream.wait_event(self._conveyor_h2d_done[buf_idx])
            else:
                for s_idx, cpu_src in chunk_sources:
                    self.staging[s_idx].copy_(cpu_src)

            out_acc.add_(
                self._compute_prefill_batches(
                    hidden_states, eval_batches, down_quant_type, use_triton=use_triton, out_dtype=torch.float64
                )
            )

            cur_pre_vram = dict(self._vram_pool.slots)
            cur_pre_ram = dict(self._ram_pool.slots)
            for key, _, _ in chunk:
                score = self._record_access(key)
                self._admit_miss_policy(key, score, self._access_seq)

            for pkey, old_r_slot in list(pending_ram_keys.items()):
                if self._ram_pool.slots.get(pkey) != old_r_slot:
                    if self._is_cuda and self._ram_d2h_recorded and self._ram_d2h_done is not None:
                        self._ram_d2h_done.synchronize()
                        self._ram_d2h_recorded = False
                    evicted_pending_ram[pkey] = self.ram_tier[old_r_slot].clone()
                    del pending_ram_keys[pkey]

            self._sync_tier_transfers(cur_pre_vram, cur_pre_ram, staged_idx_by_key, demand_bufs, prefetched)
            if self._is_cuda:
                assert compute_stream is not None
                self._conveyor_compute_done[buf_idx].record(compute_stream)
                self._conveyor_compute_recorded[buf_idx] = True
            if num_bufs == 1 and chunk_idx + 1 < len(chunks):
                next_io = submit_chunk_io(chunk_idx + 1)

        if self._is_cuda and self._demand_copy_done is not None and any(self._conveyor_h2d_recorded):
            assert self._copy_stream is not None
            self._demand_copy_done.record(self._copy_stream)
            self._demand_copy_recorded = True
        return out_acc.to(hidden_states.dtype)

    def reset(self) -> None:
        self._drain_pending_prefetch(record_stats=False)
        if self._is_cuda and self._copy_stream is not None:
            torch.cuda.current_stream(self.device).wait_stream(self._copy_stream)
        if self._is_cuda and self._ram_d2h_recorded and self._ram_d2h_done is not None:
            self._ram_d2h_done.synchronize()
            self._ram_d2h_recorded = False
        self._conveyor_h2d_recorded = [False, False]
        self._conveyor_compute_recorded = [False, False]
        self._decode_staging_recorded = False
        self._wait_ram_reads()
        self.vram_hits = 0
        self.ram_hits = 0
        self.nvme_misses = 0
        self.prefetch_issued = 0
        self.prefetch_hits = 0

    def clear_cache(self) -> None:
        self._drain_pending_prefetch(record_stats=False)
        self._wait_ram_reads()
        self._vram_pool.clear()
        self._ram_pool.clear()
        self._freq.clear()
        self._last_seq.clear()
        self._access_seq = 0

    def close(self) -> None:
        self._drain_pending_prefetch(record_stats=False)
        if self._is_cuda:
            torch.cuda.synchronize(self.device)
        return
