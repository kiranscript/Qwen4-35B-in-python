"""Global 3-tier expert residency manager, CUDA-stream overlap, and Lookahead prefetch."""

from __future__ import annotations

import itertools
import math
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import torch

from .config import Qwen4Config
from .io import PAGE_SIZE
from .pinned import host_empty
from .quant import ExpertSlotLayout, QuantType

if TYPE_CHECKING:
    from .io import BlockReader
    from .model import ExpertOffset

DEFAULT_VRAM_RESERVE_BYTES = 350 * 1024 * 1024
# What the process needs besides the RAM tier: about 1.7 GiB measured before any cache (prototype memprobe.py)
# plus room to grow. Under the Headline benchmark's 4.25 GiB cap this leaves a RAM tier of about 2.2 GiB.
DEFAULT_RAM_RESERVE_BYTES = int(2.05 * 1024**3)
HOST_RAM_ENVELOPE_BYTES = 6 * 1024**3
# Settings of the cache that Headline benchmark runs tune (#25). Spare slots are VRAM bank slots kept free during
# decoding so a cold expert can run without evicting a hot one; the default is this many per routed expert of a token.
DEFAULT_SPARE_SLOTS_PER_ROUTE = 2
# A cache score halves every this many tokens (LFU with decay), so recent routing outweighs old routing.
DEFAULT_DECAY_HALF_LIFE_TOKENS = 8.0
# Lookahead prefetch reads this many of the top predicted experts of the next layer (#25 tunes it). Precision by rank,
# measured on real traces: 0.97, 0.92, 0.87, 0.79, 0.69, 0.60, 0.50, 0.38. Never more than the model's routes per token.
DEFAULT_PREFETCH_K = 5
_RESCALE_ABOVE = 2.0**200

ExpertKey = tuple[int, int]


@dataclass
class _Lookahead:
    """One Lookahead read in flight: an expert being read into a RAM slot that stays held until it has landed."""

    slot: int
    group: int
    started: float
    nbytes: int
    landed: bool = False

    def has_landed(self) -> bool:
        return self.landed


def _always_done() -> bool:
    return True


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

    Never more than what is available after ``overhead_bytes`` (reserve plus the landing slots for NVMe reads).
    A cgroup limit inside the 6 GiB Memory envelope is a hard cap, so the tier fills it up to ``overhead_bytes``.
    Without one the tier is at most a quarter of the smaller of host RAM and the envelope.
    """
    budget = max(0, available_bytes - overhead_bytes)
    if cgroup_max_bytes is not None and cgroup_max_bytes <= HOST_RAM_ENVELOPE_BYTES:
        return min(budget, max(0, cgroup_max_bytes - overhead_bytes))
    if total_bytes > 0:
        budget = min(budget, min(total_bytes, HOST_RAM_ENVELOPE_BYTES) // 4)
    return budget


def _validate_cache_mb(name: str, val: float | None) -> None:
    if val is not None and (isinstance(val, bool) or not math.isfinite(val) or val < 0.0):
        raise ValueError(f"{name} must be a non-negative finite number or None, got {val!r}.")


def _resolve_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


class _Pool:
    """The Expert slots of one tier: who owns each slot, and the owner's score.

    Eviction takes the lowest score. ``vacant`` is what a slot nobody owns shows (``-inf`` in the RAM tier, where an
    empty slot is the best victim; ``+inf`` in the VRAM bank, where only owned slots can be evicted). ``+inf`` also
    marks a slot that must not be evicted right now, so :meth:`vacate` leaves it alone.
    """

    def __init__(self, count: int, vacant: float) -> None:
        self.vacant = vacant
        self.slot_of: dict[ExpertKey, int] = {}
        self.owner: list[ExpertKey | None] = [None] * count
        self.score = np.full(count, vacant)

    def assign(self, key: ExpertKey, slot: int, score: float) -> ExpertKey | None:
        """Give ``slot`` to ``key`` and return the expert it evicts, if any."""
        old = self.owner[slot]
        if old is not None:
            del self.slot_of[old]
        self.slot_of[key], self.owner[slot], self.score[slot] = slot, key, score
        return old

    def vacate(self, slot: int) -> None:
        old = self.owner[slot]
        if old is not None:
            del self.slot_of[old]
            self.owner[slot] = None
        if self.score[slot] != math.inf:
            self.score[slot] = self.vacant

    def weakest(self) -> tuple[int, float]:
        """The slot with the lowest score, and that score (``(-1, inf)`` for a pool with no slots)."""
        if not len(self.score):
            return -1, math.inf
        slot = int(self.score.argmin())
        return slot, float(self.score[slot])

    def clear(self) -> None:
        self.slot_of.clear()
        self.owner = [None] * len(self.owner)
        self.score[:] = self.vacant


class ResidencyManager:
    """Global 3-tier expert residency: the VRAM bank, the RAM tier and the SSD (ADR-0005, amended).

    The VRAM bank and the RAM tier hold different experts, never the same one. Scores are LFU with decay: each use
    of an expert adds an increment that grows by a factor of two every ``decay_half_life`` tokens, so scores need no
    ageing pass. A missed expert joins the VRAM bank only if it outscores the weakest resident, and the expert it
    evicts moves down to the RAM tier only if it outscores that tier's weakest.

    Decoding runs missed experts from **Spare slots**: ``spare_slots`` extra VRAM bank slots that are free between
    layers. A miss is copied into one, runs from it, and if it is then admitted the slot simply becomes its home, so
    admission needs no copy. SSD reads land directly in RAM-tier slots (the tier has at least one route's worth of
    slots for this), where an expert that is not admitted to the bank stays as a RAM entry. A RAM slot is never reused
    while an SSD read or a GPU copy still targets it: each is held (generation-stamped, so a newer hold outlives an
    older one) until its read has landed or its copy's CUDA event is done.

    **Conveyor prefill** still streams cold experts through GPU **Staging buffers** from a host landing area.
    """

    def __init__(
        self,
        config: Qwen4Config,
        expert_offsets: dict[ExpertKey, ExpertOffset],
        reader: BlockReader,
        *,
        device: torch.device | str = "cpu",
        vram_cache_mb: float | None = None,
        ram_cache_mb: float | None = None,
        prefetch: bool = True,
        prefetch_k: int = DEFAULT_PREFETCH_K,
        vram_reserve_bytes: int = DEFAULT_VRAM_RESERVE_BYTES,
        ram_reserve_bytes: int = DEFAULT_RAM_RESERVE_BYTES,
        vram_budget_bytes: int | None = None,
        ram_budget_bytes: int | None = None,
        staging_slots: int | None = None,
        spare_slots: int | None = None,
        decay_half_life: float = DEFAULT_DECAY_HALF_LIFE_TOKENS,
        stats_callback: Callable[[int, float], None] | None = None,
    ) -> None:
        _validate_cache_mb("vram_cache_mb", vram_cache_mb)
        _validate_cache_mb("ram_cache_mb", ram_cache_mb)
        if vram_reserve_bytes < 0 or ram_reserve_bytes < 0:
            raise ValueError("vram_reserve_bytes and ram_reserve_bytes must be non-negative.")
        if vram_budget_bytes is not None and vram_budget_bytes < 0:
            raise ValueError(f"vram_budget_bytes must be non-negative, got {vram_budget_bytes}.")
        if ram_budget_bytes is not None and ram_budget_bytes < 0:
            raise ValueError(f"ram_budget_bytes must be non-negative, got {ram_budget_bytes}.")
        if not (math.isfinite(decay_half_life) and decay_half_life > 0.0):
            raise ValueError(f"decay_half_life must be a positive number of tokens, got {decay_half_life!r}.")

        self.config = config
        self.expert_offsets = expert_offsets
        self.reader = reader
        self.device = _resolve_device(device)
        if isinstance(prefetch_k, bool) or not isinstance(prefetch_k, int) or prefetch_k < 0:
            raise ValueError(f"prefetch_k must be a non-negative integer, got {prefetch_k!r}.")
        # Lookahead is on when asked for and k > 0; it never reads more experts than a token routes to.
        self.prefetch_k = min(prefetch_k, config.num_experts_per_tok)
        self.prefetch = bool(prefetch) and self.prefetch_k > 0
        self.stats_callback = stats_callback
        self.decay_half_life = float(decay_half_life)

        has_q4_1 = any(loc.down_quant_type == QuantType.Q4_1 for loc in expert_offsets.values())
        down_max_qt = QuantType.Q4_1 if has_q4_1 else QuantType.Q4_0
        self.layout = ExpertSlotLayout(
            hidden_size=config.hidden_size,
            intermediate_size=config.moe_intermediate_size,
            down_max_quant_type=down_max_qt,
        )
        self.head_offsets = self._head_offsets(config, expert_offsets, self.layout)
        slot_bytes = self.layout.slot_bytes
        routes = config.num_experts_per_tok
        total_experts = config.num_hidden_layers * config.num_experts

        if staging_slots is None:
            resolved_staging = max(2 * routes, 16)
        elif staging_slots < routes:
            raise ValueError(f"staging_slots ({staging_slots}) must be >= num_experts_per_tok ({routes}).")
        else:
            resolved_staging = staging_slots
        self.staging_slots = resolved_staging
        staging_bytes = resolved_staging * slot_bytes

        # A decoded layer's misses each need a Spare slot, so fewer than one route's worth would stall decoding.
        self.spare_slots = DEFAULT_SPARE_SLOTS_PER_ROUTE * routes if spare_slots is None else spare_slots
        if self.spare_slots < routes:
            raise ValueError(f"spare_slots ({self.spare_slots}) must be >= num_experts_per_tok ({routes}).")
        spare_bytes = self.spare_slots * slot_bytes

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
            usable_vram = max(0, free_vram - vram_reserve_bytes - staging_bytes - spare_bytes)
            self.vram_slots = min(total_experts, usable_vram // slot_bytes)

        # Prefill streams NVMe reads through one host landing area (``staging_slots`` slots); decoding reads straight
        # into the RAM tier, which therefore never has fewer slots than one route needs.
        landing_slots = max(resolved_staging, 1)
        if ram_cache_mb is not None:
            requested_ram = int(ram_cache_mb * 1024 * 1024) // slot_bytes
        else:
            overhead = ram_reserve_bytes + landing_slots * slot_bytes
            if ram_budget_bytes is None:
                usable_ram = default_ram_tier_budget_bytes(
                    available_bytes=available_host_ram_bytes(),
                    total_bytes=total_host_ram_bytes(),
                    cgroup_max_bytes=cgroup_memory_max_bytes(),
                    overhead_bytes=overhead,
                )
            else:
                usable_ram = max(0, ram_budget_bytes - overhead)
            requested_ram = usable_ram // slot_bytes
        self.ram_slots = min(total_experts, max(requested_ram, routes))

        self._is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.vram_bank = torch.empty(
            (self.vram_slots + self.spare_slots, slot_bytes), dtype=torch.uint8, device=self.device
        )
        self.staging = torch.empty((self.staging_slots, slot_bytes), dtype=torch.uint8, device=self.device)

        def host_slots(count: int) -> torch.Tensor:
            return host_empty(count * slot_bytes, pin=self._is_cuda).view(count, slot_bytes)

        self.ram_tier = host_slots(self.ram_slots)
        self._landing = host_slots(landing_slots)

        self._copy_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=self.device) if self._is_cuda else None
        self._demand_copy_done: torch.cuda.Event | None = torch.cuda.Event() if self._is_cuda else None
        self._demand_copy_recorded = False
        self._conveyor_h2d_done: list[torch.cuda.Event] = (
            [torch.cuda.Event(), torch.cuda.Event()] if self._is_cuda else []
        )
        self._conveyor_h2d_recorded = [False, False]
        self._conveyor_compute_done: list[torch.cuda.Event] = (
            [torch.cuda.Event(), torch.cuda.Event()] if self._is_cuda else []
        )
        self._conveyor_compute_recorded = [False, False]

        self._vram = _Pool(self.vram_bank.shape[0], math.inf)
        self._vram_free: list[int] = list(reversed(range(self.vram_bank.shape[0])))
        self._ram = _Pool(self.ram_slots, -math.inf)
        # Per RAM slot: the generation of its newest hold, and the holds (slot, generation, "is it done?") still open.
        self._ram_generation = [0] * self.ram_slots
        self._holds: list[tuple[int, int, Callable[[], bool]]] = []
        self._pinned_ram: list[int] = []  # slots in use by the operation being queued, held once it is
        self._prefetched: set[ExpertKey] = set()  # RAM entries read by Lookahead (landed or not) and not used since
        self._lookahead: dict[ExpertKey, _Lookahead] = {}  # Lookahead reads that have not landed yet
        self._misses: list[tuple[ExpertKey, int, int]] = []  # (expert, Spare slot, RAM slot) of the last decoded layer

        self._experts_per_layer = config.num_experts
        self._score = np.zeros(total_experts)
        self._increment = 1.0
        self._growth = 2.0 ** (1.0 / self.decay_half_life)

        self.vram_hits = 0
        self.ram_hits = 0
        self.nvme_misses = 0
        self.prefetch_issued = 0
        self.prefetch_hits = 0

    @property
    def vram_resident(self) -> dict[ExpertKey, int]:
        """The experts cached in the VRAM bank and their bank slot."""
        return self._vram.slot_of

    @property
    def ram_resident(self) -> dict[ExpertKey, int]:
        """The experts cached in the RAM tier and their slot."""
        return self._ram.slot_of

    # -- scores -----------------------------------------------------------------------------------------------------

    def _advance_clock(self) -> None:
        """A token has passed: later uses count for more than earlier ones."""
        self._increment *= self._growth
        if self._increment > _RESCALE_ABOVE:
            factor = 1.0 / self._increment
            for scores in (self._score, self._vram.score, self._ram.score):
                scores *= factor
            self._increment = 1.0

    def _touch(self, key: ExpertKey, *, uses: int = 1) -> float:
        """Count ``uses`` tokens routed to ``key``; every token of a prompt chunk counts, so prompts teach the cache."""
        index = key[0] * self._experts_per_layer + key[1]
        self._score[index] += uses * self._increment
        return float(self._score[index])

    def _score_of(self, key: ExpertKey) -> float:
        return float(self._score[key[0] * self._experts_per_layer + key[1]])

    # -- RAM slot holds ---------------------------------------------------------------------------------------------

    def _fence(self) -> Callable[[], bool]:
        """Something that says whether the GPU work queued so far has finished."""
        if not self._is_cuda:
            return _always_done
        event = torch.cuda.Event()
        event.record(torch.cuda.current_stream(self.device))
        return event.query

    def _hold(self, slot: int, done: Callable[[], bool]) -> None:
        """Keep ``slot`` from being evicted or reused until ``done()``. A newer hold replaces an older one."""
        self._ram_generation[slot] += 1
        self._ram.score[slot] = math.inf
        self._holds.append((slot, self._ram_generation[slot], done))

    def _pin(self, slot: int) -> None:
        """Take ``slot`` for the operation being queued; :meth:`_seal_pins` holds it until the GPU is done with it."""
        self._ram_generation[slot] += 1
        self._ram.score[slot] = math.inf
        self._pinned_ram.append(slot)

    def _seal_pins(self) -> None:
        if self._pinned_ram:
            done = self._fence()
            for slot in self._pinned_ram:
                self._hold(slot, done)
            self._pinned_ram = []

    def _release_holds(self) -> None:
        """Free the slots whose newest hold is done. A hold that a newer one replaced never frees anything."""
        self._reap_lookahead()
        live = []
        for slot, generation, done in self._holds:
            if self._ram_generation[slot] != generation:
                continue
            if done():
                owner = self._ram.owner[slot]
                self._ram.score[slot] = -math.inf if owner is None else self._score_of(owner)
            else:
                live.append((slot, generation, done))
        self._holds = live

    def _ram_take(self, key: ExpertKey, *, may_wait: bool = False) -> int | None:
        """Give ``key`` the weakest RAM slot nobody is using, or ``None`` if every slot is in use."""
        slot, score = self._ram.weakest()
        if score == math.inf and may_wait and slot >= 0:
            if self._is_cuda:
                torch.cuda.current_stream(self.device).synchronize()
            self._release_holds()
            slot, score = self._ram.weakest()
        if slot < 0 or score == math.inf:
            return None
        evicted = self._ram.assign(key, slot, math.inf)
        if evicted is not None:
            self._prefetched.discard(evicted)
        return slot

    # -- admission --------------------------------------------------------------------------------------------------

    def _demote(self, key: ExpertKey, bank_slot: int) -> None:
        """Copy the expert just evicted from bank slot ``bank_slot`` to the RAM tier if it outscores its weakest."""
        slot, weakest = self._ram.weakest()
        if slot < 0 or not self._score_of(key) > weakest:
            return
        evicted = self._ram.assign(key, slot, math.inf)
        if evicted is not None:
            self._prefetched.discard(evicted)
        self._pin(slot)
        self.ram_tier[slot].copy_(self.vram_bank[bank_slot], non_blocking=self._is_cuda)

    def _make_room(self, score: float) -> int | None:
        """A bank slot for an expert with ``score``: a free one, or the weakest resident's if it is outscored."""
        if len(self._vram.slot_of) < self.vram_slots:
            return self._vram_free.pop()
        slot, weakest = self._vram.weakest()
        if slot < 0 or not score > weakest:
            return None
        evicted = self._vram.owner[slot]
        assert evicted is not None
        self._vram.vacate(slot)
        self._demote(evicted, slot)
        return slot

    @staticmethod
    def _head_offsets(
        config: Qwen4Config, expert_offsets: dict[ExpertKey, ExpertOffset], layout: ExpertSlotLayout
    ) -> dict[int, int]:
        """Each layer's head offset: where its matrices start within a page of the GGUF (see ``ExpertSlotLayout``).

        Every expert in a layer, and its gate, up and down matrices, must share it, and each matrix must fit in its
        region of an Expert slot once read from the page it starts in. The loader guarantees both for a real GGUF.
        """
        heads: dict[int, int] = {}
        for layer in range(config.num_hidden_layers):
            head = expert_offsets[(layer, 0)].gate_offset % PAGE_SIZE
            for expert in range(config.num_experts):
                loc = expert_offsets[(layer, expert)]
                if {loc.gate_offset % PAGE_SIZE, loc.up_offset % PAGE_SIZE, loc.down_offset % PAGE_SIZE} != {head}:
                    raise ValueError(
                        f"Layer {layer} expert {expert} does not start at byte {head} of a {PAGE_SIZE}-byte page "
                        f"like the layer's other expert matrices."
                    )
            loc = expert_offsets[(layer, 0)]
            for nbytes, region_start, region_end in (
                (loc.gate_bytes, layout.gate_offset, layout.up_offset),
                (loc.up_bytes, layout.up_offset, layout.down_offset),
                (loc.down_bytes, layout.down_offset, layout.slot_bytes),
            ):
                if head + nbytes > region_end - region_start:
                    raise ValueError(f"Layer {layer}'s expert matrices do not fit an Expert slot region.")
            heads[layer] = head
        return heads

    def _expert_reads(self, key: ExpertKey, dst_slot: torch.Tensor) -> tuple[list[tuple[int, int, int]], int]:
        """The reads that fill ``dst_slot`` with one expert straight from disk, and the bytes of expert they carry.

        Each matrix is read from the page it starts in, into its page-aligned region of the slot, so that it lands
        ``head_offset`` bytes into the region.
        """
        loc = self.expert_offsets[key]
        layout = self.layout
        head = self.head_offsets[key[0]]
        base = dst_slot.data_ptr()
        reads = [
            (file_offset - head, -(-(head + nbytes) // PAGE_SIZE) * PAGE_SIZE, base + region)
            for file_offset, nbytes, region in (
                (loc.gate_offset, loc.gate_bytes, layout.gate_offset),
                (loc.up_offset, loc.up_bytes, layout.up_offset),
                (loc.down_offset, loc.down_bytes, layout.down_offset),
            )
        ]
        return reads, loc.gate_bytes + loc.up_bytes + loc.down_bytes

    def _await_reads(self, group: int, started: float, total_bytes: int, *, record_stats: bool = True) -> None:
        """Wait for a group of expert reads. The stats count the time from submitting the reads to seeing them done."""
        self.reader.wait(group)
        if record_stats and self.stats_callback is not None and total_bytes > 0:
            self.stats_callback(total_bytes, max(time.perf_counter() - started, 1e-9))

    def _submit_into(self, targets: dict[ExpertKey, torch.Tensor]) -> tuple[int, int]:
        """Queue the reads of ``targets`` (expert -> slot to land in) and return their group and expert bytes."""
        reads: list[tuple[int, int, int]] = []
        total_bytes = 0
        for key, dst in targets.items():
            key_reads, key_bytes = self._expert_reads(key, dst)
            reads.extend(key_reads)
            total_bytes += key_bytes
        return self.reader.submit(reads), total_bytes

    # -- Lookahead prefetch -----------------------------------------------------------------------------------------

    def _land(self, key: ExpertKey, *, record_stats: bool = True) -> None:
        """Wait for the Lookahead read of ``key``. Its slot is freed by its hold once the group has landed."""
        entry = self._lookahead.pop(key)
        self._await_reads(entry.group, entry.started, entry.nbytes, record_stats=record_stats)
        entry.landed = True

    def _reap_lookahead(self) -> None:
        """Collect the Lookahead reads that have finished on their own (wrong guesses end here), without blocking."""
        for key in [key for key, entry in self._lookahead.items() if self.reader.done(entry.group)]:
            self._land(key, record_stats=False)

    def _land_prefetch(self, target_layer: int | None = None, *, record_stats: bool = True) -> None:
        """Wait for the Lookahead reads in flight into ``target_layer`` (every layer if ``None``)."""
        for key in [key for key in self._lookahead if target_layer is None or key[0] == target_layer]:
            self._land(key, record_stats=record_stats)
        self._release_holds()

    def schedule_prefetch(self, layer_idx: int, predicted_expert_ids: Sequence[int] | torch.Tensor) -> None:
        """Read the top ``prefetch_k`` of the experts predicted for ``layer_idx`` that are not cached, into RAM slots.

        Each expert is its own read group, so a layer waits only for the guesses it uses. A guess nothing uses lands
        in the background and stays as an ordinary RAM entry (its score is still zero, so it goes first). Reads only
        take RAM slots beyond one route's worth, which the demand reads of a layer need, and beyond the reads still in
        flight.
        """
        if not self.prefetch:
            return
        self._release_holds()
        room = self.ram_slots - self.config.num_experts_per_tok - len(self._lookahead)
        ranked = predicted_expert_ids.tolist() if torch.is_tensor(predicted_expert_ids) else predicted_expert_ids
        for eid in list(dict.fromkeys(int(e) for e in ranked))[: self.prefetch_k]:
            key = (layer_idx, eid)
            if key in self._vram.slot_of or key in self._ram.slot_of:
                continue
            if room <= 0:
                break
            slot = self._ram_take(key)
            if slot is None:
                break
            started = time.perf_counter()
            group, nbytes = self._submit_into({key: self.ram_tier[slot]})
            entry = _Lookahead(slot, group, started, nbytes)
            self._lookahead[key] = entry
            self._prefetched.add(key)
            self._hold(slot, entry.has_landed)
            self.prefetch_issued += 1
            room -= 1

    def _count_ram_use(self, key: ExpertKey) -> None:
        if key in self._prefetched:  # it was read from the SSD for this use, ahead of time
            self._prefetched.discard(key)
            self.nvme_misses += 1
            self.prefetch_hits += 1
        else:
            self.ram_hits += 1

    # -- decoding ---------------------------------------------------------------------------------------------------

    def resolve_decode(
        self, layer_idx: int, expert_ids: Sequence[int], predicted_next: Sequence[int] | torch.Tensor | None = None
    ) -> list[int]:
        """Choose a VRAM bank slot for each expert one decode token routes to in ``layer_idx``.

        VRAM hits keep their slot. Every other expert is copied into a Spare slot, from the RAM tier or from an SSD
        read that blocks here, and runs from there. Nothing is evicted yet: :meth:`admit_decode` applies the
        admissions once the graph that reads these slots has been replayed.

        This layer's own SSD reads are submitted first. Only then does ``predicted_next`` (layer ``layer_idx + 1``'s
        experts, best guess first) start its **Lookahead prefetch**, so a guess can neither queue ahead of a demand
        read nor take a RAM entry this layer is about to use (those are held from the moment they are chosen).
        """
        if layer_idx == 0:
            self._advance_clock()
        self.admit_decode()
        self._release_holds()

        slots: list[int] = []
        placed: dict[ExpertKey, int] = {}
        ready: list[tuple[int, int]] = []  # (Spare slot, RAM slot) of RAM entries that have landed
        landing: list[tuple[int, int, ExpertKey]] = []  # (Spare slot, RAM slot, expert) still being read by Lookahead
        reads: dict[ExpertKey, int] = {}
        order: list[tuple[int, int]] = []  # (Spare slot, RAM slot) of the demand reads
        for eid in expert_ids:
            key = (layer_idx, eid)
            score = self._touch(key)
            if key in placed:
                slots.append(placed[key])
                continue
            if key in self._vram.slot_of:
                slot = self._vram.slot_of[key]
                self.vram_hits += 1
                self._vram.score[slot] = score
                slots.append(slot)
                continue
            spare = self._vram_free.pop()
            if key in self._ram.slot_of:
                ram_slot = self._ram.slot_of[key]
                self._count_ram_use(key)
                self._pin(ram_slot)
                if key in self._lookahead:
                    landing.append((spare, ram_slot, key))
                else:
                    ready.append((spare, ram_slot))
            else:
                self.nvme_misses += 1
                taken = self._ram_take(key, may_wait=True)
                if taken is None:
                    raise RuntimeError("The RAM tier has no free slot to read an expert into.")
                ram_slot = taken
                reads[key] = ram_slot
                self._pin(ram_slot)
                order.append((spare, ram_slot))
            placed[key] = spare
            self._misses.append((key, spare, ram_slot))
            slots.append(spare)

        demand: tuple[int, float, int] | None = None
        if reads:
            started = time.perf_counter()
            group, total_bytes = self._submit_into({key: self.ram_tier[slot] for key, slot in reads.items()})
            demand = (group, started, total_bytes)
        if predicted_next is not None:
            self.schedule_prefetch(layer_idx + 1, predicted_next)

        def copy(spare: int, ram_slot: int) -> None:
            self.vram_bank[spare].copy_(self.ram_tier[ram_slot], non_blocking=self._is_cuda)

        for spare, ram_slot in ready:
            copy(spare, ram_slot)
        for spare, ram_slot, key in landing:  # a right guess: wait for it alone, not for the wrong ones beside it
            if key in self._lookahead:  # unless it landed meanwhile and was collected
                self._land(key)
            copy(spare, ram_slot)
        if demand is not None:
            self._await_reads(*demand)
            for spare, ram_slot in order:
                copy(spare, ram_slot)
        self._seal_pins()
        return slots

    def admit_decode(self) -> None:
        """Apply the cache admissions of the last :meth:`resolve_decode`, once its slots have been consumed.

        An admitted expert keeps the Spare slot it ran from, the slot of the resident it evicts becomes a Spare slot,
        and the evicted resident is copied down to the RAM tier if it outscores that tier's weakest.
        """
        misses, self._misses = self._misses, []
        for key, spare, ram_slot in misses:
            room = self._make_room(self._score_of(key))
            if room is None:
                self._vram_free.append(spare)  # a cold expert: it stays in the RAM tier only
                continue
            self._vram_free.append(room)
            self._vram.assign(key, spare, self._score_of(key))
            self._ram.vacate(ram_slot)  # the tiers never hold the same expert
        self._seal_pins()

    # -- Conveyor prefill -------------------------------------------------------------------------------------------

    def _compute_prefill_batches(
        self,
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
        """Add to ``out`` what the experts in rows ``slots`` of ``pool`` give the routes grouped under them."""
        from .kernels import triton_moe_prefill

        no_slots = pool[:0]
        triton_moe_prefill(
            x, pool, no_slots, slots, counts, route_ids, route_weights, self.layout, down_quant_type,
            top_k=top_k, head_offset=head_offset, out=out,
        )  # fmt: skip

    @staticmethod
    def _group_active_experts(
        top_k_index: torch.Tensor, top_k_weights: torch.Tensor
    ) -> tuple[list[tuple[int, int, int]], torch.Tensor, torch.Tensor]:
        """Group a chunk's routes by expert: ``(expert, first route, route count)`` for each expert used, in expert
        order, then the route IDs (``token * top_k + k``) and weights, sorted to match."""
        flat_eids = top_k_index.reshape(-1)
        order = torch.argsort(flat_eids, stable=True)
        unique_eids, counts = torch.unique_consecutive(flat_eids[order], return_counts=True)
        counts_list = counts.tolist()
        starts = [0, *itertools.accumulate(counts_list)][:-1]
        spans = list(zip(unique_eids.tolist(), starts, counts_list, strict=True))
        return spans, order.int(), top_k_weights.reshape(-1)[order]

    def _run_spans(
        self,
        x: torch.Tensor,
        pool: torch.Tensor,
        spans: Sequence[tuple[int, int, int]],
        route_ids: torch.Tensor,
        route_weights: torch.Tensor,
        down_quant_type: QuantType,
        *,
        top_k: int,
        head_offset: int,
        out: torch.Tensor,
    ) -> None:
        """One batched launch for the experts in ``spans`` as ``(pool row, first route, route count)``."""
        ranges = [slice(start, start + count) for _, start, count in spans]
        self._compute_prefill_batches(
            x, pool, [row for row, _, _ in spans], [count for _, _, count in spans],
            torch.cat([route_ids[r] for r in ranges]), torch.cat([route_weights[r] for r in ranges]), down_quant_type,
            top_k=top_k, head_offset=head_offset, out=out,
        )  # fmt: skip

    def _admit_streamed(self, key: ExpertKey, staged: torch.Tensor, host_copy: torch.Tensor | None) -> None:
        """After a prefill chunk ran ``key`` from the Staging buffer: cache it in the VRAM bank or the RAM tier."""
        score = self._score_of(key)
        room = self._make_room(score)
        if room is not None:
            self.vram_bank[room].copy_(staged, non_blocking=self._is_cuda)
            self._vram.assign(key, room, score)
            if key in self._ram.slot_of:
                self._ram.vacate(self._ram.slot_of[key])  # the tiers never hold the same expert
            return
        if host_copy is None:
            return  # already in the RAM tier
        slot, weakest = self._ram.weakest()
        if slot >= 0 and score > weakest:
            evicted = self._ram.assign(key, slot, math.inf)
            if evicted is not None:
                self._prefetched.discard(evicted)
            self._pin(slot)
            self.ram_tier[slot].copy_(host_copy)

    def execute_prefill(
        self,
        layer_idx: int,
        hidden_states: torch.Tensor,
        top_k_index: torch.Tensor,
        top_k_weights: torch.Tensor,
        down_quant_type: QuantType,
    ) -> torch.Tensor:
        """Execute Conveyor prefill for one layer chunk across VRAM bank, RAM tier, and NVMe."""
        if hidden_states.shape[0] == 0:
            return torch.empty_like(hidden_states)

        if layer_idx == 0:
            self._advance_clock()
        self.admit_decode()
        self._release_holds()
        self._land_prefetch(layer_idx)
        head = self.head_offsets[layer_idx]
        if self._is_cuda and self._demand_copy_recorded and self._demand_copy_done is not None:
            self._demand_copy_done.synchronize()
            self._demand_copy_recorded = False

        top_k = int(top_k_index.shape[1])
        spans, route_ids, route_weights = self._group_active_experts(top_k_index, top_k_weights)
        vram_spans: list[tuple[int, int, int]] = []
        stream_items: list[tuple[ExpertKey, int, int]] = []
        ram_source: dict[ExpertKey, int] = {}
        for eid, start, count in spans:
            key = (layer_idx, eid)
            score = self._touch(key, uses=count)
            if key in self._vram.slot_of:
                slot = self._vram.slot_of[key]
                self.vram_hits += 1
                self._vram.score[slot] = score
                vram_spans.append((slot, start, count))
                continue
            if key in self._ram.slot_of:
                ram_source[key] = self._ram.slot_of[key]
                self._pin(ram_source[key])  # nothing may reuse the slot before the whole call has read it
                self._count_ram_use(key)
            else:
                self.nvme_misses += 1
            stream_items.append((key, start, count))

        half = max(1, self.staging_slots // 2)
        num_bufs = 2 if self.staging_slots >= 2 else 1
        chunks = [stream_items[i : i + half] for i in range(0, len(stream_items), half)]

        def submit_chunk_io(chunk_idx: int) -> tuple[int, int | None, float, int, dict[ExpertKey, torch.Tensor]]:
            buf_idx = chunk_idx % num_bufs
            nvme_keys = [k for k, _, _ in chunks[chunk_idx] if k not in ram_source]
            if not nvme_keys:
                return buf_idx, None, 0.0, 0, {}
            if self._is_cuda and self._conveyor_h2d_recorded[buf_idx]:
                self._conveyor_h2d_done[buf_idx].synchronize()
                self._conveyor_h2d_recorded[buf_idx] = False
            targets = {key: self._landing[buf_idx * half + idx] for idx, key in enumerate(nvme_keys)}
            started = time.perf_counter()
            group, total_bytes = self._submit_into(targets)
            return buf_idx, group, started, total_bytes, targets

        next_io = submit_chunk_io(0) if chunks else None

        out_acc = torch.zeros_like(hidden_states, dtype=torch.float64)
        if vram_spans:
            self._run_spans(
                hidden_states, self.vram_bank, vram_spans, route_ids, route_weights, down_quant_type,
                top_k=top_k, head_offset=head, out=out_acc,
            )  # fmt: skip

        if not chunks:
            return out_acc.to(hidden_states.dtype)

        compute_stream = torch.cuda.current_stream(self.device) if self._is_cuda else None
        if self._copy_stream is not None and compute_stream is not None:
            self._copy_stream.wait_stream(compute_stream)  # RAM slots may still be receiving demoted experts

        for chunk_idx, chunk in enumerate(chunks):
            assert next_io is not None
            buf_idx, group, started, total_bytes, host_rows = next_io
            next_io = None
            if group is not None:
                self._await_reads(group, started, total_bytes)
            if num_bufs == 2 and chunk_idx + 1 < len(chunks):
                next_io = submit_chunk_io(chunk_idx + 1)

            base_slot = buf_idx * half
            chunk_sources: list[tuple[int, torch.Tensor]] = []
            staged_spans: list[tuple[int, int, int]] = []
            for idx, (key, start, count) in enumerate(chunk):
                s_idx = base_slot + idx
                src = self.ram_tier[ram_source[key]] if key in ram_source else host_rows[key]
                chunk_sources.append((s_idx, src))
                staged_spans.append((s_idx, start, count))

            if self._is_cuda:
                assert self._copy_stream is not None and compute_stream is not None
                if self._conveyor_compute_recorded[buf_idx]:
                    self._copy_stream.wait_event(self._conveyor_compute_done[buf_idx])
                with torch.cuda.stream(self._copy_stream):
                    for s_idx, cpu_src in chunk_sources:
                        self.staging[s_idx].copy_(cpu_src, non_blocking=True)
                    self._conveyor_h2d_done[buf_idx].record(self._copy_stream)
                    self._conveyor_h2d_recorded[buf_idx] = True
                compute_stream.wait_event(self._conveyor_h2d_done[buf_idx])
            else:
                for s_idx, cpu_src in chunk_sources:
                    self.staging[s_idx].copy_(cpu_src)

            self._run_spans(
                hidden_states, self.staging, staged_spans, route_ids, route_weights, down_quant_type,
                top_k=top_k, head_offset=head, out=out_acc,
            )  # fmt: skip

            for (key, _, _), (s_idx, _) in zip(chunk, chunk_sources, strict=True):
                self._admit_streamed(key, self.staging[s_idx], host_rows.get(key))
            if self._is_cuda:
                assert compute_stream is not None
                self._conveyor_compute_done[buf_idx].record(compute_stream)
                self._conveyor_compute_recorded[buf_idx] = True
            if num_bufs == 1 and chunk_idx + 1 < len(chunks):
                next_io = submit_chunk_io(chunk_idx + 1)

        self._seal_pins()
        if self._is_cuda and self._demand_copy_done is not None and any(self._conveyor_h2d_recorded):
            assert self._copy_stream is not None
            self._demand_copy_done.record(self._copy_stream)
            self._demand_copy_recorded = True
        return out_acc.to(hidden_states.dtype)

    # -- lifecycle --------------------------------------------------------------------------------------------------

    def _settle(self, *, record_stats: bool = True) -> None:
        """Finish all pending admissions, reads and copies, so every RAM slot is free to reuse."""
        self.admit_decode()
        self._land_prefetch(record_stats=record_stats)
        if self._is_cuda:
            torch.cuda.synchronize(self.device)
        self._release_holds()

    def reset(self) -> None:
        """Start a new sequence: zero the statistics, keep the cache warm."""
        self._settle(record_stats=False)
        self._conveyor_h2d_recorded = [False, False]
        self._conveyor_compute_recorded = [False, False]
        self.vram_hits = 0
        self.ram_hits = 0
        self.nvme_misses = 0
        self.prefetch_issued = 0
        self.prefetch_hits = 0

    def clear_cache(self) -> None:
        self._settle(record_stats=False)
        self._vram.clear()
        self._vram_free = list(reversed(range(self.vram_bank.shape[0])))
        self._ram.clear()
        self._prefetched.clear()
        self._score[:] = 0.0
        self._increment = 1.0

    def close(self) -> None:
        self._land_prefetch(record_stats=False)
        if self._is_cuda:
            torch.cuda.synchronize(self.device)
