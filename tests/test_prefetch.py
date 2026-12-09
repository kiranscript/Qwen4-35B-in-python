"""Lookahead prefetch (#24): top-k predictions for layer L+1, read after layer L's own reads, never waited on if wrong.

Seam: ``Engine`` on a Tiny config GGUF in a temp folder. Predictions come out of the decode graphs, so the engine tests
need CUDA; the manager-level tests run anywhere. Greedy tokens must not depend on prefetch.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path

import pytest
import torch

from qwen4_ssd import Engine, load_gguf
from qwen4_ssd.io import BlockReader, open_block_reader
from qwen4_ssd.quant import ExpertSlotLayout, QuantType
from qwen4_ssd.residency import ResidencyManager
from tests.test_loader_eager import _build_quantized_tiny_gguf
from tests.test_residency import _build_expert_file, _make_tiny_residency_config, _slot_bytes

PROMPT = [5, 17, 2, 29, 41, 7, 13, 2, 19, 33]
STEPS = 40
needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="decoding replays CUDA graphs")


@pytest.fixture(scope="module")
def tiny_gguf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("prefetch") / "tiny.gguf"
    _build_quantized_tiny_gguf(path, seed=2424)
    return path


def _slot_mb(gguf: Path) -> float:
    """Megabytes of one Expert slot of the Tiny config (its Q4_1 down projections make slots the larger kind)."""
    with load_gguf(gguf, device="cpu", dtype=torch.bfloat16, max_seq_len=64, verify=False) as model:
        cfg = model.config
        layout = ExpertSlotLayout(
            hidden_size=cfg.hidden_size, intermediate_size=cfg.moe_intermediate_size, down_max_quant_type=QuantType.Q4_1
        )
    return layout.slot_bytes / (1024 * 1024)


def _greedy(gguf: Path, **settings: object) -> tuple[list[int], Engine]:
    """Greedy tokens of ``STEPS`` decoded steps, and the (closed) engine for its statistics."""
    model = load_gguf(gguf, device="cuda", dtype=torch.float32, max_seq_len=64, verify=False)
    with Engine(model, max_seq_len=64, kv_dtype=torch.float32, **settings) as engine:  # type: ignore[arg-type]
        token = int(engine.prefill(PROMPT)[-1].argmax())
        tokens = []
        for _ in range(STEPS):
            tokens.append(token)
            token = int(engine.decode_step(token).argmax())
        tokens.append(token)
        return tokens, engine


@needs_cuda
@pytest.mark.parametrize("k", [1, 2, 5], ids=lambda k: f"k{k}")
def test_greedy_tokens_are_the_same_with_prefetch_off_and_at_several_k(tiny_gguf: Path, k: int) -> None:
    caps = {"vram_cache_mb": 0.0, "ram_cache_mb": 8 * _slot_mb(tiny_gguf)}  # every expert comes from RAM or the SSD
    off, _ = _greedy(tiny_gguf, prefetch=False, **caps)
    on, engine = _greedy(tiny_gguf, prefetch=True, prefetch_k=k, **caps)
    assert on == off
    assert engine.stats().prefetch_issued > 0, "the test never exercised a Lookahead read"


class _SpyReader:
    """A reader that logs submissions and can hold chosen groups back, to show what the manager waits for."""

    def __init__(self, inner: BlockReader) -> None:
        self.inner = inner
        self.submits: list[tuple[int, int]] = []  # (reads in the group, group)
        self.blocked: set[int] = set()
        self.not_yet: dict[int, int] = {}  # group -> how many more times ``done`` says no, whatever the SSD has done

    def submit(self, reads: Sequence[tuple[int, int, int]]) -> int:
        group = self.inner.submit(reads)
        self.submits.append((len(reads), group))
        return group

    def done(self, group: int) -> bool:
        if self.not_yet.get(group, 0) > 0:
            self.not_yet[group] -= 1
            return False
        return group not in self.blocked and self.inner.done(group)

    def wait(self, group: int) -> None:
        assert group not in self.blocked, f"waited for read group {group}, a wrong guess nothing needed"
        self.inner.wait(group)

    def unblock_all(self) -> None:
        self.blocked.clear()


def _manager(tmp_path: Path, *, ram_slots: int, prefetch_k: int = 2) -> tuple[ResidencyManager, _SpyReader]:
    cfg = _make_tiny_residency_config(num_layers=3, num_experts=8, top_k=2)
    path = tmp_path / "experts.bin"
    offsets, _ = _build_expert_file(path, cfg, seed=2718)
    reader = _SpyReader(open_block_reader(path))
    slot_mb = (_slot_bytes(cfg) + 1) / (1024 * 1024)
    mgr = ResidencyManager(
        cfg,
        offsets,
        reader,  # type: ignore[arg-type]
        device="cpu",
        vram_cache_mb=0.0,  # nothing is admitted to the bank, so every expert is a RAM entry or an SSD read
        ram_cache_mb=ram_slots * slot_mb,
        prefetch=True,
        prefetch_k=prefetch_k,
    )
    assert mgr.ram_slots == ram_slots
    return mgr, reader


def _close(mgr: ResidencyManager, reader: _SpyReader) -> None:
    reader.unblock_all()
    mgr.close()
    reader.inner.close()


def test_a_layers_own_reads_are_submitted_before_the_lookahead_reads_for_the_next_layer(tmp_path: Path) -> None:
    mgr, reader = _manager(tmp_path, ram_slots=6)
    try:
        mgr.resolve_decode(0, [0, 1], predicted_next=[4, 5, 6])  # k = 2 of the 3 predictions
        # One group for the layer's two missing experts (3 matrices each), then one group per Lookahead expert.
        assert [n for n, _ in reader.submits] == [6, 3, 3]
        assert mgr.prefetch_issued == 2
    finally:
        _close(mgr, reader)


def test_a_wrong_guess_never_delays_the_layer_that_needed_something_else(tmp_path: Path) -> None:
    mgr, reader = _manager(tmp_path, ram_slots=6)
    try:
        mgr.resolve_decode(0, [0, 1], predicted_next=[4, 5])
        reader.blocked = {group for n, group in reader.submits if n == 3}  # the guesses never finish
        slots = mgr.resolve_decode(1, [2, 3])  # layer 1 needs other experts: must not wait for (1, 4) or (1, 5)
        assert len(set(slots)) == 2
        assert mgr.prefetch_hits == 0
        reader.unblock_all()
        mgr.admit_decode()
        # The guesses finish in the background and are ordinary RAM entries with the lowest score: first to go.
        assert {(1, 4), (1, 5)} <= set(mgr.ram_resident)
        wrong = [mgr.ram_resident[key] for key in [(1, 4), (1, 5)]]
        mgr._release_holds()
        assert all(mgr._ram.score[slot] == 0.0 for slot in wrong)
    finally:
        _close(mgr, reader)


def test_a_right_guess_is_waited_for_and_read_only_once(tmp_path: Path) -> None:
    mgr, reader = _manager(tmp_path, ram_slots=6)
    try:
        mgr.resolve_decode(0, [0, 1], predicted_next=[4, 5])
        reads_before = len(reader.submits)
        mgr.resolve_decode(1, [5, 4])
        assert len(reader.submits) == reads_before, "a predicted expert was read a second time"
        assert (mgr.prefetch_hits, mgr.nvme_misses) == (2, 4)
    finally:
        _close(mgr, reader)


def test_lookahead_only_uses_ram_slots_beyond_a_routes_worth(tmp_path: Path) -> None:
    mgr, reader = _manager(tmp_path, ram_slots=2)  # exactly one route's worth: no room for guesses
    try:
        mgr.resolve_decode(0, [0, 1], predicted_next=[4, 5])
        assert mgr.prefetch_issued == 0
    finally:
        _close(mgr, reader)


def test_lookahead_for_the_next_layer_does_not_evict_a_ram_entry_this_layer_hits(tmp_path: Path) -> None:
    mgr, reader = _manager(tmp_path, ram_slots=3)
    try:
        mgr.resolve_decode(0, [0, 1])
        mgr.resolve_decode(0, [2])  # the RAM tier is now full
        before = (mgr.ram_hits, mgr.nvme_misses)
        mgr.resolve_decode(0, [0, 1], predicted_next=[6, 7])  # one guess fits; it must not push out (0, 0) or (0, 1)
        assert (mgr.ram_hits, mgr.nvme_misses) == (before[0] + 2, before[1])
        assert mgr.prefetch_issued == 1
        assert {(0, 0), (0, 1)} <= set(mgr.ram_resident)
    finally:
        _close(mgr, reader)


def test_a_right_guess_that_lands_while_the_next_guesses_are_issued_is_still_used(tmp_path: Path) -> None:
    """A finished guess is collected whenever the manager polls; the layer that needs it must not wait for it twice."""
    mgr, reader = _manager(tmp_path, ram_slots=6)
    try:
        mgr.resolve_decode(0, [0, 1], predicted_next=[4, 5])
        guesses = [group for n, group in reader.submits if n == 3]
        reader.not_yet = {group: 1 for group in guesses}  # unfinished when layer 1 starts, finished a moment later
        mgr.resolve_decode(1, [4, 5], predicted_next=[6])
        assert mgr.prefetch_hits == 2
    finally:
        _close(mgr, reader)


@needs_cuda
@pytest.mark.parametrize("ram_slots", [3, 4], ids=lambda n: f"ram{n}")
@pytest.mark.parametrize("vram_slots", [0, 2], ids=lambda n: f"vram{n}")
def test_greedy_tokens_match_when_a_tiny_ram_tier_forces_slot_reuse_during_prefetch(
    tiny_gguf: Path, ram_slots: int, vram_slots: int
) -> None:
    """The prototype's NaN race: a RAM slot reused while a Lookahead read still filled it. One route is two slots."""
    slot_mb = _slot_mb(tiny_gguf)
    caps = {"vram_cache_mb": vram_slots * slot_mb, "ram_cache_mb": ram_slots * slot_mb}
    off, _ = _greedy(tiny_gguf, prefetch=False, **caps)
    on, engine = _greedy(tiny_gguf, prefetch=True, prefetch_k=2, **caps)
    assert on == off
    assert engine.residency is not None and engine.residency.ram_slots == ram_slots
    assert engine.stats().prefetch_issued > 0


def test_prefetch_k_is_a_named_setting_with_a_default_of_five(tmp_path: Path) -> None:
    from qwen4_ssd import residency

    assert residency.DEFAULT_PREFETCH_K == 5
    mgr, reader = _manager(tmp_path, ram_slots=3)
    try:
        assert mgr.prefetch_k == 2, "k is capped at the routes of a token (2 in the Tiny config)"
        (tmp_path / "bad").mkdir()
        with pytest.raises(ValueError, match="prefetch_k"):
            _manager(tmp_path / "bad", ram_slots=3, prefetch_k=-1)
    finally:
        _close(mgr, reader)


def test_generate_takes_prefetch_k_from_the_command_line() -> None:
    from qwen4_ssd.cli import build_parser

    parse = build_parser().parse_args
    assert parse(["generate", "m.gguf"]).prefetch_k is None  # the engine's DEFAULT_PREFETCH_K applies
    assert parse(["generate", "--prefetch-k", "3", "m.gguf"]).prefetch_k == 3
