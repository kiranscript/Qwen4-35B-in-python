"""The simpler cache (ADR-0005, amended): exclusive VRAM/RAM tiers, Spare slots, LFU with a token half-life.

Seam: ``Engine`` on a Tiny config GGUF in a temp folder, with the eager oracle (``eager``) as the reference. Decoding
replays CUDA graphs on CUDA and goes through the eager prefill path on CPU, so the cache is exercised on both.
"""

from __future__ import annotations

from pathlib import Path

import pytest
import torch

from qwen4_ssd import Engine, load_gguf
from qwen4_ssd.config import Qwen4Config
from qwen4_ssd.io import open_block_reader
from qwen4_ssd.quant import QuantType
from qwen4_ssd.residency import ResidencyManager
from tests.eager_reference import eager, execute_decode, ref_moe
from tests.test_residency import _build_expert_file, _build_tiny_tier3_gguf, _make_tiny_residency_config, _slot_bytes

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
TOL = 1e-2
PROMPT = [5, 17, 2, 29, 41, 7]


def _decode_both(
    path: Path, device: str, steps: int, *, corrupt_resident_after: int | None = None, **cache: object
) -> tuple[float, bool, Engine | None]:
    """Decode ``steps`` greedy tokens on the cached engine and the oracle. Returns (max |dlogit|, tokens equal)."""
    worst, same = 0.0, True
    with (
        eager(load_gguf(path, device=device, dtype=torch.bfloat16, max_seq_len=64, verify=False)) as ref_model,
        Engine(ref_model, max_seq_len=64, kv_dtype=torch.bfloat16, residency=False) as ref,
        load_gguf(path, device=device, dtype=torch.bfloat16, max_seq_len=64, verify=False) as fast_model,
        Engine(fast_model, max_seq_len=64, kv_dtype=torch.bfloat16, residency=True, **cache) as fast,  # type: ignore[arg-type]
    ):
        ref_pre, fast_pre = ref.prefill(PROMPT), fast.prefill(PROMPT)
        worst = float((ref_pre.float() - fast_pre.float()).abs().max())
        token = int(ref_pre[-1].argmax())
        for step in range(steps):
            if step == corrupt_resident_after:
                _corrupt_every_resident_expert(fast)
            r, f = ref.decode_step(token), fast.decode_step(token)
            worst = max(worst, float((r.float() - f.float()).abs().max()))
            same = same and int(r.argmax()) == int(f.argmax())
            token = int(r.argmax())
    return worst, same, None


def _corrupt_every_resident_expert(engine: Engine) -> None:
    res = engine.residency
    assert res is not None and res.vram_resident, "nothing is cached in the VRAM bank to corrupt"
    for (layer, _expert), slot in res.vram_resident.items():
        head = res.head_offsets[layer]
        gate_rows = res.layout.gate_row_bytes * 8
        res.vram_bank[slot, head : head + gate_rows].view(-1, 18)[:, 2:] ^= 0x55  # every block's values, not scales


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prefetch", [False, True], ids=["no_prefetch", "prefetch"])
@pytest.mark.parametrize(
    "caps_mb",
    [(0.0, 0.0), (0.0, 0.08), (0.08, 0.0), (0.08, 0.08), (0.3, 0.08), (2.0, 2.0)],
    ids=["no_cache", "ram_only", "vram_only", "tiny_both", "small_vram", "everything_fits"],
)
def test_tier3_parity_across_vram_and_ram_cache_sizes(
    tmp_path: Path, device: str, prefetch: bool, caps_mb: tuple[float, float]
) -> None:
    path = tmp_path / "tiny.gguf"
    _build_tiny_tier3_gguf(path, seed=8282, num_experts=10, top_k=4)
    worst, same, _ = _decode_both(
        path, device, 8, vram_cache_mb=caps_mb[0], ram_cache_mb=caps_mb[1], prefetch=prefetch and device == "cuda"
    )
    assert same
    assert worst <= TOL


@pytest.mark.parametrize("device", DEVICES)
def test_corrupting_a_cached_slot_makes_the_comparison_fail(tmp_path: Path, device: str) -> None:
    path = tmp_path / "tiny.gguf"
    _build_tiny_tier3_gguf(path, seed=8282, num_experts=10, top_k=4)
    clean, _, _ = _decode_both(path, device, 10, vram_cache_mb=2.0, ram_cache_mb=2.0, prefetch=False)
    assert clean <= TOL
    corrupted, _, _ = _decode_both(
        path, device, 10, corrupt_resident_after=5, vram_cache_mb=2.0, ram_cache_mb=2.0, prefetch=False
    )
    assert corrupted > TOL


def test_the_lru_toggle_is_gone(tmp_path: Path) -> None:
    from qwen4_ssd.cli import build_parser

    path = tmp_path / "tiny.gguf"
    _build_tiny_tier3_gguf(path, num_experts=6)
    with load_gguf(path, device="cpu", dtype=torch.bfloat16, max_seq_len=64, verify=False) as model:
        with pytest.raises(TypeError):
            Engine(model, max_seq_len=64, cache_policy="lru")  # type: ignore[call-arg]
    with pytest.raises(SystemExit):
        build_parser().parse_args(["generate", "--cache-policy", "lru", "m.gguf"])


def _cache_manager(
    tmp_path: Path, device: str, *, vram_slots: int, ram_slots: int, **settings: object
) -> tuple[ResidencyManager, object, Qwen4Config]:
    cfg = _make_tiny_residency_config(num_layers=2, num_experts=8, top_k=2)
    exp_path = tmp_path / "experts.bin"
    offsets, ref_experts = _build_expert_file(exp_path, cfg, seed=31415)
    reader = open_block_reader(exp_path)
    slot_mb = (_slot_bytes(cfg) + 1) / (1024 * 1024)
    mgr = ResidencyManager(
        cfg,
        offsets,
        reader,
        device=device,
        vram_cache_mb=vram_slots * slot_mb,
        ram_cache_mb=ram_slots * slot_mb,
        prefetch=False,
        **settings,  # type: ignore[arg-type]
    )
    assert mgr.vram_slots == vram_slots
    return mgr, (reader, ref_experts), cfg


def _run(mgr: ResidencyManager, cfg: Qwen4Config, device: str, layer: int, ids: list[int]) -> torch.Tensor:
    x = torch.full((1, cfg.hidden_size), 0.1, device=device, dtype=torch.bfloat16)
    w = torch.full((1, len(ids)), 1.0 / len(ids), device=device)
    return execute_decode(mgr, layer, x, torch.tensor([ids], device=device), w, QuantType.Q4_1)


@pytest.mark.parametrize("device", DEVICES)
def test_cold_experts_run_from_spare_slots_without_evicting_hot_ones(tmp_path: Path, device: str) -> None:
    mgr, (reader, ref_experts), cfg = _cache_manager(tmp_path, device, vram_slots=2, ram_slots=2)
    try:
        x = torch.full((1, cfg.hidden_size), 0.1, device=device, dtype=torch.bfloat16)
        for _ in range(3):
            _run(mgr, cfg, device, 0, [0, 1])  # hot
        assert (mgr.vram_hits, mgr.nvme_misses) == (4, 2)
        ids = torch.tensor([[2, 3]], device=device)
        w = torch.full((1, 2), 0.5, device=device)
        cold = execute_decode(mgr, 0, x, ids, w, QuantType.Q4_1)  # one-shot misses
        ref = [(g.to(device), u.to(device), d.to(device)) for g, u, d in ref_experts[0]]
        torch.testing.assert_close(cold, ref_moe(x, ref, ids, w).to(x.dtype), rtol=0, atol=TOL)
        _run(mgr, cfg, device, 0, [0, 1])
        assert mgr.vram_hits == 6, "the cold experts must not have evicted the hot ones"
        assert set(mgr.vram_resident) == {(0, 0), (0, 1)}
    finally:
        mgr.close()
        reader.close()  # type: ignore[attr-defined]


@pytest.mark.parametrize("device", DEVICES)
def test_the_tiers_hold_different_experts_and_a_demoted_expert_hits_the_ram_tier(tmp_path: Path, device: str) -> None:
    mgr, (reader, _), cfg = _cache_manager(tmp_path, device, vram_slots=2, ram_slots=4)
    try:
        for _ in range(2):
            _run(mgr, cfg, device, 0, [0, 1])
        for _ in range(4):  # (2, 3) overtakes (0, 1), which move down to the RAM tier
            _run(mgr, cfg, device, 0, [2, 3])
        assert set(mgr.vram_resident) == {(0, 2), (0, 3)}
        assert set(mgr.vram_resident).isdisjoint(mgr.ram_resident)
        assert {(0, 0), (0, 1)} <= set(mgr.ram_resident)
        before = mgr.ram_hits
        _run(mgr, cfg, device, 0, [0, 1])
        assert mgr.ram_hits == before + 2
    finally:
        mgr.close()
        reader.close()  # type: ignore[attr-defined]


@pytest.mark.parametrize("device", DEVICES)
def test_scores_decay_with_the_half_life(tmp_path: Path, device: str) -> None:
    def tokens_until_newcomer_is_admitted(half_life: float) -> int:
        mgr, (reader, _), cfg = _cache_manager(tmp_path, device, vram_slots=1, ram_slots=2, decay_half_life=half_life)
        try:
            for _ in range(10):  # (0, 0) is hot for ten tokens
                _run(mgr, cfg, device, 0, [0])
            for n in range(1, 400):  # then only (0, 1) is used
                _run(mgr, cfg, device, 0, [1])
                if (0, 1) in mgr.vram_resident:
                    return n
            raise AssertionError("the newcomer was never admitted")
        finally:
            mgr.close()
            reader.close()  # type: ignore[attr-defined]

    fast, slow = tokens_until_newcomer_is_admitted(2.0), tokens_until_newcomer_is_admitted(32.0)
    assert fast < slow


def test_spare_slots_and_half_life_are_named_documented_settings(tmp_path: Path) -> None:
    from qwen4_ssd import residency

    assert residency.DEFAULT_DECAY_HALF_LIFE_TOKENS == pytest.approx(8.0)
    mgr, (reader, _), cfg = _cache_manager(tmp_path, "cpu", vram_slots=3, ram_slots=3, spare_slots=5)
    try:
        assert mgr.spare_slots == 5
        assert mgr.vram_bank.shape[0] == 3 + 5
        default, _ = mgr.spare_slots, None
        assert default == 5
    finally:
        mgr.close()
        reader.close()  # type: ignore[attr-defined]
    with pytest.raises(ValueError, match="spare_slots"):
        _cache_manager(tmp_path, "cpu", vram_slots=1, ram_slots=1, spare_slots=1)
    with pytest.raises(ValueError, match="decay_half_life"):
        _cache_manager(tmp_path, "cpu", vram_slots=1, ram_slots=1, decay_half_life=0.0)


def test_a_newer_hold_on_a_ram_slot_outlives_an_older_one(tmp_path: Path) -> None:
    """Per-slot generation counters: finishing an old copy must not free a slot that a newer copy still targets."""
    mgr, (reader, _), _cfg = _cache_manager(tmp_path, "cpu", vram_slots=1, ram_slots=3)
    try:
        newest_done = [False]
        mgr._hold(0, lambda: True)  # an older copy that has finished
        mgr._hold(0, lambda: newest_done[0])  # a newer copy that is still running
        mgr._release_holds()
        assert mgr._ram.score[0] == float("inf"), "the finished old copy freed a slot the new copy still uses"
        newest_done[0] = True
        mgr._release_holds()
        assert mgr._ram.score[0] == float("-inf")
    finally:
        mgr.close()
        reader.close()  # type: ignore[attr-defined]


@pytest.mark.parametrize("device", DEVICES)
def test_prefetch_reads_in_flight_never_land_in_a_slot_that_is_reused(tmp_path: Path, device: str) -> None:
    """The prototype's NaN bug: a RAM slot reused while a prefetch still read into it. A small RAM tier forces reuse."""
    cfg = _make_tiny_residency_config(num_layers=2, num_experts=8, top_k=2)
    exp_path = tmp_path / "experts.bin"
    offsets, ref_experts = _build_expert_file(exp_path, cfg, seed=2718)
    slot_mb = (_slot_bytes(cfg) + 1) / (1024 * 1024)
    x = (torch.randn((1, cfg.hidden_size), generator=torch.Generator().manual_seed(3)) * 0.5).to(device).bfloat16()
    ref = {layer: [(g.to(device), u.to(device), d.to(device)) for g, u, d in ref_experts[layer]] for layer in (0, 1)}
    w = torch.tensor([[0.6, 0.4]], device=device)
    with open_block_reader(exp_path) as reader:
        # Four RAM slots: one route's worth plus two for Lookahead reads, so every layer reuses slots.
        mgr = ResidencyManager(
            cfg, offsets, reader, device=device, vram_cache_mb=slot_mb, ram_cache_mb=4 * slot_mb, prefetch=True
        )
        assert mgr.ram_slots == 4
        take = mgr._ram_take

        def checked_take(key: tuple[int, int], *, may_wait: bool = False) -> int | None:
            slot = take(key, may_wait=may_wait)
            in_flight = {entry.slot for entry in mgr._lookahead.values()}
            assert slot not in in_flight, "a RAM slot was handed out while an SSD read still targets it"
            return slot

        mgr._ram_take = checked_take  # type: ignore[method-assign]
        pattern = [(0, [0, 1]), (1, [2, 3]), (0, [4, 5]), (1, [6, 7]), (0, [0, 1]), (1, [2, 3]), (0, [6, 7])]
        for layer, ids in pattern:
            nxt = 1 - layer
            mgr.schedule_prefetch(nxt, torch.tensor([(ids[0] + 2) % 8, (ids[1] + 3) % 8]))
            idx = torch.tensor([ids], device=device)
            out = execute_decode(mgr, layer, x, idx, w, QuantType.Q4_1 if layer == 0 else QuantType.Q4_0)
            torch.testing.assert_close(out, ref_moe(x, ref[layer], idx, w).to(x.dtype), rtol=0, atol=TOL)
            assert {key[0] for key in mgr._lookahead} <= {nxt}
        assert mgr.prefetch_issued > 0
        mgr.close()
