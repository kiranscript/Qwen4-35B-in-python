"""Decoding replays recorded CUDA graphs (ADR-0008) and still matches the eager oracle.

Seam: ``Engine`` on a Tiny config GGUF. The oracle engine is the same file loaded through ``eager``, which decodes one
token at a time through the code that processes prompts, with PyTorch kernels.
"""

from __future__ import annotations

import inspect
import math
from pathlib import Path
from typing import Any

import pytest
import torch

from qwen4_ssd import Engine, Qwen4Config
from qwen4_ssd.loader import load_gguf
from qwen4_ssd.model import DecoderLayer, GatedDeltaNet, Qwen4Model, SparseAttention
from qwen4_ssd.residency import ResidencyManager
from qwen4_ssd.state import SparseAttentionState
from tests.eager_reference import eager
from tests.test_loader_eager import _build_quantized_tiny_gguf

# Tier 3 (ADR-0006): identical greedy tokens, logits within 1e-2.
TIER3_MAX_ABS_DIFF = 1e-2
MAX_SEQ_LEN = 64

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="decoding replays CUDA graphs")


@pytest.fixture(scope="module")
def tiny_gguf(tmp_path_factory: pytest.TempPathFactory) -> Path:
    path = tmp_path_factory.mktemp("graph_decode") / "tiny.gguf"
    _build_quantized_tiny_gguf(path, seed=3131)
    return path


def _open(path: Path, *, oracle: bool = False, dtype: torch.dtype = torch.float32, **engine_kwargs: Any) -> Engine:
    model = load_gguf(path, device="cuda", dtype=dtype, max_seq_len=MAX_SEQ_LEN, verify=False)
    if oracle:
        eager(model)
        engine_kwargs = {"residency": False}
    return Engine(model, max_seq_len=MAX_SEQ_LEN, kv_dtype=dtype, **engine_kwargs)


def _greedy_run(
    fast: Engine, oracle: Engine, prompt: list[int], steps: int
) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
    """Prefill both engines, then decode ``steps`` tokens, feeding both the oracle's greedy token."""
    fast_logits = [fast.prefill(prompt)]
    oracle_logits = [oracle.prefill(prompt)]
    token = int(oracle_logits[0][-1].argmax())
    tokens = []
    for _ in range(steps):
        tokens.append(token)
        f, o = fast.decode_step(token), oracle.decode_step(token)
        fast_logits.append(f.unsqueeze(0))
        oracle_logits.append(o.unsqueeze(0))
        token = int(o.argmax())
    return torch.cat(fast_logits), torch.cat(oracle_logits), tokens


def _assert_tier3(fast_logits: torch.Tensor, oracle_logits: torch.Tensor) -> None:
    assert torch.isfinite(fast_logits).all()
    assert torch.equal(fast_logits.argmax(dim=-1), oracle_logits.argmax(dim=-1)), "greedy tokens differ"
    max_abs = float((fast_logits.float() - oracle_logits.float()).abs().max())
    assert max_abs <= TIER3_MAX_ABS_DIFF, f"max abs logit difference {max_abs}"


@pytest.mark.parametrize("prefetch", [False, True], ids=["no_prefetch", "prefetch"])
@pytest.mark.parametrize(
    "caps_mb",
    [(None, None), (0.0, 0.0), (0.3, 0.2)],
    ids=["all_resident", "no_cache", "small_cache"],
)
def test_graph_decode_matches_the_eager_oracle(
    tiny_gguf: Path, caps_mb: tuple[float | None, float | None], prefetch: bool
) -> None:
    vram_mb, ram_mb = caps_mb
    prompt = [5, 17, 2, 29, 41, 7, 13, 2, 19, 33]
    with (
        _open(tiny_gguf, vram_cache_mb=vram_mb, ram_cache_mb=ram_mb, prefetch=prefetch) as fast,
        _open(tiny_gguf, oracle=True) as oracle,
    ):
        fast_logits, oracle_logits, _ = _greedy_run(fast, oracle, prompt, steps=40)
        _assert_tier3(fast_logits, oracle_logits)
        stats = fast.stats()
        assert stats.decode_tokens == 40
        assert stats.total_expert_lookups > 0


@pytest.mark.parametrize("prefill_len", [4, 21], ids=["on_group_boundary", "mid_group"])
def test_graph_recorded_sparse_attention_across_group_boundaries_and_past_the_indexer_budget(
    tiny_gguf: Path, prefill_len: int
) -> None:
    # The Tiny config's Sparse-attention layer keeps 2 groups of 4 tokens. Decoding 30 tokens after the prompt
    # crosses seven group boundaries and runs well past the budget, so the indexer must drop old groups.
    prompt = [(7 * i + 3) % 64 for i in range(prefill_len)]
    with _open(tiny_gguf) as fast, _open(tiny_gguf, oracle=True) as oracle:
        fast_logits, oracle_logits, _ = _greedy_run(fast, oracle, prompt, steps=30)
        assert fast.state.seq_len > fast.config.indexer_budget + fast.config.indexer_compress_ratio
        _assert_tier3(fast_logits, oracle_logits)


def test_graph_decode_in_bf16_with_a_bf16_kv_cache(tiny_gguf: Path) -> None:
    prompt = [5, 17, 2, 29, 41, 7, 13, 2, 19, 33]
    with _open(tiny_gguf, dtype=torch.bfloat16) as fast, _open(tiny_gguf, oracle=True, dtype=torch.bfloat16) as oracle:
        fast_logits, oracle_logits, _ = _greedy_run(fast, oracle, prompt, steps=20)
        assert fast_logits.dtype == torch.bfloat16
        _assert_tier3(fast_logits, oracle_logits)


def test_reset_replays_graph_decode_exactly(tiny_gguf: Path) -> None:
    prompt = [5, 17, 2, 29, 41, 7, 13, 2, 19, 33]
    tokens = [11, 22, 2, 45, 8, 8, 31, 12, 60, 1, 4, 9]
    with _open(tiny_gguf, vram_cache_mb=0.3, ram_cache_mb=0.2) as engine:
        first = torch.cat([engine.prefill(prompt), torch.stack([engine.decode_step(t) for t in tokens])])
        for t in tokens[:5]:  # leave the recorded state dirty
            engine.decode_step(t)

        engine.reset()
        assert engine.state.seq_len == 0
        assert int(engine.state.position.item()) == 0
        assert engine.stats().decode_tokens == 0

        second = torch.cat([engine.prefill(prompt), torch.stack([engine.decode_step(t) for t in tokens])])
        assert torch.equal(first, second)


def test_decode_logits_are_not_overwritten_by_the_next_step(tiny_gguf: Path) -> None:
    with _open(tiny_gguf) as engine:
        engine.prefill([5, 17, 2])
        first = engine.decode_step(7)
        snapshot = first.clone()
        engine.decode_step(8)
        assert torch.equal(first, snapshot)


def test_decode_after_a_fresh_state_is_allocated(tiny_gguf: Path) -> None:
    prompt = [5, 17, 2, 29, 41]
    with _open(tiny_gguf) as engine:
        engine.prefill(prompt)
        before = engine.decode_step(7)
        engine.allocate_state(MAX_SEQ_LEN, torch.float32)
        engine.prefill(prompt)
        after = engine.decode_step(7)
        assert torch.equal(before, after)


def test_decoding_replays_graphs_instead_of_launching_layers_from_python(
    tiny_gguf: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    launched = {"attention": 0, "deltanet": 0}
    deltanet_forward = GatedDeltaNet.forward
    attention_decode = SparseAttention.decode

    def counting_deltanet(self: GatedDeltaNet, *args: Any, **kwargs: Any) -> torch.Tensor:
        launched["deltanet"] += 1
        return deltanet_forward(self, *args, **kwargs)

    def counting_attention(self: SparseAttention, *args: Any, **kwargs: Any) -> torch.Tensor:
        launched["attention"] += 1
        return attention_decode(self, *args, **kwargs)

    monkeypatch.setattr(GatedDeltaNet, "forward", counting_deltanet)
    monkeypatch.setattr(SparseAttention, "decode", counting_attention)
    with _open(tiny_gguf) as engine:
        engine.prefill([5, 17, 2])
        engine.decode_step(7)  # records the graphs
        recorded = dict(launched)
        assert recorded["deltanet"] > 0 and recorded["attention"] > 0
        for token in (8, 9, 10):
            engine.decode_step(token)
        assert launched == recorded


def test_the_package_has_no_eager_decode_path(tiny_gguf: Path) -> None:
    assert not hasattr(ResidencyManager, "execute_decode")
    assert not hasattr(ResidencyManager, "_compute_slots")
    assert not hasattr(Qwen4Model, "_schedule_lookahead")
    assert "prefetch_fn" not in inspect.signature(DecoderLayer.forward).parameters

    # Without CUDA, or without a residency manager to hold experts, there is nothing to replay: no CPU fallback.
    with load_gguf(tiny_gguf, device="cpu", dtype=torch.float32, max_seq_len=MAX_SEQ_LEN, verify=False) as model:
        engine = Engine(model, max_seq_len=MAX_SEQ_LEN)
        engine.prefill([5, 17, 2])
        package_decode_step = Engine.decode_step.graph_decode_step  # type: ignore[attr-defined]
        with pytest.raises(RuntimeError, match="CUDA"):
            package_decode_step(engine, 7)


def _indexer_and_state(
    cfg: Qwen4Config, *, seed: int
) -> tuple[SparseAttention, SparseAttentionState, SparseAttentionState]:
    torch.manual_seed(seed)
    attention = SparseAttention(cfg).to("cuda").eval()
    for p in attention.parameters():
        torch.nn.init.normal_(p, std=0.4)
    shape_args = (cfg.num_key_value_heads, MAX_SEQ_LEN, cfg.head_dim)
    ratio = cfg.indexer_compress_ratio

    def fresh() -> SparseAttentionState:
        return SparseAttentionState(
            torch.zeros(shape_args, device="cuda"),
            torch.zeros(shape_args, device="cuda"),
            torch.zeros(MAX_SEQ_LEN // ratio, cfg.indexer_head_dim, device="cuda"),
            torch.zeros(ratio, cfg.indexer_head_dim, device="cuda"),
            torch.zeros(ratio, cfg.rotary_dim, device="cuda"),
            torch.zeros(ratio, cfg.rotary_dim, device="cuda"),
        )

    return attention, fresh(), fresh()


@pytest.mark.parametrize("ratio", [1, 4])
def test_fixed_shape_attention_equals_the_variable_shape_one_token_by_token(ratio: int) -> None:
    cfg = Qwen4Config(
        vocab_size=64,
        hidden_size=32,
        num_hidden_layers=1,
        layer_types=["full_attention"],
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        partial_rotary_factor=0.5,
        mrope_section=(2, 1, 1),
        indexer_n_heads=3,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=8,
        indexer_compress_ratio=ratio,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
        hc_lowrank=8,
    )
    attention, state_var, state_fix = _indexer_and_state(cfg, seed=11)
    model = Qwen4Model(cfg).to("cuda")
    torch.manual_seed(12)
    for position in range(MAX_SEQ_LEN - 1):
        x = torch.randn(1, cfg.hidden_size, device="cuda")
        cos, sin = model.rotary_emb(torch.tensor([position], device="cuda"), dtype=torch.float32)
        with torch.inference_mode():
            expected = attention(x, cos, sin, state_var, position)
            actual = attention.decode(x, cos, sin, state_fix, torch.tensor([position], device="cuda"))
        torch.testing.assert_close(actual, expected, rtol=1e-4, atol=1e-5)
    assert math.isfinite(float(actual.sum()))
    torch.testing.assert_close(state_fix.compressed_k_cache, state_var.compressed_k_cache)
    torch.testing.assert_close(state_fix.k_cache, state_var.k_cache)
