from __future__ import annotations

import ast
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
import torch
import torch.nn.functional as F
from transformers import DynamicCache, Qwen4MoeForCausalLM, Qwen4MoeTextConfig
from transformers.models.qwen4_moe.modeling_qwen4_moe import (
    Qwen4MoeTextPLELayer,
    Qwen4MoeTextRMSNorm,
    Qwen4MoeTextRMSNormGated,
)

from qwen4_ssd import DeltaNetState, Engine, EngineStats, Qwen4Config, Qwen4Model, SparseAttentionState

FORBIDDEN_TOP_LEVEL_IMPORTS = frozenset(
    {
        "transformers",
        "pytest",
        "cli",
        "benchmarks",
        "bench",
        "vllm",
        "sglang",
        "flash_linear_attention",
    }
)


def test_package_has_no_forbidden_imports() -> None:
    package_dir = Path(__file__).resolve().parent.parent / "qwen4_ssd"
    py_files = sorted(package_dir.rglob("*.py"))
    assert py_files, f"Expected Python files in {package_dir}"

    for py_file in py_files:
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top not in FORBIDDEN_TOP_LEVEL_IMPORTS, (
                        f"Forbidden import {alias.name!r} in {py_file.name}"
                    )
            elif isinstance(node, ast.ImportFrom):
                if node.level > 0:
                    if node.module is not None and node.module.split(".")[0] == "cli":
                        raise AssertionError(f"Forbidden relative cli import {node.module!r} in {py_file.name}")
                    if node.module is None:
                        for alias in node.names:
                            if alias.name.split(".")[0] == "cli":
                                raise AssertionError(f"Forbidden relative import of 'cli' in {py_file.name}")
                elif node.module is not None:
                    top = node.module.split(".")[0]
                    assert top not in FORBIDDEN_TOP_LEVEL_IMPORTS, (
                        f"Forbidden import from {node.module!r} in {py_file.name}"
                    )


def test_cli_help_and_subcommands(capsys: pytest.CaptureFixture[str]) -> None:
    cli_bin = Path(sys.executable).parent / "qwen4-ssd"
    assert cli_bin.exists(), f"Expected installed console script at {cli_bin}"

    root_res = subprocess.run([str(cli_bin), "--help"], capture_output=True, text=True, check=False)
    assert root_res.returncode == 0
    for subcmd in ("generate", "bench-ssd"):
        assert subcmd in root_res.stdout
        sub_res = subprocess.run([str(cli_bin), subcmd, "--help"], capture_output=True, text=True, check=False)
        assert sub_res.returncode == 0
        assert subcmd in sub_res.stdout
    _ = capsys.readouterr()


def test_engine_validation_overflow_and_stats() -> None:
    cfg = Qwen4Config(
        vocab_size=32,
        hidden_size=16,
        num_hidden_layers=2,
        layer_types=["linear_attention", "linear_attention"],
        num_attention_heads=2,
        num_key_value_heads=1,
        head_dim=8,
        partial_rotary_factor=0.5,
        mrope_section=(1, 1, 0),
        indexer_n_heads=2,
        indexer_kv_heads=1,
        indexer_head_dim=8,
        indexer_budget=4,
        indexer_compress_ratio=2,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=4,
        linear_value_head_dim=4,
        linear_num_key_heads=2,
        linear_num_value_heads=2,
        hc_count=2,
        hc_lowrank=8,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=8,
        shared_expert_intermediate_size=8,
    )
    model = Qwen4Model(cfg)
    engine = Engine(model, max_seq_len=6)

    init_stats = engine.stats()
    assert isinstance(init_stats, EngineStats)
    assert init_stats.prefill_tokens == 0
    assert init_stats.decode_tokens == 0

    for bad_prefill in (
        [],
        [-1],
        [cfg.vocab_size],
        [True],
        torch.tensor([[1, 2]], dtype=torch.long),
        "abc",
        [0, 1, 2, 3, 4, 5, 6],
    ):
        with pytest.raises(ValueError):
            engine.prefill(bad_prefill)  # type: ignore[arg-type]
        assert engine.state.seq_len == 0
        assert engine.stats().prefill_tokens == 0

    for bad_decode in (-1, cfg.vocab_size, True, torch.tensor([1, 2])):
        with pytest.raises(ValueError):
            engine.decode_step(bad_decode)
        assert engine.state.seq_len == 0
        assert engine.stats().decode_tokens == 0

    logits = engine.prefill([1, 2, 3, 4])
    assert logits.shape == (4, cfg.vocab_size)
    assert engine.state.seq_len == 4
    st = engine.stats()
    assert st.prefill_tokens == 4
    assert st.decode_tokens == 0
    assert st.prefill_seconds >= 0.0
    assert st.peak_rss_bytes > 0

    with pytest.raises(ValueError):
        engine.prefill([5, 6, 7])
    assert engine.state.seq_len == 4
    assert engine.stats().prefill_tokens == 4

    out5 = engine.decode_step(5)
    assert out5.shape == (cfg.vocab_size,)
    assert engine.state.seq_len == 5

    out6 = engine.decode_step(torch.tensor(6, dtype=torch.long))
    assert out6.shape == (cfg.vocab_size,)
    assert engine.state.seq_len == 6

    st2 = engine.stats()
    assert st2.decode_tokens == 2
    assert st2.decode_seconds >= 0.0
    assert st2.vram_hits == 0
    assert st2.ram_hits == 0
    assert st2.nvme_misses == 0
    assert st2.vram_hit_rate == 0.0

    with pytest.raises(ValueError):
        engine.decode_step(7)
    assert engine.state.seq_len == 6
    assert engine.stats().decode_tokens == 2

    engine.reset()
    assert engine.state.seq_len == 0
    assert int(engine.state.position.item()) == 0
    st3 = engine.stats()
    assert st3.prefill_tokens == 0
    assert st3.decode_tokens == 0


def assert_parity(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    max_abs_tol: float = 1e-4,
    min_cosine: float = 0.99999,
) -> None:
    assert actual.shape == expected.shape
    max_abs_diff = float((actual - expected).abs().max().item())
    assert max_abs_diff <= max_abs_tol, f"max_abs_diff={max_abs_diff} exceeded tolerance {max_abs_tol}"

    flat_actual = actual.float().reshape(-1, actual.shape[-1])
    flat_expected = expected.float().reshape(-1, expected.shape[-1])
    min_cos = float(F.cosine_similarity(flat_actual, flat_expected, dim=-1).min().item())
    assert min_cos >= min_cosine, f"min cosine_similarity={min_cos} fell below {min_cosine}"


def make_tiny_configs(
    *,
    vocab_size: int = 256,
    hidden_size: int = 64,
    num_hidden_layers: int = 4,
    layer_types: list[str] | None = None,
    num_attention_heads: int = 4,
    num_key_value_heads: int = 2,
    head_dim: int = 32,
    partial_rotary_factor: float = 0.5,
    mrope_section: tuple[int, int, int] = (3, 3, 2),
    rope_theta: float = 10_000_000.0,
    max_position_embeddings: int = 1024,
    indexer_n_heads: int = 4,
    indexer_kv_heads: int = 1,
    indexer_head_dim: int = 24,
    indexer_budget: int = 8,
    indexer_compress_ratio: int = 4,
    linear_conv_kernel_dim: int = 4,
    linear_key_head_dim: int = 16,
    linear_value_head_dim: int = 16,
    linear_num_key_heads: int = 2,
    linear_num_value_heads: int = 4,
    output_gate_type: str = "sigmoid",
    hc_count: int = 4,
    hc_lowrank: int = 16,
    num_experts: int = 8,
    num_experts_per_tok: int = 2,
    moe_intermediate_size: int = 32,
    shared_expert_intermediate_size: int = 32,
    ple_layer_ids: tuple[int, ...] = (),
    ple_embed_dim: int | None = None,
    ple_conv_kernel_size: int = 4,
    ngram_size: int = 3,
    heads_per_ngram: int = 8,
    ngram_vocab_size_base: int = 64,
    make_ngram_vocab_size_divisible_by: int = 16,
    seed: int = 1234,
    eos_token_id: int | None = None,
) -> tuple[Qwen4Config, Qwen4MoeTextConfig]:
    cfg = Qwen4Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        layer_types=layer_types,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        partial_rotary_factor=partial_rotary_factor,
        mrope_section=mrope_section,
        rope_theta=rope_theta,
        max_position_embeddings=max_position_embeddings,
        indexer_n_heads=indexer_n_heads,
        indexer_kv_heads=indexer_kv_heads,
        indexer_head_dim=indexer_head_dim,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        linear_conv_kernel_dim=linear_conv_kernel_dim,
        linear_key_head_dim=linear_key_head_dim,
        linear_value_head_dim=linear_value_head_dim,
        linear_num_key_heads=linear_num_key_heads,
        linear_num_value_heads=linear_num_value_heads,
        output_gate_type=output_gate_type,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_intermediate_size,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
        ple_layer_ids=ple_layer_ids,
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=ple_conv_kernel_size,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=make_ngram_vocab_size_divisible_by,
        seed=seed,
        eos_token_id=eos_token_id,
    )
    hf_cfg = Qwen4MoeTextConfig(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        num_hidden_layers=num_hidden_layers,
        layer_types=list(cfg.layer_types or []),
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        rms_norm_eps=cfg.rms_norm_eps,
        rope_parameters={
            "mrope_interleaved": True,
            "mrope_section": list(mrope_section),
            "partial_rotary_factor": partial_rotary_factor,
            "rope_theta": rope_theta,
            "rope_type": "default",
        },
        max_position_embeddings=max_position_embeddings,
        indexer_n_heads=indexer_n_heads,
        indexer_kv_heads=indexer_kv_heads,
        indexer_head_dim=indexer_head_dim,
        indexer_budget=indexer_budget,
        indexer_compress_ratio=indexer_compress_ratio,
        linear_conv_kernel_dim=linear_conv_kernel_dim,
        linear_key_head_dim=linear_key_head_dim,
        linear_value_head_dim=linear_value_head_dim,
        linear_num_key_heads=linear_num_key_heads,
        linear_num_value_heads=linear_num_value_heads,
        output_gate_type=output_gate_type,
        hc_count=hc_count,
        hc_lowrank=hc_lowrank,
        num_experts=num_experts,
        num_experts_per_tok=num_experts_per_tok,
        moe_intermediate_size=moe_intermediate_size,
        shared_expert_intermediate_size=shared_expert_intermediate_size,
        ple_layer_ids=list(ple_layer_ids),
        ple_embed_dim=ple_embed_dim,
        ple_conv_kernel_size=ple_conv_kernel_size,
        ngram_size=ngram_size,
        heads_per_ngram=heads_per_ngram,
        ngram_vocab_size_base=ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=make_ngram_vocab_size_divisible_by,
        seed=seed,
        eos_token_id=eos_token_id,
        tie_word_embeddings=False,
    )
    hf_cfg._attn_implementation = "eager"
    return cfg, hf_cfg


def randomize_tiny_hf_model(hf_model: Qwen4MoeForCausalLM, seed: int) -> None:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    with torch.no_grad():
        for module in hf_model.modules():
            if isinstance(module, Qwen4MoeTextRMSNorm):
                module.weight.copy_(torch.randn(module.weight.shape, generator=gen, dtype=module.weight.dtype) * 0.1)
            elif isinstance(module, Qwen4MoeTextRMSNormGated):
                module.weight.copy_(
                    1.0 + torch.randn(module.weight.shape, generator=gen, dtype=module.weight.dtype) * 0.1
                )
            elif hasattr(module, "dt_bias"):
                module.dt_bias.copy_(
                    torch.empty(module.dt_bias.shape, dtype=module.dt_bias.dtype).uniform_(-0.5, 1.5, generator=gen)
                )
            elif isinstance(module, Qwen4MoeTextPLELayer):
                module.conv1d.weight.copy_(
                    torch.randn(module.conv1d.weight.shape, generator=gen, dtype=module.conv1d.weight.dtype) * 0.1
                )


def convert_hf_state_dict(hf_sd: dict[str, torch.Tensor], cfg: Qwen4Config) -> dict[str, torch.Tensor]:
    out: dict[str, torch.Tensor] = {}
    zero_centered_norm_suffixes = (
        ".hc_norm.weight",
        ".q_norm.weight",
        ".k_norm.weight",
        ".indexer.q_layernorm.weight",
        ".indexer.k_layernorm.weight",
        ".ple.norm_key.weight",
        ".ple.norm_query.weight",
        ".ple.norm_conv.weight",
    )
    for key, value in hf_sd.items():
        new_key = key[6:] if key.startswith("model.") else key
        if ".ple.ple_embedding." in new_key:
            continue
        if new_key.endswith(".linear_attn.A_log"):
            out[new_key.replace(".linear_attn.A_log", ".linear_attn.ssm_a")] = -torch.exp(value.float())
        elif new_key.endswith(".self_attn.indexer.index_qk_proj.weight"):
            prefix = new_key.replace(".index_qk_proj.weight", "")
            q_dim = cfg.indexer_n_heads * cfg.indexer_head_dim
            k_dim = cfg.indexer_kv_heads * cfg.indexer_head_dim
            q_w, k_w = torch.split(value, [q_dim, k_dim], dim=0)
            out[f"{prefix}.q_proj.weight"] = q_w.clone()
            out[f"{prefix}.k_proj.weight"] = k_w.clone()
        elif new_key.endswith(".mlp.experts.gate_up_proj"):
            prefix = new_key.replace(".gate_up_proj", "")
            gate_w, up_w = torch.chunk(value, 2, dim=1)
            out[f"{prefix}.gate_proj"] = gate_w.clone()
            out[f"{prefix}.up_proj"] = up_w.clone()
        elif any(new_key.endswith(suffix) for suffix in zero_centered_norm_suffixes):
            out[new_key] = value.float() + 1.0
        else:
            out[new_key] = value.clone()
    return out


def extract_hf_ple_tables(hf_sd: dict[str, torch.Tensor]) -> dict[int, torch.Tensor]:
    tables: dict[int, torch.Tensor] = {}
    suffix = ".ple.ple_embedding.ngram_embedding.weight"
    for key, value in hf_sd.items():
        if key.endswith(suffix):
            parts = key.split(".")
            layer_idx = int(parts[parts.index("layers") + 1])
            tables[layer_idx] = value.detach().cpu().clone()
    return tables


def build_parity_models(
    cfg: Qwen4Config, hf_cfg: Qwen4MoeTextConfig, seed: int, device: str
) -> tuple[Qwen4MoeForCausalLM, Engine]:
    torch.manual_seed(seed)
    hf_model = Qwen4MoeForCausalLM(hf_cfg).eval()
    randomize_tiny_hf_model(hf_model, seed=seed + 100)
    hf_sd = hf_model.state_dict()

    model = Qwen4Model(cfg)
    model.load_state_dict(convert_hf_state_dict(hf_sd, cfg), strict=True)
    if cfg.has_ple:
        for layer_idx, table_weight in extract_hf_ple_tables(hf_sd).items():
            model.set_ple_table(table_weight, layer_idx=layer_idx)  # type: ignore[attr-defined]
    model = model.to(device=device, dtype=torch.float32).eval()
    hf_model = hf_model.to(device=device, dtype=torch.float32).eval()
    return hf_model, Engine(model, max_seq_len=128)


def test_deltanet_only_prefill_and_decode_parity() -> None:
    cfg, hf_cfg = make_tiny_configs(
        num_hidden_layers=2,
        layer_types=["linear_attention", "linear_attention"],
    )
    hf_model, engine = build_parity_models(cfg, hf_cfg, seed=7, device="cpu")

    tokens = [3, 19, 42, 7, 101, 200, 15, 88, 64, 12, 5, 99, 144, 21, 77, 180]
    prefill_tokens = tokens[:10]
    decode_tokens = tokens[10:]

    with torch.inference_mode():
        ref_logits = hf_model(
            input_ids=torch.tensor([tokens], dtype=torch.long),
            use_cache=False,
        ).logits[0]

    prefill_logits = engine.prefill(prefill_tokens)
    decode_logits = torch.stack([engine.decode_step(tok) for tok in decode_tokens], dim=0)
    actual_logits = torch.cat([prefill_logits, decode_logits], dim=0)

    assert_parity(actual_logits, ref_logits)


def test_deltanet_gguf_v_order_matches_hf_order() -> None:
    cfg, hf_cfg = make_tiny_configs(
        num_hidden_layers=2,
        layer_types=["linear_attention", "linear_attention"],
    )
    hf_model, engine_hf = build_parity_models(cfg, hf_cfg, seed=11, device="cpu")

    gguf_sd = convert_hf_state_dict(hf_model.state_dict(), cfg)
    for layer_idx in range(cfg.num_hidden_layers):
        key = f"layers.{layer_idx}.linear_attn.out_proj.weight"
        w = gguf_sd[key]
        gguf_sd[key] = (
            w.reshape(cfg.hidden_size, cfg.linear_num_key_heads, cfg.linear_v_per_k, cfg.linear_value_head_dim)
            .transpose(1, 2)
            .contiguous()
            .reshape(cfg.hidden_size, cfg.linear_value_dim)
        )

    model_gguf = Qwen4Model(cfg)
    model_gguf.load_state_dict(gguf_sd, strict=True)
    for layer in model_gguf.layers:
        layer.linear_attn.ssm_out_gguf_v_order = True
    model_gguf = model_gguf.eval()
    engine_gguf = Engine(model_gguf, max_seq_len=128)

    tokens = [5, 22, 77, 13, 211, 9, 44, 128, 33, 190]
    hf_out = torch.cat([engine_hf.prefill(tokens[:6]), torch.stack([engine_hf.decode_step(t) for t in tokens[6:]])])
    gguf_out = torch.cat(
        [engine_gguf.prefill(tokens[:6]), torch.stack([engine_gguf.decode_step(t) for t in tokens[6:]])]
    )

    assert_parity(gguf_out, hf_out, max_abs_tol=1e-5, min_cosine=0.999999)


DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


@pytest.mark.parametrize("device", DEVICES)
def test_hybrid_sparse_attention_prefill_and_decode_parity(device: str) -> None:
    cfg, hf_cfg = make_tiny_configs()
    hf_model, engine = build_parity_models(cfg, hf_cfg, seed=17, device=device)

    gen = torch.Generator(device="cpu").manual_seed(123)
    tokens = torch.randint(0, cfg.vocab_size, (36,), generator=gen).tolist()
    prefill_tokens = tokens[:25]
    decode_tokens = tokens[25:]

    with torch.inference_mode():
        hf_cache = DynamicCache(config=hf_cfg)
        ref_prefill = hf_model(
            input_ids=torch.tensor([prefill_tokens], dtype=torch.long, device=device),
            cache=hf_cache,
            use_cache=True,
        ).logits[0]
        ref_decode = torch.stack(
            [
                hf_model(
                    input_ids=torch.tensor([[tok]], dtype=torch.long, device=device),
                    cache=hf_cache,
                    use_cache=True,
                ).logits[0, 0]
                for tok in decode_tokens
            ],
            dim=0,
        )

    actual_prefill = engine.prefill(prefill_tokens)
    actual_decode = torch.stack([engine.decode_step(tok) for tok in decode_tokens], dim=0)

    assert_parity(actual_prefill, ref_prefill)
    assert_parity(actual_decode, ref_decode)


@pytest.mark.parametrize("device", DEVICES)
def test_short_prefill_below_compress_ratio_then_decode_across_boundaries(device: str) -> None:
    cfg, hf_cfg = make_tiny_configs()
    hf_model, engine = build_parity_models(cfg, hf_cfg, seed=29, device=device)

    gen = torch.Generator(device="cpu").manual_seed(456)
    tokens = torch.randint(0, cfg.vocab_size, (20,), generator=gen).tolist()
    prefill_tokens = tokens[:2]
    decode_tokens = tokens[2:]

    with torch.inference_mode():
        hf_cache = DynamicCache(config=hf_cfg)
        ref_prefill = hf_model(
            input_ids=torch.tensor([prefill_tokens], dtype=torch.long, device=device),
            cache=hf_cache,
            use_cache=True,
        ).logits[0]
        ref_decode = torch.stack(
            [
                hf_model(
                    input_ids=torch.tensor([[tok]], dtype=torch.long, device=device),
                    cache=hf_cache,
                    use_cache=True,
                ).logits[0, 0]
                for tok in decode_tokens
            ],
            dim=0,
        )

    actual_prefill = engine.prefill(prefill_tokens)
    actual_decode = torch.stack([engine.decode_step(tok) for tok in decode_tokens], dim=0)

    assert_parity(actual_prefill, ref_prefill)
    assert_parity(actual_decode, ref_decode)


def test_sparse_selection_differs_from_dense_attention() -> None:
    sparse_cfg, sparse_hf_cfg = make_tiny_configs(indexer_budget=8, indexer_compress_ratio=4)
    dense_cfg, _ = make_tiny_configs(indexer_budget=32, indexer_compress_ratio=4)

    hf_model, sparse_engine = build_parity_models(sparse_cfg, sparse_hf_cfg, seed=41, device="cpu")
    dense_model = Qwen4Model(dense_cfg)
    dense_model.load_state_dict(convert_hf_state_dict(hf_model.state_dict(), dense_cfg), strict=True)
    dense_model = dense_model.to(device="cpu", dtype=torch.float32).eval()
    dense_engine = Engine(dense_model, max_seq_len=128)

    gen = torch.Generator(device="cpu").manual_seed(789)
    tokens = torch.randint(0, sparse_cfg.vocab_size, (25,), generator=gen).tolist()

    sparse_logits = sparse_engine.prefill(tokens)
    dense_logits = dense_engine.prefill(tokens)

    max_tail_diff = float((sparse_logits[12:] - dense_logits[12:]).abs().max().item())
    assert max_tail_diff > 1e-3, f"Expected sparse selection to diverge from dense attention, got diff={max_tail_diff}"


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("prefill_len", [4, 21])
def test_sparse_attention_decode_parity_across_group_boundaries_and_past_budget(device: str, prefill_len: int) -> None:
    # Budget is 2 groups (8 tokens) of ratio 4. Decoding 24 tokens after a prefill that ends on a group boundary
    # (4) or mid-group (21) crosses six indexer group boundaries and runs far past the budget, so the indexer
    # must drop old groups while the attention still matches the reference.
    cfg, hf_cfg = make_tiny_configs(indexer_budget=8, indexer_compress_ratio=4)
    hf_model, engine = build_parity_models(cfg, hf_cfg, seed=92, device=device)

    gen = torch.Generator(device="cpu").manual_seed(321)
    tokens = torch.randint(0, cfg.vocab_size, (prefill_len + 24,), generator=gen).tolist()

    with torch.inference_mode():
        ref = hf_model(input_ids=torch.tensor([tokens], dtype=torch.long, device=device), use_cache=False).logits[0]

    prefill_logits = engine.prefill(tokens[:prefill_len])
    decode_logits = torch.stack([engine.decode_step(tok) for tok in tokens[prefill_len:]], dim=0)
    actual = torch.cat([prefill_logits, decode_logits], dim=0)

    assert_parity(actual, ref)
    assert torch.equal(actual.argmax(dim=-1), ref.argmax(dim=-1))


@pytest.mark.parametrize("device", DEVICES)
def test_sparse_attention_tiled_prefill_parity(device: str) -> None:
    # 16 heads x 600 queries x 600 keys exceeds the attention tile budget, so prefill runs in several query tiles.
    cfg, hf_cfg = make_tiny_configs(
        num_hidden_layers=1,
        layer_types=["full_attention"],
        num_attention_heads=16,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        indexer_budget=16,
        indexer_compress_ratio=4,
    )
    hf_model, small_engine = build_parity_models(cfg, hf_cfg, seed=97, device=device)
    engine = Engine(small_engine.model, max_seq_len=1024)
    gen = torch.Generator(device="cpu").manual_seed(111)
    tokens = torch.randint(0, cfg.vocab_size, (600,), generator=gen).tolist()

    with torch.inference_mode():
        ref = hf_model(input_ids=torch.tensor([tokens], dtype=torch.long, device=device), use_cache=False).logits[0]
    actual = engine.prefill(tokens)

    assert_parity(actual, ref)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="measures CUDA allocator peak")
def test_sparse_attention_decode_does_not_expand_kv_cache() -> None:
    # 16 query heads share 2 KV heads (8 query groups). Broadcasting the KV cache across the groups would
    # materialise 8 copies of it for one decode step; batched matmuls must read the cache in place.
    cfg, _ = make_tiny_configs(
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=64,
        indexer_head_dim=32,
        mrope_section=(8, 4, 4),
        max_position_embeddings=4096,
        indexer_budget=64,
        indexer_compress_ratio=4,
        layer_types=["full_attention"] * 4,
    )
    torch.manual_seed(5)
    model = Qwen4Model(cfg).to(device="cuda", dtype=torch.float32).eval()
    engine = Engine(model, max_seq_len=4096)
    qsa = next(s for s in engine.state.layer_states if isinstance(s, SparseAttentionState))
    kv_bytes = qsa.k_cache.numel() * qsa.k_cache.element_size() + qsa.v_cache.numel() * qsa.v_cache.element_size()
    context = torch.randint(0, cfg.vocab_size, (3000,)).tolist()
    engine.prefill(context)
    engine.decode_step(1)

    torch.cuda.synchronize()
    baseline = torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    engine.decode_step(2)
    torch.cuda.synchronize()
    extra = torch.cuda.max_memory_allocated() - baseline

    # One KV cache is kv_bytes; an 8x expansion of the used 3k-token prefix would exceed it several times over.
    assert extra < kv_bytes // 2, f"decode step allocated {extra} extra bytes; KV cache is {kv_bytes}"


@pytest.mark.parametrize("device", DEVICES)
def test_reset_produces_identical_logits_on_replay(device: str) -> None:
    cfg, hf_cfg = make_tiny_configs()
    hf_model, engine = build_parity_models(cfg, hf_cfg, seed=53, device=device)

    gen = torch.Generator(device="cpu").manual_seed(987)
    prompt = torch.randint(0, cfg.vocab_size, (25,), generator=gen).tolist()
    decode_seq = torch.randint(0, cfg.vocab_size, (8,), generator=gen).tolist()
    dirty_seq = torch.randint(0, cfg.vocab_size, (5,), generator=gen).tolist()

    with torch.inference_mode():
        hf_cache = DynamicCache(config=hf_cfg)
        ref_prefill = hf_model(
            input_ids=torch.tensor([prompt], dtype=torch.long, device=device),
            cache=hf_cache,
            use_cache=True,
        ).logits[0]
        ref_decode = torch.stack(
            [
                hf_model(
                    input_ids=torch.tensor([[tok]], dtype=torch.long, device=device),
                    cache=hf_cache,
                    use_cache=True,
                ).logits[0, 0]
                for tok in decode_seq
            ],
            dim=0,
        )
        ref_all = torch.cat([ref_prefill, ref_decode], dim=0)

    first_prefill = engine.prefill(prompt)
    first_decode = torch.stack([engine.decode_step(tok) for tok in decode_seq], dim=0)
    first_all = torch.cat([first_prefill, first_decode], dim=0)
    assert_parity(first_all, ref_all)

    for tok in dirty_seq:
        engine.decode_step(tok)

    engine.reset()
    assert engine.state.seq_len == 0
    assert int(engine.state.position.item()) == 0

    second_prefill = engine.prefill(prompt)
    second_decode = torch.stack([engine.decode_step(tok) for tok in decode_seq], dim=0)
    second_all = torch.cat([second_prefill, second_decode], dim=0)

    assert torch.equal(first_all, second_all)
    assert_parity(second_all, ref_all)


@pytest.mark.parametrize("device", DEVICES)
def test_bf16_kv_cache_and_fp32_recurrent_state(device: str) -> None:
    cfg, hf_cfg = make_tiny_configs()
    torch.manual_seed(61)
    hf_model = Qwen4MoeForCausalLM(hf_cfg).eval()
    randomize_tiny_hf_model(hf_model, seed=161)

    model = Qwen4Model(cfg)
    model.load_state_dict(convert_hf_state_dict(hf_model.state_dict(), cfg), strict=True)
    model = model.to(device=device, dtype=torch.bfloat16).eval()
    engine = Engine(model, max_seq_len=64, kv_dtype=torch.bfloat16)

    deltanet_states = [s for s in engine.state.layer_states if isinstance(s, DeltaNetState)]
    qsa_states = [s for s in engine.state.layer_states if isinstance(s, SparseAttentionState)]
    assert deltanet_states and qsa_states
    for s in deltanet_states:
        assert s.recurrent_state.dtype == torch.float32
    for s in qsa_states:
        assert s.k_cache.dtype == torch.bfloat16
        assert s.v_cache.dtype == torch.bfloat16
        assert s.compressed_k_cache.dtype == torch.bfloat16

    gen = torch.Generator(device="cpu").manual_seed(654)
    prompt = torch.randint(0, cfg.vocab_size, (25,), generator=gen).tolist()
    decode_seq = torch.randint(0, cfg.vocab_size, (6,), generator=gen).tolist()

    prefill_1 = engine.prefill(prompt)
    decode_1 = torch.stack([engine.decode_step(tok) for tok in decode_seq], dim=0)
    assert prefill_1.shape == (25, cfg.vocab_size)
    assert decode_1.shape == (6, cfg.vocab_size)
    assert torch.isfinite(prefill_1).all()
    assert torch.isfinite(decode_1).all()

    engine.reset()
    prefill_2 = engine.prefill(prompt)
    decode_2 = torch.stack([engine.decode_step(tok) for tok in decode_seq], dim=0)
    assert torch.equal(prefill_1, prefill_2)
    assert torch.equal(decode_1, decode_2)


@pytest.mark.parametrize("device", DEVICES)
def test_full_tiny_config_with_ple_prefill_and_decode_parity(device: str) -> None:
    cfg, hf_cfg = make_tiny_configs(
        ple_layer_ids=(2,),
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
        eos_token_id=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
    )
    hf_model, engine = build_parity_models(cfg, hf_cfg, seed=71, device=device)

    hf_ple = hf_model.model.layers[1].ple
    assert hf_ple.conv1d.weight.abs().max().item() > 0.0
    assert hf_ple.norm_key.weight.abs().max().item() > 0.0
    assert hf_ple.norm_query.weight.abs().max().item() > 0.0
    assert hf_ple.norm_conv.weight.abs().max().item() > 0.0

    gen = torch.Generator(device="cpu").manual_seed(2026)
    tokens = torch.randint(0, cfg.vocab_size, (36,), generator=gen).tolist()
    assert cfg.eos_token_id is not None
    tokens[5] = cfg.eos_token_id
    tokens[24] = cfg.eos_token_id
    tokens[28] = cfg.eos_token_id

    prefill_tokens = tokens[:25]
    decode_tokens = tokens[25:]

    with torch.inference_mode():
        hf_cache = DynamicCache(config=hf_cfg)
        ref_prefill = hf_model(
            input_ids=torch.tensor([prefill_tokens], dtype=torch.long, device=device),
            cache=hf_cache,
            use_cache=True,
        ).logits[0]
        ref_decode = torch.stack(
            [
                hf_model(
                    input_ids=torch.tensor([[tok]], dtype=torch.long, device=device),
                    cache=hf_cache,
                    use_cache=True,
                ).logits[0, 0]
                for tok in decode_tokens
            ],
            dim=0,
        )

    actual_prefill = engine.prefill(prefill_tokens)
    actual_decode = torch.stack([engine.decode_step(tok) for tok in decode_tokens], dim=0)

    assert_parity(actual_prefill, ref_prefill)
    assert_parity(actual_decode, ref_decode)


@pytest.mark.parametrize("device", DEVICES)
def test_ple_short_prefill_and_eos_boundaries_parity(device: str) -> None:
    cfg, hf_cfg = make_tiny_configs(
        ple_layer_ids=(2,),
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
        eos_token_id=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
    )
    hf_model, engine = build_parity_models(cfg, hf_cfg, seed=83, device=device)

    gen = torch.Generator(device="cpu").manual_seed(3030)
    tokens = torch.randint(3, cfg.vocab_size, (21,), generator=gen).tolist()
    assert cfg.eos_token_id is not None
    tokens[4] = cfg.eos_token_id
    tokens[5] = cfg.eos_token_id
    tokens[11] = cfg.eos_token_id

    for start_with_eos in (False, True):
        seq = list(tokens)
        if start_with_eos:
            seq[0] = cfg.eos_token_id
        prefill_tokens = seq[:1]
        decode_tokens = seq[1:]

        with torch.inference_mode():
            hf_cache = DynamicCache(config=hf_cfg)
            ref_prefill = hf_model(
                input_ids=torch.tensor([prefill_tokens], dtype=torch.long, device=device),
                cache=hf_cache,
                use_cache=True,
            ).logits[0]
            ref_decode = torch.stack(
                [
                    hf_model(
                        input_ids=torch.tensor([[tok]], dtype=torch.long, device=device),
                        cache=hf_cache,
                        use_cache=True,
                    ).logits[0, 0]
                    for tok in decode_tokens
                ],
                dim=0,
            )

        engine.reset()
        actual_prefill = engine.prefill(prefill_tokens)
        actual_decode = torch.stack([engine.decode_step(tok) for tok in decode_tokens], dim=0)

        assert_parity(actual_prefill, ref_prefill)
        assert_parity(actual_decode, ref_decode)


@pytest.mark.parametrize("device", DEVICES)
def test_ple_reset_restores_history_and_conv_state_for_exact_replay(device: str) -> None:
    cfg, hf_cfg = make_tiny_configs(
        ple_layer_ids=(2,),
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
        eos_token_id=2,
    )
    _, engine = build_parity_models(cfg, hf_cfg, seed=97, device=device)

    gen = torch.Generator(device="cpu").manual_seed(4040)
    prompt = torch.randint(3, cfg.vocab_size, (15,), generator=gen).tolist()
    decode_seq = torch.randint(3, cfg.vocab_size, (8,), generator=gen).tolist()
    dirty_seq = torch.randint(3, cfg.vocab_size, (5,), generator=gen).tolist()

    first_prefill = engine.prefill(prompt)
    first_decode = torch.stack([engine.decode_step(tok) for tok in decode_seq], dim=0)
    first_all = torch.cat([first_prefill, first_decode], dim=0)

    for tok in dirty_seq:
        engine.decode_step(tok)

    ple_layer_state = engine.state.layer_states[1]
    assert isinstance(ple_layer_state, DeltaNetState)
    assert ple_layer_state.ple_conv_state is not None
    assert torch.count_nonzero(ple_layer_state.ple_conv_state).item() > 0
    assert engine.state.ple_token_history is not None
    assert engine.state.ple_token_history.tolist() != [cfg.eos_token_id, cfg.eos_token_id]

    engine.reset()
    assert engine.state.seq_len == 0
    assert int(engine.state.position.item()) == 0
    assert engine.state.ple_token_history.tolist() == [cfg.eos_token_id, cfg.eos_token_id]
    assert torch.count_nonzero(ple_layer_state.ple_conv_state).item() == 0

    second_prefill = engine.prefill(prompt)
    second_decode = torch.stack([engine.decode_step(tok) for tok in decode_seq], dim=0)
    second_all = torch.cat([second_prefill, second_decode], dim=0)

    assert torch.equal(first_all, second_all)


def test_ple_target_checkpoint_hash_constants_and_non_trivial_effect() -> None:
    from qwen4_ssd import PLETable

    target_cfg = Qwen4Config(ple_layer_ids=(2,), eos_token_id=248044)
    target_table = PLETable.from_config(target_cfg, layer_idx=1, ple_layer_index=0)
    assert target_table.weight is None
    assert target_table.layer_multipliers == (23703573157769, 20109073645365, 8052911324071)
    assert target_table.head_vocab_sizes == (
        10000019,
        10000079,
        10000103,
        10000121,
        10000139,
        10000141,
        10000169,
        10000189,
        10000223,
        10000229,
        10000247,
        10000253,
        10000261,
        10000271,
        10000303,
        10000339,
    )
    assert target_table.head_offsets == (
        0,
        10000019,
        20000098,
        30000201,
        40000322,
        50000461,
        60000602,
        70000771,
        80000960,
        90001183,
        100001412,
        110001659,
        120001912,
        130002173,
        140002444,
        150002747,
    )
    assert target_table.padded_vocab_size == 160_003_584

    cfg, hf_cfg = make_tiny_configs(
        ple_layer_ids=(2,),
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
        eos_token_id=2,
    )
    _, engine = build_parity_models(cfg, hf_cfg, seed=103, device="cpu")
    orig_table = engine.model.ple_tables[1].weight  # type: ignore[attr-defined]
    assert orig_table is not None

    tokens = [10, 20, 30, 40, 50, 60]
    logits_with_table = engine.prefill(tokens)

    engine.reset()
    assert cfg.eos_token_id is not None
    tokens_with_eos = [10, 20, cfg.eos_token_id, 40, 50, 60]
    logits_with_eos = engine.prefill(tokens_with_eos)
    assert float((logits_with_table[3:] - logits_with_eos[3:]).abs().max().item()) > 1e-3

    engine.reset()
    engine.model.set_ple_table(torch.zeros_like(orig_table), layer_idx=1)  # type: ignore[attr-defined]
    logits_zero_table = engine.prefill(tokens)
    assert float((logits_with_table - logits_zero_table).abs().max().item()) > 1e-3


@pytest.mark.parametrize("device", DEVICES)
def test_ple_bf16_array_gather_and_gguf_overrides_parity(device: str, tmp_path: Path) -> None:
    cfg, hf_cfg = make_tiny_configs(
        ple_layer_ids=(2,),
        ple_embed_dim=64,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
        eos_token_id=2,
        indexer_budget=8,
        indexer_compress_ratio=4,
    )
    torch.manual_seed(111)
    hf_model = Qwen4MoeForCausalLM(hf_cfg).eval()
    randomize_tiny_hf_model(hf_model, seed=211)

    hf_ple_emb = hf_model.model.layers[1].ple.ple_embedding
    orig_bf16 = hf_ple_emb.ngram_embedding.weight.detach().cpu().to(torch.bfloat16).contiguous()
    with torch.no_grad():
        hf_ple_emb.ngram_embedding.weight.copy_(orig_bf16.float())

    hf_sd = hf_model.state_dict()
    converted_sd = convert_hf_state_dict(hf_sd, cfg)
    hf_model = hf_model.to(device=device, dtype=torch.float32).eval()

    raw_u8 = orig_bf16.view(torch.uint16).numpy().view(np.uint8)
    memmap_path = tmp_path / "ple_shard.bin"
    memmap_path.write_bytes(raw_u8.tobytes())
    mm_u8 = np.memmap(memmap_path, dtype=np.uint8, mode="r", shape=raw_u8.shape)

    override_cfg = Qwen4Config(
        vocab_size=cfg.vocab_size,
        hidden_size=cfg.hidden_size,
        num_hidden_layers=cfg.num_hidden_layers,
        layer_types=list(cfg.layer_types or []),
        num_attention_heads=cfg.num_attention_heads,
        num_key_value_heads=cfg.num_key_value_heads,
        head_dim=cfg.head_dim,
        partial_rotary_factor=cfg.partial_rotary_factor,
        mrope_section=cfg.mrope_section,
        rope_theta=cfg.rope_theta,
        max_position_embeddings=cfg.max_position_embeddings,
        indexer_n_heads=cfg.indexer_n_heads,
        indexer_kv_heads=cfg.indexer_kv_heads,
        indexer_head_dim=cfg.indexer_head_dim,
        indexer_budget=cfg.indexer_budget,
        indexer_compress_ratio=cfg.indexer_compress_ratio,
        linear_conv_kernel_dim=cfg.linear_conv_kernel_dim,
        linear_key_head_dim=cfg.linear_key_head_dim,
        linear_value_head_dim=cfg.linear_value_head_dim,
        linear_num_key_heads=cfg.linear_num_key_heads,
        linear_num_value_heads=cfg.linear_num_value_heads,
        output_gate_type=cfg.output_gate_type,
        hc_count=cfg.hc_count,
        hc_lowrank=cfg.hc_lowrank,
        num_experts=cfg.num_experts,
        num_experts_per_tok=cfg.num_experts_per_tok,
        moe_intermediate_size=cfg.moe_intermediate_size,
        shared_expert_intermediate_size=cfg.shared_expert_intermediate_size,
        ple_layer_ids=cfg.ple_layer_ids,
        ple_embed_dim=cfg.ple_embed_dim,
        ple_conv_kernel_size=cfg.ple_conv_kernel_size,
        ngram_size=cfg.ngram_size,
        heads_per_ngram=cfg.heads_per_ngram,
        ngram_vocab_size_base=cfg.ngram_vocab_size_base,
        make_ngram_vocab_size_divisible_by=cfg.make_ngram_vocab_size_divisible_by,
        seed=cfg.seed,
        eos_token_id=cfg.eos_token_id,
        ple_layer_multipliers=tuple(hf_ple_emb.layer_multipliers.tolist()),
        ple_head_vocab_sizes=tuple(hf_ple_emb.ngram_heads_vocab_sizes.tolist()),
        ple_head_offsets=tuple(hf_ple_emb.ngram_heads_offsets.tolist()),
    )

    model_memmap = Qwen4Model(override_cfg)
    model_memmap.load_state_dict(converted_sd, strict=True)
    model_memmap.set_ple_table(mm_u8)  # type: ignore[attr-defined]
    model_memmap = model_memmap.to(device=device, dtype=torch.float32).eval()
    engine_memmap = Engine(model_memmap, max_seq_len=64)

    model_tensor = Qwen4Model(cfg)
    model_tensor.load_state_dict(converted_sd, strict=True)
    model_tensor.set_ple_table(orig_bf16)  # type: ignore[attr-defined]
    model_tensor = model_tensor.to(device=device, dtype=torch.float32).eval()
    engine_tensor = Engine(model_tensor, max_seq_len=64)

    gen = torch.Generator(device="cpu").manual_seed(5151)
    tokens = torch.randint(0, cfg.vocab_size, (22,), generator=gen).tolist()
    assert cfg.eos_token_id is not None
    tokens[4] = cfg.eos_token_id
    tokens[15] = cfg.eos_token_id
    prefill_tokens = tokens[:14]
    decode_tokens = tokens[14:]

    with torch.inference_mode():
        hf_cache = DynamicCache(config=hf_cfg)
        ref_prefill = hf_model(
            input_ids=torch.tensor([prefill_tokens], dtype=torch.long, device=device),
            cache=hf_cache,
            use_cache=True,
        ).logits[0]
        ref_decode = torch.stack(
            [
                hf_model(
                    input_ids=torch.tensor([[tok]], dtype=torch.long, device=device),
                    cache=hf_cache,
                    use_cache=True,
                ).logits[0, 0]
                for tok in decode_tokens
            ],
            dim=0,
        )

    mm_prefill = engine_memmap.prefill(prefill_tokens)
    mm_decode = torch.stack([engine_memmap.decode_step(tok) for tok in decode_tokens], dim=0)

    t_prefill = engine_tensor.prefill(prefill_tokens)
    t_decode = torch.stack([engine_tensor.decode_step(tok) for tok in decode_tokens], dim=0)

    assert torch.equal(mm_prefill, t_prefill)
    assert torch.equal(mm_decode, t_decode)
    assert_parity(mm_prefill, ref_prefill)
    assert_parity(mm_decode, ref_decode)

    engine_memmap.reset()
    mm_prefill_2 = engine_memmap.prefill(prefill_tokens)
    mm_decode_2 = torch.stack([engine_memmap.decode_step(tok) for tok in decode_tokens], dim=0)
    assert torch.equal(mm_prefill, mm_prefill_2)
    assert torch.equal(mm_decode, mm_decode_2)

    model_bf16 = Qwen4Model(override_cfg)
    model_bf16.load_state_dict(converted_sd, strict=True)
    model_bf16.set_ple_table(mm_u8)  # type: ignore[attr-defined]
    model_bf16 = model_bf16.to(device=device, dtype=torch.bfloat16).eval()
    engine_bf16 = Engine(model_bf16, max_seq_len=64, kv_dtype=torch.bfloat16)

    bf16_prefill = engine_bf16.prefill(prefill_tokens)
    bf16_decode = torch.stack([engine_bf16.decode_step(tok) for tok in decode_tokens], dim=0)
    assert bf16_prefill.dtype == torch.bfloat16
    assert torch.isfinite(bf16_prefill).all()
    assert torch.isfinite(bf16_decode).all()

    engine_bf16.reset()
    assert torch.equal(bf16_prefill, engine_bf16.prefill(prefill_tokens))
    assert torch.equal(bf16_decode, torch.stack([engine_bf16.decode_step(tok) for tok in decode_tokens], dim=0))


def test_ple_config_and_runtime_validation() -> None:
    cfg, _ = make_tiny_configs(
        ple_layer_ids=(2,),
        ple_embed_dim=64,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        eos_token_id=2,
    )
    with pytest.raises(ValueError):
        Qwen4Config(vocab_size=256, hidden_size=64, num_hidden_layers=4, ple_layer_ids=(0,), eos_token_id=2)
    with pytest.raises(ValueError):
        Qwen4Config(vocab_size=256, hidden_size=64, num_hidden_layers=4, ple_layer_ids=(5,), eos_token_id=2)
    with pytest.raises(ValueError):
        Qwen4Config(vocab_size=256, hidden_size=64, num_hidden_layers=4, ple_layer_ids=(4,), eos_token_id=2)
    with pytest.raises(ValueError):
        Qwen4Config(vocab_size=256, hidden_size=64, num_hidden_layers=4, ple_layer_ids=(2,), eos_token_id=None)
    with pytest.raises(ValueError):
        Qwen4Config(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=4,
            ple_layer_ids=(2,),
            eos_token_id=2,
            ple_head_vocab_sizes=(7,) * 16,
        )
    with pytest.raises(ValueError):
        Qwen4Config(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=4,
            ple_layer_ids=(2,),
            eos_token_id=2,
            ple_layer_multipliers=(1, 2),
        )
    with pytest.raises(ValueError):
        Qwen4Config(
            vocab_size=256,
            hidden_size=64,
            num_hidden_layers=4,
            ple_layer_ids=(1, 2),
            eos_token_id=2,
            ple_layer_multipliers=(1, 3, 5),
        )

    model = Qwen4Model(cfg)
    engine = Engine(model, max_seq_len=32)

    with pytest.raises(RuntimeError, match="PLE table"):
        engine.prefill([4, 5, 6])
    assert engine.state.seq_len == 0
    assert engine.stats().prefill_tokens == 0
    assert engine.state.ple_token_history is not None
    assert engine.state.ple_token_history.tolist() == [2, 2]

    with pytest.raises(RuntimeError, match="PLE table"):
        engine.decode_step(4)
    assert engine.state.seq_len == 0
    assert engine.stats().decode_tokens == 0
    assert engine.state.ple_token_history.tolist() == [2, 2]

    table = model.ple_tables[1]  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        model.set_ple_table(torch.zeros((table.min_vocab_size - 1, table.head_dim), dtype=torch.float32))  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        model.set_ple_table(np.zeros((table.min_vocab_size - 1, table.head_dim * 2), dtype=np.uint8))  # type: ignore[attr-defined]
    with pytest.raises(ValueError):
        model.set_ple_table(np.zeros((table.min_vocab_size, table.head_dim), dtype=np.int32))  # type: ignore[attr-defined]
    if torch.cuda.is_available():
        with pytest.raises(ValueError, match="CPU"):
            model.set_ple_table(torch.zeros((table.min_vocab_size, table.head_dim), device="cuda"))  # type: ignore[attr-defined]




