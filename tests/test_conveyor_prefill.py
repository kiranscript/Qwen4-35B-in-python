from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import cast

import gguf
import numpy as np
import pytest
import torch

from qwen4_ssd import Engine, Qwen4Config, Qwen4Model, load_gguf
from qwen4_ssd.io import ReadRequest, ReadResult, open_block_reader
from qwen4_ssd.model import CPUTokenEmbedding, DecoderLayer, ExpertOffset, PLETable
from qwen4_ssd.quant import QuantTensor, QuantType
from qwen4_ssd.residency import ResidencyManager
from tests.eager_reference import eager, ref_moe

DEVICES = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])


def _make_tiny_hybrid_config(*, vocab_size: int = 64, num_experts: int = 6, top_k: int = 2) -> Qwen4Config:
    return Qwen4Config(
        vocab_size=vocab_size,
        hidden_size=128,
        num_hidden_layers=4,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.5,
        mrope_section=(3, 3, 2),
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=24,
        indexer_budget=8,
        indexer_compress_ratio=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        hc_count=4,
        hc_lowrank=16,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_layer_ids=(2,),
        ple_embed_dim=128,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        eos_token_id=2,
    )


@pytest.mark.parametrize("device", DEVICES)
def test_conveyor_prefill_matches_single_shot_and_return_last_only(device: str) -> None:
    torch.manual_seed(1337)
    cfg = _make_tiny_hybrid_config(vocab_size=64)
    model = Qwen4Model(cfg)
    with torch.no_grad():
        for layer in model.layers:
            experts = cast(DecoderLayer, layer).mlp.experts
            for param in (experts.gate_proj, experts.up_proj, experts.down_proj):
                assert param is not None
                param.normal_(mean=0.0, std=0.02)
    model = model.to(device=device, dtype=torch.float32).eval()
    ple_table = model.ple_tables[1]
    ple_w = torch.randn((ple_table.padded_vocab_size, ple_table.head_dim), dtype=torch.float32) * 0.05
    model.set_ple_table(ple_w, layer_idx=1)

    # Non-divisible length (23 = 5 * 4 + 3) crossing indexer_budget=8 and PLE EOS boundaries.
    gen = torch.Generator(device="cpu").manual_seed(42)
    tokens = torch.randint(3, cfg.vocab_size, (23,), generator=gen).tolist()
    tokens[3] = 2
    tokens[11] = 2
    tokens[19] = 2
    decode_tokens = [7, 13, 29]

    with Engine(model, max_seq_len=64, kv_dtype=torch.float32) as engine:
        for bad_chunk in (0, -4, True):
            with pytest.raises(ValueError, match="chunk_size"):
                engine.prefill(tokens, chunk_size=bad_chunk)

        ref_pre = engine.prefill(tokens, chunk_size=len(tokens))
        ref_dec = torch.stack([engine.decode_step(t) for t in decode_tokens], dim=0)

        engine.reset()
        chunk_pre = engine.prefill(tokens, chunk_size=4)
        chunk_dec = torch.stack([engine.decode_step(t) for t in decode_tokens], dim=0)

        assert chunk_pre.shape == (len(tokens), cfg.vocab_size)
        assert chunk_pre.device == model.device
        torch.testing.assert_close(chunk_pre, ref_pre, rtol=0, atol=1e-4)
        torch.testing.assert_close(chunk_dec, ref_dec, rtol=0, atol=1e-4)
        assert engine.state.seq_len == len(tokens) + len(decode_tokens)
        st = engine.stats()
        assert st.prefill_tokens == len(tokens)
        assert st.decode_tokens == len(decode_tokens)

        engine.reset()
        last_only = engine.prefill(tokens, chunk_size=4, return_last_only=True)
        last_dec = torch.stack([engine.decode_step(t) for t in decode_tokens], dim=0)
        assert last_only.shape == (1, cfg.vocab_size)
        assert last_only.device == model.device
        torch.testing.assert_close(last_only, chunk_pre[-1:], rtol=0, atol=1e-5)
        torch.testing.assert_close(last_dec, ref_dec, rtol=0, atol=1e-4)
        assert engine.stats().prefill_tokens == len(tokens)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required to measure GPU activation VRAM")
def test_cuda_512_chunk_peak_activation_vram_under_150_mib() -> None:
    from qwen4_ssd.model import QuantLinear

    # 2-layer (1 DeltaNet + 1 SparseAttention) model with real 35B widths & vocab_size=248320.
    cfg = Qwen4Config(
        vocab_size=248320,
        hidden_size=2048,
        num_hidden_layers=2,
        full_attention_interval=2,
        num_attention_heads=16,
        num_key_value_heads=2,
        head_dim=256,
        partial_rotary_factor=0.25,
        mrope_section=(11, 11, 10),
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        hc_count=4,
        hc_lowrank=256,
        num_experts=8,
        num_experts_per_tok=8,
        moe_intermediate_size=512,
        shared_expert_intermediate_size=512,
    )
    torch.cuda.empty_cache()
    with torch.device("meta"):
        model = Qwen4Model(cfg)
    model.embed_tokens = CPUTokenEmbedding(
        torch.zeros((cfg.vocab_size, cfg.hidden_size), dtype=torch.bfloat16),
        out_device="cuda",
        out_dtype=torch.bfloat16,
    )
    # Materialize weights compactly in BF16 on CUDA with a Q6_K lm_head (~397 MiB).
    nb_q6 = cfg.hidden_size // 256
    lm_raw = torch.zeros((cfg.vocab_size, nb_q6 * 210), dtype=torch.uint8, device="cuda")
    model.lm_head = QuantLinear(
        QuantTensor(lm_raw, QuantType.Q6_K, cfg.vocab_size, cfg.hidden_size)
    )
    for name, param in list(model.named_parameters()):
        if not param.is_meta:
            continue
        mod_path, _, attr = name.rpartition(".")
        mod = model.get_submodule(mod_path) if mod_path else model
        t = torch.randn(param.shape, dtype=torch.bfloat16, device="cuda") * 0.01
        if "norm" in name or attr == "ssm_a":
            t = torch.ones(param.shape, dtype=torch.bfloat16, device="cuda") * (-0.5 if attr == "ssm_a" else 1.0)
        mod.register_parameter(attr, torch.nn.Parameter(t, requires_grad=False))
    model.rotary_emb.to(device="cuda")
    model.eval()

    try:
        with Engine(model, max_seq_len=4608, kv_dtype=torch.bfloat16, residency=False) as engine:
            # Warm up Triton / cuBLAS caches with a tiny decode step, then reset and advance depth to 3584.
            engine.decode_step(1)
            engine.reset()
            engine.state.advance(3584)

            prompt_512 = [int(i % 1024) for i in range(512)]
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline = torch.cuda.memory_allocated()
            out_last = engine.prefill(prompt_512, chunk_size=512, return_last_only=True)
            peak_act_512 = torch.cuda.max_memory_allocated() - baseline
            assert out_last.shape == (1, cfg.vocab_size)
            assert torch.isfinite(out_last).all()
            assert peak_act_512 < 150 * 1024 * 1024, (
                f"512-token prefill activation VRAM {peak_act_512 / (1024**2):.2f} MiB exceeded 150 MiB"
            )

            # Multi-chunk (512 + 7 = 519) with return_last_only=False keeps large-vocab logits off GPU (< 150 MiB).
            engine.reset()
            prompt_519 = [int(i % 1024) for i in range(519)]
            torch.cuda.synchronize()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            baseline_mc = torch.cuda.memory_allocated()
            out_all = engine.prefill(prompt_519, chunk_size=512, return_last_only=False)
            peak_act_mc = torch.cuda.max_memory_allocated() - baseline_mc
            assert out_all.shape == (519, cfg.vocab_size)
            assert out_all.device.type == "cpu"
            assert peak_act_mc < 150 * 1024 * 1024, (
                f"Multi-chunk large-vocab activation VRAM {peak_act_mc / (1024**2):.2f} MiB exceeded 150 MiB"
            )
    finally:
        del model
        torch.cuda.empty_cache()


@pytest.mark.parametrize("device", DEVICES)
def test_conveyor_prefill_skip_vram_reuse_double_buffered_and_stats(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str
) -> None:
    cfg = _make_tiny_residency_config(num_layers=2, num_experts=10, top_k=2)
    exp_path = tmp_path / f"conveyor_{device}.bin"
    offsets, ref_experts = _build_expert_file(exp_path, cfg, seed=4242)

    gen = torch.Generator(device="cpu").manual_seed(77)
    x = (torch.randn((12, cfg.hidden_size), generator=gen, dtype=torch.float32) * 0.4).to(
        device=device, dtype=torch.bfloat16
    )
    # Only experts {1, 3, 5, 7, 8} are routed across 12 tokens (24 routes -> 5 unique experts; 0,2,4,6,9 idle).
    # Repeated token-expert routes verify single-read sharing across all routed tokens.
    top_k_index = torch.tensor(
        [
            [7, 1],
            [5, 3],
            [8, 1],
            [7, 5],
            [3, 8],
            [1, 7],
            [5, 8],
            [3, 1],
            [7, 3],
            [8, 5],
            [1, 3],
            [7, 8],
        ],
        device=device,
        dtype=torch.long,
    )
    top_k_weights = torch.full((12, 2), 0.5, device=device, dtype=torch.float32)
    ref_l0 = [(g.to(device), u.to(device), d.to(device)) for g, u, d in ref_experts[0]]
    expected_out = ref_moe(x, ref_l0, top_k_index, top_k_weights).to(x.dtype)

    bytes_read = 0

    def record_bytes(nbytes: int, _sec: float) -> None:
        nonlocal bytes_read
        bytes_read += nbytes

    with open_block_reader(exp_path) as reader:
        # Default staging_slots >= 16 (double-buffered 8-expert halves on 35B)
        mgr_default = ResidencyManager(cfg, offsets, reader, device=device, vram_cache_mb=0.0, ram_cache_mb=0.0)
        assert mgr_default.staging_slots >= 16

        # Explicit staging_slots=4 -> half=2 forces 3 double-buffered chunks for 5 cold experts [1,3,5,7,8]
        mgr = ResidencyManager(
            cfg,
            offsets,
            reader,
            device=device,
            vram_cache_mb=2.0,
            ram_cache_mb=2.0,
            prefetch=False,
            staging_slots=4,
            stats_callback=record_bytes,
        )
        assert mgr.staging_slots == 4

        submitted: list[list[int]] = []
        sync_calls: list[int] = []
        orig_submit = reader.submit
        orig_read_batch = reader.read_batch

        def spy_read_batch(reqs: Sequence[ReadRequest]) -> list[ReadResult]:
            sync_calls.append(len(reqs))
            return orig_read_batch(reqs)

        def spy_submit(reads: Sequence[tuple[int, int, int]]) -> int:
            submitted.append([read[0] for read in reads])
            return orig_submit(reads)

        monkeypatch.setattr(reader, "read_batch", spy_read_batch)
        monkeypatch.setattr(reader, "submit", spy_submit)

        # 1. Cold prefill: skips 5 idle experts, reads 5 unique experts once each in sorted order, straight into slots
        out_cold = mgr.execute_prefill(0, x, top_k_index, top_k_weights, QuantType.Q4_1)
        torch.testing.assert_close(out_cold, expected_out, rtol=0, atol=1e-2)
        assert (mgr.vram_hits, mgr.ram_hits, mgr.nvme_misses) == (0, 0, 5)
        expected_cold_bytes = sum(
            offsets[(0, eid)].gate_bytes + offsets[(0, eid)].up_bytes + offsets[(0, eid)].down_bytes
            for eid in (1, 3, 5, 7, 8)
        )
        assert bytes_read == expected_cold_bytes
        # Three reads (gate, up, down) per expert, at most half the staging slots' experts per chunk.
        assert submitted and all(len(b) % 3 == 0 and 3 <= len(b) <= 6 for b in submitted)
        assert sum(len(b) for b in submitted) == 3 * 5
        assert sync_calls == []  # experts never take the bounce-buffer path
        # Sorted expert_id order gives monotonically increasing file offsets across submissions.
        flat_offsets = [off for batch in submitted for off in batch]
        assert flat_offsets == sorted(flat_offsets)

        # 2. Warm prefill after reset(): 100% VRAM bank reuse, ZERO NVMe reads
        mgr.reset()
        bytes_read = 0
        submitted.clear()
        sync_calls.clear()
        out_warm = mgr.execute_prefill(0, x, top_k_index, top_k_weights, QuantType.Q4_1)
        torch.testing.assert_close(out_warm, expected_out, rtol=0, atol=1e-2)
        assert (mgr.vram_hits, mgr.ram_hits, mgr.nvme_misses) == (5, 0, 0)
        assert bytes_read == 0
        assert submitted == [] and sync_calls == []

        # 3. RAM-tier reuse when VRAM=0: 1st prefill misses -> RAM tier, 2nd prefill hits RAM tier
        bytes_read = 0
        mgr_ram = ResidencyManager(
            cfg,
            offsets,
            reader,
            device=device,
            vram_cache_mb=0.0,
            ram_cache_mb=2.0,
            prefetch=False,
            staging_slots=4,
            stats_callback=record_bytes,
        )
        out_ram_1 = mgr_ram.execute_prefill(0, x, top_k_index, top_k_weights, QuantType.Q4_1)
        torch.testing.assert_close(out_ram_1, expected_out, rtol=0, atol=1e-2)
        assert (mgr_ram.vram_hits, mgr_ram.ram_hits, mgr_ram.nvme_misses) == (0, 0, 5)
        assert bytes_read == expected_cold_bytes

        mgr_ram.reset()
        bytes_read = 0
        out_ram_2 = mgr_ram.execute_prefill(0, x, top_k_index, top_k_weights, QuantType.Q4_1)
        torch.testing.assert_close(out_ram_2, expected_out, rtol=0, atol=1e-2)
        assert (mgr_ram.vram_hits, mgr_ram.ram_hits, mgr_ram.nvme_misses) == (0, 5, 0)
        assert bytes_read == 0


@pytest.mark.parametrize("device", DEVICES)
def test_engine_prefill_stats_account_conveyor_hits_and_bytes(tmp_path: Path, device: str) -> None:
    gguf_path = tmp_path / f"conveyor_stats_{device}.gguf"
    cfg = _build_tiny_tier3_gguf(gguf_path, seed=3131, num_experts=8, top_k=2)
    prompt = [5, 5, 5, 5, 17, 17, 17, 17, 5, 17]

    with (
        load_gguf(
            gguf_path, device=device, dtype=torch.bfloat16, max_seq_len=64, verify=False
        ) as model,
        Engine(
            model,
            max_seq_len=64,
            kv_dtype=torch.bfloat16,
            residency=True,
            vram_cache_mb=4.0,
            ram_cache_mb=4.0,
            prefetch=False,
        ) as engine,
    ):
        engine.prefill(prompt, chunk_size=5)
        st1 = engine.stats()
        assert st1.prefill_tokens == len(prompt)
        assert st1.prefill_seconds > 0.0
        assert st1.prefill_tok_s > 0.0
        assert st1.total_expert_lookups > 0
        assert st1.nvme_misses > 0
        assert st1.nvme_bytes_read > 0
        assert st1.nvme_read_seconds > 0.0
        assert st1.total_expert_lookups <= 2 * cfg.num_hidden_layers * cfg.num_experts

        # Warm replay hits VRAM bank instead of NVMe for routed experts
        engine.reset()
        engine.prefill(prompt, chunk_size=5)
        st2 = engine.stats()
        assert st2.vram_hits > 0
        assert st2.nvme_misses == 0
        assert st2.nvme_bytes_read < st1.nvme_bytes_read


@pytest.mark.parametrize("device", DEVICES)
def test_prefill_counts_each_expert_by_the_tokens_that_used_it(tmp_path: Path, device: str) -> None:
    cfg = _make_tiny_residency_config(num_layers=1, num_experts=4, top_k=2)
    offsets, _ = _build_expert_file(tmp_path / f"counts_{device}.bin", cfg, seed=5)
    x = torch.randn((5, cfg.hidden_size), generator=torch.Generator().manual_seed(1)).to(device)
    # Expert 3 serves five tokens, expert 2 serves four, expert 1 serves one: the VRAM bank has room for one.
    top_k_index = torch.tensor([[1, 3], [3, 2], [3, 2], [3, 2], [3, 2]], device=device)
    top_k_weights = torch.full(top_k_index.shape, 0.5, device=device)
    with open_block_reader(tmp_path / f"counts_{device}.bin") as reader:
        mgr = ResidencyManager(
            cfg, offsets, reader, device=device, vram_cache_mb=0.15, ram_cache_mb=2.0, prefetch=False
        )
        assert mgr.vram_slots == 1
        mgr.execute_prefill(0, x, top_k_index, top_k_weights, QuantType.Q4_1)
        assert set(mgr.vram_resident) == {(0, 3)}


def _make_tiny_residency_config(
    *, num_layers: int = 4, num_experts: int = 4, top_k: int = 2, moe_intermediate_size: int = 256
) -> Qwen4Config:
    return Qwen4Config(
        vocab_size=64,
        hidden_size=256,
        num_hidden_layers=num_layers,
        full_attention_interval=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=32,
        partial_rotary_factor=0.5,
        mrope_section=(3, 3, 2),
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=24,
        indexer_budget=8,
        indexer_compress_ratio=4,
        linear_conv_kernel_dim=4,
        linear_key_head_dim=16,
        linear_value_head_dim=16,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        hc_count=4,
        hc_lowrank=32,
        num_experts=num_experts,
        num_experts_per_tok=top_k,
        moe_intermediate_size=moe_intermediate_size,
        shared_expert_intermediate_size=64,
    )


def _build_expert_file(
    path: Path, cfg: Qwen4Config, *, seed: int = 123
) -> tuple[dict[tuple[int, int], ExpertOffset], dict[int, list[tuple[QuantTensor, QuantTensor, QuantTensor]]]]:
    rng = np.random.default_rng(seed)
    offsets: dict[tuple[int, int], ExpertOffset] = {}
    ref_experts: dict[int, list[tuple[QuantTensor, QuantTensor, QuantTensor]]] = {}
    buf = bytearray(b"\xab" * 32)
    for layer_idx in range(cfg.num_hidden_layers):
        layer_list: list[tuple[QuantTensor, QuantTensor, QuantTensor]] = []
        down_qt = QuantType.Q4_1 if layer_idx == 0 else QuantType.Q4_0
        down_ggml = gguf.GGMLQuantizationType.Q4_1 if down_qt == QuantType.Q4_1 else gguf.GGMLQuantizationType.Q4_0
        for eid in range(cfg.num_experts):
            g_np = gguf.quants.quantize(
                (rng.standard_normal((cfg.moe_intermediate_size, cfg.hidden_size)) * 0.03).astype(np.float32),
                gguf.GGMLQuantizationType.Q4_0,
            )
            u_np = gguf.quants.quantize(
                (rng.standard_normal((cfg.moe_intermediate_size, cfg.hidden_size)) * 0.03).astype(np.float32),
                gguf.GGMLQuantizationType.Q4_0,
            )
            d_np = gguf.quants.quantize(
                (rng.standard_normal((cfg.hidden_size, cfg.moe_intermediate_size)) * 0.03).astype(np.float32),
                down_ggml,
            )
            g_off = len(buf)
            buf.extend(g_np.tobytes())
            u_off = len(buf)
            buf.extend(u_np.tobytes())
            d_off = len(buf)
            buf.extend(d_np.tobytes())
            offsets[(layer_idx, eid)] = ExpertOffset(
                gate_offset=g_off,
                gate_bytes=g_np.nbytes,
                up_offset=u_off,
                up_bytes=u_np.nbytes,
                down_offset=d_off,
                down_bytes=d_np.nbytes,
                down_quant_type=down_qt,
            )
            layer_list.append(
                (
                    QuantTensor.from_raw(g_np, QuantType.Q4_0, cfg.moe_intermediate_size, cfg.hidden_size),
                    QuantTensor.from_raw(u_np, QuantType.Q4_0, cfg.moe_intermediate_size, cfg.hidden_size),
                    QuantTensor.from_raw(d_np, down_qt, cfg.hidden_size, cfg.moe_intermediate_size),
                )
            )
        ref_experts[layer_idx] = layer_list
    path.write_bytes(bytes(buf))
    return offsets, ref_experts


def _build_tiny_tier3_gguf(path: Path, *, seed: int = 2029, num_experts: int = 6, top_k: int = 2) -> Qwen4Config:
    # 256 x 256 keeps every Q4_0/Q4_1 expert matrix a whole number of 4 KiB pages.
    cfg = _make_tiny_residency_config(num_layers=4, num_experts=num_experts, top_k=top_k, moe_intermediate_size=256)
    cfg.ple_layer_ids = (2,)
    cfg.ple_embed_dim = 512
    cfg.ple_conv_kernel_size = 4
    cfg.ngram_size = 3
    cfg.heads_per_ngram = 8
    cfg.ngram_vocab_size_base = 64
    cfg.make_ngram_vocab_size_divisible_by = 16
    cfg.eos_token_id = 2
    cfg.__post_init__()

    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_uint32("qwen4exp.block_count", 5)
    writer.add_uint32("qwen4exp.nextn_predict_layers", 1)
    writer.add_uint32("qwen4exp.context_length", cfg.max_position_embeddings)
    writer.add_uint32("qwen4exp.embedding_length", cfg.hidden_size)
    writer.add_uint32("qwen4exp.attention.head_count", cfg.num_attention_heads)
    writer.add_uint32("qwen4exp.attention.head_count_kv", cfg.num_key_value_heads)
    writer.add_uint32("qwen4exp.attention.key_length", cfg.head_dim)
    writer.add_uint32("qwen4exp.attention.value_length", cfg.head_dim)
    writer.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", cfg.rms_norm_eps)
    writer.add_uint32("qwen4exp.rope.dimension_count", cfg.rotary_dim)
    writer.add_float32("qwen4exp.rope.freq_base", cfg.rope_theta)
    writer.add_array("qwen4exp.rope.dimension_sections", [*cfg.mrope_section, 0])
    writer.add_uint32("qwen4exp.full_attention_interval", cfg.full_attention_interval)
    writer.add_uint32("qwen4exp.ssm.conv_kernel", cfg.linear_conv_kernel_dim)
    writer.add_uint32("qwen4exp.ssm.state_size", cfg.linear_key_head_dim)
    writer.add_uint32("qwen4exp.ssm.group_count", cfg.linear_num_key_heads)
    writer.add_uint32("qwen4exp.ssm.time_step_rank", cfg.linear_num_value_heads)
    writer.add_uint32("qwen4exp.ssm.inner_size", cfg.linear_value_dim)
    writer.add_uint32("qwen4exp.hyper_connection.count", cfg.hc_count)
    writer.add_uint32("qwen4exp.hyper_connection.low_rank", cfg.hc_lowrank)
    writer.add_uint32("qwen4exp.attention.indexer.head_count", cfg.indexer_n_heads)
    writer.add_uint32("qwen4exp.attention.indexer.key_length", cfg.indexer_head_dim)
    writer.add_uint32("qwen4exp.attention.indexer.top_k", cfg.indexer_budget)
    writer.add_array("qwen4exp.attention.compress_ratios", [0, 0, 0, cfg.indexer_compress_ratio])
    writer.add_uint32("qwen4exp.expert_count", cfg.num_experts)
    writer.add_uint32("qwen4exp.expert_used_count", cfg.num_experts_per_tok)
    writer.add_uint32("qwen4exp.expert_feed_forward_length", cfg.moe_intermediate_size)
    writer.add_uint32("qwen4exp.expert_shared_feed_forward_length", cfg.shared_expert_intermediate_size)
    writer.add_uint32("qwen4exp.vocab_size", cfg.vocab_size)
    writer.add_array("qwen4exp.ple.layers", [1])
    writer.add_uint32("qwen4exp.ple.ngram_size", cfg.ngram_size)
    writer.add_uint32("qwen4exp.ple.heads_per_ngram", cfg.heads_per_ngram)
    writer.add_uint32("qwen4exp.ple.conv_kernel", cfg.ple_conv_kernel_size)
    assert cfg.eos_token_id is not None
    writer.add_uint32("qwen4exp.ple.eos_token_id", cfg.eos_token_id)
    writer.add_uint32("qwen4exp.embedding_length_per_layer_input", cfg.ple_head_dim)

    def add_q(name: str, shape: tuple[int, ...], qtype: gguf.GGMLQuantizationType, scale: float = 0.02) -> None:
        if qtype == gguf.GGMLQuantizationType.Q6_K:
            nb = shape[1] // 256
            raw = np.zeros((shape[0], nb, 210), dtype=np.uint8)
            raw[..., :192] = rng.integers(0, 256, size=(shape[0], nb, 192), dtype=np.uint8)
            raw[..., 192:208] = rng.integers(-16, 16, size=(shape[0], nb, 16), dtype=np.int8).view(np.uint8)
            raw[..., 208:210] = (
                (rng.standard_normal((shape[0], nb)) * 0.0002)
                .astype(np.float16)
                .view(np.uint8)
                .reshape(shape[0], nb, 2)
            )
            writer.add_tensor(name, raw.reshape(shape[0], nb * 210), raw_dtype=qtype)
            return
        src = (rng.standard_normal(shape) * scale).astype(np.float32)
        if qtype == gguf.GGMLQuantizationType.F32:
            writer.add_tensor(name, src)
        elif qtype == gguf.GGMLQuantizationType.F16:
            writer.add_tensor(name, src.astype(np.float16))
        elif qtype == gguf.GGMLQuantizationType.BF16:
            raw_bf16 = torch.from_numpy(src).to(torch.bfloat16).view(torch.uint16).numpy().view(np.uint8)
            writer.add_tensor(name, raw_bf16, raw_dtype=qtype)
        else:
            writer.add_tensor(name, gguf.quants.quantize(src, qtype), raw_dtype=qtype)

    ple_meta = PLETable.from_config(cfg, layer_idx=1, ple_layer_index=0)
    for k_name, vals in (
        ("qwen4exp.ple.layer_multipliers", list(ple_meta.layer_multipliers)),
        ("qwen4exp.ple.head_vocab_sizes", list(ple_meta.head_vocab_sizes)),
        ("qwen4exp.ple.head_offsets", list(ple_meta.head_offsets)),
    ):
        writer.add_key_value(k_name, vals, gguf.GGUFValueType.ARRAY, sub_type=gguf.GGUFValueType.UINT64)

    add_q("token_embd.weight", (cfg.vocab_size, cfg.hidden_size), gguf.GGMLQuantizationType.Q4_0)
    add_q("per_layer_token_embd.weight", (ple_meta.padded_vocab_size, cfg.ple_head_dim), gguf.GGMLQuantizationType.Q4_0)
    add_q("output.weight", (cfg.vocab_size, cfg.hidden_size), gguf.GGMLQuantizationType.Q6_K)
    writer.add_tensor(
        "output_hc_norm.weight", (1.0 + rng.standard_normal((cfg.hc_hidden_size,)) * 0.1).astype(np.float32)
    )
    add_q("output_hc_down.weight", (cfg.hc_lowrank, cfg.hc_hidden_size), gguf.GGMLQuantizationType.BF16)
    add_q("output_hc_up.weight", (cfg.hc_hidden_size, cfg.hc_lowrank), gguf.GGMLQuantizationType.BF16)

    for layer_idx in range(cfg.num_hidden_layers):
        gp = f"blk.{layer_idx}"
        for hc_tag in ("attn", "ffn"):
            writer.add_tensor(
                f"{gp}.hc_{hc_tag}_norm.weight",
                (1.0 + rng.standard_normal((cfg.hc_hidden_size,)) * 0.1).astype(np.float32),
            )
            di_qt = (
                gguf.GGMLQuantizationType.Q4_1
                if (hc_tag == "ffn" and layer_idx == 0)
                else gguf.GGMLQuantizationType.Q4_0
            )
            add_q(f"{gp}.hc_{hc_tag}_down_inject.weight", (cfg.hc_lowrank + cfg.hc_count, cfg.hc_hidden_size), di_qt)
            add_q(f"{gp}.hc_{hc_tag}_up.weight", (cfg.hc_hidden_size, cfg.hc_lowrank), gguf.GGMLQuantizationType.Q4_0)

        if cfg.is_ple_layer(layer_idx):
            add_q(f"{gp}.ple_key.weight", (cfg.hc_hidden_size, cfg.ple_embed_dim), gguf.GGMLQuantizationType.Q4_0)
            add_q(f"{gp}.ple_value.weight", (cfg.hidden_size, cfg.ple_embed_dim), gguf.GGMLQuantizationType.Q4_0)
            for n_tag in ("ple_norm_key.weight", "ple_norm_query.weight", "ple_norm_conv.weight"):
                writer.add_tensor(
                    f"{gp}.{n_tag}", (1.0 + rng.standard_normal((cfg.hc_hidden_size,)) * 0.1).astype(np.float32)
                )
            add_q(
                f"{gp}.ple_conv1d.weight",
                (cfg.hc_hidden_size, cfg.ple_conv_kernel_size),
                gguf.GGMLQuantizationType.F16,
                0.1,
            )

        if cfg.is_linear_layer(layer_idx):
            add_q(
                f"{gp}.attn_qkv_gate.weight",
                (cfg.linear_conv_dim + cfg.linear_value_dim, cfg.hidden_size),
                gguf.GGMLQuantizationType.Q4_0,
            )
            add_q(
                f"{gp}.ssm_beta_alpha.weight",
                (2 * cfg.linear_num_value_heads, cfg.hidden_size),
                gguf.GGMLQuantizationType.Q4_0,
            )
            add_q(
                f"{gp}.ssm_conv1d.weight",
                (cfg.linear_conv_dim, cfg.linear_conv_kernel_dim),
                gguf.GGMLQuantizationType.F32,
                0.1,
            )
            writer.add_tensor(
                f"{gp}.ssm_a", (-np.exp(rng.standard_normal((cfg.linear_num_value_heads,)) * 0.2)).astype(np.float32)
            )
            writer.add_tensor(
                f"{gp}.ssm_dt.bias", rng.uniform(-0.5, 1.5, size=(cfg.linear_num_value_heads,)).astype(np.float32)
            )
            writer.add_tensor(
                f"{gp}.ssm_norm.weight",
                (1.0 + rng.standard_normal((cfg.linear_value_head_dim,)) * 0.1).astype(np.float32),
            )
            add_q(
                f"{gp}.ssm_out.weight",
                (cfg.hidden_size, cfg.linear_value_dim),
                gguf.GGMLQuantizationType.Q8_0 if layer_idx == 0 else gguf.GGMLQuantizationType.Q4_0,
            )
        else:
            add_q(
                f"{gp}.attn_q.weight",
                (cfg.num_attention_heads * cfg.head_dim * 2, cfg.hidden_size),
                gguf.GGMLQuantizationType.Q6_K,
            )
            add_q(
                f"{gp}.attn_k.weight",
                (cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size),
                gguf.GGMLQuantizationType.Q8_0,
            )
            add_q(
                f"{gp}.attn_v.weight",
                (cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size),
                gguf.GGMLQuantizationType.Q8_0,
            )
            add_q(
                f"{gp}.attn_output.weight",
                (cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim),
                gguf.GGMLQuantizationType.Q4_0,
            )
            for n_tag in ("attn_q_norm.weight", "attn_k_norm.weight"):
                writer.add_tensor(
                    f"{gp}.{n_tag}", (1.0 + rng.standard_normal((cfg.head_dim,)) * 0.1).astype(np.float32)
                )
            add_q(
                f"{gp}.indexer.q_proj.weight",
                (cfg.indexer_n_heads * cfg.indexer_head_dim, cfg.hidden_size),
                gguf.GGMLQuantizationType.BF16,
            )
            add_q(
                f"{gp}.indexer.k_proj.weight",
                (cfg.indexer_kv_heads * cfg.indexer_head_dim, cfg.hidden_size),
                gguf.GGMLQuantizationType.BF16,
            )
            for n_tag in ("indexer.q_norm.weight", "indexer.k_norm.weight"):
                writer.add_tensor(
                    f"{gp}.{n_tag}", (1.0 + rng.standard_normal((cfg.indexer_head_dim,)) * 0.1).astype(np.float32)
                )

        add_q(f"{gp}.ffn_gate_inp.weight", (cfg.num_experts, cfg.hidden_size), gguf.GGMLQuantizationType.F32, 0.25)
        add_q(f"{gp}.ffn_gate_inp_shexp.weight", (cfg.hidden_size,), gguf.GGMLQuantizationType.F32, 0.1)
        shexp_qt = gguf.GGMLQuantizationType.Q5_0 if layer_idx < 2 else gguf.GGMLQuantizationType.Q8_0
        add_q(f"{gp}.ffn_gate_shexp.weight", (cfg.shared_expert_intermediate_size, cfg.hidden_size), shexp_qt)
        add_q(f"{gp}.ffn_up_shexp.weight", (cfg.shared_expert_intermediate_size, cfg.hidden_size), shexp_qt)
        add_q(f"{gp}.ffn_down_shexp.weight", (cfg.hidden_size, cfg.shared_expert_intermediate_size), shexp_qt)

        down_qt = gguf.GGMLQuantizationType.Q4_1 if layer_idx == 0 else gguf.GGMLQuantizationType.Q4_0
        add_q(
            f"{gp}.ffn_gate_exps.weight",
            (cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size),
            gguf.GGMLQuantizationType.Q4_0,
            0.03,
        )
        add_q(
            f"{gp}.ffn_up_exps.weight",
            (cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size),
            gguf.GGMLQuantizationType.Q4_0,
            0.03,
        )
        add_q(
            f"{gp}.ffn_down_exps.weight", (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size), down_qt, 0.03
        )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return cfg


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize(
    "cache_caps_mb", [(0.06, 0.06), (0.0, 0.06), (1.0, 1.0)], ids=["tiny_evict", "zero_vram", "full"]
)
@pytest.mark.parametrize("chunk_size", [4, 19], ids=["chunks_of_4", "one_chunk"])
def test_tier3_conveyor_prefill_parity_and_reset(
    tmp_path: Path,
    device: str,
    cache_caps_mb: tuple[float, float],
    chunk_size: int,
) -> None:
    gguf_path = tmp_path / f"tier3_conveyor_{device}.gguf"
    cfg = _build_tiny_tier3_gguf(gguf_path, seed=6060, num_experts=10, top_k=4)

    # Prompt length 19 (non-divisible by chunk_size=chunk_size), crosses indexer_budget=8 and PLE EOS boundaries.
    gen = torch.Generator(device="cpu").manual_seed(909)
    prompt = torch.randint(3, cfg.vocab_size, (19,), generator=gen).tolist()
    prompt[4] = 2
    prompt[12] = 2
    decode_steps = 4
    vram_mb, ram_mb = cache_caps_mb

    with (
        eager(
            load_gguf(gguf_path, device=device, dtype=torch.bfloat16, max_seq_len=64, verify=False)
        ) as ref_model,
        Engine(ref_model, max_seq_len=64, kv_dtype=torch.bfloat16, residency=False) as ref_engine,
        load_gguf(
            gguf_path, device=device, dtype=torch.bfloat16, max_seq_len=64, verify=False
        ) as fast_model,
        Engine(
            fast_model,
            max_seq_len=64,
            kv_dtype=torch.bfloat16,
            residency=True,
            vram_cache_mb=vram_mb,
            ram_cache_mb=ram_mb,
            prefetch=False,
        ) as fast_engine,
    ):
        assert fast_engine.residency is not None
        # Uncached token-by-token eager reference
        ref_pre = torch.stack([ref_engine.decode_step(tok) for tok in prompt], dim=0)
        fast_pre = fast_engine.prefill(prompt, chunk_size=chunk_size)

        ref_logits = [ref_pre]
        fast_logits = [fast_pre]
        tok_r = int(ref_pre[-1].argmax().item())
        tok_f = int(fast_pre[-1].argmax().item())
        assert tok_f == tok_r

        for _ in range(decode_steps):
            r_out = ref_engine.decode_step(tok_r)
            f_out = fast_engine.decode_step(tok_f)
            ref_logits.append(r_out.unsqueeze(0))
            fast_logits.append(f_out.unsqueeze(0))
            tok_r = int(r_out.argmax().item())
            tok_f = int(f_out.argmax().item())
            assert tok_f == tok_r

        all_ref = torch.cat(ref_logits, dim=0)
        all_fast = torch.cat(fast_logits, dim=0)
        assert torch.equal(all_fast.argmax(dim=-1), all_ref.argmax(dim=-1))
        # Wider Tiny experts (whole 4 KiB pages) add a little more bf16 rounding noise than the old 1e-2 bound.
        assert float((all_fast.float() - all_ref.float()).abs().max().item()) <= 3e-2

        # return_last_only=True matches prefill(...) [-1:] and subsequent decode_step outputs + reset determinism
        fast_engine.reset()
        fast_last = fast_engine.prefill(prompt, chunk_size=chunk_size, return_last_only=True)
        assert fast_last.shape == (1, cfg.vocab_size)
        torch.testing.assert_close(fast_last, fast_pre[-1:], rtol=0, atol=1e-2)
        assert int(fast_last[0].argmax().item()) == int(ref_pre[-1].argmax().item())
        tok_last = int(fast_last[0].argmax().item())
        for step_idx in range(decode_steps):
            f_step = fast_engine.decode_step(tok_last)
            assert int(f_step.argmax().item()) == int(ref_logits[1 + step_idx].argmax().item())
            assert float((f_step.float() - ref_logits[1 + step_idx].float()).abs().max().item()) <= 3e-2
            tok_last = int(f_step.argmax().item())

        # Full reset determinism (when cache already warm or after reset)
        fast_engine.reset()
        assert fast_engine.stats().prefill_tokens == 0
        assert fast_engine.stats().vram_hits == 0
        assert fast_engine.stats().nvme_misses == 0
        replay_pre = fast_engine.prefill(prompt, chunk_size=chunk_size)
        assert torch.equal(replay_pre.argmax(dim=-1), ref_pre.argmax(dim=-1))
        assert float((replay_pre.float() - ref_pre.float()).abs().max().item()) <= 3e-2


@pytest.mark.parametrize("device", DEVICES)
def test_single_buffered_staging_slots_1_fallback(tmp_path: Path, device: str) -> None:
    cfg = _make_tiny_residency_config(num_layers=2, num_experts=6, top_k=1)
    exp_path = tmp_path / f"single_buf_{device}.bin"
    offsets, ref_experts = _build_expert_file(exp_path, cfg, seed=1111)

    gen = torch.Generator(device="cpu").manual_seed(22)
    x = (torch.randn((6, cfg.hidden_size), generator=gen, dtype=torch.float32) * 0.4).to(
        device=device, dtype=torch.bfloat16
    )
    top_k_index = torch.tensor([[0], [2], [4], [0], [5], [2]], device=device, dtype=torch.long)
    top_k_weights = torch.ones((6, 1), device=device, dtype=torch.float32)
    ref_l0 = [(g.to(device), u.to(device), d.to(device)) for g, u, d in ref_experts[0]]
    expected = ref_moe(x, ref_l0, top_k_index, top_k_weights).to(x.dtype)

    with open_block_reader(exp_path) as reader:
        mgr = ResidencyManager(
            cfg,
            offsets,
            reader,
            device=device,
            vram_cache_mb=0.05,
            ram_cache_mb=0.05,
            staging_slots=1,
            prefetch=False,
        )
        assert mgr.staging_slots == 1
        out = mgr.execute_prefill(0, x, top_k_index, top_k_weights, QuantType.Q4_1)
        torch.testing.assert_close(out, expected, rtol=0, atol=1e-2)
        assert (mgr.vram_hits, mgr.ram_hits, mgr.nvme_misses) == (0, 0, 4)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for VRAM peak counters")
def test_engine_reset_starts_a_new_peak_vram_window() -> None:
    model = Qwen4Model(_make_tiny_hybrid_config(vocab_size=64)).to("cuda")
    with Engine(model, max_seq_len=16) as engine:
        spike = torch.empty(64 * 1024 * 1024, dtype=torch.uint8, device="cuda")
        del spike
        before = engine.stats().peak_vram_bytes
        engine.reset()
        assert engine.stats().peak_vram_bytes <= before - 60 * 1024 * 1024
