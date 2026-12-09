from __future__ import annotations

import gc
from collections.abc import Sequence
from pathlib import Path

import gguf
import numpy as np
import pytest
import torch

from qwen4_ssd.config import Qwen4Config
from qwen4_ssd.io import open_block_reader
from qwen4_ssd.model import ExpertOffset
from qwen4_ssd.quant import QuantTensor, QuantType
from tests.eager_reference import eager, execute_decode, ref_moe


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


def _slot_bytes(cfg: Qwen4Config) -> int:
    """An Expert slot sized for a Q4_1 down matrix: three regions, each its matrix's pages plus a page for the head."""
    gate = cfg.moe_intermediate_size * (cfg.hidden_size // 32) * 18
    down_q4_1 = cfg.hidden_size * (cfg.moe_intermediate_size // 32) * 20
    return 2 * (gate + 4096) + down_q4_1 + 4096


def _make_dummy_offsets(
    cfg: Qwen4Config, *, mixed_q4_1: bool = True
) -> tuple[dict[tuple[int, int], ExpertOffset], int]:
    gate_bytes = cfg.moe_intermediate_size * (cfg.hidden_size // 32) * 18
    up_bytes = gate_bytes
    offsets: dict[tuple[int, int], ExpertOffset] = {}
    cursor = 32
    for layer_idx in range(cfg.num_hidden_layers):
        down_qt = QuantType.Q4_1 if (mixed_q4_1 and layer_idx == 0) else QuantType.Q4_0
        down_b = cfg.hidden_size * (cfg.moe_intermediate_size // 32) * (20 if down_qt == QuantType.Q4_1 else 18)
        for expert_id in range(cfg.num_experts):
            offsets[(layer_idx, expert_id)] = ExpertOffset(
                gate_offset=cursor,
                gate_bytes=gate_bytes,
                up_offset=cursor + gate_bytes,
                up_bytes=up_bytes,
                down_offset=cursor + gate_bytes + up_bytes,
                down_bytes=down_b,
                down_quant_type=down_qt,
            )
            cursor += gate_bytes + up_bytes + down_b
    return offsets, cursor


def test_residency_pool_sizing_layout_and_explicit_caps(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from qwen4_ssd.residency import DEFAULT_RAM_RESERVE_BYTES, DEFAULT_VRAM_RESERVE_BYTES, ResidencyManager

    assert DEFAULT_VRAM_RESERVE_BYTES == 350 * 1024 * 1024
    assert DEFAULT_RAM_RESERVE_BYTES == int(1.2 * 1024**3)

    cfg = _make_tiny_residency_config(num_layers=4, num_experts=4, top_k=2)
    offsets, total_bytes = _make_dummy_offsets(cfg, mixed_q4_1=True)
    weights_path = tmp_path / "experts.bin"
    weights_path.write_bytes(b"\x00" * (total_bytes + 4096))

    with open_block_reader(weights_path) as reader:
        # 1. Mixed Q4_0 + Q4_1 layout & explicit MB overrides (including 0)
        mgr_explicit = ResidencyManager(
            cfg,
            offsets,
            reader,
            device="cpu",
            vram_cache_mb=0.25,
            ram_cache_mb=0.35,
            cache_policy="lfu",
        )
        expected_slot_bytes = _slot_bytes(cfg)
        assert mgr_explicit.layout.slot_bytes == expected_slot_bytes
        assert mgr_explicit.layout.down_max_quant_type == QuantType.Q4_1
        assert mgr_explicit.vram_slots == int(0.25 * 1024 * 1024) // expected_slot_bytes
        assert mgr_explicit.ram_slots == int(0.35 * 1024 * 1024) // expected_slot_bytes
        assert mgr_explicit.staging_slots >= cfg.num_experts_per_tok
        assert mgr_explicit.vram_bank.shape == (mgr_explicit.vram_slots, expected_slot_bytes)
        assert mgr_explicit.ram_tier.shape == (mgr_explicit.ram_slots, expected_slot_bytes)
        assert mgr_explicit.staging.shape == (mgr_explicit.staging_slots, expected_slot_bytes)
        assert mgr_explicit.vram_bank.dtype == torch.uint8
        assert mgr_explicit.ram_tier.dtype == torch.uint8
        assert mgr_explicit.staging.dtype == torch.uint8

        mgr_zero = ResidencyManager(
            cfg,
            offsets,
            reader,
            device="cpu",
            vram_cache_mb=0,
            ram_cache_mb=0,
            cache_policy="lru",
            prefetch=False,
        )
        assert mgr_zero.vram_slots == 0
        assert mgr_zero.ram_slots == 0
        assert mgr_zero.vram_bank.shape == (0, expected_slot_bytes)
        assert mgr_zero.ram_tier.shape == (0, expected_slot_bytes)
        assert mgr_zero.staging.shape[0] >= cfg.num_experts_per_tok
        assert mgr_zero.prefetch is False

        # 2. Auto-sizing from mocked free VRAM & MemAvailable minus reserves, capped at total model experts
        staging_bytes = mgr_explicit.staging_slots * expected_slot_bytes
        vram_budget = DEFAULT_VRAM_RESERVE_BYTES + staging_bytes + 5 * expected_slot_bytes + 123
        ram_bounce = (3 * mgr_explicit.staging_slots) * expected_slot_bytes
        ram_budget = DEFAULT_RAM_RESERVE_BYTES + ram_bounce + 7 * expected_slot_bytes + 99
        mgr_budget = ResidencyManager(
            cfg,
            offsets,
            reader,
            device="cpu",
            vram_budget_bytes=vram_budget,
            ram_budget_bytes=ram_budget,
        )
        assert mgr_budget.vram_slots == 5
        assert mgr_budget.ram_slots == 7

        # Below reserve clamps safely to 0 without raising
        mgr_below = ResidencyManager(
            cfg,
            offsets,
            reader,
            device="cpu",
            vram_budget_bytes=DEFAULT_VRAM_RESERVE_BYTES - 1024,
            ram_budget_bytes=DEFAULT_RAM_RESERVE_BYTES - 1024,
        )
        assert mgr_below.vram_slots == 0
        assert mgr_below.ram_slots == 0

        # Huge available memory is capped at total_model_experts (4 * 4 = 16)
        mgr_capped = ResidencyManager(
            cfg,
            offsets,
            reader,
            device="cpu",
            vram_budget_bytes=64 * 1024**3,
            ram_budget_bytes=64 * 1024**3,
        )
        assert mgr_capped.vram_slots == 16
        assert mgr_capped.ram_slots == 16

        # Invalid configuration fails fast
        with pytest.raises(ValueError, match="cache_policy"):
            ResidencyManager(cfg, offsets, reader, cache_policy="fifo")
        with pytest.raises(ValueError, match="vram_cache_mb"):
            ResidencyManager(cfg, offsets, reader, vram_cache_mb=-1.0)
        with pytest.raises(ValueError, match="ram_cache_mb"):
            ResidencyManager(cfg, offsets, reader, ram_cache_mb=-0.5)

        if torch.cuda.is_available():
            # Live mem_get_info & /proc/meminfo path + pinned RAM tier on CUDA
            fake_free = DEFAULT_VRAM_RESERVE_BYTES + staging_bytes + 6 * expected_slot_bytes
            monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (fake_free, 4096 * 1024**2))
            mgr_cuda = ResidencyManager(cfg, offsets, reader, device="cuda")
            assert mgr_cuda.vram_bank.is_cuda
            assert mgr_cuda.staging.is_cuda
            assert mgr_cuda.ram_tier.device.type == "cpu"
            assert mgr_cuda.ram_tier.is_pinned()
            assert mgr_cuda.vram_slots == 6
            assert 0 <= mgr_cuda.ram_slots <= 16


def _build_expert_file(
    path: Path, cfg: Qwen4Config, *, seed: int = 123
) -> tuple[dict[tuple[int, int], ExpertOffset], dict[int, list[tuple[QuantTensor, QuantTensor, QuantTensor]]]]:
    rng = np.random.default_rng(seed)
    offsets: dict[tuple[int, int], ExpertOffset] = {}
    ref_experts: dict[int, list[tuple[QuantTensor, QuantTensor, QuantTensor]]] = {}
    buf = bytearray(b"\xab" * 32)  # deliberately non-4K aligned start
    for layer_idx in range(cfg.num_hidden_layers):
        layer_list: list[tuple[QuantTensor, QuantTensor, QuantTensor]] = []
        down_qt = QuantType.Q4_1 if layer_idx == 0 else QuantType.Q4_0
        down_ggml = gguf.GGMLQuantizationType.Q4_1 if down_qt == QuantType.Q4_1 else gguf.GGMLQuantizationType.Q4_0
        for eid in range(cfg.num_experts):
            gate_np = gguf.quants.quantize(
                (rng.standard_normal((cfg.moe_intermediate_size, cfg.hidden_size)) * 0.03).astype(np.float32),
                gguf.GGMLQuantizationType.Q4_0,
            )
            up_np = gguf.quants.quantize(
                (rng.standard_normal((cfg.moe_intermediate_size, cfg.hidden_size)) * 0.03).astype(np.float32),
                gguf.GGMLQuantizationType.Q4_0,
            )
            down_np = gguf.quants.quantize(
                (rng.standard_normal((cfg.hidden_size, cfg.moe_intermediate_size)) * 0.03).astype(np.float32),
                down_ggml,
            )
            g_off = len(buf)
            buf.extend(gate_np.tobytes())
            u_off = len(buf)
            buf.extend(up_np.tobytes())
            d_off = len(buf)
            buf.extend(down_np.tobytes())
            offsets[(layer_idx, eid)] = ExpertOffset(
                gate_offset=g_off,
                gate_bytes=gate_np.nbytes,
                up_offset=u_off,
                up_bytes=up_np.nbytes,
                down_offset=d_off,
                down_bytes=down_np.nbytes,
                down_quant_type=down_qt,
            )
            layer_list.append(
                (
                    QuantTensor.from_raw(gate_np, QuantType.Q4_0, cfg.moe_intermediate_size, cfg.hidden_size),
                    QuantTensor.from_raw(up_np, QuantType.Q4_0, cfg.moe_intermediate_size, cfg.hidden_size),
                    QuantTensor.from_raw(down_np, down_qt, cfg.hidden_size, cfg.moe_intermediate_size),
                )
            )
        ref_experts[layer_idx] = layer_list
    path.write_bytes(bytes(buf))
    return offsets, ref_experts


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
def test_lfu_staging_bypass_vs_lru_eviction_and_zero_slot_fallbacks(tmp_path: Path, device: str) -> None:
    from qwen4_ssd.residency import ResidencyManager

    cfg = _make_tiny_residency_config(num_layers=2, num_experts=6, top_k=2)
    exp_path = tmp_path / "experts.bin"
    offsets, ref_experts = _build_expert_file(exp_path, cfg, seed=31415)

    gen = torch.Generator(device="cpu").manual_seed(99)
    x = (torch.randn((1, cfg.hidden_size), generator=gen, dtype=torch.float32) * 0.5).to(
        device=device, dtype=torch.bfloat16
    )
    weights = torch.tensor([[0.65, 0.35]], device=device, dtype=torch.float32)
    ref_l0 = [(g.to(device), u.to(device), d.to(device)) for g, u, d in ref_experts[0]]
    ref_l1 = [(g.to(device), u.to(device), d.to(device)) for g, u, d in ref_experts[1]]

    slot_bytes = _slot_bytes(cfg)
    two_slots_mb = (2 * slot_bytes + 1) / (1024 * 1024)

    with open_block_reader(exp_path) as reader:
        # 1. LFU-with-decay: cold 1-shot misses use staging without evicting hot VRAM residents
        mgr_lfu = ResidencyManager(
            cfg,
            offsets,
            reader,
            device=device,
            vram_cache_mb=two_slots_mb,
            ram_cache_mb=two_slots_mb,
            cache_policy="lfu",
            prefetch=False,
        )
        assert mgr_lfu.vram_slots == 2 and mgr_lfu.ram_slots == 2

        hot_ids = torch.tensor([[0, 1]], device=device, dtype=torch.long)
        for _ in range(2):
            out = execute_decode(mgr_lfu, 0, x, hot_ids, weights, QuantType.Q4_1)
            exp = ref_moe(x, ref_l0, hot_ids, weights).to(x.dtype)
            torch.testing.assert_close(out, exp, rtol=0, atol=1e-2)
        assert (mgr_lfu.vram_hits, mgr_lfu.ram_hits, mgr_lfu.nvme_misses) == (2, 0, 2)

        # Cold 1-shot misses (2, 3) bypass VRAM eviction via Staging and land in RAM tier
        cold_ids = torch.tensor([[2, 3]], device=device, dtype=torch.long)
        out_cold = execute_decode(mgr_lfu, 0, x, cold_ids, weights, QuantType.Q4_1)
        torch.testing.assert_close(out_cold, ref_moe(x, ref_l0, cold_ids, weights).to(x.dtype), rtol=0, atol=1e-2)
        assert (mgr_lfu.vram_hits, mgr_lfu.ram_hits, mgr_lfu.nvme_misses) == (2, 0, 4)

        # Hot experts (0, 1) are STILL VRAM hits!
        execute_decode(mgr_lfu, 0, x, hot_ids, weights, QuantType.Q4_1)
        assert (mgr_lfu.vram_hits, mgr_lfu.ram_hits, mgr_lfu.nvme_misses) == (4, 0, 4)

        # Cold experts (2, 3) are in RAM tier (next access hits RAM, still below hot freq=3 so no VRAM eviction)
        execute_decode(mgr_lfu, 0, x, cold_ids, weights, QuantType.Q4_1)
        assert (mgr_lfu.vram_hits, mgr_lfu.ram_hits, mgr_lfu.nvme_misses) == (4, 2, 4)
        execute_decode(mgr_lfu, 0, x, hot_ids, weights, QuantType.Q4_1)
        assert (mgr_lfu.vram_hits, mgr_lfu.ram_hits, mgr_lfu.nvme_misses) == (6, 2, 4)  # hot freq=4, cold freq=2

        # Access (2, 3) 4 more times: on 3rd access freq=5 > 4 promotes both to VRAM
        # (demoting (0, 1) to RAM tier), and the 4th access hits VRAM directly.
        for _ in range(4):
            execute_decode(mgr_lfu, 0, x, cold_ids, weights, QuantType.Q4_1)
        assert mgr_lfu.vram_hits == 8
        prev_ram = mgr_lfu.ram_hits
        execute_decode(mgr_lfu, 0, x, hot_ids, weights, QuantType.Q4_1)
        assert mgr_lfu.ram_hits == prev_ram + 2

        # 2. LRU: cold 1-shot miss immediately evicts LRU VRAM resident to RAM tier
        mgr_lru = ResidencyManager(
            cfg,
            offsets,
            reader,
            device=device,
            vram_cache_mb=two_slots_mb,
            ram_cache_mb=two_slots_mb,
            cache_policy="lru",
            prefetch=False,
        )
        execute_decode(mgr_lru, 0, x, hot_ids, weights, QuantType.Q4_1)
        execute_decode(mgr_lru, 0, x, hot_ids, weights, QuantType.Q4_1)
        assert (mgr_lru.vram_hits, mgr_lru.ram_hits, mgr_lru.nvme_misses) == (2, 0, 2)

        # Single access to (1, 0) mixing Q4_0 layer and (0, 2) Q4_1 layer evicts LRU VRAM slot (0, 0) -> RAM
        one_miss = torch.tensor([[2, 1]], device=device, dtype=torch.long)
        out_mix = execute_decode(mgr_lru, 0, x, one_miss, weights, QuantType.Q4_1)
        torch.testing.assert_close(out_mix, ref_moe(x, ref_l0, one_miss, weights).to(x.dtype), rtol=0, atol=1e-2)
        assert (mgr_lru.vram_hits, mgr_lru.ram_hits, mgr_lru.nvme_misses) == (3, 0, 3)

        # Accessing (0, 0) now hits RAM (was evicted by LRU), while (0, 2) hits VRAM!
        check_evicted = torch.tensor([[0, 2]], device=device, dtype=torch.long)
        execute_decode(mgr_lru, 0, x, check_evicted, weights, QuantType.Q4_1)
        assert mgr_lru.ram_hits == 1
        assert mgr_lru.vram_hits == 4

        # Cross-layer Q4_0 execution in the same global pool
        l1_ids = torch.tensor([[0, 5]], device=device, dtype=torch.long)
        out_l1 = execute_decode(mgr_lru, 1, x, l1_ids, weights, QuantType.Q4_0)
        torch.testing.assert_close(out_l1, ref_moe(x, ref_l1, l1_ids, weights).to(x.dtype), rtol=0, atol=1e-2)

        # 3. LFU periodic decay ages out stale hot entries
        mgr_decay = ResidencyManager(
            cfg,
            offsets,
            reader,
            device=device,
            vram_cache_mb=two_slots_mb,
            ram_cache_mb=0,
            cache_policy="lfu",
            prefetch=False,
            lfu_decay_interval=4,
        )
        execute_decode(mgr_decay, 0, x, hot_ids, weights, QuantType.Q4_1)
        execute_decode(mgr_decay, 0, x, hot_ids, weights, QuantType.Q4_1)
        for _ in range(4):
            execute_decode(mgr_decay, 0, x, cold_ids, weights, QuantType.Q4_1)
        before_hits = mgr_decay.vram_hits
        execute_decode(mgr_decay, 0, x, cold_ids, weights, QuantType.Q4_1)
        assert mgr_decay.vram_hits == before_hits + 2

        # 4. Zero-slot fallbacks (vram=0 / ram=0 / both=0)
        for v_mb, r_mb in ((0.0, two_slots_mb), (two_slots_mb, 0.0), (0.0, 0.0)):
            mgr_z = ResidencyManager(
                cfg,
                offsets,
                reader,
                device=device,
                vram_cache_mb=v_mb,
                ram_cache_mb=r_mb,
                prefetch=False,
            )
            for _ in range(2):
                o0 = execute_decode(mgr_z, 0, x, hot_ids, weights, QuantType.Q4_1)
                o1 = execute_decode(mgr_z, 1, x, l1_ids, weights, QuantType.Q4_0)
                torch.testing.assert_close(o0, ref_moe(x, ref_l0, hot_ids, weights).to(x.dtype), rtol=0, atol=1e-2)
                torch.testing.assert_close(o1, ref_moe(x, ref_l1, l1_ids, weights).to(x.dtype), rtol=0, atol=1e-2)


def _build_tiny_tier3_gguf(
    path: Path, *, seed: int = 2029, num_experts: int = 6, top_k: int = 2, moe_intermediate_size: int = 256
) -> Qwen4Config:
    cfg = _make_tiny_residency_config(
        num_layers=4, num_experts=num_experts, top_k=top_k, moe_intermediate_size=moe_intermediate_size
    )
    cfg.ple_layer_ids = (2,)
    cfg.ple_embed_dim = 512
    cfg.ple_conv_kernel_size = 4
    cfg.ngram_size = 3
    cfg.heads_per_ngram = 8
    cfg.ngram_vocab_size_base = 64
    cfg.make_ngram_vocab_size_divisible_by = 16
    cfg.eos_token_id = 2
    cfg.__post_init__()

    from qwen4_ssd.model import PLETable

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
    assert cfg.eos_token_id is not None and cfg.ple_embed_dim is not None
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
    writer.add_key_value(
        "qwen4exp.ple.layer_multipliers",
        list(ple_meta.layer_multipliers),
        gguf.GGUFValueType.ARRAY,
        sub_type=gguf.GGUFValueType.UINT64,
    )
    writer.add_key_value(
        "qwen4exp.ple.head_vocab_sizes",
        list(ple_meta.head_vocab_sizes),
        gguf.GGUFValueType.ARRAY,
        sub_type=gguf.GGUFValueType.UINT64,
    )
    writer.add_key_value(
        "qwen4exp.ple.head_offsets",
        list(ple_meta.head_offsets),
        gguf.GGUFValueType.ARRAY,
        sub_type=gguf.GGUFValueType.UINT64,
    )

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


@pytest.mark.parametrize("device", ["cpu"] + (["cuda"] if torch.cuda.is_available() else []))
@pytest.mark.parametrize("cache_policy", ["lfu", "lru"])
@pytest.mark.parametrize(
    "cache_caps_mb", [(0.08, 0.08), (0.0, 0.08), (1.0, 1.0)], ids=["tiny_evict", "zero_vram", "full"]
)
def test_engine_residency_stats_reset_and_tier3_parity_no_prefetch(
    tmp_path: Path,
    device: str,
    cache_policy: str,
    cache_caps_mb: tuple[float, float],
) -> None:
    from qwen4_ssd import Engine, load_gguf

    gguf_path = tmp_path / f"tier3_{device}_{cache_policy}.gguf"
    cfg = _build_tiny_tier3_gguf(gguf_path, seed=5150, num_experts=6, top_k=2)

    prompt = [5, 17, 2, 29, 41, 7]
    decode_steps = 6
    vram_mb, ram_mb = cache_caps_mb

    with (
        eager(load_gguf(gguf_path, device=device, dtype=torch.bfloat16, max_seq_len=64, verify=False)) as ref_model,
        Engine(ref_model, max_seq_len=64, kv_dtype=torch.bfloat16, residency=False) as ref_engine,
        load_gguf(gguf_path, device=device, dtype=torch.bfloat16, max_seq_len=64, verify=False) as fast_model,
        Engine(
            fast_model,
            max_seq_len=64,
            kv_dtype=torch.bfloat16,
            residency=True,
            vram_cache_mb=vram_mb,
            ram_cache_mb=ram_mb,
            cache_policy=cache_policy,
            prefetch=False,
        ) as fast_engine,
    ):
        ref_pre = ref_engine.prefill(prompt)
        fast_pre = fast_engine.prefill(prompt)
        prefill_lookups = fast_engine.stats().total_expert_lookups
        assert prefill_lookups > 0

        ref_logits_list = [ref_pre]
        fast_logits_list = [fast_pre]
        tok_ref = int(ref_pre[-1].argmax().item())
        tok_fast = int(fast_pre[-1].argmax().item())
        assert tok_fast == tok_ref

        for _ in range(decode_steps):
            r_out = ref_engine.decode_step(tok_ref)
            f_out = fast_engine.decode_step(tok_fast)
            ref_logits_list.append(r_out.unsqueeze(0))
            fast_logits_list.append(f_out.unsqueeze(0))
            tok_ref = int(r_out.argmax().item())
            tok_fast = int(f_out.argmax().item())
            assert tok_fast == tok_ref

        all_ref = torch.cat(ref_logits_list, dim=0)
        all_fast = torch.cat(fast_logits_list, dim=0)
        assert float((all_fast.float() - all_ref.float()).abs().max().item()) <= 1e-2

        st = fast_engine.stats()
        expected_decode_lookups = decode_steps * cfg.num_hidden_layers * cfg.num_experts_per_tok
        assert st.total_expert_lookups - prefill_lookups == expected_decode_lookups
        assert st.vram_hit_rate + st.ram_hit_rate + st.nvme_miss_rate == pytest.approx(1.0)
        assert st.prefetch_issued == 0
        assert st.prefetch_hits == 0
        assert st.prefetch_hit_rate == 0.0
        assert st.nvme_bytes_read > 0
        assert st.nvme_read_seconds > 0.0
        assert st.peak_rss_bytes > 0
        if device == "cuda":
            assert st.peak_vram_bytes > 0

        # Reset clears telemetry and restores exact sequence replay while preserving Tier 3 parity
        fast_engine.reset()
        ref_engine.reset()
        st_reset = fast_engine.stats()
        assert st_reset.vram_hits == 0
        assert st_reset.ram_hits == 0
        assert st_reset.nvme_misses == 0
        assert st_reset.prefetch_issued == 0
        assert st_reset.prefetch_hits == 0
        assert st_reset.prefetch_hit_rate == 0.0
        assert st_reset.nvme_bytes_read == 0
        assert st_reset.nvme_read_seconds == 0.0

        fast_pre_2 = fast_engine.prefill(prompt)
        ref_pre_2 = ref_engine.prefill(prompt)
        assert int(fast_pre_2[-1].argmax().item()) == int(ref_pre_2[-1].argmax().item())
        assert float((fast_pre_2.float() - ref_pre_2.float()).abs().max().item()) <= 1e-2
        tok_r = int(ref_pre_2[-1].argmax().item())
        tok_f = int(fast_pre_2[-1].argmax().item())
        for _ in range(decode_steps):
            r_out = ref_engine.decode_step(tok_r)
            f_out = fast_engine.decode_step(tok_f)
            assert int(f_out.argmax().item()) == int(r_out.argmax().item())
            assert float((f_out.float() - r_out.float()).abs().max().item()) <= 1e-2
            tok_r = int(r_out.argmax().item())
            tok_f = int(f_out.argmax().item())


# Lookahead predictions come out of the decode graphs, so only CUDA decodes with prefetch.
@pytest.mark.skipif(not torch.cuda.is_available(), reason="decoding replays CUDA graphs")
@pytest.mark.parametrize("device", ["cuda"])
@pytest.mark.parametrize("cache_policy", ["lfu", "lru"])
@pytest.mark.parametrize("cache_caps_mb", [(0.08, 0.08), (0.0, 0.08)], ids=["tiny_evict", "zero_vram"])
def test_lookahead_prefetch_tier3_parity_and_qd_cap(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    device: str,
    cache_policy: str,
    cache_caps_mb: tuple[float, float],
) -> None:
    from qwen4_ssd import Engine, load_gguf

    gguf_path = tmp_path / f"tier3_prefetch_{device}_{cache_policy}.gguf"
    cfg = _build_tiny_tier3_gguf(gguf_path, seed=8282, num_experts=10, top_k=4)

    prompt = [5, 17, 2, 29, 41, 7]
    decode_steps = 5
    vram_mb, ram_mb = cache_caps_mb

    with (
        eager(load_gguf(gguf_path, device=device, dtype=torch.bfloat16, max_seq_len=64, verify=False)) as ref_model,
        Engine(ref_model, max_seq_len=64, kv_dtype=torch.bfloat16, residency=False) as ref_engine,
        load_gguf(gguf_path, device=device, dtype=torch.bfloat16, max_seq_len=64, verify=False) as fast_model,
        Engine(
            fast_model,
            max_seq_len=64,
            kv_dtype=torch.bfloat16,
            residency=True,
            vram_cache_mb=vram_mb,
            ram_cache_mb=ram_mb,
            cache_policy=cache_policy,
            prefetch=True,
        ) as fast_engine,
    ):
        reader = fast_model._block_readers[0]
        submit_sizes: list[int] = []
        orig_submit = reader.submit

        def spy_submit(reads: Sequence[tuple[int, int, int]]) -> int:
            submit_sizes.append(len(reads))
            return orig_submit(reads)

        monkeypatch.setattr(reader, "submit", spy_submit)

        ref_pre = ref_engine.prefill(prompt)
        fast_pre = fast_engine.prefill(prompt)
        prefill_lookups = fast_engine.stats().total_expert_lookups
        assert prefill_lookups > 0
        submit_sizes.clear()

        ref_logits_list = [ref_pre]
        fast_logits_list = [fast_pre]
        tok_ref = int(ref_pre[-1].argmax().item())
        tok_fast = int(fast_pre[-1].argmax().item())
        assert tok_fast == tok_ref

        for _ in range(decode_steps):
            r_out = ref_engine.decode_step(tok_ref)
            f_out = fast_engine.decode_step(tok_fast)
            ref_logits_list.append(r_out.unsqueeze(0))
            fast_logits_list.append(f_out.unsqueeze(0))
            tok_ref = int(r_out.argmax().item())
            tok_fast = int(f_out.argmax().item())
            assert tok_fast == tok_ref

        all_ref = torch.cat(ref_logits_list, dim=0)
        all_fast = torch.cat(fast_logits_list, dim=0)
        assert float((all_fast.float() - all_ref.float()).abs().max().item()) <= 1e-2

        # Experts are read zero-copy through submit: three matrices per expert, never more experts than landing slots.
        assert submit_sizes, "Expected expert reads to be submitted to the ring"
        assert all(n % 3 == 0 and 3 <= n <= 3 * fast_engine.residency.staging_slots for n in submit_sizes), submit_sizes

        st = fast_engine.stats()
        expected_decode_lookups = decode_steps * cfg.num_hidden_layers * cfg.num_experts_per_tok
        assert st.total_expert_lookups - prefill_lookups == expected_decode_lookups
        assert st.prefetch_issued > 0
        assert 0.0 <= st.prefetch_hit_rate <= 1.0
        assert st.prefetch_hit_rate == pytest.approx(st.prefetch_hits / st.prefetch_issued)

        fast_engine.reset()
        st_reset = fast_engine.stats()
        assert st_reset.prefetch_issued == 0
        assert st_reset.prefetch_hits == 0
        assert st_reset.prefetch_hit_rate == 0.0


def test_lookahead_prefetch_consumes_hits_without_duplicate_reads_and_drains_on_reset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qwen4_ssd.residency import ResidencyManager

    cfg = _make_tiny_residency_config(num_layers=2, num_experts=6, top_k=2)
    exp_path = tmp_path / "prefetch_unit.bin"
    offsets, ref_experts = _build_expert_file(exp_path, cfg, seed=7171)

    with open_block_reader(exp_path) as reader:
        mgr = ResidencyManager(
            cfg,
            offsets,
            reader,
            device="cpu",
            vram_cache_mb=0.0,
            ram_cache_mb=0.0,
            prefetch=True,
        )
        submit_sizes: list[int] = []
        orig_submit = reader.submit

        def spy_submit(reads: Sequence[tuple[int, int, int]]) -> int:
            submit_sizes.append(len(reads))
            return orig_submit(reads)

        monkeypatch.setattr(reader, "submit", spy_submit)

        # Schedule lookahead for layer 1 experts [2, 4]: one submission of three matrices per expert
        pred_ids = torch.tensor([2, 4], dtype=torch.long)
        mgr.schedule_prefetch(1, pred_ids)
        assert mgr.prefetch_issued == 2
        assert submit_sizes == [6]

        # Executing layer 1 for [2, 4] consumes prefetched slots with no further reads!
        x = torch.randn((1, cfg.hidden_size), dtype=torch.bfloat16)
        w = torch.tensor([[0.6, 0.4]], dtype=torch.float32)
        actual_ids = torch.tensor([[2, 4]], dtype=torch.long)
        out = execute_decode(mgr, 1, x, actual_ids, w, QuantType.Q4_0)
        assert submit_sizes == [6]
        assert mgr.prefetch_hits == 2
        assert mgr.nvme_misses == 2
        exp = ref_moe(x, ref_experts[1], actual_ids, w).to(x.dtype)
        torch.testing.assert_close(out, exp, rtol=0, atol=1e-2)

        # In-flight prefetch handle is cleanly drained on reset() and close()
        mgr.schedule_prefetch(1, pred_ids)
        mgr.reset()
        assert mgr.prefetch_issued == 0
        assert mgr.prefetch_hits == 0
        mgr.schedule_prefetch(1, pred_ids)
        mgr.close()


def test_nvme_reads_land_in_slots_in_the_disk_layout_at_the_layers_head_offset(tmp_path: Path) -> None:
    from qwen4_ssd import Engine, load_gguf

    gguf_path = tmp_path / "disk_layout.gguf"
    _build_tiny_tier3_gguf(gguf_path, seed=777, num_experts=6, top_k=2)
    raw = gguf_path.read_bytes()

    with (
        load_gguf(gguf_path, device="cpu", dtype=torch.bfloat16, max_seq_len=64, verify=False) as model,
        Engine(model, max_seq_len=64, kv_dtype=torch.bfloat16, residency=True, prefetch=False) as engine,
    ):
        mgr = engine.residency
        assert mgr is not None
        heads = {layer: model.expert_head_offsets[layer] for layer in model.expert_head_offsets}
        assert mgr.head_offsets == heads
        assert len(set(heads.values())) > 1 and any(heads.values()), "the Tiny GGUF must exercise head offsets"

        for layer, head in heads.items():
            keys = [(layer, 0), (layer, 5)]
            slots = mgr._read_experts(keys)
            for key in keys:
                loc = model.expert_offsets[key]
                gate, up, down = mgr.layout.matrices(slots[key], head, loc.down_quant_type)
                assert bytes(gate.numpy()) == raw[loc.gate_offset : loc.gate_offset + loc.gate_bytes]
                assert bytes(up.numpy()) == raw[loc.up_offset : loc.up_offset + loc.up_bytes]
                assert bytes(down.numpy()) == raw[loc.down_offset : loc.down_offset + loc.down_bytes]


def test_meminfo_q4_0_layout_load_gguf_residency_flag_and_warm_reset(tmp_path: Path) -> None:
    from qwen4_ssd import Engine, load_gguf
    from qwen4_ssd.residency import ResidencyManager, available_host_ram_bytes

    fake_meminfo = tmp_path / "meminfo"
    fake_meminfo.write_text("MemTotal:        6000000 kB\nMemFree:          100000 kB\nMemAvailable:    2500000 kB\n")
    assert available_host_ram_bytes(fake_meminfo) == 2500000 * 1024
    assert available_host_ram_bytes("/proc/meminfo") > 0

    # Q4_0-only offsets yield Q4_0 ExpertSlotLayout (smaller than Q4_1)
    cfg = _make_tiny_residency_config(num_layers=2, num_experts=4, top_k=2)
    q4_offsets, q4_bytes = _make_dummy_offsets(cfg, mixed_q4_1=False)
    exp_path = tmp_path / "q4_only.bin"
    exp_path.write_bytes(b"\x00" * (q4_bytes + 4096))
    with open_block_reader(exp_path) as reader:
        mgr_q4 = ResidencyManager(cfg, q4_offsets, reader, device="cpu", vram_cache_mb=0, ram_cache_mb=0)
        assert mgr_q4.layout.down_max_quant_type == QuantType.Q4_0

    # load_gguf(..., residency=False) + Engine(..., vram_budget_bytes=...) + warm reset keeps cache warm
    gguf_path = tmp_path / "warm_reset.gguf"
    _build_tiny_tier3_gguf(gguf_path, seed=6161, num_experts=4, top_k=2)

    with load_gguf(
        gguf_path, device="cpu", dtype=torch.bfloat16, max_seq_len=32, residency=False, verify=False
    ) as m_off:
        with Engine(m_off, max_seq_len=32, kv_dtype=torch.bfloat16) as e_off:
            assert e_off.residency is None

    with load_gguf(gguf_path, device="cpu", dtype=torch.bfloat16, max_seq_len=32, verify=False) as m_on:
        with Engine(
            m_on,
            max_seq_len=32,
            kv_dtype=torch.bfloat16,
            vram_budget_bytes=1024 * 1024 * 1024,
            ram_cache_mb=1.0,
            prefetch=True,
        ) as e_on:
            assert e_on.residency is not None and e_on.residency.vram_slots == 16
            for tok in [1, 3, 5, 7]:
                e_on.decode_step(tok)
            cold_nvme_misses = e_on.stats().nvme_misses
            assert cold_nvme_misses > 0

            # Warm replay after reset() preserves VRAM bank contents and boosts VRAM hits while resetting stats
            e_on.reset()
            assert e_on.stats().vram_hits == 0 and e_on.stats().nvme_misses == 0
            for tok in [1, 3, 5, 7]:
                e_on.decode_step(tok)
            st_warm = e_on.stats()
            assert st_warm.vram_hits > 0
            assert st_warm.nvme_misses < cold_nvme_misses


def test_auto_ram_tier_caps_at_25_percent_of_memtotal_and_allows_explicit_override(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qwen4_ssd.residency as residency_mod
    from qwen4_ssd.residency import DEFAULT_RAM_RESERVE_BYTES, ResidencyManager, total_host_ram_bytes

    fake_meminfo = tmp_path / "meminfo_cap"
    fake_meminfo.write_text("MemTotal:        6000000 kB\nMemFree:         5000000 kB\nMemAvailable:    5000000 kB\n")
    assert total_host_ram_bytes(fake_meminfo) == 6000000 * 1024

    cfg = _make_tiny_residency_config(num_layers=2, num_experts=16, top_k=2)
    offsets, total_bytes = _make_dummy_offsets(cfg)
    exp_path = tmp_path / "ram_cap.bin"
    exp_path.write_bytes(b"\x00" * (total_bytes + 4096))

    with open_block_reader(exp_path) as reader:
        probe = ResidencyManager(cfg, offsets, reader, device="cpu", vram_cache_mb=0, ram_cache_mb=0)
        slot_bytes = probe.layout.slot_bytes
        # Give MemAvailable plenty of headroom above reserve + bounce, while setting MemTotal so 25% == 3 slots.
        mem_total_for_3_slots = 4 * (3 * slot_bytes + 123)
        bounce_bytes = 3 * probe.staging_slots * slot_bytes
        mem_avail_huge = DEFAULT_RAM_RESERVE_BYTES + bounce_bytes + 12 * slot_bytes
        monkeypatch.setattr(residency_mod, "available_host_ram_bytes", lambda *a, **kw: mem_avail_huge)
        monkeypatch.setattr(residency_mod, "total_host_ram_bytes", lambda *a, **kw: mem_total_for_3_slots)

        mgr_auto = ResidencyManager(cfg, offsets, reader, device="cpu", vram_cache_mb=0)
        assert mgr_auto.ram_slots == 3

        # Explicit ram_cache_mb override ignores the 25% auto-sizing cap.
        explicit_mb = (8 * slot_bytes) / (1024.0 * 1024.0) + 0.001
        mgr_explicit = ResidencyManager(cfg, offsets, reader, device="cpu", vram_cache_mb=0, ram_cache_mb=explicit_mb)
        assert mgr_explicit.ram_slots == 8


def test_moe_sum_independent_of_cache_hit_and_chunk_order(tmp_path: Path) -> None:
    from qwen4_ssd.residency import ResidencyManager

    cfg = _make_tiny_residency_config(num_layers=2, num_experts=8, top_k=4)
    exp_path = tmp_path / "order_invariance.bin"
    offsets, _ref_experts = _build_expert_file(exp_path, cfg, seed=9091)
    probe_offsets_slot = offsets[(0, 0)]
    slot_bytes = probe_offsets_slot.gate_bytes + probe_offsets_slot.up_bytes + probe_offsets_slot.down_bytes
    two_slots_mb = (2.1 * slot_bytes) / (1024.0 * 1024.0)
    many_slots_mb = (16.0 * slot_bytes) / (1024.0 * 1024.0)

    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    for dev in devices:
        gen = torch.Generator(device="cpu").manual_seed(2026)
        x_dec = torch.randn((1, cfg.hidden_size), generator=gen, dtype=torch.float32).to(dev)
        dec_ids = torch.tensor([[0, 1, 2, 3]], dtype=torch.long, device=dev)
        dec_w = torch.tensor([[0.13, 0.41, 0.19, 0.27]], dtype=torch.float32, device=dev)

        x_pre = torch.randn((6, cfg.hidden_size), generator=gen, dtype=torch.float32).to(dev)
        pre_ids = torch.tensor(
            [
                [0, 1, 2, 3],
                [4, 5, 6, 7],
                [7, 3, 1, 5],
                [2, 6, 0, 4],
                [5, 2, 7, 0],
                [3, 4, 6, 1],
            ],
            dtype=torch.long,
            device=dev,
        )
        pre_w = torch.softmax(torch.randn((6, 4), generator=gen, dtype=torch.float32), dim=-1).to(dev)

        with open_block_reader(exp_path) as reader:
            # 1. Decode hit/miss partition invariance (all-miss vs hits={0,2} vs hits={1,3} vs reversed all-hit)
            mgr_cold = ResidencyManager(
                cfg, offsets, reader, device=dev, vram_cache_mb=0.0, ram_cache_mb=0.0, prefetch=False
            )
            out_cold = execute_decode(mgr_cold, 0, x_dec, dec_ids, dec_w, QuantType.Q4_1)

            mgr_02 = ResidencyManager(
                cfg, offsets, reader, device=dev, vram_cache_mb=two_slots_mb, ram_cache_mb=0.0, prefetch=False
            )
            execute_decode(
                mgr_02,
                0,
                x_dec,
                torch.tensor([[0, 2]], dtype=torch.long, device=dev),
                torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=dev),
                QuantType.Q4_1,
            )
            out_02 = execute_decode(mgr_02, 0, x_dec, dec_ids, dec_w, QuantType.Q4_1)

            mgr_13 = ResidencyManager(
                cfg, offsets, reader, device=dev, vram_cache_mb=two_slots_mb, ram_cache_mb=0.0, prefetch=False
            )
            execute_decode(
                mgr_13,
                0,
                x_dec,
                torch.tensor([[3, 1]], dtype=torch.long, device=dev),
                torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=dev),
                QuantType.Q4_1,
            )
            out_13 = execute_decode(mgr_13, 0, x_dec, dec_ids, dec_w, QuantType.Q4_1)

            mgr_all = ResidencyManager(
                cfg, offsets, reader, device=dev, vram_cache_mb=many_slots_mb, ram_cache_mb=0.0, prefetch=False
            )
            execute_decode(
                mgr_all,
                0,
                x_dec,
                torch.tensor([[3, 2, 1, 0]], dtype=torch.long, device=dev),
                dec_w,
                QuantType.Q4_1,
            )
            out_all = execute_decode(mgr_all, 0, x_dec, dec_ids, dec_w, QuantType.Q4_1)

            assert out_cold.dtype == torch.float32
            assert float((out_cold - out_02).abs().max().item()) <= 1e-6
            assert float((out_cold - out_13).abs().max().item()) <= 1e-6
            assert float((out_cold - out_all).abs().max().item()) <= 1e-6

            # 2. Prefill conveyor batch order invariance (all-VRAM vs 2-slot partial-VRAM+NVMe vs all-NVMe)
            pre_cold = mgr_cold.execute_prefill(1, x_pre, pre_ids, pre_w, QuantType.Q4_0)

            mgr_split = ResidencyManager(
                cfg, offsets, reader, device=dev, vram_cache_mb=two_slots_mb, ram_cache_mb=0.0, prefetch=False
            )
            execute_decode(
                mgr_split,
                1,
                x_dec,
                torch.tensor([[2, 5]], dtype=torch.long, device=dev),
                torch.tensor([[0.5, 0.5]], dtype=torch.float32, device=dev),
                QuantType.Q4_0,
            )
            pre_split = mgr_split.execute_prefill(1, x_pre, pre_ids, pre_w, QuantType.Q4_0)

            mgr_warm = ResidencyManager(
                cfg, offsets, reader, device=dev, vram_cache_mb=many_slots_mb, ram_cache_mb=0.0, prefetch=False
            )
            mgr_warm.execute_prefill(1, x_pre, pre_ids, pre_w, QuantType.Q4_0)
            pre_warm = mgr_warm.execute_prefill(1, x_pre, pre_ids, pre_w, QuantType.Q4_0)

            assert float((pre_cold - pre_split).abs().max().item()) <= 1e-6
            assert float((pre_cold - pre_warm).abs().max().item()) <= 1e-6
            for mgr_i in (mgr_cold, mgr_02, mgr_13, mgr_all, mgr_split, mgr_warm):
                mgr_i.close()


def test_lfu_ram_hit_stays_evictable_when_an_earlier_route_needs_a_ram_slot(tmp_path: Path) -> None:
    from qwen4_ssd.residency import ResidencyManager

    cfg = _make_tiny_residency_config(num_layers=2, num_experts=6, top_k=2)
    exp_path = tmp_path / "ram_heap.bin"
    offsets, ref_experts = _build_expert_file(exp_path, cfg, seed=4242)
    slot_bytes = _slot_bytes(cfg)
    one_slot_mb = (slot_bytes + 1) / (1024 * 1024)
    x = torch.randn((1, cfg.hidden_size), generator=torch.Generator().manual_seed(1)) * 0.5

    with open_block_reader(exp_path) as reader:
        mgr = ResidencyManager(
            cfg, offsets, reader, device="cpu", vram_cache_mb=one_slot_mb, ram_cache_mb=one_slot_mb, prefetch=False
        )
        for _ in range(5):  # expert 0 becomes the hot VRAM resident
            execute_decode(mgr, 0, x, torch.tensor([[0]]), torch.ones((1, 1)), QuantType.Q4_1)
        execute_decode(mgr, 0, x, torch.tensor([[1]]), torch.ones((1, 1)), QuantType.Q4_1)

        # NVMe miss 2 is routed before RAM hit 1 and asks for the only RAM slot.
        ids, weights = torch.tensor([[2, 1]]), torch.tensor([[0.6, 0.4]])
        out = execute_decode(mgr, 0, x, ids, weights, QuantType.Q4_1)
        torch.testing.assert_close(out, ref_moe(x, ref_experts[0], ids, weights).to(x.dtype), rtol=0, atol=1e-2)
        assert mgr.ram_hits == 1


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs asynchronous host-to-GPU copies")
@pytest.mark.parametrize("use_oracle", [False, True])
def test_decode_does_not_overwrite_a_ram_slot_while_the_gpu_is_still_copying_it(
    tmp_path: Path, use_oracle: bool
) -> None:
    from qwen4_ssd.residency import ResidencyManager

    cfg = _make_tiny_residency_config(num_layers=2, num_experts=6, top_k=2)
    exp_path = tmp_path / "ram_race.bin"
    offsets, ref_experts = _build_expert_file(exp_path, cfg, seed=5151)
    slot_bytes = _slot_bytes(cfg)
    one_slot_mb = (slot_bytes + 1) / (1024 * 1024)
    x = (torch.randn((1, cfg.hidden_size), generator=torch.Generator().manual_seed(2)) * 0.5).cuda()
    ref_l0 = [(g.to("cuda"), u.to("cuda"), d.to("cuda")) for g, u, d in ref_experts[0]]

    with open_block_reader(exp_path) as reader:
        # No VRAM bank and one LRU RAM slot: routing [1, 2] reads expert 1 from the slot that expert 2 then takes.
        mgr = ResidencyManager(
            cfg,
            offsets,
            reader,
            device="cuda",
            vram_cache_mb=0.0,
            ram_cache_mb=one_slot_mb,
            cache_policy="lru",
            prefetch=False,
        )
        if use_oracle:
            eager(mgr)
        one = torch.ones((1, 1), device="cuda")
        execute_decode(mgr, 0, x, torch.tensor([[1]], device="cuda"), one, QuantType.Q4_1)
        ids = torch.tensor([[1, 2]])
        weights = torch.tensor([[0.6, 0.4]])
        torch.cuda.synchronize()
        torch.cuda._sleep(500_000_000)  # hold the GPU so the host runs far ahead of the copy
        out = execute_decode(mgr, 0, x, ids, weights, QuantType.Q4_1)
        expected = ref_moe(x, ref_l0, ids.cuda(), weights.cuda()).to(x.dtype)
        torch.testing.assert_close(out, expected, rtol=0, atol=1e-2)
        mgr.close()


@pytest.mark.parametrize(
    ("host_gib", "cgroup_max", "expected_budget_bytes"),
    [
        (64, None, 6 * 1024**3 // 4),  # a big host still sizes the RAM tier for the 6 GiB envelope
        (64, 3 * 1024**3, 3 * 1024**3 // 4),  # a tighter cgroup limit wins
        (4, None, 4 * 1024**3 // 4),  # a small host uses its own size
    ],
)
def test_default_ram_tier_is_sized_inside_the_memory_envelope_and_cgroup_limit(
    host_gib: int, cgroup_max: int | None, expected_budget_bytes: int
) -> None:
    from qwen4_ssd.residency import default_ram_tier_budget_bytes

    budget = default_ram_tier_budget_bytes(
        available_bytes=host_gib * 1024**3,
        total_bytes=host_gib * 1024**3,
        cgroup_max_bytes=cgroup_max,
        overhead_bytes=0,
    )
    assert budget == expected_budget_bytes


def test_default_ram_tier_leaves_the_reserve_free() -> None:
    from qwen4_ssd.residency import default_ram_tier_budget_bytes

    gib = 1024**3
    args = {"total_bytes": 8 * gib, "cgroup_max_bytes": None, "overhead_bytes": 2 * gib}
    assert default_ram_tier_budget_bytes(available_bytes=gib, **args) == 0
    assert default_ram_tier_budget_bytes(available_bytes=5 * gib // 2, **args) == gib // 2


def _rss_mib() -> float:
    with open("/proc/self/status") as status:
        return next(int(line.split()[1]) for line in status if line.startswith("VmRSS:")) / 1024


@pytest.mark.skipif(not torch.cuda.is_available(), reason="pinned host memory needs CUDA")
def test_engine_ram_tier_pins_the_requested_size_not_the_next_power_of_two(tmp_path: Path) -> None:
    from qwen4_ssd import Engine, load_gguf

    gguf_path = tmp_path / "pinned_exact.gguf"
    # ~0.43 MiB per expert slot and 48 slots, so a 19 MiB RAM tier is far from a power of two (32 MiB).
    _build_tiny_tier3_gguf(gguf_path, num_experts=12, top_k=2, moe_intermediate_size=1024)
    requested_mib = 19.0

    def engine_rss_growth_mib(ram_cache_mb: float) -> float:
        with load_gguf(gguf_path, device="cuda", dtype=torch.bfloat16, max_seq_len=64, verify=False) as model:
            gc.collect()  # engines left over from earlier tests would otherwise be freed inside the window
            before = _rss_mib()
            with Engine(
                model,
                max_seq_len=64,
                kv_dtype=torch.bfloat16,
                residency=True,
                vram_cache_mb=0.0,
                ram_cache_mb=ram_cache_mb,
                prefetch=False,
            ):
                return _rss_mib() - before

    engine_rss_growth_mib(0.0)  # warm up one-off CUDA/Triton initialisation
    ram_tier_mib = engine_rss_growth_mib(requested_mib) - engine_rss_growth_mib(0.0)

    assert ram_tier_mib == pytest.approx(requested_mib, abs=1.5)

    # Host-to-GPU copies out of the RAM tier still reproduce the reference tokens (Tier 3 parity).
    prompt = [5, 17, 2, 29, 41, 7]
    with (
        eager(load_gguf(gguf_path, device="cuda", dtype=torch.bfloat16, max_seq_len=64, verify=False)) as rm,
        Engine(rm, max_seq_len=64, kv_dtype=torch.bfloat16, residency=False) as ref,
        load_gguf(gguf_path, device="cuda", dtype=torch.bfloat16, max_seq_len=64, verify=False) as fm,
        Engine(
            fm, max_seq_len=64, kv_dtype=torch.bfloat16, residency=True, vram_cache_mb=0.0, ram_cache_mb=requested_mib
        ) as fast,
    ):
        tok_ref, tok_fast = (int(e.prefill(prompt)[-1].argmax().item()) for e in (ref, fast))
        for _ in range(6):
            assert tok_fast == tok_ref
            r, f = ref.decode_step(tok_ref), fast.decode_step(tok_fast)
            assert float((f.float() - r.float()).abs().max().item()) <= 1e-2
            tok_ref, tok_fast = int(r.argmax().item()), int(f.argmax().item())
        assert fast.stats().ram_hits > 0
