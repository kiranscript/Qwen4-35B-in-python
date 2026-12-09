from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import cast

import gguf
import huggingface_hub
import numpy as np
import pytest
import torch
import torch.nn.functional as F

from qwen4_ssd.config import Qwen4Config
from qwen4_ssd.model import CPUTokenEmbedding, DecoderLayer, QuantLinear
from tests.eager_reference import eager


def _write_synthetic_header_gguf(path: Path, *, extra_tokens: int = 0) -> None:
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_uint32("qwen4exp.block_count", 5)
    writer.add_uint32("qwen4exp.nextn_predict_layers", 1)
    writer.add_uint32("qwen4exp.context_length", 1024)
    writer.add_uint32("qwen4exp.embedding_length", 256)
    writer.add_uint32("qwen4exp.attention.head_count", 4)
    writer.add_uint32("qwen4exp.attention.head_count_kv", 2)
    writer.add_uint32("qwen4exp.attention.key_length", 32)
    writer.add_uint32("qwen4exp.attention.value_length", 32)
    writer.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_uint32("qwen4exp.rope.dimension_count", 16)
    writer.add_float32("qwen4exp.rope.freq_base", 10_000_000.0)
    writer.add_array("qwen4exp.rope.dimension_sections", [3, 3, 2, 0])
    writer.add_uint32("qwen4exp.full_attention_interval", 4)
    writer.add_uint32("qwen4exp.ssm.conv_kernel", 4)
    writer.add_uint32("qwen4exp.ssm.state_size", 16)
    writer.add_uint32("qwen4exp.ssm.group_count", 2)
    writer.add_uint32("qwen4exp.ssm.time_step_rank", 4)
    writer.add_uint32("qwen4exp.ssm.inner_size", 64)
    writer.add_uint32("qwen4exp.hyper_connection.count", 4)
    writer.add_uint32("qwen4exp.hyper_connection.low_rank", 32)
    writer.add_uint32("qwen4exp.attention.indexer.head_count", 4)
    writer.add_uint32("qwen4exp.attention.indexer.key_length", 24)
    writer.add_uint32("qwen4exp.attention.indexer.top_k", 8)
    writer.add_array("qwen4exp.attention.compress_ratios", [0, 0, 0, 4])
    writer.add_uint32("qwen4exp.expert_count", 4)
    writer.add_uint32("qwen4exp.expert_used_count", 2)
    writer.add_uint32("qwen4exp.expert_feed_forward_length", 64)
    writer.add_uint32("qwen4exp.expert_shared_feed_forward_length", 64)
    writer.add_uint32("qwen4exp.vocab_size", 64)
    writer.add_array("qwen4exp.ple.layers", [1])
    writer.add_uint32("qwen4exp.ple.ngram_size", 3)
    writer.add_uint32("qwen4exp.ple.heads_per_ngram", 8)
    writer.add_uint32("qwen4exp.ple.conv_kernel", 4)
    writer.add_uint32("qwen4exp.ple.eos_token_id", 2)
    writer.add_uint32("qwen4exp.embedding_length_per_layer_input", 32)
    if extra_tokens > 0:
        writer.add_array("tokenizer.ggml.tokens", [f"tok_{i:06d}" for i in range(extra_tokens)])

    w_f32 = np.arange(256, dtype=np.float32)
    writer.add_tensor("blk.0.ffn_gate_inp_shexp.weight", w_f32)
    w_q4 = gguf.quants.quantize(np.ones((8, 256), dtype=np.float32) * 0.1, gguf.GGMLQuantizationType.Q4_0)
    writer.add_tensor("output.weight", w_q4, raw_dtype=gguf.GGMLQuantizationType.Q4_0)

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def test_parse_gguf_header_zero_mmap_matches_gguf_reader_and_grows_prefix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from qwen4_ssd.loader import load_config_from_gguf, parse_gguf_header

    gguf_path = tmp_path / "header_growth.gguf"
    # Force header > 1 MiB to exercise prefix buffer growth up to data_offset.
    _write_synthetic_header_gguf(gguf_path, extra_tokens=70_000)

    ref_reader = gguf.GGUFReader(gguf_path, mode="r")

    def forbid_memmap(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("np.memmap must never be called by the zero-mmap GGUF parser")

    monkeypatch.setattr(np, "memmap", forbid_memmap)

    header = parse_gguf_header(gguf_path, initial_chunk_bytes=4096)
    assert header.data_offset == ref_reader.data_offset
    assert header.alignment == ref_reader.alignment
    assert len(header.tensors) == len(ref_reader.tensors)

    for key, ref_field in ref_reader.fields.items():
        if key.startswith("GGUF."):
            continue
        assert key in header.kv
        assert header.kv[key] == ref_field.contents()

    for actual_t, ref_t in zip(header.tensors, ref_reader.tensors, strict=True):
        assert actual_t.name == ref_t.name
        assert actual_t.tensor_type == ref_t.tensor_type
        assert actual_t.shape == tuple(int(d) for d in ref_t.shape)
        assert actual_t.n_elements == ref_t.n_elements
        assert actual_t.n_bytes == ref_t.n_bytes
        assert actual_t.data_offset == ref_t.data_offset

    cfg = load_config_from_gguf(gguf_path)
    assert isinstance(cfg, Qwen4Config)
    assert cfg.num_hidden_layers == 4
    assert cfg.hidden_size == 256
    assert cfg.ple_layer_ids == (2,)


def test_pinned_manifest_verification_and_hf_download(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("QWEN4_SSD_CACHE_DIR", str(tmp_path / "ssd_cache"))
    from qwen4_ssd.loader import PINNED_Q4_0_GGUF, PinnedGGUFManifest, resolve_gguf_path

    assert PINNED_Q4_0_GGUF.repo_id == "bartowski/Qwen4-35B-A3B-GGUF"
    assert PINNED_Q4_0_GGUF.filename == "Qwen4-35B-A3B-Q4_0.gguf"
    assert PINNED_Q4_0_GGUF.revision == "beca70cfdea28322e3ed11e224848936fb0ccfc6"
    assert PINNED_Q4_0_GGUF.size_bytes == 32_171_284_768
    assert PINNED_Q4_0_GGUF.sha256 == "5e11353aa0d491b399c67f6a27faec40574f33d85c8c6359a3fe1951c541f196"

    sample_path = tmp_path / "synthetic.gguf"
    _write_synthetic_header_gguf(sample_path)
    sample_bytes = sample_path.read_bytes()
    sample_sha = hashlib.sha256(sample_bytes).hexdigest()

    # Unpinned requires expected_sha256 or verify=False
    with pytest.raises(ValueError, match="expected_sha256|verify=False"):
        resolve_gguf_path(sample_path)
    with pytest.raises(ValueError, match="PinnedGGUFManifest"):
        resolve_gguf_path(sample_path, revision="abc", verify=False)
    with pytest.raises(ValueError, match="Cannot skip"):
        resolve_gguf_path(sample_path, expected_sha256=sample_sha, verify=False)
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_gguf_path(sample_path, expected_sha256="0" * 64)
    assert resolve_gguf_path(sample_path, expected_sha256=sample_sha) == sample_path
    assert resolve_gguf_path(sample_path, verify=False) == sample_path

    # Pinned filename cannot skip verification and checks size + digest
    pinned_named = tmp_path / PINNED_Q4_0_GGUF.filename
    pinned_named.write_bytes(sample_bytes)
    with pytest.raises(ValueError, match="Cannot skip"):
        resolve_gguf_path(pinned_named, verify=False)
    with pytest.raises(ValueError, match="size mismatch"):
        resolve_gguf_path(pinned_named)

    # Custom manifest + mocked hf_hub_download
    custom_manifest = PinnedGGUFManifest(
        repo_id="org/repo",
        filename="model-Q4_0.gguf",
        revision="deadbeef",
        size_bytes=len(sample_bytes),
        sha256=sample_sha,
    )
    downloaded_file = tmp_path / "hf_cache" / "model-Q4_0.gguf"
    downloaded_file.parent.mkdir()
    downloaded_file.write_bytes(sample_bytes)

    calls: list[dict[str, object]] = []

    def fake_hf_download(repo_id: str, filename: str, *, revision: str | None = None, cache_dir: object = None) -> str:
        calls.append({"repo_id": repo_id, "filename": filename, "revision": revision, "cache_dir": cache_dir})
        return str(downloaded_file)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_download)
    resolved = resolve_gguf_path(None, manifest=custom_manifest, cache_dir=tmp_path / "hf_cache")
    assert resolved == downloaded_file
    assert calls == [
        {
            "repo_id": "org/repo",
            "filename": "model-Q4_0.gguf",
            "revision": "deadbeef",
            "cache_dir": tmp_path / "hf_cache",
        }
    ]

    with pytest.raises(ValueError, match="revision mismatch"):
        resolve_gguf_path(None, manifest=custom_manifest, revision="wrong-rev")

    # Corrupt digest after download fails verification cleanly
    # (a real corruption changes the modification time; set it explicitly so a coarse filesystem clock can't hide it)
    verified_mtime_ns = downloaded_file.stat().st_mtime_ns
    downloaded_file.write_bytes(b"X" + sample_bytes[1:])
    os.utime(downloaded_file, ns=(verified_mtime_ns, verified_mtime_ns + 1_000_000_000))
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        resolve_gguf_path(None, manifest=custom_manifest)


def test_vram_budget_estimation_and_fail_fast_error(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import torch

    from qwen4_ssd.loader import (
        DEFAULT_VRAM_RESERVE_BYTES,
        GGUFHeader,
        GGUFTensorInfo,
        VRAMBudgetError,
        check_vram_budget,
        estimate_vram_budget,
        parse_gguf_header,
    )

    assert DEFAULT_VRAM_RESERVE_BYTES == 350 * 1024 * 1024

    # Synthetic header checking Q5_0 -> Q8_0 delta and exclusions (MTP, routed experts, PLE, token_embd)
    sample_path = tmp_path / "budget.gguf"
    writer = gguf.GGUFWriter(sample_path, "qwen4exp")
    writer.add_uint32("qwen4exp.block_count", 5)
    writer.add_uint32("qwen4exp.nextn_predict_layers", 1)
    writer.add_uint32("qwen4exp.context_length", 1024)
    writer.add_uint32("qwen4exp.embedding_length", 64)
    writer.add_uint32("qwen4exp.attention.head_count", 4)
    writer.add_uint32("qwen4exp.attention.head_count_kv", 2)
    writer.add_uint32("qwen4exp.attention.key_length", 32)
    writer.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", 1e-6)
    writer.add_uint32("qwen4exp.rope.dimension_count", 16)
    writer.add_float32("qwen4exp.rope.freq_base", 10_000_000.0)
    writer.add_array("qwen4exp.rope.dimension_sections", [3, 3, 2, 0])
    writer.add_uint32("qwen4exp.ssm.conv_kernel", 4)
    writer.add_uint32("qwen4exp.ssm.state_size", 16)
    writer.add_uint32("qwen4exp.ssm.group_count", 2)
    writer.add_uint32("qwen4exp.ssm.time_step_rank", 4)
    writer.add_uint32("qwen4exp.ssm.inner_size", 64)
    writer.add_uint32("qwen4exp.hyper_connection.count", 4)
    writer.add_uint32("qwen4exp.hyper_connection.low_rank", 32)
    writer.add_uint32("qwen4exp.attention.indexer.head_count", 4)
    writer.add_uint32("qwen4exp.attention.indexer.key_length", 24)
    writer.add_uint32("qwen4exp.attention.indexer.top_k", 8)
    writer.add_uint32("qwen4exp.expert_count", 4)
    writer.add_uint32("qwen4exp.expert_used_count", 2)
    writer.add_uint32("qwen4exp.expert_feed_forward_length", 32)
    writer.add_uint32("qwen4exp.expert_shared_feed_forward_length", 32)
    writer.add_uint32("qwen4exp.vocab_size", 64)

    q4 = gguf.quants.quantize(np.ones((32, 64), dtype=np.float32) * 0.1, gguf.GGMLQuantizationType.Q4_0)
    q5 = gguf.quants.quantize(np.ones((32, 64), dtype=np.float32) * 0.1, gguf.GGMLQuantizationType.Q5_0)
    exps = gguf.quants.quantize(np.ones((4, 32, 64), dtype=np.float32) * 0.1, gguf.GGMLQuantizationType.Q4_0)
    writer.add_tensor("token_embd.weight", q4, raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    writer.add_tensor("output.weight", q4, raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    writer.add_tensor("blk.0.ffn_gate_shexp.weight", q5, raw_dtype=gguf.GGMLQuantizationType.Q5_0)
    writer.add_tensor("blk.0.ffn_gate_exps.weight", exps, raw_dtype=gguf.GGMLQuantizationType.Q4_0)
    writer.add_tensor("blk.4.attn_q.weight", q4, raw_dtype=gguf.GGMLQuantizationType.Q4_0)  # MTP excluded
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    header = parse_gguf_header(sample_path)
    from qwen4_ssd.loader import load_config_from_gguf

    cfg = load_config_from_gguf(header)
    budget = estimate_vram_budget(header, cfg, dtype=torch.bfloat16, max_seq_len=128)
    assert budget.backbone_bytes == q4.nbytes + q5.nbytes
    # 32 rows * 2 blocks/row = 64 blocks; each Q5_0->Q8_0 adds 12 bytes
    assert budget.q5_fold_delta_bytes == 64 * 12
    assert budget.reserve_bytes == DEFAULT_VRAM_RESERVE_BYTES
    assert budget.recurrent_state_bytes > 0
    assert budget.kv_cache_bytes > 0
    assert budget.total_bytes == (
        budget.backbone_bytes
        + budget.q5_fold_delta_bytes
        + budget.recurrent_state_bytes
        + budget.kv_cache_bytes
        + budget.reserve_bytes
    )

    # Check 35B exact Q5_0 fold delta and 350 MiB reserve math on header metadata
    cfg_35b = Qwen4Config(ple_layer_ids=(2,), eos_token_id=248044)
    q5_shexp_bytes = (2048 * 512 // 32) * 22
    fake_tensors = (
        GGUFTensorInfo(
            "token_embd.weight", gguf.GGMLQuantizationType.Q4_0, (2048, 248320), 2048 * 248320, 286_064_640, 0
        ),
        GGUFTensorInfo(
            "per_layer_token_embd.weight",
            gguf.GGMLQuantizationType.Q4_0,
            (128, 160_003_584),
            128 * 160_003_584,
            11_520_258_048,
            0,
        ),
        GGUFTensorInfo(
            "output.weight", gguf.GGMLQuantizationType.Q6_K, (2048, 248320), 2048 * 248320, 417_177_600, 0
        ),
        *(
            GGUFTensorInfo(
                f"blk.{i}.ffn_gate_shexp.weight",
                gguf.GGMLQuantizationType.Q5_0,
                (2048, 512),
                2048 * 512,
                q5_shexp_bytes,
                0,
            )
            for i in range(20)
        ),
        GGUFTensorInfo(
            "blk.40.ffn_gate_shexp.weight", gguf.GGMLQuantizationType.Q5_0, (2048, 512), 2048 * 512, q5_shexp_bytes, 0
        ),
    )
    fake_header = GGUFHeader(
        path=sample_path,
        version=3,
        alignment=32,
        data_offset=0,
        kv={},
        tensors=fake_tensors,
        tensor_map={t.name: t for t in fake_tensors},
    )
    b35 = estimate_vram_budget(fake_header, cfg_35b, dtype=torch.bfloat16, max_seq_len=8192)
    assert b35.q5_fold_delta_bytes == 20 * (2048 * 512 // 32) * 12
    b35_fp32 = estimate_vram_budget(
        fake_header,
        cfg_35b,
        dtype=torch.float32,
        kv_dtype=torch.float32,
        max_seq_len=8192,
    )
    assert b35_fp32.total_bytes < 4 * 1024**3

    # Fail-fast check raises VRAMBudgetError(MemoryError) with itemized table
    with pytest.raises(VRAMBudgetError) as exc_info:
        check_vram_budget(budget, device=torch.device("cpu"), vram_budget_bytes=budget.total_bytes - 1)
    assert isinstance(exc_info.value, MemoryError)
    msg = str(exc_info.value)
    for token in ("backbone", "q5_fold_delta", "recurrent_state", "kv_cache", "reserve", "available"):
        assert token in msg.lower()

    # CUDA mem_get_info integration (mocked to simulate 4 GiB tight VRAM when requesting huge max_seq_len)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda _dev=None: (100 * 1024 * 1024, 4096 * 1024 * 1024))
    with pytest.raises(VRAMBudgetError):
        check_vram_budget(budget, device=torch.device("cuda"))


@pytest.mark.parametrize("use_q4_0", [True, False], ids=["q4_0", "bf16_small_head"])
def test_ple_table_o_direct_sparse_streaming_matches_in_memory(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, use_q4_0: bool
) -> None:
    import torch

    from qwen4_ssd.io import open_block_reader
    from qwen4_ssd.model import PLETable
    from qwen4_ssd.quant import QuantType, dequantize_q4_0_rows

    ple_head_dim = 32 if use_q4_0 else 4
    ple_embed_dim = ple_head_dim * 16
    cfg = Qwen4Config(
        vocab_size=64,
        hidden_size=64,
        num_hidden_layers=4,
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
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=32,
        shared_expert_intermediate_size=32,
        ple_layer_ids=(2,),
        ple_embed_dim=ple_embed_dim,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        eos_token_id=2,
    )

    ref_table = PLETable.from_config(cfg, layer_idx=1, ple_layer_index=0)
    num_rows = ref_table.padded_vocab_size
    rng = np.random.default_rng(1234 if use_q4_0 else 5678)
    raw_f32 = (rng.standard_normal((num_rows, ple_head_dim)) * 0.25).astype(np.float32)

    if use_q4_0:
        payload_np = gguf.quants.quantize(raw_f32, gguf.GGMLQuantizationType.Q4_0)
        ref_weight = dequantize_q4_0_rows(payload_np, dtype=torch.float32)
        tensor_type = int(QuantType.Q4_0)
    else:
        payload_np = gguf.quants.quantize(raw_f32, gguf.GGMLQuantizationType.BF16)
        ref_weight = torch.from_numpy(payload_np.view(np.uint16)).view(torch.bfloat16)
        tensor_type = int(gguf.GGMLQuantizationType.BF16)
    ref_table.set_weight(ref_weight)

    # Deliberately place table at a non-4K-aligned offset inside a binary file
    prefix_pad = 357
    bin_path = tmp_path / "ple_table.bin"
    bin_path.write_bytes(b"\xab" * prefix_pad + payload_np.tobytes() + b"\xcd" * 17)

    def forbid_memmap(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("np.memmap must never be called for O_DIRECT PLETable")

    monkeypatch.setattr(np, "memmap", forbid_memmap)

    ssd_table = PLETable.from_config(cfg, layer_idx=1, ple_layer_index=0)
    recorded: list[tuple[int, float]] = []
    with open_block_reader(bin_path) as reader:
        ssd_table.set_block_reader(
            reader,
            data_offset=prefix_pad,
            num_rows=num_rows,
            tensor_type=tensor_type,
            stats_callback=lambda b, s: recorded.append((b, s)),
        )
        assert ssd_table.weight is None
        assert ssd_table.is_configured

        tokens_prefill = np.array([5, 17, 2, 17, 42], dtype=np.int64)
        init_hist = np.array([2, 2], dtype=np.int64)
        got_prefill = ssd_table.lookup_prefill(tokens_prefill, init_hist)
        exp_prefill = ref_table.lookup_prefill(tokens_prefill, init_hist)
        assert torch.equal(got_prefill, exp_prefill)

        decode_hist = np.array([17, 42], dtype=np.int64)
        got_decode = ssd_table.lookup_decode(31, decode_hist)
        exp_decode = ref_table.lookup_decode(31, decode_hist)
        assert torch.equal(got_decode, exp_decode)

        row_nbytes = payload_np.shape[1]
        assert recorded[-1][0] == 16 * row_nbytes
        assert recorded[-1][1] >= 0.0


def _make_q6_k_array(rows: int, cols: int, seed: int, *, scale_d: float = 0.0002) -> np.ndarray:
    assert cols % 256 == 0
    nb = cols // 256
    rng = np.random.default_rng(seed)
    raw = np.zeros((rows, nb, 210), dtype=np.uint8)
    raw[..., :192] = rng.integers(0, 256, size=(rows, nb, 192), dtype=np.uint8)
    raw[..., 192:208] = rng.integers(-16, 16, size=(rows, nb, 16), dtype=np.int8).view(np.uint8)
    d_vals = (rng.standard_normal((rows, nb)) * scale_d).astype(np.float16)
    raw[..., 208:210] = d_vals.view(np.uint8).reshape(rows, nb, 2)
    return raw.reshape(rows, nb * 210)


def _to_hf_v_heads(arr: np.ndarray, *, num_k: int, v_per_k: int, head_dim: int) -> np.ndarray:
    if arr.ndim == 1:
        return np.ascontiguousarray(arr.reshape(v_per_k, num_k).transpose(1, 0)).reshape(arr.shape)
    reshaped = arr.reshape(v_per_k, num_k, head_dim, *arr.shape[1:])
    return np.ascontiguousarray(reshaped.transpose(1, 0, 2, *range(3, reshaped.ndim))).reshape(arr.shape)


def _quant_and_dequant(
    shape: tuple[int, ...],
    qtype: gguf.GGMLQuantizationType,
    rng: np.random.Generator,
    *,
    scale: float = 0.02,
) -> tuple[np.ndarray, np.ndarray]:
    if qtype == gguf.GGMLQuantizationType.Q6_K:
        assert len(shape) == 2
        raw = _make_q6_k_array(shape[0], shape[1], int(rng.integers(0, 1_000_000)))
        dq = gguf.quants.dequantize(raw, qtype).astype(np.float32)
        return raw, dq
    src = (rng.standard_normal(shape) * scale).astype(np.float32)
    if qtype == gguf.GGMLQuantizationType.F32:
        return src, src
    if qtype == gguf.GGMLQuantizationType.F16:
        raw = src.astype(np.float16)
        return raw, raw.astype(np.float32)
    if qtype == gguf.GGMLQuantizationType.BF16:
        import torch

        t_bf16 = torch.from_numpy(src).to(torch.bfloat16)
        raw = t_bf16.view(torch.uint16).numpy().view(np.uint8)
        return raw, t_bf16.float().numpy()
    raw = gguf.quants.quantize(src, qtype)
    dq = gguf.quants.dequantize(raw, qtype).astype(np.float32)
    return raw, dq


def _build_quantized_tiny_gguf(
    path: Path, *, seed: int = 2027, moe_intermediate_size: int = 256
) -> tuple[Qwen4Config, dict[str, torch.Tensor], torch.Tensor]:
    import torch

    cfg = Qwen4Config(
        vocab_size=64,
        hidden_size=256,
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
        hc_lowrank=32,
        num_experts=4,
        num_experts_per_tok=2,
        moe_intermediate_size=moe_intermediate_size,
        shared_expert_intermediate_size=64,
        ple_layer_ids=(2,),
        ple_embed_dim=512,
        ple_conv_kernel_size=4,
        ngram_size=3,
        heads_per_ngram=8,
        ngram_vocab_size_base=64,
        make_ngram_vocab_size_divisible_by=16,
        seed=1234,
        eos_token_id=2,
    )
    rng = np.random.default_rng(seed)
    writer = gguf.GGUFWriter(path, "qwen4exp")
    writer.add_uint32("qwen4exp.block_count", 5)  # 4 layers + 1 MTP layer (blk.4)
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
    ple_embed_dim = cfg.ple_embed_dim

    ref_sd: dict[str, torch.Tensor] = {}

    def add_tensor(name: str, raw: np.ndarray, qtype: gguf.GGMLQuantizationType) -> None:
        if qtype in (gguf.GGMLQuantizationType.F32, gguf.GGMLQuantizationType.F16):
            writer.add_tensor(name, raw)
        else:
            writer.add_tensor(name, raw, raw_dtype=qtype)

    # Global tensors
    tok_raw, tok_dq = _quant_and_dequant((cfg.vocab_size, cfg.hidden_size), gguf.GGMLQuantizationType.Q4_0, rng)
    add_tensor("token_embd.weight", tok_raw, gguf.GGMLQuantizationType.Q4_0)
    ref_sd["embed_tokens.weight"] = torch.from_numpy(tok_dq)

    from qwen4_ssd.model import PLETable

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
    ple_raw, ple_dq = _quant_and_dequant(
        (ple_meta.padded_vocab_size, cfg.ple_head_dim), gguf.GGMLQuantizationType.Q4_0, rng
    )
    add_tensor("per_layer_token_embd.weight", ple_raw, gguf.GGMLQuantizationType.Q4_0)
    ref_ple = torch.from_numpy(ple_dq)

    lm_raw, lm_dq = _quant_and_dequant((cfg.vocab_size, cfg.hidden_size), gguf.GGMLQuantizationType.Q6_K, rng)
    add_tensor("output.weight", lm_raw, gguf.GGMLQuantizationType.Q6_K)
    ref_sd["lm_head.weight"] = torch.from_numpy(lm_dq)

    out_hc_norm = (1.0 + rng.standard_normal((cfg.hc_hidden_size,)) * 0.1).astype(np.float32)
    add_tensor("output_hc_norm.weight", out_hc_norm, gguf.GGMLQuantizationType.F32)
    ref_sd["hyper_connection_mixer.hc_norm.weight"] = torch.from_numpy(out_hc_norm.copy())

    hc_dn_raw, hc_dn_dq = _quant_and_dequant((cfg.hc_lowrank, cfg.hc_hidden_size), gguf.GGMLQuantizationType.BF16, rng)
    add_tensor("output_hc_down.weight", hc_dn_raw, gguf.GGMLQuantizationType.BF16)
    ref_sd["hyper_connection_mixer.input_mix_weight_down.weight"] = torch.from_numpy(hc_dn_dq)

    hc_up_raw, hc_up_dq = _quant_and_dequant((cfg.hc_hidden_size, cfg.hc_lowrank), gguf.GGMLQuantizationType.BF16, rng)
    add_tensor("output_hc_up.weight", hc_up_raw, gguf.GGMLQuantizationType.BF16)
    ref_sd["hyper_connection_mixer.input_mix_weight_up.weight"] = torch.from_numpy(hc_up_dq)

    for layer_idx in range(cfg.num_hidden_layers):
        lp = f"layers.{layer_idx}"
        gp = f"blk.{layer_idx}"

        for hc_tag, mod_tag in (("attn", "attn_hyper_connection"), ("ffn", "mlp_hyper_connection")):
            n_w = (1.0 + rng.standard_normal((cfg.hc_hidden_size,)) * 0.1).astype(np.float32)
            add_tensor(f"{gp}.hc_{hc_tag}_norm.weight", n_w, gguf.GGMLQuantizationType.F32)
            ref_sd[f"{lp}.{mod_tag}.hc_norm.weight"] = torch.from_numpy(n_w.copy())

            di_qtype = (
                gguf.GGMLQuantizationType.Q4_1
                if (hc_tag == "ffn" and layer_idx == 0)
                else gguf.GGMLQuantizationType.Q4_0
            )
            di_raw, di_dq = _quant_and_dequant((cfg.hc_lowrank + cfg.hc_count, cfg.hc_hidden_size), di_qtype, rng)
            add_tensor(f"{gp}.hc_{hc_tag}_down_inject.weight", di_raw, di_qtype)
            ref_sd[f"{lp}.{mod_tag}.input_mix_weight_down.weight"] = torch.from_numpy(di_dq[: cfg.hc_lowrank].copy())
            ref_sd[f"{lp}.{mod_tag}.block_inject_weight.weight"] = torch.from_numpy(di_dq[cfg.hc_lowrank :].copy())

            up_raw, up_dq = _quant_and_dequant(
                (cfg.hc_hidden_size, cfg.hc_lowrank), gguf.GGMLQuantizationType.Q4_0, rng
            )
            add_tensor(f"{gp}.hc_{hc_tag}_up.weight", up_raw, gguf.GGMLQuantizationType.Q4_0)
            ref_sd[f"{lp}.{mod_tag}.input_mix_weight_up.weight"] = torch.from_numpy(up_dq)

        if cfg.is_ple_layer(layer_idx):
            pk_raw, pk_dq = _quant_and_dequant((cfg.hc_hidden_size, ple_embed_dim), gguf.GGMLQuantizationType.Q4_0, rng)
            add_tensor(f"{gp}.ple_key.weight", pk_raw, gguf.GGMLQuantizationType.Q4_0)
            ref_sd[f"{lp}.ple.key_proj.weight"] = torch.from_numpy(pk_dq)

            pv_raw, pv_dq = _quant_and_dequant((cfg.hidden_size, ple_embed_dim), gguf.GGMLQuantizationType.Q4_0, rng)
            add_tensor(f"{gp}.ple_value.weight", pv_raw, gguf.GGMLQuantizationType.Q4_0)
            ref_sd[f"{lp}.ple.value_proj.weight"] = torch.from_numpy(pv_dq)

            for norm_g, norm_m in (
                ("ple_norm_key.weight", "ple.norm_key.weight"),
                ("ple_norm_query.weight", "ple.norm_query.weight"),
                ("ple_norm_conv.weight", "ple.norm_conv.weight"),
            ):
                nw = (1.0 + rng.standard_normal((cfg.hc_hidden_size,)) * 0.1).astype(np.float32)
                add_tensor(f"{gp}.{norm_g}", nw, gguf.GGMLQuantizationType.F32)
                ref_sd[f"{lp}.{norm_m}"] = torch.from_numpy(nw.copy())

            pc_raw, pc_dq = _quant_and_dequant(
                (cfg.hc_hidden_size, cfg.ple_conv_kernel_size), gguf.GGMLQuantizationType.F16, rng, scale=0.1
            )
            add_tensor(f"{gp}.ple_conv1d.weight", pc_raw, gguf.GGMLQuantizationType.F16)
            ref_sd[f"{lp}.ple.conv1d.weight"] = torch.from_numpy(pc_dq).unsqueeze(1)

        if cfg.is_linear_layer(layer_idx):
            num_k = cfg.linear_num_key_heads
            v_per_k = cfg.linear_v_per_k
            head_v = cfg.linear_value_head_dim
            qkv_raw, qkv_dq = _quant_and_dequant(
                (cfg.linear_conv_dim + cfg.linear_value_dim, cfg.hidden_size), gguf.GGMLQuantizationType.Q4_0, rng
            )
            add_tensor(f"{gp}.attn_qkv_gate.weight", qkv_raw, gguf.GGMLQuantizationType.Q4_0)
            qk_dq = qkv_dq[: 2 * cfg.linear_key_dim]
            v_gguf_dq = qkv_dq[2 * cfg.linear_key_dim : cfg.linear_conv_dim]
            z_gguf_dq = qkv_dq[cfg.linear_conv_dim :]
            # Undo GGUF (v_per_k, num_k) -> HF (num_k, v_per_k) for reference model
            v_hf = _to_hf_v_heads(v_gguf_dq, num_k=num_k, v_per_k=v_per_k, head_dim=head_v)
            z_hf = _to_hf_v_heads(z_gguf_dq, num_k=num_k, v_per_k=v_per_k, head_dim=head_v)
            ref_sd[f"{lp}.linear_attn.in_proj_qkv.weight"] = torch.from_numpy(np.concatenate([qk_dq, v_hf], axis=0))
            ref_sd[f"{lp}.linear_attn.in_proj_z.weight"] = torch.from_numpy(z_hf)

            ba_raw, ba_dq = _quant_and_dequant(
                (2 * cfg.linear_num_value_heads, cfg.hidden_size), gguf.GGMLQuantizationType.Q4_0, rng
            )
            add_tensor(f"{gp}.ssm_beta_alpha.weight", ba_raw, gguf.GGMLQuantizationType.Q4_0)
            b_hf = _to_hf_v_heads(ba_dq[: cfg.linear_num_value_heads], num_k=num_k, v_per_k=v_per_k, head_dim=1)
            a_hf = _to_hf_v_heads(ba_dq[cfg.linear_num_value_heads :], num_k=num_k, v_per_k=v_per_k, head_dim=1)
            ref_sd[f"{lp}.linear_attn.in_proj_b.weight"] = torch.from_numpy(b_hf)
            ref_sd[f"{lp}.linear_attn.in_proj_a.weight"] = torch.from_numpy(a_hf)

            conv_w = (rng.standard_normal((cfg.linear_conv_dim, cfg.linear_conv_kernel_dim)) * 0.1).astype(np.float32)
            add_tensor(f"{gp}.ssm_conv1d.weight", conv_w, gguf.GGMLQuantizationType.F32)
            conv_v_hf = _to_hf_v_heads(conv_w[2 * cfg.linear_key_dim :], num_k=num_k, v_per_k=v_per_k, head_dim=head_v)
            ref_sd[f"{lp}.linear_attn.conv1d.weight"] = torch.from_numpy(
                np.concatenate([conv_w[: 2 * cfg.linear_key_dim], conv_v_hf], axis=0)
            ).unsqueeze(1)

            ssm_a = (-np.exp(rng.standard_normal((cfg.linear_num_value_heads,)) * 0.2)).astype(np.float32)
            add_tensor(f"{gp}.ssm_a", ssm_a, gguf.GGMLQuantizationType.F32)
            ref_sd[f"{lp}.linear_attn.ssm_a"] = torch.from_numpy(
                _to_hf_v_heads(ssm_a, num_k=num_k, v_per_k=v_per_k, head_dim=1)
            )

            dt_bias = rng.uniform(-0.5, 1.5, size=(cfg.linear_num_value_heads,)).astype(np.float32)
            add_tensor(f"{gp}.ssm_dt.bias", dt_bias, gguf.GGMLQuantizationType.F32)
            ref_sd[f"{lp}.linear_attn.dt_bias"] = torch.from_numpy(
                _to_hf_v_heads(dt_bias, num_k=num_k, v_per_k=v_per_k, head_dim=1)
            )

            snw = (1.0 + rng.standard_normal((head_v,)) * 0.1).astype(np.float32)
            add_tensor(f"{gp}.ssm_norm.weight", snw, gguf.GGMLQuantizationType.F32)
            ref_sd[f"{lp}.linear_attn.norm.weight"] = torch.from_numpy(snw.copy())

            out_qt = gguf.GGMLQuantizationType.Q8_0 if layer_idx == 0 else gguf.GGMLQuantizationType.Q4_0
            out_raw, out_dq = _quant_and_dequant((cfg.hidden_size, cfg.linear_value_dim), out_qt, rng)
            add_tensor(f"{gp}.ssm_out.weight", out_raw, out_qt)
            # out_dq is in GGUF V-order along dim=1; reorder dim=1 back to HF order for ref_sd
            out_hf = np.ascontiguousarray(
                out_dq.reshape(cfg.hidden_size, v_per_k, num_k, head_v).transpose(0, 2, 1, 3)
            ).reshape(cfg.hidden_size, cfg.linear_value_dim)
            ref_sd[f"{lp}.linear_attn.out_proj.weight"] = torch.from_numpy(out_hf)
        else:
            aq_raw, aq_dq = _quant_and_dequant(
                (cfg.num_attention_heads * cfg.head_dim * 2, cfg.hidden_size), gguf.GGMLQuantizationType.Q6_K, rng
            )
            add_tensor(f"{gp}.attn_q.weight", aq_raw, gguf.GGMLQuantizationType.Q6_K)
            ref_sd[f"{lp}.self_attn.q_proj.weight"] = torch.from_numpy(aq_dq)

            ak_raw, ak_dq = _quant_and_dequant(
                (cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size), gguf.GGMLQuantizationType.Q8_0, rng
            )
            add_tensor(f"{gp}.attn_k.weight", ak_raw, gguf.GGMLQuantizationType.Q8_0)
            ref_sd[f"{lp}.self_attn.k_proj.weight"] = torch.from_numpy(ak_dq)

            av_raw, av_dq = _quant_and_dequant(
                (cfg.num_key_value_heads * cfg.head_dim, cfg.hidden_size), gguf.GGMLQuantizationType.Q8_0, rng
            )
            add_tensor(f"{gp}.attn_v.weight", av_raw, gguf.GGMLQuantizationType.Q8_0)
            ref_sd[f"{lp}.self_attn.v_proj.weight"] = torch.from_numpy(av_dq)

            ao_raw, ao_dq = _quant_and_dequant(
                (cfg.hidden_size, cfg.num_attention_heads * cfg.head_dim), gguf.GGMLQuantizationType.Q4_0, rng
            )
            add_tensor(f"{gp}.attn_output.weight", ao_raw, gguf.GGMLQuantizationType.Q4_0)
            ref_sd[f"{lp}.self_attn.o_proj.weight"] = torch.from_numpy(ao_dq)

            for qn_g, qn_m in (
                ("attn_q_norm.weight", "self_attn.q_norm.weight"),
                ("attn_k_norm.weight", "self_attn.k_norm.weight"),
            ):
                qw = (1.0 + rng.standard_normal((cfg.head_dim,)) * 0.1).astype(np.float32)
                add_tensor(f"{gp}.{qn_g}", qw, gguf.GGMLQuantizationType.F32)
                ref_sd[f"{lp}.{qn_m}"] = torch.from_numpy(qw.copy())

            iq_raw, iq_dq = _quant_and_dequant(
                (cfg.indexer_n_heads * cfg.indexer_head_dim, cfg.hidden_size), gguf.GGMLQuantizationType.BF16, rng
            )
            add_tensor(f"{gp}.indexer.q_proj.weight", iq_raw, gguf.GGMLQuantizationType.BF16)
            ref_sd[f"{lp}.self_attn.indexer.q_proj.weight"] = torch.from_numpy(iq_dq)

            ik_raw, ik_dq = _quant_and_dequant(
                (cfg.indexer_kv_heads * cfg.indexer_head_dim, cfg.hidden_size), gguf.GGMLQuantizationType.BF16, rng
            )
            add_tensor(f"{gp}.indexer.k_proj.weight", ik_raw, gguf.GGMLQuantizationType.BF16)
            ref_sd[f"{lp}.self_attn.indexer.k_proj.weight"] = torch.from_numpy(ik_dq)

            for in_g, in_m in (
                ("indexer.q_norm.weight", "self_attn.indexer.q_layernorm.weight"),
                ("indexer.k_norm.weight", "self_attn.indexer.k_layernorm.weight"),
            ):
                iw = (1.0 + rng.standard_normal((cfg.indexer_head_dim,)) * 0.1).astype(np.float32)
                add_tensor(f"{gp}.{in_g}", iw, gguf.GGMLQuantizationType.F32)
                ref_sd[f"{lp}.{in_m}"] = torch.from_numpy(iw.copy())

        # MoE block
        gate_inp = (rng.standard_normal((cfg.num_experts, cfg.hidden_size)) * 0.1).astype(np.float32)
        add_tensor(f"{gp}.ffn_gate_inp.weight", gate_inp, gguf.GGMLQuantizationType.F32)
        ref_sd[f"{lp}.mlp.gate.weight"] = torch.from_numpy(gate_inp.copy())

        # 1D ffn_gate_inp_shexp.weight quirk
        shexp_gate = (rng.standard_normal((cfg.hidden_size,)) * 0.1).astype(np.float32)
        add_tensor(f"{gp}.ffn_gate_inp_shexp.weight", shexp_gate, gguf.GGMLQuantizationType.F32)
        ref_sd[f"{lp}.mlp.shared_expert_gate.weight"] = torch.from_numpy(shexp_gate.copy()).unsqueeze(0)

        shexp_qt = gguf.GGMLQuantizationType.Q5_0 if layer_idx < 2 else gguf.GGMLQuantizationType.Q8_0
        shexp_specs = (
            (
                "ffn_gate_shexp.weight",
                "mlp.shared_expert.gate_proj.weight",
                (cfg.shared_expert_intermediate_size, cfg.hidden_size),
            ),
            (
                "ffn_up_shexp.weight",
                "mlp.shared_expert.up_proj.weight",
                (cfg.shared_expert_intermediate_size, cfg.hidden_size),
            ),
            (
                "ffn_down_shexp.weight",
                "mlp.shared_expert.down_proj.weight",
                (cfg.hidden_size, cfg.shared_expert_intermediate_size),
            ),
        )
        for proj_g, proj_m, shape_2d in shexp_specs:
            s_raw, s_dq = _quant_and_dequant(shape_2d, shexp_qt, rng)
            add_tensor(f"{gp}.{proj_g}", s_raw, shexp_qt)
            ref_sd[f"{lp}.{proj_m}"] = torch.from_numpy(s_dq)

        down_exp_qt = gguf.GGMLQuantizationType.Q4_1 if layer_idx == 0 else gguf.GGMLQuantizationType.Q4_0
        exp_specs: tuple[tuple[str, str, gguf.GGMLQuantizationType, tuple[int, int, int]], ...] = (
            (
                "ffn_gate_exps.weight",
                "mlp.experts.gate_proj",
                gguf.GGMLQuantizationType.Q4_0,
                (cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size),
            ),
            (
                "ffn_up_exps.weight",
                "mlp.experts.up_proj",
                gguf.GGMLQuantizationType.Q4_0,
                (cfg.num_experts, cfg.moe_intermediate_size, cfg.hidden_size),
            ),
            (
                "ffn_down_exps.weight",
                "mlp.experts.down_proj",
                down_exp_qt,
                (cfg.num_experts, cfg.hidden_size, cfg.moe_intermediate_size),
            ),
        )
        for exp_g, exp_m, exp_qt, shape_3d in exp_specs:
            e_raw, e_dq = _quant_and_dequant(shape_3d, exp_qt, rng)
            add_tensor(f"{gp}.{exp_g}", e_raw, exp_qt)
            ref_sd[f"{lp}.{exp_m}"] = torch.from_numpy(e_dq)

    # Dummy MTP layer blk.4.* (must be skipped cleanly during load)
    add_tensor(
        "blk.4.ffn_gate_inp.weight",
        np.zeros((cfg.num_experts, cfg.hidden_size), dtype=np.float32),
        gguf.GGMLQuantizationType.F32,
    )

    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    return cfg, ref_sd, ref_ple


@pytest.mark.parametrize(
    ("device", "use_oracle"),
    [("cpu", False)] + ([("cuda", False), ("cuda", True)] if torch.cuda.is_available() else []),
)
def test_quantized_tiny_gguf_eager_end_to_end_parity_and_lifecycle(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, device: str, use_oracle: bool
) -> None:
    from qwen4_ssd import Engine, Qwen4Model
    from qwen4_ssd.loader import VRAMBudgetError, load_gguf
    from qwen4_ssd.quant import QuantType

    gguf_path = tmp_path / "tiny_quant.gguf"
    cfg, ref_sd, ref_ple = _build_quantized_tiny_gguf(gguf_path, seed=4242)

    def forbid_memmap(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("np.memmap must never be called during load_gguf or inference")

    monkeypatch.setattr(np, "memmap", forbid_memmap)

    # Fail-fast VRAM check before loading GPU weights
    with pytest.raises(VRAMBudgetError):
        load_gguf(gguf_path, device=device, dtype=torch.bfloat16, max_seq_len=64, vram_budget_bytes=1024, verify=False)

    model = load_gguf(
        gguf_path,
        device=device,
        dtype=torch.bfloat16,
        max_seq_len=64,
        verify=False,
    )
    if use_oracle:
        eager(model)
    with Engine(model, max_seq_len=64, kv_dtype=torch.bfloat16) as engine:
        # Check CPU token_embd, Q5_0->Q8_0 fold, GGUF V-order, O_DIRECT PLE, and page-aligned expert matrices
        assert engine.device == torch.device(device if device == "cpu" else "cuda:0")
        assert engine.dtype == torch.bfloat16
        assert isinstance(model.embed_tokens, CPUTokenEmbedding)
        assert model.embed_tokens.weight.device == torch.device("cpu")
        assert model.ple_tables[1].weight is None
        assert model.ple_tables[1].is_configured

        for layer_idx in range(cfg.num_hidden_layers):
            layer = cast(DecoderLayer, model.layers[layer_idx])
            if cfg.is_linear_layer(layer_idx):
                assert layer.linear_attn.ssm_out_gguf_v_order is True
            expected_down_qt = QuantType.Q4_1 if layer_idx == 0 else QuantType.Q4_0
            for exp_id in range(cfg.num_experts):
                loc = model.expert_offsets[(layer_idx, exp_id)]
                assert loc.down_quant_type == expected_down_qt
                assert loc.gate_bytes == cfg.moe_intermediate_size * (256 // 32 * 18)
                assert loc.up_bytes == cfg.moe_intermediate_size * (256 // 32 * 18)
                assert loc.down_bytes == 256 * (cfg.moe_intermediate_size // 32 * (20 if layer_idx == 0 else 18))
        gate0 = cast(DecoderLayer, model.layers[0]).mlp.shared_expert.gate_proj
        down1 = cast(DecoderLayer, model.layers[1]).mlp.shared_expert.down_proj
        assert isinstance(gate0, QuantLinear) and gate0.weight.quant_type == QuantType.Q8_0
        assert isinstance(down1, QuantLinear) and down1.weight.quant_type == QuantType.Q8_0

        # Build PyTorch dequantized BF16 reference
        ref_model = Qwen4Model(cfg)
        ref_model.load_state_dict(ref_sd, strict=True)
        ref_model.set_ple_table(ref_ple, layer_idx=1)
        ref_model = ref_model.to(device=device, dtype=torch.bfloat16).eval()
        ref_engine = Engine(ref_model, max_seq_len=64, kv_dtype=torch.bfloat16)

        prompt = [5, 17, 2, 29, 41, 7, 13, 2, 19, 33]
        decode_toks = [11, 22, 2, 45]

        got_pre = engine.prefill(prompt)
        got_dec = torch.stack([engine.decode_step(t) for t in decode_toks], dim=0)
        ref_pre = ref_engine.prefill(prompt)
        ref_dec = torch.stack([ref_engine.decode_step(t) for t in decode_toks], dim=0)

        got_all = torch.cat([got_pre, got_dec], dim=0)
        ref_all = torch.cat([ref_pre, ref_dec], dim=0)
        assert got_all.dtype == torch.bfloat16
        assert torch.isfinite(got_all).all()

        max_abs = float((got_all.float() - ref_all.float()).abs().max().item())
        min_cos = float(F.cosine_similarity(got_all.float(), ref_all.float(), dim=-1).min().item())
        assert max_abs <= 0.02, f"max_abs_diff={max_abs} exceeded BF16 tolerance 0.02"
        assert min_cos >= 0.999, f"min cosine={min_cos} fell below 0.999"

        st = engine.stats()
        assert st.prefill_tokens == len(prompt)
        assert st.decode_tokens == len(decode_toks)
        assert st.nvme_bytes_read > 0
        assert st.nvme_read_seconds > 0.0

        # Engine.reset() restores exact replay and resets stats
        engine.reset()
        assert engine.stats().nvme_bytes_read == 0
        assert engine.stats().nvme_read_seconds == 0.0
        replay_pre = engine.prefill(prompt)
        replay_dec = torch.stack([engine.decode_step(t) for t in decode_toks], dim=0)
        assert torch.equal(got_pre, replay_pre)
        assert torch.equal(got_dec, replay_dec)

    assert all(r.closed for r in model._block_readers)


def test_quantized_tiny_gguf_fp32_exact_and_engine_vram_budget(tmp_path: Path) -> None:
    from qwen4_ssd import Engine, Qwen4Model
    from qwen4_ssd.loader import VRAMBudgetError, load_gguf

    gguf_path = tmp_path / "tiny_fp32_check.gguf"
    cfg, ref_sd, ref_ple = _build_quantized_tiny_gguf(gguf_path, seed=7777)
    digest = hashlib.sha256(gguf_path.read_bytes()).hexdigest()

    prompt = [5, 17, 2, 29, 41, 7]
    decode_toks = [11, 22, 2]

    with load_gguf(
        gguf_path,
        device="cpu",
        dtype=torch.float32,
        max_seq_len=64,
        expected_sha256=digest,
    ) as model:
        # Engine-level fail-fast VRAM check before state allocation
        with pytest.raises(VRAMBudgetError):
            Engine(model, max_seq_len=64, vram_budget_bytes=1024)

        with Engine(model, max_seq_len=64, kv_dtype=torch.float32) as engine:
            got = torch.cat([engine.prefill(prompt), torch.stack([engine.decode_step(t) for t in decode_toks])])

            ref_model = Qwen4Model(cfg)
            ref_model.load_state_dict(ref_sd, strict=True)
            ref_model.set_ple_table(ref_ple, layer_idx=1)
            ref_model = ref_model.to(device="cpu", dtype=torch.float32).eval()
            ref_engine = Engine(ref_model, max_seq_len=64, kv_dtype=torch.float32)
            ref = torch.cat([ref_engine.prefill(prompt), torch.stack([ref_engine.decode_step(t) for t in decode_toks])])

            assert float((got - ref).abs().max().item()) <= 1e-4
            assert float(F.cosine_similarity(got, ref, dim=-1).min().item()) >= 0.99999

    with (
        load_gguf(
            gguf_path,
            device="cpu",
            max_seq_len=64,
            expected_sha256=digest,
        ) as default_model,
        Engine(default_model, max_seq_len=64) as default_engine,
    ):
        assert default_model.dtype == torch.float32
        assert default_engine.state.kv_dtype == torch.float32


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for Triton parity")
def test_cuda_triton_vs_ref_quant_eager_parity(tmp_path: Path) -> None:
    from qwen4_ssd import Engine
    from qwen4_ssd.loader import load_gguf

    gguf_path = tmp_path / "tiny_triton_parity.gguf"
    _build_quantized_tiny_gguf(gguf_path, seed=9090)
    prompt = [5, 17, 2, 29, 41, 7, 13, 2, 19, 33]
    decode_toks = [11, 22, 2, 45]

    with (
        load_gguf(gguf_path, device="cuda", dtype=torch.bfloat16, max_seq_len=64, verify=False) as m_triton,
        eager(load_gguf(gguf_path, device="cuda", dtype=torch.bfloat16, max_seq_len=64, verify=False)) as m_ref,
        Engine(m_triton, max_seq_len=64, kv_dtype=torch.bfloat16) as e_triton,
        Engine(m_ref, max_seq_len=64, kv_dtype=torch.bfloat16) as e_ref,
    ):
        out_triton = torch.cat([e_triton.prefill(prompt), torch.stack([e_triton.decode_step(t) for t in decode_toks])])
        out_ref = torch.cat([e_ref.prefill(prompt), torch.stack([e_ref.decode_step(t) for t in decode_toks])])
        assert float((out_triton.float() - out_ref.float()).abs().max().item()) <= 1e-2
        assert float(F.cosine_similarity(out_triton.float(), out_ref.float(), dim=-1).min().item()) >= 0.9999
        assert torch.equal(out_triton.argmax(dim=-1), out_ref.argmax(dim=-1))






def test_loader_refuses_expert_matrices_that_are_not_whole_4k_pages(tmp_path: Path) -> None:
    from qwen4_ssd.loader import load_gguf

    gguf_path = tmp_path / "not_page_sized.gguf"
    # 64 x 256 Q4_0 is 9,216 bytes per expert: 2.25 pages.
    _build_quantized_tiny_gguf(gguf_path, moe_intermediate_size=64)

    with pytest.raises(ValueError, match=r"whole number of 4096-byte pages"):
        load_gguf(gguf_path, device="cpu", dtype=torch.float32, max_seq_len=64, verify=False)


def test_loading_without_gcc_stops_at_once_with_one_clear_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import qwen4_ssd.io as io_mod
    from qwen4_ssd.loader import load_gguf

    gguf_path = tmp_path / "tiny_quant.gguf"
    _build_quantized_tiny_gguf(gguf_path)
    monkeypatch.setenv("QWEN4_SSD_CACHE_DIR", str(tmp_path / "no-build-cache"))
    monkeypatch.setattr(io_mod.shutil, "which", lambda _name: None)

    # verify=True would hash the file first; the missing compiler must be reported before any of that work.
    with pytest.raises(io_mod.MissingCompilerError, match=r"gcc is required .*apt install gcc"):
        load_gguf(gguf_path, device="cpu", dtype=torch.float32, max_seq_len=64)


def test_loader_exposes_each_layers_head_offset(tmp_path: Path) -> None:
    from qwen4_ssd.loader import load_gguf

    gguf_path = tmp_path / "tiny_quant.gguf"
    cfg, _ref_sd, _ref_ple = _build_quantized_tiny_gguf(gguf_path)

    model = load_gguf(gguf_path, device="cpu", dtype=torch.float32, max_seq_len=64, verify=False)

    reader = gguf.GGUFReader(gguf_path)
    file_offsets = {t.name: int(t.data_offset) for t in reader.tensors}
    for layer_idx in range(cfg.num_hidden_layers):
        gate_head = file_offsets[f"blk.{layer_idx}.ffn_gate_exps.weight"] % 4096
        assert model.expert_head_offsets[layer_idx] == gate_head
        for e in range(cfg.num_experts):
            loc = model.expert_offsets[(layer_idx, e)]
            assert {loc.gate_offset % 4096, loc.up_offset % 4096, loc.down_offset % 4096} == {gate_head}
    # The tiny file must put at least one layer's matrices off a page boundary, so a zero head offset
    # cannot hide a loader that forgets to report it.
    assert any(model.expert_head_offsets[i] != 0 for i in range(cfg.num_hidden_layers))
    for model_reader in model._block_readers:
        model_reader.close()
