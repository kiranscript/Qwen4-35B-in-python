from __future__ import annotations

import gguf
import gguf.quants as gq
import numpy as np
import pytest
import torch

from qwen4_ssd.quant import (
    GPU_QUANT_TYPES,
    QUANT_SPECS,
    ExpertSlotLayout,
    QuantTensor,
    QuantType,
    block_bytes,
    block_elems,
    dequantize_q4_0,
    dequantize_q4_0_rows,
    dequantize_q4_1,
    dequantize_q5_0,
    dequantize_q6_k,
    dequantize_q8_0,
    dequantize_weight,
    fold_q5_0_to_q8_0,
    pack_expert_slot,
    quant_type_from_ggml,
    row_bytes,
    tensor_bytes,
)
from tests.eager_reference import ref_moe, ref_quant_linear

CUDA_AVAILABLE = torch.cuda.is_available()
DEVICES = ["cpu"] + (["cuda"] if CUDA_AVAILABLE else [])


def _ggml_type(qtype: QuantType) -> gguf.GGMLQuantizationType:
    return gguf.GGMLQuantizationType(int(qtype))


def _make_q6_k_blocks(rows: int, blocks_per_row: int, seed: int, *, scale_d: float = 0.01) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = np.zeros((rows, blocks_per_row, 210), dtype=np.uint8)
    raw[..., :192] = rng.integers(0, 256, size=(rows, blocks_per_row, 192), dtype=np.uint8)
    raw[..., 192:208] = rng.integers(-32, 32, size=(rows, blocks_per_row, 16), dtype=np.int8).view(np.uint8)
    d_vals = (rng.standard_normal((rows, blocks_per_row)) * scale_d).astype(np.float16)
    raw[..., 208:210] = d_vals.view(np.uint8).reshape(rows, blocks_per_row, 2)
    return raw.reshape(rows, blocks_per_row * 210)


def test_quant_constants_and_shape_helpers() -> None:
    assert QuantType.Q4_0 == 2
    assert QuantType.Q4_1 == 3
    assert QuantType.Q5_0 == 6
    assert QuantType.Q8_0 == 8
    assert QuantType.Q6_K == 14

    assert QUANT_SPECS[QuantType.Q4_0].block_elems == 32
    assert QUANT_SPECS[QuantType.Q4_0].block_bytes == 18
    assert QUANT_SPECS[QuantType.Q4_1].block_elems == 32
    assert QUANT_SPECS[QuantType.Q4_1].block_bytes == 20
    assert QUANT_SPECS[QuantType.Q5_0].block_elems == 32
    assert QUANT_SPECS[QuantType.Q5_0].block_bytes == 22
    assert QUANT_SPECS[QuantType.Q8_0].block_elems == 32
    assert QUANT_SPECS[QuantType.Q8_0].block_bytes == 34
    assert QUANT_SPECS[QuantType.Q6_K].block_elems == 256
    assert QUANT_SPECS[QuantType.Q6_K].block_bytes == 210

    assert GPU_QUANT_TYPES == frozenset({QuantType.Q4_0, QuantType.Q4_1, QuantType.Q8_0, QuantType.Q6_K})
    for qt in QuantType:
        assert quant_type_from_ggml(int(_ggml_type(qt))) == qt
        assert (block_elems(qt), block_bytes(qt)) == gq.GGML_QUANT_SIZES[_ggml_type(qt)]

    assert row_bytes(QuantType.Q4_0, 2048) == 1152
    assert row_bytes(QuantType.Q4_1, 512) == 320
    assert tensor_bytes(QuantType.Q4_0, 512, 2048) == 589824  # 576 KiB
    assert tensor_bytes(QuantType.Q4_1, 2048, 512) == 655360  # 640 KiB
    assert row_bytes(QuantType.Q6_K, 2048) == 1680

    with pytest.raises(ValueError):
        quant_type_from_ggml(9999)
    with pytest.raises(ValueError):
        row_bytes(QuantType.Q4_0, 16)
    with pytest.raises(ValueError):
        row_bytes(QuantType.Q6_K, 128)
    with pytest.raises(ValueError):
        tensor_bytes(QuantType.Q4_0, 0, 32)


def test_golden_single_blocks_match_analytical_and_gguf() -> None:
    # 1. Q4_0 golden block (split half-block layout, d = 0.5)
    q4_0_blk = np.zeros((1, 18), dtype=np.uint8)
    q4_0_blk[0, :2] = np.array([0.5], dtype=np.float16).view(np.uint8)
    for j in range(16):
        q4_0_blk[0, 2 + j] = j | ((15 - j) << 4)
    expected_q4_0 = np.concatenate(
        [
            (np.arange(16, dtype=np.float32) - 8.0) * 0.5,
            ((15.0 - np.arange(16, dtype=np.float32)) - 8.0) * 0.5,
        ]
    )[None, :]
    np.testing.assert_array_equal(gq.dequantize(q4_0_blk, gguf.GGMLQuantizationType.Q4_0), expected_q4_0)
    got_q4_0 = dequantize_q4_0(torch.from_numpy(q4_0_blk)).numpy()
    np.testing.assert_array_equal(got_q4_0, expected_q4_0)

    # 2. Q4_1 golden block (d = 0.25, m = -1.5)
    q4_1_blk = np.zeros((1, 20), dtype=np.uint8)
    q4_1_blk[0, :4] = np.array([0.25, -1.5], dtype=np.float16).view(np.uint8)
    for j in range(16):
        q4_1_blk[0, 4 + j] = j | ((15 - j) << 4)
    expected_q4_1 = np.concatenate(
        [
            np.arange(16, dtype=np.float32) * 0.25 - 1.5,
            (15.0 - np.arange(16, dtype=np.float32)) * 0.25 - 1.5,
        ]
    )[None, :]
    np.testing.assert_array_equal(gq.dequantize(q4_1_blk, gguf.GGMLQuantizationType.Q4_1), expected_q4_1)
    got_q4_1 = dequantize_q4_1(torch.from_numpy(q4_1_blk)).numpy()
    np.testing.assert_array_equal(got_q4_1, expected_q4_1)

    # 3. Q5_0 golden block (d = 0.25, qh = 0xA55A0FF0)
    qh_u32 = np.uint32(0xA55A0FF0)
    q5_0_blk = np.zeros((1, 22), dtype=np.uint8)
    q5_0_blk[0, :2] = np.array([0.25], dtype=np.float16).view(np.uint8)
    q5_0_blk[0, 2:6] = np.array([qh_u32], dtype="<u4").view(np.uint8)
    for j in range(16):
        q5_0_blk[0, 6 + j] = j | ((15 - j) << 4)
    expected_q5_0 = np.empty((1, 32), dtype=np.float32)
    for j in range(16):
        xh_0 = ((int(qh_u32) >> j) << 4) & 0x10
        xh_1 = (int(qh_u32) >> (j + 12)) & 0x10
        expected_q5_0[0, j] = float((j | xh_0) - 16) * 0.25
        expected_q5_0[0, j + 16] = float(((15 - j) | xh_1) - 16) * 0.25
    np.testing.assert_array_equal(gq.dequantize(q5_0_blk, gguf.GGMLQuantizationType.Q5_0), expected_q5_0)
    got_q5_0 = dequantize_q5_0(torch.from_numpy(q5_0_blk)).numpy()
    np.testing.assert_array_equal(got_q5_0, expected_q5_0)

    # 4. Q8_0 golden block (d = 0.125)
    q8_0_blk = np.zeros((1, 34), dtype=np.uint8)
    q8_0_blk[0, :2] = np.array([0.125], dtype=np.float16).view(np.uint8)
    qs_i8 = np.arange(-16, 16, dtype=np.int8)
    q8_0_blk[0, 2:] = qs_i8.view(np.uint8)
    expected_q8_0 = (qs_i8.astype(np.float32) * np.float32(0.125))[None, :]
    np.testing.assert_array_equal(gq.dequantize(q8_0_blk, gguf.GGMLQuantizationType.Q8_0), expected_q8_0)
    got_q8_0 = dequantize_q8_0(torch.from_numpy(q8_0_blk)).numpy()
    np.testing.assert_array_equal(got_q8_0, expected_q8_0)

    # 5. Q6_K golden superblock (d = 0.5 at bytes [208..210))
    q6_k_blk = np.zeros((1, 210), dtype=np.uint8)
    ql = ((np.arange(128, dtype=np.uint8) * 13 + 7) & 0xFF).astype(np.uint8)
    qh = ((np.arange(64, dtype=np.uint8) * 29 + 3) & 0xFF).astype(np.uint8)
    sc = np.array([-8, -5, -3, -1, 0, 1, 2, 7, -7, -2, 3, 4, 5, 6, -4, 8], dtype=np.int8)
    q6_k_blk[0, :128] = ql
    q6_k_blk[0, 128:192] = qh
    q6_k_blk[0, 192:208] = sc.view(np.uint8)
    q6_k_blk[0, 208:210] = np.array([0.5], dtype=np.float16).view(np.uint8)

    expected_q6_k = np.empty((1, 256), dtype=np.float32)
    d_f = np.float32(0.5)
    for half in range(2):
        y_off = half * 128
        ql_off = half * 64
        qh_off = half * 32
        sc_off = half * 8
        for l_idx in range(32):
            is_idx = l_idx // 16
            q1 = ((int(ql[ql_off + l_idx]) & 0x0F) | (((int(qh[qh_off + l_idx]) >> 0) & 3) << 4)) - 32
            q2 = ((int(ql[ql_off + l_idx + 32]) & 0x0F) | (((int(qh[qh_off + l_idx]) >> 2) & 3) << 4)) - 32
            q3 = ((int(ql[ql_off + l_idx]) >> 4) | (((int(qh[qh_off + l_idx]) >> 4) & 3) << 4)) - 32
            q4 = ((int(ql[ql_off + l_idx + 32]) >> 4) | (((int(qh[qh_off + l_idx]) >> 6) & 3) << 4)) - 32
            expected_q6_k[0, y_off + l_idx + 0] = d_f * np.float32(sc[sc_off + is_idx + 0]) * np.float32(q1)
            expected_q6_k[0, y_off + l_idx + 32] = d_f * np.float32(sc[sc_off + is_idx + 2]) * np.float32(q2)
            expected_q6_k[0, y_off + l_idx + 64] = d_f * np.float32(sc[sc_off + is_idx + 4]) * np.float32(q3)
            expected_q6_k[0, y_off + l_idx + 96] = d_f * np.float32(sc[sc_off + is_idx + 6]) * np.float32(q4)
    np.testing.assert_array_equal(gq.dequantize(q6_k_blk, gguf.GGMLQuantizationType.Q6_K), expected_q6_k)
    got_q6_k = dequantize_q6_k(torch.from_numpy(q6_k_blk)).numpy()
    np.testing.assert_array_equal(got_q6_k, expected_q6_k)


@pytest.mark.parametrize("device", DEVICES)
def test_multi_row_dequantize_matches_gguf(device: str) -> None:
    rng = np.random.default_rng(1234)
    w_src = (rng.standard_normal((9, 512)) * 0.1).astype(np.float32)

    for qtype in (QuantType.Q4_0, QuantType.Q4_1, QuantType.Q5_0, QuantType.Q8_0):
        raw_np = gq.quantize(w_src, _ggml_type(qtype))
        ref_np = gq.dequantize(raw_np, _ggml_type(qtype))
        qt = QuantTensor.from_raw(raw_np, qtype, 9, 512, device=device)
        got = dequantize_weight(qt, dtype=torch.float32).cpu().numpy()
        assert float(np.max(np.abs(got - ref_np))) == 0.0

    q6_np = _make_q6_k_blocks(7, 2, seed=99)
    ref_q6 = gq.dequantize(q6_np, gguf.GGMLQuantizationType.Q6_K)
    qt_q6 = QuantTensor.from_raw(q6_np, QuantType.Q6_K, 7, 512, device=device)
    got_q6 = dequantize_weight(qt_q6, dtype=torch.float32).cpu().numpy()
    assert float(np.max(np.abs(got_q6 - ref_q6))) == 0.0


@pytest.mark.parametrize("device", DEVICES)
def test_fold_q5_0_to_q8_0_bit_for_bit_exhaustive_and_random(device: str) -> None:
    # Exhaustive check across all 32 5-bit values (-16..15) and edge-case fp16 scales.
    scales = np.array([0.0, -0.0, 1.0, -1.0, 2**-14, 2**-24, 65504.0, -0.03125], dtype=np.float16)
    blocks = np.zeros((len(scales), 22), dtype=np.uint8)
    for row_idx, scale in enumerate(scales):
        blocks[row_idx, :2] = np.array([scale], dtype=np.float16).view(np.uint8)
        qh_val = 0
        for j in range(16):
            v0 = (row_idx * 5 + j) % 32
            v1 = (row_idx * 7 + j + 16) % 32
            blocks[row_idx, 6 + j] = (v0 & 0x0F) | ((v1 & 0x0F) << 4)
            if v0 & 0x10:
                qh_val |= 1 << j
            if v1 & 0x10:
                qh_val |= 1 << (j + 16)
        blocks[row_idx, 2:6] = np.array([np.uint32(qh_val)], dtype="<u4").view(np.uint8)

    # Also test random blocks from quantized Gaussian weights.
    rng = np.random.default_rng(777)
    rand_q5 = gq.quantize((rng.standard_normal((16, 256)) * 0.2).astype(np.float32), gguf.GGMLQuantizationType.Q5_0)
    all_q5 = np.concatenate([blocks.reshape(1, -1), rand_q5.reshape(1, -1)], axis=1)

    folded_np = fold_q5_0_to_q8_0(all_q5)
    assert isinstance(folded_np, np.ndarray)
    assert folded_np.dtype == np.uint8

    dq_q5_ref = dequantize_q5_0(torch.from_numpy(all_q5))
    dq_q8_from_np = dequantize_q8_0(torch.from_numpy(folded_np))
    assert torch.equal(dq_q8_from_np, dq_q5_ref)
    assert float((dq_q8_from_np - dq_q5_ref).abs().max().item()) == 0.0

    # Cross-check folded Q8_0 directly with gguf.quants.dequantize(Q8_0)
    np.testing.assert_array_equal(
        gq.dequantize(folded_np, gguf.GGMLQuantizationType.Q8_0),
        gq.dequantize(all_q5, gguf.GGMLQuantizationType.Q5_0),
    )

    q5_tensor = torch.from_numpy(all_q5).to(device=device)
    folded_t = fold_q5_0_to_q8_0(q5_tensor)
    assert isinstance(folded_t, torch.Tensor)
    assert folded_t.device == q5_tensor.device
    dq_q8_from_t = dequantize_q8_0(folded_t).cpu()
    assert torch.equal(dq_q8_from_t, dq_q5_ref)
    assert float((dq_q8_from_t - dq_q5_ref).abs().max().item()) == 0.0

    with pytest.raises(ValueError):
        fold_q5_0_to_q8_0(np.zeros((2, 21), dtype=np.uint8))


def test_dequantize_q4_0_rows_token_embd_and_ple_slice() -> None:
    rng = np.random.default_rng(2025)
    table_f32 = (rng.standard_normal((12, 128)) * 0.05).astype(np.float32)
    table_q4 = gq.quantize(table_f32, gguf.GGMLQuantizationType.Q4_0)
    ref_dq = torch.from_numpy(gq.dequantize(table_q4, gguf.GGMLQuantizationType.Q4_0))

    # Host-RAM token_embd indexed lookup (NumPy + torch CPU, including duplicate rows)
    row_ids = [5, 0, 11, 5, 3]
    out_np = dequantize_q4_0_rows(table_q4, row_ids, dtype=torch.float32)
    assert out_np.device.type == "cpu"
    assert torch.equal(out_np, ref_dq[row_ids])

    out_t_bf16 = dequantize_q4_0_rows(torch.from_numpy(table_q4), torch.tensor(row_ids), dtype=torch.bfloat16)
    assert out_t_bf16.dtype == torch.bfloat16
    assert torch.equal(out_t_bf16, ref_dq[row_ids].to(torch.bfloat16))

    # O_DIRECT pre-gathered PLE table rows (row_ids=None)
    ple_slice_np = table_q4[[2, 7, 1]]
    out_ple = dequantize_q4_0_rows(ple_slice_np, dtype=torch.float32)
    assert torch.equal(out_ple, ref_dq[[2, 7, 1]])


def test_quant_tensor_expert_slot_layout_and_ref_linear() -> None:
    layout = ExpertSlotLayout(hidden_size=2048, intermediate_size=512, down_max_quant_type=QuantType.Q4_1)
    assert layout.gate_bytes == 589824
    assert layout.up_bytes == 589824
    assert layout.down_bytes(QuantType.Q4_0) == 589824
    assert layout.down_bytes(QuantType.Q4_1) == 655360
    # Each region is the matrix's bytes plus one page, so it fits wherever in a page the matrix starts on disk.
    assert (layout.gate_offset, layout.up_offset, layout.down_offset) == (0, 580 * 1024, 1160 * 1024)
    assert layout.slot_bytes == 1804 * 1024
    assert layout.slot_bytes % 4096 == 0

    tiny_layout = ExpertSlotLayout(hidden_size=64, intermediate_size=32, down_max_quant_type=QuantType.Q4_1)
    gate_raw = torch.arange(tiny_layout.gate_bytes, dtype=torch.uint8) % 251
    up_raw = torch.arange(tiny_layout.up_bytes, dtype=torch.uint8) % 241
    down_q4_0 = torch.full((tiny_layout.down_bytes(QuantType.Q4_0),), 7, dtype=torch.uint8)
    slot = torch.full((tiny_layout.slot_bytes,), 255, dtype=torch.uint8)
    for head in (0, 96, 4064):
        pack_expert_slot(tiny_layout, gate_raw, up_raw, down_q4_0, QuantType.Q4_0, head_offset=head, dst=slot)
        for region, raw in ((tiny_layout.gate_offset, gate_raw), (tiny_layout.up_offset, up_raw)):
            assert torch.equal(slot[region + head : region + head + raw.numel()], raw)
        down_start = tiny_layout.down_offset + head
        assert torch.equal(slot[down_start : down_start + down_q4_0.numel()], down_q4_0)
    with pytest.raises(ValueError, match="head_offset"):
        pack_expert_slot(tiny_layout, gate_raw, up_raw, down_q4_0, QuantType.Q4_0, head_offset=4096, dst=slot)

    q4_only_layout = ExpertSlotLayout(hidden_size=64, intermediate_size=32, down_max_quant_type=QuantType.Q4_0)
    with pytest.raises(ValueError):
        q4_only_layout.down_bytes(QuantType.Q4_1)

    with pytest.raises(ValueError):
        QuantTensor(torch.zeros((4, 17), dtype=torch.uint8), QuantType.Q4_0, 4, 32)
    with pytest.raises(ValueError):
        QuantTensor.from_raw(np.zeros((4, 18), dtype=np.uint8), QuantType.Q4_0, 4, 64)

    # Sanity check ref_quant_linear against exact float32 linear on CPU
    rng = np.random.default_rng(11)
    w_f32 = (rng.standard_normal((16, 64)) * 0.05).astype(np.float32)
    w_raw = gq.quantize(w_f32, gguf.GGMLQuantizationType.Q4_0)
    qt = QuantTensor.from_raw(w_raw, QuantType.Q4_0, 16, 64)
    x = torch.from_numpy((rng.standard_normal((3, 64)) * 0.2).astype(np.float32)).to(torch.bfloat16)
    out = ref_quant_linear(x, qt, out_dtype=torch.float32)
    expected = torch.nn.functional.linear(x.float(), qt.dequantize(torch.float32))
    assert float((out - expected).abs().max().item()) == 0.0


def _quantize_weight_np(out_features: int, in_features: int, qtype: QuantType, seed: int, scale: float) -> np.ndarray:
    rng = np.random.default_rng(seed)
    w_f32 = (rng.standard_normal((out_features, in_features)) * scale).astype(np.float32)
    return gq.quantize(w_f32, _ggml_type(qtype))


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("qtype", [QuantType.Q4_0, QuantType.Q4_1])
@pytest.mark.parametrize("m", [1, 7, 32])
@pytest.mark.parametrize("shape", [(64, 32), (260, 8192), (512, 2048), (2048, 4096)])
def test_triton_quant_linear_q4_gemv_and_gemm(qtype: QuantType, m: int, shape: tuple[int, int]) -> None:
    from qwen4_ssd.kernels import triton_quant_linear

    out_features, in_features = shape
    seed = int(qtype) * 10000 + out_features * 7 + in_features + m
    raw_np = _quantize_weight_np(out_features, in_features, qtype, seed=seed, scale=0.02)
    qt = QuantTensor.from_raw(raw_np, qtype, out_features, in_features, device="cuda")

    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    # Full-scale BF16 inputs -> FP32 output checks exact kernel math without BF16 output rounding floor
    x_full = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.5).to(
        device="cuda", dtype=torch.bfloat16
    )
    out_f32 = triton_quant_linear(x_full, qt, out_dtype=torch.float32)
    ref_f32 = ref_quant_linear(x_full, qt, out_dtype=torch.float32)
    assert out_f32.dtype == torch.float32
    assert float((out_f32 - ref_f32).abs().max().item()) <= 1e-3

    # Realistic LLM magnitudes -> default BF16 output stays within max_abs_diff <= 1e-3
    x_llm = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.05).to(
        device="cuda", dtype=torch.bfloat16
    )
    out_bf16 = triton_quant_linear(x_llm, qt)
    ref_bf16 = ref_quant_linear(x_llm, qt)
    assert out_bf16.dtype == torch.bfloat16
    assert float((out_bf16 - ref_bf16).abs().max().item()) <= 1e-3


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for Triton kernels")
def test_triton_quant_linear_q4_shapes_and_validation() -> None:
    from qwen4_ssd.kernels import triton_quant_linear

    raw_np = _quantize_weight_np(128, 64, QuantType.Q4_0, seed=42, scale=0.03)
    qt = QuantTensor.from_raw(raw_np, QuantType.Q4_0, 128, 64, device="cuda")

    # 1D input
    x_1d = (torch.randn((64,), dtype=torch.float32, device="cuda") * 0.05).to(torch.bfloat16)
    assert float((triton_quant_linear(x_1d, qt) - ref_quant_linear(x_1d, qt)).abs().max().item()) <= 1e-3

    # 3D input
    x_3d = (torch.randn((2, 5, 64), dtype=torch.float32, device="cuda") * 0.05).to(torch.bfloat16)
    out_3d = triton_quant_linear(x_3d, qt)
    assert out_3d.shape == (2, 5, 128)
    assert float((out_3d - ref_quant_linear(x_3d, qt)).abs().max().item()) <= 1e-3

    # M == 0 empty batch
    x_empty = torch.empty((0, 64), dtype=torch.bfloat16, device="cuda")
    out_empty = triton_quant_linear(x_empty, qt)
    assert out_empty.shape == (0, 128)
    assert out_empty.dtype == torch.bfloat16

    # Q5_0 rejected with guidance to fold into Q8_0
    q5_raw = _quantize_weight_np(32, 64, QuantType.Q5_0, seed=9, scale=0.02)
    q5_qt = QuantTensor.from_raw(q5_raw, QuantType.Q5_0, 32, 64, device="cuda")
    with pytest.raises(ValueError, match="fold_q5_0_to_q8_0"):
        triton_quant_linear(x_1d, q5_qt)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("m", [1, 5, 32])
@pytest.mark.parametrize("shape", [(64, 32), (512, 2048), (2048, 4096)])
def test_triton_quant_linear_q8_0_gemv_and_gemm(m: int, shape: tuple[int, int]) -> None:
    from qwen4_ssd.kernels import triton_quant_linear

    out_features, in_features = shape
    seed = 80000 + out_features * 11 + in_features + m
    raw_np = _quantize_weight_np(out_features, in_features, QuantType.Q8_0, seed=seed, scale=0.02)
    qt = QuantTensor.from_raw(raw_np, QuantType.Q8_0, out_features, in_features, device="cuda")

    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    x_full = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.5).to(
        device="cuda", dtype=torch.bfloat16
    )
    out_f32 = triton_quant_linear(x_full, qt, out_dtype=torch.float32)
    ref_f32 = ref_quant_linear(x_full, qt, out_dtype=torch.float32)
    assert float((out_f32 - ref_f32).abs().max().item()) <= 1e-3

    x_llm = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.05).to(
        device="cuda", dtype=torch.bfloat16
    )
    out_bf16 = triton_quant_linear(x_llm, qt)
    ref_bf16 = ref_quant_linear(x_llm, qt)
    assert float((out_bf16 - ref_bf16).abs().max().item()) <= 1e-3


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("m", [1, 9])
def test_folded_q5_0_to_q8_0_triton_matches_q5_0_ref(m: int) -> None:
    from qwen4_ssd.kernels import triton_quant_linear

    out_features, in_features = 512, 2048
    q5_raw = _quantize_weight_np(out_features, in_features, QuantType.Q5_0, seed=555 + m, scale=0.02)
    q5_qt = QuantTensor.from_raw(q5_raw, QuantType.Q5_0, out_features, in_features, device="cuda")
    q8_folded_raw = fold_q5_0_to_q8_0(q5_raw)
    q8_qt = QuantTensor.from_raw(q8_folded_raw, QuantType.Q8_0, out_features, in_features, device="cuda")

    gen = torch.Generator(device="cpu").manual_seed(666 + m)
    x_full = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.5).to(
        device="cuda", dtype=torch.bfloat16
    )
    actual = triton_quant_linear(x_full, q8_qt, out_dtype=torch.float32)
    expected = ref_quant_linear(x_full, q5_qt, out_dtype=torch.float32)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-3)

    x_llm = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.05).to(
        device="cuda", dtype=torch.bfloat16
    )
    assert float((triton_quant_linear(x_llm, q8_qt) - ref_quant_linear(x_llm, q5_qt)).abs().max().item()) <= 1e-3


def _make_q6_k_cuda(rows: int, in_features: int, seed: int, *, scale_d: float) -> QuantTensor:
    nb = in_features // 256
    raw = torch.empty((rows, nb, 210), dtype=torch.uint8, device="cuda")
    gen = torch.Generator(device="cuda").manual_seed(seed)
    raw[..., :192].random_(0, 256, generator=gen)
    scales = torch.randint(-32, 32, (rows, nb, 16), generator=gen, device="cuda", dtype=torch.int8)
    raw[..., 192:208].copy_(scales.view(torch.uint8))
    d_vals = (torch.randn((rows, nb), generator=gen, device="cuda", dtype=torch.float32) * scale_d).to(torch.float16)
    raw[..., 208:210].copy_(d_vals.view(torch.uint8).reshape(rows, nb, 2))
    return QuantTensor(raw.reshape(rows, nb * 210), QuantType.Q6_K, rows, in_features)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for Triton kernels")
@pytest.mark.parametrize("m", [1, 19])
@pytest.mark.parametrize("shape", [(256, 256), (8192, 2048)])
def test_triton_quant_linear_q6_k_gemv_and_gemm(m: int, shape: tuple[int, int]) -> None:
    from qwen4_ssd.kernels import triton_quant_linear

    out_features, in_features = shape
    seed = 60000 + out_features * 3 + in_features + m
    qt_full = _make_q6_k_cuda(out_features, in_features, seed=seed, scale_d=0.002)
    gen = torch.Generator(device="cpu").manual_seed(seed + 1)
    x_full = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.25).to(
        device="cuda", dtype=torch.bfloat16
    )
    out_f32 = triton_quant_linear(x_full, qt_full, out_dtype=torch.float32)
    ref_f32 = ref_quant_linear(x_full, qt_full, out_dtype=torch.float32)
    assert float((out_f32 - ref_f32).abs().max().item()) <= 1e-3

    qt_llm = _make_q6_k_cuda(out_features, in_features, seed=seed + 2, scale_d=0.0002)
    x_llm = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.015).to(
        device="cuda", dtype=torch.bfloat16
    )
    out_bf16 = triton_quant_linear(x_llm, qt_llm)
    ref_bf16 = ref_quant_linear(x_llm, qt_llm)
    assert float((out_bf16 - ref_bf16).abs().max().item()) <= 1e-3


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for Triton kernels")
def test_triton_quant_linear_q6_k_lm_head_248320() -> None:
    from qwen4_ssd.kernels import triton_quant_linear

    out_features, in_features = 248320, 2048
    qt = _make_q6_k_cuda(out_features, in_features, seed=248320, scale_d=0.0002)
    gen = torch.Generator(device="cpu").manual_seed(248321)
    try:
        for m in (1, 4):
            x_full = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.2).to(
                device="cuda", dtype=torch.bfloat16
            )
            out_f32 = triton_quant_linear(x_full, qt, out_dtype=torch.float32)
            ref_f32 = ref_quant_linear(x_full, qt, out_dtype=torch.float32)
            assert out_f32.shape == (m, out_features)
            assert float((out_f32 - ref_f32).abs().max().item()) <= 1e-3

            x_llm = (torch.randn((m, in_features), generator=gen, dtype=torch.float32) * 0.008).to(
                device="cuda", dtype=torch.bfloat16
            )
            out_bf16 = triton_quant_linear(x_llm, qt)
            ref_bf16 = ref_quant_linear(x_llm, qt)
            assert out_bf16.dtype == torch.bfloat16
            assert float((out_bf16 - ref_bf16).abs().max().item()) <= 1e-3
    finally:
        del qt
        torch.cuda.empty_cache()


def test_ref_moe_weighs_experts_after_swiglu() -> None:
    def constant_weight(value: int) -> QuantTensor:
        raw = np.zeros((32, 18), dtype=np.uint8)
        raw[:, :2] = np.array([1], dtype=np.float16).view(np.uint8)
        raw[:, 2:] = (8 + value) * 17
        return QuantTensor.from_raw(raw, QuantType.Q4_0, 32, 32)

    one, two, three = (constant_weight(i) for i in (1, 2, 3))
    experts = [(one, two, three), (two, three, one)]
    x = torch.eye(32, dtype=torch.bfloat16)[:2]
    ids = torch.tensor([[1, 0], [0, 1]])
    weights = torch.tensor([[0.75, 0.25], [0.6, 0.4]])
    result = ref_moe(x, experts, ids, weights)
    # Each input sums to one. All 32 intermediate channels have the same value.
    expert0 = 192 * torch.nn.functional.silu(torch.tensor(1.0))
    expert1 = 96 * torch.nn.functional.silu(torch.tensor(2.0))
    expected = torch.tensor([0.75 * expert1 + 0.25 * expert0, 0.6 * expert0 + 0.4 * expert1])
    torch.testing.assert_close(result, expected[:, None].expand_as(x), rtol=0, atol=1e-3)


HEAD_OFFSETS = [0, 96, 4064]


def _expert_pools(
    layout: ExpertSlotLayout,
    down_type: QuantType,
    head_offset: int = 0,
) -> tuple[list[tuple[QuantTensor, QuantTensor, QuantTensor]], torch.Tensor, torch.Tensor]:
    bank = torch.empty((2, layout.slot_bytes), device="cuda", dtype=torch.uint8)
    staging = torch.empty_like(bank)
    experts = []
    h, i = layout.hidden_size, layout.intermediate_size
    for expert_id, slot in enumerate((staging[1], bank[0], staging[0], bank[1])):

        def matrix(qtype: QuantType, rows: int, cols: int, seed: int) -> QuantTensor:
            raw = _quantize_weight_np(rows, cols, qtype, seed, scale=0.035)
            return QuantTensor.from_raw(raw, qtype, rows, cols, device="cuda")

        gate = matrix(QuantType.Q4_0, i, h, expert_id * 3)
        up = matrix(QuantType.Q4_0, i, h, expert_id * 3 + 1)
        down = matrix(down_type, h, i, expert_id * 3 + 2)
        pack_expert_slot(layout, gate.data, up.data, down.data, down_type, head_offset=head_offset, dst=slot)
        experts.append((gate, up, down))
    return experts, bank, staging


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for indexed MoE")
@pytest.mark.parametrize("head_offset", HEAD_OFFSETS)
@pytest.mark.parametrize("down_type", [QuantType.Q4_0, QuantType.Q4_1])
def test_indexed_decode_reads_bank_and_staging_slots(down_type: QuantType, head_offset: int) -> None:
    from qwen4_ssd.kernels import triton_moe_decode

    layout = ExpertSlotLayout(2048, 512)
    experts, bank, staging = _expert_pools(layout, down_type, head_offset)
    gen = torch.Generator(device="cuda").manual_seed(4323)
    x = torch.randn(2048, device="cuda", dtype=torch.bfloat16, generator=gen)
    weights = torch.tensor([0.18, 0.51, 0.31], device="cuda")
    ids = torch.tensor([3, 0, 1], device="cuda")
    # Bank slots come first in the physical index space, followed by staging slots.
    slots = torch.tensor([1, 3, 0], device="cuda", dtype=torch.int32)
    actual = triton_moe_decode(x, bank, staging, slots, weights, layout, down_type, head_offset=head_offset)
    expected = ref_moe(x, experts, ids, weights)
    torch.testing.assert_close(actual, expected, rtol=0, atol=1e-3)


def _grouped_routes(
    ids: torch.Tensor, weights: torch.Tensor, slot_of_expert: dict[int, int]
) -> tuple[list[int], list[int], torch.Tensor, torch.Tensor]:
    """Group a ``(tokens, top_k)`` routing by expert: slot IDs, routes per expert, route IDs, route weights."""
    top_k = ids.shape[1]
    slot_ids, counts, route_ids, route_weights = [], [], [], []
    for expert, slot in slot_of_expert.items():
        tokens, ks = torch.where(ids == expert)
        if not tokens.numel():
            continue
        slot_ids.append(slot)
        counts.append(tokens.numel())
        route_ids.append(tokens * top_k + ks)
        route_weights.append(weights[tokens, ks])
    return slot_ids, counts, torch.cat(route_ids).int(), torch.cat(route_weights)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for batched MoE")
@pytest.mark.parametrize("head_offset", HEAD_OFFSETS)
@pytest.mark.parametrize("down_type", [QuantType.Q4_0, QuantType.Q4_1])
def test_batched_prefill_runs_every_experts_tokens_in_one_indexed_pass(down_type: QuantType, head_offset: int) -> None:
    from qwen4_ssd.kernels import triton_moe_prefill

    layout = ExpertSlotLayout(2048, 512)
    experts, bank, staging = _expert_pools(layout, down_type, head_offset)
    gen = torch.Generator(device="cuda").manual_seed(4324)
    x = torch.randn((19, 2048), device="cuda", dtype=torch.bfloat16, generator=gen)
    weights = torch.rand((19, 2), device="cuda", generator=gen).softmax(dim=1)
    # One expert spans two GEMM tiles, one receives a single token, and one is idle.
    ids = torch.tensor([[1, 0], [0, 2]] + [[1, 0], [0, 1]] * 8 + [[0, 1]], device="cuda")
    # Logical experts 0..3 sit in staging[1], bank[0], staging[0], bank[1]; bank slot IDs come first.
    slot_of_expert = {0: len(bank) + 1, 1: 0, 2: len(bank), 3: 1}
    slot_ids, counts, route_ids, route_weights = _grouped_routes(ids, weights, slot_of_expert)
    actual = triton_moe_prefill(
        x, bank, staging, slot_ids, counts, route_ids, route_weights, layout, down_type,
        top_k=2, head_offset=head_offset,
    )  # fmt: skip
    torch.testing.assert_close(actual, ref_moe(x, experts, ids, weights), rtol=0, atol=1e-3)


@pytest.mark.skipif(not CUDA_AVAILABLE, reason="CUDA required for indexed MoE")
@pytest.mark.parametrize("use_staging", [False, True], ids=["bank-only", "staging-only"])
def test_indexed_decode_can_run_one_pool_while_the_other_is_empty(use_staging: bool) -> None:
    from qwen4_ssd.kernels import triton_moe_decode

    layout = ExpertSlotLayout(64, 32)
    experts, bank, staging = _expert_pools(layout, QuantType.Q4_1)
    x = torch.arange(64, device="cuda", dtype=torch.bfloat16) / 8
    weights = torch.tensor([0.75, 0.25], device="cuda")
    slots = torch.tensor([1, 0], device="cuda")
    empty = torch.empty((0, layout.slot_bytes), device="cuda", dtype=torch.uint8)
    if use_staging:
        bank = empty
        logical_ids = [0, 2]
    else:
        staging = empty
        logical_ids = [3, 1]
    result = triton_moe_decode(x, bank, staging, slots, weights, layout, QuantType.Q4_1)
    expected = ref_moe(x, experts, torch.tensor(logical_ids, device="cuda"), weights)
    torch.testing.assert_close(result, expected, rtol=0, atol=1e-3)


@pytest.mark.parametrize("device", DEVICES)
def test_fold_a_single_q5_block_at_a_byte_offset(device: str) -> None:
    # A loader can pass a slice of its byte buffer directly, including a signed-zero scale.
    raw = torch.arange(23, dtype=torch.uint8, device=device)[1:]
    raw[:2] = torch.tensor([0, 128], dtype=torch.uint8, device=device)
    folded = fold_q5_0_to_q8_0(raw)
    assert torch.equal(folded[:2], raw[:2])
    direct = dequantize_q5_0(raw)
    assert torch.equal(dequantize_q8_0(folded).view(torch.int32), direct.view(torch.int32))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA GPU")
@pytest.mark.parametrize("heads,dim_k,dim_v", [(4, 12, 20), (32, 128, 128)])
def test_deltanet_scan_matches_the_python_recurrence_across_chunks(heads: int, dim_k: int, dim_v: int) -> None:
    from qwen4_ssd.kernels import triton_deltanet_scan

    steps = 40
    gen = torch.Generator(device="cpu").manual_seed(7)

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(shape, generator=gen).cuda()

    q, k = rand(steps, heads, dim_k) / dim_k**0.5, rand(steps, heads, dim_k) / dim_k**0.5
    v = rand(steps, heads, dim_v)
    log_decay = -torch.rand((steps, heads), generator=gen).cuda() * 0.2
    beta = torch.rand((steps, heads), generator=gen).cuda()
    initial = rand(heads, dim_k, dim_v) * 0.1

    recurrent = initial.clone()
    expected = torch.empty_like(v)
    for t in range(steps):
        recurrent = recurrent * log_decay[t].exp()[:, None, None]
        delta = (v[t] - (recurrent * k[t].unsqueeze(-1)).sum(dim=-2)) * beta[t].unsqueeze(-1)
        recurrent = recurrent + k[t].unsqueeze(-1) * delta.unsqueeze(-2)
        expected[t] = (recurrent * q[t].unsqueeze(-1)).sum(dim=-2)

    state = initial.clone()
    chunks = [
        triton_deltanet_scan(q[a:b], k[a:b], v[a:b], log_decay[a:b], beta[a:b], state)
        for a, b in ((0, 1), (1, 2), (2, 29), (29, steps))
    ]
    torch.testing.assert_close(torch.cat(chunks), expected, rtol=0, atol=2e-5)
    torch.testing.assert_close(state, recurrent, rtol=0, atol=2e-5)
