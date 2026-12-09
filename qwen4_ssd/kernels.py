"""Triton GPU kernels for quantized linear layers, indexed MoE decode, and batched MoE prefill."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from .quant import GPU_QUANT_TYPES, PAGE_BYTES, ExpertSlotLayout, QuantTensor, QuantType


@triton.jit
def _load_fp16_from_u8(base_ptr: tl.tensor, mask: tl.tensor) -> tl.tensor:
    lo = tl.load(base_ptr, mask=mask, other=0).to(tl.uint16)
    hi = tl.load(base_ptr + 1, mask=mask, other=0).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _q4_matvec_rows(
    x_ptr: tl.tensor,
    w_ptr: tl.tensor,
    N: tl.tensor,
    K: tl.tensor,
    w_row_stride: tl.tensor,
    IS_Q4_1: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCKS_K: tl.constexpr,
) -> tl.tensor:
    BLOCK_BYTES: tl.constexpr = 20 if IS_Q4_1 else 18
    QS_OFF: tl.constexpr = 4 if IS_Q4_1 else 2

    pid_n = tl.program_id(0)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    row_bases = w_ptr + n_offs.to(tl.int64) * w_row_stride

    num_k_blocks = K // 32
    kb_offs = tl.arange(0, BLOCKS_K)
    j_offs = tl.arange(0, 16)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k_blk_base in range(0, num_k_blocks, BLOCKS_K):
        kb = k_blk_base + kb_offs
        kb_mask = kb < num_k_blocks
        blk_mask = n_mask[:, None] & kb_mask[None, :]
        blk_ptrs = row_bases[:, None] + kb[None, :].to(tl.int64) * BLOCK_BYTES

        d = _load_fp16_from_u8(blk_ptrs, blk_mask)
        qs_ptrs = blk_ptrs[:, :, None] + (QS_OFF + j_offs[None, None, :])
        qs = tl.load(qs_ptrs, mask=blk_mask[:, :, None], other=0)

        lo_q = (qs & 0x0F).to(tl.float32)
        hi_q = (qs >> 4).to(tl.float32)
        if not IS_Q4_1:
            lo_q = lo_q - 8.0
            hi_q = hi_q - 8.0

        k_base = kb[:, None] * 32 + j_offs[None, :]
        x_lo = tl.load(x_ptr + k_base, mask=kb_mask[:, None], other=0.0).to(tl.float32)
        x_hi = tl.load(x_ptr + k_base + 16, mask=kb_mask[:, None], other=0.0).to(tl.float32)

        dot_j = tl.sum(lo_q * x_lo[None, :, :] + hi_q * x_hi[None, :, :], axis=2)
        blk_val = d * dot_j
        if IS_Q4_1:
            m_val = _load_fp16_from_u8(blk_ptrs + 2, blk_mask)
            x_sum = tl.sum(x_lo + x_hi, axis=1)
            blk_val = blk_val + m_val * x_sum[None, :]
        acc += tl.sum(blk_val, axis=1)

    return acc


@triton.jit
def _quant_q4_gemv_kernel(
    x_ptr: tl.tensor,
    w_ptr: tl.tensor,
    out_ptr: tl.tensor,
    N: tl.tensor,
    K: tl.tensor,
    w_row_stride: tl.tensor,
    IS_Q4_1: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCKS_K: tl.constexpr,
) -> None:
    acc = _q4_matvec_rows(x_ptr, w_ptr, N, K, w_row_stride, IS_Q4_1, BLOCK_N, BLOCKS_K)
    n_offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    tl.store(out_ptr + n_offs, acc, mask=n_offs < N)


@triton.jit
def _quant_q4_gemm_kernel(
    x_ptr: tl.tensor,
    w_ptr: tl.tensor,
    out_ptr: tl.tensor,
    M: tl.tensor,
    N: tl.tensor,
    K: tl.tensor,
    x_stride_m: tl.tensor,
    w_row_stride: tl.tensor,
    out_stride_m: tl.tensor,
    IS_Q4_1: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    BLOCK_BYTES: tl.constexpr = 20 if IS_Q4_1 else 18
    QS_OFF: tl.constexpr = 4 if IS_Q4_1 else 2

    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    row_bases = w_ptr + n_offs.to(tl.int64) * w_row_stride
    j_offs = tl.arange(0, 16)
    num_k_blocks = K // 32
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for kb in range(0, num_k_blocks):
        k_base = kb * 32
        x_lo = tl.load(
            x_ptr + m_offs[:, None].to(tl.int64) * x_stride_m + (k_base + j_offs[None, :]),
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        x_hi = tl.load(
            x_ptr + m_offs[:, None].to(tl.int64) * x_stride_m + (k_base + 16 + j_offs[None, :]),
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        blk_ptrs = row_bases + kb * BLOCK_BYTES
        d = _load_fp16_from_u8(blk_ptrs, n_mask)
        qs = tl.load(blk_ptrs[:, None] + (QS_OFF + j_offs[None, :]), mask=n_mask[:, None], other=0)

        if IS_Q4_1:
            m_val = _load_fp16_from_u8(blk_ptrs + 2, n_mask)
            w_lo = (qs & 0x0F).to(tl.float32) * d[:, None] + m_val[:, None]
            w_hi = (qs >> 4).to(tl.float32) * d[:, None] + m_val[:, None]
        else:
            w_lo = ((qs & 0x0F).to(tl.float32) - 8.0) * d[:, None]
            w_hi = ((qs >> 4).to(tl.float32) - 8.0) * d[:, None]

        acc = tl.dot(x_lo, tl.trans(w_lo), acc=acc, input_precision="ieee")
        acc = tl.dot(x_hi, tl.trans(w_hi), acc=acc, input_precision="ieee")

    out_ptrs = out_ptr + m_offs[:, None].to(tl.int64) * out_stride_m + n_offs[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _quant_q8_0_gemv_kernel(
    x_ptr: tl.tensor,
    w_ptr: tl.tensor,
    out_ptr: tl.tensor,
    N: tl.tensor,
    K: tl.tensor,
    w_row_stride: tl.tensor,
    BLOCK_N: tl.constexpr,
    BLOCKS_K: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    row_bases = w_ptr + n_offs.to(tl.int64) * w_row_stride

    num_k_blocks = K // 32
    kb_offs = tl.arange(0, BLOCKS_K)
    q_offs = tl.arange(0, 32)
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for k_blk_base in range(0, num_k_blocks, BLOCKS_K):
        kb = k_blk_base + kb_offs
        kb_mask = kb < num_k_blocks
        blk_mask = n_mask[:, None] & kb_mask[None, :]
        blk_ptrs = row_bases[:, None] + kb[None, :].to(tl.int64) * 34

        d = _load_fp16_from_u8(blk_ptrs, blk_mask)
        qs = tl.load(blk_ptrs[:, :, None] + (2 + q_offs[None, None, :]), mask=blk_mask[:, :, None], other=0)
        q_f = qs.to(tl.int8, bitcast=True).to(tl.float32)

        x_blk = tl.load(
            x_ptr + (kb[:, None] * 32 + q_offs[None, :]),
            mask=kb_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        dot_q = tl.sum(q_f * x_blk[None, :, :], axis=2)
        acc += tl.sum(d * dot_q, axis=1)

    tl.store(out_ptr + n_offs, acc.to(out_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _quant_q8_0_gemm_kernel(
    x_ptr: tl.tensor,
    w_ptr: tl.tensor,
    out_ptr: tl.tensor,
    M: tl.tensor,
    N: tl.tensor,
    K: tl.tensor,
    x_stride_m: tl.tensor,
    w_row_stride: tl.tensor,
    out_stride_m: tl.tensor,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    row_bases = w_ptr + n_offs.to(tl.int64) * w_row_stride
    q_offs = tl.arange(0, 32)
    num_k_blocks = K // 32
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for kb in range(0, num_k_blocks):
        x_blk = tl.load(
            x_ptr + m_offs[:, None].to(tl.int64) * x_stride_m + (kb * 32 + q_offs[None, :]),
            mask=m_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        blk_ptrs = row_bases + kb * 34
        d = _load_fp16_from_u8(blk_ptrs, n_mask)
        qs = tl.load(blk_ptrs[:, None] + (2 + q_offs[None, :]), mask=n_mask[:, None], other=0)
        w_f = qs.to(tl.int8, bitcast=True).to(tl.float32) * d[:, None]
        acc = tl.dot(x_blk, tl.trans(w_f), acc=acc, input_precision="ieee")

    out_ptrs = out_ptr + m_offs[:, None].to(tl.int64) * out_stride_m + n_offs[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _quant_q6_k_gemv_kernel(
    x_ptr: tl.tensor,
    w_ptr: tl.tensor,
    out_ptr: tl.tensor,
    N: tl.tensor,
    K: tl.tensor,
    w_row_stride: tl.tensor,
    BLOCK_N: tl.constexpr,
) -> None:
    pid_n = tl.program_id(0)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < N
    row_bases = w_ptr + n_offs.to(tl.int64) * w_row_stride

    num_sb = K // 256
    l_offs = tl.arange(0, 32)
    is_offs = l_offs // 16
    acc = tl.zeros((BLOCK_N,), dtype=tl.float32)

    for sb in range(0, num_sb):
        blk_ptrs = row_bases + sb * 210
        d = _load_fp16_from_u8(blk_ptrs + 208, n_mask)
        for half in tl.static_range(2):
            ql_base = half * 64
            qh_base = 128 + half * 32
            sc_base = 192 + half * 8
            x_base = sb * 256 + half * 128

            ql_0 = tl.load(blk_ptrs[:, None] + (ql_base + l_offs[None, :]), mask=n_mask[:, None], other=0).to(tl.int32)
            ql_1 = tl.load(blk_ptrs[:, None] + (ql_base + 32 + l_offs[None, :]), mask=n_mask[:, None], other=0).to(
                tl.int32
            )
            qh_v = tl.load(blk_ptrs[:, None] + (qh_base + l_offs[None, :]), mask=n_mask[:, None], other=0).to(tl.int32)

            sc0 = (
                tl.load(blk_ptrs[:, None] + (sc_base + 0 + is_offs[None, :]), mask=n_mask[:, None], other=0)
                .to(tl.int8, bitcast=True)
                .to(tl.float32)
            )
            sc2 = (
                tl.load(blk_ptrs[:, None] + (sc_base + 2 + is_offs[None, :]), mask=n_mask[:, None], other=0)
                .to(tl.int8, bitcast=True)
                .to(tl.float32)
            )
            sc4 = (
                tl.load(blk_ptrs[:, None] + (sc_base + 4 + is_offs[None, :]), mask=n_mask[:, None], other=0)
                .to(tl.int8, bitcast=True)
                .to(tl.float32)
            )
            sc6 = (
                tl.load(blk_ptrs[:, None] + (sc_base + 6 + is_offs[None, :]), mask=n_mask[:, None], other=0)
                .to(tl.int8, bitcast=True)
                .to(tl.float32)
            )

            w1 = (d[:, None] * sc0) * (((ql_0 & 0x0F) | (((qh_v >> 0) & 3) << 4)) - 32).to(tl.float32)
            w2 = (d[:, None] * sc2) * (((ql_1 & 0x0F) | (((qh_v >> 2) & 3) << 4)) - 32).to(tl.float32)
            w3 = (d[:, None] * sc4) * (((ql_0 >> 4) | (((qh_v >> 4) & 3) << 4)) - 32).to(tl.float32)
            w4 = (d[:, None] * sc6) * (((ql_1 >> 4) | (((qh_v >> 6) & 3) << 4)) - 32).to(tl.float32)

            x1 = tl.load(x_ptr + x_base + 0 + l_offs).to(tl.float32)
            x2 = tl.load(x_ptr + x_base + 32 + l_offs).to(tl.float32)
            x3 = tl.load(x_ptr + x_base + 64 + l_offs).to(tl.float32)
            x4 = tl.load(x_ptr + x_base + 96 + l_offs).to(tl.float32)

            acc += tl.sum(
                w1 * x1[None, :] + w2 * x2[None, :] + w3 * x3[None, :] + w4 * x4[None, :],
                axis=1,
            )

    tl.store(out_ptr + n_offs, acc.to(out_ptr.dtype.element_ty), mask=n_mask)


@triton.jit
def _quant_q6_k_gemm_kernel(
    x_ptr: tl.tensor,
    w_ptr: tl.tensor,
    out_ptr: tl.tensor,
    M: tl.tensor,
    N: tl.tensor,
    K: tl.tensor,
    x_stride_m: tl.tensor,
    w_row_stride: tl.tensor,
    out_stride_m: tl.tensor,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    m_offs = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    n_offs = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = m_offs < M
    n_mask = n_offs < N

    row_bases = w_ptr + n_offs.to(tl.int64) * w_row_stride
    l_offs = tl.arange(0, 32)
    is_offs = l_offs // 16
    num_sb = K // 256
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)

    for sb in range(0, num_sb):
        blk_ptrs = row_bases + sb * 210
        d = _load_fp16_from_u8(blk_ptrs + 208, n_mask)
        for half in tl.static_range(2):
            ql_base = half * 64
            qh_base = 128 + half * 32
            sc_base = 192 + half * 8
            x_base = sb * 256 + half * 128

            ql_0 = tl.load(blk_ptrs[:, None] + (ql_base + l_offs[None, :]), mask=n_mask[:, None], other=0).to(tl.int32)
            ql_1 = tl.load(blk_ptrs[:, None] + (ql_base + 32 + l_offs[None, :]), mask=n_mask[:, None], other=0).to(
                tl.int32
            )
            qh_v = tl.load(blk_ptrs[:, None] + (qh_base + l_offs[None, :]), mask=n_mask[:, None], other=0).to(tl.int32)

            sc0 = (
                tl.load(blk_ptrs[:, None] + (sc_base + 0 + is_offs[None, :]), mask=n_mask[:, None], other=0)
                .to(tl.int8, bitcast=True)
                .to(tl.float32)
            )
            w1 = (d[:, None] * sc0) * (((ql_0 & 0x0F) | (((qh_v >> 0) & 3) << 4)) - 32).to(tl.float32)
            x1 = tl.load(
                x_ptr + m_offs[:, None].to(tl.int64) * x_stride_m + (x_base + 0 + l_offs[None, :]),
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(x1, tl.trans(w1), acc=acc, input_precision="ieee")

            sc2 = (
                tl.load(blk_ptrs[:, None] + (sc_base + 2 + is_offs[None, :]), mask=n_mask[:, None], other=0)
                .to(tl.int8, bitcast=True)
                .to(tl.float32)
            )
            w2 = (d[:, None] * sc2) * (((ql_1 & 0x0F) | (((qh_v >> 2) & 3) << 4)) - 32).to(tl.float32)
            x2 = tl.load(
                x_ptr + m_offs[:, None].to(tl.int64) * x_stride_m + (x_base + 32 + l_offs[None, :]),
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(x2, tl.trans(w2), acc=acc, input_precision="ieee")

            sc4 = (
                tl.load(blk_ptrs[:, None] + (sc_base + 4 + is_offs[None, :]), mask=n_mask[:, None], other=0)
                .to(tl.int8, bitcast=True)
                .to(tl.float32)
            )
            w3 = (d[:, None] * sc4) * (((ql_0 >> 4) | (((qh_v >> 4) & 3) << 4)) - 32).to(tl.float32)
            x3 = tl.load(
                x_ptr + m_offs[:, None].to(tl.int64) * x_stride_m + (x_base + 64 + l_offs[None, :]),
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(x3, tl.trans(w3), acc=acc, input_precision="ieee")

            sc6 = (
                tl.load(blk_ptrs[:, None] + (sc_base + 6 + is_offs[None, :]), mask=n_mask[:, None], other=0)
                .to(tl.int8, bitcast=True)
                .to(tl.float32)
            )
            w4 = (d[:, None] * sc6) * (((ql_1 >> 4) | (((qh_v >> 6) & 3) << 4)) - 32).to(tl.float32)
            x4 = tl.load(
                x_ptr + m_offs[:, None].to(tl.int64) * x_stride_m + (x_base + 96 + l_offs[None, :]),
                mask=m_mask[:, None],
                other=0.0,
            ).to(tl.float32)
            acc = tl.dot(x4, tl.trans(w4), acc=acc, input_precision="ieee")

    out_ptrs = out_ptr + m_offs[:, None].to(tl.int64) * out_stride_m + n_offs[None, :]
    tl.store(out_ptrs, acc.to(out_ptr.dtype.element_ty), mask=m_mask[:, None] & n_mask[None, :])


def _resolve_out_dtype(x: torch.Tensor, out_dtype: torch.dtype | None) -> torch.dtype:
    target = x.dtype if out_dtype is None else out_dtype
    if target not in (torch.bfloat16, torch.float16, torch.float32):
        raise ValueError(f"Unsupported output dtype: {target}. Expected bfloat16, float16, or float32.")
    return target


def triton_quant_linear(
    x: torch.Tensor,
    w: QuantTensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute ``x @ W^T`` on CUDA using Triton quantized kernels with ``FP32`` accumulation."""
    if not x.is_cuda:
        raise ValueError(f"triton_quant_linear requires CUDA activations, got device={x.device}.")
    if w.device != x.device:
        raise ValueError(f"Device mismatch: x is on {x.device}, weight is on {w.device}.")
    if w.quant_type == QuantType.Q5_0:
        raise ValueError("Q5_0 weights must be folded into Q8_0 via fold_q5_0_to_q8_0 before GPU execution.")
    if w.quant_type not in GPU_QUANT_TYPES:
        raise ValueError(f"Unsupported GPU quant_type: {w.quant_type!r}.")
    if x.ndim < 1 or int(x.shape[-1]) != w.in_features:
        raise ValueError(f"Expected x.shape[-1] == {w.in_features}, got shape {tuple(x.shape)}.")

    target_dtype = _resolve_out_dtype(x, out_dtype)
    lead_shape = tuple(int(d) for d in x.shape[:-1])
    x_2d = x.reshape(-1, w.in_features).contiguous()
    m = int(x_2d.shape[0])
    n = w.out_features
    k = w.in_features

    out_2d = torch.empty((m, n), dtype=target_dtype, device=x.device)
    if m == 0:
        return out_2d.reshape(*lead_shape, n)

    if w.quant_type in (QuantType.Q4_0, QuantType.Q4_1):
        is_q4_1 = w.quant_type == QuantType.Q4_1
        if m == 1:
            block_n = 8
            grid_gemv = (triton.cdiv(n, block_n),)
            _quant_q4_gemv_kernel[grid_gemv](
                x_2d,
                w.data,
                out_2d,
                n,
                k,
                w.bytes_per_row,
                IS_Q4_1=is_q4_1,
                BLOCK_N=block_n,
                BLOCKS_K=4,
            )
        else:
            block_m, block_n = 16, 32
            grid_gemm = (triton.cdiv(m, block_m), triton.cdiv(n, block_n))
            _quant_q4_gemm_kernel[grid_gemm](
                x_2d,
                w.data,
                out_2d,
                m,
                n,
                k,
                x_2d.stride(0),
                w.bytes_per_row,
                out_2d.stride(0),
                IS_Q4_1=is_q4_1,
                BLOCK_M=block_m,
                BLOCK_N=block_n,
            )
        return out_2d.reshape(*lead_shape, n)

    if w.quant_type == QuantType.Q8_0:
        if m == 1:
            block_n = 8
            _quant_q8_0_gemv_kernel[(triton.cdiv(n, block_n),)](
                x_2d,
                w.data,
                out_2d,
                n,
                k,
                w.bytes_per_row,
                BLOCK_N=block_n,
                BLOCKS_K=4,
            )
        else:
            block_m, block_n = 16, 32
            _quant_q8_0_gemm_kernel[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
                x_2d,
                w.data,
                out_2d,
                m,
                n,
                k,
                x_2d.stride(0),
                w.bytes_per_row,
                out_2d.stride(0),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
            )
        return out_2d.reshape(*lead_shape, n)

    if w.quant_type == QuantType.Q6_K:
        if m == 1:
            block_n = 8
            _quant_q6_k_gemv_kernel[(triton.cdiv(n, block_n),)](
                x_2d,
                w.data,
                out_2d,
                n,
                k,
                w.bytes_per_row,
                BLOCK_N=block_n,
            )
        else:
            block_m, block_n = 16, 32
            _quant_q6_k_gemm_kernel[(triton.cdiv(m, block_m), triton.cdiv(n, block_n))](
                x_2d,
                w.data,
                out_2d,
                m,
                n,
                k,
                x_2d.stride(0),
                w.bytes_per_row,
                out_2d.stride(0),
                BLOCK_M=block_m,
                BLOCK_N=block_n,
            )
        return out_2d.reshape(*lead_shape, n)

    raise ValueError(f"Unsupported GPU quant_type: {w.quant_type!r}.")


@triton.jit
def _deltanet_scan_kernel(
    q: tl.tensor,
    k: tl.tensor,
    v: tl.tensor,
    log_decay: tl.tensor,
    beta: tl.tensor,
    state: tl.tensor,
    out: tl.tensor,
    steps: tl.tensor,
    HEADS: tl.constexpr,
    DIM_K: tl.constexpr,
    DIM_V: tl.constexpr,
    BLOCK_K: tl.constexpr,
    BLOCK_V: tl.constexpr,
) -> None:
    # Every value column of a head's state updates independently, so one program owns BLOCK_V columns.
    head = tl.program_id(0)
    k_offs = tl.arange(0, BLOCK_K)
    v_offs = tl.program_id(1) * BLOCK_V + tl.arange(0, BLOCK_V)
    k_mask, v_mask = k_offs < DIM_K, v_offs < DIM_V
    state_ptrs = state + head * DIM_K * DIM_V + k_offs[:, None] * DIM_V + v_offs[None, :]
    r = tl.load(state_ptrs, mask=k_mask[:, None] & v_mask[None, :], other=0.0)
    for t in range(steps):
        row = t * HEADS + head
        k_t = tl.load(k + row * DIM_K + k_offs, mask=k_mask, other=0.0)
        r = r * tl.exp(tl.load(log_decay + row))
        v_t = tl.load(v + row * DIM_V + v_offs, mask=v_mask, other=0.0)
        delta = (v_t - tl.sum(r * k_t[:, None], axis=0)) * tl.load(beta + row)
        r = r + k_t[:, None] * delta[None, :]
        q_t = tl.load(q + row * DIM_K + k_offs, mask=k_mask, other=0.0)
        tl.store(out + row * DIM_V + v_offs, tl.sum(r * q_t[:, None], axis=0), mask=v_mask)
    tl.store(state_ptrs, r, mask=k_mask[:, None] & v_mask[None, :])


def triton_deltanet_scan(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    log_decay: torch.Tensor,
    beta: torch.Tensor,
    state: torch.Tensor,
) -> torch.Tensor:
    """Run the gated delta-rule recurrence over ``(steps, heads, dim)`` inputs and update ``state`` in place.

    All tensors are CUDA ``float32``; ``state`` is ``(heads, dim_k, dim_v)``.
    """
    steps, heads, dim_k = q.shape
    dim_v = v.shape[-1]
    inputs = (q, k, v, log_decay, beta, state)
    if any(not t.is_cuda or t.dtype != torch.float32 for t in inputs):
        raise ValueError("DeltaNet scan expects float32 CUDA tensors.")
    if k.shape != q.shape or v.shape[:2] != (steps, heads) or state.shape != (heads, dim_k, dim_v):
        raise ValueError("DeltaNet scan shapes do not agree.")
    if log_decay.shape != (steps, heads) or beta.shape != (steps, heads) or not state.is_contiguous():
        raise ValueError("Expected one decay and beta per step and head, and a contiguous state.")
    out = torch.empty_like(v, memory_format=torch.contiguous_format)
    block_v = 16
    _deltanet_scan_kernel[(heads, triton.cdiv(dim_v, block_v))](
        q.contiguous(),
        k.contiguous(),
        v.contiguous(),
        log_decay.contiguous(),
        beta.contiguous(),
        state,
        out,
        steps,
        HEADS=heads,
        DIM_K=dim_k,
        DIM_V=dim_v,
        BLOCK_K=triton.next_power_of_2(dim_k),
        BLOCK_V=block_v,
    )
    return out


@triton.jit
def _indexed_expert_matvec(
    x: tl.tensor,
    bank: tl.tensor,
    staging: tl.tensor,
    slots: tl.tensor,
    weights: tl.tensor,
    out: tl.tensor,
    bank_count: tl.tensor,
    bank_stride: tl.tensor,
    staging_stride: tl.tensor,
    head: tl.tensor,
    HIDDEN: tl.constexpr,
    INTERMEDIATE: tl.constexpr,
    UP_OFFSET: tl.constexpr,
    DOWN_OFFSET: tl.constexpr,
    DOWN_ROW_BYTES: tl.constexpr,
    Q4_1_DOWN: tl.constexpr,
    DOWN: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    route = tl.program_id(1)
    slot = tl.load(slots + route).to(tl.int64)
    if slot < bank_count:
        base = bank + slot * bank_stride
    else:
        base = staging + (slot - bank_count) * staging_stride
    base += head

    rows = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    if DOWN:
        y = _q4_matvec_rows(
            x + route * INTERMEDIATE, base + DOWN_OFFSET, HIDDEN, INTERMEDIATE, DOWN_ROW_BYTES, Q4_1_DOWN, BLOCK_N, 4
        )
        tl.store(out + route * HIDDEN + rows, y * tl.load(weights + route), mask=rows < HIDDEN)
    else:
        gate = _q4_matvec_rows(x, base, INTERMEDIATE, HIDDEN, HIDDEN // 32 * 18, False, BLOCK_N, 4)
        up = _q4_matvec_rows(x, base + UP_OFFSET, INTERMEDIATE, HIDDEN, HIDDEN // 32 * 18, False, BLOCK_N, 4)
        tl.store(out + route * INTERMEDIATE + rows, gate * tl.sigmoid(gate) * up, mask=rows < INTERMEDIATE)


def triton_moe_decode(
    x: torch.Tensor,
    bank: torch.Tensor,
    staging: torch.Tensor,
    slot_ids: torch.Tensor,
    route_weights: torch.Tensor,
    layout: ExpertSlotLayout,
    down_quant_type: QuantType,
    *,
    head_offset: int = 0,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return one token's float64-accumulated routed sum. Slot IDs address bank rows followed by staging rows.

    Each pool is a 2D uint8 tensor with one packed Expert slot per row. Pass the down format and the head offset
    (the matrices' offset within their page on disk, see ``ExpertSlotLayout``) of the current layer. Either pool
    may have zero rows.
    """
    if not 0 <= head_offset < PAGE_BYTES:
        raise ValueError(f"head_offset must be in [0, {PAGE_BYTES}), got {head_offset}.")
    h, i = layout.hidden_size, layout.intermediate_size
    down_row = layout.down_row_bytes(down_quant_type)
    if not x.is_cuda or x.shape != (h,) or not x.is_floating_point():
        raise ValueError("Expected one floating-point CUDA token matching the layout's hidden size.")
    for pool in (bank, staging):
        if pool.device != x.device or pool.dtype != torch.uint8 or pool.ndim != 2:
            raise ValueError("Expected a 2D uint8 slot pool on the activation device.")
        if pool.shape[1] != layout.slot_bytes or pool.stride(1) != 1:
            raise ValueError("Pool rows must contain contiguous bytes matching the slot layout.")
    if slot_ids.ndim != 1 or slot_ids.shape != route_weights.shape:
        raise ValueError("Expected one slot ID and weight per route.")
    if slot_ids.device != x.device or route_weights.device != x.device:
        raise ValueError("Slot IDs and weights must be on the activation device.")
    if slot_ids.dtype not in (torch.int32, torch.int64) or not route_weights.is_floating_point():
        raise ValueError("Expected integer slot IDs and floating-point route weights.")
    routes = slot_ids.numel()
    if not routes:
        return torch.zeros_like(x, dtype=out_dtype)
    slots = slot_ids.contiguous()
    torch._assert_async(((slots >= 0) & (slots < len(bank) + len(staging))).all(), "Expert slot ID out of range.")
    weights = route_weights.float().contiguous()
    hidden = torch.empty((routes, i), device=x.device, dtype=torch.float32)
    weighted = torch.empty((routes, h), device=x.device, dtype=torch.float32)
    for down, activations, dst in ((False, x.contiguous(), hidden), (True, hidden, weighted)):
        _indexed_expert_matvec[(triton.cdiv(dst.shape[1], 8), routes)](
            activations,
            bank,
            staging,
            slots,
            weights,
            dst,
            len(bank),
            bank.stride(0),
            staging.stride(0),
            head_offset,
            h,
            i,
            layout.up_offset,
            layout.down_offset,
            down_row,
            down_quant_type == QuantType.Q4_1,
            down,
            8,
        )
    return weighted.double().sum(dim=0).to(out_dtype)


@dataclass(frozen=True)
class ExpertBatch:
    """A bank or staging slot and the tokens routed to it in this prefill chunk."""

    slot: torch.Tensor
    token_ids: torch.Tensor
    route_weights: torch.Tensor


def triton_moe_prefill(
    x: torch.Tensor,
    batches: Iterable[ExpertBatch],
    layout: ExpertSlotLayout,
    down_quant_type: QuantType,
    *,
    head_offset: int = 0,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Accumulate a routed sum in float64, consuming one resident or streamed expert batch at a time.

    ``head_offset`` is the layer's head offset: where, within its region of the slot, each matrix starts.
    """
    if not 0 <= head_offset < PAGE_BYTES:
        raise ValueError(f"head_offset must be in [0, {PAGE_BYTES}), got {head_offset}.")
    h, i = layout.hidden_size, layout.intermediate_size
    if not x.is_cuda or x.ndim != 2 or x.shape[1] != h or not x.is_floating_point():
        raise ValueError("Expected a floating-point CUDA matrix of tokens matching the layout's hidden size.")
    out = torch.zeros_like(x, dtype=torch.float64)
    for batch in batches:
        slot, rows, weights = batch.slot, batch.token_ids, batch.route_weights
        if slot.shape != (layout.slot_bytes,) or slot.dtype != torch.uint8 or not slot.is_contiguous():
            raise ValueError("Expected a contiguous packed uint8 Expert slot.")
        if any(t.device != x.device for t in (slot, rows, weights)):
            raise ValueError("Slot, token IDs and weights must be on the activation device.")
        if rows.ndim != 1 or rows.shape != weights.shape or rows.dtype not in (torch.int32, torch.int64):
            raise ValueError("Expected one integer token ID and weight per routed row.")
        if not weights.is_floating_point():
            raise ValueError("Expected floating-point route weights.")
        if not rows.numel():
            continue

        gate_raw, up_raw, down_raw = layout.matrices(slot, head_offset, down_quant_type)
        gate = QuantTensor.from_raw(gate_raw, layout.gate_quant_type, i, h)
        up = QuantTensor.from_raw(up_raw, layout.up_quant_type, i, h)
        down = QuantTensor.from_raw(down_raw, down_quant_type, h, i)
        tokens = x.index_select(0, rows)
        g = triton_quant_linear(tokens, gate, out_dtype=torch.float32)
        u = triton_quant_linear(tokens, up, out_dtype=torch.float32)
        y = triton_quant_linear(torch.nn.functional.silu(g) * u, down, out_dtype=torch.float32)
        out.index_add_(0, rows, (y * weights.float()[:, None]).double())
    return out.to(out_dtype)
