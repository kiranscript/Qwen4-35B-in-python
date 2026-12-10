"""Triton GPU kernels for quantized linear layers, indexed MoE decode, and batched MoE prefill."""

from __future__ import annotations

from collections.abc import Sequence

import torch
import triton
import triton.language as tl

from .quant import ExpertSlotLayout, QuantTensor, QuantType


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


# Per format: the one-row kernel, the many-rows kernel, and the constants each takes besides its block sizes.
_Q4_0 = {"IS_Q4_1": False}
_Q4_1 = {"IS_Q4_1": True}
_LINEAR_KERNELS = {
    QuantType.Q4_0: (_quant_q4_gemv_kernel, {**_Q4_0, "BLOCKS_K": 4}, _quant_q4_gemm_kernel, _Q4_0),
    QuantType.Q4_1: (_quant_q4_gemv_kernel, {**_Q4_1, "BLOCKS_K": 4}, _quant_q4_gemm_kernel, _Q4_1),
    QuantType.Q8_0: (_quant_q8_0_gemv_kernel, {"BLOCKS_K": 4}, _quant_q8_0_gemm_kernel, {}),
    QuantType.Q6_K: (_quant_q6_k_gemv_kernel, {}, _quant_q6_k_gemm_kernel, {}),
}


def triton_quant_linear(
    x: torch.Tensor,
    w: QuantTensor,
    *,
    out_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Compute ``x @ W^T`` on CUDA using Triton quantized kernels with ``FP32`` accumulation."""
    lead_shape = x.shape[:-1]
    x_2d = x.reshape(-1, w.in_features).contiguous()
    m, n, k = x_2d.shape[0], w.out_features, w.in_features
    out_2d = torch.empty((m, n), dtype=x.dtype if out_dtype is None else out_dtype, device=x.device)
    gemv, gemv_args, gemm, gemm_args = _LINEAR_KERNELS[w.quant_type]
    if m == 1:
        gemv[(triton.cdiv(n, 8),)](x_2d, w.data, out_2d, n, k, w.bytes_per_row, BLOCK_N=8, **gemv_args)
    elif m:
        gemm[(triton.cdiv(m, 16), triton.cdiv(n, 32))](
            x_2d, w.data, out_2d, m, n, k, x_2d.stride(0), w.bytes_per_row, out_2d.stride(0),
            BLOCK_M=16, BLOCK_N=32, **gemm_args,
        )  # fmt: skip
    return out_2d.reshape(*lead_shape, n)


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
    slots: tl.tensor,
    weights: tl.tensor,
    out: tl.tensor,
    bank_stride: tl.tensor,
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
    base = bank + tl.load(slots + route).to(tl.int64) * bank_stride + head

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
    slot_ids: torch.Tensor,
    route_weights: torch.Tensor,
    layout: ExpertSlotLayout,
    down_quant_type: QuantType,
    *,
    head_offset: int = 0,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return one token's float64-accumulated routed sum.

    ``bank`` is a 2D uint8 tensor with one packed Expert slot per row, and ``slot_ids`` picks the rows. Pass the down
    format and the head offset (the matrices' offset within their page on disk, see ``ExpertSlotLayout``) of the
    current layer.
    """
    h, i = layout.hidden_size, layout.intermediate_size
    routes = slot_ids.numel()
    slots = slot_ids.contiguous()
    weights = route_weights.float().contiguous()
    hidden = torch.empty((routes, i), device=x.device, dtype=torch.float32)
    weighted = torch.empty((routes, h), device=x.device, dtype=torch.float32)
    for down, activations, dst in ((False, x.contiguous(), hidden), (True, hidden, weighted)):
        _indexed_expert_matvec[(triton.cdiv(dst.shape[1], 8), routes)](
            activations,
            bank,
            slots,
            weights,
            dst,
            bank.stride(0),
            head_offset,
            h,
            i,
            layout.up_offset,
            layout.down_offset,
            layout.down_row_bytes(down_quant_type),
            down_quant_type == QuantType.Q4_1,
            down,
            8,
        )
    return weighted.double().sum(dim=0).to(out_dtype)


@triton.jit
def _prefill_dequant_q4(
    w_row_ptrs: tl.tensor, kb: tl.tensor, n_mask: tl.tensor, j_offs: tl.tensor, IS_Q4_1: tl.constexpr
) -> tuple[tl.tensor, tl.tensor]:
    """The low and high nibble halves of block ``kb`` of each weight row, dequantized to float32."""
    BLOCK_BYTES: tl.constexpr = 20 if IS_Q4_1 else 18
    QS_OFF: tl.constexpr = 4 if IS_Q4_1 else 2
    blk_ptrs = w_row_ptrs + kb * BLOCK_BYTES
    d = _load_fp16_from_u8(blk_ptrs, n_mask)
    qs = tl.load(blk_ptrs[:, None] + (QS_OFF + j_offs[None, :]), mask=n_mask[:, None], other=0)
    if IS_Q4_1:
        m_val = _load_fp16_from_u8(blk_ptrs + 2, n_mask)
        return (qs & 0x0F).to(tl.float32) * d[:, None] + m_val[:, None], (qs >> 4).to(tl.float32) * d[:, None] + m_val[
            :, None
        ]
    return ((qs & 0x0F).to(tl.float32) - 8.0) * d[:, None], ((qs >> 4).to(tl.float32) - 8.0) * d[:, None]


@triton.jit
def _prefill_gate_up_kernel(
    x: tl.tensor,
    bank: tl.tensor,
    tiles: tl.tensor,
    route_ids: tl.tensor,
    hidden: tl.tensor,
    bank_stride: tl.tensor,
    x_stride: tl.tensor,
    head: tl.tensor,
    HIDDEN: tl.constexpr,
    INTERMEDIATE: tl.constexpr,
    UP_OFFSET: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """``silu(x @ gate^T) * (x @ up^T)`` for one tile of up to BLOCK_M routes of one expert."""
    tile = tl.program_id(1)
    slot = tl.load(tiles + tile * 3).to(tl.int64)
    row0 = tl.load(tiles + tile * 3 + 1)
    rows = tl.load(tiles + tile * 3 + 2)
    base = bank + slot * bank_stride + head

    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < rows
    tokens = tl.load(route_ids + row0 + m_offs, mask=m_mask, other=0) // TOP_K
    x_rows = x + tokens[:, None].to(tl.int64) * x_stride
    n_offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < INTERMEDIATE
    gate_rows = base + n_offs.to(tl.int64) * (HIDDEN // 32 * 18)
    up_rows = gate_rows + UP_OFFSET
    j_offs = tl.arange(0, 16)
    gate = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    up = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, HIDDEN // 32):
        x_lo = tl.load(x_rows + (kb * 32 + j_offs[None, :]), mask=m_mask[:, None], other=0.0).to(tl.float32)
        x_hi = tl.load(x_rows + (kb * 32 + 16 + j_offs[None, :]), mask=m_mask[:, None], other=0.0).to(tl.float32)
        w_lo, w_hi = _prefill_dequant_q4(gate_rows, kb, n_mask, j_offs, False)
        gate = tl.dot(x_lo, tl.trans(w_lo), acc=gate, input_precision="ieee")
        gate = tl.dot(x_hi, tl.trans(w_hi), acc=gate, input_precision="ieee")
        w_lo, w_hi = _prefill_dequant_q4(up_rows, kb, n_mask, j_offs, False)
        up = tl.dot(x_lo, tl.trans(w_lo), acc=up, input_precision="ieee")
        up = tl.dot(x_hi, tl.trans(w_hi), acc=up, input_precision="ieee")
    out_ptrs = hidden + (row0 + m_offs[:, None]).to(tl.int64) * INTERMEDIATE + n_offs[None, :]
    tl.store(out_ptrs, gate * tl.sigmoid(gate) * up, mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _prefill_down_kernel(
    hidden: tl.tensor,
    bank: tl.tensor,
    tiles: tl.tensor,
    route_weights: tl.tensor,
    routed: tl.tensor,
    bank_stride: tl.tensor,
    head: tl.tensor,
    HIDDEN: tl.constexpr,
    INTERMEDIATE: tl.constexpr,
    DOWN_OFFSET: tl.constexpr,
    DOWN_ROW_BYTES: tl.constexpr,
    Q4_1_DOWN: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
) -> None:
    """``route_weight * (hidden @ down^T)`` for one tile of up to BLOCK_M routes of one expert."""
    tile = tl.program_id(1)
    slot = tl.load(tiles + tile * 3).to(tl.int64)
    row0 = tl.load(tiles + tile * 3 + 1)
    rows = tl.load(tiles + tile * 3 + 2)
    base = bank + slot * bank_stride + head + DOWN_OFFSET

    m_offs = tl.arange(0, BLOCK_M)
    m_mask = m_offs < rows
    h_rows = hidden + (row0 + m_offs[:, None]).to(tl.int64) * INTERMEDIATE
    n_offs = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    n_mask = n_offs < HIDDEN
    down_rows = base + n_offs.to(tl.int64) * DOWN_ROW_BYTES
    j_offs = tl.arange(0, 16)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for kb in range(0, INTERMEDIATE // 32):
        x_lo = tl.load(h_rows + (kb * 32 + j_offs[None, :]), mask=m_mask[:, None], other=0.0)
        x_hi = tl.load(h_rows + (kb * 32 + 16 + j_offs[None, :]), mask=m_mask[:, None], other=0.0)
        w_lo, w_hi = _prefill_dequant_q4(down_rows, kb, n_mask, j_offs, Q4_1_DOWN)
        acc = tl.dot(x_lo, tl.trans(w_lo), acc=acc, input_precision="ieee")
        acc = tl.dot(x_hi, tl.trans(w_hi), acc=acc, input_precision="ieee")
    weight = tl.load(route_weights + row0 + m_offs, mask=m_mask, other=0.0)
    out_ptrs = routed + (row0 + m_offs[:, None]).to(tl.int64) * HIDDEN + n_offs[None, :]
    tl.store(out_ptrs, acc * weight[:, None], mask=m_mask[:, None] & n_mask[None, :])


@triton.jit
def _prefill_sum_routes_kernel(
    routed: tl.tensor,
    route_of: tl.tensor,
    out: tl.tensor,
    HIDDEN: tl.constexpr,
    TOP_K: tl.constexpr,
    BLOCK_H: tl.constexpr,
) -> None:
    """Add each token's routed rows to its float64 row of ``out`` in route order, so timing never changes the sum."""
    token = tl.program_id(0)
    h_offs = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    h_mask = h_offs < HIDDEN
    acc = tl.zeros((BLOCK_H,), dtype=tl.float64)
    for k in range(TOP_K):
        row = tl.load(route_of + token * TOP_K + k)
        if row >= 0:
            acc += tl.load(routed + row.to(tl.int64) * HIDDEN + h_offs, mask=h_mask, other=0.0).to(tl.float64)
    out_ptrs = out + token.to(tl.int64) * HIDDEN + h_offs
    tl.store(out_ptrs, tl.load(out_ptrs, mask=h_mask, other=0.0) + acc, mask=h_mask)


PREFILL_BLOCK_M = 16
PREFILL_BLOCK_N = 64


def triton_moe_prefill(
    x: torch.Tensor,
    bank: torch.Tensor,
    slot_ids: Sequence[int],
    route_counts: Sequence[int],
    route_ids: torch.Tensor,
    route_weights: torch.Tensor,
    layout: ExpertSlotLayout,
    down_quant_type: QuantType,
    *,
    top_k: int,
    head_offset: int = 0,
    out: torch.Tensor | None = None,
    out_dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Run several experts over the tokens routed to them, in one indexed launch per matrix, and sum per token.

    ``slot_ids[e]`` is expert ``e``'s row of ``bank`` (as in :func:`triton_moe_decode`) and
    ``route_counts[e]`` how many routes it serves. ``route_ids`` and ``route_weights`` hold those routes grouped
    by expert in that order; a route ID is ``token * top_k + k`` for the token's k-th choice. The routed sum is
    accumulated in float64, per token in route order, and added into ``out`` when given.
    """
    h, i = layout.hidden_size, layout.intermediate_size
    routes = sum(route_counts)
    result = torch.zeros(x.shape, dtype=torch.float64, device=x.device) if out is None else out
    if routes:
        tiles, start = [], 0
        for slot, count in zip(slot_ids, route_counts, strict=True):
            tiles += [
                (slot, row0, min(PREFILL_BLOCK_M, start + count - row0))
                for row0 in range(start, start + count, PREFILL_BLOCK_M)
            ]
            start += count
        tile_table = torch.tensor(tiles, dtype=torch.int32).to(x.device)
        weights = route_weights.float().contiguous()
        hidden = torch.empty((routes, i), dtype=torch.float32, device=x.device)
        routed = torch.empty((routes, h), dtype=torch.float32, device=x.device)
        route_of = torch.full((x.shape[0] * top_k,), -1, dtype=torch.int32, device=x.device)
        route_of[route_ids.long()] = torch.arange(routes, dtype=torch.int32, device=x.device)
        _prefill_gate_up_kernel[(triton.cdiv(i, PREFILL_BLOCK_N), len(tiles))](
            x, bank, tile_table, route_ids, hidden, bank.stride(0), x.stride(0), head_offset,
            h, i, layout.up_offset, top_k, PREFILL_BLOCK_M, PREFILL_BLOCK_N,
        )  # fmt: skip
        _prefill_down_kernel[(triton.cdiv(h, PREFILL_BLOCK_N), len(tiles))](
            hidden, bank, tile_table, weights, routed, bank.stride(0), head_offset,
            h, i, layout.down_offset, layout.down_row_bytes(down_quant_type),
            down_quant_type == QuantType.Q4_1, PREFILL_BLOCK_M, PREFILL_BLOCK_N,
        )  # fmt: skip
        _prefill_sum_routes_kernel[(x.shape[0], triton.cdiv(h, 256))](routed, route_of, result, h, top_k, 256)
    return result if out is not None else result.to(out_dtype)
