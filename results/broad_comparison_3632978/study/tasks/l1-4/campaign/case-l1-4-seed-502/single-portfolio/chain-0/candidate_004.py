# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0 (the "License");
# This file implements a two-stage matrix-vector multiplication in Triton
# using a split-K reduction for improved parallelism and register usage.
# This variant sets num_chunks=4 (from 8), keeping BLOCK_M=128, BLOCK_K=256.

import triton
import triton.language as tl
import torch

# First kernel: compute partial sums over K-slices, writing to workspace
@triton.jit
def matvec_partial_kernel(
    a_ptr, b_ptr, partial_ptr,
    M, K, K_CHUNK, num_chunks,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_pm, stride_pc,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_chunk = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)

    # Chunk range in K for this program
    k_start = pid_chunk * K_CHUNK
    k_end = tl.minimum(k_start + K_CHUNK, K)
    K_RANGE = k_end - k_start

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # Loop over K_CHUNK in BLOCK_K tiles
    for k0 in tl.range(0, K_RANGE, BLOCK_K):
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < k_end
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)

    # Write partial result [M] for this chunk
    p_ptrs = partial_ptr + offs_m * stride_pm + pid_chunk * stride_pc
    tl.store(p_ptrs, acc, mask=m_mask)

# Second kernel: sum partials across chunks for each row
@triton.jit
def matvec_reduce_kernel(
    partial_ptr, out_ptr,
    M, num_chunks,
    stride_pm, stride_pc,
    stride_outm, stride_outn,
    BLOCK_M: tl.constexpr
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    # sum over the chunk dimension
    for c in range(0, num_chunks):
        p_ptrs = partial_ptr + offs_m * stride_pm + c * stride_pc
        part = tl.load(p_ptrs, mask=m_mask, other=0.0)
        acc += part
    # store as bfloat16
    out_ptrs = out_ptr + offs_m * stride_outm + 0 * stride_outn
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask)


def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Matrix-vector multiply with split-K reduction and two Triton kernels.
    Args:
        A: [M, K] bfloat16 CUDA tensor
        B: [K, 1] bfloat16 CUDA tensor
    Returns:
        C: [M, 1] bfloat16 CUDA tensor
    """
    if not A.is_cuda or not B.is_cuda:
        raise ValueError("A and B must be CUDA tensors.")
    if A.dtype != torch.bfloat16 or B.dtype != torch.bfloat16:
        raise ValueError("A and B must be torch.bfloat16 tensors.")
    if A.ndim != 2:
        raise ValueError("A must be 2D [M, K].")
    M, K = A.shape
    if B.ndim == 1:
        if B.shape[0] != K:
            raise ValueError(f"B (1D) shape {tuple(B.shape)} incompatible with K={K}")
        Bv = B.view(K, 1)
    elif B.ndim == 2:
        if B.shape[0] != K or B.shape[1] != 1:
            raise ValueError(f"B must be [K, 1], got {tuple(B.shape)}")
        Bv = B
    else:
        raise ValueError("B must be 1D [K] or 2D [K, 1].")

    # Split K into fewer chunks for reduced workspace/DRAM: num_chunks=4
    num_chunks = 4
    K_CHUNK = (K + num_chunks - 1) // num_chunks

    # Partial buffer: [M, num_chunks], float32
    partials = torch.empty((M, num_chunks), device=A.device, dtype=torch.float32)
    # Output buffer: [M, 1], bfloat16
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)

    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_pc = partials.stride()
    stride_cm, stride_cn = C.stride()

    BLOCK_M = 128
    BLOCK_K = 256

    grid0 = (triton.cdiv(M, BLOCK_M), num_chunks)
    matvec_partial_kernel[grid0](
        A,
        Bv,
        partials,
        M,
        K,
        K_CHUNK,
        num_chunks,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_pm,
        stride_pc,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=2
    )

    grid1 = (triton.cdiv(M, BLOCK_M),)
    matvec_reduce_kernel[grid1](
        partials,
        C,
        M,
        num_chunks,
        stride_pm,
        stride_pc,
        stride_cm,  # output strides
        stride_cn,
        BLOCK_M=BLOCK_M,
        num_warps=4,
        num_stages=1
    )
    return C
