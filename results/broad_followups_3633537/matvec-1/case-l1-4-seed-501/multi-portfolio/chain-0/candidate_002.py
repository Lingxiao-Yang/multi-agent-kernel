# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0.
#
# Matrix-vector multiplication in Triton: C = A @ B
# Implements: M=2048, K=1048576, A:[M,K] (bf16), B:[K,1] (bf16), C:[M,1] (bf16)
# Assigns one row per program (BLOCK_M=1), maximizing grid size and contiguous output writes.
# Each program loops over K in BLOCK_K chunks (BLOCK_K=2048 for balance).
# This version repairs the accumulator shape: acc is a scalar float32, not a (1,) block.

import triton
import triton.language as tl
import torch

@triton.jit
def _matvec_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_K: tl.constexpr,
):
    # Each program computes a single row (m)
    pid_m = tl.program_id(0)
    offs_m = pid_m
    m_mask = offs_m < M

    acc = 0.0  # float32 scalar accumulator
    # Loop over K in BLOCK_K tiles
    for k0 in tl.range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        # Compute pointers for this row and chunk of K
        a_ptrs = a_ptr + offs_m * stride_am + offs_k * stride_ak
        b_ptrs = b_ptr + offs_k * stride_bk
        # Load A[m, offs_k] and B[offs_k, 0] as [BLOCK_K], mask OOB
        a = tl.load(a_ptrs, mask=k_mask, other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b)
    # Store result for row m (scalar)
    c_ptrs = c_ptr + offs_m * stride_cm + 0 * stride_cn
    tl.store(c_ptrs, tl.float32_to_bf16(acc), mask=m_mask)


def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using Triton, one row per program.
    Args:
      A: [M, K] bf16 CUDA tensor
      B: [K, 1] bf16 CUDA tensor (or [K])
    Returns:
      C: [M, 1] bf16 CUDA tensor
    """
    if not A.is_cuda or not B.is_cuda:
        raise ValueError("A and B must be CUDA tensors.")
    if A.dtype != torch.bfloat16 or B.dtype != torch.bfloat16:
        raise ValueError("A and B must be torch.bfloat16 tensors.")
    if A.ndim != 2:
        raise ValueError("A must be 2D [M, K].")
    M, K = A.shape
    # Accept B as [K] or [K,1]
    if B.ndim == 1:
        if B.shape[0] != K:
            raise ValueError(f"When B is 1D, expected shape [K]={K}, but got {tuple(B.shape)}")
        Bv = B.view(K, 1)
    elif B.ndim == 2:
        if B.shape[0] != K or B.shape[1] != 1:
            raise ValueError(f"B must be [K, 1], got {tuple(B.shape)} (K must match A.shape[1])")
        Bv = B
    else:
        raise ValueError("B must be 1D [K] or 2D [K, 1].")
    # Output
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_cm, stride_cn = C.stride()
    BLOCK_K = 2048  # 2K: balances memory bandwidth and register footprint
    def grid(meta):
        return (M,)
    _matvec_kernel[grid](
        A,
        Bv,
        C,
        M,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=2,
    )
    return C
