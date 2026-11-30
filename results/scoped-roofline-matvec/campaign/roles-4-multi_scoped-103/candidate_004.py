# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# kernel.py
# Matrix-vector multiplication using Triton: C = A @ B
# Implements the exact problem from the test:
#   - M = 2048
#   - K = 1,048,576
#   - A: (M, K), BF16
#   - B: (K, 1), BF16
#   - C: (M, 1), BF16
#
# This version uses split-K reduction: multiple blocks per output row cooperate,
# each block reduces over a chunk of K and writes a partial sum to global memory.
# A second kernel finalizes the reduction over K-blocks, improving occupancy for large K.

import triton
import triton.language as tl
import torch

@triton.jit
def _matvec_splitk_partial(
    a_ptr,
    b_ptr,
    partial_ptr,
    M,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_pm,
    stride_pk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    # 2D launch grid: (M // BLOCK_M, SPLIT_K)
    pid_m = tl.program_id(0)  # along M
    pid_k = tl.program_id(1)  # along split-K
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    # Each split-K block processes a segment of K
    K_per_split = tl.cdiv(K, SPLIT_K)
    k_start = pid_k * K_per_split
    k_end = tl.minimum(k_start + K_per_split, K)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = (offs_k < k_end) & (offs_k < K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k * stride_bk
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)
    # Write partial sum for this (M block, split-K block)
    # partial_ptr is [M, SPLIT_K]
    partial_ptrs = partial_ptr + offs_m * stride_pm + pid_k * stride_pk
    tl.store(partial_ptrs, acc.to(tl.bfloat16), mask=m_mask)

@triton.jit
def _matvec_splitk_final(
    partial_ptr,
    c_ptr,
    M,
    SPLIT_K,
    stride_pm,
    stride_pk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    # Reduce over SPLIT_K partial sums for each output row
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k in range(0, SPLIT_K):
        partial_ptrs = partial_ptr + offs_m * stride_pm + k * stride_pk
        part = tl.load(partial_ptrs, mask=m_mask, other=0).to(tl.float32)
        acc += part
    c_ptrs = c_ptr + offs_m * stride_cm
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using Triton split-K reduction for large-K matvec.
    Each output row is computed by multiple blocks that cooperate via partial sums.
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
            raise ValueError(f"When B is 1D, expected shape [K]={K}, but got {tuple(B.shape)}")
        Bv = B.view(K, 1)
    elif B.ndim == 2:
        if B.shape[0] != K or B.shape[1] != 1:
            raise ValueError(f"B must be [K, 1], got {tuple(B.shape)} (K must match A.shape[1])")
        Bv = B
    else:
        raise ValueError("B must be 1D [K] or 2D [K, 1].")
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    # --- Split-K config ---
    BLOCK_M = 32
    BLOCK_K = 256
    SPLIT_K = 8  # Number of blocks along K for each output row; tune for occupancy
    # Allocate partial result buffer: [M, SPLIT_K] (BF16)
    partial = torch.empty((M, SPLIT_K), device=A.device, dtype=A.dtype)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_pk = partial.stride()
    stride_cm, stride_cn = C.stride()
    def grid_partial(meta):
        return (triton.cdiv(M, meta['BLOCK_M']), meta['SPLIT_K'])
    _matvec_splitk_partial[grid_partial](
        A,
        Bv,
        partial,
        M,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_pm,
        stride_pk,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        SPLIT_K=SPLIT_K,
        num_warps=4,
        num_stages=2,
    )
    def grid_final(meta):
        return (triton.cdiv(M, meta['BLOCK_M']),)
    _matvec_splitk_final[grid_final](
        partial,
        C,
        M,
        SPLIT_K,
        stride_pm,
        stride_pk,
        stride_cm,
        stride_cn,
        BLOCK_M=BLOCK_M,
        num_warps=4,
        num_stages=1,
    )
    return C
