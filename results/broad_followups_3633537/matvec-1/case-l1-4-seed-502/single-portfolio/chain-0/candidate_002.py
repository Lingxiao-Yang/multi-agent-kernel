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

import triton
import triton.language as tl
import torch

# First pass: compute per-segment (BLOCK_K) row reductions, accumulate in FP32
@triton.jit
def _matvec_partial_sum_kernel(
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
    stride_ps,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)  # row block
    pid_s = tl.program_id(1)  # reduction segment
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_s * BLOCK_K + tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    k_mask = offs_k < K
    # Load A and B tile
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
    a = tl.load(a_ptrs, mask=m_mask[:, None] & k_mask[None, :], other=0).to(tl.float32)
    b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
    acc = tl.sum(a * b[None, :], axis=1)
    # Write partial sums to [M, num_segments] buffer (FP32)
    partial_ptrs = partial_ptr + (offs_m * stride_pm + pid_s * stride_ps)
    tl.store(partial_ptrs, acc, mask=m_mask)

# Second pass: reduce along segment dimension (num_segments) for each row
@triton.jit
def _matvec_final_reduce_kernel(
    partial_ptr,
    c_ptr,
    M,
    num_segments,
    stride_pm,
    stride_ps,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    # Each row: sum over all segments
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for s in tl.range(0, num_segments):
        partial_ptrs = partial_ptr + (offs_m * stride_pm + s * stride_ps)
        part = tl.load(partial_ptrs, mask=m_mask, other=0).to(tl.float32)
        acc += part
    # Store to output as BF16
    c_ptrs = c_ptr + (offs_m * stride_cm + 0 * stride_cn)
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=m_mask)


def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using a two-pass Triton strategy for large-K matvec:
    1. Per-segment partial reductions over K (BLOCK_K segments), accumulate in FP32
    2. Row-wise reduction across segments, store as BF16
    """
    if not A.is_cuda or not B.is_cuda:
        raise ValueError("A and B must be CUDA tensors.")
    if A.dtype != torch.bfloat16 or B.dtype != torch.bfloat16:
        raise ValueError("A and B must be torch.bfloat16 tensors.")
    if A.ndim != 2:
        raise ValueError("A must be 2D [M, K].")
    M, K = A.shape
    # Accept B as [K] or [K, 1]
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
    # Tile/block sizes: large K, so use big reduction
    BLOCK_M = 64
    BLOCK_K = 4096  # large segment for high bandwidth, 1048576/4096=256 segments
    num_segments = (K + BLOCK_K - 1) // BLOCK_K
    # Partial buffer: [M, num_segments] FP32
    partial = torch.empty((M, num_segments), device=A.device, dtype=torch.float32)
    # Strides
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_ps = partial.stride()
    stride_cm, stride_cn = C.stride()
    # First kernel: partial reductions
    grid0 = (triton.cdiv(M, BLOCK_M), num_segments)
    _matvec_partial_sum_kernel[grid0](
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
        stride_ps,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=2,
    )
    # Second kernel: final reduction across segments
    grid1 = (triton.cdiv(M, BLOCK_M),)
    _matvec_final_reduce_kernel[grid1](
        partial,
        C,
        M,
        num_segments,
        stride_pm,
        stride_ps,
        stride_cm,
        stride_cn,
        BLOCK_M=BLOCK_M,
        num_warps=4,
        num_stages=2,
    )
    return C
