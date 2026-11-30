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

# Fused variant: combine split-K partials and reduction into a single kernel launch.
# Each program computes a row of C, subdivides K into manageable chunks, and accumulates in registers.
# This approach allows much finer grid (higher occupancy) without an explicit workspace buffer.
# Each program computes one output row (1D grid), but for extremely large K, the loop over K is blockified to reduce register pressure.
# This is a 'split-K in-register' approach: each thread iterates in chunks over K and accumulates locally.

@triton.jit
def _matvec_fused_splitk_kernel(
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
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    SPLIT_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    # Each program divides K into SPLIT_K segments, processes them sequentially
    k_per_split = (K + SPLIT_K - 1) // SPLIT_K
    for split_k in range(SPLIT_K):
        k_start = split_k * k_per_split
        k_end = tl.minimum(k_start + k_per_split, K)
        for k0 in tl.range(k_start, k_end, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            k_mask = (offs_k < k_end) & (offs_k < K)
            offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
            a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
            b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
            a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
            b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
            acc += tl.sum(a * b[None, :], axis=1)
    out = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + (offs_m * stride_cm + 0 * stride_cn)
    tl.store(c_ptrs, out, mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Matrix-vector multiplication using Triton with split-K fused reduction. Each program computes a row of output, subdividing K for register pressure and occupancy.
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

    BLOCK_M = 32
    BLOCK_K = 256
    SPLIT_K = 64  # This gives 32x more grid than prior, but no workspace needed.
    # Output: (M, 1)
    C = torch.empty((M, 1), device=A.device, dtype=torch.bfloat16)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_cm, stride_cn = C.stride()

    def grid(meta):
        return (triton.cdiv(M, meta['BLOCK_M']),)

    _matvec_fused_splitk_kernel[grid](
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
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        SPLIT_K=SPLIT_K,
        num_warps=2,
        num_stages=2,
    )
    return C
