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

@triton.jit
def _matvec_splitk_kernel(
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
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)

    k_per_split = (K + SPLIT_K - 1) // SPLIT_K
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for k0 in tl.range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = (offs_k < k_end) & (offs_k < K)
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)

    # Store to partial results buffer (M, SPLIT_K)
    out = acc.to(tl.bfloat16)
    partial_ptrs = partial_ptr + (offs_m * stride_pm + pid_k * stride_pk)
    tl.store(partial_ptrs, out, mask=m_mask)

@triton.jit
def _splitk_reduce_kernel(
    partial_ptr,
    out_ptr,
    M,
    SPLIT_K,
    stride_pm,
    stride_pk,
    stride_om,
    stride_on,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    # Load all partials for each row
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for split_k in range(SPLIT_K):
        partial_ptrs = partial_ptr + (offs_m * stride_pm + split_k * stride_pk)
        part = tl.load(partial_ptrs, mask=m_mask, other=0).to(tl.float32)
        acc += part
    out_ptrs = out_ptr + (offs_m * stride_om + 0 * stride_on)
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Matrix-vector multiplication using Triton with split-K and device-side reduction.
    All computation and reductions are performed in Triton kernels (no wrapper-side reductions).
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

    BLOCK_M = 64
    BLOCK_K = 256
    SPLIT_K = 64
    # Partial buffer: (M, SPLIT_K), bfloat16
    partial_C = torch.empty((M, SPLIT_K), device=A.device, dtype=torch.bfloat16)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_pk = partial_C.stride()

    def grid1(meta):
        return (triton.cdiv(M, meta['BLOCK_M']), meta['SPLIT_K'])

    _matvec_splitk_kernel[grid1](
        A,
        Bv,
        partial_C,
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
        num_warps=2,
        num_stages=2,
    )

    # Final output: (M, 1)
    C = torch.empty((M, 1), device=A.device, dtype=torch.bfloat16)
    stride_om, stride_on = C.stride()

    def grid2(meta):
        return (triton.cdiv(M, meta['BLOCK_M']),)

    _splitk_reduce_kernel[grid2](
        partial_C,
        C,
        M,
        SPLIT_K,
        stride_pm,
        stride_pk,
        stride_om,
        stride_on,
        BLOCK_M=BLOCK_M,
        num_warps=2,
        num_stages=1,
    )
    return C
