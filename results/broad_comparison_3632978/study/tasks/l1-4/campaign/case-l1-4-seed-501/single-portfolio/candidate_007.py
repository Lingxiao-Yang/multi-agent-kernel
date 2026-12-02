# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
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
def _matvec_splitk_partial(
    a_ptr,
    b_ptr,
    partial_ptr,
    M, K, S,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_pm, stride_ps,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    # 2D grid: (rows, split_k)
    pid = tl.program_id(0)
    split_idx = tl.program_id(1)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    # Compute K-range for this split
    K_per_split = (K + S - 1) // S
    k_start = split_idx * K_per_split
    k_end = tl.minimum((split_idx + 1) * K_per_split, K)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    k0 = k_start
    while k0 < k_end:
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = (offs_k < k_end) & (offs_k < K)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)
        k0 += BLOCK_K
    # Store partial result for this split_k
    partial_ptrs = partial_ptr + offs_m * stride_pm + split_idx * stride_ps
    tl.store(partial_ptrs, acc, mask=m_mask)

@triton.jit
def _matvec_splitk_reduce(
    partial_ptr,
    out_ptr,
    M,
    stride_pm, stride_ps,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    S: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for s in range(S):
        partial_ptrs = partial_ptr + offs_m * stride_pm + s * stride_ps
        acc += tl.load(partial_ptrs, mask=m_mask, other=0.0)
    out_ptrs = out_ptr + offs_m * stride_om + 0 * stride_on
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using split-K reduction (two-pass Triton kernel).
    - Partition K into S chunks, compute partial [M, S], then reduce over S.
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

    # Split-K parameter: S splits
    S = 8
    # Output is [M, 1]
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    # Partial buffer: [M, S], float32 for accuracy
    partial = torch.empty((M, S), device=A.device, dtype=torch.float32)
    # Strides
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_ps = partial.stride()
    stride_cm, stride_cn = C.stride()

    BLOCK_M = 128
    BLOCK_K = 256

    grid0 = (triton.cdiv(M, BLOCK_M), S)
    _matvec_splitk_partial[grid0](
        A,
        Bv,
        partial,
        M, K, S,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_pm, stride_ps,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=2,
    )
    # Second kernel: reduce across S
    grid1 = (triton.cdiv(M, BLOCK_M),)
    _matvec_splitk_reduce[grid1](
        partial,
        C,
        M,
        stride_pm, stride_ps,
        stride_cm, stride_cn,
        BLOCK_M=BLOCK_M,
        S=S,
        num_warps=4,
        num_stages=1,
    )
    return C
