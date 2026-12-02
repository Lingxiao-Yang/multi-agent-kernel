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

# kernel.py
# Split-K matrix-vector multiplication using Triton.
# Implements two kernels: (1) partial reduction along K, (2) final reduction over split-K.

import triton
import triton.language as tl
import torch

@triton.jit
def _matvec_splitk_partial(
    a_ptr,
    b_ptr,
    partial_ptr,
    M, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_pm, stride_pk,
    SPLIT_K: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid = tl.program_id(0)
    split_id = tl.program_id(1)

    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    # Compute K-range for this split
    K_per_split = (K + SPLIT_K - 1) // SPLIT_K
    k_start = split_id * K_per_split
    k_end = tl.minimum(k_start + K_per_split, K)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    # Loop over K in [k_start, k_end) in BLOCK_K chunks
    for k0 in range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < k_end
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)
    # Store partial sum for this row, split
    partial_ptrs = partial_ptr + offs_m * stride_pm + split_id * stride_pk
    tl.store(partial_ptrs, acc, mask=m_mask)

@triton.jit
def _matvec_splitk_final(
    partial_ptr,
    out_ptr,
    M,
    SPLIT_K: tl.constexpr,
    stride_pm, stride_pk,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    # For each row, sum over SPLIT_K partials
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for k in range(0, SPLIT_K):
        partial_ptrs = partial_ptr + offs_m * stride_pm + k * stride_pk
        acc += tl.load(partial_ptrs, mask=m_mask, other=0.0)
    out_ptrs = out_ptr + offs_m * stride_om + 0 * stride_on
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    # Validate device and dtype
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

    # Tunable parameters
    BLOCK_M = 128
    BLOCK_K = 256
    # Pick SPLIT_K to get at least 1000 programs (for 108 SMs): M=2048, so SPLIT_K=8 gives 16,384 progs
    SPLIT_K = 8
    K_per_split = (K + SPLIT_K - 1) // SPLIT_K

    # Allocate workspace for partial sums (FP32 for numerical safety)
    partial = torch.empty((M, SPLIT_K), device=A.device, dtype=torch.float32)
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)

    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_pk = partial.stride()
    stride_cm, stride_cn = C.stride()

    # First kernel: partial reductions
    def grid_partial(meta):
        return (triton.cdiv(M, meta['BLOCK_M']), SPLIT_K)
    _matvec_splitk_partial[grid_partial](
        A, Bv, partial,
        M, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_pm, stride_pk,
        SPLIT_K=SPLIT_K,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=2,
    )
    # Second kernel: sum partials
    def grid_final(meta):
        return (triton.cdiv(M, meta['BLOCK_M']),)
    _matvec_splitk_final[grid_final](
        partial, C,
        M,
        SPLIT_K=SPLIT_K,
        stride_pm=stride_pm, stride_pk=stride_pk,
        stride_om=stride_cm, stride_on=stride_cn,
        BLOCK_M=BLOCK_M,
        num_warps=2,
        num_stages=1,
    )
    return C
