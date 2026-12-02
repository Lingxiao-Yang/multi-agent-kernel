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
def partial_reduce_kernel(
    a_ptr, b_ptr, partial_ptr,
    M, K, stride_am, stride_ak, stride_bk, stride_bn, stride_pm, stride_pk,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    m_mask = offs_m < M
    k_mask = offs_k < K
    # Load tile of A: shape [BLOCK_M, BLOCK_K]
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
    # Load tile of B: shape [BLOCK_K]
    b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
    b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
    # Compute partial sum per row
    acc = tl.sum(a * b[None, :], axis=1)
    # Store partials [BLOCK_M] to partial buffer at (row, pid_k)
    p_ptrs = partial_ptr + (offs_m * stride_pm + pid_k * stride_pk)
    tl.store(p_ptrs, acc, mask=m_mask)

@triton.jit
def final_reduce_kernel(
    partial_ptr, out_ptr,
    M, num_tiles, stride_pm, stride_pk, stride_om, stride_on,
    BLOCK_M: tl.constexpr
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    # For each row, sum all partials (num_tiles)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for tk in tl.range(0, num_tiles):
        p_ptrs = partial_ptr + (offs_m * stride_pm + tk * stride_pk)
        part = tl.load(p_ptrs, mask=m_mask, other=0)
        acc += part
    # Store to output [M, 1]
    o_ptrs = out_ptr + (offs_m * stride_om + 0 * stride_on)
    tl.store(o_ptrs, acc.to(tl.bfloat16), mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Matrix-vector multiplication (C = A @ B) using split-K reduction with two kernels.
    Uses BLOCK_M=64, BLOCK_K=256 for increased row-level parallelism.
    Args:
        A: [M, K] BF16 CUDA tensor
        B: [K, 1] BF16 CUDA tensor
    Returns:
        C: [M, 1] BF16 CUDA tensor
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
    # Output
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    # Parameters
    BLOCK_M = 64
    BLOCK_K = 256
    num_tiles = (K + BLOCK_K - 1) // BLOCK_K
    # Allocate partial buffer: [M, num_tiles], float32
    partial = torch.empty((M, num_tiles), device=A.device, dtype=torch.float32)
    # Strides (in elements)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_pk = partial.stride()
    stride_cm, stride_cn = C.stride()
    # 1st kernel: partial reduction
    grid0 = (triton.cdiv(M, BLOCK_M), num_tiles)
    partial_reduce_kernel[grid0](
        A, Bv, partial,
        M, K, stride_am, stride_ak, stride_bk, stride_bn, stride_pm, stride_pk,
        BLOCK_M, BLOCK_K,
        num_warps=4, num_stages=2
    )
    # 2nd kernel: sum partials per row
    grid1 = (triton.cdiv(M, BLOCK_M),)
    final_reduce_kernel[grid1](
        partial, C,
        M, num_tiles, stride_pm, stride_pk, stride_cm, stride_cn,
        BLOCK_M,
        num_warps=4, num_stages=1
    )
    return C
