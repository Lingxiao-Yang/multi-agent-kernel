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
def _matvec_partial_kernel(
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
):
    pid_m = tl.program_id(0)
    pid_kchunk = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)

    # Compute K chunk range for this program
    K_chunks = tl.cdiv(K, BLOCK_K)
    k_start = pid_kchunk * BLOCK_K
    offs_k = k_start + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)

    # Load tile from A and B
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
    a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
    b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
    acc = tl.sum(a * b[None, :], axis=1)

    # Store partial sum to partial_ptr (BF16)
    partial_ptrs = partial_ptr + (offs_m * stride_pm + pid_kchunk * stride_pk)
    tl.store(partial_ptrs, acc.to(tl.bfloat16), mask=m_mask)

@triton.jit
def _matvec_reduce_kernel(
    partial_ptr,
    c_ptr,
    M,
    K_chunks,
    stride_pm,
    stride_pk,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for kchunk in range(0, K_chunks):
        partial_ptrs = partial_ptr + (offs_m * stride_pm + kchunk * stride_pk)
        val = tl.load(partial_ptrs, mask=m_mask, other=0).to(tl.float32)
        acc += val
    # Store result to C
    c_ptrs = c_ptr + (offs_m * stride_cm + 0 * stride_cn)
    tl.store(c_ptrs, acc.to(tl.bfloat16), mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using two Triton kernels with K-splitting and partial sum reduction.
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
    # Output: C [M, 1]
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    # Partition K into chunks for partial reduction
    BLOCK_M = 128
    BLOCK_K = 16384  # 1048576/16384=64, so K_chunks=64
    K_chunks = (K + BLOCK_K - 1) // BLOCK_K
    # Allocate partial buffer: [M, K_chunks], BF16
    partial = torch.empty((M, K_chunks), device=A.device, dtype=A.dtype)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_pk = partial.stride()
    stride_cm, stride_cn = C.stride()
    # Launch first kernel: (M_blocks, K_chunks)
    grid0 = (triton.cdiv(M, BLOCK_M), K_chunks)
    _matvec_partial_kernel[grid0](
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
        num_warps=4,
        num_stages=2,
    )
    # Launch second kernel: (M_blocks,)
    grid1 = (triton.cdiv(M, BLOCK_M),)
    _matvec_reduce_kernel[grid1](
        partial,
        C,
        M,
        K_chunks,
        stride_pm,
        stride_pk,
        stride_cm,
        stride_cn,
        BLOCK_M=BLOCK_M,
        num_warps=4,
        num_stages=1,
    )
    return C
