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

# First kernel: computes partial sums over K for each block of K, per row
@triton.jit
def _matvec_partial_kernel(
    a_ptr, b_ptr, partial_ptr,
    M, K, num_parts,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_pm, stride_pp,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_p = tl.program_id(1)  # partition id along K

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    part_k0 = pid_p * BLOCK_K
    offs_k = part_k0 + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K

    # Pointers for A [BLOCK_M, BLOCK_K] and B [BLOCK_K]
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)

    # Load and accumulate in FP32
    a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
    b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)

    acc = tl.sum(a * b[None, :], axis=1)  # (BLOCK_M,)

    # Store partial result to [M, num_parts] at [offs_m, pid_p]
    partial_ptrs = partial_ptr + (offs_m * stride_pm + pid_p * stride_pp)
    tl.store(partial_ptrs, acc, mask=m_mask)

# Second kernel: reduce over num_parts for each row
@triton.jit
def _matvec_reduce_kernel(
    partial_ptr, out_ptr,
    M, num_parts,
    stride_pm, stride_pp,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
    BLOCK_P: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # Reduce over num_parts in chunks of BLOCK_P
    for p0 in tl.range(0, num_parts, BLOCK_P):
        offs_p = p0 + tl.arange(0, BLOCK_P)
        p_mask = offs_p < num_parts
        partial_ptrs = partial_ptr + (offs_m[:, None] * stride_pm + offs_p[None, :] * stride_pp)
        vals = tl.load(partial_ptrs, mask=(m_mask[:, None] & p_mask[None, :]), other=0.0)
        acc += tl.sum(vals, axis=1)

    # Store final result in BF16
    out_ptrs = out_ptr + (offs_m * stride_om + 0 * stride_on)
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask)


def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Computes C = A @ B using two Triton kernels:
    - First computes partial sums for each tile along K.
    - Second reduces the partials across K-tiles for each row.
    All accumulation is in FP32, and outputs are BF16.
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

    # Parameters for tiling
    BLOCK_M = 128  # rows per block (empirically optimal)
    BLOCK_K = 512  # K tile for partials (tuned upward)
    num_parts = (K + BLOCK_K - 1) // BLOCK_K
    # For reduction, choose BLOCK_P to be a divisor or small multiple for efficient tile
    BLOCK_P = 32 if num_parts % 32 == 0 or num_parts > 32 else num_parts

    # Allocate partial sum buffer: [M, num_parts], FP32
    partial = torch.empty((M, num_parts), device=A.device, dtype=torch.float32)
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)

    # Strides (in elements)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_pp = partial.stride()
    stride_cm, stride_cn = C.stride()

    # First kernel: compute partials
    grid0 = (triton.cdiv(M, BLOCK_M), num_parts)
    _matvec_partial_kernel[grid0](
        A, Bv, partial,
        M, K, num_parts,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_pm, stride_pp,
        BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        num_warps=4, num_stages=2,
    )

    # Second kernel: reduce partials
    grid1 = (triton.cdiv(M, BLOCK_M),)
    _matvec_reduce_kernel[grid1](
        partial, C,
        M, num_parts,
        stride_pm, stride_pp,
        stride_cm, stride_cn,
        BLOCK_M=BLOCK_M, BLOCK_P=BLOCK_P,
        num_warps=4, num_stages=1,
    )
    return C
