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

# First kernel: computes partial reductions for each [row, k-chunk]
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
    stride_pn,
    K_SPLIT: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)  # row index
    pid_chunk = tl.program_id(1)  # K-chunk index

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    # Compute K chunk range
    k_start = pid_chunk * K_SPLIT
    k_end = tl.minimum(K, k_start + K_SPLIT)
    k_chunk_size = k_end - k_start

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # Loop over this chunk in BLOCK_K increments
    for k0 in tl.range(0, K_SPLIT, BLOCK_K):
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        k_mask = (k0 + tl.arange(0, BLOCK_K)) < k_chunk_size
        k_mask_full = offs_k < K
        # Effective mask for tile
        eff_k_mask = k_mask & k_mask_full
        # A: [BLOCK_M, BLOCK_K], B: [BLOCK_K]
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & eff_k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=eff_k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)

    # Write row partial for this chunk
    # partial_ptr: [num_chunks, M] (row-major)
    # Address: [pid_chunk, offs_m]
    partial_ptrs = partial_ptr + pid_chunk * stride_pm + offs_m * stride_pn
    tl.store(partial_ptrs, acc.to(tl.bfloat16), mask=m_mask)

# Second kernel: reduces partials along chunk axis for each row
@triton.jit
def _matvec_final_reduce_kernel(
    partial_ptr,
    out_ptr,
    M,
    num_chunks,
    stride_pm,
    stride_pn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    # Accumulate across chunk axis for each row
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for chunk in tl.range(0, num_chunks):
        partial_ptrs = partial_ptr + chunk * stride_pm + offs_m * stride_pn
        part = tl.load(partial_ptrs, mask=m_mask, other=0).to(tl.float32)
        acc += part
    # Write final result
    out_ptrs = out_ptr + offs_m * stride_cm + 0 * stride_cn
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask)


def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using two Triton kernels:
    - First kernel computes partial sums for each row and K chunk
    - Second kernel reduces partials along chunk axis for final output
    Args:
        A: [M, K] BF16 CUDA tensor
        B: [K, 1] or [K] BF16 CUDA tensor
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

    # Parameters for splitting K
    K_SPLIT = 8192  # Halved from 16384 to 8192 for this tuning (128 chunks)
    num_chunks = (K + K_SPLIT - 1) // K_SPLIT
    BLOCK_M = 128
    BLOCK_K = 256

    # Prepare partial buffer: [num_chunks, M] row-major (chunk-major)
    partial = torch.empty((num_chunks, M), device=A.device, dtype=A.dtype)
    stride_pm, stride_pn = partial.stride()  # stride_chunk, stride_row

    # Launch first kernel: all (row, chunk) pairs
    grid0 = ( (M + BLOCK_M - 1)//BLOCK_M, num_chunks )
    _matvec_partial_kernel[grid0](
        A,
        Bv,
        partial,
        M,
        K,
        A.stride(0),
        A.stride(1),
        Bv.stride(0),
        Bv.stride(1),
        stride_pm,
        stride_pn,
        K_SPLIT,
        BLOCK_M,
        BLOCK_K,
        num_warps=4,
        num_stages=2,
    )

    # Launch second kernel: reduce over chunk axis for each row
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    stride_cm, stride_cn = C.stride()
    grid1 = ( (M + BLOCK_M - 1)//BLOCK_M, )
    _matvec_final_reduce_kernel[grid1](
        partial,
        C,
        M,
        num_chunks,
        stride_pm,
        stride_pn,
        stride_cm,
        stride_cn,
        BLOCK_M,
        num_warps=4,
        num_stages=1,
    )
    return C
