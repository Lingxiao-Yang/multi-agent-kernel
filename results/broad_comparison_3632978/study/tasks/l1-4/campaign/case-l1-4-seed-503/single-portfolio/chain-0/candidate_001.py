# Copyright (c) Meta Platforms, Inc. and affiliates.
# Licensed under the Apache License, Version 2.0 (the "License");
# You may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#     http://www.apache.org/licenses/LICENSE-2.0
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

import triton
import triton.language as tl
import torch

# Partial reduction kernel: computes partial sums over a K-slice
@triton.jit
def _matvec_partial_reduce_kernel(
    a_ptr,
    b_ptr,
    partial_ptr,
    M,
    K,
    k_start,
    k_end,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_pm,
    stride_ps,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    k0 = k_start
    while k0 < k_end:
        curr_block_k = tl.minimum(BLOCK_K, k_end - k0)
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < k_end
        # A: (M, K)
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        # B: (K, 1) (use only column 0)
        b_ptrs = b_ptr + offs_k * stride_bk + 0 * stride_bn
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)
        k0 += BLOCK_K
    # Store partial sum for this slice and block of M
    # partial_ptr: [S, M] in row-major, stride_pm (stride in M), stride_ps (stride in S)
    # Each program handles one block of M rows for one slice (identified by offset into partial_ptr)
    # partial_ptr is advanced by slice_idx * stride_ps outside this kernel
    out = acc.to(tl.bfloat16)
    partial_ptrs = partial_ptr + offs_m * stride_pm
    tl.store(partial_ptrs, out, mask=m_mask)

# Final accumulation kernel: sums S partials per row
@triton.jit
def _matvec_final_reduce_kernel(
    partial_ptr,
    c_ptr,
    M,
    S,
    stride_pm,
    stride_ps,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for s in range(0, S):
        # partial_ptr: [S, M] (row-major), so [s, m]
        partial_ptrs = partial_ptr + s * stride_ps + offs_m * stride_pm
        part = tl.load(partial_ptrs, mask=m_mask, other=0).to(tl.float32)
        acc += part
    out = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + offs_m * stride_cm + 0 * stride_cn
    tl.store(c_ptrs, out, mask=m_mask)


def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using S partial reductions over K slices followed by a final sum.
    Args:
        A: [M, K] BF16 CUDA tensor
        B: [K, 1] BF16 CUDA tensor (also accepts shape [K])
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
    # Select number of K slices S
    # S should be a divisor of K for simplicity, but code handles general case
    # S=16 is a reasonable starting point (tunable)
    S = 16
    # Partial buffer: [S, M], row-major
    partial = torch.empty((S, M), device=A.device, dtype=torch.bfloat16)
    # Get strides (in elements)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_ps = partial.stride()
    # Kernel params
    BLOCK_M = 128
    BLOCK_K = 256
    # Launch S partial reduction kernels
    grid_m = (triton.cdiv(M, BLOCK_M),)
    k_slices = []
    base = 0
    for s in range(S):
        next_base = min((s+1)*((K+S-1)//S), K)  # Evenly partition K, last slice may be smaller
        k_slices.append((base, next_base))
        base = next_base
    for s, (k_start, k_end) in enumerate(k_slices):
        # For each slice, partial[s, :] = sum_{k in [k_start, k_end)} A[:, k] * B[k]
        _matvec_partial_reduce_kernel[grid_m](
            A,
            Bv,
            partial[s],  # partial[s, :] is contiguous row (stride_pm=partial.stride(1), stride_ps=partial.stride(0))
            M,
            K,
            k_start,
            k_end,
            stride_am,
            stride_ak,
            stride_bk,
            stride_bn,
            stride_pm,
            stride_ps,
            BLOCK_M=BLOCK_M,
            BLOCK_K=BLOCK_K,
            num_warps=4,
            num_stages=2
        )
    # Final reduction kernel: sum over S partials
    C = torch.empty((M, 1), device=A.device, dtype=torch.bfloat16)
    stride_cm, stride_cn = C.stride()
    _matvec_final_reduce_kernel[grid_m](
        partial,
        C,
        M,
        S,
        stride_pm,
        stride_ps,
        stride_cm,
        stride_cn,
        BLOCK_M=BLOCK_M,
        num_warps=4,
        num_stages=1
    )
    return C
