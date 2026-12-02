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

# First kernel: computes partial dot products for a chunk of K (split-K)
@triton.jit
def _splitk_partial_kernel(
    a_ptr, b_ptr, partial_ptr,
    M, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_pm, stride_pn,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    N_SPLITS: tl.constexpr,
):
    pid = tl.program_id(0)
    split_id = tl.program_id(1)

    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)

    # Compute split-specific K range
    K_per_split = (K + N_SPLITS - 1) // N_SPLITS  # ceiling division
    k_start = split_id * K_per_split
    k_end = tl.minimum(K, (split_id + 1) * K_per_split)
    K_this = k_end - k_start

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    for k0 in tl.range(0, K_this, BLOCK_K):
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < k_end
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)

        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)

        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)

    # Store partial sum as BF16 in [M, N_SPLITS] buffer
    partial_ptrs = partial_ptr + (offs_m * stride_pm + split_id * stride_pn)
    tl.store(partial_ptrs, acc.to(tl.bfloat16), mask=m_mask)

# Second kernel: reduce over N_SPLITS for each row in FP32, store to output
@triton.jit
def _splitk_final_reduce_kernel(
    partial_ptr, out_ptr,
    M, N_SPLITS,
    stride_pm, stride_pn,
    stride_om, stride_on,
    BLOCK_M: tl.constexpr,
):
    pid = tl.program_id(0)
    offs_m = pid * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for n in range(N_SPLITS):
        partial_ptrs = partial_ptr + (offs_m * stride_pm + n * stride_pn)
        part = tl.load(partial_ptrs, mask=m_mask, other=0).to(tl.float32)
        acc += part
    out_ptrs = out_ptr + (offs_m * stride_om + 0 * stride_on)
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=m_mask)


def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using a split-K two-kernel scheme for high parallelism.
    Args:
        A: [M, K] BF16 CUDA tensor
        B: [K, 1] (or [K]) BF16 CUDA tensor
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

    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    # Tuning: tile sizes
    BLOCK_M = 64
    BLOCK_K = 128
    N_SPLITS = 4  # Tune to slightly exceed SM count (A100 has 108 SMs, grid will be 32x4=128)

    # Allocate partials buffer [M, N_SPLITS] BF16
    partials = torch.empty((M, N_SPLITS), device=A.device, dtype=A.dtype)

    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_pn = partials.stride()
    stride_cm, stride_cn = C.stride()

    # First kernel: compute partials
    def grid_partial(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]), N_SPLITS)

    _splitk_partial_kernel[grid_partial](
        A,
        Bv,
        partials,
        M,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_pm,
        stride_pn,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        N_SPLITS=N_SPLITS,
        num_warps=4,
        num_stages=2,
    )

    # Second kernel: reduce partials along N_SPLITS for each row
    def grid_reduce(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]),)

    _splitk_final_reduce_kernel[grid_reduce](
        partials,
        C,
        M,
        N_SPLITS,
        stride_pm,
        stride_pn,
        stride_cm,
        stride_cn,
        BLOCK_M=BLOCK_M,
        num_warps=1,
        num_stages=1,
    )

    return C
