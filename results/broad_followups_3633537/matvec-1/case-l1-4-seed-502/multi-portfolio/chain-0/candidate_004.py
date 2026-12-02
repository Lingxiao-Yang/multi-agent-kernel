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
"""
Implements a split-K reduction for large matvec on A100:
  - Each Triton program computes a partial sum over a slice of K for a block of M rows (BLOCK_M)
  - Partial sums are written to a temporary buffer of shape [M, split_K_chunks] (BF16)
  - A second kernel accumulates along split-K to produce the final output [M, 1]
All numerical work is performed in Triton, maintaining FP32 accumulations and output BF16.
"""
import triton
import triton.language as tl
import torch

@triton.jit
def _matvec_splitk_partial(
    a_ptr, b_ptr, partial_ptr,
    M, K, stride_am, stride_ak, stride_bk, stride_bn,
    stride_pm, stride_pk,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, SPLIT_K_CHUNKS: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    # Compute K-range for this split-K chunk
    split_k_size = (K + SPLIT_K_CHUNKS - 1) // SPLIT_K_CHUNKS
    k_start = pid_k * split_k_size
    k_end = tl.minimum(k_start + split_k_size, K)
    k_range = k_end - k_start
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    k_iter = (k_range + BLOCK_K - 1) // BLOCK_K
    for kit in range(0, k_iter):
        k0 = kit * BLOCK_K
        offs_k = k_start + k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < k_end
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)
    out = acc.to(tl.bfloat16)
    p_ptrs = partial_ptr + offs_m * stride_pm + pid_k * stride_pk
    tl.store(p_ptrs, out, mask=m_mask)

@triton.jit
def _matvec_splitk_reduce(
    partial_ptr, out_ptr,
    M, stride_pm, stride_pk, stride_om, stride_on,
    BLOCK_M: tl.constexpr, SPLIT_K_CHUNKS: tl.constexpr
):
    from triton.language import static_range
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    # Unroll reduction along split-K using Python-side static_range
    for kidx in static_range(SPLIT_K_CHUNKS):
        p_ptrs = partial_ptr + offs_m * stride_pm + kidx * stride_pk
        part = tl.load(p_ptrs, mask=m_mask, other=0).to(tl.float32)
        acc += part
    out = acc.to(tl.bfloat16)
    o_ptrs = out_ptr + offs_m * stride_om + 0 * stride_on
    tl.store(o_ptrs, out, mask=m_mask)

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
    # Output and partial buffer allocation
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    SPLIT_K_CHUNKS = 16  # Tunable; 16 splits K into 1M/16=65536 per split
    BLOCK_M = 128
    BLOCK_K = 256
    # Partial buffer: [M, SPLIT_K_CHUNKS], BF16
    partial = torch.empty((M, SPLIT_K_CHUNKS), device=A.device, dtype=A.dtype)
    # Strides (elements)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_pk = partial.stride()
    stride_cm, stride_cn = C.stride()
    # Launch partial sum kernel
    grid0 = (
        triton.cdiv(M, BLOCK_M),
        SPLIT_K_CHUNKS
    )
    _matvec_splitk_partial[grid0](
        A, Bv, partial,
        M, K, stride_am, stride_ak, stride_bk, stride_bn,
        stride_pm, stride_pk,
        BLOCK_M, BLOCK_K, SPLIT_K_CHUNKS,
        num_warps=4, num_stages=2
    )
    # Launch reduction kernel
    grid1 = (triton.cdiv(M, BLOCK_M),)
    _matvec_splitk_reduce[grid1](
        partial, C,
        M, stride_pm, stride_pk, stride_cm, stride_cn,
        BLOCK_M, SPLIT_K_CHUNKS,
        num_warps=4, num_stages=1
    )
    return C
