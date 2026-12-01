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
def _matvec_splitk_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_KBLOCKS: tl.constexpr,
):
    # 2D launch grid: pid_m is row block, pid_k is the split-K chunk
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
    # Compute this program's K chunk
    k_per_split = (K + NUM_KBLOCKS - 1) // NUM_KBLOCKS  # ceil division
    k_begin = pid_k * k_per_split
    k_end = tl.minimum(k_begin + k_per_split, K)
    # Accumulate result for each row in FP32
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    # Loop over K chunk in BLOCK_K increments
    for k0 in tl.range(0, k_end - k_begin, BLOCK_K):
        offs_k = k_begin + k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < k_end
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)
    # Atomically accumulate this partial sum into output
    c_ptrs = c_ptr + (offs_m * stride_cm + 0 * stride_cn)
    # Accumulate in FP32, store as BF16
    acc_bf16 = acc.to(tl.bfloat16)
    tl.atomic_add(c_ptrs, acc_bf16, mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using a Triton kernel with split-K reduction for higher occupancy.
    Args:
        A: [M, K] BF16 CUDA tensor
        B: [K, 1] BF16 CUDA tensor (or [K])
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
    C = torch.zeros((M, 1), device=A.device, dtype=A.dtype)  # zeros, needed for atomics
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_cm, stride_cn = C.stride()
    BLOCK_M = 128
    BLOCK_K = 128
    # NUM_KBLOCKS controls how much we split K among programs for each row
    NUM_KBLOCKS = 8  # heuristic: tune if needed
    k_per_split = (K + NUM_KBLOCKS - 1) // NUM_KBLOCKS
    def grid(meta):
        return (triton.cdiv(M, meta['BLOCK_M']), NUM_KBLOCKS)
    _matvec_splitk_kernel[grid](
        A,
        Bv,
        C,
        M,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        NUM_KBLOCKS=NUM_KBLOCKS,
        num_warps=4,
        num_stages=2,
    )
    return C
