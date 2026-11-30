# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# You may not use this file except in compliance with the License.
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
# Matrix-vector multiplication using Triton: C = A @ B
# Implements the exact problem from the test:
#   - M = 2048
#   - K = 1,048,576
#   - A: (M, K), BF16
#   - B: (K, 1), BF16
#   - C: (M, 1), BF16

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
    SPLIT_K: tl.constexpr,
):
    # 2D launch grid: (M blocks, SPLIT_K blocks)
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)

    # Split-K reduction segment boundaries
    k_per_split = (K + SPLIT_K - 1) // SPLIT_K
    k_start = pid_k * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # Iterate over sub-K in BLOCK_K chunks
    for k0 in tl.range(k_start, k_end, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = (offs_k < k_end) & (offs_k < K)
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)

    # Store partial sum for this split-k segment into output buffer at appropriate offset
    # c_ptr is (M, SPLIT_K) shape
    out = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + (offs_m * stride_cm + pid_k * stride_cn)
    tl.store(c_ptrs, out, mask=m_mask)


def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using a Triton kernel, with split-K reduction for high occupancy.

    - First, compute partial reductions per output row over K/SPLIT_K segments in parallel.
    - Then, sum partial results on CPU (torch.sum over dim=1) for the final output.
    """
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

    # Tile/block sizes
    BLOCK_M = 64  # smaller blocks to further reduce register pressure
    BLOCK_K = 256
    # SPLIT_K: number of segments to split K into
    # Choose SPLIT_K to be large enough to increase occupancy (e.g. 32 or 64)
    # 108 SMs: choose 64 so grid is (32,64) = 2048 programs
    SPLIT_K = 64

    # Output buffer for partial results: (M, SPLIT_K)
    # Each row has SPLIT_K partial sums in bfloat16
    partial_C = torch.empty((M, SPLIT_K), device=A.device, dtype=torch.bfloat16)

    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_cm, stride_cn = partial_C.stride()

    def grid(meta):
        return (triton.cdiv(M, meta['BLOCK_M']), meta['SPLIT_K'])

    _matvec_splitk_kernel[grid](
        A,
        Bv,
        partial_C,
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
        SPLIT_K=SPLIT_K,
        num_warps=2,
        num_stages=2,
    )

    # Final reduction: sum across SPLIT_K segments to get (M,1) output
    # This is a single row-wise reduction over SPLIT_K, which is small (<=64). Perform on CPU for simplicity.
    # If strict device-only needed, use .sum(dim=1, keepdim=True, dtype=partial_C.dtype)
    return partial_C.sum(dim=1, keepdim=True)
