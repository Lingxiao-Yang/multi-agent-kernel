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

# First kernel: computes partial reductions over K tiles
@triton.jit
def _matvec_partial_reduction(
    a_ptr, b_ptr, partial_ptr,
    M, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_pm, stride_pk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)  # row tile
    pid_k = tl.program_id(1)  # K tile
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    k0 = pid_k * BLOCK_K
    offs_k = k0 + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    # Pointers for [BLOCK_M, BLOCK_K] tile in A, [BLOCK_K] in B
    a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
    b_ptrs = b_ptr + offs_k * stride_bk + 0 * stride_bn
    # Load A/B and accumulate along K
    a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
    b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
    acc = tl.sum(a * b[None, :], axis=1)  # (BLOCK_M,)
    # Store fp32 partial result at (offs_m, pid_k)
    p_ptrs = partial_ptr + offs_m * stride_pm + pid_k * stride_pk
    tl.store(p_ptrs, acc, mask=m_mask)

# Second kernel: reduces partials along K and writes BF16 output
@triton.jit
def _matvec_reduce_partials(
    partial_ptr, c_ptr,
    M, num_K_tiles,
    stride_pm, stride_pk,
    stride_cm, stride_cn,
    BLOCK_M: tl.constexpr
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for pid_k in tl.range(0, num_K_tiles):
        p_ptrs = partial_ptr + offs_m * stride_pm + pid_k * stride_pk
        part = tl.load(p_ptrs, mask=m_mask, other=0.0)
        acc += part
    out = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + offs_m * stride_cm + 0 * stride_cn
    tl.store(c_ptrs, out, mask=m_mask)


def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Matrix-vector multiply C = A @ B for A [M,K], B [K,1], C [M,1], all bfloat16 on CUDA.
    Two-stage reduction: split K into many tiles, compute partial reductions, then finalize.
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
            raise ValueError(
                f"When B is 1D, expected shape [K]={K}, but got {tuple(B.shape)}"
            )
        Bv = B.view(K, 1)
    elif B.ndim == 2:
        if B.shape[0] != K or B.shape[1] != 1:
            raise ValueError(
                f"B must be [K, 1], got {tuple(B.shape)} (K must match A.shape[1])"
            )
        Bv = B
    else:
        raise ValueError("B must be 1D [K] or 2D [K, 1].")

    # Output allocation
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)

    # Tiling parameters: pick small block for K to increase grid size
    BLOCK_M = 128
    BLOCK_K = 4096  # 1M/4096 = 256 tiles for K
    num_K_tiles = (K + BLOCK_K - 1) // BLOCK_K

    # Partial buffer: [M, num_K_tiles], fp32 for precision
    partial = torch.empty((M, num_K_tiles), device=A.device, dtype=torch.float32)

    # Strides
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_pk = partial.stride()
    stride_cm, stride_cn = C.stride()

    # First kernel: partial reductions (grid = [num_M_tiles, num_K_tiles])
    def grid_partial(meta):
        return (triton.cdiv(M, meta['BLOCK_M']), num_K_tiles)

    _matvec_partial_reduction[grid_partial](
        A, Bv, partial,
        M, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_pm, stride_pk,
        BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K,
        num_warps=4, num_stages=2
    )

    # Second kernel: reduction over K tiles (grid = [num_M_tiles])
    def grid_reduce(meta):
        return (triton.cdiv(M, meta['BLOCK_M']),)

    _matvec_reduce_partials[grid_reduce](
        partial, C,
        M, num_K_tiles,
        stride_pm, stride_pk,
        stride_cm, stride_cn,
        BLOCK_M=BLOCK_M,
        num_warps=4, num_stages=1
    )

    return C
