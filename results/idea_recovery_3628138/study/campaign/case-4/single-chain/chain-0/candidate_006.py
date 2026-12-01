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
def _matvec_kernel(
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
    VEC_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    num_tiles = (K + BLOCK_K - 1) // BLOCK_K
    # Prefetch first tile (vectorized)
    k0 = 0 * BLOCK_K
    offs_k = k0 + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
    # Vectorize along K
    offs_k_vec = offs_k.reshape((BLOCK_K // VEC_K, VEC_K))
    k_mask_vec = k_mask.reshape((BLOCK_K // VEC_K, VEC_K))
    # Vectorized load of B
    b_ptrs_vec = b_ptr + (offs_k_vec * stride_bk + 0 * stride_bn)
    b_tile_vec = tl.load(b_ptrs_vec, mask=k_mask_vec, other=0, cache_modifier='cg') # [BK/V, V]
    # Collapse to [BK]
    b_tile = tl.reshape(b_tile_vec, (BLOCK_K,)).to(tl.float32)
    # Vectorized load of A
    a_ptrs_vec = a_ptr + (offs_m[:, None, None] * stride_am + offs_k_vec[None, :, :] * stride_ak)
    a_mask_vec = (m_mask[:, None, None] & k_mask_vec[None, :, :])
    a_tile_vec = tl.load(a_ptrs_vec, mask=a_mask_vec, other=0, cache_modifier='cg')
    a_tile = tl.reshape(a_tile_vec, (BLOCK_M, BLOCK_K)).to(tl.float32)
    for tile_idx in range(1, num_tiles):
        # Next tile vectorized
        k0_next = tile_idx * BLOCK_K
        offs_k_next = k0_next + tl.arange(0, BLOCK_K)
        k_mask_next = offs_k_next < K
        offs_k_next = tl.max_contiguous(tl.multiple_of(offs_k_next, BLOCK_K), BLOCK_K)
        offs_k_vec_next = offs_k_next.reshape((BLOCK_K // VEC_K, VEC_K))
        k_mask_vec_next = k_mask_next.reshape((BLOCK_K // VEC_K, VEC_K))
        b_ptrs_vec_next = b_ptr + (offs_k_vec_next * stride_bk + 0 * stride_bn)
        b_tile_vec_next = tl.load(b_ptrs_vec_next, mask=k_mask_vec_next, other=0, cache_modifier='cg')
        b_tile_next = tl.reshape(b_tile_vec_next, (BLOCK_K,)).to(tl.float32)
        a_ptrs_vec_next = a_ptr + (offs_m[:, None, None] * stride_am + offs_k_vec_next[None, :, :] * stride_ak)
        a_mask_vec_next = (m_mask[:, None, None] & k_mask_vec_next[None, :, :])
        a_tile_vec_next = tl.load(a_ptrs_vec_next, mask=a_mask_vec_next, other=0, cache_modifier='cg')
        a_tile_next = tl.reshape(a_tile_vec_next, (BLOCK_M, BLOCK_K)).to(tl.float32)
        acc += tl.sum(a_tile * b_tile[None, :], axis=1)
        a_tile = a_tile_next
        b_tile = b_tile_next
        k_mask = k_mask_next
    acc += tl.sum(a_tile * b_tile[None, :], axis=1)
    out = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + (offs_m * stride_cm + 0 * stride_cn)
    tl.store(c_ptrs, out, mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using a Triton kernel with software pipelining and vectorized loads for K-tiles.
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
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_cm, stride_cn = C.stride()
    BLOCK_M = 16
    BLOCK_K = 512
    VEC_K = 2  # Load 2 bfloat16 values at a time (float32-wide)
    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]),)
    _matvec_kernel[grid](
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
        VEC_K=VEC_K,
        num_warps=8,
        num_stages=2,
    )
    return C
