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
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    # Software pipelining: unroll reduction by 2
    num_tiles = (K + BLOCK_K - 1) // BLOCK_K
    # Preload first two tiles (if present)
    offs_k0 = 0 + tl.arange(0, BLOCK_K)
    k0_mask = offs_k0 < K
    offs_k0 = tl.max_contiguous(tl.multiple_of(offs_k0, BLOCK_K), BLOCK_K)
    a_ptrs0 = a_ptr + (offs_m[:, None] * stride_am + offs_k0[None, :] * stride_ak)
    b_ptrs0 = b_ptr + (offs_k0 * stride_bk + 0 * stride_bn)
    a_tile0 = tl.load(a_ptrs0, mask=(m_mask[:, None] & k0_mask[None, :]), other=0).to(tl.float32)
    b_tile0 = tl.load(b_ptrs0, mask=k0_mask, other=0).to(tl.float32)
    # If more than one tile, preload tile 1
    if num_tiles > 1:
        offs_k1 = BLOCK_K + tl.arange(0, BLOCK_K)
        k1_mask = offs_k1 < K
        offs_k1 = tl.max_contiguous(tl.multiple_of(offs_k1, BLOCK_K), BLOCK_K)
        a_ptrs1 = a_ptr + (offs_m[:, None] * stride_am + offs_k1[None, :] * stride_ak)
        b_ptrs1 = b_ptr + (offs_k1 * stride_bk + 0 * stride_bn)
        a_tile1 = tl.load(a_ptrs1, mask=(m_mask[:, None] & k1_mask[None, :]), other=0).to(tl.float32)
        b_tile1 = tl.load(b_ptrs1, mask=k1_mask, other=0).to(tl.float32)
    for t in range(num_tiles):
        # Always have at least tile0 valid
        a_tile = a_tile0
        b_tile = b_tile0
        # Preload next tile if it exists and not last iteration
        if t + 2 < num_tiles:
            offs_k_next = (t + 2) * BLOCK_K + tl.arange(0, BLOCK_K)
            k_next_mask = offs_k_next < K
            offs_k_next = tl.max_contiguous(tl.multiple_of(offs_k_next, BLOCK_K), BLOCK_K)
            a_ptrs_next = a_ptr + (offs_m[:, None] * stride_am + offs_k_next[None, :] * stride_ak)
            b_ptrs_next = b_ptr + (offs_k_next * stride_bk + 0 * stride_bn)
            a_tile_next = tl.load(a_ptrs_next, mask=(m_mask[:, None] & k_next_mask[None, :]), other=0).to(tl.float32)
            b_tile_next = tl.load(b_ptrs_next, mask=k_next_mask, other=0).to(tl.float32)
        # Compute on tile0
        acc += tl.sum(a_tile * b_tile[None, :], axis=1)
        # Advance pipeline
        if num_tiles == 1:
            break
        if t == 0:
            a_tile0 = a_tile1
            b_tile0 = b_tile1
        elif t + 2 < num_tiles:
            a_tile0 = a_tile1
            b_tile0 = b_tile1
            a_tile1 = a_tile_next
            b_tile1 = b_tile_next
        else:
            # Last tile (when t + 2 >= num_tiles): just advance tile0 to tile1, tile1 is not refilled
            a_tile0 = a_tile1
            b_tile0 = b_tile1
    # Store result
    out = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + (offs_m * stride_cm + 0 * stride_cn)
    tl.store(c_ptrs, out, mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Matrix-vector multiplication: C = A @ B using a single Triton kernel.
    - Software-pipelined reduction loop, with manual preloading of two K-tiles
    - Maintains vectorized loads, correct masking, stride, dtype, output shape
    - No unsupported APIs; all loads/stores are masked and coalesced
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
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_cm, stride_cn = C.stride()
    BLOCK_M = 16
    BLOCK_K = 512
    def grid(meta):
        return (triton.cdiv(M, meta['BLOCK_M']),)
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
        num_warps=4,
        num_stages=2,
    )
    return C
