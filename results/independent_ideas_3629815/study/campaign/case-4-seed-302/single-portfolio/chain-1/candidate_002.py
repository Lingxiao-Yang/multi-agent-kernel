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
    VEC: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # Vectorized loading for B
    for k0 in tl.range(0, K, BLOCK_K):
        # For B: load [BLOCK_K // VEC, VEC] contiguous vectors
        offs_k_tile = k0 + tl.arange(0, BLOCK_K)
        k_mask_tile = offs_k_tile < K
        # For A, load as before
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k_tile[None, :] * stride_ak)
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask_tile[None, :]), other=0).to(tl.float32)

        # Vectorized B load
        offs_k_vec = k0 + tl.arange(0, BLOCK_K, VEC)
        offs_k_vec = tl.max_contiguous(tl.multiple_of(offs_k_vec, BLOCK_K // VEC), BLOCK_K // VEC)
        b_ptrs_vec = b_ptr + (offs_k_vec[:, None] * stride_bk + tl.arange(0, VEC)[None, :] * stride_bk + 0 * stride_bn)
        # Compute mask for each vector
        k_mask_vec = (offs_k_vec[:, None] + tl.arange(0, VEC)[None, :]) < K
        b_vec = tl.load(b_ptrs_vec, mask=k_mask_vec, other=0).to(tl.float32)  # shape [BLOCK_K//VEC, VEC]
        # Flatten to [BLOCK_K]
        b = tl.reshape(b_vec, (BLOCK_K,))
        # Mask b with tile mask
        b = tl.where(k_mask_tile, b, 0)
        acc += tl.sum(a * b[None, :], axis=1)

    out = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + (offs_m * stride_cm + 0 * stride_cn)
    tl.store(c_ptrs, out, mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using a single Triton kernel. Vectorizes B loads for better memory bandwidth.
    Args:
        A: [M, K] BF16 CUDA tensor
        B: [K, 1] BF16 CUDA tensor (also accepts shape [K], it will be viewed as [K, 1])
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
    BLOCK_M = 64
    BLOCK_K = 256
    VEC = 4  # Use 4-wide vectorized loads for B
    assert BLOCK_K % VEC == 0, "BLOCK_K must be divisible by VEC for vectorized B loads"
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
        VEC=VEC,
        num_warps=4,
        num_stages=2,
    )
    return C
