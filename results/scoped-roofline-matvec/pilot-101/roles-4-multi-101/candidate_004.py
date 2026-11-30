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
def _matvec_kernel_2d(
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
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    m_mask = offs_m < M
    n_mask = offs_n < 1  # Only one output column in this matvec
    # Help compiler with alignment
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
    offs_n = tl.max_contiguous(tl.multiple_of(offs_n, BLOCK_N), BLOCK_N)
    # Accumulator
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in tl.range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
        # Load a BLOCK_M x BLOCK_K slice from A
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        # Load BLOCK_K elements from B (always column 0)
        b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        # Outer product: for all valid m, acc[m, 0] += sum_k a[m, k] * b[k]
        acc += tl.sum(a * b[None, :], axis=1)[:, None]  # (BLOCK_M, 1)
    out = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + (offs_m[:, None] * stride_cm + offs_n[None, :] * stride_cn)
    tl.store(c_ptrs, out, mask=(m_mask[:, None] & n_mask[None, :]))

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Matrix-vector multiplication with Triton, using a 2D launch grid: C = A @ B
    Inputs:
      A: [M, K] bfloat16 CUDA tensor
      B: [K, 1] or [K] bfloat16 CUDA tensor
    Returns:
      C: [M, 1] bfloat16 CUDA tensor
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
    BLOCK_N = 1
    BLOCK_K = 512
    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]), triton.cdiv(1, meta["BLOCK_N"]))
    _matvec_kernel_2d[grid](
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
        BLOCK_N=BLOCK_N,
        BLOCK_K=BLOCK_K,
        num_warps=4,
        num_stages=2,
    )
    return C
