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
def _matvec_partial_kernel(
    a_ptr,
    b_ptr,
    acc_ptr,  # FP32 partial sum buffer [M, 1]
    M,
    K,
    k_start,
    k_end,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_accm,
    stride_accn,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    ADD: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    # Loop over K in [k_start, k_end) in BLOCK_K steps
    for k0 in tl.range(0, k_end - k_start, BLOCK_K):
        k_base = k_start + k0
        offs_k = k_base + tl.arange(0, BLOCK_K)
        k_mask = (offs_k < k_end) & (offs_k < K)
        offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)
        a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
        b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
        a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
        acc += tl.sum(a * b[None, :], axis=1)
    # Add to or write to accumulator buffer (FP32)
    acc_ptrs = acc_ptr + (offs_m * stride_accm + 0 * stride_accn)
    if ADD:
        prev = tl.load(acc_ptrs, mask=m_mask, other=0.0)
        acc = acc + prev
    tl.store(acc_ptrs, acc, mask=m_mask)

@triton.jit
def _cast_fp32_to_bf16_kernel(
    acc_ptr,
    out_ptr,
    M,
    stride_accm,
    stride_accn,
    stride_outm,
    stride_outn,
    BLOCK_M: tl.constexpr
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    acc_ptrs = acc_ptr + (offs_m * stride_accm + 0 * stride_accn)
    out_ptrs = out_ptr + (offs_m * stride_outm + 0 * stride_outn)
    acc = tl.load(acc_ptrs, mask=m_mask, other=0.0)
    out = acc.to(tl.bfloat16)
    tl.store(out_ptrs, out, mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using a two-pass K-split Triton matvec for reduced register pressure.
    Accumulate in FP32 in an intermediate buffer, then cast to BF16.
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
    # Allocate output C [M, 1] and intermediate FP32 acc [M, 1]
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    ACC = torch.zeros((M, 1), device=A.device, dtype=torch.float32)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_accm, stride_accn = ACC.stride()
    stride_cm, stride_cn = C.stride()
    BLOCK_M = 128
    BLOCK_K = 256
    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]),)
    # First half K
    k_split = (K + 1) // 2
    _matvec_partial_kernel[grid](
        A,
        Bv,
        ACC,
        M,
        K,
        0,
        k_split,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_accm,
        stride_accn,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        ADD=False,
        num_warps=4,
        num_stages=2,
    )
    # Second half K (add in place)
    _matvec_partial_kernel[grid](
        A,
        Bv,
        ACC,
        M,
        K,
        k_split,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_accm,
        stride_accn,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        ADD=True,
        num_warps=4,
        num_stages=2,
    )
    # Cast to BF16 output
    _cast_fp32_to_bf16_kernel[grid](
        ACC,
        C,
        M,
        stride_accm,
        stride_accn,
        stride_cm,
        stride_cn,
        BLOCK_M=BLOCK_M,
        num_warps=2,
        num_stages=1,
    )
    return C
