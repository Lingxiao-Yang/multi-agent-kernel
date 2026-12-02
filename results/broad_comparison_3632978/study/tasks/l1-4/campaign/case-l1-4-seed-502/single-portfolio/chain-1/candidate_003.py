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
"""
Implements a two-pass Triton matvec as follows:
1. First kernel: Each program computes a partial dot product for a chunk along K for one row. It writes a float32 partial sum to a (M, num_chunks) buffer.
2. Second kernel: For each row, sum the float32 partials along chunks and cast/store the final bfloat16 result in output.
All masking, stride, and shape logic is handled. Each kernel is launched with a grid size chosen to ensure SM coverage and efficient occupancy.
This version sets PARTIAL_K=8192 (was 16384), so num_chunks doubles to 128, and the partial buffer is still only 1 MB for the case at hand.
"""
import triton
import triton.language as tl
import torch

@triton.jit
def _partial_dot_kernel(
    a_ptr, b_ptr, partial_ptr,
    M, K, stride_am, stride_ak, stride_bk, stride_bn, stride_pm, stride_pk,
    PARTIAL_K: tl.constexpr
):
    # program ids
    pid_row = tl.program_id(0)   # row
    pid_chunk = tl.program_id(1) # partial K chunk
    offs_m = pid_row
    offs_k_chunk = pid_chunk * PARTIAL_K
    # mask for row and for partial K chunk
    row_mask = offs_m < M
    offs_k = offs_k_chunk + tl.arange(0, PARTIAL_K)
    k_mask = offs_k < K
    # A: [M, K], B: [K, 1], partial_ptr: [M, num_chunks]
    a_ptrs = a_ptr + offs_m * stride_am + offs_k * stride_ak
    b_ptrs = b_ptr + offs_k * stride_bk + 0 * stride_bn
    # Load, upcast to float32
    a = tl.load(a_ptrs, mask=row_mask & k_mask, other=0.0).to(tl.float32)
    b = tl.load(b_ptrs, mask=k_mask, other=0.0).to(tl.float32)
    # Dot product for this chunk
    acc = tl.sum(a * b, axis=0)
    # Store partial sum (float32) to [M, num_chunks]
    partial_ptrs = partial_ptr + offs_m * stride_pm + pid_chunk * stride_pk
    # Only store if row_mask (partial buffer always full num_chunks columns)
    tl.store(partial_ptrs, acc, mask=row_mask)

@triton.jit
def _final_reduce_kernel(
    partial_ptr, out_ptr, M, num_chunks, stride_pm, stride_pk, stride_om, stride_on
):
    pid_row = tl.program_id(0)
    offs_m = pid_row
    row_mask = offs_m < M
    # For this row, sum over chunks
    acc = tl.zeros((), dtype=tl.float32)
    for chunk in tl.range(0, num_chunks):
        p_ptr = partial_ptr + offs_m * stride_pm + chunk * stride_pk
        p = tl.load(p_ptr, mask=row_mask, other=0.0)
        acc += p
    # Cast to bfloat16 and store to output
    o_ptr = out_ptr + offs_m * stride_om + 0 * stride_on
    o = acc.to(tl.bfloat16)
    tl.store(o_ptr, o, mask=row_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Two-pass matvec: split K into chunks, partial reduction per chunk, then final reduction.
    Args:
        A: [M, K] bfloat16 CUDA tensor
        B: [K, 1] bfloat16 CUDA tensor (or [K], will be viewed as [K, 1])
    Returns:
        C: [M, 1] bfloat16 CUDA tensor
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
    # Output
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    # PARTIAL_K is now 8192 (was 16384)
    PARTIAL_K = 8192
    num_chunks = (K + PARTIAL_K - 1) // PARTIAL_K
    # Allocate partial buffer [M, num_chunks] float32
    partial = torch.empty((M, num_chunks), device=A.device, dtype=torch.float32)
    # Strides
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_pm, stride_pk = partial.stride()
    stride_cm, stride_cn = C.stride()
    # First pass: partial dot kernels
    grid0 = (M, num_chunks)
    _partial_dot_kernel[grid0](
        A, Bv, partial,
        M, K, stride_am, stride_ak, stride_bk, stride_bn, stride_pm, stride_pk,
        PARTIAL_K=PARTIAL_K,
        num_warps=4, num_stages=2)
    # Second pass: reduction over chunks for each row
    grid1 = (M,)
    _final_reduce_kernel[grid1](
        partial, C, M, num_chunks, stride_pm, stride_pk, stride_cm, stride_cn,
        num_warps=4, num_stages=2)
    return C
