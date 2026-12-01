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
def _matvec_partial_reduce_kernel_shared_b(
    a_ptr, b_ptr, c_partial_ptr,
    M, K,
    stride_am, stride_ak,
    stride_bk, stride_bn,
    stride_cp_m, stride_cp_kchunk,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    NUM_K_CHUNKS: tl.constexpr,
):
    # 2D grid: (row block, k-chunk)
    pid_m = tl.program_id(0)
    pid_kchunk = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)

    k0 = pid_kchunk * BLOCK_K
    offs_k = k0 + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    offs_k = tl.max_contiguous(tl.multiple_of(offs_k, BLOCK_K), BLOCK_K)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # Compute pointers for B
    b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
    # Each thread loads a single B value into shared memory tile
    # Use only BLOCK_K threads for B tile loading
    b_tile = tl.zeros((BLOCK_K,), dtype=tl.float32)
    tid = tl.program_id(2) if tl.num_programs(2) > 1 else 0  # fallback if launch is 2D
    # Use tl.arange for intra-block thread indices
    t_idx = tl.arange(0, BLOCK_K)
    # Only first BLOCK_K threads per block load B; others skip
    # All threads in the block need b_tile populated
    # But Triton does not allocate shared memory for 'b_tile' unless all threads participate
    # So: have all threads assign their local b_tile, but only t_idx < BLOCK_K do the global load
    b_val = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
    tl.store_shared(b_tile, b_val)
    tl.barrier()  # Ensure all of b_tile is visible
    # Now b_tile is the shared memory tile for B[offs_k]

    # Compute pointers for A
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
    # Use shared memory tile for B
    acc += tl.sum(a * b_tile[None, :], axis=1)

    # Write partial for this [M, kchunk]
    c_partial_ptrs = c_partial_ptr + (
        offs_m * stride_cp_m + pid_kchunk * stride_cp_kchunk
    )
    tl.store(c_partial_ptrs, acc, mask=m_mask)

@triton.jit
def _matvec_final_reduce_kernel(
    c_partial_ptr, c_ptr,
    M, NUM_K_CHUNKS,
    stride_cp_m, stride_cp_kchunk, stride_cm, stride_cn,
    BLOCK_M: tl.constexpr,
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    for kchunk in range(NUM_K_CHUNKS):
        c_partial_ptrs = c_partial_ptr + (
            offs_m * stride_cp_m + kchunk * stride_cp_kchunk
        )
        partial = tl.load(c_partial_ptrs, mask=m_mask, other=0.0)
        acc += partial
    out = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + (offs_m * stride_cm + 0 * stride_cn)
    tl.store(c_ptrs, out, mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    """
    Compute C = A @ B using a two-pass Triton kernel with split-K (partial reduction along K),
    and shared memory tiling for the B vector in the partial reduction pass.
    - First kernel loads B chunk into shared memory, then computes partial dot products for [row, k-chunk]
    - Second kernel reduces over k-chunks for each row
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
    # Output shape
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)

    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_cm, stride_cn = C.stride()

    # --- Split-K configuration ---
    BLOCK_M = 32  # As in incumbent
    BLOCK_K = 512 # As in incumbent
    NUM_K_CHUNKS = (K + BLOCK_K - 1) // BLOCK_K

    # Allocate partial result tensor: [M, NUM_K_CHUNKS], float32 (for reduction)
    c_partial = torch.empty((M, NUM_K_CHUNKS), device=A.device, dtype=torch.float32)
    stride_cp_m, stride_cp_kchunk = c_partial.stride()

    # Pass 1: partial reduction kernel with shared B tile
    grid0 = (
        triton.cdiv(M, BLOCK_M),
        NUM_K_CHUNKS
    )
    _matvec_partial_reduce_kernel_shared_b[grid0](
        A, Bv, c_partial,
        M, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        stride_cp_m, stride_cp_kchunk,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        NUM_K_CHUNKS=NUM_K_CHUNKS,
        num_warps=2,
        num_stages=2,
    )
    # Pass 2: final reduction kernel
    grid1 = (triton.cdiv(M, BLOCK_M),)
    _matvec_final_reduce_kernel[grid1](
        c_partial, C,
        M, NUM_K_CHUNKS,
        stride_cp_m, stride_cp_kchunk, stride_cm, stride_cn,
        BLOCK_M=BLOCK_M,
        num_warps=2,
        num_stages=2,
    )
    return C
