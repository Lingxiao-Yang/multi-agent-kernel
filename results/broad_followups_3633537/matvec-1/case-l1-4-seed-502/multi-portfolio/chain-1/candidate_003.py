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

# Stage 1: each program computes a partial sum over a K tile for a single row
@triton.jit
def _matvec_partial_kernel(
    a_ptr,
    b_ptr,
    workspace_ptr,
    M,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_wm,
    stride_wn,
    BLOCK_K: tl.constexpr,
):
    pid_m = tl.program_id(0)  # row index
    pid_k = tl.program_id(1)  # tile index along K
    if pid_m >= M:
        return
    k0 = pid_k * BLOCK_K
    offs_k = k0 + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K
    a_ptrs = a_ptr + pid_m * stride_am + offs_k * stride_ak
    b_ptrs = b_ptr + offs_k * stride_bk + 0 * stride_bn
    a = tl.load(a_ptrs, mask=k_mask, other=0).to(tl.float32)
    b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
    acc = tl.sum(a * b, axis=0)
    workspace_ptrs = workspace_ptr + pid_m * stride_wm + pid_k * stride_wn
    tl.store(workspace_ptrs, acc, mask=True)

# Stage 2: each program reduces all K-tiles for a single row, in BLOCK_TILE steps
@triton.jit
def _matvec_reduce_kernel(
    workspace_ptr,
    out_ptr,
    M,
    n_tiles,
    stride_wm,
    stride_wn,
    stride_om,
    stride_on,
    BLOCK_TILE: tl.constexpr
):
    pid_m = tl.program_id(0)
    if pid_m >= M:
        return
    acc = 0.0
    n_full = n_tiles // BLOCK_TILE
    tail = n_tiles % BLOCK_TILE
    # Loop over full BLOCK_TILE chunks
    for tile_block in range(0, n_full):
        offs_tile = tile_block * BLOCK_TILE + tl.arange(0, BLOCK_TILE)
        workspace_ptrs = workspace_ptr + pid_m * stride_wm + offs_tile * stride_wn
        partials = tl.load(workspace_ptrs, mask=True, other=0.0)
        acc += tl.sum(partials, axis=0)
    # Handle the tail (possibly partial block)
    if tail != 0:
        offs_tile = n_full * BLOCK_TILE + tl.arange(0, BLOCK_TILE)
        tile_mask = offs_tile < n_tiles
        workspace_ptrs = workspace_ptr + pid_m * stride_wm + offs_tile * stride_wn
        partials = tl.load(workspace_ptrs, mask=tile_mask, other=0.0)
        acc += tl.sum(partials, axis=0)
    # Write result as bfloat16
    out_ptrs = out_ptr + pid_m * stride_om + 0 * stride_on
    tl.store(out_ptrs, acc.to(tl.bfloat16), mask=True)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    # Argument checks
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
    # Parameters
    BLOCK_K = 128  # Partial tile for K
    BLOCK_TILE = 128  # Reduction tile for n_tiles in stage 2
    n_tiles = (K + BLOCK_K - 1) // BLOCK_K
    # Allocate workspace (float32)
    workspace = torch.empty((M, n_tiles), device=A.device, dtype=torch.float32)
    # Allocate output
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    # Strides (elements)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_wm, stride_wn = workspace.stride()
    stride_cm, stride_cn = C.stride()
    # Stage 1: compute partials
    grid0 = (M, n_tiles)
    _matvec_partial_kernel[grid0](
        A,
        Bv,
        workspace,
        M,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_wm,
        stride_wn,
        BLOCK_K,
        num_warps=1,
        num_stages=2,
    )
    # Stage 2: final reduction
    grid1 = (M,)
    _matvec_reduce_kernel[grid1](
        workspace,
        C,
        M,
        n_tiles,
        stride_wm,
        stride_wn,
        stride_cm,
        stride_cn,
        BLOCK_TILE,
        num_warps=1,
        num_stages=2,
    )
    return C
