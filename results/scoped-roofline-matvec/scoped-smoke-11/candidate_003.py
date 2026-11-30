# kernel.py
# Matrix-vector multiplication using Triton: C = A @ B
# This version restructures the reduction over K so that all tl.arange arguments are compile-time constants.
# The reduction is tiled and unrolled in fixed BLOCK_K steps, with masking for K boundaries (for tensor core suitability).
# All accumulation is in float32 for bfloat16 input, result is stored in bfloat16.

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
    # Program index along M (row block id)
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)

    # Compute number of K tiles (ceil division, so handle possible ragged boundary)
    num_k_tiles = (K + BLOCK_K - 1) // BLOCK_K
    for tile_idx in range(0, num_k_tiles):
        offs_k = tile_idx * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K

        # Compute ptrs for this tile
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        b_ptrs = b_ptr + offs_k * stride_bk + 0 * stride_bn

        # Masked loads, result is [BLOCK_M, BLOCK_K] and [BLOCK_K]
        a_tile = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
        b_tile = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)

        # Accumulate dot product for each row (sum over K axis)
        acc += tl.sum(a_tile * b_tile[None, :], axis=1)

    # Store output (convert to bfloat16)
    out = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + offs_m * stride_cm + 0 * stride_cn
    tl.store(c_ptrs, out, mask=m_mask)


def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    # Input validation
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
    # Allocate output
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    # Extract strides
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_cm, stride_cn = C.stride()
    # Tile sizes: keep K tile a multiple of 16 for mma/tensor core suitability
    BLOCK_M = 64
    BLOCK_K = 128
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
