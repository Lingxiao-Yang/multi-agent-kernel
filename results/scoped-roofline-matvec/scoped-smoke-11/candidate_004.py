# kernel.py
# Matrix-vector multiplication using Triton: C = A @ B
# This version uses tensor core (mma) intrinsics (via tl.dot) for the reduction, with BLOCK_M and BLOCK_K multiples of 16 for bfloat16 mma tiles.
# Accumulation is in float32. Output is bfloat16.

import triton
import triton.language as tl
import torch

@triton.jit
def _matvec_mma_kernel(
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
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    num_k_tiles = (K + BLOCK_K - 1) // BLOCK_K
    for tile_idx in range(0, num_k_tiles):
        offs_k = tile_idx * BLOCK_K + tl.arange(0, BLOCK_K)
        k_mask = offs_k < K
        # [BLOCK_M, BLOCK_K] tile of A
        a_ptrs = a_ptr + offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak
        a_tile = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0)
        # [BLOCK_K] tile of B (broadcast to [BLOCK_M, BLOCK_K])
        b_ptrs = b_ptr + offs_k * stride_bk + 0 * stride_bn
        b_tile = tl.load(b_ptrs, mask=k_mask, other=0)
        b_tile = tl.broadcast_to(b_tile, (BLOCK_M, BLOCK_K))
        # Use mma: For bfloat16, tl.dot enables tensor core acceleration if possible
        acc += tl.dot(a_tile, b_tile, allow_tf32=False)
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
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_cm, stride_cn = C.stride()
    BLOCK_M = 64  # Multiple of 16, for best mma utilization
    BLOCK_K = 128 # Multiple of 16/32, for bf16 mma
    def grid(meta):
        return (triton.cdiv(M, meta['BLOCK_M']),)
    _matvec_mma_kernel[grid](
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
