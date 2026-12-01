import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        # Masks for boundary conditions
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask_k = offs_k < K
        # Load tiles from A and B with masking for boundaries
        a_tile = tl.load(
            A + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :], other=0.0)
        b_tile = tl.load(
            B + offs_k[:, None] * N + offs_n[None, :],
            mask=mask_k[:, None] & mask_n[None, :], other=0.0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    # Write back result with masking for output boundaries
    mask_out = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask_out)

import torch

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    M, K = A.shape
    Kb, N = B.shape
    assert K == Kb
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    # Tile sizes
    BM = 64
    BN = 64
    BK = 32
    # Compute launch grid
    grid_m = (M + BM - 1) // BM
    grid_n = (N + BN - 1) // BN
    matmul_tensor[(grid_m, grid_n)](
        A, B, Y, M, N, K, BM, BN, BK,
        num_warps=8, num_stages=2
    )
    return Y
