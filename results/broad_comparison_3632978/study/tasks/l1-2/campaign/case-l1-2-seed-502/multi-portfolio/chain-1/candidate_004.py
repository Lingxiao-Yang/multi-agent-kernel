import triton
import triton.language as tl

@triton.jit
def matmul_striped(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, STRIPE: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n_stripe = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    # Each program computes STRIPE adjacent BN blocks
    cols = pid_n_stripe * (BN * STRIPE) + tl.arange(0, BN * STRIPE)
    acc = tl.full((BM, BN * STRIPE), 0, tl.float32)
    for start_k in range(0, K, BK):
        # K tile
        ks = start_k + tl.arange(0, BK)
        k_mask = ks < K
        # Load A tile: BM x BK
        a_tile = tl.load(A + rows[:, None] * K + ks[None, :],
                        (rows[:, None] < M) & k_mask[None, :], other=0)
        # Load B tile: BK x (BN*STRIPE)
        b_tile = tl.load(B + ks[:, None] * N + cols[None, :],
                        k_mask[:, None] & (cols[None, :] < N), other=0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    # Store result
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask)

import torch
def kernel_function(A, B):
    # Problem shape
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM, BN, BK, STRIPE = 64, 32, 32, 8  # STRIPE increased from 4 to 8; BN*STRIPE=256 (power of two)
    # Each program computes BM x (BN*STRIPE) outputs
    grid_m = (M + BM - 1) // BM
    grid_n = (N + BN * STRIPE - 1) // (BN * STRIPE)
    matmul_striped[(grid_m, grid_n)](A, B, Y, M, N, K, BM, BN, BK, STRIPE, num_warps=4, num_stages=1)
    return Y
