import triton
import triton.language as tl

@triton.jit
def matmul_tensor_pipelined(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    num_k_tiles = (K + BK - 1) // BK
    # Allocate two local tile buffers for double buffering
    a_tile0 = tl.zeros((BM, BK), tl.float32)
    a_tile1 = tl.zeros((BM, BK), tl.float32)
    b_tile0 = tl.zeros((BK, BN), tl.float32)
    b_tile1 = tl.zeros((BK, BN), tl.float32)
    # Prefetch first tiles
    k0 = 0
    offs_k0 = k0 * BK + tl.arange(0, BK)
    a_mask0 = (offs_m[:, None] < M) & (offs_k0[None, :] < K)
    b_mask0 = (offs_k0[:, None] < K) & (offs_n[None, :] < N)
    a_tile0 = tl.load(A + offs_m[:, None] * K + offs_k0[None, :], mask=a_mask0, other=0.0)
    b_tile0 = tl.load(B + offs_k0[:, None] * N + offs_n[None, :], mask=b_mask0, other=0.0)
    for k in range(1, num_k_tiles+1):
        swap = (k % 2) == 1
        # Prefetch next tile if not the last iteration
        if k < num_k_tiles:
            offs_k1 = k * BK + tl.arange(0, BK)
            a_mask1 = (offs_m[:, None] < M) & (offs_k1[None, :] < K)
            b_mask1 = (offs_k1[:, None] < K) & (offs_n[None, :] < N)
            if swap:
                a_tile1 = tl.load(A + offs_m[:, None] * K + offs_k1[None, :], mask=a_mask1, other=0.0)
                b_tile1 = tl.load(B + offs_k1[:, None] * N + offs_n[None, :], mask=b_mask1, other=0.0)
            else:
                a_tile0 = tl.load(A + offs_m[:, None] * K + offs_k1[None, :], mask=a_mask1, other=0.0)
                b_tile0 = tl.load(B + offs_k1[:, None] * N + offs_n[None, :], mask=b_mask1, other=0.0)
        # Compute using the prefetched tile
        if swap:
            acc = tl.dot(a_tile0, b_tile0, acc, input_precision='ieee')
        else:
            acc = tl.dot(a_tile1, b_tile1, acc, input_precision='ieee')
    # Store
    out_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask=out_mask)

import torch
def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    BM = 64
    BN = 64
    BK = 64
    grid_m = (M + BM - 1) // BM
    grid_n = (N + BN - 1) // BN
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    matmul_tensor_pipelined[(grid_m, grid_n)](
        A, B, Y, M, N, K, BM, BN, BK,
        num_warps=8, num_stages=1
    )
    return Y
