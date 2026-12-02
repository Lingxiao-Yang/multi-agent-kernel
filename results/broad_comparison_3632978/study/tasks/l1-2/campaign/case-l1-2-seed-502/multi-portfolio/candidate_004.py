import triton
import triton.language as tl

@triton.jit
def matmul_tensor_multirow(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MF: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_mf = tl.program_id(1)
    # Calculate row and col indices for each fused tile (outside K-loop!)
    base_row0 = (pid_mf * MF + 0) * BM
    base_row1 = (pid_mf * MF + 1) * BM
    rows0 = base_row0 + tl.arange(0, BM)
    rows1 = base_row1 + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    # Local accumulators for each tile
    acc0 = tl.zeros((BM, BN), dtype=tl.float32)
    acc1 = tl.zeros((BM, BN), dtype=tl.float32)
    kk = tl.arange(0, BK)
    for start_k in range(0, triton.cdiv(K, BK)):
        ks = start_k * BK + kk  # (BK,)
        # Load A tiles for both fused rows
        a0 = tl.load(A + rows0[:, None] * K + ks[None, :],
                     (rows0[:, None] < M) & (ks[None, :] < K), other=0)
        a1 = tl.load(A + rows1[:, None] * K + ks[None, :],
                     (rows1[:, None] < M) & (ks[None, :] < K), other=0)
        # Shared B tile
        b = tl.load(B + ks[:, None] * N + cols[None, :],
                    (ks[:, None] < K) & (cols[None, :] < N), other=0)
        # Accumulate for both tiles
        acc0 = tl.dot(a0, b, acc0, input_precision='ieee')
        acc1 = tl.dot(a1, b, acc1, input_precision='ieee')
    # Store each tile, with boundary masking
    mask0 = (rows0[:, None] < M) & (cols[None, :] < N)
    mask1 = (rows1[:, None] < M) & (cols[None, :] < N)
    tl.store(Y + rows0[:, None] * N + cols[None, :], acc0, mask0)
    tl.store(Y + rows1[:, None] * N + cols[None, :], acc1, mask1)

import torch
def kernel_function(A, B):
    # Shapes: A: (2048, 8192), B: (8192, 4096)
    M, K = A.shape
    K2, N = B.shape
    assert K == K2 and M == 2048 and N == 4096
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 32
    BN = 32
    BK = 32
    MF = 2  # Multi-row tile factor
    grid = (triton.cdiv(N, BN), triton.cdiv(M, BM * MF))
    matmul_tensor_multirow[grid](A, B, Y, M, N, K, BM, BN, BK, MF, num_warps=4, num_stages=1)
    return Y
