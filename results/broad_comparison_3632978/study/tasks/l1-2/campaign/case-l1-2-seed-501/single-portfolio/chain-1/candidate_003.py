import triton
import triton.language as tl

@triton.jit
def matmul_tensor_fused_tiles(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n2 = tl.program_id(1)  # Each program covers two adjacent BN tiles in N

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n0 = (pid_n2 * 2) * BN + tl.arange(0, BN)      # First BN tile in N
    offs_n1 = (pid_n2 * 2 + 1) * BN + tl.arange(0, BN)  # Second BN tile in N

    acc0 = tl.full((BM, BN), 0.0, tl.float32)
    acc1 = tl.full((BM, BN), 0.0, tl.float32)
    offs_k = tl.arange(0, BK)

    for start_k in range(triton.cdiv(K, BK)):
        k_idx = start_k * BK + offs_k  # (BK,)
        # Load A tile: (BM, BK)
        a_tile = tl.load(A + offs_m[:, None] * K + k_idx[None, :],
                         (offs_m[:, None] < M) & (k_idx[None, :] < K), other=0.0)
        # Load B tile for first output subtile: (BK, BN)
        b0 = tl.load(B + k_idx[:, None] * N + offs_n0[None, :],
                     (k_idx[:, None] < K) & (offs_n0[None, :] < N), other=0.0)
        # Load B tile for second output subtile: (BK, BN)
        b1 = tl.load(B + k_idx[:, None] * N + offs_n1[None, :],
                     (k_idx[:, None] < K) & (offs_n1[None, :] < N), other=0.0)
        # Accumulate into each output subtile
        acc0 = tl.dot(a_tile, b0, acc0, input_precision='ieee')
        acc1 = tl.dot(a_tile, b1, acc1, input_precision='ieee')
    # Store both output subtiles with boundary masking
    mask_m = offs_m[:, None] < M
    mask_n0 = offs_n0[None, :] < N
    mask_n1 = offs_n1[None, :] < N
    tl.store(Y + offs_m[:, None] * N + offs_n0[None, :], acc0, mask_m & mask_n0)
    tl.store(Y + offs_m[:, None] * N + offs_n1[None, :], acc1, mask_m & mask_n1)

import torch
def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 32
    BN = 32
    BK = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, 2*BN))
    matmul_tensor_fused_tiles[grid](A, B, Y, M, N, K, BM, BN, BK, num_warps=4, num_stages=1)
    return Y
