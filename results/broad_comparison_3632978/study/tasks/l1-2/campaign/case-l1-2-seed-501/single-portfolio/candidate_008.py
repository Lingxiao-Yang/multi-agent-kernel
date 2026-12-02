import triton
import triton.language as tl

@triton.jit
def matmul_tensor_fused_A_tiles(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m2 = tl.program_id(0)  # Each program covers two adjacent BM tiles in M
    pid_n = tl.program_id(1)

    offs_m0 = (pid_m2 * 2) * BM + tl.arange(0, BM)      # First BM tile in M
    offs_m1 = (pid_m2 * 2 + 1) * BM + tl.arange(0, BM)  # Second BM tile in M
    offs_n = pid_n * BN + tl.arange(0, BN)

    acc0 = tl.full((BM, BN), 0.0, tl.float32)
    acc1 = tl.full((BM, BN), 0.0, tl.float32)
    offs_k = tl.arange(0, BK)

    for start_k in range(triton.cdiv(K, BK)):
        k_idx = start_k * BK + offs_k  # (BK,)
        # Load A tile for the first output subtile (BM, BK)
        a0 = tl.load(A + offs_m0[:, None] * K + k_idx[None, :],
                     (offs_m0[:, None] < M) & (k_idx[None, :] < K), other=0.0)
        # Load A tile for the second output subtile (BM, BK)
        a1 = tl.load(A + offs_m1[:, None] * K + k_idx[None, :],
                     (offs_m1[:, None] < M) & (k_idx[None, :] < K), other=0.0)
        # Load B tile (BK, BN)
        b = tl.load(B + k_idx[:, None] * N + offs_n[None, :],
                    (k_idx[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        # Accumulate into each output subtile
        acc0 = tl.dot(a0, b, acc0, input_precision='ieee')
        acc1 = tl.dot(a1, b, acc1, input_precision='ieee')
    # Store both output subtiles with boundary masking
    mask_m0 = offs_m0[:, None] < M
    mask_m1 = offs_m1[:, None] < M
    mask_n = offs_n[None, :] < N
    tl.store(Y + offs_m0[:, None] * N + offs_n[None, :], acc0, mask_m0 & mask_n)
    tl.store(Y + offs_m1[:, None] * N + offs_n[None, :], acc1, mask_m1 & mask_n)

import torch
def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 32
    BN = 32
    BK = 32
    grid = (triton.cdiv(M, 2*BM), triton.cdiv(N, BN))
    matmul_tensor_fused_A_tiles[grid](A, B, Y, M, N, K, BM, BN, BK, num_warps=4, num_stages=1)
    return Y
