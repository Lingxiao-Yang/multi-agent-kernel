import triton
import triton.language as tl

@triton.jit
def matmul_tensor_multirow(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, MF: tl.constexpr):
    pid_n = tl.program_id(0)
    pid_mf = tl.program_id(1)
    acc = tl.zeros((MF, BM, BN), dtype=tl.float32)
    kk = tl.arange(0, BK)
    for start_k in range(0, triton.cdiv(K, BK)):
        ks = start_k * BK + kk  # (BK,)
        for mf in range(MF):
            base_row = (pid_mf * MF + mf) * BM
            rows = base_row + tl.arange(0, BM)
            cols = pid_n * BN + tl.arange(0, BN)
            a = tl.load(A + rows[:, None] * K + ks[None, :],
                        (rows[:, None] < M) & (ks[None, :] < K), other=0)
            b = tl.load(B + ks[:, None] * N + cols[None, :],
                        (ks[:, None] < K) & (cols[None, :] < N), other=0)
            acc[mf, :, :] = tl.dot(a, b, acc[mf, :, :], input_precision='ieee')
    # Store each tile
    for mf in range(MF):
        base_row = (pid_mf * MF + mf) * BM
        rows = base_row + tl.arange(0, BM)
        cols = pid_n * BN + tl.arange(0, BN)
        mask = (rows[:, None] < M) & (cols[None, :] < N)
        tl.store(Y + rows[:, None] * N + cols[None, :], acc[mf], mask)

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
