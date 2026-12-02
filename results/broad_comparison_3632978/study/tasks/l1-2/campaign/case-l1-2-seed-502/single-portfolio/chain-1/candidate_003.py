import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A, B, Y,
                  M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Each program instance computes a (BM, BN) tile of Y
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(triton.cdiv(K, BK)):
        ks = start * BK + kk
        a = tl.load(A + rows[:, None] * K + ks[None, :],
                    (rows[:, None] < M) & (ks[None, :] < K), other=0)
        b = tl.load(B + ks[:, None] * N + cols[None, :],
                    (ks[:, None] < K) & (cols[None, :] < N), other=0)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    tl.store(Y + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))

import torch
def kernel_function(A, B):
    # Output shape: (2048, 4096)
    M, K = A.shape
    K_, N = B.shape
    assert K == K_
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 64
    BN = 64
    BK = 64  # Increased from 32 to 64
    grid_m = (M + BM - 1) // BM  # 32
    grid_n = (N + BN - 1) // BN  # 64
    matmul_tensor[(grid_m, grid_n)](
        A, B, Y, M, N, K, BM, BN, BK,
        num_warps=4, num_stages=1
    )
    return Y
