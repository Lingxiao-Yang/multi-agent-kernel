import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Column-major tile traversal: program_id(1) (col) is the fastest-moving index
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    cols = pid_n * BN + tl.arange(0, BN)
    rows = pid_m * BM + tl.arange(0, BM)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, triton.cdiv(K, BK)):
        ks = start * BK + tl.arange(0, BK)
        a = tl.load(A + rows[:, None] * K + ks[None, :], (rows[:, None] < M) & (ks[None, :] < K), other=0)
        b = tl.load(B + ks[:, None] * N + cols[None, :], (ks[:, None] < K) & (cols[None, :] < N), other=0)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))

import torch
def kernel_function(A, B):
    # Shapes: A: (2048, 8192), B: (8192, 4096)
    M, K = A.shape
    K2, N = B.shape
    assert K == K2 and M == 2048 and N == 4096
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 32
    BN = 32
    BK = 64  # Increased K tile size as per plan
    grid = (triton.cdiv(N, BN), triton.cdiv(M, BM))  # Col-major: N outer, M inner
    matmul_tensor[grid](A, B, Y, M, N, K, BM, BN, BK, num_warps=4, num_stages=1)
    return Y
