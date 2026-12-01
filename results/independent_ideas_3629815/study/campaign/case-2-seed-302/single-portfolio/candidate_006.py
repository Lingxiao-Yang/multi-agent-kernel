import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start_k in range(0, K, BK):
        ks = start_k + tl.arange(0, BK)
        a_mask = (rows[:, None] < M) & (ks[None, :] < K)
        b_mask = (ks[:, None] < K) & (cols[None, :] < N)
        a_tile = tl.load(A + rows[:, None] * K + ks[None, :], mask=a_mask, other=0)
        b_tile = tl.load(B + ks[:, None] * N + cols[None, :], mask=b_mask, other=0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    y_mask = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask=y_mask)

import torch
def kernel_function(A, B):
    M, K = A.shape
    K_b, N = B.shape
    assert K == K_b
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 32
    BN = 64
    BK = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))  # (64, 64) for (2048,4096)
    matmul_tensor[grid](A, B, Y, M, N, K, BM, BN, BK, num_warps=4, num_stages=1)
    return Y
