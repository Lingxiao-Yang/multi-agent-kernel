import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row = pid_m * BM + tl.arange(0, BM)
    col = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        mask_a = (row[:, None] < M) & (k[None, :] < K)
        mask_b = (k[:, None] < K) & (col[None, :] < N)
        a_tile = tl.load(A + row[:, None] * K + k[None, :], mask=mask_a, other=0.0)
        b_tile = tl.load(B + k[:, None] * N + col[None, :], mask=mask_b, other=0.0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    out_mask = (row[:, None] < M) & (col[None, :] < N)
    tl.store(Y + row[:, None] * N + col[None, :], acc, mask=out_mask)

import torch
def kernel_function(A, B):
    M, K = A.shape
    Kb, N = B.shape
    assert K == Kb
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 32
    BN = 64  # Increased from 32 to 64 to bias tile toward stride-1 N
    BK = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    matmul_tensor[grid](A, B, Y, M, N, K, BM, BN, BK, num_warps=8, num_stages=1)
    return Y
