import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row_offsets = pid_m * BM + tl.arange(0, BM)
    col_offsets = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k in range(0, K, BK):
        k_offsets = k + tl.arange(0, BK)
        mask_a = (row_offsets[:, None] < M) & (k_offsets[None, :] < K)
        mask_b = (k_offsets[:, None] < K) & (col_offsets[None, :] < N)
        a_tile = tl.load(A + row_offsets[:, None] * K + k_offsets[None, :], mask=mask_a, other=0.0)
        b_tile = tl.load(B + k_offsets[:, None] * N + col_offsets[None, :], mask=mask_b, other=0.0)
        acc += tl.dot(a_tile, b_tile)
    mask_y = (row_offsets[:, None] < M) & (col_offsets[None, :] < N)
    tl.store(Y + row_offsets[:, None]*N + col_offsets[None, :], acc, mask=mask_y)

import torch
def kernel_function(A, B):
    M, K = A.shape
    K_, N = B.shape
    assert K == K_, f"A: {A.shape}, B: {B.shape}"
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    # Increase tile sizes for better L2 reuse if possible (BM=64, BN=64, BK=64)
    BM = 64
    BN = 64
    BK = 64
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    matmul_tensor[grid](A, B, Y, M, N, K, BM, BN, BK, num_warps=8, num_stages=2)
    return Y
