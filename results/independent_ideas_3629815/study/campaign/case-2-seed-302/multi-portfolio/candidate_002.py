import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    row_offsets = tl.program_id(0) * BM + tl.arange(0, BM)
    col_offsets = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for k_block in range(0, K, BK):
        k_indices = k_block + tl.arange(0, BK)
        a_mask = (row_offsets[:, None] < M) & (k_indices[None, :] < K)
        b_mask = (k_indices[:, None] < K) & (col_offsets[None, :] < N)
        a_tile = tl.load(A + row_offsets[:, None] * K + k_indices[None, :], mask=a_mask, other=0.0)
        b_tile = tl.load(B + k_indices[:, None] * N + col_offsets[None, :], mask=b_mask, other=0.0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    out_mask = (row_offsets[:, None] < M) & (col_offsets[None, :] < N)
    tl.store(Y + row_offsets[:, None] * N + col_offsets[None, :], acc, mask=out_mask)

import torch
def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 64
    BN = 64
    BK = 64
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    matmul_tensor[grid](A, B, Y, M, N, K, BM, BN, BK, num_warps=8, num_stages=2)
    return Y
