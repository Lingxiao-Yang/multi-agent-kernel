import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Column-major block traversal: program_id(0) sweeps over blocks along columns (BN)
    # and program_id(1) over blocks along rows (BM)
    pid_n = tl.program_id(0)
    pid_m = tl.program_id(1)
    cols = pid_n * BN + tl.arange(0, BN)
    rows = pid_m * BM + tl.arange(0, BM)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start_k in range(0, triton.cdiv(K, BK)):
        kk = start_k * BK + tl.arange(0, BK)
        a = tl.load(A + rows[:, None] * K + kk[None, :],
                    (rows[:, None] < M) & (kk[None, :] < K), other=0)
        b = tl.load(B + kk[:, None] * N + cols[None, :],
                    (kk[:, None] < K) & (cols[None, :] < N), other=0)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    tl.store(Y + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))

import torch
def kernel_function(A, B):
    M, K = A.shape
    K_, N = B.shape
    assert K == K_, f"A.shape {A.shape}, B.shape {B.shape} inconsistent"
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 32
    BN = 32
    BK = 32
    grid_m = (M + BM - 1) // BM
    grid_n = (N + BN - 1) // BN
    # Swap grid mapping: (grid_n, grid_m) so pid 0 = column, pid 1 = row
    matmul_tensor[(grid_n, grid_m)](A, B, Y, M, N, K, BM, BN, BK, num_warps=4, num_stages=1)
    return Y
