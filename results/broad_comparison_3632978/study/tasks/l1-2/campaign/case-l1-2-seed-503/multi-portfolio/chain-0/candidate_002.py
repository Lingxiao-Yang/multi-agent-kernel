import triton
import triton.language as tl
import torch

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Swapped grid: program_id(0) is tile col, program_id(1) is tile row
    col_idx = tl.program_id(0)
    row_idx = tl.program_id(1)
    rows = row_idx * BM + tl.arange(0, BM)
    cols = col_idx * BN + tl.arange(0, BN)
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

def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 32
    BN = 32
    BK = 32
    GRID_M = (M + BM - 1) // BM
    GRID_N = (N + BN - 1) // BN
    # Swap launch grid: (GRID_N, GRID_M)
    matmul_tensor[(GRID_N, GRID_M)](
        A, B, Y, M, N, K, BM, BN, BK, num_warps=4, num_stages=1
    )
    return Y
