import triton
import triton.language as tl
import torch

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    kk = tl.arange(0, BK)
    num_k_tiles = (K + BK - 1) // BK
    for k_start in range(0, num_k_tiles):
        ks = k_start * BK + kk
        a = tl.load(
            A + rows[:, None] * K + ks[None, :],
            (rows[:, None] < M) & (ks[None, :] < K),
            other=0.0
        )
        b = tl.load(
            B + ks[:, None] * N + cols[None, :],
            (ks[:, None] < K) & (cols[None, :] < N),
            other=0.0
        )
        acc = tl.dot(a, b, acc, input_precision='ieee')
    tl.store(
        Y + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N)
    )

def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 64
    BN = 64
    BK = 64
    GRID_M = (M + BM - 1) // BM
    GRID_N = (N + BN - 1) // BN
    matmul_tensor[(GRID_M, GRID_N)](
        A, B, Y, M, N, K, BM, BN, BK, num_warps=8, num_stages=2
    )
    return Y
