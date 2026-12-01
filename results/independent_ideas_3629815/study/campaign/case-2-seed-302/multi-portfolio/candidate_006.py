import triton
import triton.language as tl
import torch

@triton.jit
def matmul_tensor(
    A, B, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        a_mask = (offs_m[:, None] < M) & (offs_k[None, :] < K)
        b_mask = (offs_k[:, None] < K) & (offs_n[None, :] < N)
        a_tile = tl.load(A + offs_m[:, None] * K + offs_k[None, :], mask=a_mask, other=0)
        b_tile = tl.load(B + offs_k[:, None] * N + offs_n[None, :], mask=b_mask, other=0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    y_mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask=y_mask)

def kernel_function(A, B):
    # Shapes: (2048, 8192) @ (8192, 4096) -> (2048, 4096)
    M, K = A.shape
    K2, N = B.shape
    assert K == K2 and M == 2048 and N == 4096
    BM = 64  # tile size in M (rows)
    BN = 64  # tile size in N (cols)
    BK = 64  # block reduction in K (increased from 32)
    grid_m = (M + BM - 1) // BM
    grid_n = (N + BN - 1) // BN
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    matmul_tensor[(grid_m, grid_n)](
        A, B, Y,
        M, N, K, BM, BN, BK,
        num_warps=8, num_stages=3  # increase pipeline depth to 3
    )
    return Y
