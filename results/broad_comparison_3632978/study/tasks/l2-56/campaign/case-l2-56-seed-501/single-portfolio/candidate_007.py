"""
GEMM with fused bias/sigmoid epilogue, followed by a row reduction, with larger tile sizes (BM=64, BN=128, BK=64).
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm(
    X, W, Bias, T,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(triton.cdiv(K, BK)):
        k = start * BK + kk
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), other=0)
        w = tl.load(W + cols[None, :] * K + k[:, None], (cols[None, :] < N) & (k[:, None] < K), other=0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    bias = tl.load(Bias + cols, cols < N, other=0)
    value = 1 / (1 + tl.exp(-(acc + bias[None, :])))
    tl.store(T + rows[:, None] * N + cols[None, :], value, (rows[:, None] < M) & (cols[None, :] < N))

@triton.jit
def reduce_rows(T, Y, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    v = tl.load(T + row * N + col, col < N, other=0)
    tl.store(Y + row, tl.sum(v, 0))

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    BM, BN, BK = 64, 128, 64
    temp = torch.empty((m, n), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    grid_m = triton.cdiv(m, BM)
    grid_n = triton.cdiv(n, BN)
    gemm[(grid_m, grid_n)](x, weight, bias, temp, m, n, k, BM, BN, BK, num_warps=8)
    reduce_rows[(m,)](temp, y, n, triton.next_power_of_2(n), num_warps=8)
    return y
