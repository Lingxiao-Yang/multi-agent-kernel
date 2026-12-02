"""Tiled IEEE FP32 GEMM followed by divide/sum/scale in one reduction."""
import torch
import triton
import triton.language as tl


@triton.jit
def gemm(X, W, T, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(triton.cdiv(K, BK)):
        k = start * BK + kk
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), other=0)
        w = tl.load(W + cols[None, :] * K + k[:, None], (cols[None, :] < N) & (k[:, None] < K), other=0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    tl.store(T + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


@triton.jit
def reduce_rows(T, Y, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    v = tl.load(T + row * N + col, col < N, other=0)
    total = tl.sum(v.to(tl.float64) / 2, 0) * 1.5
    tl.store(Y + row, total)


def kernel_function(x, weight):
    m, k = x.shape
    n = weight.shape[0]
    temp = torch.empty((m, n), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    gemm[(triton.cdiv(m, 32), triton.cdiv(n, 64))](x, weight, temp, m, n, k, 32, 64, 32, num_warps=4)
    reduce_rows[(m,)](temp, y, n, triton.next_power_of_2(n), num_warps=8)
    return y
