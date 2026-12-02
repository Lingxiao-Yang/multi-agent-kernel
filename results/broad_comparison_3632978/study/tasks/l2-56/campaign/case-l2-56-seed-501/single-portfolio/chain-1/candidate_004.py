"""
Fused GEMM+bias+sigmoid with tile-local row sum accumulation, outputting (grid_n, M) partials, then a compact row reduction. No full (M,N) intermediate is written.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_fused_partial_sum(
    X, W, Bias, Partials,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(triton.cdiv(K, BK)):
        k = start * BK + kk
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), other=0)
        w = tl.load(W + cols[None, :] * K + k[:, None], (cols[None, :] < N) & (k[:, None] < K), other=0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    bias = tl.load(Bias + cols, cols < N, other=0)
    value = 1 / (1 + tl.exp(-(acc + bias[None, :])))
    # Mask out-of-bounds
    value = tl.where((rows[:, None] < M) & (cols[None, :] < N), value, 0.0)
    # Reduce over columns for each row
    row_sum = tl.sum(value, axis=1)
    # Store partials: Partials[pid_n, rows]
    for i in range(BM):
        r = rows[i]
        if r < M:
            tl.store(Partials + pid_n * M + r, row_sum[i])

@triton.jit
def reduce_partials(
    Partials, Y, grid_n: tl.constexpr, M: tl.constexpr
):
    row = tl.program_id(0)
    acc = 0.0
    for tile in range(grid_n):
        acc += tl.load(Partials + tile * M + row)
    tl.store(Y + row, acc)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    BM, BN, BK = 64, 128, 64
    grid_m = triton.cdiv(m, BM)
    grid_n = triton.cdiv(n, BN)
    # Partial sums buffer: (grid_n, m)
    partials = torch.empty((grid_n, m), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    gemm_fused_partial_sum[(grid_m, grid_n)](
        x, weight, bias, partials, m, n, k, BM, BN, BK, num_warps=8
    )
    reduce_partials[(m,)](partials, y, grid_n, m, num_warps=8)
    return y
