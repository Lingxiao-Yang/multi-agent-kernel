"""
Tile-local row sum: Each (pid_m, pid_n) block computes its (BM, BN) tile, accumulates row sums (post-sigmoid), and writes to a unique column (pid_n) in a (M, grid_n) buffer. The reduction kernel then sums grid_n partials per row to produce (M,1). All stride/shape arguments used in pointer math are tl.constexpr and are known at launch.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_row_sum(
    X, W, Bias, Temp,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, grid_n: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + tl.arange(0, BK)
        x_tile = tl.load(X + rows[:, None] * K + k_idx[None, :], (rows[:, None] < M) & (k_idx[None, :] < K), other=0.0)
        w_tile = tl.load(W + cols[None, :] * K + k_idx[:, None], (cols[None, :] < N) & (k_idx[:, None] < K), other=0.0)
        acc = tl.dot(x_tile, w_tile, acc, input_precision='ieee')
    bias_tile = tl.load(Bias + cols, cols < N, other=0.0)
    acc = acc + bias_tile[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))
    acc = tl.where((cols[None, :] < N), acc, 0.0)
    row_sum = tl.sum(acc, axis=1)
    # Write (with masking for partial last block)
    for i in range(BM):
        row_idx = pid_m * BM + i
        if row_idx < M:
            # Temp is (M, grid_n), row-major
            tl.store(Temp + row_idx * grid_n + pid_n, row_sum[i])

@triton.jit
def reduce_grid_n(Temp, Out, grid_n: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, grid_n)
    vals = tl.load(Temp + row * grid_n + cols, cols < grid_n, other=0.0)
    tl.store(Out + row, tl.sum(vals, axis=0))

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    assert weight.shape[1] == k
    assert bias.shape[0] == n
    BM = 32
    BN = 64
    BK = 32
    grid_m = triton.cdiv(m, BM)
    grid_n = triton.cdiv(n, BN)
    # Allocate temp buffer of (m, grid_n) for partial row sums
    temp = torch.empty((m, grid_n), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Main kernel: each block computes a (BM, BN) tile and writes BM row sums to temp[:, pid_n]
    gemm_sigmoid_row_sum[(grid_m, grid_n)](
        x, weight, bias, temp,
        m, n, k, BM, BN, BK, grid_n,
        num_warps=4
    )
    # Reduction kernel: one program per row, sums grid_n values to produce y[row]
    reduce_grid_n[(m,)](
        temp, y, grid_n,
        num_warps=8
    )
    return y
