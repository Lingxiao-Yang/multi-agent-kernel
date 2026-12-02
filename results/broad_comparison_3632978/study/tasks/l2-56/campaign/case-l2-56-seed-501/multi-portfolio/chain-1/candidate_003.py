"""
Tile-local row sum: Each (pid_m, pid_n) block computes its (BM, BN) tile, accumulates row sums, and writes to a unique column in a (M, n_tiles) buffer. A second kernel reduces columns to (M,1).
All pointer arithmetic uses only tl.constexpr arguments. n_tiles is passed as tl.constexpr to both kernels.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_tile_row_sum(
    X, W, Bias, Temp, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, n_tiles: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + kk
        x_tile = tl.load(X + rows[:, None] * K + k_idx[None, :], (rows[:, None] < M) & (k_idx[None, :] < K), other=0.0)
        w_tile = tl.load(W + cols[None, :] * K + k_idx[:, None], (cols[None, :] < N) & (k_idx[:, None] < K), other=0.0)
        acc = tl.dot(x_tile, w_tile, acc, input_precision='ieee')
    bias_tile = tl.load(Bias + cols, cols < N, other=0.0)
    acc = acc + bias_tile[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))
    # Mask invalid columns
    acc = tl.where((cols[None, :] < N), acc, 0.0)
    # Rowwise sum over BN (output cols in this tile)
    row_sum = tl.sum(acc, axis=1)
    # Write out to Temp: Temp shape is (M, n_tiles), each tile writes to unique (rows, pid_n)
    for i in range(BM):
        row_idx = pid_m * BM + i
        if row_idx < M:
            # Temp is row-major: Temp[row_idx, pid_n]
            tl.store(Temp + row_idx * n_tiles + pid_n, row_sum[i])

@triton.jit
def reduce_temp(T, Y, n_tiles: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, n_tiles)
    v = tl.load(T + row * n_tiles + cols, cols < n_tiles, other=0.0)
    tl.store(Y + row, tl.sum(v, axis=0))

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    assert weight.shape[1] == k
    assert bias.shape[0] == n
    # Tile/block sizes
    BM = 32
    BN = 64
    BK = 32
    grid_m = triton.cdiv(m, BM)
    grid_n = triton.cdiv(n, BN)
    n_tiles = grid_n
    temp = torch.empty((m, n_tiles), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Main kernel: each block computes tile, writes row_sums to temp[:, pid_n]
    gemm_sigmoid_tile_row_sum[(grid_m, grid_n)](
        x, weight, bias, temp, m, n, k, BM, BN, BK, n_tiles,
        num_warps=4
    )
    # Second kernel: reduce across n_tiles for each row
    reduce_temp[(m,)](temp, y, n_tiles, num_warps=8)
    return y
