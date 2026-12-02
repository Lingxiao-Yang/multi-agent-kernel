"""
Attempt to fuse the row-reduction directly into the GEMM+sigmoid kernel: each program computes the sum of sigmoid(linear(x)) across all its assigned columns, storing only a partial sum per output row. A final kernel merges the partial sums per row to produce the final (batch, 1) output. This avoids the full (128, 32768) intermediate but retains high parallelism and reduces memory traffic. All masking and boundary cases are handled. Resource usage is expected to be similar to the incumbent, as each thread block only accumulates a partial sum per row.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_row_partial(
    X, W, Bias, T,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    # Tile indices
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    # Accumulate GEMM
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, triton.cdiv(K, BK)):
        k = start * BK + kk
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), other=0)
        w = tl.load(W + cols[None, :] * K + k[:, None], (cols[None, :] < N) & (k[:, None] < K), other=0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    # Add bias and apply sigmoid
    bias = tl.load(Bias + cols, cols < N, other=0)
    acc = acc + bias[None, :]
    sigm = 1 / (1 + tl.exp(-acc))
    # Row mask
    row_mask = rows < M
    col_mask = cols < N
    # For each row, sum only the valid sigmoid outputs in this tile
    for i in range(BM):
        if row_mask[i]:
            # Masked sum for the current row
            row_vals = sigm[i, :]
            tile_mask = col_mask
            partial_sum = tl.sum(tl.where(tile_mask, row_vals, 0.0), axis=0)
            # Store partial sum for this (row, tile) into T
            # T is a (M, n_tiles) tensor, column-major
            tl.store(T + i + pid_m * BM + (pid_n) * M, partial_sum)

@triton.jit
def merge_row_partials(T, Y, num_tiles: tl.constexpr, M: tl.constexpr):
    row = tl.program_id(0)
    acc = 0.0
    for t in range(num_tiles):
        acc += tl.load(T + row + t * M)
    tl.store(Y + row, acc)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    BM, BN, BK = 64, 128, 32
    grid0 = (triton.cdiv(m, BM), triton.cdiv(n, BN))
    n_tiles = triton.cdiv(n, BN)
    # Temp buffer: (m, n_tiles), column-major (for easy sum)
    temp = torch.empty((m, n_tiles), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    gemm_row_partial[grid0](x, weight, bias, temp, m, n, k, BM, BN, BK, num_warps=4)
    # Merge partial sums along tile dimension
    merge_row_partials[(m,)](temp, y, n_tiles, m, num_warps=4)
    return y
