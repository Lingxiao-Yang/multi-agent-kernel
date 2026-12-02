"""
GEMM fused with sigmoid and row reduction: computes y = sum_j sigmoid(x @ w^T + b)_ij for each row i, writing only one output per row.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_row_sum(X, W, Bias, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    rows = pid_m * BM + tl.arange(0, BM)
    # Only one (row) block per program, so we loop over output columns (N) in tiles
    row_mask = rows < M
    row_sums = tl.zeros((BM,), dtype=tl.float32)
    for n_start in range(triton.cdiv(N, BN)):
        cols = n_start * BN + tl.arange(0, BN)
        col_mask = cols < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k_start in range(triton.cdiv(K, BK)):
            ks = k_start * BK + tl.arange(0, BK)
            k_mask = ks < K
            # X: [M, K], W: [N, K] (row-major W)
            x_tile = tl.load(X + rows[:, None] * K + ks[None, :], row_mask[:, None] & k_mask[None, :], other=0.0)
            w_tile = tl.load(W + cols[None, :] * K + ks[:, None], col_mask[None, :] & k_mask[:, None], other=0.0)
            acc += tl.dot(x_tile, w_tile, input_precision='ieee')
        # Add bias and apply sigmoid
        bias_tile = tl.load(Bias + cols, col_mask, other=0.0)
        acc = acc + bias_tile[None, :]
        sigmoid = 1.0 / (1.0 + tl.exp(-acc))
        # Mask out-of-bounds columns (for partial tiles at boundary)
        masked_sigmoid = tl.where(col_mask[None, :], sigmoid, 0.0)
        # Sum along columns for each row
        tile_row_sums = tl.sum(masked_sigmoid, axis=1)
        # Mask for out-of-bounds rows (for partial BM tile at boundary)
        row_sums += tl.where(row_mask, tile_row_sums, 0.0)
    # Store per-row result if row in bounds
    tl.store(Y + rows, row_sums, row_mask)


def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Kernel grid: one program per BM rows
    BM = 32
    BN = 64
    BK = 32
    grid_m = triton.cdiv(m, BM)
    gemm_sigmoid_row_sum[(grid_m,)](
        x, weight, bias, y.view(-1), m, n, k, BM, BN, BK,
        num_warps=4
    )
    return y
