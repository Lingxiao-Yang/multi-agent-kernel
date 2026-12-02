"""
Tile-local partial row sums GEMM: avoid full intermediate, accumulate per-tile row partials, then merge.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_partial_sum(
    X, W, Bias, PARTIALS,  # pointers
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    NUM_NTILES: tl.constexpr
):
    # Tile indices
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    # Compute row/col indices handled by this tile
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    # GEMM tile
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for k_start in range(0, triton.cdiv(K, BK)):
        k = k_start * BK + kk
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), other=0.0)
        w = tl.load(W + cols[None, :] * K + k[:, None], (cols[None, :] < N) & (k[:, None] < K), other=0.0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    # Epilogue: bias + sigmoid
    bias = tl.load(Bias + cols, cols < N, other=0.0)
    acc = acc + bias[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))
    # Partial sum over the tile's columns (BN) for each row in tile
    # Mask out-of-bounds cols
    mask_cols = cols < N
    masked_acc = tl.where(mask_cols[None, :], acc, 0.0)
    row_partials = tl.sum(masked_acc, axis=1)  # shape: (BM,)
    # Write each row's partial sum to slot [tile_n * M + row]
    for i in range(0, BM):
        row_idx = pid_m * BM + i
        if row_idx < M:
            # Each tile_n, for each row_idx, has a unique slot
            out_ptr = PARTIALS + pid_n * M + row_idx
            tl.store(out_ptr, row_partials[i])

@triton.jit
def reduce_partial_rows(PARTIALS, Y, NUM_NTILES: tl.constexpr, M: tl.constexpr):
    row = tl.program_id(0)
    # Each row gets all partials for that row (NUM_NTILES entries)
    offs = row + tl.arange(0, NUM_NTILES) * M
    vals = tl.load(PARTIALS + offs, offs < NUM_NTILES * M, other=0.0)
    total = tl.sum(vals, axis=0)
    tl.store(Y + row, total)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Tile/block sizes
    BM = 32
    BN = 64
    BK = 32
    grid_m = triton.cdiv(m, BM)
    grid_n = triton.cdiv(n, BN)
    # Allocate partial sum buffer: shape [grid_n, m], flattened
    partials = torch.empty((grid_n, m), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Launch partial GEMM kernel: each tile writes partial row sums
    gemm_partial_sum[(grid_m, grid_n)](
        x, weight, bias, partials,
        m, n, k, BM, BN, BK, grid_n,
        num_warps=4
    )
    # Reduce across n-tiles for each row
    reduce_partial_rows[(m,)](
        partials, y, grid_n, m,
        num_warps=8
    )
    return y
