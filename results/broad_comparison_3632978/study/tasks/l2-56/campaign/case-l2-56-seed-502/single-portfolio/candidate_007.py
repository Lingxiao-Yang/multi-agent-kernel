import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_partial_row_sum(
    X, W, Bias, PARTIALS, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    grid_n: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    row_mask = rows < M
    col_mask = cols < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        ks = k_start + tl.arange(0, BK)
        k_mask = ks < K
        x_tile = tl.load(X + rows[:, None] * K + ks[None, :], row_mask[:, None] & k_mask[None, :], other=0.0)
        w_tile = tl.load(W + cols[None, :] * K + ks[:, None], col_mask[None, :] & k_mask[:, None], other=0.0)
        acc += tl.dot(x_tile, w_tile, input_precision='ieee')
    bias_tile = tl.load(Bias + cols, col_mask, other=0.0)
    acc = acc + bias_tile[None, :]
    sigmoid = 1.0 / (1.0 + tl.exp(-acc))
    masked_sigmoid = tl.where(col_mask[None, :], sigmoid, 0.0)
    # Reduce over BN columns to form partial row sums
    partial_row_sums = tl.sum(masked_sigmoid, axis=1)
    # Write to workspace: compact
    # partials index = pid_m * grid_n + pid_n, each entry is BM floats (for rows in this tile)
    partials_offset = (pid_m * grid_n + pid_n) * BM
    # Only store for valid rows
    tl.store(PARTIALS + partials_offset + tl.arange(0, BM), tl.where(row_mask, partial_row_sums, 0.0), row_mask)

@triton.jit
def merge_partial_row_sums_vectorized(
    PARTIALS, OUT, M: tl.constexpr, BM: tl.constexpr, num_tiles: tl.constexpr, grid_n: tl.constexpr, tiles_per_step: tl.constexpr
):
    row = tl.program_id(0)
    if row >= M:
        return
    # Which BM tile does this row belong to?
    tile_m = row // BM
    bm_offset = row % BM
    sum = 0.0
    # Vectorized over tile_n. Unroll with vector loads for better memory bandwidth.
    n_steps = (grid_n + tiles_per_step - 1) // tiles_per_step
    for step in range(n_steps):
        tile_n_base = step * tiles_per_step
        tile_n_vec = tile_n_base + tl.arange(0, tiles_per_step)
        mask = tile_n_vec < grid_n
        # Compute indices for these tiles
        partial_idxs = (tile_m * grid_n + tile_n_vec) * BM + bm_offset
        partial_vals = tl.load(PARTIALS + partial_idxs, mask=mask, other=0.0)
        sum += tl.sum(partial_vals, axis=0)
    tl.store(OUT + row, sum)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Tuned tile sizes
    BM = 32
    BN = 64
    BK = 32
    grid_m = triton.cdiv(m, BM)
    grid_n = triton.cdiv(n, BN)
    num_tiles = grid_m * grid_n
    # Workspace: (num_tiles, BM)
    partials = torch.empty((num_tiles * BM,), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Kernel 1: compute partial row sums for each (BM, BN) tile
    gemm_sigmoid_partial_row_sum[(grid_m, grid_n)](
        x, weight, bias, partials, m, n, k, BM, BN, BK, grid_n,
        num_warps=8
    )
    # Kernel 2: merge partials for each row, vectorized over tile_n
    tiles_per_step = 4  # Vectorize over 4 tile_n's per thread
    merge_partial_row_sums_vectorized[(m,)](
        partials, y.view(-1), m, BM, num_tiles, grid_n, tiles_per_step,
        num_warps=4
    )
    return y
