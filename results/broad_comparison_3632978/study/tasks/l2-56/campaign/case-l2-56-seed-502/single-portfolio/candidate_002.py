"""
Tile-local sigmoid GEMM with partial row sum workspace, followed by a merge kernel to produce the final (batch_size, 1) output. Avoids materializing the large (M, N) intermediate matrix. This version repairs the partial sum store using a vectorized tl.store with mask.
"""
import torch
import triton
import triton.language as tl

# GEMM kernel: each tile computes a (BM, BN) output tile, applies bias and sigmoid,
# then reduces across columns for each row to produce (BM,) partial row sums.
# These partial sums are written to a workspace tensor of shape (num_tiles_n, M).
# Each workspace entry workspace[tile_n, row] is the sum of sigmoid(XW+bias) for that row and this tile's columns.
@triton.jit
def gemm_sigmoid_partial_sum(
    X, W, Bias, workspace,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)  # row tile
    pid_n = tl.program_id(1)  # column tile
    row_off = pid_m * BM
    col_off = pid_n * BN
    rows = row_off + tl.arange(0, BM)
    cols = col_off + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for start_k in range(0, triton.cdiv(K, BK)):
        k = start_k * BK + kk
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), other=0)
        w = tl.load(W + cols[None, :] * K + k[:, None], (cols[None, :] < N) & (k[:, None] < K), other=0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    bias = tl.load(Bias + cols, cols < N, other=0)
    acc = acc + bias[None, :]
    val = 1 / (1 + tl.exp(-acc))
    # For each row, sum across columns (axis=1) to obtain partial row sums
    valid_cols = cols < N
    val_masked = tl.where(valid_cols[None, :], val, 0.0)
    row_sum = tl.sum(val_masked, axis=1)
    # Vectorized store of partial row sums to workspace: workspace[tile_n, row]
    # workspace shape: (num_tiles_n, M)
    # Each threadblock (pid_m, pid_n) writes row_sum (BM,) to workspace[pid_n, rows]
    mask = rows < M
    tl.store(
        workspace + pid_n * M + rows,  # flattened index for workspace[pid_n, rows]
        row_sum,
        mask
    )

# Merge kernel: for each row, sum all tile-local partial sums into the output
@triton.jit
def merge_partial_sums(workspace, Y, num_tiles_n: tl.constexpr, M: tl.constexpr):
    row = tl.program_id(0)
    acc = 0.0
    for tile_n in range(0, num_tiles_n):
        acc += tl.load(workspace + tile_n * M + row)
    tl.store(Y + row, acc)

def kernel_function(x, weight, bias):
    # x: (M, K)
    # weight: (N, K)
    # bias: (N,)
    # Output: (M, 1)
    M, K = x.shape
    N = weight.shape[0]
    BM = 32  # rows per block
    BN = 64  # columns per block
    BK = 32
    num_tiles_m = triton.cdiv(M, BM)
    num_tiles_n = triton.cdiv(N, BN)
    # Workspace: (num_tiles_n, M) for partial row sums per tile
    workspace = torch.empty((num_tiles_n, M), dtype=x.dtype, device=x.device)
    y = torch.empty((M, 1), dtype=x.dtype, device=x.device)
    gemm_sigmoid_partial_sum[(num_tiles_m, num_tiles_n)](
        x, weight, bias, workspace,
        M, N, K, BM, BN, BK,
        num_warps=4
    )
    # Merge partial row sums: for each row, sum over tile_n
    merge_partial_sums[(M,)](
        workspace, y, num_tiles_n, M,
        num_warps=4
    )
    return y
