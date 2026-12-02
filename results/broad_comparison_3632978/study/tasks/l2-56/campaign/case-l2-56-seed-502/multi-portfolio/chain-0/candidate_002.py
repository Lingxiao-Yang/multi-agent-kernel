"""
Tile-local partial row-sum GEMM with tuned tile sizes (BM=16, BN=32, BK=32),
followed by a merge/reduce kernel. Increases grid count for higher SM occupancy.
Avoids full (128, 32768) intermediate storage and DRAM bandwidth.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_partial_rowsum(
    X, W, Bias, PARTIAL, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row = pid_m * BM + tl.arange(0, BM)
    col = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(
            X + row[:, None] * K + k[None, :],
            (row[:, None] < M) & (k[None, :] < K), other=0.0
        )
        w = tl.load(
            W + col[None, :] * K + k[:, None],
            (col[None, :] < N) & (k[:, None] < K), other=0.0
        )
        acc = tl.dot(x, w, acc, input_precision='ieee')
    bias = tl.load(Bias + col, col < N, other=0.0)
    acc = acc + bias[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))
    acc = tl.where(
        (row[:, None] < M) & (col[None, :] < N), acc, 0.0
    )
    # Reduce along columns to get partial sum for every row in this tile
    partial_sum = tl.sum(acc, axis=1)
    # Store partial sums: PARTIAL shape [grid_M, grid_N, BM]
    grid_N = tl.cdiv(N, BN)
    off = pid_m * grid_N * BM + pid_n * BM + tl.arange(0, BM)
    # Only store for rows in-bounds
    tl.store(PARTIAL + off, partial_sum, row < M)

@triton.jit
def merge_partial_rowsum(PARTIAL, Y, grid_N: tl.constexpr, M: tl.constexpr, BM: tl.constexpr):
    # Each program handles one output row
    row = tl.program_id(0)
    acc = 0.0
    # Find the partial tile covering this row
    pid_m = row // BM
    row_in_tile = row % BM
    for pid_n in range(0, grid_N):
        off = pid_m * grid_N * BM + pid_n * BM + row_in_tile
        acc += tl.load(PARTIAL + off)
    tl.store(Y + row, acc)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Tuned tile sizes
    BM = 16
    BN = 32
    BK = 32
    grid_M = triton.cdiv(m, BM)
    grid_N = triton.cdiv(n, BN)
    # PARTIAL buffer shape: [grid_M, grid_N, BM] (flattened)
    partial = torch.empty((grid_M * grid_N * BM,), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    gemm_partial_rowsum[(grid_M, grid_N)](
        x, weight, bias, partial, m, n, k, BM, BN, BK,
        num_warps=4
    )
    merge_partial_rowsum[(m, )](
        partial, y, grid_N, m, BM, num_warps=8
    )
    return y
