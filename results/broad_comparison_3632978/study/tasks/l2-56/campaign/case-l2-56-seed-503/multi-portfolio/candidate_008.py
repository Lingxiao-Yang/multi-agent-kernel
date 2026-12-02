"""
Fused GEMM-sigmoid-row-sum kernel using tl.atomic_add for direct reduction.
Eliminates partials buffer and separate reduction kernel; accumulates per-row partials atomically in the output vector.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_row_sum_atomic(
    X, W, Bias, Y,  # pointers
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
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
    # Fused epilogue: bias + sigmoid
    bias = tl.load(Bias + cols, cols < N, other=0.0)
    acc = acc + bias[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))
    # Partial sum over the tile's columns (BN) for each row in tile
    mask_cols = cols < N
    masked_acc = tl.where(mask_cols[None, :], acc, 0.0)
    row_partials = tl.sum(masked_acc, axis=1)  # shape: (BM,)
    # Vectorized, masked atomic add for row partials
    row_idxs = pid_m * BM + tl.arange(0, BM)
    mask_rows = row_idxs < M
    y_ptrs = Y + row_idxs
    # Atomically accumulate into output vector (each row)
    tl.atomic_add(y_ptrs, row_partials, mask_rows)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Tile/block sizes as in best known (BM=64, BN=128, BK=32)
    BM = 64
    BN = 128
    BK = 32
    grid_m = triton.cdiv(m, BM)
    grid_n = triton.cdiv(n, BN)
    # Output vector: shape (m, 1)
    y = torch.zeros((m, 1), dtype=x.dtype, device=x.device)
    # Launch fused kernel
    gemm_sigmoid_row_sum_atomic[(grid_m, grid_n)](
        x, weight, bias, y,
        m, n, k, BM, BN, BK,
        num_warps=8
    )
    return y
