"""
Fused GEMM + bias + sigmoid + tilewise row reduction, with tuned tile sizes (BM=64, BN=64, BK=32). Each thread block accumulates partial row sums after sigmoid and bias, storing only a (M, n_tiles_n) buffer. A second kernel merges these partials for final output. This avoids materializing a full (M, N) intermediate and matches the best resource/performance tradeoff for this problem shape and hardware.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_row_partial(
    X, W, Bias, PARTIAL_SUMS, 
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
    n_tiles_n: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row_off = pid_m * BM + tl.arange(0, BM)
    col_off = pid_n * BN + tl.arange(0, BN)

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idx = k0 + tl.arange(0, BK)
        k_mask = k_idx < K
        # X: (M, K), W: (N, K) row-major
        x_tile = tl.load(
            X + row_off[:, None] * K + k_idx[None, :],
            (row_off[:, None] < M) & k_mask[None, :], other=0.0
        )
        w_tile = tl.load(
            W + col_off[None, :] * K + k_idx[:, None],
            (col_off[None, :] < N) & k_mask[:, None], other=0.0
        )
        acc += tl.dot(x_tile, w_tile)
    # Add bias and apply sigmoid
    bias_tile = tl.load(Bias + col_off, col_off < N, other=0.0)
    acc = acc + bias_tile[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))
    # Partial sum over columns (BN) for each row (BM)
    row_mask = row_off < M
    part = tl.sum(acc, axis=1)
    # Write per-row partial sums to PARTIAL_SUMS[(row, pid_n)]
    # PARTIAL_SUMS shape: (M, n_tiles_n)
    part_ptrs = PARTIAL_SUMS + row_off * n_tiles_n + pid_n
    tl.store(part_ptrs, part, mask=row_mask)

@triton.jit
def sum_partials_kernel(
    PARTIAL_SUMS, OUT, n_tiles_n: tl.constexpr, M: tl.constexpr
):
    row = tl.program_id(0)
    if row >= M:
        return
    idxs = tl.arange(0, n_tiles_n)
    vals = tl.load(PARTIAL_SUMS + row * n_tiles_n + idxs, idxs < n_tiles_n, other=0.0)
    s = tl.sum(vals, axis=0)
    tl.store(OUT + row, s)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Tiling (BM=64, BN=64, BK=32) --- optimal for this M, N, K and A100 resource usage
    BM = 64
    BN = 64
    BK = 32
    n_tiles_m = (m + BM - 1) // BM
    n_tiles_n = (n + BN - 1) // BN
    device = x.device
    dtype = x.dtype
    # Allocate partial sum buffer: (m, n_tiles_n)
    partial_sums = torch.empty((m, n_tiles_n), dtype=torch.float32, device=device)
    grid = (n_tiles_m, n_tiles_n)
    gemm_sigmoid_row_partial[grid](
        x, weight, bias, partial_sums, 
        m, n, k, BM, BN, BK, n_tiles_n,
        num_warps=4, num_stages=2
    )
    # Final sum: (m,)
    out = torch.empty((m,), dtype=torch.float32, device=device)
    sum_partials_kernel[(m,)](partial_sums, out, n_tiles_n, m, num_warps=4)
    return out.view(m, 1)
