"""
Fused GEMM+sigmoid+row-reduction kernel.
Implements the plan: eliminate the intermediate (M,N) output. Accumulate row sums in registers per block as we go.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_row_sum(
    X, W, Bias, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    # Each program instance computes a BM x BN tile, and accumulates row sums for its BM rows
    pid_m = tl.program_id(0)
    rows = pid_m * BM + tl.arange(0, BM)
    pid_n = tl.program_id(1)
    cols = pid_n * BN + tl.arange(0, BN)
    # Allocate accumulator for tile
    acc = tl.full((BM, BN), 0.0, tl.float32)
    # For rowwise sum across N, accumulate per row
    row_sum = tl.zeros((BM,), dtype=tl.float32)
    # K loop
    for k0 in range(0, K, BK):
        k_idx = k0 + tl.arange(0, BK)
        x_tile = tl.load(
            X + rows[:, None] * K + k_idx[None, :],
            (rows[:, None] < M) & (k_idx[None, :] < K),
            other=0.0
        )
        w_tile = tl.load(
            W + cols[None, :] * K + k_idx[:, None],
            (cols[None, :] < N) & (k_idx[:, None] < K),
            other=0.0
        )
        acc = tl.dot(x_tile, w_tile, acc, input_precision='ieee')
    # Add bias to acc
    bias_tile = tl.load(Bias + cols, cols < N, other=0.0)
    acc = acc + bias_tile[None, :]
    # Apply sigmoid
    acc = 1.0 / (1.0 + tl.exp(-acc))
    # Mask: only sum valid N cols
    col_mask = cols < N
    acc = tl.where(col_mask[None, :], acc, 0.0)
    # Rowwise sum over BN (output cols in this tile)
    tile_row_sum = tl.sum(acc, axis=1)
    row_sum += tile_row_sum
    # After all N tiles (i.e. all cols), write row_sum out (with masking)
    # Use atomic add in case multiple program_ids write to the same row (should not happen if grid is correct)
    # But here, each (pid_m, *) covers a unique BM rows.
    # Only program_id(1)==0 should write, but we can let all columns accumulate and then sum across columns.
    # To avoid race, we sum partials across the N dimension per row, so in the host wrapper we sum across all columns.
    # However, to stay within the plan: Have each (pid_m, pid_n) accumulate its BN-column tile's row sums, and atomically add to global row sums.
    # But since global Y is (M, 1), we must use atomic_add.
    for i in range(BM):
        row_idx = pid_m * BM + i
        if row_idx < M:
            # atomic add to Y[row_idx, 0]
            tl.atomic_add(Y + row_idx, row_sum[i])


def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    assert weight.shape[1] == k
    assert bias.shape[0] == n
    # Output is (m, 1)
    y = torch.zeros((m, 1), dtype=x.dtype, device=x.device)
    # Set tile/block sizes
    BM = 32
    BN = 64
    BK = 32
    grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))
    # We launch one kernel, each block computes a tile, accumulates rowwise sum, and atomically adds to output
    gemm_sigmoid_row_sum[grid](
        x, weight, bias, y,
        m, n, k, BM, BN, BK,
        num_warps=4,
    )
    return y
