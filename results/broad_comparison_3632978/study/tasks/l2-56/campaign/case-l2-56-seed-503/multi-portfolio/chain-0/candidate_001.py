"""
Fused GEMM + bias + sigmoid + row reduction (no intermediate (m, n) buffer)
"""
import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_sum(
    X,         # (M, K)
    W,         # (N, K)
    Bias,      # (N,)
    Y,         # (M,)
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr
):
    pid_m = tl.program_id(0)  # row block
    rows = pid_m * BM + tl.arange(0, BM)
    row_mask = rows < M
    # We'll accumulate a sum for every row in our block
    row_sums = tl.zeros((BM,), dtype=tl.float32)

    # To optimize memory traffic, loop over the columns (N) in tiles
    for col_start in range(0, N, BN):
        cols = col_start + tl.arange(0, BN)
        col_mask = cols < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        # GEMM inner loop over K in BK tiles
        for k_start in range(0, K, BK):
            k = k_start + tl.arange(0, BK)
            k_mask = k < K
            # X: (BM, BK)
            x = tl.load(
                X + rows[:, None] * K + k[None, :],
                row_mask[:, None] & k_mask[None, :],
                other=0
            )
            # W: (BN, BK) (weight is [N, K], access as [BN, BK])
            w = tl.load(
                W + cols[:, None] * K + k[None, :],
                col_mask[:, None] & k_mask[None, :],
                other=0
            )
            # Note: W is row-major (N, K); this is equivalent to (BN, BK)
            # But we want GEMM: X (BM, BK) @ W.T (BK, BN)
            acc = tl.dot(x, tl.trans(w), acc, input_precision='ieee')
        # Add bias and apply sigmoid
        bias = tl.load(Bias + cols, col_mask, other=0)
        acc = acc + bias[None, :]
        acc = 1.0 / (1.0 + tl.exp(-acc))
        # Mask out-of-bounds columns
        acc = tl.where(col_mask[None, :], acc, 0.0)
        # Row-reduce (sum over columns)
        row_sums += tl.sum(acc, axis=1)

    # Store output
    # Only store valid rows
    tl.store(Y + rows, row_sums, row_mask)


def kernel_function(x, weight, bias):
    # x: (M, K), weight: (N, K), bias: (N,)
    M, K = x.shape
    N = weight.shape[0]
    # Output: (M, 1)
    y = torch.empty((M, 1), dtype=x.dtype, device=x.device)
    # Tuned tile sizes for A100
    BM = 32  # rows per block
    BN = 64  # columns per block
    BK = 32  # k tile
    grid = (triton.cdiv(M, BM),)
    fused_gemm_sigmoid_sum[grid](
        x, weight, bias, y.view(-1),
        M, N, K, BM, BN, BK,
        num_warps=4
    )
    return y
