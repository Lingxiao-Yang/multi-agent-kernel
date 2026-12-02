"""
Two-stage split-tile kernel for gemm_sigmoid_sum: (1) tilewise partial row sums, (2) rowwise sum of partials.
Maximizes parallelism by splitting both M and N, avoiding atomics and full (M,N) intermediates.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_partial_sum(
    X,            # (M, K)
    W,            # (N, K)
    Bias,         # (N,)
    PARTIALS,     # (M, NP)
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    NP: tl.constexpr,   # Number of N-partitions
):
    pid_m = tl.program_id(0)
    pid_np = tl.program_id(1)
    row_off = pid_m * BM + tl.arange(0, BM)
    n_start = pid_np * BN
    col_off = n_start + tl.arange(0, BN)
    row_mask = row_off < M
    col_mask = col_off < N
    acc = tl.zeros((BM,), dtype=tl.float32)
    for k_start in range(0, K, BK):
        k_off = k_start + tl.arange(0, BK)
        k_mask = k_off < K
        x_tile = tl.load(X + row_off[:, None] * K + k_off[None, :], row_mask[:, None] & k_mask[None, :], other=0.0)
        w_tile = tl.load(W + col_off[:, None] * K + k_off[None, :], col_mask[:, None] & k_mask[None, :], other=0.0)
        # (BM, BN) = (BM, BK) @ (BN, BK).T
        dot = tl.dot(x_tile, tl.trans(w_tile), input_precision='ieee')
        # After K-loop, dot is (BM, BN)
        if k_start == 0:
            acc_block = dot
        else:
            acc_block += dot
    bias_tile = tl.load(Bias + col_off, col_mask, other=0.0)
    acc_block = acc_block + bias_tile[None, :]
    acc_block = 1.0 / (1.0 + tl.exp(-acc_block))
    acc_block = tl.where(col_mask[None, :], acc_block, 0.0)
    acc = tl.sum(acc_block, axis=1)  # (BM,)
    # Store partial sum for this row-group and NP-chunk
    pid_np_offset = pid_np
    tl.store(PARTIALS + row_off * NP + pid_np_offset, acc, row_mask)

@triton.jit
def sum_partials(
    PARTIALS,   # (M, NP)
    Y,          # (M,)
    NP: tl.constexpr
):
    row = tl.program_id(0)
    pidx = tl.arange(0, NP)
    vals = tl.load(PARTIALS + row * NP + pidx, pidx < NP, other=0.0)
    tl.store(Y + row, tl.sum(vals, axis=0))

def kernel_function(x, weight, bias):
    # x: (M, K), weight: (N, K), bias: (N,)
    M, K = x.shape
    N = weight.shape[0]
    # Tile settings (tunable)
    BM = 8            # rows per program
    BN = 2048         # N-chunk per program (large for high N, but fits registers)
    BK = 32           # K-chunk per inner loop
    NP = (N + BN - 1) // BN  # number of N partitions
    partials = torch.empty((M, NP), dtype=x.dtype, device=x.device)
    y = torch.empty((M, 1), dtype=x.dtype, device=x.device)
    grid0 = (triton.cdiv(M, BM), NP)
    gemm_sigmoid_partial_sum[grid0](
        x, weight, bias, partials,
        M, N, K, BM, BN, BK, NP,
        num_warps=8, num_stages=2,
    )
    sum_partials[(M,)](
        partials, y.view(-1), NP,
        num_warps=4, num_stages=1,
    )
    return y
