"""
Fused GEMM + bias + sigmoid + row-reduction in a single Triton kernel.
No large intermediate: each program processes a block of rows, accumulates per-row sigmoid sums in registers, and writes (row, 1) output.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_row_sum(X, W, Bias, Y,
                               M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Block indices
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    # This program block covers BM rows and BN columns
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    # Accumulate GEMM partials for this (BM, BN) tile
    acc = tl.full((BM, BN), 0.0, tl.float32)
    # Loop over K in tiles
    for k0 in range(0, K, BK):
        k_tile = k0 + tl.arange(0, BK)
        k_mask = k_tile < K
        # X: [M, K], W: [N, K] (row-major), Bias: [N]
        x = tl.load(X + rows[:, None] * K + k_tile[None, :], (rows[:, None] < M) & k_mask[None, :], other=0.0)
        w = tl.load(W + cols[None, :] * K + k_tile[:, None], (cols[None, :] < N) & k_mask[:, None], other=0.0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    # Add bias and apply sigmoid
    bias = tl.load(Bias + cols, cols < N, other=0.0)
    acc = acc + bias[None, :]
    sigm = 1.0 / (1.0 + tl.exp(-acc))
    # Each program block accumulates partial row sums for its BM rows
    # We want to sum along the N dimension for each row.
    # So, each block accumulates a (BM,) vector: sum over cols assigned to this block
    row_partial = tl.sum(tl.where((rows[:, None] < M) & (cols[None, :] < N), sigm, 0.0), axis=1)
    # Write out the partial sums to a workspace for later merge
    # But we want to avoid any intermediate: use atomic add to output if multi-block, or if grid(1,1), just write.
    # But since N >> BM, we use a single column block per row block (i.e., pid_n loops over all N)
    # Instead, we launch grid (M // BM, N // BN), and use atomic_add to accumulate per row
    # Only store if within bounds
    for i in range(BM):
        r = rows[i]
        if r < M:
            # Each row's output is at Y + r * 1
            # Use atomic add to sum across column blocks
            tl.atomic_add(Y + r, row_partial[i])


def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Output shape: (m, 1)
    y = torch.zeros((m, 1), dtype=x.dtype, device=x.device)
    # Triton expects contiguous
    assert x.is_contiguous() and weight.is_contiguous() and bias.is_contiguous()
    # Tile sizes tuned for A100 and shape
    BM = 32
    BN = 64
    BK = 32
    grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))
    fused_gemm_sigmoid_row_sum[grid](
        x, weight, bias, y,
        m, n, k, BM, BN, BK,
        num_warps=4
    )
    return y
