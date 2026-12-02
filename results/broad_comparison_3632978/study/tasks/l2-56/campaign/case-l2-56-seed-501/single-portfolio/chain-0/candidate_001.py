"""
Fused GEMM + bias + sigmoid + row reduction in a single Triton kernel.
No intermediate (batch_size, hidden_size) tensor is materialized; each program handles a tile of output rows,
computes the sum of sigmoid(GEMM(x, W) + bias) for each row, and writes one float per row to output.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_sum(
    X, W, Bias, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr
):
    # Each program computes a tile of BM rows
    pid = tl.program_id(0)
    rows = pid * BM + tl.arange(0, BM)
    # output accumulator for each row (BM,)
    row_sum = tl.zeros((BM,), dtype=tl.float32)
    for start_n in range(0, N, 1024):
        # Process a sub-tile of columns to reduce register pressure
        curr_BN = tl.minimum(1024, N - start_n)
        cols = start_n + tl.arange(0, curr_BN)
        # Accumulator for this BM x BN tile
        acc = tl.zeros((BM, 1024), dtype=tl.float32)
        for start_k in range(0, K, BK):
            k = start_k + tl.arange(0, BK)
            # Mask for valid load
            k_mask = k < K
            # Load X: (BM, BK)
            x_ptrs = X + rows[:, None] * K + k[None, :]
            x = tl.load(x_ptrs, (rows[:, None] < M) & k_mask[None, :], other=0)
            # Load W: (curr_BN, BK) => (BK, curr_BN)
            w_ptrs = W + cols[None, :] * K + k[:, None]
            w = tl.load(w_ptrs, (cols[None, :] < N) & k_mask[:, None], other=0)
            acc[:, :curr_BN] += tl.dot(x, w, input_precision='ieee')
        # Add bias
        bias = tl.load(Bias + cols, cols < N, other=0)
        acc[:, :curr_BN] += bias[None, :curr_BN]
        # Sigmoid and sum across cols
        acc[:, :curr_BN] = 1.0 / (1.0 + tl.exp(-acc[:, :curr_BN]))
        # For each row, sum over columns (with mask)
        row_sum += tl.sum(
            tl.where(cols[None, :] < N, acc, 0.0), axis=1
        )
    # Write output
    mask = rows < M
    tl.store(Y + rows, row_sum, mask)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]  # n = 32768
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Tune BM, BK for register safety (BM=16, BK=32 is very safe on A100)
    BM = 16
    BK = 32
    grid = (triton.cdiv(m, BM),)
    fused_gemm_sigmoid_sum[grid](
        x, weight, bias, y.view(-1),
        m, n, k, BM, BK,
        num_warps=4
    )
    return y
