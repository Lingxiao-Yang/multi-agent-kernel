"""
Fused GEMM + bias + sigmoid + row-reduction kernel for gemm_sigmoid_sum (128, 32768 @ 32768) -> (128, 1).
Removes the intermediate (128, 32768) matrix, directly computing the row-reduced sum in a single kernel.
Each program instance processes a contiguous tile of batch rows, accumulating per-row sums across all output columns.
Grid: (triton.cdiv(M, BM),), so each row is assigned exclusively to a program, no atomics required.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_sum(
    X,            # (M, K)
    W,            # (N, K) - row-major
    Bias,         # (N,)
    Y,            # (M,)
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr,
):
    # Each program instance handles BM rows (batch) and reduces across all N columns.
    pid_m = tl.program_id(0)
    rows = pid_m * BM + tl.arange(0, BM)  # [BM]

    acc = tl.zeros((BM,), dtype=tl.float32)  # row-reduced sum

    for start_n in range(0, N, 1024):
        # Process a chunk of N (output columns) at a time to limit register pressure
        n_off = start_n + tl.arange(0, 1024)
        n_mask = n_off < N
        # Load bias chunk
        bias_chunk = tl.load(Bias + n_off, n_mask, other=0.0)
        # For each output column in chunk, perform GEMM for all BM rows
        # We'll accumulate acc[i] += sum_k sigmoid(dot(X[row_i, :], W[n, :]) + bias[n]) for n in chunk
        # For better locality, process BK at a time
        for start_k in range(0, K, BK):
            k_off = start_k + tl.arange(0, BK)
            k_mask = k_off < K
            # Load X[rows, k_off]: shape (BM, BK)
            x_tile = tl.load(X + rows[:, None] * K + k_off[None, :], (rows[:, None] < M) & (k_off[None, :] < K), other=0.0)
            # Load W[n_off, k_off]: shape (1024, BK)
            w_tile = tl.load(W + n_off[:, None] * K + k_off[None, :], n_mask[:, None] & k_mask[None, :], other=0.0)
            # Compute partial dot: (BM, 1024)
            # We'll accumulate over k: sum(x * w) for each output n_off
            # To save registers, compute as (BM, 1024) block at a time
            partial = tl.dot(x_tile, tl.trans(w_tile), input_precision='ieee')  # (BM, 1024)
            if start_k == 0:
                acc_block = partial
            else:
                acc_block = acc_block + partial
        # After finishing all K, add bias, sigmoid, then reduce across n_off
        acc_block = acc_block + bias_chunk[None, :]  # (BM, 1024)
        acc_block = 1.0 / (1.0 + tl.exp(-acc_block))  # (BM, 1024)
        # Mask invalid columns
        acc_block = tl.where(n_mask[None, :], acc_block, 0.0)
        # Reduce across columns (axis=1), sum for each row
        acc = acc + tl.sum(acc_block, axis=1)
    # Store result
    # Mask for partial rows at the end
    row_mask = rows < M
    tl.store(Y + rows, acc, row_mask)


def kernel_function(x, weight, bias):
    # x: (M, K), weight: (N, K), bias: (N,)
    M, K = x.shape
    N = weight.shape[0]
    # Output: (M, 1)
    y = torch.empty((M, 1), dtype=x.dtype, device=x.device)
    # Triton kernel expects a flat output buffer
    fused_gemm_sigmoid_sum[
        (triton.cdiv(M, 8),)
    ](
        x,
        weight,
        bias,
        y.view(-1),
        M,
        N,
        K,
        8,   # BM: tile over batch
        32,  # BK: tile over K
        num_warps=8,
        num_stages=2,
    )
    return y
