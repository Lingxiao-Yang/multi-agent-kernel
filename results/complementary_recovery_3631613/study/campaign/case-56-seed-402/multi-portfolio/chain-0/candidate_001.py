"""
Fused GEMM with bias, sigmoid, and row sum reduction in a single Triton kernel.
Performs: Y = sum_j sigmoid(x_i W_j + b_j) for each row i.
Only the final (128, 1) result is written to global memory.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_sum(
    X, W, Bias, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr, BN: tl.constexpr
):
    # Each program handles one row of output (BM=1)
    row = tl.program_id(0)
    # Accumulate the sum for this row
    acc_sum = tl.zeros((1,), dtype=tl.float32)
    # Loop over N (columns of output / hidden size) in BN tiles
    for n_off in range(0, N, BN):
        # Compute valid columns for this tile
        cols = n_off + tl.arange(0, BN)
        mask_n = cols < N
        # For this row and BN columns, do the matmul over K in BK tiles
        partial = tl.zeros((BN,), dtype=tl.float32)
        for k_off in range(0, K, BK):
            k_idx = k_off + tl.arange(0, BK)
            mask_k = k_idx < K
            # X: [M, K], W: [N, K] (row-major)
            x_elem = tl.load(X + row * K + k_idx, mask_k, other=0.0)  # (BK,)
            w_elem = tl.load(W + cols[:, None] * K + k_idx[None, :], mask_n[:, None] & mask_k[None, :], other=0.0)  # (BN, BK)
            partial += tl.sum(w_elem * x_elem[None, :], axis=1)
        # Apply bias and sigmoid
        bias = tl.load(Bias + cols, mask_n, other=0.0)
        out = partial + bias
        out = 1.0 / (1.0 + tl.exp(-out))
        # Row reduction: sum the output for valid columns
        acc_sum += tl.sum(out, mask=mask_n)
    # Write the result to global memory
    tl.store(Y + row, acc_sum, row < M)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Output: (m, 1)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Kernel launch: one program per row (BM=1)
    # Choose BK, BN for A100 L2 bandwidth and occupancy
    BK = 64
    BN = 128
    grid = (m,)
    fused_gemm_sigmoid_sum[grid](
        x, weight, bias, y,
        m, n, k,
        1, BK, BN,
        num_warps=8
    )
    return y
