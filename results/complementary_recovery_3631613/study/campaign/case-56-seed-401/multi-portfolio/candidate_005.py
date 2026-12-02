"""
Single-kernel Triton GEMM with fused bias, sigmoid, and row reduction (sum over hidden_size),
writing directly to the output tensor (batch_size, 1) to minimize memory traffic.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_sum(
    X,          # (M, K) float32
    W,          # (N, K) float32 (row-major, N=hidden_size)
    Bias,       # (N,) float32
    Y,          # (M, 1) float32 output
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BK: tl.constexpr
):
    # Each program processes a block of BM rows
    pid_m = tl.program_id(0)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_k = tl.arange(0, BK)
    # Allocate accumulator for the sum (BM,) float32
    acc = tl.zeros((BM,), dtype=tl.float32)
    for start_n in range(0, N):
        # For each output column (hidden_size)
        sum_m = tl.zeros((BM,), dtype=tl.float32)
        bias_n = tl.load(Bias + start_n)  # scalar
        # GEMM: accumulate dot(x_row, w_row)
        tmp = tl.zeros((BM,), dtype=tl.float32)
        for start_k in range(0, K, BK):
            k_idx = start_k + offs_k
            mask_k = k_idx < K
            x = tl.load(X + offs_m[:, None] * K + k_idx[None, :], mask=(offs_m[:, None] < M) & mask_k[None, :], other=0.0)
            w = tl.load(W + start_n * K + k_idx, mask=mask_k, other=0.0)  # (BK,)
            tmp += tl.sum(x * w[None, :], axis=1)
        # Add bias, apply sigmoid, accumulate for row sum
        val = tmp + bias_n
        val = 1.0 / (1.0 + tl.exp(-val))  # sigmoid
        acc += val
    # Store final reduction
    mask_m = offs_m < M
    tl.store(Y + offs_m, acc, mask=mask_m)

def kernel_function(x, weight, bias):
    # x: (M, K), weight: (N, K), bias: (N,)
    m, k = x.shape
    n = weight.shape[0]
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Use reasonable tile sizes for A100 and these shapes
    BM = 8  # rows per block
    BK = 32 # reduction tile
    grid = (triton.cdiv(m, BM),)
    fused_gemm_sigmoid_sum[grid](
        x, weight, bias, y,
        m, n, k, BM, BK,
        num_warps=8, num_stages=2
    )
    return y
