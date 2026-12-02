import torch
import triton
import triton.language as tl

# Fused GEMM + bias + sigmoid + row reduction (explicit loop-based row reduction)
@triton.jit
def fused_gemm_sigmoid_sum(
    X, W, Bias, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    # Program ids
    pid_m = tl.program_id(0)  # batch row tile
    pid_n = tl.program_id(1)  # hidden_size tile
    # Compute tile indices
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    # Allocate accumulator for GEMM tile
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # Loop over K in steps of BK
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        # Load X tile: [BM, BK]
        x_tile = tl.load(
            X + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :], other=0.0
        )
        # Load W tile: [BN, BK], note W is [N, K] (out, in)
        w_tile = tl.load(
            W + offs_n[:, None] * K + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :], other=0.0
        )
        # GEMM (BM, BK) x (BK, BN) = (BM, BN)
        acc += tl.dot(x_tile, tl.trans(w_tile))
    # Add bias (broadcast over BM)
    bias_tile = tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias_tile[None, :]
    # Apply sigmoid
    acc = 1.0 / (1.0 + tl.exp(-acc))
    # Explicit row-wise reduction over BN
    for i in range(BM):
        # Only do work for valid rows
        if mask_m[i]:
            row_sum = tl.zeros((), dtype=tl.float32)
            for j in range(BN):
                if mask_n[j]:
                    row_sum += acc[i, j]
            # Atomically accumulate to output
            tl.atomic_add(Y + offs_m[i], row_sum)


def kernel_function(x, weight, bias):
    # x: [batch, input], weight: [output, input], bias: [output]
    m, k = x.shape
    n = weight.shape[0]
    # Output is (m, 1)
    y = torch.zeros((m, 1), dtype=x.dtype, device=x.device)
    # Tile/block sizes
    BM = 8   # batch rows per block
    BN = 256 # hidden_size per block
    BK = 32  # input tile size
    grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))
    fused_gemm_sigmoid_sum[grid](
        x, weight, bias, y,
        m, n, k,
        BM, BN, BK,
        num_warps=8
    )
    return y
