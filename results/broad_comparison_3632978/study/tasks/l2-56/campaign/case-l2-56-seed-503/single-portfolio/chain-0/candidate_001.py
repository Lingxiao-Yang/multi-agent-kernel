"""
GEMM with fused bias/sigmoid epilogue and direct rowwise sum accumulation to output buffer via atomics, eliminating the intermediate matrix and reduction kernel. This reduces memory traffic from O(M*N) to O(M).
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_row_sum_atomic(
    X, W, Bias, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)

    acc = tl.full((BM, BN), 0.0, tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        x_mask = (rows[:, None] < M) & (k[None, :] < K)
        w_mask = (cols[None, :] < N) & (k[:, None] < K)
        x_tile = tl.load(X + rows[:, None] * K + k[None, :], mask=x_mask, other=0.0)
        w_tile = tl.load(W + cols[None, :] * K + k[:, None], mask=w_mask, other=0.0)
        acc += tl.dot(x_tile, w_tile, input_precision='ieee')
    bias = tl.load(Bias + cols, mask=cols < N, other=0.0)
    acc = acc + bias[None, :]
    sigmoid = 1.0 / (1.0 + tl.exp(-acc))
    # Mask for partial tiles
    mask_m = rows < M
    mask_n = cols < N
    sigmoid = tl.where(mask_m[:, None] & mask_n[None, :], sigmoid, 0.0)
    # Rowwise sum
    row_sums = tl.sum(sigmoid, axis=1)
    # Atomically accumulate partial sums to output
    for i in range(BM):
        row_idx = rows[i]
        if row_idx < M:
            tl.atomic_add(Y + row_idx, row_sums[i])


def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    y = torch.zeros((m,), dtype=x.dtype, device=x.device)
    # Tile/block sizes selected for reasonable occupancy
    BM, BN, BK = 32, 64, 32
    grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))
    gemm_sigmoid_row_sum_atomic[grid](
        x, weight, bias, y, m, n, k, BM, BN, BK, num_warps=4
    )
    return y.view(m, 1)
