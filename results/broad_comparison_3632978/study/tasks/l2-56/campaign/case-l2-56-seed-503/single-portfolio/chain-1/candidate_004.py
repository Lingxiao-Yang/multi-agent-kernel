"""
Fused GEMM+sigmoid+row-sum in a single Triton kernel.
After GEMM+sigmoid, uses tl.sum to reduce each tile row to a float and writes directly to (M, 1) output.
No intermediate buffer or merge kernel required; per-program tile sizes BM=64, BN=128, BK=32.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_sum(
    X, W, Bias, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(0, triton.cdiv(K, BK)):
        k = start * BK + kk
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), other=0)
        w = tl.load(W + cols[None, :] * K + k[:, None], (cols[None, :] < N) & (k[:, None] < K), other=0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    bias = tl.load(Bias + cols, cols < N, other=0)
    acc = acc + bias[None, :]
    sigm = 1 / (1 + tl.exp(-acc))
    row_mask = rows < M
    col_mask = cols < N
    # Reduce each row: sum only valid columns (with masking)
    sigm_masked = tl.where(col_mask[None, :], sigm, 0.0)
    row_sums = tl.sum(sigm_masked, axis=1)
    # Store row_sums directly to output (shape: [M, 1])
    for i in range(BM):
        if row_mask[i]:
            tl.store(Y + (rows[i]), row_sums[i])

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    BM, BN, BK = 64, 128, 32
    grid0 = (triton.cdiv(m, BM),)
    fused_gemm_sigmoid_sum[grid0](x, weight, bias, y, m, n, k, BM, BN, BK, num_warps=4)
    return y
