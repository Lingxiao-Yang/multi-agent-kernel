"""
Fused GEMM + bias + sigmoid + row-reduction in a single Triton kernel.
Eliminates Python for-loops from device code; uses vectorized atomic_add for row partial sums.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_row_sum(X, W, Bias, Y,
                               M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for k0 in range(0, K, BK):
        k_tile = k0 + tl.arange(0, BK)
        k_mask = k_tile < K
        x = tl.load(X + rows[:, None] * K + k_tile[None, :], (rows[:, None] < M) & (k_tile[None, :] < K), other=0.0)
        w = tl.load(W + cols[None, :] * K + k_tile[:, None], (cols[None, :] < N) & (k_tile[:, None] < K), other=0.0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    bias = tl.load(Bias + cols, cols < N, other=0.0)
    acc = acc + bias[None, :]
    sigm = 1.0 / (1.0 + tl.exp(-acc))
    # Mask to zero out-of-bounds tiles before reduction
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    sigm = tl.where(mask, sigm, 0.0)
    row_partial = tl.sum(sigm, axis=1)
    # Vectorized atomic add for all BM rows in this block
    tl.atomic_add(Y + rows, row_partial, mask=rows < M)


def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Output shape: (m, 1)
    y = torch.zeros((m, 1), dtype=x.dtype, device=x.device)
    assert x.is_contiguous() and weight.is_contiguous() and bias.is_contiguous()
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
