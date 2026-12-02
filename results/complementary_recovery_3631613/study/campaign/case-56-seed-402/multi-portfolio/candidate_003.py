"""
Fused GEMM + bias + sigmoid + row sum reduction in a single Triton kernel.
Repairs accumulator: now scalar, not block, for correct tl.store().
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
    # Each program handles one row (BM=1)
    row = tl.program_id(0)
    acc_sum = 0.0  # Scalar accumulator
    for n_off in range(0, N, BN):
        cols = n_off + tl.arange(0, BN)
        mask_n = cols < N
        partial = tl.zeros((BN,), dtype=tl.float32)
        for k_off in range(0, K, BK):
            k_idx = k_off + tl.arange(0, BK)
            mask_k = k_idx < K
            x_elem = tl.load(X + row * K + k_idx, mask_k, other=0.0)  # (BK,)
            w_elem = tl.load(W + cols[:, None] * K + k_idx[None, :], mask_n[:, None] & mask_k[None, :], other=0.0)  # (BN, BK)
            partial += tl.sum(w_elem * x_elem[None, :], axis=1)
        bias = tl.load(Bias + cols, mask_n, other=0.0)
        out = partial + bias
        out = 1.0 / (1.0 + tl.exp(-out))
        out = tl.where(mask_n, out, 0.0)
        acc_sum += tl.sum(out)
    tl.store(Y + row, acc_sum, row < M)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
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
