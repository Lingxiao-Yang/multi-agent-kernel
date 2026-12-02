import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_sum(X, W, Bias, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, B_N: tl.constexpr, B_K: tl.constexpr):
    row = tl.program_id(0)
    sum_val = tl.full((), 0.0, tl.float32)
    for n_off in range(0, N, B_N):
        n_idxs = n_off + tl.arange(0, B_N)
        mask_n = n_idxs < N
        bias = tl.load(Bias + n_idxs, mask_n, other=0.0)
        acc = tl.zeros((B_N,), dtype=tl.float32)
        for k_off in range(0, K, B_K):
            k_idxs = k_off + tl.arange(0, B_K)
            mask_k = k_idxs < K
            # Load 1 x BK from input
            x = tl.load(X + row * K + k_idxs, mask_k, other=0.0)
            # Load BN x BK from weight
            w = tl.load(W + n_idxs[:, None] * K + k_idxs[None, :], mask_n[:, None] & mask_k[None, :], other=0.0)
            # acc[bn] += dot(x, w[bn, :])
            acc += tl.sum(w * x[None, :], axis=1)
        acc = acc + bias
        acc = 1.0 / (1.0 + tl.exp(-acc))
        sum_val += tl.sum(acc, axis=0)
    tl.store(Y + row, sum_val)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Use reasonable block sizes for N and K
    B_N = 128  # tile over N (output features)
    B_K = 128  # tile over K (input features)
    fused_gemm_sigmoid_sum[(m,)](x, weight, bias, y, m, n, k, B_N, B_K, num_warps=8)
    return y
