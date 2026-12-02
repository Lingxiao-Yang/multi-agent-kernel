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
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    mask_m = offs_m < M
    mask_n = offs_n < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        offs_k = k0 + tl.arange(0, BK)
        mask_k = offs_k < K
        x_tile = tl.load(
            X + offs_m[:, None] * K + offs_k[None, :],
            mask=mask_m[:, None] & mask_k[None, :], other=0.0
        )
        w_tile = tl.load(
            W + offs_n[:, None] * K + offs_k[None, :],
            mask=mask_n[:, None] & mask_k[None, :], other=0.0
        )
        acc += tl.dot(x_tile, tl.trans(w_tile))
    bias_tile = tl.load(Bias + offs_n, mask=mask_n, other=0.0)
    acc = acc + bias_tile[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))
    mask_n_f = mask_n.to(acc.dtype)
    for i in range(BM):
        row_sum = tl.sum(acc[i, :] * mask_n_f)
        tl.atomic_add(Y + offs_m[i], row_sum * mask_m[i].to(acc.dtype))

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    y = torch.zeros((m, 1), dtype=x.dtype, device=x.device)
    BM = 8
    BN = 256
    BK = 32
    grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))
    fused_gemm_sigmoid_sum[grid](
        x, weight, bias, y,
        m, n, k,
        BM, BN, BK,
        num_warps=8
    )
    return y
