"""Fused GEMM+bias+sigmoid+row-reduce kernel: computes y = sum(sigmoid(x @ w^T + b), dim=1, keepdim=True) without materializing the large intermediate matrix."""
import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_sum(
    X,                # [M, K]  : input
    W,                # [N, K]  : weight
    Bias,             # [N]     : bias
    Y,                # [M, 1]  : output
    M: tl.constexpr,  # batch size
    N: tl.constexpr,  # output size
    K: tl.constexpr,  # input size
    BM: tl.constexpr, # block size M
    BN: tl.constexpr, # block size N
    BK: tl.constexpr  # block size K
):
    pid_m = tl.program_id(0)
    m_off = pid_m * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), tl.float32)  # accumulate final sums for each row
    for n_start in range(0, N, BN):
        n_off = n_start + tl.arange(0, BN)
        acc_tile = tl.zeros((BM, BN), tl.float32)
        for k_start in range(0, K, BK):
            k_off = k_start + tl.arange(0, BK)
            # X: [M, K], W: [N, K]
            x_tile = tl.load(
                X + m_off[:, None] * K + k_off[None, :],
                (m_off[:, None] < M) & (k_off[None, :] < K), other=0
            )
            w_tile = tl.load(
                W + n_off[None, :] * K + k_off[:, None],
                (n_off[None, :] < N) & (k_off[:, None] < K), other=0
            )
            acc_tile += tl.dot(x_tile, w_tile, input_precision='ieee')
        # Add bias and apply sigmoid
        bias_tile = tl.load(Bias + n_off, n_off < N, other=0)
        acc_tile = acc_tile + bias_tile[None, :]
        acc_tile = 1.0 / (1.0 + tl.exp(-acc_tile))
        # Reduce across N (columns) into per-row sum
        mask_n = n_off < N
        acc += tl.sum(acc_tile * mask_n[None, :], axis=1)
    # Write out final sum per row
    mask_m = m_off < M
    tl.store(Y + m_off[:, None], acc[:, None], mask_m[:, None])

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # weight: [n, k] (PyTorch), Triton expects [N, K]
    # Output is [m, 1]
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Tune blocks for A100: large K, N, moderate M
    BM = 16
    BN = 128
    BK = 32
    grid = (triton.cdiv(m, BM),)
    fused_gemm_sigmoid_sum[grid](x, weight, bias, y, m, n, k, BM, BN, BK, num_warps=8)
    return y
