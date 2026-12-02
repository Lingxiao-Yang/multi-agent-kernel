import torch
import triton
import triton.language as tl


@triton.jit
def gemm(
    X, W, Bias, T,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_start in range(0, K, BK):
        offs_k = k_start + tl.arange(0, BK)
        mask_k = offs_k < K
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :], (offs_m[:, None] < M) & mask_k[None, :], other=0)
        w = tl.load(W + offs_n[None, :] * K + offs_k[:, None], (offs_n[None, :] < N) & mask_k[:, None], other=0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    bias = tl.load(Bias + offs_n, offs_n < N, other=0)
    val = acc + bias[None, :]
    val = 1.0 / (1.0 + tl.exp(-val))
    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N
    tl.store(T + offs_m[:, None] * N + offs_n[None, :], val, mask=mask_m & mask_n)


@triton.jit
def reduce_rows(T, Y, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    offs_n = tl.arange(0, B)
    sum = tl.zeros((), dtype=tl.float32)
    for n_start in range(0, N, B):
        idx = n_start + offs_n
        mask = idx < N
        v = tl.load(T + row * N + idx, mask, other=0)
        sum += tl.sum(v, axis=0)
    tl.store(Y + row, sum)


def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    temp = torch.empty((m, n), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    BM, BN, BK = 32, 128, 64
    grid0 = (triton.cdiv(m, BM), triton.cdiv(n, BN))
    gemm[grid0](
        x, weight, bias, temp, m, n, k, BM, BN, BK, num_warps=8, num_stages=2
    )
    B = triton.next_power_of_2(n)
    reduce_rows[(m,)](temp, y, n, B, num_warps=8)
    return y
