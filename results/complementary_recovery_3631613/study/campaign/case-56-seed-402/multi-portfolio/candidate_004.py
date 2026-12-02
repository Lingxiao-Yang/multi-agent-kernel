"""GEMM with fused bias/sigmoid epilogue, followed by row reduction (tiled GEMM with larger BM/BN)."""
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
    for k_off in range(0, K, BK):
        offs_k = k_off + tl.arange(0, BK)
        mask_m = offs_m < M
        mask_n = offs_n < N
        mask_k = offs_k < K
        x_tile = tl.load(
            X + offs_m[:, None] * K + offs_k[None, :],
            mask_m[:, None] & mask_k[None, :], other=0.0
        )
        w_tile = tl.load(
            W + offs_n[None, :] * K + offs_k[:, None],
            mask_n[None, :] & mask_k[:, None], other=0.0
        )
        acc += tl.dot(x_tile, w_tile, input_precision='ieee')
    mask_m = offs_m < M
    mask_n = offs_n < N
    bias = tl.load(Bias + offs_n, mask_n, other=0.0)
    acc = acc + bias[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))
    tl.store(
        T + offs_m[:, None] * N + offs_n[None, :],
        acc,
        mask_m[:, None] & mask_n[None, :]
    )

@triton.jit
def reduce_rows(T, Y, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, B)
    mask = offs < N
    vals = tl.load(T + row * N + offs, mask, other=0.0)
    tl.store(Y + row, tl.sum(vals, axis=0))

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    temp = torch.empty((m, n), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    BM = 64
    BN = 128
    BK = 32
    grid = (triton.cdiv(m, BM), triton.cdiv(n, BN))
    gemm[grid](x, weight, bias, temp, m, n, k, BM, BN, BK, num_warps=4)
    reduce_rows[(m,)](temp, y, n, triton.next_power_of_2(n), num_warps=8)
    return y
