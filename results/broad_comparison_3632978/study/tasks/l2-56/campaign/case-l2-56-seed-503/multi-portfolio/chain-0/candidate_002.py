import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_partial_sum(
    X,         # (M, K), row-major
    W,         # (N, K), row-major
    Bias,      # (N,)
    PARTIAL,   # (M, NP)
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    NP: tl.constexpr,      # number of partial columns
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    row_mask = rows < M
    col_mask = cols < N
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        k_mask = k < K
        x = tl.load(X + rows[:, None] * K + k[None, :], row_mask[:, None] & k_mask[None, :], other=0.0)
        w = tl.load(W + cols[None, :] * K + k[:, None], col_mask[None, :] & k_mask[:, None], other=0.0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    bias = tl.load(Bias + cols, col_mask, other=0.0)
    acc = acc + bias[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))
    acc = tl.where(col_mask[None, :], acc, 0.0)  # mask out-of-bounds columns
    row_partials = tl.sum(acc, axis=1)  # (BM,)
    pid_p = pid_n  # partial column index
    # Store partial sum for each row in this tile at (row, pid_p)
    for i in range(BM):
        if row_mask[i]:
            tl.store(PARTIAL + rows[i] * NP + pid_p, row_partials[i])

@triton.jit
def merge_partials(PARTIAL, OUT, NP: tl.constexpr):
    row = tl.program_id(0)
    partials = tl.load(PARTIAL + row * NP + tl.arange(0, NP), tl.arange(0, NP) < NP, other=0.0)
    total = tl.sum(partials, axis=0)
    tl.store(OUT + row, total)

def kernel_function(x, weight, bias):
    M, K = x.shape
    N = weight.shape[0]
    # Tiling parameters (tune as needed)
    BM = 32
    BN = 128
    BK = 32
    NP = (N + BN - 1) // BN
    device = x.device
    dtype = x.dtype
    partial = torch.empty((M, NP), dtype=dtype, device=device)
    y = torch.empty((M, 1), dtype=dtype, device=device)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    gemm_sigmoid_partial_sum[grid](
        x, weight, bias, partial,
        M, N, K, NP, BM, BN, BK,
        num_warps=8)
    merge_partials[(M,)](partial, y.view(-1), NP, num_warps=4)
    return y
