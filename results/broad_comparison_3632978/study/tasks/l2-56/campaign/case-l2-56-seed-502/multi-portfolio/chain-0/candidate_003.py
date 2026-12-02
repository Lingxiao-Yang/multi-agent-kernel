import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_sum_atomic(
    X, W, Bias, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row = pid_m * BM + tl.arange(0, BM)
    col = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k = k0 + tl.arange(0, BK)
        x = tl.load(
            X + row[:, None] * K + k[None, :],
            (row[:, None] < M) & (k[None, :] < K), other=0.0
        )
        w = tl.load(
            W + col[None, :] * K + k[:, None],
            (col[None, :] < N) & (k[:, None] < K), other=0.0
        )
        acc = tl.dot(x, w, acc, input_precision='ieee')
    bias = tl.load(Bias + col, col < N, other=0.0)
    acc = acc + bias[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))
    acc = tl.where(
        (row[:, None] < M) & (col[None, :] < N), acc, 0.0
    )
    # Reduce along columns (BN) to get tile-local row partials
    row_sum = tl.sum(acc, axis=1)
    # For each valid row in this tile, atomically accumulate into output
    for i in range(BM):
        r = pid_m * BM + i
        if r < M:
            tl.atomic_add(Y + r, row_sum[i])

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Tile sizes (as in incumbent)
    BM = 32
    BN = 64
    BK = 32
    grid_M = triton.cdiv(m, BM)
    grid_N = triton.cdiv(n, BN)
    y = torch.zeros((m, 1), dtype=x.dtype, device=x.device)  # zeros for atomic_add
    gemm_sigmoid_sum_atomic[(grid_M, grid_N)](
        x, weight, bias, y, m, n, k, BM, BN, BK, num_warps=4
    )
    return y
