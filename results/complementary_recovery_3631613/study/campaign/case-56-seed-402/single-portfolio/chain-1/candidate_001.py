import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_sum(
    X, W, Bias, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    # Program handles BM rows at a time
    pid_m = tl.program_id(0)
    row_off = pid_m * BM
    rows = row_off + tl.arange(0, BM)
    mask_m = rows < M

    # We'll accumulate per-row sigmoid sums for this tile
    acc_sum = tl.zeros((BM,), dtype=tl.float32)
    # Loop over output columns in BN-sized tiles
    for col_start in range(0, N, BN):
        cols = col_start + tl.arange(0, BN)
        mask_n = cols < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        # GEMM reduction over K in BK-sized tiles
        for k_start in range(0, K, BK):
            kk = k_start + tl.arange(0, BK)
            mask_k = kk < K
            # X: [M, K], W: [N, K] (row-major)
            x_ptrs = X + rows[:, None] * K + kk[None, :]
            w_ptrs = W + cols[None, :] * K + kk[:, None]
            x_tile = tl.load(x_ptrs, mask_m[:, None] & mask_k[None, :], other=0.0)
            w_tile = tl.load(w_ptrs, mask_n[None, :] & mask_k[:, None], other=0.0)
            # x_tile: [BM, BK], w_tile: [BK, BN] => acc: [BM, BN]
            acc += tl.dot(x_tile, w_tile)
        # Add bias, apply sigmoid
        bias_tile = tl.load(Bias + cols, mask_n, other=0.0)
        out = acc + bias_tile[None, :]
        out = 1.0 / (1.0 + tl.exp(-out))
        # Accumulate sum over N for each row
        acc_sum += tl.sum(out, axis=1, mask=mask_n[None, :])
    # Store result: only if in bounds
    for i in range(BM):
        if row_off + i < M:
            tl.store(Y + (row_off + i), acc_sum[i])

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Output is (m, 1), but stored as (m,) for flat storage
    y = torch.empty((m,), dtype=x.dtype, device=x.device)
    # Tune block sizes for this problem
    BM = 16  # each program processes 16 rows
    BN = 64  # each inner tile is 64 columns
    BK = 32  # reduction tile over K
    grid_m = triton.cdiv(m, BM)
    fused_gemm_sigmoid_sum[grid_m](
        x, weight, bias, y,
        m, n, k, BM, BN, BK,
        num_warps=4
    )
    return y.view(m, 1)
