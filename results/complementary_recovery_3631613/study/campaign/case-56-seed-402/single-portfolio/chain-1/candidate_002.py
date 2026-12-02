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
    row_off = pid_m * BM
    rows = row_off + tl.arange(0, BM)
    mask_m = rows < M

    acc_sum = tl.zeros((BM,), dtype=tl.float32)
    for col_start in range(0, N, BN):
        cols = col_start + tl.arange(0, BN)
        mask_n = cols < N  # (BN,)
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for k_start in range(0, K, BK):
            kk = k_start + tl.arange(0, BK)
            mask_k = kk < K
            # X: [M, K], W: [N, K] (row-major)
            x_ptrs = X + rows[:, None] * K + kk[None, :]  # [BM, BK]
            w_ptrs = W + cols[None, :] * K + kk[:, None]  # [BK, BN]
            x_tile = tl.load(x_ptrs, mask_m[:, None] & mask_k[None, :], other=0.0)
            w_tile = tl.load(w_ptrs, mask_n[None, :] & mask_k[:, None], other=0.0)
            acc += tl.dot(x_tile, w_tile)
        bias_tile = tl.load(Bias + cols, mask_n, other=0.0)  # (BN,)
        out = acc + bias_tile[None, :]  # (BM, BN)
        out = 1.0 / (1.0 + tl.exp(-out))
        # Manually mask out-of-bounds columns before summing
        out = out * mask_n[None, :]
        acc_sum += tl.sum(out, axis=1)
    # Store result: only if in bounds
    for i in range(BM):
        row_idx = row_off + i
        if row_idx < M:
            tl.store(Y + row_idx, acc_sum[i])

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    y = torch.empty((m,), dtype=x.dtype, device=x.device)
    BM = 16
    BN = 64
    BK = 32
    grid_m = triton.cdiv(m, BM)
    fused_gemm_sigmoid_sum[grid_m](
        x, weight, bias, y,
        m, n, k, BM, BN, BK,
        num_warps=4
    )
    return y.view(m, 1)
