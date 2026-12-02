"""
Fused GEMM + bias + sigmoid + row reduction in a single Triton kernel.
All device-side assignments use local names and pointers, with strict shape/mask handling.
No intermediate (batch_size, hidden_size) tensor is materialized; each program handles a tile of output rows,
computes the sum of sigmoid(GEMM(x, W) + bias) for each row, and writes one float per row to output.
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
    pid = tl.program_id(0)
    row_off = pid * BM
    rows = row_off + tl.arange(0, BM)
    # accumulator for each row
    row_sum = tl.zeros((BM,), dtype=tl.float32)
    # tile columns in chunks BN
    for start_n in range(0, N, BN):
        curr_BN = tl.minimum(BN, N - start_n)
        cols = start_n + tl.arange(0, BN)
        # acc for BM x BN
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for start_k in range(0, K, BK):
            curr_BK = tl.minimum(BK, K - start_k)
            k = start_k + tl.arange(0, BK)
            k_mask = k < K
            x_ptrs = X + rows[:, None] * K + k[None, :]
            w_ptrs = W + cols[None, :] * K + k[:, None]
            x_tile = tl.load(x_ptrs, (rows[:, None] < M) & k_mask[None, :], other=0)
            w_tile = tl.load(w_ptrs, (cols[None, :] < N) & k_mask[:, None], other=0)
            acc[:, :curr_BN] += tl.dot(x_tile, w_tile[:, :curr_BN], input_precision='ieee')
        # add bias
        bias_ptrs = Bias + cols
        bias_tile = tl.load(bias_ptrs, cols < N, other=0)
        acc[:, :curr_BN] += bias_tile[None, :curr_BN]
        acc[:, :curr_BN] = 1.0 / (1.0 + tl.exp(-acc[:, :curr_BN]))
        # mask for valid columns
        col_mask = cols < N
        acc_masked = tl.where(col_mask[None, :], acc, 0.0)
        row_sum += tl.sum(acc_masked, axis=1)
    # store output
    out_ptrs = Y + rows
    mask = rows < M
    tl.store(out_ptrs, row_sum, mask)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    BM = 16
    BK = 32
    BN = 1024
    grid = (triton.cdiv(m, BM),)
    fused_gemm_sigmoid_sum[grid](
        x, weight, bias, y.view(-1),
        m, n, k, BM, BK, BN,
        num_warps=4
    )
    return y
