"""
Fused GEMM + bias + sigmoid + row reduction in a single Triton kernel.
All device-side assignments use local names and pointers, with strict shape/mask handling.
No in-place slice assignments; all partial-tile logic is handled by masking and tl.where.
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
    row_mask = rows < M
    row_sum = tl.zeros((BM,), dtype=tl.float32)

    for start_n in range(0, N, BN):
        curr_BN = tl.minimum(BN, N - start_n)
        cols = start_n + tl.arange(0, BN)
        col_mask = cols < N
        acc = tl.zeros((BM, BN), dtype=tl.float32)
        for start_k in range(0, K, BK):
            curr_BK = tl.minimum(BK, K - start_k)
            ks = start_k + tl.arange(0, BK)
            k_mask = ks < K
            x_ptrs = X + rows[:, None] * K + ks[None, :]
            w_ptrs = W + cols[None, :] * K + ks[:, None]
            x_tile = tl.load(x_ptrs, row_mask[:, None] & k_mask[None, :], other=0)
            w_tile = tl.load(w_ptrs, col_mask[None, :] & k_mask[:, None], other=0)
            # Only valid columns and rows contribute; mask columns out by tl.where after dot
            dot_result = tl.dot(x_tile, w_tile, input_precision='ieee')
            acc = acc + dot_result
        # Bias: load all BN, mask invalid columns
        bias_ptrs = Bias + cols
        bias_tile = tl.load(bias_ptrs, col_mask, other=0.0)
        acc = acc + bias_tile[None, :]
        # Apply sigmoid to the full acc
        acc = 1.0 / (1.0 + tl.exp(-acc))
        # Mask out invalid columns (partial tile at right edge)
        acc = tl.where(col_mask[None, :], acc, 0.0)
        # Row reduction: sum along columns (axis=1)
        row_sum = row_sum + tl.sum(acc, axis=1)
    # Store output for valid rows
    out_ptrs = Y + rows
    tl.store(out_ptrs, row_sum, row_mask)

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
