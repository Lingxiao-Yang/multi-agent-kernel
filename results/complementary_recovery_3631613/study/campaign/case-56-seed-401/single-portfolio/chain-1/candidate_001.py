import torch
import triton
import triton.language as tl

@triton.jit
def fused_gemm_sigmoid_sum(
    X, W, Bias, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    # Each program processes a tile of BM rows
    row_pid = tl.program_id(0)
    rows = row_pid * BM + tl.arange(0, BM)
    acc = tl.zeros((BM,), dtype=tl.float32)

    for n_start in range(0, N, BN):
        cols = n_start + tl.arange(0, BN)
        # Compute tile (BM, BN) of GEMM
        c_tile = tl.zeros((BM, BN), dtype=tl.float32)
        for k_start in range(0, K, BK):
            ks = k_start + tl.arange(0, BK)
            x = tl.load(
                X + rows[:, None] * K + ks[None, :],
                (rows[:, None] < M) & (ks[None, :] < K), other=0.0
            )  # (BM, BK)
            w = tl.load(
                W + cols[None, :] * K + ks[:, None],
                (cols[None, :] < N) & (ks[:, None] < K), other=0.0
            )  # (BK, BN)
            c_tile += tl.dot(x, w, input_precision='ieee')  # (BM, BN)
        # Add bias (broadcasted along rows)
        bias = tl.load(Bias + cols, cols < N, other=0.0)  # (BN,)
        c_tile = c_tile + bias[None, :]
        # Apply sigmoid
        sigmoid = 1.0 / (1.0 + tl.exp(-c_tile))  # (BM, BN)
        # Sum along N (columns) into acc
        mask = (cols[None, :] < N) & (rows[:, None] < M)
        sigmoid = tl.where(mask, sigmoid, 0.0)
        acc += tl.sum(sigmoid, axis=1)
    # Write output
    mask_row = rows < M
    tl.store(Y + rows, acc[:, None], mask_row[:, None])

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Output: (m, 1)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Tile/block sizes (chosen for shape and occupancy)
    BM = 8
    BN = 64
    BK = 32
    grid = (triton.cdiv(m, BM),)
    fused_gemm_sigmoid_sum[grid](
        x, weight, bias, y, m, n, k, BM, BN, BK,
        num_warps=8
    )
    return y
