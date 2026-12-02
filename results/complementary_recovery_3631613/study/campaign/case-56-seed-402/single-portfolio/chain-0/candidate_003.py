"""
GEMM + fused bias, sigmoid, and partial reduction in 2D tiled fashion, then final row reduction. Repairs previous compile error by using tl.static_range for BM loop and ensuring BM is a tl.constexpr. All masking, workspace, and output logic is unchanged.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_sigmoid_sum_tile(
    X,                # [M, K]
    W,                # [N, K] (N rows, K cols)
    Bias,             # [N]
    workspace,        # [M, n_part]
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    n_part: tl.constexpr
):
    pid_m = tl.program_id(0)  # row block
    pid_n = tl.program_id(1)  # col block (output partition)

    row_off = pid_m * BM + tl.arange(0, BM)
    col_off = pid_n * BN + tl.arange(0, BN)
    mask_m = row_off < M
    mask_n = col_off < N

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_off = k0 + tl.arange(0, BK)
        mask_k = k_off < K
        # X: [M,K], W: [N,K] (row-major)
        x_tile = tl.load(
            X + row_off[:, None] * K + k_off[None, :],
            mask_m[:, None] & mask_k[None, :], other=0
        )
        w_tile = tl.load(
            W + col_off[:, None] * K + k_off[None, :],
            mask_n[:, None] & mask_k[None, :], other=0
        )
        # x_tile: (BM, BK), w_tile: (BN, BK) --> (BM, BN)
        # We'll do x_tile @ w_tile^T
        acc += tl.dot(x_tile, tl.trans(w_tile))
    # Add bias and apply sigmoid
    bias_tile = tl.load(Bias + col_off, mask_n, other=0).to(tl.float32)
    acc = acc + bias_tile[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))
    # For each row (BM), sum across BN (columns)
    partial_row_sum = tl.sum(acc, axis=1)
    # Store per-row partial to workspace [M, n_part], where n_part = N//BN
    # Each program handles a specific (row, part) pair
    for i in tl.static_range(0, BM):
        m_idx = row_off[i]
        if m_idx < M:
            tl.store(workspace + m_idx * n_part + pid_n, partial_row_sum[i])

@triton.jit
def row_reduce_workspace(
    workspace,   # [M, n_part]
    output,      # [M, 1]
    M: tl.constexpr,
    n_part: tl.constexpr
):
    row = tl.program_id(0)
    if row >= M:
        return
    acc = tl.zeros((), dtype=tl.float32)
    for part in tl.static_range(0, n_part):
        acc += tl.load(workspace + row * n_part + part)
    tl.store(output + row, acc)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Tune tile sizes for large N, K, moderate M
    BM = 8
    BN = 32
    BK = 32
    n_part = (n + BN - 1) // BN
    workspace = torch.empty((m, n_part), dtype=torch.float32, device=x.device)
    y = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    grid = ( (m + BM - 1) // BM, n_part )
    gemm_sigmoid_sum_tile[grid](x, weight, bias, workspace, m, n, k, BM, BN, BK, n_part, num_warps=8 )
    row_reduce_workspace[(m,)](workspace, y, m, n_part, num_warps=4)
    return y
