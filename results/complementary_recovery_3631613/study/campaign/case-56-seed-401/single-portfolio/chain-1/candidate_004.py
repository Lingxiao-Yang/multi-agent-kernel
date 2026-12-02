import torch
import triton
import triton.language as tl

# Fused kernel: each program computes a (BM, BN) tile, fuses bias/sigmoid, and accumulates row sums
@triton.jit
def fused_gemm_sigmoid_sum(
    X, W, Bias, Y,  # (M, K), (N, K), (N,), (M, 1)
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
        k_mask = offs_k < K
        # Load X tile
        x_tile = tl.load(X + offs_m[:, None] * K + offs_k[None, :], (offs_m[:, None] < M) & k_mask[None, :], other=0.0)
        # Load W tile (weight is [N, K], but we use column-major K)
        w_tile = tl.load(W + offs_n[:, None] * K + offs_k[None, :], (offs_n[:, None] < N) & k_mask[None, :], other=0.0)
        # Accumulate dot(X, W.T) for this tile
        # w_tile.T: (BK, BN), x_tile: (BM, BK)
        acc += tl.dot(x_tile, w_tile.T)
    # Add bias
    bias_tile = tl.load(Bias + offs_n, offs_n < N, other=0.0)
    acc = acc + bias_tile[None, :]
    # Apply sigmoid
    acc = 1.0 / (1.0 + tl.exp(-acc))
    # Mask for boundaries
    m_mask = offs_m[:, None] < M
    n_mask = offs_n[None, :] < N
    mask = m_mask & n_mask
    acc = tl.where(mask, acc, 0.0)
    # Row-wise sum for this tile: sum over BN
    row_sums = tl.sum(acc, 1)  # (BM,)
    # Atomically accumulate into Y
    for i in range(BM):
        row_idx = offs_m[i]
        if row_idx < M:
            # Atomically add partial sum to output row
            tl.atomic_add(Y + row_idx, row_sums[i])


def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    assert weight.shape[1] == k and bias.shape[0] == n
    # Parameters: BN must not be too large due to shared memory, BM can be up to m
    BM = 8
    BN = 64
    BK = 32
    grid_m = (m + BM - 1) // BM
    grid_n = (n + BN - 1) // BN
    y = torch.zeros((m, 1), dtype=torch.float32, device=x.device)
    fused_gemm_sigmoid_sum[(grid_m, grid_n)](
        x, weight, bias, y,
        m, n, k, BM, BN, BK,
        num_warps=8
    )
    return y
