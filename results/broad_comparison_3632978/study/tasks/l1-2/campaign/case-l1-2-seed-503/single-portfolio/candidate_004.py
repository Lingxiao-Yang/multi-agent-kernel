import triton
import triton.language as tl
import torch

# Partial matmul kernel for split-K, with split-K index fused as program_id(2)
@triton.jit
def matmul_tensor_splitk(
    A, B, partials,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    S: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_s = tl.program_id(2)  # split-K segment
    row_off = pid_m * BM + tl.arange(0, BM)
    col_off = pid_n * BN + tl.arange(0, BN)
    # Compute K-slice for this split-K segment
    split_size = (K + S - 1) // S
    k_start = pid_s * split_size
    k_end = min((pid_s + 1) * split_size, K)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(k_start, k_end, BK):
        k_rng = k0 + tl.arange(0, BK)
        a_mask = (row_off[:, None] < M) & (k_rng[None, :] < K) & (k_rng[None, :] >= k_start) & (k_rng[None, :] < k_end)
        b_mask = (k_rng[:, None] < K) & (col_off[None, :] < N) & (k_rng[:, None] >= k_start) & (k_rng[:, None] < k_end)
        a_tile = tl.load(A + row_off[:, None] * K + k_rng[None, :], a_mask, other=0.0)
        b_tile = tl.load(B + k_rng[:, None] * N + col_off[None, :], b_mask, other=0.0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    mask = (row_off[:, None] < M) & (col_off[None, :] < N)
    # Write to partials[pid_s, row_off, col_off]
    offs = pid_s * M * N + row_off[:, None] * N + col_off[None, :]
    tl.store(partials + offs, acc, mask)

# Reduction kernel: sum across S (axis=0)
@triton.jit
def reduce_splitk(
    partials, Out,
    S: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row_off = pid_m * BM + tl.arange(0, BM)
    col_off = pid_n * BN + tl.arange(0, BN)
    mask = (row_off[:, None] < M) & (col_off[None, :] < N)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for s in range(S):
        offs = s * M * N + row_off[:, None] * N + col_off[None, :]
        acc += tl.load(partials + offs, mask, other=0.0)
    tl.store(Out + row_off[:, None] * N + col_off[None, :], acc, mask)

def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    # Split-K parameters
    S = 4  # Number of K partitions; can tune as needed
    BM, BN, BK = 32, 32, 32
    num_block_rows = (M + BM - 1) // BM
    num_block_cols = (N + BN - 1) // BN
    # Allocate buffer for S partials: [S, M, N]
    partials = torch.empty((S, M, N), device=A.device, dtype=A.dtype)
    # Launch partial matmul kernel with 3D grid [block_rows, block_cols, S]
    grid = (num_block_rows, num_block_cols, S)
    matmul_tensor_splitk[grid](
        A, B, partials,
        M, N, K, S, BM, BN, BK,
        num_warps=4, num_stages=1
    )
    # Reduction kernel: sum partials along S
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    reduce_splitk[(num_block_rows, num_block_cols)](
        partials, Y, S, M, N, BM, BN,
        num_warps=4, num_stages=1
    )
    return Y
