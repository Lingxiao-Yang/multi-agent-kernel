import triton
import triton.language as tl
import torch

# Partial accumulation kernel: computes split-K partials in parallel over a 3D grid
@triton.jit
def matmul_splitk_partial_3d(A, B, partial, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                             BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, S: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    split_idx = tl.program_id(2)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)

    # Compute K range for this split
    k_per_split = (K + S - 1) // S  # ceiling division
    k_start = split_idx * k_per_split
    k_end = min(K, (split_idx + 1) * k_per_split)
    for start in range(k_start, k_end, BK):
        k_off = start + tl.arange(0, BK)
        k_mask = (k_off < k_end) & (k_off < K)
        a = tl.load(
            A + rows[:, None] * K + k_off[None, :],
            (rows[:, None] < M) & k_mask[None, :], other=0
        )
        b = tl.load(
            B + k_off[:, None] * N + cols[None, :],
            k_mask[:, None] & (cols[None, :] < N), other=0
        )
        acc = tl.dot(a, b, acc, input_precision='ieee')
    # Store partial result for this split
    ptr = partial + split_idx * (M * N) + rows[:, None] * N + cols[None, :]
    tl.store(ptr, acc, (rows[:, None] < M) & (cols[None, :] < N))

# Reduction kernel: sum split-K partials into output
@triton.jit
def reduce_splitk(partial, Y, M: tl.constexpr, N: tl.constexpr, S: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    BM = 32
    BN = 32
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    for split_idx in range(S):
        ptr = partial + split_idx * (M * N) + rows[:, None] * N + cols[None, :]
        acc = acc + tl.load(ptr, (rows[:, None] < M) & (cols[None, :] < N), other=0)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))


def kernel_function(A, B):
    # Shapes
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    S = 2  # Number of splits (tuneable)
    BM = 32
    BN = 32
    BK = 32
    grid_m = (M + BM - 1) // BM
    grid_n = (N + BN - 1) // BN
    # Partial buffer for all splits, flattened for pointer arithmetic
    partial = torch.empty((S, M, N), device=A.device, dtype=A.dtype)
    partial_ptr = partial.view(-1)
    # Launch partial accumulation kernel over a 3D grid
    matmul_splitk_partial_3d[(grid_m, grid_n, S)](
        A, B, partial_ptr, M, N, K, BM, BN, BK, S,
        num_warps=4, num_stages=1
    )
    # Reduction kernel (same grid as output tiles)
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    reduce_splitk[(grid_m, grid_n)](
        partial_ptr, Y, M, N, S, num_warps=4, num_stages=1
    )
    return Y
