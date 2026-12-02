import triton
import triton.language as tl
import torch

@triton.jit
def matmul_splitk_partial(A, B, partial, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, K0: tl.constexpr, K1: tl.constexpr, split_idx: tl.constexpr):
    # Each program computes a (BM, BN) tile for a fixed split_idx over its K chunk
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    # Compute K range for this split
    k_start = split_idx * (K // 2)
    k_end = (split_idx + 1) * (K // 2) if split_idx < 1 else K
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
    # Write partial for this split
    base_offset = split_idx * (M * N)
    ptr = partial + base_offset + rows[:, None] * N + cols[None, :]
    tl.store(ptr, acc, (rows[:, None] < M) & (cols[None, :] < N))

@triton.jit
def reduce_splitk(partial, Y, M: tl.constexpr, N: tl.constexpr, S: tl.constexpr):
    # partial: (S, M, N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * 32 + tl.arange(0, 32)
    cols = pid_n * 32 + tl.arange(0, 32)
    acc = tl.full((32, 32), 0, tl.float32)
    for s in range(S):
        base_offset = s * (M * N)
        ptr = partial + base_offset + rows[:, None] * N + cols[None, :]
        acc = acc + tl.load(ptr, (rows[:, None] < M) & (cols[None, :] < N), other=0)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))

def kernel_function(A, B):
    # Shapes
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    S = 2  # Number of splits
    BM = 32
    BN = 32
    BK = 32
    grid_m = (M + BM - 1) // BM
    grid_n = (N + BN - 1) // BN
    # Allocate partial buffer [S, M, N] (flattened)
    partial = torch.empty((S, M, N), device=A.device, dtype=A.dtype)
    partial_ptr = partial.view(-1)
    # First pass: Each split computes partial sums
    for split_idx in range(S):
        matmul_splitk_partial[(grid_m, grid_n)](
            A, B, partial_ptr, M, N, K, BM, BN, BK, K, K // 2, split_idx,
            num_warps=4, num_stages=1
        )
    # Second pass: Reduce over S
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    reduce_splitk[(grid_m, grid_n)](
        partial_ptr, Y, M, N, S, num_warps=4, num_stages=1
    )
    return Y
