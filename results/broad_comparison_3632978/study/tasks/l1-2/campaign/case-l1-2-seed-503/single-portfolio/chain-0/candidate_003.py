import triton
import triton.language as tl
import torch

# Matmul kernel for a split-K segment
@triton.jit
def matmul_tensor_splitk(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                        k_start: tl.constexpr, k_end: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row_off = pid_m * BM + tl.arange(0, BM)
    col_off = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # Only iterate over this segment of K
    for k0 in range(k_start, k_end, BK):
        k_rng = k0 + tl.arange(0, BK)
        a_mask = (row_off[:, None] < M) & (k_rng[None, :] < K)
        b_mask = (k_rng[:, None] < K) & (col_off[None, :] < N)
        # Mask out-of-bounds
        k_mask = (k_rng >= k_start) & (k_rng < k_end) & (k_rng < K)
        a_tile = tl.load(A + row_off[:, None] * K + k_rng[None, :], a_mask & k_mask[None, :], other=0.0)
        b_tile = tl.load(B + k_rng[:, None] * N + col_off[None, :], b_mask & k_mask[:, None], other=0.0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    mask = (row_off[:, None] < M) & (col_off[None, :] < N)
    tl.store(Y + row_off[:, None] * N + col_off[None, :], acc, mask)

# Reduction kernel: sum across S (axis=0)
@triton.jit
def reduce_splitk(Y_buffer, Out, S: tl.constexpr, M: tl.constexpr, N: tl.constexpr,
                 BM: tl.constexpr, BN: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row_off = pid_m * BM + tl.arange(0, BM)
    col_off = pid_n * BN + tl.arange(0, BN)
    mask = (row_off[:, None] < M) & (col_off[None, :] < N)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for s in range(S):
        offs = s * M * N + row_off[:, None] * N + col_off[None, :]
        acc += tl.load(Y_buffer + offs, mask, other=0.0)
    tl.store(Out + row_off[:, None] * N + col_off[None, :], acc, mask)

def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    # Split-K parameters
    S = 4  # Number of K partitions (adjustable)
    split_size = (K + S - 1) // S
    BM, BN, BK = 32, 32, 32
    # Allocate buffer for S partials: [S, M, N]
    partials = torch.empty((S, M, N), device=A.device, dtype=A.dtype)
    num_block_rows = (M + BM - 1) // BM
    num_block_cols = (N + BN - 1) // BN
    for s in range(S):
        k_start = s * split_size
        k_end = min((s+1) * split_size, K)
        # Write output to partials[s]
        matmul_tensor_splitk[(num_block_rows, num_block_cols)](
            A, B, partials[s], M, N, K, k_start, k_end, BM, BN, BK,
            num_warps=4, num_stages=1
        )
    # Reduction kernel: sum partials along S
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    reduce_splitk[(num_block_rows, num_block_cols)](
        partials, Y, S, M, N, BM, BN,
        num_warps=4, num_stages=1
    )
    return Y
