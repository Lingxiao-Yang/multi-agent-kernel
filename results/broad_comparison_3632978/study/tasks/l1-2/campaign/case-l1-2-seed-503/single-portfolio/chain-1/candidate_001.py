import triton
import triton.language as tl
import torch

def ceildiv(a, b):
    return (a + b - 1) // b

# Main split-K matmul kernel
@triton.jit
def matmul_splitk_kernel(
    A, B, PARTIALS,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, SK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    split_k = tl.program_id(2)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    # Partition K
    part_size = (K + SK - 1) // SK
    k_start = split_k * part_size
    k_end = tl.minimum(K, (split_k + 1) * part_size)

    # Loop over K for this split
    for k_off in range(0, part_size, BK):
        k_idx = k_start + k_off + tl.arange(0, BK)
        mask_k = (k_idx < k_end)
        a = tl.load(
            A + rows[:, None] * K + k_idx[None, :],
            (rows[:, None] < M) & mask_k[None, :],
            other=0.0
        )
        b = tl.load(
            B + k_idx[:, None] * N + cols[None, :],
            mask_k[:, None] & (cols[None, :] < N),
            other=0.0
        )
        acc = tl.dot(a, b, acc, input_precision='ieee')

    # Store partial: PARTIALS shape [grid_M, grid_N, SK, BM, BN]
    partials_ptr = (
        pid_m * grid_N * SK * BM * BN
        + pid_n * SK * BM * BN
        + split_k * BM * BN
    )
    base_ptr = PARTIALS + partials_ptr
    tl.store(
        base_ptr + tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N)
    )

# Reduction kernel: sum SK partials along K partition
@triton.jit
def reduce_splitk_kernel(
    PARTIALS, Y,
    M: tl.constexpr, N: tl.constexpr, BM: tl.constexpr, BN: tl.constexpr, SK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for split_k in range(SK):
        partials_ptr = (
            pid_m * grid_N * SK * BM * BN
            + pid_n * SK * BM * BN
            + split_k * BM * BN
        )
        base_ptr = PARTIALS + partials_ptr
        part = tl.load(
            base_ptr + tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :],
            (rows[:, None] < M) & (cols[None, :] < N),
            other=0.0
        )
        acc += part
    # Write final output
    tl.store(
        Y + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N)
    )

# Host wrapper

def kernel_function(A, B):
    # Problem sizes
    M, K = A.shape
    K_, N = B.shape
    assert K == K_ and N == 4096 and M == 2048
    # Tile/block sizes
    BM = 32
    BN = 32
    BK = 32
    SK = 4  # split-K factor; chosen conservatively to avoid excessive bandwidth
    grid_M = ceildiv(M, BM)
    grid_N = ceildiv(N, BN)
    # Allocate temporary buffer for partials: [grid_M, grid_N, SK, BM, BN]
    PARTIALS = torch.empty((grid_M, grid_N, SK, BM, BN), device=A.device, dtype=torch.float32)
    # Launch split-K matmul kernel
    matmul_splitk_kernel[(grid_M, grid_N, SK)](
        A, B, PARTIALS, M, N, K, BM, BN, BK, SK,
        num_warps=4, num_stages=1
    )
    # Allocate output
    Y = torch.empty((M, N), device=A.device, dtype=torch.float32)
    # Launch reduction kernel
    reduce_splitk_kernel[(grid_M, grid_N)](
        PARTIALS, Y, M, N, BM, BN, SK, num_warps=4, num_stages=1
    )
    return Y

# These are needed for JIT constexpr math
BM = 32
BN = 32
BK = 32
SK = 4
M = 2048
N = 4096
K = 8192
# Precompute grid sizes for kernel constexprs
grid_M = ceildiv(M, BM)
grid_N = ceildiv(N, BN)
