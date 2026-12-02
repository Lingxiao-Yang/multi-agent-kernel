import triton
import triton.language as tl
import torch

# Block sizes (same as incumbent, but the kernel grid will be swapped)
BM = 32  # rows per block
BN = 32  # cols per block
BK = 32  # k per block

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr):
    # Block-row major: program_id(0) = block-row (M), program_id(1) = block-col (N)
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row_off = pid_m * BM + tl.arange(0, BM)
    col_off = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # Allocate shared memory for A tile for this block-row
    a_tile = tl.zeros((BM, BK), dtype=tl.float32)
    for k0 in range(0, K, BK):
        # Only load A tile once per block-row, then all block-cols in this row reuse it
        a_mask = (row_off[:, None] < M) & (k0 + tl.arange(0, BK)[None, :] < K)
        a_tile = tl.load(A + row_off[:, None] * K + (k0 + tl.arange(0, BK))[None, :], a_mask, other=0.0)
        # Load B tile for this block-col
        b_mask = (k0 + tl.arange(0, BK)[:, None] < K) & (col_off[None, :] < N)
        b_tile = tl.load(B + (k0 + tl.arange(0, BK))[:, None] * N + col_off[None, :], b_mask, other=0.0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    # Write output
    mask = (row_off[:, None] < M) & (col_off[None, :] < N)
    tl.store(Y + row_off[:, None] * N + col_off[None, :], acc, mask)

def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    # Grid: (num_block_rows, num_block_cols)
    num_block_rows = (M + BM - 1) // BM
    num_block_cols = (N + BN - 1) // BN
    matmul_tensor[(num_block_rows, num_block_cols)](
        A, B, Y, M, N, K,
        num_warps=4, num_stages=1
    )
    return Y
