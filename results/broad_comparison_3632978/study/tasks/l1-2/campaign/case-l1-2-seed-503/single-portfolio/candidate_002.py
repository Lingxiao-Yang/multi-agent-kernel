import triton
import triton.language as tl
import torch

@triton.jit
def matmul_tensor(A, B, Y,
                  M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Block-row-major: program_id(0) = block-row, program_id(1) = block-col
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row_off = pid_m * BM + tl.arange(0, BM)
    col_off = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_rng = k0 + tl.arange(0, BK)
        a_mask = (row_off[:, None] < M) & (k_rng[None, :] < K)
        b_mask = (k_rng[:, None] < K) & (col_off[None, :] < N)
        a_tile = tl.load(A + row_off[:, None] * K + k_rng[None, :], a_mask, other=0.0)
        b_tile = tl.load(B + k_rng[:, None] * N + col_off[None, :], b_mask, other=0.0)
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    mask = (row_off[:, None] < M) & (col_off[None, :] < N)
    tl.store(Y + row_off[:, None] * N + col_off[None, :], acc, mask)

def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    BM, BN, BK = 32, 32, 32  # Use same tile sizes as incumbent
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    num_block_rows = (M + BM - 1) // BM
    num_block_cols = (N + BN - 1) // BN
    matmul_tensor[(num_block_rows, num_block_cols)](
        A, B, Y, M, N, K, BM, BN, BK,
        num_warps=4, num_stages=1
    )
    return Y
