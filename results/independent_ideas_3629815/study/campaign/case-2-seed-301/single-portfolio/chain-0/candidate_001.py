import triton
import triton.language as tl
import torch

def kernel_function(A, B):
    M, K = A.shape
    Kb, N = B.shape
    assert Kb == K
    BM = 32
    BN = 32
    BK = 32
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    matmul_tensor[(grid,)](A, B, Y, M, N, K, BM, BN, BK, num_warps=4, num_stages=2)
    return Y

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    row_off = pid_m * BM
    col_off = pid_n * BN

    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_off in range(0, K, BK):
        # Allocate shared memory for A and B tiles
        a_tile = tl.zeros((BM, BK), dtype=tl.float32)
        b_tile = tl.zeros((BK, BN), dtype=tl.float32)
        # Compute global indices
        rows = row_off + tl.arange(0, BM)
        ks = k_off + tl.arange(0, BK)
        cols = col_off + tl.arange(0, BN)
        # Load A and B tiles from global into shared memory
        mask_a = (rows[:, None] < M) & (ks[None, :] < K)
        mask_b = (ks[:, None] < K) & (cols[None, :] < N)
        a_tile = tl.load(A + rows[:, None] * K + ks[None, :], mask_a, other=0.0)
        b_tile = tl.load(B + ks[:, None] * N + cols[None, :], mask_b, other=0.0)
        # Barrier to ensure all shared loads complete
        tl.syncthreads()
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
        tl.syncthreads()
    # Write back
    rows = row_off + tl.arange(0, BM)
    cols = col_off + tl.arange(0, BN)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask)
