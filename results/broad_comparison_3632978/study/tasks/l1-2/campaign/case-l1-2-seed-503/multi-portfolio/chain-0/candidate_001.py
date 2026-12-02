import triton
import triton.language as tl
import torch

def _morton2d(idx, nrows, ncols):
    # Compute 2D tile (row, col) from morton (Z-order) index
    # Assumes nrows and ncols are powers of two, or we mask out-of-bound tiles
    # Returns (row, col)
    row = 0
    col = 0
    for i in range(32):
        row |= ((idx >> (2 * i + 0)) & 1) << i
        col |= ((idx >> (2 * i + 1)) & 1) << i
    return row, col

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr,
                  GRID_M: tl.constexpr, GRID_N: tl.constexpr):
    pid = tl.program_id(0)
    # Compute swizzled tile indices using Morton order
    row_idx, col_idx = _morton2d(pid, GRID_M, GRID_N)
    rows = row_idx * BM + tl.arange(0, BM)
    cols = col_idx * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(triton.cdiv(K, BK)):
        ks = start * BK + kk
        a = tl.load(A + rows[:, None] * K + ks[None, :],
                    (rows[:, None] < M) & (ks[None, :] < K), other=0)
        b = tl.load(B + ks[:, None] * N + cols[None, :],
                    (ks[:, None] < K) & (cols[None, :] < N), other=0)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    tl.store(Y + rows[:, None] * N + cols[None, :], acc,
             (rows[:, None] < M) & (cols[None, :] < N))

def kernel_function(A, B):
    # Matrix shapes
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    # Tile/block sizes
    BM = 32
    BN = 32
    BK = 32
    GRID_M = (M + BM - 1) // BM
    GRID_N = (N + BN - 1) // BN
    n_tiles = GRID_M * GRID_N
    # Launch 2D tiles in Morton/Z-order via 1D grid
    matmul_tensor[(n_tiles,)](
        A, B, Y,
        M, N, K,
        BM, BN, BK,
        GRID_M, GRID_N,
        num_warps=4, num_stages=1
    )
    return Y
