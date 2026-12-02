import triton
import triton.language as tl
import torch

@triton.jit
def matmul_tensor_diagonal(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                          BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Compute the total number of diagonals
    NUM_DIAGS = (M // BM - 1) + (N // BN - 1) + 1
    pid = tl.program_id(0)
    programs_per_diag = min(M // BM, N // BN)
    # Map pid to (diag_idx, idx_in_diag)
    # Compute diag index and its length
    # First (min_gdim) diags grow, then shrink
    gdim_m = M // BM
    gdim_n = N // BN
    total_tiles = gdim_m * gdim_n
    # Compute diag index
    # For each diag: diag = 0...(gdim_m+gdim_n-2)
    # Number of tiles in diag d: len_diag = min(d+1, gdim_m, gdim_n, gdim_m+gdim_n-1-d)
    # Enumerate all tiles in (diag, idx_in_diag) order
    # To do so, compute for each pid the diag and index in diag
    diag = 0
    idx_in_diag = 0
    acc_tiles = 0
    for d in range(gdim_m + gdim_n - 1):
        len_diag = min(d + 1, gdim_m, gdim_n, gdim_m + gdim_n - 1 - d)
        if pid < acc_tiles + len_diag:
            diag = d
            idx_in_diag = pid - acc_tiles
            break
        acc_tiles += len_diag
    # For diag d, idx_in_diag from 0 to len_diag-1
    m = idx_in_diag
    n = diag - m
    if n < 0 or n >= gdim_n or m < 0 or m >= gdim_m:
        return  # Out of range
    row_off = m * BM
    col_off = n * BN
    rows = row_off + tl.arange(0, BM)
    cols = col_off + tl.arange(0, BN)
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
    M, K = A.shape
    K_, N = B.shape
    assert K == K_ and M == 2048 and N == 4096
    Y = A.new_empty((M, N))
    BM = 32
    BN = 32
    BK = 32
    gdim_m = M // BM
    gdim_n = N // BN
    # number of diagonals = (gdim_m + gdim_n - 1)
    num_tiles = gdim_m * gdim_n
    matmul_tensor_diagonal[(num_tiles,)](A, B, Y, M, N, K, BM, BN, BK, num_warps=4, num_stages=1)
    return Y
