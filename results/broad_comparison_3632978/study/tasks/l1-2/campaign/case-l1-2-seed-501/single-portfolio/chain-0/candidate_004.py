import torch
import triton
import triton.language as tl

def _div_up(a, b):
    return (a + b - 1) // b

@triton.jit
def matmul_partial_k(A, B, PARTIALS, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, P: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_p = tl.program_id(2)
    row_off = pid_m * BM
    col_off = pid_n * BN
    rows = row_off + tl.arange(0, BM)
    cols = col_off + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    k_per_part = (K + P - 1) // P
    k_start = pid_p * k_per_part
    k_end = tl.minimum(k_start + k_per_part, K)
    for k0 in range(0, (k_end - k_start + BK - 1) // BK):
        k_tile_start = k_start + k0 * BK
        ks = k_tile_start + tl.arange(0, BK)
        k_mask = (ks < k_end)
        a = tl.load(A + rows[:, None] * K + ks[None, :], (rows[:, None] < M) & k_mask[None, :], other=0.0)
        b = tl.load(B + ks[:, None] * N + cols[None, :], k_mask[:, None] & (cols[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    # Write partial sum to workspace: PARTIALS[pid_m, pid_n, pid_p, :, :]
    M_tiles = _div_up(M, BM)
    N_tiles = _div_up(N, BN)
    base = (pid_m * N_tiles * P + pid_n * P + pid_p) * BM * BN
    out_ptr = base + tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(PARTIALS + out_ptr, acc, mask)

@triton.jit
def reduce_partials(PARTIALS, Y, M: tl.constexpr, N: tl.constexpr,
                   BM: tl.constexpr, BN: tl.constexpr, P: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    M_tiles = _div_up(M, BM)
    N_tiles = _div_up(N, BN)
    row_off = pid_m * BM
    col_off = pid_n * BN
    rows = row_off + tl.arange(0, BM)
    cols = col_off + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for pid_p in range(P):
        base = (pid_m * N_tiles * P + pid_n * P + pid_p) * BM * BN
        in_ptr = base + tl.arange(0, BM)[:, None] * BN + tl.arange(0, BN)[None, :]
        acc += tl.load(PARTIALS + in_ptr, (rows[:, None] < M) & (cols[None, :] < N), other=0.0)
    mask = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    BM = 32
    BN = 32
    BK = 32
    P = 4
    M_tiles = (M + BM - 1) // BM
    N_tiles = (N + BN - 1) // BN
    # Allocate workspace for partials: [M_tiles, N_tiles, P, BM, BN] (flattened)
    partials = torch.empty(M_tiles * N_tiles * P * BM * BN, dtype=A.dtype, device=A.device)
    grid1 = (M_tiles, N_tiles, P)
    matmul_partial_k[grid1](A, B, partials, M, N, K, BM, BN, BK, P, num_warps=4, num_stages=1)
    Y = torch.empty((M, N), dtype=A.dtype, device=A.device)
    grid2 = (M_tiles, N_tiles)
    reduce_partials[grid2](partials, Y, M, N, BM, BN, P, num_warps=4, num_stages=1)
    return Y
