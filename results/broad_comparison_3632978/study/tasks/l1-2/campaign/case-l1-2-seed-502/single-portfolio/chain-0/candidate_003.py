import triton
import triton.language as tl

@triton.jit
def matmul_tensor_fusedk(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                         BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, FUSED_K: tl.constexpr):
    # Row/col tile indices
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    fused_bk = BK * FUSED_K
    kk_fused = tl.arange(0, fused_bk)
    # Loop over large K, FUSED_K BK-tiles per iteration
    for start in range(0, triton.cdiv(K, fused_bk)):
        k_base = start * fused_bk
        # For each BK in the fused chunk
        for fk in range(0, FUSED_K):
            k_off = k_base + fk * BK
            kk = k_off + tl.arange(0, BK)
            k_mask = kk < K
            # Load A [BM, BK]
            a = tl.load(A + rows[:, None] * K + kk[None, :], (rows[:, None] < M) & k_mask[None, :], other=0)
            # Load B [BK, BN]
            b = tl.load(B + kk[:, None] * N + cols[None, :], k_mask[:, None] & (cols[None, :] < N), other=0)
            acc = tl.dot(a, b, acc, input_precision='ieee')
    # Store results
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, (rows[:, None] < M) & (cols[None, :] < N))

import torch
def kernel_function(A, B):
    M, K = A.shape
    K_, N = B.shape
    assert K == K_, f"A.shape {A.shape}, B.shape {B.shape} inconsistent"
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 32
    BN = 32
    BK = 32
    FUSED_K = 4  # Tune for register limits; 4 gives 128 K per outer loop
    grid_m = (M + BM - 1) // BM
    grid_n = (N + BN - 1) // BN
    matmul_tensor_fusedk[(grid_m, grid_n)](A, B, Y, M, N, K, BM, BN, BK, FUSED_K, num_warps=4, num_stages=1)
    return Y
