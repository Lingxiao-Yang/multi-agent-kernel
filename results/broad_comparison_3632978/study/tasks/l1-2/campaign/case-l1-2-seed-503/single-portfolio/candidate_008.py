import triton
import triton.language as tl

@triton.jit
def matmul_tensor_nmajor_fused4(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                               BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BN_FUSE: tl.constexpr):
    # 2D tile: each program computes (BM, BN_FUSE * BN) output
    pid_m = tl.program_id(1)
    pid_n_fused = tl.program_id(0)
    rows = pid_m * BM + tl.arange(0, BM)
    cols_fused = pid_n_fused * (BN_FUSE * BN) + tl.arange(0, BN_FUSE * BN)
    acc = tl.zeros((BM, BN_FUSE * BN), dtype=tl.float32)
    for k_off in range(0, K, BK):
        k_idx = k_off + tl.arange(0, BK)
        # Load A panel: (BM, BK)
        a = tl.load(
            A + rows[:, None] * K + k_idx[None, :],
            (rows[:, None] < M) & (k_idx[None, :] < K),
            other=0.0
        )
        # Load B panel: (BK, BN_FUSE*BN)
        b = tl.load(
            B + k_idx[:, None] * N + cols_fused[None, :],
            (k_idx[:, None] < K) & (cols_fused[None, :] < N),
            other=0.0
        )
        acc = tl.dot(a, b, acc, input_precision='ieee')
    # Store output with masking
    tl.store(
        Y + rows[:, None] * N + cols_fused[None, :],
        acc,
        (rows[:, None] < M) & (cols_fused[None, :] < N)
    )

import torch
def kernel_function(A, B):
    # Problem sizes
    M, K = A.shape
    K2, N = B.shape
    assert K == K2 and M == 2048 and N == 4096 and K == 8192
    # Tuned tile/block sizes
    BM = 32
    BN = 32
    BK = 32
    BN_FUSE = 4  # Each program computes 4x BN columns (stride N)
    # Grid: n-major order, N varies fastest; shape = (grid_N_fused, grid_M)
    grid_N_fused = (N + BN * BN_FUSE - 1) // (BN * BN_FUSE)
    grid_M = (M + BM - 1) // BM
    Y = A.new_empty((M, N), dtype=torch.float32)
    matmul_tensor_nmajor_fused4[(grid_N_fused, grid_M)](
        A, B, Y, M, N, K, BM, BN, BK, BN_FUSE,
        num_warps=4, num_stages=1
    )
    return Y
