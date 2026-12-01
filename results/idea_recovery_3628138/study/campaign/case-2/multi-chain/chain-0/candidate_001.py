import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    # Reduce tile size to lower register/shared memory and improve occupancy
    rows = pid_m * BM + tl.arange(0, BM)
    cols = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k0 in range(0, K, BK):
        k_idxs = k0 + tl.arange(0, BK)
        # Mask for boundary conditions
        mask_a = (rows[:, None] < M) & (k_idxs[None, :] < K)
        mask_b = (k_idxs[:, None] < K) & (cols[None, :] < N)
        a_tile = tl.load(A + rows[:, None] * K + k_idxs[None, :], mask=mask_a, other=0.0)
        b_tile = tl.load(B + k_idxs[:, None] * N + cols[None, :], mask=mask_b, other=0.0)
        acc += tl.dot(a_tile, b_tile)
    # Write back
    out_mask = (rows[:, None] < M) & (cols[None, :] < N)
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask=out_mask)

import torch
def kernel_function(A, B):
    M, K = A.shape
    Kb, N = B.shape
    assert K == Kb
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    # Reduce tile sizes to 16x32, BK=32 to lower per-block resource use and increase occupancy
    BM, BN, BK = 16, 32, 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    matmul_tensor[grid](A, B, Y, M, N, K, BM, BN, BK, num_warps=8, num_stages=1)
    return Y
