import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    # Use larger BK for higher K reuse
    for start in range(0, K, BK):
        k_off = start + tl.arange(0, BK)
        k_mask = k_off < K
        # Load A tile: shape [BM, BK]
        a = tl.load(
            A + rows[:, None] * K + k_off[None, :],
            (rows[:, None] < M) & k_mask[None, :], other=0
        )
        # Load B tile: shape [BK, BN]
        b = tl.load(
            B + k_off[:, None] * N + cols[None, :],
            k_mask[:, None] & (cols[None, :] < N), other=0
        )
        acc = tl.dot(a, b, acc, input_precision='ieee')
    # Store result, mask at boundaries
    tl.store(
        Y + rows[:, None] * N + cols[None, :],
        acc,
        (rows[:, None] < M) & (cols[None, :] < N)
    )

import torch
def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    # Use larger BK for increased reuse. BM, BN kept at 32 for occupancy; BK at 128.
    BM = 32
    BN = 32
    BK = 128
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    matmul_tensor[grid](A, B, Y, M, N, K, BM, BN, BK, num_warps=4, num_stages=1)
    return Y
