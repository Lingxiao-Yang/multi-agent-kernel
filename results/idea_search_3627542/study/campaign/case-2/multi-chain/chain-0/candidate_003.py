import triton
import triton.language as tl

@triton.jit
def matmul_tensor_async(
    A, B, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0, tl.float32)
    num_k_tiles = (K + BK - 1) // BK

    # Declare double buffers for shared memory, shapes must be compile-time constant
    a_tiles = [tl.shared_memory((BM, BK), dtype=tl.float32), tl.shared_memory((BM, BK), dtype=tl.float32)]
    b_tiles = [tl.shared_memory((BK, BN), dtype=tl.float32), tl.shared_memory((BK, BN), dtype=tl.float32)]

    for ki in range(num_k_tiles + 1):
        k_off = ki * BK
        # Masks for boundaries
        a_mask = (offs_m[:, None] < M) & ((k_off + tl.arange(0, BK))[None, :] < K)
        b_mask = ((k_off + tl.arange(0, BK))[:, None] < K) & (offs_n[None, :] < N)
        if ki < num_k_tiles:
            # Asynchronously copy A and B tiles to shared memory
            tl.async_copy(
                a_tiles[ki % 2],
                A + offs_m[:, None] * K + (k_off + tl.arange(0, BK))[None, :],
                mask=a_mask, other=0.0
            )
            tl.async_copy(
                b_tiles[ki % 2],
                B + (k_off + tl.arange(0, BK))[:, None] * N + offs_n[None, :],
                mask=b_mask, other=0.0
            )
        if ki > 0:
            tl.commit()
            a_tile = a_tiles[(ki - 1) % 2]
            b_tile = b_tiles[(ki - 1) % 2]
            acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    mask_out = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask_out)

import torch
def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2
    BM = 64
    BN = 64
    BK = 64
    grid_m = (M + BM - 1) // BM
    grid_n = (N + BN - 1) // BN
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    matmul_tensor_async[(grid_m, grid_n)](
        A, B, Y, M, N, K, BM, BN, BK,
        num_warps=8, num_stages=2
    )
    return Y
