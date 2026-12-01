import triton
import triton.language as tl

@triton.jit
def matmul_tensor(
    A, B, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), dtype=tl.float32)

    # Double buffering: two shared tiles/buffers for A and B
    # We manually prefetch the next tile while computing the current one.
    # Shared memory is emulated via on-chip arrays in Triton.
    a_tile = tl.zeros((BM, BK), dtype=tl.float32)
    b_tile = tl.zeros((BK, BN), dtype=tl.float32)
    a_tile_next = tl.zeros((BM, BK), dtype=tl.float32)
    b_tile_next = tl.zeros((BK, BN), dtype=tl.float32)

    num_k_tiles = (K + BK - 1) // BK
    for k_tile in range(num_k_tiles):
        k_offs = k_tile * BK + tl.arange(0, BK)
        k_offs_next = (k_tile + 1) * BK + tl.arange(0, BK)
        mask_a = (offs_m[:, None] < M) & (k_offs[None, :] < K)
        mask_b = (k_offs[:, None] < K) & (offs_n[None, :] < N)
        if k_tile == 0:
            # First iteration: load only current tile
            a_tile = tl.load(A + offs_m[:, None] * K + k_offs[None, :], mask=mask_a, other=0)
            b_tile = tl.load(B + k_offs[:, None] * N + offs_n[None, :], mask=mask_b, other=0)
        else:
            # Use next loaded tile from previous iteration
            a_tile = a_tile_next
            b_tile = b_tile_next
        # Prefetch next tile if not the last
        if k_tile + 1 < num_k_tiles:
            mask_a_next = (offs_m[:, None] < M) & (k_offs_next[None, :] < K)
            mask_b_next = (k_offs_next[:, None] < K) & (offs_n[None, :] < N)
            a_tile_next = tl.load(A + offs_m[:, None] * K + k_offs_next[None, :], mask=mask_a_next, other=0)
            b_tile_next = tl.load(B + k_offs_next[:, None] * N + offs_n[None, :], mask=mask_b_next, other=0)
        # Compute
        acc = tl.dot(a_tile, b_tile, acc, input_precision='ieee')
    # Write result
    mask_out = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask=mask_out)

import torch
def kernel_function(A, B):
    # Increase tile sizes to improve memory reuse, but keep within shared memory and register constraints
    # Try BM=64, BN=64, BK=64 (each tile = 64x64x4B*2 = 32KB shared if both A,B double-buffered)
    BM = 64
    BN = 64
    BK = 64
    M, K = A.shape
    K2, N = B.shape
    assert K2 == K
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    matmul_tensor[grid](A, B, Y, M, N, K, BM, BN, BK, num_warps=8, num_stages=2)
    return Y
