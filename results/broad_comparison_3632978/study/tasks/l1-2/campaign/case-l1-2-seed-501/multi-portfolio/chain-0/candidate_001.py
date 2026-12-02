import triton
import triton.language as tl
import torch

@triton.jit
def matmul_tensor_kblock(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KBLOCK: tl.constexpr):
    """
    Compute Y = A @ B using register blocking (K-slicing).
    Each program instance computes a (BM, BN) tile of Y, accumulating over K in KBLOCK-sized chunks.
    """
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    # Compute row/col offsets for this program
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)

    # Accumulator
    acc = tl.full((BM, BN), 0.0, tl.float32)

    # K-blocked loop: for each outer block, accumulate over KBLOCK*BK at once
    for k_outer in range(0, K, KBLOCK * BK):
        # For this outer block, accumulate partial sum in a register
        acc_block = tl.full((BM, BN), 0.0, tl.float32)
        for k_inner in range(0, KBLOCK):
            k_base = k_outer + k_inner * BK
            if k_base >= K:
                break
            offs_k = k_base + tl.arange(0, BK)
            # Load tiles from A and B
            a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                        (offs_m[:, None] < M) & (offs_k[None, :] < K), other=0)
            b = tl.load(B + offs_k[:, None] * N + offs_n[None, :],
                        (offs_k[:, None] < K) & (offs_n[None, :] < N), other=0)
            acc_block = tl.dot(a, b, acc_block, input_precision='ieee')
        acc = acc + acc_block
    # Write out
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask)

def kernel_function(A, B):
    # Determine shapes and tiling
    M, K = A.shape
    K2, N = B.shape
    assert K == K2 and N == 4096 and M == 2048
    # Tile sizes: same as incumbent BM=32, BN=32, BK=32
    BM, BN, BK = 32, 32, 32
    # KBLOCK: number of consecutive BKs per program instance (try 2 for increased K reuse)
    KBLOCK = 2
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    Y = torch.empty((M, N), dtype=A.dtype, device=A.device)
    matmul_tensor_kblock[grid](A, B, Y, M, N, K, BM, BN, BK, KBLOCK, num_warps=4, num_stages=1)
    return Y
