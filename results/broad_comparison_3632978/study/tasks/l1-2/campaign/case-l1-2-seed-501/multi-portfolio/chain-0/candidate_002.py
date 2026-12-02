import triton
import triton.language as tl
import torch

@triton.jit
def matmul_tensor_kblock(A, B, Y,
                        M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                        BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, KBLOCK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for k_outer in range(0, K, KBLOCK * BK):
        # Compute how many valid k_inner blocks are left for this k_outer
        k_remain = K - k_outer
        max_kblock = tl.minimum(KBLOCK, triton.cdiv(k_remain, BK))
        acc_block = tl.full((BM, BN), 0.0, tl.float32)
        for k_inner in range(0, KBLOCK):
            # Only enter if within valid kblock limit
            if k_inner >= max_kblock:
                continue
            k_base = k_outer + k_inner * BK
            ks = k_base + tl.arange(0, BK)
            # All loads are masked for ks < K
            a = tl.load(A + offs_m[:, None] * K + ks[None, :],
                        (offs_m[:, None] < M) & (ks[None, :] < K), other=0.0)
            b = tl.load(B + ks[:, None] * N + offs_n[None, :],
                        (ks[:, None] < K) & (offs_n[None, :] < N), other=0.0)
            acc_block = tl.dot(a, b, acc_block, input_precision='ieee')
        acc = acc + acc_block
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask)

def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert K == K2 and N == 4096 and M == 2048
    BM = 32
    BN = 32
    BK = 32
    KBLOCK = 2
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    Y = torch.empty((M, N), dtype=A.dtype, device=A.device)
    matmul_tensor_kblock[grid](A, B, Y, M, N, K, BM, BN, BK, KBLOCK, num_warps=4, num_stages=1)
    return Y
