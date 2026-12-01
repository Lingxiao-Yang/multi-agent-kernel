import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        k_idxs = k0 + tl.arange(0, BK)
        a = tl.load(A + offs_m[:, None] * K + k_idxs[None, :],
                    (offs_m[:, None] < M) & (k_idxs[None, :] < K), other=0)
        b = tl.load(B + k_idxs[:, None] * N + offs_n[None, :],
                    (k_idxs[:, None] < K) & (offs_n[None, :] < N), other=0)
        acc = tl.dot(a, b, acc)
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask)

import torch
def kernel_function(A, B):
    # Ensure input dtypes are float32, convert to float16 for kernel
    assert A.dtype == torch.float32 and B.dtype == torch.float32
    M, K = A.shape
    K2, N = B.shape
    assert K == K2 and M == 2048 and N == 4096
    # Convert to float16 for kernel (reduces memory traffic)
    A_half = A.to(torch.float16)
    B_half = B.to(torch.float16)
    # Allocate output as float32 per spec
    Y = torch.empty((M, N), dtype=torch.float32, device=A.device)
    BM = 64  # must be power of two and constexpr
    BN = 64
    BK = 64
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    matmul_tensor[grid](A_half, B_half, Y, M, N, K, BM, BN, BK, num_warps=8, num_stages=2)
    return Y
