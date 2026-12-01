import triton
import triton.language as tl

@triton.jit
def matmul_tensor(A_ptr, B_ptr, Y_ptr, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.zeros((BM, BN), tl.float32)
    for k0 in range(0, K, BK):
        k_idxs = k0 + tl.arange(0, BK)
        a = tl.load(A_ptr + offs_m[:, None] * K + k_idxs[None, :],
                    (offs_m[:, None] < M) & (k_idxs[None, :] < K), other=0).to(tl.float16)
        b = tl.load(B_ptr + k_idxs[:, None] * N + offs_n[None, :],
                    (k_idxs[:, None] < K) & (offs_n[None, :] < N), other=0).to(tl.float16)
        acc += tl.dot(a, b)
    tl.store(Y_ptr + offs_m[:, None] * N + offs_n[None, :], acc,
             (offs_m[:, None] < M) & (offs_n[None, :] < N))

import torch
def kernel_function(A, B):
    # Inputs are float32. Convert to float16 for kernel; return float32 per spec.
    A_half = A.to(torch.float16)
    B_half = B.to(torch.float16)
    M, K = A.shape
    K_, N = B.shape
    assert K == K_ and M == 2048 and N == 4096
    Y = torch.empty((M, N), dtype=torch.float32, device=A.device)
    # Use larger tiles to increase arithmetic intensity and shared memory reuse
    BM = 64
    BN = 64
    BK = 64
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    matmul_tensor[grid](A_half, B_half, Y, M, N, K, BM, BN, BK, num_warps=8, num_stages=2)
    return Y
