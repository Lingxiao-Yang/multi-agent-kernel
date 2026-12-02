import triton
import triton.language as tl
import torch

@triton.jit
def matmul_tensor_bn64(A, B, Y,
                       M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                       BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)

    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for k in range(0, K, BK):
        ks = k + tl.arange(0, BK)
        a = tl.load(A + offs_m[:, None] * K + ks[None, :],
                    (offs_m[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(B + ks[:, None] * N + offs_n[None, :],
                    (ks[:, None] < K) & (offs_n[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    mask = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask)

def kernel_function(A, B):
    M, K = A.shape
    K2, N = B.shape
    assert (M, K) == (2048, 8192) and (K2, N) == (8192, 4096)
    BM = 32
    BN = 64  # Double tile size in N
    BK = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    Y = torch.empty((M, N), dtype=A.dtype, device=A.device)
    matmul_tensor_bn64[grid](A, B, Y, M, N, K, BM, BN, BK, num_warps=4, num_stages=1)
    return Y
