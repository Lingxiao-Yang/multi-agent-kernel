import triton
import triton.language as tl

@triton.jit
def matmul_tensor(
    A, B, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BK_FUSE: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    num_k_outer = tl.cdiv(K, BK * BK_FUSE)
    for k_outer in range(0, num_k_outer):
        for k_inner in range(0, BK_FUSE):
            k_start = (k_outer * BK_FUSE + k_inner) * BK
            offs_k = k_start + tl.arange(0, BK)
            a = tl.load(
                A + offs_m[:, None] * K + offs_k[None, :],
                (offs_m[:, None] < M) & (offs_k[None, :] < K),
                other=0.0
            )
            b = tl.load(
                B + offs_k[:, None] * N + offs_n[None, :],
                (offs_k[:, None] < K) & (offs_n[None, :] < N),
                other=0.0
            )
            acc = tl.dot(a, b, acc, input_precision='ieee')
    tl.store(
        Y + offs_m[:, None] * N + offs_n[None, :], acc,
        (offs_m[:, None] < M) & (offs_n[None, :] < N)
    )

import torch

def kernel_function(A, B):
    # Shapes
    M, K = A.shape
    K_, N = B.shape
    assert K == K_ and N == 4096 and M == 2048
    Y = torch.empty((M, N), device=A.device, dtype=A.dtype)
    BM = 32
    BN = 32
    BK = 32
    BK_FUSE = 4
    SWIZZLE = 4  # Empirically tunable (try 4 or 8; 4 is safe default)
    n_blocks_m = (M + BM - 1) // BM
    n_blocks_n = (N + BN - 1) // BN

    def grid(meta):
        return (n_blocks_m, n_blocks_n)

    @triton.jit
    def matmul_tensor_swizzled(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                              BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, BK_FUSE: tl.constexpr, SWIZZLE: tl.constexpr):
        pid_m = tl.program_id(0)
        pid_n_linear = tl.program_id(1)
        n_blocks_n = tl.cdiv(N, BN)
        # Swizzling: stagger N blocks by M
        pid_n = (pid_n_linear + pid_m * SWIZZLE) % n_blocks_n
        offs_m = pid_m * BM + tl.arange(0, BM)
        offs_n = pid_n * BN + tl.arange(0, BN)
        acc = tl.full((BM, BN), 0.0, tl.float32)
        num_k_outer = tl.cdiv(K, BK * BK_FUSE)
        for k_outer in range(0, num_k_outer):
            for k_inner in range(0, BK_FUSE):
                k_start = (k_outer * BK_FUSE + k_inner) * BK
                offs_k = k_start + tl.arange(0, BK)
                a = tl.load(
                    A + offs_m[:, None] * K + offs_k[None, :],
                    (offs_m[:, None] < M) & (offs_k[None, :] < K),
                    other=0.0
                )
                b = tl.load(
                    B + offs_k[:, None] * N + offs_n[None, :],
                    (offs_k[:, None] < K) & (offs_n[None, :] < N),
                    other=0.0
                )
                acc = tl.dot(a, b, acc, input_precision='ieee')
        tl.store(
            Y + offs_m[:, None] * N + offs_n[None, :], acc,
            (offs_m[:, None] < M) & (offs_n[None, :] < N)
        )

    matmul_tensor_swizzled[(n_blocks_m, n_blocks_n)](
        A, B, Y, M, N, K, BM, BN, BK, BK_FUSE, SWIZZLE,
        num_warps=4, num_stages=1
    )
    return Y
