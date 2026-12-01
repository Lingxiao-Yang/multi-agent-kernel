import triton
import triton.language as tl

@triton.jit
def matmul_tensor_tc(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                     BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Block indices
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    # Accumulator in float32 for better accuracy
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    # Loop over K dimension in blocks
    for k in range(0, K, BK):
        offs_k = k + tl.arange(0, BK)
        # Load A and B as float16 for TC
        a = tl.load(A + offs_m[:, None] * K + offs_k[None, :],
                    mask=(offs_m[:, None] < M) & (offs_k[None, :] < K), other=0).to(tl.float16)
        b = tl.load(B + offs_k[:, None] * N + offs_n[None, :],
                    mask=(offs_k[:, None] < K) & (offs_n[None, :] < N), other=0).to(tl.float16)
        # Tensor-core matmul and accumulate in float32
        acc += tl.dot(a, b, allow_tf32=True)
    # Write back as float32
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc,
             mask=(offs_m[:, None] < M) & (offs_n[None, :] < N))

import torch
def kernel_function(A, B):
    # Ensure input is float32, convert to float16 for kernel
    A_fp16 = A.to(torch.float16)
    B_fp16 = B.to(torch.float16)
    Y = torch.empty((2048, 4096), device=A.device, dtype=torch.float32)
    matmul_tensor_tc[(64, 128)](
        A_fp16, B_fp16, Y, 2048, 4096, 8192, 32, 32, 32,
        num_warps=4, num_stages=2
    )
    return Y
