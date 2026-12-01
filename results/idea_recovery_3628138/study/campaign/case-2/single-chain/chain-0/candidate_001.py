import triton
import triton.language as tl
import torch

@triton.jit
def matmul_tensor_fp16(
    A, B, Y,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    offs_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for ko in range(0, K, BK):
        k_idx = ko + offs_k
        mask_k = k_idx < K
        a_frag = tl.load(
            A + offs_m[:, None] * K + k_idx[None, :],
            (offs_m[:, None] < M) & mask_k[None, :],
            other=0.0
        )
        b_frag = tl.load(
            B + k_idx[:, None] * N + offs_n[None, :],
            mask_k[:, None] & (offs_n[None, :] < N),
            other=0.0
        )
        # Cast to fp16 for tensor core usage
        a_frag_fp16 = a_frag.to(tl.float16)
        b_frag_fp16 = b_frag.to(tl.float16)
        # Accumulate in fp32 for accuracy
        acc += tl.dot(a_frag_fp16, b_frag_fp16, input_precision='fp16')
    # Write output as float32
    mask_out = (offs_m[:, None] < M) & (offs_n[None, :] < N)
    tl.store(Y + offs_m[:, None] * N + offs_n[None, :], acc, mask_out)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    # Input: A [2048, 8192], B [8192, 4096], output Y [2048, 4096], all float32
    M, K = A.shape
    KB, N = B.shape
    assert K == KB and N == 4096 and M == 2048
    # Allocate output (float32)
    Y = torch.empty((M, N), device=A.device, dtype=torch.float32)
    # Triton kernel expects contiguous tensors
    A_contig = A.contiguous()
    B_contig = B.contiguous()
    # Kernel tiling
    BM = 32
    BN = 32
    BK = 32
    grid = (triton.cdiv(M, BM), triton.cdiv(N, BN))
    matmul_tensor_fp16[grid](
        A_contig, B_contig, Y, M, N, K, BM, BN, BK,
        num_warps=4, num_stages=1
    )
    return Y
