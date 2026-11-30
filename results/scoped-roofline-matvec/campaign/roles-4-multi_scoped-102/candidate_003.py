import triton
import triton.language as tl
import torch

@triton.jit
def _matvec_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    M,
    K,
    stride_am,
    stride_ak,
    stride_bk,
    stride_bn,
    stride_cm,
    stride_cn,
    BLOCK_M: tl.constexpr,
    BLOCK_K: tl.constexpr,
    N_CHUNKS: tl.constexpr
):
    pid_m = tl.program_id(0)
    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_m = tl.max_contiguous(tl.multiple_of(offs_m, BLOCK_M), BLOCK_M)

    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    CHUNK_K = BLOCK_K // N_CHUNKS

    for k0 in tl.range(0, K, BLOCK_K):
        # Accumulate in local variables (avoid device assignment to slices)
        partial_acc_c0 = tl.zeros((BLOCK_M,), dtype=tl.float32)
        partial_acc_c1 = tl.zeros((BLOCK_M,), dtype=tl.float32)
        partial_acc_c2 = tl.zeros((BLOCK_M,), dtype=tl.float32)
        partial_acc_c3 = tl.zeros((BLOCK_M,), dtype=tl.float32)
        for c in range(N_CHUNKS):
            chunk_k0 = k0 + c * CHUNK_K
            offs_k = chunk_k0 + tl.arange(0, CHUNK_K)
            k_mask = offs_k < K
            offs_k = tl.max_contiguous(tl.multiple_of(offs_k, CHUNK_K), CHUNK_K)
            a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
            b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)
            a = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
            b = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)
            row_sum = tl.sum(a * b[None, :], axis=1)
            if c == 0:
                partial_acc_c0 = row_sum
            elif c == 1:
                partial_acc_c1 = row_sum
            elif c == 2:
                partial_acc_c2 = row_sum
            elif c == 3:
                partial_acc_c3 = row_sum
        acc += partial_acc_c0 + partial_acc_c1 + partial_acc_c2 + partial_acc_c3
    out = acc.to(tl.bfloat16)
    c_ptrs = c_ptr + (offs_m * stride_cm + 0 * stride_cn)
    tl.store(c_ptrs, out, mask=m_mask)

def kernel_function(A: torch.Tensor, B: torch.Tensor) -> torch.Tensor:
    # Validate device and dtype
    if not A.is_cuda or not B.is_cuda:
        raise ValueError("A and B must be CUDA tensors.")
    if A.dtype != torch.bfloat16 or B.dtype != torch.bfloat16:
        raise ValueError("A and B must be torch.bfloat16 tensors.")
    if A.ndim != 2:
        raise ValueError("A must be 2D [M, K].")
    M, K = A.shape
    # Accept B as [K] or [K, 1]
    if B.ndim == 1:
        if B.shape[0] != K:
            raise ValueError(f"When B is 1D, expected shape [K]={K}, but got {tuple(B.shape)}")
        Bv = B.view(K, 1)
    elif B.ndim == 2:
        if B.shape[0] != K or B.shape[1] != 1:
            raise ValueError(f"B must be [K, 1], got {tuple(B.shape)} (K must match A.shape[1])")
        Bv = B
    else:
        raise ValueError("B must be 1D [K] or 2D [K, 1].")
    C = torch.empty((M, 1), device=A.device, dtype=A.dtype)
    stride_am, stride_ak = A.stride()
    stride_bk, stride_bn = Bv.stride()
    stride_cm, stride_cn = C.stride()
    BLOCK_M = 64  # Reduced for higher occupancy
    BLOCK_K = 256
    N_CHUNKS = 4
    def grid(meta):
        return (triton.cdiv(M, meta["BLOCK_M"]),)
    _matvec_kernel[grid](
        A,
        Bv,
        C,
        M,
        K,
        stride_am,
        stride_ak,
        stride_bk,
        stride_bn,
        stride_cm,
        stride_cn,
        BLOCK_M=BLOCK_M,
        BLOCK_K=BLOCK_K,
        N_CHUNKS=N_CHUNKS,
        num_warps=4,
        num_stages=2,
    )
    return C
