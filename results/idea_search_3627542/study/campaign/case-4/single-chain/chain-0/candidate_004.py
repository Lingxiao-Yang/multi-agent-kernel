import triton
import triton.language as tl
import torch

@triton.jit
def _matvec_splitk_kernel(
    a_ptr, b_ptr, partial_c_ptr, M, K,
    stride_am, stride_ak, stride_bk, stride_bn,
    BLOCK_M: tl.constexpr, BLOCK_K: tl.constexpr, NUM_M_BLOCKS: tl.constexpr, NUM_K_BLOCKS: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_k = tl.program_id(1)

    offs_m = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    m_mask = offs_m < M
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    k_mask = offs_k < K

    # A tile: [BLOCK_M, BLOCK_K]
    a_ptrs = a_ptr + (offs_m[:, None] * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + (offs_k * stride_bk + 0 * stride_bn)

    a_tile = tl.load(a_ptrs, mask=(m_mask[:, None] & k_mask[None, :]), other=0).to(tl.float32)
    b_tile = tl.load(b_ptrs, mask=k_mask, other=0).to(tl.float32)

    acc = tl.sum(a_tile * b_tile[None, :], axis=1)  # (BLOCK_M,) float32

    # Write to partial_c_ptr: shape [num_m_blocks, num_k_blocks, BLOCK_M] flattened
    base_offset = (pid_m * NUM_K_BLOCKS + pid_k) * BLOCK_M + tl.arange(0, BLOCK_M)
    tl.store(partial_c_ptr + base_offset, acc, mask=m_mask)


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

    # Tiling parameters
    BLOCK_M = 16
    BLOCK_K = 4096

    num_m_blocks = (M + BLOCK_M - 1) // BLOCK_M
    num_k_blocks = (K + BLOCK_K - 1) // BLOCK_K

    # Temporary tensor for partial results, float32 for accumulation
    # Shape: [num_m_blocks * num_k_blocks * BLOCK_M], flat storage
    partial_c = torch.empty((num_m_blocks * num_k_blocks * BLOCK_M), device=A.device, dtype=torch.float32)

    grid = (num_m_blocks, num_k_blocks)

    _matvec_splitk_kernel[grid](
        A, Bv, partial_c,
        M, K,
        stride_am, stride_ak,
        stride_bk, stride_bn,
        BLOCK_M=BLOCK_M, BLOCK_K=BLOCK_K, NUM_M_BLOCKS=num_m_blocks, NUM_K_BLOCKS=num_k_blocks,
        num_warps=4, num_stages=2
    )

    # Reduce over K-blocks for each row
    # Reshape to [num_m_blocks, num_k_blocks, BLOCK_M]
    partial_c_view = partial_c.reshape(num_m_blocks, num_k_blocks, BLOCK_M)  # [MB, KB, BM]
    # Permute to [MB, BM, KB] so we can flatten (MB, BM) -> M, then sum over KB
    partial_c_view = partial_c_view.permute(0, 2, 1)  # [MB, BM, KB]
    partial_c_view = partial_c_view.reshape(M, num_k_blocks)  # [M, KB]
    # Sum across K-blocks axis (dim=1)
    sums = partial_c_view.sum(dim=1)  # [M]
    C[:, 0].copy_(sums.to(torch.bfloat16))
    return C
