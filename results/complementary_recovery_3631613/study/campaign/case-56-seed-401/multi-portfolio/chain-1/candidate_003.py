import torch
import triton
import triton.language as tl

SPLIT_K = 8  # Can tune. 128*32768*32768*8*4B = ~1.3GB workspace (A100 OK)

@triton.jit
def splitk_gemm(
    X,         # (M,K)
    W,         # (N,K)
    OUT,       # (M,N,SPLIT_K), float32
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    SPLIT_K_: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    pid_sk = tl.program_id(2)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    k_per_split = (K + SPLIT_K_ - 1) // SPLIT_K_
    k_start = pid_sk * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)
    acc = tl.zeros((BM, BN), dtype=tl.float32)
    for k_off in range(k_start, k_end, BK):
        offs_k = k_off + tl.arange(0, BK)
        mask_k = offs_k < k_end
        x = tl.load(X + offs_m[:, None] * K + offs_k[None, :], (offs_m[:, None] < M) & mask_k[None, :], other=0.0)
        w = tl.load(W + offs_n[None, :] * K + offs_k[:, None], (offs_n[None, :] < N) & mask_k[:, None], other=0.0)
        acc += tl.dot(x, w, input_precision='ieee')
    # Write partial result: vectorized store, valid indices only
    mask_m = offs_m[:, None] < M
    mask_n = offs_n[None, :] < N
    mask = mask_m & mask_n
    offs = (offs_m[:, None] * N + offs_n[None, :]) * SPLIT_K_ + pid_sk
    tl.store(OUT + offs, acc, mask=mask)

@triton.jit
def merge_bias_sigmoid_sum(
    PARTIALS,   # (M,N,SPLIT_K)
    Bias,       # (N,)
    OUT,        # (M,1)
    M: tl.constexpr,
    N: tl.constexpr,
    SPLIT_K_: tl.constexpr,
    BN: tl.constexpr
):
    pid_m = tl.program_id(0)
    offs_n = tl.arange(0, BN)
    acc = tl.zeros((BN,), dtype=tl.float32)
    # For each N tile, load split_k partials and sum
    for n_start in range(0, N, BN):
        n_idx = n_start + offs_n
        mask_n = n_idx < N
        total = tl.zeros((BN,), dtype=tl.float32)
        for sk in range(0, SPLIT_K_):
            offs = (pid_m * N + n_idx) * SPLIT_K_ + sk
            partial = tl.load(PARTIALS + offs, mask=mask_n, other=0.0)
            total += partial
        bias = tl.load(Bias + n_idx, mask=mask_n, other=0.0)
        val = total + bias
        val = 1.0 / (1.0 + tl.exp(-val))
        acc += tl.where(mask_n, val, 0.0)
    # After summing over all N, reduce acc to scalar and store
    row_sum = tl.sum(acc, axis=0)
    tl.store(OUT + pid_m, row_sum)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    split_k = SPLIT_K
    # Allocate workspace: (M, N, split_k)
    parts = torch.empty((m, n, split_k), dtype=torch.float32, device=x.device)
    y = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    BM, BN, BK = 8, 32, 32
    grid0 = (triton.cdiv(m, BM), triton.cdiv(n, BN), split_k)
    splitk_gemm[grid0](
        x, weight, parts, m, n, k, split_k, BM, BN, BK, num_warps=4, num_stages=2
    )
    # Merge and epilogue: (M, N, split_k) -> (M,1)
    BN2 = 128
    grid1 = (m,)
    merge_bias_sigmoid_sum[grid1](
        parts, bias, y, m, n, split_k, BN2, num_warps=8, num_stages=1
    )
    return y
