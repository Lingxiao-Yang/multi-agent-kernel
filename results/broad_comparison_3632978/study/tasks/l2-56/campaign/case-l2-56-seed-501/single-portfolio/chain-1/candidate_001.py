"""
Optimized GEMM-sigmoid-row-sum: tile-local partial row sums (no atomics), small workspace, final reduction.
"""
import torch
import triton
import triton.language as tl

# Stage 1: Each tile computes GEMM+sigmoid over (BM, BN), accumulates row sums for its tile in fp32.
# After all K tiles, each program writes its partial row sums to a workspace.
@triton.jit
def gemm_sigmoid_partial_row_sum(
    X, W, Bias, partial_sums,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr
):
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    offs_m = pid_m * BM + tl.arange(0, BM)
    offs_n = pid_n * BN + tl.arange(0, BN)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for k_tile in range(0, K, BK):
        offs_k = k_tile + tl.arange(0, BK)
        x = tl.load(
            X + offs_m[:, None] * K + offs_k[None, :],
            (offs_m[:, None] < M) & (offs_k[None, :] < K),
            other=0.0
        )
        w = tl.load(
            W + offs_n[None, :] * K + offs_k[:, None],
            (offs_n[None, :] < N) & (offs_k[:, None] < K),
            other=0.0
        )
        acc += tl.dot(x, w, input_precision='ieee')
    bias = tl.load(Bias + offs_n, offs_n < N, other=0.0)
    acc = acc + bias[None, :]
    acc = 1.0 / (1.0 + tl.exp(-acc))  # sigmoid
    acc = tl.where(
        (offs_m[:, None] < M) & (offs_n[None, :] < N),
        acc,
        0.0
    )
    row_sums = tl.sum(acc, axis=1)  # (BM,)
    pid_tile = pid_n + (N // BN) * pid_m  # flatten grid
    # partial_sums shape: (num_tiles, M), each program writes BM rows at offset pid_tile
    out_ptr = partial_sums + pid_tile * M + offs_m
    mask = offs_m < M
    tl.store(out_ptr, row_sums, mask)

# Stage 2: Final row reduction over all partials
@triton.jit
def reduce_partial_sums(partial_sums, Y, num_tiles: tl.constexpr, M: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    offs_tile = tl.arange(0, BLOCK)
    acc = tl.zeros((BLOCK,), tl.float32)
    for t in range(0, num_tiles, BLOCK):
        mask = offs_tile + t < num_tiles
        partial = tl.load(partial_sums + (offs_tile + t) * M + row, mask, other=0.0)
        acc += tl.where(mask, partial, 0.0)
    total = tl.sum(acc, axis=0)
    tl.store(Y + row, total)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    BM, BN, BK = 32, 64, 32
    grid_m = triton.cdiv(m, BM)
    grid_n = triton.cdiv(n, BN)
    num_tiles = grid_m * grid_n
    partial_sums = torch.empty((num_tiles, m), dtype=torch.float32, device=x.device)
    y = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    gemm_sigmoid_partial_row_sum[(grid_m, grid_n)](
        x, weight, bias, partial_sums,
        m, n, k, BM, BN, BK,
        num_warps=4
    )
    BLOCK = 128  # power-of-two for reduction; num_tiles is large, so this is fine
    reduce_partial_sums[(m,)](
        partial_sums, y, num_tiles, m, BLOCK,
        num_warps=8
    )
    return y
