"""
GEMM + sigmoid with tile-local row partials, split-K atomic row reduction (multiple programs per row).
"""
import torch
import triton
import triton.language as tl

# Stage 1: Each tile computes GEMM+sigmoid over (BM, BN), accumulates row sums for its tile in fp32.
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
    out_ptr = partial_sums + pid_tile * M + offs_m
    mask = offs_m < M
    tl.store(out_ptr, row_sums, mask)

# Stage 2: Split-K row reduction with atomics. Each row is reduced by split_factor programs.
@triton.jit
def reduce_partial_sums_splitk(
    partial_sums, Y, num_tiles: tl.constexpr, M: tl.constexpr, split_factor: tl.constexpr, BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    row = pid // split_factor
    split_idx = pid % split_factor
    if row >= M:
        return
    # Each program reduces a slice of the partial_sums for its row
    tiles_per_split = (num_tiles + split_factor - 1) // split_factor
    t_start = split_idx * tiles_per_split
    t_end = min(num_tiles, (split_idx + 1) * tiles_per_split)
    acc = tl.zeros((BLOCK,), tl.float32)
    for t in range(t_start, t_end, BLOCK):
        offs_tile = tl.arange(0, BLOCK)
        tile_idx = t + offs_tile
        mask = tile_idx < t_end
        vals = tl.load(partial_sums + tile_idx * M + row, mask, other=0.0)
        acc += tl.where(mask, vals, 0.0)
    local_sum = tl.sum(acc, axis=0)
    # Atomically add to output
    tl.atomic_add(Y + row, local_sum)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    BM, BN, BK = 32, 64, 32
    grid_m = triton.cdiv(m, BM)
    grid_n = triton.cdiv(n, BN)
    num_tiles = grid_m * grid_n
    partial_sums = torch.empty((num_tiles, m), dtype=torch.float32, device=x.device)
    y = torch.zeros((m, 1), dtype=torch.float32, device=x.device)
    gemm_sigmoid_partial_row_sum[(grid_m, grid_n)](
        x, weight, bias, partial_sums,
        m, n, k, BM, BN, BK,
        num_warps=4
    )
    # Split factor for row reduction - tuneable.
    split_factor = 8
    BLOCK = 128  # for reduction loop (should divide tiles_per_split)
    num_programs = m * split_factor
    reduce_partial_sums_splitk[(num_programs,)](
        partial_sums, y, num_tiles, m, split_factor, BLOCK,
        num_warps=8
    )
    return y
