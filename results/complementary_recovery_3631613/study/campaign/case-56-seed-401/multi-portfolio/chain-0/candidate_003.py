"""
GEMM with fused bias/sigmoid epilogue, followed by a parallel row reduction with a blockwise pattern for high occupancy.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def gemm_epilogue(X, W, Bias, T, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                  BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    rows = tl.program_id(0) * BM + tl.arange(0, BM)
    cols = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0, tl.float32)
    for start in range(triton.cdiv(K, BK)):
        k = start * BK + kk
        x = tl.load(X + rows[:, None] * K + k[None, :], (rows[:, None] < M) & (k[None, :] < K), other=0)
        w = tl.load(W + cols[None, :] * K + k[:, None], (cols[None, :] < N) & (k[:, None] < K), other=0)
        acc = tl.dot(x, w, acc, input_precision='ieee')
    bias = tl.load(Bias + cols, cols < N, other=0)
    value = 1 / (1 + tl.exp(-(acc + bias[None, :])))
    tl.store(T + rows[:, None] * N + cols[None, :], value, (rows[:, None] < M) & (cols[None, :] < N))

@triton.jit
def reduce_row_blockwise(T, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    # Each (row, thread) reduces a chunk of the row cooperatively
    row = tl.program_id(0)
    tid = tl.program_id(1)
    # Each thread handles a strided subset of the row
    partial_sum = tl.zeros((), dtype=tl.float32)
    for col in range(tid, N, BLOCK):
        partial_sum += tl.load(T + row * N + col)
    # Blockwise reduction in shared memory
    # Step 1: write to shared memory (no explicit shared memory in Triton, use local registers and tl.grouped_reduce)
    # All threads in (row, BLOCK) group cooperate
    # Use tl.grouped_reduce with 'sum' across the BLOCK threads
    total = tl.grouped_reduce(partial_sum, tl.sum, group_size=BLOCK)
    if tid == 0:
        tl.store(Y + row, total)


def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    temp = torch.empty((m, n), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    BM, BN, BK = 32, 64, 32
    gemm_epilogue[(triton.cdiv(m, BM), triton.cdiv(n, BN))](
        x, weight, bias, temp, m, n, k, BM, BN, BK, num_warps=4)
    BLOCK = 128  # Must be a power of two and marked tl.constexpr
    reduce_row_blockwise[(m, BLOCK)](temp, y, n, BLOCK, num_warps=8)
    return y
