"""
GEMM with fused bias/sigmoid epilogue, followed by a highly parallel explicit tree-based row reduction.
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
def reduce_row_tree(T, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    tid = tl.program_id(1)
    # Each thread accumulates its partial sum (strided over the row)
    partial_sum = tl.zeros((), dtype=tl.float32)
    for col in range(tid, N, BLOCK):
        partial_sum += tl.load(T + row * N + col, mask=col < N, other=0)
    # Allocate shared memory for reduction
    smem = tl.shared_memory(tl.float32, BLOCK)
    tl.store(smem + tid, partial_sum)
    # Synchronize before reduction
    tl.barrier()
    # Tree reduction in shared memory
    stride = BLOCK // 2
    while stride > 0:
        if tid < stride:
            other = tl.load(smem + tid + stride)
            self = tl.load(smem + tid)
            tl.store(smem + tid, self + other)
        tl.barrier()
        stride = stride // 2
    if tid == 0:
        total = tl.load(smem)
        tl.store(Y + row, total)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    temp = torch.empty((m, n), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    BM, BN, BK = 32, 64, 32
    gemm_epilogue[(triton.cdiv(m, BM), triton.cdiv(n, BN))](
        x, weight, bias, temp, m, n, k, BM, BN, BK, num_warps=4)
    BLOCK = 128  # power of two, constexpr
    reduce_row_tree[(m, BLOCK)](temp, y, n, BLOCK, num_warps=8, num_stages=1)
    return y
