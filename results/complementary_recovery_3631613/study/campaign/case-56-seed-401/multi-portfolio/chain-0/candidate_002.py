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
    # Each (row, block) reduces a row cooperatively
    row = tl.program_id(0)
    tid = tl.program_id(1)
    offs = tid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    vals = tl.load(T + row * N + offs, mask, other=0.0)
    acc = tl.sum(vals, axis=0)
    # Shared memory for block reduction
    acc = tl.broadcast_to(acc, (1,))  # Make it shape (1,)
    acc = tl.full((1,), acc, tl.float32)
    acc = tl.sum(acc, axis=0)  # shape ()
    # Use tl.atomic_add for the final output
    if tid == 0:
        tl.store(Y + row, 0.0)  # ensure it's zeroed
    tl.atomic_add(Y + row, acc)

@triton.jit
def reduce_row_warped(T, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    # Each row is reduced by BLOCK threads cooperatively
    row = tl.program_id(0)
    tid = tl.program_id(1)
    offs = tid + tl.arange(0, N, BLOCK)
    mask = offs < N
    acc = tl.zeros((), dtype=tl.float32)
    for off in offs:
        if off < N:
            acc += tl.load(T + row * N + off)
    # Block-wise reduction
    acc = tl.sum(acc, axis=0)
    acc = tl.full((1,), acc, tl.float32)
    # Shared memory reduction
    # Use Triton's group-level reduction
    acc = tl.grouped_reduce(acc, tl.sum, group_size=BLOCK)
    if tid == 0:
        tl.store(Y + row, acc[0])

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    temp = torch.empty((m, n), dtype=x.dtype, device=x.device)
    y = torch.empty((m, 1), dtype=x.dtype, device=x.device)
    # Tiling parameters (as in incumbent)
    BM, BN, BK = 32, 64, 32
    gemm_epilogue[(triton.cdiv(m, BM), triton.cdiv(n, BN))](
        x, weight, bias, temp, m, n, k, BM, BN, BK, num_warps=4)
    # Now: optimized reduction kernel
    BLOCK = 128  # threads per row
    # Each row gets its own block; each block has BLOCK threads
    grid = (m,)
    # Triton expects (grid0, grid1), so launch (m, BLOCK)
    reduce_kernel = reduce_row_warped
    reduce_kernel[(m, BLOCK)](temp, y, n, BLOCK, num_warps=8)
    return y
