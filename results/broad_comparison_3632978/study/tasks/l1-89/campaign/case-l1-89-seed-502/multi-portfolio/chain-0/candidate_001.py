"""
Parallel vectorized intra-row scan: each row is processed by a block of threads (e.g., 128), each thread scans a contiguous chunk. Local prefix sums are computed per thread, then carry values are exchanged via shared memory to propagate the prefix sum per row. Handles masking for non-divisible row lengths.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def scan_vectorized(X, Y, N: tl.constexpr, BLOCK: tl.constexpr, CHUNK: tl.constexpr):
    row = tl.program_id(0)
    tid = tl.program_id(1)
    start = tid * CHUNK
    offs = start + tl.arange(0, CHUNK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask, other=0)
    # Local scan per thread
    acc = tl.zeros((CHUNK,), dtype=tl.float32)
    acc[0] = x[0]
    for i in range(1, CHUNK):
        acc[i] = acc[i-1] + x[i]
    # Last element is this thread's partial sum
    local_sum = acc[CHUNK-1]
    # Exchange all partials via shared memory
    smem = tl.zeros((BLOCK,), dtype=tl.float32)
    tl.store(smem + tid, local_sum)
    tl.static_barrier()
    # Compute prefix sum of partials up to this thread
    carry = tl.zeros((), dtype=tl.float32)
    if tid > 0:
        for j in range(tid):
            carry += tl.load(smem + j)
        acc = acc + carry
    # Store results
    tl.store(Y + row * N + offs, acc, mask)


def kernel_function(x):
    # Parameters
    BLOCK = 128  # threads per row
    N = x.shape[1]
    CHUNK = (N + BLOCK - 1) // BLOCK  # ceil division
    CHUNK = triton.next_power_of_2(CHUNK)  # for Triton arange
    y = torch.empty_like(x)
    grid = (x.shape[0], BLOCK)
    scan_vectorized[grid](x, y, N, BLOCK, CHUNK, num_warps=8)
    return y
