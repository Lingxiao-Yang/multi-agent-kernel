import torch
import triton
import triton.language as tl

# Use a reasonable power-of-two thread count for shared memory API compliance
NUM_THREADS = 256  # Must be a tl.constexpr, <=1024 for A100
TILE = 4          # Each thread handles TILE contiguous elements

@triton.jit
def scan_row_vectorized(X, Y, N: tl.constexpr):
    row = tl.program_id(0)
    thr = tl.program_id(1)
    # Each thread processes TILE consecutive elements
    col_start = thr * TILE
    offs = col_start + tl.arange(0, TILE)
    mask = offs < N
    # Load TILE elements per thread
    x = tl.load(X + row * N + offs, mask, other=0.0)
    # Compute local prefix sum in registers
    local = tl.zeros((TILE,), dtype=tl.float32)
    acc = 0.0
    for i in range(TILE):
        acc = acc + x[i]
        local[i] = acc
    local_sum = acc
    # Allocate shared memory for per-thread partial sums
    smem = tl.shared_memory((NUM_THREADS,), dtype=tl.float32)
    # Only threads within bounds write their local sum
    thr_mask = thr < ((N + TILE - 1) // TILE)
    if thr_mask:
        tl.store(smem + thr, local_sum)
    tl.barrier()
    # Compute carry for this thread (exclusive sum of all previous threads)
    carry = 0.0
    if thr_mask:
        for i in range(thr):
            carry += tl.load(smem + i)
    # Add carry to local prefix
    out = local + carry
    # Store to output, mask at row end
    tl.store(Y + row * N + offs, out, mask)


def kernel_function(x):
    N = x.shape[1]
    M = x.shape[0]
    y = torch.empty_like(x)
    num_threads = NUM_THREADS
    grid = (M, num_threads)
    scan_row_vectorized[grid](x, y, N, num_warps=8, num_stages=1)
    return y
