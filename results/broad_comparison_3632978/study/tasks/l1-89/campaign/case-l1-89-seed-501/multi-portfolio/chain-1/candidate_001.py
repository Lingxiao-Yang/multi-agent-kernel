import torch
import triton
import triton.language as tl

# Tuneable tile size: number of columns per thread
TILE = 4  # Small to avoid register blowup; could try 2, 4, or 8 based on resource use

@triton.jit
def scan_vectorized(X, Y, N: tl.constexpr, BLOCK: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    thr = tl.program_id(1)
    # For a given row, each thread handles TILE contiguous columns
    col_start = thr * TILE
    offs = col_start + tl.arange(0, TILE)
    # Mask for valid columns in this row
    mask = offs < N
    # Load TILE elements, mask at row end
    x = tl.load(X + row * N + offs, mask, other=0.0)
    # Local prefix sum in register (sequential)
    local = tl.zeros((TILE,), dtype=tl.float32)
    acc = 0.0
    for i in range(TILE):
        acc = acc + x[i]
        local[i] = acc
    # Each thread computes its local sum (needed for carry-out)
    local_sum = acc
    # Number of threads per row
    num_thr = (BLOCK + TILE - 1) // TILE
    # Allocate shared memory for per-thread sums
    smem = tl.shared_memory((1024,), dtype=tl.float32)  # Up to 1024 threads per block; change if needed
    # Only valid threads write
    thr_mask = thr < num_thr
    tl.store(smem + thr, local_sum if thr_mask else 0.0)
    tl.barrier()
    # Exclusive scan of per-thread sums (sequential, since BLOCK is moderate)
    carry = 0.0
    if thr > 0 and thr_mask:
        for i in range(thr):
            carry += tl.load(smem + i)
    # Add carry to local prefix
    out = local + carry
    # Store output, mask at row end
    tl.store(Y + row * N + offs, out, mask)


def kernel_function(x):
    N = x.shape[1]
    BLOCK = triton.next_power_of_2(N)
    TILE = 4  # Must match kernel TILE above
    num_thr = (BLOCK + TILE - 1) // TILE
    y = torch.empty_like(x)
    grid = (x.shape[0], num_thr)
    scan_vectorized[grid](x, y, N, BLOCK, TILE, num_warps=8, num_stages=1)
    return y
