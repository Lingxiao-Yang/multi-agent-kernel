import torch
import triton
import triton.language as tl

VECTOR_WIDTH = 8  # Chosen to balance vectorization and register pressure

@triton.jit
def scan_segmented(X, Y, N: tl.constexpr, B: tl.constexpr, VECTOR_WIDTH: tl.constexpr):
    row = tl.program_id(0)
    num_segs = (B + VECTOR_WIDTH - 1) // VECTOR_WIDTH
    # Each thread processes a segment of VECTOR_WIDTH
    seg_ids = tl.arange(0, num_segs)
    sum_per_seg = tl.zeros((num_segs,), dtype=tl.float32)
    # Step 1: compute local scan and seg sums
    for i in range(0, num_segs):
        base = i * VECTOR_WIDTH
        offs = base + tl.arange(0, VECTOR_WIDTH)
        mask = (offs < N)
        x = tl.load(X + row * N + offs, mask, other=0)
        x = x.to(tl.float32)
        y = tl.zeros((VECTOR_WIDTH,), dtype=tl.float32)
        acc = 0.0
        for j in range(0, VECTOR_WIDTH):
            if mask[j]:
                acc = acc + x[j]
                y[j] = acc
        tl.store(Y + row * N + offs, y, mask)
        sum_per_seg[i] = acc if mask.any() else 0.0
    # Step 2: exclusive scan of sum_per_seg to get prefix for each segment
    prefix = tl.zeros((num_segs,), dtype=tl.float32)
    running = 0.0
    for i in range(0, num_segs):
        prefix[i] = running
        running = running + sum_per_seg[i]
    # Step 3: add prefix to each segment except the first
    for i in range(1, num_segs):
        base = i * VECTOR_WIDTH
        offs = base + tl.arange(0, VECTOR_WIDTH)
        mask = (offs < N)
        y = tl.load(Y + row * N + offs, mask, other=0)
        y = y + prefix[i]
        tl.store(Y + row * N + offs, y, mask)


def kernel_function(x):
    M, N = x.shape
    y = torch.empty_like(x)
    B = triton.next_power_of_2(N)
    scan_segmented[(M,)](
        x, y, N, B, VECTOR_WIDTH,
        num_warps=8
    )
    return y
