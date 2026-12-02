import torch
import triton
import triton.language as tl

VECTOR_WIDTH = 8  # Power of two for best vector memory access

@triton.jit
def scan_segmented(X, Y, N: tl.constexpr, B: tl.constexpr, VECTOR_WIDTH: tl.constexpr):
    row = tl.program_id(0)
    # Number of segments per row
    num_segs = (B + VECTOR_WIDTH - 1) // VECTOR_WIDTH
    # Local prefix accumulator for propagation between segments
    prefix = 0.0
    for seg_idx in range(0, num_segs):
        base = seg_idx * VECTOR_WIDTH
        offs = base + tl.arange(0, VECTOR_WIDTH)
        mask = offs < N
        # Load a segment
        x = tl.load(X + row * N + offs, mask, other=0.0).to(tl.float32)
        # Local scan within segment using scalar accumulator
        seg_scan = tl.zeros((VECTOR_WIDTH,), dtype=tl.float32)
        acc = 0.0
        for j in range(0, VECTOR_WIDTH):
            if mask[j]:
                acc = acc + x[j]
                seg_scan[j] = acc
        # Add prefix sum from previous segments
        seg_scan = seg_scan + prefix
        # Store scanned segment
        tl.store(Y + row * N + offs, seg_scan, mask)
        # Update prefix for next segment (sum of this segment)
        # Only sum valid elements
        seg_sum = 0.0
        for j in range(0, VECTOR_WIDTH):
            if mask[j]:
                seg_sum = seg_sum + x[j]
        prefix = prefix + seg_sum


def kernel_function(x):
    M, N = x.shape
    y = torch.empty_like(x)
    B = triton.next_power_of_2(N)
    scan_segmented[(M,)](
        x, y, N, B, VECTOR_WIDTH,
        num_warps=8
    )
    return y
