"""
Triton segmented cumsum (prefix sum) per row with reduced register pressure.
Carry is extracted via reduction to avoid unsupported tensor indexing.
Each program processes one row, looping over the row in blocks of B=4096 elements:
- For each block, load, cumsum, add carry-in, store, update carry via reduction.
No extra global memory or kernel launches; all work is in the kernel.
"""
import torch
import triton
import triton.language as tl

BLOCK = 4096  # Tunable, must be a power of two, should divide N if possible.

@triton.jit
def scan_segmented(X, Y, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    carry = 0.0
    num_full_blocks = N // B
    for blk in range(0, num_full_blocks):
        off = blk * B
        idx = off + tl.arange(0, B)
        x = tl.load(X + row * N + idx)
        y = tl.cumsum(x.to(tl.float32), 0) + carry
        tl.store(Y + row * N + idx, y)
        # Update carry for next block using reduction trick
        last_idx = tl.arange(0, B) == (B - 1)
        carry = tl.sum(y * last_idx)
    # Handle tail if N not divisible by B
    rem = N % B
    if rem != 0:
        off = num_full_blocks * B
        idx = off + tl.arange(0, B)
        mask = tl.arange(0, B) < rem
        x = tl.load(X + row * N + idx, mask, other=0)
        y = tl.cumsum(x.to(tl.float32), 0) + carry
        tl.store(Y + row * N + idx, y, mask)


def kernel_function(x):
    M, N = x.shape
    y = torch.empty_like(x)
    scan_segmented[(M,)](x, y, N, BLOCK, num_warps=8)
    return y
