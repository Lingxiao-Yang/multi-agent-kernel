"""
Chunked one-program-per-row scan: Each program processes its row in BLOCK-sized chunks, propagating carry locally. This bounds register usage and increases occupancy.
"""
import torch
import triton
import triton.language as tl

BLOCK = 2048  # Power of two for efficient masking and register use

@triton.jit
def row_chunked_scan(X, Y, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    carry = 0.0
    for chunk_start in range(0, N, BLOCK):
        offs = chunk_start + tl.arange(0, BLOCK)
        mask = offs < N
        x = tl.load(X + row * N + offs, mask, other=0.0)
        # Local prefix sum with carry
        y = tl.zeros((BLOCK,), dtype=tl.float32)
        if mask[0]:
            y[0] = x[0] + carry
        for i in range(1, BLOCK):
            y[i] = y[i-1] + x[i] if mask[i] else y[i-1]
        tl.store(Y + row * N + offs, y, mask)
        # Update carry for next chunk
        # last valid y in this chunk
        last_val = y[BLOCK-1] if mask[BLOCK-1] else 0.0
        if not mask[BLOCK-1]:
            # find last valid
            for i in range(BLOCK-1, -1, -1):
                if mask[i]:
                    last_val = y[i]
                    break
        carry = last_val


def kernel_function(x):
    # x: (rows, cols)
    M, N = x.shape
    y = torch.empty_like(x)
    row_chunked_scan[(M,)](x, y, N, BLOCK, num_warps=4)
    return y
