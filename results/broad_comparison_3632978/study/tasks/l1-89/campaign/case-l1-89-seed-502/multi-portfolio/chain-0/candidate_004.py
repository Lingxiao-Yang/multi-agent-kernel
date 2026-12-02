"""
Chunked one-program-per-row scan using only legal Triton vectorized idioms. Each program processes its row in BLOCK-sized chunks, using tl.cumsum and vectorized carry propagation. No scalar assignment to device tensors; all updates use legal full-tensor assignment and masking.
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
        # Compute prefix sum with carry using only vectorized ops
        y = tl.cumsum(x.to(tl.float32), 0) + carry
        tl.store(Y + row * N + offs, y, mask)
        # Update carry for next chunk: find last valid y using masking
        # (No scalar assignment; use tl.where)
        last_valid_y = tl.where(mask, y, float('-inf'))  # invalidate out-of-bounds
        carry = tl.max(last_valid_y, axis=0)
    # End for


def kernel_function(x):
    # x: (rows, cols)
    M, N = x.shape
    y = torch.empty_like(x)
    row_chunked_scan[(M,)](x, y, N, BLOCK, num_warps=4)
    return y
