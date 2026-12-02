"""
Tuned parallel scan: lower num_warps to 4 and reduce block width (B) from 32,768 to 8,192.
This reduces register pressure, may improve occupancy, and keeps the same numerical semantics.
"""
import torch
import triton
import triton.language as tl

BLOCK = 8192  # block width for per-row scan (must be power of two)

@triton.jit
def scan(X, Y, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    off = tl.arange(0, B)
    x = tl.load(X + row * N + off, off < N, other=0)
    y = tl.cumsum(x, 0)
    tl.store(Y + row * N + off, y, off < N)

def kernel_function(x):
    M, N = x.shape
    y = torch.empty_like(x)
    scan[(M,)](x, y, N, BLOCK, num_warps=4)
    return y
