"""
Triton kernel: Each program instance processes two consecutive rows, reducing the grid size by half.
This increases per-program tile width, possibly improving memory throughput or reducing launch overhead.
Numerical work remains in device code. Masking ensures correctness for odd row counts.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def scan_two_rows(X, Y, N: tl.constexpr, B: tl.constexpr, M: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * 2
    row1 = row0 + 1
    col = tl.arange(0, B)
    # Row 0
    mask0 = (row0 < M) & (col < N)
    x0 = tl.load(X + row0 * N + col, mask0, other=0)
    y0 = tl.cumsum(x0.to(tl.float32), 0)
    tl.store(Y + row0 * N + col, y0, mask0)
    # Row 1 (if within bounds)
    mask1 = (row1 < M) & (col < N)
    x1 = tl.load(X + row1 * N + col, mask1, other=0)
    y1 = tl.cumsum(x1.to(tl.float32), 0)
    tl.store(Y + row1 * N + col, y1, mask1)

def kernel_function(x):
    M, N = x.shape
    y = torch.empty_like(x)
    B = triton.next_power_of_2(N)
    grid = ((M + 1) // 2,)
    scan_two_rows[grid](x, y, N, B, M, num_warps=8)
    return y
