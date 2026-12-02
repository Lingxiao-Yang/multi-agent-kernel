"""
Two-row-per-program cumsum (prefix sum) for large 2D FP32 tensors using Triton. Each program computes cumsum for two consecutive rows independently, with correct masking at boundaries. Host allocates output and launches grid of shape (ceil_div(M, 2),), where M is number of rows.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def scan_two_rows(X, Y, M: tl.constexpr, N: tl.constexpr, B: tl.constexpr):
    pid = tl.program_id(0)
    row0 = pid * 2
    row1 = row0 + 1
    cols = tl.arange(0, B)
    # Row 0
    mask0 = (row0 < M) & (cols < N)
    x0 = tl.load(X + row0 * N + cols, mask0, other=0)
    y0 = tl.cumsum(x0.to(tl.float32), 0)
    tl.store(Y + row0 * N + cols, y0, mask0)
    # Row 1
    mask1 = (row1 < M) & (cols < N)
    x1 = tl.load(X + row1 * N + cols, mask1, other=0)
    y1 = tl.cumsum(x1.to(tl.float32), 0)
    tl.store(Y + row1 * N + cols, y1, mask1)

def kernel_function(x):
    M, N = x.shape
    B = triton.next_power_of_2(N)
    y = torch.empty_like(x)
    grid = ((M + 1) // 2,)
    scan_two_rows[grid](x, y, M, N, B, num_warps=8)
    return y
