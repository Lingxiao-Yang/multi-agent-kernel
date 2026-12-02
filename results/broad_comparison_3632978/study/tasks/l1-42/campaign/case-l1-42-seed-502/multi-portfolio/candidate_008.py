"""
Separable 2D max pooling using vectorized horizontal and vertical Triton kernels.
Implements 4x4 max pooling with stride 1 and padding 1, as separable row and column passes.
Each kernel processes BLOCK contiguous outputs per program for coalesced memory access.
"""
import torch
import triton
import triton.language as tl

BLOCK = 128  # Vectorization width: number of output elements per program (tuneable)

# Horizontal pass: for each (N, C, H, pooled_W), compute max over a 1D window in width.
@triton.jit
def horiz_pool(
    X, Y,
    N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    pooled_W: tl.constexpr, kernel_size: tl.constexpr, stride: tl.constexpr, padding: tl.constexpr, dilation: tl.constexpr,
    BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * C * H * pooled_W
    # Map offs to (n, c, h, pw)
    pw = offs % pooled_W
    h = (offs // pooled_W) % H
    c = (offs // (pooled_W * H)) % C
    n = offs // (pooled_W * H * C)
    # Mask for valid output elements (in bounds)
    mask = offs < total
    # Compute input col start for each output
    col_start = pw * stride - padding
    # Calculate flat input ptrs: X[(n, c, h, col)]
    # We will accumulate the max for each output in acc[BLOCK]
    acc = tl.full((BLOCK,), float('-inf'), tl.float32)
    for k in range(kernel_size):
        col = col_start + k * dilation
        valid_col = (col >= 0) & (col < W) & mask
        # Compute flat input offset
        x_offs = n * (C * H * W) + c * (H * W) + h * W + col
        v = tl.load(X + x_offs, valid_col, other=float('-inf'))
        acc = tl.maximum(acc, v)
    # Store to intermediate output
    y_offs = n * (C * H * pooled_W) + c * (H * pooled_W) + h * pooled_W + pw
    tl.store(Y + y_offs, acc, mask)

# Vertical pass: for each (N, C, pooled_H, pooled_W), compute max over a 1D window in height.
@triton.jit
def vert_pool(
    X, Y,
    N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, pooled_W: tl.constexpr,
    pooled_H: tl.constexpr, kernel_size: tl.constexpr, stride: tl.constexpr, padding: tl.constexpr, dilation: tl.constexpr,
    BLOCK: tl.constexpr
):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    total = N * C * pooled_H * pooled_W
    pw = offs % pooled_W
    ph = (offs // pooled_W) % pooled_H
    c = (offs // (pooled_W * pooled_H)) % C
    n = offs // (pooled_W * pooled_H * C)
    mask = offs < total
    row_start = ph * stride - padding
    acc = tl.full((BLOCK,), float('-inf'), tl.float32)
    for k in range(kernel_size):
        row = row_start + k * dilation
        valid_row = (row >= 0) & (row < H) & mask
        x_offs = n * (C * H * pooled_W) + c * (H * pooled_W) + row * pooled_W + pw
        v = tl.load(X + x_offs, valid_row, other=float('-inf'))
        acc = tl.maximum(acc, v)
    y_offs = n * (C * pooled_H * pooled_W) + c * (pooled_H * pooled_W) + ph * pooled_W + pw
    tl.store(Y + y_offs, acc, mask)

def kernel_function(x):
    # x: (N, C, H, W)
    N, C, H, W = x.shape
    kernel_size = 4
    stride = 1
    padding = 1
    dilation = 1
    # Compute output shapes
    pooled_H = (H + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    pooled_W = (W + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    # Allocate intermediate and output tensors
    intermediate = torch.empty((N, C, H, pooled_W), device=x.device, dtype=x.dtype)
    y = torch.empty((N, C, pooled_H, pooled_W), device=x.device, dtype=x.dtype)
    # Horizontal pass
    total_horiz = N * C * H * pooled_W
    horiz_grid = (triton.cdiv(total_horiz, BLOCK),)
    horiz_pool[horiz_grid](
        x, intermediate, N, C, H, W, pooled_W,
        kernel_size, stride, padding, dilation, BLOCK
    )
    # Vertical pass
    total_vert = N * C * pooled_H * pooled_W
    vert_grid = (triton.cdiv(total_vert, BLOCK),)
    vert_pool[vert_grid](
        intermediate, y, N, C, H, pooled_W, pooled_H,
        kernel_size, stride, padding, dilation, BLOCK
    )
    return y
