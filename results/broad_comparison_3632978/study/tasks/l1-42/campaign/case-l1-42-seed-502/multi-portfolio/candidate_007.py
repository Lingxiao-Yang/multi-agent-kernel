"""
Separable 2D max pooling using horizontal and vertical Triton kernels.
Implements 4x4 max pooling with stride 1 and padding 1, as separable row and column passes.
"""
import torch
import triton
import triton.language as tl

# Horizontal pass: for each (batch, channel, row, pooled_col),
# compute max over a 1D window in the width direction.
@triton.jit
def horiz_pool(
    X, Y, N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    pooled_W: tl.constexpr, kernel_size: tl.constexpr, stride: tl.constexpr, padding: tl.constexpr, dilation: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    # Layout: [N, C, H, pooled_W]
    n = pid // (C * H * pooled_W)
    rem = pid % (C * H * pooled_W)
    c = rem // (H * pooled_W)
    rem = rem % (H * pooled_W)
    h = rem // pooled_W
    pw = rem % pooled_W
    if n >= N or c >= C or h >= H or pw >= pooled_W:
        return
    # Compute the start col in the input for this pooling window
    col_start = pw * stride - padding
    acc = float('-inf')
    for k in range(kernel_size):
        col = col_start + k * dilation
        valid = (col >= 0) & (col < W)
        x_ptr = X + n * (C * H * W) + c * (H * W) + h * W + col
        v = tl.load(x_ptr, valid, other=float('-inf'))
        acc = tl.maximum(acc, v)
    # Store to intermediate output
    y_ptr = Y + n * (C * H * pooled_W) + c * (H * pooled_W) + h * pooled_W + pw
    tl.store(y_ptr, acc)

# Vertical pass: for each (batch, channel, pooled_row, pooled_col),
# compute max over a 1D window in the height direction from the intermediate.
@triton.jit
def vert_pool(
    X, Y, N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, pooled_W: tl.constexpr,
    pooled_H: tl.constexpr, kernel_size: tl.constexpr, stride: tl.constexpr, padding: tl.constexpr, dilation: tl.constexpr,
    BLOCK_SIZE: tl.constexpr
):
    pid = tl.program_id(0)
    # Layout: [N, C, pooled_H, pooled_W]
    n = pid // (C * pooled_H * pooled_W)
    rem = pid % (C * pooled_H * pooled_W)
    c = rem // (pooled_H * pooled_W)
    rem = rem % (pooled_H * pooled_W)
    ph = rem // pooled_W
    pw = rem % pooled_W
    if n >= N or c >= C or ph >= pooled_H or pw >= pooled_W:
        return
    # Compute the start row in the intermediate for this pooling window
    row_start = ph * stride - padding
    acc = float('-inf')
    for k in range(kernel_size):
        row = row_start + k * dilation
        valid = (row >= 0) & (row < H)
        x_ptr = X + n * (C * H * pooled_W) + c * (H * pooled_W) + row * pooled_W + pw
        v = tl.load(x_ptr, valid, other=float('-inf'))
        acc = tl.maximum(acc, v)
    # Store to output
    y_ptr = Y + n * (C * pooled_H * pooled_W) + c * (pooled_H * pooled_W) + ph * pooled_W + pw
    tl.store(y_ptr, acc)

def kernel_function(x):
    # x: (N, C, H, W)
    N, C, H, W = x.shape
    kernel_size = 4
    stride = 1
    padding = 1
    dilation = 1
    # Output shapes
    pooled_H = (H + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    pooled_W = (W + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    # Intermediate tensor shape: (N, C, H, pooled_W)
    intermediate = torch.empty((N, C, H, pooled_W), device=x.device, dtype=x.dtype)
    # Output tensor shape: (N, C, pooled_H, pooled_W)
    y = torch.empty((N, C, pooled_H, pooled_W), device=x.device, dtype=x.dtype)
    # Launch horizontal kernel: one program per element in (N, C, H, pooled_W)
    total_horiz = N * C * H * pooled_W
    BLOCK_SIZE = 1  # Each program does one output element (scalar granularity)
    horiz_pool[(total_horiz,)](
        x, intermediate, N, C, H, W, pooled_W, kernel_size, stride, padding, dilation, BLOCK_SIZE
    )
    # Launch vertical kernel: one program per element in (N, C, pooled_H, pooled_W)
    total_vert = N * C * pooled_H * pooled_W
    vert_pool[(total_vert,)](
        intermediate, y, N, C, H, pooled_W, pooled_H, kernel_size, stride, padding, dilation, BLOCK_SIZE
    )
    return y
