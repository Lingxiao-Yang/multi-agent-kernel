"""Separable max pooling: horizontal pass then vertical pass, both in Triton."""
import torch
import triton
import triton.language as tl

BLOCK = 256  # Must be a power of 2

@triton.jit
def horiz_pool(X, Y, H: tl.constexpr, W: tl.constexpr, PW: tl.constexpr, kernel: tl.constexpr, stride: tl.constexpr, padding: tl.constexpr, dilation: tl.constexpr, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    w_out = i % PW
    h_out = (i // PW) % H
    plane = i // (H * PW)
    acc = tl.full((BLOCK,), float('-inf'), tl.float32)
    for k in range(kernel):
        w_in = w_out * stride - padding + k * dilation
        mask = (i < TOTAL) & (w_in >= 0) & (w_in < W)
        x_idx = plane * H * W + h_out * W + w_in
        v = tl.load(X + x_idx, mask, other=float('-inf'))
        acc = tl.maximum(acc, v)
    y_idx = plane * H * PW + h_out * PW + w_out
    tl.store(Y + y_idx, acc, i < TOTAL)

@triton.jit
def vert_pool(X, Y, H: tl.constexpr, PW: tl.constexpr, PH: tl.constexpr, kernel: tl.constexpr, stride: tl.constexpr, padding: tl.constexpr, dilation: tl.constexpr, TOTAL: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    w_out = i % PW
    h_out = (i // PW) % PH
    plane = i // (PH * PW)
    acc = tl.full((BLOCK,), float('-inf'), tl.float32)
    for k in range(kernel):
        h_in = h_out * stride - padding + k * dilation
        mask = (i < TOTAL) & (h_in >= 0) & (h_in < H)
        x_idx = plane * H * PW + h_in * PW + w_out
        v = tl.load(X + x_idx, mask, other=float('-inf'))
        acc = tl.maximum(acc, v)
    y_idx = plane * PH * PW + h_out * PW + w_out
    tl.store(Y + y_idx, acc, i < TOTAL)

def kernel_function(x):
    # Parameters from the case
    kernel_size = 4
    stride = 1
    padding = 1
    dilation = 1
    n, c, h, w = x.shape
    # First pass: horizontal pool (along width)
    # Output shape: (n, c, h, pooled_width)
    pooled_width = (w + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    interm = torch.empty((n, c, h, pooled_width), device=x.device, dtype=x.dtype)
    total_horiz = n * c * h * pooled_width
    horiz_pool[(triton.cdiv(total_horiz, BLOCK),)](
        x, interm, h, w, pooled_width, kernel_size, stride, padding, dilation, total_horiz, BLOCK
    )
    # Second pass: vertical pool (along height)
    # Output shape: (n, c, pooled_height, pooled_width)
    pooled_height = (h + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    y = torch.empty((n, c, pooled_height, pooled_width), device=x.device, dtype=x.dtype)
    total_vert = n * c * pooled_height * pooled_width
    vert_pool[(triton.cdiv(total_vert, BLOCK),)](
        interm, y, h, pooled_width, pooled_height, kernel_size, stride, padding, dilation, total_vert, BLOCK
    )
    return y
