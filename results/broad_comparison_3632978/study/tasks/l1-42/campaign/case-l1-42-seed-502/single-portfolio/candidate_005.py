"""
Separable 2-pass 2D max pooling (kernel_size=4, stride=1, padding=1, dilation=1).
First pass: vertical 4-row max pooling (window along height) per column.
Second pass: horizontal 4-col max pooling (window along width) per row, on intermediate.
Boundary and padding handled by masking in both passes.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def vertical_pool(
    X, TMP, H: tl.constexpr, W: tl.constexpr,
    TMP_H: tl.constexpr, TMP_W: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr
):
    # Each program computes B outputs in TMP (vertical 4-row max pooling per col)
    i = tl.program_id(0) * B + tl.arange(0, B)
    # Map i to (n, c, h_out, w)
    w = i % W
    h_out = (i // W) % TMP_H
    plane = i // (TMP_H * W)
    h_in = h_out - 1  # Because padding=1
    acc = tl.full((B,), float('-inf'), tl.float32)
    for r in range(4):
        h_idx = h_in + r
        valid = (i < TOTAL) & (h_idx >= 0) & (h_idx < H)
        x_ptr = X + plane * H * W + h_idx * W + w
        v = tl.load(x_ptr, valid, other=float('-inf'))
        acc = tl.maximum(acc, v)
    tl.store(TMP + i, acc, i < TOTAL)


@triton.jit
def horizontal_pool(
    TMP, Y, TMP_H: tl.constexpr, W: tl.constexpr, OUT_W: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr
):
    # Each program computes B outputs in Y (horizontal 4-col max pooling per row)
    i = tl.program_id(0) * B + tl.arange(0, B)
    out_w = i % OUT_W
    tmp_h = (i // OUT_W) % TMP_H
    plane = i // (TMP_H * OUT_W)
    w_in = out_w - 1  # Because padding=1
    acc = tl.full((B,), float('-inf'), tl.float32)
    for c in range(4):
        w_idx = w_in + c
        valid = (i < TOTAL) & (w_idx >= 0) & (w_idx < W)
        tmp_ptr = TMP + plane * TMP_H * W + tmp_h * W + w_idx
        v = tl.load(tmp_ptr, valid, other=float('-inf'))
        acc = tl.maximum(acc, v)
    tl.store(Y + i, acc, i < TOTAL)


def kernel_function(x):
    # x: (n, c, h, w)
    n, c, h, w = x.shape
    # Output: (n, c, h-1, w-1)
    out_h = h - 1
    out_w = w - 1
    device = x.device
    dtype = x.dtype
    # Intermediate buffer after vertical pass: (n, c, h-1, w)
    tmp = torch.empty((n, c, out_h, w), device=device, dtype=dtype)
    # First pass: vertical pooling
    total_tmp = n * c * out_h * w
    BLOCK = 256
    grid_tmp = (triton.cdiv(total_tmp, BLOCK),)
    vertical_pool[grid_tmp](x, tmp, h, w, out_h, w, total_tmp, BLOCK)
    # Second pass: horizontal pooling
    y = torch.empty((n, c, out_h, out_w), device=device, dtype=dtype)
    total_out = n * c * out_h * out_w
    grid_out = (triton.cdiv(total_out, BLOCK),)
    horizontal_pool[grid_out](tmp, y, out_h, w, out_w, total_out, BLOCK)
    return y
