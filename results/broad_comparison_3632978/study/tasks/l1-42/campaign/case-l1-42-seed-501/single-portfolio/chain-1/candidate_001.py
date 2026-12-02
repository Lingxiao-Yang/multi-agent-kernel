"""
Separable 2-pass 2D max pooling (4x4 kernel, stride 1, padding 1, dilation 1) using Triton.
First pass: horizontal max pooling along width (per row), output shape (N, C, H, W-1).
Second pass: vertical max pooling along height (per column), output shape (N, C, H-1, W-1).
"""
import torch
import triton
import triton.language as tl

# First pass: Horizontal 1D max pooling along width
def _get_out_width(w, kernel_size, stride, padding, dilation):
    # Formula from PyTorch nn.functional._pool_output_shape
    return (w + 2*padding - dilation*(kernel_size-1) - 1)//stride + 1

def _get_out_height(h, kernel_size, stride, padding, dilation):
    return (h + 2*padding - dilation*(kernel_size-1) - 1)//stride + 1

@triton.jit
def horiz_pool_kernel(
    X, Y, N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    KW: tl.constexpr, stride: tl.constexpr, pad: tl.constexpr, dilation: tl.constexpr,
    out_W: tl.constexpr, TOTAL: tl.constexpr, BLOCK: tl.constexpr
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = idx // (C*H*out_W)
    rem1 = idx % (C*H*out_W)
    c = rem1 // (H*out_W)
    rem2 = rem1 % (H*out_W)
    h = rem2 // out_W
    w_out = rem2 % out_W
    mask = idx < TOTAL
    acc = tl.full((BLOCK,), float('-inf'), tl.float32)
    in_base = (
        n * C * H * W +
        c * H * W +
        h * W
    )
    for k in range(KW):
        w_in = w_out * stride - pad + k * dilation
        valid = mask & (w_in >= 0) & (w_in < W)
        v = tl.load(X + in_base + w_in, valid, other=float('-inf'))
        acc = tl.maximum(acc, v)
    tl.store(Y + idx, acc, mask)

# Second pass: Vertical 1D max pooling along height
@triton.jit
def vert_pool_kernel(
    X, Y, N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, out_W: tl.constexpr,
    KH: tl.constexpr, stride: tl.constexpr, pad: tl.constexpr, dilation: tl.constexpr,
    out_H: tl.constexpr, TOTAL: tl.constexpr, BLOCK: tl.constexpr
):
    idx = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    n = idx // (C*out_H*out_W)
    rem1 = idx % (C*out_H*out_W)
    c = rem1 // (out_H*out_W)
    rem2 = rem1 % (out_H*out_W)
    h_out = rem2 // out_W
    w = rem2 % out_W
    mask = idx < TOTAL
    acc = tl.full((BLOCK,), float('-inf'), tl.float32)
    in_base = (
        n * C * H * out_W +
        c * H * out_W +
        w
    )
    for k in range(KH):
        h_in = h_out * stride - pad + k * dilation
        valid = mask & (h_in >= 0) & (h_in < H)
        v = tl.load(X + in_base + h_in*out_W, valid, other=float('-inf'))
        acc = tl.maximum(acc, v)
    tl.store(Y + idx, acc, mask)

def kernel_function(x):
    # Parameters from the problem statement
    kernel_size = 4
    stride = 1
    padding = 1
    dilation = 1
    n, c, h, w = x.shape
    device = x.device
    dtype = x.dtype
    # First pass: horizontal
    out_w = _get_out_width(w, kernel_size, stride, padding, dilation)
    temp = torch.empty((n, c, h, out_w), device=device, dtype=dtype)
    total1 = n * c * h * out_w
    BLOCK1 = 256
    horiz_pool_kernel[(triton.cdiv(total1, BLOCK1),)](
        x, temp, n, c, h, w,
        kernel_size, stride, padding, dilation,
        out_w, total1, BLOCK1
    )
    # Second pass: vertical
    out_h = _get_out_height(h, kernel_size, stride, padding, dilation)
    y = torch.empty((n, c, out_h, out_w), device=device, dtype=dtype)
    total2 = n * c * out_h * out_w
    BLOCK2 = 256
    vert_pool_kernel[(triton.cdiv(total2, BLOCK2),)](
        temp, y, n, c, h, out_w,
        kernel_size, stride, padding, dilation,
        out_h, total2, BLOCK2
    )
    return y
