"""Direct 4x4 max pooling with stride 1 and padding 1; inner loads vectorized across columns for coalescing (explicit broadcast repair)."""
import torch
import triton
import triton.language as tl

@triton.jit
def pool(X, Y, H: tl.constexpr, W: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    col = i % (W - 1) - 1  # output col index, may be negative for padding
    row = (i // (W - 1)) % (H - 1) - 1  # output row index, may be negative for padding
    plane = i // ((H - 1) * (W - 1))  # batch*channel index
    
    # Expand dims for broadcasting
    col_exp = col[:, None]  # (B,1)
    row_exp = row[:, None]  # (B,1)
    plane_exp = plane[:, None]  # (B,1)
    window_cols = col_exp + tl.arange(0, 4)[None, :]  # (B,4)
    acc = tl.full((B,), float('-inf'), tl.float32)
    for r in range(4):
        window_row = row_exp + r  # (B,1)
        # Compute mask for all 4 columns in this window row
        valid = (
            (i[:, None] < TOTAL)
            & (window_row >= 0)
            & (window_row < H)
            & (window_cols >= 0)
            & (window_cols < W)
        )  # (B,4)
        # Compute addresses for vectorized load
        addr = X + plane_exp * H * W + window_row * W + window_cols  # (B,4)
        v = tl.load(addr, valid, other=float('-inf'))  # (B,4)
        vmax = tl.max(v, axis=1)  # (B,)
        acc = tl.maximum(acc, vmax)
    tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    y = torch.empty((n, c, h - 1, w - 1), device=x.device, dtype=x.dtype)
    total = n * c * (h - 1) * (w - 1)
    pool[(triton.cdiv(total, 256),)](x, y, h, w, total, 256)
    return y
