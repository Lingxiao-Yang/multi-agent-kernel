"""Direct 4x4 max pooling with stride 1 and padding 1; inner loads vectorized across columns for coalescing."""
import torch
import triton
import triton.language as tl

@triton.jit
def pool(X, Y, H: tl.constexpr, W: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    col = i % (W - 1) - 1  # output col index, may be negative for padding
    row = (i // (W - 1)) % (H - 1) - 1  # output row index, may be negative for padding
    plane = i // ((H - 1) * (W - 1))  # batch*channel index
    acc = tl.full((B,), float('-inf'), tl.float32)
    for r in range(4):
        # For each window row, prepare a vector of 4 columns
        window_cols = col + tl.arange(0, 4)
        window_row = row + r
        # Compute mask for all 4 columns in this window row
        valid = (i < TOTAL) & (window_row >= 0) & (window_row < H) & (window_cols >= 0) & (window_cols < W)
        # Broadcast plane and window_row to 4 columns
        base_ptr = X + plane * H * W + window_row * W + window_cols
        # safe: if window_row is out of bounds, all mask will be False and nothing is loaded
        v = tl.load(base_ptr, valid, other=float('-inf'))  # shape (B, 4)
        vmax = tl.max(v, axis=1)  # reduce over the 4 columns for this row; shape (B,)
        acc = tl.maximum(acc, vmax)
    tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    y = torch.empty((n, c, h - 1, w - 1), device=x.device, dtype=x.dtype)
    total = n * c * (h - 1) * (w - 1)
    pool[(triton.cdiv(total, 256),)](x, y, h, w, total, 256)
    return y
