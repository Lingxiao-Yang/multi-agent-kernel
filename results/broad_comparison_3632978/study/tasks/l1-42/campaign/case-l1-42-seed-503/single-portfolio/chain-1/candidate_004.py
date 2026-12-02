"""
Separable 4x4 max pooling with stride 1 and padding 1, using only local tensor variables and supported Triton idioms.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def pool_separable(X, Y, H: tl.constexpr, W: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)  # (B,)
    col = i % (W - 1) - 1            # (B,)
    row = (i // (W - 1)) % (H - 1) - 1   # (B,)
    plane = i // ((H - 1) * (W - 1))     # (B,)
    row_maxima = []  # Will collect four (B,) row maxima
    for r in range(4):
        in_row = row + r                  # (B,)
        row_mask = (in_row >= 0) & (in_row < H)
        vals = []
        for c in range(4):
            in_col = col + c              # (B,)
            col_mask = (in_col >= 0) & (in_col < W)
            valid = (i < TOTAL) & row_mask & col_mask
            offset = plane * H * W + in_row * W + in_col
            v = tl.load(X + offset, valid, other=float('-inf'))
            vals.append(v)
        # vals = [v0, v1, v2, v3], stack to (B, 4)
        vals_row = tl.stack(vals, axis=1)  # (B, 4)
        # Compute row max (reduce across columns)
        row_max = vals_row[:, 0]
        row_max = tl.maximum(row_max, vals_row[:, 1])
        row_max = tl.maximum(row_max, vals_row[:, 2])
        row_max = tl.maximum(row_max, vals_row[:, 3])
        row_maxima.append(row_max)
    # row_maxima: list of 4 (B,) tensors; stack to (B, 4)
    maxima = tl.stack(row_maxima, axis=1)  # (B, 4)
    # Reduce across rows (axis=1) for final window max
    acc = maxima[:, 0]
    acc = tl.maximum(acc, maxima[:, 1])
    acc = tl.maximum(acc, maxima[:, 2])
    acc = tl.maximum(acc, maxima[:, 3])
    tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    y = torch.empty((n, c, h - 1, w - 1), device=x.device, dtype=x.dtype)
    total = n * c * (h - 1) * (w - 1)
    block = 256
    grid = (triton.cdiv(total, block),)
    pool_separable[grid](x, y, h, w, total, block)
    return y
