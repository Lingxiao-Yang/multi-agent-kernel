"""
Direct 4x4 max pooling with stride 1 and padding 1.
Unrolled: all 16 masked max-updates are written explicitly (no tuple list iteration).
"""
import torch
import triton
import triton.language as tl

@triton.jit
def pool(X, Y, H: tl.constexpr, W: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    col = i % (W - 1) - 1
    row = (i // (W - 1)) % (H - 1) - 1
    plane = i // ((H - 1) * (W - 1))
    base = plane * H * W
    acc = tl.full((B,), float('-inf'), tl.float32)

    # (r, c) = (0,0)
    valid = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 0 >= 0) & (col + 0 < W)
    v = tl.load(X + base + (row + 0) * W + (col + 0), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (0,1)
    valid = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 1 >= 0) & (col + 1 < W)
    v = tl.load(X + base + (row + 0) * W + (col + 1), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (0,2)
    valid = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 2 >= 0) & (col + 2 < W)
    v = tl.load(X + base + (row + 0) * W + (col + 2), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (0,3)
    valid = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 3 >= 0) & (col + 3 < W)
    v = tl.load(X + base + (row + 0) * W + (col + 3), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (1,0)
    valid = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 0 >= 0) & (col + 0 < W)
    v = tl.load(X + base + (row + 1) * W + (col + 0), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (1,1)
    valid = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 1 >= 0) & (col + 1 < W)
    v = tl.load(X + base + (row + 1) * W + (col + 1), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (1,2)
    valid = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 2 >= 0) & (col + 2 < W)
    v = tl.load(X + base + (row + 1) * W + (col + 2), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (1,3)
    valid = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 3 >= 0) & (col + 3 < W)
    v = tl.load(X + base + (row + 1) * W + (col + 3), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (2,0)
    valid = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 0 >= 0) & (col + 0 < W)
    v = tl.load(X + base + (row + 2) * W + (col + 0), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (2,1)
    valid = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 1 >= 0) & (col + 1 < W)
    v = tl.load(X + base + (row + 2) * W + (col + 1), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (2,2)
    valid = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 2 >= 0) & (col + 2 < W)
    v = tl.load(X + base + (row + 2) * W + (col + 2), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (2,3)
    valid = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 3 >= 0) & (col + 3 < W)
    v = tl.load(X + base + (row + 2) * W + (col + 3), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (3,0)
    valid = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 0 >= 0) & (col + 0 < W)
    v = tl.load(X + base + (row + 3) * W + (col + 0), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (3,1)
    valid = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 1 >= 0) & (col + 1 < W)
    v = tl.load(X + base + (row + 3) * W + (col + 1), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (3,2)
    valid = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 2 >= 0) & (col + 2 < W)
    v = tl.load(X + base + (row + 3) * W + (col + 2), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)
    # (3,3)
    valid = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 3 >= 0) & (col + 3 < W)
    v = tl.load(X + base + (row + 3) * W + (col + 3), valid, other=float('-inf'))
    acc = tl.maximum(acc, v)

    tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    y = torch.empty((n, c, h - 1, w - 1), device=x.device, dtype=x.dtype)
    total = n * c * (h - 1) * (w - 1)
    B = 256  # Retain incumbent per-program batch size
    grid = (triton.cdiv(total, B),)
    pool[grid](x, y, h, w, total, B)
    return y
