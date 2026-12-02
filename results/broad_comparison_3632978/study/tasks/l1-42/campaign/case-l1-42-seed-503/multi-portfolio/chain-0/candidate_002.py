"""
Direct 4x4 max pooling with stride 1 and padding 1.
Unroll the 4x4 pooling window for lower loop overhead.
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
    acc = tl.full((B,), float('-inf'), tl.float32)
    # Unroll r=0..3, c=0..3
    for r in range(4):
        for c in range(4):
            valid = (i < TOTAL)
            rr = row + r
            cc = col + c
            valid = valid & (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            v = tl.load(X + plane * H * W + rr * W + cc, valid, other=float('-inf'))
            acc = tl.maximum(acc, v)
    tl.store(Y + i, acc, i < TOTAL)

def pool_unrolled(X, Y, H: tl.constexpr, W: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    col = i % (W - 1) - 1
    row = (i // (W - 1)) % (H - 1) - 1
    plane = i // ((H - 1) * (W - 1))
    acc = tl.full((B,), float('-inf'), tl.float32)
    # Fully unrolled 16 loads and maxima
    # r=0, c=0
    valid0 = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 0 >= 0) & (col + 0 < W)
    v0 = tl.load(X + plane * H * W + (row + 0) * W + (col + 0), valid0, other=float('-inf'))
    acc = tl.maximum(acc, v0)
    # r=0, c=1
    valid1 = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 1 >= 0) & (col + 1 < W)
    v1 = tl.load(X + plane * H * W + (row + 0) * W + (col + 1), valid1, other=float('-inf'))
    acc = tl.maximum(acc, v1)
    # r=0, c=2
    valid2 = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 2 >= 0) & (col + 2 < W)
    v2 = tl.load(X + plane * H * W + (row + 0) * W + (col + 2), valid2, other=float('-inf'))
    acc = tl.maximum(acc, v2)
    # r=0, c=3
    valid3 = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 3 >= 0) & (col + 3 < W)
    v3 = tl.load(X + plane * H * W + (row + 0) * W + (col + 3), valid3, other=float('-inf'))
    acc = tl.maximum(acc, v3)
    # r=1, c=0
    valid4 = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 0 >= 0) & (col + 0 < W)
    v4 = tl.load(X + plane * H * W + (row + 1) * W + (col + 0), valid4, other=float('-inf'))
    acc = tl.maximum(acc, v4)
    # r=1, c=1
    valid5 = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 1 >= 0) & (col + 1 < W)
    v5 = tl.load(X + plane * H * W + (row + 1) * W + (col + 1), valid5, other=float('-inf'))
    acc = tl.maximum(acc, v5)
    # r=1, c=2
    valid6 = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 2 >= 0) & (col + 2 < W)
    v6 = tl.load(X + plane * H * W + (row + 1) * W + (col + 2), valid6, other=float('-inf'))
    acc = tl.maximum(acc, v6)
    # r=1, c=3
    valid7 = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 3 >= 0) & (col + 3 < W)
    v7 = tl.load(X + plane * H * W + (row + 1) * W + (col + 3), valid7, other=float('-inf'))
    acc = tl.maximum(acc, v7)
    # r=2, c=0
    valid8 = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 0 >= 0) & (col + 0 < W)
    v8 = tl.load(X + plane * H * W + (row + 2) * W + (col + 0), valid8, other=float('-inf'))
    acc = tl.maximum(acc, v8)
    # r=2, c=1
    valid9 = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 1 >= 0) & (col + 1 < W)
    v9 = tl.load(X + plane * H * W + (row + 2) * W + (col + 1), valid9, other=float('-inf'))
    acc = tl.maximum(acc, v9)
    # r=2, c=2
    valid10 = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 2 >= 0) & (col + 2 < W)
    v10 = tl.load(X + plane * H * W + (row + 2) * W + (col + 2), valid10, other=float('-inf'))
    acc = tl.maximum(acc, v10)
    # r=2, c=3
    valid11 = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 3 >= 0) & (col + 3 < W)
    v11 = tl.load(X + plane * H * W + (row + 2) * W + (col + 3), valid11, other=float('-inf'))
    acc = tl.maximum(acc, v11)
    # r=3, c=0
    valid12 = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 0 >= 0) & (col + 0 < W)
    v12 = tl.load(X + plane * H * W + (row + 3) * W + (col + 0), valid12, other=float('-inf'))
    acc = tl.maximum(acc, v12)
    # r=3, c=1
    valid13 = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 1 >= 0) & (col + 1 < W)
    v13 = tl.load(X + plane * H * W + (row + 3) * W + (col + 1), valid13, other=float('-inf'))
    acc = tl.maximum(acc, v13)
    # r=3, c=2
    valid14 = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 2 >= 0) & (col + 2 < W)
    v14 = tl.load(X + plane * H * W + (row + 3) * W + (col + 2), valid14, other=float('-inf'))
    acc = tl.maximum(acc, v14)
    # r=3, c=3
    valid15 = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 3 >= 0) & (col + 3 < W)
    v15 = tl.load(X + plane * H * W + (row + 3) * W + (col + 3), valid15, other=float('-inf'))
    acc = tl.maximum(acc, v15)
    tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    y = torch.empty((n, c, h - 1, w - 1), device=x.device, dtype=x.dtype)
    total = n * c * (h - 1) * (w - 1)
    pool_unrolled[(triton.cdiv(total, 256),)](x, y, h, w, total, 256)
    return y
