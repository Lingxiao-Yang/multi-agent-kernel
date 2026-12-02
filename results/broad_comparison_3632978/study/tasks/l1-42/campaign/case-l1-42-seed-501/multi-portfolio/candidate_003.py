"""
Direct 4x4 max pooling with stride 1 and padding 1. 4x4 window is fully unrolled: each (r, c) offset load and max is written explicitly, with masking per offset. No Python for-loops or lists are used in the kernel body.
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
    # Unrolled pooling window: 16 explicit loads/masks
    # (0,0)
    valid_00 = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 0 >= 0) & (col + 0 < W)
    v_00 = tl.load(X + plane * H * W + (row + 0) * W + col + 0, valid_00, other=float('-inf'))
    acc = tl.maximum(acc, v_00)
    # (0,1)
    valid_01 = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 1 >= 0) & (col + 1 < W)
    v_01 = tl.load(X + plane * H * W + (row + 0) * W + col + 1, valid_01, other=float('-inf'))
    acc = tl.maximum(acc, v_01)
    # (0,2)
    valid_02 = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 2 >= 0) & (col + 2 < W)
    v_02 = tl.load(X + plane * H * W + (row + 0) * W + col + 2, valid_02, other=float('-inf'))
    acc = tl.maximum(acc, v_02)
    # (0,3)
    valid_03 = (i < TOTAL) & (row + 0 >= 0) & (row + 0 < H) & (col + 3 >= 0) & (col + 3 < W)
    v_03 = tl.load(X + plane * H * W + (row + 0) * W + col + 3, valid_03, other=float('-inf'))
    acc = tl.maximum(acc, v_03)
    # (1,0)
    valid_10 = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 0 >= 0) & (col + 0 < W)
    v_10 = tl.load(X + plane * H * W + (row + 1) * W + col + 0, valid_10, other=float('-inf'))
    acc = tl.maximum(acc, v_10)
    # (1,1)
    valid_11 = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 1 >= 0) & (col + 1 < W)
    v_11 = tl.load(X + plane * H * W + (row + 1) * W + col + 1, valid_11, other=float('-inf'))
    acc = tl.maximum(acc, v_11)
    # (1,2)
    valid_12 = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 2 >= 0) & (col + 2 < W)
    v_12 = tl.load(X + plane * H * W + (row + 1) * W + col + 2, valid_12, other=float('-inf'))
    acc = tl.maximum(acc, v_12)
    # (1,3)
    valid_13 = (i < TOTAL) & (row + 1 >= 0) & (row + 1 < H) & (col + 3 >= 0) & (col + 3 < W)
    v_13 = tl.load(X + plane * H * W + (row + 1) * W + col + 3, valid_13, other=float('-inf'))
    acc = tl.maximum(acc, v_13)
    # (2,0)
    valid_20 = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 0 >= 0) & (col + 0 < W)
    v_20 = tl.load(X + plane * H * W + (row + 2) * W + col + 0, valid_20, other=float('-inf'))
    acc = tl.maximum(acc, v_20)
    # (2,1)
    valid_21 = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 1 >= 0) & (col + 1 < W)
    v_21 = tl.load(X + plane * H * W + (row + 2) * W + col + 1, valid_21, other=float('-inf'))
    acc = tl.maximum(acc, v_21)
    # (2,2)
    valid_22 = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 2 >= 0) & (col + 2 < W)
    v_22 = tl.load(X + plane * H * W + (row + 2) * W + col + 2, valid_22, other=float('-inf'))
    acc = tl.maximum(acc, v_22)
    # (2,3)
    valid_23 = (i < TOTAL) & (row + 2 >= 0) & (row + 2 < H) & (col + 3 >= 0) & (col + 3 < W)
    v_23 = tl.load(X + plane * H * W + (row + 2) * W + col + 3, valid_23, other=float('-inf'))
    acc = tl.maximum(acc, v_23)
    # (3,0)
    valid_30 = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 0 >= 0) & (col + 0 < W)
    v_30 = tl.load(X + plane * H * W + (row + 3) * W + col + 0, valid_30, other=float('-inf'))
    acc = tl.maximum(acc, v_30)
    # (3,1)
    valid_31 = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 1 >= 0) & (col + 1 < W)
    v_31 = tl.load(X + plane * H * W + (row + 3) * W + col + 1, valid_31, other=float('-inf'))
    acc = tl.maximum(acc, v_31)
    # (3,2)
    valid_32 = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 2 >= 0) & (col + 2 < W)
    v_32 = tl.load(X + plane * H * W + (row + 3) * W + col + 2, valid_32, other=float('-inf'))
    acc = tl.maximum(acc, v_32)
    # (3,3)
    valid_33 = (i < TOTAL) & (row + 3 >= 0) & (row + 3 < H) & (col + 3 >= 0) & (col + 3 < W)
    v_33 = tl.load(X + plane * H * W + (row + 3) * W + col + 3, valid_33, other=float('-inf'))
    acc = tl.maximum(acc, v_33)
    tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    y = torch.empty((n, c, h - 1, w - 1), device=x.device, dtype=x.dtype)
    total = n * c * (h - 1) * (w - 1)
    BLOCK = 256
    grid = (triton.cdiv(total, BLOCK),)
    pool[grid](x, y, h, w, total, BLOCK)
    return y
