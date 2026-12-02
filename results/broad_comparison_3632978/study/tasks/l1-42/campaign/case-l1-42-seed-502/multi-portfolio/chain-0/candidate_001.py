"""
Direct 4x4 max pooling with stride 1 and padding 1.
Increased per-program batch size B from 256 to 1024 as per optimization plan.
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
    for r in range(4):
        for c in range(4):
            valid = (i < TOTAL) & (row + r >= 0) & (row + r < H) & (col + c >= 0) & (col + c < W)
            v = tl.load(X + plane * H * W + (row + r) * W + col + c, valid, other=float('-inf'))
            acc = tl.maximum(acc, v)
    tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    y = torch.empty((n, c, h - 1, w - 1), device=x.device, dtype=x.dtype)
    total = n * c * (h - 1) * (w - 1)
    B = 1024  # Increased batch size per program instance
    grid = (triton.cdiv(total, B),)
    pool[grid](x, y, h, w, total, B)
    return y
