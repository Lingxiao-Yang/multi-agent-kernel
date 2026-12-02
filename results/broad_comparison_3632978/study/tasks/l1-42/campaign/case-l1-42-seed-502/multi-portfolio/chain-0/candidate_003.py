"""
Direct 4x4 max pooling with stride 1 and padding 1.
Unroll the inner 4x4 pooling loops for reduced loop overhead and increased ILP.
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
    # Unroll r in 0..3, c in 0..3
    for r, c in [
        (0,0),(0,1),(0,2),(0,3),
        (1,0),(1,1),(1,2),(1,3),
        (2,0),(2,1),(2,2),(2,3),
        (3,0),(3,1),(3,2),(3,3)
    ]:
        valid = (i < TOTAL) & (row + r >= 0) & (row + r < H) & (col + c >= 0) & (col + c < W)
        v = tl.load(X + base + (row + r) * W + (col + c), valid, other=float('-inf'))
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
