"""
Direct 4x4 max pooling with stride=1, padding=1, dilation=1, explicit window unrolling.
Each output is computed by unrolling all 16 elements of its input window.
No shape broadcasting errors; every tl.load is (B,) using explicit pointer construction and masking.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def pool(X, Y, H: tl.constexpr, W: tl.constexpr, H_OUT: tl.constexpr, W_OUT: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    w_out = i % W_OUT
    h_out = (i // W_OUT) % H_OUT
    plane = i // (H_OUT * W_OUT)
    # Input window anchor (top-left of pooling window)
    h_in0 = h_out - 1
    w_in0 = w_out - 1
    acc = tl.full((B,), float('-inf'), tl.float32)
    for r in range(4):
        h_idx = h_in0 + r
        row_in = (h_idx >= 0) & (h_idx < H)
        for c in range(4):
            w_idx = w_in0 + c
            col_in = (w_idx >= 0) & (w_idx < W)
            valid = (i < TOTAL) & row_in & col_in
            ptr = X + plane * H * W + h_idx * W + w_idx
            v = tl.load(ptr, valid, other=float('-inf'))
            acc = tl.maximum(acc, v)
    tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    H_OUT = h - 1
    W_OUT = w - 1
    y = torch.empty((n, c, H_OUT, W_OUT), device=x.device, dtype=x.dtype)
    total = n * c * H_OUT * W_OUT
    BLOCK = 256
    grid = (triton.cdiv(total, BLOCK),)
    pool[grid](x, y, h, w, H_OUT, W_OUT, total, BLOCK)
    return y
