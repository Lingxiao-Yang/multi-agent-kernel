"""
Direct 4x4 max pooling with stride 1 and padding 1. Fully unrolled window. Launch uses a 2D grid: grid_x = N*C (planes), grid_y = ceil((H-1)*(W-1)/BLOCK) (spatial slices per plane). Each program instance covers BLOCK outputs for a single plane. Output coverage and masking are preserved.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def pool(X, Y, H: tl.constexpr, W: tl.constexpr, HW: tl.constexpr, BLOCK: tl.constexpr):
    plane = tl.program_id(0)
    blk = tl.program_id(1)
    offs = blk * BLOCK + tl.arange(0, BLOCK)
    # row-major spatial offsets in this plane
    row = offs // (W - 1)
    col = offs % (W - 1)
    acc = tl.full((BLOCK,), float('-inf'), tl.float32)
    for r in range(4):
        for c in range(4):
            rr = row + r - 1
            cc = col + c - 1
            valid = (offs < HW) & (rr >= 0) & (rr < H) & (cc >= 0) & (cc < W)
            v = tl.load(X + plane * H * W + rr * W + cc, valid, other=float('-inf'))
            acc = tl.maximum(acc, v)
    out_ptr = Y + plane * (H - 1) * (W - 1) + offs
    tl.store(out_ptr, acc, offs < HW)

def kernel_function(x):
    n, c, h, w = x.shape
    BLOCK = 256
    planes = n * c
    hw = (h - 1) * (w - 1)
    grid = (planes, triton.cdiv(hw, BLOCK))
    y = torch.empty((n, c, h - 1, w - 1), device=x.device, dtype=x.dtype)
    pool[grid](x, y, h, w, hw, BLOCK)
    return y
