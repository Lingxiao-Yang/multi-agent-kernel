"""
Direct 3x3 valid depthwise convolution, one output per lane, BLOCK=512.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def depthwise(
    X, W, Y,
    C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
    TOTAL: tl.constexpr, B: tl.constexpr
):
    i = tl.program_id(0) * B + tl.arange(0, B)
    ow = WIDTH - 2
    oh = H - 2
    col = i % ow
    row = (i // ow) % oh
    plane = i // (oh * ow)
    channel = plane % C
    acc = tl.full((B,), 0.0, tl.float32)
    for r in range(3):
        for c in range(3):
            v = tl.load(
                X + plane * H * WIDTH + (row + r) * WIDTH + col + c,
                i < TOTAL,
                other=0.0
            )
            w = tl.load(W + channel * 9 + r * 3 + c, i < TOTAL, other=0.0)
            acc = acc + v * w
    tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x, weight):
    n, c, h, w = x.shape
    y = torch.empty((n, c, h - 2, w - 2), device=x.device, dtype=x.dtype)
    total = n * c * (h - 2) * (w - 2)
    BLOCK = 512
    depthwise[(triton.cdiv(total, BLOCK),)](
        x, weight, y,
        c, h, w, total, BLOCK
    )
    return y
