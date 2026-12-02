"""Direct 4x4 max pooling with stride 1 and padding 1, split each block (B=256) into two subtiles of 128 outputs processed serially to reduce register pressure."""
import torch
import triton
import triton.language as tl

@triton.jit
def pool(
    X, Y,
    H: tl.constexpr, W: tl.constexpr,
    TOTAL: tl.constexpr, B: tl.constexpr, SUB_B: tl.constexpr
):
    pid = tl.program_id(0)
    block_start = pid * B
    for subtile in range(2):
        i = block_start + subtile * SUB_B + tl.arange(0, SUB_B)
        col = i % (W - 1) - 1
        row = (i // (W - 1)) % (H - 1) - 1
        plane = i // ((H - 1) * (W - 1))
        acc = tl.full((SUB_B,), float('-inf'), tl.float32)
        for r in range(4):
            for c in range(4):
                valid = (
                    (i < TOTAL) &
                    (row + r >= 0) & (row + r < H) &
                    (col + c >= 0) & (col + c < W)
                )
                src_offset = plane * H * W + (row + r) * W + (col + c)
                v = tl.load(X + src_offset, valid, other=float('-inf'))
                acc = tl.maximum(acc, v)
        tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    y = torch.empty((n, c, h - 1, w - 1), device=x.device, dtype=x.dtype)
    total = n * c * (h - 1) * (w - 1)
    B = 256
    SUB_B = 128
    ngrid = triton.cdiv(total, B)
    pool[(ngrid,)](x, y, h, w, total, B, SUB_B)
    return y
