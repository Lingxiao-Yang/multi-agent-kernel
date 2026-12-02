"""
Direct 4x4 max pooling with stride 1 and padding 1, with software pipelined two-row unrolled window loads and reduction per output.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def pool_pipelined(X, Y, H: tl.constexpr, W: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    col = i % (W - 1) - 1
    row = (i // (W - 1)) % (H - 1) - 1
    plane = i // ((H - 1) * (W - 1))

    acc = tl.full((B,), float('-inf'), tl.float32)
    # Unroll window loading two rows at a time
    for rr in (0, 2):  # rr=0 and rr=2
        # For each of these rows, load 4 elements per output
        max_rows = tl.full((B, 2), float('-inf'), tl.float32)  # (B,2) for two rows
        for r_off in range(2):
            r = rr + r_off  # r in {0,1} or {2,3}
            in_row = row + r
            row_mask = (in_row >= 0) & (in_row < H)
            vals = tl.full((B, 4), float('-inf'), tl.float32)  # (B,4) for a row
            for c in range(4):
                in_col = col + c
                col_mask = (in_col >= 0) & (in_col < W)
                valid = (i < TOTAL) & row_mask & col_mask
                off = plane * H * W + in_row * W + in_col
                v = tl.load(X + off, valid, other=float('-inf'))
                vals[:, c] = v
            # Max over the 4 elements in this row
            row_max = vals[:, 0]
            row_max = tl.maximum(row_max, vals[:, 1])
            row_max = tl.maximum(row_max, vals[:, 2])
            row_max = tl.maximum(row_max, vals[:, 3])
            max_rows[:, r_off] = row_max
        # Now max across the two rows
        row_pair_max = tl.maximum(max_rows[:, 0], max_rows[:, 1])
        # Combine with overall accumulator
        acc = tl.maximum(acc, row_pair_max)
    tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    y = torch.empty((n, c, h - 1, w - 1), device=x.device, dtype=x.dtype)
    total = n * c * (h - 1) * (w - 1)
    block = 256
    grid = (triton.cdiv(total, block),)
    pool_pipelined[grid](x, y, h, w, total, block)
    return y
