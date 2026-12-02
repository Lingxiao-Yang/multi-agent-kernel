"""
Tiled 2D output region per program for depthwise 3x3 valid convolution (float32).
Each program computes a (TM x TN) block of outputs for a single (batch, channel).
All Triton primitives and tile-size variables are used only within the JIT kernel,
and all shape-dependent parameters are passed as tl.constexpr.
"""
import torch
import triton
import triton.language as tl

# Tile sizes: Tune as needed for register/occupancy tradeoff
TM = 8  # rows per program
TN = 32 # cols per program

@triton.jit
def depthwise_tiled(
    X, W, Y,
    N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    TM: tl.constexpr, TN: tl.constexpr
):
    pid = tl.program_id(0)
    n_tiles_h = (OH + TM - 1) // TM
    n_tiles_w = (OW + TN - 1) // TN
    programs_per_img = C * n_tiles_h * n_tiles_w
    n = pid // programs_per_img
    rem = pid % programs_per_img
    c = rem // (n_tiles_h * n_tiles_w)
    tile_id = rem % (n_tiles_h * n_tiles_w)
    tile_row = tile_id // n_tiles_w
    tile_col = tile_id % n_tiles_w
    row_off = tile_row * TM
    col_off = tile_col * TN

    # Compute coordinates for this tile
    rows = row_off + tl.arange(0, TM)
    cols = col_off + tl.arange(0, TN)
    mask_rows = rows < OH
    mask_cols = cols < OW

    # Get input/output pointer for this (n, c)
    X_ptr = X + n * C * H * WIDTH + c * H * WIDTH
    Y_ptr = Y + n * C * OH * OW + c * OH * OW
    # For each output in tile, compute convolution
    for ti in range(TM):
        acc = tl.zeros((TN,), dtype=tl.float32)
        out_row = rows[ti]
        in_row = out_row
        mask_row = mask_rows[ti]
        for r in range(3):
            in_r = in_row + r
            for c_k in range(3):
                in_c = cols + c_k
                in_mask = mask_cols & mask_row & (in_r < H) & (in_c < WIDTH)
                x = tl.load(X_ptr + in_r * WIDTH + in_c, in_mask, other=0.0)
                w = tl.load(W + c * 9 + r * 3 + c_k)
                acc = acc + x * w
        # Store output
        y_mask = mask_cols & mask_row
        tl.store(Y_ptr + out_row * OW + cols, acc, y_mask)


def kernel_function(x, weight):
    n, c, h, w = x.shape
    kh = kw = 3
    oh = h - kh + 1
    ow = w - kw + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    # Grid shape: one program per (batch, channel, tile_row, tile_col)
    num_tiles_h = (oh + TM - 1) // TM
    num_tiles_w = (ow + TN - 1) // TN
    grid = (n * c * num_tiles_h * num_tiles_w,)
    depthwise_tiled[grid](
        x, weight, y,
        n, c, h, w,
        oh, ow,
        TM, TN
    )
    return y
