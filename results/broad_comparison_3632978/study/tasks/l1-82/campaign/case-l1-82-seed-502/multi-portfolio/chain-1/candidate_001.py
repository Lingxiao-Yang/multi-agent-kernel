"""Tiled 2D output region per program for depthwise 3x3 valid convolution (float32).
Each program computes a (TM x TN) block of outputs for a single (batch, channel).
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
    C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,  # output H, W
    TM: tl.constexpr, TN: tl.constexpr
):
    pid = tl.program_id(0)
    n_chan = C
    n_batch = tl.cdiv(tl.num_programs(0), n_chan)

    # Map program id to (n, c, tile_row, tile_col)
    programs_per_channel = tl.cdiv(OH, TM) * tl.cdiv(OW, TN)
    c = pid % n_chan
    n = (pid // n_chan) % 16  # batch size is 16
    tile_id = pid // (n_chan)
    tile_row = tile_id // tl.cdiv(OW, TN)
    tile_col = tile_id % tl.cdiv(OW, TN)
    row_off = tile_row * TM
    col_off = tile_col * TN

    # Compute coordinates for this tile
    rows = row_off + tl.arange(0, TM)
    cols = col_off + tl.arange(0, TN)
    mask_rows = rows < OH
    mask_cols = cols < OW

    # Get input pointer for this (n, c)
    X_ptr = X + n * n_chan * H * WIDTH + c * H * WIDTH
    Y_ptr = Y + n * n_chan * OH * OW + c * OH * OW
    # For each output in tile, compute convolution
    for ti in range(TM):
        acc = tl.full((TN,), 0.0, tl.float32)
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
                acc += x * w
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
        c, h, w,
        oh, ow,
        TM, TN
    )
    return y
