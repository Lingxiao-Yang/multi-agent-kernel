"""
Tiled 4x4 max pooling with stride 1 and padding 1. Each Triton program computes an (8x8) output tile, reusing input windows in registers for improved locality.
"""
import torch
import triton
import triton.language as tl

TILE_H = 8  # tile height (output rows per program)
TILE_W = 8  # tile width (output cols per program)

@triton.jit
def pool(X, Y, H: tl.constexpr, W: tl.constexpr, OH: tl.constexpr, OW: tl.constexpr, TILE_H: tl.constexpr, TILE_W: tl.constexpr):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    plane = tl.program_id(2)  # n * c flat
    out_row_off = pid_h * TILE_H
    out_col_off = pid_w * TILE_W

    # For each output in the tile, compute its (row, col)
    out_rows = out_row_off + tl.arange(0, TILE_H)
    out_cols = out_col_off + tl.arange(0, TILE_W)

    # Compute input region needed: from min_row-1 to max_row+2, min_col-1 to max_col+2 (4x4 window per output)
    in_rows = out_rows[:, None] + tl.arange(0, 4)[None, :] - 1  # (TILE_H, 4)
    in_cols = out_cols[None, :] + tl.arange(0, 4)[:, None] - 1  # (4, TILE_W)

    # Flatten for loads
    in_rows_flat = in_rows.reshape(-1)  # (TILE_H*4,)
    in_cols_flat = in_cols.reshape(-1)  # (4*TILE_W,)

    # We'll process each output[y, x] in the tile individually, but load all needed input points
    # For each output position (i,j) in the tile, gather its 4x4 input window
    # To enable reuse, for each output (i,j):
    #   input_rows = out_rows[i] + r - 1
    #   input_cols = out_cols[j] + c - 1
    #   for r in 0..3, c in 0..3
    # We'll loop over the TILE_H and TILE_W dimensions.

    acc = tl.full((TILE_H, TILE_W), float('-inf'), tl.float32)
    for kr in range(4):
        for kc in range(4):
            # For each output in tile, compute input idx
            cur_rows = out_rows + kr
            cur_cols = out_cols + kc
            # input mask: only load if within input tensor bounds
            mask_out = (out_rows[:,None] < OH) & (out_cols[None,:] < OW)
            mask_in = (cur_rows[:,None] >= 0) & (cur_rows[:,None] < H) & (cur_cols[None,:] >= 0) & (cur_cols[None,:] < W) & mask_out
            # Compute input memory offsets
            off_in = plane * H * W + cur_rows[:,None] * W + cur_cols[None,:]
            v = tl.load(X + off_in, mask_in, other=float('-inf'))
            acc = tl.where(mask_in, tl.maximum(acc, v), acc)
    # Write results for valid output positions
    out_off = plane * OH * OW + out_rows[:,None] * OW + out_cols[None,:]
    mask = (out_rows[:,None] < OH) & (out_cols[None,:] < OW)
    tl.store(Y + out_off, acc, mask)

def kernel_function(x):
    n, c, h, w = x.shape
    oh = h - 1
    ow = w - 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    grid_h = (oh + TILE_H - 1) // TILE_H
    grid_w = (ow + TILE_W - 1) // TILE_W
    grid = (grid_h, grid_w, n * c)
    pool[grid](x, y, h, w, oh, ow, TILE_H, TILE_W)
    return y
