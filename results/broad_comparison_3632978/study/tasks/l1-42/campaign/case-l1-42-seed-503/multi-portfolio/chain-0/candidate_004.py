"""
Spatially local 2D tiling for direct 4x4 max pooling (stride 1, padding 1),
with fully unrolled pooling window and careful boundary masking.
Each program computes a (BLOCK_H x BLOCK_W) output tile in (row, col) order.
"""
import torch
import triton
import triton.language as tl

BLOCK_H = 16
BLOCK_W = 16
BLOCK = BLOCK_H * BLOCK_W  # 256

@triton.jit
def pool_2dtile(X, Y, H: tl.constexpr, W: tl.constexpr, OH: tl.constexpr, OW: tl.constexpr, N: tl.constexpr, C: tl.constexpr):
    pid = tl.program_id(0)
    plane = pid // (triton.cdiv(OH, BLOCK_H) * triton.cdiv(OW, BLOCK_W))
    tile_id = pid % (triton.cdiv(OH, BLOCK_H) * triton.cdiv(OW, BLOCK_W))
    tile_row = tile_id // triton.cdiv(OW, BLOCK_W)
    tile_col = tile_id % triton.cdiv(OW, BLOCK_W)

    offs_row = tile_row * BLOCK_H + tl.arange(0, BLOCK_H)
    offs_col = tile_col * BLOCK_W + tl.arange(0, BLOCK_W)
    # Broadcast to (BLOCK_H, BLOCK_W)
    row_idx = offs_row[:, None]
    col_idx = offs_col[None, :]
    # Output index in (OH, OW)
    out_row = row_idx
    out_col = col_idx
    # Flat output index in Y
    out_offset = plane * OH * OW + out_row * OW + out_col  # shape (BLOCK_H, BLOCK_W)
    # Masks for output bounds
    mask_out = (out_row < OH) & (out_col < OW)

    # Convert output (row,col) to input (row-1,col-1) due to padding=1, stride=1
    in_row_base = out_row - 1
    in_col_base = out_col - 1

    acc = tl.full((BLOCK_H, BLOCK_W), float('-inf'), tl.float32)
    # Unrolled 4x4 pooling window
    for dr in range(4):
        for dc in range(4):
            in_row = in_row_base + dr
            in_col = in_col_base + dc
            mask_in = (in_row >= 0) & (in_row < H) & (in_col >= 0) & (in_col < W) & mask_out
            # Compute flat input offset
            in_offset = plane * H * W + in_row * W + in_col
            v = tl.load(X + in_offset, mask_in, other=float('-inf'))
            acc = tl.maximum(acc, v)
    # Store
    tl.store(Y + out_offset, acc, mask_out)

def kernel_function(x):
    n, c, h, w = x.shape
    oh = h - 1
    ow = w - 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    num_tiles_row = (oh + BLOCK_H - 1) // BLOCK_H
    num_tiles_col = (ow + BLOCK_W - 1) // BLOCK_W
    grid_z = n * c
    grid_y = num_tiles_row
    grid_x = num_tiles_col
    grid = (grid_z * grid_y * grid_x,)
    pool_2dtile[grid](x, y, h, w, oh, ow, n, c)
    return y
