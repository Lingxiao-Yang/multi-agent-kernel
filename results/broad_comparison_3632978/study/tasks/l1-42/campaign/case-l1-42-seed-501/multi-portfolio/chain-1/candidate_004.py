"""Direct 2D max pooling with output tiling (TILE_H x TILE_W per program) for better memory locality."""
import torch
import triton
import triton.language as tl

TILE_H = 8  # Tile height: 8 rows per program
TILE_W = 32 # Tile width: 32 columns per program
KERNEL = 4
STRIDE = 1
PADDING = 1
DILATION = 1

@triton.jit
def pool2d_tiled(X, Y, H: tl.constexpr, W: tl.constexpr,
                 OH: tl.constexpr, OW: tl.constexpr,
                 NC: tl.constexpr):
    """
    Each program computes a TILE_H x TILE_W tile of the output.
    """
    tile_row = tl.program_id(0)
    tile_col = tl.program_id(1)
    plane = tl.program_id(2)

    out_row = tile_row * TILE_H + tl.arange(0, TILE_H)
    out_col = tile_col * TILE_W + tl.arange(0, TILE_W)
    # Output index: Y[plane, out_row, out_col]
    # plane in [0, N*C)

    # Allocate accumulator: (TILE_H, TILE_W)
    acc = tl.full((TILE_H, TILE_W), float('-inf'), tl.float32)

    for kr in range(KERNEL):
        in_row = out_row * STRIDE - PADDING + kr * DILATION
        row_mask = (in_row >= 0) & (in_row < H)
        for kc in range(KERNEL):
            in_col = out_col * STRIDE - PADDING + kc * DILATION
            col_mask = (in_col >= 0) & (in_col < W)
            # Broadcast masks to (TILE_H, TILE_W)
            mask = row_mask[:, None] & col_mask[None, :]
            # Compute input index for each (r, c) in tile
            # idx = plane * H * W + in_row * W + in_col
            r_idx = in_row[:, None]
            c_idx = in_col[None, :]
            # Each (r, c) loads X[plane, r_idx, c_idx] if mask
            idx = plane * H * W + r_idx * W + c_idx
            v = tl.load(X + idx, mask, other=float('-inf'))
            acc = tl.maximum(acc, v)
    # Output mask: out_row < OH, out_col < OW
    out_mask = (out_row[:, None] < OH) & (out_col[None, :] < OW)
    # Store results
    out_idx = plane * OH * OW + out_row[:, None] * OW + out_col[None, :]
    tl.store(Y + out_idx, acc, out_mask)


def kernel_function(x):
    # x: (n, c, h, w)
    n, c, h, w = x.shape
    oh = (h + 2 * PADDING - DILATION * (KERNEL - 1) - 1) // STRIDE + 1
    ow = (w + 2 * PADDING - DILATION * (KERNEL - 1) - 1) // STRIDE + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    grid0 = (triton.cdiv(oh, TILE_H), triton.cdiv(ow, TILE_W), n * c)
    pool2d_tiled[grid0](x, y, h, w, oh, ow, n * c)
    return y
