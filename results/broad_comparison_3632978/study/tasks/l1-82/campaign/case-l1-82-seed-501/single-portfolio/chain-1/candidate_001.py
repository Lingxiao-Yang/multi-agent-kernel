"""
Spatially tiled depthwise 3x3 valid convolution using Triton. Each program covers a tile of output positions for one (n, c) pair, loading a shared input tile (with halo) into registers for reuse.
"""
import torch
import triton
import triton.language as tl

# Tile sizes: chosen to fit in register file and allow spatial reuse
BLOCK_M = 16  # output rows per program
BLOCK_N = 16  # output cols per program
KERNEL = 3
HALO = KERNEL - 1

@triton.jit
def depthwise_tiled(
    X, W, Y,
    H: tl.constexpr, WIDTH: tl.constexpr, OUT_H: tl.constexpr, OUT_W: tl.constexpr,
    C: tl.constexpr,
    BATCH: tl.constexpr,
):
    # Program index: each program does one (n, c) tile
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    # Each program loops over the output spatial positions in tiles
    for tile_row in range(0, OUT_H, BLOCK_M):
        for tile_col in range(0, OUT_W, BLOCK_N):
            # Compute actual tile size (may be truncated at boundary)
            tile_h = min(BLOCK_M, OUT_H - tile_row)
            tile_w = min(BLOCK_N, OUT_W - tile_col)
            # Shared input tile covers output tile plus halo
            win_h = tile_h + HALO
            win_w = tile_w + HALO
            # Input pointers
            x_ptr = X + pid_n * C * H * WIDTH + pid_c * H * WIDTH
            # Output pointers
            y_ptr = Y + pid_n * C * OUT_H * OUT_W + pid_c * OUT_H * OUT_W
            # Load input tile into registers (register tiling: not true shared memory, but achieves spatial reuse)
            in_rows = tl.arange(0, win_h)
            in_cols = tl.arange(0, win_w)
            # Clamp to image boundary (valid convolution: no padding, so all accesses in-bounds)
            base_row = tile_row
            base_col = tile_col
            # All positions in valid convolution are in-bounds for 3x3 kernel.
            # For safety, mask at output boundaries (shouldn't be necessary for valid conv, but keep for generality)
            mask_row = (base_row + in_rows[:, None]) < H
            mask_col = (base_col + in_cols[None, :]) < WIDTH
            # Broadcast to (win_h, win_w)
            mask_in = mask_row & mask_col
            # Compute global input indices
            g_rows = base_row + in_rows[:, None]
            g_cols = base_col + in_cols[None, :]
            input_idx = g_rows * WIDTH + g_cols
            tile_input = tl.load(x_ptr + input_idx, mask_in, other=0)
            # Output tile
            out_rows = tl.arange(0, tile_h)
            out_cols = tl.arange(0, tile_w)
            # Accumulator
            acc = tl.zeros((tile_h, tile_w), dtype=tl.float32)
            # For each position in the 3x3 kernel
            for r in range(KERNEL):
                for c in range(KERNEL):
                    w = tl.load(W + pid_c * KERNEL * KERNEL + r * KERNEL + c)
                    # Gather input tile for this offset
                    patch = tile_input[r:r+tile_h, c:c+tile_w]
                    acc += patch * w
            # Store output tile
            # Compute output indices
            o_rows = base_row + out_rows[:, None]
            o_cols = base_col + out_cols[None, :]
            out_mask = (o_rows < OUT_H) & (o_cols < OUT_W)
            y_idx = o_rows * OUT_W + o_cols
            tl.store(y_ptr + y_idx, acc, out_mask)


def kernel_function(x, weight):
    n, c, h, w = x.shape
    out_h = h - 2
    out_w = w - 2
    y = torch.empty((n, c, out_h, out_w), device=x.device, dtype=x.dtype)
    # Grid: one program per (n, c)
    grid = (n, c)
    depthwise_tiled[grid](
        x, weight, y,
        h, w, out_h, out_w,
        c, n
    )
    return y
