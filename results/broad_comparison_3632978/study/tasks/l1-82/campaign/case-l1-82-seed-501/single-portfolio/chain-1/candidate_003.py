"""
Spatially tiled depthwise 3x3 valid convolution using Triton. Each program covers a tile of output positions for one (n, c) pair, loading a shared input tile (with halo) into registers for reuse. All accumulation is elementwise and masked; no device-side slice assignments.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_tiled(
    X, W, Y,
    H: tl.constexpr, WIDTH: tl.constexpr, OUT_H: tl.constexpr, OUT_W: tl.constexpr,
    C: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, KERNEL: tl.constexpr
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    HALO = KERNEL - 1
    # Loop over output in tiles
    for tile_row in range(0, OUT_H, BLOCK_M):
        for tile_col in range(0, OUT_W, BLOCK_N):
            # Actual tile size (truncate at boundaries)
            tile_h = tl.minimum(BLOCK_M, OUT_H - tile_row)
            tile_w = tl.minimum(BLOCK_N, OUT_W - tile_col)
            win_h = tile_h + HALO
            win_w = tile_w + HALO
            # Input and output pointers
            x_ptr = X + pid_n * C * H * WIDTH + pid_c * H * WIDTH
            y_ptr = Y + pid_n * C * OUT_H * OUT_W + pid_c * OUT_H * OUT_W
            # Input tile indices
            in_rows = tl.arange(0, win_h)
            in_cols = tl.arange(0, win_w)
            base_row = tile_row
            base_col = tile_col
            g_rows = base_row + in_rows[:, None]  # (win_h, 1)
            g_cols = base_col + in_cols[None, :]  # (1, win_w)
            mask_row = g_rows < H
            mask_col = g_cols < WIDTH
            mask_in = mask_row & mask_col
            input_idx = g_rows * WIDTH + g_cols  # (win_h, win_w)
            tile_input = tl.load(x_ptr + input_idx, mask_in, other=0.0)
            # Output tile indices
            out_rows = tl.arange(0, BLOCK_M)
            out_cols = tl.arange(0, BLOCK_N)
            o_rows = base_row + out_rows[:, None]  # (BLOCK_M, 1)
            o_cols = base_col + out_cols[None, :]  # (1, BLOCK_N)
            out_mask = (o_rows < OUT_H) & (o_cols < OUT_W)
            acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
            for r in range(KERNEL):
                for c in range(KERNEL):
                    w = tl.load(W + pid_c * KERNEL * KERNEL + r * KERNEL + c)
                    # Extract patch of shape (BLOCK_M, BLOCK_N), zeroing if outside the valid tile
                    patch_rows = r + out_rows[:tile_h]  # (tile_h,)
                    patch_cols = c + out_cols[:tile_w]  # (tile_w,)
                    mask_patch = (patch_rows[:, None] < win_h) & (patch_cols[None, :] < win_w)
                    patch = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
                    # Only load real patch for valid tile_h, tile_w
                    if tile_h > 0 and tile_w > 0:
                        # The main patch region: pick valid region from tile_input
                        sub_patch = tile_input[patch_rows[:, None], patch_cols[None, :]]  # (tile_h, tile_w)
                        patch = tl.where(mask_patch, tl.pad(sub_patch, ((0, BLOCK_M-tile_h), (0, BLOCK_N-tile_w)), 0.0), 0.0)
                    acc = acc + tl.where(mask_patch, patch * w, 0.0)
            # Store output tile
            y_idx = o_rows * OUT_W + o_cols
            tl.store(y_ptr + y_idx, tl.where(out_mask, acc, 0.0), out_mask)

def kernel_function(x, weight):
    n, c, h, w = x.shape
    out_h = h - 2
    out_w = w - 2
    y = torch.empty((n, c, out_h, out_w), device=x.device, dtype=x.dtype)
    BLOCK_M = 16
    BLOCK_N = 16
    KERNEL = 3
    grid = (n, c)
    depthwise_tiled[grid](
        x, weight, y,
        h, w, out_h, out_w,
        c,
        BLOCK_M, BLOCK_N, KERNEL
    )
    return y
