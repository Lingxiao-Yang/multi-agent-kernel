"""
Tiled 4x4 max pooling with stride 1 and padding 1. Each Triton program computes an (8x8) output tile, reusing input windows in registers for improved locality. All tile shapes and reductions are constexpr, power-of-two, and all masking is preserved.
"""
import torch
import triton
import triton.language as tl

TILE_H = 8  # tile height (output rows per program, power of two)
TILE_W = 8  # tile width (output cols per program, power of two)
KERNEL = 4  # pooling kernel size (4x4)
STRIDE = 1
PADDING = 1

@triton.jit
def pool(
    X, Y,
    H: tl.constexpr, W: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    TILE_H: tl.constexpr, TILE_W: tl.constexpr,
    KERNEL: tl.constexpr, STRIDE: tl.constexpr, PADDING: tl.constexpr
):
    pid_h = tl.program_id(0)
    pid_w = tl.program_id(1)
    plane = tl.program_id(2)  # n * c flat
    out_row_off = pid_h * TILE_H
    out_col_off = pid_w * TILE_W

    # Compute output row/col indices for this tile
    out_rows = out_row_off + tl.arange(0, TILE_H)
    out_cols = out_col_off + tl.arange(0, TILE_W)

    # Prepare accumulator: (TILE_H, TILE_W)
    acc = tl.full((TILE_H, TILE_W), float('-inf'), tl.float32)

    # For each kr/kc in kernel window
    for kr in range(KERNEL):
        for kc in range(KERNEL):
            # Compute input coords for this kernel offset
            in_rows = out_rows + kr - PADDING
            in_cols = out_cols + kc - PADDING
            mask_out_row = (out_rows >= 0) & (out_rows < OH)
            mask_out_col = (out_cols >= 0) & (out_cols < OW)
            mask_out = mask_out_row[:, None] & mask_out_col[None, :]
            # Only load if input indices are within bounds and output indices are valid
            mask_in_row = (in_rows >= 0) & (in_rows < H)
            mask_in_col = (in_cols >= 0) & (in_cols < W)
            mask_in = mask_in_row[:, None] & mask_in_col[None, :] & mask_out
            # Compute input memory offsets
            # X shape: (N*C, H, W) flattened
            off_in = plane * H * W + in_rows[:, None] * W + in_cols[None, :]
            v = tl.load(X + off_in, mask_in, other=float('-inf'))
            acc = tl.where(mask_in, tl.maximum(acc, v), acc)
    # Compute output memory offsets
    out_off = plane * OH * OW + out_rows[:, None] * OW + out_cols[None, :]
    mask_store = (out_rows[:, None] < OH) & (out_cols[None, :] < OW)
    tl.store(Y + out_off, acc, mask_store)

def kernel_function(x):
    n, c, h, w = x.shape
    oh = h - KERNEL + 2 * PADDING // STRIDE + 1 - 1  # h - 1 when stride=1, k=4, p=1
    ow = w - KERNEL + 2 * PADDING // STRIDE + 1 - 1
    # For the problem case: h-1, w-1
    oh = h - 1
    ow = w - 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    grid_h = (oh + TILE_H - 1) // TILE_H
    grid_w = (ow + TILE_W - 1) // TILE_W
    grid = (grid_h, grid_w, n * c)
    pool[grid](
        x, y,
        h, w, oh, ow,
        TILE_H, TILE_W, KERNEL, STRIDE, PADDING
    )
    return y
