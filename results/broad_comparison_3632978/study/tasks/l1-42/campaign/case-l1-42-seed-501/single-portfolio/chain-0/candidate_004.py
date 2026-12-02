"""
4x4 max pooling with stride=1, padding=1, using register tiling and reuse along output columns.
Each program instance processes TILE_W contiguous output columns in a row, reusing input loads for overlapping windows.
"""
import torch
import triton
import triton.language as tl

TILE_W = 8  # tile size along output width (columns)

@triton.jit
def pool_kernel(
    X, Y,
    H: tl.constexpr, W: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    TOTAL: tl.constexpr,
):
    pid = tl.program_id(0)
    # Each program instance processes TILE_W contiguous output columns in one row, for one plane (N*C)
    # Map pid to (plane_idx, row_idx, col_tile_idx)
    ncol_tiles = tl.cdiv(OW, TILE_W)
    plane_idx = pid // (OH * ncol_tiles)
    row_block = pid % (OH * ncol_tiles)
    row_idx = row_block // ncol_tiles
    col_tile_idx = row_block % ncol_tiles
    col_start = col_tile_idx * TILE_W

    # Compute the indices of the output elements this program instance handles
    out_cols = col_start + tl.arange(0, TILE_W)
    out_rows = tl.full((TILE_W,), row_idx, tl.int32)
    # Mask: only process output columns in bounds
    mask_out = (out_cols < OW) & (row_idx < OH)

    # Preload the minimal region of input covering all output windows we need
    # Input rows needed: row_idx - 1 + r_off, r_off in [0,1,2,3]
    # Input cols needed: col_start - 1 + c_off, c_off in [0, ..., TILE_W+2] (for 4x4 windows)
    in_row_base = row_idx - 1
    in_col_base = col_start - 1
    window_rows = 4
    window_cols = TILE_W + 3

    # For each input patch row, load the needed columns at once (with masking)
    in_patch_rows = []
    for r in range(window_rows):
        in_row = in_row_base + r
        row_mask = (in_row >= 0) & (in_row < H)
        in_cols = in_col_base + tl.arange(0, window_cols)
        col_mask = (in_cols >= 0) & (in_cols < W)
        mask = row_mask & col_mask
        # Compute global input offsets for this row
        offs = plane_idx * H * W + in_row * W + in_cols
        row_vals = tl.load(X + offs, mask, other=float('-inf'))
        in_patch_rows.append(row_vals)
    in_patch = tl.stack(tuple(in_patch_rows), axis=0)  # shape (4, TILE_W+3)

    # For each output col in tile, compute max over 4x4 window
    acc = tl.full((TILE_W,), float('-inf'), tl.float32)
    for r in range(4):
        for c in range(4):
            # For each output col j in TILE_W, the input value is in_patch[r, c+j]
            vals = tl.load(in_patch + r * window_cols + tl.arange(c, c + TILE_W))
            acc = tl.maximum(acc, vals)
    # Compute flat output indices
    out_off = plane_idx * OH * OW + row_idx * OW + out_cols
    # Only store for output elements in bounds
    tl.store(Y + out_off, acc, mask_out)


def kernel_function(x):
    n, c, h, w = x.shape
    kernel_size = 4
    stride = 1
    padding = 1
    dilation = 1
    oh = (h + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    ow = (w + 2 * padding - dilation * (kernel_size - 1) - 1) // stride + 1
    assert oh == h - 1 and ow == w - 1  # For this case
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    total = n * c * oh * ow
    nplanes = n * c
    nrow = oh
    ncol_tiles = (ow + TILE_W - 1) // TILE_W
    nprog = nplanes * nrow * ncol_tiles
    pool_kernel[(nprog,)](
        x, y,
        h, w,
        oh, ow,
        total,
        num_warps=4,
        num_stages=1
    )
    return y
