"""
Tiled 2D output region per program for depthwise 3x3 valid convolution (float32).
All Triton primitives and tile-size variables are only used inside the JIT kernel.
Tile sizes TM and TN are passed as tl.constexpr kernel arguments.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_tiled(
    X, W, Y,
    N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    TM: tl.constexpr, TN: tl.constexpr
):
    pid = tl.program_id(0)
    n_tiles_h = (OH + TM - 1) // TM
    n_tiles_w = (OW + TN - 1) // TN
    programs_per_nc = n_tiles_h * n_tiles_w
    c = (pid // programs_per_nc) % C
    n = pid // (programs_per_nc * C)
    tile_index = pid % programs_per_nc
    tile_row = tile_index // n_tiles_w
    tile_col = tile_index % n_tiles_w
    row_off = tile_row * TM
    col_off = tile_col * TN
    rows = row_off + tl.arange(0, TM)
    cols = col_off + tl.arange(0, TN)
    mask_rows = rows < OH
    mask_cols = cols < OW
    X_ptr = X + n * C * H * WID + c * H * WID
    Y_ptr = Y + n * C * OH * OW + c * OH * OW
    for ti in range(TM):
        acc = tl.zeros((TN,), dtype=tl.float32)
        out_row = rows[ti]
        mask_row = mask_rows[ti]
        for kr in range(3):
            in_row = out_row + kr
            for kc in range(3):
                in_col = cols + kc
                mask = mask_cols & mask_row & (in_row < H) & (in_col < WID)
                x = tl.load(X_ptr + in_row * WID + in_col, mask, other=0.0)
                w = tl.load(W + c * 9 + kr * 3 + kc)
                acc = acc + x * w
        y_mask = mask_cols & mask_row
        tl.store(Y_ptr + out_row * OW + cols, acc, y_mask)

def kernel_function(x, weight):
    n, c, h, w = x.shape
    kh = kw = 3
    oh = h - kh + 1
    ow = w - kw + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    # Choose tile sizes (powers of two for good occupancy; tune if needed)
    TM = 8
    TN = 32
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
