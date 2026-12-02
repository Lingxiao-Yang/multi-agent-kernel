"""
Spatially-tiled depthwise 3x3 valid convolution with halo input reuse.
Each program computes a 16x16 output tile for one (batch, channel).
Input tile (18x18) is loaded into a program-local buffer for reuse.
"""
import torch
import triton
import triton.language as tl

BLOCK_M = 16  # output tile rows
BLOCK_N = 16  # output tile cols
HALO = 1      # for 3x3 kernel, 1-pixel halo
K = 3         # kernel size

@triton.jit
def depthwise_tiled(
    X, W, Y,
    H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    C: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid = tl.program_id(0)  # [B, C, tiles_h, tiles_w]
    batch = tl.program_id(1)
    channel = tl.program_id(2)
    tile_row = tl.program_id(3)
    tile_col = tl.program_id(4)

    # Compute start positions
    row_o = tile_row * BLOCK_M
    col_o = tile_col * BLOCK_N
    # Clamp: only within output bounds
    valid_m = tl.minimum(BLOCK_M, OH - row_o)
    valid_n = tl.minimum(BLOCK_N, OW - col_o)

    # Input tile covers output tile + halo
    row_i = row_o
    col_i = col_o
    # Input tile shape
    tile_h = valid_m + 2 * HALO
    tile_w = valid_n + 2 * HALO
    # But always load full BLOCK_M+2, BLOCK_N+2 to avoid divergent registers
    TILE_H = BLOCK_M + 2 * HALO
    TILE_W = BLOCK_N + 2 * HALO

    # Allocate tile buffer: (TILE_H, TILE_W)
    in_tile = tl.zeros((TILE_H, TILE_W), dtype=tl.float32)

    # Global input address for this (batch, channel)
    off_in = (
        batch * C * H * WID + channel * H * WID
    )

    # Load input tile with masking
    for ti in range(TILE_H):
        for tj in range(TILE_W):
            global_r = row_i + ti - HALO
            global_c = col_i + tj - HALO
            mask = (global_r >= 0) & (global_r < H) & (global_c >= 0) & (global_c < WID)
            val = tl.load(X + off_in + global_r * WID + global_c, mask, other=0.0)
            in_tile[ti, tj] = val

    # Load weights for this channel
    w = tl.zeros((K, K), dtype=tl.float32)
    for r in range(K):
        for c_ in range(K):
            w[r, c_] = tl.load(W + channel * K * K + r * K + c_)

    # Compute output tile
    for mi in range(valid_m):
        for ni in range(valid_n):
            acc = 0.0
            for r in range(K):
                for c_ in range(K):
                    acc += in_tile[mi + r, ni + c_] * w[r, c_]
            # Store output
            out_r = row_o + mi
            out_c = col_o + ni
            off_out = (batch * C * OH * OW + channel * OH * OW + out_r * OW + out_c)
            tl.store(Y + off_out, acc)


def kernel_function(x, weight):
    """
    x: (N, C, H, W)
    weight: (C, 3, 3) flattened
    output: (N, C, H-2, W-2)
    """
    n, c, h, w = x.shape
    oh = h - 2
    ow = w - 2
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    # Tiles per output plane
    tiles_h = (oh + BLOCK_M - 1) // BLOCK_M
    tiles_w = (ow + BLOCK_N - 1) // BLOCK_N
    grid = (1, n, c, tiles_h, tiles_w)
    depthwise_tiled[grid](
        x, weight, y,
        h, w, oh, ow, c,
        BLOCK_M, BLOCK_N
    )
    return y
