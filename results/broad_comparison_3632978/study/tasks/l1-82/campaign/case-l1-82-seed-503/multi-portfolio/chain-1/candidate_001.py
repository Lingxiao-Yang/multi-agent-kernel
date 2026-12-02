"""
Triton kernel for depthwise 3x3 convolution with spatial tiling and shared-memory input reuse (halo loading).
Each program instance computes a tile of outputs in (row, col) for a single (batch, channel).
"""
import torch
import triton
import triton.language as tl

# Tune these for occupancy and shared memory limits
BLOCK_H = 16  # Tile height in output rows
BLOCK_W = 32  # Tile width in output cols
KERNEL = 3    # Kernel size (fixed to 3 here; can be generalized)

@triton.jit
def depthwise_tiled(
    X_ptr,          # input tensor, [N, C, H, W]
    weight_ptr,     # weight tensor, [C, KERNEL, KERNEL]
    Y_ptr,          # output tensor, [N, C, OH, OW]
    N: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr
):
    pid = tl.program_id(0)
    # Each program instance computes a tile for a single (n, c)
    plane_stride = OH * OW
    channel_stride = plane_stride * N
    # Map program_id to (n, c, tile_i, tile_j)
    tiles_per_row = (OW + BLOCK_W - 1) // BLOCK_W
    tiles_per_col = (OH + BLOCK_H - 1) // BLOCK_H
    n = pid // (C * tiles_per_col * tiles_per_row)
    rem = pid % (C * tiles_per_col * tiles_per_row)
    c = rem // (tiles_per_col * tiles_per_row)
    rem = rem % (tiles_per_col * tiles_per_row)
    tile_i = rem // tiles_per_row
    tile_j = rem % tiles_per_row

    # Output indices covered by this tile
    out_row_off = tile_i * BLOCK_H
    out_col_off = tile_j * BLOCK_W
    out_rows = out_row_off + tl.arange(0, BLOCK_H)
    out_cols = out_col_off + tl.arange(0, BLOCK_W)

    # Mask for output within OH/OW
    mask_row = out_rows < OH
    mask_col = out_cols < OW

    # Shared tile loads input region covering this output tile plus KERNEL-1 halo
    # For 3x3: need [out_rows[0]:(out_rows[-1]+2), out_cols[0]:(out_cols[-1]+2)]
    # input_rows: BLOCK_H+KERNEL-1; input_cols: BLOCK_W+KERNEL-1
    in_rows = out_row_off + tl.arange(0, BLOCK_H + KERNEL - 1)
    in_cols = out_col_off + tl.arange(0, BLOCK_W + KERNEL - 1)
    mask_in_row = in_rows < H
    mask_in_col = in_cols < W

    # Allocate shared memory tile (just in registers; Triton will allocate per-program scratch)
    # [BLOCK_H+2, BLOCK_W+2]
    tile = tl.zeros((BLOCK_H + KERNEL - 1, BLOCK_W + KERNEL - 1), dtype=tl.float32)
    for r in range(BLOCK_H + KERNEL - 1):
        for c_ in range(BLOCK_W + KERNEL - 1):
            row_ok = mask_in_row[r]
            col_ok = mask_in_col[c_]
            in_mask = row_ok & col_ok
            if in_mask:
                # X index: n, c, in_rows[r], in_cols[c_]
                xoff = (
                    n * (C * H * W)
                    + c * (H * W)
                    + in_rows[r] * W
                    + in_cols[c_]
                )
                tile[r, c_] = tl.load(X_ptr + xoff)
            else:
                tile[r, c_] = 0.0

    # Load weights for this channel
    w = tl.load(weight_ptr + c * KERNEL * KERNEL + tl.arange(0, KERNEL * KERNEL))
    w = tl.reshape(w, (KERNEL, KERNEL))

    # Compute output tile
    for i in range(BLOCK_H):
        for j in range(BLOCK_W):
            # Only store if in output bounds
            if mask_row[i] & mask_col[j]:
                acc = 0.0
                for ki in range(KERNEL):
                    for kj in range(KERNEL):
                        acc += tile[i + ki, j + kj] * w[ki, kj]
                yoff = (
                    n * (C * OH * OW)
                    + c * (OH * OW)
                    + (out_rows[i]) * OW
                    + out_cols[j]
                )
                tl.store(Y_ptr + yoff, acc)


def kernel_function(x, weight):
    # x: [N, C, H, W], weight: [C, 3, 3] or [C, 9]
    N, C, H, W = x.shape
    KERNEL = 3
    OH = H - KERNEL + 1
    OW = W - KERNEL + 1
    y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
    # Flatten weight if needed
    if weight.ndim == 2:
        weight = weight.contiguous().view(C, KERNEL, KERNEL)
    # Launch grid: one program per (n, c, tile_i, tile_j)
    tiles_per_row = (OW + BLOCK_W - 1) // BLOCK_W
    tiles_per_col = (OH + BLOCK_H - 1) // BLOCK_H
    num_tiles = N * C * tiles_per_col * tiles_per_row
    depthwise_tiled[(num_tiles,)](
        x, weight, y, N, C, H, W, OH, OW,
        num_warps=4,
        num_stages=1
    )
    return y
