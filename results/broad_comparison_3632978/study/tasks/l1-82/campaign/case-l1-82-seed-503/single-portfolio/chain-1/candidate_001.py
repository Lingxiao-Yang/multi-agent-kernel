"""
Triton implementation of depthwise 3x3 valid convolution using 2D tiling and explicit register-level reuse of overlapping input neighborhoods within each tile.
Each program computes a tile of outputs per (batch, channel) and preloads the input patch covering all convolution windows for the tile.
"""
import torch
import triton
import triton.language as tl

# Tile sizes - tuned for register pressure and occupancy
TILE_H = 8  # tile height in output pixels
TILE_W = 32  # tile width in output pixels

@triton.jit
def depthwise_tiled(
    X,              # input, shape [N, C, H, W]
    W,              # weight, shape [C, 3, 3] (flattened)
    Y,              # output, shape [N, C, OH, OW]
    N: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W_: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    out_h_start = pid_oh * TILE_H
    out_w_start = pid_ow * TILE_W

    # Compute boundaries for this tile
    h_idxs = out_h_start + tl.arange(0, TILE_H)
    w_idxs = out_w_start + tl.arange(0, TILE_W)

    # Mask for output (oh, ow) out-of-bounds
    mask_h = h_idxs < OH
    mask_w = w_idxs < OW

    # For input patch, need (TILE_H+2, TILE_W+2) region
    in_h_idxs = out_h_start + tl.arange(0, TILE_H + 2)
    in_w_idxs = out_w_start + tl.arange(0, TILE_W + 2)
    in_mask_h = in_h_idxs < H
    in_mask_w = in_w_idxs < W_

    # Load input patch into registers
    # Each program processes (n, c) for one tile
    n = pid_n
    c = pid_c
    # Compute input base pointer
    input_base = X + n * C * H * W_ + c * H * W_
    # Prepare patch
    patch = tl.zeros((TILE_H + 2, TILE_W + 2), dtype=tl.float32)
    for ih in range(TILE_H + 2):
        for iw in range(TILE_W + 2):
            idx_h = in_h_idxs[ih]
            idx_w = in_w_idxs[iw]
            mask = in_mask_h[ih] and in_mask_w[iw]
            off = idx_h * W_ + idx_w
            patch[ih, iw] = tl.load(input_base + off, mask, other=0.0)

    # Load filter weights (per channel)
    wptr = W + c * 9
    kernel = [tl.load(wptr + k) for k in range(9)]  # [0..8]
    # Prepare output tile
    out_base = Y + n * C * OH * OW + c * OH * OW

    for tile_oh in range(TILE_H):
        oh = out_h_start + tile_oh
        mask_h_cur = mask_h[tile_oh]
        if not mask_h_cur:
            continue
        for tile_ow in range(TILE_W):
            ow = out_w_start + tile_ow
            mask_w_cur = mask_w[tile_ow]
            if not mask_w_cur:
                continue
            acc = 0.0
            # 3x3 convolution at (tile_oh, tile_ow)
            for kh in range(3):
                for kw in range(3):
                    val = patch[tile_oh + kh, tile_ow + kw]
                    wval = kernel[kh * 3 + kw]
                    acc += val * wval
            # Write output
            out_off = oh * OW + ow
            tl.store(out_base + out_off, acc)


def kernel_function(x, weight):
    n, c, h, w = x.shape
    oh = h - 2
    ow = w - 2
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    # Launch grid: (n, c, ceil(oh/TILE_H), ceil(ow/TILE_W))
    grid = (n, c, triton.cdiv(oh, TILE_H), triton.cdiv(ow, TILE_W))
    depthwise_tiled[grid](x, weight, y, n, c, h, w, oh, ow)
    return y
