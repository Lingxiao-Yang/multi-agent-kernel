"""
Spatial tiling with shared-memory reuse for overlapping input neighborhoods in depthwise convolution.
Each program processes a (tile_h x tile_w) output tile for a single (batch, channel) pair.
Cooperatively loads the input patch for the tile into shared memory, then computes outputs using weights.
Handles boundaries with masking.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_tiled(
    X, W, Y,
    H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    N: tl.constexpr, C: tl.constexpr,
    TILE_H: tl.constexpr, TILE_W: tl.constexpr
):
    # Each program handles (n, c, tile_row, tile_col)
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_th = tl.program_id(2)
    pid_tw = tl.program_id(3)

    n = pid_n
    c = pid_c
    tile_row = pid_th * TILE_H
    tile_col = pid_tw * TILE_W

    # Compute actual output bounds for this tile
    oh_start = tile_row
    oh_end = min(oh_start + TILE_H, OH)
    ow_start = tile_col
    ow_end = min(ow_start + TILE_W, OW)
    out_h_range = oh_end - oh_start
    out_w_range = ow_end - ow_start

    # Input patch for tile: [tile_h + 2, tile_w + 2]
    patch_h = TILE_H + 2
    patch_w = TILE_W + 2

    # Allocate shared memory for input patch
    input_patch = tl.zeros((patch_h, patch_w), dtype=tl.float32)

    # Global input base pointer for (n, c)
    X_ptr = X + n * C * H * WID + c * H * WID

    # Cooperative load: each thread loads (th, tw) in patch
    # Launch (TILE_H+2)*(TILE_W+2) threads per program for tile patch loading
    for th in range(0, patch_h):
        for tw in range(0, patch_w):
            ih = tile_row + th
            iw = tile_col + tw
            in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < WID)
            v = tl.load(X_ptr + ih * WID + iw, mask=in_bounds, other=0.0)
            input_patch = tl.store(input_patch + th * patch_w + tw, v)
    # Barrier not needed; all threads in program complete above before output loop

    # Compute outputs for this tile
    Y_ptr = Y + n * C * OH * OW + c * OH * OW
    W_ptr = W + c * 9
    for oh in range(0, TILE_H):
        for ow in range(0, TILE_W):
            out_h = tile_row + oh
            out_w = tile_col + ow
            # Only compute if in output bounds
            if (out_h < OH) and (out_w < OW):
                acc = 0.0
                for kh in range(3):
                    for kw in range(3):
                        v = tl.load(input_patch + (oh + kh) * patch_w + (ow + kw))
                        w = tl.load(W_ptr + kh * 3 + kw)
                        acc += v * w
                tl.store(Y_ptr + out_h * OW + out_w, acc)


def kernel_function(x, weight):
    # x: (n, c, h, w)
    n, c, h, w = x.shape
    k = 3
    oh = h - k + 1
    ow = w - k + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    TILE_H = 32
    TILE_W = 32
    grid = (
        n,              # batch
        c,              # channel
        (oh + TILE_H - 1) // TILE_H,  # tile rows
        (ow + TILE_W - 1) // TILE_W   # tile cols
    )
    depthwise_tiled[grid](
        x, weight, y,
        h, w, oh, ow,
        n, c,
        TILE_H, TILE_W
    )
    return y
