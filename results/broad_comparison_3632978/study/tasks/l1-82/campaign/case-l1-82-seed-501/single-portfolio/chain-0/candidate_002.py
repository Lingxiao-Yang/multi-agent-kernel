import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_tiled(
    X, W, Y,
    C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    TILE_H: tl.constexpr, TILE_W: tl.constexpr
):
    # Program IDs
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)
    # Output tile origin
    oh_off = pid_oh * TILE_H
    ow_off = pid_ow * TILE_W
    # For boundary masking
    oh_ids = oh_off + tl.arange(0, TILE_H)
    ow_ids = ow_off + tl.arange(0, TILE_W)
    oh_mask = oh_ids < OH
    ow_mask = ow_ids < OW
    # Compute the input plane and channel base pointers
    x_plane = X + pid_n * (C * H * WIDTH) + pid_c * (H * WIDTH)
    y_plane = Y + pid_n * (C * OH * OW) + pid_c * (OH * OW)
    # Load weights for this channel
    w = tl.load(W + pid_c * 9 + tl.arange(0, 9))  # [9]
    # For each output row in the tile
    for ti in range(TILE_H):
        oh_idx = oh_off + ti
        mask_h = oh_idx < OH
        if mask_h:
            for tj in range(TILE_W):
                ow_idx = ow_off + tj
                if ow_idx < OW:
                    acc = 0.0
                    # Compute the 3x3 window for this output
                    for r in range(3):
                        for c in range(3):
                            in_row = oh_idx + r
                            in_col = ow_idx + c
                            mask = (in_row < H) and (in_col < WIDTH)
                            v = tl.load(x_plane + in_row * WIDTH + in_col, mask, other=0.0)
                            acc += v * w[r * 3 + c]
                    tl.store(y_plane + oh_idx * OW + ow_idx, acc)


def kernel_function(x, weight):
    n, c, h, w = x.shape
    k = 3
    oh = h - k + 1
    ow = w - k + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    TILE_H = 4
    TILE_W = 4
    grid = (
        n,                     # program_id(0): batch
        c,                     # program_id(1): channel
        (oh + TILE_H - 1) // TILE_H,  # program_id(2): output row tiles
        (ow + TILE_W - 1) // TILE_W   # program_id(3): output col tiles
    )
    depthwise_tiled[grid](
        x, weight, y,
        c, h, w,
        oh, ow,
        TILE_H, TILE_W
    )
    return y
