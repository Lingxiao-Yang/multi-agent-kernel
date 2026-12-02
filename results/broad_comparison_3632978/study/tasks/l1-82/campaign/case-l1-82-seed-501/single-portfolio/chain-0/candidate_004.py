import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_tiled(
    X, W, Y,
    C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    TILE_H: tl.constexpr, TILE_W: tl.constexpr,
    num_tile_cols: tl.constexpr
):
    # Program IDs: (n, c, tile_idx)
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_tile = tl.program_id(2)

    tile_row = pid_tile // num_tile_cols
    tile_col = pid_tile % num_tile_cols
    oh_off = tile_row * TILE_H
    ow_off = tile_col * TILE_W

    # Compute the input plane and channel base pointers
    x_plane = X + pid_n * (C * H * WIDTH) + pid_c * (H * WIDTH)
    y_plane = Y + pid_n * (C * OH * OW) + pid_c * (OH * OW)
    # Explicitly load the 3x3 weights as scalars for this channel
    w0 = tl.load(W + pid_c * 9 + 0)
    w1 = tl.load(W + pid_c * 9 + 1)
    w2 = tl.load(W + pid_c * 9 + 2)
    w3 = tl.load(W + pid_c * 9 + 3)
    w4 = tl.load(W + pid_c * 9 + 4)
    w5 = tl.load(W + pid_c * 9 + 5)
    w6 = tl.load(W + pid_c * 9 + 6)
    w7 = tl.load(W + pid_c * 9 + 7)
    w8 = tl.load(W + pid_c * 9 + 8)
    w = [w0, w1, w2, w3, w4, w5, w6, w7, w8]

    for ti in range(TILE_H):
        oh_idx = oh_off + ti
        mask_h = oh_idx < OH
        if mask_h:
            for tj in range(TILE_W):
                ow_idx = ow_off + tj
                mask_w = ow_idx < OW
                if mask_w:
                    acc = 0.0
                    for r in range(3):
                        for c_ in range(3):
                            in_row = oh_idx + r
                            in_col = ow_idx + c_
                            mask_in = (in_row < H) and (in_col < WIDTH)
                            v = tl.load(x_plane + in_row * WIDTH + in_col, mask_in, other=0.0)
                            acc += v * w[r * 3 + c_]
                    tl.store(y_plane + oh_idx * OW + ow_idx, acc)

def kernel_function(x, weight):
    n, c, h, w = x.shape
    k = 3
    oh = h - k + 1
    ow = w - k + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    TILE_H = 4
    TILE_W = 4
    num_tile_rows = (oh + TILE_H - 1) // TILE_H
    num_tile_cols = (ow + TILE_W - 1) // TILE_W
    num_tiles = num_tile_rows * num_tile_cols
    grid = (
        n,         # program_id(0): batch
        c,         # program_id(1): channel
        num_tiles  # program_id(2): linearized tile index
    )
    depthwise_tiled[grid](
        x, weight, y,
        c, h, w,
        oh, ow,
        TILE_H, TILE_W,
        num_tile_cols
    )
    return y
