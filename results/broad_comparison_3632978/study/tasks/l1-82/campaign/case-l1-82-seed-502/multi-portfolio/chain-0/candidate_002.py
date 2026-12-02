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
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_tile = tl.program_id(2)

    num_tile_rows = (OH + TILE_H - 1) // TILE_H
    num_tile_cols = (OW + TILE_W - 1) // TILE_W
    tile_row = pid_tile // num_tile_cols
    tile_col = pid_tile % num_tile_cols

    oh_start = tile_row * TILE_H
    ow_start = tile_col * TILE_W

    # Work out how many outputs in this tile (could be ragged near boundary)
    tile_oh = tl.minimum(TILE_H, OH - oh_start)
    tile_ow = tl.minimum(TILE_W, OW - ow_start)

    # Patch size (input region needed for this output tile)
    patch_h = tile_oh + 2
    patch_w = tile_ow + 2

    # Allocate local array for input patch
    input_patch = tl.zeros((TILE_H + 2, TILE_W + 2), dtype=tl.float32)
    # Global input pointer for (n, c)
    X_ptr = X + pid_n * C * H * WID + pid_c * H * WID

    # Cooperative load: each thread loads a patch element
    for ph in range(TILE_H + 2):
        for pw in range(TILE_W + 2):
            ih = oh_start + ph
            iw = ow_start + pw
            in_bounds = (ih >= 0) & (ih < H) & (iw >= 0) & (iw < WID)
            v = tl.load(X_ptr + ih * WID + iw, mask=in_bounds, other=0.0)
            input_patch[ph, pw] = v

    # Global output pointer for (n, c)
    Y_ptr = Y + pid_n * C * OH * OW + pid_c * OH * OW
    # Kernel pointer
    W_ptr = W + pid_c * 9

    # Compute output tile
    for oh in range(TILE_H):
        for ow in range(TILE_W):
            out_h = oh_start + oh
            out_w = ow_start + ow
            if (oh < tile_oh) and (ow < tile_ow):
                acc = 0.0
                for kh in range(3):
                    for kw in range(3):
                        v = input_patch[oh + kh, ow + kw]
                        w = tl.load(W_ptr + kh * 3 + kw)
                        acc += v * w
                tl.store(Y_ptr + out_h * OW + out_w, acc)


def kernel_function(x, weight):
    n, c, h, w = x.shape
    k = 3
    oh = h - k + 1
    ow = w - k + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    TILE_H = 32
    TILE_W = 32
    num_tile_rows = (oh + TILE_H - 1) // TILE_H
    num_tile_cols = (ow + TILE_W - 1) // TILE_W
    num_tiles = num_tile_rows * num_tile_cols
    grid = (n, c, num_tiles)
    depthwise_tiled[grid](
        x, weight, y,
        h, w, oh, ow,
        n, c,
        TILE_H, TILE_W
    )
    return y
