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
    
    num_tile_cols = (OW + TILE_W - 1) // TILE_W
    tile_row = pid_tile // num_tile_cols
    tile_col = pid_tile % num_tile_cols
    oh_start = tile_row * TILE_H
    ow_start = tile_col * TILE_W
    
    # Determine actual tile size (handle boundaries)
    tile_oh = tl.minimum(TILE_H, OH - oh_start)
    tile_ow = tl.minimum(TILE_W, OW - ow_start)

    # Allocate patch (static size for Triton, mask for boundaries)
    input_patch = tl.zeros((TILE_H+2, TILE_W+2), dtype=tl.float32)

    X_ptr = X + pid_n * C * H * WID + pid_c * H * WID
    for ph in range(TILE_H+2):
        ih = oh_start + ph
        in_h = (ih >= 0) & (ih < H)
        for pw in range(TILE_W+2):
            iw = ow_start + pw
            in_w = (iw >= 0) & (iw < WID)
            mask = in_h & in_w
            v = tl.load(X_ptr + ih * WID + iw, mask=mask, other=0.0)
            input_patch[ph, pw] = v

    W_ptr = W + pid_c * 9
    Y_ptr = Y + pid_n * C * OH * OW + pid_c * OH * OW
    for th in range(TILE_H):
        oh = oh_start + th
        if th >= tile_oh:
            continue
        for tw in range(TILE_W):
            ow = ow_start + tw
            if tw >= tile_ow:
                continue
            acc = 0.0
            for kh in range(3):
                for kw in range(3):
                    v = input_patch[th + kh, tw + kw]
                    w = tl.load(W_ptr + kh * 3 + kw)
                    acc += v * w
            tl.store(Y_ptr + oh * OW + ow, acc)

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
