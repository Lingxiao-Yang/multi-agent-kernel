"""
Triton 2D-tiled depthwise 3x3 valid convolution with blockwise input tile reuse.
Each program computes a (TILE_H x TILE_W) tile per (batch, channel), loads the input (TILE_H+2, TILE_W+2) tile (halo included) once, and reuses it for all outputs in the tile.
Boundary masking is applied for both input and output regions. All tensors are allocated with device=x.device at creation, never re-assigned.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_2dtile(
    X, W, Y,
    N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    TILE_H: tl.constexpr, TILE_W: tl.constexpr
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    oh_start = pid_oh * TILE_H
    ow_start = pid_ow * TILE_W

    oh_ids = oh_start + tl.arange(0, TILE_H)  # [TILE_H]
    ow_ids = ow_start + tl.arange(0, TILE_W)  # [TILE_W]
    oh_mask = oh_ids < OH                     # [TILE_H]
    ow_mask = ow_ids < OW                     # [TILE_W]

    # Input tile covers all outputs' receptive fields: (TILE_H+2, TILE_W+2)
    ih_tile = oh_start + tl.arange(0, TILE_H + 2)  # [TILE_H+2]
    iw_tile = ow_start + tl.arange(0, TILE_W + 2)  # [TILE_W+2]
    ih_inb = ih_tile < H
    iw_inb = iw_tile < WID

    input_tile = tl.zeros((TILE_H + 2, TILE_W + 2), dtype=tl.float32)
    base_input = (
        pid_n * C * H * WID +
        pid_c * H * WID
    )
    for i in range(TILE_H + 2):
        for j in range(TILE_W + 2):
            mask = ih_inb[i] & iw_inb[j]
            ptr = X + base_input + ih_tile[i] * WID + iw_tile[j]
            input_tile[i, j] = tl.load(ptr, mask, other=0.0)

    acc = tl.zeros((TILE_H, TILE_W), dtype=tl.float32)
    for kr in range(3):
        for kc in range(3):
            w = tl.load(W + pid_c * 9 + kr * 3 + kc)
            patch = input_tile[kr:kr+TILE_H, kc:kc+TILE_W]
            acc += patch * w

    base_out = (
        pid_n * C * OH * OW +
        pid_c * OH * OW
    )
    for i in range(TILE_H):
        if not oh_mask[i]:
            continue
        for j in range(TILE_W):
            if ow_mask[j]:
                out_ptr = Y + base_out + oh_ids[i] * OW + ow_ids[j]
                tl.store(out_ptr, acc[i, j])


def kernel_function(x, weight):
    # x: (n, c, h, w); weight: (c, 3, 3) or (c, 9)
    n, c, h, w = x.shape
    kernel = weight.reshape(c, 9) if weight.ndim == 3 else weight
    oh = h - 2
    ow = w - 2
    TILE_H = 32
    TILE_W = 8
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    grid = (n, c, (oh + TILE_H - 1) // TILE_H, (ow + TILE_W - 1) // TILE_W)
    depthwise_2dtile[grid](
        x, kernel, y,
        n, c, h, w, oh, ow, TILE_H, TILE_W
    )
    return y
