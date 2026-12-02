"""
Depthwise 3x3 valid convolution using 2D spatial tiling with shared input patch reuse.
Each block computes a TILE_H x TILE_W tile of outputs for a single (batch, channel) pair,
cooperatively loading the overlapping input region into shared memory.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_tiled(
    X,          # [n, c, h, w]
    W,          # [c, 3, 3]
    Y,          # [n, c, oh, ow]
    H: tl.constexpr,
    WID: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
    C: tl.constexpr,
    TILE_H: tl.constexpr,
    TILE_W: tl.constexpr
):
    # program_id ordering: [batch, channel, out_tile_row, out_tile_col]
    pid_b = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)
    # Tile output coordinates
    oh_off = pid_oh * TILE_H
    ow_off = pid_ow * TILE_W
    # Input patch covering this output tile (add kernel - 1)
    in_h_off = oh_off
    in_w_off = ow_off
    PATCH_H = TILE_H + 2  # 3x3 kernel, stride=1
    PATCH_W = TILE_W + 2
    # Allocate shared memory for input patch
    smem = tl.zeros((PATCH_H, PATCH_W), dtype=tl.float32)
    # Compute global input coordinates to load
    for i in range(PATCH_H):
        for j in range(PATCH_W):
            h_idx = in_h_off + i
            w_idx = in_w_off + j
            mask_h = h_idx < H
            mask_w = w_idx < WID
            val = tl.load(
                X + pid_b * (C * H * WID) + pid_c * (H * WID) + h_idx * WID + w_idx,
                mask=mask_h & mask_w,
                other=0.0
            )
            smem[i, j] = val
    tl.barrier()
    # Load weights for this channel (reuse in the tile)
    w = tl.load(W + pid_c * 9 + tl.arange(0, 9))
    # Each thread computes one output in the tile (TILE_H x TILE_W <= 256)
    for th in range(TILE_H):
        for tw in range(TILE_W):
            oh_idx = oh_off + th
            ow_idx = ow_off + tw
            if (oh_idx < OH) and (ow_idx < OW):
                acc = 0.0
                for kr in range(3):
                    for kc in range(3):
                        acc += smem[th + kr, tw + kc] * w[kr * 3 + kc]
                tl.store(
                    Y + pid_b * (C * OH * OW) + pid_c * (OH * OW) + oh_idx * OW + ow_idx,
                    acc
                )


def kernel_function(x, weight):
    # x: (n, c, h, w), weight: (c, 3, 3)
    n, c, h, w = x.shape
    k = 3
    oh = h - k + 1
    ow = w - k + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    # Tile sizes (compile-time constexpr for Triton). Limit to fit shared memory.
    TILE_H = 16
    TILE_W = 16
    grid = (
        n,              # program_id(0): batch
        c,              # program_id(1): channel
        (oh + TILE_H - 1) // TILE_H,  # program_id(2): tile rows
        (ow + TILE_W - 1) // TILE_W   # program_id(3): tile cols
    )
    depthwise_tiled[grid](
        x,
        weight,
        y,
        h, w,
        oh, ow,
        c,
        TILE_H, TILE_W
    )
    return y
