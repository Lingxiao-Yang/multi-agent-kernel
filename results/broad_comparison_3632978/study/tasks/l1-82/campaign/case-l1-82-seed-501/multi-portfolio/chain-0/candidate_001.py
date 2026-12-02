"""
Triton 2D-tiled depthwise 3x3 valid convolution, with blockwise input tile caching for reuse.
Each program computes a tile of output per (batch, channel), loading the input tile (with halo) only once.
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
    
    oh_ids = oh_start + tl.arange(0, TILE_H)
    ow_ids = ow_start + tl.arange(0, TILE_W)
    
    # mask for output bounds
    oh_mask = oh_ids < OH
    ow_mask = ow_ids < OW
    # Input window (for 3x3 kernel, halo = 1)
    ih_ids = oh_ids[:, None] + tl.arange(0, 3)[None, :]
    iw_ids = ow_ids[None, :] + tl.arange(0, 3)[:, None]
    
    # Compute input tile shape
    # Input tile covers (oh_start:oh_start+TILE_H+2, ow_start:ow_start+TILE_W+2)
    ih_tile = oh_start + tl.arange(0, TILE_H + 2)
    iw_tile = ow_start + tl.arange(0, TILE_W + 2)
    
    # mask for input bounds (valid conv, so no need to mask input)
    # But we can check input bounds to avoid OOB in edge tiles
    ih_inb = ih_tile < H
    iw_inb = iw_tile < WID

    # Allocate input tile buffer
    # Shape: (TILE_H+2, TILE_W+2)
    input_tile = tl.zeros((TILE_H+2, TILE_W+2), dtype=tl.float32)
    for i in range(TILE_H+2):
        for j in range(TILE_W+2):
            mask = ih_inb[i] and iw_inb[j]
            input_tile[i, j] = tl.load(
                X + pid_n*C*H*WID + pid_c*H*WID + ih_tile[i]*WID + iw_tile[j],
                mask, other=0.0
            )
    # Allocate output tile buffer
    # Shape: (TILE_H, TILE_W)
    acc = tl.zeros((TILE_H, TILE_W), dtype=tl.float32)
    # Unroll kernel window
    for kr in range(3):
        for kc in range(3):
            w = tl.load(W + pid_c*9 + kr*3 + kc)
            # Broadcast
            patch = input_tile[kr:kr+TILE_H, kc:kc+TILE_W]
            acc += patch * w

    # Write outputs
    for i in range(TILE_H):
        for j in range(TILE_W):
            mask = oh_mask[i] and ow_mask[j]
            tl.store(
                Y + pid_n*C*OH*OW + pid_c*OH*OW + (oh_start+i)*OW + (ow_start+j),
                acc[i, j], mask
            )


def kernel_function(x, weight):
    # x: (n, c, h, w)
    # weight: (c, 3, 3) or (c, 9)
    n, c, h, w = x.shape
    kernel = weight
    if kernel.ndim == 3:
        kernel = kernel.reshape(c, 9)
    oh = h - 2
    ow = w - 2
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    # Tile dimensions
    TILE_H = 16
    TILE_W = 16
    grid = (
        n,    # batch
        c,    # channel
        (oh + TILE_H - 1) // TILE_H,
        (ow + TILE_W - 1) // TILE_W
    )
    depthwise_2dtile[grid](
        x, kernel, y,
        n, c, h, w, oh, ow, TILE_H, TILE_W
    )
    return y
