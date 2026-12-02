"""
Spatially tiled depthwise 2D convolution kernel in Triton.
Each program computes a (TILE_H x TILE_W) output tile for a single (batch, channel) pair, loading the input patch (TILE_H+KS-1 x TILE_W+KS-1) into block-local memory and reusing it for all outputs in the tile. Carefully mask loads and stores at image boundaries.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_tiled(
    X, W, Y,
    N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    KS: tl.constexpr,
    TILE_H: tl.constexpr, TILE_W: tl.constexpr
):
    pid = tl.program_id(0)
    # Each program instance computes one (n, c, tile_h, tile_w) output tile
    num_tiles_per_channel = (OH + TILE_H - 1) // TILE_H * (OW + TILE_W - 1) // TILE_W
    total_tiles = N * C * num_tiles_per_channel

    n = pid // (C * num_tiles_per_channel)
    rem = pid % (C * num_tiles_per_channel)
    c = rem // num_tiles_per_channel
    tile_idx = rem % num_tiles_per_channel
    tile_oh = tile_idx // ((OW + TILE_W - 1) // TILE_W)
    tile_ow = tile_idx % ((OW + TILE_W - 1) // TILE_W)

    oh_start = tile_oh * TILE_H
    ow_start = tile_ow * TILE_W

    # Compute spatial region this tile will write
    ohs = oh_start + tl.arange(0, TILE_H)
    ows = ow_start + tl.arange(0, TILE_W)
    mask_oh = ohs < OH
    mask_ow = ows < OW

    # Gather input region covering all needed input elements for the tile
    ihs = oh_start + tl.arange(0, TILE_H + KS - 1)
    iws = ow_start + tl.arange(0, TILE_W + KS - 1)
    mask_ih = ihs < H
    mask_iw = iws < WID

    # Allocate local memory for input tile
    in_tile = tl.zeros((TILE_H + KS - 1, TILE_W + KS - 1), dtype=tl.float32)
    for i in range(TILE_H + KS - 1):
        for j in range(TILE_W + KS - 1):
            ih = oh_start + i
            iw = ow_start + j
            inb = (ih < H) & (iw < WID)
            inp_idx = (
                n * C * H * WID + c * H * WID + ih * WID + iw
            )
            val = tl.load(X + inp_idx, inb, other=0.0)
            in_tile[i, j] = val

    # Load weights for this channel
    w = tl.load(W + c * KS * KS + tl.arange(0, KS * KS))
    w = tl.reshape(w, (KS, KS))

    # Compute outputs for this tile
    for ti in range(TILE_H):
        for tj in range(TILE_W):
            oh = oh_start + ti
            ow = ow_start + tj
            if (oh < OH) and (ow < OW):
                acc = 0.0
                for kh in range(KS):
                    for kw in range(KS):
                        acc += in_tile[ti + kh, tj + kw] * w[kh, kw]
                out_idx = (
                    n * C * OH * OW + c * OH * OW + oh * OW + ow
                )
                tl.store(Y + out_idx, acc)


def kernel_function(x, weight):
    """
    x: (N, C, H, W)
    weight: (C, KS, KS) or (C, KS*KS)
    Returns: (N, C, H-KS+1, W-KS+1)
    """
    N, C, H, WID = x.shape
    KS = weight.shape[-1]
    if weight.ndim == 3:
        weight = weight.reshape(C, KS * KS)
    OH = H - KS + 1
    OW = WID - KS + 1
    TILE_H = 8
    TILE_W = 8
    num_tiles_oh = (OH + TILE_H - 1) // TILE_H
    num_tiles_ow = (OW + TILE_W - 1) // TILE_W
    grid = (N * C * num_tiles_oh * num_tiles_ow,)
    y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
    depthwise_tiled[grid](
        x, weight, y, N, C, H, WID, OH, OW, KS, TILE_H, TILE_W
    )
    return y
