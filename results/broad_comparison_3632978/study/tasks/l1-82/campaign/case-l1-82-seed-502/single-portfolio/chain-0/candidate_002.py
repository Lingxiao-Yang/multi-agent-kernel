"""
Triton kernel for 3x3 depthwise conv2d (valid, no padding) using 2D tiling and explicit input patch reuse.
Each program instance computes a (TILE_H x TILE_W) output tile per (batch, channel), cooperatively loading the input patch (with halo) in parallel.
"""
import torch
import triton
import triton.language as tl

TILE_H = 32
TILE_W = 32
KERNEL = 3

@triton.jit
def depthwise_tiled(
    X, W, Y,
    C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, N: tl.constexpr
):
    # Program indices for batch, channel, tile row, tile col
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    # Top-left corner of output tile
    oh_off = pid_oh * TILE_H
    ow_off = pid_ow * TILE_W

    # Top-left of input patch (with halo)
    ih_off = oh_off
    iw_off = ow_off
    SH_H = TILE_H + KERNEL - 1  # 34
    SH_W = TILE_W + KERNEL - 1  # 34

    # Allocate local input tile (simulating shared memory)
    tile = tl.zeros((SH_H, SH_W), dtype=tl.float32)

    # Compute input base pointer for this (n, c)
    x_off = pid_n * C * H * WIDTH + pid_c * H * WIDTH

    # Cooperative tile load: each thread in the tile loads several elements
    numel = SH_H * SH_W
    tid = tl.arange(0, TILE_H * TILE_W)
    for idx in range(0, numel, TILE_H * TILE_W):
        flat = idx + tid
        mask_flat = flat < numel
        ih = flat // SH_W
        iw = flat % SH_W
        inh = ih_off + ih
        inw = iw_off + iw
        mask_in = mask_flat & (inh < H) & (inw < WIDTH)
        val = tl.load(X + x_off + inh * WIDTH + inw, mask_in, other=0.0)
        # Assign to tile only for valid threads
        tile = tl.where(mask_in[:, None, None] & (ih[:, None] == tl.arange(0, SH_H)[None, :]) & (iw[:, None] == tl.arange(0, SH_W)[None, :]),
                        val[:, None, None] + tl.zeros((1, SH_H, SH_W), dtype=tl.float32), tile)
    # Now each thread has read its portion of the shared tile

    # Load weights for this channel (all threads do this, small cost)
    w_off = pid_c * KERNEL * KERNEL
    weights = tl.zeros((KERNEL, KERNEL), dtype=tl.float32)
    for kr in range(KERNEL):
        for kc in range(KERNEL):
            weights[kr, kc] = tl.load(W + w_off + kr * KERNEL + kc)

    # Each thread computes one output in the tile
    th = tid // TILE_W
    tw = tid % TILE_W
    oh = oh_off + th
    ow = ow_off + tw
    mask_out = (th < TILE_H) & (tw < TILE_W) & (oh < OH) & (ow < OW)
    acc = tl.zeros((TILE_H * TILE_W,), dtype=tl.float32)
    for kr in range(KERNEL):
        for kc in range(KERNEL):
            acc += tl.where(mask_out, tile[th + kr, tw + kc] * weights[kr, kc], 0.0)
    # Write output
    y_off = pid_n * C * OH * OW + pid_c * OH * OW + oh * OW + ow
    tl.store(Y + y_off, acc, mask_out)


def kernel_function(x, weight):
    n, c, h, w = x.shape
    kh = kw = 3
    stride = 1
    padding = 0
    oh = h - kh + 1
    ow = w - kw + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    grid = (
        n,
        c,
        triton.cdiv(oh, TILE_H),
        triton.cdiv(ow, TILE_W)
    )
    depthwise_tiled[grid](
        x, weight, y,
        c, h, w, oh, ow, n,
        num_warps=4,
        num_threads=TILE_H * TILE_W
    )
    return y
