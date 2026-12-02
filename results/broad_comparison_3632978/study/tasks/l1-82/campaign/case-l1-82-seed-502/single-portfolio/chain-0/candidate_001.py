"""
Triton kernel for 3x3 depthwise conv2d (valid, no padding) using 2D spatial tiling and shared memory input patch reuse.
Each block loads a (TILE_H+2)x(TILE_W+2) input tile (with halo) into shared memory,
then each thread computes one output in the tile.
"""
import torch
import triton
import triton.language as tl

# Set tile sizes. 32x32 covers 1024 outputs per block, requiring 34x34 input per block (~4.6 KB float32 shared memory per block).
TILE_H = 32
TILE_W = 32
KERNEL = 3

@triton.jit
def depthwise_tiled(
    X, W, Y,
    C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, N: tl.constexpr,
):
    # program ids
    pid_n = tl.program_id(0)  # batch
    pid_c = tl.program_id(1)  # channel
    pid_oh = tl.program_id(2)  # output tile row
    pid_ow = tl.program_id(3)  # output tile col

    # indices of this tile's top-left output (oh, ow)
    oh_off = pid_oh * TILE_H
    ow_off = pid_ow * TILE_W

    # Compute input patch's top-left coordinates (including halo)
    ih_off = oh_off
    iw_off = ow_off

    # Shared memory tile size, including halo
    SH_H = TILE_H + KERNEL - 1  # 34
    SH_W = TILE_W + KERNEL - 1  # 34

    # Allocate shared memory tile
    tile = tl.zeros((SH_H, SH_W), dtype=tl.float32)

    # Compute input base pointer for this channel and batch
    x_off = pid_n * C * H * WIDTH + pid_c * H * WIDTH

    # Load input patch into shared memory
    for ih in range(0, SH_H):
        for iw in range(0, SH_W):
            inh = ih_off + ih
            inw = iw_off + iw
            mask = (inh < H) & (inw < WIDTH)
            tile[ih, iw] = tl.load(X + x_off + inh * WIDTH + inw, mask, other=0.0)
    # Synchronize threads (implicit as all loads above are serial in this block)

    # Load weights for this channel
    w_off = pid_c * KERNEL * KERNEL
    weights = tl.zeros((KERNEL, KERNEL), dtype=tl.float32)
    for kr in range(KERNEL):
        for kc in range(KERNEL):
            weights[kr, kc] = tl.load(W + w_off + kr * KERNEL + kc)

    # Each thread computes one output in the tile
    for th in range(0, TILE_H):
        for tw in range(0, TILE_W):
            oh = oh_off + th
            ow = ow_off + tw
            # Output bounds mask
            mask_out = (oh < OH) & (ow < OW)
            if mask_out:
                acc = 0.0
                for kr in range(KERNEL):
                    for kc in range(KERNEL):
                        acc += tile[th + kr, tw + kc] * weights[kr, kc]
                # Compute output offset
                y_off = pid_n * C * OH * OW + pid_c * OH * OW + oh * OW + ow
                tl.store(Y + y_off, acc)


def kernel_function(x, weight):
    n, c, h, w = x.shape
    kh = kw = 3
    stride = 1
    padding = 0
    oh = h - kh + 1
    ow = w - kw + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)

    # Grid: (n, c, ceil_div(oh, TILE_H), ceil_div(ow, TILE_W))
    grid = (
        n,
        c,
        triton.cdiv(oh, TILE_H),
        triton.cdiv(ow, TILE_W),
    )
    depthwise_tiled[grid](
        x, weight, y,
        c, h, w, oh, ow, n
    )
    return y
