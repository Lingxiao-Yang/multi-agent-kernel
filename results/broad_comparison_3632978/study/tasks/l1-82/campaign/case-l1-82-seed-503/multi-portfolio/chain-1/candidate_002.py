"""
Triton kernel for spatial tiling and input reuse for depthwise 3x3 convolution.
All device-side work is vectorized using Triton primitives, with device-side masking and scratch allocation.
"""
import torch
import triton
import triton.language as tl

BLOCK_H = 16  # output tile height
BLOCK_W = 32  # output tile width
KERNEL = 3    # kernel size

@triton.jit
def depthwise_tiled(
    X_ptr,        # [N, C, H, W]
    W_ptr,        # [C, KERNEL, KERNEL]
    Y_ptr,        # [N, C, OH, OW]
    N: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
):
    pid = tl.program_id(0)
    # Tiling: assign each program to (n, c, tile_oh, tile_ow)
    tiles_per_row = (OW + BLOCK_W - 1) // BLOCK_W
    tiles_per_col = (OH + BLOCK_H - 1) // BLOCK_H
    n_stride = C * tiles_per_col * tiles_per_row
    c_stride = tiles_per_col * tiles_per_row
    n = pid // n_stride
    rem = pid % n_stride
    c = rem // c_stride
    rem2 = rem % c_stride
    tile_oh = rem2 // tiles_per_row
    tile_ow = rem2 % tiles_per_row

    # Output tile coordinates
    out_h_off = tile_oh * BLOCK_H
    out_w_off = tile_ow * BLOCK_W
    out_h_idx = out_h_off + tl.arange(0, BLOCK_H)
    out_w_idx = out_w_off + tl.arange(0, BLOCK_W)
    mask_oh = out_h_idx < OH
    mask_ow = out_w_idx < OW

    # Input patch coordinates (covering output tile and halo)
    in_h_idx = out_h_off + tl.arange(0, BLOCK_H + KERNEL - 1)
    in_w_idx = out_w_off + tl.arange(0, BLOCK_W + KERNEL - 1)
    mask_ih = in_h_idx < H
    mask_iw = in_w_idx < W

    # Allocate input tile: shape (BLOCK_H + 2, BLOCK_W + 2)
    tile = tl.zeros((BLOCK_H + KERNEL - 1, BLOCK_W + KERNEL - 1), dtype=tl.float32)

    # Vectorized load of the input patch (each program loads its own tile from X)
    # Compute absolute offsets for (in_h, in_w)
    in_h = in_h_idx[:, None]  # (BLOCK_H+2, 1)
    in_w = in_w_idx[None, :]  # (1, BLOCK_W+2)
    # Broadcast to (BLOCK_H+2, BLOCK_W+2)
    in_h_flat = tl.reshape(tl.broadcast_to(in_h, (BLOCK_H + KERNEL - 1, BLOCK_W + KERNEL - 1)), (-1,))
    in_w_flat = tl.reshape(tl.broadcast_to(in_w, (BLOCK_H + KERNEL - 1, BLOCK_W + KERNEL - 1)), (-1,))
    mask_in_flat = (in_h_flat < H) & (in_w_flat < W) & (n < N) & (c < C)
    x_offset = (
        n * (C * H * W)
        + c * (H * W)
        + in_h_flat * W
        + in_w_flat
    )
    tile_flat = tl.load(X_ptr + x_offset, mask=mask_in_flat, other=0.0)
    tile = tl.reshape(tile_flat, (BLOCK_H + KERNEL - 1, BLOCK_W + KERNEL - 1))

    # Load weights for this channel (fixed 3x3)
    w = tl.load(W_ptr + c * (KERNEL * KERNEL) + tl.arange(0, KERNEL * KERNEL))
    w = tl.reshape(w, (KERNEL, KERNEL))

    # Allocate accumulator for output tile
    acc = tl.zeros((BLOCK_H, BLOCK_W), dtype=tl.float32)

    # For each output element in the tile: compute convolution (vectorized)
    for kh in range(KERNEL):
        for kw in range(KERNEL):
            # Input patch for this kernel position
            patch = tile[kh : kh + BLOCK_H, kw : kw + BLOCK_W]
            acc += patch * w[kh, kw]

    # Prepare output store
    out_h_bcast = out_h_idx[:, None]  # (BLOCK_H, 1)
    out_w_bcast = out_w_idx[None, :]  # (1, BLOCK_W)
    # Broadcast to (BLOCK_H, BLOCK_W)
    mask_out = (out_h_bcast < OH) & (out_w_bcast < OW) & (n < N) & (c < C)
    out_offset = (
        n * (C * OH * OW)
        + c * (OH * OW)
        + out_h_bcast * OW
        + out_w_bcast
    )
    tl.store(Y_ptr + out_offset, acc, mask=mask_out)


def kernel_function(x, weight):
    # x: [N, C, H, W], weight: [C, 3, 3] or [C, 9]
    N, C, H, W = x.shape
    KERNEL = 3
    OH = H - KERNEL + 1
    OW = W - KERNEL + 1
    y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
    # Flatten weight if needed
    if weight.ndim == 2:
        weight = weight.contiguous().view(C, KERNEL, KERNEL)
    # Launch grid: one program per tile
    tiles_per_row = (OW + BLOCK_W - 1) // BLOCK_W
    tiles_per_col = (OH + BLOCK_H - 1) // BLOCK_H
    num_tiles = N * C * tiles_per_col * tiles_per_row
    depthwise_tiled[(num_tiles,)](
        x, weight, y, N, C, H, W, OH, OW,
        num_warps=4,
        num_stages=1
    )
    return y
