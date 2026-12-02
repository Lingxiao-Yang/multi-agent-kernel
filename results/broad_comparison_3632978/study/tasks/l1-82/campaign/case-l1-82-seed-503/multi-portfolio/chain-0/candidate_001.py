"""
Triton kernel for 3x3 valid depthwise convolution using spatial tiling for input reuse.
Each program computes a BLOCK_H x BLOCK_W tile of outputs for a single (batch, channel) plane.
Input tile is loaded into per-program registers (Triton local variables) to reuse input data overlapping in the neighborhood.
"""
import torch
import triton
import triton.language as tl

BLOCK_H = 8  # tile height (tunable)
BLOCK_W = 32 # tile width (tunable)
K = 3        # kernel size (3x3)

@triton.jit
def depthwise_tiled(
    X, W, Y,
    H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    C: tl.constexpr, N: tl.constexpr,
    stride_N: tl.constexpr, stride_C: tl.constexpr, stride_H: tl.constexpr, stride_W: tl.constexpr,
    stride_WW: tl.constexpr, stride_KH: tl.constexpr,
):
    batch = tl.program_id(0)
    channel = tl.program_id(1)
    tile_row = tl.program_id(2)
    tile_col = tl.program_id(3)

    oh_start = tile_row * BLOCK_H
    ow_start = tile_col * BLOCK_W

    # The input patch this tile needs: shape [BLOCK_H+2, BLOCK_W+2]
    ih_start = oh_start
    iw_start = ow_start

    # Allocate local tile for input (registers, not shared mem)
    input_tile = tl.zeros((BLOCK_H+K-1, BLOCK_W+K-1), dtype=tl.float32)

    # Compute global row,col indices for the input tile
    for ti in range(0, BLOCK_H+K-1):
        for tj in range(0, BLOCK_W+K-1):
            h_idx = ih_start + ti
            w_idx = iw_start + tj
            # Mask: in bounds of input
            mask_h = (h_idx >= 0) & (h_idx < H)
            mask_w = (w_idx >= 0) & (w_idx < WID)
            mask = mask_h & mask_w
            val = tl.load(
                X + batch * stride_N + channel * stride_C + h_idx * stride_H + w_idx * stride_W,
                mask,
                other=0
            )
            input_tile[ti, tj] = val

    # Load weights for this channel
    weight = tl.zeros((K, K), dtype=tl.float32)
    for kh in range(K):
        for kw in range(K):
            weight[kh, kw] = tl.load(W + channel * (K*K) + kh * K + kw)

    # Compute outputs for this tile
    for i in range(BLOCK_H):
        oh = oh_start + i
        mask_oh = oh < OH
        for j in range(BLOCK_W):
            ow = ow_start + j
            mask_ow = ow < OW
            if mask_oh & mask_ow:
                acc = 0.0
                for kh in range(K):
                    for kw in range(K):
                        acc += input_tile[i+kh, j+kw] * weight[kh, kw]
                tl.store(
                    Y + batch*stride_N + channel*stride_C + oh*stride_H + ow*stride_W,
                    acc
                )


def kernel_function(x, weight):
    # x: [N, C, H, W]
    # weight: [C, 3, 3] (flattened as [C, 9])
    N, C, H, W = x.shape
    K = 3
    OH = H - 2
    OW = W - 2
    y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
    # Strides
    stride_N, stride_C, stride_H, stride_W = x.stride()
    stride_WW = weight.stride(0)
    stride_KH = weight.stride(1) if weight.ndim > 1 else 1
    grid = (
        N,
        C,
        (OH + BLOCK_H - 1) // BLOCK_H,
        (OW + BLOCK_W - 1) // BLOCK_W,
    )
    depthwise_tiled[grid](
        x, weight, y,
        H, W, OH, OW, C, N,
        stride_N, stride_C, stride_H, stride_W,
        stride_WW, stride_KH
    )
    return y
