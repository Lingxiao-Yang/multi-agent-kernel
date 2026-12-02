"""
Triton kernel for 3x3 valid depthwise convolution using spatial tiling and on-demand input patch loads.
Each program computes a BLOCK_H x BLOCK_W tile of outputs for a single (batch, channel) plane.
Host wrapper requires weight is [C, 9] contiguous; no PyTorch ops inside kernel_function after preparing kernel arguments.
"""
import torch
import triton
import triton.language as tl

BLOCK_H = 8   # tile height (tunable)
BLOCK_W = 32  # tile width (tunable)
K = 3         # kernel size (3x3)

@triton.jit
def depthwise_tiled(
    X, W, Y,
    H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    C: tl.constexpr, N: tl.constexpr,
    stride_N: tl.constexpr, stride_C: tl.constexpr, stride_H: tl.constexpr, stride_W: tl.constexpr
):
    batch = tl.program_id(0)
    channel = tl.program_id(1)
    tile_row = tl.program_id(2)
    tile_col = tl.program_id(3)

    oh_start = tile_row * BLOCK_H
    ow_start = tile_col * BLOCK_W

    # Load weights for this channel into registers
    w_base = channel * (K * K)
    w_vec = [tl.load(W + w_base + i) for i in range(9)]

    for i in range(BLOCK_H):
        oh = oh_start + i
        mask_oh = oh < OH
        for j in range(BLOCK_W):
            ow = ow_start + j
            mask_ow = ow < OW
            mask_out = mask_oh & mask_ow
            if mask_out:
                # Compute pointer for top-left of 3x3 input patch
                ih = oh
                iw = ow
                acc = 0.0
                for kh in range(K):
                    h_idx = ih + kh
                    mask_h = (h_idx >= 0) & (h_idx < H)
                    for kw in range(K):
                        w_idx = iw + kw
                        mask_w = (w_idx >= 0) & (w_idx < WID)
                        mask_in = mask_h & mask_w
                        x_val = tl.load(
                            X + batch*stride_N + channel*stride_C + h_idx*stride_H + w_idx*stride_W,
                            mask=mask_in,
                            other=0.0
                        )
                        w_val = w_vec[kh * K + kw]
                        acc += x_val * w_val
                tl.store(
                    Y + batch*stride_N + channel*stride_C + oh*stride_H + ow*stride_W,
                    acc,
                    mask=mask_out
                )


def kernel_function(x, weight):
    # x: [N, C, H, W]
    # weight: [C, 9] (must be contiguous, flattened)
    N, C, H, W = x.shape
    K = 3
    OH = H - 2
    OW = W - 2
    # Host-side: weight must already be [C, 9] contiguous. Do NOT call .reshape or .contiguous here!
    y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
    stride_N, stride_C, stride_H, stride_W = x.stride()
    grid = (
        N,
        C,
        (OH + BLOCK_H - 1) // BLOCK_H,
        (OW + BLOCK_W - 1) // BLOCK_W,
    )
    depthwise_tiled[grid](
        x, weight, y,
        H, W, OH, OW, C, N,
        stride_N, stride_C, stride_H, stride_W
    )
    return y
