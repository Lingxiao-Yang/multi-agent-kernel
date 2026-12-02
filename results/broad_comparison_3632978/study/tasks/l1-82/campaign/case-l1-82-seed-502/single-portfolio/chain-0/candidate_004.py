"""
Triton 3x3 valid depthwise convolution, spatial tiling: each program computes a 2x2 output tile for (n, c), unrolling patch loads and accumulations into scalars only (no device array assignment).
"""
import torch
import triton
import triton.language as tl

TILE_H = 2
TILE_W = 2
KERNEL = 3

@triton.jit
def depthwise_tiled_scalar(
    X, W, Y,
    C: tl.constexpr, H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, N: tl.constexpr
):
    # Program indices
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)

    # Base output index for this tile
    oh_base = pid_oh * TILE_H
    ow_base = pid_ow * TILE_W

    # Input/output base pointers
    x_off = pid_n * C * H * WID + pid_c * H * WID
    y_off = pid_n * C * OH * OW + pid_c * OH * OW
    w_off = pid_c * KERNEL * KERNEL

    # Load kernel weights (all 9 into scalars)
    w00 = tl.load(W + w_off + 0)
    w01 = tl.load(W + w_off + 1)
    w02 = tl.load(W + w_off + 2)
    w10 = tl.load(W + w_off + 3)
    w11 = tl.load(W + w_off + 4)
    w12 = tl.load(W + w_off + 5)
    w20 = tl.load(W + w_off + 6)
    w21 = tl.load(W + w_off + 7)
    w22 = tl.load(W + w_off + 8)

    # For each output in 2x2 tile (unrolled)
    for ti in range(TILE_H):
        for tj in range(TILE_W):
            oh = oh_base + ti
            ow = ow_base + tj
            mask = (oh < OH) & (ow < OW)
            # Compute accumulator (all scalars)
            acc = 0.0
            for kr in range(KERNEL):
                for kc in range(KERNEL):
                    inh = oh + kr
                    inw = ow + kc
                    in_mask = (inh < H) & (inw < WID)
                    # Compute kernel index
                    if kr == 0:
                        if kc == 0:
                            w = w00
                        elif kc == 1:
                            w = w01
                        else:
                            w = w02
                    elif kr == 1:
                        if kc == 0:
                            w = w10
                        elif kc == 1:
                            w = w11
                        else:
                            w = w12
                    else:
                        if kc == 0:
                            w = w20
                        elif kc == 1:
                            w = w21
                        else:
                            w = w22
                    v = tl.load(X + x_off + inh * WID + inw, in_mask, other=0.0)
                    acc = acc + v * w
            tl.store(Y + y_off + oh * OW + ow, acc, mask)


def kernel_function(x, weight):
    n, c, h, w = x.shape
    kh = kw = 3
    oh = h - kh + 1
    ow = w - kw + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    grid = (
        n,
        c,
        triton.cdiv(oh, TILE_H),
        triton.cdiv(ow, TILE_W)
    )
    depthwise_tiled_scalar[grid](
        x, weight, y,
        c, h, w, oh, ow, n,
        num_warps=4
    )
    return y
