import torch
import triton
import triton.language as tl

# Tunable tile width (tile height is 1, so we tile along output width)
TILE_W = 32

@triton.jit
def depthwise_width_tile(
    X,              # input, [N, C, H, W]
    W,              # weight, [C, 9]
    Y,              # output, [N, C, OH, OW]
    N: tl.constexpr,
    C: tl.constexpr,
    H: tl.constexpr,
    W_: tl.constexpr,
    OH: tl.constexpr,
    OW: tl.constexpr,
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow_tile = tl.program_id(3)

    n = pid_n
    c = pid_c
    oh = pid_oh
    ow_start = pid_ow_tile * TILE_W

    # Early exit if out of bounds (shouldn't be needed with correct grid, but safe)
    if n >= N or c >= C or oh >= OH:
        return

    # Compute valid mask for this TILE_W tile
    tile_mask = tl.arange(0, TILE_W) + ow_start < OW
    ow_idxs = ow_start + tl.arange(0, TILE_W)

    # Kernel weights for this channel
    wptr = W + c * 9
    kernel = [tl.load(wptr + k) for k in range(9)]

    # For each output width in the tile
    acc = tl.zeros((TILE_W,), tl.float32)
    for kh in range(3):
        inh = oh + kh
        # Input row in bounds?
        in_h_mask = inh < H
        for kw in range(3):
            inw = ow_idxs + kw
            in_w_mask = inw < W_
            valid = tile_mask & in_h_mask & in_w_mask
            # Input offset
            x_base = X + n * C * H * W_ + c * H * W_
            x_off = inh * W_ + inw
            x_val = tl.load(x_base + x_off, mask=valid, other=0.0)
            k_idx = kh * 3 + kw
            acc = acc + x_val * kernel[k_idx]
    # Store
    y_base = Y + n * C * OH * OW + c * OH * OW + oh * OW + ow_start
    tl.store(y_base + tl.arange(0, TILE_W), acc, mask=tile_mask)


def kernel_function(x, weight):
    n, c, h, w = x.shape
    oh = h - 2
    ow = w - 2
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    grid = (n, c, oh, triton.cdiv(ow, TILE_W))
    depthwise_width_tile[grid](x, weight, y, n, c, h, w, oh, ow)
    return y
