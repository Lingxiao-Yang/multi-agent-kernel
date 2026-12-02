import torch
import triton
import triton.language as tl

# Tunable tile sizes (chosen to balance register pressure and occupancy)
TILE_H = 4  # output tile height
TILE_W = 8  # output tile width

@triton.jit
def depthwise_scalar_patch(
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
    pid_ow = tl.program_id(3)

    # Output tile origin
    out_h_start = pid_oh * TILE_H
    out_w_start = pid_ow * TILE_W

    n = pid_n
    c = pid_c

    # Prepare input and output bases
    input_base = X + n * C * H * W_ + c * H * W_
    out_base = Y + n * C * OH * OW + c * OH * OW
    wptr = W + c * 9
    # Load kernel into registers
    kernel = [tl.load(wptr + k) for k in range(9)]

    # For each output position in the tile
    for tile_oh in range(TILE_H):
        oh = out_h_start + tile_oh
        if oh >= OH:
            continue
        for tile_ow in range(TILE_W):
            ow = out_w_start + tile_ow
            if ow >= OW:
                continue
            acc = 0.0
            # Explicitly load the 3x3 patch into scalar registers
            patch = [0.0] * 9
            for kh in range(3):
                inh = oh + kh
                if inh >= H:
                    continue
                for kw in range(3):
                    inw = ow + kw
                    if inw >= W_:
                        continue
                    patch_index = kh * 3 + kw
                    off = inh * W_ + inw
                    patch[patch_index] = tl.load(input_base + off)
            # Compute convolution for this output
            for k in range(9):
                acc += patch[k] * kernel[k]
            out_off = oh * OW + ow
            tl.store(out_base + out_off, acc)


def kernel_function(x, weight):
    n, c, h, w = x.shape
    oh = h - 2
    ow = w - 2
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    grid = (n, c, triton.cdiv(oh, TILE_H), triton.cdiv(ow, TILE_W))
    depthwise_scalar_patch[grid](x, weight, y, n, c, h, w, oh, ow)
    return y
