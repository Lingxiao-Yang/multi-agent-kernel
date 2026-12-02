"""
Depthwise 2D convolution in Triton, 1D output tile per thread (vectorized along width).
Each program computes TILE_O consecutive outputs (along output width) for a given (n, c, oh) row.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_1dtile(
    X, W, Y,
    C: tl.constexpr, H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, KS: tl.constexpr,
    TILE_O: tl.constexpr
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    # Each program computes TILE_O consecutive outputs in output width
    ow_start = tl.program_id(3) * TILE_O
    offs_ow = ow_start + tl.arange(0, TILE_O)
    mask_ow = offs_ow < OW

    # Coordinates
    n = pid_n
    c = pid_c
    oh = pid_oh
    # Output position: (n, c, oh, ow)

    # Compute input base pointer for (n, c)
    x_ptr = X + n * C * H * WID + c * H * WID
    w_ptr = W + c * KS * KS
    y_ptr = Y + n * C * OH * OW + c * OH * OW + oh * OW

    # For each output in tile, accumulate in scalar
    accs = tl.zeros((TILE_O,), dtype=tl.float32)
    for kh in range(KS):
        for kw in range(KS):
            ih = oh + kh
            iw = offs_ow + kw
            # Mask for input bounds
            mask_in = mask_ow & (ih < H) & (iw < WID)
            in_idx = ih * WID + iw
            v = tl.load(x_ptr + in_idx, mask_in, other=0.0)
            wval = tl.load(w_ptr + kh * KS + kw)
            accs = accs + v * wval
    # Write outputs (with masking)
    tl.store(y_ptr + offs_ow, accs, mask_ow)


def kernel_function(x, weight):
    """
    x: (N, C, H, W)
    weight: (C, KS, KS) or (C, KS*KS)
    Returns: (N, C, H-KS+1, W-KS+1)
    """
    N, C, H, WID = x.shape
    if weight.ndim == 3:
        KS = weight.shape[-1]
        weight = weight.reshape(C, KS * KS)
    else:
        KS = int(weight.shape[1] ** 0.5)
    OH = H - KS + 1
    OW = WID - KS + 1
    TILE_O = 4
    grid = (
        N,  # batch
        C,  # channel
        OH, # output height
        (OW + TILE_O - 1) // TILE_O  # output width tiles
    )
    y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
    depthwise_1dtile[grid](
        x, weight, y,
        C, H, WID, OH, OW, KS,
        TILE_O
    )
    return y
