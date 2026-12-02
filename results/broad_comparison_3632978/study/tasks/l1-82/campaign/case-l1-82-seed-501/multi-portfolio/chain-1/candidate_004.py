import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_1dtile(
    X, W, Y,
    C: tl.constexpr, H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, KS: tl.constexpr,
    TILE_O: tl.constexpr, NUM_OW_TILES: tl.constexpr
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_tile = tl.program_id(2)  # packs (oh, tile_idx)

    oh = pid_tile // NUM_OW_TILES
    tile_idx = pid_tile % NUM_OW_TILES
    ow_start = tile_idx * TILE_O
    offs_ow = ow_start + tl.arange(0, TILE_O)
    mask_ow = offs_ow < OW

    n = pid_n
    c = pid_c

    # Only work if oh < OH (the packed axis may overrun)
    if oh >= OH:
        return

    x_ptr = X + n * C * H * WID + c * H * WID
    w_ptr = W + c * (KS * KS)
    y_ptr = Y + n * C * OH * OW + c * OH * OW + oh * OW

    accs = tl.zeros((TILE_O,), dtype=tl.float32)
    for kh in range(KS):
        ih = oh + kh
        for kw in range(KS):
            iw = offs_ow + kw
            mask_in = mask_ow & (iw < WID) & (ih < H)
            in_idx = ih * WID + iw
            v = tl.load(x_ptr + in_idx, mask_in, other=0.0)
            wval = tl.load(w_ptr + kh * KS + kw)
            accs = accs + v * wval
    tl.store(y_ptr + offs_ow, accs, mask_ow)

def kernel_function(x, weight):
    """
    x: (N, C, H, W)
    weight: (C, KS*KS) [must already be flattened on caller]
    Returns: (N, C, H-KS+1, W-KS+1)
    """
    N, C, H, WID = x.shape
    KS = int(weight.shape[1] ** 0.5)
    OH = H - KS + 1
    OW = WID - KS + 1
    TILE_O = 4
    NUM_OW_TILES = (OW + TILE_O - 1) // TILE_O
    grid = (
        N,  # batch
        C,  # channel
        OH * NUM_OW_TILES  # packed (oh, ow_tile)
    )
    y = torch.empty((N, C, OH, OW), device=x.device, dtype=x.dtype)
    depthwise_1dtile[grid](
        x, weight, y,
        C, H, WID, OH, OW, KS,
        TILE_O, NUM_OW_TILES
    )
    return y
