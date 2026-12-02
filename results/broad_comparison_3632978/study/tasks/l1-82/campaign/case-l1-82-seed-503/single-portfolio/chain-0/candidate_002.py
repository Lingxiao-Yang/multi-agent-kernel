"""
Depthwise 3x3 valid convolution, vectorized along output width per program.
Each program computes BLOCK_W adjacent output columns for a (batch, channel, row).
"""
import torch
import triton
import triton.language as tl

BLOCK_W = 8  # Number of output columns per program (tunable)
K = 3

@triton.jit
def depthwise_vec(
    X, W, Y,
    H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr,
    BLOCK_W: tl.constexpr
):
    batch = tl.program_id(0)
    channel = tl.program_id(1)
    out_row = tl.program_id(2)
    out_col_block = tl.program_id(3)

    # Output column indices this program computes
    col_start = out_col_block * BLOCK_W
    cols = col_start + tl.arange(0, BLOCK_W)
    row = out_row

    # Mask for valid output columns
    mask_cols = cols < OW
    mask_rows = row < OH
    mask = mask_cols & mask_rows

    # Offset to this (batch, channel) input
    x_off = (batch * WID * H) + (channel * WID * H)
    # Offset to this (batch, channel) output
    y_off = (batch * OH * OW) + (channel * OH * OW)

    # For each output column in the block, accumulate convolution
    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for kr in range(K):
        in_row = row + kr
        for kc in range(K):
            in_cols = cols + kc
            # Mask for input bounds
            in_row_mask = (in_row >= 0) & (in_row < H)
            in_col_mask = (in_cols >= 0) & (in_cols < WID)
            in_mask = in_row_mask & in_col_mask & mask_cols
            # Load input as a vector (with predication)
            x_ptrs = X + x_off + in_row * WID + in_cols
            x_vals = tl.load(x_ptrs, in_mask, other=0.0)
            # Load weight (all outputs in this block share channel and kr, kc)
            w_idx = channel * (K * K) + kr * K + kc
            w_val = tl.load(W + w_idx)
            acc = acc + x_vals * w_val
    # Store output (with predication on mask)
    y_ptrs = Y + y_off + row * OW + cols
    tl.store(y_ptrs, acc, mask)


def kernel_function(x, weight):
    # x: (N, C, H, W)
    # weight: (C, 3, 3) flattened
    n, c, h, w = x.shape
    oh = h - 2
    ow = w - 2
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    # How many blocks along width?
    num_blocks_w = (ow + BLOCK_W - 1) // BLOCK_W
    grid = (n, c, oh, num_blocks_w)
    depthwise_vec[grid](x, weight, y, h, w, oh, ow, BLOCK_W)
    return y
