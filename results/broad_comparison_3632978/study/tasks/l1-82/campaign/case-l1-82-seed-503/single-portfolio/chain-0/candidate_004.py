"""
Depthwise KxK valid convolution with width-tiled vectorization and constexpr kernel shape arguments.
Grid: (N*C, OH, num_blocks_w), with (batch, channel) unpacked in kernel.
Each program computes BLOCK_W adjacent output columns for a (batch, channel, row).
K (kernel size) is a tl.constexpr argument.
"""
import torch
import triton
import triton.language as tl

BLOCK_W = 8  # Tunable: number of output columns per program

@triton.jit
def depthwise_vec_const(
    X, W, Y,
    N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, K: tl.constexpr, BLOCK_W: tl.constexpr
):
    pid_ncx = tl.program_id(0)  # fused (n * c)
    pid_oh = tl.program_id(1)   # output row
    pid_blk = tl.program_id(2)  # width block

    n = pid_ncx // C
    c = pid_ncx % C
    oh = pid_oh
    ow_start = pid_blk * BLOCK_W
    ow_idxs = ow_start + tl.arange(0, BLOCK_W)
    valid_col = ow_idxs < OW
    valid_row = oh < OH
    valid = valid_col & valid_row

    acc = tl.zeros((BLOCK_W,), dtype=tl.float32)
    for kh in range(K):
        in_row = oh + kh
        in_row_mask = (in_row >= 0) & (in_row < H)
        for kw in range(K):
            in_col = ow_idxs + kw
            in_col_mask = (in_col >= 0) & (in_col < WID)
            in_mask = in_row_mask & in_col_mask & valid_col
            x_ptrs = (
                X + n * C * H * WID + c * H * WID + in_row * WID + in_col
            )
            x_vals = tl.load(x_ptrs, in_mask, other=0.0)
            w_idx = c * (K*K) + kh * K + kw
            w_val = tl.load(W + w_idx)
            acc = acc + x_vals * w_val
    y_ptrs = Y + n * C * OH * OW + c * OH * OW + oh * OW + ow_idxs
    tl.store(y_ptrs, acc, valid)

def kernel_function(x, weight):
    # x: (N, C, H, W)
    # weight: (C, K, K) flattened
    n, c, h, w = x.shape
    K = int(weight.shape[1])
    oh = h - K + 1
    ow = w - K + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    num_blocks_w = (ow + BLOCK_W - 1) // BLOCK_W
    grid = (n * c, oh, num_blocks_w)
    depthwise_vec_const[grid](x, weight, y, n, c, h, w, oh, ow, K, BLOCK_W)
    return y
