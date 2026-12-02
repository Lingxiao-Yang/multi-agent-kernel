import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_stencil_kernel(
    X, W, Y,
    H: tl.constexpr, WID: tl.constexpr, OUT_H: tl.constexpr, OUT_W: tl.constexpr,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_tile_y = tl.program_id(2)
    pid_tile_x = tl.program_id(3)

    row_o = pid_tile_y * BLOCK_M
    col_o = pid_tile_x * BLOCK_N

    # Output tile indices
    offs_m = tl.arange(0, BLOCK_M)
    offs_n = tl.arange(0, BLOCK_N)
    out_rows = row_o + offs_m[:, None]  # (BLOCK_M, 1)
    out_cols = col_o + offs_n[None, :]  # (1, BLOCK_N)
    out_mask = (out_rows < OUT_H) & (out_cols < OUT_W)

    # Input base indices for this (n, c)
    base_x = pid_n * H * WID * 1 + pid_c * H * WID
    base_w = pid_c * 9
    # Accumulator
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    # For each stencil offset
    for dr in range(3):
        for dc in range(3):
            in_rows = out_rows + dr  # (BLOCK_M, 1)
            in_cols = out_cols + dc  # (1, BLOCK_N)
            in_mask = (in_rows < H) & (in_cols < WID) & out_mask
            x_idx = base_x + in_rows * WID + in_cols  # (BLOCK_M, BLOCK_N)
            w_idx = base_w + dr * 3 + dc
            w_val = tl.load(W + w_idx)
            x_val = tl.load(X + x_idx, in_mask, other=0.0)
            acc += x_val * w_val
    # Store output
    y_idx = pid_n * OUT_H * OUT_W * 1 + pid_c * OUT_H * OUT_W + out_rows * OUT_W + out_cols  # (BLOCK_M, BLOCK_N)
    tl.store(Y + y_idx, acc, out_mask)

def kernel_function(x, weight):
    n, c, h, w = x.shape
    kernel = 3
    out_h = h - kernel + 1
    out_w = w - kernel + 1
    y = torch.empty((n, c, out_h, out_w), device=x.device, dtype=x.dtype)
    BLOCK_M = 16
    BLOCK_N = 16
    # Compute tile grid
    tiles_y = (out_h + BLOCK_M - 1) // BLOCK_M
    tiles_x = (out_w + BLOCK_N - 1) // BLOCK_N
    grid = (n, c, tiles_y, tiles_x)
    depthwise_stencil_kernel[grid](
        x, weight, y,
        h, w, out_h, out_w,
        BLOCK_M, BLOCK_N
    )
    return y
