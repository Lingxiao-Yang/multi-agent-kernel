import torch
import triton
import triton.language as tl

@triton.jit
def horiz_pool_kernel(
    x_ptr, out_ptr,
    N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr, D: tl.constexpr,
    pooled_W: tl.constexpr, BLOCK: tl.constexpr
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_h = tl.program_id(2)
    nw = tl.arange(0, BLOCK)
    n = pid_n
    c = pid_c
    h = pid_h
    w_out = nw
    out_offset = ((n * C + c) * H + h) * pooled_W + w_out
    x_row_ptr = x_ptr + ((n * C + c) * H + h) * W
    mask = w_out < pooled_W
    for w_rel in range(0, BLOCK):
        if w_rel >= pooled_W:
            continue
        out_idx = w_rel
        left = w_rel * S - P
        acc = tl.full((), float('-inf'), tl.float32)
        for k in range(K):
            w_in = left + k * D
            in_bounds = (w_in >= 0) & (w_in < W)
            val = tl.load(x_row_ptr + w_in, in_bounds, other=float('-inf'))
            acc = tl.maximum(acc, val)
        tl.store(out_ptr + ((n * C + c) * H + h) * pooled_W + out_idx, acc)

@triton.jit
def vert_pool_kernel(
    x_ptr, out_ptr,
    N: tl.constexpr, C: tl.constexpr, H: tl.constexpr, W: tl.constexpr,
    K: tl.constexpr, S: tl.constexpr, P: tl.constexpr, D: tl.constexpr,
    pooled_H: tl.constexpr, BLOCK: tl.constexpr
):
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_w = tl.program_id(2)
    nh = tl.arange(0, BLOCK)
    n = pid_n
    c = pid_c
    w = pid_w
    h_out = nh
    out_offset = ((n * C + c) * pooled_H + h_out) * W + w
    x_col_ptr = x_ptr + ((n * C + c) * H) * W + h_out * W + w
    mask = h_out < pooled_H
    for h_rel in range(0, BLOCK):
        if h_rel >= pooled_H:
            continue
        out_idx = h_rel
        top = h_rel * S - P
        acc = tl.full((), float('-inf'), tl.float32)
        for k in range(K):
            h_in = top + k * D
            in_bounds = (h_in >= 0) & (h_in < H)
            val = tl.load(x_ptr + ((n * C + c) * H + h_in) * W + w, in_bounds, other=float('-inf'))
            acc = tl.maximum(acc, val)
        tl.store(out_ptr + ((n * C + c) * pooled_H + out_idx) * W + w, acc)

def kernel_function(x):
    # Pooling parameters from problem statement
    K = 4  # kernel_size
    S = 1  # stride
    P = 1  # padding
    D = 1  # dilation
    N, C, H, W = x.shape
    pooled_W = (W + 2 * P - D * (K - 1) - 1) // S + 1
    pooled_H = (H + 2 * P - D * (K - 1) - 1) // S + 1
    # First pass: horizontal 1D max pooling
    horiz_out = torch.empty((N, C, H, pooled_W), device=x.device, dtype=x.dtype)
    BLOCK_W = 128
    horiz_grid = (N, C, H)
    horiz_pool_kernel[horiz_grid](
        x, horiz_out, N, C, H, W, K, S, P, D, pooled_W, BLOCK_W
    )
    # Second pass: vertical 1D max pooling
    out = torch.empty((N, C, pooled_H, pooled_W), device=x.device, dtype=x.dtype)
    BLOCK_H = 128
    vert_grid = (N, C, pooled_W)
    vert_pool_kernel[vert_grid](
        horiz_out, out, N, C, H, pooled_W, K, S, P, D, pooled_H, BLOCK_H
    )
    # Return output in expected shape
    return out[:, :, :pooled_H, :pooled_W].contiguous()
