import torch
import triton
import triton.language as tl

BLOCK = 256
K = 4
S = 1
P = 1
D = 1

@triton.jit
def horiz_pool(x, inter, H: tl.constexpr, W: tl.constexpr, W_OUT: tl.constexpr, BLOCK: tl.constexpr):
    # Each program processes BLOCK output columns for a fixed (n, c, h)
    pid = tl.program_id(0)
    n = pid // (64 * H)
    c = (pid // H) % 64
    h = pid % H
    col_off = tl.arange(0, BLOCK)
    out_col = col_off  # output col indices in [0, W_OUT)
    mask_col = out_col < W_OUT

    # For each output col, compute max over 1D window
    # Input col for output_col is: out_col * S - P + k*D, k in [0,K)
    acc = tl.full((BLOCK,), float('-inf'), tl.float32)
    X_plane_off = (n * 64 + c) * H * W + h * W
    for k in range(K):
        in_col = out_col * S - P + k * D
        valid = mask_col & (in_col >= 0) & (in_col < W)
        v = tl.load(x + X_plane_off + in_col, valid, other=float('-inf'))
        acc = tl.maximum(acc, v)
    # Output: inter[n, c, h, out_col]
    inter_off = (n * 64 + c) * H * W_OUT + h * W_OUT + out_col
    tl.store(inter + inter_off, acc, mask_col)

@triton.jit
def vert_pool(inter, y, H: tl.constexpr, W: tl.constexpr, H_OUT: tl.constexpr, BLOCK: tl.constexpr):
    # Each program processes BLOCK output rows for a fixed (n, c, w)
    pid = tl.program_id(0)
    n = pid // (64 * W)
    c = (pid // W) % 64
    w = pid % W
    row_off = tl.arange(0, BLOCK)
    out_row = row_off  # output row indices in [0, H_OUT)
    mask_row = out_row < H_OUT
    # For each output row, compute max over 1D window
    acc = tl.full((BLOCK,), float('-inf'), tl.float32)
    INTER_plane_off = (n * 64 + c) * H * W + w
    for k in range(K):
        in_row = out_row * S - P + k * D
        valid = mask_row & (in_row >= 0) & (in_row < H)
        v = tl.load(inter + INTER_plane_off + in_row * W, valid, other=float('-inf'))
        acc = tl.maximum(acc, v)
    # Output: y[n, c, out_row, w]
    y_off = (n * 64 + c) * H_OUT * W + out_row * W + w
    tl.store(y + y_off, acc, mask_row)

def kernel_function(x):
    # x: (n, c, h, w)
    n, c, h, w = x.shape
    assert c == 64, 'This kernel assumes channels==64 for shape mapping.'
    w_out = w - 1  # (w + 2*P - K)//S + 1
    h_out = h - 1
    device = x.device
    dtype = x.dtype
    inter = torch.empty((n, c, h, w_out), device=device, dtype=dtype)
    y = torch.empty((n, c, h_out, w_out), device=device, dtype=dtype)
    # 1st pass: horizontal pooling
    num_row_progs = n * c * h
    horiz_pool[( (num_row_progs + BLOCK - 1) // BLOCK, )](
        x,
        inter,
        h, w, w_out, BLOCK,
        num_warps=4
    )
    # 2nd pass: vertical pooling
    num_col_progs = n * c * w_out
    vert_pool[( (num_col_progs + BLOCK - 1) // BLOCK, )](
        inter,
        y,
        h, w_out, h_out, BLOCK,
        num_warps=4
    )
    return y
