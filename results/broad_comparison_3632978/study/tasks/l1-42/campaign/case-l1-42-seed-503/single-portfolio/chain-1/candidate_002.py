"""Direct 4x4 max pooling with stride 1 and padding 1, with vectorized 4x4 loads for each output."""
import torch
import triton
import triton.language as tl

@triton.jit
def pool(X, Y, H: tl.constexpr, W: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    col = i % (W - 1) - 1  # output col, offset by -1 for padding
    row = (i // (W - 1)) % (H - 1) - 1  # output row, offset by -1 for padding
    plane = i // ((H - 1) * (W - 1))

    # Prepare to load 16 values per output
    acc = tl.full((B,), float('-inf'), tl.float32)
    # Precompute input row and col indices for the 4x4 window
    for r in range(4):
        in_row = row + r
        row_mask = (in_row >= 0) & (in_row < H)
        for c in range(4):
            in_col = col + c
            col_mask = (in_col >= 0) & (in_col < W)
            valid = (i < TOTAL) & row_mask & col_mask
            off = plane * H * W + in_row * W + in_col
            v = tl.load(X + off, valid, other=float('-inf'))
            acc = tl.maximum(acc, v)
    tl.store(Y + i, acc, i < TOTAL)

# Vectorized window load version
# In this version, for each program/thread, we create a (B, 16) tensor of offsets and mask, then load all 16 elements in one call per output
@triton.jit
def pool_vec(X, Y, H: tl.constexpr, W: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    col = i % (W - 1) - 1  # output col, offset by -1 for padding
    row = (i // (W - 1)) % (H - 1) - 1  # output row, offset by -1 for padding
    plane = i // ((H - 1) * (W - 1))

    # Compute the offsets for the 4x4 window for each output
    window_r = tl.arange(0, 4)  # (4,)
    window_c = tl.arange(0, 4)  # (4,)
    # Broadcast to (B, 4, 4): each row in batch B has all 16 input indices
    in_row = row[:, None, None] + window_r[None, :, None]  # (B,4,1)
    in_col = col[:, None, None] + window_c[None, None, :]  # (B,1,4)
    # Reduce to (B, 4, 4)
    in_row = in_row + tl.zeros((B,4,4), tl.int32)
    in_col = in_col + tl.zeros((B,4,4), tl.int32)
    # Masks for valid indices
    mask_row = (in_row >= 0) & (in_row < H)
    mask_col = (in_col >= 0) & (in_col < W)
    valid = (i[:, None, None] < TOTAL) & mask_row & mask_col
    # Compute flat offsets for input X
    off = plane[:, None, None] * H * W + in_row * W + in_col  # (B,4,4)
    # Reshape for tl.load: (B,16), mask (B,16)
    off_flat = off.reshape((B, 16))
    valid_flat = valid.reshape((B, 16))
    # Load all 16 values per output at once
    vals = tl.load(X + off_flat, valid_flat, other=float('-inf'))  # (B,16)
    # Reduce along axis=1 for max
    acc = tl.max(vals, 1)  # (B,)
    tl.store(Y + i, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    y = torch.empty((n, c, h - 1, w - 1), device=x.device, dtype=x.dtype)
    total = n * c * (h - 1) * (w - 1)
    block = 256
    grid = (triton.cdiv(total, block),)
    pool_vec[grid](x, y, h, w, total, block)
    return y
