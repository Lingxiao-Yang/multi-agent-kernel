"""
Direct vectorized 4x4 max pooling (stride=1, padding=1, dilation=1) with window prefetching.
Each program loads all 16 input values for its output window using four vectorized tl.load calls (one per row).
Reduces redundant memory traffic and exploits spatial locality in L1/L2 caches.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def pool(X, Y, H: tl.constexpr, W: tl.constexpr, H_OUT: tl.constexpr, W_OUT: tl.constexpr, TOTAL: tl.constexpr, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    # Map i to output indices: (n, c, h_out, w_out)
    w_out = i % W_OUT
    h_out = (i // W_OUT) % H_OUT
    plane = i // (H_OUT * W_OUT)

    # For padding=1, stride=1, dilation=1
    h_in0 = h_out - 1
    w_in0 = w_out - 1

    acc = tl.full((B,), float('-inf'), tl.float32)
    for r in range(4):
        h_idx = h_in0 + r
        # Broadcast to shape (B,) for vectorized loads
        row_in_bounds = (h_idx >= 0) & (h_idx < H)
        # For each row, compute vector of column start positions
        w_idx_vec = w_in0 + tl.arange(0, 4)
        # Broadcast h_idx, plane to vectors
        plane_vec = plane[:, None]
        h_idx_vec = tl.full((B, 4), h_idx, tl.int32)
        w_idx_vec_broadcast = w_idx_vec[None, :].to(tl.int32)
        # Valid mask for each col in this row
        col_in_bounds = (w_idx_vec_broadcast >= 0) & (w_idx_vec_broadcast < W)
        row_valid = row_in_bounds[:, None]
        mask = row_valid & col_in_bounds
        # Compute pointers for vector load
        # ptr = X + plane * H * W + h_idx * W + w_idx
        ptr = X + plane_vec * H * W + h_idx_vec * W + w_idx_vec_broadcast
        # If out of bounds in row or col, mask the whole load
        # For Triton, flatten ptr and mask for tl.load
        ptr_flat = ptr.reshape(-1)
        mask_flat = mask.reshape(-1)
        vals = tl.load(ptr_flat, mask_flat, other=float('-inf')).reshape(B, 4)
        # Reduce across the row: max of 4 cols
        row_max = tl.maximum(tl.maximum(vals[:,0], vals[:,1]), tl.maximum(vals[:,2], vals[:,3]))
        # Update accumulator
        acc = tl.maximum(acc, row_max)
    # Write result
    out_ptr = Y + i
    tl.store(out_ptr, acc, i < TOTAL)

def kernel_function(x):
    n, c, h, w = x.shape
    H_OUT = h - 1
    W_OUT = w - 1
    y = torch.empty((n, c, H_OUT, W_OUT), device=x.device, dtype=x.dtype)
    total = n * c * H_OUT * W_OUT
    BLOCK = 256
    grid = (triton.cdiv(total, BLOCK),)
    pool[grid](x, y, h, w, H_OUT, W_OUT, total, BLOCK)
    return y
