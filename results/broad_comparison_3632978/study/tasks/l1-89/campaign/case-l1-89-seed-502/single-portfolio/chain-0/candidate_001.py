"""
Two-pass hierarchical block scan per row for large 2D prefix sum.
First kernel: Each (row, block) program computes a local cumsum over TILE columns, stores results, and writes block sum to carry buffer.
Second kernel: Each (row, block) program adds carry-in from carry buffer prefix sum to non-first blocks.
Handles masking at row/block edges.
"""
import torch
import triton
import triton.language as tl

TILE = 1024  # Power-of-2 tile size (columns per block)

@triton.jit
def block_scan_kernel(X, Y, Carry, M: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    col_off = block * TILE
    offs = col_off + tl.arange(0, TILE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask, other=0)
    y = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + row * N + offs, y, mask)
    # Write the sum of this block to carry buffer
    # The last element in the block is the sum of this block
    last_idx = tl.minimum(N - col_off - 1, TILE - 1)
    block_sum = y[last_idx] if col_off < N else 0.0
    tl.store(Carry + row * ((N + TILE - 1) // TILE) + block, block_sum, block < ((N + TILE - 1) // TILE))

@triton.jit
def carry_prefix_kernel(Carry, CarryPS, M: tl.constexpr, NumBlocks: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, NumBlocks)
    mask = offs < NumBlocks
    x = tl.load(Carry + row * NumBlocks + offs, mask, other=0)
    y = tl.cumsum(x, 0)
    tl.store(CarryPS + row * NumBlocks + offs, y, mask)

@triton.jit
def block_add_carry_kernel(Y, CarryPS, M: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    col_off = block * TILE
    offs = col_off + tl.arange(0, TILE)
    mask = offs < N
    # Only non-first blocks add carry-in
    if block > 0:
        carry = tl.load(CarryPS + row * ((N + TILE - 1) // TILE) + (block - 1))
        y = tl.load(Y + row * N + offs, mask, other=0)
        y = y + carry
        tl.store(Y + row * N + offs, y, mask)


def kernel_function(x):
    M, N = x.shape
    device = x.device
    dtype = x.dtype
    TILE_ = TILE
    NumBlocks = (N + TILE_ - 1) // TILE_
    y = torch.empty_like(x)
    carry = torch.empty((M, NumBlocks), dtype=torch.float32, device=device)
    carry_ps = torch.empty((M, NumBlocks), dtype=torch.float32, device=device)
    # First pass: local block scan and block sums
    grid = (M, NumBlocks)
    block_scan_kernel[grid](x, y, carry, M, N, TILE_, num_warps=8)
    # Second pass: prefix sum of carry buffer per row
    grid_carry = (M,)
    carry_prefix_kernel[grid_carry](carry, carry_ps, M, NumBlocks, num_warps=1)
    # Third pass: add carry-in to each block except the first
    block_add_carry_kernel[grid](y, carry_ps, M, N, TILE_, num_warps=8)
    return y
