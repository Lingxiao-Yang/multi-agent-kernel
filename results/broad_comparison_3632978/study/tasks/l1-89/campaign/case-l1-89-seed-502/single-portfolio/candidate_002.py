"""
Hierarchical block scan for 2D prefix sum (cumsum over axis=1), with Triton-compliant block sum extraction.
First kernel: Each (row, block) computes a local scan and saves the last value to a carry buffer (using supported masking/reduction idiom).
Second kernel: Computes prefix sum of the carry buffer (per row).
Third kernel: Adds carry-in to all but the first block on each row.
No host arithmetic; all masking correct at row/block boundaries.
"""
import torch
import triton
import triton.language as tl

TILE = 1024  # Columns per block, must be power of 2

@triton.jit
def block_scan_kernel(X, Y, Carry, M: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    col_off = block * TILE
    offs = col_off + tl.arange(0, TILE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask, other=0.0)
    y = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + row * N + offs, y, mask)
    # Compute mask for last valid position in this block
    last_valid = tl.minimum(N - 1, col_off + TILE - 1)
    is_last = offs == last_valid
    block_sum = tl.sum(tl.where(is_last, y, 0.0))
    # Write to carry buffer if block is in-range
    num_blocks = (N + TILE - 1) // TILE
    if block < num_blocks:
        tl.store(Carry + row * num_blocks + block, block_sum)

@triton.jit
def carry_prefix_kernel(Carry, CarryPS, M: tl.constexpr, NumBlocks: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, NumBlocks)
    mask = offs < NumBlocks
    x = tl.load(Carry + row * NumBlocks + offs, mask, other=0.0)
    y = tl.cumsum(x, 0)
    tl.store(CarryPS + row * NumBlocks + offs, y, mask)

@triton.jit
def block_add_carry_kernel(Y, CarryPS, M: tl.constexpr, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    col_off = block * TILE
    offs = col_off + tl.arange(0, TILE)
    mask = offs < N
    num_blocks = (N + TILE - 1) // TILE
    # Only non-first blocks add carry-in
    if block > 0:
        carry = tl.load(CarryPS + row * num_blocks + (block - 1))
        y = tl.load(Y + row * N + offs, mask, other=0.0)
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
    grid = (M, NumBlocks)
    block_scan_kernel[grid](x, y, carry, M, N, TILE_, num_warps=8)
    # Second pass: prefix sum of carry buffer per row
    grid_carry = (M,)
    carry_prefix_kernel[grid_carry](carry, carry_ps, M, NumBlocks, num_warps=1)
    # Third pass: add carry-in to each block except the first
    block_add_carry_kernel[grid](y, carry_ps, M, N, TILE_, num_warps=8)
    return y
