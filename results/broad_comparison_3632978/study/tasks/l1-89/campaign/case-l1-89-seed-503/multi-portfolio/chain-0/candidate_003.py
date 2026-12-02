"""
Optimized row-parallel prefix sum (scan) kernel with tiled blocks for improved occupancy.
Each row is divided into tiles of size TILE (e.g. 4096), and a program is launched per (row, tile).
Two-pass device-side scan:
  1. Each tile computes local prefix sum, and writes out its tile sum to a carry buffer.
  2. For each row, compute prefix sum of tile sums (carries), and add to each tile.
All work is performed on device; masking handles the last tile per row.
"""
import torch
import triton
import triton.language as tl

TILE = 4096  # Must divide 32768; power of two for best perf

@triton.jit
def scan_tiles_kernel(X, Y, tile_sums, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * TILE + tl.arange(0, TILE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask, other=0)
    y = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + row * N + offs, y, mask)
    # Write the sum (last prefix-sum element) of this tile for carry propagation
    num_valid = tl.sum(mask)
    last_val = y[num_valid - 1] if num_valid > 0 else 0.0
    tl.store(tile_sums + row * ((N + TILE - 1) // TILE) + tile, last_val)

@triton.jit
def add_carries_kernel(Y, tile_sums, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    ntiles = (N + TILE - 1) // TILE
    # Compute carry-in for this tile: prefix sum over tile_sums[0:tile]
    # Use serial reduction since ntiles is small (8 for 32768/4096)
    if tile == 0:
        carry_in = 0.0
    else:
        carry_in = 0.0
        for t in range(tile):
            carry_in += tl.load(tile_sums + row * ntiles + t)
    # Add carry_in to all elements in this tile except the first tile (tile==0)
    offs = tile * TILE + tl.arange(0, TILE)
    mask = (offs < N) & (tile > 0)
    y = tl.load(Y + row * N + offs, mask, other=0)
    y = y + carry_in
    tl.store(Y + row * N + offs, y, mask)

def kernel_function(x):
    B, N = x.shape
    TILE_ = TILE
    ntiles = (N + TILE_ - 1) // TILE_
    y = torch.empty_like(x)
    tile_sums = torch.empty((B, ntiles), device=x.device, dtype=torch.float32)
    # Pass 1: Local tile scans and write out tile sums
    grid1 = (B, ntiles)
    scan_tiles_kernel[grid1](x, y, tile_sums, N, TILE_, num_warps=4)
    # Pass 2: For each tile > 0, add carry (prefix sum of previous tile sums)
    add_carries_kernel[grid1](y, tile_sums, N, TILE_, num_warps=4)
    return y
