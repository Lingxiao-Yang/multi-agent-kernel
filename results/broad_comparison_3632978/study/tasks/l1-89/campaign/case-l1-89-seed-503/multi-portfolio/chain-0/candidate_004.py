"""
Hierarchical block scan (two-pass tiled scan) for row-wise prefix sum using Triton.
This version repairs the previous failures by using fully vectorized, Triton-supported idioms to select the last valid prefix sum in each tile (for carry propagation), and to perform prefix sum of tile sums for carry-ins.
All kernel-side shapes are constexpr; all loads/stores are masked at boundaries.
No host arithmetic is performed.
"""
import torch
import triton
import triton.language as tl

TILE = 4096  # Power of two for best perf; 32768/TILE = 8 tiles per row

@triton.jit
def scan_tiles_kernel(X, Y, tile_sums, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    offs = tile * TILE + tl.arange(0, TILE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask, other=0)
    y = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + row * N + offs, y, mask)
    # Compute the number of valid elements in tile
    num_valid = tl.sum(mask)
    # Select the last valid value in y using a vectorized mask (no Python indexing or if)
    last_val = tl.sum(tl.where(tl.arange(0, TILE) == (num_valid - 1), y, 0.0))
    # If num_valid==0 (tile out of bounds), last_val is zero
    tl.store(tile_sums + row * ((N + TILE - 1) // TILE) + tile, last_val)

@triton.jit
def add_carries_kernel(Y, tile_sums, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    ntiles = (N + TILE - 1) // TILE
    # Load all tile_sums for this row into a vector (with masking for bounds)
    tile_idxs = tl.arange(0, ntiles)
    tile_sums_vec = tl.load(tile_sums + row * ntiles + tile_idxs, tile_idxs < ntiles, other=0.0)
    # Compute exclusive prefix sum (carry-in) for each tile: carry[tile] = sum(tile_sums_vec[:tile])
    # Use Hillis-Steele scan idiom (SIMT prefix sum) on device
    # Each program computes the carry-in for its tile
    # For tile==0, carry_in=0; else sum(tile_sums_vec[0:tile])
    # Vectorized: mask = tile_idxs < tile
    carry_in = tl.sum(tl.where(tile_idxs < tile, tile_sums_vec, 0.0))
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
