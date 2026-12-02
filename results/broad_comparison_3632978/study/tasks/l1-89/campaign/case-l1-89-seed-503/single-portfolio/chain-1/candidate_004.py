"""
Hierarchical block scan with explicit carry propagation in three Triton kernels.
Each row is divided into fixed-size tiles. Each (row, tile) computes local scan and tile sum.
A second kernel does prefix sum of tile sums for each row (carry).
A third kernel adds the carry to each tile's output. All shapes/strides/masks are static.
"""
import torch
import triton
import triton.language as tl

TILE = 4096  # tile width (must be power of two)

@triton.jit
def scan_tile_kernel(X, Y, tile_sums, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    start = tile * TILE
    offs = start + tl.arange(0, TILE)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask, other=0)
    acc = x.to(tl.float32)
    # Inclusive scan in-place, unrolled log2(TILE) steps
    stride = 1
    while stride < TILE:
        acc += tl.where(tl.arange(0, TILE) >= stride, acc[tl.arange(0, TILE) - stride], 0)
        stride *= 2
    tl.store(Y + row * N + offs, acc, mask)
    # Store tile sum: last valid element in this tile
    last_idx = N - 1 - start
    tile_sum = tl.where((last_idx >= 0) & (last_idx < TILE), acc[last_idx], 0)
    # Only one thread per program writes tile sum (the last valid thread in tile, or 0 if tile is empty)
    if tl.program_id(1) * TILE < N:
        if tl.arange(0, TILE)[-1] == last_idx:
            tl.store(tile_sums + row * ((N + TILE - 1) // TILE) + tile, tile_sum)

@triton.jit
def scan_carry_kernel(tile_sums, carries, num_tiles: tl.constexpr):
    row = tl.program_id(0)
    ts_ptr = tile_sums + row * num_tiles
    cs_ptr = carries + row * num_tiles
    acc = tl.load(ts_ptr + tl.arange(0, num_tiles))
    # Inclusive scan over tile_sums
    stride = 1
    while stride < num_tiles:
        acc += tl.where(tl.arange(0, num_tiles) >= stride, acc[tl.arange(0, num_tiles) - stride], 0)
        stride *= 2
    # Carry for tile i is sum of all previous tile_sums (exclusive scan)
    ex = tl.zeros((num_tiles,), dtype=tl.float32)
    ex = tl.cat([tl.zeros((1,), dtype=tl.float32), acc[:-1]])
    tl.store(cs_ptr + tl.arange(0, num_tiles), ex)

@triton.jit
def add_carry_kernel(Y, carries, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    start = tile * TILE
    offs = start + tl.arange(0, TILE)
    mask = offs < N
    # Carry for this tile
    carry = tl.load(carries + row * ((N + TILE - 1) // TILE) + tile)
    y = tl.load(Y + row * N + offs, mask, other=0)
    y = y + carry
    tl.store(Y + row * N + offs, y, mask)

def kernel_function(x):
    M, N = x.shape
    num_tiles = (N + TILE - 1) // TILE
    y = torch.empty_like(x)
    tile_sums = torch.zeros((M, num_tiles), dtype=torch.float32, device=x.device)
    carries = torch.zeros((M, num_tiles), dtype=torch.float32, device=x.device)
    # 1st pass: tile scan and save tile_sums
    scan_tile_kernel[(M, num_tiles)](x, y, tile_sums, N, TILE, num_warps=2)
    # 2nd pass: scan tile_sums to get carries
    scan_carry_kernel[(M,)](tile_sums, carries, num_tiles, num_warps=1)
    # 3rd pass: add carry to each tile
    add_carry_kernel[(M, num_tiles)](y, carries, N, TILE, num_warps=2)
    return y
