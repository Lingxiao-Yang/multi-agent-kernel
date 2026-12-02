"""
Hierarchical block scan for large 2D prefix sums:
- Each row is divided into tiles (tile_size=8192).
- Pass 1: Each tile computes a local prefix sum, writes output, and stores its tile sum.
- Pass 2: For each row, compute prefix sum (carry) of the tile sums.
- Pass 3: Each tile (except first) adds its carry to its outputs.
"""
import torch
import triton
import triton.language as tl

# TILE_SIZE must be a power of two for efficient scan
TILE_SIZE = 8192

@triton.jit
def scan_tile_kernel(X, Y, tile_sums, N: tl.constexpr, TILE: tl.constexpr, num_tiles: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    start = tile * TILE
    offs = start + tl.arange(0, TILE)
    mask = offs < N
    x = tl.load(X + row*N + offs, mask, other=0)
    acc = x.to(tl.float32)
    # Inclusive scan with static, power-of-two unroll
    stride = 1
    while stride < TILE:
        tmp = tl.zeros((TILE,), dtype=tl.float32)
        idx = tl.arange(0, TILE)
        cond = idx >= stride
        tmp = tl.where(cond, acc[idx - stride], 0)
        acc = acc + tmp
        stride *= 2
    tl.store(Y + row*N + offs, acc, mask)
    # Store the sum of this tile (last valid element)
    # Find the last valid index in mask
    # For partial tiles, this is the highest index where mask is True
    last_valid_idx = tl.max(tl.where(mask, tl.arange(0, TILE), 0))
    tile_sum = acc[last_valid_idx]
    # Write tile sum if tile is in bounds
    if tile < num_tiles:
        tl.store(tile_sums + row*num_tiles + tile, tile_sum)

@triton.jit
def scan_carry_kernel(tile_sums, tile_carries, num_tiles: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, TILE_SIZE)
    mask = offs < num_tiles
    x = tl.load(tile_sums + row*num_tiles + offs, mask, other=0)
    # Inclusive scan
    acc = x
    stride = 1
    while stride < TILE_SIZE:
        tmp = tl.zeros((TILE_SIZE,), dtype=tl.float32)
        idx = offs
        cond = idx >= stride
        tmp = tl.where(cond, acc[idx - stride], 0)
        acc = acc + tmp
        stride *= 2
    # Exclusive scan: shift-right, set first element to zero
    carry = tl.zeros((TILE_SIZE,), dtype=tl.float32)
    # For elements i >= 1, carry[i] = acc[i-1], carry[0]=0
    idx = offs
    cond = idx > 0
    carry = tl.where(cond, acc[idx - 1], 0)
    # Only store up to num_tiles
    tl.store(tile_carries + row*num_tiles + offs, carry, mask)

@triton.jit
def add_carry_kernel(Y, tile_carries, N: tl.constexpr, TILE: tl.constexpr, num_tiles: tl.constexpr):
    row = tl.program_id(0)
    tile = tl.program_id(1)
    if tile == 0:
        return
    start = tile * TILE
    offs = start + tl.arange(0, TILE)
    mask = offs < N
    # tile_carry is scalar for this tile
    carry = tl.load(tile_carries + row*num_tiles + tile)
    y = tl.load(Y + row*N + offs, mask, other=0)
    y = y + carry
    tl.store(Y + row*N + offs, y, mask)

def kernel_function(x):
    # x: [M, N]
    M, N = x.shape
    device = x.device
    dtype = x.dtype
    TILE = TILE_SIZE
    num_tiles = (N + TILE - 1) // TILE
    y = torch.empty_like(x)
    tile_sums = torch.empty((M, num_tiles), device=device, dtype=torch.float32)
    scan_tile_kernel[(M, num_tiles)](
        x, y, tile_sums, N, TILE, num_tiles,
        num_warps=8
    )
    tile_carries = torch.empty_like(tile_sums)
    scan_carry_kernel[(M,)](
        tile_sums, tile_carries, num_tiles,
        num_warps=1
    )
    add_carry_kernel[(M, num_tiles)](
        y, tile_carries, N, TILE, num_tiles,
        num_warps=4
    )
    return y
