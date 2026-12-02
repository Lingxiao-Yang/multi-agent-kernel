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
def scan_tile_kernel(X, Y, tile_sums, N: tl.constexpr, TILE: tl.constexpr):
    # grid: (num_rows, num_tiles_per_row)
    row = tl.program_id(0)
    tile = tl.program_id(1)
    start = tile * TILE
    offs = start + tl.arange(0, TILE)
    mask = offs < N
    x = tl.load(X + row*N + offs, mask, other=0)
    # Inclusive scan within tile
    acc = tl.zeros((TILE,), dtype=tl.float32)
    acc = x.to(tl.float32)
    for stride in [1,2,4,8,16,32,64,128,256,512,1024,2048,4096]:
        if stride >= TILE:
            break
        tmp = tl.zeros((TILE,), dtype=tl.float32)
        tmp = tl.where(tl.arange(0, TILE) >= stride, acc[tl.arange(0, TILE) - stride], 0)
        acc = acc + tmp
    tl.store(Y + row*N + offs, acc, mask)
    # Store the sum of this tile (last element, or last valid if partial tile)
    tile_sum = acc[tl.max(tl.where(mask, tl.arange(0, TILE), 0))]
    tl.store(tile_sums + row*tl.cdiv(N, TILE) + tile, tile_sum, tile < tl.cdiv(N, TILE))

@triton.jit
def scan_carry_kernel(tile_sums, tile_carries, num_tiles: tl.constexpr):
    # grid: (num_rows,)
    row = tl.program_id(0)
    acc = tl.zeros((TILE_SIZE,), dtype=tl.float32)
    offs = tl.arange(0, TILE_SIZE)
    # Load the tile sums for this row (padding with zeros)
    mask = offs < num_tiles
    x = tl.load(tile_sums + row*num_tiles + offs, mask, other=0)
    # Inclusive scan
    for stride in [1,2,4,8,16,32,64,128,256,512,1024,2048,4096]:
        if stride >= TILE_SIZE:
            break
        tmp = tl.zeros((TILE_SIZE,), dtype=tl.float32)
        tmp = tl.where(offs >= stride, x[offs - stride], 0)
        x = x + tmp
    # Carry for each tile is the sum of all previous tiles (exclusive prefix sum)
    # So we shift-right and set first element to zero
    carry = tl.cat([tl.zeros((1,), dtype=tl.float32), x[:TILE_SIZE-1]])
    tl.store(tile_carries + row*num_tiles + offs, carry, mask)

@triton.jit
def add_carry_kernel(Y, tile_carries, N: tl.constexpr, TILE: tl.constexpr):
    # grid: (num_rows, num_tiles_per_row)
    row = tl.program_id(0)
    tile = tl.program_id(1)
    if tile == 0:
        return  # first tile: carry is zero
    start = tile * TILE
    offs = start + tl.arange(0, TILE)
    mask = offs < N
    carry = tl.load(tile_carries + row*tl.cdiv(N, TILE) + tile, tile < tl.cdiv(N, TILE))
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
    # Pass 1: local tile scans and tile sums
    tile_sums = torch.empty((M, num_tiles), device=device, dtype=torch.float32)
    scan_tile_kernel[(M, num_tiles)](
        x, y, tile_sums, N, TILE,
        num_warps=8
    )
    # Pass 2: compute exclusive prefix sum of tile sums (carries)
    tile_carries = torch.empty_like(tile_sums)
    scan_carry_kernel[(M,)](
        tile_sums, tile_carries, num_tiles,
        num_warps=1  # one row per program, single warp
    )
    # Pass 3: add carries to tile outputs (except first tile)
    add_carry_kernel[(M, num_tiles)](
        y, tile_carries, N, TILE,
        num_warps=4
    )
    return y
