"""
Tiled hierarchical scan per row (two-pass, reduce register pressure at cost of extra memory traffic).
Each row is split into tiles of TILE_SIZE. First pass: local cumsum in each tile, write partials and tile sums.
Second pass: exclusive prefix sum of tile sums, add carry-in to each tile's output.
Numerical work is all device-side, masking at boundaries.
"""
import torch
import triton
import triton.language as tl

TILE_SIZE = 1024  # 1024*4B = 4KB per row tile; reduces register usage vs full row

@triton.jit
def scan_tile_pass1(X, Y, TILES, N: tl.constexpr, TILE_SIZE: tl.constexpr, tile_sums):
    row = tl.program_id(0)
    tile_id = tl.program_id(1)
    off = row * N + tile_id * TILE_SIZE
    mask = tl.arange(0, TILE_SIZE) < (N - tile_id * TILE_SIZE)
    x = tl.load(X + off + tl.arange(0, TILE_SIZE), mask, other=0)
    y = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + off + tl.arange(0, TILE_SIZE), y, mask)
    # Store this tile's total sum for second pass
    tile_sum = y[TILE_SIZE - 1] if (tile_id * TILE_SIZE + TILE_SIZE <= N) else y[N - tile_id * TILE_SIZE - 1]
    if tl.program_id(1) == 0:
        # tile sum for first tile is just y[last of first tile]
        tl.store(tile_sums + row * TILES + tile_id, tile_sum)
    else:
        tl.store(tile_sums + row * TILES + tile_id, tile_sum)

@triton.jit
def scan_tile_sums(tile_sums, tile_prefix, TILES: tl.constexpr):
    row = tl.program_id(0)
    # Each row: exclusive scan of tile_sums
    acc = tl.zeros((TILES,), dtype=tl.float32)
    for i in range(TILES):
        acc[i] = tl.load(tile_sums + row * TILES + i)
    # Exclusive cumsum
    out = tl.zeros((TILES,), dtype=tl.float32)
    s = 0.0
    for i in range(TILES):
        out[i] = s
        s = s + acc[i]
    for i in range(TILES):
        tl.store(tile_prefix + row * TILES + i, out[i])

@triton.jit
def scan_tile_pass2(Y, tile_prefix, N: tl.constexpr, TILE_SIZE: tl.constexpr, TILES: tl.constexpr):
    row = tl.program_id(0)
    tile_id = tl.program_id(1)
    off = row * N + tile_id * TILE_SIZE
    mask = tl.arange(0, TILE_SIZE) < (N - tile_id * TILE_SIZE)
    prefix = tl.load(tile_prefix + row * TILES + tile_id)
    y = tl.load(Y + off + tl.arange(0, TILE_SIZE), mask, other=0)
    y = y + prefix
    tl.store(Y + off + tl.arange(0, TILE_SIZE), y, mask)

def kernel_function(x):
    M, N = x.shape
    TILE = TILE_SIZE
    TILES = (N + TILE - 1) // TILE
    y = torch.empty_like(x)
    tile_sums = torch.empty((M, TILES), dtype=torch.float32, device=x.device)
    tile_prefix = torch.empty((M, TILES), dtype=torch.float32, device=x.device)
    # First pass: scan tiles and save tile sums
    scan_tile_pass1[(M, TILES)](x, y, TILES, N, TILE, tile_sums, num_warps=4)
    # Second pass: scan tile_sums per row
    scan_tile_sums[(M,)](tile_sums, tile_prefix, TILES, num_warps=1)
    # Third pass: add exclusive tile prefix to each tile
    scan_tile_pass2[(M, TILES)](y, tile_prefix, N, TILE, TILES, num_warps=4)
    return y
