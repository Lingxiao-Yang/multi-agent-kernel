"""Row-wise scan with shared-memory tiling and carry propagation per row."""
import torch
import triton
import triton.language as tl

# Tile size chosen to fit into shared memory and match L2 access patterns
TILE = 1024  # 4KB per row per tile (float32), safe for large SMs on A100

@triton.jit
def rowwise_scan_tiled(X, Y, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0)
    num_tiles = (N + TILE - 1) // TILE
    carry = tl.zeros((), dtype=tl.float32)
    for t in range(0, num_tiles):
        col_off = t * TILE
        offs = col_off + tl.arange(0, TILE)
        mask = offs < N
        x = tl.load(X + row * N + offs, mask, other=0)
        # Perform scan within tile
        y = tl.cumsum(x.to(tl.float32), 0)
        y = y + carry
        tl.store(Y + row * N + offs, y, mask)
        # Update carry for next tile
        if mask.any():
            carry = y[mask].to(tl.float32)[mask.sum() - 1]


def kernel_function(x):
    y = torch.empty_like(x)
    rowwise_scan_tiled[(x.shape[0],)](
        x, y, x.shape[1], TILE,
        num_warps=4  # Fewer warps: lower register pressure, more CTAs in flight
    )
    return y
