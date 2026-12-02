"""
Triton kernel implementing tile-local partial sums of sigmoid(GEMM+bias), then merging tile partials to final output.
Avoids full (batch, hidden) temporary, using (batch, n_tiles) buffer and a second reduction kernel.
"""
import torch
import triton
import triton.language as tl


@triton.jit
def gemm_sigmoid_tilesum(
    X, W, Bias, PARTIALS,
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
    BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr, TILES: tl.constexpr
):
    # Each program: (row, tile_id)
    row = tl.program_id(0)
    tile_id = tl.program_id(1)
    col_start = tile_id * BN
    cols = col_start + tl.arange(0, BN)
    # Accumulate over K for this col tile
    acc = tl.full((BN,), 0, tl.float32)
    for k0 in range(0, K, BK):
        kk = k0 + tl.arange(0, BK)
        x = tl.load(X + row * K + kk, kk < K, other=0)
        w = tl.load(W + cols[None, :] * K + kk[:, None], (cols[None, :] < N) & (kk[:, None] < K), other=0)
        # GEMM: x (BK,), w (BK, BN) --> (BN,)
        acc += tl.sum(x[:, None] * w, axis=0)
    # Bias for this col tile
    bias = tl.load(Bias + cols, cols < N, other=0)
    acc = acc + bias
    # Sigmoid
    sigmoid = 1 / (1 + tl.exp(-acc))
    # Mask out-of-bounds columns
    sigmoid = tl.where(cols < N, sigmoid, 0.0)
    # Partial sum over this tile's columns
    tile_sum = tl.sum(sigmoid, axis=0)
    # Write to PARTIALS: shape (M, TILES)
    if row < M:
        tl.store(PARTIALS + row * TILES + tile_id, tile_sum)


@triton.jit
def merge_tiles(PARTIALS, Y, TILES: tl.constexpr):
    row = tl.program_id(0)
    # sum over tiles
    tile_idx = tl.arange(0, TILES)
    vals = tl.load(PARTIALS + row * TILES + tile_idx, tile_idx < TILES, other=0)
    tot = tl.sum(vals, axis=0)
    tl.store(Y + row, tot)


def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Tile/block sizes
    BM = 1  # one row per program (128 rows, so 128 programs)
    BN = 128  # tile width: 128 columns per tile
    BK = 32
    TILES = (n + BN - 1) // BN
    # Allocate partials: (m, TILES)
    partials = torch.empty((m, TILES), dtype=torch.float32, device=x.device)
    y = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    grid = (m, TILES)
    gemm_sigmoid_tilesum[grid](
        x, weight, bias, partials, m, n, k, BM, BN, BK, TILES,
        num_warps=4
    )
    merge_tiles[(m,)](partials, y, TILES, num_warps=4)
    return y
