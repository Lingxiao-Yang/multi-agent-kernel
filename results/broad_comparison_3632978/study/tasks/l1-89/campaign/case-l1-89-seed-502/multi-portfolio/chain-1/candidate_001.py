"""Hierarchical block scan with carry propagation per row for large prefix sums."""
import torch
import triton
import triton.language as tl

# Tunable block size for local scans; must be power of 2 and not exceed hardware limits
BLOCK = 1024  # 1024 floats/block = 4KB shared per block; fits A100 shared mem comfortably

@triton.jit
def local_scan(X, OUT, CARRIES, N: tl.constexpr, BLOCK: tl.constexpr):
    row_id = tl.program_id(0)
    block_id = tl.program_id(1)
    block_off = block_id * BLOCK
    offs = block_off + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row_id * N + offs, mask, other=0)
    # In-block parallel scan
    for stride in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
        if stride >= BLOCK:
            break
        y = tl.zeros((BLOCK,), dtype=tl.float32)
        y[stride:] = x[:-stride]
        x = x + y
    tl.store(OUT + row_id * N + offs, x, mask)
    # Store last element as local carry (block sum)
    last_idx = tl.minimum(N - 1, block_off + BLOCK - 1)
    if tl.arange(0, 1)[0] == 0:  # Only thread 0 writes carry
        tl.store(CARRIES + row_id * ((N + BLOCK - 1) // BLOCK) + block_id, x[tl.minimum(BLOCK - 1, N - block_off - 1)])

@triton.jit
def block_carry_scan(CARRIES, BLOCK_SUMS, M: tl.constexpr):
    row_id = tl.program_id(0)
    # M = number of blocks per row
    offs = tl.arange(0, M)
    x = tl.load(CARRIES + row_id * M + offs)
    # Inclusive scan across blocks
    for stride in [1, 2, 4, 8, 16, 32, 64, 128, 256, 512]:
        if stride >= M:
            break
        y = tl.zeros((M,), dtype=tl.float32)
        y[stride:] = x[:-stride]
        x = x + y
    tl.store(BLOCK_SUMS + row_id * M + offs, x)

@triton.jit
def propagate_carry(OUT, BLOCK_SUMS, N: tl.constexpr, BLOCK: tl.constexpr):
    row_id = tl.program_id(0)
    block_id = tl.program_id(1)
    block_off = block_id * BLOCK
    offs = block_off + tl.arange(0, BLOCK)
    mask = offs < N
    # Each thread in a block
    if block_id == 0:
        return  # No carry for first block
    # Carry to add: last prefix sum of previous block
    carry = tl.load(BLOCK_SUMS + row_id * ((N + BLOCK - 1) // BLOCK) + block_id - 1)
    y = tl.load(OUT + row_id * N + offs, mask, other=0)
    y += carry
    tl.store(OUT + row_id * N + offs, y, mask)

def kernel_function(x):
    # x: (rows, cols) = (32768, 32768)
    rows, N = x.shape
    BLOCKS = (N + BLOCK - 1) // BLOCK
    # Output and temp buffers
    y = torch.empty_like(x)
    carries = torch.empty((rows, BLOCKS), dtype=torch.float32, device=x.device)
    block_sums = torch.empty((rows, BLOCKS), dtype=torch.float32, device=x.device)
    # 1st pass: local scan + local carries
    grid0 = (rows, BLOCKS)
    local_scan[grid0](x, y, carries, N, BLOCK, num_warps=8)
    # 2nd pass: scan the carries
    grid1 = (rows,)
    block_carry_scan[grid1](carries, block_sums, BLOCKS)
    # 3rd pass: propagate
    grid2 = (rows, BLOCKS)
    propagate_carry[grid2](y, block_sums, N, BLOCK)
    return y
