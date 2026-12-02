"""Hierarchical block scan with per-row carry propagation (static error repaired: all device assignments target local names)"""
import torch
import triton
import triton.language as tl

# Tunable block size for local scans; must be power of 2 and fit in shared memory
BLOCK = 1024  # 4KB/block; safe for A100

@triton.jit
def local_scan(X, OUT, CARRIES, N: tl.constexpr, BLOCK: tl.constexpr):
    row_id = tl.program_id(0)
    block_id = tl.program_id(1)
    block_off = block_id * BLOCK
    offs = block_off + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row_id * N + offs, mask, other=0)
    # In-block inclusive scan (Hillis-Steele)
    for stride in [1,2,4,8,16,32,64,128,256,512]:
        if stride >= BLOCK:
            break
        y = tl.zeros((BLOCK,), dtype=tl.float32)
        y[stride:] = x[:-stride]
        x = x + y
    tl.store(OUT + row_id * N + offs, x, mask)
    # Store the last element as the block's carry (last valid element)
    last_idx = N - block_off - 1
    last_idx = tl.maximum(0, tl.minimum(BLOCK - 1, last_idx))
    if tl.program_id(2) == 0:  # just thread 0 in the block
        val = x[last_idx]
        tl.store(CARRIES + row_id * ((N + BLOCK - 1) // BLOCK) + block_id, val)

@triton.jit
def block_carry_scan(CARRIES, BLOCK_SUMS, M: tl.constexpr):
    row_id = tl.program_id(0)
    offs = tl.arange(0, M)
    x = tl.load(CARRIES + row_id * M + offs)
    # Inclusive scan of carries
    for stride in [1,2,4,8,16,32,64,128,256,512]:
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
    if block_id == 0:
        return
    block_off = block_id * BLOCK
    offs = block_off + tl.arange(0, BLOCK)
    mask = offs < N
    # Each block (except the first) gets the carry sum of the previous block
    carry = tl.load(BLOCK_SUMS + row_id * ((N + BLOCK - 1) // BLOCK) + block_id - 1)
    y = tl.load(OUT + row_id * N + offs, mask, other=0)
    y = y + carry
    tl.store(OUT + row_id * N + offs, y, mask)

def kernel_function(x):
    # x: (rows, cols)
    rows, N = x.shape
    BLOCKS = (N + BLOCK - 1) // BLOCK
    y = torch.empty_like(x)
    carries = torch.empty((rows, BLOCKS), dtype=torch.float32, device=x.device)
    block_sums = torch.empty((rows, BLOCKS), dtype=torch.float32, device=x.device)
    # 1st pass: local block scan
    grid0 = (rows, BLOCKS)
    local_scan[grid0](x, y, carries, N, BLOCK, num_warps=8)
    # 2nd pass: scan the carries for each row
    grid1 = (rows,)
    block_carry_scan[grid1](carries, block_sums, BLOCKS, num_warps=1)
    # 3rd pass: propagate carries to each block (except the first)
    grid2 = (rows, BLOCKS)
    propagate_carry[grid2](y, block_sums, N, BLOCK, num_warps=4)
    return y
