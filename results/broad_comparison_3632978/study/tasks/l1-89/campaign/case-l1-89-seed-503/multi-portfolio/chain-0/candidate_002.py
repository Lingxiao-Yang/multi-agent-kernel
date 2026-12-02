"""
Hierarchical block scan (two-pass):
- Pass 1: Each row is divided into blocks. Each block computes a local scan and writes last element (block sum) to a carry array.
- Pass 2: Each block's results are updated by adding the exclusive prefix sum of block carries.
This version vectorizes the exclusive scan of carries in pass 2 using the Hillis-Steele algorithm (SIMT idiom for Triton).
"""
import torch
import triton
import triton.language as tl

BLOCK = 1024  # power of two, fits in L1/shared memory

@triton.jit
def block_scan_pass1(X, Y, carry, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block_idx = tl.program_id(1)
    offs = block_idx * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask, other=0)
    y = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + row * N + offs, y, mask)
    # Write block sum (last valid element) to carry
    last_idx = tl.max(tl.arange(0, BLOCK)[mask])
    last_val = y[last_idx]
    tl.store(carry + row * ((N + BLOCK - 1) // BLOCK) + block_idx, last_val)

@triton.jit
def carry_scan_and_add(Y, carry, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    nblocks = (N + BLOCK - 1) // BLOCK
    block_idx = tl.arange(0, nblocks)
    mask = block_idx < nblocks
    c = tl.load(carry + row * nblocks + block_idx, mask, other=0)
    # Vectorized exclusive scan of carry using Hillis-Steele (SIMT idiom)
    c_excl = c.to(tl.float32)
    # Make exclusive: shift right, insert zero at left
    c_excl = tl.cat([tl.zeros((1,), dtype=tl.float32), c_excl[:-1]])
    # Hillis-Steele up to log2(nblocks)
    num_iters = 0
    temp = nblocks
    while temp > 1:
        num_iters += 1
        temp = temp // 2
    for i in range(num_iters):
        offset = 1 << i
        shifted = tl.zeros_like(c_excl)
        if offset < nblocks:
            shifted = tl.where(block_idx >= offset, c_excl[block_idx - offset], 0.0)
        c_excl += shifted
    # For each block, add c_excl[block_idx] to all elements in that block
    for b in range(nblocks):
        offs = b * BLOCK + tl.arange(0, BLOCK)
        msk = offs < N
        idx = row * N + offs
        y = tl.load(Y + idx, msk, other=0)
        y += c_excl[b]
        tl.store(Y + idx, y, msk)

def kernel_function(x):
    B, N = x.shape
    nblocks = (N + BLOCK - 1) // BLOCK
    y = torch.empty_like(x)
    carry = torch.empty((B, nblocks), device=x.device, dtype=torch.float32)
    # Pass 1: Local scans and carry-out for each block
    grid1 = (B, nblocks)
    block_scan_pass1[grid1](x, y, carry, N, BLOCK, num_warps=4)
    # Pass 2: Carry scan and add to all blocks
    carry_scan_and_add[(B,)](y, carry, N, BLOCK, num_warps=2)
    return y
