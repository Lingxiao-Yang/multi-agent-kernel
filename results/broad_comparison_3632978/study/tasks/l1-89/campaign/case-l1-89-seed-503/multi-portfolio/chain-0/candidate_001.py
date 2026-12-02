"""
Hierarchical block scan (two-pass):
- Pass 1: Each row is divided into blocks. Each block computes a local scan and writes last element (block sum) to a carry array.
- Pass 2: Each block's results are updated by adding the exclusive prefix sum of block carries.
This may reduce global memory traffic for large rows by increasing L2/spatial reuse.
"""
import torch
import triton
import triton.language as tl

BLOCK = 1024  # fits in L1/shared memory, power of two

@triton.jit
def block_scan_pass1(X, Y, carry, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block_idx = tl.program_id(1)
    offs = block_idx * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask, other=0)
    # local scan
    y = tl.cumsum(x.to(tl.float32), 0)
    # Store partial scan
    tl.store(Y + row * N + offs, y, mask)
    # Write block sum (last valid element) to carry
    last_idx = tl.max(tl.arange(0, BLOCK)[mask])  # index of last valid element
    last_val = y[last_idx]
    tl.store(carry + row * ((N + BLOCK - 1) // BLOCK) + block_idx, last_val)

@triton.jit
def carry_scan_and_add(Y, carry, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    nblocks = (N + BLOCK - 1) // BLOCK
    # Compute exclusive scan of carries for this row
    # Each thread processes one block
    block_idx = tl.arange(0, nblocks)
    # Load all carries for this row
    c = tl.load(carry + row * nblocks + block_idx, block_idx < nblocks, other=0)
    # Compute exclusive scan (shift right, zero fill left)
    c_excl = tl.zeros((nblocks,), dtype=tl.float32)
    acc = 0.0
    for i in range(nblocks):
        c_excl[i] = acc
        acc += c[i]
    # For each block, add c_excl[block_idx] to all elements in that block
    for b in range(nblocks):
        offs = b * BLOCK + tl.arange(0, BLOCK)
        mask = offs < N
        idx = row * N + offs
        y = tl.load(Y + idx, mask, other=0)
        y += c_excl[b]
        tl.store(Y + idx, y, mask)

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
