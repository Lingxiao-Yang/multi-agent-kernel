"""
Reduce register usage and increase occupancy by processing each row in blocks of 2048 columns per program.
Each program scans a (row, block) region, and multiple programs collaborate to cover the row.
"""
import torch
import triton
import triton.language as tl

BLOCK = 2048  # tile width, power of two, fits in register file and allows >32 blocks in flight

@triton.jit
def row_block_scan(X, Y, M: tl.constexpr, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block = tl.program_id(1)
    # Compute the start of this program's block in the row
    start = block * BLOCK
    offs = start + tl.arange(0, BLOCK)
    mask = offs < N
    # Load input for this block of the row
    x = tl.load(X + row * N + offs, mask, other=0)
    # Local prefix sum within this block
    y = tl.zeros((BLOCK,), dtype=tl.float32)
    if mask[0]:
        y[0] = x[0]
    for i in range(1, BLOCK):
        y[i] = y[i-1] + x[i] if mask[i] else y[i-1]
    # Store local scan to output
    tl.store(Y + row * N + offs, y, mask)

@triton.jit
def row_block_carry(Y, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    num_blocks = (N + BLOCK - 1) // BLOCK
    carry = 0.0
    for block in range(1, num_blocks):
        # The index range for this block
        start = block * BLOCK
        offs = start + tl.arange(0, BLOCK)
        mask = offs < N
        # Add carry to this block
        y = tl.load(Y + row * N + offs, mask, other=0)
        y = y + carry
        tl.store(Y + row * N + offs, y, mask)
        # Update carry for next block (last element of this block)
        last_idx = start + BLOCK - 1
        if last_idx < N:
            carry = y[BLOCK - 1]
        else:
            # Find the last valid index in this (possibly partial) block
            valid = (offs < N)
            last_valid = 0.0
            for i in range(BLOCK):
                if valid[i]:
                    last_valid = y[i]
            carry = last_valid


def kernel_function(x):
    M, N = x.shape
    y = torch.empty_like(x)
    num_blocks = (N + BLOCK - 1) // BLOCK
    # Pass 1: blockwise scan per row
    row_block_scan[(M, num_blocks)](x, y, M, N, BLOCK, num_warps=4)
    # Pass 2: serial carry propagation per row
    row_block_carry[(M,)](y, N, BLOCK, num_warps=1)
    return y
