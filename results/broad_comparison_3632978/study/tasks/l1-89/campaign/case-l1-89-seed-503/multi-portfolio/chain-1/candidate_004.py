import torch
import triton
import triton.language as tl

BLOCK = 2048  # Must be power of two <= 32768 and fit register pressure

@triton.jit
def scan_block_kernel(X, Y, CARRIES, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block_id = tl.program_id(1)
    off = row * N + block_id * BLOCK
    offs = off + tl.arange(0, BLOCK)
    # Mask for partial blocks at row end
    mask = offs < (row + 1) * N
    x = tl.load(X + offs, mask, other=0.0)
    y = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + offs, y, mask)
    # Write carry (only if there is at least one element in this block)
    last_idx = tl.minimum(BLOCK, N - block_id * BLOCK) - 1
    # Only write carry if mask[last_idx] is True
    if last_idx >= 0 and tl.program_id(2) == 0:
        carry = y[last_idx]
        num_blocks = (N + BLOCK - 1) // BLOCK
        tl.store(CARRIES + row * num_blocks + block_id, carry)

@triton.jit
def scan_carries_kernel(CARRIES, CARRY_SCANS, num_blocks: tl.constexpr):
    row = tl.program_id(0)
    offs = row * num_blocks + tl.arange(0, num_blocks)
    mask = tl.arange(0, num_blocks) < num_blocks
    x = tl.load(CARRIES + offs, mask, other=0.0)
    y = tl.cumsum(x.to(tl.float32), 0)
    tl.store(CARRY_SCANS + offs, y, mask)

@triton.jit
def add_carry_kernel(Y, CARRY_SCANS, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block_id = tl.program_id(1)
    if block_id == 0:
        return  # First block has no offset to add
    off = row * N + block_id * BLOCK
    offs = off + tl.arange(0, BLOCK)
    mask = offs < (row + 1) * N
    num_blocks = (N + BLOCK - 1) // BLOCK
    # We want the carry for the previous block (exclusive prefix sum)
    prev_carry = tl.load(CARRY_SCANS + row * num_blocks + block_id - 1)
    y = tl.load(Y + offs, mask, other=0.0)
    y = y + prev_carry
    tl.store(Y + offs, y, mask)

def kernel_function(x):
    B, N = x.shape
    BLOCKSIZE = BLOCK
    num_blocks = (N + BLOCKSIZE - 1) // BLOCKSIZE
    y = torch.empty_like(x)
    carries = torch.empty((B, num_blocks), dtype=x.dtype, device=x.device)
    carry_scan = torch.empty_like(carries)
    # Pass 1: scan blocks and write carries
    scan_block_kernel[(B, num_blocks)](
        x, y, carries, N, BLOCKSIZE,
        num_warps=4
    )
    # Pass 2: scan carries (per row)
    scan_carries_kernel[(B,)](carries, carry_scan, num_blocks, num_warps=1)
    # Pass 3: add carry offsets to all but first block
    add_carry_kernel[(B, num_blocks)](y, carry_scan, N, BLOCKSIZE, num_warps=4)
    return y
