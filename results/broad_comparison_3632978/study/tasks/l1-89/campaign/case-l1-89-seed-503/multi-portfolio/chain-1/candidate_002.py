import torch
import triton
import triton.language as tl

BLOCK = 4096  # Must be power of 2 <= 32768
# Explicitly unroll in-register scan steps for BLOCK=4096

@triton.jit
def scan_block_kernel(X, Y, CARRIES, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block_id = tl.program_id(1)
    off = row * N + block_id * BLOCK
    offs = off + tl.arange(0, BLOCK)
    mask = offs < (row + 1) * N
    x = tl.load(X + offs, mask, other=0.0)
    acc = x
    # Unroll each stride explicitly (BLOCK=4096)
    stride = 1
    tmp = tl.zeros((BLOCK,), dtype=tl.float32)
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    stride = 2
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    stride = 4
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    stride = 8
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    stride = 16
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    stride = 32
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    stride = 64
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    stride = 128
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    stride = 256
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    stride = 512
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    stride = 1024
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    stride = 2048
    tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
    acc = acc + tmp
    tl.store(Y + offs, acc, mask)
    # Write carry: last valid element in the block (for partial blocks, use mask)
    num_this_block = tl.minimum(BLOCK, N - block_id * BLOCK)
    last_idx = num_this_block - 1
    # Only thread 0 writes carry (avoids race)
    if tl.program_id(2) == 0:
        carry = acc[last_idx]
        tl.store(
            CARRIES + row * ((N + BLOCK - 1) // BLOCK) + block_id,
            carry
        )

@triton.jit
def scan_carries_kernel(CARRIES, CARRY_SCANS, num_blocks: tl.constexpr):
    row = tl.program_id(0)
    offs = row * num_blocks + tl.arange(0, num_blocks)
    mask = tl.arange(0, num_blocks) < num_blocks
    x = tl.load(CARRIES + offs, mask, other=0.0)
    acc = x
    # Unroll scan strides for up to 32 blocks (for 32768 cols and BLOCK=4096)
    stride = 1
    tmp = tl.where(tl.arange(0, num_blocks) >= stride, acc[tl.arange(0, num_blocks) - stride], 0.0)
    acc = acc + tmp
    stride = 2
    tmp = tl.where(tl.arange(0, num_blocks) >= stride, acc[tl.arange(0, num_blocks) - stride], 0.0)
    acc = acc + tmp
    stride = 4
    tmp = tl.where(tl.arange(0, num_blocks) >= stride, acc[tl.arange(0, num_blocks) - stride], 0.0)
    acc = acc + tmp
    stride = 8
    tmp = tl.where(tl.arange(0, num_blocks) >= stride, acc[tl.arange(0, num_blocks) - stride], 0.0)
    acc = acc + tmp
    stride = 16
    tmp = tl.where(tl.arange(0, num_blocks) >= stride, acc[tl.arange(0, num_blocks) - stride], 0.0)
    acc = acc + tmp
    tl.store(CARRY_SCANS + offs, acc, mask)

@triton.jit
def add_carry_kernel(Y, CARRY_SCANS, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block_id = tl.program_id(1)
    if block_id == 0:
        return  # First block: nothing to add
    off = row * N + block_id * BLOCK
    offs = off + tl.arange(0, BLOCK)
    mask = offs < (row + 1) * N
    num_blocks = (N + BLOCK - 1) // BLOCK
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
    grid1 = (B, num_blocks)
    scan_block_kernel[grid1](x, y, carries, N, BLOCKSIZE, num_warps=8)
    grid2 = (B,)
    scan_carries_kernel[grid2](carries, carry_scan, num_blocks, num_warps=1)
    grid3 = (B, num_blocks)
    add_carry_kernel[grid3](y, carry_scan, N, BLOCKSIZE, num_warps=8)
    return y
