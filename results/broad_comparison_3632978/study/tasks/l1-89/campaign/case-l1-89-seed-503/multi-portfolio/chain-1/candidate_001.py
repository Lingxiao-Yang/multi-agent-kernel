import torch
import triton
import triton.language as tl

BLOCK = 4096  # Tune for occupancy and shared mem, must be power of 2 and <= 32768

@triton.jit
def scan_block_kernel(X, Y, CARRIES, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block_id = tl.program_id(1)
    off = row * N + block_id * BLOCK
    offs = off + tl.arange(0, BLOCK)
    mask = offs < (row + 1) * N
    x = tl.load(X + offs, mask, other=0.0)
    # Inclusive scan in-register for this block
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    acc = acc + x
    for stride in [1,2,4,8,16,32,64,128,256,512,1024,2048]:
        tmp = tl.zeros((BLOCK,), dtype=tl.float32)
        tmp = tl.where(tl.arange(0, BLOCK) >= stride, acc[tl.arange(0, BLOCK) - stride], 0.0)
        acc = acc + tmp
    tl.store(Y + offs, acc, mask)
    # Write carry (last value in the block, or last valid value if block is partial)
    last_idx = N - block_id*BLOCK - 1 if (block_id+1)*BLOCK > N else BLOCK-1
    carry = acc[last_idx]
    if (tl.arange(0,1)[0] == 0):
        # Only one thread per block writes carry
        tl.store(CARRIES + row * ((N + BLOCK - 1)//BLOCK) + block_id, carry)

@triton.jit
def scan_carries_kernel(CARRIES, CARRY_SCANS, num_blocks: tl.constexpr):
    row = tl.program_id(0)
    offs = row * num_blocks + tl.arange(0, num_blocks)
    mask = tl.arange(0, num_blocks) < num_blocks
    x = tl.load(CARRIES + offs, mask, other=0.0)
    acc = tl.zeros((num_blocks,), dtype=tl.float32)
    acc = acc + x
    for stride in [1,2,4,8,16,32,64,128,256,512,1024,2048]:
        tmp = tl.zeros((num_blocks,), dtype=tl.float32)
        tmp = tl.where(tl.arange(0, num_blocks) >= stride, acc[tl.arange(0, num_blocks) - stride], 0.0)
        acc = acc + tmp
    tl.store(CARRY_SCANS + offs, acc, mask)

@triton.jit
def add_carry_kernel(Y, CARRY_SCANS, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block_id = tl.program_id(1)
    if block_id == 0:
        return  # First block, nothing to add
    off = row * N + block_id * BLOCK
    offs = off + tl.arange(0, BLOCK)
    mask = offs < (row+1)*N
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
    # 1. Blockwise scan & carries
    grid1 = (B, num_blocks)
    scan_block_kernel[grid1](x, y, carries, N, BLOCKSIZE, num_warps=8)
    # 2. Scan carries within each row
    grid2 = (B,)
    scan_carries_kernel[grid2](carries, carry_scan, num_blocks, num_warps=1)
    # 3. Add scanned carries to each block except the first
    grid3 = (B, num_blocks)
    add_carry_kernel[grid3](y, carry_scan, N, BLOCKSIZE, num_warps=8)
    return y
