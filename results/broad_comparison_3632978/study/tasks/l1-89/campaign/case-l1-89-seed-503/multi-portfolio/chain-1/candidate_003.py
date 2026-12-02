import torch
import triton
import triton.language as tl

BLOCK = 4096  # Must be power of 2 <= 32768

@triton.jit
def scan_block_kernel(X, Y, CARRIES, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block_id = tl.program_id(1)
    off = row * N + block_id * BLOCK
    offs = off + tl.arange(0, BLOCK)
    row_start = row * N
    row_end = row_start + N
    mask = offs < row_end
    x = tl.load(X + offs, mask, other=0.0)
    acc = x
    # In-register scan using explicit scalar for-loops per stride
    # Only update acc[i] for i >= stride: acc[i] += acc[i - stride]
    def scan_stride(acc, stride):
        for i in range(stride, BLOCK):
            acc[i] = acc[i] + acc[i - stride]
        return acc
    acc = scan_stride(acc, 1)
    acc = scan_stride(acc, 2)
    acc = scan_stride(acc, 4)
    acc = scan_stride(acc, 8)
    acc = scan_stride(acc, 16)
    acc = scan_stride(acc, 32)
    acc = scan_stride(acc, 64)
    acc = scan_stride(acc, 128)
    acc = scan_stride(acc, 256)
    acc = scan_stride(acc, 512)
    acc = scan_stride(acc, 1024)
    acc = scan_stride(acc, 2048)
    tl.store(Y + offs, acc, mask)
    # Carry: last valid element in this block
    num_this_block = tl.minimum(BLOCK, N - block_id * BLOCK)
    last_idx = num_this_block - 1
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
    def scan_stride(acc, stride):
        for i in range(stride, num_blocks):
            acc[i] = acc[i] + acc[i - stride]
        return acc
    acc = scan_stride(acc, 1)
    acc = scan_stride(acc, 2)
    acc = scan_stride(acc, 4)
    acc = scan_stride(acc, 8)
    acc = scan_stride(acc, 16)
    tl.store(CARRY_SCANS + offs, acc, mask)

@triton.jit
def add_carry_kernel(Y, CARRY_SCANS, N: tl.constexpr, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    block_id = tl.program_id(1)
    if block_id == 0:
        return
    off = row * N + block_id * BLOCK
    offs = off + tl.arange(0, BLOCK)
    row_start = row * N
    row_end = row_start + N
    mask = offs < row_end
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
    scan_block_kernel[grid1](x, y, carries, N, BLOCKSIZE, num_warps=1)
    grid2 = (B,)
    scan_carries_kernel[grid2](carries, carry_scan, num_blocks, num_warps=1)
    grid3 = (B, num_blocks)
    add_carry_kernel[grid3](y, carry_scan, N, BLOCKSIZE, num_warps=1)
    return y
