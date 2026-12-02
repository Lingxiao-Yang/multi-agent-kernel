import torch
import triton
import triton.language as tl

BLOCK = 1024  # Must divide 32768 and be a power of 2 for vectorized performance.

@triton.jit
def scan_chunks(X, Y, chunk_sums, N: tl.constexpr, BLOCK: tl.constexpr, num_chunks: tl.constexpr):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask, other=0.0)
    acc = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + row * N + offs, acc, mask)
    valid_count = tl.sum(mask, axis=0)
    # Vector mask for the last valid element
    is_last = offs == (valid_count - 1)
    # If valid_count == 0, no valid elements in this chunk
    chunk_sum = tl.sum(acc * is_last, axis=0)
    chunk_sum = tl.where(valid_count > 0, chunk_sum, 0.0)
    tl.store(chunk_sums + row * num_chunks + chunk, chunk_sum, chunk < num_chunks)

@triton.jit
def scan_carries(chunk_sums, scanned_carries, num_chunks: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, num_chunks)
    mask = offs < num_chunks
    x = tl.load(chunk_sums + row * num_chunks + offs, mask, other=0.0)
    y = tl.cumsum(x, 0)
    # Exclusive scan: shift right, insert zero at beginning
    carries = tl.zeros((num_chunks,), dtype=tl.float32)
    carries = carries + y
    carries = tl.cat([tl.zeros((1,), dtype=tl.float32), carries[:-1]])
    tl.store(scanned_carries + row * num_chunks + offs, carries, mask)

@triton.jit
def add_carries(Y, scanned_carries, N: tl.constexpr, BLOCK: tl.constexpr, num_chunks: tl.constexpr):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    carry = tl.load(scanned_carries + row * num_chunks + chunk, chunk < num_chunks, other=0.0)
    y = tl.load(Y + row * N + offs, mask, other=0.0)
    y = y + carry
    tl.store(Y + row * N + offs, y, mask)

def kernel_function(x: torch.Tensor):
    # x is (B, N) = (32768, 32768)
    B, N = x.shape
    device = x.device
    dtype = x.dtype
    assert dtype == torch.float32
    y = torch.empty_like(x)
    num_chunks = (N + BLOCK - 1) // BLOCK
    chunk_sums = torch.empty((B, num_chunks), device=device, dtype=torch.float32)
    scanned_carries = torch.empty((B, num_chunks), device=device, dtype=torch.float32)
    scan_chunks[(B, num_chunks)](x, y, chunk_sums, N, BLOCK, num_chunks, num_warps=8)
    scan_carries[(B,)](chunk_sums, scanned_carries, num_chunks, num_warps=2)
    add_carries[(B, num_chunks)](y, scanned_carries, N, BLOCK, num_chunks, num_warps=8)
    return y
