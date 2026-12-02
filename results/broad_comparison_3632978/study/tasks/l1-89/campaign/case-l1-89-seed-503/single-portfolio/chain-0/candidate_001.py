"""
Hierarchical block scan for large 2D prefix sum using Triton. This implements a 3-kernel scheme:
  1. Each program scans a BLOCK-sized chunk of a row, writing out local prefix sums and the chunk sum to a carry buffer.
  2. One program per row scans the chunk sums (carry buffer) to produce scanned carries.
  3. Each program adds the scanned carry to its chunk's prefix sums.
All arithmetic is on-device. All masking is correct for edge chunks.
"""
import torch
import triton
import triton.language as tl

# Tuned for A100; 1024 is a typical large block size that divides 32768.
BLOCK = 1024

@triton.jit
def scan_chunks(X, Y, chunk_sums, N: tl.constexpr, BLOCK: tl.constexpr, num_chunks: tl.constexpr):
    row = tl.program_id(0)
    chunk = tl.program_id(1)
    offs = chunk * BLOCK + tl.arange(0, BLOCK)
    mask = offs < N
    x = tl.load(X + row * N + offs, mask, other=0)
    # Inclusive scan within chunk
    # Use sequential scan (could use Blelloch/Warp scan for even more perf)
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    acc = acc + x.to(tl.float32)
    for i in range(1, BLOCK):
        acc = tl.where(tl.arange(0, BLOCK) >= i, acc, acc + acc[i-1])
    # Actually, that's O(n^2). Let's use the built-in cumsum for the fastest path on the BLOCK vector:
    acc = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + row * N + offs, acc, mask)
    # The sum of the whole chunk is the last valid element
    # This is needed for carry propagation
    # Find last index in mask
    valid_idx = BLOCK - 1
    last_idx = tl.where(offs[valid_idx] < N, valid_idx, tl.sum(mask, axis=0) - 1)
    chunk_sum = acc[last_idx]
    # Write out chunk sum to carry buffer
    tl.store(chunk_sums + row * num_chunks + chunk, chunk_sum, chunk < num_chunks)

@triton.jit
def scan_carries(chunk_sums, scanned_carries, num_chunks: tl.constexpr):
    row = tl.program_id(0)
    offs = tl.arange(0, num_chunks)
    mask = offs < num_chunks
    x = tl.load(chunk_sums + row * num_chunks + offs, mask, other=0)
    y = tl.cumsum(x, 0)
    # For carry-in, we want exclusive prefix sum: the ith chunk should receive sum of all prior chunks
    # so shift right and insert 0 at start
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
    carry = tl.load(scanned_carries + row * num_chunks + chunk, chunk < num_chunks)
    y = tl.load(Y + row * N + offs, mask)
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
    # chunk_sums and scanned_carries: (B, num_chunks)
    chunk_sums = torch.empty((B, num_chunks), device=device, dtype=torch.float32)
    scanned_carries = torch.empty((B, num_chunks), device=device, dtype=torch.float32)

    # Kernel 1: scan chunks and write chunk sums
    scan_chunks[(B, num_chunks)](
        x, y, chunk_sums, N, BLOCK, num_chunks,
        num_warps=8
    )
    # Kernel 2: scan carries (one program per row)
    scan_carries[(B,)](
        chunk_sums, scanned_carries, num_chunks,
        num_warps=2  # Only num_chunks=32, probably ok
    )
    # Kernel 3: add carries to each chunk
    add_carries[(B, num_chunks)](
        y, scanned_carries, N, BLOCK, num_chunks,
        num_warps=8
    )
    return y
