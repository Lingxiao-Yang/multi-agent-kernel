import torch
import triton
import triton.language as tl

BLOCK_SIZE = 1024  # Must be power of two; fits in L1/shared

@triton.jit
def block_scan_kernel(X, Y, CARRIES, M: tl.constexpr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr, NBLOCKS: tl.constexpr):
    # Each program instance handles a single block in a single row
    pid = tl.program_id(0)
    row = pid // NBLOCKS
    block = pid % NBLOCKS
    col_start = block * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = (col_start + offs) < N
    x_ptrs = X + row * N + col_start + offs
    x = tl.load(x_ptrs, mask, other=0.0)
    y = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + row * N + col_start + offs, y, mask)
    # The last value in y is the carry for this block (if mask is true)
    last_idx = tl.minimum(N - col_start - 1, BLOCK_SIZE - 1)
    is_last = offs == last_idx
    carry = tl.where(is_last, y, 0.0)
    # Reduce: only one thread per block writes
    block_carry = tl.sum(carry, axis=0)
    if tl.program_id(0) < M * NBLOCKS:
        tl.store(CARRIES + row * NBLOCKS + block, block_carry)

@triton.jit
def carry_scan_kernel(CARRIES, SCANNED_CARRIES, M: tl.constexpr, NBLOCKS: tl.constexpr):
    # Each program instance handles the carries of one row
    row = tl.program_id(0)
    offs = tl.arange(0, NBLOCKS)
    mask = offs < NBLOCKS
    carries_ptr = CARRIES + row * NBLOCKS + offs
    carries = tl.load(carries_ptr, mask, other=0.0)
    scanned = tl.cumsum(carries.to(tl.float32), 0)
    tl.store(SCANNED_CARRIES + row * NBLOCKS + offs, scanned, mask)

@triton.jit
def add_carry_kernel(Y, SCANNED_CARRIES, M: tl.constexpr, N: tl.constexpr, BLOCK_SIZE: tl.constexpr, NBLOCKS: tl.constexpr):
    # Each program instance handles a single block in a single row
    pid = tl.program_id(0)
    row = pid // NBLOCKS
    block = pid % NBLOCKS
    if block == 0:
        return  # First block has no carry to add
    col_start = block * BLOCK_SIZE
    offs = tl.arange(0, BLOCK_SIZE)
    mask = (col_start + offs) < N
    # Get the carry for this block (carry is the scan result of previous block)
    # For block i, the carry to add is SCANNED_CARRIES[row, block - 1]
    carry_ptr = SCANNED_CARRIES + row * NBLOCKS + (block - 1)
    carry = tl.load(carry_ptr)
    y_ptrs = Y + row * N + col_start + offs
    y = tl.load(y_ptrs, mask, other=0.0)
    y += carry
    tl.store(y_ptrs, y, mask)

def kernel_function(x):
    # x: [M, N]
    M, N = x.shape
    BLOCK_SIZE_CT = BLOCK_SIZE
    NBLOCKS = (N + BLOCK_SIZE_CT - 1) // BLOCK_SIZE_CT
    # Allocate outputs and temporaries
    y = torch.empty_like(x)
    carries = torch.empty((M, NBLOCKS), dtype=torch.float32, device=x.device)
    scanned_carries = torch.empty((M, NBLOCKS), dtype=torch.float32, device=x.device)
    # First pass: per-block scan and carry
    block_scan_kernel[(M * NBLOCKS,)](
        x, y, carries, M, N, BLOCK_SIZE_CT, NBLOCKS,
        num_warps=4, num_stages=2
    )
    # Second pass: scan carries per row
    carry_scan_kernel[(M,)](
        carries, scanned_carries, M, NBLOCKS,
        num_warps=1, num_stages=2
    )
    # Third pass: add carries to blocks (blocks 1..NBLOCKS-1)
    if NBLOCKS > 1:
        add_carry_kernel[(M * NBLOCKS,)](
            y, scanned_carries, M, N, BLOCK_SIZE_CT, NBLOCKS,
            num_warps=4, num_stages=2
        )
    return y
