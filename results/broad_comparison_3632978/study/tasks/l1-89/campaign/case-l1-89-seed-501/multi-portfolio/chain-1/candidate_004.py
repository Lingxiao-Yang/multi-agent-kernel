import torch
import triton
import triton.language as tl

# This version sweeps a larger block size (B=4096) and num_warps=16.
# It retains the register-only sequential per-row scan (no shared memory),
# but increases B and num_warps compared to the incumbent.

@triton.jit
def scan(X, Y, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    x = tl.load(X + row * N + col, col < N, other=0)
    # Sequential register scan for the row
    y = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + row * N + col, y, col < N)


def kernel_function(x):
    y = torch.empty_like(x)
    # Use a larger tile size and more warps than incumbent
    B = 4096  # Larger block size for better L2/DRAM throughput
    num_warps = 16
    scan[(x.shape[0],)](x, y, x.shape[1], B, num_warps=num_warps)
    return y
