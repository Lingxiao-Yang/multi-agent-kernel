"""Row-parallel FP32 scan, empirical: num_warps=16, num_stages=2 (all else as incumbent)."""
import torch
import triton
import triton.language as tl

@triton.jit
def scan(X, Y, N: tl.constexpr, B: tl.constexpr):
    row = tl.program_id(0)
    col = tl.arange(0, B)
    x = tl.load(X + row * N + col, col < N, other=0)
    y = tl.cumsum(x.to(tl.float32), 0)
    tl.store(Y + row * N + col, y, col < N)

def kernel_function(x):
    y = torch.empty_like(x)
    scan[(x.shape[0],)](
        x, y, x.shape[1], triton.next_power_of_2(x.shape[1]), num_warps=16, num_stages=2
    )
    return y
