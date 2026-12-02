"""Triton spatial-tiled depthwise 3x3 valid convolution (1x4 horizontal tile per program)."""
import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_tile1x4(X, W, Y,
                     C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
                     OH: tl.constexpr, OW: tl.constexpr,
                     TOTAL: tl.constexpr, B: tl.constexpr):
    # Each program computes a 1x4 horizontal output tile
    pid = tl.program_id(0)
    base = pid * B * 4  # 4 outputs per thread
    # For vectorization, assign B threads per block
    idx = base + tl.arange(0, B * 4)
    # Map idx to (plane, row, col) in output tensor
    ow = OW
    oh = OH
    # idx shape: (B*4,) -> (B, 4)
    idx_tile = idx.reshape((B, 4))
    # For each thread (b), compute base output: (plane, row, col_base)
    i = tl.arange(0, B)
    # For tile offset
    t = tl.arange(0, 4)
    # Compute output coordinates
    tmp = base + i[:, None] * 4 + t[None, :]
    col = (tmp % ow)
    row = ((tmp // ow) % oh)
    plane = tmp // (oh * ow)
    channel = plane % C
    # Compute input base pointer for this tile
    # Each output Y[..., row, col] = sum_{r,c} X[..., row+r, col+c] * W[..., r, c]
    # Need to load input patch: [row:row+3, col:col+6) (since 4 outputs, +2 overlap on right)
    acc = tl.zeros((B, 4), dtype=tl.float32)
    for kr in range(3):
        for kc in range(3):
            # For each output in tile, input pos is (row + kr, col + kc)
            in_row = row + kr
            in_col = col + kc
            # Input: X + plane * H * WIDTH + (in_row) * WIDTH + in_col
            in_offset = (
                plane * H * WIDTH + in_row * WIDTH + in_col
            )
            # Mask: only load if output is in range (idx < TOTAL), and input in bounds
            oob = (tmp >= TOTAL) | (in_row >= H) | (in_col >= WIDTH)
            vin = tl.load(X + in_offset, mask=~oob, other=0.0)
            # Weight is per channel, shape [C, 3, 3] flattened
            w_offset = channel * 9 + kr * 3 + kc
            wv = tl.load(W + w_offset, mask=~oob, other=0.0)
            acc += vin * wv
    # Store outputs
    oob_out = (tmp >= TOTAL)
    tl.store(Y + tmp, acc, mask=~oob_out)

def kernel_function(x, weight):
    n, c, h, w = x.shape
    # Output shape: (n, c, h-2, w-2)
    oh, ow = h - 2, w - 2
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    total = n * c * oh * ow
    BLOCK = 64  # B (number of threads per block); must be power of 2
    TILE = 4    # 1x4 tile
    num_programs = (total + BLOCK * TILE - 1) // (BLOCK * TILE)
    depthwise_tile1x4[(num_programs,)](
        x, weight, y, c, h, w, oh, ow, total, BLOCK
    )
    return y
