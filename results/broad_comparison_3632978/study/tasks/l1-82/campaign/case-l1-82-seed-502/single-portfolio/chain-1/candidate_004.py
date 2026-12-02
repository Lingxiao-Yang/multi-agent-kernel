"""
Spatial tiling: each thread computes two horizontally adjacent outputs (1x2 tile) for 3x3 valid depthwise conv, BLOCK=256. Each thread loads a 3x4 input patch, with masking for edges.
"""
import torch
import triton
import triton.language as tl

@triton.jit
def depthwise_1x2(
    X, W, Y,
    C: tl.constexpr, H: tl.constexpr, WIDTH: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, TOTAL: tl.constexpr, BLOCK: tl.constexpr
):
    # Each program computes a 1x2 horizontal output tile
    # Program index covers blocks of BLOCK*2 outputs (since each thread does 2 outputs)
    pid = tl.program_id(0)
    i = pid * BLOCK * 2 + tl.arange(0, BLOCK) * 2  # leftmost output index for each thread

    # Compute plane, channel, row, col for left output (right output is col+1)
    ow = OW
    oh = OH
    # Output index (flattened): plane * (oh*ow) + row*ow + col
    plane = i // (oh * ow)
    rem = i % (oh * ow)
    row = rem // ow
    col = rem % ow
    channel = plane % C

    # Calculate corresponding input base pointer
    # Input: [plane, h, w], output starts at input[row, col]
    # For each thread, compute two outputs at (row, col) and (row, col+1)
    # Need to load a 3x4 patch: rows (row:row+2), cols (col:col+3)
    acc0 = tl.full((BLOCK,), 0.0, tl.float32)
    acc1 = tl.full((BLOCK,), 0.0, tl.float32)
    for kr in range(3):
        for kc in range(3):
            # For output0 (at col), input col offset is kc
            off0 = (row + kr) * WIDTH + (col + kc)
            # For output1 (at col+1), input col offset is kc+1
            off1 = (row + kr) * WIDTH + (col + kc + 1)
            # Both outputs use the same row indices, and their input windows overlap by 2 columns.
            # For optimal global memory accesses, load both needed input values
            base_ptr = plane * H * WIDTH
            # Load input for output0
            in0_ptr = X + base_ptr + off0
            in0 = tl.load(in0_ptr, (i < TOTAL) & (col < ow))
            # Load input for output1
            in1_ptr = X + base_ptr + off1
            # Output1 is only valid if col+1 < ow
            mask1 = (i+1 < TOTAL) & (col+1 < ow)
            in1 = tl.load(in1_ptr, mask1)
            # Load weights for this channel, [kr, kc] and [kr, kc] (reuse for both outputs)
            widx = channel * 9 + kr * 3 + kc
            weight = tl.load(W + widx, (i < TOTAL))
            weight1 = tl.load(W + channel * 9 + kr * 3 + kc, mask1)  # safe to use the same mask
            acc0 += in0 * weight
            acc1 += in1 * weight1
    # Store output0
    out0_ptr = Y + i
    tl.store(out0_ptr, acc0, (i < TOTAL) & (col < ow))
    # Store output1 (i+1)
    out1_ptr = Y + i + 1
    tl.store(out1_ptr, acc1, (i+1 < TOTAL) & (col+1 < ow))

def kernel_function(x, weight):
    n, c, h, w = x.shape
    oh = h - 2
    ow = w - 2
    BLOCK = 256  # Each program computes BLOCK*2 outputs (BLOCK threads, 2 outputs per thread)
    total = n * c * oh * ow
    grid = (triton.cdiv(total, BLOCK * 2),)
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    depthwise_1x2[grid](x, weight, y, c, h, w, oh, ow, total, BLOCK)
    return y
