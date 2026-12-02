"""
Triton 3x3 valid depthwise convolution with per-thread redundant input patch loads (spatial tiling, register-local), no shared memory, fully masked.
Each program instance (block) computes a TILE_H x TILE_W output tile for a single (n, c) plane, loading only its patch from global memory.
"""
import torch
import triton
import triton.language as tl

TILE_H = 8
TILE_W = 8
KERNEL = 3

@triton.jit
def depthwise_tiled_patch(
    X, W, Y,
    C: tl.constexpr, H: tl.constexpr, WID: tl.constexpr,
    OH: tl.constexpr, OW: tl.constexpr, N: tl.constexpr
):
    # Grid: (n, c, oh_tile, ow_tile)
    pid_n = tl.program_id(0)
    pid_c = tl.program_id(1)
    pid_oh = tl.program_id(2)
    pid_ow = tl.program_id(3)
    # Output tile: (th, tw) in TILE_H x TILE_W
    th = tl.arange(0, TILE_H)
    tw = tl.arange(0, TILE_W)
    # Absolute output indices
    oh_base = pid_oh * TILE_H
    ow_base = pid_ow * TILE_W
    oh = oh_base + th[:, None]  # (TILE_H, 1)
    ow = ow_base + tw[None, :]  # (1, TILE_W)
    # Mask for OOB (output boundary)
    mask_oh = oh < OH  # (TILE_H, 1)
    mask_ow = ow < OW  # (1, TILE_W)
    mask = mask_oh & mask_ow  # (TILE_H, TILE_W)
    # Input indices (patch) needed: (oh + kr, ow + kc) for kr,kc in 0..2
    # We'll load (TILE_H+2, TILE_W+2) patch per instance
    ih_patch = oh_base + tl.arange(0, TILE_H + KERNEL - 1)  # (TILE_H+2,)
    iw_patch = ow_base + tl.arange(0, TILE_W + KERNEL - 1)  # (TILE_W+2,)
    # Mask for input boundary
    mask_ih = ih_patch < H  # (TILE_H+2,)
    mask_iw = iw_patch < WID  # (TILE_W+2,)
    # Compute input base pointer
    x_off = pid_n * C * H * WID + pid_c * H * WID
    # Load input patch into local array
    input_patch = tl.zeros((TILE_H + 2, TILE_W + 2), dtype=tl.float32)
    for i in range(TILE_H + 2):
        for j in range(TILE_W + 2):
            inh = ih_patch[i]
            inw = iw_patch[j]
            m = mask_ih[i] & mask_iw[j]
            input_patch[i, j] = tl.load(X + x_off + inh * WID + inw, m, other=0.0)
    # Load kernel weights
    w_off = pid_c * KERNEL * KERNEL
    w = tl.zeros((KERNEL, KERNEL), dtype=tl.float32)
    for kr in range(KERNEL):
        for kc in range(KERNEL):
            w[kr, kc] = tl.load(W + w_off + kr * KERNEL + kc)
    # Compute output tile
    acc = tl.zeros((TILE_H, TILE_W), dtype=tl.float32)
    for kr in range(KERNEL):
        for kc in range(KERNEL):
            inp = input_patch[kr:kr + TILE_H, kc:kc + TILE_W]  # (TILE_H, TILE_W)
            acc = acc + inp * w[kr, kc]
    # Output base pointer
    y_off = pid_n * C * OH * OW + pid_c * OH * OW
    for i in range(TILE_H):
        for j in range(TILE_W):
            out_h = oh_base + i
            out_w = ow_base + j
            m = (out_h < OH) & (out_w < OW)
            tl.store(Y + y_off + out_h * OW + out_w, acc[i, j], m)

def kernel_function(x, weight):
    n, c, h, w = x.shape
    kh = kw = 3
    oh = h - kh + 1
    ow = w - kw + 1
    y = torch.empty((n, c, oh, ow), device=x.device, dtype=x.dtype)
    grid = (
        n,
        c,
        triton.cdiv(oh, TILE_H),
        triton.cdiv(ow, TILE_W)
    )
    depthwise_tiled_patch[grid](
        x, weight, y,
        c, h, w, oh, ow, n,
        num_warps=4
    )
    return y
