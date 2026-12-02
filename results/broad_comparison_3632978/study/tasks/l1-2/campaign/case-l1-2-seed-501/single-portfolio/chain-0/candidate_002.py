import triton
import triton.language as tl
import torch

@triton.jit
def matmul_tensor_wavefront(A, B, Y, M: tl.constexpr, N: tl.constexpr, K: tl.constexpr,
                            BM: tl.constexpr, BN: tl.constexpr, BK: tl.constexpr):
    # Tile grid dimensions
    gdim_m = M // BM
    gdim_n = N // BN
    pid = tl.program_id(0)
    # Diagonal mapping (arithmetic-only):
    # For diagonals d = 0..gdim_m+gdim_n-2, number of tiles on d is:
    # len_diag = max(1, min(d+1, gdim_m, gdim_n, gdim_m+gdim_n-1-d))
    # For a given pid in [0, gdim_m * gdim_n), find diag d and idx_in_diag
    # Precompute the turning point where diagonals reach max width
    min_gdim = min(gdim_m, gdim_n)
    max_gdim = max(gdim_m, gdim_n)
    total_diags = gdim_m + gdim_n - 1
    # The number of tiles up to diagonal d:
    # If d < min_gdim: prefix_sum = (d+1)*(d+2)//2
    # If min_gdim <= d < max_gdim: prefix_sum = min_gdim*(min_gdim+1)//2 + min_gdim*(d+1-min_gdim)
    # If d >= max_gdim: prefix_sum = min_gdim*(min_gdim+1)//2 + min_gdim*(max_gdim-min_gdim) 
    #                  + (d+1-max_gdim)*max_gdim - (d+1-max_gdim)*(d+2-max_gdim)//2
    # We invert the prefix sum for pid to get d.
    # (This is simpler for square or rectangular tiles.)
    # Compute prefix at turning points
    prefix0 = min_gdim * (min_gdim + 1) // 2
    prefix1 = prefix0 + min_gdim * (max_gdim - min_gdim)
    # Branch for each region
    d = 0
    idx_in_diag = 0
    # region 1: growing diagonals
    region1 = 0
    region2 = 0
    region3 = 0
    if gdim_m <= gdim_n:
        # region 1: d in [0, gdim_m-1], prefix_sum = (d+1)*(d+2)//2
        # region 2: d in [gdim_m, gdim_n-1], prefix_sum = prefix0 + gdim_m*(d+1-gdim_m)
        # region 3: d in [gdim_n, gdim_m+gdim_n-2],
        # prefix_sum = prefix1 + (d+1-gdim_n)*gdim_m - (d+1-gdim_n)*(d+2-gdim_n)//2
        # Find which region pid falls into
        # 1. region 1
        # solve (d+1)*(d+2)//2 > pid
        # d^2 + 3d + 2 > 2*pid => d = floor((-3 + sqrt(9 - 8 + 8*pid))/2)
        import math
        # We need Triton math: tl.sqrt, tl.float32
        a = 1
        b = 3
        c = 2 - 2 * pid
        disc = b * b - 4 * a * c
        sqrt_disc = tl.sqrt(tl.full((), disc, tl.float32))
        d_candidate = tl.where(disc > 0, tl.floor((-b + sqrt_disc) / (2 * a)), -1).to(tl.int32)
        prefix = ((d_candidate + 1) * (d_candidate + 2)) // 2
        in_region1 = (pid < prefix0) & (d_candidate >= 0) & (d_candidate < gdim_m)
        region1 = in_region1
        # 2. region 2
        # solve prefix0 + gdim_m*(d+1-gdim_m) > pid
        # d = gdim_m + (pid - prefix0) // gdim_m
        d_candidate2 = gdim_m + (pid - prefix0) // gdim_m
        prefix2 = prefix0 + gdim_m * (d_candidate2 + 1 - gdim_m)
        in_region2 = (pid >= prefix0) & (pid < prefix1) & (d_candidate2 >= gdim_m) & (d_candidate2 < gdim_n)
        region2 = in_region2
        # 3. region 3
        # invert prefix1 + (d+1-gdim_n)*gdim_m - (d+1-gdim_n)*(d+2-gdim_n)//2 > pid
        # Let x = d+1-gdim_n
        # prefix1 + x * gdim_m - x * (x+1)//2 > pid
        # x^2 - (2gdim_m-1)x + 2(pid - prefix1) < 0
        x = 0
        # We solve quadratic for x:
        # x^2 - (2gdim_m-1)x + 2(pid - prefix1) < 0
        a3 = 1
        b3 = -(2 * gdim_m - 1)
        c3 = 2 * (pid - prefix1)
        disc3 = b3 * b3 - 4 * a3 * c3
        sqrt_disc3 = tl.sqrt(tl.maximum(0.0, tl.full((), disc3, tl.float32)))
        x_candidate = tl.floor((-b3 + sqrt_disc3) / (2 * a3)).to(tl.int32)
        d_candidate3 = gdim_n - 1 + x_candidate
        prefix3 = prefix1 + x_candidate * gdim_m - (x_candidate * (x_candidate + 1)) // 2
        in_region3 = (pid >= prefix1) & (d_candidate3 >= gdim_n) & (d_candidate3 < gdim_m + gdim_n - 1)
        region3 = in_region3
        # Select d
        d = tl.where(region1, d_candidate, 0)
        d = tl.where(region2, d_candidate2, d)
        d = tl.where(region3, d_candidate3, d)
        # Index in diag
        diag_start = tl.where(region1, ((d + 1) * (d + 2)) // 2 - (d + 1), 0)
        diag_start = tl.where(region2, prefix0 + gdim_m * (d - gdim_m), diag_start)
        diag_start = tl.where(region3, prefix1 + (d - gdim_n + 1) * gdim_m - ((d - gdim_n + 1) * (d - gdim_n + 2)) // 2, diag_start)
        idx_in_diag = pid - diag_start
        # For d in [0, gdim_m+gdim_n-2]
        m = tl.where(d < gdim_m, idx_in_diag, d - gdim_n + 1 + idx_in_diag)
        n = d - m
    else:
        # For tall case, swap roles
        # region 1: d in [0, gdim_n-1]
        a = 1
        b = 3
        c = 2 - 2 * pid
        disc = b * b - 4 * a * c
        sqrt_disc = tl.sqrt(tl.full((), disc, tl.float32))
        d_candidate = tl.where(disc > 0, tl.floor((-b + sqrt_disc) / (2 * a)), -1).to(tl.int32)
        prefix = ((d_candidate + 1) * (d_candidate + 2)) // 2
        in_region1 = (pid < prefix0) & (d_candidate >= 0) & (d_candidate < gdim_n)
        region1 = in_region1
        # region 2: d in [gdim_n, gdim_m-1]
        d_candidate2 = gdim_n + (pid - prefix0) // gdim_n
        prefix2 = prefix0 + gdim_n * (d_candidate2 + 1 - gdim_n)
        in_region2 = (pid >= prefix0) & (pid < prefix1) & (d_candidate2 >= gdim_n) & (d_candidate2 < gdim_m)
        region2 = in_region2
        # region 3: d in [gdim_m, gdim_m+gdim_n-2]
        a3 = 1
        b3 = -(2 * gdim_n - 1)
        c3 = 2 * (pid - prefix1)
        disc3 = b3 * b3 - 4 * a3 * c3
        sqrt_disc3 = tl.sqrt(tl.maximum(0.0, tl.full((), disc3, tl.float32)))
        x_candidate = tl.floor((-b3 + sqrt_disc3) / (2 * a3)).to(tl.int32)
        d_candidate3 = gdim_m - 1 + x_candidate
        prefix3 = prefix1 + x_candidate * gdim_n - (x_candidate * (x_candidate + 1)) // 2
        in_region3 = (pid >= prefix1) & (d_candidate3 >= gdim_m) & (d_candidate3 < gdim_m + gdim_n - 1)
        region3 = in_region3
        d = tl.where(region1, d_candidate, 0)
        d = tl.where(region2, d_candidate2, d)
        d = tl.where(region3, d_candidate3, d)
        diag_start = tl.where(region1, ((d + 1) * (d + 2)) // 2 - (d + 1), 0)
        diag_start = tl.where(region2, prefix0 + gdim_n * (d - gdim_n), diag_start)
        diag_start = tl.where(region3, prefix1 + (d - gdim_m + 1) * gdim_n - ((d - gdim_m + 1) * (d - gdim_m + 2)) // 2, diag_start)
        idx_in_diag = pid - diag_start
        n = tl.where(d < gdim_n, idx_in_diag, d - gdim_m + 1 + idx_in_diag)
        m = d - n
    # Check bounds (some pids may be out of range)
    valid = (m >= 0) & (m < gdim_m) & (n >= 0) & (n < gdim_n)
    row_off = m * BM
    col_off = n * BN
    rows = row_off + tl.arange(0, BM)
    cols = col_off + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)
    for start in range(triton.cdiv(K, BK)):
        ks = start * BK + kk
        a = tl.load(A + rows[:, None] * K + ks[None, :], (rows[:, None] < M) & (ks[None, :] < K), other=0.0)
        b = tl.load(B + ks[:, None] * N + cols[None, :], (ks[:, None] < K) & (cols[None, :] < N), other=0.0)
        acc = tl.dot(a, b, acc, input_precision='ieee')
    # Only store if valid
    mask = (rows[:, None] < M) & (cols[None, :] < N) & valid
    tl.store(Y + rows[:, None] * N + cols[None, :], acc, mask)

def kernel_function(A, B):
    M, K = A.shape
    K_, N = B.shape
    assert K == K_ and M == 2048 and N == 4096
    Y = A.new_empty((M, N))
    BM = 32
    BN = 32
    BK = 32
    gdim_m = M // BM
    gdim_n = N // BN
    num_tiles = gdim_m * gdim_n
    matmul_tensor_wavefront[(num_tiles,)](A, B, Y, M, N, K, BM, BN, BK, num_warps=4, num_stages=1)
    return Y
