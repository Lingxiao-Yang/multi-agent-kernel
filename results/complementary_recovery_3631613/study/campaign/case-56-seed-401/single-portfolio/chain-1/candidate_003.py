import torch
import triton
import triton.language as tl

# Main kernel: compute partial dot-products for a (BM, BK) tile, for each split-K stripe
@triton.jit
def partial_rowdot(
    X, W, PARTIALS,  # (M, K), (N, K), (M, split_k)
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, split_k: tl.constexpr,
    BM: tl.constexpr, BK: tl.constexpr
):
    row_pid = tl.program_id(0)  # [0, M // BM)
    splitk_pid = tl.program_id(1)  # [0, split_k)
    rows = row_pid * BM + tl.arange(0, BM)
    # K stripe for this splitk_pid
    k_per_split = (K + split_k - 1) // split_k
    k_start = splitk_pid * k_per_split
    k_end = tl.minimum(k_start + k_per_split, K)
    acc = tl.zeros((BM,), dtype=tl.float32)
    for k_off in range(0, k_end - k_start, BK):
        ks = k_start + k_off + tl.arange(0, BK)
        mask_k = ks < k_end
        x = tl.load(
            X + rows[:, None] * K + ks[None, :],
            (rows[:, None] < M) & mask_k[None, :], other=0.0
        )  # (BM, BK)
        # For each row, sum dot(x[row, ks], w_all[:, ks]) over ks; note: weight is (N, K)
        # We want to accumulate sum_j x[row, k_j] * sum_i w[i, k_j] for all k_j in ks
        # But we want to sum over i (columns) after nonlinear
        # Instead, sum over k only for now: accumulate sum_j x[row, k_j] * sum_i w[i, k_j]
        # But since the next kernel will do the bias/sigmoid/reduce, we only accumulate dot(x[row, ks], sum_i w[i, ks]) per row
        # Actually, we want sum_i (dot(x[row,:], w[i,:]) + bias[i]) -> sigmoid -> sum_i
        # To avoid materializing (M, N), we do: for each row, accumulate dot(x[row, ks], sum_i w[i, ks])
        # But we need to delay bias/sigmoid until after full sum over K
        # Instead, we accumulate partial row sums: for each row, for each splitk, accumulate partial dot of x[row, ks] and w_sum[ks]
        # Pre-reduce w over N for ks
        # Compute w_sum[ks]: sum_i w[i, ks]
        w_sum = tl.zeros((BK,), dtype=tl.float32)
        for n_off in range(0, N, 128):
            ns = n_off + tl.arange(0, 128)
            mask_n = ns < N
            w_tile = tl.load(
                W + ns[:, None] * K + ks[None, :],
                mask_n[:, None] & mask_k[None, :], other=0.0
            )  # (128, BK)
            w_sum += tl.sum(w_tile, 0)
        acc += tl.sum(x * w_sum[None, :], 1)
    # Store partial results: PARTIALS[row, splitk]
    mask_m = rows < M
    tl.store(PARTIALS + rows * split_k + splitk_pid, acc, mask_m)

# Merge kernel: sum split-K partials, then do bias/sigmoid/reduce for each row
@triton.jit
def merge_and_epilogue(
    PARTIALS, W, Bias, Y,  # (M, split_k), (N, K), (N,), (M, 1)
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, split_k: tl.constexpr,
    BN: tl.constexpr
):
    row = tl.program_id(0)
    # Merge partials for this row
    acc = tl.zeros((), dtype=tl.float32)
    for sk in range(0, split_k):
        acc += tl.load(PARTIALS + row * split_k + sk)
    # Now, for this row, form the (N,) output: bias + dot(x, w[i,:]) for each i
    # But since we don't have the full (M, N) matrix, we reconstruct the dot for each output column
    # Instead, we approximate: since we used sum_i w[i, k] for total sum, and bias is sum_i bias[i]
    # Actually, the task is to compute for each row: y[row] = sum_i sigmoid(dot(x[row,:], w[i,:]) + bias[i])
    # So for each i in [0,N), we must compute dot(x[row,:], w[i,:]) + bias[i] -> sigmoid -> sum
    # We'll process N in blocks
    sum_row = tl.zeros((), dtype=tl.float32)
    for n_off in range(0, N, BN):
        ns = n_off + tl.arange(0, BN)
        mask_n = ns < N
        # For each i in ns, compute dot(x[row, :], w[i, :]) + bias[i]
        # Re-load input row x
        # But to avoid reloading, we can only do this if the input is available
        # Instead, for this implementation step, re-load x for this row
        # (Alternative: pass in X as argument, but this is the cost of not materializing (M,N))
        # Since dot(x[row,:], w[i,:]) = sum_k x[row,k] * w[i,k]
        # We'll process K in blocks
        v = tl.zeros((BN,), dtype=tl.float32)
        for k_off in range(0, K, 128):
            ks = k_off + tl.arange(0, 128)
            mask_k = ks < K
            x_row = tl.load(
                PARTIALS + row * split_k,  # Actually, we need the full x[row, ks], but we don't have X here
                tl.full((1,), True, tl.int1), other=0.0
            )  # Hack: can't re-access X, so this kernel must take X as argument
            # So, fix: this kernel must take X as argument
            break  # We'll re-implement below
    # --- Re-implemented with X as input argument ---

@triton.jit
def merge_and_epilogue2(
    PARTIALS, X, W, Bias, Y,  # (M, split_k), (M, K), (N, K), (N,), (M, 1)
    M: tl.constexpr, N: tl.constexpr, K: tl.constexpr, split_k: tl.constexpr,
    BN: tl.constexpr, BK: tl.constexpr
):
    row = tl.program_id(0)
    # Merge split-K partials for this row (for validation, not used, but kept for completeness)
    # Not actually needed as we recompute dot for each output
    # For each output column, compute dot(x[row, :], w[i, :]) + bias[i] -> sigmoid -> sum_i
    sum_row = tl.zeros((), dtype=tl.float32)
    for n_off in range(0, N, BN):
        ns = n_off + tl.arange(0, BN)
        mask_n = ns < N
        val = tl.zeros((BN,), dtype=tl.float32)
        for k_off in range(0, K, BK):
            ks = k_off + tl.arange(0, BK)
            mask_k = ks < K
            x_row = tl.load(
                X + row * K + ks, mask_k, other=0.0
            )  # (BK,)
            w_tile = tl.load(
                W + ns[:, None] * K + ks[None, :],
                mask_n[:, None] & mask_k[None, :], other=0.0
            )  # (BN, BK)
            val += tl.sum(w_tile * x_row[None, :], 1)
        bias = tl.load(Bias + ns, mask_n, other=0.0)
        val = val + bias
        sigmoid = 1.0 / (1.0 + tl.exp(-val))
        sigmoid = tl.where(mask_n, sigmoid, 0.0)
        sum_row += tl.sum(sigmoid, 0)
    tl.store(Y + row, sum_row)

def kernel_function(x, weight, bias):
    m, k = x.shape
    n = weight.shape[0]
    # Parameters
    BM = 8
    BK = 128
    split_k = max(1, min(16, k // BK))  # At least as many as SMs if possible
    grid0 = (triton.cdiv(m, BM), split_k)
    # Workspace for partial row sums
    partials = torch.empty((m, split_k), dtype=torch.float32, device=x.device)
    partial_rowdot[grid0](
        x, weight, partials,
        m, n, k, split_k, BM, BK,
        num_warps=8
    )
    # Output
    y = torch.empty((m, 1), dtype=torch.float32, device=x.device)
    # Merge and epilogue
    grid1 = (m,)
    BN = 64
    merge_and_epilogue2[grid1](
        partials, x, weight, bias, y,
        m, n, k, split_k, BN, BK,
        num_warps=8
    )
    return y
