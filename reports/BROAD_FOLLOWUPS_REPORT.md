# Broad follow-up results

All three jobs completed with exit 0: replay jobs 3633537 and 3633538 each took
4m58s; matvec recovery 3633539 took 1h00m09s. No new jobs were launched during analysis.

## Updated comparison

| Task | Multi wins | Single wins | Unresolved |
|---|---:|---:|---:|
| Matvec recovery | 1 | 2 | 0 |
| Matmul | 1 | 1 | 1 |
| Prefix sum | 0 | 0 | 3 |
| Depthwise convolution | 0 | 0 | 3 |
| Overlapping pooling | 3 | 0 | 0 |
| GEMM/bias/sigmoid/sum | 0 | 3 | 0 |
| **Total** | **5** | **6** | **7** |

This is a descriptive combined view: the original five complete tasks plus the
separately registered matvec replacement cohort. Matvec used a larger token and
dollar ceiling in both arms. Do not describe this as one unchanged 18-pair protocol.
The original three missing matvec pairs remain missing in their original archive.
Replay measurements do not add new agent-search wins to this table.

## Matvec recovery

All six conditions completed eight candidate attempts and 40 model calls.

| Seed | Winner | Median single/multi latency ratio | Winner's latency reduction |
|---|---|---:|---:|
| 501 | Single | 0.79864 | 20.14% |
| 502 | Single | 0.33031 | 66.97% |
| 503 | Multi | 1.13872 | 12.18% |

All four symmetric timing ratios support each winner beyond the registered 1%
margin. Single produced 8/8 valid candidates in seeds 501 and 502; multi produced
6/8 and 4/8 respectively. Seed 502 multi retained its baseline, explaining the
particularly large loss. In seed 501, the retained single and multi kernels use
BLOCK_M=16 but different K tiles (512 versus 256). These are implementation
observations, not isolated causal ablations.

Seed 503 is another positive multi case: both arms retained two-stage split-K
implementations, but multi's implementation was faster. Multi had 8/8 valid
candidates; single had six valid, one unchanged and one compilation failure.
Thus the added task does not support a claim that multi always fails on reductions.

## Frozen endpoint replay

Both replay sessions confirmed all three multi pooling wins and all three single
GEMM wins. Pooling's multi latency reductions were approximately 2.3–6.6%; GEMM's
single reductions were approximately 6.8–38.8%. The findings are stable under the
new randomized comparison orders and fresh runtime setups.

The two replay jobs ran sequentially on **the same physical A100 GPU**, UUID
`a3f516c0-0ff7-5bcf-97d9-4631fc7e63ed`, node v330-001. They are separate allocation
sessions, not independent-device replications. Scheduler intervals were
16:15:32–16:20:30 and 16:27:09–16:32:07 Central on December 2; matvec followed at
16:32:16–17:32:25. Timing repetitions do not substitute for new search seeds.

## Controlled ablations

| Contrast | Session 1 | Session 2 | Interpretation |
|---|---:|---:|---|
| Pooling static unroll vs original loops | 6.23% lower latency | 6.45% lower | A short static-unroll rewrite reproduces a gain of similar scale |
| Full-intermediate GEMM: 64×128×32/4 warps vs 32×256×32/8 warps | 39.36% lower | 39.41% lower | Configuration matters strongly |
| Partial-sum GEMM: same configuration contrast | 34.16% lower | 34.54% lower | Configuration benefit survives structural fusion |
| Full-intermediate vs partial-sum, 64×128×32/4 warps | Full 6.19% lower | Full 6.20% lower | Fusion loses at this configuration |
| Full-intermediate vs partial-sum, 32×256×32/8 warps | Partial 1.62% lower | Partial 1.63% lower | Fusion wins modestly at this configuration |

This supports a more specific explanation of the seed-503 GEMM result: the
multi endpoint selected a much slower tile/warp configuration. Fusion itself is
not universally harmful; its effect interacts with configuration. These tests
vary tile dimensions and warp count together and preserve each structure's own
reduction/merge code. They do not isolate occupancy, each tile dimension, or
every consequence of fusion. All 22 replay/ablation comparisons passed the harness.

Pooling's static-unroll result strengthens the source-rewrite explanation, but
does not prove which compiled instruction change caused the improvement. No
compiled-IR causal analysis was performed in these jobs.

## Accounting and audit

Matvec used **$6.406106**, 240 settled calls, zero pending charges; the two replay
jobs used no model calls. Broad round plus recovery: **$35.903610**, leaving
**$7.296390** of the $43.20 approval. Conservative overall exposure is
**$120.5364736 / $130**, including the older $40 reservation, not all actual charges.

The downloaded archive contains 1,234 raw files; SHA-256:
`772055f88c0dcc787827855d88c99509503fa7b3cce720bfa91fc4c8894fa31e`.
The offline audit checks 61 registered code hashes plus the follow-up runner,
all 240 ledger prices/settlements, six complete endpoint validations, source hashes
for all 25 comparisons, their four measured ratios, and the registered winner rule.
Raw artifacts are retained, including failed candidate attempts. Binary compiler
caches and `.ncu-rep` were excluded from transfer; parsed evidence remains.

[Audit](../results/broad_followups_3633537/audit.json),
[reproduction script](../results/broad_followups_3633537/audit_results.py),
[raw results](../results/broad_followups_3633537/),
[step journal](../logs/broad_followups_steps.jsonl).

## Next research step

The evidence now supports task-dependent success rather than a broad multiagent
advantage. The next useful architecture experiment is to implement independent
proposals before selection, then select using measured correctness and latency.
Compare it with sequential proposals under equal implementation/evaluation and
dollar budgets. Retain pooling, matvec and GEMM as development tasks, and include
held-out tasks for any generalization claim. Shared legal-source examples should
be supplied equally to both arms if scan/convolution failures are addressed.
Preregister that new design and its budget before launch; this analysis has not
submitted it or opened a PR.
