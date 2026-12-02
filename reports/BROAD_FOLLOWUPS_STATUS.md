# Broad follow-ups completed

All three jobs completed successfully. Matvec recovery: two single wins and one
multi win; all six conditions complete. Both GPU replay sessions confirmed all
pooling/GEMM endpoint winners, and all ablations completed. API cost $6.406106,
zero pending charges. See [completed analysis](BROAD_FOLLOWUPS_REPORT.md).

The submission record below is retained as historical context.

December 2, 2026. Code revision `57615d7ef961883c1693dad9f1960255055a32c8`.

| Job | Experiment | Estimated runtime after starting | Wall limit |
|---|---|---|---|
| 3633537 | GPU-only endpoint replay + ablations, session 1 | 20–60 minutes | 4 hours |
| 3633538 | GPU-only endpoint replay + ablations, session 2 | 20–60 minutes | 4 hours |
| 3633539 | Matvec replacement cohort, all three seeds and both arms | 45–90 minutes | 4 hours |

Estimates exclude queue time. Submission is confirmed; outcomes are not yet known.
Each GPU-only job has six frozen endpoint comparisons, one pooling static-unroll
comparison and four GEMM tiling/structure contrasts. Each uses two orientations
and two timing rounds with final correctness checks. Different randomized orders
are fixed for the two allocations. No model API key is loaded for these jobs.

Matvec retains eight attempts and 40 calls per condition, with a new 1,000,000
token reservation ceiling and $1.50 per-condition limit. Total new API ceiling
is **$9**, within the **$13.702496** unused round authorization. Maximum conservative
exposure is **$123.1303676 / $130**, including the older $40 reservation. Old
matvec results remain incomplete and untouched; replacement results are separate.

The portfolio runner now honors the registered token cap instead of hard-coding
500,000. Historical configurations retain the old default. Validation: 306 CPU
tests passed (15 GPU/upstream excluded), then 17 targeted portfolio tests passed,
including both token caps and cross-chain carryover. Python compilation and bash
syntax checks passed. GPU outcomes await the submitted jobs.

Code: `experiment/broad-followups`. Results/logs: `experiment-results/broad-followups`.
Remote directory: `/scratch/11957/sheep_in_clouds/broad-followups-20261202`.
Output subdirectories: `replay-1`, `replay-2`, `matvec-1`; scheduler logs:
`followup-<jobid>.out` and `.err`. Submission receipts are in remote `logs/`.

No PR or continued polling. On completion, retrieve all three jobs, audit costs,
report failed and unresolved measurements, compare replay consistency, and analyze
the full matvec replacement cohort. Use these results before launching a new
measured-selection agent architecture experiment or changing source-policy guidance.
