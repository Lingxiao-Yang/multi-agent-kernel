# Broad comparison: jobs finished and retrieved

**Completion update, December 2:** verification and five task jobs passed; matvec ended with four token-reservation interruptions. The registered analysis gives **4 multi wins, 4 single wins, 7 unresolved and 3 missing pairs**. All three pooling seeds favor multi; all three GEMM seeds favor single. The round settled **$29.497504 across 1,433 calls**, with zero pending charges. No automatic retries or new jobs were launched.

See the [completed-job report](BROAD_COMPARISON_REPORT.md), [audit](../results/broad_comparison_3632978/audit.json), and [raw results](../results/broad_comparison_3632978/study/analysis.json). Code remains on `experiment/broad-comparison`; artifacts are on `experiment-results/broad-comparison`. No PR has been opened.

The following submission record is retained as historical context; statements about pending verification describe submission time.

Six tasks, three seeds, two arms: 36 conditions and 18 matched pairs. Tasks: L1/4 matvec, L1/2 matmul, L1/89 prefix sum, L1/82 depthwise convolution, L1/42 overlapping pooling, L2/56 GEMM/bias/sigmoid/sum.

Library headroom no longer excludes tasks. Correctness, input immutability, source/runtime provenance and timing noise controls remain. L2/14 is still excluded numerically. The new cohort requires explicit IEEE dot precision, gives both arms exact compiler diagnostics and common repair guidance, and adds diagnostic timing coverage for every launched JIT kernel.

The user approved **$43.20 for this round / $130 overall conservative cap** on December 2. Each of 36 conditions has a separate $1.20 ceiling; six task jobs each own $7.20. Reconcile 710 prior settled calls ($14.126074) before launch. Maximum conservative exposure including the earlier $40 reservation is $127.8328636.

**306 CPU tests passed; 15 GPU/upstream tests excluded locally.** The 27 targeted tests passed, all six baselines pass the new precision constraint, and batch syntax checks passed. GPU verification is still required before inference.

Code branch: `experiment/broad-comparison`. Results branch: `experiment-results/broad-comparison`. No PR before full results. No automatic paid retry or continued polling after submission.

[Design](https://github.com/Lingxiao-Yang/multi-agent-kernel/blob/experiment/broad-comparison/docs/BROAD_COMPARISON.md) ? [Step journal](../logs/broad_comparison_steps.jsonl)

## Submitted jobs

| Job | Phase/task | Estimated execution after starting | Wall limit |
|---|---|---|---|
| **3632978** | Verification | 15?45 minutes | 02:00:00 |
| **3632979** | Matvec L1/4 | 1?4 hours | 08:00:00 |
| **3632980** | Matmul L1/2 | 1?4 hours | 08:00:00 |
| **3632981** | Prefix sum L1/89 | 1?4 hours | 08:00:00 |
| **3632982** | Depthwise convolution L1/82 | 1?4 hours | 08:00:00 |
| **3632983** | Overlapping pooling L1/42 | 1?4 hours | 08:00:00 |
| **3632984** | GEMM/bias/sigmoid/sum L2/56 | 1?4 hours | 08:00:00 |

Every paid task job contains all three seeds and both arms (48 candidate slots, 240 call slots, $7.20 ceiling per task). All six use `afterok:3632978` and automatic cancellation if the verification dependency fails. Submission is confirmed; GPU verification and experimental outcomes are not yet verified. The one submission-time queue snapshot gave no start estimates for paid tasks. Estimates exclude queue time; no further polling is performed.

Executed code is pinned to `40593eee00b8d217cb273330c532fcee53322a35`. Final targeted checks passed 27 tests after aligning the cuDNN reference precision. Remote read-only preregistration passed for all six cases, including the three previously excluded for library headroom, and reconciled all 710 prior settled calls.

Remote directory: `/scratch/11957/sheep_in_clouds/broad-comparison-20261202`. Verification writes `study/controls/`; each paid job writes `study/tasks/<task>/`. Scheduler output is `broad-<jobid>.out` and `.err`. [Submission receipts](../logs/broad-comparison-submission/submission.json) preserve exact commands, dependencies, registration, runtime hash and the queue snapshot. GitHub SSH cloning failed for lack of a cluster key; HTTPS cloning succeeded without changing credentials.

When the user reports completion: retrieve every job, preserve failed and incomplete conditions, reconcile all ledgers, run `scripts/analyze_broad_comparison.py` on the downloaded study, and analyze all 18 planned comparisons plus the mechanism catalog. Do not count missing pairs as ties or wins. Do not reset any allowance or automatically rerun. No PR until the full scheduled round is retrieved and analyzed.
