# Complementary directions and longer repair: jobs submitted

The next pilot uses the qualified **L2/56 GEMM/bias/sigmoid/sum** task. Two seed blocks compare single sequential proposals with multi independent proposals. Both arms receive the same two complementary algorithm directions and alternating assignments, and each gets two four-attempt chains: eight candidate slots and forty API-call slots per condition.

The paid ceiling is **$0.95 per condition / $3.80 total**, within the remaining approved $3.851918. Existing ledgers must reconcile before verification and again before inference. A dependent pilot cannot start unless zero-API GPU verification passes. All incomplete searches and spent/reserved calls are retained; no automatic budget reset or rerun.

A separate zero-API diagnostic examines the L2/14 numerical failure against FP64, including one variant changing only the final reduction arithmetic to FP64. Original tolerances and qualification rules stay fixed; diagnostic success does not automatically qualify this task.

Code branch: `experiment/complementary-repair`, revision `8d3e3747b27187e07420ee6d7ba6b5ca0152c13d`. Results branch: `experiment-results/complementary-repair`. **No PRs for this round until all scheduled results are collected and analyzed**, as requested. Earlier PRs are not modified.

Validation: 273 tests passed in the full CPU suite (15 GPU/upstream tests excluded locally); the subsequent targeted suite passed 26 tests, including an additional spending-reconciliation test. Syntax and batch shell checks passed. The configured cluster key passed a read-only model-access check. No paid inference has run during preparation.

[Design](https://github.com/Lingxiao-Yang/multi-agent-kernel/blob/experiment/complementary-repair/docs/COMPLEMENTARY_REPAIR.md) and [step journal](../logs/complementary_repair_steps.jsonl).

## Submitted jobs

| Job | Phase | Expected execution after starting | Wall limit |
|---|---|---|---|
| **3631419** | L2/14 numerical diagnostic, zero API | 5–15 minutes | 30 minutes |
| **3631420** | L2/56 GPU/evidence verification, zero API | 5–15 minutes | 1 hour |
| **3631421** | Matched single/multi pilot, ceiling $3.80 | 60–120 minutes | 4 hours |

The pilot has `afterok:3631420` and `--kill-on-invalid-dep=yes`: it cannot run after a failed verification. Diagnostic and verification jobs are independently scheduled. At submission all were pending for resources with no start-time estimate; the durations above exclude queue time and are estimates, not guarantees. No further job-status polling is performed.

Remote directory: `/scratch/11957/sheep_in_clouds/complementary-repair-20261201`. Diagnostic artifacts will be in `diagnosis/`, pilot/verification artifacts in `study/`, and scheduler output in `complementary-<jobid>.out` / `.err`. Code/runtime hashes, all three exact sbatch commands, queue snapshot and the full preflight registration are saved in [submission receipts](../logs/complementary-repair-submission/submission.json).

The login-node read-only registration check reconciled all 550 prior settled calls ($10.964510), verified task eligibility and recorded 53 code hashes before submission. No GPU workload ran on the login node. Actual new inference spending will be reconciled after completion; $3.80 is the total reservation ceiling for this round, not a reported charge.

**No PRs have been opened or updated for this round.** Wait for the user to report completion, retrieve every scheduled job's results, audit the matched protocol and accounting, and only then prepare a PR.
