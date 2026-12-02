# Complementary repair: completed and audited

**Jobs 3631612 and 3631613 completed successfully.** All four conditions finished: 32 candidates, 160 settled API calls, **$3.161564**, with no outstanding reservations. Direct comparisons: **one single win, one unresolved, zero multi wins**. Remaining incremental approval: **$0.690354**.

Both single finalists omit the dot precision setting while multi finalists explicitly use IEEE. All final output checks passed, but precision and algorithm effects are not separated. The next priority is a zero-API matched-precision diagnostic, followed by better shared failure/profiling evidence and a new comparison that measures independent implementations before selecting one.

[Completed report and next-step plan](COMPLEMENTARY_REPAIR_REPORT.md) ? [Reproducible audit](../results/complementary_recovery_3631613/audit-summary.json) ? [Step journal](../logs/complementary_repair_steps.jsonl)

No new jobs or API calls were launched during analysis. No PR opened or updated. The existing code/results branch structure is retained.

## Historical submission notes (superseded by completion above)

# Complementary directions and longer repair: recovery jobs submitted

**Current jobs: verification 3631612 and dependent pilot 3631613. Initial verification failed with $0 API spend; its records are archived. No PR until the paid round is fully analyzed.**

The next pilot uses the qualified **L2/56 GEMM/bias/sigmoid/sum** task. Two seed blocks compare single sequential proposals with multi independent proposals. Both arms receive the same two complementary algorithm directions and alternating assignments, and each gets two four-attempt chains: eight candidate slots and forty API-call slots per condition.

The paid ceiling is **$0.95 per condition / $3.80 total**, within the remaining approved $3.851918. Existing ledgers must reconcile before verification and again before inference. A dependent pilot cannot start unless zero-API GPU verification passes. All incomplete searches and spent/reserved calls are retained; no automatic budget reset or rerun.

A separate zero-API diagnostic examines the L2/14 numerical failure against FP64, including one variant changing only the final reduction arithmetic to FP64. Original tolerances and qualification rules stay fixed; diagnostic success does not automatically qualify this task.

Code branch: `experiment/complementary-repair`, revision `8d3e3747b27187e07420ee6d7ba6b5ca0152c13d`. Results branch: `experiment-results/complementary-repair`. **No PRs for this round until all scheduled results are collected and analyzed**, as requested. Earlier PRs are not modified.

Validation: 273 tests passed in the full CPU suite (15 GPU/upstream tests excluded locally); the subsequent targeted suite passed 26 tests, including an additional spending-reconciliation test. Syntax and batch shell checks passed. The configured cluster key passed a read-only model-access check. No paid inference has run during preparation.

[Design](https://github.com/Lingxiao-Yang/multi-agent-kernel/blob/experiment/complementary-repair/docs/COMPLEMENTARY_REPAIR.md) and [step journal](../logs/complementary_repair_steps.jsonl).

## Initial submitted jobs (now finished)

| Job | Phase | Expected execution after starting | Wall limit |
|---|---|---|---|
| **3631419** | L2/14 numerical diagnostic, zero API | 5–15 minutes | 30 minutes |
| **3631420** | L2/56 GPU/evidence verification, zero API | 5–15 minutes | 1 hour |
| **3631421** | Matched single/multi pilot, ceiling $3.80 | 60–120 minutes | 4 hours |

The pilot has `afterok:3631420` and `--kill-on-invalid-dep=yes`: it cannot run after a failed verification. Diagnostic and verification jobs are independently scheduled. At submission all were pending for resources with no start-time estimate; the durations above exclude queue time and are estimates, not guarantees. No further job-status polling is performed.

Remote directory: `/scratch/11957/sheep_in_clouds/complementary-repair-20261201`. Diagnostic artifacts will be in `diagnosis/`, pilot/verification artifacts in `study/`, and scheduler output in `complementary-<jobid>.out` / `.err`. Code/runtime hashes, all three exact sbatch commands, queue snapshot and the full preflight registration are saved in [submission receipts](../logs/complementary-repair-submission/submission.json).

The login-node read-only registration check reconciled all 550 prior settled calls ($10.964510), verified task eligibility and recorded 53 code hashes before submission. No GPU workload ran on the login node. Actual new inference spending will be reconciled after completion; $3.80 is the total reservation ceiling for this round, not a reported charge.

**No PRs have been opened or updated for this round.** Wait for the user to report completion, retrieve every scheduled job's results, audit the matched protocol and accounting, and only then prepare a PR.

## December 2 audit and recovery

Initial diagnostic job **3631419 completed** in 37 seconds. Verification **3631420 failed** after a 300-second NCU timeout (total runtime 5m35s); dependent pilot **3631421 was canceled before execution**. **No API calls or spending occurred.** There are no new single/multi comparison outcomes.

The diagnostic reduced failing elements from 12/10,240 to 7/10,240 with FP64 final reduction, but neither version passes the registered gate. Both remain excluded. See the [complete initial report](COMPLEMENTARY_REPAIR_INITIAL_REPORT.md) and [audited raw results](../results/complementary_initial_3631419/audit-summary.json).

Recovery changes profiling capture only: exact judge input/parameter binding, three unprofiled warmups, and one CUDA-profiler API capture window. The model, task, source baseline, seeds, directions, chain lengths, numerical/timing rules and **$3.80 ceiling** stay unchanged. Recovery refuses to reuse the allowance if the previous attempt has any sign of inference. The completed diagnostic will not be rerun. Tests: 283 full-suite CPU tests passed; 39 targeted tests passed, including an added process-group timeout test.

Recovery code: `6582add5491620fa7bf07e458e7375c9bafb0b9b`. **No PRs opened or updated.** Continue waiting for the paid round's full results before preparing a PR.

## Recovery submission

| Job | Phase | Estimated execution after starting | Wall limit |
|---|---|---|---|
| **3631612** | Zero-API verification with scoped profiling | 5–15 minutes | 1 hour |
| **3631613** | Matched single/multi pilot, cap $3.80 | 60–120 minutes | 4 hours |

The paid job uses `afterok:3631612` and automatic cancellation on invalid dependency. Both jobs were queued for resources without start estimates at submission. Estimates exclude queue time. No job-status polling continues after submission.

Remote recovery directory: `/scratch/11957/sheep_in_clouds/complementary-repair-recovery-20261202`; output under `study/` and `complementary-<jobid>.out` / `.err`. [Exact commands, dependency and code revision](../logs/complementary-recovery-submission/submission.json) and full read-only registration are archived. The original directory and completed diagnostic remain unchanged.

The same $3.80 authorization is reserved for this recovery; it is not a second $3.80 allowance. Reconcile these new jobs' ledgers before another paid run or retry. Await completion, collect the full comparison and audit its accounting, then consider a PR.
