# Idea-search pilot: completed-job audit, 2026-11-30

Subsequent action: the additional $2.76048 was approved and recovery jobs
3628137/3628138 were submitted. See the [current status](TASK_SELECTION_IDEA_SEARCH_STATUS.md).
The audit below describes the preserved failed cohort and its original checkpoint.

**The screen is valid; the paid cohort is incomplete and cannot establish a
single-versus-multi or chain-versus-portfolio advantage.** The new runner
omitted the flag enabling shared hardware counters. All eight conditions
stopped at the evidence audit after their first underlying chain.

Executed code: `28132286eb5f2b5aa86acfbec6ef4caeecc1f111` on
`experiment/task-selection-idea-search`. Results are preserved separately on
`experiment-results/task-selection-idea-search`.

## Jobs and accounting

| Job | Outcome | Elapsed | Start / end (America/Chicago, Nov 30) |
|---|---|---|---|
| 3627540, screening | COMPLETED, exit 0:0 | 27m03s | 17:46:05 / 18:13:08 |
| 3627542, paid pilot | FAILED, exit 2:0 | 25m39s | 18:13:24 / 18:39:03 |

Both ran on `v330-024`. The pilot exit reports incomplete science; summaries
and ledgers were preserved.

Eight underlying chains completed: four six-attempt chains and the first
two-attempt chain of each of four portfolios. The remaining eight portfolio
chains did not run. Total: **32 attempts and 128 model calls**, versus the
registered maximum of 48 attempts / 192 calls.

**$2.76048** estimated inference cost at registered conservative prices.
SQLite committed and completed costs agree, with zero unresolved calls.
This is ledger accounting, not provider billing reconciliation.
**$5.23952 remains** from the explicitly approved $8 incremental allowance.

Prior conservative exposure was $70.5067896, including a $40 reservation
for another unarchived campaign. Adding this run gives $73.2672696 exposure.
At this audit checkpoint, no new paid job had been submitted. Repeating all eight $1 condition ceilings
requires $2.76048 more incremental authorization; combined new-spending
ceiling would be $10.76048. A lowered ceiling risks interrupting longer
chains and is not silently substituted.

## Task screen

The ratio is starting-kernel latency divided by the faster measured library
latency: optimization headroom, not agent performance. All six tasks passed
numerical checks and both 20-trial self-comparison checks with zero false
confirmations at the registered 1.01 threshold.

| Task | Library headroom | Selected by frozen >=1.2x rule |
|---|---:|---|
| Matvec, case 4 | 3.5592x | Yes |
| Matmul, case 2 | 1.2931x | Yes |
| GELU, case 26 | 1.0050x | No |
| RMSNorm, case 36 | 0.9948x | No |
| Softmax, case 23 | 0.9660x | No |
| LayerNorm, case 40 | 0.8631x | No |

## Diagnostic outcomes only

Every row failed the condition-level evidence audit. Speedups are the first
underlying chain's fresh final checks against its own baseline, not condition
finalists. Portfolio rows contain only one of three planned chains. There
are no direct finalist comparisons; these separate ratios must not be treated
as paired role or restart effects.

| Task | Condition | Attempts | Candidate status ok | Chain speedup | Cost |
|---|---|---:|---:|---:|---:|
| Matvec | Single chain | 6 | 0 | 1.0000x | $0.536786 |
| Matvec | Multi chain | 6 | 5 | 3.0530x | $0.678252 |
| Matvec | Single portfolio, first chain only | 2 | 2 | 3.3028x | $0.158564 |
| Matvec | Multi portfolio, first chain only | 2 | 2 | 3.0551x | $0.169284 |
| Matmul | Single chain | 6 | 5 | 1.2058x | $0.467134 |
| Matmul | Multi chain | 6 | 4 | 1.1553x | $0.525340 |
| Matmul | Single portfolio, first chain only | 2 | 2 | 1.1541x | $0.102212 |
| Matmul | Multi portfolio, first chain only | 2 | 2 | 1.0000x | $0.122908 |

Of 32 attempts, 22 had candidate status `ok`, three failed compilation,
one was incorrect, five were statically rejected, and one repeated the
incumbent. `ok` does not mean a confirmed speed improvement.

The single matvec chain tried split-K but repeatedly put numerical
reductions/indexing into the host wrapper. Five attempts were rejected;
the sixth reverted to the unchanged baseline. A separate single chain with
a two-attempt budget found a 3.30x result through smaller row tiles and larger
reduction tiles. This motivates testing exploration and repair behavior, but
neither demonstrates a role effect nor proves that restarts help: budget
context differs and only one seed block was attempted.

The multi matmul chain invented `tl.empty` and `tl.shared_memory`, then
repaired to compilable tensor-buffer code on attempt four without a new
confirmed improvement. The single matmul chain also exceeded shared memory
before repairing. These are API/resource reasoning failures across both
treatments. Successful finalists largely tuned tiling and launch settings.
Algorithmic proposals occurred, but this pilot did not establish successful
algorithm-level optimization or task difficulty beyond tuning.

## Cause, repair, and next experiment

`run_case` supplied `shared_ncu_metrics` but omitted
`feedback_mode='timing-and-ncu'`. The GPU evaluator requires both to attach
shared NCU evidence. Baseline results contained compiler resources and
timings but no `profile.ncu`. The post-search audit correctly marked all
initial-incumbent prompt stages false; its placement allowed spending first.

The code branch now enables the mode and checks the **actual baseline
evidence before any model-call reservation**. Counters and derived roofline
must match the registration. Missing or changed evidence interrupts with
zero attempts and calls. The post-search audit remains enabled.
Local verification: **197 passed, 10 GPU/upstream tests deselected**.
Actual GPU verification of the fix remains to be done.

1. Run a zero-API GPU check with the pinned runtime: corrected baseline
   evidence must match; disabling the mode must fail before a provider call.
2. Freeze a fresh directory, revision, and accounting allowance, then rerun
   the entire 2x2 on the same shortlist. Keep all four arms matched, preserve
   failures, and do not merge this failed cohort into corrected estimates.
   Reuse screening only after source/task/runtime hash checks.
3. If the clean pilot completes, repeat seed blocks and evaluate role and
   exploration effects with direct finalist timing. Include correctness,
   repair trajectories, structural changes, cost, and GPU time. Do not select
   tasks or stop based only on favorable multi results.
4. Broaden the task pool to operations requiring alternative algorithms,
   retaining an untouched confirmation set. Headroom alone is insufficient
   for the intended research scope. Test clearer shared API/wrapper guidance
   as a separately registered change, identical for all arms; keep validity
   rules fixed.

## Evidence

- [Raw records and ledgers](../results/idea_search_3627542/study/)
- [Reproducible analysis](../results/idea_search_3627542/analyze_completed.py)
- [Derived outcomes and accounting](../results/idea_search_3627542/diagnostic-summary.json)
- [Task screen](../results/idea_search_3627542/study/task-screen.json)
- [Incomplete cohort report](../results/idea_search_3627542/study/campaign/portfolio-report.json)
- [Step journal](../logs/task_selection_idea_search_steps.jsonl)
- [Fix test output](../logs/idea_evidence_fix_tests.log)

The downloaded archive matched the cluster SHA-256:
`d5de3f3791e5c09cdd7ef332379067595f2a659f4090b0e34109c41a8557407f`.
Compiled caches and binary profiler exports were excluded; sources,
responses, prompts, timing JSON, phase logs and all eight usage ledgers
are retained. No credential is included.
