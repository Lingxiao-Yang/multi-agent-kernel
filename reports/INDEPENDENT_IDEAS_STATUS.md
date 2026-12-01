# Independent-ideas pilot submitted — 2026-12-01

| Job | Purpose | Expected execution | Limit |
|---|---|---|---|
| **3629814** | Zero-API GPU controls and symmetric replay of six saved pairs | 10–20 minutes | 45 minutes |
| **3629815** | Independent proposals versus sequential alternatives | 1–2 hours | Four hours |

The pilot depends on successful verification (`afterok:3629814`) and is
cancelled if that dependency fails. The submission-time queue snapshot has
verification pending for resources with **no start estimate**, and pilot
pending its dependency. Runtime estimates exclude queue delay. No ongoing
polling; the user will return after completion. No outcomes are claimed yet.

Code branch: `experiment/independent-ideas`.
Executed revision: `935dbe34d008414ed5f989f26049128bea284bbd`.
Results branch: `experiment-results/independent-ideas`.
Remote output: `$SCRATCH/independent-ideas-20261201/study`.

## Comparison fixed before inference

- Two development tasks (matvec 4, matmul 2), two new seed blocks (301, 302).
- Each arm uses three fresh two-attempt chains. Same six candidate slots,
  30 calls, token limits, model, prompts, shared hardware evidence and judge.
- Each attempt: proposal A, proposal B, critic/selection, implementation,
  review. Only the sequential single-agent control lets proposal B see A.
  Multiagent proposals are isolated from each other until criticism.
- Eight conditions: 24 underlying chains, 48 candidate slots, 240 call slots.
- Invalid JSON becomes explicit error context; no unmetered retry or skipped
  stage. Raw responses and API finish reasons are retained.
- All correct proposals enter the same fixed-order fresh finalist validation.
  New finalist comparisons run both orientations with two timing rounds each.
- This tests information isolation, not generic superiority of agent counts.
  Both methods receive criticism and independent restarts. These remain
  development tasks, with no claim about an untouched test set.

## Budget and checks

The user approved an **$8 pilot ceiling**, adding $4.055948 to the remaining
$3.944052. Each condition has a $1 ceiling. Previous incremental spending is
$6.816428; combined authorization is $14.816428. Conservative exposure with
the full new reservation is **$85.3232176**, within $100, including older
reservations. This is not provider billing reconciliation.

**230 CPU tests passed; 10 GPU/upstream tests were deselected locally.**
Integration checks exercised both full three-chain runners with real ledgers,
prompt evidence audits and stage checks, using mocked model/GPU workers.
The real 310 previous API records reconcile to $6.816428 locally and on
Lonestar6. Batch-script syntax passed. Actual GPU verification is job 3629814.

The paid job also checks the exact revision/code hashes/registration and
unchanged prior ledgers. Existing paid outputs cannot be silently restarted.

[Full design and failure policy](https://github.com/Lingxiao-Yang/multi-agent-kernel/blob/experiment/independent-ideas/docs/INDEPENDENT_IDEAS.md)

[Submission receipt](../logs/independent_ideas_submission.json) ·
[Step journal](../logs/independent_ideas_steps.jsonl) ·
[Tests](../logs/independent_ideas_tests.log)

On return, collect `verification.json`, `saved-pairs.json`, `registration.json`,
`report.json`, all per-condition histories and ledgers, and scheduler logs.
Report incomplete conditions and costs alongside every direct comparison.
