# Idea-search recovery submitted — 2026-11-30

**Next jobs submitted:** zero-API verification **3628137**, followed by paid
pilot **3628138** only after successful verification. The pilot is cancelled
if its dependency fails. Neither job has a result claimed at this checkpoint.

The submission-time queue snapshot estimates verification starting at
**2026-11-30 23:21:31 America/Chicago**, subject to change. Expected execution:
10–20 minutes for verification (45-minute limit), then 60–120 minutes for
the pilot (four-hour limit), plus any additional queue delay.

The user approved $2.76048 additional spending. The corrected cohort retains
its **$8 cap, $1 per condition**, within $10.76048 combined incremental
authorization including the failed run. Conservative total exposure with
the full new reservation is $81.2672696, within $100.

Code revision: `fd41032ebb02e15b33c3c0b7b838a8e4a43670a1`.
**209 CPU tests passed**, 10 GPU/upstream tests deselected; batch syntax and
the real previous ledgers also checked. GPU verification is the queued job.

The same shortlist, model, seed block 201, shared guidance and matched 2x2
design are retained. Outputs use a fresh directory. The verification checks
real GPU evidence with profiling enabled and verifies that disabled profiling
fails before any model call. Paid launch requires matching code/registration
hashes and unchanged prior spending. No automatic retries or budget resets.

[Recovery submission receipt](../logs/idea_recovery_submission.json) ·
[Recovery tests](../logs/idea_recovery_tests.log)

Remote output: `$SCRATCH/idea-search-recovery-20261130/study`.
No ongoing polling; the user will return after completion.

## Previous cohort, preserved separately

Screen job **3627540 completed**. Pilot job **3627542 failed its shared-evidence
audit**, preserving 32 attempts / 128 calls costing $2.76048. No valid paired
single-versus-multi or chain-versus-portfolio comparison was produced.

Matvec (3.559x library headroom) and matmul (1.293x) passed the frozen screen.
All six tasks passed numerical and calibration checks; the other four
were excluded by insufficient measured headroom.

The failed run's $2.76048 remains charged and accounted for. Its records
will not be pooled with the corrected cohort.

Code: `experiment/task-selection-idea-search`.
Results: `experiment-results/task-selection-idea-search`.
Original executed revision: `28132286eb5f2b5aa86acfbec6ef4caeecc1f111`.

[Full results, diagnosis and next-step plan](IDEA_SEARCH_PILOT_REPORT.md)

[Step journal](../logs/task_selection_idea_search_steps.jsonl) ·
[Original submission receipt](../logs/idea_search_submission.json) ·
[Completion receipt](../logs/idea_search_completion.json)
