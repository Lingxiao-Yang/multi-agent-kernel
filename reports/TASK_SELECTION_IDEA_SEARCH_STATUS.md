# Idea-search pilot ? submitted 2026-11-30

Code: `experiment/task-selection-idea-search`, frozen commit `2813228`.
Artifacts: `experiment-results/task-selection-idea-search`.

- Lonestar6 screen job **3627540**: zero-inference screen of six public tasks;
  fresh correctness, numerical stress, paired library timing and calibration.
- Lonestar6 pilot job **3627542**: depends on successful screen completion;
  cancelled if that dependency fails. At least two eligible tasks are required.
- Each job has a four-hour time limit. No outcome is claimed at submission.
- Select two tasks from measured headroom before any agent scoring; save all
  exclusions and the frozen shortlist. Four matched conditions per case:
  single/multi x one six-candidate chain/three two-candidate chains.
- Maximum pilot: 8 conditions, 16 underlying searches, 48 candidate slots,
  192 model calls, **$8 new inference** ($1 per condition).
- All conditions share token/call/candidate limits and the finalist judge.
  Independent chains carry remaining dollar/token allowances forward.
  Interrupted cases cannot be silently retried or overwritten.
- 191 CPU tests passed; 10 GPU/upstream tests excluded locally. Actual GPU
  environment, task validity and timing checks run in the screen allocation.
- The replacement private API credential passed the model-access check.
  No key or TACC token is in the experiment artifacts.

Remote outputs: `$SCRATCH/idea-search-20261130/study`.
Scheduler logs: `$SCRATCH/idea-search-20261130/idea-3627540.out/.err`
and `idea-3627542.out/.err`.

On return, collect `status.json`, `task-screen.json`, the registration,
`campaign/portfolio-report.json`, each chain's event and usage records,
finalist pairs and scheduler output. Report incomplete conditions and costs.
The screen can legitimately reject tasks; if fewer than two pass, no paid
inference runs. No waiting/polling loop remains active.

Budget basis: $27.3911236 recorded prior usage + $3.115666 archived follow-up
+ $40 conservative reservation for the unarchived rerun = $70.5067896 prior
exposure; plus this pilot = $78.5067896 reserved exposure within $100.
This is not a billing reconciliation. User explicitly approved $8 new spend.

[Design and implementation](https://github.com/Lingxiao-Yang/multi-agent-kernel/blob/experiment/task-selection-idea-search/docs/TASK_SELECTION_IDEA_SEARCH.md)

[Step journal](../logs/task_selection_idea_search_steps.jsonl) ?
[Submission receipt](../logs/idea_search_submission.json) ?
[Tests](../logs/idea_search_tests.log)
