# Idea-search pilot status — 2026-11-30

Screen job **3627540 completed**. Pilot job **3627542 failed its shared-evidence
audit**, preserving 32 attempts / 128 calls costing $2.76048. No valid paired
single-versus-multi or chain-versus-portfolio comparison was produced.

Matvec (3.559x library headroom) and matmul (1.293x) passed the frozen screen.
All six tasks passed numerical and calibration checks; the other four
were excluded by insufficient measured headroom.

The code branch fixes the missing NCU feedback flag and rejects missing or
changed evidence before any model call. **197 CPU tests passed**; actual GPU
verification remains pending. No new paid job has been submitted.

**$5.23952 remains** from the $8 incremental approval. A fresh full rerun at
the original ceilings needs $2.76048 additional authorization. Keep the
failed cohort separate and validate the fix with zero API calls first.

Code: `experiment/task-selection-idea-search`.
Results: `experiment-results/task-selection-idea-search`.
Original executed revision: `28132286eb5f2b5aa86acfbec6ef4caeecc1f111`.

[Full results, diagnosis and next-step plan](IDEA_SEARCH_PILOT_REPORT.md)

[Step journal](../logs/task_selection_idea_search_steps.jsonl) ·
[Original submission receipt](../logs/idea_search_submission.json) ·
[Completion receipt](../logs/idea_search_completion.json)
