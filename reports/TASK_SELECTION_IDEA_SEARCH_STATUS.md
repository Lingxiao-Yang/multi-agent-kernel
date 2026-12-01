# Idea-search recovery results — 2026-11-30

Verification **3628137 passed** in 3m01s. Pilot **3628138 ran 61m32s** and
completed **seven of eight conditions**, producing six direct comparisons.
It exited nonzero because matvec single-portfolio violated the stage sequence
after malformed analyst JSON. The hardware-evidence fix worked.

Available direct comparisons favor single-agent search: **4.97% lower latency**
on matvec chains, **17.24%** on matmul chains, and **3.28%** on matmul portfolios.
Multiagent portfolios improved over multiagent chains in initial paired
timings, but reverse-direction confirmation is still needed. No overall
multiagent advantage is established.

Successful structural edits include a two-kernel split-K matvec from
multi-portfolio and a prefetching matvec from single-chain. This is progress
beyond parameter tuning, despite the negative role comparisons.

**46 attempts, 182 calls, $4.055948 spent** in the corrected cohort.
Including the earlier failure: $6.816428; **$3.944052 remains** authorized.
No new paid jobs have been submitted during this audit.

Executed code: `fd41032`; reporting fix: `01477fc` (210 CPU tests passed).
Code branch: `experiment/task-selection-idea-search`.
Results branch: `experiment-results/task-selection-idea-search`.

[Full report, direct comparisons and next steps](IDEA_RECOVERY_REPORT.md) ·
[Completion receipt](../logs/idea_recovery_completion.json) ·
[Step journal](../logs/task_selection_idea_search_steps.jsonl) ·
[Earlier failed cohort](IDEA_SEARCH_PILOT_REPORT.md)
