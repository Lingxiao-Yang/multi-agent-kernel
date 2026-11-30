# Task selection and idea search ? branch checkpoint

Status: planned, 2026-11-30. No new experiment has run.

Code/design branch: `experiment/task-selection-idea-search` (base `801b6f4`).
Results branch: `experiment-results/task-selection-idea-search` (base `dbff059`).

[Experiment design](https://github.com/Lingxiao-Yang/multi-agent-kernel/blob/experiment/task-selection-idea-search/docs/TASK_SELECTION_IDEA_SEARCH.md)

The proposed study compares general and specialist roles, each with either
one six-candidate chain or three independent two-candidate chains. Every
condition has six candidates and 24 calls. Task screening precedes agent
scoring. All development outcomes and task exclusions will be preserved.

Next work: zero-inference task screening, then portfolio orchestration and
accounting tests. The runner is not implemented and no shortlist is frozen.
The planned two-case pilot comprises eight condition groups, 16 chains,
48 candidate attempts and 192 model calls. Budget reconciliation precedes
paid execution; no funds are reserved by this checkpoint.

Step journal: [task_selection_idea_search_steps.jsonl](../logs/task_selection_idea_search_steps.jsonl).
Historical reports on this branch remain unchanged.
