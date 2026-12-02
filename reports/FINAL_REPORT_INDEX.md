# Final report evidence index

Start with [the synthesis](FINAL_REPORT_SYNTHESIS.md), [broad comparison](BROAD_COMPARISON_REPORT.md), and [follow-up analysis](BROAD_FOLLOWUPS_REPORT.md).

Current descriptive comparison: **5 multi wins, 6 single wins, 7 unresolved**, using the separate matvec recovery. Historical cohorts remain separate; failed and incomplete runs are retained.

## Experiment phases

| Phase | Report | Role in final report |
|---|---|---|
| Local and A100 engineering pilots | [GPU pilot](GPU_PILOT_REPORT.md), [A100 pilot](A100_PILOT_REPORT.md), [controls](CONTROL_MATRIX_REPORT.md) | Harness development; predefined transformations are not full-source search evidence |
| Model and source pilots | [LLM smoke](LLM_SMOKE_REPORT.md), [source pilot](SOURCE_PILOT_REPORT.md) | Feasibility and failure modes |
| Repair and scoped roles | [repair round](REPAIR_ROUND_REPORT.md), [scoped roofline](SCOPED_ROOFLINE_REPORT.md) | Earlier interventions; do not pool with final proposal-visibility study |
| Idea search and recovery | [initial](IDEA_SEARCH_PILOT_REPORT.md), [recovery](IDEA_RECOVERY_REPORT.md) | Preserve interrupted attempts and corrected reruns |
| Independent ideas | [report](INDEPENDENT_IDEAS_REPORT.md) | Earlier matched proposal study |
| Broader task screen | [report](BROADER_TASK_SCREEN_REPORT.md) | Numerical, noise and historical headroom selection |
| Complementary repair | [initial](COMPLEMENTARY_REPAIR_INITIAL_REPORT.md), [recovery](COMPLEMENTARY_REPAIR_REPORT.md) | Precision limitations prevent pooling as final evidence |
| Broad comparison | [report](BROAD_COMPARISON_REPORT.md) | Six tasks registered; five complete, matvec incomplete |
| Follow-up recovery and ablations | [report](BROAD_FOLLOWUPS_REPORT.md) | Matvec replacement plus replicated endpoint and controlled implementation contrasts |

## Complete artifact inventory

Every directory under `results/` is listed, including engineering, preflight, failed and interrupted records. Counts describe archived files, not independent experiments or model calls. Per-run manifests and audits provide integrity checks where available; registrations within each run identify executed code.

| Artifact directory | Files | Bytes |
|---|---:|---:|
| [a100_llm_pilot_3582416](../results/a100_llm_pilot_3582416/) | 540 | 6,559,497 |
| [a100_pilot_3582405](../results/a100_pilot_3582405/) | 77 | 541,828 |
| [a100_source_pilot_3582814](../results/a100_source_pilot_3582814/) | 346 | 3,672,726 |
| [broad_comparison_3632978](../results/broad_comparison_3632978/) | 4465 | 126,488,090 |
| [broad_followups_3633537](../results/broad_followups_3633537/) | 1238 | 27,293,564 |
| [broader_task_screen_3630649](../results/broader_task_screen_3630649/) | 96 | 700,502 |
| [complementary_initial_3631419](../results/complementary_initial_3631419/) | 39 | 121,314 |
| [complementary_recovery_3631613](../results/complementary_recovery_3631613/) | 535 | 13,220,037 |
| [gpu_control_matrix](../results/gpu_control_matrix/) | 100 | 995,368 |
| [idea_recovery_3628138](../results/idea_recovery_3628138/) | 956 | 18,235,304 |
| [idea_search_3627542](../results/idea_search_3627542/) | 482 | 11,245,633 |
| [independent_ideas_3629815](../results/independent_ideas_3629815/) | 1376 | 20,627,288 |
| [llm_local_pilot](../results/llm_local_pilot/) | 15 | 91,260 |
| [llm_local_smoke](../results/llm_local_smoke/) | 80 | 744,310 |
| [local_pilot_v2](../results/local_pilot_v2/) | 75 | 322,482 |
| [local_pilot_v3](../results/local_pilot_v3/) | 77 | 534,120 |
| [local_repair_smoke_v1](../results/local_repair_smoke_v1/) | 132 | 2,122,582 |
| [local_source_smoke_v1](../results/local_source_smoke_v1/) | 144 | 1,128,143 |
| [repair-mini-3584053](../results/repair-mini-3584053/) | 847 | 18,815,041 |
| [repair-preflight-3584053](../results/repair-preflight-3584053/) | 9 | 28,928 |
| [repair-strong-3584057](../results/repair-strong-3584057/) | 933 | 19,893,001 |
| [scoped-roofline-matvec](../results/scoped-roofline-matvec/) | 694 | 17,662,650 |
| [source-preflight-3582814](../results/source-preflight-3582814/) | 49 | 188,009 |
| [source_preflight_local_v1](../results/source_preflight_local_v1/) | 17 | 61,154 |

## All archived reports

Older status documents retain submission-time history. Prefer the completed report where one exists. The legacy `evidence_index.json` is historical; the inventory below and the linked round reports cover later work.

- [A100_PILOT_REPORT.md](A100_PILOT_REPORT.md)
- [BROAD_COMPARISON_REPORT.md](BROAD_COMPARISON_REPORT.md)
- [BROAD_COMPARISON_STATUS.md](BROAD_COMPARISON_STATUS.md)
- [BROAD_FOLLOWUPS_REPORT.md](BROAD_FOLLOWUPS_REPORT.md)
- [BROAD_FOLLOWUPS_STATUS.md](BROAD_FOLLOWUPS_STATUS.md)
- [BROADER_TASK_SCREEN_REPORT.md](BROADER_TASK_SCREEN_REPORT.md)
- [BROADER_TASK_SCREEN_STATUS.md](BROADER_TASK_SCREEN_STATUS.md)
- [COMPLEMENTARY_REPAIR_INITIAL_REPORT.md](COMPLEMENTARY_REPAIR_INITIAL_REPORT.md)
- [COMPLEMENTARY_REPAIR_REPORT.md](COMPLEMENTARY_REPAIR_REPORT.md)
- [COMPLEMENTARY_REPAIR_STATUS.md](COMPLEMENTARY_REPAIR_STATUS.md)
- [CONTROL_MATRIX_REPORT.md](CONTROL_MATRIX_REPORT.md)
- [FINAL_REPORT_SYNTHESIS.md](FINAL_REPORT_SYNTHESIS.md)
- [GPU_PILOT_REPORT.md](GPU_PILOT_REPORT.md)
- [IDEA_RECOVERY_REPORT.md](IDEA_RECOVERY_REPORT.md)
- [IDEA_SEARCH_PILOT_REPORT.md](IDEA_SEARCH_PILOT_REPORT.md)
- [INDEPENDENT_IDEAS_REPORT.md](INDEPENDENT_IDEAS_REPORT.md)
- [INDEPENDENT_IDEAS_STATUS.md](INDEPENDENT_IDEAS_STATUS.md)
- [LLM_SMOKE_REPORT.md](LLM_SMOKE_REPORT.md)
- [REPAIR_ROUND_REPORT.md](REPAIR_ROUND_REPORT.md)
- [REPAIR_ROUND_STATUS.md](REPAIR_ROUND_STATUS.md)
- [SCOPED_ROOFLINE_REPORT.md](SCOPED_ROOFLINE_REPORT.md)
- [SOURCE_PILOT_REPORT.md](SOURCE_PILOT_REPORT.md)
- [TASK_SELECTION_IDEA_SEARCH_STATUS.md](TASK_SELECTION_IDEA_SEARCH_STATUS.md)
- [WORK_LOG.md](WORK_LOG.md)

## Integration PRs

- [Code into main: PR #17](https://github.com/Lingxiao-Yang/multi-agent-kernel/pull/17)
- [Evidence into results: PR #18](https://github.com/Lingxiao-Yang/multi-agent-kernel/pull/18)

Both are open for review; neither has been merged.
