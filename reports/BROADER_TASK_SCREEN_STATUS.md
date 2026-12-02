# Broader task screen: completed

Job **3630649** completed in **20m49s** on December 1, 2026 (6:46:02–7:06:51 p.m. Central), with **$0 API spending**.

**One task qualifies after correcting a GPU-name reporting bug: L2/56, GEMM/bias/sigmoid/sum, with 3.481x paired library headroom.** Prefix sum, depthwise convolution and overlapping pooling passed correctness and noise controls but miss the registered headroom threshold. L2/14 fails a fresh-seed numerical check and remains excluded. This screen is not a single/multi comparison.

The original screen output remains unchanged in the archive. Corrected assessments are separate. The fix uses the same name normalization already used by the device gate; it does not change numerical or timing criteria. All 49 executed code hashes were verified, and raw measurements were independently rechecked. The correction passed **248 CPU tests** (15 GPU/upstream tests excluded locally).

Code: `experiment/broader-task-screen`; results: `experiment-results/broader-task-screen`. [Code PR #15](https://github.com/Lingxiao-Yang/multi-agent-kernel/pull/15) and [results PR #16](https://github.com/Lingxiao-Yang/multi-agent-kernel/pull/16).

See the [full report and next steps](BROADER_TASK_SCREEN_REPORT.md), [audited decisions](../results/broader_task_screen_3630649/audit-summary.json), and [step log](../logs/broader_task_screen_steps.jsonl).

Remaining approved API funds: **$3.851918**. No new experiment was submitted during this audit. Next: a matched pilot on L2/56 with longer repair chains and complementary directions available to both arms, plus a zero-API numerical diagnostic for L2/14.
