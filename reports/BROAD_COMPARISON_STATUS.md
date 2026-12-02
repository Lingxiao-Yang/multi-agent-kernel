# Broad comparison: implemented, submission preparation

Six tasks, three seeds, two arms: 36 conditions and 18 matched pairs. Tasks: L1/4 matvec, L1/2 matmul, L1/89 prefix sum, L1/82 depthwise convolution, L1/42 overlapping pooling, L2/56 GEMM/bias/sigmoid/sum.

Library headroom no longer excludes tasks. Correctness, input immutability, source/runtime provenance and timing noise controls remain. L2/14 is still excluded numerically. The new cohort requires explicit IEEE dot precision, gives both arms exact compiler diagnostics and common repair guidance, and adds diagnostic timing coverage for every launched JIT kernel.

The user approved **$43.20 for this round / $130 overall conservative cap** on December 2. Each of 36 conditions has a separate $1.20 ceiling; six task jobs each own $7.20. Reconcile 710 prior settled calls ($14.126074) before launch. Maximum conservative exposure including the earlier $40 reservation is $127.8328636.

**306 CPU tests passed; 15 GPU/upstream tests excluded locally.** The 27 targeted tests passed, all six baselines pass the new precision constraint, and batch syntax checks passed. GPU verification is still required before inference.

Code branch: `experiment/broad-comparison`. Results branch: `experiment-results/broad-comparison`. No PR before full results. No automatic paid retry or continued polling after submission.

[Design](https://github.com/Lingxiao-Yang/multi-agent-kernel/blob/experiment/broad-comparison/docs/BROAD_COMPARISON.md) ? [Step journal](../logs/broad_comparison_steps.jsonl)
