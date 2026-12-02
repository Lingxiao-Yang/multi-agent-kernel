# Broader task screen

Five new public workloads are registered: prefix sum (L1/89), depthwise convolution (L1/82), overlapping max pooling (L1/42), GEMM/divide/sum/scale (L2/14), and GEMM/bias/sigmoid/sum (L2/56).

Code branch: `experiment/broader-task-screen`, revision `948576831414d3efbc9f0917305ca2212a3d5d74`. Results branch: `experiment-results/broader-task-screen`. Earlier code/results PRs 13/14 were already merged before these branches were created.

Local validation: **242 CPU tests passed; 15 GPU/upstream tests excluded locally**. Python compilation, batch shell syntax, whitespace and static host-policy checks passed. Small irregular-shape GPU checks and full public-shape validation remain pending. No task is qualified yet.

The zero-API screen retains every task passing numerical, provenance and noise gates with at least 1.2x library headroom. All rejected tasks and failed phases are logged. No agent results influence selection. The archived experiments and their numerical tolerances are unchanged; the new cohort adds alternating-sign inputs and five fresh random-seed baseline checks.

API spending for this screen is **$0**; remaining approved API funds stay **$3.851918**. No paid follow-up is launched automatically. After screening, freeze the qualifying task set and a matched comparison with identical model, information, algorithm menu, budgets and symmetric finalist judging. Treat these tasks as development and use a separate unseen cohort for confirmation.

Design: [broader task screen](https://github.com/Lingxiao-Yang/multi-agent-kernel/blob/experiment/broader-task-screen/docs/BROADER_TASK_SCREEN.md). Step log: [broader_task_screen_steps.jsonl](../logs/broader_task_screen_steps.jsonl).

## Submitted job

**Lonestar6 job 3630649**, submitted December 1, 2026 at 6:03:41 p.m. Central. Allocation `ASC26098`, partition `gpu-a100-small`, one A100 node, four-hour wall limit. At submission it was pending for resources with no scheduler start estimate. Estimated execution time is **30–90 minutes after starting**, excluding queue time; compilation or validation may take longer.

Remote work directory: `/scratch/11957/sheep_in_clouds/broader-tasks-20261201`. Outputs will be in `study/`, scheduler logs in `screen-3630649.out` and `.err`. Every worker phase records its own stdout/stderr, and `study/screen.json` will report task eligibility or failure reasons.

An initial pre-submission checksum check rejected a transcribed expected hash before `sbatch` ran. The runtime archive itself matches the original archived SHA-256 (`9d7d48f17062631c75115ff6d52ccde57c9a306ae010e3e2b0c5107db7574a7a`). The correction and both precheck lock records are preserved; only one job was submitted. [Submission receipt](../logs/broader-task-screen-submission/submission.json) and raw scheduler acknowledgment are archived with checksums.

Work stops after submission and publication of the logs. No GPU result or agent advantage is claimed yet.

Draft PRs: [main #15](https://github.com/Lingxiao-Yang/multi-agent-kernel/pull/15), [results #16](https://github.com/Lingxiao-Yang/multi-agent-kernel/pull/16). GPU validation remains pending.
