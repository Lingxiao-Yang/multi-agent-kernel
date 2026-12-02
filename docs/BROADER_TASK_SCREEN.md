# Broader task screen, registered December 1, 2026

The independent-ideas pilot produced one clear single-agent win and three unresolved pairs. Isolation did not ensure different algorithm proposals. This screen expands the task distribution before another agent comparison. It makes **zero API calls** and is not evidence for either agent treatment.

## Frozen workload set

Use the existing pinned KernelBench revision and public input sizes without modification. Task IDs include their level to prevent collisions. Starting kernels use ordinary direct implementations; no artificial work or deliberately inserted slowdowns. FP32 arithmetic is retained; matmul and cuDNN TF32 are disabled.

| Task | Public shape / operation | Algorithm choices worth testing |
|---|---|---|
| Level 1 / 89 | 32768 x 32768 prefix sum | Row scan versus hierarchical scan and carry propagation |
| Level 1 / 82 | 16 x 64 x 512 x 512 depthwise 3x3 convolution | Direct stencil versus spatial reuse |
| Level 1 / 42 | 32 x 64 x 512 x 512 overlapping 4x4 max pooling | Direct windows versus separable max passes |
| Level 2 / 14 | 1024 x 8192 input, 8192 x 8192 weights; GEMM/divide/sum/scale | Materialized or fused partial reduction versus algebraic reassociation |
| Level 2 / 56 | 128 x 32768 input, 32768 x 32768 weights; GEMM/bias/sigmoid/sum | Fused epilogue versus tile-local partial sums and merge |

These directions are hypotheses, not measured improvements. Any later guidance must be identical across the single and multi conditions. In particular, reassociation must satisfy the same numerical tests; it is not permission to reduce precision.

## Gates and artifacts

The separate manifest is `configs/broader_task_screen.json`. Existing experiment registrations remain unchanged. For each task, isolated GPU worker processes run:

1. Native, eager and `torch.compile` correctness and paired timing, using the existing 2610 ms warmup and nine timing samples.
2. Five fresh random seeds plus zeros, constant, large, negative, and alternating-sign inputs. Edge tests compare every output element against chunked FP64 references and check input/parameter immutability. The new alternating-sign test changes every other final-axis input sign; it is a cancellation probe, not exhaustive numerical certification.
3. Twenty two-round self comparisons at the fixed 1.01 improvement threshold.
4. Twenty further two-round self comparisons with a different input seed.

Keep **every** task with all checks passing, at most one false win in each twenty-trial control, and at least 1.2x measured starting-kernel headroom relative to eager or compile. Archive failures and tasks lacking headroom. Do not select using agent performance or relax a tolerance after seeing a failure. A screen with rejected tasks can finish successfully; inspect each row's eligibility and reason.

Small irregular-shape GPU checks run before the full screen. Per-phase logs, source hashes, software/device identity, registration, correctness results, raw timing samples and selection decisions are retained. A failed phase stops that task and preserves its error; other tasks continue. Each phase has a 20-minute timeout; the batch allocation has a four-hour upper limit. Duplicate output directories are rejected. API credentials are neither loaded nor passed to workers.

## Next comparison, after results

Freeze the qualifying set and a new matched-budget registration before inference. Compare single sequential proposals with multi proposals assigned complementary algorithm directions; give single the same direction menu and information. Keep model, candidate/call/token caps, restarts, seeds, and final symmetric timing checks matched. Use longer within-chain repair if affordable, rather than interpreting two attempts as a full test of repair. Report both absolute latency and baseline speedup, all invalid attempts, proposal diversity and selection mistakes.

Treat these five tasks as development after screening; reserve a separate unseen cohort for confirmation. A positive result on selected development tasks alone does not establish a general multi-agent advantage. The screen costs $0 API; remaining authorized API funds are $3.851918 at registration. No new paid run is started by this script.

## Completed screen and metadata correction

Job 3630649 completed in 20m49s. Four tasks passed all GPU phases; L2/14 failed one fresh-seed numerical comparison and remains excluded. The original final assessor incorrectly rejected GPU-name spelling aliases already accepted by the worker device gate. Both checks now use the same case/hyphen normalization, while retaining exact driver/software pins and the within-task UUID check. This is a reporting correction applied to saved measurements; the original screen output is preserved.

After correction, L2/56 qualifies with 3.481x paired library headroom. The three valid Level 1 starts already beat the tested libraries and fall below the registered 1.2x headroom gate. This screen made no model calls and does not measure a single/multi advantage. See the [completed report](https://github.com/Lingxiao-Yang/multi-agent-kernel/blob/experiment-results/broader-task-screen/reports/BROADER_TASK_SCREEN_REPORT.md) for all outcomes and the proposed next pilot.
