# Complementary-repair initial jobs: diagnostic complete, pilot blocked

There are **no new single/multi comparison results**. The zero-API diagnostic completed, GPU verification timed out in NCU, and Slurm canceled the dependent paid pilot before execution. **New inference calls: 0; API spending: $0.** The $3.80 pilot ceiling remains available within the existing $3.851918 authorization.

| Job | Outcome | Runtime | December 1, 2026, Central time |
|---|---|---|---|
| 3631419: numerical diagnostic | Completed, exit 0:0 | 37 seconds | 11:14:16–11:14:53 p.m. |
| 3631420: GPU/evidence verification | Failed, exit 1:0 | 5m35s | 11:15:03–11:20:38 p.m. |
| 3631421: paid pilot | Canceled before starting | 0 seconds | Cancellation recorded 11:20:53 p.m. |

Executed revision: `8d3e3747b27187e07420ee6d7ba6b5ca0152c13d`. The archive matches the cluster SHA-256 `bbdc711151ac3c9984f99337739a49df7a6091e4a985ef7b112a9c75ba1fa233`. The audit verifies all 53 registered code hashes, both diagnostic source hashes, all 20 sample records, and absence of a pilot lock or inference ledger. Raw failed records are preserved.

## Numerical diagnostic: L2/14 remains excluded

Each version was checked on five fresh random seeds and five edge samples, 1024 outputs per sample. The only implementation change in the second version is FP64 arithmetic in the final output reduction; the GEMM and output dtype remain FP32.

| Sample | Original failing elements | FP64 final-reduction failing elements |
|---|---:|---:|
| Random seed 10001 | 1 | 0 |
| Random seed 10002 | 6 | 4 |
| Random seed 10003 | 1 | 0 |
| Random seed 10004 | 1 | 1 |
| Random seed 10005 | 2 | 1 |
| Zeros, constant, large, negative | 0 each | 0 each |
| Alternating signs | 1 | 1 |
| **Total / 10,240 tested elements** | **12** | **7** |

Both versions fail the unchanged registered gate. Among rejected elements, the native value is closer to FP64 than eager for 7/12 original and 5/7 modified outputs. This demonstrates that an eager-reference rejection does not always identify the less accurate value; it does not permit retrospectively changing the acceptance rule. Both versions also retain an alternating-sign failure under the FP64 edge gate. Final-reduction precision alone is insufficient to admit this task.

For the original seed-10001 failure at index 755: native = -8.839324951171875, eager = -8.84033203125, FP64 = -8.839937723711614. Here eager is closer to FP64. The native/eager difference is about 0.00100708 versus an eager tolerance of about 0.00098403. Full values, tolerances and errors for every rejected element are archived in the diagnostic JSON.

## Verification failure and recovery

NCU timed out after 300 seconds. Its CSV contained only the process-connection line and no measurements. The previous wrapper enables profiling from process start, constructs parameters using heuristics, and guesses warmup by skipping three launches. The saved trace does not locate the precise internal stall, so these observations are a failure diagnosis, not proof of one specific root cause.

Recovery replaces that capture path with the judge's exact CUDA input/parameter binding, three unprofiled warmups, and an explicit `cudaProfilerStart/Stop` window around one native invocation. NCU uses `--profile-from-start=off`, retains the same metrics and final-kernel selection, and logs each stage. Its 300-second timeout now terminates the entire profiler process group. Both baseline and candidate profiling use the same corrected path. See [NVIDIA's profiler capture controls](https://docs.nvidia.com/nsight-compute/NsightComputeCli/#profile).

The paid design is unchanged: L2/56, the same source baseline, model, seeds, directions, chain lengths, stage caps, numerical/timing gates and $3.80 total ceiling. A new verification job must pass before another dependent pilot can start. Recovery rechecks that this predecessor failed before any inference and reconciles the same 550 previously settled calls. The completed diagnostic will not be rerun.

No PR will be opened or updated for this round while the comparison results remain incomplete.

## Artifacts

- [Raw records and reproducible audit](../results/complementary_initial_3631419/)
- [Diagnostic summary](../results/complementary_initial_3631419/audit-summary.json)
- [Full per-element diagnostic](../results/complementary_initial_3631419/diagnosis/diagnosis.json)
- [Verification traceback](../results/complementary_initial_3631419/complementary-3631420.err)
- [Round status and recovery submission](COMPLEMENTARY_REPAIR_STATUS.md)
