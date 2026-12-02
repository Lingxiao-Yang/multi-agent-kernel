# Five-task screen: job 3630649

**One of five new tasks qualifies for the next agent experiment: KernelBench Level 2 / 56, GEMM + bias + sigmoid + sum.** Four tasks completed all numerical and timing phases. The fifth failed a fresh-seed numerical check. This was a zero-inference screen; it provides no new single-agent versus multiagent result.

Lonestar6 job **3630649** completed successfully (`COMPLETED`, `0:0`) in **20m49s**, December 1, 2026, **6:46:02–7:06:51 p.m. Central**. Executed code: `948576831414d3efbc9f0917305ca2212a3d5d74`. API calls and spending: **0 / $0**. Remaining approved API funds: **$3.851918**.

## Results

| Public task | Native start, ms | Compile, ms | Eager, ms | Paired library headroom | Corrected decision |
|---|---:|---:|---:|---:|---|
| L1/89: prefix sum | 6.260 | 6.640 | 9.562 | 0.943x | Correct, but below 1.2x headroom gate |
| L1/82: depthwise convolution | 2.426 | 4.774 | 4.524 | 0.508x | Correct, but below headroom gate |
| L1/42: overlapping max pooling | 6.124 | 7.379 | 19.213 | 0.819x | Correct, but below headroom gate |
| L2/14: GEMM/divide/sum/scale | 30.754 | 10.810 | 8.098 | 3.894x | Excluded: fresh-seed numerical failure |
| L2/56: GEMM/bias/sigmoid/sum | 61.486 | 18.103 | 18.039 | **3.481x** | **Qualifies** |

Headroom is the maximum of the recorded paired native/eager and native/compile latency ratios. Each comparison has its own native measurements, so dividing the standalone columns may give a different ratio. Headroom is an observed library advantage over the starting implementation, not an achieved agent speedup or an upper bound on possible improvement.

All five tasks passed small irregular-shape smoke checks and initial native/eager/compile correctness. The four completing stress validation passed all ten samples: five random seeds and five edge cases (zeros, constant, large, negative, alternating signs). Edge cases used chunked FP64 references and checked input/parameter immutability. Each of those four tasks had **0/20 false wins in calibration and 0/20 in the second control** at the fixed 1% threshold: 0/160 overall two-round self-comparison trials.

## Corrected reporting error

The original `study/screen.json` reports no eligible tasks. Its final assessor compared GPU names literally: registered `NVIDIA A100 PCIe 40GB` versus actual `NVIDIA A100-PCIE-40GB`. The GPU worker's existing device gate already accepted these as the same name by normalizing case and hyphens. All driver, Torch, Triton, CUDA and within-task GPU UUID checks remain enforced.

The assessor now uses that same normalization. Reassessment of the saved measurements qualifies L2/56 and rejects the other four for the reasons above. **No measurements were rerun or overwritten, and no numerical tolerance, headroom threshold or noise rule changed.** The archive retains the original erroneous decisions; `audit-summary.json` labels the corrected decisions separately.

The reproducible audit loads the original assessor from the executed Git revision to reproduce all original decisions, verifies 49 registered code hashes against that revision, checks task/source provenance, recomputes stored medians and paired ratios, and recounts the self-comparison outcomes. It then applies the corrected assessor. The downloaded archive SHA-256 matches the cluster: `3729bfad252f233955b366b269151af1868a3e63df8a2cd2add61b54cd46be11`.

## Numerical failure: L2/14

The stress worker failed on its first fresh random seed, **10001**, before reaching the FP64 edge tests: **1/1024 output elements** exceeded the registered eager-reference tolerance (`atol=rtol=1e-4`). The maximum absolute error across the output was **0.0029296875**; the log does not identify the failing element or establish whether that element had the maximum error. Later seeds, stress edges and noise controls were not run for this task.

Different FP32 accumulation/reduction orders are a plausible cause, but the saved log cannot establish that explanation or which result is closer to FP64. The large measured headroom does not override this failure. Keep this starting implementation excluded until a separately logged numerical investigation and a fresh validation run succeed. Do not loosen the existing tolerance to admit it.

## Implications and next steps

1. **Use L2/56 for the next matched development pilot.** Compare single sequential proposals with multi proposals assigned complementary algorithm directions. Give single the same direction menu and evidence. Candidate options include GEMM epilogue fusion, tile-local output sums with a merge, and split-K decomposition subject to numerical validation. Measure whether proposals actually differ structurally, which the previous information-isolation pilot often failed to achieve.
2. **Allow repair within each chain.** A concrete next registration could use two four-attempt chains per condition rather than three two-attempt chains, with two seed blocks and the same model/call/token limits in both arms. A proposed $3.80 total pilot ceiling fits the remaining $3.851918 authorization; it is a cap, not a guarantee that every condition will finish. Register the exact allocations and stopping rules before inference. No paid run is submitted in this audit.
3. **Investigate L2/14 using a zero-API diagnostic.** Capture failing indices, eager/native/FP64 values and allowed errors; test a numerically sound baseline repair, then repeat the unchanged full gate in a new artifact directory. This task offers algebraic restructuring opportunities, but it is not currently usable as a matched starting point.
4. **Retain the three valid but ineligible tasks in the report.** Their native starts outperform both tested library implementations. That fails the registered proxy for available headroom; it does not prove further optimization is impossible. A broader criterion based on measured alternative algorithms would require a new prospective screen, applied equally to all tasks, before looking at agent outcomes.

This is a development shortlist of one task, insufficient for a general multiagent-advantage claim. Confirm any later positive result on separate unseen tasks and report absolute latency against library references as well as relative starting-kernel speedup.

## Artifacts

- [Raw screen, worker logs and reproducible audit](../results/broader_task_screen_3630649/)
- [Original screen decisions](../results/broader_task_screen_3630649/study/screen.json)
- [Audited original and corrected decisions](../results/broader_task_screen_3630649/audit-summary.json)
- [Step journal](../logs/broader_task_screen_steps.jsonl)
- [Code PR #15](https://github.com/Lingxiao-Yang/multi-agent-kernel/pull/15) and [results PR #16](https://github.com/Lingxiao-Yang/multi-agent-kernel/pull/16)
