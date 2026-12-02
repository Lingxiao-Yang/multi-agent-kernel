# Complementary directions and longer repairs: completed pilot

**One confirmed single-agent win, one unresolved comparison, and no confirmed multiagent win.** All four searches completed: 32 candidate attempts, 160 settled model calls, and **$3.161564** API spending. The fixed output checks passed for every selected endpoint. The large single-agent win also changes the matrix-multiply precision setting, so its gain cannot be attributed to fusion alone.

## Completion and accounting

| Job | Result | Runtime | December 2, 2026, Central time |
|---|---|---|---|
| 3631612: scoped-profile verification | Completed, exit 0:0 | 1m46s | 01:24:24–01:26:10 |
| 3631613: matched pilot | Completed, exit 0:0 | 42m35s | 01:30:39–02:13:14 |

Executed code: `6582add5491620fa7bf07e458e7375c9bafb0b9b`. The scoped NCU fix passed both the positive evidence control and the negative control that must reject missing evidence before inference. Scheduler stderr is empty for both jobs.

The archive contains 530 raw files (224,028 compressed bytes), SHA-256 `6043d9e8b622580ebf4c3ea363d7ddf9e387786aee1f9fd486ca90cac0168722`. The offline audit checks 54 registered code hashes, eight SQLite ledgers against all 160 request/response token records, stage order, model snapshot, prompt direction rotation, single-only visibility of proposal A to proposal B, retained repair history, endpoint source hashes, and the four direct timing ratios per seed. All calls settled; outstanding reservations are **$0**. Every condition stayed below $0.95 and 500,000 tokens. No search stopped for budget.

Remaining explicitly approved incremental allowance: **$0.690354**. Conservative project exposure is **$84.6328636**, including the pre-existing $40 reservation; this is not a claim of $84.63 in actual provider charges. The original failed attempt incurred $0; this recovery consumed the same reserved pilot allowance. No new inference or jobs were launched during this analysis.

## Matched outcomes

Task: KernelBench L2/56, GEMM → bias → sigmoid → row sum. Each condition used two independent chains of four attempts (eight candidate slots and forty model calls). Both arms received the same two complementary direction assignments, swapped on alternate attempts. The only treatment difference is whether proposal B sees proposal A in the same attempt. Both use the same critic, implementer, reviewer, history, evidence and budget limits. This is an information-flow comparison, not a comparison of concurrent GPU execution.

| Seed | Arm | Valid search candidates | Final candidate | Speedup vs native start | Cost |
|---|---|---:|---|---:|---:|
| 401 | Single | 5/8 | Chain 0, attempt 2 | 12.969× | $0.880734 |
| 401 | Multi | 4/8 | Original baseline retained | 1.000× | $0.777222 |
| 402 | Single | 2/8 | Chain 0, attempt 4 | 2.582× | $0.760286 |
| 402 | Multi | 2/8 | Chain 0, attempt 4 | 2.649× | $0.743322 |

The table's baseline speedups are separate endpoint measurements. **Use the direct, symmetric comparison below to judge the arms**, not a ratio of separately measured speedups or latencies.

| Seed | Four direct single/multi latency ratios | Registered conclusion |
|---|---|---|
| 401 | 0.07716, 0.07724, 0.07689, 0.07584 | Single wins in all four rounds; median ratio 0.07703, about 92.3% lower latency |
| 402 | 1.04188, 0.97477, 1.01585, 1.01391 | Unresolved: direction changes across rounds |

Ratios below 1 favor single. Confirmation requires all four rounds to exceed the registered 1% margin in one direction. Seed 402's median mildly favors multi, but one round favors single: it is **not a confirmed multi win**. The four timing rounds are repeated measurements of one endpoint pair, not four independent searches. Two seeds on one selected development task do not establish population-level superiority.

Only single/401 beat the library endpoints: 4.135× versus eager and 4.117× versus compile in its paired library measurements. The other three endpoints remained slower than the corresponding library measurements.

## What the source and repair histories show

1. **There is real algorithmic search.** Single/401 replaced the full `(128, 32768)` intermediate with tile-local post-sigmoid sums and a final merge. With `BN=64`, the partial buffer is `(128, 512)`, 64 times fewer elements. Attempt 2 then changed `BM` from 32 to 64. Its gain is not merely a predefined-parameter sweep, although later steps include tuning.
2. **Precision is a material confound.** Both single finalists call `tl.dot` without `input_precision`; the baseline and both multi finalists explicitly specify `input_precision='ieee'`. [Triton's documentation](https://triton-lang.org/main/python-api/generated/triton.language.dot.html) gives TF32 as the NVIDIA default for FP32 inputs. The saved sources establish the setting difference; the archive does not contain GEMM assembly proving the exact executed instructions. A controlled precision ablation is needed to separate algorithm and arithmetic effects. Do not retrospectively remove these endpoints: the registered acceptance rule was output accuracy, which they passed.
3. **Passing the output tolerance does not mean equal error.** Each finalist passed five fresh random seeds plus five edge cases, with all inputs unchanged. Single/401's maximum random absolute error is 0.03515625 and maximum edge error 0.124896; the retained IEEE baseline's corresponding values are 0.00390625 and 0.002435. The sum has large output magnitude, so relative tolerance admits these differences. These are within the registered gate, but unsuitable evidence for a precision-preserving optimization claim without qualification.
4. **More attempts sometimes repair a failure, but also propagate mistakes.** Each arm has two immediate failure-to-valid transitions across its four chains. Single/402 obtains its selected endpoint only on attempt 4. Conversely, multi/402 chain 1 fails compilation in all four attempts. Overall: single 7/16 valid, 6 compile errors, 2 runtime errors and 1 unchanged submission; multi 6/16 valid, 9 compile errors and 1 static rejection. No candidate was rejected numerically during search in this round.
5. **The critic/reviewer can amplify an incorrect diagnosis.** In multi/402 chain 1, the first traceback points to `offs_m[i]`, but the reviewer blames `tl.sum(acc, axis=1)`. The next critic endorses replacing that valid reduction with elementwise loops, producing further indexing failures. In multi/401 chain 0, a repair replaces nonexistent `tl.grouped_reduce` with nonexistent `tl.shared_memory`. Repeated model calls are not independent chances when their shared history contains misleading conclusions.
6. **The profiling-scope warning was not enough.** Multi/401's critic calls the final reduction the proven main bottleneck using last-kernel NCU counters; multi/402 makes similar whole-operation claims. The shared prompt explicitly warned that these counters do not describe GEMM. This is visible reasoning misuse, not evidence that the final reduction dominates total time. Per-kernel duration coverage should accompany the metrics.
7. **Independent ideas still converge before execution.** Both proposals see the same history and assigned menu, and a single critic selects only one implementation. In multi/402 chain 1 attempt 2, the critic describes the two proposals as nearly identical. The current design can discard useful diversity before any candidate is measured; it does not test two independently implemented solutions against each other.

These mechanisms are hypotheses supported by specific traces, not causal estimates from two seeds. Both arms have failures, and the validity-rate difference is only one candidate.

## Next steps, in order

1. **Run a zero-API precision ablation before another search.** Freeze the four archived finalists and the baseline. For each distinct source, measure explicit IEEE and explicit TF32 versions that differ only in the `tl.dot` precision keyword. Record compiled precision evidence, all ten unchanged correctness checks, and symmetric paired timings. Keep original outcomes intact and label this as a post-hoc diagnostic. Compare each algorithm at matched precision; report failing variants rather than loosening tolerances.
2. **Improve shared evidence for both arms.** Attach the exact failing expression and short source context to compiler feedback, distinguish model diagnosis from harness facts, and supply minimal tested examples for vectorized reductions/stores. Record the duration of every kernel in the operation so the critic can see what fraction of runtime the last-kernel NCU counters represent. Validate these changes on archived failures before spending on new searches.
3. **Test diversity at the executable-candidate stage.** Preregister a comparison in which multi implements two independent proposals before measured selection, while single gets two sequential implementation opportunities with the same candidate, call and dollar ceilings. Retain measured winners; use prose criticism for feedback rather than discarding all but one idea before execution. Use separate, matched repair budgets. This changes the multiagent mechanism and must form a new cohort, not be pooled with this round.
4. **Expand only after the diagnostic and protocol checks.** Keep L2/56 as development evidence; independently screen additional tasks for correctness, numerical robustness and measured headroom before seeing agent outcomes. Freeze task selection, seed blocks and a stopping rule before paid runs. Do not keep sampling only favorable tasks/seeds until multi wins. L2/14 remains excluded by the earlier numerical diagnostic.

Only $0.690354 of the current incremental authorization remains. Any larger paid cohort needs a concrete cost proposal and further authorization; the $100 overall ceiling alone is not an unused incremental allowance. The GPU-only diagnostic does not spend API credits.

## Reproduction and artifacts

From the code checkout at the executed revision, with this results directory present:

```powershell
.venv/Scripts/python.exe -B -m results.complementary_recovery_3631613.analyze_completed results/complementary_recovery_3631613
```

- [Audit summary and exact costs](../results/complementary_recovery_3631613/audit-summary.json)
- [All 32 candidate outcomes and precision annotations](../results/complementary_recovery_3631613/candidate-audit.json)
- [Raw study, prompts, responses, SQLite ledgers and GPU records](../results/complementary_recovery_3631613/study/)
- [Seed 401 symmetric comparison](../results/complementary_recovery_3631613/study/campaign/case-56-seed-401/direct/summary.json)
- [Seed 402 symmetric comparison](../results/complementary_recovery_3631613/study/campaign/case-56-seed-402/direct/summary.json)
- [Step journal](../logs/complementary_repair_steps.jsonl)

No PR was opened or updated during this analysis. The complete round is now collected and audited on the existing results branch; further experiments will be separate from this preserved cohort.
