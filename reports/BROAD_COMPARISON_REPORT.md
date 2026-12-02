# Broad single/multi comparison: completed-job analysis

December 2, 2026. Jobs **3632978–3632984**, executed code `40593eee00b8d217cb273330c532fcee53322a35`.

**Multi won 4 matched comparisons, single won 4, 7 were unresolved, and 3 were missing.** Multi won overlapping pooling in all three seed blocks. Single won GEMM/bias/sigmoid/sum in all three. Matmul was mixed. Prefix sum and depthwise convolution retained the starting baseline in both arms. All matvec pairs are missing because four conditions stopped at the conservative token-reservation limit.

The result supports a task-dependent benefit from independent proposals, with a reproducible within-round positive case on pooling. It does not establish an overall multi advantage: single's GEMM improvements were much larger, the tasks are development tasks, and the matvec cohort is incomplete.

## Matched outcomes

| Task | Multi wins | Single wins | Unresolved | Missing | Interpretation |
|---|---:|---:|---:|---:|---|
| Matvec L1/4 | 0 | 0 | 0 | 3 | Token reservations interrupted four conditions |
| Matmul L1/2 | 1 | 1 | 1 | 0 | Seed-dependent |
| Prefix sum L1/89 | 0 | 0 | 3 | 0 | Both arms retained baseline |
| Depthwise convolution L1/82 | 0 | 0 | 3 | 0 | Both arms retained baseline |
| Overlapping pooling L1/42 | 3 | 0 | 0 | 0 | Consistent multi wins within this round |
| GEMM/bias/sigmoid/sum L2/56 | 0 | 3 | 0 | 0 | Consistent single wins within this round |
| **Total** | **4** | **4** | **7** | **3** | **15 of 18 planned pairs available** |

Each direct comparison uses both source orientations, with an initial and confirmation measurement in each orientation. A winner requires all four normalized ratios to exceed the registered 1% margin in the same direction. Unresolved is not statistical equivalence. Four timing measurements are not four independent agent searches.

Ratios below are the median of `single latency / multi latency`. For multi wins, latency reduction is `1 - 1/ratio`; for single wins, it is `1 - ratio`.

| Task | Seed 501 | Seed 502 | Seed 503 |
|---|---|---|---|
| Matvec | Missing | Missing | Missing |
| Matmul | Multi: 1.02077, **2.03%** lower latency | Single: 0.92179, **7.82%** lower | Unresolved: 1.01442 |
| Prefix sum | Unresolved: 1.00024 | Unresolved: 1.00016 | Unresolved: 1.00016 |
| Depthwise convolution | Unresolved: 1.00000 | Unresolved: 0.99979 | Unresolved: 1.00000 |
| Overlapping pooling | Multi: 1.07183, **6.70%** lower | Multi: 1.02574, **2.51%** lower | Multi: 1.02642, **2.57%** lower |
| GEMM/bias/sigmoid/sum | Single: 0.61280, **38.72%** lower | Single: 0.93191, **6.81%** lower | Single: 0.61860, **38.14%** lower |

Matmul seed 503 remains unresolved because one of its four ratios is only 1.00782, even though its median favors multi. We retain the registered rule. The descriptive geometric mean ratio over the 15 available pairs is **0.93764**, favoring single by about **6.24%** in normalized latency. This equally weights each available task/seed pair, excludes missing matvec pairs, and is not a confidence interval or population estimate. Equal win counts therefore do not imply equal performance.

![All paired outcomes and detail near parity](../results/broad_comparison_3632978/paired_comparison.png)

## What was actually compared

Six frozen tasks, three seeds (501–503), two arms, two four-attempt chains per condition: eight candidate slots and 40 model-call slots per arm/seed. Both arms use `gpt-4.1-2025-04-14`, the same two optimization directions, critic, implementer, reviewer, measured history, precision rule, and dollar/call/token ceilings. Arm execution order alternates.

The intervention is narrow: **single proposal B sees current proposal A; multi proposal B is independent of A**. Both proposals go to one critic, which selects one idea for implementation. This is not a comparison against every multiagent architecture, nor does it test separate persistent implementers or concurrent GPU search. Independence can produce useful alternatives, but only one idea is executed per attempt; the experiment does not observe the performance of unselected ideas.

Library headroom was removed as an exclusion criterion, so all six tasks entered after passing numerical, provenance and noise controls. L2/14 remained excluded for numerical failure. Explicit IEEE `tl.dot` precision and common compiler diagnostics remove specific weaknesses of earlier cohorts. This rule does not constitute a universal proof of identical arithmetic for every possible source rewrite. Historical cohorts used different protocols and are not pooled into this round's headline.

## Mechanism evidence

### Pooling: a real positive case, with a modest source rewrite

All three multi endpoints explicitly write the 16 masked loads and maximum operations for the 4×4 window. They preserve the baseline's block size of 256. All three single endpoints are the original baseline. Multi produced **18/24 valid candidate evaluations**, versus **14/24** for single, with fewer static rejections (2 versus 6).

The selected multi winners are seed 501 chain 0 attempt 3, seed 502 chain 0 attempt 4, and seed 503 chain 0 attempt 3. Their proposal and repair records describe replacing unsupported constructs with explicit operations. This is source-code search rather than selection among predefined configuration flags, but it is a local unrolling rewrite, not discovery of a new pooling algorithm.

The source change and speedup are observed. A claim that runtime loop overhead caused the gain remains a hypothesis: Triton may already transform constant loops, and no compiled-IR comparison or controlled unrolling ablation has yet been run. The 2.5–6.7% advantage merits independent timing replay before a strong performance claim.

One revealing trace is seed 503 attempt 2: `pool_unrolled` lacked `@triton.jit`. The next proposal explained the error as a requirement for exactly one JIT kernel, which is not the actual general rule. Repair nevertheless produced a valid winner. Even with shared compiler facts, model diagnoses can be incorrect; the report uses harness errors and inspected source as evidence, not the reviewer's explanation alone.

### Fused GEMM: compilation losses and implementation choices

Single wins all three seeds, but the failures differ:

| Seed | Single endpoint | Multi endpoint | Evidence |
|---|---|---|---|
| 501 | Original two-stage structure, tiles 64×128×64, 8 warps | Baseline fallback | Single has 4/8 valid candidates; multi only 1/8, with compiler/indexing errors |
| 502 | Tile-local sigmoid and partial sums, then merge; 64×128×32, 4 warps | Fused partial sums with atomic output accumulation; 32×256×32, 4 warps | Both implement structural changes; single is 6.81% faster in direct comparison |
| 503 | Original two-stage structure, tiles 64×128×32, 4 warps | Tile-local partial sums and merge; 32×256×32, 8 warps | Multi has 6/8 valid candidates versus single's 5/8, but single is 38.14% faster |

Thus compilation failure explains part of seed 501, but cannot explain every loss. Successful structural fusion does not guarantee the fastest kernel. Tiling, register pressure, occupancy, workspace and atomic costs are plausible contributors; their separate causal effects require controlled ablations.

The baseline's diagnostic per-kernel timing is particularly useful: GEMM accounts for **61.292 ms**, versus **0.0174 ms** for the separate reduction, or roughly **99.97%** of the instrumented launch time. NCU counters cover only the final reduction kernel. It would be incorrect to diagnose the entire operation from those reduction counters. Removing the reduction launch alone cannot explain a large speedup; changing GEMM efficiency can. These instrumented figures are diagnostic, not the uninstrumented timings used to choose winners.

Two of the three single winners primarily change tiling rather than the algorithm. Multi's more ambitious fusion does not earn extra credit if it is slower. The six final GEMM endpoints also remain slower than their measured eager/compiled library references: relative arm wins are not claims of beating the library.

### Prefix sum and depthwise convolution: unresolved search failures

| Task / arm | Valid candidates | Static rejections | Failure-to-valid transitions | Consecutive repeated error categories |
|---|---:|---:|---:|---:|
| Prefix sum / single | 10/24 | 1 | 3 | 4 |
| Prefix sum / multi | 4/24 | 13 | 2 | 8 |
| Depthwise conv / single | 3/24 | 10 | 1 | 8 |
| Depthwise conv / multi | 0/24 | 15 | 0 | 11 |

Static rejections often involve device assignments to indexed expressions. Depthwise multi also calls wrapper `weight.reshape` or `.contiguous`, which the current source policy rejects. These are real APIs; a policy rejection is not proof of a nonexistent API or a compiler failure. This exposes a mismatch between some model proposals and the accepted source language. Multi repeats more error categories on these tasks, but that association alone does not prove independence caused the repetition.

No improvement survives final selection in either arm. Baseline fallbacks are part of the method's outcome and remain in the comparison; they should not be presented as successful optimized kernels that happened to tie.

## Completion and accounting

Verification job 3632978 passed all six positive/negative controls. Five task jobs completed normally. Matvec job 3632979 exited 2 for an incomplete cohort; it was not a scheduler timeout. All seven jobs are terminal and all downloaded scheduler stderr files are empty.

| Task job | Task | Runtime | Settled API cost | Condition completion |
|---|---|---|---:|---:|
| 3632979 | Matvec | 44m00s | $6.094160 | 2/6 |
| 3632980 | Matmul | 41m13s | $4.644134 | 6/6 |
| 3632981 | Prefix sum | 34m43s | $4.490946 | 6/6 |
| 3632982 | Depthwise conv | 28m49s | $4.690612 | 6/6 |
| 3632983 | Pooling | 39m12s | $4.610660 | 6/6 |
| 3632984 | GEMM/bias/sigmoid/sum | 47m44s | $4.966992 | 6/6 |
| **Total** | | | **$29.497504** | **32/36** |

There are **1,433 settled calls**, **72 SQLite ledgers**, **285 candidate history records**, and **zero pending charges**. The original ceiling was $43.20, leaving **$13.702496 of that ceiling unused**. Conservative overall exposure becomes **$114.1303676 / $130**, including the pre-existing $40 reservation; this is not a claim that $114.13 has actually been billed. No API calls or new GPU jobs were launched during this analysis.

Matvec seed 501 multi, seed 502 both arms, and seed 503 multi stopped on the fourth attempt of the second chain with `condition_token_reservation`. Conservative input reservation uses UTF-8 bytes plus the output allowance, and could not fit within the remaining 500,000-token condition allowance as prompts grew. Actual token usage was below 500,000, and all four dollar costs were below $1.20. Three stopped before the final implementation and one before its review. The outer summary's generic incomplete-history error is supplemented by the underlying chain stop reason in the audit. These are missing pairs, not multi losses. Neither partial endpoints nor the two completed single endpoints are substituted into a supposedly complete matched experiment.

## Artifact integrity and reproducibility

The transfer contains **4,456 original files**, including raw prompts/responses, candidate source, numerical validation, paired timing results, compiler/profile records, ledgers and scheduler logs. Archive SHA-256: `16af48bf511fa08919a08b0933a25fed8f58a86cef1b17ab760184d85b1b29b6`. Binary compiler caches and `.ncu-rep` files were excluded; parsed NCU evidence is retained. Original downloaded records are preserved byte-for-byte.

The local audit verifies the 61 registered code hashes against the executed Git revision, raw file hashes, registered outcome analysis, mechanism catalog, ledger/model/token/cost consistency, endpoint validation and IEEE dot calls. An initial Windows Python 3.10 reproduction differed in floating summation of the dollar total and in Python-version-dependent AST hashes. The final audit uses Python 3.12, matching the experiment's AST format; raw analysis files are restored after reproduction. These differences are recorded rather than silently replacing cluster records.

Links: [registered analysis](../results/broad_comparison_3632978/study/analysis.json), [all proposal/critic/repair traces](../results/broad_comparison_3632978/study/mechanism-catalog.json), [local audit](../results/broad_comparison_3632978/audit.json), [reproduction script](../results/broad_comparison_3632978/audit_results.py), [raw manifest](../results/broad_comparison_3632978/raw_manifest.json), [step journal](../logs/broad_comparison_steps.jsonl), [figure PDF](../results/broad_comparison_3632978/paired_comparison.pdf).

Reproduce from a checkout with the executed code revision available: `python3.12 results/broad_comparison_3632978/audit_results.py --repo .`. Add `--archive tmp/broad-completed.tar.xz` if the original transfer archive is available. Plot regeneration uses `plot_results.py` and matplotlib. This is an offline audit; it does not rerun GPU measurements or inference.

## Proposed next experiments

1. **Repair completeness first.** Preregister a replacement matvec cohort for both arms and all three seeds with sufficient token reservation or bounded prompt history, retaining the same call/attempt comparison and an explicit dollar ceiling. Preserve this incomplete cohort separately. Do not reset existing ledgers or selectively retry only the interrupted multi searches.
2. **Validate the positive and negative mechanisms without new model calls.** Replay all frozen pooling and GEMM endpoints on a fresh GPU allocation with randomized order and repeated sessions. Inspect compiled code for pooling; compare original loops, static unrolling and explicit loads with launch settings held fixed. For GEMM, cross tiling with full-intermediate versus partial-sum/atomic designs to separate fusion from tiling effects. Include correctness checks and the same precision contract.
3. **Test the architecture bottleneck prospectively.** Compare critic-before-implementation with independently implemented proposals followed by measured selection. Match total implementation/evaluation and dollar budgets across arms. This directly tests whether useful diversity is being discarded before executable evidence exists, rather than merely sampling more unimplemented ideas.
4. **Make the search contract learnable in both arms.** Add identical short examples for legal scan/convolution constructions and explicit wrapper restrictions. Separate policy, syntax, compiler, numerical and timing failures. If source-policy support changes, version it and rerun both arms; do not reclassify this cohort after the fact.

These are proposed follow-ups, not submitted jobs. All outcomes, including pooling wins, large single GEMM wins, baseline fallbacks and missing matvec pairs, remain in the report. No PR was opened during retrieval and analysis.
