# Final report synthesis

## Main finding

Independent proposals have task-dependent value in this budget-matched Triton
optimization study. They consistently help overlapping pooling, sometimes help
matvec, and lose to sequential proposals on the tested fused GEMM task. The
completed comparison contains **5 multi wins, 6 single wins and 7 unresolved**
task/seed pairs when the separately registered matvec recovery is included.
This is not evidence of a general multiagent advantage or disadvantage.

| Task | Multi wins | Single wins | Unresolved |
|---|---:|---:|---:|
| Matvec replacement cohort | 1 | 2 | 0 |
| Matmul | 1 | 1 | 1 |
| Prefix sum | 0 | 0 | 3 |
| Depthwise convolution | 0 | 0 | 3 |
| Overlapping pooling | 3 | 0 | 0 |
| GEMM/bias/sigmoid/sum | 0 | 3 | 0 |

## Scope and interpretation

The final intervention is whether proposal B sees proposal A. Both arms use the
same model, directions, critic, implementer, reviewer, measured feedback, and
two four-attempt chains. One critic selects an idea before implementation. This
is narrower than independently implemented multiagent search with measured
selection. Earlier role-based and predefined-transform pilots test different
interventions and must be presented separately.

Five tasks have three complete seed pairs from the broad cohort. Its matvec
searches hit a token-reservation limit, so both arms and all three seeds were
rerun in a separate cohort with larger matched token/dollar ceilings. Preserve
the original missing pairs; label the combined table as a descriptive synthesis.
The 1% winner rule requires agreement across both orientations and confirmation
measurements. Unresolved pairs are not equivalence claims. Baseline fallbacks
remain outcomes of the search. The tasks were used during development, not held out.

## Evidence to emphasize

- Pooling multi wins reduce latency about 2.5â€“6.7% in the broad round. Frozen
  endpoints reproduce in two later sessions. Static-unroll ablation improves
  latency about 6.2â€“6.4%, supporting a useful local source rewrite.
- GEMM single wins reduce latency about 6.8â€“38.7%. Controlled ablations show
  34â€“39% gains from the better tile/warp configuration; fusion has smaller,
  configuration-dependent effects. Structural complexity alone does not predict
  performance. These endpoints do not beat the measured library references.
- Matvec recovery yields two single wins (20.1%, 67.0% lower latency) and one
  multi win (12.2% lower). Compilation/selection failures explain some losses;
  the multi winner demonstrates a successful two-stage reduction implementation.
- Prefix sum and depthwise convolution retain baselines in both arms. Discuss
  source-policy, compiler and repair difficulties separately from timing ties.
- Both replay allocations used the same physical GPU at different times. These
  are session replications, not independent-device or new-search replications.

## Suggested report organization

1. Research question: when do independent proposals help under a fixed search budget?
2. System: full-source generation, common correctness/precision policy, measured
   feedback, budgets, finalist revalidation and symmetric comparisons.
3. Experimental development: engineering pilots, role comparisons, task screening,
   precision corrections, broad comparison and separately registered recovery.
4. Results: task/seed outcomes, latency effects, valid-candidate/fallback rates,
   costs, missing data and replicated endpoint measurements.
5. Mechanisms: pooling unrolling, GEMM configuration/fusion interaction, failed
   reduction repairs, and limitations of selecting proposals before execution.
6. Limitations and future work: small development-task sample, same model/device,
   unequal ceilings across cohorts, restrictive source policy, and prospective
   implement-before-selection experiments under matched budgets.

## Where the evidence lives

Code belongs on `main`; raw artifacts and reports belong on `results`.
Start with the [results report index](https://github.com/Lingxiao-Yang/multi-agent-kernel/blob/results/reports/FINAL_REPORT_INDEX.md),
then the broad comparison and follow-up reports. The index inventories every
artifact directory and report, including failed and engineering-only runs.

Executed revisions remain pinned in each registration; the final integration
commit is not the revision that produced historical measurements. To reproduce
the broad offline audit use Python 3.12 and `audit_results.py` in its artifact
directory. Follow-up audit runs from the code checkout with the result artifacts
available. These audit scripts do not rerun model inference or GPU measurements.

Broad round plus recovery settled **$35.903610**. Conservative overall exposure
is **$120.5364736 / $130**, including an older $40 reservation, so it is not an
actual-billing total. The original round has **$7.296390** of its ceiling unused.
No pending calls remain in the audited broad and follow-up cohorts. No further
experiment is claimed or required to describe the current findings honestly.
