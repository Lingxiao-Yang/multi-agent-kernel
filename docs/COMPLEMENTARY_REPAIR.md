# Complementary directions and longer repair chains

This new development round follows the completed five-task screen. L2/56 (GEMM/bias/sigmoid/sum) is the only qualifying task, with 3.481x measured library headroom. Do not pool this round with the older matvec/matmul cohorts or interpret its two seed blocks as general task-level evidence.

## Matched pilot

- Pinned `gpt-4.1-2025-04-14`, temperature 0.7, existing API endpoint and $2/$8 per million input/output token accounting.
- One task; seeds 401 and 402; single sequential proposals and multi independent proposals. Four conditions total. Reverse arm order in the second block.
- Both arms receive **two four-attempt chains** (eight candidates, forty calls per condition). Both use the same chain seeds, full search history, model, system prompts, stage caps and common guidance.
- Every attempt requests two complementary algorithm directions, critiques/selects one, implements it and reviews the measured result. Both arms receive identical direction menus AND assignments. Assignments alternate between proposal A/B on successive attempts. Only single's proposal B sees the current proposal A; multi's B uses a separate context. API calls execute serially; this tests search outcomes, not parallel serving speed.
- Direction A concerns GEMM/epilogue scheduling and fusion; direction B concerns parallel decomposition and intermediate reduction. Nonlinear ordering is explicit: split-K partials must merge before sigmoid. A proposer may explain infeasibility rather than invent an invalid algorithm. Shared measured failures remain available for repair.
- Registered ceilings: **$0.95 per condition, $3.80 total**, with 500,000 tokens per condition. The existing reservation/settlement ledger carries remaining allowances across chains. Unfinished conditions are retained and reported, not retried under a reset allowance. A dollar ceiling cannot guarantee completion of every planned call.
- Reconcile all three previous cohorts before launch: 550 settled calls, $10.964510 session spending, $3.851918 remaining authorized. Conservative prior exposure including the earlier $40 reservation is $81.4712996; maximum after this pilot is $85.2712996. This is not an account billing reconciliation.
- Finalists receive five-seed and FP64 edge validation, followed by two timing orientations with two rounds each. A winner requires all four normalized ratios to exceed the fixed 1% criterion in the same direction. Report library-relative absolute latency, failed attempts, proposal diversity, critic choices, repair trajectories and actual costs.

Shared starting NCU evidence is verified without API credentials before the paid job can run. NCU covers the last kernel, which may be the output reduction; it must not be interpreted as a whole-operation GEMM roofline. Both arms receive this limitation explicitly along with full-operation paired timings and compiler resources. Any gate failure blocks the dependent paid job.

## Separate zero-API numerical diagnosis

L2/14 failed one of 1024 outputs on fresh seed 10001. The diagnostic evaluates the original native kernel and one narrow variant using FP64 arithmetic only in the final output reduction. The GEMM remains IEEE FP32 and output dtype remains FP32.

For all five fresh random seeds and the five existing edge cases, record failing indices, native/eager/FP64 values, allowed error and which result is closer to FP64. Retain the original random eager-reference gate even if a native result is closer to FP64; do not retroactively relax the rule. A variant passing these diagnostic checks still needs a fresh full preflight and noise screen before use as a starting kernel. No L2/14 output influences task selection or spending in this pilot.

## Execution and publication

Submit separate diagnostic and verification GPU jobs, then a paid pilot with `afterok` dependency on verification and automatic cancellation on invalid dependency. Reuse the pinned A100 runtime. Credentials are loaded only by the paid batch stage and are stripped from GPU worker environments. Save all submission receipts, phase logs, raw failures, generated source, model events and accounting ledgers.

Code branch: `experiment/complementary-repair`. Results branch: `experiment-results/complementary-repair`. **Do not open or update PRs for this round until all scheduled results have been collected and analyzed**, per the user's instruction. Stop polling after submission and provide the job IDs and runtime estimates.
