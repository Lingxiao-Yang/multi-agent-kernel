# Broad single versus multi comparison

This cohort removes library headroom as an eligibility gate, prospectively, before new agent outcomes. It includes six tasks: matrix-vector multiplication (L1/4), matrix multiplication (L1/2), prefix sum (L1/89), depthwise convolution (L1/82), overlapping max pooling (L1/42), and GEMM/bias/sigmoid/sum (L2/56). Correctness, input immutability, pinned runtime/source checks and timing-noise controls remain mandatory. L2/14 remains excluded because its starting implementation fails the numerical gate. Preserve all earlier screen decisions and pilot results.

## Registered matrix

Six tasks × seeds 501/502/503 × two arms = 36 conditions, 18 matched comparisons. Each condition gets two four-attempt chains, eight candidate slots and forty model-call slots: up to 288 candidates and 1,440 calls. Model GPT-4.1-2025-04-14; identical output caps, temperature, task directions and measured feedback in both arms. Arm order alternates by task index plus seed index. Existing information-flow treatment remains: single proposal B sees proposal A; multi proposals are independent within the current attempt. Both still use the same critic, implementation and review stages. This isolates breadth under a consistent treatment; it does not claim to test every possible multiagent architecture.

The proposed ceiling is $1.20 per condition, $43.20 total, with 500,000 tokens per condition. Prior settled incremental usage is $14.126074 across 710 calls. Only $0.690354 remains explicitly authorized. Launching this complete matrix requires $42.509646 additional authorization and an increase of the overall conservative ceiling to $130 (maximum exposure $127.8328636 including the existing $40 reservation). These are spending ceilings, not predictions of actual charges. No paid launch before authorization is recorded. GPU-only verification may proceed independently.

**Approved December 2, 2026:** the user replied "Approve $43.20 round / $130 total". The exact approval and accounting are recorded in `configs/broad_comparison_authorization.json`. The preceding paragraph explains the authorization calculation; it is no longer a pending request.

## Prospective controls

- Require explicit `input_precision='ieee'` on every `tl.dot`, with no `allow_tf32` override. This removes implicit TF32 choices from the new cohort; unchanged output tolerances still apply. It is a declared search-space constraint, not a retroactive rejection of earlier finalists.
- Provide exact compiler error/source context and tested vector reduction/store guidance equally to both arms. Label reviewer interpretations as hypotheses. Record per-kernel CUDA-event timings after warmup when profiling is requested; keep selection based on the original uninstrumented end-to-end timing protocol.
- Run zero-API baseline/evidence controls for all six tasks before paid experiments. Reuse audited historical screen measurements only when source, upstream and hardware/software registrations match; apply the new eligibility rule uniformly. Perform fresh endpoint validation in verification.
- Execute each task as a separate dependent GPU job, containing all three matched seed blocks. No task starts paid inference unless the common verification job passes. Each task owns a disjoint $7.20 allowance; no job shares or resets another task's budget. Preserve partial runs and outstanding reservations. Do not automatically retry.

## Outcomes and explanation

Primary descriptive endpoint: counts of confirmed single wins, confirmed multi wins, unresolved pairs and missing/incomplete pairs across all 18 registered pairs, plus the same counts separately for each task. Confirmation requires all four normalized timing ratios (two orientations × two rounds) beyond 1% in the same direction. Report every pair, not only favorable seeds. Describe task-level median ratios without treating repeated timings as independent searches or treating unresolved as equivalence. These are development tasks, not an untouched generalization benchmark.

Secondary measures: valid-source rate, final-validation failures, baseline fallback rate, final latency versus native/eager/compile, cost, tokens, and search runtime. Compare within each task/seed; do not pool raw latencies across shapes. Compare arm costs despite equal ceilings, because contexts and output lengths can differ.

Mechanism audit: retain all prompts/responses and source hashes; extract proposal-pair textual similarity (explicitly a lexical proxy, not semantic diversity), critic choices/fallbacks, implemented-source AST novelty, error categories, transitions from failed to valid candidates, repeated compiler failures, and new accepted candidates by attempt. Include concrete traces for both successful and failed repairs. Distinguish observed correlations from causal explanations. An unimplemented proposal has no measured performance, so critic regret cannot be inferred from prose alone. If diversity collapses before implementation, a separately registered follow-up should compare two implemented independent proposals with equal-budget sequential implementations.

No PR until the full scheduled round is collected and analyzed. Stop after submitting jobs and saving receipts; report IDs, execution estimates and queue uncertainty, then let the user notify completion.
