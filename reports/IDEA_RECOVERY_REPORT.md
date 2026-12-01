# Corrected idea-search pilot — audit, 2026-11-30

**Seven of eight conditions completed. Available direct role comparisons
favor single-agent search; this run does not demonstrate a multiagent advantage.**
The original hardware-evidence bug is resolved. Both positive and negative GPU
controls passed with zero API calls. The remaining incomplete condition failed
the fixed stage-sequence audit after malformed model output.

## Execution and budget

| Job | Outcome | Elapsed | Start / end, November 30 (Central) |
|---|---|---|---|
| 3628137, verification | COMPLETED, 0:0 | 3m01s | 22:05:21 / 22:08:22 |
| 3628138, pilot | FAILED, 1:0 | 61m32s | 22:08:35 / 23:10:07 |

The inner pilot returned exit 2 for an incomplete cohort; its subprocess
wrapper propagated exit 1. This is not a lost allocation or a model billing
failure. Actual start was earlier than the submission-time queue estimate.

Executed revision: `fd41032ebb02e15b33c3c0b7b838a8e4a43670a1`.
The original screen was reused after all six source/task/runtime/hash checks.
Two tasks, one seed block (201), GPT-4.1-2025-04-14, six candidate slots and
24 calls per condition, shared guidance, and $1 ceilings were retained.

- **15 underlying chains, 46 attempts, 45 implementation requests, 182 API calls.**
- **$4.055948** committed and completed ledger cost, with zero unsettled requests.
- Previous failed cohort: $2.76048. Combined incremental spend: **$6.816428**.
- Remaining from the explicitly approved $10.76048: **$3.944052**.
- Conservative exposure including older reservations: **$77.3232176**, not a
  provider billing reconciliation.
- No new paid job was submitted during this audit.

## Condition endpoints

Speedups below come from each condition's fresh finalist validation against
its own starting kernel. Use the direct pairs below for treatment comparisons;
dividing independent baseline ratios is not the same measurement.

| Task | Condition | Status | Attempts / calls | Final speedup | API cost |
|---|---|---|---:|---:|---:|
| Matvec | Single chain | Complete | 6 / 24 | 3.2067x | $0.751576 |
| Matvec | Multi chain | Complete | 6 / 24 | 3.0290x | $0.771934 |
| Matvec | Single portfolio | Interrupted | 4 / 14 | — | $0.282648 |
| Matvec | Multi portfolio | Complete | 6 / 24 | 3.2139x | $0.549666 |
| Matmul | Single chain | Complete | 6 / 24 | 1.2431x | $0.480982 |
| Matmul | Multi chain | Complete | 6 / 24 | 1.0318x | $0.488910 |
| Matmul | Single portfolio | Complete | 6 / 24 | 1.2513x | $0.359088 |
| Matmul | Multi portfolio | Complete | 6 / 24 | 1.2244x | $0.371144 |

Across all attempted slots: 26 candidate results `ok`, eight compile errors,
six incorrect outputs, five static rejections, and one malformed proposal.
An `ok` result alone does not indicate a confirmed speed improvement.

## Direct finalist comparisons

Percentages are **lower latency**, calculated from the first paired medians.
They are descriptive effects on these tasks, not confidence intervals or
estimates across independent experiment seeds.

| Task | Contrast | Observed lower latency | Confirmation available |
|---|---|---|---|
| Matvec | Single chain vs multi chain | Single, **4.97%** | Yes, second round |
| Matmul | Single chain vs multi chain | Single, **17.24%** | Yes, second round |
| Matmul | Single portfolio vs multi portfolio | Single, **3.28%** | Yes, second round |
| Matvec | Multi chain vs multi portfolio | Portfolio, **6.33%** | First round only |
| Matmul | Multi chain vs multi portfolio | Portfolio, **14.63%** | First round only |
| Matmul | Single chain vs single portfolio | Portfolio, **0.13%** | Below 1% threshold |

The two comparisons requiring matvec single-portfolio are missing and remain
missing. The existing judge only requests confirmation when the left endpoint
wins. Therefore the observed multi-portfolio improvements lack independent
reverse-direction confirmation; `confirmed=False` is not proof that the
right endpoint lost. No population claim is warranted from one seed block.
Nine timing samples are repeated measurements of one finalist, not nine
independent searches.

## What changed beyond parameter tuning

The multi-portfolio matvec finalist implements **two-pass split-K**: one Triton
kernel produces partial dot products over row/K tiles, and a second reduces
the partials. It passed the full condition-level finalist checks and reached
3.2139x over its baseline. This is a successful algorithmic decomposition,
not just selecting predefined launch parameters.

The single-chain matvec finalist explicitly loads the next tile before
computing the previous tile, while retaining one kernel. This is a source
scheduling change; the source alone does not prove hardware overlap.
Its final baseline speedup was 3.2067x. There is no registered direct pair
between these two endpoints, so their near-equal ratios do not establish
that the two-pass algorithm is faster.

Matmul finalists largely changed tile shapes, warps and staging while using
IEEE-precision dot products. Multi-chain spent four attempts on numerically
incorrect candidates before producing two valid candidates. Multi-portfolio
lost four slots to forbidden host-side casts and one to an unsupported
precision name. Matvec multi-chain lost four slots to unsupported prefetch
or control-flow operations and undefined variables. Independent restarts
limited some of these unproductive repair sequences, but single-agent
restarts remained competitive or better.

## Why one condition was excluded

Matvec single-portfolio chain 1 (the second chain) received malformed JSON in
its first analyst response: `Invalid \\uXXXX escape`. The response consumed
all 4096 output tokens and ended in repetitive Unicode escapes with the
last escape incomplete. This is consistent with output truncation/degeneration;
the API finish reason was not recorded, so truncation is not independently
confirmed.

The search recorded a failed attempt and continued to review, skipping
advise and implement for that slot. Its trace was:
`analyze, review, analyze, advise, implement, review`.
The condition audit correctly rejected this departure from the eight-call
schedule. The third chain never ran. Do not reclassify the partial portfolio
as complete or silently retry only the failed condition.

A separate reporting issue overwrote logical attempts with the ledger's count
of implementation requests, reporting one instead of two for this chain.
The analysis reconstructs attempts from history. Code commit
`01477fce997aaa2ef8f9ff763f501024aaa3c74d` preserves search attempts and records
`implementation_calls` separately. **210 tests passed, 10 GPU/upstream tests
deselected.** This reporting fix makes no retroactive change to raw records.

## Next steps

1. Before more paid inference, register the same malformed-response policy
   for all arms. Preserve the four scheduled stages using explicit error
   context for downstream stages, or mark the search interrupted immediately;
   choose the policy before outcomes. Do not use unmetered retries. Record
   API finish reasons and distinguish truncation from other parse errors.
2. Make final timing symmetric: confirm a winner in either direction.
   Revalidate existing saved finalists with zero API spending to assess the
   observed restart gains. Treat any added cross-condition comparison as
   exploratory and preserve the original registered pairs.
3. Test the research mechanism more directly: independent algorithm proposals
   plus evidence-based selection, compared with equally budgeted single-agent
   restarts. Changing only role labels has not shown an advantage here.
4. Screen new tasks for at least two plausible algorithmic decompositions and
   correctness constraints, then freeze the shortlist before agent outcomes.
   Headroom alone is insufficient. Include repeated seed blocks and reserve
   untouched confirmation tasks; these two tasks are development evidence.
5. Allocate the remaining $3.944052 explicitly before the next paid study.
   A full $8 rerun is not already authorized by the remaining balance.

## Reproducibility

- [Raw GPU verification, searches, prompts and ledgers](../results/idea_recovery_3628138/study/)
- [Reproducible audit script](../results/idea_recovery_3628138/analyze_completed.py)
- [Derived metrics and direct ratios](../results/idea_recovery_3628138/diagnostic-summary.json)
- [Original campaign report](../results/idea_recovery_3628138/study/campaign/portfolio-report.json)
- [Split-K finalist](../results/idea_recovery_3628138/study/campaign/case-4/multi-portfolio/candidate_001.py)
- [Single-chain prefetch finalist](../results/idea_recovery_3628138/study/campaign/case-4/single-chain/candidate_005.py)
- [Step journal](../logs/task_selection_idea_search_steps.jsonl)
- [Completion receipt](../logs/idea_recovery_completion.json)
- [Reporting-fix tests](../logs/idea_recovery_audit_tests.log)

Archive SHA-256 verified against the cluster:
`267d25cc73bfa8ed2383d0ef13f029b37067b879ef0d8a1b5e6053014999bd55`.
Byte hashes are preserved by local Git attributes. Compiled caches and binary
profiler exports were excluded; all search JSON, source, prompts, responses,
timing records, phase logs and SQLite ledgers were retained.
