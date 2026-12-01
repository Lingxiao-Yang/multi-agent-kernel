# Independent-ideas pilot — completed audit, 2026-12-01

**All eight conditions completed. There is one confirmed single-agent win,
three unresolved pairs, and no confirmed multiagent wins.** Isolating
proposal generation did not improve the outcome in this small development
pilot. The experiment ran as registered; the earlier stage/evidence failures
did not recur.

## Jobs, validation and spending

| Job | Outcome | Elapsed | Start / end (December 1, Central) |
|---|---|---|---|
| 3629814 — GPU controls and saved-pair replay | COMPLETED, 0:0 | 5m10s | 12:33:18 / 12:38:28 |
| 3629815 — independent-ideas pilot | COMPLETED, 0:0 | 78m46s | 12:38:41 / 13:57:27 |

Executed revision: `935dbe34d008414ed5f989f26049128bea284bbd`.
Tasks 4 and 2; seed blocks 301 and 302; three two-attempt chains per arm.
Single generates sequential alternatives; multi generates isolated proposals.
Both use identical stage prompts, model, output limits, critic and GPU judge.

- **24 chains, 48 attempts, 240 model calls**; all eight conditions complete.
- **$4.148082** settled and committed cost; no unresolved reservations.
  1,646,377 input tokens and 106,916 output tokens at registered prices.
- Previous incremental spend $6.816428; combined **$10.964510**.
  **$3.851918 remains** from the $14.816428 combined authorization.
- Conservative exposure including older reservations: **$81.4712996**.
  This is ledger accounting, not a provider billing reconciliation.
- No new paid experiment was submitted during this audit.

The reproducible audit checks all 24 ledgers against responses, all 48
proposal-visibility relationships, and every stage sequence. The second
multi proposal never sees the first current proposal; the single control
does. Base contexts within each proposal pair match apart from that field
and the stage name. Critic inputs contain both proposals, and implementations
follow the recorded selection. All shared-counter audits pass. System
prompts match across arms for each stage. All **240 responses ended with
finish_reason=stop**; no parse failure or selector fallback occurred.

## Registered direct comparisons

The ratio is **single latency / multi latency**, summarized by the median of
four timing rounds: two orientations, two rounds each. A winner requires all
four ratios beyond the registered 1% margin in the same direction. These
rounds repeat timing of one search endpoint; they are not independent seeds.

| Task | Seed | Single baseline speedup | Multi baseline speedup | Median single/multi latency | Decision |
|---|---:|---:|---:|---:|---|
| Matvec | 301 | 2.8711x | 1.7733x | 0.61599 | **Single wins: 38.40% lower latency** |
| Matvec | 302 | 1.5941x | 1.5936x | 1.00008 | Unresolved |
| Matmul | 301 | 1.2350x | 1.2163x | 0.99283 | Unresolved |
| Matmul | 302 | 1.2247x | 1.2355x | 1.00954 | Unresolved |

Matvec 301 ratios range from 0.61532 to 0.61833; all confirm single's win.
Matvec 302 is effectively level in these measurements. Matmul 301 slightly
favors single but stays inside the margin. Matmul 302 slightly favors multi,
but its ratios (1.00728–1.01321) do not all exceed 1.01. Do not count this as
a confirmed multi win, or call unresolved outcomes proven equivalence.

Individual baseline speedups are included for context; the decisions use the
direct pairs. Two tasks and two seed blocks do not support a general
superiority claim or a reliable population-effect estimate.

## Valid kernels did not guarantee better search

| Arm | Candidate status ok | Compile errors | Other runtime errors | API cost |
|---|---:|---:|---:|---:|
| Single sequential | 21 / 24 | 2 | 1 | $2.083430 |
| Multi independent | 23 / 24 | 1 | 0 | $2.064652 |

Multi produced slightly more valid candidates and used slightly less
inference, but did not find a better confirmed finalist. Thus the earlier
explanation based on multi's low compilation success does **not** explain
the decisive result in this run. Candidate status `ok` means the candidate
passed its checks, not that it improved timing.

## Trace evidence: independence is not sufficient for diversity

In matvec seed 301, the multi proposals repeatedly converge on similar
directions: reduce row-tile/register pressure, increase the reduction tile
to 512, or increase warp count. Examples in the catalog include both proposals
requesting BLOCK_K=512 in chain 0 attempt 2 and both requesting eight warps
in chain 2 attempt 2. Isolation prevents direct copying of the current idea,
but identical models and shared evidence can still lead to correlated ideas.

The sequential control's chain 2 attempt 1 offers a more distinct alternative:
proposal A reduces the reduction tile; proposal B splits K across programs.
The critic selects B. The next attempt tunes that split-K implementation.
Its finalist uses an extra program-grid dimension and atomic accumulation,
rather than only choosing a predefined tile setting, and produces the large
observed win. The multi finalist remains a one-program-per-row-block loop.

This is a concrete case study consistent with correlated proposals limiting
exploration. It does not prove that seeing the first proposal caused the
better idea, nor measure semantic diversity across the entire population.
The catalog retains all 48 proposal pairs, criticisms, selections and
candidate outcomes so this interpretation can be inspected.

The winning split-K kernel accumulates partial results atomically into BF16
output. It passed the registered random seeds and zeros/constant/large/negative
stress checks, including FP64 comparisons for stress cases. Its precision and
order of accumulation differ from the original FP32-accumulation baseline.
The registered checks do not include mixed-sign cancellation stress or an
explicit repeated-atomic-order test. Preserve the measured result under the
original protocol; add those checks symmetrically before making broader
numerical-robustness claims.

## Zero-API confirmation of earlier finalists

All six available pairs from recovery job 3628138 were remeasured, regardless
of their earlier winner. Percentages summarize median normalized ratios;
decisions require all four rounds to agree beyond the threshold.

| Earlier comparison | Symmetric replay result |
|---|---|
| Matvec single-chain vs multi-chain | Single-chain wins; 5.14% lower latency |
| Matmul single-chain vs multi-chain | Single-chain wins; 16.94% lower latency |
| Matmul single-portfolio vs multi-portfolio | Single-portfolio wins; 3.33% lower latency |
| Matvec multi-chain vs multi-portfolio | Multi-portfolio wins; 5.92% lower latency |
| Matmul multi-chain vs multi-portfolio | Multi-portfolio wins; 14.90% lower latency |
| Matmul single-chain vs single-portfolio | Unresolved |

The restart gains previously awaiting reverse-direction confirmation now
pass the symmetric timing rule. This strengthens the observation that
restarts helped the old multi-role pipeline on these endpoints. It does not
establish that multi outperforms equally budgeted single-agent restarts.
Old and new experimental protocols remain separate cohorts.

## Next steps

1. Keep these negative and unresolved results in the main comparison. The
   experiment supports testing complementary ideas, not merely adding more
   isolated copies of the same model/prompt.
2. Before another paid campaign, design a distinct-algorithm constraint or
   diversity-selection stage, with the **same algorithm menu and budget**
   available to the single control. Audit whether proposed implementations
   are actually distinct rather than trusting their labels. Do not select
   only tasks or seeds with favorable multi results.
3. Add mixed-sign cancellation and repeated-invocation checks for reduction
   finalists on both sides. Report these as supplementary checks, preserving
   the original registered outcomes.
4. Expand beyond the two development tasks using a fixed algorithmic
   suitability screen, retain repeated seeds, and reserve unseen confirmation
   tasks. Pilot changes to coordination separately from a model upgrade.
5. Allocate the remaining **$3.851918** explicitly before any further paid
   work. No new run or spending is part of this audit.

## Artifacts

- [Reproducible audit script](../results/independent_ideas_3629815/analyze_completed.py)
- [Derived outcomes and audit checks](../results/independent_ideas_3629815/diagnostic-summary.json)
- [All proposal pairs, critiques and outcomes](../results/independent_ideas_3629815/proposal-catalog.csv)
- [Proposal catalog JSON](../results/independent_ideas_3629815/proposal-catalog.json)
- [Raw study records and ledgers](../results/independent_ideas_3629815/study/)
- [Registered direct results](../results/independent_ideas_3629815/study/report.json)
- [Saved-finalist replay](../results/independent_ideas_3629815/study/saved-pairs.json)
- [Winning single split-K source](../results/independent_ideas_3629815/study/campaign/case-4-seed-301/single-portfolio/candidate_006.py)
- [Completion receipt](../logs/independent_ideas_completion.json)
- [Step journal](../logs/independent_ideas_steps.jsonl)

Downloaded archive SHA-256 matches the cluster:
`3dbce381e65fdf0c47d9afc9a73be34c1708d24342ec385f42adf464132aceba`.
Archive size: 417188 bytes. Compiled caches and binary profiler exports are
excluded; sources, requests/responses, timing JSON, raw validation, stage logs
and SQLite accounting remain available. No credentials are included.
