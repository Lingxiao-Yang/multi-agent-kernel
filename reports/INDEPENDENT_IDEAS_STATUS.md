# Independent-ideas pilot completed — 2026-12-01

Both jobs succeeded: **3629814** (5m10s, zero-API controls/replay) and
**3629815** (78m46s, paid pilot). All eight conditions completed.

**One confirmed single-agent win, three unresolved pairs, zero confirmed
multiagent wins.** Single had 38.40% lower matvec latency at seed 301.
The other three pairs did not meet the registered 1% rule in all four rounds.

Multi generated 23/24 valid candidates versus single's 21/24, but often proposed
similar tuning directions. Single's decisive finalist used atomic split-K.
Independence alone did not deliver a confirmed advantage in this pilot.

**24 chains, 48 attempts, 240 calls, $4.148082 spent**, with no unsettled
reservations. All stage, visibility, model, ledger and shared-evidence audits
passed. All responses finished normally. **$3.851918 remains authorized.**

The zero-API saved-finalist replay confirmed the previous multi-portfolio
advantages over multi-chain (5.92% matvec, 14.90% matmul). These are restart
gains within the old multi pipeline, not wins over the single control.

Executed code: `935dbe34d008414ed5f989f26049128bea284bbd`.
Code branch: `experiment/independent-ideas`.
Results branch: `experiment-results/independent-ideas`.

[Full report and next steps](INDEPENDENT_IDEAS_REPORT.md) ·
[Completion receipt](../logs/independent_ideas_completion.json) ·
[Proposal catalog](../results/independent_ideas_3629815/proposal-catalog.csv) ·
[Step journal](../logs/independent_ideas_steps.jsonl)

No additional paid experiments were submitted during this audit.

Code [PR #13](https://github.com/Lingxiao-Yang/multi-agent-kernel/pull/13) and results [PR #14](https://github.com/Lingxiao-Yang/multi-agent-kernel/pull/14) are updated and ready for review.
