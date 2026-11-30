# Task selection and idea-search experiments

Opened 2026-11-30 from main `801b6f4`; results branch starts at `dbff059`.
Code branch: `experiment/task-selection-idea-search`.
Artifact branch: `experiment-results/task-selection-idea-search`.
Status: design checkpoint only; no new searches, GPU jobs or paid resources.

## Research objective

Find and explain conditions where specialist collaboration improves kernel
optimization over a capable general optimizer. The user's two priorities are
better task selection and more exploration of multi-agent optimization ideas.
A positive result is the hypothesis, not the selection or reporting rule.
Report ties, failures and single-agent wins, including discarded development
ideas. Preserve the existing completed experiments and their protocols.

## Task selection before agent scoring

Screen the six existing public tasks: matvec (4), softmax (23), LayerNorm (40),
matmul (2), GELU (26) and RMSNorm (36). Start with zero-inference evidence:
correctness and pressure checks, paired timing calibration, library timings,
launch-only sweeps and source inspection. Existing measurements may be used
only when their protocol/hardware is compatible; otherwise measure again.

Record for every screened task: verified native start, eager/compile latency,
best launch-only latency, numerical stability, timing noise, estimated traffic,
and plausible algorithm changes. Prefer tasks where multiple interacting
decisions matter (partitioning, reduction organization, synchronization,
fusion, memory traffic), rather than a single obvious block-size change.

The initial shortlist rule is: the start is correct and stable; a measured
reference is at least 1.2x faster than the start; at least two distinct
algorithmic directions can be described before reading new agent outcomes.
Use additional margin beyond the launch-only reference as a ranking signal,
not an assertion that agents can attain that performance. Publish excluded
tasks and reasons. A reference is a performance control, not source supplied
to either agent. Do not artificially weaken starts or loosen tolerances.

Select two development cases before paid comparisons. If existing tasks lack
headroom, inspect additional public tasks, especially fused or multi-stage
operations; implement and qualify new starts before including them. Do not
pick a final evaluation suite from observed multi-agent wins. Since all six
existing tasks have already informed development, final generalization needs
previously unused tasks or shapes as well as fresh seeds.

## Idea exploration: separate roles from additional chances

Use a 2 x 2 design. Both role choices receive the same evidence and resources.

| Condition | Role prompts | Candidate allocation per task/seed block |
| --- | --- | --- |
| single-chain | General optimizer | One six-candidate chain |
| multi-chain | Existing specialist roles | One six-candidate chain |
| single-portfolio | General optimizer | Three independent two-candidate chains |
| multi-portfolio | Existing specialist roles | Three independent two-candidate chains |

Every condition gets six evaluated candidate slots and 24 model calls (four
stages per candidate), with identical per-call output limits, token safety
limits, model snapshot, correctness and timing. All portfolio chains restart
from the same frozen source and shared initial counters. Their first candidate
explores an independently sampled plan; the second may repair or improve it.
Preserve plans, source, errors and actual spend for every chain. Scope and
roofline settings are fixed across these conditions; do not simultaneously
introduce scoped roles as another factor.

The portfolio orchestrator, still to be implemented, must allocate one shared
condition-level allowance across all three chains and retries. It must not
reset the dollar or total token ceiling per chain. Log chain seeds and order.
Choose the condition's finalist using the same fresh-input judge and paired
selection rule used for the single-chain condition. Freeze that selection
procedure before running; include selection GPU time in cost accounting.

Primary contrasts: multi-portfolio vs single-portfolio (roles at the same
number of chances), multi-chain vs single-chain (existing role effect), and
portfolio vs chain within each role (breadth versus repair depth). The
interaction asks whether specialists benefit more from the portfolio. Also
show best-correct performance against actual spend. Equal calls do not imply
equal token cost; do not call this a dollar-matched result.

Start with independently sampled plans. If explicit idea diversity, debate or
a plan selector is subsequently added, version it as a separate development
experiment, offer the general-agent control equivalent access and charge all
extra model calls. Do not quietly append free planning calls to multi.

## Stages and execution gates

1. Build the task-screening table without inference and fix the development
   shortlist. Review the missing clean four-case rerun separately; this study
   does not replace it or retroactively repair its accounting failures.
2. Implement the condition-level portfolio runner, seed schedule, unified
   finalist selection, accounting checks and reports. Test all-attempts-fail,
   retry, budget exhaustion and incorrect-finalist fallback cases without API
   calls. Existing source policy and numerical thresholds stay fixed.
3. Run one development seed block on two cases: eight conditions, 16 underlying
   chains, 48 candidate slots and 192 model calls. This is an engineering pilot,
   not a significance test. Review whether plans differ, whether implementations
   realize those plans and whether compilation failures dominate outcomes.
4. Freeze the selected method, task criteria and budget before further seeds
   and held-out tasks. Report all completed seed blocks, per-case direct paired
   latency ratios, success/fallback rates, cost curves and uncertainty supported
   by the number of independent cases. Do not stop when multi first wins.

No dollar reservation is created by this document. Reconcile the actual usage
ledger and authorization before paid execution; the repository's historical
cost/configured $100 cap alone is not a current billing statement. Estimate
the pilot from measured prompt sizes and verified current endpoint prices.
Keep GPU-only screening and API spending separate. No old run directory may
be reused or overwritten.

## Deliverables and logs

Keep code, tests and design on the code branch; publish registrations, the full
task screen (including exclusions), all candidate traces and reports on the
artifact branch. Start the new journal at
`logs/task_selection_idea_search_steps.jsonl`. Record each implementation,
test, protocol decision, submission, collection and analysis. The first
checkpoint only opens these branches and records the proposed design.
