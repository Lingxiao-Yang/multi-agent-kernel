# Task selection and idea-search experiments

Opened 2026-11-30 from main `801b6f4`; results branch starts at `dbff059`.
Code branch: `experiment/task-selection-idea-search`.
Artifact branch: `experiment-results/task-selection-idea-search`.
Status: runner implemented; see the implementation checkpoint below and the
results-branch journal for current submission state.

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

The portfolio orchestrator allocates one shared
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
checkpoint only opened these branches and recorded the proposed design.

## Implementation checkpoint — 2026-11-30

`python -m kernel_study.campaign.portfolio` implements the matched 2 x 2
pilot. Dollar and token allowances carry across chains, including unresolved
reservations. No automatic retries are enabled in this first pilot; rerunning
an existing case is rejected. Incomplete conditions stay in the report but
cannot support a complete paired conclusion.

All six candidate slots are replayed in fixed chain/attempt order by the same
fresh-input judge. Per-chain final checks are additional validation, not a
filter selecting only favorable chains. Portfolios therefore have extra GPU
validation work, included in condition wall time. Direct finalist pairs run
on the same GPU.

The screen checks all six existing tasks, using fresh full-forward timings,
pressure inputs and two sets of 20 self-comparisons. At most one false win
per set is permitted. Eligible tasks have at least 1.2x library headroom;
select the two largest measured headrooms, breaking ties by public ID.
Save all exclusions and the algorithm directions in `idea_task_screen.json`
before inference. If fewer than two tasks qualify, the paid pilot cannot run.

The user approved **up to $8 new API spending within $100 total** this session.
Each of eight conditions has a $1 ceiling. Prior exposure conservatively uses
$27.3911236 recorded historical usage + $3.115666 archived scoped follow-up +
a $40 reservation for the unarchived clean role-study rerun = $70.5067896.
With this pilot the reserved exposure is $78.5067896. This is not a billing
reconciliation: the newer private ledger was unavailable in this account.

The pinned model is GPT-4.1-2025-04-14 at $2/$8 per million input/output tokens,
ignoring cached discounts. Prices were checked against
https://developers.openai.com/api/docs/models/gpt-4.1 . Availability and
credentials must be checked before paid launch, with no silent substitution.

The isolated runtime pins Torch 2.12.1+cu126 and Triton 3.7.1. Batch jobs stage
it on node-local storage and enforce the registered GPU/driver/packages.
Screening and paid execution are separate dependent jobs; no GPU work runs
on a login node. The paid phase starts only after a successful fresh screen.

```sh
python -m scripts.run_idea_study screen --output /path/to/study --prior-exposure 70.5067896
python -m scripts.run_idea_study pilot --output /path/to/study --prior-exposure 70.5067896
python -m kernel_study.campaign.portfolio report --output /path/to/study/campaign
```

## Completed-job audit and evidence fix — 2026-11-30

Screen job 3627540 completed in 27m03s. All six tasks passed correctness,
stress and calibration checks (zero confirmations in both sets of 20
self-comparisons). Matvec (3.559x library headroom) and matmul (1.293x)
were selected by the frozen rule; the remaining four failed only headroom.

Pilot job 3627542 ended in 25m39s with exit 2. All eight conditions were
interrupted by `mismatched shared evidence` after their first chain. The
portfolio runner omitted `feedback_mode='timing-and-ncu'`, so the worker
returned compiler resources but no shared counters. Post-search checks
caught this, but too late to prevent 128 calls / 32 attempts costing
$2.76048. No condition endpoint or direct finalist pair was produced.
These records must not support a matched-role or restart advantage claim.

The runner now enables that mode. Before the first API reservation, every
search with registered shared counters checks the worker's actual counters
and derived roofline against the registration. Missing or changed evidence
interrupts with zero calls and zero charged attempts. Regression tests cover
the worker's mode gate, missing counters, changed counters, and missing or
changed roofline evidence, plus a successful matched-evidence search.
The post-search prompt audit remains enabled.

Remaining incremental authorization is $5.23952, not a fresh $8. A full
repeat at the original $1-per-condition ceiling would require $2.76048
additional authorization (worst-case combined new spend $10.76048).
Do not reset or overwrite the failed run, reuse its candidates as new
endpoints, or pool it with a corrected cohort. Before paid rerun, validate
the corrected baseline evidence on a GPU without API calls, then freeze
a new registration/revision and directory. Reuse screening only with
unchanged source/task/runtime hashes and the original shortlist recorded.

The failed cohort still informs engineering: the single matvec chain kept
trying forbidden wrapper reductions; multi matmul invented unsupported
Triton allocation APIs. The current contract already requires numerical
work in Triton. A later, separately registered guidance comparison could
make this more explicit for every arm. Preserve the judge and equal
information. Successful finalists largely changed tiles/warps, so this
screen establishes numerical headroom, not algorithmic difficulty.
After the corrected development pilot, expand to tasks requiring distinct
algorithms and repeated seed blocks, with an untouched confirmation set.

Raw records, diagnostic chain outcomes, accounting and the detailed report
are on `experiment-results/task-selection-idea-search`, under
`results/idea_search_3627542/` and `reports/IDEA_SEARCH_PILOT_REPORT.md`.

## Authorized recovery — 2026-11-30

The user approved an additional **$2.76048**, making the combined incremental
authorization $10.76048. After the failed cohort's settled $2.76048, the
corrected cohort can retain its original **$8 ceiling ($1 per condition)**.
Total conservative exposure including this full reservation is $81.2672696,
within $100. The earlier failed run's budget is never reset.

`scripts/run_idea_recovery.py verify` reconciles all eight old SQLite ledgers,
requires settled requests and agreement with the summaries, and checks the
combined authorization. It revalidates every original screen row against
the current source/task/runtime hashes. The tasks, seed block 201, model,
guidance, 6-versus-3x2 candidate allocation, and selection rules are unchanged.
The copied preflight records remain identifiable as reused evidence; new
baseline checks and fresh counters run on the allocated GPU.

For each selected task, the real GPU worker must complete a baseline-only
search with matching NCU/roofline evidence and fresh correctness validation.
A second search deliberately disables NCU and must interrupt before any
model reservation. Both controls use a provider that cannot make network
requests, and verification runs without an API credential.

The separate paid job requires successful verification of both tasks, the
same full revision/code hashes/registration, and unchanged previous spending.
It uses a new directory and does not resume or pool the failed searches.
Slurm dependency `afterok` plus cancellation on invalid dependency prevents
the paid job from starting when verification fails. Existing output
directories and already-started cases are rejected; no automatic retry.

Expected GPU runtime after allocation: roughly 10–20 minutes for verification
and 60–120 minutes for the corrected pilot, with limits of 45 minutes and
four hours respectively. Queue delay is additional. Stop after submission;
the user will return after completion.

## Recovery audit — 2026-11-30

Verification 3628137 passed in 3m01s with zero API calls. Pilot 3628138 ran
61m32s and completed seven of eight conditions, producing six direct pairs.
The matvec single-portfolio condition was excluded after malformed analyst
JSON skipped two registered stages. Its response used all 4096 output tokens
and ended in an incomplete Unicode escape; the API finish reason was not
retained, so truncation is inferred rather than independently confirmed.

The corrected cohort used 46 attempts, 45 implementation calls and 182
model calls, costing $4.055948 with no unsettled reservations. Together with
the failed cohort this is $6.816428, leaving $3.944052 of the $10.76048
incremental authorization. No paid rerun is part of this audit.

Available direct role comparisons favor single: 4.97% lower matvec latency
for chains, 17.24% lower matmul latency for chains, and 3.28% lower matmul
latency for portfolios. Multi portfolios had 6.33%/14.63% lower latency than
multi chains on matvec/matmul in the first paired rounds; the original
one-sided checker did not run reverse-direction confirmation rounds.
One seed block on two development tasks is not a population effect estimate.

There is successful structural optimization: multi-portfolio matvec uses
two Triton kernels for split-K partials and a final reduction; single-chain
matvec reorders loads to prefetch the next tile. Their separate baseline
speedups are approximately 3.214x and 3.207x and do not establish a direct
advantage over each other. Matmul finalists still largely change tiles.

The summary writer now preserves logical search attempts separately from
ledger implementation-call counts. Archived outputs remain unchanged.
Before further paid runs, register a symmetric malformed-response policy
that preserves the four stages without unmetered retries, retain API finish
reasons, and check both directions in final-pair timing. Then evaluate
independent idea diversity on tasks requiring distinct algorithms, with
matched single-agent restarts and repeated seeds. Preserve the negative
results and reserve new confirmation tasks before inspecting agent outcomes.
