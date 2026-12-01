# Independent proposals versus sequential alternatives — 2026-12-01

The previous role-label experiment favored single-agent search on the available
direct pairs. Multiagent restarts sometimes recovered from unsuccessful repair
trajectories, and a multiagent portfolio produced a valid two-kernel split-K
matvec. This development pilot tests **information isolation during idea
generation**, not a general claim that more agents are better.

## Registered comparison

Two arms share the same model, prompts, evidence, API seeds, limits, critic,
implementation stage and GPU judge. They differ only in whether the second
proposal can see the first proposal from the current attempt:

| Arm | Proposal A | Proposal B | Critic / selector |
|---|---|---|---|
| Single sequential control | Shared evidence | Shared evidence plus A | Both proposals |
| Multi independent treatment | Shared evidence | Shared evidence; A withheld | Both proposals |

The selector critiques numerical accuracy, implementability and likely benefit,
then selects one proposal. The implementer receives both proposals and the
selection, writes a complete kernel module, and the reviewer receives measured
results. The model never decides measured retention. Prompts invite algorithm
or memory-scheduling changes but do not filter out unsuccessful or tuning-only
proposals. The initial baseline and all prior-attempt feedback within a chain
are shared identically; isolation applies to the two current proposals.

Each arm gets three fresh two-attempt chains. Every attempt has exactly five
charged stages: idea A, idea B, critic, implement, review. Thus each arm has
six candidate slots and 30 calls. All correct candidates are replayed in fixed
chain/attempt order by the same fresh-input selector. No best-chain-only
filtering. Independent chains cannot see each other's outcomes. The single
control gets the same restart opportunities as multi.

- Development cases: matvec 4 and matmul 2, retained from the original screen.
- New seed blocks: 301 and 302. Same seed schedule between arms; alternating
  execution order across cases and blocks. Eight arm/block/task conditions.
- GPT-4.1-2025-04-14, registered prices $2/$8 per million input/output tokens.
- Output caps: 768 tokens each for ideas and critic, 4096 for implementation,
  512 for review, identical between arms. Per-condition token safety cap 500000.
- Shared hardware counters, roofline evidence and language/correctness rules.
- Nominal totals: 48 candidate slots, 240 API calls, 24 underlying chains.
- This is an information-flow comparison; both arms already use a critic and
  multiple calls. It cannot isolate the value of criticism itself or establish
  population-level agent superiority from two tasks and two seed blocks.

## Failure handling and accounting

Malformed/non-object JSON becomes an explicit `response_error` object. The
next scheduled stage sees that error and continues; no unmetered repair or
extra model call occurs. Invalid implementation output consumes its candidate
slot. Invalid critic selection uses a logged deterministic fallback: first
proposal, or second if the first is a response error. API finish reasons and
raw responses are saved. API transport/model/accounting failures still
interrupt the condition and preserve outstanding reservations.

The stage-sequence audit expects all five stages for every attempt. Logical
attempt counts remain separate from ledger implementation requests. Dollar
and token allowances carry across restarts, including unresolved reservations.
No existing output or paid campaign can be silently resumed with reset limits.

The user approved an **$8 ceiling**, adding $4.055948 to the remaining
$3.944052. Each of eight conditions gets at most $1. Prior incremental spend
is $6.816428; combined authorized incremental exposure is $14.816428.
Conservative prior exposure, including older reservations, is $77.3232176;
full new reservation raises that to **$85.3232176**, within $100. This is not
a provider billing reconciliation. All previous SQLite ledgers are reconciled
and fingerprinted before verification and again before paid launch.

## GPU verification and timing

The zero-API job validates the original six-task screen against current
source/task/runtime hashes. Both selected baselines must pass a real GPU
positive control with matching NCU/roofline evidence. Disabling profiling
must fail before any model call. These controls use a provider unable to
send network requests and run without an API key.

The same job replays **all six available registered finalist pairs** from the
previous recovery, regardless of which side won. Each orientation gets two
timing rounds, with fresh correctness/stress inputs. A left or right winner
requires all four normalized latency ratios to exceed the 1% margin in that
same direction. Otherwise the result is unresolved. These are repeated GPU
measurements, not independent search seeds. Previous raw results are retained.
New pilot finalists use the same symmetric procedure.

The paid Slurm job depends on successful verification and checks the exact
code revision, code hashes, registration and previous spending. It is cancelled
if the dependency fails. Missing conditions are reported, never omitted from
the outcome table. No automatic retries or stopping based on a favorable arm.

## Readout and subsequent work

Primary development readout: symmetric finalist comparison for all four
case/seed pairs, including missing or unresolved results. Also report proposal
failure rate, candidate correctness, repeated errors, algorithmic diversity,
critic selections, dollars and GPU time. Independent proposals must actually
show diverse useful ideas before claiming that diversity explains speedups.

Preserve negative outcomes. Task selection did not use new arm results.
After this pilot, broaden the task pool using fixed algorithmic requirements
and reserve untouched confirmation tasks before inspecting agent outcomes.
No new task set or model comparison is part of this $8 run.

Expected time after allocation: 10–20 minutes for zero-API verification and
saved-pair replay (45-minute limit); 1–2 hours for inference and finalist
validation (four-hour limit). Queue delays are additional. Stop after
submission and let the user return after completion.
