# Scoped specialists with a code outline and a roofline step — 2026-11-30

**On matvec, `multi_scoped` and `multi` tied.** Once the analyst received a
static outline of the code and a roofline step, the scoped analyst stopped
misdiagnosing the start as compute-bound. In three registered pairs, the
direct finalist latency ratio `multi / multi_scoped` was 0.55, 1.12 and 1.44
(geometric mean 0.96). The winner of each pair was decided by compile errors
and static rejections in the implementation stage, not by the analysis.
`multi_scoped` used about 42% less model spend at the same call budget.
This is one task and three pairs, not a general role result.

## Why this follow-up

The first scoped smoke (`scoped-smoke`, matvec, seed 11, code `3c28a15`) gave
each role only its own evidence. The analyst received counters but no code.
In all four rounds it ranked "compute underutilization / no tensor cores"
first, although the start runs at about 19% of memory bandwidth. The advisor
then asked for tensor cores three times, and two of four candidates failed to
compile. That search reached 1.16× (10.73 → 9.25 ms, $0.247), compared with
2.76× for the earlier `multi` smoke on the same case and seed.

The start launches `cdiv(2048, 128) = 16` programs on 108 SMs, and each
program loops over K = 1,048,576. Matvec has an arithmetic intensity of about
1 FLOP/byte, far below the A100 ridge point, so its lower bound is set by
reading A (≈4.3 GB, ≈2.76 ms at 1555 GB/s). The analyst could not see either
fact.

## Changes (main, PRs #8 and #9)

| Change | Applies to |
| --- | --- |
| Static outline of the incumbent read from its syntax tree: kernels, constexpr parameters, program axes, loops, reductions; each launch's grid, the names it uses, block sizes, warps and stages. No source. | Scoped analyst only (`kernel_study/agents/structure.py`) |
| `"analyst_roofline": true`: before ranking hypotheses, estimate minimum bytes, FLOPs, arithmetic intensity, ridge point, lower-bound latency, and the program count against the SM count | Every registered variant alike, so `multi` vs `multi_scoped` still differs only in scoping |
| `"arms"`: register a subset of variants with rotating order; the report compares only registered pairs | Role-study registration |
| The matched-evidence check skips prompts without hardware evidence (the scoped reviewer) | Fix for a `KeyError` after completed scoped searches (PR #9) |

## Protocol

Role study (`kernel-study run roles`), revision `801b6f4`, registration:

```json
{"cases": [4], "seeds": [102, 103, 104], "knowledge": false,
 "scoped": true, "analyst_roofline": true, "arms": ["multi", "multi_scoped"]}
```

Matvec (KernelBench level 1, case 4), BF16, A: [2048, 1048576]. Each search:
four candidate slots, 16 calls, $1 allowance, `gpt-4.1-2025-04-14` at $2/$8
per million tokens. Lonestar6 NVIDIA A100-PCIE-40GB, driver 570.195.03, Torch
2.12.1+cu126, Triton 3.7.1. Both arms of a seed ran in one allocation on one
GPU and shared one starting Nsight Compute measurement. Every search completed
and passed the matched-evidence check. Slurm jobs 3627200 (seed 102, 14 min 17 s),
3627201 (seed 103, 16 min 50 s) and 3627207 (seed 104).

A pilot pair with seed 101 ran first at `0c1d871`. Both searches completed,
but the scoped search hit the evidence-check bug before its direct finalist
timing, so it is reported separately and excluded from the ratio.

## Results

Speedup is the final selection relative to the start (≈10.7 ms). The direct
ratio is the `multi` finalist latency divided by the `multi_scoped` finalist
latency, timed in one paired run (below 1: `multi` faster).

| Seed | `multi` | `multi_scoped` | Direct ratio | Faster |
| --- | --- | --- | --- | --- |
| 102 | 2.89× ($0.448) | 1.59× ($0.236) | 0.552 | `multi` |
| 103 | 2.42× ($0.475) | 2.71× ($0.283) | 1.121 | `multi_scoped` |
| 104 | 1.59× ($0.435) | 2.30× ($0.274) | 1.436 | `multi_scoped` |
| Geometric mean | | | **0.961** | no consistent difference |
| 101 (pilot) | 3.06× ($0.450) | 2.43× ($0.268) | not measured | `multi` by summary |

Mean spend per search: `multi` $0.453, `multi_scoped` $0.264. Registered
searches cost $2.15; with the pilot, $2.87.

No finalist reached PyTorch eager (3.03 ms in preflight). The best search,
3.06×, ends near 3.5 ms; the bandwidth bound is about 2.76 ms.

### Attempt outcomes (seeds 102–104, 12 attempts per arm)

| Outcome | `multi` | `multi_scoped` |
| --- | --- | --- |
| Measured and retained | 4 | 4 |
| Measured, slower or within noise | 2 (0.37×, 0.23×) | 3 (0.81×, 0.22×, 0.996×) |
| Compile error | 4 | 2 |
| Static policy rejection | 1 (`partial_C.sum` in the wrapper) | 2 (device assignment to a non-local name) |
| Unchanged incumbent | 1 | 1 |

Three of six first attempts reached 2.27–2.28×, one in `multi` and two in
`multi_scoped`; the other three were a 1.59× kernel and two static rejections.
The compile errors point at index setup (`tl.arange`, `tl.max_contiguous` /
`tl.multiple_of` hints) and accumulator setup; each search's history holds the
full messages and the candidate source.

## Interpretation

- The outline and roofline step fixed the scoped analyst's diagnosis. Its
  first analysis now states the 16 programs against 108 SMs and the
  memory-bound regime.
- With the analysis corrected, scoping did not change the final latency on
  matvec. The per-pair spread (0.55–1.44) is far larger than the mean effect.
- The implementer's failures are now the main source of variance. A useful
  next step is to target them, for example by returning compiler and policy
  errors in a more actionable form, rather than further changing which role
  sees which evidence.
- The roofline instruction went to both arms, so this study does not measure
  the effect of the roofline step itself; that needs a with/without contrast.

## Limitations

One case, three registered pairs, one model. The scoped arm used fewer tokens,
but the comparison is matched on calls, not dollars. These searches are not
part of the registered four-case role study.

## Data

| Path | Contents |
| --- | --- |
| `results/scoped-roofline-matvec/campaign` | Registered campaign: `role-study.json`, protocol locks, six searches with prompts, responses, candidates, measurements, matched evidence, direct finalist pairs and `roles-report.json` |
| `results/scoped-roofline-matvec/pilot-101` | Seed-101 pilot pair at `0c1d871` |
| `results/scoped-roofline-matvec/scoped-smoke-11` | The original scoped smoke at `3c28a15` |
| `logs/a100/roles-*.out` | Slurm output of the pilot and registered jobs |

Nsight Compute report files and per-search SQLite ledgers are not archived;
the ledgers' settled usage is reproduced in each search's `summary.json`.
