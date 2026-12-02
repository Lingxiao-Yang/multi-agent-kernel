# Broad comparison artifact (jobs 3632978–3632984)

The six-task round produced 15 complete matched comparisons: **4 multi wins, 4 single wins, 7 unresolved**. All three matvec pairs remain missing after token-reservation interruptions. Results are on `experiment-results/broad-comparison`; executed code is `40593eee00b8d217cb273330c532fcee53322a35` on `experiment/broad-comparison`.

- [Report and next-step plan](../../reports/BROAD_COMPARISON_REPORT.md)
- [Registered results](study/analysis.json) and [mechanism catalog](study/mechanism-catalog.json)
- [Independent local audit](audit.json) and [audit script](audit_results.py)
- [Comparison figure](paired_comparison.png), [PDF](paired_comparison.pdf), [plot script](plot_results.py)
- [Raw file hashes](raw_manifest.json) and [all artifact file hashes](artifact_manifest.json)
- [Scheduler completion log](logs/completed-sacct.txt)
- [Step journal](../../logs/broad_comparison_steps.jsonl)

Raw task directories are `study/tasks/<task>/campaign/case-<task>-seed-<seed>/<arm>/`. Each contains the final source, final validation, two `chain-*` directories with model events, candidate source, history and SQLite usage ledgers. Sibling `direct/` contains both orientations and confirmation timings. `study/controls/` preserves positive and negative controls and starting profiles. Do not infer overall completion from the global `study/status.json`: it records the successful verification phase; per-task status files and `analysis.json` record experiment completion.

Reproduce with **Python 3.12** from a checkout containing the executed Git revision:

```sh
python3.12 results/broad_comparison_3632978/audit_results.py --repo .
```

If available, add `--archive tmp/broad-completed.tar.xz` to verify the transfer archive too. The audit restores the original three derived study files byte-for-byte after reproduction; it only persists `audit.json`. Python 3.10 produces a different AST dump format, so its AST hashes are not directly comparable. Plot regeneration requires matplotlib. No inference or GPU measurement is performed by either local script.

Raw archive: 2,040,764 bytes; SHA-256 `16af48bf511fa08919a08b0933a25fed8f58a86cef1b17ab760184d85b1b29b6`. It contains 4,456 files. Compiler binary caches and `.ncu-rep` are excluded; parsed profile evidence is included. Local scripts, manifests, audit and figures were added after extraction and are identified separately.

Accounting: 1,433 calls, $29.497504 settled, zero pending calls; $13.702496 unused from the $43.20 round ceiling. No paid retry has been launched.
