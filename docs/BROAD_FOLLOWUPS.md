# Broad comparison follow-ups

Authorized December 2, 2026 by “follow-ups sound reasonable, conduct them”.
Parent: jobs 3632978–3632984, $29.497504 settled, 1,433 calls, no pending charges.

New matvec cohort: both arms, seeds 501/502/503, two four-attempt chains,
same model and independent-versus-sequential proposal intervention. Increase the
condition token reservation ceiling from 500,000 to 1,000,000, with $1.50 per
condition and **$9 total**. This fits the unused $13.702496 round authorization;
maximum conservative exposure becomes $123.1303676 of $130. No resetting old
ledgers and no automatic retries. The runner previously hard-coded 500,000;
the new opt-in setting defaults to that historical value for older specs.

Two zero-API GPU jobs each replay the six frozen pooling/GEMM endpoint pairs,
with randomized pair order (7001/7002) and the existing symmetric four-round
measurement. Each additionally measures pooling static unrolling versus the
original nested loops and four GEMM contrasts crossing full-intermediate /
partial-sum implementations with the two seed-503 tile/warp configurations.
GEMM shape settings: 64x128x32 with 4 warps and 32x256x32 with 8 warps.
Keep each structure's merge/reduction implementation fixed during tile swaps.
These diagnose configuration/structure effects, not individual tile dimensions
or occupancy causality. Frozen pooling explicit-unroll endpoints are already
compared to original loops in all six endpoint replay measurements across jobs.

All comparisons retain final numerical validation and the IEEE dot contract.
Publish every failure, missing pair and unresolved comparison. Timing repeats
are not independent search seeds. No additional model architecture experiment
is included in this $9 authorization. Further architecture changes follow the
replay and recovery results. No PR before these results are retrieved.
