#!/bin/bash -l
#SBATCH -J complementary
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o complementary-%j.out
#SBATCH -e complementary-%j.err
set -euo pipefail
set +x
umask 077
unset OPENAI_API_KEY PYTHONHOME PYTHONPATH
work="$SLURM_SUBMIT_DIR"
guard="$work/guard-$SLURM_JOB_ID"
phase=${1:?diagnose, verify or pilot}
source "$work/project/scripts/ls6_stage_runtime.sh"
if [[ "$phase" == diagnose ]]; then
    python -m scripts.diagnose_gemm_sum --output "$work/diagnosis"
elif [[ "$phase" == verify ]]; then
    python -m scripts.run_complementary_repair verify --output "$work/study" \
        --screen "$SCRATCH/broader-tasks-20261201/study" \
        --failed-round "$SCRATCH/complementary-repair-20261201/study" \
        --history "$SCRATCH/idea-search-20261130/study" \
                  "$SCRATCH/idea-search-recovery-20261130/study" \
                  "$SCRATCH/independent-ideas-20261201/study"
elif [[ "$phase" == pilot ]]; then
    source "$HOME/.openai_env"
    export OPENAI_API_KEY
    python -m scripts.run_complementary_repair pilot --output "$work/study"
else
    exit 2
fi
