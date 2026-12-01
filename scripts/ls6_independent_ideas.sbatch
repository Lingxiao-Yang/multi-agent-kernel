#!/bin/bash -l
#SBATCH -J independent-ideas
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o ideas-%j.out
#SBATCH -e ideas-%j.err
set -euo pipefail
set +x
umask 077
unset OPENAI_API_KEY PYTHONHOME PYTHONPATH
work="$SLURM_SUBMIT_DIR"
guard="$work/guard-$SLURM_JOB_ID"
phase=${1:?verify or pilot}
source "$work/project/scripts/ls6_stage_runtime.sh"
if [[ "$phase" == verify ]]; then
    python -m scripts.run_independent_ideas verify --output "$work/study" \
        --previous "$SCRATCH/idea-search-recovery-20261130/study" \
        --failed "$SCRATCH/idea-search-20261130/study" --pilot-cap "${2:?approved pilot ceiling}"
elif [[ "$phase" == pilot ]]; then
    source "$HOME/.openai_env"
    export OPENAI_API_KEY
    python -m scripts.run_independent_ideas pilot --output "$work/study"
else
    exit 2
fi
