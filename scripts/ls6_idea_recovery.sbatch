#!/bin/bash -l
#SBATCH -J idea-recovery
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o recovery-%j.out
#SBATCH -e recovery-%j.err
set -euo pipefail
set +x
umask 077
unset OPENAI_API_KEY PYTHONHOME PYTHONPATH
work="$SLURM_SUBMIT_DIR"
guard="$work/guard-$SLURM_JOB_ID"
phase=${1:?verify or pilot}
[[ "$phase" == verify || "$phase" == pilot ]] || exit 2
source "$work/project/scripts/ls6_stage_runtime.sh"
if [[ "$phase" == verify ]]; then
    python -m scripts.run_idea_recovery verify --output "$work/study" --previous "$SCRATCH/idea-search-20261130/study"
else
    source "$HOME/.openai_env"
    export OPENAI_API_KEY
    python -m scripts.run_idea_recovery pilot --output "$work/study"
fi
