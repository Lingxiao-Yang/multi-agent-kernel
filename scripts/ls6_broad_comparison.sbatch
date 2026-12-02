#!/bin/bash -l
#SBATCH -J broad-compare
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 08:00:00
#SBATCH -o broad-%j.out
#SBATCH -e broad-%j.err
set -euo pipefail
set +x
umask 077
unset OPENAI_API_KEY PYTHONHOME PYTHONPATH
work="$SLURM_SUBMIT_DIR"
guard="$work/guard-$SLURM_JOB_ID"
phase=${1:?verify or pilot}
task=${2:-}
source "$work/project/scripts/ls6_stage_runtime.sh"
if [[ "$phase" == verify ]]; then
    python -m scripts.run_broad_comparison verify --output "$work/study" --scratch "$SCRATCH"
elif [[ "$phase" == pilot ]]; then
    source "$HOME/.openai_env"
    export OPENAI_API_KEY
    python -m scripts.run_broad_comparison pilot --output "$work/study" --task "$task"
else
    exit 2
fi
