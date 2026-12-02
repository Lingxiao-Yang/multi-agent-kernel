#!/bin/bash -l
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o followup-%j.out
#SBATCH -e followup-%j.err
set -euo pipefail
set +x
umask 077
unset OPENAI_API_KEY PYTHONHOME PYTHONPATH
work="$SLURM_SUBMIT_DIR"
guard="$work/guard-$SLURM_JOB_ID"
phase=${1:?phase}
session=${2:-1}
source "$work/project/scripts/ls6_stage_runtime.sh"
if [[ "$phase" == matvec ]]; then
 source "$HOME/.openai_env"
 export OPENAI_API_KEY
fi
python -m scripts.run_broad_followups "$phase" --parent "$SCRATCH/broad-comparison-20261202/study" --output "$work/$phase-$session" --session "$session"
