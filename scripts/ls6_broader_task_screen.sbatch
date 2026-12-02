#!/bin/bash -l
#SBATCH -J broader-tasks
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o screen-%j.out
#SBATCH -e screen-%j.err
set -euo pipefail
set +x
umask 077
unset OPENAI_API_KEY PYTHONHOME PYTHONPATH
work="$SLURM_SUBMIT_DIR"
guard="$work/guard-$SLURM_JOB_ID"
source "$work/project/scripts/ls6_stage_runtime.sh"
python -m scripts.run_broader_task_screen screen --output "$work/study"
