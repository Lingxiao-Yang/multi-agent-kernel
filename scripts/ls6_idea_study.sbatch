#!/bin/bash -l
#SBATCH -J idea-study
#SBATCH -p gpu-a100-small
#SBATCH -N 1
#SBATCH -n 1
#SBATCH -t 04:00:00
#SBATCH -o idea-%j.out
#SBATCH -e idea-%j.err
set -euo pipefail
set +x
umask 077
unset OPENAI_API_KEY PYTHONHOME PYTHONPATH
work="$SLURM_SUBMIT_DIR"
guard="$work/guard-$SLURM_JOB_ID"
phase=${1:?screen or pilot}
source "$work/project/scripts/ls6_stage_runtime.sh"
if [[ "$phase" == pilot ]]; then
    source "$HOME/.openai_env"
    export OPENAI_API_KEY
fi
python -m scripts.run_idea_study "$phase" --output "$work/study" --prior-exposure 70.5067896
