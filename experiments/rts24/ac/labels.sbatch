#!/bin/bash
# RTS-24 AC labels on the MBZUAI CPU partition (https://hpc.mbzuai.ac.ae/wiki/combined.html#running-a-cpu-job): two
# array tasks (the partition runs at most 2 jobs per user), 120 CPUs and 150 GB each (a worker peaks at about 1 GB; without
# --mem Slurm requests about 2 GB per CPU, more than any node has free), each labelling every other day.
# Setup once, on the login node, from a clone of the repository in /l/users/$USER:
#   git clone --branch study/rts24-ac git@github.com:nicosquare/tpm_for_investment_planning.git && cd tpm_for_investment_planning && git submodule update --init oel
#   source /apps/local/conda_init.sh && conda create -y -n ipopt -c conda-forge ipopt   # the Ipopt binary
#   curl -LsSf https://astral.sh/uv/install.sh | sh && ~/.local/bin/uv sync --all-groups
#   copy the git-ignored inputs, data/weather/*.json and data/external/opsd/time_series_60min_singleindex.csv
#   (from srv-01: tar czf - <files> | ssh ciai tar xzf - -C <clone>)
#   mkdir -p data/case_b/rts24-864/ac/labels
# Launch from the repository root: sbatch experiments/rts24/ac/labels.sbatch
# Resumable: resubmitting skips the days already in data/case_b/rts24-864/ac/labels/shard-*.csv.
#SBATCH --job-name=rts24-ac-labels
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=120
#SBATCH --mem=150G
#SBATCH --time=72:00:00
#SBATCH --array=0-1
#SBATCH --output=data/case_b/rts24-864/ac/labels/slurm-%A_%a.log
source /apps/local/conda_init.sh
export PATH="$HOME/.local/bin:$PATH"  # uv
export IPOPT="$(conda run -n ipopt which ipopt)" OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
uv run --all-groups python experiments/rts24/ac/labels.py "$SLURM_ARRAY_TASK_ID" 2 "$SLURM_CPUS_PER_TASK"
