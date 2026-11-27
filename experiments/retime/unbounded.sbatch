#!/bin/bash
# SAA beyond the one-hour budget (experiments/retime/unbounded.py): the two RTS-24 K = 200 solves (indices 6 and 7),
# 24 h hard stop each, 8 threads on 8 physical cores each, as Table VI. 27 Nov: the first run, on the reserved
# allocation of cn-15, ended with that allocation after 4.6 h; this job owns its allocation.
# Launch from the repository root: sbatch experiments/retime/unbounded.sbatch
#SBATCH --job-name=saa-unbounded
#SBATCH --partition=cscc-cpu-p
#SBATCH --qos=cscc-cpu-qos
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
#SBATCH --time=26:00:00
#SBATCH --output=data/retime-unbounded/slurm-%j.log
export PATH="$HOME/.local/bin:$PATH" GRB_LICENSE_FILE=$HOME/.gurobi/gurobi.lic OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
# physical cores of this allocation (logical CPU i and i+128 are siblings on these nodes), 8 per solve
cores=$(python3 -c "
import os
c = sorted(x for x in os.sched_getaffinity(0) if x < 128)
print(' '.join(','.join(map(str, c[8*j:8*j+8])) for j in range(2)))")
read -r first second <<< "$cores"
grep Cpus_allowed_list /proc/self/status; echo "solve 6 on $first, solve 7 on $second"
taskset -c "$first" .venv/bin/python experiments/retime/unbounded.py run 6 "$first" &
taskset -c "$second" .venv/bin/python experiments/retime/unbounded.py run 7 "$second" &
wait
