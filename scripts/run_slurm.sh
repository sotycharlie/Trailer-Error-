#!/bin/bash
# Template for running the full dataset on a SLURM cluster. Adapt the #SBATCH lines and the
# environment setup to your cluster (module names differ between sites).
#
#   1. git clone <repo-url> && cd <repo>
#   2. (login node, internet access)  python -m venv .venv && source .venv/bin/activate
#                                      pip install -r requirements.txt
#   3. Download the dataset into data/full/   (see data/README.md)
#   4. sbatch scripts/run_slurm.sh
#
#SBATCH --job-name=fiber-orientation
#SBATCH --cpus-per-task=16
#SBATCH --mem=16G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
mkdir -p logs

# module load python/3.11        # <- uncomment / edit if your cluster uses modules
source .venv/bin/activate

# fiber_pipeline.py reads SLURM_CPUS_PER_TASK automatically, so --workers is not needed here.
# --resume lets you simply resubmit the job if it hits the time limit.
python src/fiber_pipeline.py --run --n 55092 \
    --data-dir data/full \
    --out outputs_full \
    --resume

python src/make_plots.py outputs_full
