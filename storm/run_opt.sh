#!/bin/bash
#SBATCH -J batching
#SBATCH --mail-type=ALL
#SBATCH --mail-user=m.holcroft@lancaster.ac.uk
#SBATCH -c 90
#SBATCH --mem-per-cpu=3GB
#SBATCH -o /beegfs/client/default/holcrofm/Batching/logs/%x-%j.out
#SBATCH -e /beegfs/client/default/holcrofm/Batching/logs/%x-%j.err

cd /beegfs/client/default/holcrofm/Batching/storm
source /beegfs/client/default/holcrofm/start-pyenv # starts python
source /beegfs/client/default/holcrofm/.venv/bin/activate # starts the venv

srun python -u ~/Batching/storm/run_parallel.py
