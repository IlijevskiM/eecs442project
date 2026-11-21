#!/bin/bash
#SBATCH --job-name=da3
#SBATCH --account=eecs442f26_class
#SBATCH --partition=gpu
#SBATCH --gpus=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=slurm-%j.out

module load python/3.11
source $WORK/da3env/bin/activate
cd $WORK/eecs442project
python "$@"
