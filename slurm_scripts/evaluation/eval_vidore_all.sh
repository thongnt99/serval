#!/bin/bash
#SBATCH --job-name=eval_vidore_all
#SBATCH --output=slurm_scripts/logs/%x.out
#SBATCH --error=slurm_scripts/logs/%x.err
#SBATCH --time=06:00:00
#SBATCH --partition=gpu
#SBATCH --gres=gpu:1

# Activate your environment here, e.g.:
# conda activate serval

python eval_vidore.py \
  --gen-dir generated_output_vidore_7B \
  --models bm25 splade me5_base me5_large sfr inf_small inf \
  --output-file evaluation_results_vidore.json
